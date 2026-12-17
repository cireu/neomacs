//! 硬件级调试堆与查漏写屏障探测器（`VallocDebugConfig` / `HardwareBarrierTrap`）。
//!
//! 支持以下按需开启的硬件抓虫能力（默认全关，生产零开销）：
//! - `ro-barrier`（`EpochRoBarrierTrap`）：GC 启动时将老年代 / `PERMANENT_BLACK` / `pdump` 页置为
//!   硬件只读，借 Windows VEH / Unix `sigaction(SIGSEGV)` 拦截未登记写入；
//! - `dual-barrier`（`DualMappedBarrierEnforcer`）：域 1 启用双视图映射（主 RO 暴露 + 副 RW 写入），
//!   唯有经受控写屏障路径 `to_rw_ptr()` 才能写，任何裸指针写指令当场硬件崩溃抓现行；
//! - `quarantine`：`GracePending` 页立刻置 `NoAccess` 并延迟复用，抓并发 Marker / QSBR 提前读；
//! - `jit-poison`：`CodeRetireQueue` 退休槽位用 `INT3`/`UD2` 涂黑，抓残留函数指针；
//! - `gwp-asan`：`AuxiliaryHeap` 采样槽前后夹 `NoAccess` 保护页，抓越界写/UAF。

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

use crate::os_vm::{OsVmBackend, PageAccess, VmBackend, align_down};
use crate::segment::{DEFAULT_PAGE_BYTES, PageOwnerKind, SegmentRegistry};

/// `VallocDebugMode` 运行开关配置（可通过环境变量 `NEOVM_VALLOC_DEBUG` 解析）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VallocDebugConfig {
    /// 档位 A：GC 周期内只读陷阱查漏写屏障。
    pub epoch_ro_barrier: bool,
    /// 档位 B：双视图 RO/RW 硬件强制写屏障。
    pub dual_mapped_barrier: bool,
    /// `GracePending` 页进入宽限期立即 `NoAccess` 隔离。
    pub quarantine_no_access: bool,
    /// JIT 退休代码槽涂 `INT3` (`0xCC`) / `UD2` 毒化。
    pub jit_poison: bool,
    /// `AuxiliaryHeap` GWP-ASan 采样周期（0 表示关闭，例如 4096 表示每 4096 次抽 1 次）。
    pub gwp_asan_sample_rate: usize,
}

impl VallocDebugConfig {
    /// 从环境变量 `NEOVM_VALLOC_DEBUG` 解析逗号分隔开关。
    ///
    /// 支持值：`ro-barrier`, `dual-barrier`, `quarantine`, `jit-poison`, `gwp-asan`, `all`。
    pub fn from_env() -> Self {
        let Ok(raw) = std::env::var("NEOVM_VALLOC_DEBUG") else {
            return Self::default();
        };
        Self::parse_flags(&raw)
    }

    pub fn parse_flags(raw: &str) -> Self {
        let mut cfg = Self::default();
        for token in raw.split(',').map(|s| s.trim().to_ascii_lowercase()) {
            match token.as_str() {
                "" => {}
                "ro-barrier" | "ro" => cfg.epoch_ro_barrier = true,
                "dual-barrier" | "dual" => cfg.dual_mapped_barrier = true,
                "quarantine" => cfg.quarantine_no_access = true,
                "jit-poison" => cfg.jit_poison = true,
                "gwp-asan" => cfg.gwp_asan_sample_rate = 4096,
                "all" => {
                    cfg.epoch_ro_barrier = true;
                    cfg.quarantine_no_access = true;
                    cfg.jit_poison = true;
                    cfg.gwp_asan_sample_rate = 4096;
                }
                _ => {}
            }
        }
        cfg
    }

    #[inline]
    pub fn any_enabled(&self) -> bool {
        self.epoch_ro_barrier
            || self.dual_mapped_barrier
            || self.quarantine_no_access
            || self.jit_poison
            || self.gwp_asan_sample_rate > 0
    }
}

/// 硬件捕获到的写屏障违规类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierViolationKind {
    /// 写入处于 `EpochRoBarrierTrap` 只读保护态的页，且目标未在合法屏障集合中登记。
    RoTrapUnregisteredWrite,
    /// 写入双视图强制写屏障的 RO 暴露视图（绕过了 `to_rw_ptr` 合法写通道）。
    DualViewRoBypass,
    /// 写入外部永久只读映射区间（例如 `pdump`）且未登记。
    ExternalRoWrite,
}

/// 单次硬件查漏写屏障命中记录。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierViolationRecord {
    pub fault_addr: usize,
    pub page_base: usize,
    pub instruction_ptr: usize,
    pub owner_kind: Option<PageOwnerKind>,
    pub owner_index: u32,
    pub kind: BarrierViolationKind,
}

/// 违规处置策略：生产 CI 失败中止，自检单测允许记录后临时恢复权限放行以便原地断言。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViolationPolicy {
    /// 打印诊断并交回 OS 默认异常链（CI 中直接崩溃并产出精确堆栈）。
    FailFast,
    /// 仅用于自检回归测试：记录违规并将故障页临时改回 `ReadWrite` 以让单测原地验证拦截命中。
    RecordAndRecoverForTest,
}

/// 进程级硬件只读写异常陷阱控制器（支持 Windows VEH 与 Unix `sigaction(SIGSEGV)`）。
struct GlobalTrapState {
    registry: Option<Arc<SegmentRegistry>>,
    /// 已通过合法写屏障登记的页基址或对象对齐基址（仅 `EpochRoBarrierTrap` 放行核对用）。
    authorized_pages: HashSet<usize>,
    /// 正在受控写屏障门闩内部执行的线程放行标志（单测/单线程重入保护）。
    policy: ViolationPolicy,
    violations: Vec<BarrierViolationRecord>,
}

static TRAP_ARMED: AtomicBool = AtomicBool::new(false);
static TRAP_STATE: Mutex<Option<GlobalTrapState>> = Mutex::new(None);

/// 硬件查漏写屏障陷阱守卫（RAII：Drop 时自动卸载 VEH/信号处理并清空状态）。
pub struct HardwareBarrierTrapGuard {
    #[cfg(all(windows, not(miri)))]
    veh_handle: *mut std::ffi::c_void,
    #[cfg(all(unix, not(miri)))]
    prev_sigsegv: libc::sigaction,
    #[cfg(all(unix, not(miri), target_os = "macos"))]
    prev_sigbus: libc::sigaction,
}

impl HardwareBarrierTrapGuard {
    /// 安装进程级硬件写屏障异常拦截器。
    ///
    /// 同一时刻进程内只允许一个活跃守卫（测试中串行使用即可）。
    pub fn install(registry: Arc<SegmentRegistry>, policy: ViolationPolicy) -> std::io::Result<Self> {
        {
            let mut st = TRAP_STATE.lock();
            *st = Some(GlobalTrapState {
                registry: Some(registry),
                authorized_pages: HashSet::new(),
                policy,
                violations: Vec::new(),
            });
        }
        TRAP_ARMED.store(true, Ordering::Release);

        #[cfg(all(windows, not(miri)))]
        {
            let handle = unsafe { win_veh::install_veh() };
            if handle.is_null() {
                TRAP_ARMED.store(false, Ordering::Release);
                *TRAP_STATE.lock() = None;
                return Err(std::io::Error::last_os_error());
            }
            return Ok(Self { veh_handle: handle });
        }

        #[cfg(all(unix, not(miri)))]
        {
            let prev_sigsegv = unsafe { unix_sig::install_sigaction(libc::SIGSEGV)? };
            #[cfg(target_os = "macos")]
            let prev_sigbus = unsafe { unix_sig::install_sigaction(libc::SIGBUS)? };
            return Ok(Self {
                prev_sigsegv,
                #[cfg(target_os = "macos")]
                prev_sigbus,
            });
        }

        #[cfg(miri)]
        {
            Ok(Self {})
        }
    }

    /// 登记某页已走合法写屏障，允许 `EpochRoBarrierTrap` 在只读页写入时放行。
    pub fn authorize_page(&self, page_base: usize) {
        let aligned = align_down(page_base, DEFAULT_PAGE_BYTES);
        if let Some(st) = TRAP_STATE.lock().as_mut() {
            st.authorized_pages.insert(aligned);
        }
    }

    /// 清空当前周期已登记的合法写页集合。
    pub fn clear_authorized_pages(&self) {
        if let Some(st) = TRAP_STATE.lock().as_mut() {
            st.authorized_pages.clear();
        }
    }

    /// 读取并清空累计捕获到的漏写屏障记录。
    pub fn take_violations(&self) -> Vec<BarrierViolationRecord> {
        if let Some(st) = TRAP_STATE.lock().as_mut() {
            std::mem::take(&mut st.violations)
        } else {
            Vec::new()
        }
    }

    /// 读取当前违规记录快照（不清空）。
    pub fn violations(&self) -> Vec<BarrierViolationRecord> {
        if let Some(st) = TRAP_STATE.lock().as_ref() {
            st.violations.clone()
        } else {
            Vec::new()
        }
    }
}

impl Drop for HardwareBarrierTrapGuard {
    fn drop(&mut self) {
        TRAP_ARMED.store(false, Ordering::Release);
        #[cfg(all(windows, not(miri)))]
        unsafe {
            win_veh::remove_veh(self.veh_handle);
        }
        #[cfg(all(unix, not(miri)))]
        unsafe {
            let _ = libc::sigaction(libc::SIGSEGV, &self.prev_sigsegv, std::ptr::null_mut());
            #[cfg(target_os = "macos")]
            let _ = libc::sigaction(libc::SIGBUS, &self.prev_sigbus, std::ptr::null_mut());
        }
        *TRAP_STATE.lock() = None;
    }
}

/// 在硬件异常处理路径中统一判定写故障是否属于 `neovm-valloc` 查漏写屏障范畴。
///
/// 返回 `true` 表示已处理并可恢复执行故障指令；返回 `false` 表示交回 OS 默认异常处理。
#[cfg(not(miri))]
fn handle_write_fault(fault_addr: usize, instruction_ptr: usize) -> bool {
    if !TRAP_ARMED.load(Ordering::Acquire) {
        return false;
    }
    let Some(mut guard) = TRAP_STATE.try_lock() else {
        return false;
    };
    let Some(st) = guard.as_mut() else {
        return false;
    };
    let Some(registry) = st.registry.as_ref() else {
        return false;
    };

    let page_base = align_down(fault_addr, DEFAULT_PAGE_BYTES);

    // 1. 命中的是 `valloc` 数据段内的只读页。
    if let Some((hdr, _, meta)) = registry.lookup_page_meta(fault_addr) {
        let is_dual_view = hdr.rw_view_delta != 0;
        let is_ro_trapped = meta.is_ro_protected();
        if !is_dual_view && !is_ro_trapped {
            // 可能是 quarantine 的 `NoAccess` 违规或其他真实 AV，不吞掉。
            return false;
        }

        // Epoch RO Trap 模式下，若该页已合法登记，则自动放开为可写并放行。
        if !is_dual_view && st.authorized_pages.contains(&page_base) {
            if let Some(ptr) = std::ptr::NonNull::new(page_base as *mut u8) {
                if unsafe {
                    OsVmBackend::new()
                        .protect(ptr, DEFAULT_PAGE_BYTES, PageAccess::ReadWrite)
                }
                .is_ok()
                {
                    meta.set_ro_protected(false);
                    return true;
                }
            }
            return false;
        }

        // 未登记写入（或直接绕过双视图写 RO 视图）—— 命中漏写屏障！
        let kind = if is_dual_view {
            BarrierViolationKind::DualViewRoBypass
        } else {
            BarrierViolationKind::RoTrapUnregisteredWrite
        };
        let record = BarrierViolationRecord {
            fault_addr,
            page_base,
            instruction_ptr,
            owner_kind: Some(meta.owner_kind()),
            owner_index: meta.owner_index(),
            kind,
        };
        st.violations.push(record);

        return match st.policy {
            ViolationPolicy::FailFast => {
                // 不吞异常：让 debugger / CI 直接捕获原始故障现场与调用栈。
                false
            }
            ViolationPolicy::RecordAndRecoverForTest => {
                if let Some(ptr) = std::ptr::NonNull::new(page_base as *mut u8) {
                    unsafe {
                        OsVmBackend::new()
                            .protect(ptr, DEFAULT_PAGE_BYTES, PageAccess::ReadWrite)
                            .is_ok()
                    }
                } else {
                    false
                }
            }
        };
    }

    // 2. 命中的是外部永久映射区（例如 `pdump`）。
    if registry.contains_external_addr(fault_addr) {
        if st.authorized_pages.contains(&page_base) {
            if let Some(ptr) = std::ptr::NonNull::new(page_base as *mut u8) {
                return unsafe {
                    OsVmBackend::new()
                        .protect(ptr, DEFAULT_PAGE_BYTES, PageAccess::ReadWrite)
                        .is_ok()
                };
            }
            return false;
        }
        st.violations.push(BarrierViolationRecord {
            fault_addr,
            page_base,
            instruction_ptr,
            owner_kind: None,
            owner_index: u32::MAX,
            kind: BarrierViolationKind::ExternalRoWrite,
        });
        return match st.policy {
            ViolationPolicy::FailFast => false,
            ViolationPolicy::RecordAndRecoverForTest => {
                if let Some(ptr) = std::ptr::NonNull::new(page_base as *mut u8) {
                    unsafe {
                        OsVmBackend::new()
                            .protect(ptr, DEFAULT_PAGE_BYTES, PageAccess::ReadWrite)
                            .is_ok()
                    }
                } else {
                    false
                }
            }
        };
    }

    false
}

/// 用平台陷阱指令填满已退休的 JIT 代码槽（`jit-poison` 调试模式）。
///
/// - x86 / x86-64：写入 `0xCC`（`INT3` 断点指令，单字节对齐无需处理尾部）；
/// - aarch64：写入 `0xD420_0000`（`BRK #0`）；
/// - 其他架构：填充 `0x00`。
///
/// # Safety
/// `[rw_ptr, rw_ptr + len)` 必须是当前可写的有效内存区间。
pub unsafe fn poison_jit_code_slot(rw_ptr: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe {
        std::ptr::write_bytes(rw_ptr, 0xCC, len);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let brk = 0xD420_0000u32.to_le_bytes();
        let mut off = 0;
        while off + 4 <= len {
            std::ptr::copy_nonoverlapping(brk.as_ptr(), rw_ptr.add(off), 4);
            off += 4;
        }
        if off < len {
            std::ptr::write_bytes(rw_ptr.add(off), 0, len - off);
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    unsafe {
        std::ptr::write_bytes(rw_ptr, 0, len);
    }
}

#[cfg(all(windows, not(miri)))]
mod win_veh {
    use super::handle_write_fault;
    use std::ffi::c_void;

    const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
    const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

    #[repr(C)]
    struct ExceptionRecord {
        exception_code: u32,
        exception_flags: u32,
        exception_record: *mut ExceptionRecord,
        exception_address: *mut c_void,
        number_parameters: u32,
        exception_information: [usize; 15],
    }

    #[repr(C)]
    struct ExceptionPointers {
        exception_record: *mut ExceptionRecord,
        context_record: *mut c_void,
    }

    type VectoredHandler = unsafe extern "system" fn(*mut ExceptionPointers) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AddVectoredExceptionHandler(first: u32, handler: VectoredHandler) -> *mut c_void;
        fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32;
    }

    unsafe extern "system" fn veh_handler(info: *mut ExceptionPointers) -> i32 {
        if info.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let rec = unsafe { (*info).exception_record };
        if rec.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let code = unsafe { (*rec).exception_code };
        let nparams = unsafe { (*rec).number_parameters };
        // `exception_information[0] == 1` 表示写访问违例，`[1]` 为故障虚拟地址。
        if code == EXCEPTION_ACCESS_VIOLATION && nparams >= 2 {
            let access_type = unsafe { (*rec).exception_information[0] };
            let fault_addr = unsafe { (*rec).exception_information[1] };
            let ip = unsafe { (*rec).exception_address as usize };
            if access_type == 1 && handle_write_fault(fault_addr, ip) {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        EXCEPTION_CONTINUE_SEARCH
    }

    pub unsafe fn install_veh() -> *mut c_void {
        unsafe { AddVectoredExceptionHandler(1, veh_handler) }
    }

    pub unsafe fn remove_veh(handle: *mut c_void) {
        if !handle.is_null() {
            unsafe { RemoveVectoredExceptionHandler(handle) };
        }
    }
}

#[cfg(all(unix, not(miri)))]
mod unix_sig {
    use super::handle_write_fault;
    use std::ffi::c_void;
    use std::io;

    unsafe extern "C" fn sigsegv_handler(
        _sig: libc::c_int,
        info: *mut libc::siginfo_t,
        _ucontext: *mut c_void,
    ) {
        if !info.is_null() {
            let fault_addr = unsafe { (*info).si_addr() as usize };
            if handle_write_fault(fault_addr, 0) {
                return;
            }
        }
        // 未能由调试堆吸收的真实段错误：恢复默认处理并重新触发。
        unsafe {
            libc::signal(libc::SIGSEGV, libc::SIG_DFL);
            libc::raise(libc::SIGSEGV);
        }
    }

    pub unsafe fn install_sigaction(sig: libc::c_int) -> io::Result<libc::sigaction> {
        let mut new_act: libc::sigaction = unsafe { std::mem::zeroed() };
        new_act.sa_sigaction = sigsegv_handler as *const () as usize;
        new_act.sa_flags = libc::SA_SIGINFO;
        unsafe { libc::sigemptyset(&mut new_act.sa_mask) };
        let mut old_act: libc::sigaction = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::sigaction(sig, &new_act, &mut old_act) };
        if rc != 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(old_act)
        }
    }
}
