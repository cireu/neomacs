//! 跨平台 OS 虚拟内存原语抽象（`OsVmBackend`）。
//!
//! 同时一等公民支持：
//! - **Windows**：`VirtualAlloc` / `VirtualFree(MEM_DECOMMIT|MEM_RELEASE)` / `VirtualProtect` /
//!   `CreateFileMappingW` + `MapViewOfFileEx` 双视图映射；
//! - **\*nix（Linux / macOS / BSD）**：`mmap(MAP_PRIVATE|MAP_ANON|MAP_NORESERVE)` + 前后裁齐 `munmap` /
//!   `mprotect` / `madvise(MADV_DONTNEED|MADV_FREE_REUSABLE|MADV_HUGEPAGE|MADV_POPULATE_WRITE)` /
//!   `memfd_create` 或 `shm_open` 双视图映射 / macOS `MAP_JIT`；
//! - **Miri / 测试回退**：基于标准库全局分配器的纯内存回退实现。

use std::io;
use std::ptr::NonNull;

/// 页级访问权限模型（统一映射至 Windows `PAGE_*` 与 \*nix `PROT_*`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PageAccess {
    /// 保留虚拟地址，不可访问、不占物理页也不计 Commit。
    NoAccess,
    /// 只读数据页（用于 `pdump` 与查漏写屏障调试堆的 RO 陷阱 / RO 视图）。
    ReadOnly,
    /// 普通读写数据页。
    ReadWrite,
    /// 只读可执行代码页（W^X 封页态）。
    ReadExecute,
    /// macOS `MAP_JIT` 专用（运行期经 `pthread_jit_write_protect_np` 切换）。
    ReadWriteExecuteJit,
}

/// 操作系统底层页状态查询结果（用于单测验证与运行期诊断）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OsPageResidency {
    /// 虚拟地址已保留但未提交（Windows `MEM_RESERVE` / \*nix `PROT_NONE`）。
    ReservedDecommitted,
    /// 已提交且可按相应权限访问（Windows `MEM_COMMIT`）。
    Committed,
    /// 未映射或平台未提供精确探测。
    Unknown,
}

/// 一次对齐虚拟地址段保留的句柄。
///
/// 兼顾两类 OS 的核心差异：
/// - **\*nix `mmap`**：可对过量映射的前导/尾随未对齐碎片当场 `munmap` 裁齐，因此
///   `raw_base == aligned_base` 且 `raw_len == aligned_len`；
/// - **Windows `VirtualAlloc`**：`MEM_RELEASE` 必须传入整段最初的 `raw_base`，不能部分释放，
///   因此保留原始 `(raw_base, raw_len)` 并在 `release` 时整段归还。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmReservation {
    /// 向 OS 申请到的原始起始地址（Windows `MEM_RELEASE` 必须使用该值）。
    pub raw_base: NonNull<u8>,
    /// 向 OS 申请到的原始总长度（字节）。
    pub raw_len: usize,
    /// 对齐裁剪后供上层使用的有效起始地址（满足请求对齐）。
    pub aligned_base: NonNull<u8>,
    /// 有效可用长度（字节）。
    pub aligned_len: usize,
    /// 是否按可执行域（含 macOS `MAP_JIT`）保留。
    pub executable: bool,
}

// SAFETY: `VmReservation` 仅描述进程地址空间中的一段裸虚拟地址区间，同步由上层管理器保证。
unsafe impl Send for VmReservation {}
unsafe impl Sync for VmReservation {}

impl VmReservation {
    #[inline]
    pub fn base_addr(&self) -> usize {
        self.aligned_base.as_ptr() as usize
    }

    #[inline]
    pub fn end_addr(&self) -> usize {
        self.base_addr() + self.aligned_len
    }
}

/// 同一批物理页的双虚拟视图映射句柄。
///
/// 统一支撑两类核心场景：
/// - **域 3（JIT 模式 B）**：`primary = ReadExecute`（执行视图）+ `secondary = ReadWrite`（后台写入视图）；
/// - **调试堆（双视图强制写屏障）**：`primary = ReadOnly`（对外暴露的只读视图）+ `secondary = ReadWrite`（仅屏障可写的特权视图）。
#[derive(Debug)]
pub struct DualViewMapping {
    /// 主视图基址（JIT 的 RX 视图，或调试堆对外暴露的 RO 视图），满足请求对齐。
    pub primary_base: NonNull<u8>,
    /// 副视图基址（始终为 RW 写入视图），与主视图共享完全相同的底层物理页。
    pub secondary_rw_base: NonNull<u8>,
    /// 映射总长度（字节）。
    pub len: usize,
    /// 主视图访问权限。
    pub primary_access: PageAccess,
    /// 平台底层句柄（Windows `HANDLE` 或 \*nix `fd`，释放时关闭）。
    #[cfg(windows)]
    section_handle: isize,
    #[cfg(unix)]
    backing_fd: i32,
}

// SAFETY: 映射生命周期由拥有者显式管理，双视图指针可跨线程共享。
unsafe impl Send for DualViewMapping {}
unsafe impl Sync for DualViewMapping {}

impl DualViewMapping {
    /// 副写入视图相对主视图的有符号字节偏移：`rw_ptr = primary_ptr.wrapping_byte_offset(delta)`。
    #[inline]
    pub fn rw_view_delta(&self) -> isize {
        (self.secondary_rw_base.as_ptr() as isize)
            .wrapping_sub(self.primary_base.as_ptr() as isize)
    }

    /// 将落在主视图中的地址转换为对应的 RW 写入视图地址。
    #[inline]
    pub fn primary_to_rw(&self, primary_addr: usize) -> Option<NonNull<u8>> {
        let base = self.primary_base.as_ptr() as usize;
        if primary_addr < base || primary_addr >= base + self.len {
            return None;
        }
        let offset = primary_addr - base;
        // SAFETY: offset < self.len，落在已映射的副视图范围内。
        Some(unsafe { NonNull::new_unchecked(self.secondary_rw_base.as_ptr().add(offset)) })
    }
}

/// 跨平台只读文件内存映射句柄（Windows `CreateFileMappingW(PAGE_READONLY)` +
/// `MapViewOfFileEx(FILE_MAP_READ)` / \*nix `mmap(PROT_READ, MAP_PRIVATE)`）。
///
/// 用于大型不可变磁盘只读资产（如 10–30 MiB CJK `.ttf`/`.otf`/`.ttc` 字体文件）：
/// - 计入 OS `MEM_MAPPED RO`，**0 字节 `MEM_PRIVATE` Commit**，不消耗页文件额度；
/// - 由内核按需缺页换入实际访问的表页（通常仅几百 KiB～数 MiB），OS 内存紧张时可直接丢弃干净页；
/// - `Drop` 时自动 `UnmapViewOfFile` / `munmap` 归还地址空间与内核段引用。
#[derive(Debug)]
pub struct ReadOnlyFileMapping {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: 映射视图只读且生命周期由本句柄唯一拥有，跨线程只读共享安全。
unsafe impl Send for ReadOnlyFileMapping {}
unsafe impl Sync for ReadOnlyFileMapping {}

impl ReadOnlyFileMapping {
    /// 将已打开只读文件的前 `len` 字节映射为只读共享视图。
    ///
    /// # Safety / 调用契约
    /// 调用方应确保目标文件为只读不可变资产（例如系统/用户安装字体目录），避免并发截断导致页错误。
    pub fn map_file(file: &std::fs::File, len: usize) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot map empty file",
            ));
        }
        map_readonly_file_impl(file, len)
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: 映射成功保证了 `[ptr, ptr + len)` 在 Drop 前有效且只读。
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for ReadOnlyFileMapping {
    fn drop(&mut self) {
        unmap_readonly_file_impl(self.ptr, self.len);
    }
}

#[cfg(all(windows, not(miri)))]
fn map_readonly_file_impl(file: &std::fs::File, len: usize) -> io::Result<ReadOnlyFileMapping> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_READ, MapViewOfFileEx, PAGE_READONLY,
    };

    let handle = file.as_raw_handle() as HANDLE;
    // SAFETY: 传入有效只读文件句柄，dwMaximumSizeHigh/Low 均为 0 表示映射当前完整文件大小。
    let section = unsafe {
        CreateFileMappingW(
            handle,
            std::ptr::null(),
            PAGE_READONLY,
            0,
            0,
            std::ptr::null(),
        )
    };
    if section.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `section` 有效且只读，映射前 `len` 字节并立即关闭 section 句柄（视图本身持有内核引用）。
    let view = unsafe { MapViewOfFileEx(section, FILE_MAP_READ, 0, 0, len, std::ptr::null()) };
    unsafe { CloseHandle(section) };
    let ptr = NonNull::new(view.Value.cast::<u8>()).ok_or_else(io::Error::last_os_error)?;
    Ok(ReadOnlyFileMapping { ptr, len })
}

#[cfg(all(windows, not(miri)))]
fn unmap_readonly_file_impl(ptr: NonNull<u8>, _len: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
    // SAFETY: `ptr` 由 `MapViewOfFileEx` 返回且仅释放一次。
    unsafe {
        let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: ptr.as_ptr().cast(),
        });
    }
}

#[cfg(all(unix, not(miri)))]
fn map_readonly_file_impl(file: &std::fs::File, len: usize) -> io::Result<ReadOnlyFileMapping> {
    use std::os::unix::io::AsRawFd;
    // SAFETY: `file.as_raw_fd()` 为有效打开的文件描述符，只读私有映射不修改磁盘文件。
    let raw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(io::Error::last_os_error)?;
    Ok(ReadOnlyFileMapping { ptr, len })
}

#[cfg(all(unix, not(miri)))]
fn unmap_readonly_file_impl(ptr: NonNull<u8>, len: usize) {
    // SAFETY: `(ptr, len)` 由 `mmap` 返回且仅释放一次。
    unsafe {
        let _ = libc::munmap(ptr.as_ptr().cast(), len);
    }
}

#[cfg(any(miri, not(any(windows, unix))))]
fn map_readonly_file_impl(_file: &std::fs::File, _len: usize) -> io::Result<ReadOnlyFileMapping> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "readonly file mapping unsupported on this target",
    ))
}

#[cfg(any(miri, not(any(windows, unix))))]
fn unmap_readonly_file_impl(_ptr: NonNull<u8>, _len: usize) {}

/// 跨平台虚拟内存后端 trait。
///
/// 刻意对齐 Windows `VirtualAlloc` 与 \*nix `mmap`/`mprotect`/`madvise` 两大原语族，
/// 并支持 Miri / 单元测试通过纯内存回退实现复用全部上层状态机。
pub trait VmBackend: Send + Sync {
    /// 操作系统物理页大小（通常 4 KiB 或 Apple Silicon 16 KiB）。
    fn os_page_size(&self) -> usize;

    /// 操作系统映射分配粒度（Windows 64 KiB，\*nix 等于 `os_page_size()`）。
    fn allocation_granularity(&self) -> usize {
        self.os_page_size()
    }

    /// 保留一段 `align` 对齐的虚拟地址区间（初始 `NoAccess`，零物理内存与零 Commit）。
    fn reserve_aligned(
        &self,
        bytes: usize,
        align: usize,
        executable: bool,
    ) -> io::Result<VmReservation>;

    /// 提交指定子区间并赋予访问权限（Windows `MEM_COMMIT` / \*nix `mprotect`）。
    ///
    /// # Safety
    /// `[ptr, ptr + bytes)` 必须落在已通过本后端保留的区间内，且按 OS 页大小对齐。
    unsafe fn commit(&self, ptr: NonNull<u8>, bytes: usize, access: PageAccess) -> io::Result<()>;

    /// 归还指定子区间的物理页与 Commit（Windows `MEM_DECOMMIT` / \*nix `madvise + PROT_NONE`）。
    ///
    /// 归还后该区间恢复为不可访问态；上层调用方必须先确保已跨过全部并发读者宽限期。
    ///
    /// # Safety
    /// `[ptr, ptr + bytes)` 必须落在已保留区间内、按页对齐且当前无任何并发读写者访问。
    unsafe fn decommit(&self, ptr: NonNull<u8>, bytes: usize) -> io::Result<()>;

    /// 修改已提交区间的页访问权限（Windows `VirtualProtect` / \*nix `mprotect`）。
    ///
    /// # Safety
    /// `[ptr, ptr + bytes)` 必须已提交并按页对齐。
    unsafe fn protect(&self, ptr: NonNull<u8>, bytes: usize, access: PageAccess) -> io::Result<()>;

    /// 释放整段保留区（Windows `MEM_RELEASE` / \*nix `munmap`）。
    ///
    /// # Safety
    /// `reservation` 必须由本后端创建且仅释放一次。
    unsafe fn release(&self, reservation: VmReservation) -> io::Result<()>;

    /// 创建共享同一批底层物理页的双虚拟视图（JIT `RX+RW` 或调试堆 `RO+RW`）。
    fn map_dual_view(
        &self,
        bytes: usize,
        align: usize,
        primary_access: PageAccess,
    ) -> io::Result<DualViewMapping>;

    /// 释放双虚拟视图映射及其底层 section/memfd。
    ///
    /// # Safety
    /// `mapping` 必须由本后端创建且调用后不再有活跃指针引用其两个视图。
    unsafe fn unmap_dual_view(&self, mapping: DualViewMapping) -> io::Result<()>;

    /// 可选预热（如 Linux `MADV_POPULATE_WRITE`），默认空操作。
    ///
    /// # Safety
    /// `[ptr, ptr + bytes)` 必须已提交且可写。
    unsafe fn prefault(&self, _ptr: NonNull<u8>, _bytes: usize) {}

    /// 可选透明大页建议（Linux `MADV_HUGEPAGE`），默认空操作。
    ///
    /// # Safety
    /// `[ptr, ptr + bytes)` 必须落在已映射区间内。
    unsafe fn advise_hugepage(&self, _ptr: NonNull<u8>, _bytes: usize) {}

    /// 写入机器码后刷新指令缓存（Windows `FlushInstructionCache` / ARM64 icache 失效）。
    ///
    /// # Safety
    /// `[ptr, ptr + bytes)` 必须是有效代码映射范围。
    unsafe fn flush_icache(&self, ptr: NonNull<u8>, bytes: usize);

    /// 查询某页当前的 OS 驻留/提交状态（用于单测与诊断）。
    ///
    /// # Safety
    /// `ptr` 必须落在由本后端管理的地址空间内。
    unsafe fn query_residency(&self, _ptr: NonNull<u8>) -> OsPageResidency {
        OsPageResidency::Unknown
    }
}

/// 向上对齐至 2 的幂。
#[inline]
pub const fn align_up(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

/// 向下对齐至 2 的幂。
#[inline]
pub const fn align_down(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    value & !(align - 1)
}

/// 默认操作系统虚拟内存后端。
#[derive(Clone, Copy, Debug, Default)]
pub struct OsVmBackend;

impl OsVmBackend {
    pub const fn new() -> Self {
        Self
    }
}

// ============================================================================
// Windows 实现（VirtualAlloc / VirtualFree / VirtualProtect / CreateFileMappingW）
// ============================================================================

#[cfg(all(windows, not(miri)))]
mod platform {
    use super::*;
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_EXECUTE, FILE_MAP_READ, FILE_MAP_WRITE, MEM_COMMIT,
        MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFileEx, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, UnmapViewOfFile,
        VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    #[inline]
    fn to_win_protect(access: PageAccess) -> PAGE_PROTECTION_FLAGS {
        match access {
            PageAccess::NoAccess => PAGE_NOACCESS,
            PageAccess::ReadOnly => PAGE_READONLY,
            PageAccess::ReadWrite => PAGE_READWRITE,
            PageAccess::ReadExecute => PAGE_EXECUTE_READ,
            PageAccess::ReadWriteExecuteJit => PAGE_EXECUTE_READWRITE,
        }
    }

    impl VmBackend for OsVmBackend {
        fn os_page_size(&self) -> usize {
            4096
        }

        fn allocation_granularity(&self) -> usize {
            64 * 1024
        }

        fn reserve_aligned(
            &self,
            bytes: usize,
            align: usize,
            executable: bool,
        ) -> io::Result<VmReservation> {
            if bytes == 0 || !align.is_power_of_two() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid reserve bytes or alignment",
                ));
            }
            let gran = self.allocation_granularity();
            let eff_align = align.max(gran);
            let aligned_len = align_up(bytes, gran);

            // Windows `VirtualAlloc` 天然保证 64 KiB 对齐；若请求更大对齐（如 64 MiB 段头），
            // 通过过量保留 `aligned_len + eff_align` 在段内裁出严格对齐子区，释放时统一归还 raw_base。
            let raw_len = if eff_align <= gran {
                aligned_len
            } else {
                aligned_len
                    .checked_add(eff_align)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "size overflow"))?
            };

            // SAFETY: `lpAddress = null` 表示由内核选择空闲虚拟地址，仅 MEM_RESERVE 不占物理页。
            let raw = unsafe { VirtualAlloc(std::ptr::null(), raw_len, MEM_RESERVE, PAGE_NOACCESS) };
            let raw_base = NonNull::new(raw.cast::<u8>()).ok_or_else(io::Error::last_os_error)?;
            let aligned_addr = align_up(raw_base.as_ptr() as usize, eff_align);
            debug_assert!(aligned_addr + aligned_len <= raw_base.as_ptr() as usize + raw_len);
            let aligned_base = NonNull::new(aligned_addr as *mut u8).expect("aligned addr non-null");

            Ok(VmReservation {
                raw_base,
                raw_len,
                aligned_base,
                aligned_len,
                executable,
            })
        }

        unsafe fn commit(
            &self,
            ptr: NonNull<u8>,
            bytes: usize,
            access: PageAccess,
        ) -> io::Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            let prot = to_win_protect(access);
            // SAFETY: 由调用方保证范围处于已保留区间内。
            let res = unsafe { VirtualAlloc(ptr.as_ptr().cast::<c_void>(), bytes, MEM_COMMIT, prot) };
            if res.is_null() {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        unsafe fn decommit(&self, ptr: NonNull<u8>, bytes: usize) -> io::Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: 由调用方保证无并发读者；MEM_DECOMMIT 立即归还 Commit 与物理页。
            let ok = unsafe { VirtualFree(ptr.as_ptr().cast::<c_void>(), bytes, MEM_DECOMMIT) };
            if ok == 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        unsafe fn protect(
            &self,
            ptr: NonNull<u8>,
            bytes: usize,
            access: PageAccess,
        ) -> io::Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            let mut old_prot: PAGE_PROTECTION_FLAGS = 0;
            // SAFETY: 由调用方保证区间已提交。
            let ok = unsafe {
                VirtualProtect(
                    ptr.as_ptr().cast::<c_void>(),
                    bytes,
                    to_win_protect(access),
                    &mut old_prot,
                )
            };
            if ok == 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        unsafe fn release(&self, reservation: VmReservation) -> io::Result<()> {
            // SAFETY: Windows MEM_RELEASE 必须传入 raw_base 且 dwSize = 0。
            let ok = unsafe {
                VirtualFree(
                    reservation.raw_base.as_ptr().cast::<c_void>(),
                    0,
                    MEM_RELEASE,
                )
            };
            if ok == 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        fn map_dual_view(
            &self,
            bytes: usize,
            align: usize,
            primary_access: PageAccess,
        ) -> io::Result<DualViewMapping> {
            if bytes == 0 || !align.is_power_of_two() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid dual-view bytes or alignment",
                ));
            }
            let gran = self.allocation_granularity();
            let eff_align = align.max(gran);
            let len = align_up(bytes, gran);

            let (section_prot, primary_map_access, post_protect_ro) = match primary_access {
                PageAccess::ReadOnly => (
                    PAGE_READWRITE,
                    FILE_MAP_READ | FILE_MAP_WRITE,
                    true,
                ),
                PageAccess::ReadExecute | PageAccess::ReadWriteExecuteJit => (
                    PAGE_EXECUTE_READWRITE,
                    FILE_MAP_READ | FILE_MAP_EXECUTE,
                    false,
                ),
                PageAccess::ReadWrite => (PAGE_READWRITE, FILE_MAP_READ | FILE_MAP_WRITE, false),
                PageAccess::NoAccess => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "dual-view primary cannot be NoAccess",
                    ));
                }
            };

            let len_u64 = len as u64;
            let size_high = (len_u64 >> 32) as u32;
            let size_low = (len_u64 & 0xffff_ffff) as u32;

            // SAFETY: 匿名分页文件支撑 section，不落盘，支持按不同权限多次 MapViewOfFileEx。
            let section: HANDLE = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    section_prot,
                    size_high,
                    size_low,
                    std::ptr::null(),
                )
            };
            if section.is_null() {
                return Err(io::Error::last_os_error());
            }

            // 为主视图寻找满足 `eff_align` 对齐的空闲基址（仿 GNU Emacs pdumper.c 重试策略）。
            let primary_base = match map_aligned_view_w32(section, primary_map_access, len, eff_align)
            {
                Ok(ptr) => ptr,
                Err(err) => {
                    unsafe { CloseHandle(section) };
                    return Err(err);
                }
            };
            if post_protect_ro {
                // 立即将主视图硬件锁为 PAGE_READONLY（任何绕过 RW 视图的裸写立崩），
                // 同时保留在单测自检 VEH 处理器中临时恢复权限以验证硬件拦截的能力。
                if let Err(err) = unsafe { self.protect(primary_base, len, PageAccess::ReadOnly) } {
                    unsafe {
                        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                            Value: primary_base.as_ptr().cast::<c_void>(),
                        });
                        CloseHandle(section);
                    }
                    return Err(err);
                }
            }

            // 副视图用于特权写入（RW），同样可按 `eff_align` 或 64 KiB 对齐映射。
            let secondary_rw_base =
                match map_aligned_view_w32(section, FILE_MAP_READ | FILE_MAP_WRITE, len, gran) {
                    Ok(ptr) => ptr,
                    Err(err) => {
                        unsafe {
                            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                                Value: primary_base.as_ptr().cast::<c_void>(),
                            });
                            CloseHandle(section);
                        }
                        return Err(err);
                    }
                };

            Ok(DualViewMapping {
                primary_base,
                secondary_rw_base,
                len,
                primary_access,
                section_handle: section as isize,
            })
        }

        unsafe fn unmap_dual_view(&self, mapping: DualViewMapping) -> io::Result<()> {
            // SAFETY: 按创建时的两个基址分别解除映射并关闭 section 句柄。
            let ok1 = unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: mapping.primary_base.as_ptr().cast::<c_void>(),
                })
            };
            let ok2 = unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: mapping.secondary_rw_base.as_ptr().cast::<c_void>(),
                })
            };
            let ok3 = unsafe { CloseHandle(mapping.section_handle as HANDLE) };
            if ok1 == 0 || ok2 == 0 || ok3 == 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        unsafe fn flush_icache(&self, ptr: NonNull<u8>, bytes: usize) {
            if bytes == 0 {
                return;
            }
            // SAFETY: 刷新当前进程指令缓存。
            unsafe {
                FlushInstructionCache(GetCurrentProcess(), ptr.as_ptr().cast::<c_void>(), bytes);
            }
        }

        unsafe fn query_residency(&self, ptr: NonNull<u8>) -> OsPageResidency {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let queried = unsafe {
                VirtualQuery(
                    ptr.as_ptr().cast::<c_void>(),
                    &mut info,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if queried == 0 {
                return OsPageResidency::Unknown;
            }
            if info.State == MEM_COMMIT {
                OsPageResidency::Committed
            } else if info.State == MEM_RESERVE {
                OsPageResidency::ReservedDecommitted
            } else {
                OsPageResidency::Unknown
            }
        }
    }

    fn map_aligned_view_w32(
        section: HANDLE,
        access: u32,
        len: usize,
        align: usize,
    ) -> io::Result<NonNull<u8>> {
        let gran = 64 * 1024;
        if align <= gran {
            let view = unsafe { MapViewOfFileEx(section, access, 0, 0, len, std::ptr::null()) };
            return NonNull::new(view.Value.cast::<u8>()).ok_or_else(io::Error::last_os_error);
        }

        // 需要大于 64 KiB 的强对齐（例如 64 MiB 段头双视图）：
        // 探测一块过量虚拟空间找到对齐基址，释放占位后立即映射到该基址，冲突则重试。
        const MAX_RETRIES: usize = 16;
        let probe_len = len
            .checked_add(align)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "dual-view align overflow"))?;
        for _ in 0..MAX_RETRIES {
            let probe =
                unsafe { VirtualAlloc(std::ptr::null(), probe_len, MEM_RESERVE, PAGE_NOACCESS) };
            if probe.is_null() {
                return Err(io::Error::last_os_error());
            }
            let target_addr = align_up(probe as usize, align);
            unsafe { VirtualFree(probe, 0, MEM_RELEASE) };

            let view = unsafe {
                MapViewOfFileEx(section, access, 0, 0, len, target_addr as *const c_void)
            };
            if let Some(ptr) = NonNull::new(view.Value.cast::<u8>()) {
                debug_assert_eq!(ptr.as_ptr() as usize % align, 0);
                return Ok(ptr);
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AddrInUse,
            "failed to map aligned Windows dual view after retries",
        ))
    }
}

// ============================================================================
// *nix 实现（Linux / macOS / BSD：mmap / mprotect / madvise / memfd_create）
// ============================================================================

#[cfg(all(unix, not(miri)))]
mod platform {
    use super::*;
    use std::ffi::c_void;
    use std::sync::OnceLock;

    #[inline]
    fn to_unix_prot(access: PageAccess) -> i32 {
        match access {
            PageAccess::NoAccess => libc::PROT_NONE,
            PageAccess::ReadOnly => libc::PROT_READ,
            PageAccess::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
            PageAccess::ReadExecute => libc::PROT_READ | libc::PROT_EXEC,
            PageAccess::ReadWriteExecuteJit => {
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
            }
        }
    }

    fn cached_page_size() -> usize {
        static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
        *PAGE_SIZE.get_or_init(|| {
            // SAFETY: sysconf 无前置不变量。
            let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if sz > 0 { sz as usize } else { 4096 }
        })
    }

    impl VmBackend for OsVmBackend {
        fn os_page_size(&self) -> usize {
            cached_page_size()
        }

        fn reserve_aligned(
            &self,
            bytes: usize,
            align: usize,
            executable: bool,
        ) -> io::Result<VmReservation> {
            if bytes == 0 || !align.is_power_of_two() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid reserve bytes or alignment",
                ));
            }
            let page = self.os_page_size();
            let eff_align = align.max(page);
            let aligned_len = align_up(bytes, page);

            let mut flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
            #[cfg(any(target_os = "linux", target_os = "android"))]
            {
                flags |= libc::MAP_NORESERVE;
            }
            #[cfg(target_os = "macos")]
            let prot = if executable {
                flags |= libc::MAP_JIT;
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
            } else {
                libc::PROT_NONE
            };
            #[cfg(not(target_os = "macos"))]
            let prot = {
                let _ = executable;
                libc::PROT_NONE
            };

            let over_len = if eff_align <= page {
                aligned_len
            } else {
                aligned_len
                    .checked_add(eff_align)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "size overflow"))?
            };

            // SAFETY: 匿名 PROT_NONE 映射不占物理页。
            let raw = unsafe { libc::mmap(std::ptr::null_mut(), over_len, prot, flags, -1, 0) };
            if raw == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }

            let raw_addr = raw as usize;
            let aligned_addr = align_up(raw_addr, eff_align);
            let prefix_len = aligned_addr - raw_addr;
            let suffix_addr = aligned_addr + aligned_len;
            let suffix_len = (raw_addr + over_len) - suffix_addr;

            // *nix `munmap` 支持按页精确裁掉前后多余碎片，不浪费虚拟地址空间。
            if prefix_len > 0 {
                unsafe {
                    libc::munmap(raw, prefix_len);
                }
            }
            if suffix_len > 0 {
                unsafe {
                    libc::munmap(suffix_addr as *mut c_void, suffix_len);
                }
            }

            let aligned_base = NonNull::new(aligned_addr as *mut u8).expect("aligned mmap non-null");
            Ok(VmReservation {
                raw_base: aligned_base,
                raw_len: aligned_len,
                aligned_base,
                aligned_len,
                executable,
            })
        }

        unsafe fn commit(
            &self,
            ptr: NonNull<u8>,
            bytes: usize,
            access: PageAccess,
        ) -> io::Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            #[cfg(target_os = "macos")]
            if access == PageAccess::ReadWriteExecuteJit {
                return Ok(());
            }
            // SAFETY: 由调用方保证页对齐且落在已映射区间内。
            let rc = unsafe { libc::mprotect(ptr.as_ptr().cast::<c_void>(), bytes, to_unix_prot(access)) };
            if rc != 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        unsafe fn decommit(&self, ptr: NonNull<u8>, bytes: usize) -> io::Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            let p = ptr.as_ptr().cast::<c_void>();
            // 先归还物理页，再置 PROT_NONE，保持与 Windows `MEM_DECOMMIT` 一致的 fail-fast 语义。
            #[cfg(target_os = "macos")]
            let adv = libc::MADV_FREE_REUSABLE;
            #[cfg(not(target_os = "macos"))]
            let adv = libc::MADV_DONTNEED;

            // SAFETY: 由调用方保证无活跃读者。
            let rc1 = unsafe { libc::madvise(p, bytes, adv) };
            let rc2 = unsafe { libc::mprotect(p, bytes, libc::PROT_NONE) };
            if rc1 != 0 || rc2 != 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        unsafe fn protect(
            &self,
            ptr: NonNull<u8>,
            bytes: usize,
            access: PageAccess,
        ) -> io::Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: 由调用方保证区间已提交。
            let rc = unsafe { libc::mprotect(ptr.as_ptr().cast::<c_void>(), bytes, to_unix_prot(access)) };
            if rc != 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        unsafe fn release(&self, reservation: VmReservation) -> io::Result<()> {
            // SAFETY: 释放裁剪后的整段映射。
            let rc = unsafe {
                libc::munmap(
                    reservation.aligned_base.as_ptr().cast::<c_void>(),
                    reservation.aligned_len,
                )
            };
            if rc != 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        fn map_dual_view(
            &self,
            bytes: usize,
            align: usize,
            primary_access: PageAccess,
        ) -> io::Result<DualViewMapping> {
            if bytes == 0 || !align.is_power_of_two() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid dual-view bytes or alignment",
                ));
            }
            let page = self.os_page_size();
            let eff_align = align.max(page);
            let len = align_up(bytes, page);

            let fd = create_anonymous_shm_fd(len)?;
            // 1. 先用 reserve_aligned 精确拿到对齐虚拟区间，再用 MAP_FIXED 原子覆写为主视图。
            let primary_resv = match self.reserve_aligned(len, eff_align, false) {
                Ok(r) => r,
                Err(err) => {
                    unsafe { libc::close(fd) };
                    return Err(err);
                }
            };
            let primary_raw = unsafe {
                libc::mmap(
                    primary_resv.aligned_base.as_ptr().cast::<c_void>(),
                    len,
                    to_unix_prot(primary_access),
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    fd,
                    0,
                )
            };
            if primary_raw == libc::MAP_FAILED {
                let err = io::Error::last_os_error();
                let _ = unsafe { self.release(primary_resv) };
                unsafe { libc::close(fd) };
                return Err(err);
            }

            // 2. 映射副 RW 写入视图（与主视图共享同一 fd 的底层物理页）。
            let secondary_raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            };
            if secondary_raw == libc::MAP_FAILED {
                let err = io::Error::last_os_error();
                unsafe {
                    libc::munmap(primary_raw, len);
                    libc::close(fd);
                }
                return Err(err);
            }

            Ok(DualViewMapping {
                primary_base: NonNull::new(primary_raw.cast::<u8>()).expect("primary non-null"),
                secondary_rw_base: NonNull::new(secondary_raw.cast::<u8>())
                    .expect("secondary non-null"),
                len,
                primary_access,
                backing_fd: fd,
            })
        }

        unsafe fn unmap_dual_view(&self, mapping: DualViewMapping) -> io::Result<()> {
            let rc1 = unsafe { libc::munmap(mapping.primary_base.as_ptr().cast::<c_void>(), mapping.len) };
            let rc2 = unsafe {
                libc::munmap(
                    mapping.secondary_rw_base.as_ptr().cast::<c_void>(),
                    mapping.len,
                )
            };
            let rc3 = unsafe { libc::close(mapping.backing_fd) };
            if rc1 != 0 || rc2 != 0 || rc3 != 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        unsafe fn prefault(&self, ptr: NonNull<u8>, bytes: usize) {
            #[cfg(target_os = "linux")]
            {
                // Linux 5.14+ MADV_POPULATE_WRITE = 23；旧内核会返回 EINVAL，忽略即可。
                const MADV_POPULATE_WRITE: i32 = 23;
                unsafe {
                    libc::madvise(ptr.as_ptr().cast::<c_void>(), bytes, MADV_POPULATE_WRITE);
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (ptr, bytes);
            }
        }

        unsafe fn advise_hugepage(&self, ptr: NonNull<u8>, bytes: usize) {
            #[cfg(target_os = "linux")]
            unsafe {
                libc::madvise(ptr.as_ptr().cast::<c_void>(), bytes, libc::MADV_HUGEPAGE);
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (ptr, bytes);
            }
        }

        unsafe fn flush_icache(&self, ptr: NonNull<u8>, bytes: usize) {
            #[cfg(target_os = "macos")]
            {
                unsafe extern "C" {
                    fn sys_icache_invalidate(start: *mut c_void, len: usize);
                }
                unsafe { sys_icache_invalidate(ptr.as_ptr().cast::<c_void>(), bytes) };
            }
            #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
            {
                unsafe extern "C" {
                    fn __clear_cache(start: *mut c_void, end: *mut c_void);
                }
                unsafe {
                    let start = ptr.as_ptr().cast::<c_void>();
                    let end = ptr.as_ptr().add(bytes).cast::<c_void>();
                    __clear_cache(start, end);
                }
            }
            #[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
            {
                let _ = (ptr, bytes);
            }
        }
    }

    fn create_anonymous_shm_fd(len: usize) -> io::Result<i32> {
        #[cfg(target_os = "linux")]
        {
            let name = c"neovm-valloc-dual";
            // SAFETY: memfd_create 创建无磁盘路径的匿名内存 fd。
            let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            if unsafe { libc::ftruncate(fd, len as libc::off_t) } != 0 {
                let err = io::Error::last_os_error();
                unsafe { libc::close(fd) };
                return Err(err);
            }
            return Ok(fd);
        }

        #[cfg(not(target_os = "linux"))]
        {
            use std::ffi::CString;
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(1);
            let pid = std::process::id();
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let cname = CString::new(format!("/neovm-valloc-{pid}-{id}")).unwrap();
            let fd = unsafe {
                libc::shm_open(
                    cname.as_ptr(),
                    libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                    0o600,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            unsafe { libc::shm_unlink(cname.as_ptr()) };
            if unsafe { libc::ftruncate(fd, len as libc::off_t) } != 0 {
                let err = io::Error::last_os_error();
                unsafe { libc::close(fd) };
                return Err(err);
            }
            Ok(fd)
        }
    }
}

// ============================================================================
// Miri / 纯内存回退实现（仅用于模型检验与无 OS 原语环境）
// ============================================================================

/// 纯内存回退后端（供 Miri 或无法使用 OS VM 原语的测试复用全部上层数据结构）。
#[derive(Clone, Copy, Debug, Default)]
pub struct FallbackVmBackend;

impl VmBackend for FallbackVmBackend {
    fn os_page_size(&self) -> usize {
        4096
    }

    fn reserve_aligned(
        &self,
        bytes: usize,
        align: usize,
        executable: bool,
    ) -> io::Result<VmReservation> {
        let eff_align = align.max(self.os_page_size());
        let aligned_len = align_up(bytes, self.os_page_size());
        let layout = std::alloc::Layout::from_size_align(aligned_len, eff_align)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let base = NonNull::new(raw)
            .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "fallback alloc failed"))?;
        Ok(VmReservation {
            raw_base: base,
            raw_len: aligned_len,
            aligned_base: base,
            aligned_len,
            executable,
        })
    }

    unsafe fn commit(&self, ptr: NonNull<u8>, bytes: usize, _access: PageAccess) -> io::Result<()> {
        unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0, bytes) };
        Ok(())
    }

    unsafe fn decommit(&self, _ptr: NonNull<u8>, _bytes: usize) -> io::Result<()> {
        Ok(())
    }

    unsafe fn protect(&self, _ptr: NonNull<u8>, _bytes: usize, _access: PageAccess) -> io::Result<()> {
        Ok(())
    }

    unsafe fn release(&self, reservation: VmReservation) -> io::Result<()> {
        let eff_align = reservation.aligned_base.as_ptr() as usize;
        let align = 1usize << eff_align.trailing_zeros().min(26);
        let layout = std::alloc::Layout::from_size_align(reservation.raw_len, align.max(4096))
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        unsafe { std::alloc::dealloc(reservation.raw_base.as_ptr(), layout) };
        Ok(())
    }

    fn map_dual_view(
        &self,
        _bytes: usize,
        _align: usize,
        _primary_access: PageAccess,
    ) -> io::Result<DualViewMapping> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "FallbackVmBackend does not support hardware dual-view mapping",
        ))
    }

    unsafe fn unmap_dual_view(&self, _mapping: DualViewMapping) -> io::Result<()> {
        Ok(())
    }

    unsafe fn flush_icache(&self, _ptr: NonNull<u8>, _bytes: usize) {}
}

#[cfg(miri)]
impl VmBackend for OsVmBackend {
    fn os_page_size(&self) -> usize {
        FallbackVmBackend.os_page_size()
    }

    fn reserve_aligned(
        &self,
        bytes: usize,
        align: usize,
        executable: bool,
    ) -> io::Result<VmReservation> {
        FallbackVmBackend.reserve_aligned(bytes, align, executable)
    }

    unsafe fn commit(&self, ptr: NonNull<u8>, bytes: usize, access: PageAccess) -> io::Result<()> {
        unsafe { FallbackVmBackend.commit(ptr, bytes, access) }
    }

    unsafe fn decommit(&self, ptr: NonNull<u8>, bytes: usize) -> io::Result<()> {
        unsafe { FallbackVmBackend.decommit(ptr, bytes) }
    }

    unsafe fn protect(&self, ptr: NonNull<u8>, bytes: usize, access: PageAccess) -> io::Result<()> {
        unsafe { FallbackVmBackend.protect(ptr, bytes, access) }
    }

    unsafe fn release(&self, reservation: VmReservation) -> io::Result<()> {
        unsafe { FallbackVmBackend.release(reservation) }
    }

    fn map_dual_view(
        &self,
        bytes: usize,
        align: usize,
        primary_access: PageAccess,
    ) -> io::Result<DualViewMapping> {
        FallbackVmBackend.map_dual_view(bytes, align, primary_access)
    }

    unsafe fn unmap_dual_view(&self, mapping: DualViewMapping) -> io::Result<()> {
        unsafe { FallbackVmBackend.unmap_dual_view(mapping) }
    }

    unsafe fn flush_icache(&self, ptr: NonNull<u8>, bytes: usize) {
        unsafe { FallbackVmBackend.flush_icache(ptr, bytes) }
    }
}
