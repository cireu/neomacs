//! 域 3：`JitCodeHeap`（全平台统一 JIT Executable Arena）。
//!
//! 物理上与数据域 `DataPageSharingPool` 完全隔离（严守 W^X 红线），面向
//! Baseline JIT、MiniJIT、Cranelift JIT 与 Parallel JIT 提供统一可执行内存底座：
//! - **连续可执行保留段**：默认 128 MiB 虚拟保留（未提交页 0 物理内存、0 Commit），利于 iTLB 与短跳转；
//! - **常规函数（`<= 16 KiB`）**：16 KiB Bitfit 代码页（16B granule，每页 1024 槽，128B 页外位图），
//!   代码页内 100% 纯机器码、零元数据防写穿，多个小函数紧凑拼页；
//! - **超大函数（`> 16 KiB`）**：4 KiB 对齐 Large Free Heap（支持相邻空闲区间合并与整段 decommit）；
//! - **两档 W^X 策略**：模式 A（单视图批量 `VirtualProtect`/`mprotect` + `flush_icache`）与
//!   模式 B（双视图 `RX + RW` 零 `mprotect` 并发写入，失败自动降级模式 A）；
//! - **两段式安全退休（`CodeRetireQueue`）**：支持按安全纪元延迟回收，并在 `jit-poison` 模式下
//!   对退休槽位涂 `INT3`/`UD2` 毒化抓取残留函数指针。

use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::ptr::NonNull;
use std::sync::OnceLock;

use parking_lot::Mutex;

use crate::debug::{VallocDebugConfig, poison_jit_code_slot};
use crate::os_vm::{DualViewMapping, OsVmBackend, PageAccess, VmBackend, VmReservation, align_up};
use crate::telemetry::{AtomicDomainStats, DomainStats};

/// Bitfit 代码页大小：16 KiB（4 个 4 KiB OS 页）。
pub const JIT_BITFIT_PAGE_BYTES: usize = 16 * 1024;
/// Bitfit 最小分配粒度：16 字节（同时满足 x86-64/aarch64 指令对齐需求）。
pub const JIT_GRANULE_BYTES: usize = 16;
/// 每张 16 KiB 代码页的 granule 总数：1024。
pub const JIT_GRANULES_PER_PAGE: usize = JIT_BITFIT_PAGE_BYTES / JIT_GRANULE_BYTES;
/// 页外位图字数：`1024 / 64 = 16` 个 `u64`（128 字节，完全位于代码页之外）。
const BITMAP_WORDS: usize = JIT_GRANULES_PER_PAGE / 64;

/// 默认连续可执行保留段容量：128 MiB。
pub const DEFAULT_JIT_RESERVE_BYTES: usize = 128 * 1024 * 1024;

/// JIT W^X 写入策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitWxMode {
    /// 模式 A：单视图批量 `VirtualProtect`/`mprotect`（全平台兜底默认）。
    SingleViewBatchWx,
    /// 模式 B：双视图 `RX + RW` 零 `mprotect`（若 OS/沙箱禁止则自动降级模式 A）。
    DualViewPreferred,
}

/// `JitCodeHeap` 配置。
#[derive(Clone, Copy, Debug)]
pub struct JitHeapConfig {
    /// 连续可执行保留段大小（必须为 64 KiB 的整数倍，默认 128 MiB）。
    pub reserve_bytes: usize,
    /// W^X 写入模式。
    pub wx_mode: JitWxMode,
    /// 调试模式：退休机器码槽位立即涂 `INT3`/`UD2`。
    pub poison_retired_code: bool,
    /// 保留的热空闲 16 KiB 代码页数上限，超出后由 Scavenger `decommit`。
    pub hot_reserve_pages: usize,
}

impl Default for JitHeapConfig {
    fn default() -> Self {
        Self {
            reserve_bytes: DEFAULT_JIT_RESERVE_BYTES,
            wx_mode: JitWxMode::SingleViewBatchWx,
            poison_retired_code: false,
            hot_reserve_pages: 8,
        }
    }
}

/// 一次机器码分配的句柄（既含可执行 `rx_ptr`，也含发布前写入用的 `rw_ptr`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JitCodeAllocation {
    /// 对外发布的只读可执行入口地址。
    pub rx_ptr: NonNull<u8>,
    /// 编译写入期间使用的可写地址（单视图模式下等于 `rx_ptr`，双视图模式下指向副 RW 视图）。
    pub rw_ptr: NonNull<u8>,
    /// 实际占用的对齐字节数。
    pub size: usize,
    /// 内部归属分类（供快速回收）。
    pub(crate) kind: JitAllocKind,
}

// SAFETY: 代码分配句柄仅描述受 `JitCodeHeap` 托管的只读执行地址与写入视图地址。
unsafe impl Send for JitCodeAllocation {}
unsafe impl Sync for JitCodeAllocation {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JitAllocKind {
    Bitfit {
        page_index: usize,
        start_granule: u16,
        granule_count: u16,
    },
    Large {
        offset: usize,
        len: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JitPageState {
    /// 尚未提交或已 `decommit`。
    Decommitted,
    /// 单视图模式下当前为 `RW`，待 `publish_pending` 批量封页为 `RX`。
    WritableOpen,
    /// 已封页为 `RX`（双视图模式下页面提交后即处于此状态，写入永远走 RW 副视图）。
    SealedExec,
    /// 页内全部函数已释放，等待热复用或 `decommit`。
    EmptyCommitted,
}

struct BitfitCodePage {
    /// 相对保留段起始的字节偏移（16 KiB 对齐）。
    offset: usize,
    state: JitPageState,
    /// 页外占用位图：bit = 1 表示该 16B granule 已分配。
    bitmap: [u64; BITMAP_WORDS],
    used_granules: u16,
}

impl BitfitCodePage {
    fn new(offset: usize) -> Self {
        Self {
            offset,
            state: JitPageState::Decommitted,
            bitmap: [0; BITMAP_WORDS],
            used_granules: 0,
        }
    }

    /// 首次适配查找连续 `need` 个空闲 granule，满足 `align_granules` 对齐与可选 cache-line 提示。
    fn find_free_run(&self, need: usize, align_granules: usize) -> Option<usize> {
        if need == 0 || need > JIT_GRANULES_PER_PAGE - (self.used_granules as usize) {
            return None;
        }
        let step = align_granules.max(1);
        let mut start = 0usize;
        while start + need <= JIT_GRANULES_PER_PAGE {
            let mut ok = true;
            let mut fail_idx = start;
            for g in start..(start + need) {
                let word = g >> 6;
                let bit = g & 63;
                if (self.bitmap[word] & (1u64 << bit)) != 0 {
                    ok = false;
                    fail_idx = g;
                    break;
                }
            }
            if ok {
                return Some(start);
            }
            // 跳过冲突位置并向上对齐到下一个 `step`。
            let next = fail_idx + 1;
            start = next.div_ceil(step) * step;
        }
        None
    }

    fn mark_run(&mut self, start: usize, count: usize, allocated: bool) {
        for g in start..(start + count) {
            let word = g >> 6;
            let bit = g & 63;
            if allocated {
                debug_assert_eq!(self.bitmap[word] & (1u64 << bit), 0);
                self.bitmap[word] |= 1u64 << bit;
            } else {
                debug_assert_ne!(self.bitmap[word] & (1u64 << bit), 0);
                self.bitmap[word] &= !(1u64 << bit);
            }
        }
        if allocated {
            self.used_granules += count as u16;
        } else {
            self.used_granules -= count as u16;
        }
    }
}

/// 退休代码队列条目（两段式安全回收协议）。
#[derive(Clone, Copy, Debug)]
struct RetiredCodeEntry {
    alloc: JitCodeAllocation,
    retire_epoch: u64,
}

enum JitBacking {
    SingleView(VmReservation),
    DualView(DualViewMapping),
}

struct JitInner {
    backing: JitBacking,
    rx_base: NonNull<u8>,
    rw_base: NonNull<u8>,
    is_dual_view: bool,
    /// 已划分给 Bitfit 页的低端偏移水位（从 0 向上按 16 KiB 增长）。
    bitfit_bump_offset: usize,
    /// 已划分给 Large 分配的高端偏移水位（从 `reserve_bytes` 向下按 4 KiB 增长，避免与 Bitfit 碎片互扰）。
    large_bump_low: usize,
    pages: Vec<BitfitCodePage>,
    /// 单视图模式下当前有未封页写入的 Bitfit 页索引集合。
    dirty_pages: Vec<usize>,
    /// 单视图模式下有未封页写入的大块区间 `(offset, len)`。
    dirty_large: Vec<(usize, usize)>,
    /// Large Free Heap：按偏移有序的已释放大块空闲区间 `(offset -> len)`（支持相邻合并）。
    large_free: BTreeMap<usize, usize>,
    /// 等待跨过安全纪元后再释放的退休代码队列。
    retire_queue: VecDeque<RetiredCodeEntry>,
    /// 累计批量封页（`VirtualProtect`/`mprotect`）调用次数。
    seal_calls: u64,
}

// SAFETY: 由外层 `Mutex` 严格串行化管理。
unsafe impl Send for JitInner {}

/// 全平台统一 JIT 可执行内存堆。
pub struct JitCodeHeap<B: VmBackend = OsVmBackend> {
    backend: B,
    config: JitHeapConfig,
    stats: AtomicDomainStats,
    inner: Mutex<JitInner>,
}

impl JitCodeHeap<OsVmBackend> {
    pub fn new(config: JitHeapConfig) -> io::Result<Self> {
        Self::with_backend(OsVmBackend::new(), config)
    }

    /// 进程级共享 `JitCodeHeap`（供 Cranelift / MiniJIT / Baseline JIT 统一接入）。
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<JitCodeHeap<OsVmBackend>> = OnceLock::new();
        GLOBAL.get_or_init(|| {
            let debug = VallocDebugConfig::from_env();
            let cfg = JitHeapConfig {
                poison_retired_code: debug.jit_poison,
                // 默认优先探测双视图，受限时静默降级为模式 A。
                wx_mode: JitWxMode::DualViewPreferred,
                ..JitHeapConfig::default()
            };
            JitCodeHeap::new(cfg).expect("failed to initialize global JitCodeHeap")
        })
    }
}

impl<B: VmBackend> JitCodeHeap<B> {
    pub fn with_backend(backend: B, config: JitHeapConfig) -> io::Result<Self> {
        let reserve_bytes = align_up(config.reserve_bytes.max(64 * 1024), 64 * 1024);

        let (backing, rx_base, rw_base, is_dual_view) = match config.wx_mode {
            JitWxMode::DualViewPreferred => {
                match backend.map_dual_view(reserve_bytes, 64 * 1024, PageAccess::ReadExecute) {
                    Ok(dual) => {
                        let rx = dual.primary_base;
                        let rw = dual.secondary_rw_base;
                        (JitBacking::DualView(dual), rx, rw, true)
                    }
                    Err(_) => {
                        // 企业终端/沙箱受限时自动静默降级为模式 A。
                        let resv = backend.reserve_aligned(reserve_bytes, 64 * 1024, true)?;
                        let base = resv.aligned_base;
                        (JitBacking::SingleView(resv), base, base, false)
                    }
                }
            }
            JitWxMode::SingleViewBatchWx => {
                let resv = backend.reserve_aligned(reserve_bytes, 64 * 1024, true)?;
                let base = resv.aligned_base;
                (JitBacking::SingleView(resv), base, base, false)
            }
        };

        let stats = AtomicDomainStats::new();
        stats.add_reserved(reserve_bytes);
        if is_dual_view {
            stats.add_committed(reserve_bytes);
        }

        Ok(Self {
            backend,
            config,
            stats,
            inner: Mutex::new(JitInner {
                backing,
                rx_base,
                rw_base,
                is_dual_view,
                bitfit_bump_offset: 0,
                large_bump_low: reserve_bytes,
                pages: Vec::new(),
                dirty_pages: Vec::new(),
                dirty_large: Vec::new(),
                large_free: BTreeMap::new(),
                retire_queue: VecDeque::new(),
                seal_calls: 0,
            }),
        })
    }

    #[inline]
    pub fn is_dual_view(&self) -> bool {
        self.inner.lock().is_dual_view
    }

    #[inline]
    pub fn seal_calls(&self) -> u64 {
        self.inner.lock().seal_calls
    }

    pub fn stats(&self) -> DomainStats {
        self.stats.snapshot()
    }

    /// 分配一段对齐的代码区用于写入机器码；写完后必须调用 [`Self::publish_pending`] 生效。
    pub fn alloc_code(&self, size: usize, align: usize) -> io::Result<JitCodeAllocation> {
        let req_size = size.max(1);
        let eff_align = align.max(JIT_GRANULE_BYTES).next_power_of_two();
        let alloc_size = align_up(req_size, JIT_GRANULE_BYTES);

        let mut inner = self.inner.lock();
        if alloc_size <= JIT_BITFIT_PAGE_BYTES && eff_align <= JIT_BITFIT_PAGE_BYTES {
            self.alloc_bitfit_locked(&mut inner, alloc_size, eff_align)
        } else {
            self.alloc_large_locked(&mut inner, req_size, eff_align)
        }
    }

    /// 便捷接口：分配、拷贝机器码字节、立刻发布（W^X 封页 + icache 刷新）并返回句柄。
    pub fn alloc_and_publish(&self, code: &[u8], align: usize) -> io::Result<JitCodeAllocation> {
        let alloc = self.alloc_code(code.len(), align)?;
        // SAFETY: `alloc.rw_ptr` 当前处于可写状态，容量 >= `code.len()`。
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), alloc.rw_ptr.as_ptr(), code.len());
        }
        self.publish_pending()?;
        Ok(alloc)
    }

    /// 批量发布所有待执行机器码：
    /// - 单视图模式：对本批次全部脏页执行一次 `protect(ReadExecute)` + `flush_icache`；
    /// - 双视图模式：零 `protect` 系统调用，仅刷新指令缓存。
    pub fn publish_pending(&self) -> io::Result<()> {
        let mut inner = self.inner.lock();
        let rx_base = inner.rx_base.as_ptr();

        if inner.is_dual_view {
            let dirty_pages = std::mem::take(&mut inner.dirty_pages);
            for idx in dirty_pages {
                let off = inner.pages[idx].offset;
                let rx_ptr = unsafe { NonNull::new_unchecked(rx_base.add(off)) };
                unsafe { self.backend.flush_icache(rx_ptr, JIT_BITFIT_PAGE_BYTES) };
                inner.pages[idx].state = JitPageState::SealedExec;
            }
            let dirty_large = std::mem::take(&mut inner.dirty_large);
            for (off, len) in dirty_large {
                let rx_ptr = unsafe { NonNull::new_unchecked(rx_base.add(off)) };
                unsafe { self.backend.flush_icache(rx_ptr, len) };
            }
            return Ok(());
        }

        let dirty_pages = std::mem::take(&mut inner.dirty_pages);
        for idx in dirty_pages {
            if inner.pages[idx].state == JitPageState::WritableOpen {
                let off = inner.pages[idx].offset;
                let rx_ptr = unsafe { NonNull::new_unchecked(rx_base.add(off)) };
                unsafe {
                    self.backend
                        .protect(rx_ptr, JIT_BITFIT_PAGE_BYTES, PageAccess::ReadExecute)?;
                    self.backend.flush_icache(rx_ptr, JIT_BITFIT_PAGE_BYTES);
                }
                inner.pages[idx].state = JitPageState::SealedExec;
                inner.seal_calls += 1;
            }
        }

        let dirty_large = std::mem::take(&mut inner.dirty_large);
        for (off, len) in dirty_large {
            let rx_ptr = unsafe { NonNull::new_unchecked(rx_base.add(off)) };
            unsafe {
                self.backend.protect(rx_ptr, len, PageAccess::ReadExecute)?;
                self.backend.flush_icache(rx_ptr, len);
            }
            inner.seal_calls += 1;
        }
        Ok(())
    }

    /// 两段式退休：将已断开分发入口的废弃机器码推入 `CodeRetireQueue`，等待全部线程越过 `retire_epoch`。
    pub fn retire_code(&self, alloc: JitCodeAllocation, retire_epoch: u64) {
        let mut inner = self.inner.lock();
        inner
            .retire_queue
            .push_back(RetiredCodeEntry { alloc, retire_epoch });
    }

    /// 当调用方已证明没有任何活跃栈帧引用（例如 Baseline `Rc<BaselineUnit>` 归零）时直接回收代码槽。
    pub fn free_code_immediate(&self, alloc: JitCodeAllocation) {
        let mut inner = self.inner.lock();
        self.reclaim_allocation_locked(&mut inner, alloc);
    }

    /// 推进退休队列并按需将多余的空闲代码页 `decommit` 归还 OS。
    ///
    /// 返回 `(已回收退休函数数, 本次 decommit 的代码页数)`。
    pub fn reclaim_retired(&self, min_quiescent_epoch: u64, decommit_excess: bool) -> (usize, usize) {
        let mut inner = self.inner.lock();
        let mut reclaimed_units = 0usize;
        let qlen = inner.retire_queue.len();
        for _ in 0..qlen {
            let Some(entry) = inner.retire_queue.pop_front() else {
                break;
            };
            if min_quiescent_epoch > entry.retire_epoch {
                self.reclaim_allocation_locked(&mut inner, entry.alloc);
                reclaimed_units += 1;
            } else {
                inner.retire_queue.push_back(entry);
            }
        }

        let mut decommitted_pages = 0usize;
        if decommit_excess && !inner.is_dual_view {
            let empty_count = inner
                .pages
                .iter()
                .filter(|p| p.state == JitPageState::EmptyCommitted)
                .count();
            let mut to_drop = empty_count.saturating_sub(self.config.hot_reserve_pages);
            let rx_base = inner.rx_base.as_ptr();
            for page in &mut inner.pages {
                if to_drop == 0 {
                    break;
                }
                if page.state == JitPageState::EmptyCommitted {
                    let ptr = unsafe { NonNull::new_unchecked(rx_base.add(page.offset)) };
                    if unsafe { self.backend.decommit(ptr, JIT_BITFIT_PAGE_BYTES) }.is_ok() {
                        page.state = JitPageState::Decommitted;
                        self.stats.sub_pool_committed(JIT_BITFIT_PAGE_BYTES);
                        self.stats.sub_committed(JIT_BITFIT_PAGE_BYTES);
                        self.stats.add_decommitted(JIT_BITFIT_PAGE_BYTES);
                        self.stats.record_scavenge(JIT_BITFIT_PAGE_BYTES);
                        decommitted_pages += 1;
                        to_drop -= 1;
                    }
                }
            }
        }

        (reclaimed_units, decommitted_pages)
    }

    fn alloc_bitfit_locked(
        &self,
        inner: &mut JitInner,
        alloc_size: usize,
        eff_align: usize,
    ) -> io::Result<JitCodeAllocation> {
        let need_granules = alloc_size / JIT_GRANULE_BYTES;
        let align_granules = (eff_align / JIT_GRANULE_BYTES).max(1);

        // 1. 优先复用已有可写页（模式 A）或有空位的已封页（双视图模式 B 允许并发往同页空槽写）。
        let mut chosen: Option<(usize, usize)> = None;
        for (idx, page) in inner.pages.iter().enumerate() {
            let usable = if inner.is_dual_view {
                matches!(
                    page.state,
                    JitPageState::WritableOpen
                        | JitPageState::SealedExec
                        | JitPageState::EmptyCommitted
                )
            } else {
                matches!(
                    page.state,
                    JitPageState::WritableOpen | JitPageState::EmptyCommitted
                )
            };
            if usable {
                if let Some(start) = page.find_free_run(need_granules, align_granules) {
                    chosen = Some((idx, start));
                    break;
                }
            }
        }

        // 2. 次选：复活已 `decommit` 的旧代码页槽。
        if chosen.is_none() {
            for idx in 0..inner.pages.len() {
                if inner.pages[idx].state == JitPageState::Decommitted {
                    let off = inner.pages[idx].offset;
                    let ptr = unsafe { NonNull::new_unchecked(inner.rx_base.as_ptr().add(off)) };
                    if !inner.is_dual_view {
                        unsafe {
                            self.backend.commit(
                                ptr,
                                JIT_BITFIT_PAGE_BYTES,
                                PageAccess::ReadWrite,
                            )?;
                        }
                        self.stats.sub_decommitted(JIT_BITFIT_PAGE_BYTES);
                        self.stats.add_committed(JIT_BITFIT_PAGE_BYTES);
                    }
                    inner.pages[idx].state = JitPageState::WritableOpen;
                    chosen = Some((idx, 0));
                    break;
                }
            }
        }

        // 3. 否则从连续可执行保留段 bump 一张新 16 KiB 代码页。
        let (page_index, start_granule) = match chosen {
            Some(c) => c,
            None => {
                if inner.bitfit_bump_offset + JIT_BITFIT_PAGE_BYTES > inner.large_bump_low {
                    return Err(io::Error::new(
                        io::ErrorKind::OutOfMemory,
                        "JitCodeHeap reservation exhausted",
                    ));
                }
                let off = inner.bitfit_bump_offset;
                let ptr = unsafe { NonNull::new_unchecked(inner.rx_base.as_ptr().add(off)) };
                if !inner.is_dual_view {
                    unsafe {
                        self.backend
                            .commit(ptr, JIT_BITFIT_PAGE_BYTES, PageAccess::ReadWrite)?;
                    }
                    self.stats.add_committed(JIT_BITFIT_PAGE_BYTES);
                }
                inner.bitfit_bump_offset += JIT_BITFIT_PAGE_BYTES;
                let mut page = BitfitCodePage::new(off);
                page.state = JitPageState::WritableOpen;
                let idx = inner.pages.len();
                inner.pages.push(page);
                (idx, 0)
            }
        };

        let page_offset = {
            let page = &mut inner.pages[page_index];
            if page.state == JitPageState::EmptyCommitted {
                self.stats.sub_pool_committed(JIT_BITFIT_PAGE_BYTES);
                self.stats.record_pool_reuse();
                if !inner.is_dual_view {
                    let ptr =
                        unsafe { NonNull::new_unchecked(inner.rx_base.as_ptr().add(page.offset)) };
                    unsafe {
                        self.backend
                            .protect(ptr, JIT_BITFIT_PAGE_BYTES, PageAccess::ReadWrite)?;
                    }
                }
                page.state = JitPageState::WritableOpen;
            }
            page.mark_run(start_granule, need_granules, true);
            page.offset
        };

        if !inner.dirty_pages.contains(&page_index) {
            inner.dirty_pages.push(page_index);
        }

        let byte_off = page_offset + start_granule * JIT_GRANULE_BYTES;
        let rx_ptr = unsafe { NonNull::new_unchecked(inner.rx_base.as_ptr().add(byte_off)) };
        let rw_ptr = unsafe { NonNull::new_unchecked(inner.rw_base.as_ptr().add(byte_off)) };
        self.stats.add_live(alloc_size);

        Ok(JitCodeAllocation {
            rx_ptr,
            rw_ptr,
            size: alloc_size,
            kind: JitAllocKind::Bitfit {
                page_index,
                start_granule: start_granule as u16,
                granule_count: need_granules as u16,
            },
        })
    }

    fn alloc_large_locked(
        &self,
        inner: &mut JitInner,
        req_size: usize,
        eff_align: usize,
    ) -> io::Result<JitCodeAllocation> {
        let os_page = self.backend.os_page_size().max(4096);
        let align = eff_align.max(os_page);
        let len = align_up(req_size, os_page);

        // 先尝试从 Large Free Heap 复用（首次适配）。
        let mut found: Option<(usize, usize)> = None;
        for (&off, &free_len) in &inner.large_free {
            if off % align == 0 && free_len >= len {
                found = Some((off, free_len));
                break;
            }
        }

        let off = if let Some((off, free_len)) = found {
            inner.large_free.remove(&off);
            if free_len > len {
                inner.large_free.insert(off + len, free_len - len);
            }
            self.stats.record_pool_reuse();
            off
        } else {
            let candidate = inner
                .large_bump_low
                .checked_sub(len)
                .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "Jit large OOM"))?;
            let aligned_off = candidate & !(align - 1);
            if aligned_off < inner.bitfit_bump_offset {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "JitCodeHeap large reservation exhausted",
                ));
            }
            let waste = inner.large_bump_low - (aligned_off + len);
            if waste >= os_page {
                inner.large_free.insert(aligned_off + len, waste);
            }
            inner.large_bump_low = aligned_off;
            aligned_off
        };

        let rx_ptr = unsafe { NonNull::new_unchecked(inner.rx_base.as_ptr().add(off)) };
        let rw_ptr = unsafe { NonNull::new_unchecked(inner.rw_base.as_ptr().add(off)) };
        if !inner.is_dual_view {
            unsafe {
                self.backend.commit(rx_ptr, len, PageAccess::ReadWrite)?;
            }
            self.stats.add_committed(len);
        }
        inner.dirty_large.push((off, len));
        self.stats.add_live(len);

        Ok(JitCodeAllocation {
            rx_ptr,
            rw_ptr,
            size: len,
            kind: JitAllocKind::Large { offset: off, len },
        })
    }

    fn reclaim_allocation_locked(&self, inner: &mut JitInner, alloc: JitCodeAllocation) {
        self.stats.sub_live(alloc.size);
        match alloc.kind {
            JitAllocKind::Bitfit {
                page_index,
                start_granule,
                granule_count,
            } => {
                // `jit-poison` 模式下先将退休代码槽涂成 `INT3`/`UD2`（双视图直接写 RW 视图）。
                if self.config.poison_retired_code {
                    if inner.is_dual_view {
                        unsafe {
                            poison_jit_code_slot(alloc.rw_ptr.as_ptr(), alloc.size);
                            self.backend.flush_icache(alloc.rx_ptr, alloc.size);
                        }
                    } else if inner.pages[page_index].state == JitPageState::WritableOpen {
                        unsafe {
                            poison_jit_code_slot(alloc.rw_ptr.as_ptr(), alloc.size);
                        }
                    }
                }
                let page = &mut inner.pages[page_index];
                page.mark_run(start_granule as usize, granule_count as usize, false);
                if page.used_granules == 0 {
                    if self.config.poison_retired_code && !inner.is_dual_view {
                        // 单视图模式下整页全空后置 NoAccess 冷冻。
                        let ptr = unsafe {
                            NonNull::new_unchecked(inner.rx_base.as_ptr().add(page.offset))
                        };
                        let _ = unsafe {
                            self.backend
                                .protect(ptr, JIT_BITFIT_PAGE_BYTES, PageAccess::NoAccess)
                        };
                    }
                    page.state = JitPageState::EmptyCommitted;
                    self.stats.add_pool_committed(JIT_BITFIT_PAGE_BYTES);
                }
            }
            JitAllocKind::Large { offset, len } => {
                if self.config.poison_retired_code && inner.is_dual_view {
                    unsafe {
                        poison_jit_code_slot(alloc.rw_ptr.as_ptr(), len);
                        self.backend.flush_icache(alloc.rx_ptr, len);
                    }
                }
                if !inner.is_dual_view {
                    let ptr = unsafe { NonNull::new_unchecked(inner.rx_base.as_ptr().add(offset)) };
                    if unsafe { self.backend.decommit(ptr, len) }.is_ok() {
                        self.stats.sub_committed(len);
                        self.stats.add_decommitted(len);
                        self.stats.record_scavenge(len);
                    }
                }
                // 插入 Large Free Heap 并与前后相邻空闲区间合并。
                let mut merged_start = offset;
                let mut merged_len = len;
                if let Some((&prev_off, &prev_len)) = inner.large_free.range(..offset).next_back() {
                    if prev_off + prev_len == offset {
                        inner.large_free.remove(&prev_off);
                        merged_start = prev_off;
                        merged_len += prev_len;
                    }
                }
                if let Some(&next_len) = inner.large_free.get(&(merged_start + merged_len)) {
                    inner.large_free.remove(&(merged_start + merged_len));
                    merged_len += next_len;
                }
                inner.large_free.insert(merged_start, merged_len);
            }
        }
    }
}

impl<B: VmBackend> Drop for JitCodeHeap<B> {
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        // SAFETY: 堆销毁时统一归还整个可执行保留段或双视图映射。
        match std::mem::replace(
            &mut inner.backing,
            JitBacking::SingleView(VmReservation {
                raw_base: NonNull::dangling(),
                raw_len: 0,
                aligned_base: NonNull::dangling(),
                aligned_len: 0,
                executable: true,
            }),
        ) {
            JitBacking::SingleView(resv) if resv.raw_len > 0 => {
                let _ = unsafe { self.backend.release(resv) };
            }
            JitBacking::DualView(dual) => {
                let _ = unsafe { self.backend.unmap_dual_view(dual) };
            }
            _ => {}
        }
    }
}
