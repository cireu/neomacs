//! 64 MiB 对齐段头直达与页级元数据目录（`SegmentHeader` / `PageMeta` / `SegmentRegistry`）。
//!
//! ## 快/慢路径红线（对标 JSC 设计）
//! - **写屏障快路径严禁触摸 64 MiB 段头**：
//!   - 非 Cons 对象直接读取对象自身 `GcHeader` 中的 `cell_state`（与刚写入字段同缓存行）；
//!   - 16B 无头 `ConsCell` 直接读取本页页尾 `ptr & !(64 KiB - 1) + OFFSET`。
//! - **64 MiB 对齐段头仅用于慢路径与页管理层**：
//!   - 替代 12 个 `FxHashMap` 与 2 级 `ChunkMap`，服务 GC Sweep 回收、Scavenger 状态机、
//!     `PageOwnerKind`/`owner_index` 反查、碎片/代际观测及 Debug Heap 诊断。
//! - **异构指针保护红线**：
//!   - 对来源未确认的指针（如 `pdump` 映射区、静态/栈指针、独立大对象），必须先经
//!     [`SegmentRegistry::contains_data_addr`] 确认属于已注册段，严禁盲目 `& !(SEGMENT_BYTES - 1)` 解引用。

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

use parking_lot::RwLock;

/// 默认数据域 Segment 大小：64 MiB（同时也是段基址对齐粒度）。
pub const DEFAULT_SEGMENT_SHIFT: u32 = 26;
pub const DEFAULT_SEGMENT_BYTES: usize = 1 << DEFAULT_SEGMENT_SHIFT; // 64 MiB

/// 默认数据页粒度：64 KiB（与现有 `ConsBlock` / `ObjectPage` 严格对齐）。
pub const DEFAULT_PAGE_SHIFT: u32 = 16;
pub const DEFAULT_PAGE_BYTES: usize = 1 << DEFAULT_PAGE_SHIFT; // 64 KiB

/// 每个 64 MiB 段包含的 64 KiB 页槽总数（第 0 槽固定存放 `SegmentHeader`，1..1024 为数据页）。
pub const PAGES_PER_SEGMENT: usize = DEFAULT_SEGMENT_BYTES / DEFAULT_PAGE_BYTES; // 1024

/// `SegmentHeader` 魔数，用于运行期快速校验段头完整性。
pub const SEGMENT_HEADER_MAGIC: u64 = 0x4E56_414C_5345_4731; // "NVALSEG1"

/// 页的业务归属类别（与 `neovm-value` 的 Cons + 11 类 `ObjectArena` + Auxiliary 对齐）。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PageOwnerKind {
    SegmentHeader = 0,
    FreeDecommitted = 1,
    FreeCommitted = 2,
    FreeGracePending = 3,
    GcCons = 4,
    GcFloat = 5,
    GcString = 6,
    GcVector = 7,
    GcByteCode = 8,
    GcLambda = 9,
    GcMacro = 10,
    GcRecord = 11,
    GcSymbolWithPos = 12,
    GcMarker = 13,
    GcBignum = 14,
    GcBoolVector = 15,
    AuxSegregated = 16,
    AuxBitfit = 17,
    AuxLarge = 18,
    AssetBitfit = 19,
    AssetLarge = 20,
}

impl PageOwnerKind {
    #[inline]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::SegmentHeader),
            1 => Some(Self::FreeDecommitted),
            2 => Some(Self::FreeCommitted),
            3 => Some(Self::FreeGracePending),
            4 => Some(Self::GcCons),
            5 => Some(Self::GcFloat),
            6 => Some(Self::GcString),
            7 => Some(Self::GcVector),
            8 => Some(Self::GcByteCode),
            9 => Some(Self::GcLambda),
            10 => Some(Self::GcMacro),
            11 => Some(Self::GcRecord),
            12 => Some(Self::GcSymbolWithPos),
            13 => Some(Self::GcMarker),
            14 => Some(Self::GcBignum),
            15 => Some(Self::GcBoolVector),
            16 => Some(Self::AuxSegregated),
            17 => Some(Self::AuxBitfit),
            18 => Some(Self::AuxLarge),
            19 => Some(Self::AssetBitfit),
            20 => Some(Self::AssetLarge),
            _ => None,
        }
    }

    #[inline]
    pub fn is_gc_block(self) -> bool {
        matches!(
            self,
            Self::GcCons
                | Self::GcFloat
                | Self::GcString
                | Self::GcVector
                | Self::GcByteCode
                | Self::GcLambda
                | Self::GcMacro
                | Self::GcRecord
                | Self::GcSymbolWithPos
                | Self::GcMarker
                | Self::GcBignum
                | Self::GcBoolVector
        )
    }
}

/// 页生命周期状态机（驱动并发安全回收与 Scavenger）。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PageState {
    /// 虚拟地址已保留但未提交（Windows `MEM_RESERVE` / \*nix `PROT_NONE`）。
    Decommitted = 0,
    /// 已提交并处于热池中，可零 syscall 复用。
    EmptyCommitted = 1,
    /// 已从活跃列表摘除，但尚在并发 Marker / QSBR 安全宽限期内（严禁 `decommit`）。
    GracePending = 2,
    /// 正在被上层业务（GC / Auxiliary）活跃使用。
    Active = 3,
}

impl PageState {
    #[inline]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Decommitted),
            1 => Some(Self::EmptyCommitted),
            2 => Some(Self::GracePending),
            3 => Some(Self::Active),
            _ => None,
        }
    }
}

/// 每张 64 KiB 页对应的紧凑元数据（32 字节，64 MiB 段共 1024 项 = 32 KiB，刚好装进第 0 页）。
#[repr(C)]
#[derive(Debug)]
pub struct PageMeta {
    owner_kind: AtomicU8,
    state: AtomicU8,
    /// 调试模式标记：bit 0 = 当前被 `EpochRoBarrierTrap` 设为只读保护。
    debug_flags: AtomicU8,
    _reserved: u8,
    /// 所属上层列表的索引（如 `cons_blocks[i]` 或 `ObjectArena::pages[i]`），`u32::MAX` 表示无。
    owner_index: AtomicU32,
    /// Riptide 页级懒重置纪元（与 `heap.global_riptide_epoch` 比对，避免 Full GC 全堆清零）。
    state_epoch: AtomicU32,
    /// 页内活跃槽位/代际出生纪元计数（用于碎片热力图与代际沉积观测）。
    live_slots: AtomicU32,
    /// 退休时的 GC 周期号（用于 `GracePending -> EmptyCommitted` 安全门闩）。
    retire_gc_cycle: AtomicU64,
    /// 退休时的 QSBR 纪元号（用于 `GracePending -> EmptyCommitted` 安全门闩）。
    retire_qsbr_epoch: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<PageMeta>() == 32);

impl PageMeta {
    pub const NO_OWNER_INDEX: u32 = u32::MAX;
    pub const DEBUG_FLAG_RO_PROTECTED: u8 = 1 << 0;

    pub const fn new_decommitted() -> Self {
        Self {
            owner_kind: AtomicU8::new(PageOwnerKind::FreeDecommitted as u8),
            state: AtomicU8::new(PageState::Decommitted as u8),
            debug_flags: AtomicU8::new(0),
            _reserved: 0,
            owner_index: AtomicU32::new(Self::NO_OWNER_INDEX),
            state_epoch: AtomicU32::new(0),
            live_slots: AtomicU32::new(0),
            retire_gc_cycle: AtomicU64::new(0),
            retire_qsbr_epoch: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn owner_kind(&self) -> PageOwnerKind {
        PageOwnerKind::from_u8(self.owner_kind.load(Ordering::Acquire))
            .unwrap_or(PageOwnerKind::FreeDecommitted)
    }

    #[inline]
    pub fn set_owner_kind(&self, kind: PageOwnerKind) {
        self.owner_kind.store(kind as u8, Ordering::Release);
    }

    #[inline]
    pub fn state(&self) -> PageState {
        PageState::from_u8(self.state.load(Ordering::Acquire)).unwrap_or(PageState::Decommitted)
    }

    #[inline]
    pub fn set_state(&self, state: PageState) {
        self.state.store(state as u8, Ordering::Release);
    }

    #[inline]
    pub fn owner_index(&self) -> u32 {
        self.owner_index.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_owner_index(&self, index: u32) {
        self.owner_index.store(index, Ordering::Release);
    }

    #[inline]
    pub fn state_epoch(&self) -> u32 {
        self.state_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_state_epoch(&self, epoch: u32) {
        self.state_epoch.store(epoch, Ordering::Release);
    }

    #[inline]
    pub fn live_slots(&self) -> u32 {
        self.live_slots.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_live_slots(&self, slots: u32) {
        self.live_slots.store(slots, Ordering::Relaxed);
    }

    #[inline]
    pub fn set_retire_epochs(&self, gc_cycle: u64, qsbr_epoch: u64) {
        self.retire_gc_cycle.store(gc_cycle, Ordering::Release);
        self.retire_qsbr_epoch.store(qsbr_epoch, Ordering::Release);
    }

    #[inline]
    pub fn retire_epochs(&self) -> (u64, u64) {
        (
            self.retire_gc_cycle.load(Ordering::Acquire),
            self.retire_qsbr_epoch.load(Ordering::Acquire),
        )
    }

    #[inline]
    pub fn is_ro_protected(&self) -> bool {
        (self.debug_flags.load(Ordering::Acquire) & Self::DEBUG_FLAG_RO_PROTECTED) != 0
    }

    #[inline]
    pub fn set_ro_protected(&self, enabled: bool) {
        if enabled {
            self.debug_flags
                .fetch_or(Self::DEBUG_FLAG_RO_PROTECTED, Ordering::AcqRel);
        } else {
            self.debug_flags
                .fetch_and(!Self::DEBUG_FLAG_RO_PROTECTED, Ordering::AcqRel);
        }
    }
}

/// 64 MiB 对齐 Segment 的第 0 页段头（固定占第 0 个 64 KiB 页槽）。
///
/// 布局：段头固定字段 + `PAGES_PER_SEGMENT` (1024) 项 `PageMeta`（32 KiB），
/// 总大小远小于 64 KiB，预留充足空间供未来扩展。
#[repr(C)]
pub struct SegmentHeader {
    pub magic: u64,
    /// 段所属 `heap_id`（0 表示进程共享池）。
    pub heap_id: u32,
    /// 本段实际有效页槽数（默认 1024，测试小段可小于 1024）。
    pub page_count: u32,
    /// 本段基址对齐掩码（默认 `!(64 MiB - 1)`）。
    pub segment_bytes: usize,
    /// 若本段启用双视图调试模式（RO 暴露 + RW 写入），此处记录 `rw_base - ro_base` 偏移；否则为 0。
    pub rw_view_delta: isize,
    /// 段内页元数据表：索引 0 对应段头自身，索引 `1..page_count` 对应数据页。
    pub pages: [PageMeta; PAGES_PER_SEGMENT],
}

const _: () = assert!(std::mem::size_of::<SegmentHeader>() <= DEFAULT_PAGE_BYTES);

impl SegmentHeader {
    /// 在已提交且清零的段头第 0 页原地初始化 `SegmentHeader`。
    ///
    /// # Safety
    /// `base` 必须指向至少 `DEFAULT_PAGE_BYTES` 字节的可写已提交内存，且按 `segment_bytes` 对齐。
    pub unsafe fn init_in_place(
        base: *mut u8,
        heap_id: u32,
        segment_bytes: usize,
        page_count: usize,
        rw_view_delta: isize,
    ) -> &'static Self {
        debug_assert!(page_count <= PAGES_PER_SEGMENT);
        let hdr = base.cast::<SegmentHeader>();
        // SAFETY: 内存已由调用方提交并清零，按段基址对齐，满足 `SegmentHeader` 对齐要求。
        unsafe {
            std::ptr::write_bytes(base, 0, std::mem::size_of::<SegmentHeader>());
            (*hdr).magic = SEGMENT_HEADER_MAGIC;
            (*hdr).heap_id = heap_id;
            (*hdr).page_count = page_count as u32;
            (*hdr).segment_bytes = segment_bytes;
            (*hdr).rw_view_delta = rw_view_delta;
            for i in 0..PAGES_PER_SEGMENT {
                (*hdr).pages[i].owner_index.store(PageMeta::NO_OWNER_INDEX, Ordering::Relaxed);
            }
            (*hdr).pages[0].set_owner_kind(PageOwnerKind::SegmentHeader);
            (*hdr).pages[0].set_state(PageState::Active);
            &*hdr
        }
    }

    /// 慢路径 O(1) 通过已知段内地址直达 `PageMeta`（只读视图安全，零查表、两条位运算）。
    ///
    /// **严禁在写屏障快路径调用**；调用前必须确认 `addr` 落在 64 MiB 对齐的 `valloc` 数据段内。
    ///
    /// # Safety
    /// `addr` 必须位于一个已通过 `SegmentHeader::init_in_place` 初始化且尚未释放的 64 MiB 对齐段内。
    #[inline]
    pub unsafe fn page_meta_unchecked(addr: usize) -> (&'static SegmentHeader, usize, &'static PageMeta) {
        let seg_base = addr & !(DEFAULT_SEGMENT_BYTES - 1);
        let page_idx = (addr & (DEFAULT_SEGMENT_BYTES - 1)) >> DEFAULT_PAGE_SHIFT;
        // SAFETY: 由调用方保证 `seg_base` 为有效已初始化的 `SegmentHeader`。
        let hdr = unsafe { &*(seg_base as *const SegmentHeader) };
        debug_assert_eq!(hdr.magic, SEGMENT_HEADER_MAGIC);
        (hdr, page_idx, &hdr.pages[page_idx])
    }

    /// 慢路径 O(1) 获取**可写** `PageMeta`（双视图 RO 模式下自动经 `rw_view_delta` 转向 RW 视图）。
    ///
    /// # Safety
    /// 同 [`Self::page_meta_unchecked`]。
    #[inline]
    pub unsafe fn page_meta_writable_unchecked(
        addr: usize,
    ) -> (&'static SegmentHeader, usize, &'static PageMeta) {
        let seg_base = addr & !(DEFAULT_SEGMENT_BYTES - 1);
        let page_idx = (addr & (DEFAULT_SEGMENT_BYTES - 1)) >> DEFAULT_PAGE_SHIFT;
        let ro_hdr = unsafe { &*(seg_base as *const SegmentHeader) };
        debug_assert_eq!(ro_hdr.magic, SEGMENT_HEADER_MAGIC);
        let rw_hdr = if ro_hdr.rw_view_delta == 0 {
            ro_hdr
        } else {
            unsafe { &*(ro_hdr.to_rw_ptr(seg_base) as *const SegmentHeader) }
        };
        (ro_hdr, page_idx, &rw_hdr.pages[page_idx])
    }

    #[inline]
    pub fn page_addr(&self, page_idx: usize) -> usize {
        (self as *const SegmentHeader as usize) + (page_idx << DEFAULT_PAGE_SHIFT)
    }

    /// 将主（RO）视图地址转换为双视图下的 RW 写入地址；若未启用双视图则原样返回。
    #[inline]
    pub fn to_rw_ptr(&self, addr: usize) -> *mut u8 {
        if self.rw_view_delta == 0 {
            addr as *mut u8
        } else {
            (addr as isize).wrapping_add(self.rw_view_delta) as *mut u8
        }
    }
}

/// 轻量段注册表（异构指针保护红线）。
///
/// 记录所有已激活的 `valloc` 数据段（以及可选的外部 `pdump` 区间），防止慢路径/诊断逻辑对
/// 栈指针、静态对象或 `pdump` 地址误做 `& !(64 MiB - 1)` 盲目解引用。
#[derive(Debug, Default)]
pub struct SegmentRegistry {
    /// 按段基址有序排列的 `(seg_base, seg_end)` 区间表；典型进程仅几项到几十项。
    data_segments: RwLock<Vec<(usize, usize)>>,
    /// 外部非 `valloc` 永久映射区间（如 `pdump`），用于调试堆与异构分流。
    external_ro_ranges: RwLock<Vec<(usize, usize)>>,
}

impl SegmentRegistry {
    pub const fn new() -> Self {
        Self {
            data_segments: RwLock::new(Vec::new()),
            external_ro_ranges: RwLock::new(Vec::new()),
        }
    }

    /// 注册一段新的 `valloc` 数据段 `[base, base + len)`。
    pub fn register_segment(&self, base: usize, len: usize) {
        let mut guard = self.data_segments.write();
        let entry = (base, base + len);
        match guard.binary_search_by_key(&base, |&(b, _)| b) {
            Ok(idx) => guard[idx] = entry,
            Err(idx) => guard.insert(idx, entry),
        }
    }

    /// 注销已释放的数据段。
    pub fn unregister_segment(&self, base: usize) {
        let mut guard = self.data_segments.write();
        if let Ok(idx) = guard.binary_search_by_key(&base, |&(b, _)| b) {
            guard.remove(idx);
        }
    }

    /// 登记外部永久只读/映射区间（例如 `pdump`），供异构指针分流与只读保护识别。
    pub fn register_external_range(&self, base: usize, len: usize) {
        let mut guard = self.external_ro_ranges.write();
        let entry = (base, base + len);
        match guard.binary_search_by_key(&base, |&(b, _)| b) {
            Ok(idx) => guard[idx] = entry,
            Err(idx) => guard.insert(idx, entry),
        }
    }

    pub fn unregister_external_range(&self, base: usize) {
        let mut guard = self.external_ro_ranges.write();
        if let Ok(idx) = guard.binary_search_by_key(&base, |&(b, _)| b) {
            guard.remove(idx);
        }
    }

    /// 判断 `addr` 是否落在任意已注册的 `valloc` 数据段内（不含第 0 页段头本身）。
    pub fn contains_data_addr(&self, addr: usize) -> bool {
        let guard = self.data_segments.read();
        let idx = guard.partition_point(|&(b, _)| b <= addr);
        if idx == 0 {
            return false;
        }
        let (base, end) = guard[idx - 1];
        addr >= base + DEFAULT_PAGE_BYTES && addr < end
    }

    /// 判断 `addr` 是否落在已登记的外部永久区间（如 `pdump`）。
    pub fn contains_external_addr(&self, addr: usize) -> bool {
        let guard = self.external_ro_ranges.read();
        let idx = guard.partition_point(|&(b, _)| b <= addr);
        if idx == 0 {
            return false;
        }
        let (base, end) = guard[idx - 1];
        addr >= base && addr < end
    }

    /// 安全慢路径反查：先确认 `addr` 属于已注册的 64 MiB 对齐段，再 O(1) 直达 `PageMeta`。
    pub fn lookup_page_meta(&self, addr: usize) -> Option<(&'static SegmentHeader, usize, &'static PageMeta)> {
        if !self.contains_data_addr(addr) {
            return None;
        }
        // SAFETY: `contains_data_addr` 证明 `addr` 属于一个活跃已初始化的 64 MiB 对齐段。
        Some(unsafe { SegmentHeader::page_meta_unchecked(addr) })
    }
}
