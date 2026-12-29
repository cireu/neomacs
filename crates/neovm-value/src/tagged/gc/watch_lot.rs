//! 统一两层对象与符号监视基础设施（Phase 0 / `WaitOnAddress` 极简原语版）：
//! - **第一层 [`DomainWatchEpochs`]**：零侧表粗域 One-Shot 分片原子版本号表（`WATCH_CATEGORY` /
//!   `WATCH_FACE` / `WATCH_DISPLAY` / `WATCH_INVISIBILITY`），服务于 WordWrap / Face / Display / Invisibility；
//! - **第二层 [`WatchParkingLot`]**：256 桶 ParkingLot 风格统一精确唤醒表（对标 Windows `WaitOnAddress` /
//!   `WakeByAddressAll`），以 64-bit [`WatchKey`] 低 2 位无碰撞统一承载堆对象（`0b00`）与 `LispSymbol`
//!   三槽（`0b01`/`0b10`/`0b11`），桶内仅存放 8 字节弱唤醒柄 [`WatchHandle`]（`Weak<AtomicU64>`），
//!   彻底无业务 `Action` 枚举、无回调重入、无反注册逻辑，LRU 淘汰或对象 Drop 自动失效。

use std::sync::atomic::{AtomicU16, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::intern::SymId;
use crate::symbol::Obarray;
use crate::tagged::cons_cell::sink::ConsSlot;
use crate::tagged::header::{
    GcHeader, WATCH_CATEGORY, WATCH_DISPLAY, WATCH_DOMAIN_MASK, WATCH_FACE, WATCH_HAS_LOT,
    WATCH_INVISIBILITY, is_heap_object_slot_watch_inhibited,
    mark_heap_object_slot_watch_inhibited,
};
use crate::tagged::value::{TAG_MASK, TaggedValue};
use crate::tagged::SymbolMode;

/// 单个堆对象上局部槽位监听连续未命中达到该阈值后，触发 L2 粘性禁用（`SLOT_WATCH_INHIBITED`），
/// 熄灭 `WATCH_HAS_LOT` 恢复热写零开销，彻底杜绝无关槽高频空转与退化重挂乒乓。
pub(crate) const SLOT_WATCH_MISS_LIMIT: u16 = 256;

/// Layer 1 粗域位掩码（按需校验，避免无关粗域变更误杀单一域缓存）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct DomainMask(u8);

impl DomainMask {
    pub const NONE: Self = Self(0);
    pub const CATEGORY: Self = Self(WATCH_CATEGORY);
    pub const FACE: Self = Self(WATCH_FACE);
    pub const DISPLAY: Self = Self(WATCH_DISPLAY);
    pub const INVISIBILITY: Self = Self(WATCH_INVISIBILITY);
    pub const ALL: Self = Self(WATCH_DOMAIN_MASK);

    #[inline(always)]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & WATCH_DOMAIN_MASK)
    }

    #[inline(always)]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl std::ops::BitOr for DomainMask {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for DomainMask {
    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl std::ops::BitAnd for DomainMask {
    type Output = Self;

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// 统一逻辑槽位/键标识（64-bit，映射至 64-bit 位图/Bloom 保守单 Wake 掩码）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct WatchSlotId(pub u64);

impl WatchSlotId {
    /// 单槽 64-bit 位图签名（`k = 1` 折叠：`0..64` 严格无碰撞，大容器单槽误命中率 `1/64`）。
    #[inline(always)]
    pub const fn bit_mask(self) -> u64 {
        1u64 << (self.0 & 63)
    }
}

/// 连续槽区间 `[lo..=hi]`（闭区间）的 O(1) 64-bit 循环位掩码（零溢出、3 条位运算指令）。
#[inline(always)]
pub const fn range_mask_u64(lo: u64, hi: u64) -> u64 {
    if lo > hi {
        return 0;
    }
    let span = hi - lo;
    if span >= 63 {
        return u64::MAX;
    }
    let base = (1u64 << (span + 1)) - 1;
    base.rotate_left((lo & 63) as u32)
}

/// `CharTableObj` 无碰撞槽位枚举：
/// - 全部 17 个 Unicode 平面（`Contents(0..17)`）及 `Contents(17..55)` 独占 bits `0..55`；
/// - 高位内部平面 `Contents(55..64)` 折叠至 bits `46..55`；
/// - bit `55` 专用于深层 `SubCharTable` 原地写入冒泡到根表（[`Self::SUBTABLE_WRITE_MASK`]），
///   仅唤醒整表监听者（`u64::MAX`），与 `Content` / `Default` / `Parent` / `Ascii` / `Extra` 0% 碰撞；
/// - `Default`/`Parent`/`Purpose`/`Ascii`/`Extra(0..=3)` 独占 bits `56..=63`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CharTableSlot {
    Default,
    Parent,
    Purpose,
    Ascii,
    Content(u8),
    Extra(u16),
}

impl CharTableSlot {
    /// `CharTableObj::contents[0..64]` 全覆盖掩码（bits `0..55`，绝不误杀表头、`extras` 与 `SUBTABLE_WRITE_MASK`）。
    pub const ALL_CONTENTS_MASK: u64 = range_mask_u64(0, 54);
    /// 深层 `SubCharTable` 原地写冒泡位（bit 55）：仅命中整表监听（`u64::MAX`），不误伤单字符/ASCII 路径监听。
    pub const SUBTABLE_WRITE_MASK: u64 = 1u64 << 55;
    /// `CharTableObj::extras[..]` 全覆盖掩码（bits `60..64`，绝不误杀 `contents` 与表头槽）。
    pub const ALL_EXTRAS_MASK: u64 = range_mask_u64(60, 63);

    #[inline(always)]
    pub const fn bit_index(self) -> u32 {
        match self {
            Self::Default => 56,
            Self::Parent => 57,
            Self::Purpose => 58,
            Self::Ascii => 59,
            Self::Content(idx) => {
                assert!(idx < 64, "CharTableSlot::Content index out of range (0..64)");
                if idx < 55 {
                    idx as u32
                } else {
                    46 + ((idx - 55) as u32)
                }
            }
            Self::Extra(idx) => match idx {
                0 => 60,
                1 => 61,
                2 => 62,
                _ => 63,
            },
        }
    }

    #[inline(always)]
    pub const fn bit_mask(self) -> u64 {
        1u64 << self.bit_index()
    }

    /// 顶层 `contents[lo..=hi]`（`0 <= lo <= hi < 64`）的合并位掩码。
    #[inline]
    pub const fn contents_range_mask(lo: usize, hi: usize) -> u64 {
        if lo > hi || lo >= 64 {
            return 0;
        }
        let end = if hi >= 64 { 63 } else { hi };
        let mut mask = 0u64;
        if lo < 55 {
            let low_end = if end < 55 { end } else { 54 };
            mask |= range_mask_u64(lo as u64, low_end as u64);
        }
        if end >= 55 {
            let high_start = if lo >= 55 { lo } else { 55 };
            mask |= range_mask_u64(46 + (high_start - 55) as u64, 46 + (end - 55) as u64);
        }
        mask
    }
}

/// `StringObj` 两槽精确隔离：修改字节内容与修改文本属性互不误唤醒。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StringSlot {
    Bytes,
    TextProps,
}

impl StringSlot {
    #[inline(always)]
    pub const fn bit_mask(self) -> u64 {
        match self {
            Self::Bytes => 1u64 << 0,
            Self::TextProps => 1u64 << 1,
        }
    }
}

/// `LispSymbol` 三槽选择器。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SymbolSlot {
    Function,
    Value,
    Plist,
}

/// 安全值级堆监听目标（调用方无需手动解 tag 或接触 `unsafe &GcHeader`）。
#[derive(Clone, Copy, Debug)]
pub enum HeapWatchTarget {
    /// 整堆对象（`slot_mask = u64::MAX`）；立即数自动返回 [`WatchResult::Immutable`]。
    Object(TaggedValue),
    /// `Vector` / `Record` / `SubCharTable` 单个逻辑下标槽。
    Index { object: TaggedValue, index: usize },
    /// `ConsCell` 独立 `Car` / `Cdr` 槽。
    Cons { cell: TaggedValue, slot: ConsSlot },
    /// `CharTableObj` 固定表头 / 顶层 64 槽 / `extras` 槽。
    CharTable {
        table: TaggedValue,
        slot: CharTableSlot,
    },
    /// `HashTableObj` 按键哈希（对尚不存在的键同样生效，支持否定命中监听）。
    HashKey { table: TaggedValue, key_hash: u64 },
    /// `StringObj` 字节内容或文本属性槽。
    String {
        string: TaggedValue,
        slot: StringSlot,
    },
}

impl HeapWatchTarget {
    #[inline(always)]
    fn owner_value(self) -> TaggedValue {
        match self {
            Self::Object(v)
            | Self::Index { object: v, .. }
            | Self::Cons { cell: v, .. }
            | Self::CharTable { table: v, .. }
            | Self::HashKey { table: v, .. }
            | Self::String { string: v, .. } => v,
        }
    }
}

/// 监听挂载结果（仅保留真实运行时状态；类型/槽不匹配、越界或未安装堆一律 Fail-Fast `panic!`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchResult {
    /// 已成功挂载并点亮门控位。
    Armed,
    /// 目标为立即数（fixnum / `nil` / `t` 等），天然不可变，无需监听。
    Immutable,
    /// 该对象已因高频写无关槽被粘性禁用局部槽位监听（`SLOT_WATCH_INHIBITED`）。
    /// 调用方可按场景决策：保真缓存降级整对象，IC / JIT 降级 Megamorphic。
    Inhibited,
}

/// 粗域分片槽数（64 槽，覆盖高频 Face / Display 对象地址哈希，抑制跨核伪共享）。
pub const WATCH_SHARDS: usize = 64;
/// 精确监听侧表桶数（与 `StringPropSideTable` 同构，256 个独立 64B 对齐 `RwLock` 桶）。
const WATCH_LOT_BUCKETS: usize = 256;
/// 64-bit Fibonacci 乘法哈希常量（用于将对齐地址/键均匀分散到分片与桶中）。
const FIB_HASH_MULT: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
fn shard_index(addr: usize) -> usize {
    (((addr as u64).wrapping_shr(3).wrapping_mul(FIB_HASH_MULT)) >> 58) as usize
}

/// 布局/显示缓存一次性抓取的四域版本号快照（32B `Copy`，零堆分配）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayEpochSnapshot {
    pub face: u64,
    pub display: u64,
    pub category: u64,
    pub invisibility: u64,
}

/// 归属于单个 `TaggedHeap` 的第一层粗域 One-Shot 原子版本号表。
///
/// 使用 `#[repr(align(64))]` 独占缓存行；在 `TaggedHeap` 内通过 `Arc<DomainWatchEpochs>`
/// 持有，既保持 `align_of::<TaggedHeap>() == 8` 的冻结布局契约，又允许后台线程持
/// `Weak<DomainWatchEpochs>` 无锁、无 TLS 跨线程判脏。
#[repr(align(64))]
pub struct DomainWatchEpochs {
    /// Face 域分片版本号（供未来按地址分片精细校验）。
    pub face: [AtomicU64; WATCH_SHARDS],
    /// Display 域分片版本号。
    pub display: [AtomicU64; WATCH_SHARDS],
    /// Face 域全局汇总版本号（供 `DisplayEpochSnapshot` O(1) 校验）。
    pub face_global: AtomicU64,
    /// Display 域全局汇总版本号。
    pub display_global: AtomicU64,
    /// Category 域全局版本号（WordWrap / `char-category-set`）。
    pub category: AtomicU64,
    /// Invisibility 域全局版本号（`buffer-invisibility-spec`）。
    pub invisibility: AtomicU64,
    /// 有界图打标溢出计数器（与 `DisplayWatchSnapshot::overflow_epoch` 同步，支持跨线程无 TLS 校验）。
    pub overflow: AtomicU64,
}

impl Default for DomainWatchEpochs {
    fn default() -> Self {
        Self::new()
    }
}

impl DomainWatchEpochs {
    pub const fn new() -> Self {
        #[allow(clippy::declare_interior_mutable_const)]
        const ZERO: AtomicU64 = AtomicU64::new(0);
        Self {
            face: [ZERO; WATCH_SHARDS],
            display: [ZERO; WATCH_SHARDS],
            face_global: AtomicU64::new(0),
            display_global: AtomicU64::new(0),
            category: AtomicU64::new(0),
            invisibility: AtomicU64::new(0),
            overflow: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn snapshot(&self) -> DisplayEpochSnapshot {
        DisplayEpochSnapshot {
            face: self.face_global.load(Ordering::Acquire),
            display: self.display_global.load(Ordering::Acquire),
            category: self.category.load(Ordering::Acquire),
            invisibility: self.invisibility.load(Ordering::Acquire),
        }
    }

    #[inline(always)]
    pub fn category_epoch(&self) -> u64 {
        self.category.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn face_global_epoch(&self) -> u64 {
        self.face_global.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn display_global_epoch(&self) -> u64 {
        self.display_global.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn invisibility_epoch(&self) -> u64 {
        self.invisibility.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn overflow_epoch(&self) -> u64 {
        self.overflow.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn bump_overflow(&self) -> u64 {
        self.overflow.fetch_add(1, Ordering::Release).wrapping_add(1)
    }

    /// 无锁、无 TLS 校验给定 `domains` 粗域与图打标溢出计数相对快照是否未变化。
    #[inline]
    pub fn unchanged_for(&self, domains: DomainMask, snap: &DisplayWatchSnapshot) -> bool {
        if self.overflow_epoch() != snap.overflow_epoch {
            return false;
        }
        if domains.contains(DomainMask::FACE) && self.face_global_epoch() != snap.epochs.face {
            return false;
        }
        if domains.contains(DomainMask::DISPLAY)
            && self.display_global_epoch() != snap.epochs.display
        {
            return false;
        }
        if domains.contains(DomainMask::CATEGORY)
            && self.category_epoch() != snap.epochs.category
        {
            return false;
        }
        if domains.contains(DomainMask::INVISIBILITY)
            && self.invisibility_epoch() != snap.epochs.invisibility
        {
            return false;
        }
        true
    }

    #[inline(always)]
    pub fn face_shard_epoch(&self, addr: usize) -> u64 {
        self.face[shard_index(addr)].load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn display_shard_epoch(&self, addr: usize) -> u64 {
        self.display[shard_index(addr)].load(Ordering::Acquire)
    }

    /// 直接推进 category 域版本号（供显式批量通知或单测使用）。
    #[inline(always)]
    pub fn bump_category(&self) -> u64 {
        self.category.fetch_add(1, Ordering::Release).wrapping_add(1)
    }

    /// 按位直接推进指定粗域的全局版本号（供 `LispSymbol::SYM_WATCH_DISPLAY_EPOCH`
    /// 值槽/属性表变更或未建槽符号首次初始化唤醒布局缓存）。
    #[cold]
    #[inline(never)]
    pub fn bump_domains(&self, mask: u8) {
        if (mask & WATCH_FACE) != 0 {
            self.face_global.fetch_add(1, Ordering::Release);
        }
        if (mask & WATCH_CATEGORY) != 0 {
            self.category.fetch_add(1, Ordering::Release);
        }
        if (mask & WATCH_DISPLAY) != 0 {
            self.display_global.fetch_add(1, Ordering::Release);
        }
        if (mask & WATCH_INVISIBILITY) != 0 {
            self.invisibility.fetch_add(1, Ordering::Release);
        }
    }

    /// One-Shot 消耗 `hdr.watch_mask` 中的粗域监视位（bits 1..=4），并按位推进对应原子版本号。
    ///
    /// 返回本次实际消费掉的粗域位掩码；保留 bit 0（旧 `Observed` 兼容位）与 bit 7（`WATCH_HAS_LOT`）。
    #[cold]
    #[inline(never)]
    pub fn fire_domain_bits(&self, hdr: &GcHeader, addr: usize) -> u8 {
        let prev = hdr
            .watch_mask()
            .fetch_and(!WATCH_DOMAIN_MASK, Ordering::AcqRel);
        let fired = prev & WATCH_DOMAIN_MASK;
        if fired == 0 {
            return 0;
        }
        let s = shard_index(addr);
        if (fired & WATCH_FACE) != 0 {
            self.face[s].fetch_add(1, Ordering::Release);
            self.face_global.fetch_add(1, Ordering::Release);
        }
        if (fired & WATCH_CATEGORY) != 0 {
            self.category.fetch_add(1, Ordering::Release);
        }
        if (fired & WATCH_DISPLAY) != 0 {
            self.display[s].fetch_add(1, Ordering::Release);
            self.display_global.fetch_add(1, Ordering::Release);
        }
        if (fired & WATCH_INVISIBILITY) != 0 {
            self.invisibility.fetch_add(1, Ordering::Release);
        }
        fired
    }
}

/// 统一 64-bit 精确监听键（低 2 位区分堆对象与 Symbol 三槽，零碰撞）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct WatchKey(usize);

impl WatchKey {
    const TAG_MASK: usize = 0b11;
    const TAG_HEAP_OBJECT: usize = 0b00;
    const TAG_SYMBOL_FN: usize = 0b01;
    const TAG_SYMBOL_VAL: usize = 0b10;
    const TAG_SYMBOL_PLIST: usize = 0b11;

    /// 堆对象地址键（对象按 >= 8B 对齐，低 2 位必为 `0b00`）。
    #[inline(always)]
    pub fn heap_object(addr: usize) -> Self {
        debug_assert_eq!(addr & Self::TAG_MASK, Self::TAG_HEAP_OBJECT);
        Self(addr)
    }

    #[inline(always)]
    pub const fn symbol_fn(sym: SymId) -> Self {
        Self(((sym.0 as usize) << 2) | Self::TAG_SYMBOL_FN)
    }

    #[inline(always)]
    pub const fn symbol_val(sym: SymId) -> Self {
        Self(((sym.0 as usize) << 2) | Self::TAG_SYMBOL_VAL)
    }

    #[inline(always)]
    pub const fn symbol_plist(sym: SymId) -> Self {
        Self(((sym.0 as usize) << 2) | Self::TAG_SYMBOL_PLIST)
    }

    #[inline(always)]
    pub const fn raw(self) -> usize {
        self.0
    }

    #[inline(always)]
    pub const fn is_heap_object(self) -> bool {
        (self.0 & Self::TAG_MASK) == Self::TAG_HEAP_OBJECT
    }

    #[inline(always)]
    pub const fn is_symbol_fn(self) -> bool {
        (self.0 & Self::TAG_MASK) == Self::TAG_SYMBOL_FN
    }
}

/// 监听者持有的所有权信号（对标 `WaitOnAddress` / futex 事件计数 word）。
///
/// - 缓存条目、ITU 原型、MiniJIT / Cranelift 编译单元各自持有一枚 `WatchSignal`；
/// - 既可当 One-Shot 失效标志（初始 0，查 `is_dirty()` 即 `epoch() != 0`），
///   也可当局部版本号（比对 `epoch() == snapshot`）；
/// - 监听者被 LRU 淘汰或 Drop 时，所有已挂入 `WatchParkingLot` 的 [`WatchHandle`] 自动失效，
///   彻底免去反注册操作与锁争用。
#[derive(Clone, Debug)]
pub struct WatchSignal(Arc<AtomicU64>);

impl Default for WatchSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl WatchSignal {
    #[inline]
    pub fn new() -> Self {
        Self(Arc::new(AtomicU64::new(0)))
    }

    /// 读取当前事件计数（`Acquire`，与写侧 `wake_all` 的 `Release` 配对）。
    #[inline(always)]
    pub fn epoch(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    /// 自创建以来是否已被 `wake_all` 唤醒至少一次（`epoch() != 0`）。
    #[inline(always)]
    pub fn is_dirty(&self) -> bool {
        self.epoch() != 0
    }

    /// 返回底层稳定 `AtomicU64` 指针（供 MiniJIT / Cranelift 机器码直接内联判脏）。
    #[inline(always)]
    pub fn as_ptr(&self) -> *const AtomicU64 {
        Arc::as_ptr(&self.0)
    }

    /// 派生 8 字节弱唤醒柄以挂入 `WatchParkingLot`。
    #[inline]
    pub fn handle(&self) -> WatchHandle {
        WatchHandle(Arc::downgrade(&self.0))
    }

    /// 显式推进一次信号计数（供手动失效/重置使用）。
    #[inline]
    pub fn bump(&self) -> u64 {
        self.0.fetch_add(1, Ordering::Release).wrapping_add(1)
    }

    /// 严格模式挂接堆目标（面向 IC / JIT）：
    /// - 遇到 `SLOT_WATCH_INHIBITED` 原样返回 [`WatchResult::Inhibited`]；
    /// - 目标与对象类型不匹配、槽位越界或当前线程未安装堆一律 Fail-Fast `panic!`。
    #[inline]
    pub fn watch(&self, target: HeapWatchTarget) -> WatchResult {
        use crate::tagged::header::{VecLikeHeader, VecLikeType};

        let (owner, slot_mask) = match target {
            HeapWatchTarget::Object(val) => {
                if !val.is_heap_object() {
                    return WatchResult::Immutable;
                }
                (val, u64::MAX)
            }
            HeapWatchTarget::Index { object, index } => {
                assert!(
                    object.is_veclike(),
                    "HeapWatchTarget::Index requires Vector, Record, or SubCharTable"
                );
                let addr = object.bits() & !TAG_MASK;
                // SAFETY: `object.is_veclike()` 证明非空对齐地址指向存活 `VecLikeHeader`。
                let tag = unsafe { (*(addr as *const VecLikeHeader)).type_tag };
                assert!(
                    matches!(
                        tag,
                        VecLikeType::Vector | VecLikeType::Record | VecLikeType::SubCharTable
                    ),
                    "HeapWatchTarget::Index requires Vector, Record, or SubCharTable, got {tag:?}"
                );
                (object, WatchSlotId(index as u64).bit_mask())
            }
            HeapWatchTarget::Cons { cell, slot } => {
                assert!(cell.is_cons(), "HeapWatchTarget::Cons requires a cons cell");
                (cell, 1u64 << (slot as u8))
            }
            HeapWatchTarget::CharTable { table, slot } => {
                assert!(
                    table.is_char_table(),
                    "HeapWatchTarget::CharTable requires a char-table"
                );
                (table, slot.bit_mask())
            }
            HeapWatchTarget::HashKey { table, key_hash } => {
                assert!(
                    table.is_hash_table(),
                    "HeapWatchTarget::HashKey requires a hash-table"
                );
                (table, WatchSlotId(key_hash).bit_mask())
            }
            HeapWatchTarget::String { string, slot } => {
                assert!(
                    string.is_string(),
                    "HeapWatchTarget::String requires a string"
                );
                (string, slot.bit_mask())
            }
        };

        let addr = owner.bits() & !TAG_MASK;
        assert!(addr != 0, "watch target has null heap object address");
        // SAFETY: `owner` 已校验为存活堆对象，偏移 0 为 `GcHeader`。
        let hdr = unsafe { &*(addr as *const GcHeader) };
        super::gc_thread::watch_heap_object_mask(addr, hdr, slot_mask, self.handle())
            .expect("WatchSignal::watch requires an installed TaggedHeap")
    }

    /// 保真模式挂接堆目标（面向 MV / `CharTable` 缓存）：
    /// 若目标对象的局部槽位监听已被粘性禁用，自动降级为整对象 One-Shot 监听（永不返回 `Inhibited`）。
    #[inline]
    pub fn watch_or_object(&self, target: HeapWatchTarget) -> WatchResult {
        match self.watch(target) {
            WatchResult::Inhibited => self.watch(HeapWatchTarget::Object(target.owner_value())),
            other => other,
        }
    }

    /// 挂接 `LispSymbol` 三槽（`Function` / `Value` / `Plist`）；未安装堆直接 `panic!`。
    #[inline]
    pub fn watch_symbol(&self, obarray: &mut Obarray, id: SymId, slot: SymbolSlot) {
        let armed = match slot {
            SymbolSlot::Function => obarray.watch_symbol_fn(id, self.handle()),
            SymbolSlot::Value => obarray.watch_symbol_val(id, self.handle()),
            SymbolSlot::Plist => obarray.watch_symbol_plist(id, self.handle()),
        };
        assert!(armed, "WatchSignal::watch_symbol requires an installed TaggedHeap");
    }

    /// 只读 `&Obarray` 变体：仅当 `id` 已建槽时挂接并返回 `true`，尚未建槽返回 `false`；
    /// 若槽已存在但未安装堆则直接 `panic!`。
    #[inline]
    pub fn watch_existing_symbol(&self, obarray: &Obarray, id: SymId, slot: SymbolSlot) -> bool {
        match slot {
            SymbolSlot::Function => obarray.watch_existing_symbol_fn_checked(id, self.handle()),
            SymbolSlot::Value => obarray.watch_existing_symbol_val_checked(id, self.handle()),
            SymbolSlot::Plist => obarray.watch_existing_symbol_plist_checked(id, self.handle()),
        }
    }

    /// 组合助手：沿 `parent` 链为 `CharTable` 订阅纯 ASCII 路径（自动保真降级；非 char-table 直接 `panic!`）。
    #[inline]
    pub fn watch_char_table_ascii(&self, table: TaggedValue, mode: SymbolMode) {
        crate::chartab::watch_char_table_ascii_path(self, table, mode);
    }

    /// 组合助手：沿 `parent` 链为 `CharTable`（典型如 `syntax-table`）订阅纯 ASCII 路径，
    /// 并同步监听 `0..128` 槽位内各 `Cons` 条目（捕获 `(setcar (aref st ?a) n)` 原地修改）。
    #[inline]
    pub fn watch_char_table_ascii_with_cons(&self, table: TaggedValue, mode: SymbolMode) {
        crate::chartab::watch_char_table_ascii_with_cons_path(self, table, mode);
    }

    /// 组合助手：沿 `parent` 链为 `CharTable` 订阅整表变更（O(1) 根表挂接，覆盖全部深层子表写入；非 char-table 直接 `panic!`）。
    #[inline]
    pub fn watch_char_table_whole(&self, table: TaggedValue, mode: SymbolMode) {
        crate::chartab::watch_char_table_whole_path(self, table, mode);
    }

    /// 组合助手：沿 `parent` 链为 `CharTable` 订阅单字符 `ch` 完整查找路径（非 char-table 直接 `panic!`）。
    #[inline]
    pub fn watch_char_table_char(&self, table: TaggedValue, ch: i64, mode: SymbolMode) {
        crate::chartab::watch_char_table_char_path(self, table, ch, mode);
    }
}

/// 挂入 `WatchParkingLot` 桶内的 8 字节弱唤醒柄（零业务枚举、零回调、零悬空）。
#[derive(Clone, Debug)]
#[repr(transparent)]
pub struct WatchHandle(Weak<AtomicU64>);

static_assertions::assert_eq_size!(WatchHandle, usize);

impl WatchHandle {
    #[inline(always)]
    fn ptr_eq(&self, other: &Self) -> bool {
        Weak::ptr_eq(&self.0, &other.0)
    }

    #[inline(always)]
    fn is_alive(&self) -> bool {
        self.0.strong_count() > 0
    }

    #[inline(always)]
    fn wake(self) -> bool {
        if let Some(cell) = self.0.upgrade() {
            cell.fetch_add(1, Ordering::Release);
            true
        } else {
            false
        }
    }
}

/// 单条监听记录：仅 16 字节（8B 64-bit 槽位位图/Bloom 掩码 + 8B 弱唤醒柄）。
#[derive(Clone, Debug)]
struct SlotWatcher {
    /// `u64::MAX` 表示整对象或 Symbol 监听；其余非零掩码表示 64-bit 槽位 Bloom 签名。
    slot_mask: u64,
    handle: WatchHandle,
}

static_assertions::assert_eq_size!(SlotWatcher, [usize; 2]);

struct WatchSlot {
    /// 所有存活 watcher 的 `slot_mask` 按位或（汇总 Bloom，读锁 1 条 `AND` 快拒）。
    union_mask: u64,
    /// 连续无关槽未命中计数（仅在 partial watch 读锁快拒时递增，达到阈值触发 L2 粘性禁用）。
    miss_streak: AtomicU16,
    /// 扁平监听者列表（同对象通常 1~4 个消费者，同消费者多槽按 `Weak::ptr_eq` 折叠为 1 条）。
    watchers: SmallVec<[SlotWatcher; 2]>,
}

#[repr(align(64))]
struct WatchBucket {
    lock: RwLock<FxHashMap<WatchKey, WatchSlot>>,
}

impl WatchBucket {
    fn new() -> Self {
        Self {
            lock: RwLock::new(FxHashMap::default()),
        }
    }
}

/// 归属于单个 `TaggedHeap` 的 256 桶 `WaitOnAddress` 风格统一精确唤醒表。
///
/// 仅暴露 3 个正交原语：
/// 1. [`Self::watch`]：将 8B [`WatchHandle`] 挂到 `key` 下并在锁内点亮门控 bit；
/// 2. [`Self::wake_all`]：One-Shot 摘除 `key`、锁内清门控 bit、放锁后对所有存活信号原子 `+1`；
/// 3. [`Self::forget_unlocked`]：STW Sweep 回收从未触发写入的死对象时免锁移除键防 ABA。
pub struct WatchParkingLot {
    buckets: Box<[WatchBucket]>,
    /// 当前驻留的堆对象精确监听条目数（不含 Symbol 监听），供 `ConsBlock::sweep_intervals`
    /// 在无堆精确监听时 O(1) 跳过死格 `WATCH_HAS_LOT` 检查。
    heap_entry_count: AtomicUsize,
}

impl Default for WatchParkingLot {
    fn default() -> Self {
        Self::new()
    }
}

impl WatchParkingLot {
    pub fn new() -> Self {
        let mut buckets = Vec::with_capacity(WATCH_LOT_BUCKETS);
        for _ in 0..WATCH_LOT_BUCKETS {
            buckets.push(WatchBucket::new());
        }
        Self {
            buckets: buckets.into_boxed_slice(),
            heap_entry_count: AtomicUsize::new(0),
        }
    }

    /// 侧表中是否存在任何堆对象（Cons / VecLike / String）精确监听条目。
    #[inline(always)]
    pub fn has_heap_entries(&self) -> bool {
        self.heap_entry_count.load(Ordering::Relaxed) != 0
    }

    #[inline(always)]
    fn bucket_index(key: WatchKey) -> usize {
        // 对齐堆地址低 3 位为 0、Symbol 键低 2 位为 tag；右移 2 位再乘 Fibonacci 常量取高 8 位。
        (((key.0 as u64).wrapping_shr(2).wrapping_mul(FIB_HASH_MULT)) >> 56) as usize
    }

    /// 原语 1（通用整键版）：将 `handle` 以 `u64::MAX` 挂到 `key` 下，并在持桶写锁期间点亮门控位 `bit`。
    #[inline]
    pub fn watch(&self, key: WatchKey, mask_byte: &AtomicU8, bit: u8, handle: WatchHandle) {
        self.watch_slot_internal(key, None, mask_byte, bit, u64::MAX, handle);
    }

    /// 原语 1（堆对象整对象便捷版）：将 `handle` 以 `u64::MAX` 挂到堆对象 `addr` 下。
    #[inline]
    pub fn watch_heap_object(&self, addr: usize, hdr: &GcHeader, handle: WatchHandle) {
        let _ = self.watch_heap_mask(addr, hdr, u64::MAX, handle);
    }

    /// 原语 1（堆对象 64-bit 槽位掩码版）：
    /// - 若 `slot_mask != u64::MAX` 且对象冷头已置位 `SLOT_WATCH_INHIBITED`，免锁直接返回 [`WatchResult::Inhibited`]；
    /// - 同一消费者的多个槽位按 `Weak::ptr_eq` 自动合并为 1 条 16B `SlotWatcher`。
    #[inline]
    pub fn watch_heap_mask(
        &self,
        addr: usize,
        hdr: &GcHeader,
        slot_mask: u64,
        handle: WatchHandle,
    ) -> WatchResult {
        assert!(slot_mask != 0, "watch_heap_mask requires non-zero slot_mask");
        if slot_mask != u64::MAX {
            // SAFETY: 调用方保证 `hdr` 为存活堆对象头（假地址单测中 `addr != hdr` 自动返回 false）。
            if unsafe { is_heap_object_slot_watch_inhibited(addr, hdr) } {
                return WatchResult::Inhibited;
            }
        }
        self.watch_slot_internal(
            WatchKey::heap_object(addr),
            Some((addr, hdr)),
            hdr.watch_mask(),
            WATCH_HAS_LOT,
            slot_mask,
            handle,
        )
    }

    fn watch_slot_internal(
        &self,
        key: WatchKey,
        heap_hdr: Option<(usize, &GcHeader)>,
        mask_byte: &AtomicU8,
        bit: u8,
        slot_mask: u64,
        handle: WatchHandle,
    ) -> WatchResult {
        let mut map = self.buckets[Self::bucket_index(key)].lock.write();
        if slot_mask != u64::MAX
            && let Some((addr, hdr)) = heap_hdr
            && unsafe { is_heap_object_slot_watch_inhibited(addr, hdr) }
        {
            return WatchResult::Inhibited;
        }
        let mut inserted_new = false;
        let slot = map.entry(key).or_insert_with(|| {
            inserted_new = true;
            WatchSlot {
                union_mask: 0,
                miss_streak: AtomicU16::new(0),
                watchers: SmallVec::new(),
            }
        });
        if !inserted_new {
            slot.watchers.retain(|w| w.handle.is_alive());
        }
        if let Some(existing) = slot
            .watchers
            .iter_mut()
            .find(|existing| existing.handle.ptr_eq(&handle))
        {
            existing.slot_mask |= slot_mask;
        } else {
            slot.watchers.push(SlotWatcher { slot_mask, handle });
        }
        let mut union_mask = 0u64;
        for w in &slot.watchers {
            union_mask |= w.slot_mask;
        }
        slot.union_mask = union_mask;
        slot.miss_streak.store(0, Ordering::Relaxed);
        if inserted_new && key.is_heap_object() {
            self.heap_entry_count.fetch_add(1, Ordering::Relaxed);
        }
        // 在桶写锁内 Release 置位，配对 `wake_mask` / `wake_all` 在同桶写锁内的摘除与清位，杜绝丢失通知。
        mask_byte.fetch_or(bit, Ordering::Release);
        WatchResult::Armed
    }

    /// 原语 2（整键全唤醒，供 Symbol 三槽与兼容调用使用）：
    /// 持桶写锁摘除条目并清位后**立即放锁**，随后在锁外对所有存活信号执行原子 `+1`。
    #[cold]
    #[inline(never)]
    pub fn wake_all(&self, key: WatchKey, mask_byte: &AtomicU8, bit: u8) -> usize {
        let taken = {
            let mut map = self.buckets[Self::bucket_index(key)].lock.write();
            let slot = map.remove(&key);
            if slot.is_some() && key.is_heap_object() {
                self.heap_entry_count.fetch_sub(1, Ordering::Relaxed);
            }
            mask_byte.fetch_and(!bit, Ordering::AcqRel);
            slot
        };
        let Some(slot) = taken else {
            return 0;
        };
        let mut woken = 0usize;
        for w in slot.watchers {
            if w.handle.wake() {
                woken += 1;
            }
        }
        woken
    }

    /// 便捷入口：唤醒堆对象 `addr` 上的全部监听者（`dirty_mask = u64::MAX`）。
    #[cold]
    #[inline(never)]
    pub fn wake_heap_object(&self, addr: usize, hdr: &GcHeader) -> usize {
        self.wake_heap_mask(addr, hdr, u64::MAX)
    }

    /// 原语 2（64-bit Bloom 保守单 Wake / 区间 / 全对象统一入口）：
    /// - `dirty_mask == 0`：立即返回 0，零锁、不计 miss；
    /// - `dirty_mask == u64::MAX`：直接整项摘除并灭灯；
    /// - 局部 `dirty_mask`：
    ///   - L1：先拿桶读锁测 `(slot.union_mask & dirty_mask) == 0`，未命中直接递增 `miss_streak` 放锁返回；
    ///   - L2：连续未命中达到 [`SLOT_WATCH_MISS_LIMIT`] 时置冷头 `SLOT_WATCH_INHIBITED`、摘除全表并灭灯止血；
    ///   - 命中：拿桶写锁摘除 `(w.slot_mask & dirty_mask) != 0` 的 watcher，保留其余项并收缩 `union_mask`，
    ///     仅当全部清空时熄灭 `WATCH_HAS_LOT`，最后锁外批量原子 `+1` 唤醒。
    #[cold]
    #[inline(never)]
    pub fn wake_heap_mask(&self, addr: usize, hdr: &GcHeader, dirty_mask: u64) -> usize {
        if dirty_mask == 0 {
            return 0;
        }
        let key = WatchKey::heap_object(addr);
        if dirty_mask == u64::MAX {
            return self.wake_all(key, hdr.watch_mask(), WATCH_HAS_LOT);
        }

        let bucket = &self.buckets[Self::bucket_index(key)];
        // L1：读锁 + 64-bit union_mask 快拒
        let mut should_inhibit = false;
        let mut entry_missing = false;
        {
            let map = bucket.lock.read();
            if let Some(slot) = map.get(&key) {
                if (slot.union_mask & dirty_mask) == 0 {
                    let next_miss = slot
                        .miss_streak
                        .fetch_add(1, Ordering::Relaxed)
                        .saturating_add(1);
                    if next_miss < SLOT_WATCH_MISS_LIMIT {
                        return 0;
                    }
                    should_inhibit = true;
                }
            } else {
                entry_missing = true;
            }
        }

        if should_inhibit {
            return self.inhibit_and_wake_all(key, addr, hdr);
        }

        // 命中或缺失补清位：拿桶写锁精确处理
        let to_wake: SmallVec<[WatchHandle; 4]> = {
            let mut map = bucket.lock.write();
            let Some(slot) = map.get_mut(&key) else {
                if entry_missing || !map.contains_key(&key) {
                    hdr.watch_mask().fetch_and(!WATCH_HAS_LOT, Ordering::AcqRel);
                }
                return 0;
            };
            if (slot.union_mask & dirty_mask) == 0 {
                // 双重检查期间仍未命中（并发修改已收缩 union_mask）
                return 0;
            }
            let mut woken_handles: SmallVec<[WatchHandle; 4]> = SmallVec::new();
            let mut kept: SmallVec<[SlotWatcher; 2]> = SmallVec::new();
            let mut new_union = 0u64;
            for w in slot.watchers.drain(..) {
                if !w.handle.is_alive() {
                    continue;
                }
                if (w.slot_mask & dirty_mask) != 0 {
                    woken_handles.push(w.handle);
                } else {
                    new_union |= w.slot_mask;
                    kept.push(w);
                }
            }
            if kept.is_empty() {
                map.remove(&key);
                self.heap_entry_count.fetch_sub(1, Ordering::Relaxed);
                hdr.watch_mask().fetch_and(!WATCH_HAS_LOT, Ordering::AcqRel);
            } else {
                slot.watchers = kept;
                slot.union_mask = new_union;
                slot.miss_streak.store(0, Ordering::Relaxed);
            }
            woken_handles
        };

        let mut woken = 0usize;
        for handle in to_wake {
            if handle.wake() {
                woken += 1;
            }
        }
        woken
    }

    #[cold]
    #[inline(never)]
    fn inhibit_and_wake_all(&self, key: WatchKey, addr: usize, hdr: &GcHeader) -> usize {
        let taken = {
            let mut map = self.buckets[Self::bucket_index(key)].lock.write();
            let Some(slot) = map.get(&key) else {
                hdr.watch_mask().fetch_and(!WATCH_HAS_LOT, Ordering::AcqRel);
                return 0;
            };
            if slot.miss_streak.load(Ordering::Relaxed) < SLOT_WATCH_MISS_LIMIT {
                return 0;
            }
            // 先在冷头字节置粘性禁用位，再清空侧表条目并熄灭 `WATCH_HAS_LOT`（保证写热路径恢复 0 ns）。
            // SAFETY: 调用方保证 `hdr` 为存活堆对象头（`addr != hdr` 时为 no-op）。
            unsafe { mark_heap_object_slot_watch_inhibited(addr, hdr) };
            let removed = map.remove(&key);
            if removed.is_some() {
                self.heap_entry_count.fetch_sub(1, Ordering::Relaxed);
            }
            hdr.watch_mask().fetch_and(!WATCH_HAS_LOT, Ordering::AcqRel);
            removed
        };
        let Some(slot) = taken else {
            return 0;
        };
        let mut woken = 0usize;
        for w in slot.watchers {
            if w.handle.wake() {
                woken += 1;
            }
        }
        woken
    }

    /// 原语 3：GC STW Sweep 阶段免锁摘除单个死对象条目，并唤醒残留的存活弱监听者。
    ///
    /// 死亡即唤醒保证了所有非 GC 根的 raw-bits 弱键缓存（如 `SYNTAX_FLAT_ASCII_*` /
    /// `FOLD_LITERAL_PLAN_CACHE`）在对象死亡且槽位即将复用时自动失效，彻底杜绝地址复用 ABA。
    #[inline]
    pub fn forget_unlocked(&mut self, key: WatchKey) -> bool {
        let Some(slot) = self.buckets[Self::bucket_index(key)]
            .lock
            .get_mut()
            .remove(&key)
        else {
            return false;
        };
        if key.is_heap_object() {
            let cur = self.heap_entry_count.get_mut();
            *cur = cur.saturating_sub(1);
        }
        for w in slot.watchers {
            let _ = w.handle.wake();
        }
        true
    }

    /// 线程安全摘除（供无 `&mut TaggedHeap` 的冷路径清理使用，如死 Symbol 释放）；
    /// 放锁后唤醒残留的存活弱监听者防地址/SymId 复用 ABA。
    #[inline]
    pub fn forget(&self, key: WatchKey) -> bool {
        let removed = {
            let mut map = self.buckets[Self::bucket_index(key)].lock.write();
            let slot = map.remove(&key);
            if slot.is_some() && key.is_heap_object() {
                self.heap_entry_count.fetch_sub(1, Ordering::Relaxed);
            }
            slot
        };
        let Some(slot) = removed else {
            return false;
        };
        for w in slot.watchers {
            let _ = w.handle.wake();
        }
        true
    }

    /// 清理已被回收的未驻留 Symbol 在三槽上残留的全部监听条目。
    pub fn forget_symbol(&self, sym: SymId) {
        let _ = self.forget(WatchKey::symbol_fn(sym));
        let _ = self.forget(WatchKey::symbol_val(sym));
        let _ = self.forget(WatchKey::symbol_plist(sym));
    }

    /// 全局函数表失效（如 static subr 覆写 / compiler override 切换）：
    /// 摘除并唤醒全部 `SymbolFn` 监听者（逐桶短持锁摘除，锁外执行原子 `+1`）。
    #[cold]
    #[inline(never)]
    pub fn wake_all_symbol_fn(&self) -> usize {
        let mut woken = 0usize;
        for bucket in self.buckets.iter() {
            let taken: Vec<WatchSlot> = {
                let mut map = bucket.lock.write();
                if map.is_empty() {
                    continue;
                }
                let keys: SmallVec<[WatchKey; 4]> = map
                    .keys()
                    .copied()
                    .filter(|k| k.is_symbol_fn())
                    .collect();
                keys.into_iter().filter_map(|k| map.remove(&k)).collect()
            };
            for slot in taken {
                for w in slot.watchers {
                    if w.handle.wake() {
                        woken += 1;
                    }
                }
            }
        }
        woken
    }

    /// 返回当前侧表活跃条目总数（诊断与测试用）。
    #[cfg(any(test, feature = "test-support"))]
    pub fn len(&self) -> usize {
        self.buckets.iter().map(|b| b.lock.read().len()).sum()
    }
}

/// 布局/显示/查询缓存统一的 48B 轻量失效快照（`Copy`，零堆分配、零 `cert_pool`、零 GC 根占用）。
///
/// 绑定：
/// - `heap_identity`：防止跨 World / 跨堆复用误判；
/// - `epochs`：四域广播条件变量版本号快照（`face` / `display` / `category` / `invisibility`）；
/// - `overflow_epoch`：线程本地有界图打标溢出计数器（若本次扫描中存在超过 `MAX_WATCH_GRAPH_NODES`
///   的超大病理堆图，自动递增值令 `unchanged()` 严格 fail-closed 返回 `false`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayWatchSnapshot {
    pub heap_identity: usize,
    pub epochs: DisplayEpochSnapshot,
    pub overflow_epoch: u64,
}

impl DisplayWatchSnapshot {
    /// 捕获当前线程已安装堆的四域显示监视快照（未安装堆时返回 `None`）。
    #[inline]
    pub fn capture() -> Option<Self> {
        super::gc_thread::current_display_watch_snapshot()
    }

    /// 校验当前堆与快照期间完全一致：同一堆、四域均未发生监听写、且未触发有界图打标溢出。
    #[inline]
    pub fn unchanged(&self) -> bool {
        super::gc_thread::current_display_watch_snapshot().is_some_and(|cur| cur == *self)
    }

    /// 仅校验调用方关心的 `domains` 位（外加 `heap_identity` 与 `overflow_epoch`），
    /// 避免修改无关粗域（如 `category-table`）误杀纯 `face` 缓存快照。
    #[inline]
    pub fn unchanged_for(&self, domains: DomainMask) -> bool {
        let Some(cur) = super::gc_thread::current_display_watch_snapshot() else {
            return false;
        };
        if cur.heap_identity != self.heap_identity || cur.overflow_epoch != self.overflow_epoch {
            return false;
        }
        if domains.contains(DomainMask::FACE) && cur.epochs.face != self.epochs.face {
            return false;
        }
        if domains.contains(DomainMask::DISPLAY) && cur.epochs.display != self.epochs.display {
            return false;
        }
        if domains.contains(DomainMask::CATEGORY) && cur.epochs.category != self.epochs.category {
            return false;
        }
        if domains.contains(DomainMask::INVISIBILITY)
            && cur.epochs.invisibility != self.epochs.invisibility
        {
            return false;
        }
        true
    }
}

/// 粗细统一的 O(1) 依赖凭证与协作取消令牌：
/// 同时涵括 Layer 1 零侧表静态粗域（`DomainMask`）与 Layer 2 动态精确 [`WatchSignal`]，
/// 为复杂缓存（如 `QueryCache` / `BodyBlockModel`）与结构化并发 `WatchScope` 提供统一判脏接口；
/// 携带 `Weak<DomainWatchEpochs>` 支持在未安装 Lisp 堆 TLS 的后台线程（如 Rayon `MvComputePool`）
/// 中通过 [`Self::is_valid_cross_thread`] 零锁安全判脏，且堆销毁后自动 fail-closed 判失效。
#[derive(Clone, Debug)]
pub struct WatchGuard {
    domains: DomainMask,
    domain_snap: DisplayWatchSnapshot,
    epochs_ref: Option<std::sync::Weak<DomainWatchEpochs>>,
    signal: Option<(WatchSignal, u64)>,
}

impl WatchGuard {
    /// 仅盯粗域（未设粗域时不持有 `Weak`，零额外分配）。
    #[inline]
    pub fn domains_only(domains: DomainMask) -> Option<Self> {
        let domain_snap = DisplayWatchSnapshot::capture()?;
        let epochs_ref = if domains.is_empty() {
            None
        } else {
            super::gc_thread::current_watch_epochs_weak()
        };
        Some(Self {
            domains,
            domain_snap,
            epochs_ref,
            signal: None,
        })
    }

    /// 仅盯精确 [`WatchSignal`]（抓取当前 `epoch` 作为基线，零粗域开销）。
    #[inline]
    pub fn from_signal(signal: WatchSignal) -> Self {
        let base_epoch = signal.epoch();
        Self {
            domains: DomainMask::NONE,
            domain_snap: DisplayWatchSnapshot {
                heap_identity: 0,
                epochs: DisplayEpochSnapshot::default(),
                overflow_epoch: 0,
            },
            epochs_ref: None,
            signal: Some((signal, base_epoch)),
        }
    }

    /// 粗细混合：抓取粗域快照与跨线程弱引用，并绑定精确信号基线。
    #[inline]
    pub fn combined(domains: DomainMask, signal: WatchSignal) -> Option<Self> {
        let domain_snap = DisplayWatchSnapshot::capture()?;
        let epochs_ref = if domains.is_empty() {
            None
        } else {
            super::gc_thread::current_watch_epochs_weak()
        };
        let base_epoch = signal.epoch();
        Some(Self {
            domains,
            domain_snap,
            epochs_ref,
            signal: Some((signal, base_epoch)),
        })
    }

    /// 读取绑定的精确信号引用（若有）。
    #[inline]
    pub fn signal(&self) -> Option<&WatchSignal> {
        self.signal.as_ref().map(|(sig, _)| sig)
    }

    /// 主线程 O(1) 统一判脏检查（同时覆盖精确信号与粗域掩码；未安装堆 TLS 时回退跨线程路径）。
    #[inline]
    pub fn is_valid(&self) -> bool {
        if let Some((sig, e0)) = &self.signal
            && sig.epoch() != *e0
        {
            return false;
        }
        if !self.domains.is_empty() && !self.domain_snap.unchanged_for(self.domains) {
            return false;
        }
        true
    }

    /// 跨线程无锁、无 TLS 判脏检查（供 Rayon 等未安装 Lisp 堆 TLS 的工作线程调用）：
    /// - 精确 [`WatchSignal`] 直接原子比对代际号；
    /// - 粗域通过 `Weak<DomainWatchEpochs>::upgrade()` 无锁校验原子版本号；若所属堆已销毁则 fail-closed 返回 `false`。
    #[inline]
    pub fn is_valid_cross_thread(&self) -> bool {
        if let Some((sig, e0)) = &self.signal
            && sig.epoch() != *e0
        {
            return false;
        }
        if !self.domains.is_empty() {
            let Some(epochs) = self.epochs_ref.as_ref().and_then(std::sync::Weak::upgrade) else {
                return false;
            };
            if !epochs.unchanged_for(self.domains, &self.domain_snap) {
                return false;
            }
        }
        true
    }

    /// 结构化并发协作取消语义别名（主线程等价于 `!self.is_valid()`）。
    #[inline(always)]
    pub fn is_cancelled(&self) -> bool {
        !self.is_valid()
    }

    /// 跨线程协作取消语义别名（等价于 `!self.is_valid_cross_thread()`）。
    #[inline(always)]
    pub fn is_cancelled_cross_thread(&self) -> bool {
        !self.is_valid_cross_thread()
    }
}

/// 词法结构化并发 `WatchScope`：
///
/// 将主线程依赖订阅（Layer 1 粗域 `DomainMask` + Layer 2 精确 [`WatchSignal`]）与后台并发子任务
/// （如 `std::thread::scope` / `MvComputePool` 协作取消）绑定到同一个词法作用域：
/// - 在作用域内通过 [`Self::signal`] 挂载任意堆/符号/表依赖，通过 [`Self::child_guard`] 派发给后台 worker；
/// - 任何被监听数据突变、粗域推进、主动 [`Self::cancel`]，或作用域提前退出/展开（`Drop`），
///   都会令全部派发出的 `WatchGuard` 立刻变为 `is_cancelled() == true`，杜绝孤儿计算。
#[derive(Debug)]
pub struct WatchScope {
    root_guard: WatchGuard,
    signal: WatchSignal,
    cancel_on_drop: bool,
}

impl WatchScope {
    /// 创建纯精确信号作用域（无需已安装堆即可使用，适合通用结构化取消）。
    #[inline]
    pub fn new() -> Self {
        let signal = WatchSignal::new();
        let root_guard = WatchGuard::from_signal(signal.clone());
        Self {
            root_guard,
            signal,
            cancel_on_drop: true,
        }
    }

    /// 创建粗细混合作用域：同时绑定粗域 `domains` 快照与精确 [`WatchSignal`]（未安装堆时返回 `None`）。
    #[inline]
    pub fn with_domains(domains: DomainMask) -> Option<Self> {
        let signal = WatchSignal::new();
        let root_guard = WatchGuard::combined(domains, signal.clone())?;
        Some(Self {
            root_guard,
            signal,
            cancel_on_drop: true,
        })
    }

    /// 获取本作用域共享的精确 [`WatchSignal`]，供在派发任务前（`R2 -> R3`）挂载全部依赖。
    #[inline]
    pub fn signal(&self) -> &WatchSignal {
        &self.signal
    }

    /// 派发一枚 `Send + Sync` 的子任务取消令牌（与本作用域同生共死）。
    #[inline]
    pub fn child_guard(&self) -> WatchGuard {
        self.root_guard.clone()
    }

    /// 检查本作用域是否仍然有效（未被依赖写脏、未被取消、粗域未推进）。
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.root_guard.is_valid()
    }

    /// 检查本作用域是否已被取消。
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.root_guard.is_cancelled()
    }

    /// 显式取消本作用域及所有已派发子令牌。
    #[inline]
    pub fn cancel(&self) {
        self.signal.bump();
    }

    /// 若作用域在收尾时依然有效，则提交并交出持久化的 [`WatchGuard`]（供写入缓存），
    /// 同时解除 `Drop` 自动取消；若期间已失效则返回 `None` 并在 `Drop` 时通知残余子任务取消。
    #[inline]
    pub fn commit(mut self) -> Option<WatchGuard> {
        if self.root_guard.is_valid() {
            self.cancel_on_drop = false;
            Some(self.root_guard.clone())
        } else {
            None
        }
    }
}

impl Default for WatchScope {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for WatchScope {
    fn drop(&mut self) {
        if self.cancel_on_drop {
            self.signal.bump();
        }
    }
}

/// 粗域单节点安全包装入口（接受强类型 [`DomainMask`]）。
#[inline(always)]
pub fn watch_domain(value: TaggedValue, domains: DomainMask) {
    watch_heap_object_domain(value, domains.bits());
}

/// 粗域有界图打标安全包装入口（接受强类型 [`DomainMask`]）。
#[inline]
pub fn watch_domain_graph(value: TaggedValue, domains: DomainMask) -> bool {
    watch_heap_graph(value, domains.bits())
}

/// 单节点粗域打标快路径：直接对单个堆对象 `value` 点亮 `mask` 中的粗域位（零递归、零栈开销）。
#[inline(always)]
pub fn watch_heap_object_domain(value: crate::tagged::value::TaggedValue, mask: u8) {
    let bits = mask & WATCH_DOMAIN_MASK;
    if bits == 0 || !value.is_heap_object() {
        return;
    }
    let addr = value.bits() & !crate::tagged::value::TAG_MASK;
    if addr == 0 {
        return;
    }
    // SAFETY: `value.is_heap_object()` 保证非空偏移 0 为存活 `GcHeader`（含 24B 有头 Cons 与 CoW 映射堆）。
    let watch = unsafe { (*(addr as *const GcHeader)).watch_mask() };
    if (watch.load(Ordering::Relaxed) & bits) != bits {
        watch.fetch_or(bits, Ordering::AcqRel);
    }
}

/// 有界递归图打标上限（覆盖所有真实 face plist / display spec / display-table / overlay 属性，
/// 遇到病理级超大链表或图时 fail-closed 递增溢出计数并返回 `false`）。
const MAX_WATCH_GRAPH_NODES: usize = 2048;

/// 递归为堆对象图（Cons / String / Vector / Record / CharTable / SubCharTable / Overlay 等）
/// 全部可达节点点亮指定 `WATCH_*` 粗域监视位。
///
/// 关键正确性不变量：
/// - 使用本次调用私有的已访集合防环，**绝不因节点已有旧 epoch 的 `watch_mask` 而跳过子图**，
///   确保子节点在上轮被 One-Shot 消费后，下轮重扫时必被重新点亮；
/// - 对已经携带全部 `bits` 的节点仅读不写 `fetch_or`，避免 CoW 脏页与跨核 cache-line 弹跳；
/// - 超过 [`MAX_WATCH_GRAPH_NODES`] 时递增线程本地溢出计数并返回 `false`，保证 fail-closed。
#[inline]
pub fn watch_heap_graph(value: crate::tagged::value::TaggedValue, mask: u8) -> bool {
    let bits = mask & WATCH_DOMAIN_MASK;
    if bits == 0 || !value.is_heap_object() {
        return true;
    }
    watch_heap_graph_slow(value, bits)
}

fn watch_heap_graph_slow(root: crate::tagged::value::TaggedValue, bits: u8) -> bool {
    use crate::tagged::header::{
        CharTableObj, ConsCell, RecordObj, SubCharTableObj, VecLikeHeader, VecLikeType, VectorObj,
    };
    use crate::tagged::value::{TAG_CONS, TAG_MASK, TAG_STRING, TAG_VECLIKE, TaggedValue};

    let mut worklist: SmallVec<[TaggedValue; 32]> = SmallVec::new();
    let mut visited_small: SmallVec<[usize; 64]> = SmallVec::new();
    let mut visited_large: Option<rustc_hash::FxHashSet<usize>> = None;
    let mut count = 0usize;

    worklist.push(root);
    while let Some(v) = worklist.pop() {
        let tag = v.bits() & TAG_MASK;
        let addr = v.bits() & !TAG_MASK;
        if addr == 0 {
            continue;
        }
        // 本次遍历私有去重防环
        let is_new = if let Some(set) = visited_large.as_mut() {
            set.insert(addr)
        } else if visited_small.contains(&addr) {
            false
        } else if visited_small.len() < 64 {
            visited_small.push(addr);
            true
        } else {
            let mut set =
                rustc_hash::FxHashSet::with_capacity_and_hasher(128, Default::default());
            for &a in &visited_small {
                set.insert(a);
            }
            let inserted = set.insert(addr);
            visited_large = Some(set);
            inserted
        };
        if !is_new {
            continue;
        }
        count += 1;
        if count > MAX_WATCH_GRAPH_NODES {
            super::gc_thread::note_watch_graph_overflow();
            return false;
        }

        // SAFETY: `v` 来自可达堆对象图，非空对齐地址偏移 0 指向存活 `GcHeader`。
        let watch = unsafe { (*(addr as *const GcHeader)).watch_mask() };
        if (watch.load(Ordering::Relaxed) & bits) != bits {
            watch.fetch_or(bits, Ordering::AcqRel);
        }

        match tag {
            TAG_CONS => {
                // SAFETY: `TAG_CONS` 指向存活 24B 有头 `ConsCell`。
                let cell = unsafe { &*(addr as *const ConsCell) };
                let cdr = unsafe { cell.cdr() };
                if cdr.is_heap_object() {
                    worklist.push(cdr);
                }
                let car = cell.car();
                if car.is_heap_object() {
                    worklist.push(car);
                }
            }
            TAG_STRING => {
                // `StringObj` 字节写（`StringData`）与侧表文本属性写（`StringTextProps`）
                // 均经 `note_heap_write` 触发本对象 `GcHeader::watch_mask`，无需再展子图。
            }
            TAG_VECLIKE => {
                // SAFETY: `TAG_VECLIKE` 指向存活 `VecLikeHeader`。
                let vh = unsafe { &*(addr as *const VecLikeHeader) };
                match vh.type_tag {
                    VecLikeType::Vector => {
                        let vec_obj = unsafe { &*(addr as *const VectorObj) };
                        for &elem in vec_obj.data.iter() {
                            if elem.is_heap_object() {
                                worklist.push(elem);
                            }
                        }
                    }
                    VecLikeType::Record => {
                        let rec_obj = unsafe { &*(addr as *const RecordObj) };
                        for &elem in rec_obj.data.iter() {
                            if elem.is_heap_object() {
                                worklist.push(elem);
                            }
                        }
                    }
                    VecLikeType::CharTable => {
                        let ct = unsafe { &*(addr as *const CharTableObj) };
                        let defalt = ct.defalt.get();
                        if defalt.is_heap_object() {
                            worklist.push(defalt);
                        }
                        let parent = ct.parent.get();
                        if parent.is_heap_object() {
                            worklist.push(parent);
                        }
                        // 纯 `WATCH_CATEGORY` 扫描时 `chartab.rs` 已直标全部访问到的子表与
                        // ~19k `BoolVector` 叶子，这里不重复展开避免误触 2048 节点上限；
                        // `display-table` / `composition-function-table` 等其余表正常展开。
                        if bits != WATCH_CATEGORY {
                            let ascii = ct.ascii.get();
                            if ascii.is_heap_object() {
                                worklist.push(ascii);
                            }
                            for slot in &ct.contents {
                                let child = slot.get();
                                if child.is_heap_object() {
                                    worklist.push(child);
                                }
                            }
                            for &extra in ct.extras.iter() {
                                if extra.is_heap_object() {
                                    worklist.push(extra);
                                }
                            }
                        }
                    }
                    VecLikeType::SubCharTable => {
                        if bits != WATCH_CATEGORY {
                            let sub = unsafe { &*(addr as *const SubCharTableObj) };
                            for &child in sub.contents.iter() {
                                if child.is_heap_object() {
                                    worklist.push(child);
                                }
                            }
                        }
                    }
                    _ => {
                        // BoolVector / HashTable / Overlay / Marker / ByteCode 等写路径均直接命中自身 `GcHeader`。
                    }
                }
            }
            _ => {}
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tagged::header::HeapObjectKind;

    #[test]
    fn watch_keys_never_collide_across_heap_and_symbol_slots() {
        let sym = SymId(16);
        let addr = 0x1000_0040usize;
        let keys = [
            WatchKey::heap_object(addr),
            WatchKey::symbol_fn(sym),
            WatchKey::symbol_val(sym),
            WatchKey::symbol_plist(sym),
        ];
        for i in 0..keys.len() {
            for j in (i + 1)..keys.len() {
                assert_ne!(keys[i], keys[j]);
            }
        }
    }

    #[test]
    fn domain_watch_epochs_one_shot_and_multi_reader_visibility() {
        let epochs = DomainWatchEpochs::new();
        let hdr = GcHeader::new(HeapObjectKind::VecLike);
        let addr = 0x2000_0080usize;

        let snap_a = epochs.snapshot();
        let snap_b = epochs.snapshot();
        hdr.arm_watch_bits(WATCH_FACE | WATCH_CATEGORY);
        assert!(hdr.has_domain_watch());
        assert_eq!(hdr.combined_barrier_word_relaxed() >= 2, true);

        let fired1 = epochs.fire_domain_bits(&hdr, addr);
        assert_eq!(fired1, WATCH_FACE | WATCH_CATEGORY);
        assert!(!hdr.has_domain_watch());
        let after1 = epochs.snapshot();
        assert_ne!(after1.face, snap_a.face);
        assert_ne!(after1.face, snap_b.face);
        assert_ne!(after1.category, snap_a.category);
        assert_eq!(after1.display, snap_a.display);
        assert_eq!(after1.invisibility, snap_a.invisibility);

        let fired2 = epochs.fire_domain_bits(&hdr, addr);
        assert_eq!(fired2, 0);
        assert_eq!(epochs.snapshot(), after1);
    }

    #[test]
    fn watch_parking_lot_wake_all_dedups_and_skips_dropped_signals() {
        let lot = WatchParkingLot::new();
        let hdr = GcHeader::new(HeapObjectKind::VecLike);
        let addr = 0x3000_0040usize;

        let alive = WatchSignal::new();
        let dropped = WatchSignal::new();
        lot.watch_heap_object(addr, &hdr, alive.handle());
        lot.watch_heap_object(addr, &hdr, alive.handle()); // 去重
        lot.watch_heap_object(addr, &hdr, dropped.handle());
        assert!(hdr.has_watch_lot());
        assert!(lot.has_heap_entries());
        assert_eq!(lot.len(), 1);

        // 模拟 LRU 淘汰：直接 Drop，不做任何反注册
        drop(dropped);

        let woken = lot.wake_heap_object(addr, &hdr);
        assert_eq!(woken, 1);
        assert!(alive.is_dirty());
        assert_eq!(alive.epoch(), 1);
        assert!(!hdr.has_watch_lot());
        assert!(!lot.has_heap_entries());
        assert_eq!(lot.len(), 0);

        // One-Shot：第二次唤醒为 0 且不重复递增
        assert_eq!(lot.wake_heap_object(addr, &hdr), 0);
        assert_eq!(alive.epoch(), 1);
    }

    #[test]
    fn watch_parking_lot_symbol_slots_and_sweep_forget() {
        let mut lot = WatchParkingLot::new();
        let sym = SymId(42);
        let mask = AtomicU8::new(0);
        let sig_fn = WatchSignal::new();
        let sig_val = WatchSignal::new();

        lot.watch(
            WatchKey::symbol_fn(sym),
            &mask,
            crate::symbol::SYM_WATCH_FN,
            sig_fn.handle(),
        );
        lot.watch(
            WatchKey::symbol_val(sym),
            &mask,
            crate::symbol::SYM_WATCH_VAL,
            sig_val.handle(),
        );
        assert_eq!(
            mask.load(Ordering::Relaxed),
            crate::symbol::SYM_WATCH_FN | crate::symbol::SYM_WATCH_VAL
        );
        assert!(!lot.has_heap_entries());

        // 写函数槽仅唤醒 symbol_fn，绝不误伤 symbol_val
        assert_eq!(
            lot.wake_all(WatchKey::symbol_fn(sym), &mask, crate::symbol::SYM_WATCH_FN),
            1
        );
        assert!(sig_fn.is_dirty());
        assert!(!sig_val.is_dirty());
        assert_eq!(mask.load(Ordering::Relaxed), crate::symbol::SYM_WATCH_VAL);

        // STW Sweep 免锁清理死堆对象：同步维护 heap_entry_count，并唤醒存活弱监听者防 ABA
        let hdr = GcHeader::new(HeapObjectKind::String);
        let dead_addr = 0x4000_0020usize;
        let sig_dead = WatchSignal::new();
        lot.watch_heap_object(dead_addr, &hdr, sig_dead.handle());
        assert!(lot.has_heap_entries());
        assert!(lot.forget_unlocked(WatchKey::heap_object(dead_addr)));
        assert!(!lot.has_heap_entries());
        assert!(
            sig_dead.is_dirty(),
            "forget_unlocked must wake surviving weak watchers to prevent raw-bits ABA"
        );
        assert!(!lot.forget_unlocked(WatchKey::heap_object(dead_addr)));
    }

    #[test]
    fn obarray_symbol_slot_watches_wake_signals_and_respect_inline_write_mask() {
        use crate::intern::intern;
        use crate::symbol::Obarray;
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::value::Value;

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);
        let mut ob = Obarray::new();
        let sym = intern("watch-lot-obarray-sym");
        let prop = intern("watch-lot-prop");
        ob.set_symbol_value_id(sym, Value::fixnum(1));
        assert!(ob.is_plain_value_cell_id(sym));

        // 1. 挂入 SYM_WATCH_FN 与 SYM_WATCH_PLIST：绝不阻断值槽快路径！
        let sig_fn = WatchSignal::new();
        let sig_plist = WatchSignal::new();
        assert!(ob.watch_symbol_fn(sym, sig_fn.handle()));
        assert!(ob.watch_symbol_plist(sym, sig_plist.handle()));
        assert!(
            ob.is_plain_value_cell_id(sym),
            "SYM_WATCH_FN / SYM_WATCH_PLIST must not disable plain value-cell fast path"
        );
        assert!(ob.set_plain_untrapped_value_id(sym, Value::fixnum(2)));
        assert!(!sig_fn.is_dirty());
        assert!(!sig_plist.is_dirty());

        // fset 唤醒 sig_fn，不误伤 sig_plist
        ob.set_symbol_function_id(sym, Value::fixnum(10));
        assert!(sig_fn.is_dirty());
        assert!(!sig_plist.is_dirty());

        // put_property_id 唤醒 sig_plist
        ob.put_property_id(sym, prop, Value::T).expect("put prop");
        assert!(sig_plist.is_dirty());

        // 2. 挂入 SYM_WATCH_VAL：快路径自动退回慢路径，慢路径写入后唤醒并 One-Shot 清位
        let sig_val = WatchSignal::new();
        assert!(ob.watch_symbol_val(sym, sig_val.handle()));
        assert!(
            !ob.is_plain_value_cell_id(sym),
            "SYM_WATCH_VAL must refuse plain value-cell fast path"
        );
        assert!(!ob.set_plain_untrapped_value_id(sym, Value::fixnum(3)));
        assert!(!sig_val.is_dirty());

        ob.store_plain_value_id(sym, Value::fixnum(4))
            .expect("slow plain store succeeds");
        assert!(sig_val.is_dirty());
        // One-Shot 清位后，值槽快路径自动恢复畅通
        assert!(ob.is_plain_value_cell_id(sym));

        // 3. makunbound 与 invalidate_all_function_bindings 均正确唤醒
        let sig_unbind = WatchSignal::new();
        assert!(ob.watch_symbol_val(sym, sig_unbind.handle()));
        ob.makunbound_id(sym);
        assert!(sig_unbind.is_dirty());

        let sig_global_fn = WatchSignal::new();
        assert!(ob.watch_symbol_fn(sym, sig_global_fn.handle()));
        ob.invalidate_all_function_bindings(crate::symbol::FunctionEpochBump::InternalCellWrite);
        assert!(sig_global_fn.is_dirty());
    }

    #[test]
    fn display_watch_snapshot_tracks_heap_graph_cycles_and_symbol_display_epoch() {
        use crate::intern::intern;
        use crate::symbol::Obarray;
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::value::Value;

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        // 1. 嵌套 face plist（含字符串）图打标与二连写重打标（防止父旧子新漏唤醒）
        let color = Value::string("#ff0000");
        let tail = Value::cons(color, Value::NIL);
        let head = Value::cons(Value::symbol(":foreground"), tail);

        let snap0 = DisplayWatchSnapshot::capture().expect("heap installed");
        assert!(watch_heap_graph(head, WATCH_FACE));
        assert!(snap0.unchanged());

        // 第一次修改子节点 tail：应仅推进 face_global，令 snap0 失效
        tail.set_car(Value::symbol("red"));
        assert!(!snap0.unchanged());

        // 第二轮重扫：虽然 head 仍带着 WATCH_FACE，但绝不可跳过子节点 tail！
        let snap1 = DisplayWatchSnapshot::capture().expect("heap installed");
        assert!(watch_heap_graph(head, WATCH_FACE));
        assert!(snap1.unchanged());

        // 第二次修改子节点 tail：必须再次推进 face_global！
        tail.set_car(Value::symbol("blue"));
        assert!(!snap1.unchanged());

        // 2. 环形链表必须有界安全终止（不死循环、不误溢出）
        let cyc_a = Value::cons(Value::fixnum(1), Value::NIL);
        let cyc_b = Value::cons(Value::fixnum(2), cyc_a);
        cyc_a.set_cdr(cyc_b);
        let snap_cyc = DisplayWatchSnapshot::capture().expect("heap installed");
        assert!(watch_heap_graph(cyc_a, WATCH_DISPLAY));
        assert!(snap_cyc.unchanged());
        cyc_b.set_car(Value::fixnum(99));
        assert!(!snap_cyc.unchanged());

        // 3. LispSymbol::SYM_WATCH_DISPLAY_EPOCH（已建槽 + 未建槽 + plist 写）
        let mut ob = Obarray::new();
        let arrow = intern("phase3-custom-arrow-sym");
        ob.set_symbol_value_id(arrow, Value::NIL);
        let snap_sym = DisplayWatchSnapshot::capture().expect("heap installed");
        ob.watch_existing_symbol_display_epoch(arrow);
        assert!(
            !ob.is_plain_value_cell_id(arrow),
            "SYM_WATCH_DISPLAY_EPOCH must reject inline fast path"
        );
        assert!(snap_sym.unchanged());
        ob.set_symbol_value_id(arrow, Value::fixnum(7));
        assert!(!snap_sym.unchanged());
        // One-Shot 自愈后恢复快路径
        assert!(ob.is_plain_value_cell_id(arrow));

        // category symbol plist 写触发 display + face + invisibility 推进
        let cat_sym = intern("phase3-category-sym");
        let prop_face = intern("face");
        ob.set_symbol_value_id(cat_sym, Value::NIL);
        let snap_plist = DisplayWatchSnapshot::capture().expect("heap installed");
        ob.watch_existing_symbol_display_epoch(cat_sym);
        ob.put_property_id(cat_sym, prop_face, Value::symbol("bold"))
            .expect("put prop");
        assert!(!snap_plist.unchanged());
        assert_ne!(
            DisplayWatchSnapshot::capture().unwrap().epochs.face,
            snap_plist.epochs.face
        );

        // 未建槽符号首次建槽触发兜底推进
        let unslotted = intern("phase3-never-slotted-sym");
        let snap_unslotted = DisplayWatchSnapshot::capture().expect("heap installed");
        ob.watch_existing_symbol_display_epoch(unslotted);
        assert!(snap_unslotted.unchanged());
        ob.set_symbol_value_id(unslotted, Value::T);
        assert!(!snap_unslotted.unchanged());
    }

    #[test]
    fn range_mask_u64_and_char_table_slot_bits_never_overflow_or_collide() {
        assert_eq!(range_mask_u64(10, 5), 0);
        assert_eq!(range_mask_u64(0, 0), 1u64 << 0);
        assert_eq!(range_mask_u64(5, 5), 1u64 << 5);
        assert_eq!(
            range_mask_u64(62, 65),
            (1u64 << 62) | (1u64 << 63) | (1u64 << 0) | (1u64 << 1)
        );
        assert_eq!(range_mask_u64(0, 62), (1u64 << 63) - 1);
        assert_eq!(range_mask_u64(0, 63), u64::MAX);
        assert_eq!(range_mask_u64(0, u64::MAX), u64::MAX);

        // 验证 CharTable 全部 17 个 Unicode 平面（0..=16）+ 4 表头 + case-table 3 extra 槽 0% 碰撞
        let mut seen_mask = 0u64;
        for plane in 0u8..=16 {
            let bit = CharTableSlot::Content(plane).bit_mask();
            assert_eq!(seen_mask & bit, 0, "Unicode plane {plane} collided");
            seen_mask |= bit;
        }
        for slot in [
            CharTableSlot::Default,
            CharTableSlot::Parent,
            CharTableSlot::Purpose,
            CharTableSlot::Ascii,
            CharTableSlot::Extra(0),
            CharTableSlot::Extra(1),
            CharTableSlot::Extra(2),
            CharTableSlot::Extra(3),
        ] {
            let bit = slot.bit_mask();
            assert_eq!(seen_mask & bit, 0, "CharTableSlot {slot:?} collided");
            seen_mask |= bit;
        }
        assert_eq!(
            CharTableSlot::ALL_CONTENTS_MASK & CharTableSlot::ALL_EXTRAS_MASK,
            0
        );
    }

    #[test]
    fn slot_watch_isolation_dedup_and_whole_object_coexistence() {
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::tagged::mutate::{replace_vector_data, set_vector_slot, with_vector_data_mut};
        use crate::value::Value;

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        // 立即数天然返回 Immutable
        let sig_imm = WatchSignal::new();
        assert_eq!(
            sig_imm.watch(HeapWatchTarget::Object(Value::fixnum(42))),
            WatchResult::Immutable
        );
        assert_eq!(
            sig_imm.watch(HeapWatchTarget::Object(Value::NIL)),
            WatchResult::Immutable
        );

        let vec = Value::vector(vec![Value::fixnum(0); 16]);
        let sig_a = WatchSignal::new();
        let sig_b = WatchSignal::new();
        let sig_whole = WatchSignal::new();

        assert_eq!(
            sig_a.watch(HeapWatchTarget::Index {
                object: vec,
                index: 1
            }),
            WatchResult::Armed
        );
        // 同一信号叠加多个槽：应原地合并为同一条 SlotWatcher
        assert_eq!(
            sig_a.watch(HeapWatchTarget::Index {
                object: vec,
                index: 4
            }),
            WatchResult::Armed
        );
        assert_eq!(
            sig_b.watch(HeapWatchTarget::Index {
                object: vec,
                index: 5
            }),
            WatchResult::Armed
        );
        assert_eq!(
            sig_whole.watch(HeapWatchTarget::Object(vec)),
            WatchResult::Armed
        );

        // 写无关槽 2：仅整对象监听者唤醒，槽位监听者均保留且 union_mask 自动收缩
        assert!(set_vector_slot(vec, 2, Value::fixnum(20)));
        assert!(sig_whole.is_dirty());
        assert!(!sig_a.is_dirty());
        assert!(!sig_b.is_dirty());

        // 再写无关槽 3：走 L1 读锁快拒，两者均不脏
        assert!(set_vector_slot(vec, 3, Value::fixnum(30)));
        assert!(!sig_a.is_dirty());
        assert!(!sig_b.is_dirty());

        // 写槽 4：命中 sig_a（1|4 合并项），不误伤 sig_b
        assert!(set_vector_slot(vec, 4, Value::fixnum(40)));
        assert!(sig_a.is_dirty());
        assert!(!sig_b.is_dirty());

        // 写槽 5：命中 sig_b，全部清空并熄灭 WATCH_HAS_LOT
        assert!(set_vector_slot(vec, 5, Value::fixnum(50)));
        assert!(sig_b.is_dirty());
        let addr = vec.bits() & !TAG_MASK;
        let hdr = unsafe { &*(addr as *const GcHeader) };
        assert!(!hdr.has_watch_lot());

        // 批量写 with_vector_data_mut 与 replace_vector_data 均 fail-closed 唤醒且为写后触发
        let sig_bulk = WatchSignal::new();
        assert_eq!(
            sig_bulk.watch(HeapWatchTarget::Index {
                object: vec,
                index: 9
            }),
            WatchResult::Armed
        );
        with_vector_data_mut(vec, |items| {
            // 写闭包执行中尚未 Drop PostWatchMaskGuard：证明严格写后触发
            assert!(!sig_bulk.is_dirty());
            items[0] = Value::fixnum(99);
        });
        assert!(sig_bulk.is_dirty());

        let sig_rep = WatchSignal::new();
        assert_eq!(
            sig_rep.watch(HeapWatchTarget::Index {
                object: vec,
                index: 7
            }),
            WatchResult::Armed
        );
        assert!(replace_vector_data(vec, vec![Value::fixnum(1); 10]));
        assert!(sig_rep.is_dirty());
    }

    #[test]
    fn cons_car_cdr_and_string_bytes_text_props_isolation() {
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::tagged::mutate::{
            clear_string_contents, set_cons_car, set_cons_cdr, set_string_byte_same_char_count,
            with_string_text_props_mut,
        };
        use crate::value::Value;

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        // 1. Cons Car / Cdr 隔离（LexenvAssqCache 场景：setq 改 pair.cdr 绝不误杀 pair.car）
        let pair = Value::cons(Value::symbol("x"), Value::fixnum(1));
        let sig_car = WatchSignal::new();
        let sig_cdr = WatchSignal::new();
        assert_eq!(
            sig_car.watch(HeapWatchTarget::Cons {
                cell: pair,
                slot: ConsSlot::Car
            }),
            WatchResult::Armed
        );
        assert_eq!(
            sig_cdr.watch(HeapWatchTarget::Cons {
                cell: pair,
                slot: ConsSlot::Cdr
            }),
            WatchResult::Armed
        );
        assert!(set_cons_cdr(pair, Value::fixnum(2)));
        assert!(!sig_car.is_dirty(), "setcdr must not wake Car watcher");
        assert!(sig_cdr.is_dirty());

        assert!(set_cons_car(pair, Value::symbol("y")));
        assert!(sig_car.is_dirty());

        // 2. String Bytes / TextProps 隔离
        let s = Value::string("hello");
        let sig_bytes = WatchSignal::new();
        let sig_props = WatchSignal::new();
        assert_eq!(
            sig_bytes.watch(HeapWatchTarget::String {
                string: s,
                slot: StringSlot::Bytes
            }),
            WatchResult::Armed
        );
        assert_eq!(
            sig_props.watch(HeapWatchTarget::String {
                string: s,
                slot: StringSlot::TextProps
            }),
            WatchResult::Armed
        );

        // 改文本属性：仅唤醒 TextProps，不误杀 Bytes
        with_string_text_props_mut(s, |tbl| {
            use crate::value::positions::{CharPos0, CharRange};
            tbl.put_property_in_char_range(
                CharRange::new(CharPos0::new(0), CharPos0::new(5)),
                Value::symbol("face"),
                Value::symbol("bold"),
            );
        });
        assert!(!sig_bytes.is_dirty(), "text prop edit must not wake Bytes");
        assert!(sig_props.is_dirty());

        // 重挂 TextProps，再原位改字节：仅唤醒 Bytes，不误杀 TextProps
        let sig_props2 = WatchSignal::new();
        assert_eq!(
            sig_props2.watch(HeapWatchTarget::String {
                string: s,
                slot: StringSlot::TextProps
            }),
            WatchResult::Armed
        );
        assert!(set_string_byte_same_char_count(s, 0, b'H'));
        assert!(sig_bytes.is_dirty());
        assert!(!sig_props2.is_dirty(), "byte edit must not wake TextProps");

        // clear_string_contents 同时清空字节与属性，唤醒全部
        let sig_bytes2 = WatchSignal::new();
        assert_eq!(
            sig_bytes2.watch(HeapWatchTarget::String {
                string: s,
                slot: StringSlot::Bytes
            }),
            WatchResult::Armed
        );
        assert!(clear_string_contents(s));
        assert!(sig_bytes2.is_dirty());
        assert!(sig_props2.is_dirty());
    }

    #[test]
    fn hash_table_per_key_watch_positive_negative_and_clrhash() {
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::value::{HashTableTest, Value};

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        let ht = Value::hash_table(HashTableTest::Eq);
        let k1 = Value::fixnum(1001);
        let h1 = ht.as_hash_table().unwrap().watch_key_hash(k1, false);
        // 挑一个 64-bit 槽位不同的键 k2
        let mut k2_n = 2000i64;
        let (k2, h2) = loop {
            let cand = Value::fixnum(k2_n);
            let hc = ht.as_hash_table().unwrap().watch_key_hash(cand, false);
            if (hc & 63) != (h1 & 63) {
                break (cand, hc);
            }
            k2_n += 1;
        };

        // 对尚不存在的 k1 挂否定命中监听 + 对 k2 挂监听
        let sig_k1 = WatchSignal::new();
        let sig_k2 = WatchSignal::new();
        assert_eq!(
            sig_k1.watch(HeapWatchTarget::HashKey {
                table: ht,
                key_hash: h1
            }),
            WatchResult::Armed
        );
        assert_eq!(
            sig_k2.watch(HeapWatchTarget::HashKey {
                table: ht,
                key_hash: h2
            }),
            WatchResult::Armed
        );

        // 写 k2：仅唤醒 sig_k2，不误杀 sig_k1
        unsafe {
            ht.with_hash_table_write_inactive(|w| w.put(k2, Value::fixnum(20), false))
                .unwrap()
                .unwrap();
        }
        assert!(sig_k2.is_dirty());
        assert!(!sig_k1.is_dirty());

        // 删除不存在的 k1（no-op）：不唤醒 sig_k1
        unsafe {
            ht.with_hash_table_write_inactive(|w| w.remove(k1, false))
                .unwrap()
                .unwrap();
        }
        assert!(!sig_k1.is_dirty());

        // 插入 k1（否定命中转存在）：精准唤醒 sig_k1！
        unsafe {
            ht.with_hash_table_write_inactive(|w| w.put(k1, Value::fixnum(10), false))
                .unwrap()
                .unwrap();
        }
        assert!(sig_k1.is_dirty());

        // 整表清表（with_hash_table_mut）：全员唤醒
        let sig_clear = WatchSignal::new();
        assert_eq!(
            sig_clear.watch(HeapWatchTarget::HashKey {
                table: ht,
                key_hash: h1
            }),
            WatchResult::Armed
        );
        ht.with_hash_table_mut(|tbl| tbl.data.clear());
        assert!(sig_clear.is_dirty());
    }

    #[test]
    fn l2_sticky_inhibition_restores_zero_overhead_and_blocks_rearm() {
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::tagged::header::VecLikeHeader;
        use crate::tagged::mutate::{set_cons_cdr, set_vector_slot};
        use crate::value::Value;

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        // 1. VecLike 粘性禁用：连续写无关槽 256 次后自动熄灭 watch_mask 并置冷头标志
        let vec = Value::vector(vec![Value::fixnum(0); 8]);
        let sig = WatchSignal::new();
        assert_eq!(
            sig.watch(HeapWatchTarget::Index {
                object: vec,
                index: 5
            }),
            WatchResult::Armed
        );
        for i in 0..(SLOT_WATCH_MISS_LIMIT - 1) {
            assert!(set_vector_slot(vec, 0, Value::fixnum(i as i64)));
            assert!(!sig.is_dirty());
        }
        // 第 256 次无关写：触发 L2 inhibit_and_wake_all
        assert!(set_vector_slot(vec, 0, Value::fixnum(999)));
        assert!(sig.is_dirty());

        let addr = vec.bits() & !TAG_MASK;
        let vh = unsafe { &*(addr as *const VecLikeHeader) };
        assert_eq!(
            vh.gc.watch_bits_relaxed(),
            0,
            "watch_mask must be strictly 0 after inhibition so hot path stays 0-ns"
        );
        assert!(vh.is_slot_watch_inhibited());

        // 后续再次局部订阅：免锁直接返回 Inhibited 且不重新点亮 watch_mask
        let sig2 = WatchSignal::new();
        assert_eq!(
            sig2.watch(HeapWatchTarget::Index {
                object: vec,
                index: 5
            }),
            WatchResult::Inhibited
        );
        assert_eq!(vh.gc.watch_bits_relaxed(), 0);

        // watch_or_object 自动降级为整对象 One-Shot 监听，写一次即唤醒并熄灭
        assert_eq!(
            sig2.watch_or_object(HeapWatchTarget::Index {
                object: vec,
                index: 5
            }),
            WatchResult::Armed
        );
        assert!(set_vector_slot(vec, 0, Value::fixnum(1000)));
        assert!(sig2.is_dirty());
        assert_eq!(vh.gc.watch_bits_relaxed(), 0);

        // 2. ConsCell 粘性禁用（aux bit 0，同样不污染 watch_mask）
        let pair = Value::cons(Value::symbol("k"), Value::fixnum(0));
        let sig_c = WatchSignal::new();
        assert_eq!(
            sig_c.watch(HeapWatchTarget::Cons {
                cell: pair,
                slot: ConsSlot::Car
            }),
            WatchResult::Armed
        );
        for i in 0..SLOT_WATCH_MISS_LIMIT {
            assert!(set_cons_cdr(pair, Value::fixnum(i as i64)));
        }
        assert!(sig_c.is_dirty());
        let c_addr = pair.bits() & !TAG_MASK;
        let cell = unsafe { &*(c_addr as *const crate::tagged::cons_cell::ConsCell) };
        assert_eq!(cell.header.watch_bits_relaxed(), 0);
        assert!(cell.is_slot_watch_inhibited());
        assert_eq!(
            WatchSignal::new().watch(HeapWatchTarget::Cons {
                cell: pair,
                slot: ConsSlot::Car
            }),
            WatchResult::Inhibited
        );
    }

    #[test]
    fn char_table_ascii_and_char_path_subscriptions_and_range_writes() {
        use crate::chartab::{
            char_table_set_char_direct, char_table_set_range_direct,
            make_char_table_with_extra_slots, set_char_table_extra_slot,
        };
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::value::Value;

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        // 构造带 canon(extra 1) / eqv(extra 2) 子表的 case-table
        let ct = make_char_table_with_extra_slots(Value::symbol("case-table"), Value::NIL, 3);
        let canon = make_char_table_with_extra_slots(Value::symbol("case-table"), Value::NIL, 0);
        let eqv = make_char_table_with_extra_slots(Value::symbol("case-table"), Value::NIL, 0);
        char_table_set_char_direct(ct, b'A' as i64, Value::fixnum(b'a' as i64), SymbolMode::Bare);
        char_table_set_char_direct(
            canon,
            b'A' as i64,
            Value::fixnum(b'a' as i64),
            SymbolMode::Bare,
        );
        set_char_table_extra_slot(&ct, 1, canon);
        set_char_table_extra_slot(&ct, 2, eqv);

        // 1. ASCII 路径订阅：写非 ASCII（U+4E00 与 U+3042..U+3050）零误唤醒
        let sig_ascii = WatchSignal::new();
        sig_ascii.watch_char_table_ascii(ct, SymbolMode::Bare);
        char_table_set_char_direct(ct, 0x4E00, Value::fixnum(1), SymbolMode::Bare);
        char_table_set_range_direct(ct, 0x3042, 0x3050, Value::fixnum(2), SymbolMode::Bare);
        assert!(
            !sig_ascii.is_dirty(),
            "non-ASCII writes must not wake ASCII path watcher"
        );

        // 原地改 canon 子表里的 ASCII 字符（复现 #1298 场景）：必须立即唤醒！
        char_table_set_char_direct(
            canon,
            b'A' as i64,
            Value::fixnum(b'A' as i64),
            SymbolMode::Bare,
        );
        assert!(sig_ascii.is_dirty());

        // 2. 单字符路径订阅（U+3042）：改其他字符不唤醒，改区间覆盖 U+3042 立刻唤醒
        let sig_ch = WatchSignal::new();
        sig_ch.watch_char_table_char(ct, 0x3042, SymbolMode::Bare);
        char_table_set_char_direct(ct, 0x4E01, Value::fixnum(9), SymbolMode::Bare);
        char_table_set_char_direct(ct, 0x3043, Value::fixnum(9), SymbolMode::Bare);
        assert!(!sig_ch.is_dirty());

        char_table_set_range_direct(ct, 0x3040, 0x3045, Value::fixnum(77), SymbolMode::Bare);
        assert!(sig_ch.is_dirty());
    }

    #[test]
    fn domain_mask_unchanged_for_and_watch_guard_combined() {
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::tagged::mutate::{set_cons_car, set_vector_slot};
        use crate::value::Value;

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        let face_cons = Value::cons(Value::symbol(":weight"), Value::symbol("bold"));
        let cat_cons = Value::cons(Value::fixnum(1), Value::NIL);
        let cfg_vec = Value::vector(vec![Value::fixnum(10), Value::fixnum(20)]);

        let sig = WatchSignal::new();
        let guard = WatchGuard::combined(DomainMask::FACE, sig.clone()).expect("heap installed");
        let snap = DisplayWatchSnapshot::capture().expect("heap installed");

        watch_domain(face_cons, DomainMask::FACE);
        watch_domain(cat_cons, DomainMask::CATEGORY);
        assert_eq!(
            sig.watch(HeapWatchTarget::Index {
                object: cfg_vec,
                index: 0
            }),
            WatchResult::Armed
        );

        // 触发 CATEGORY 域变更 + 写 cfg_vec 无关槽 1：均不应令 FACE 掩码快照或 WatchGuard 失效
        assert!(set_cons_car(cat_cons, Value::fixnum(2)));
        assert!(set_vector_slot(cfg_vec, 1, Value::fixnum(21)));
        assert!(!snap.unchanged(), "global snapshot saw CATEGORY change");
        assert!(
            snap.unchanged_for(DomainMask::FACE),
            "FACE-only check must ignore CATEGORY change"
        );
        assert!(guard.is_valid());
        assert!(!guard.is_cancelled());

        // 写 cfg_vec 槽 0：WatchGuard 立刻取消
        assert!(set_vector_slot(cfg_vec, 0, Value::fixnum(11)));
        assert!(guard.is_cancelled());

        // 重建 WatchGuard 后修改 FACE 域对象：同样立刻取消
        let guard2 =
            WatchGuard::combined(DomainMask::FACE, WatchSignal::new()).expect("heap installed");
        assert!(guard2.is_valid());
        assert!(set_cons_car(face_cons, Value::symbol("normal")));
        assert!(guard2.is_cancelled());
    }

    #[test]
    #[should_panic(expected = "HeapWatchTarget::CharTable requires a char-table")]
    fn watch_panics_fast_on_mismatched_target_type() {
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::value::Value;

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);
        let c = Value::cons(Value::NIL, Value::NIL);
        let _ = WatchSignal::new().watch(HeapWatchTarget::CharTable {
            table: c,
            slot: CharTableSlot::Ascii,
        });
    }

    #[test]
    #[should_panic(expected = "CharTableSlot::Content index out of range")]
    fn char_table_slot_content_panics_on_oob() {
        let _ = CharTableSlot::Content(64).bit_mask();
    }

    #[test]
    fn concurrent_watch_heap_mask_and_wake_heap_mask_never_lose_wakeup() {
        use crate::tagged::header::{VecLikeHeader, VecLikeType};
        use std::sync::Barrier;
        use std::sync::atomic::AtomicU64;

        let lot = WatchParkingLot::new();
        let vh = VecLikeHeader::new(VecLikeType::Vector);
        let addr = &vh as *const VecLikeHeader as usize;
        let payload = AtomicU64::new(0);
        let target_mask = WatchSlotId(7).bit_mask();
        let noise_mask = WatchSlotId(1).bit_mask();
        let start_barrier = Barrier::new(2);
        let end_barrier = Barrier::new(2);

        std::thread::scope(|s| {
            // 写者线程：每轮 r 写入新值 r -> SeqCst 屏障 -> 检查 WATCH_HAS_LOT 并唤醒 target_mask
            let writer = s.spawn(|| {
                for r in 1u64..=1000 {
                    start_barrier.wait();
                    if r % 8 == 0 && vh.gc.has_watch_lot() {
                        lot.wake_heap_mask(addr, &vh.gc, noise_mask);
                    }
                    payload.store(r, Ordering::Release);
                    std::sync::atomic::fence(Ordering::SeqCst);
                    if vh.gc.has_watch_lot() {
                        lot.wake_heap_mask(addr, &vh.gc, target_mask);
                    }
                    end_barrier.wait();
                }
            });

            // 读者线程：每轮 r 严格执行 R1(epoch) -> R2(watch_heap_mask) -> R3(read payload)，
            // 汇合后严格校验：只要读到了旧值 (obs < r)，就必然收到唤醒 (sig.epoch() > e0)！
            let reader = s.spawn(|| {
                let sig = WatchSignal::new();
                for r in 1u64..=1000 {
                    start_barrier.wait();
                    let e0 = sig.epoch();
                    assert_eq!(
                        lot.watch_heap_mask(addr, &vh.gc, target_mask, sig.handle()),
                        WatchResult::Armed
                    );
                    std::sync::atomic::fence(Ordering::SeqCst);
                    let obs = payload.load(Ordering::Acquire);
                    end_barrier.wait();
                    if obs < r {
                        assert!(
                            sig.epoch() > e0,
                            "LOST WAKEUP at round {r}: reader observed old value {obs} yet epoch stayed {e0}"
                        );
                    }
                }
            });

            writer.join().expect("writer thread");
            reader.join().expect("reader thread");
        });

        // 写者结束后做最后一次定态校验
        let final_sig = WatchSignal::new();
        assert_eq!(
            lot.watch_heap_mask(addr, &vh.gc, target_mask, final_sig.handle()),
            WatchResult::Armed
        );
        assert_eq!(payload.load(Ordering::Acquire), 1000);
        assert!(!final_sig.is_dirty());
        payload.store(1001, Ordering::Release);
        assert_eq!(lot.wake_heap_mask(addr, &vh.gc, target_mask), 1);
        assert!(final_sig.is_dirty());
        assert!(!vh.gc.has_watch_lot());
    }

    #[test]
    fn stw_sweep_evicts_slot_watches_and_clears_inhibition_on_reuse() {
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::tagged::header::VecLikeHeader;
        use crate::tagged::mutate::set_vector_slot;
        use crate::value::Value;

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        // 1. 挂槽位监听但从不写入，直接丢弃并 GC：STW Sweep 必须通过既有 forget_unlocked 清空侧表
        let sig_dead = WatchSignal::new();
        {
            let dead = Value::vector(vec![Value::fixnum(1); 4]);
            assert_eq!(
                sig_dead.watch(HeapWatchTarget::Index {
                    object: dead,
                    index: 2
                }),
                WatchResult::Armed
            );
            assert!(heap.watch_lot().has_heap_entries());
        }
        heap.collect_rooted(std::iter::empty());
        assert!(
            !heap.watch_lot().has_heap_entries(),
            "STW sweep must evict dead slot-watched vector without ABA leak"
        );
        assert!(
            sig_dead.is_dirty(),
            "STW sweep must wake surviving unrooted watcher on dead object to block address-reuse ABA"
        );

        // 2. 触发粘性禁用后回收并重新分配：新对象槽复用时冷头标志必须清零，不继承旧禁用态
        let inhibited_addr = {
            let hot = Value::vector(vec![Value::fixnum(0); 4]);
            let sig = WatchSignal::new();
            assert_eq!(
                sig.watch(HeapWatchTarget::Index {
                    object: hot,
                    index: 3
                }),
                WatchResult::Armed
            );
            for i in 0..SLOT_WATCH_MISS_LIMIT {
                assert!(set_vector_slot(hot, 0, Value::fixnum(i as i64)));
            }
            let addr = hot.bits() & !TAG_MASK;
            let vh = unsafe { &*(addr as *const VecLikeHeader) };
            assert!(vh.is_slot_watch_inhibited());
            addr
        };
        heap.collect_rooted(std::iter::empty());

        let mut reused = false;
        let mut keep_alive = Vec::with_capacity(64);
        for _ in 0..64 {
            let fresh = Value::vector(vec![Value::fixnum(7); 4]);
            let addr = fresh.bits() & !TAG_MASK;
            if addr == inhibited_addr {
                reused = true;
                let vh = unsafe { &*(addr as *const VecLikeHeader) };
                assert!(
                    !vh.is_slot_watch_inhibited(),
                    "reused vector slot must start with slot_watch_flags == 0"
                );
                assert_eq!(
                    WatchSignal::new().watch(HeapWatchTarget::Index {
                        object: fresh,
                        index: 3
                    }),
                    WatchResult::Armed
                );
                break;
            }
            keep_alive.push(fresh);
        }
        assert!(
            reused,
            "expected vector arena to reuse reclaimed slot within 64 allocations"
        );
        drop(keep_alive);
    }

    #[test]
    fn char_table_root_plane_watch_whole_vs_ascii_and_syntax_cons_mutation() {
        use crate::chartab::char_table_set_char_direct;
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::tagged::mutate::set_cons_car;
        use crate::value::Value;

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        let st = Value::make_char_table(Value::symbol("syntax-table"), Value::NIL, 0);
        // 先写入一条 ASCII 语法 cons 与一条非 ASCII 条目，触发子表实体化
        let entry_a = Value::cons(Value::fixnum(2), Value::NIL);
        char_table_set_char_direct(st, b'a' as i64, entry_a, SymbolMode::Bare);
        char_table_set_char_direct(st, 0x03B1, Value::cons(Value::fixnum(2), Value::NIL), SymbolMode::Bare);

        let sig_ascii = WatchSignal::new();
        let sig_ascii_cons = WatchSignal::new();
        let sig_whole = WatchSignal::new();
        sig_ascii.watch_char_table_ascii(st, SymbolMode::Bare);
        sig_ascii_cons.watch_char_table_ascii_with_cons(st, SymbolMode::Bare);
        sig_whole.watch_char_table_whole(st, SymbolMode::Bare);

        // 1. 写入已存在的深层非 ASCII 子表（0x03B1）：
        //    - 整表监听者必须经根表平面位立即唤醒；
        //    - ASCII 监听者（含带 cons 变体）必须 0 误唤醒！
        char_table_set_char_direct(st, 0x03B1, Value::cons(Value::fixnum(1), Value::NIL), SymbolMode::Bare);
        assert!(
            sig_whole.is_dirty(),
            "deep non-ASCII write must wake watch_char_table_whole via root plane mask"
        );
        assert!(
            !sig_ascii.is_dirty(),
            "deep non-ASCII write must NOT falsely wake watch_char_table_ascii"
        );
        assert!(
            !sig_ascii_cons.is_dirty(),
            "deep non-ASCII write must NOT falsely wake watch_char_table_ascii_with_cons"
        );

        // 2. 原地 `(setcar (aref st ?a) 1)` 修改 ASCII 槽内 cons 条目：
        //    `watch_char_table_ascii_with_cons` 必须立即唤醒！
        assert!(set_cons_car(entry_a, Value::fixnum(1)));
        assert!(
            sig_ascii_cons.is_dirty(),
            "in-place setcar on ASCII entry cons must wake watch_char_table_ascii_with_cons"
        );
        assert!(
            !sig_ascii.is_dirty(),
            "plain watch_char_table_ascii only watches table structure/ascii subtable"
        );
    }

    #[test]
    fn watch_scope_structured_concurrency_cancellation_and_commit() {
        use crate::tagged::gc::{TestHeap, set_tagged_heap};
        use crate::tagged::mutate::set_vector_slot;
        use crate::value::Value;
        use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

        let mut heap = TestHeap::new();
        set_tagged_heap(&mut heap);

        // 1. 作用域提前退出（未 commit）时 RAII Drop 自动取消所有派发给后台线程的 WatchGuard
        let child_saw_cancel = AtomicBool::new(false);
        std::thread::scope(|s| {
            let scope = WatchScope::new();
            let guard = scope.child_guard();
            assert!(scope.is_valid());
            assert!(!guard.is_cancelled());
            let flag = &child_saw_cancel;
            s.spawn(move || {
                while !guard.is_cancelled() {
                    std::hint::spin_loop();
                }
                flag.store(true, AtomicOrdering::Release);
            });
            // 未调用 commit，离开作用域触发 Drop -> cancel
            drop(scope);
        });
        assert!(child_saw_cancel.load(AtomicOrdering::Acquire));

        // 2. 依赖槽位在作用域内被写脏 -> commit() 返回 None 且 is_cancelled() == true
        let vec = Value::vector(vec![Value::fixnum(10), Value::fixnum(20)]);
        let scope_dirty = WatchScope::with_domains(DomainMask::FACE).expect("installed heap");
        scope_dirty.signal().watch_or_object(HeapWatchTarget::Index {
            object: vec,
            index: 1,
        });
        assert!(set_vector_slot(vec, 0, Value::fixnum(99)));
        assert!(
            scope_dirty.is_valid(),
            "unrelated slot write must not cancel WatchScope"
        );
        assert!(set_vector_slot(vec, 1, Value::fixnum(88)));
        assert!(scope_dirty.is_cancelled());
        assert!(scope_dirty.commit().is_none());

        // 3. 作用域全程干净 -> commit() 交出持久化 WatchGuard 且不再随 Drop 误取消
        let scope_ok = WatchScope::with_domains(DomainMask::FACE).expect("installed heap");
        scope_ok.signal().watch_or_object(HeapWatchTarget::Index {
            object: vec,
            index: 1,
        });
        let committed = scope_ok.commit().expect("clean scope must commit");
        assert!(committed.is_valid());
        assert!(set_vector_slot(vec, 1, Value::fixnum(77)));
        assert!(committed.is_cancelled());
    }
}
