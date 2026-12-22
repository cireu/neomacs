//! Heap object headers and layouts for the tagged pointer GC.
//!
//! # Object categories
//!
//! **Cons cells** — no header, just `(car, cdr)` = 16 bytes.
//! GC uses an external mark bitmap in the cons block allocator.
//!
//! **Strings, Floats** — have a `GcHeader` for mark bit and sweep list.
//!
//! **Vectorlike objects** — have a `VecLikeHeader` (extends `GcHeader`)
//! with a `type_tag` field distinguishing vectors, hash tables, lambdas,
//! macros, bytecode, buffers, markers, overlays, records, etc.

use super::value::TaggedValue;
use crate::intern::NameId;
use crate::intern::SymId;
use malachite::integer::Integer;
use neovm_display_identity::{VideoId, WebViewId};
use num_enum::{IntoPrimitive, TryFromPrimitive};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

mod atomic_value;
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) use atomic_value::AtomicTaggedValue;
#[cfg(feature = "sqlite")]
pub(crate) mod sqlite_finalizer;
#[cfg(all(any(test, feature = "test-support"), feature = "sqlite"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) use sqlite_finalizer::sqlite_obj_finalizer_installed;
mod value_vec;
pub(crate) use value_vec::OwnedValueVec;

// ---------------------------------------------------------------------------
// ConsCell — sealed in private sibling `tagged::cons_cell`, re-exported here
// for source compatibility.
// ---------------------------------------------------------------------------

pub use super::cons_cell::{ConsCdrOrNext, ConsCdrWord, ConsCell, ConsWord};

// ---------------------------------------------------------------------------
// GcHeader — shared header for all non-cons heap objects
// ---------------------------------------------------------------------------

/// GC header prepended to every non-cons heap object.
///
/// Provides mark bit for garbage collection and an intrusive linked list
/// pointer for sweep-phase traversal.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, IntoPrimitive, TryFromPrimitive)]
pub enum HeapObjectKind {
    String = 0,
    Float = 1,
    VecLike = 2,
    /// 24B 有头 ConsCell（Byte 0..4 为统一 GcHeader，Byte 4..8 为保留 aux 槽）。
    Cons = 3,
}

#[repr(C)]
pub struct GcHeader {
    /// Byte 0：Riptide 单字节三态机（White=0 / Grey=1 / Black=2 / PermanentBlack=3），
    /// 由 JIT 写屏障与软件写屏障以偏移 0 直读。
    pub riptide_state: AtomicU8,
    /// Byte 1：粘性集合读取/分类监视标记位（Observed=bit0 / CategoryWatched=bit1），
    /// 由编译期字符串/向量写路径以偏移 1 直读。
    pub(crate) collection_observed: AtomicU8,
    /// Byte 2：三态并发标记奇偶字节（P3.1 C2.2：`0` 未标记，`1`/`2` 对应 `MarkParity::One/Two`）。
    /// 年轻堆对象在每次 GC 开始时通过翻转堆奇偶实现 O(1) 清零，并发 Marker 通过原子 swap 认领。
    pub marked: AtomicU8,
    /// Byte 3：打包元数据原子字节（全原子 4B 头保证跨指针转换在 Miri 下零 UnsafeCell 别名 UB）：
    /// - bits 0..2：`HeapObjectKind`（0=String, 1=Float, 2=VecLike）
    /// - bits 2..4：代际状态（0=Young, 1=Old/Tenured, 2=Permanent）
    /// - bit 4：`BOXED`（残余 Box 链表对象，挂于 `all_objects`/`old_objects`/`tenured_objects`）
    /// - bit 5：`IMAGE_RESIDENT`（由 pdump 加载器从转储镜像行重建的常驻对象）
    /// - bit 6：`REMEMBERED`（已在记忆集中，由写屏障原子置位、GC 停顿期原子清零）
    /// - bit 7：`HAS_PROPS`（预留：字符串文本属性侧表快路径标记位）
    pub(crate) meta: AtomicU8,
}

/// The flags byte of a [`GcHeader`] (byte 5; P3.0 §3.1).
///
/// - bit 0 `boxed`: a residual `Box` veclike this heap linked
///   (`TaggedHeap::link_veclike`): on no block or page, owned through the
///   heap's `non_cons_object_addrs`. Set once, before publication, and gone
///   with the object. It lets a marker that holds a LIVE object answer
///   "owned boxed object" from the header instead of the addr-set probe; the
///   ownership oracles for arbitrary addresses still ask the set, which is
///   exact even for a dangling one.
/// - bit 1 `image_resident`: the pdump loader reconstructed this heap object
///   from a dump-image row (`TaggedHeap::note_image_object`). The first
///   partition cycle is the only reader: an image resident becomes
///   `permanent`, exactly like the mapped image; every other runtime survivor
///   becomes ordinary tenured old. Mapped image objects never need it (their
///   residency is the mapped side tables), and generated code never reads the
///   byte.
///
/// The pdump image writes this byte as 0; mapped and static headers never
/// have `boxed`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeaderFlags(u8);

impl HeaderFlags {
    const BOXED: u8 = 1 << 0;
    const IMAGE_RESIDENT: u8 = 1 << 1;

    /// No flags.
    pub const NONE: Self = Self(0);

    /// Is the object a boxed object linked by its heap?
    #[inline(always)]
    pub fn boxed(self) -> bool {
        self.0 & Self::BOXED != 0
    }

    /// These flags with `boxed` set.
    #[inline]
    pub(crate) fn with_boxed(self) -> Self {
        Self(self.0 | Self::BOXED)
    }

    /// Was this heap object reconstructed from a dump-image row by the pdump
    /// loader? Set once, before the object is published.
    #[inline(always)]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn image_resident(self) -> bool {
        self.0 & Self::IMAGE_RESIDENT != 0
    }

    /// These flags with `image_resident` set.
    #[inline]
    pub(crate) fn with_image_resident(self) -> Self {
        Self(self.0 | Self::IMAGE_RESIDENT)
    }
}

/// A cycle's mark parity: the value a mark byte holds when its object is
/// marked in that cycle ([`GcHeader::marked`]). The heap alternates
/// `One ↔ Two` at every collection start; `0` (neither) is unmarked under
/// both.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, IntoPrimitive)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) enum MarkParity {
    One = 1,
    Two = 2,
}

impl MarkParity {
    /// The next cycle's parity.
    #[inline(always)]
    pub fn flip(self) -> Self {
        match self {
            MarkParity::One => MarkParity::Two,
            MarkParity::Two => MarkParity::One,
        }
    }

    /// The mark byte this parity stores.
    #[inline(always)]
    pub fn byte(self) -> u8 {
        self as u8
    }
}

/// The mark byte of an object marked in no cycle: white under both
/// parities.
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) const UNMARKED_AT_REST: u8 = 0;

/// The generation byte of a [`GcHeader`] (byte 6; P3.0 §3.1, P3.1 §3.2).
///
/// - bit 0 `permanent`: an image resident. Reserved for objects that came
///   from the mapped dump image or that the pdump loader reconstructed from a
///   dump-image row (the loader-stamped [`HeaderFlags::image_resident`] bit).
///   The first partition cycle's promotion (`promote_and_blacken_world_stopped`) makes
///   exactly those permanent, and a [`ImageResident`] proof is required:
///   never traced, never swept, not even by a major. Implies `tenured`.
///   Runtime survivors of that same cycle are only tenured, never permanent.
/// - bit 1: reserved for the age bit of P3.1 C3.3 (age-2 promotion).
///
/// The pdump image writes this byte as 0 and it is never read for mapped
/// objects.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenBits(u8);

impl GenBits {
    const PERMANENT: u8 = 1 << 0;

    /// No generation bits: a young (or old, not permanent) object.
    pub const NONE: Self = Self(0);

    /// Is the object a permanent image resident?
    #[inline(always)]
    pub fn permanent(self) -> bool {
        self.0 & Self::PERMANENT != 0
    }

    /// These bits with `permanent` set. Private to [`GcHeader::make_permanent`],
    /// which requires an [`ImageResident`] proof, so no runtime promotion path
    /// can reach it.
    #[inline]
    fn with_permanent(self) -> Self {
        Self(self.0 | Self::PERMANENT)
    }
}

/// Proof that a heap object was reconstructed from a dump-image row.
///
/// Minted only from the loader-stamped [`HeaderFlags::image_resident`] bit, and
/// the only argument [`GcHeader::make_permanent`] accepts. GC promotion code
/// cannot obtain one for a runtime allocation, so the permanent generation
/// stays reserved for the dump image.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) struct ImageResident(());

impl ImageResident {
    /// Minted only for a header the pdump loader stamped as an image row.
    #[inline]
    pub(super) fn from_image_row(header: &GcHeader) -> Option<Self> {
        header.is_image_resident().then_some(Self(()))
    }

    /// Test-only capability for fixtures that need an immortal object.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline]
    pub(crate) fn for_test() -> Self {
        Self(())
    }
}

/// Which generations a collection traces and sweeps (P3.1 §3.1, §3.5): the
/// argument of THE generation predicate, [`GcHeader::black_by_generation`].
///
/// Legacy cycles and generational minors use [`CollectionScope::Young`]:
/// tenured objects are black. Generational majors use [`CollectionScope::Full`]
/// to trace and reclaim ordinary old objects while permanents stay black.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) enum CollectionScope {
    /// Old and permanent objects are black: legacy cycles and minors.
    Young,
    /// Only permanent objects are black: a major.
    Full,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RememberedState {
    Unlogged = 0,
    Logged = 1,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CollectionObservedState {
    Unobserved = 0,
    /// Bit 0: sticky `collection_reads` observation (paired with
    /// `observation_radix` noncons metadata). Kept during Phase 0-2 coexistence
    /// until Phase 3-4 retires `collection_reads`.
    Observed = 1 << 0,
    /// Bit 1: `WATCH_CATEGORY` — category-table / `BoolVectorObj` / `SubCharTableObj`
    /// coarse domain watch bit.
    CategoryWatched = 1 << 1,
}

/// `GcHeader::collection_observed`（即统一 `watch_mask` 字节，偏移 1）位域定义：
/// - `bit 0`: 旧 `collection_reads` 兼容位（Phase 3-4 退役）
/// - `bit 1`: `WATCH_CATEGORY`（零侧表粗域 One-Shot）
/// - `bit 2`: `WATCH_FACE`（零侧表粗域 One-Shot）
/// - `bit 3`: `WATCH_DISPLAY`（零侧表粗域 One-Shot）
/// - `bit 4`: `WATCH_INVISIBILITY`（零侧表粗域 One-Shot）
/// - `bit 7`: `WATCH_HAS_LOT`（256 桶 `WatchParkingLot` 精确监听门控位）
pub const WATCH_LEGACY_OBSERVED: u8 = 1 << 0;
pub const WATCH_CATEGORY: u8 = 1 << 1;
pub const WATCH_FACE: u8 = 1 << 2;
pub const WATCH_DISPLAY: u8 = 1 << 3;
pub const WATCH_INVISIBILITY: u8 = 1 << 4;
pub const WATCH_DOMAIN_MASK: u8 =
    WATCH_CATEGORY | WATCH_FACE | WATCH_DISPLAY | WATCH_INVISIBILITY;
pub const WATCH_HAS_LOT: u8 = 1 << 7;

// 4B 紧凑头布局静态契约：JIT 仅直读偏移 0 (`riptide_state`) 与偏移 1 (`collection_observed`)。
const _: () = assert!(std::mem::offset_of!(GcHeader, riptide_state) == 0);
const _: () = assert!(std::mem::offset_of!(GcHeader, collection_observed) == 1);
const _: () = assert!(std::mem::offset_of!(GcHeader, marked) == 2);
const _: () = assert!(std::mem::offset_of!(GcHeader, meta) == 3);
const _: () = assert!(std::mem::size_of::<GcHeader>() == 4);
const _: () = assert!(std::mem::align_of::<GcHeader>() == 1);

/// The sticky collection observation byte used by compiled string/vector stores.
#[cfg_attr(not(feature = "jit"), allow(dead_code))]
#[doc(hidden)]
pub const GC_HEADER_COLLECTION_OBSERVED_OFFSET: usize =
    std::mem::offset_of!(GcHeader, collection_observed);

/// `GcHeader::meta` 位域定义：
/// - bits 0..2: `HeapObjectKind` (0=String, 1=Float, 2=VecLike)
/// - bits 2..4: 代际 (0=Young, 1=Old, 2=Permanent)
/// - bit 4: `BOXED`
/// - bit 5: `IMAGE_RESIDENT`
/// - bit 6: `REMEMBERED`
/// - bit 7: `HAS_PROPS`
const META_KIND_MASK: u8 = 0b0000_0011;
const META_GEN_SHIFT: u8 = 2;
const META_GEN_MASK: u8 = 0b0000_1100;
const META_GEN_YOUNG: u8 = 0 << META_GEN_SHIFT;
const META_GEN_OLD: u8 = 1 << META_GEN_SHIFT;
const META_GEN_PERMANENT: u8 = 2 << META_GEN_SHIFT;
const META_BOXED: u8 = 1 << 4;
const META_IMAGE_RESIDENT: u8 = 1 << 5;
const META_REMEMBERED: u8 = 1 << 6;
const META_HAS_PROPS: u8 = 1 << 7;

impl GcHeader {
    #[inline]
    pub const fn new(kind: HeapObjectKind) -> Self {
        Self {
            riptide_state: AtomicU8::new(crate::tagged::riptide::DEFINITELY_WHITE),
            collection_observed: AtomicU8::new(CollectionObservedState::Unobserved as u8),
            // Unmarked at rest: white under both parities. Heap allocation
            // paths overwrite this at the link seams (born-at-parity); this
            // default is what mapped/static headers keep.
            marked: AtomicU8::new(UNMARKED_AT_REST),
            meta: AtomicU8::new(kind as u8),
        }
    }

    /// 读取对象大类（String / Float / VecLike / Cons）。
    #[inline(always)]
    pub fn kind(&self) -> HeapObjectKind {
        match self.meta.load(Ordering::Relaxed) & META_KIND_MASK {
            0 => HeapObjectKind::String,
            1 => HeapObjectKind::Float,
            2 => HeapObjectKind::VecLike,
            3 => HeapObjectKind::Cons,
            _ => unreachable!(),
        }
    }

    /// 是否已晋升老年代或常驻代（Old 或 Permanent）。
    #[inline(always)]
    pub fn is_tenured(&self) -> bool {
        (self.meta.load(Ordering::Relaxed) & META_GEN_MASK) != META_GEN_YOUNG
    }

    /// 是否为常驻代对象（Permanent，仅限镜像行重建对象）。
    #[inline(always)]
    pub fn is_permanent(&self) -> bool {
        (self.meta.load(Ordering::Relaxed) & META_GEN_MASK) == META_GEN_PERMANENT
    }

    /// 是否为挂入侵入式链表的残余 Box 对象。
    #[inline(always)]
    pub fn is_boxed(&self) -> bool {
        (self.meta.load(Ordering::Relaxed) & META_BOXED) != 0
    }

    /// 标记为残余 Box 对象（在对象发布前写入一次）。
    #[inline(always)]
    pub(crate) fn set_boxed(&self) {
        self.meta.fetch_or(META_BOXED, Ordering::Relaxed);
    }

    /// 是否为 pdump 镜像重建的常驻候选对象。
    #[inline(always)]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn is_image_resident(&self) -> bool {
        (self.meta.load(Ordering::Relaxed) & META_IMAGE_RESIDENT) != 0
    }

    /// 标记为 pdump 镜像重建的常驻候选对象（在对象发布前写入一次）。
    #[inline(always)]
    pub(crate) fn set_image_resident(&self) {
        self.meta.fetch_or(META_IMAGE_RESIDENT, Ordering::Relaxed);
    }

    /// 字符串是否挂有文本属性（ParkingLot 侧表门控位，`Acquire` 与写侧 `Release` 配对）。
    #[inline(always)]
    pub fn has_props(&self) -> bool {
        (self.meta.load(Ordering::Acquire) & META_HAS_PROPS) != 0
    }

    /// 设置或清除字符串文本属性侧表门控位：
    /// - 置位用 `Release`：保证并发 GC 一旦观测到 `HAS_PROPS == 1`，侧表条目已发布；
    /// - 清位用 `AcqRel`：保证先清位再释放侧表条目，STW 不会访问已删键。
    #[inline(always)]
    pub(crate) fn set_has_props(&self, has_props: bool) {
        if has_props {
            self.meta.fetch_or(META_HAS_PROPS, Ordering::Release);
        } else {
            self.meta.fetch_and(!META_HAS_PROPS, Ordering::AcqRel);
        }
    }

    /// 兼容视图：解压 `HeaderFlags`。
    #[inline(always)]
    pub fn flags(&self) -> HeaderFlags {
        let m = self.meta.load(Ordering::Relaxed);
        let mut f = HeaderFlags::NONE;
        if (m & META_BOXED) != 0 {
            f = f.with_boxed();
        }
        if (m & META_IMAGE_RESIDENT) != 0 {
            f = f.with_image_resident();
        }
        f
    }

    /// 兼容视图：解压 `GenBits`。
    #[inline(always)]
    pub fn generation(&self) -> GenBits {
        if self.is_permanent() {
            GenBits::NONE.with_permanent()
        } else {
            GenBits::NONE
        }
    }

    /// 读取原始 `meta` 打包字节（仅供内部测试备份/断言）。
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline(always)]
    pub(crate) fn raw_meta(&self) -> u8 {
        self.meta.load(Ordering::Relaxed)
    }

    /// 恢复原始 `meta` 打包字节（仅供 STW 单元测试复原夹具）。
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline(always)]
    pub(crate) fn restore_meta_for_test(&mut self, raw: u8) {
        *self.meta.get_mut() = raw;
    }

    /// 仅在世界停顿/单元测试下直接切换年轻/老年代位（不修改 Permanent 之外的其它位）。
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline]
    pub(crate) fn set_tenured_for_test(&mut self, tenured: bool) {
        let m = *self.meta.get_mut();
        *self.meta.get_mut() = if tenured {
            if (m & META_GEN_MASK) == META_GEN_YOUNG {
                (m & !META_GEN_MASK) | META_GEN_OLD
            } else {
                m
            }
        } else {
            (m & !META_GEN_MASK) | META_GEN_YOUNG
        };
    }

    /// Publish this object's sticky observation before recording its read.
    ///
    /// The only cross-crate route is the
    /// `test_support::authority::mark_collection_observed` fence (AUTHORITY
    /// row 2); production visibility stays `pub(crate)` with no A-prime.
    #[inline]
    pub(crate) fn mark_collection_observed(&self) -> bool {
        if self.collection_observed() {
            return false;
        }
        (self
            .collection_observed
            .fetch_or(CollectionObservedState::Observed as u8, Ordering::Release)
            & CollectionObservedState::Observed as u8)
            == 0
    }

    #[inline]
    #[doc(hidden)]
    pub fn collection_observed(&self) -> bool {
        (self.collection_observed.load(Ordering::Acquire) & CollectionObservedState::Observed as u8)
            != 0
    }

    /// Unified `watch_mask` atomic byte at offset 1 of `GcHeader`.
    #[inline(always)]
    pub fn watch_mask(&self) -> &AtomicU8 {
        &self.collection_observed
    }

    #[inline(always)]
    pub fn watch_bits_relaxed(&self) -> u8 {
        self.collection_observed.load(Ordering::Relaxed)
    }

    /// 原子置位一个或多个粗域监视位（已置位时跳过 RMW，零总线流量）。
    #[inline(always)]
    pub fn arm_watch_bits(&self, bits: u8) {
        if (self.collection_observed.load(Ordering::Relaxed) & bits) != bits {
            self.collection_observed.fetch_or(bits, Ordering::Release);
        }
    }

    #[inline(always)]
    pub fn has_watch_lot(&self) -> bool {
        (self.collection_observed.load(Ordering::Relaxed) & WATCH_HAS_LOT) != 0
    }

    #[inline(always)]
    pub fn has_domain_watch(&self) -> bool {
        (self.collection_observed.load(Ordering::Relaxed) & WATCH_DOMAIN_MASK) != 0
    }

    /// 热路径 16-bit 合并读取：`offset 0 (riptide_state) | (offset 1 (watch_mask) << 8)`。
    /// 仅当 `riptide_state < 2 && watch_mask == 0` 时返回 `< 2`（直接跳过慢路径）。
    #[inline(always)]
    pub fn combined_barrier_word_relaxed(&self) -> u16 {
        let state = self.riptide_state.load(Ordering::Relaxed) as u16;
        let watch = self.collection_observed.load(Ordering::Relaxed) as u16;
        state | (watch << 8)
    }

    /// Sticky-mark a `BoolVectorObj` or `SubCharTableObj` that was visited by
    /// a table-level category scan (`char_table_category_bit_runs`).
    #[inline]
    pub fn mark_category_watched(&self) {
        self.arm_watch_bits(WATCH_CATEGORY);
    }

    /// Whether this `BoolVectorObj` or `SubCharTableObj` was read by a
    /// table-level category scan and therefore must bump the owning World's
    /// `category_watched_tick` / `DomainWatchEpochs::category` on mutation.
    #[inline]
    pub fn is_category_watched(&self) -> bool {
        (self.collection_observed.load(Ordering::Relaxed) & WATCH_CATEGORY) != 0
    }

    /// Clear a dying object's mark under collector/mutator exclusion. No
    /// observation or collection write to this object may still be in flight.
    ///
    /// The clear is a WRITE: cross-crate test clears go through
    /// `test_support::authority::clear_collection_observed_for_test`
    /// (AUTHORITY row); the method itself stays pub(crate) with no A-prime.
    #[inline]
    pub(crate) fn clear_collection_observed(&self) {
        let cleared = self.collection_observed()
            && crate::tagged::gc::clear_noncons_collection_observed_metadata(
                self as *const Self as usize,
            );
        self.collection_observed
            .store(CollectionObservedState::Unobserved as u8, Ordering::Release);
        if cleared {
            // Clear both representations before publishing reclamation to
            // cold ledgers and clearing the collecting mutator's recent reads,
            // before freeing/reuse.
            crate::tagged::gc::advance_collection_observation_epoch();
        }
    }

    /// A header of `kind` born marked at `parity`.
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) const fn new_marked(kind: HeapObjectKind, parity: MarkParity) -> Self {
        Self {
            riptide_state: AtomicU8::new(crate::tagged::riptide::DEFINITELY_WHITE),
            collection_observed: AtomicU8::new(CollectionObservedState::Unobserved as u8),
            marked: AtomicU8::new(parity as u8),
            meta: AtomicU8::new(kind as u8),
        }
    }

    /// THE generation predicate (P3.1 C2.1): is this object black by its
    /// generation in a collection of `scope` — never traced, never swept, and
    /// its mark never interpreted? Every mark, sweep, verifier, finalizer,
    /// marker and claim reader that short-circuits on a generation asks this,
    /// BEFORE interpreting the mark (a tenured object's mark is frozen).
    #[inline(always)]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn black_by_generation(&self, scope: CollectionScope) -> bool {
        match scope {
            CollectionScope::Young => self.is_tenured(),
            CollectionScope::Full => self.is_permanent(),
        }
    }

    /// Promote to the permanent generation (world stopped): tenured and
    /// permanent. Only an [`ImageResident`] proof may do so; runtime promotion
    /// uses [`GcHeader::promote_to_old_generation`].
    #[inline]
    pub(crate) fn make_permanent(&mut self, _resident: &ImageResident) {
        let m = *self.meta.get_mut();
        *self.meta.get_mut() = (m & !META_GEN_MASK) | META_GEN_PERMANENT;
        self.riptide_state
            .store(crate::tagged::riptide::PERMANENT_BLACK, Ordering::Release);
    }

    /// 24B 有头 Cons 专用（STW 晋升）：在 `&self` 上原子置老年代位并将 `riptide_state` 置为 `POSSIBLY_BLACK`。
    #[inline(always)]
    pub(crate) fn promote_cons_old_world_stopped(&self) {
        let m = self.meta.load(Ordering::Relaxed);
        if (m & META_GEN_MASK) == META_GEN_YOUNG {
            self.meta
                .store((m & !META_GEN_MASK) | META_GEN_OLD, Ordering::Relaxed);
        }
        self.riptide_state
            .store(crate::tagged::riptide::POSSIBLY_BLACK, Ordering::Relaxed);
    }

    /// 24B 有头 Cons 专用（STW Major 死亡老 Cons 降级）：清回 Young 且 `riptide_state = DEFINITELY_WHITE`，
    /// 保留 `watch_mask` 供随后的 `ConsBlock::sweep_intervals` 清理 `WatchParkingLot`。
    #[inline(always)]
    pub(crate) fn demote_cons_young_world_stopped(&self) {
        let m = self.meta.load(Ordering::Relaxed);
        if (m & META_GEN_MASK) != META_GEN_YOUNG {
            self.meta
                .store((m & !META_GEN_MASK) | META_GEN_YOUNG, Ordering::Relaxed);
        }
        self.riptide_state
            .store(crate::tagged::riptide::DEFINITELY_WHITE, Ordering::Relaxed);
    }

    /// Promote a runtime survivor to the ordinary-old (tenured) generation
    /// (world stopped): traced by every full collection, swept, and freed when
    /// dead. Never sets the permanent bit.
    #[inline]
    pub(crate) fn promote_to_old_generation(&mut self) {
        let m = *self.meta.get_mut();
        if (m & META_GEN_MASK) == META_GEN_YOUNG {
            *self.meta.get_mut() = (m & !META_GEN_MASK) | META_GEN_OLD;
        }
        crate::tagged::riptide::marker_blacken_before_scan(&self.riptide_state);
    }

    /// Whether a write by the (non-cons, outside-the-window) owner whose
    /// header is at `header` must reach the heap: it is tenured and the
    /// remembered set has not recorded it yet.
    ///
    /// # Safety
    ///
    /// `header` must point at a live `GcHeader`.
    #[inline(always)]
    pub(crate) unsafe fn needs_remembering(header: *const GcHeader) -> bool {
        let m = unsafe { (*header).meta.load(Ordering::Relaxed) };
        (m & META_GEN_MASK) != META_GEN_YOUNG && (m & META_REMEMBERED) == 0
    }

    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn is_remembered(&self) -> bool {
        (self.meta.load(Ordering::Relaxed) & META_REMEMBERED) != 0
    }

    /// Claim logging responsibility once across mutators via atomic bit-set.
    /// Returns `true` iff this call transitioned `REMEMBERED` from 0 → 1.
    #[inline]
    pub(crate) fn claim_remembered(&self) -> bool {
        (self.meta.fetch_or(META_REMEMBERED, Ordering::Relaxed) & META_REMEMBERED) == 0
    }

    /// 清除 `REMEMBERED` 标记位（在停顿期/记忆集重置时调用）。
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn clear_remembered(&self) {
        self.meta.fetch_and(!META_REMEMBERED, Ordering::Relaxed);
    }

    /// 直接设置/清除 `REMEMBERED` 标记位（仅供测试夹具）。
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline]
    pub(crate) fn set_remembered_for_test(&self, logged: bool) {
        if logged {
            self.meta.fetch_or(META_REMEMBERED, Ordering::Relaxed);
        } else {
            self.meta.fetch_and(!META_REMEMBERED, Ordering::Relaxed);
        }
    }

    /// Read the RAW mark byte (relaxed). Only meaningful compared against
    /// the owning heap's parity — use `is_marked_at` unless you are
    /// asserting the raw byte itself (e.g. "never touched", or frozen).
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn raw_mark(&self) -> u8 {
        self.marked.load(Ordering::Relaxed)
    }

    /// Whether the raw mark byte is set at either parity (not at rest).
    #[inline]
    pub(crate) fn is_marked(&self) -> bool {
        self.raw_mark() != UNMARKED_AT_REST
    }

    /// Store the mark byte (relaxed). Call sites pass the owning heap's
    /// current parity to mark ("this cycle" black), which is also the
    /// correct born-at-parity value at the allocation link seams.
    ///
    /// 注意：空闲期分配也会通过此方法写入 born-at-parity，因此此处不得无条件染黑
    /// `riptide_state`；STW 标记路径请使用 [`Self::mark_for_gc`]，老年代晋升由
    /// `promote_to_old_generation` / `make_permanent` 染黑，并发期标记由
    /// `mark_claim_at` 与 `record_black_born_major` 染黑。
    #[inline]
    pub(crate) fn set_marked(&self, parity: MarkParity) {
        self.marked.store(parity.byte(), Ordering::Relaxed);
    }

    /// STW 标记路径专用：写入当前周期 mark parity，并将对象
    /// `riptide_state` 置为 `POSSIBLY_BLACK`（确保 Full/Major GC 标记已晋升老年代
    /// 对象后写屏障立即可用，不遗留白态）。
    #[inline]
    pub(crate) fn mark_for_gc(&self, parity: MarkParity) {
        crate::tagged::riptide::marker_blacken_before_scan(&self.riptide_state);
        self.marked.store(parity.byte(), Ordering::Relaxed);
    }

    /// Is this young object marked for the cycle whose parity is `parity`?
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn is_marked_at(&self, parity: MarkParity) -> bool {
        self.marked.load(Ordering::Relaxed) == parity.byte()
    }

    /// Atomically CLAIM the mark byte for the cycle whose parity is `parity`:
    /// set it and return `true` iff this call is the one that changed it from
    /// unmarked (`!= parity`: at rest, or the other parity) → marked
    /// (`== parity`). Used by the concurrent GC
    /// thread to mark a heap object exactly once with no `&mut TaggedHeap`, the
    /// non-cons analogue of `atomic_mark_owned_cons_ptr`. `swap` is atomic, so
    /// two threads racing to claim the same object cannot both observe `true`;
    /// a lost race is benign (the object ends up `== parity` either way).
    #[inline]
    pub(crate) fn mark_claim_at(&self, parity: MarkParity) -> bool {
        let claimed = self.marked.swap(parity.byte(), Ordering::Relaxed) != parity.byte();
        if claimed {
            crate::tagged::riptide::marker_blacken_before_scan(&self.riptide_state);
        }
        claimed
    }
}

// ---------------------------------------------------------------------------
// Typed heap objects
// ---------------------------------------------------------------------------

/// Heap-allocated string object (32B 整槽: 4B `GcHeader` + 4B `cached_hash` + 24B `LispString`).
#[repr(C)]
pub struct StringObj {
    pub header: GcHeader,
    /// 缓存的字符串 `equal` 哈希值（`0` 表示尚未缓存或已失效；真实 0 夹为 1）。
    pub cached_hash: AtomicU32,
    pub data: crate::heap_types::LispString,
}

impl StringObj {
    #[inline]
    pub fn new(data: crate::heap_types::LispString) -> Self {
        Self {
            header: GcHeader::new(HeapObjectKind::String),
            cached_hash: AtomicU32::new(0),
            data,
        }
    }

    /// 读取或按需惰性计算 32 位非零 `equal` 哈希缓存（pdump 映射串在导出期已预计算，不触发脏写）。
    #[inline(always)]
    pub fn cached_equal_hash(&self) -> u32 {
        let cached = self.cached_hash.load(Ordering::Relaxed);
        if cached != 0 {
            return cached;
        }
        self.compute_and_cache_equal_hash()
    }

    #[cold]
    #[inline(never)]
    fn compute_and_cache_equal_hash(&self) -> u32 {
        let h = crate::value::compute_string_equal_hash32(
            self.data.as_bytes(),
            self.data.schars(),
        );
        self.cached_hash.store(h, Ordering::Relaxed);
        h
    }

    /// 字符串字节内容发生变更前/时失效 `cached_hash`（避免脏缓存）。
    #[inline(always)]
    pub fn invalidate_cached_hash(&self) {
        if self.cached_hash.load(Ordering::Relaxed) != 0 {
            self.cached_hash.store(0, Ordering::Relaxed);
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<StringObj>() == 32);
    assert!(std::mem::offset_of!(StringObj, header) == 0);
    assert!(std::mem::offset_of!(StringObj, cached_hash) == 4);
    assert!(std::mem::offset_of!(StringObj, data) == 8);
};

/// Heap-allocated float object (16B, align 16: 4B `GcHeader` + 4B `_pad` + 8B `f64`).
///
/// 16B 强制对齐保证了所有堆分配和 pdump 映射的 `FloatObj` 地址低 4 位恒为 `0b0000`，
/// 打上 `TAG_FLOAT (0b111)` 后低 4 位恒为 `0b0111`，为后续 `0b1111` Self-Tagged Float
/// 提供编译期与运行时双重正交保障。
#[repr(C, align(16))]
pub struct FloatObj {
    pub header: GcHeader,
    pub(crate) _pad: u32,
    pub value: f64,
}

impl FloatObj {
    #[inline]
    pub const fn new(value: f64) -> Self {
        Self {
            header: GcHeader::new(HeapObjectKind::Float),
            _pad: 0,
            value,
        }
    }

    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) const fn new_marked(value: f64, parity: MarkParity) -> Self {
        Self {
            header: GcHeader::new_marked(HeapObjectKind::Float, parity),
            _pad: 0,
            value,
        }
    }
}

/// Byte offset of [`FloatObj::value`] from the object pointer.
///
/// `pub(crate)` so the JIT lowering unboxes a float against the SAME layout
/// the runtime boxes it with, rather than hardcoding a header size that a
/// change to [`GcHeader`] would silently invalidate.
#[doc(hidden)]
pub const FLOAT_VALUE_OFFSET: i32 = std::mem::offset_of!(FloatObj, value) as i32;

const _: () = {
    assert!(std::mem::size_of::<FloatObj>() == 16);
    assert!(std::mem::align_of::<FloatObj>() == 16);
    assert!(FLOAT_VALUE_OFFSET == 8);
};

// ---------------------------------------------------------------------------
// Vectorlike — catch-all for complex heap types
// ---------------------------------------------------------------------------

/// Sub-type tag for vectorlike objects.
/// Stored in the `VecLikeHeader`, distinguishes the many heap types
/// that share the GNU `Lisp_Vectorlike` pointer tag.
///
/// Discriminants mirror GNU's `enum pvec_type` for every runtime object that
/// has a GNU counterpart.  Neomacs-only transitional tags live after
/// `PVEC_FONT`; those are explicit compatibility debt, not GNU semantics.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, IntoPrimitive, TryFromPrimitive)]
pub enum VecLikeType {
    Vector = 0,
    /// Arbitrary-precision integer (GNU `PVEC_BIGNUM`).
    Bignum = 2,
    Marker = 3,
    Overlay = 4,
    /// Finalizer object (GNU `PVEC_FINALIZER`).
    Finalizer = 5,
    /// Symbol with source position (GNU `PVEC_SYMBOL_WITH_POS`).
    SymbolWithPos = 6,
    /// User pointer for dynamic module API (GNU `PVEC_USER_PTR`).
    UserPtr = 8,
    /// Asynchronous subprocess / network / pipe / serial connection
    /// (GNU `PVEC_PROCESS`).
    Process = 9,
    Frame = 10,
    Window = 11,
    /// Packed bool-vector (GNU `PVEC_BOOL_VECTOR`): [`BoolVectorObj`].
    BoolVector = 12,
    Buffer = 13,
    HashTable = 14,
    /// Obarray object (GNU `PVEC_OBARRAY`).
    Obarray = 15,
    /// Display terminal object (GNU `PVEC_TERMINAL`).
    Terminal = 16,
    /// Saved window configuration (GNU `PVEC_WINDOW_CONFIGURATION`). Stored with
    /// the same `{header, data}` layout as a record, but a distinct type tag so
    /// it is opaque to the vector/array/sequence predicates (as in GNU).
    WindowConfiguration = 17,
    /// Built-in function (like GNU's PVEC_SUBR).
    Subr = 18,
    /// Embedded widget model object (GNU `PVEC_XWIDGET`).
    Xwidget = 20,
    /// Embedded widget view object (GNU `PVEC_XWIDGET_VIEW`).
    XwidgetView = 21,
    /// Lisp thread object (GNU `PVEC_THREAD`).
    Thread = 22,
    /// Mutex object (GNU `PVEC_MUTEX`).
    Mutex = 23,
    /// Condition-variable object (GNU `PVEC_CONDVAR`).
    CondVar = 24,
    /// Dynamic module function (GNU `PVEC_MODULE_FUNCTION`).
    ModuleFunction = 25,
    /// A native tree-sitter node (GNU `PVEC_TS_NODE`). Its private slots use
    /// `RecordObj` storage, with a distinct, Lisp-unforgeable type tag.
    TsNode = 28,
    /// SQLite database or statement object (like GNU's PVEC_SQLITE).
    Sqlite = 30,
    /// Lisp closures are GNU `PVEC_CLOSURE`.
    Lambda = 31,
    /// Character table (like GNU's PVEC_CHAR_TABLE).
    CharTable = 32,
    /// Internal sub character table (like GNU's PVEC_SUB_CHAR_TABLE).
    SubCharTable = 33,
    Record = 34,
    /// Opened font object (GNU `PVEC_FONT`). Font specs and entities remain
    /// ordinary tagged vectors; only runtime-opened fonts use this opaque tag.
    Font = 35,
    Macro = 36,
    ByteCode = 37,
    Timer = 38,
    // -----------------------------------------------------------------------
    // 0..=199 留给 GNU Emacs `enum pvec_type` 同步演进；
    // 200..=255 归属 Neomacs 私有扩展类型段，避免与上游新增 PVEC_* 编号冲突。
    // -----------------------------------------------------------------------

    /// GC-managed shader-surface handle (NeoMacs-only; no GNU counterpart).
    /// Wraps a host-allocated surface id from `neomacs-surface-create`; the
    /// sweep queues the id for a best-effort
    /// `DisplayHost::destroy_shader_surface` when the handle dies.
    SurfaceHandle = 200,
    /// GC-managed video-session handle (NeoMacs-only; no GNU counterpart).
    /// The stable [`VideoId`] names a session across native decoder recovery;
    /// it is deliberately a different identity domain from glyph ids.
    VideoHandle = 201,
    /// 1-shot delimited continuation prompt tag (NeoMacs-only).
    PromptTag = 202,
    /// 1-shot delimited continuation object (NeoMacs-only).
    Continuation = 203,
}

impl VecLikeType {}

/// Complete GNU `enum pvec_type` domain (`src/lisp.h`). This records all
/// public GNU pseudovector tag codes even when Neomacs does not yet allocate
/// a corresponding runtime object.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, IntoPrimitive, TryFromPrimitive)]
pub(crate) enum GnuPvecType {
    NormalVector = 0,
    Free = 1,
    Bignum = 2,
    Marker = 3,
    Overlay = 4,
    Finalizer = 5,
    SymbolWithPos = 6,
    MiscPtr = 7,
    UserPtr = 8,
    Process = 9,
    Frame = 10,
    Window = 11,
    BoolVector = 12,
    Buffer = 13,
    HashTable = 14,
    Obarray = 15,
    Terminal = 16,
    WindowConfiguration = 17,
    Subr = 18,
    Other = 19,
    Xwidget = 20,
    XwidgetView = 21,
    Thread = 22,
    Mutex = 23,
    Condvar = 24,
    ModuleFunction = 25,
    NativeCompUnit = 26,
    TsParser = 27,
    TsNode = 28,
    TsCompiledQuery = 29,
    Sqlite = 30,
    Closure = 31,
    CharTable = 32,
    SubCharTable = 33,
    Record = 34,
    Font = 35,
}

impl GnuPvecType {}

use std::sync::OnceLock;

/// 固定 `#[repr(C)]` 三字布局的向量槽存储，同时覆盖 Rust 堆拥有（Owned）与 pdump 映射（Mapped）。
///
/// 布局不变量（编译期 `offset_of!` 与尺寸断言锁死，彻底取代运行时扫内存探测）：
/// - `ptr`（偏移 0）：指向连续的 `AtomicTaggedValue` 数组（空切片时为非空对齐悬垂指针）；
/// - `len`（偏移 8）：当前有效元素个数；
/// - `cap`（偏移 16）：`MAPPED_CAP_SENTINEL (usize::MAX)` 表示只读映射切片，否则为堆拥有容量。
#[repr(C)]
pub struct LispValueVec {
    ptr: *mut AtomicTaggedValue,
    len: usize,
    cap: usize,
    _not_send_sync: std::marker::PhantomData<*mut ()>,
}

const _: () = {
    assert!(std::mem::size_of::<LispValueVec>() == 3 * std::mem::size_of::<usize>());
    assert!(std::mem::offset_of!(LispValueVec, ptr) == 0);
    assert!(std::mem::offset_of!(LispValueVec, len) == std::mem::size_of::<usize>());
    assert!(std::mem::offset_of!(LispValueVec, cap) == 2 * std::mem::size_of::<usize>());
};

/// Byte storage that may alias the mapped dump image — the byte twin of
/// [`LispValueVec`]. Both kinds are read-only; every consumer of the
/// wrapped bytes reads through `as_slice`.
pub struct LispByteVec {
    storage: LispByteVecStorage,
}

enum LispByteVecStorage {
    /// Immutable bytes on the Rust heap, SHARED by clones: every
    /// `make-closure` instance of a prototype holds the prototype's
    /// bytecode string, so a clone is a reference-count increment, not a
    /// copy (212K instances per elb-bytecomp row).
    Owned(std::sync::Arc<[u8]>),
    Mapped {
        ptr: *const u8,
        len: usize,
    },
}

// Mapped bytes are read-only through shared references, same contract as
// `LispValueVecStorage`.
unsafe impl Send for LispByteVecStorage {}
unsafe impl Sync for LispByteVecStorage {}

impl LispByteVec {
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn owned_storage_ref_count_for_test(&self) -> Option<usize> {
        match &self.storage {
            LispByteVecStorage::Owned(bytes) => Some(std::sync::Arc::strong_count(bytes)),
            LispByteVecStorage::Mapped { .. } => None,
        }
    }

    pub fn owned(bytes: Vec<u8>) -> Self {
        Self {
            storage: LispByteVecStorage::Owned(bytes.into()),
        }
    }

    /// Owned storage holding a copy of `bytes` — one allocation, where
    /// [`Self::owned`] of a fresh `Vec` would copy twice.
    pub fn copy_from_slice(bytes: &[u8]) -> Self {
        Self {
            storage: LispByteVecStorage::Owned(bytes.into()),
        }
    }

    /// Wrap a byte range that lives in a mapped image.
    ///
    /// # Safety
    ///
    /// `ptr..ptr+len` must stay valid and immutable for the
    /// process lifetime (the mapped dump image satisfies this).
    pub unsafe fn mapped(ptr: *const u8, len: usize) -> Self {
        Self {
            storage: LispByteVecStorage::Mapped { ptr, len },
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        match &self.storage {
            LispByteVecStorage::Owned(bytes) => bytes,
            LispByteVecStorage::Mapped { ptr, len } => unsafe {
                std::slice::from_raw_parts(*ptr, *len)
            },
        }
    }

    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// Bytes owned on the Rust heap (0 for mapped storage) — GC size
    /// accounting. Every holder of shared owned bytes reports their full
    /// length, as it did when each clone was a private copy, so sharing
    /// does not move GC pacing.
    pub(crate) fn owned_bytes(&self) -> usize {
        match &self.storage {
            LispByteVecStorage::Owned(bytes) => bytes.len(),
            LispByteVecStorage::Mapped { .. } => 0,
        }
    }

    /// Whether `self` and `other` read the same owned allocation (tests).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn shares_storage_with(&self, other: &Self) -> bool {
        match (&self.storage, &other.storage) {
            (LispByteVecStorage::Owned(a), LispByteVecStorage::Owned(b)) => {
                std::sync::Arc::ptr_eq(a, b)
            }
            _ => false,
        }
    }
}

impl std::ops::Deref for LispByteVec {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Clone for LispByteVec {
    #[inline]
    fn clone(&self) -> Self {
        match &self.storage {
            LispByteVecStorage::Owned(bytes) => Self {
                storage: LispByteVecStorage::Owned(std::sync::Arc::clone(bytes)),
            },
            LispByteVecStorage::Mapped { ptr, len } => Self {
                storage: LispByteVecStorage::Mapped {
                    ptr: *ptr,
                    len: *len,
                },
            },
        }
    }
}

impl std::fmt::Debug for LispByteVec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

pub use super::slice_view::{LispValueSlice, LispValueSliceIter};

// 向量元素承载 Lisp 值，仅归所属 mutator 线程使用；并发标记器通过只读快照扫描。
static_assertions::assert_not_impl_any!(LispValueVec: Send, Sync);

/// 并发向量扫描写时复制期间退休的旧 `LispValueVec` 底层缓冲（托管于 `neovm-valloc` `AuxiliaryHeap`）。
///
/// 尺寸与 `Vec<AtomicTaggedValue>` 严格保持 3 字，保证 `TaggedHeap::retired_vector_buffers` 偏移不变。
pub(crate) struct RetiredValueVecBacking {
    ptr: *mut AtomicTaggedValue,
    len: usize,
    cap: usize,
}

// SAFETY: 退休后旧缓冲进入不可变只读态，仅在并发 Marker 汇合后由拥有者释放。
unsafe impl Send for RetiredValueVecBacking {}

impl RetiredValueVecBacking {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.cap
    }
}

impl Drop for RetiredValueVecBacking {
    #[inline]
    fn drop(&mut self) {
        if self.cap > 0 {
            if let Some(nn) = std::ptr::NonNull::new(self.ptr.cast::<u8>()) {
                // SAFETY: `self.ptr` 来自 `AuxiliaryHeap::global()` 且已无活跃并发扫描读者。
                unsafe { neovm_valloc::AuxiliaryHeap::global().dealloc(nn) };
            }
        }
    }
}

impl Drop for LispValueVec {
    #[inline]
    fn drop(&mut self) {
        if self.cap != Self::MAPPED_CAP_SENTINEL && self.cap > 0 {
            if let Some(nn) = std::ptr::NonNull::new(self.ptr.cast::<u8>()) {
                // SAFETY: `Owned` 且 `cap > 0` 的底层缓冲全部由 `AuxiliaryHeap::global()` 分配。
                unsafe { neovm_valloc::AuxiliaryHeap::global().dealloc(nn) };
            }
        }
    }
}

impl std::fmt::Debug for LispValueVec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_value_slice().fmt(f)
    }
}

impl LispValueVec {
    /// 编译期固定的元素指针字段字节偏移。
    pub const PTR_OFFSET: usize = std::mem::offset_of!(Self, ptr);
    /// 编译期固定的长度字段字节偏移。
    pub const LEN_OFFSET: usize = std::mem::offset_of!(Self, len);
    /// 编译期固定的容量/状态字段字节偏移。
    pub const CAP_OFFSET: usize = std::mem::offset_of!(Self, cap);
    /// `cap` 字段取此哨兵值表示 pdump 只读映射切片（合法堆容量上限 <= isize::MAX / 8，永不冲突）。
    pub const MAPPED_CAP_SENTINEL: usize = usize::MAX;

    /// 从 `neovm-valloc` 域 2 (`AuxiliaryHeap`) 分配可容纳至少 `min_cap` 个槽位的数组，
    /// 返回 `(ptr, actual_slot_cap)`。
    #[inline]
    fn alloc_aux_slots(min_cap: usize) -> (*mut AtomicTaggedValue, usize) {
        if min_cap == 0 {
            return (std::ptr::NonNull::<AtomicTaggedValue>::dangling().as_ptr(), 0);
        }
        let elem_size = std::mem::size_of::<AtomicTaggedValue>();
        let elem_align = std::mem::align_of::<AtomicTaggedValue>();
        let bytes = min_cap
            .checked_mul(elem_size)
            .expect("LispValueVec byte capacity overflow");
        let (ptr, usable_bytes) = neovm_valloc::AuxiliaryHeap::global()
            .alloc_usable(bytes, elem_align)
            .unwrap_or_else(|_| {
                std::alloc::handle_alloc_error(
                    std::alloc::Layout::from_size_align(bytes, elem_align)
                        .expect("LispValueVec layout"),
                )
            });
        let cap = usable_bytes / elem_size;
        debug_assert!(cap >= min_cap && cap != Self::MAPPED_CAP_SENTINEL);
        (ptr.as_ptr().cast::<AtomicTaggedValue>(), cap)
    }

    pub fn owned(items: Vec<TaggedValue>) -> Self {
        let len = items.len();
        if len == 0 {
            return Self {
                ptr: std::ptr::NonNull::<AtomicTaggedValue>::dangling().as_ptr(),
                len: 0,
                cap: 0,
                _not_send_sync: std::marker::PhantomData,
            };
        }
        let (ptr, cap) = Self::alloc_aux_slots(len);
        // SAFETY: `AtomicTaggedValue` 与 `TaggedValue` 布局完全透明且无 drop glue。
        unsafe {
            std::ptr::copy_nonoverlapping(
                items.as_ptr().cast::<AtomicTaggedValue>(),
                ptr,
                len,
            );
        }
        Self {
            ptr,
            len,
            cap,
            _not_send_sync: std::marker::PhantomData,
        }
    }

    /// 构造指向 pdump 映射镜像的只读向量槽视图。
    ///
    /// # Safety
    /// 调用方须保证 `ptr..ptr+len` 在本对象存活（或升级为 Owned）期间持续有效且只读，
    /// 且具备合法的共享 `AtomicTaggedValue` 读取 provenance。
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) unsafe fn mapped(ptr: *const AtomicTaggedValue, len: usize) -> Self {
        let raw_ptr = if len == 0 && ptr.is_null() {
            std::ptr::NonNull::<AtomicTaggedValue>::dangling().as_ptr()
        } else {
            ptr.cast_mut()
        };
        Self {
            ptr: raw_ptr,
            len,
            cap: Self::MAPPED_CAP_SENTINEL,
            _not_send_sync: std::marker::PhantomData,
        }
    }

    /// 从 pdump 镜像字节指针构造 Mapped 向量槽存储。
    ///
    /// # Safety
    /// `ptr` 必须按 `AtomicTaggedValue` 对齐且指向 `len` 个已初始化词，生命周期覆盖本对象。
    #[doc(hidden)]
    pub unsafe fn mapped_from_pdump_bytes(ptr: *const u8, len: usize) -> Self {
        if len > 0 {
            assert!(
                !ptr.is_null(),
                "pdump mapped slot pointer must be non-null for non-empty span"
            );
            assert_eq!(
                ptr.align_offset(std::mem::align_of::<AtomicTaggedValue>()),
                0,
                "pdump mapped slot pointer must be aligned to AtomicTaggedValue"
            );
        }
        // SAFETY: 同调用方契约。
        unsafe { Self::mapped(ptr.cast::<AtomicTaggedValue>(), len) }
    }

    /// 返回编译期固定的 `(ptr_offset, len_offset)`（已由 `#[repr(C)]` 彻底锁死，零运行时探测）。
    #[inline(always)]
    #[doc(hidden)]
    pub const fn jit_slice_offsets() -> Option<(usize, usize)> {
        Some((Self::PTR_OFFSET, Self::LEN_OFFSET))
    }

    /// 返回编译期固定的 Mapped 判别位置 `(cap_offset, MAPPED_CAP_SENTINEL)`（零运行时探测）。
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    #[inline(always)]
    #[doc(hidden)]
    pub const fn jit_owned_probe() -> Option<(usize, usize)> {
        Some((Self::CAP_OFFSET, Self::MAPPED_CAP_SENTINEL))
    }

    /// 将当前槽借用为原子只读视图 [`LispValueSlice`]。
    #[inline(always)]
    pub(crate) fn as_value_slice(&self) -> &LispValueSlice {
        if self.len == 0 {
            LispValueSlice::empty()
        } else {
            // SAFETY: Owned 与 Mapped 在 `len > 0` 时均保证 `ptr..ptr+len` 为合法 `AtomicTaggedValue` 区间。
            unsafe { LispValueSlice::from_raw_atomic_parts(self.ptr.cast_const(), self.len) }
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[TaggedValue] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `AtomicTaggedValue` 对 `TaggedValue` 透明布局；本只读视图仅由 mutator 线程使用。
            unsafe { std::slice::from_raw_parts(self.ptr.cast::<TaggedValue>().cast_const(), self.len) }
        }
    }

    /// 确保当前存储为 Owned（若是 Mapped 则拷贝升级为独立堆缓冲）。
    #[inline]
    fn promote_to_owned(&mut self) {
        if self.cap == Self::MAPPED_CAP_SENTINEL {
            let owned = Self::owned(self.as_value_slice().to_vec());
            // 原对象为 Mapped，直接覆盖字段无需释放旧 ptr
            let owned = std::mem::ManuallyDrop::new(owned);
            self.ptr = owned.ptr;
            self.len = owned.len;
            self.cap = owned.cap;
        }
    }

    #[inline(always)]
    pub(super) fn as_owned_mut_slice(&mut self) -> &mut [TaggedValue] {
        debug_assert!(self.is_owned());
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: 调用方已保证独占 Owned 缓冲，无并发标记快照引用。
            unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<TaggedValue>(), self.len) }
        }
    }

    #[inline]
    pub(super) fn push_owned(&mut self, value: TaggedValue) {
        debug_assert!(self.is_owned());
        if self.len < self.cap {
            // 快路径：容量充足直接原位写入，无需重组 Vec
            unsafe {
                self.ptr.add(self.len).write(AtomicTaggedValue::new(value));
            }
            self.len += 1;
            return;
        }
        // 慢路径：向 `AuxiliaryHeap` 申请 2 倍容量新槽位，拷贝旧元素并归还旧缓冲。
        let old_ptr = self.ptr;
        let old_len = self.len;
        let old_cap = self.cap;
        let new_min_cap = old_cap.saturating_mul(2).max(4);
        let (new_ptr, new_cap) = Self::alloc_aux_slots(new_min_cap);
        unsafe {
            if old_len > 0 {
                std::ptr::copy_nonoverlapping(old_ptr, new_ptr, old_len);
            }
            new_ptr.add(old_len).write(AtomicTaggedValue::new(value));
        }
        self.ptr = new_ptr;
        self.len = old_len + 1;
        self.cap = new_cap;
        if old_cap > 0 {
            if let Some(nn) = std::ptr::NonNull::new(old_ptr.cast::<u8>()) {
                unsafe { neovm_valloc::AuxiliaryHeap::global().dealloc(nn) };
            }
        }
    }

    #[inline(always)]
    pub(super) fn clear_owned(&mut self) {
        debug_assert!(self.is_owned());
        self.len = 0;
    }

    #[inline(always)]
    pub(super) fn truncate_owned(&mut self, len: usize) {
        debug_assert!(self.is_owned());
        if len < self.len {
            self.len = len;
        }
    }

    /// 独占原位批量可变视图（若当前为 Mapped 则先升级为 Owned）。
    #[inline]
    pub fn ensure_owned(&mut self) -> OwnedValueVec<'_> {
        self.promote_to_owned();
        OwnedValueVec::new(self)
    }

    /// 用新的 Owned 堆缓冲整体替换当前底层。
    #[inline]
    pub fn replace_owned(&mut self, items: Vec<TaggedValue>) {
        *self = Self::owned(items);
    }

    #[inline(always)]
    pub(crate) fn owned_capacity(&self) -> usize {
        if self.cap == Self::MAPPED_CAP_SENTINEL {
            0
        } else {
            self.cap
        }
    }

    /// 并发 GC 安全的原子读取第 `i` 个元素。
    #[inline]
    pub fn load_atomic(&self, i: usize) -> Option<TaggedValue> {
        if i >= self.len {
            return None;
        }
        // SAFETY: `i < self.len`，Owned/Mapped 均指向有效 `AtomicTaggedValue`。
        Some(unsafe { &*self.ptr.add(i) }.load_atomic())
    }

    /// 通过 `AtomicTaggedValue` 原位 Release 发布写槽（Mapped 时先克隆升级为 Owned）。
    #[inline]
    pub fn store_atomic(&mut self, i: usize, value: TaggedValue) -> bool {
        if i >= self.len {
            return false;
        }
        self.promote_to_owned();
        // SAFETY: 已确认为 Owned 且 `i < self.len`。
        unsafe { &*self.ptr.add(i) }.store_atomic(value);
        true
    }

    /// 按原子加载遍历全部槽位。
    #[inline]
    pub(crate) fn iter_atomic(&self) -> impl Iterator<Item = TaggedValue> + '_ {
        self.as_value_slice().iter()
    }

    /// 捕获并发向量扫描快照条目（Owned 与 Mapped 共用固定 `(ptr, len)` 偏移）。
    #[inline]
    pub(crate) fn scan_entry(&self) -> VectorScanEntry {
        if self.is_owned() {
            VectorScanEntry::Owned {
                base: self.ptr.cast_const(),
                len: self.len,
            }
        } else {
            VectorScanEntry::Mapped {
                base: self.ptr.cast::<TaggedValue>().cast_const(),
                len: self.len,
            }
        }
    }

    /// 是否为堆拥有的 Owned 存储（非 pdump Mapped）。
    #[inline]
    #[doc(hidden)]
    pub fn is_owned(&self) -> bool {
        self.cap != Self::MAPPED_CAP_SENTINEL
    }

    /// 并发向量扫描写时复制：克隆当前 Owned 底层并返回原始 `RetiredValueVecBacking` 交由 GC 延迟回收。
    #[inline]
    pub(crate) fn clone_owned_backing(&mut self) -> Option<RetiredValueVecBacking> {
        if !self.is_owned() {
            return None;
        }
        let cloned = Self::owned(self.as_value_slice().to_vec());
        let old = std::mem::replace(self, cloned);
        let old = std::mem::ManuallyDrop::new(old);
        // SAFETY: `old` 确认为 Owned，所有权完整移交给返回的 `RetiredValueVecBacking`。
        Some(RetiredValueVecBacking {
            ptr: old.ptr,
            len: old.len,
            cap: old.cap,
        })
    }
}

/// A captured backing retains the provenance of either actual mutable cells
/// or immutable mapped words. No plain owner read view can create an owned span.
#[derive(Debug)]
pub(crate) enum VectorScanEntry {
    Owned {
        base: *const AtomicTaggedValue,
        len: usize,
    },
    Mapped {
        base: *const TaggedValue,
        len: usize,
    },
}

impl VectorScanEntry {
    pub(crate) fn is_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }

    /// Read a captured span without rereading owner metadata.
    ///
    /// # Safety
    /// The initialized span captured at the stopped handshake is retained until
    /// marker join. Owned slots are atomically published; mapped slots are immutable.
    #[inline]
    pub(crate) unsafe fn scan_values(&self, mut visit: impl FnMut(TaggedValue)) {
        match *self {
            Self::Owned { base, len } => {
                for index in 0..len {
                    // SAFETY: the retained span addresses actual cell storage.
                    visit(unsafe { &*base.add(index) }.load_atomic());
                }
            }
            Self::Mapped { base, len } => {
                for index in 0..len {
                    // SAFETY: the retained mapped span is immutable.
                    visit(unsafe { *base.add(index) });
                }
            }
        }
    }
}

/// Start-of-cycle snapshot of every OWNED/Mapped vector backing for the Stage 2 Tier
/// B CONCURRENT VECTOR SCAN. Captured on the heap thread inside
/// `launch_concurrent_mark` (vectors are heap-side, unlike the Context-side obarray):
/// each entry holds a backing's base ptr + len + kind. The GC thread walks each
/// entry's `[0, len)` ONCE per cycle via atomic loads, feeding heap-object children
/// into the gray worklist (conses) / deferred list (non-cons) exactly like the
/// gray-drain cons branch. Mirrors [`ObarrayScanSnapshot`].
///
/// Pointer validity for the whole cycle: a `Mapped` entry addresses the immutable
/// pdump image; an `Owned` entry addresses a `Vec` buffer that the mutator's
/// clone-on-write hook (`with_vector_data_mut`) retires — keeping the original
/// pointer's buffer alive + immutable — on the owner's first bulk mutation this cycle,
/// before any realloc/replace. Vectors allocated mid-cycle are absent (allocate-black).
pub(crate) struct VectorScanSnapshot {
    entries: Vec<VectorScanEntry>,
    heap_identity: usize,
    _exclusive_reader: std::marker::PhantomData<std::cell::Cell<()>>,
}

// SAFETY: construction requires admission to the heap-identified serialized
// writer protocol. Owned backings retire before replacement, and explicit
// finish or heap abandonment retains every backing through the marker's last
// read. The one owning marker reads slots with Acquire; it never mutates them.
unsafe impl Send for VectorScanSnapshot {}
static_assertions::assert_impl_all!(VectorScanSnapshot: Send, std::fmt::Debug);
static_assertions::assert_not_impl_any!(VectorScanSnapshot: Sync);
static_assertions::assert_not_impl_any!(VectorScanEntry: Send, Sync);

impl std::fmt::Debug for VectorScanSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorScanSnapshot")
            .field("heap_identity", &self.heap_identity)
            .field("entries", &self.entries.len())
            .finish()
    }
}

impl VectorScanSnapshot {
    /// Build an empty snapshot; entries are pushed during the world-stopped capture.
    #[inline]
    pub(crate) fn with_capacity(
        cap: usize,
        world: &crate::tagged::gc::scan_contract::SingleMutatorWorld<'_>,
    ) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            heap_identity: world.heap_identity(),
            _exclusive_reader: std::marker::PhantomData,
        }
    }

    pub(crate) fn heap_identity(&self) -> usize {
        self.heap_identity
    }

    /// Append a captured backing after admitting its raw provenance.
    ///
    /// # Safety
    /// The entry belongs to this snapshot's admitted heap. Its initialized
    /// backing remains immutable or atomically published and retained until
    /// the marker's last read, through retirement or owner abandonment.
    /// A temporary or foreign heap backing does not satisfy this contract.
    #[inline]
    pub(crate) unsafe fn push(&mut self, entry: VectorScanEntry) {
        self.entries.push(entry);
    }

    /// Number of captured vector backings (diagnostic).
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Scan every snapshotted vector backing ONCE, on the GC thread, reading each
    /// slot via an atomic load and invoking `push` for each heap-object child. The
    /// caller routes each pushed child to the gray worklist (conses) or the deferred
    /// list (non-cons), exactly like the gray-drain cons branch. Owned cells use
    /// Acquire loads; immutable mapped words use plain loads.
    ///
    /// # Safety
    /// Must run on the cycle's sole marker (collector thread or synchronous
    /// requester fallback) for a snapshot captured at the world-stopped start
    /// handshake of the CURRENTLY-RUNNING concurrent mark; each entry's `base`/`len`
    /// must still address a live, immutable backing (guaranteed: Mapped = immutable
    /// dump; Owned = retired-before-replace by `with_vector_data_mut`).
    pub(crate) unsafe fn scan(&self, push: impl FnMut(TaggedValue)) {
        // SAFETY: the caller supplies this cycle's retained-backing contract.
        unsafe { self.scan_children::<false>(push) };
    }

    /// Same immutable-backing contract as `scan`; major scans also report
    /// symbol ids whose liveness is tracked outside the heap header.
    ///
    /// # Safety
    /// The start snapshot and its retired backings remain live until join.
    pub(crate) unsafe fn scan_for_major(&self, push: impl FnMut(TaggedValue)) {
        // SAFETY: the caller supplies the same retained-backing contract.
        unsafe { self.scan_children::<true>(push) };
    }

    /// # Safety
    /// The admitted cycle retains each backing and its initialized slots until
    /// this reader finishes; publication follows the atomic slot protocol.
    unsafe fn scan_children<const MAJOR: bool>(&self, mut push: impl FnMut(TaggedValue)) {
        for entry in &self.entries {
            // SAFETY: the caller retains this cycle's typed backing spans.
            unsafe {
                entry.scan_values(|child| {
                    if child.is_heap_object()
                        || (MAJOR
                            && matches!(child.kind(), crate::tagged::value::ValueKind::Symbol(_)))
                    {
                        push(child);
                    }
                })
            };
        }
    }
}

impl From<Vec<TaggedValue>> for LispValueVec {
    fn from(value: Vec<TaggedValue>) -> Self {
        Self::owned(value)
    }
}

impl Clone for LispValueVec {
    fn clone(&self) -> Self {
        Self::owned(self.as_value_slice().to_vec())
    }
}

impl std::ops::Deref for LispValueVec {
    type Target = [TaggedValue];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl std::ops::DerefMut for LispValueVec {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.promote_to_owned();
        self.as_owned_mut_slice()
    }
}

impl<'a> IntoIterator for &'a LispValueVec {
    type Item = &'a TaggedValue;
    type IntoIter = std::slice::Iter<'a, TaggedValue>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// 通用 VecLike 8 字节对象头（用于 9 类页式 ObjectArena 对象，不含侵入式链表指针）。
///
/// 布局：`4B GcHeader + 1B VecLikeType + 3B class_flags = 8B, align(8)`。
/// 残余 Box 对象使用扩展头 [`BoxedVecLikeHeader`]（前缀完全同构于本结构）。
#[repr(C, align(8))]
pub struct VecLikeHeader {
    pub gc: GcHeader,
    pub type_tag: VecLikeType,
    pub class_flags: [u8; 3],
}

impl VecLikeHeader {
    #[inline]
    pub const fn new(type_tag: VecLikeType) -> Self {
        Self {
            gc: GcHeader::new(HeapObjectKind::VecLike),
            type_tag,
            class_flags: [0; 3],
        }
    }

    #[inline]
    pub(crate) const fn new_marked(type_tag: VecLikeType, parity: MarkParity) -> Self {
        Self {
            gc: GcHeader::new_marked(HeapObjectKind::VecLike, parity),
            type_tag,
            class_flags: [0; 3],
        }
    }
}

/// 残余 `Box` 分配 VecLike 对象的 16 字节对象头（8B `VecLikeHeader` + 8B 侵入式 `next` 链表指针）。
///
/// 仅挂入 `all_objects`/`tenured_objects`/`old_objects` 的堆对象携带 `next` 字段，
/// 使页式对象无链表指针成为 Rust 编译期静态保证。通过 `Deref<Target = VecLikeHeader>`
/// 保持 `.gc` 与 `.type_tag` 统一访问语义。
#[repr(C, align(8))]
pub struct BoxedVecLikeHeader {
    pub veclike: VecLikeHeader,
    pub next: *mut BoxedVecLikeHeader,
}

impl BoxedVecLikeHeader {
    #[inline]
    pub const fn new(type_tag: VecLikeType) -> Self {
        Self {
            veclike: VecLikeHeader::new(type_tag),
            next: std::ptr::null_mut(),
        }
    }

    /// 读取收集器侵入式链表下一节点指针（仅在收集器独占时调用）。
    #[inline(always)]
    pub(crate) fn gc_link(&self) -> *mut BoxedVecLikeHeader {
        self.next
    }

    /// 在世界停顿且收集器汇合后更新侵入式链表指针。
    #[inline(always)]
    pub(crate) fn set_gc_link_world_stopped(&mut self, next: *mut BoxedVecLikeHeader) {
        self.next = next;
    }
}

impl std::ops::Deref for BoxedVecLikeHeader {
    type Target = VecLikeHeader;

    #[inline(always)]
    fn deref(&self) -> &VecLikeHeader {
        &self.veclike
    }
}

impl std::ops::DerefMut for BoxedVecLikeHeader {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut VecLikeHeader {
        &mut self.veclike
    }
}

const _: () = {
    assert!(std::mem::size_of::<VecLikeHeader>() == 8);
    assert!(std::mem::align_of::<VecLikeHeader>() == 8);
    assert!(std::mem::offset_of!(VecLikeHeader, gc) == 0);
    assert!(std::mem::offset_of!(VecLikeHeader, type_tag) == 4);
    assert!(std::mem::size_of::<BoxedVecLikeHeader>() == 16);
    assert!(std::mem::align_of::<BoxedVecLikeHeader>() == 8);
    assert!(std::mem::offset_of!(BoxedVecLikeHeader, veclike) == 0);
    assert!(std::mem::offset_of!(BoxedVecLikeHeader, next) == 8);
};

// -- Concrete vectorlike types --

/// Heap-allocated vector (dynamic array of Values).
#[repr(C)]
pub struct VectorObj {
    pub header: VecLikeHeader,
    pub data: LispValueVec,
}

/// Number of slots in GNU's top-level char-table contents vector.
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) const CHAR_TABLE_TOP_SLOTS: usize = 64;

/// Heap-allocated character table.
///
/// Mirrors GNU Emacs's `struct Lisp_Char_Table`: default, parent, purpose,
/// ASCII cache, 64 top-level contents slots, then extra slots.
///
/// All five `AtomicTaggedValue` fields stay unconditionally `pub(crate)` so
/// out-of-crate code cannot call `AtomicTaggedValue::store_atomic` directly
/// and bypass `with_char_table_mut`'s SATB pre-barrier during concurrent
/// marking; external readers use the by-value getters below, and pdump
/// serialization uses the `CHAR_TABLE_*_OFFSET` byte-offset constants.
#[repr(C)]
pub struct CharTableObj {
    pub header: BoxedVecLikeHeader,
    pub(crate) defalt: AtomicTaggedValue,
    pub(crate) parent: AtomicTaggedValue,
    pub(crate) purpose: AtomicTaggedValue,
    pub(crate) ascii: AtomicTaggedValue,
    pub(crate) contents: [AtomicTaggedValue; CHAR_TABLE_TOP_SLOTS],
    pub extras: LispValueVec,
}

#[doc(hidden)]
pub const CHAR_TABLE_DEFALT_OFFSET: usize = std::mem::offset_of!(CharTableObj, defalt);
#[doc(hidden)]
pub const CHAR_TABLE_PARENT_OFFSET: usize = std::mem::offset_of!(CharTableObj, parent);
#[doc(hidden)]
pub const CHAR_TABLE_PURPOSE_OFFSET: usize = std::mem::offset_of!(CharTableObj, purpose);
#[doc(hidden)]
pub const CHAR_TABLE_ASCII_OFFSET: usize = std::mem::offset_of!(CharTableObj, ascii);
#[doc(hidden)]
pub const CHAR_TABLE_CONTENTS_OFFSET: usize = std::mem::offset_of!(CharTableObj, contents);

impl CharTableObj {
    /// Read the char-table's default value (plain owner read).
    #[inline]
    pub fn defalt(&self) -> TaggedValue {
        self.defalt.get()
    }

    /// Read the char-table's parent table (plain owner read).
    #[inline]
    pub fn parent(&self) -> TaggedValue {
        self.parent.get()
    }

    /// Read the char-table's purpose symbol (plain owner read).
    #[inline]
    pub fn purpose(&self) -> TaggedValue {
        self.purpose.get()
    }

    /// Read the char-table's ASCII cache slot (plain owner read).
    #[inline]
    pub fn ascii(&self) -> TaggedValue {
        self.ascii.get()
    }

    /// Read one top-level contents slot by index (`0..CHAR_TABLE_TOP_SLOTS`).
    #[inline]
    pub fn content(&self, index: usize) -> Option<TaggedValue> {
        self.contents.get(index).map(AtomicTaggedValue::get)
    }

    /// Number of fixed inline top-level contents slots (`CHAR_TABLE_TOP_SLOTS`).
    #[inline]
    pub const fn contents_len(&self) -> usize {
        CHAR_TABLE_TOP_SLOTS
    }

    /// Copy all `CHAR_TABLE_TOP_SLOTS` top-level contents slots by value.
    #[inline]
    pub fn contents_values(&self) -> [TaggedValue; CHAR_TABLE_TOP_SLOTS] {
        self.contents.each_ref().map(AtomicTaggedValue::get)
    }

    /// Test-only constructor for synthetic mapped-image fixtures (`chartable_contract_test`).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn new_for_test(
        defalt: TaggedValue,
        parent: TaggedValue,
        purpose: TaggedValue,
        ascii: TaggedValue,
        contents: [TaggedValue; CHAR_TABLE_TOP_SLOTS],
        extras: LispValueVec,
    ) -> Self {
        Self {
            header: BoxedVecLikeHeader::new(VecLikeType::CharTable),
            defalt: AtomicTaggedValue::new(defalt),
            parent: AtomicTaggedValue::new(parent),
            purpose: AtomicTaggedValue::new(purpose),
            ascii: AtomicTaggedValue::new(ascii),
            contents: contents.map(AtomicTaggedValue::new),
            extras,
        }
    }

    /// Test-only exclusive pre-registration ASCII slot initializer (`chartable_contract_test`).
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn set_ascii_for_test(&mut self, value: TaggedValue) {
        self.ascii.store_atomic(value);
    }
}

/// Compile-time visibility contracts for `AtomicTaggedValue`, `LispValueVec::mapped`,
/// `LispBufferLocalValue::where_buf`, and all five `CharTableObj` inline slot fields
/// (compiled without `test-support`, so production privacy is verified directly).
///
/// 1. `AtomicTaggedValue` is crate-private (`E0603`):
/// ```compile_fail,E0603
/// let _ = std::mem::size_of::<neovm_value::tagged::header::AtomicTaggedValue>();
/// ```
///
/// 2. `LispValueVec::mapped` is crate-private (`E0624`):
/// ```compile_fail,E0624
/// use neovm_value::tagged::header::LispValueVec;
/// let p: *const u8 = std::ptr::NonNull::dangling().as_ptr();
/// let _ = unsafe { LispValueVec::mapped(p.cast(), 0) };
/// ```
///
/// 3. `LispBufferLocalValue::where_buf` is crate-private (`E0616`):
/// ```compile_fail,E0616
/// use neovm_value::symbol::LispBufferLocalValue;
/// use neovm_value::value::Value;
/// fn bypass(blv: &LispBufferLocalValue) {
///     blv.where_buf.store_atomic(Value::NIL);
/// }
/// ```
///
/// 4. `CharTableObj::defalt` is crate-private (`E0616`):
/// ```compile_fail,E0616
/// use neovm_value::value::Value;
/// fn bypass(table: Value) {
///     table.as_char_table_obj().unwrap().defalt.store_atomic(Value::T);
/// }
/// ```
///
/// 5. `CharTableObj::parent` is crate-private (`E0616`):
/// ```compile_fail,E0616
/// use neovm_value::value::Value;
/// fn bypass(table: Value) {
///     table.as_char_table_obj().unwrap().parent.store_atomic(Value::T);
/// }
/// ```
///
/// 6. `CharTableObj::purpose` is crate-private (`E0616`):
/// ```compile_fail,E0616
/// use neovm_value::value::Value;
/// fn bypass(table: Value) {
///     table.as_char_table_obj().unwrap().purpose.store_atomic(Value::T);
/// }
/// ```
///
/// 7. `CharTableObj::ascii` is crate-private (`E0616`):
/// ```compile_fail,E0616
/// use neovm_value::value::Value;
/// fn bypass(table: Value) {
///     table.as_char_table_obj().unwrap().ascii.store_atomic(Value::T);
/// }
/// ```
///
/// 8. `CharTableObj::contents` is crate-private (`E0616`):
/// ```compile_fail,E0616
/// use neovm_value::value::Value;
/// fn bypass(table: Value) {
///     table.as_char_table_obj().unwrap().contents[0].store_atomic(Value::T);
/// }
/// ```
#[cfg(doctest)]
pub(crate) struct AtomicTaggedValueVisibilityCompileContract;

/// Heap-allocated sub character table.
///
/// Mirrors GNU Emacs's `struct Lisp_Sub_Char_Table`: depth, minimum
/// character, and a depth-dependent contents vector.
#[repr(C)]
pub struct SubCharTableObj {
    pub header: BoxedVecLikeHeader,
    pub depth: i32,
    pub min_char: i32,
    pub contents: LispValueVec,
}

/// Heap-allocated display terminal object.
///
/// GNU exposes terminals as `PVEC_TERMINAL` pseudovectors. Neomacs stores the
/// mutable terminal state in `TerminalManager`; the Lisp object carries only the
/// stable terminal id and the GNU-compatible vec-like tag.
#[repr(C)]
pub(crate) struct TerminalObj {
    pub header: BoxedVecLikeHeader,
    pub id: u64,
}

/// Heap-allocated hash table.
///
/// `authority` and `test_depth` are table-level metadata, not payload.
/// An edit that replaces `table` must leave both of them in place: the
/// writer bit and the user-test nesting count belong to this object.
#[repr(C)]
pub struct HashTableObj {
    pub header: BoxedVecLikeHeader,
    pub table: crate::value::LispHashTable,
    /// Proof 2 sealed authority. Bit 63 is the WRITER hold; the low 47 bits
    /// count sealed readers. Zero on every fresh object. Only the sealed
    /// lease types change it.
    pub(crate) authority: AtomicU64,
    /// User-test nesting count. Zero means no owner is inside a user test
    /// or hash function on this table. Every in-flight activation counts.
    pub test_depth: AtomicU8,
}

impl HashTableObj {
    /// A new object. The payload may be a clone; the word and the depth
    /// always start at zero, so a copy never inherits another object's
    /// in-flight writer, readers, or user-test count.
    pub fn new(table: crate::value::LispHashTable) -> Self {
        Self {
            header: BoxedVecLikeHeader::new(VecLikeType::HashTable),
            table,
            authority: AtomicU64::new(0),
            test_depth: AtomicU8::new(0),
        }
    }

    /// Relaxed load of the sealed authority word.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn authority_word(&self) -> u64 {
        self.authority.load(Ordering::Relaxed)
    }
}

/// Heap-allocated obarray.
///
/// Mirrors GNU Emacs's `struct Lisp_Obarray`: a vectorlike object with
/// bucket storage and a symbol count.  Legacy vector obarrays are still
/// accepted by `check_obarray` compatibility code.
#[repr(C)]
pub struct ObarrayObj {
    pub header: BoxedVecLikeHeader,
    pub buckets: LispValueVec,
    pub count: u32,
}

/// Heap-allocated lambda (interpreted closure).
///
/// Matches GNU Emacs's PVEC_CLOSURE: a plain vector of Lisp_Object slots.
/// The GC traces ALL slots uniformly — no type-specific tracing needed.
///
/// Slot layout (GNU Emacs compatible):
///   [0] CLOSURE_ARGLIST    — parameter list (e.g., (x y &optional z))
///   [1] CLOSURE_CODE       — body forms as Lisp list (interpreted) or bytecode
///   [2] CLOSURE_CONSTANTS  — lexical environment (interpreted) or constants vector
///   [3] CLOSURE_STACK_DEPTH — nil for interpreted, fixnum for bytecode
///   [4] CLOSURE_DOC_STRING — docstring or doc-form
///   [5] CLOSURE_INTERACTIVE — interactive spec
///   [6..] extra slots for oclosures
#[repr(C)]
pub struct LambdaObj {
    pub header: VecLikeHeader,
    /// All closure data as GC-managed Value slots.
    pub data: LispValueVec,
    /// Parsed lambda params cached from slot 0 for fast calls/arity checks.
    pub parsed_params: OnceLock<crate::value::LambdaParams>,
}

/// Closure slot indices matching GNU Emacs (lisp.h).
pub const CLOSURE_ARGLIST: usize = 0;
pub const CLOSURE_CODE: usize = 1;
pub const CLOSURE_CONSTANTS: usize = 2;
pub const CLOSURE_STACK_DEPTH: usize = 3;
pub const CLOSURE_DOC_STRING: usize = 4;
pub const CLOSURE_INTERACTIVE: usize = 5;
/// Minimum number of slots in a closure vector.
pub const CLOSURE_MIN_SLOTS: usize = 6;

/// Heap-allocated macro — same layout as Lambda but with VecLikeType::Macro.
#[repr(C)]
pub struct MacroObj {
    pub header: VecLikeHeader,
    pub data: LispValueVec,
    /// Parsed lambda params cached from slot 0 for fast calls/arity checks.
    pub parsed_params: OnceLock<crate::value::LambdaParams>,
}

/// Heap-allocated bytecode function.
#[repr(C)]
pub struct ByteCodeObj {
    pub header: VecLikeHeader,
    pub data: crate::tagged::bytecode::chunk::ByteCodeFunction,
    /// The Lisp objects GNU keeps in closure slots 1 and 2, handed out by
    /// `aref` (see [`ByteCodeSlotObjects`]). Outside `data` on purpose: a
    /// lazy pdump stub is materialized by overwriting `data`, and these
    /// words belong to the object's identity, not to its function.
    pub slot_objects: ByteCodeSlotObjects,
}

/// A GNU closure slot that Neomacs does not execute from, but whose Lisp
/// object `aref` must return with GNU's identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ByteCodeSlotObject {
    /// `CLOSURE_CODE` (slot 1): the unibyte byte-code string. GNU's
    /// `make-closure` copies it into every instance, so an instance and its
    /// prototype share one string.
    Code,
    /// `CLOSURE_CONSTANTS` (slot 2) of a GNU-compiled function: the constants
    /// vector. Each `make-closure` instance has its own.
    Constants,
}

/// Where a byte-code function's observable closure slots come from.
///
/// `Native` derives every slot from the immutable `ByteCodeFunction` fields.
/// `Materialized` is the GNU slot vector the reader's substitution walk
/// installed once it had to store a slot back; every Lisp-visible reader
/// (`aref`, documentation, interactive-form, the printer) must use it, or
/// `aref` and those readers would disagree about the same slot.
///
/// Keeping the choice typed lets a later execution-pool unification
/// (N-822-EXEC-POOL, the deferred P3.2 L4b) collapse both sources into one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClosureSlotSource {
    Native,
    Materialized(TaggedValue),
}

/// The objects `aref` returns for a byte-code closure's code string and
/// constants vector (GNU `(eq (aref f 2) (aref f 2))` is t).
///
/// Neomacs executes from `ByteCodeFunction::constants` and its decoded
/// instructions, and the JIT bakes constants into compiled code, so these
/// objects are never read by code: they exist only so that Lisp sees one
/// object per slot. Consequently a Lisp `aset` into the constants vector is
/// NOT seen by the function (GNU sees it; P3.2 L4b, deferred).
///
/// Each word starts as `nil` (all zero bits, so a zero-filled pdump span and
/// a fresh arena slot both read as empty) and is written at most once, by
/// the mutator, through `mutate::install_bytecode_slot_object` (which runs
/// the write barrier first) or by a constructor before the object is
/// published. The concurrent GC thread reads them with the atomic loads
/// below, so the words are atomics rather than plain values.
#[repr(C)]
pub struct ByteCodeSlotObjects {
    code: AtomicUsize,
    constants: AtomicUsize,
    /// A full GNU closure-slot vector, installed lazily by the reader's
    /// `lread--substitute-object-in-subtree` walk the first time it stores a
    /// slot back.  `nil` means "derive every slot from `data`".  Once
    /// installed it is the observable slot source for EVERY index, so the
    /// walk can write slots GNU stores with `ASET` without mutating the
    /// immutable execution data.  See `mutate::install_bytecode_slots_vector`.
    slots: AtomicUsize,
}

impl ByteCodeSlotObjects {
    /// Both slots empty (`nil`).
    pub const EMPTY: Self = Self {
        code: AtomicUsize::new(0),
        constants: AtomicUsize::new(0),
        slots: AtomicUsize::new(0),
    };

    /// A constructor's value: `code` already known (a `make-closure`
    /// instance takes its prototype's string), constants still empty.
    pub(crate) fn with_code(code: TaggedValue) -> Self {
        Self {
            code: AtomicUsize::new(code.0),
            constants: AtomicUsize::new(0),
            slots: AtomicUsize::new(0),
        }
    }

    #[inline(always)]
    fn word(&self, slot: ByteCodeSlotObject) -> &AtomicUsize {
        match slot {
            ByteCodeSlotObject::Code => &self.code,
            ByteCodeSlotObject::Constants => &self.constants,
        }
    }

    /// The object installed for `slot`, or `nil` if none is yet. Acquire,
    /// so a GC-thread reader observes the installed object's header (see
    /// [`load_value_atomic`]).
    #[inline(always)]
    pub fn get(&self, slot: ByteCodeSlotObject) -> TaggedValue {
        unsafe {
            /* SAFETY: value-internal construction from a real Value */
            TaggedValue::from_bits(self.word(slot).load(Ordering::Acquire))
        }
    }

    /// Byte offset of `slot`'s word in this struct (the pdump bakes a
    /// relocated value word there).
    pub const fn word_offset(slot: ByteCodeSlotObject) -> usize {
        match slot {
            ByteCodeSlotObject::Code => std::mem::offset_of!(Self, code),
            ByteCodeSlotObject::Constants => std::mem::offset_of!(Self, constants),
        }
    }

    /// The installed GNU closure-slot vector, or `nil`.
    #[inline(always)]
    pub fn slots_vector(&self) -> TaggedValue {
        unsafe {
            /* SAFETY: value-internal construction from a real Value */
            TaggedValue::from_bits(self.slots.load(Ordering::Acquire))
        }
    }

    /// Which source Lisp-visible readers must use for this closure.
    #[inline(always)]
    pub fn slot_source(&self) -> ClosureSlotSource {
        let slots = self.slots_vector();
        if slots.is_nil() {
            ClosureSlotSource::Native
        } else {
            ClosureSlotSource::Materialized(slots)
        }
    }

    /// Install the GNU closure-slot vector (one-time, from `nil`).  Only
    /// `mutate::install_bytecode_slots_vector` (after the write barrier) and
    /// the pdump loader (before publication) call this.
    #[inline]
    #[doc(hidden)]
    pub fn set_slots_vector(&self, object: TaggedValue) {
        self.slots.store(object.0, Ordering::Release);
    }

    /// Every Lisp word this array owns, for the GC's child walks.
    #[inline]
    pub(crate) fn children(&self) -> [TaggedValue; 3] {
        [
            self.get(ByteCodeSlotObject::Code),
            self.get(ByteCodeSlotObject::Constants),
            self.slots_vector(),
        ]
    }

    /// Store `object` for `slot`. Only `mutate::install_bytecode_slot_object`
    /// (after the write barrier) and the pdump loader (before publication)
    /// call this.
    #[inline]
    #[doc(hidden)]
    pub fn set(&self, slot: ByteCodeSlotObject, object: TaggedValue) {
        self.word(slot).store(object.0, Ordering::Release);
    }
}

/// Heap-allocated record (like vector with a type tag in slot 0).
#[repr(C)]
pub struct RecordObj {
    pub header: VecLikeHeader,
    pub data: LispValueVec,
}

/// Native metrics stored by an opened `PVEC_FONT` object.
///
/// These are named fields rather than private Lisp-vector positions because
/// GNU's `struct font` owns them as native state and `query-font` reads that
/// state directly.  Keeping the representation typed prevents unrelated Lisp
/// vector layout changes from corrupting font metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FontObjectMetrics {
    pub pixel_size: i64,
    pub height: i64,
    pub max_width: i64,
    pub ascent: i64,
    pub descent: i64,
    pub space_width: i64,
    pub average_width: i64,
}

/// Native payload of an opened font object.
#[derive(Clone, Debug)]
pub struct FontObjectData {
    /// Lisp-visible font properties (`:font-object`, keyword/value pairs).
    pub fields: LispValueVec,
    pub metrics: FontObjectMetrics,
    pub capability: TaggedValue,
    /// Exact backend identity retained from realization.  This is deliberately
    /// not reduced to file/index: native selectors and variation coordinates
    /// are required to reopen the same font instance.
    pub identity: neovm_display_identity::font::ResolvedFontIdentity,
}

/// Heap-allocated opened-font pseudovector (`PVEC_FONT`).
#[repr(C)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) struct FontObj {
    pub header: BoxedVecLikeHeader,
    pub data: FontObjectData,
}

/// Heap-allocated overlay.
#[repr(C)]
pub struct OverlayObj {
    pub header: BoxedVecLikeHeader,
    pub data: crate::heap_types::OverlayData,
}

/// Heap-allocated marker.
///
/// `data` 字段严格私有，防止任何业务路径绕过 `MarkerTable` 惰性偏移同步直接读取陈旧坐标：
/// - 读写位置坐标一律走 [`Self::data`] / [`Self::data_mut`]（自动按需同步）；
/// - 仅读/写不受惰性偏移影响的元数据或链表指针，走显式元数据方法（零同步开销）；
/// - 仅限 `MarkerTable` / `BufferText` 已持有权威同步权时调用 `raw_data_unsynced*`。
#[repr(C)]
pub struct MarkerObj {
    pub header: VecLikeHeader,
    data: crate::heap_types::LispMarker,
}

impl MarkerObj {
    #[inline]
    pub const fn new(header: VecLikeHeader, data: crate::heap_types::LispMarker) -> Self {
        Self { header, data }
    }

    /// 同步挂起的 `MarkerTable` 惰性偏移后返回只读 `LispMarker` 引用。
    #[inline]
    pub fn data(&self) -> &crate::heap_types::LispMarker {
        crate::value::sync_marker_if_lazy_pending(self);
        &self.data
    }

    /// 同步挂起的 `MarkerTable` 惰性偏移后返回可变 `LispMarker` 引用。
    #[inline]
    pub fn data_mut(&mut self) -> &mut crate::heap_types::LispMarker {
        crate::value::sync_marker_if_lazy_pending(self);
        &mut self.data
    }

    /// 零同步读取所属 buffer id（不受 `MarkerTable` 惰性位移影响）。
    #[inline]
    pub fn buffer_id(&self) -> Option<crate::value::buffer_vocab::BufferId> {
        self.data.buffer_id()
    }

    /// 零同步读取 `insertion_type`（不受 `MarkerTable` 惰性位移影响）。
    #[inline]
    pub fn insertion_type(&self) -> bool {
        self.data.insertion_type()
    }

    /// 零同步读取是否在 buffer 侵入式链上。
    #[inline]
    pub fn chained(&self) -> bool {
        self.data.chained()
    }

    /// 零同步读取侵入式链下一个 `MarkerObj` 指针。
    #[inline]
    pub fn next_marker_ptr(&self) -> *mut MarkerObj {
        self.data.next_marker_ptr()
    }

    #[inline]
    pub fn set_next_marker(&mut self, next: *mut MarkerObj) {
        self.data.set_next_marker(next);
    }

    #[inline]
    pub fn set_chained(&mut self, chained: bool) {
        self.data.set_chained(chained);
    }

    #[inline]
    pub fn set_insertion_type(&mut self, insertion_type: bool) {
        self.data.set_insertion_type(insertion_type);
    }

    #[inline]
    pub fn set_last_position_valid(&mut self, valid: bool) {
        self.data.set_last_position_valid(valid);
    }

    #[inline]
    pub fn attach_to(&mut self, buf_id: crate::value::buffer_vocab::BufferId) {
        self.data.attach_to(buf_id);
    }

    #[inline]
    pub fn detach(&mut self) {
        self.data.detach();
    }

    /// 绕过惰性同步直接读取底层 `LispMarker`。
    ///
    /// # Safety
    /// 调用方必须已确保所属 `BufferText` 的 `MarkerTable` 惰性偏移已针对本节点同步或全量冲刷，
    /// 或仅在未上链/刚初始化节点上调用。
    #[inline]
    pub unsafe fn raw_data_unsynced(&self) -> &crate::heap_types::LispMarker {
        &self.data
    }

    /// 绕过惰性同步直接可变借用底层 `LispMarker`（专供 `MarkerTable` 与 `BufferText` 回写权威坐标）。
    ///
    /// # Safety
    /// 调用方必须持有所属 `BufferText` 的 `MarkerTable` 同步所有权，并在修改坐标后保持表与节点一致。
    #[inline]
    pub unsafe fn raw_data_unsynced_mut(&mut self) -> &mut crate::heap_types::LispMarker {
        &mut self.data
    }
}

/// Heap-allocated buffer reference (wraps a BufferId).
#[repr(C)]
pub(crate) struct BufferObj {
    pub header: BoxedVecLikeHeader,
    pub id: crate::value::buffer_vocab::BufferId,
}

/// Heap-allocated window reference (wraps a u64 id).
#[repr(C)]
pub(crate) struct WindowObj {
    pub header: BoxedVecLikeHeader,
    pub id: u64,
}

/// Heap-allocated process reference (wraps a ProcessId).
///
/// Mirrors `WindowObj`/`FrameObj`/`TimerObj`: the heap object holds only a
/// numeric manager key, no Lisp Values, so GC tracing is a no-op.
#[repr(C)]
pub(crate) struct ProcessObj {
    pub header: BoxedVecLikeHeader,
    pub id: crate::heap_types::ProcessId,
}

/// Heap-allocated frame reference (wraps a u64 id).
#[repr(C)]
pub(crate) struct FrameObj {
    pub header: BoxedVecLikeHeader,
    pub id: u64,
}

/// Heap-allocated timer reference (wraps a u64 id).
#[repr(C)]
pub(crate) struct TimerObj {
    pub header: BoxedVecLikeHeader,
    pub id: u64,
}

/// Heap-allocated shader-surface handle (wraps a host surface id).
///
/// NeoMacs-only pseudovector returned by `neomacs-surface-create`. Unlike
/// xwidgets (kept alive by `internal_xwidget_list`), surface handles are NOT
/// registry-rooted: when Lisp drops the last reference, the GC sweep pushes
/// `surface_id` onto the heap's pending-destroy list, which the evaluator
/// drains after the collection completes by queuing
/// `DisplayHost::destroy_shader_surface` (best-effort). No Lisp children.
#[repr(C)]
pub(crate) struct SurfaceObj {
    pub header: BoxedVecLikeHeader,
    pub(crate) surface_id: u32,
}

/// Storage for [`BoolVectorObj`]'s packed bit words.
///
/// Bool-vectors of at most 128 bits (`<= 2` words — including every 128-bit
/// GNU category set) live inline inside the 64-byte arena slot with zero
/// secondary heap allocation. Larger bool-vectors spill their exact word slice
/// onto the Rust heap.
pub(crate) enum BoolVectorStorage {
    Inline([u64; BoolVectorObj::INLINE_WORDS]),
    Spill(Box<[u64]>),
}

/// Payload-only mutable view handed to [`crate::tagged::mutate::with_bool_vector_mut`].
///
/// Mirrors [`crate::tagged::mutate::with_marker_data_mut`]: exposes read-only
/// `nbits` and exclusive mutable access strictly to `storage` without forming
/// `&mut BoolVectorObj` over `header`, so a concurrent GC-thread leaf claim
/// (`GcHeader::mark_claim_at` swapping `header.gc.marked`) never aliases a
/// `&mut` over the header under Stacked Borrows or Tree Borrows, and callers
/// cannot mutate `nbits` out of sync with `storage`.
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) struct BoolVectorMut<'a> {
    nbits: usize,
    storage: &'a mut BoolVectorStorage,
}

impl<'a> BoolVectorMut<'a> {
    #[inline]
    pub(crate) fn new(nbits: usize, storage: &'a mut BoolVectorStorage) -> Self {
        Self { nbits, storage }
    }

    /// Number of bits in this bool-vector (read-only).
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn nbits(&self) -> usize {
        self.nbits
    }

    /// The storage words, for in-place updates. Callers keep the trailing
    /// bits zero ([`Self::clear_trailing_bits`] restores it).
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn words_mut(&mut self) -> &mut [u64] {
        let nwords = BoolVectorObj::words_for(self.nbits);
        match self.storage {
            BoolVectorStorage::Inline(words) => &mut words[..nwords],
            BoolVectorStorage::Spill(words) => words,
        }
    }

    /// Re-establish the trailing-bits-zero invariant.
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn clear_trailing_bits(&mut self) {
        let mask = BoolVectorObj::last_word_mask(self.nbits);
        if let Some(last) = self.words_mut().last_mut() {
            *last &= mask;
        }
    }

    /// Set bit `index` (`index < nbits`) to `bit`.
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn set(&mut self, index: usize, bit: bool) {
        debug_assert!(index < self.nbits);
        let word = &mut self.words_mut()[index / BoolVectorObj::WORD_BITS];
        let mask = 1u64 << (index % BoolVectorObj::WORD_BITS);
        if bit {
            *word |= mask;
        } else {
            *word &= !mask;
        }
    }
}

/// Heap-allocated bool-vector: GNU `struct Lisp_Bool_Vector` (`lisp.h`).
///
/// `nbits` bits packed into `⌈nbits/64⌉` words. Bit `i` is bit `i % 64` of
/// word `i / 64`, which on a little-endian host is GNU's byte order (bit
/// `i` in byte `i / 8` at bit `i % 8`); byte-oriented code (the printer and
/// the reader) goes through [`BoolVectorObj::byte`] so the printed form never
/// depends on the host. Invariant: the bits past `nbits` in the last word
/// are zero, so word operations and `equal` may read whole words.
///
/// No Lisp children: the collector claims the header and nothing else, and
/// a bit store needs no write barrier. The words are mutated in place by the
/// mutator only (`aset`, `fillarray`, the destination of the bool-vector
/// set operations); the GC thread never reads them.
#[repr(C)]
pub struct BoolVectorObj {
    pub header: VecLikeHeader,
    /// GNU `size`: the number of bits.
    pub nbits: usize,
    pub(crate) storage: BoolVectorStorage,
}

impl BoolVectorObj {
    /// Bits per storage word.
    pub(crate) const WORD_BITS: usize = u64::BITS as usize;

    /// Words stored inline inside the 64-byte arena slot (128 bits = 2 words).
    pub(crate) const INLINE_WORDS: usize = 2;

    /// Maximum bit length stored inline without a secondary heap allocation.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) const INLINE_BITS: usize = Self::INLINE_WORDS * Self::WORD_BITS;

    /// The number of words `nbits` bits occupy.
    #[inline]
    pub const fn words_for(nbits: usize) -> usize {
        nbits.div_ceil(Self::WORD_BITS)
    }

    /// The mask of the valid bits of the last word (all ones when `nbits`
    /// is a multiple of the word size).
    #[inline]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) const fn last_word_mask(nbits: usize) -> u64 {
        match nbits % Self::WORD_BITS {
            0 => u64::MAX,
            rem => (1u64 << rem) - 1,
        }
    }

    /// A bool-vector of `nbits` bits from `words`, which must hold exactly
    /// [`Self::words_for`]`(nbits)` words; bits past `nbits` are cleared.
    pub fn new(nbits: usize, words: Vec<u64>) -> Self {
        Self::new_with_header(VecLikeHeader::new(VecLikeType::BoolVector), nbits, words)
    }

    #[inline]
    fn inline_storage(nbits: usize, words: &[u64]) -> BoolVectorStorage {
        let mut inline = [0u64; Self::INLINE_WORDS];
        let nwords = words.len();
        inline[..nwords].copy_from_slice(words);
        if nwords > 0 {
            inline[nwords - 1] &= Self::last_word_mask(nbits);
        }
        BoolVectorStorage::Inline(inline)
    }

    #[inline]
    fn spill_storage(nbits: usize, mut boxed: Box<[u64]>) -> BoolVectorStorage {
        if let Some(last) = boxed.last_mut() {
            *last &= Self::last_word_mask(nbits);
        }
        BoolVectorStorage::Spill(boxed)
    }

    #[inline]
    fn build_with_header(header: VecLikeHeader, nbits: usize, storage: BoolVectorStorage) -> Self {
        Self {
            header,
            nbits,
            storage,
        }
    }

    /// Construct a bool-vector with a pre-built header (used by arena slot
    /// initialization to write header + payload in one store sequence).
    #[inline]
    pub(crate) fn new_with_header(header: VecLikeHeader, nbits: usize, words: Vec<u64>) -> Self {
        let nwords = Self::words_for(nbits);
        assert_eq!(
            words.len(),
            nwords,
            "bool-vector word count does not match its bit count"
        );
        let storage = if nwords <= Self::INLINE_WORDS {
            Self::inline_storage(nbits, &words)
        } else {
            Self::spill_storage(nbits, words.into_boxed_slice())
        };
        Self::build_with_header(header, nbits, storage)
    }

    /// Construct a bool-vector directly from a borrowed word slice with a
    /// pre-built header, avoiding any temporary `Vec<u64>` when `nbits <= 128`.
    #[inline]
    pub(crate) fn from_slice_with_header(
        header: VecLikeHeader,
        nbits: usize,
        words: &[u64],
    ) -> Self {
        let nwords = Self::words_for(nbits);
        assert_eq!(
            words.len(),
            nwords,
            "bool-vector word count does not match its bit count"
        );
        let storage = if nwords <= Self::INLINE_WORDS {
            Self::inline_storage(nbits, words)
        } else {
            Self::spill_storage(nbits, words.into())
        };
        Self::build_with_header(header, nbits, storage)
    }

    /// Whether the bit words are stored inline in this object (`nbits <= 128`).
    #[cfg(any(test, feature = "test-support"))]
    #[inline]
    pub(crate) fn is_inline(&self) -> bool {
        matches!(self.storage, BoolVectorStorage::Inline(_))
    }

    /// Bytes of external heap backing owned by this bool-vector (`0` when
    /// stored inline, `words.len() * 8` when spilled).
    #[inline]
    pub(crate) fn spill_bytes(&self) -> usize {
        match &self.storage {
            BoolVectorStorage::Inline(_) => 0,
            BoolVectorStorage::Spill(words) => size_of_val(&**words),
        }
    }

    /// The storage words (trailing bits zero).
    #[inline]
    pub fn words(&self) -> &[u64] {
        match &self.storage {
            BoolVectorStorage::Inline(words) => &words[..Self::words_for(self.nbits)],
            BoolVectorStorage::Spill(words) => words,
        }
    }

    /// Bit `index` (`index < nbits`).
    #[inline]
    pub fn get(&self, index: usize) -> bool {
        debug_assert!(index < self.nbits);
        self.words()[index / Self::WORD_BITS] >> (index % Self::WORD_BITS) & 1 != 0
    }

    /// Set bit `index` (`index < nbits`) to `bit`.
    #[inline]
    pub fn set(&mut self, index: usize, bit: bool) {
        BoolVectorMut::new(self.nbits, &mut self.storage).set(index, bit);
    }

    /// GNU's byte `index` of the bit data (bits `8*index .. 8*index+8`,
    /// least significant first): the host-independent view the printer
    /// and `sxhash` use.
    #[inline]
    pub fn byte(&self, index: usize) -> u8 {
        (self.words()[index / 8] >> ((index % 8) * 8)) as u8
    }
}

/// A thread owns its state independently of the live-thread registry.
#[repr(C)]
#[doc(hidden)]
pub struct ThreadObj {
    pub(crate) header: BoxedVecLikeHeader,
    pub(crate) payload: crate::heap_types::threading::ThreadPayload,
}

impl ThreadObj {
    pub(crate) fn new(payload: crate::heap_types::threading::ThreadPayload) -> Self {
        Self {
            header: BoxedVecLikeHeader::new(VecLikeType::Thread),
            payload,
        }
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        size_of::<Self>().saturating_add(self.payload.backing_bytes())
    }
}

/// A mutex owns its name and recursive native ownership state.
#[repr(C)]
#[doc(hidden)]
pub struct MutexObj {
    pub(crate) header: BoxedVecLikeHeader,
    pub(crate) payload: crate::heap_types::threading::MutexPayload,
}

impl MutexObj {
    pub(crate) fn new(payload: crate::heap_types::threading::MutexPayload) -> Self {
        Self {
            header: BoxedVecLikeHeader::new(VecLikeType::Mutex),
            payload,
        }
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        size_of::<Self>().saturating_add(self.payload.backing_bytes())
    }
}

/// A condition owns an ordinary traced edge to its associated mutex.
#[repr(C)]
#[doc(hidden)]
pub struct CondVarObj {
    pub(crate) header: BoxedVecLikeHeader,
    pub(crate) payload: crate::heap_types::threading::CondVarPayload,
}

impl CondVarObj {
    pub(crate) fn new(payload: crate::heap_types::threading::CondVarPayload) -> Self {
        Self {
            header: BoxedVecLikeHeader::new(VecLikeType::CondVar),
            payload,
        }
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        size_of::<Self>().saturating_add(self.payload.backing_bytes())
    }
}

/// 不可伪造的定界续体 Prompt Tag 堆对象。
#[repr(C)]
#[doc(hidden)]
pub struct PromptTagObj {
    pub(crate) header: BoxedVecLikeHeader,
    pub(crate) payload: crate::heap_types::continuation::PromptTagPayload,
}

impl PromptTagObj {
    pub(crate) fn new(payload: crate::heap_types::continuation::PromptTagPayload) -> Self {
        Self {
            header: BoxedVecLikeHeader::new(VecLikeType::PromptTag),
            payload,
        }
    }
}

/// 1-shot Delimited Continuation 堆对象。
#[repr(C)]
#[doc(hidden)]
pub struct ContinuationObj {
    pub(crate) header: BoxedVecLikeHeader,
    pub(crate) payload: crate::heap_types::continuation::ContinuationPayload,
}

impl ContinuationObj {
    pub(crate) fn new(payload: crate::heap_types::continuation::ContinuationPayload) -> Self {
        Self {
            header: BoxedVecLikeHeader::new(VecLikeType::Continuation),
            payload,
        }
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        size_of::<Self>().saturating_add(self.payload.backing_bytes())
    }
}

/// Heap-allocated handle for one host-owned video session.
#[repr(C)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) struct VideoObj {
    pub header: BoxedVecLikeHeader,
    pub video_id: VideoId,
}

/// Heap-allocated xwidget model object.
///
/// Mirrors GNU `struct xwidget`: Lisp-traced fields come first
/// (`plist`, `type`, `buffer`, `title`, `script_callbacks`), followed by
/// native geometry/lifetime fields.
#[repr(C)]
pub struct XwidgetObj {
    pub header: BoxedVecLikeHeader,
    pub plist: TaggedValue,
    pub type_: TaggedValue,
    pub buffer: TaggedValue,
    pub title: TaggedValue,
    pub(crate) script_callbacks: TaggedValue,
    pub height: i32,
    pub width: i32,
    pub xwidget_id: u32,
    /// Browser identity explicitly associated with this GNU xwidget model.
    pub webview_id: WebViewId,
    /// GNU stores `kill_without_query`; query-on-exit returns nil when this is
    /// true and t otherwise.
    pub kill_without_query: bool,
}

/// Heap-allocated xwidget view object.
///
/// GNU's public view object keeps the model and window as Lisp references.
/// Native window-system payload is owned by frontend/backends, not by this VM
/// object.
#[repr(C)]
pub struct XwidgetViewObj {
    pub header: BoxedVecLikeHeader,
    pub model: TaggedValue,
    pub window: TaggedValue,
    pub x: i32,
    pub y: i32,
    pub clip_right: i32,
    pub clip_bottom: i32,
    pub clip_top: i32,
    pub clip_left: i32,
    pub(crate) redisplayed: bool,
    pub(crate) hidden: bool,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, IntoPrimitive, TryFromPrimitive)]
pub enum SubrDispatchKind {
    Builtin,
    ContextCallable,
    SpecialForm,
}

/// Whether a primitive function has a GNU `Lisp_Subr::intspec`.
///
/// This is intrinsic function-object metadata, not a property of the symbol
/// whose function cell happens to reference the object.  Keeping the state as
/// a closed enum makes a newly constructed or refreshed [`SubrObj`] choose its
/// command classification explicitly.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubrInteractivity {
    NonInteractive,
    Interactive,
}

impl SubrInteractivity {
    #[inline(always)]
    pub fn is_interactive(self) -> bool {
        matches!(self, Self::Interactive)
    }
}

impl From<bool> for SubrInteractivity {
    fn from(interactive: bool) -> Self {
        if interactive {
            Self::Interactive
        } else {
            Self::NonInteractive
        }
    }
}

#[repr(C)]
pub struct SubrMetadata {
    pub(super) header: BoxedVecLikeHeader,
    /// The canonical symbol identity for this primitive function.
    pub(super) sym_id: SymId,
    /// The runtime-local name atom for the subr's public name.
    pub(super) name: NameId,
    /// Minimum number of arguments.
    pub(super) min_args: u16,
    /// Maximum number of arguments (None = unlimited/&rest).
    pub(super) max_args: Option<u16>,
    /// How the evaluator should dispatch this public subr surface.
    pub(super) dispatch_kind: SubrDispatchKind,
    /// GNU `Lisp_Subr::intspec.string` presence, used directly by `commandp`.
    pub(super) interactivity: SubrInteractivity,
}

impl SubrMetadata {
    pub const FIELD_OFFSETS: [usize; 7] = [
        std::mem::offset_of!(Self, header),
        std::mem::offset_of!(Self, sym_id),
        std::mem::offset_of!(Self, name),
        std::mem::offset_of!(Self, min_args),
        std::mem::offset_of!(Self, max_args),
        std::mem::offset_of!(Self, dispatch_kind),
        std::mem::offset_of!(Self, interactivity),
    ];
    /// Pure metadata, not authorization to install or invoke a native entry.
    pub fn new(
        sym_id: SymId,
        name: NameId,
        min_args: u16,
        max_args: Option<u16>,
        dispatch_kind: SubrDispatchKind,
        interactivity: SubrInteractivity,
    ) -> Self {
        Self {
            header: BoxedVecLikeHeader::new(VecLikeType::Subr),
            sym_id,
            name,
            min_args,
            max_args,
            dispatch_kind,
            interactivity,
        }
    }
    #[inline(always)]
    pub fn header(&self) -> &VecLikeHeader {
        &self.header.veclike
    }
    #[inline(always)]
    pub fn symbol_id(&self) -> SymId {
        self.sym_id
    }
    #[inline(always)]
    pub fn name_id(&self) -> NameId {
        self.name
    }
    #[inline(always)]
    pub fn min_args(&self) -> u16 {
        self.min_args
    }
    #[inline(always)]
    pub fn max_args(&self) -> Option<u16> {
        self.max_args
    }
    #[inline(always)]
    pub fn dispatch_kind(&self) -> SubrDispatchKind {
        self.dispatch_kind
    }
    #[inline(always)]
    pub fn interactivity(&self) -> SubrInteractivity {
        self.interactivity
    }
}

/// Storage for the single upper-selected entry ABI. The collector sees only
/// the actual first metadata subobject, never an invented entry specialization.
#[repr(C)]
pub struct SubrObj<Entry: Copy + 'static> {
    pub(super) metadata: SubrMetadata,
    pub(super) function: Option<Entry>,
}
impl<Entry: Copy + 'static> SubrObj<Entry> {
    pub const METADATA_OFFSET: usize = std::mem::offset_of!(Self, metadata);
    pub const FUNCTION_OFFSET: usize = std::mem::offset_of!(Self, function);
    /// # Safety
    /// The caller is the canonical upper constructor for the sole native entry
    /// specialization. Its metadata names the actual registered/catalog entry
    /// (or the exact pre-install fallback); the initialized payload is Copy,
    /// static, and has the exact size/alignment/offsets of SubrStorageLayout.
    /// Entry refresh obeys the existing selected reader/writer lock and native
    /// registration publication protocol. No competing registration write may
    /// overlap initialization. The tagged object must not outlive its allocation.
    pub unsafe fn new_unchecked(metadata: SubrMetadata, function: Option<Entry>) -> Self {
        Self { metadata, function }
    }
    #[inline(always)]
    pub fn metadata(&self) -> &SubrMetadata {
        &self.metadata
    }
    #[inline(always)]
    pub fn function(&self) -> Option<Entry> {
        self.function
    }
    /// Borrow the native entry without copying its discriminant or payload.
    #[inline(always)]
    pub fn function_ref(&self) -> &Option<Entry> {
        &self.function
    }
}

/// Non-instantiated description of the native allocation footprint.
/// No object is ever cast to this type, and its opaque tail is never read.
#[repr(C)]
pub struct SubrStorageLayout {
    metadata: SubrMetadata,
    entry_abi_words: [usize; 2],
}
impl SubrStorageLayout {
    pub const METADATA_OFFSET: usize = std::mem::offset_of!(Self, metadata);
    pub const ENTRY_OFFSET: usize = std::mem::offset_of!(Self, entry_abi_words);
    pub const fn layout() -> std::alloc::Layout {
        std::alloc::Layout::new::<Self>()
    }
    /// # Safety
    /// The pointer is the unique, detached, heap-owned allocation created with
    /// the asserted canonical subr Layout, not a leaked static or mapped object.
    /// Its fully initialized metadata and Copy entry require no destructor.
    pub(crate) unsafe fn deallocate(ptr: *mut BoxedVecLikeHeader) {
        // SAFETY: the owning sweep establishes exclusivity and the allocation
        // layout/no-drop construction invariant; no entry bytes are inspected.
        unsafe {
            std::alloc::dealloc(ptr.cast::<u8>(), Self::layout());
        }
    }
}

/// Heap-allocated arbitrary-precision integer (mirrors GNU
/// `struct Lisp_Bignum` in `src/bignum.h`).
///
/// GNU stores an `mpz_t` directly inside the struct. NeoMacs wraps
/// `malachite::Integer`, a pure-Rust bignum derived from GMP/FLINT
/// algorithms. The GC has no Lisp_Object children to trace — the only
/// owned resource is the `Integer`'s internal limb buffer, which is
/// freed when `Drop` runs in `free_gc_object`.
#[repr(C)]
pub(crate) struct BignumObj {
    pub header: VecLikeHeader,
    pub value: Integer,
}

/// A symbol annotated with its source byte offset.
/// Mirrors GNU `struct Lisp_Symbol_With_Pos` (`lisp.h:958`).
/// Both fields are `TaggedValue` (GC-traced), matching GNU's LISPSIZE=2.
#[repr(C)]
pub struct SymbolWithPosObj {
    pub header: VecLikeHeader,
    /// The bare symbol. Must always be a plain symbol (TAG_SYMBOL).
    pub sym: TaggedValue,
    /// Source byte offset. Must always be a fixnum.
    pub pos: TaggedValue,
}

/// Heap-allocated finalizer object.
///
/// Mirrors GNU `struct Lisp_Finalizer` (`lisp.h`): one traced Lisp slot, the
/// zero-argument `function` to run once the finalizer object itself becomes
/// unreachable. GNU's intrusive prev/next registration list is replaced by
/// the heap-side `finalizer_registry`; mark termination scans it, queues the
/// functions of unmarked finalizers, and re-marks them so they survive the
/// sweep until they have run (errors ignored).
#[repr(C)]
pub(crate) struct FinalizerObj {
    pub header: BoxedVecLikeHeader,
    /// Called with zero args after the GC cycle that finds this object
    /// unreachable. Immutable after allocation.
    pub function: TaggedValue,
}

/// Heap-allocated SQLite database or statement object.
///
/// The native SQLite resources are owned by the sqlite module's runtime maps;
/// this object is the opaque Lisp identity and carries the handle key plus the
/// database/statement discriminator, mirroring GNU's single PVEC_SQLITE tag.
#[repr(C)]
pub struct SqliteObj {
    pub header: BoxedVecLikeHeader,
    pub is_statement: bool,
    pub id: i64,
}

/// Heap-allocated user pointer for dynamic module API.
///
/// Mirrors GNU `struct Lisp_User_Ptr` (`emacs-module.c`).
/// Carries a raw C `void *` pointer plus an optional finalizer.
/// The GC never traces the raw pointer — it calls the finalizer on sweep.
///
/// The finalizer function pointer signature follows GNU Emacs:
/// `void (*fin)(void *ptr)`.
///
/// # Safety
///
/// A registered callback must accept its paired live native payload and obey
/// GNU's module finalizer contract: it cannot interact with Emacs, including
/// through a saved `emacs_env`, Lisp allocation, heap TLS, or evaluator reentry.
/// It must return normally. This applies to both user-pointer and function
/// finalizers. See `docs/lispref/internals.texi`, "Module Function Finalizers",
/// and the module API's prohibition on interaction during garbage collection.
pub(crate) type EmacsFinalizer = Option<unsafe extern "C" fn(*mut std::ffi::c_void)>;

#[repr(C)]
pub struct UserPtrObj {
    pub header: BoxedVecLikeHeader,
    /// The raw C pointer owned by the module.
    pub ptr: *mut std::ffi::c_void,
    /// Optional finalizer invoked when the user-ptr is garbage-collected.
    pub finalizer: EmacsFinalizer,
}

/// Heap-allocated module function for dynamic module API.
///
/// Mirrors GNU `struct Lisp_Module_Function` (`emacs-module.c`).
/// Stores the C function pointer, closure data, optional finalizer,
/// arity metadata, and Lisp-visible doc/interactive slots.
#[repr(C)]
pub struct ModuleFunctionObj {
    pub header: BoxedVecLikeHeader,
    /// Minimum number of required arguments.
    pub min_arity: isize,
    /// Maximum number of arguments (-2 = GNU `emacs_variadic_function`).
    pub max_arity: isize,
    /// The raw C function pointer (emacs_function from emacs-module.h).
    ///
    /// Signature: `emacs_value (*)(emacs_env *env, ptrdiff_t nargs,
    ///                              emacs_value *args, void *data)`.
    pub subr: *const std::ffi::c_void,
    /// User-supplied closure data pointer.
    pub data: *mut std::ffi::c_void,
    /// Optional finalizer invoked when the module-function is GC'd.
    pub finalizer: EmacsFinalizer,
    /// Docstring (Lisp string value).
    pub(crate) documentation: TaggedValue,
    /// Interactive form (Lisp value).
    pub interactive_form: TaggedValue,
}

impl ModuleFunctionObj {
    /// Return the docstring stored on this module function (a Lisp string or
    /// `nil`), mirroring GNU `module_function_documentation`
    /// (`emacs-module.c:1332`).
    #[inline]
    pub fn documentation(&self) -> TaggedValue {
        self.documentation
    }
}

#[cfg(all(test, feature = "sqlite"))]
#[path = "header/tests/sqlite_finalizer_test.rs"]
mod sqlite_finalizer_tests;
#[cfg(test)]
#[path = "header/tests/header_test.rs"]
mod tests;

impl CondVarObj {
    #[inline]
    #[doc(hidden)]
    pub fn payload(&self) -> &crate::heap_types::threading::CondVarPayload {
        &self.payload
    }
}

impl MutexObj {
    #[inline]
    #[doc(hidden)]
    pub fn payload(&self) -> &crate::heap_types::threading::MutexPayload {
        &self.payload
    }
}

impl ThreadObj {
    #[inline]
    #[doc(hidden)]
    pub fn payload(&self) -> &crate::heap_types::threading::ThreadPayload {
        &self.payload
    }
}
