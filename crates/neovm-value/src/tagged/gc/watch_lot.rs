//! 统一两层对象与符号监视基础设施（Phase 0 / `WaitOnAddress` 极简原语版）：
//! - **第一层 [`DomainWatchEpochs`]**：零侧表粗域 One-Shot 分片原子版本号表（`WATCH_CATEGORY` /
//!   `WATCH_FACE` / `WATCH_DISPLAY` / `WATCH_INVISIBILITY`），服务于 WordWrap / Face / Display / Invisibility；
//! - **第二层 [`WatchParkingLot`]**：256 桶 ParkingLot 风格统一精确唤醒表（对标 Windows `WaitOnAddress` /
//!   `WakeByAddressAll`），以 64-bit [`WatchKey`] 低 2 位无碰撞统一承载堆对象（`0b00`）与 `LispSymbol`
//!   三槽（`0b01`/`0b10`/`0b11`），桶内仅存放 8 字节弱唤醒柄 [`WatchHandle`]（`Weak<AtomicU64>`），
//!   彻底无业务 `Action` 枚举、无回调重入、无反注册逻辑，LRU 淘汰或对象 Drop 自动失效。

use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::intern::SymId;
use crate::tagged::header::{
    GcHeader, WATCH_CATEGORY, WATCH_DISPLAY, WATCH_DOMAIN_MASK, WATCH_FACE, WATCH_HAS_LOT,
    WATCH_INVISIBILITY,
};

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
/// 使用 `#[repr(align(64))]` 独占缓存行；在 `TaggedHeap` 内通过 `Box<DomainWatchEpochs>`
/// 持有，以保持 `align_of::<TaggedHeap>() == 8` 的冻结布局契约。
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

struct WatchSlot {
    handles: SmallVec<[WatchHandle; 2]>,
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

    /// 原语 1（对应 `WaitOnAddress`）：将 `handle` 挂到 `key` 下，并在持桶写锁期间原子点亮门控位 `bit`。
    #[inline]
    pub fn watch(&self, key: WatchKey, mask_byte: &AtomicU8, bit: u8, handle: WatchHandle) {
        let mut map = self.buckets[Self::bucket_index(key)].lock.write();
        let mut inserted_new = false;
        let slot = map.entry(key).or_insert_with(|| {
            inserted_new = true;
            WatchSlot {
                handles: SmallVec::new(),
            }
        });
        // 顺手清理已被 LRU 淘汰 Drop 的死 Weak 句柄，保持槽位紧凑无堆积。
        if !inserted_new {
            slot.handles.retain(|h| h.is_alive());
        }
        if !slot.handles.iter().any(|existing| existing.ptr_eq(&handle)) {
            slot.handles.push(handle);
        }
        if inserted_new && key.is_heap_object() {
            self.heap_entry_count.fetch_add(1, Ordering::Relaxed);
        }
        // 在桶写锁内 Release 置位，配对 `wake_all` 在同桶写锁内的摘除与清位，杜绝丢失通知。
        mask_byte.fetch_or(bit, Ordering::Release);
    }

    /// 便捷入口：监听堆对象 `addr`，置位 `GcHeader::watch_mask` 的 `WATCH_HAS_LOT`。
    #[inline]
    pub fn watch_heap_object(&self, addr: usize, hdr: &GcHeader, handle: WatchHandle) {
        self.watch(
            WatchKey::heap_object(addr),
            hdr.watch_mask(),
            WATCH_HAS_LOT,
            handle,
        );
    }

    /// 原语 2（对应 `WakeByAddressAll`）：One-Shot 摘除 `key` 并唤醒全部存活监听者。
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
        for handle in slot.handles {
            if handle.wake() {
                woken += 1;
            }
        }
        woken
    }

    /// 便捷入口：唤醒堆对象 `addr` 上的全部精确监听者。
    #[cold]
    #[inline(never)]
    pub fn wake_heap_object(&self, addr: usize, hdr: &GcHeader) -> usize {
        self.wake_all(WatchKey::heap_object(addr), hdr.watch_mask(), WATCH_HAS_LOT)
    }

    /// 原语 3：GC STW Sweep 阶段免锁摘除单个死对象条目（防地址复用 ABA 与残留泄漏）。
    #[inline]
    pub fn forget_unlocked(&mut self, key: WatchKey) -> bool {
        let removed = self.buckets[Self::bucket_index(key)]
            .lock
            .get_mut()
            .remove(&key)
            .is_some();
        if removed && key.is_heap_object() {
            let cur = self.heap_entry_count.get_mut();
            *cur = cur.saturating_sub(1);
        }
        removed
    }

    /// 线程安全摘除（供无 `&mut TaggedHeap` 的冷路径清理使用，如死 Symbol 释放）。
    #[inline]
    pub fn forget(&self, key: WatchKey) -> bool {
        let removed = self.buckets[Self::bucket_index(key)]
            .lock
            .write()
            .remove(&key)
            .is_some();
        if removed && key.is_heap_object() {
            self.heap_entry_count.fetch_sub(1, Ordering::Relaxed);
        }
        removed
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
                for h in slot.handles {
                    if h.wake() {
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

        // STW Sweep 免锁清理死堆对象，同步维护 heap_entry_count
        let hdr = GcHeader::new(HeapObjectKind::String);
        let dead_addr = 0x4000_0020usize;
        let sig_dead = WatchSignal::new();
        lot.watch_heap_object(dead_addr, &hdr, sig_dead.handle());
        assert!(lot.has_heap_entries());
        assert!(lot.forget_unlocked(WatchKey::heap_object(dead_addr)));
        assert!(!lot.has_heap_entries());
        assert!(!sig_dead.is_dirty());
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
}
