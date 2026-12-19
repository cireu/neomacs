//! Per-`TaggedHeap` ParkingLot 风格字符串文本属性侧表（[`StringPropSideTable`]）。
//!
//! 借鉴 WebKit `WTF::ParkingLot` 稀疏外挂设计：
//! - 95%+ 无属性字符串仅在 `GcHeader::meta` 中占用 1 bit `HAS_PROPS`（`0` 时零侧表访存、零锁）；
//! - 仅当 `HAS_PROPS == 1` 时，按非移动式 GC 钉死的 `StringObj` 地址哈希进入 256 个分桶之一；
//! - 每个条目用 `Box<TextPropertyTable>` 钉在独立堆地址上，保证桶内 `FxHashMap` 扩容不移动
//!   已有表指针，使得持桶锁临界区恒为纯叶子 $O(1)$ 操作（绝不跨越回调、Lisp 分配或 safepoint），
//!   彻底杜绝与 STW 停顿死锁；
//! - 并发 GC 标记线程永不触碰本侧表（仅原子 `Acquire` 读 `GcHeader::has_props()`，将 `1` 推迟至
//!   Final STW 无锁遍历）；Sweep `on_free` 在释放槽位前对 `HAS_PROPS == 1` 摘除条目防 ABA 幽灵属性。

use parking_lot::RwLock;
use rustc_hash::FxHashMap;

use crate::tagged::value::TaggedValue;
#[cfg(feature = "gc-memory-telemetry")]
use crate::value::text_props::TextPropertyMemoryStorage;
use crate::value::text_props::TextPropertyTable;

const BUCKET_COUNT: usize = 256;

#[repr(align(64))]
struct PropBucket {
    lock: RwLock<FxHashMap<usize, Box<TextPropertyTable>>>,
}

impl PropBucket {
    fn new() -> Self {
        Self {
            lock: RwLock::new(FxHashMap::default()),
        }
    }
}

/// 归属于单个 `TaggedHeap` 的分桶字符串文本属性侧表。
pub(crate) struct StringPropSideTable {
    buckets: Box<[PropBucket]>,
}

impl Default for StringPropSideTable {
    fn default() -> Self {
        Self::new()
    }
}

impl StringPropSideTable {
    pub(crate) fn new() -> Self {
        let mut vec = Vec::with_capacity(BUCKET_COUNT);
        for _ in 0..BUCKET_COUNT {
            vec.push(PropBucket::new());
        }
        Self {
            buckets: vec.into_boxed_slice(),
        }
    }

    /// 针对 32B/48B 对齐的 `StringObj` 地址做 64 位 Fibonacci 乘法取高 8 位分桶，
    /// 将同一 64 KiB `ObjectPage` 内相邻槽位均匀打散到 256 个独立缓存行桶中。
    #[inline(always)]
    fn bucket_index(addr: usize) -> usize {
        ((addr as u64).wrapping_shr(5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize
    }

    /// 只读获取已存在属性表的稳定堆地址指针（锁仅在哈希查找瞬间持有）。
    #[inline]
    pub(crate) fn get_ptr(&self, addr: usize) -> Option<*const TextPropertyTable> {
        let map = self.buckets[Self::bucket_index(addr)].lock.read();
        map.get(&addr).map(|boxed| (&**boxed) as *const TextPropertyTable)
    }

    /// 查询或惰性插入空 `Box<TextPropertyTable>`，返回 `(previously_existed, stable_mut_ptr)`。
    /// 桶写锁在返回前立即释放，调用方随后可安全在锁外修改该 `Box` 指向的属性表。
    #[inline]
    pub(crate) fn get_or_insert_mut_ptr(&self, addr: usize) -> (bool, *mut TextPropertyTable) {
        let mut map = self.buckets[Self::bucket_index(addr)].lock.write();
        if let Some(existing) = map.get_mut(&addr) {
            return (true, (&mut **existing) as *mut TextPropertyTable);
        }
        let mut boxed = Box::new(TextPropertyTable::new());
        let ptr = (&mut *boxed) as *mut TextPropertyTable;
        map.insert(addr, boxed);
        (false, ptr)
    }

    /// 直接写入/替换整张属性表（已存在时原地覆写，复用 `Box` 分配）。
    #[inline]
    pub(crate) fn set_table(&self, addr: usize, table: TextPropertyTable) {
        let mut map = self.buckets[Self::bucket_index(addr)].lock.write();
        if let Some(existing) = map.get_mut(&addr) {
            **existing = table;
        } else {
            map.insert(addr, Box::new(table));
        }
    }

    /// 摘除并释放指定 `StringObj` 地址的属性表条目。
    #[inline]
    pub(crate) fn remove(&self, addr: usize) -> Option<Box<TextPropertyTable>> {
        self.buckets[Self::bucket_index(addr)].lock.write().remove(&addr)
    }

    /// STW Sweep 阶段免原子锁快速摘除（调用方持有 `&mut TaggedHeap`）。
    #[inline]
    pub(crate) fn remove_unlocked(&mut self, addr: usize) -> Option<Box<TextPropertyTable>> {
        self.buckets[Self::bucket_index(addr)]
            .lock
            .get_mut()
            .remove(&addr)
    }

    /// 遍历指定 `StringObj` 地址挂接的所有属性表 GC 根（仅在 `HAS_PROPS == 1` 时调用）。
    #[inline]
    pub(crate) fn for_each_root_at(&self, addr: usize, mut f: impl FnMut(TaggedValue)) {
        let map = self.buckets[Self::bucket_index(addr)].lock.read();
        if let Some(table) = map.get(&addr)
            && !table.is_empty()
        {
            table.for_each_root(&mut f);
        }
    }

    /// 查询指定 `StringObj` 地址属性表的内存统计（仅供内存遥测遍历）。
    #[cfg(feature = "gc-memory-telemetry")]
    #[inline]
    pub(crate) fn memory_telemetry_at(&self, addr: usize) -> Option<TextPropertyMemoryStorage> {
        let map = self.buckets[Self::bucket_index(addr)].lock.read();
        map.get(&addr)
            .filter(|table| !table.is_empty())
            .map(|table| table.memory_telemetry_storage())
    }

    /// 克隆指定 `StringObj` 地址的属性表（用于字符串克隆/持久化序列化）。
    #[inline]
    pub(crate) fn clone_table_at(&self, addr: usize) -> Option<TextPropertyTable> {
        let map = self.buckets[Self::bucket_index(addr)].lock.read();
        map.get(&addr)
            .filter(|table| !table.is_empty())
            .map(|table| (**table).clone())
    }

    /// 返回当前侧表活跃条目总数（供测试与诊断使用）。
    #[cfg(any(test, feature = "test-support"))]
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.buckets.iter().map(|b| b.lock.read().len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::positions::{CharLen, CharPos0, CharRange};

    #[test]
    fn string_prop_side_table_insert_lookup_replace_and_remove() {
        let mut table = StringPropSideTable::new();
        let addr1 = 0x1000_0020usize;
        let addr2 = 0x1000_0040usize;

        assert!(table.get_ptr(addr1).is_none());
        let (had, ptr1) = table.get_or_insert_mut_ptr(addr1);
        assert!(!had);
        unsafe {
            (*ptr1).put_property_in_char_range(
                CharRange::from_start_len(CharPos0::new(0), CharLen::new(3)),
                TaggedValue::symbol("face"),
                TaggedValue::symbol("bold"),
            );
        }
        assert_eq!(table.len(), 1);
        assert_eq!(table.get_ptr(addr1), Some(ptr1 as *const TextPropertyTable));

        // 插入大量同/跨桶条目扩容后，既有 Box 指针保持地址不变
        for i in 0..1024usize {
            let a = addr2 + i * 32;
            let _ = table.get_or_insert_mut_ptr(a);
        }
        assert_eq!(table.get_ptr(addr1), Some(ptr1 as *const TextPropertyTable));

        // STW 无锁摘除
        let removed = table.remove_unlocked(addr1);
        assert!(removed.is_some());
        assert!(table.get_ptr(addr1).is_none());
    }
}
