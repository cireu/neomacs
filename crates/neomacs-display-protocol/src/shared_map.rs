//! 写时复制（CoW）共享哈希表封装。
//!
//! 用于 `FrameDisplayState`、`FrameGlyphBuffer`、`ScrollCoverageSnapshot` 等帧级快照
//! 之间以 O(1) 的 `Arc::clone` 共享只读表（faces、fonts、fringe_bitmaps；
//! `char_fonts` 与 `shaped_clusters` 已改用持久化 `imbl::OrdMap`），消除每帧物化
//! （`materialize`）与辅助快照拷贝时的整表深拷贝开销。独占持有时（`Arc::strong_count == 1`）
//! 所有写操作直接原地修改，零拷贝开销。

use std::borrow::Borrow;
use std::collections::hash_map::{
    Drain, Entry, HashMap, IntoIter, Iter, IterMut, RandomState, ValuesMut,
};
use std::fmt;
use std::hash::{BuildHasher, Hash};
use std::ops::{Deref, Index};
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// 基于 `Arc<HashMap<K, V, S>>` 的透明 CoW 共享映射表。
#[repr(transparent)]
pub struct SharedMap<K, V, S = RandomState>(Arc<HashMap<K, V, S>>);

/// 使用 `FxBuildHasher` 的共享映射表，与 `rustc_hash::FxHashMap` 保持一致的哈希器。
pub type SharedFxMap<K, V> = SharedMap<K, V, rustc_hash::FxBuildHasher>;

impl<K, V, S> Clone for SharedMap<K, V, S> {
    #[inline]
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }

    #[inline]
    fn clone_from(&mut self, source: &Self) {
        self.0.clone_from(&source.0);
    }
}

impl<K, V, S: Default> Default for SharedMap<K, V, S> {
    #[inline]
    fn default() -> Self {
        Self(Arc::new(HashMap::with_hasher(S::default())))
    }
}

impl<K: fmt::Debug, V: fmt::Debug, S> fmt::Debug for SharedMap<K, V, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.0, f)
    }
}

impl<K: Eq + Hash, V: PartialEq, S: BuildHasher> PartialEq for SharedMap<K, V, S> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || *self.0 == *other.0
    }
}

impl<K: Eq + Hash, V: Eq, S: BuildHasher> Eq for SharedMap<K, V, S> {}

impl<K, V, S> Deref for SharedMap<K, V, S> {
    type Target = HashMap<K, V, S>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<K, V, S> AsRef<HashMap<K, V, S>> for SharedMap<K, V, S> {
    #[inline]
    fn as_ref(&self) -> &HashMap<K, V, S> {
        &self.0
    }
}

impl<K, V, S> From<HashMap<K, V, S>> for SharedMap<K, V, S> {
    #[inline]
    fn from(map: HashMap<K, V, S>) -> Self {
        Self(Arc::new(map))
    }
}

impl<K, V, S> From<Arc<HashMap<K, V, S>>> for SharedMap<K, V, S> {
    #[inline]
    fn from(arc: Arc<HashMap<K, V, S>>) -> Self {
        Self(arc)
    }
}

impl<K, V> SharedMap<K, V, RandomState> {
    /// 创建空共享映射表。
    #[inline]
    pub fn new() -> Self {
        Self(Arc::new(HashMap::new()))
    }

    /// 按指定初始容量创建共享映射表。
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self(Arc::new(HashMap::with_capacity(capacity)))
    }
}

impl<K, V, S> SharedMap<K, V, S> {
    /// 使用指定哈希构造器创建空共享映射表。
    #[inline]
    pub fn with_hasher(hash_builder: S) -> Self {
        Self(Arc::new(HashMap::with_hasher(hash_builder)))
    }

    /// 使用指定容量与哈希构造器创建共享映射表。
    #[inline]
    pub fn with_capacity_and_hasher(capacity: usize, hash_builder: S) -> Self {
        Self(Arc::new(HashMap::with_capacity_and_hasher(
            capacity,
            hash_builder,
        )))
    }

    /// 判断两个共享映射表是否指向同一份底层存储。
    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// 返回当前底层 `Arc` 的强引用计数。
    #[inline]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    /// 借用底层 `Arc`。
    #[inline]
    pub fn as_arc(&self) -> &Arc<HashMap<K, V, S>> {
        &self.0
    }

    /// 拆出底层 `Arc`。
    #[inline]
    pub fn into_arc(self) -> Arc<HashMap<K, V, S>> {
        self.0
    }
}

impl<K, V, S: Default> SharedMap<K, V, S> {
    /// 清空映射表。
    ///
    /// 若独占持有则原地 `clear` 复用容量；若与其他快照共享则直接换为空表，
    /// 避免为了清空而触发无意义的深拷贝。
    #[inline]
    pub fn clear(&mut self) {
        if let Some(inner) = Arc::get_mut(&mut self.0) {
            inner.clear();
        } else {
            self.0 = Arc::new(HashMap::with_hasher(S::default()));
        }
    }
}

impl<K: Clone, V: Clone, S: Clone> SharedMap<K, V, S> {
    /// 获取底层 `HashMap` 的可变引用（若存在多方共享则触发写时复制）。
    #[inline]
    pub fn make_mut(&mut self) -> &mut HashMap<K, V, S> {
        Arc::make_mut(&mut self.0)
    }

    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        self.make_mut().iter_mut()
    }

    #[inline]
    pub fn values_mut(&mut self) -> ValuesMut<'_, K, V> {
        self.make_mut().values_mut()
    }

    #[inline]
    pub fn drain(&mut self) -> Drain<'_, K, V> {
        self.make_mut().drain()
    }

    #[inline]
    pub fn retain<F>(&mut self, f: F)
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        self.make_mut().retain(f);
    }

    /// 取出内部 `HashMap`（独占时零拷贝移动，共享时克隆一份）。
    #[inline]
    pub fn unwrap_or_clone(self) -> HashMap<K, V, S> {
        Arc::unwrap_or_clone(self.0)
    }
}

impl<K: Eq + Hash + Clone, V: Clone, S: BuildHasher + Clone> SharedMap<K, V, S> {
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.make_mut().reserve(additional);
    }

    #[inline]
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        self.make_mut().insert(k, v)
    }

    #[inline]
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        self.make_mut().entry(key)
    }

    #[inline]
    pub fn get_mut<Q>(&mut self, k: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.make_mut().get_mut(k)
    }

    #[inline]
    pub fn remove<Q>(&mut self, k: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.make_mut().remove(k)
    }

    #[inline]
    pub fn remove_entry<Q>(&mut self, k: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.make_mut().remove_entry(k)
    }
}

impl<K, Q, V, S> Index<&Q> for SharedMap<K, V, S>
where
    K: Eq + Hash + Borrow<Q>,
    Q: Eq + Hash + ?Sized,
    S: BuildHasher,
{
    type Output = V;

    #[inline]
    fn index(&self, key: &Q) -> &V {
        self.0.index(key)
    }
}

impl<K: Eq + Hash, V, S: BuildHasher + Default> FromIterator<(K, V)> for SharedMap<K, V, S> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        Self(Arc::new(HashMap::from_iter(iter)))
    }
}

impl<K: Eq + Hash + Clone, V: Clone, S: BuildHasher + Clone> Extend<(K, V)>
    for SharedMap<K, V, S>
{
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        self.make_mut().extend(iter);
    }
}

impl<'a, K, V, S> IntoIterator for &'a SharedMap<K, V, S> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a, K: Clone, V: Clone, S: Clone> IntoIterator for &'a mut SharedMap<K, V, S> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.make_mut().iter_mut()
    }
}

impl<K: Clone, V: Clone, S: Clone> IntoIterator for SharedMap<K, V, S> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        Arc::unwrap_or_clone(self.0).into_iter()
    }
}

impl<K: Serialize + Eq + Hash, V: Serialize, S: BuildHasher> Serialize for SharedMap<K, V, S> {
    fn serialize<Ser: Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de, K, V, S> Deserialize<'de> for SharedMap<K, V, S>
where
    K: Deserialize<'de> + Eq + Hash,
    V: Deserialize<'de>,
    S: BuildHasher + Default,
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        HashMap::<K, V, S>::deserialize(deserializer).map(Self::from)
    }
}

#[cfg(test)]
mod tests {
    use super::SharedMap;

    #[test]
    fn clone_shares_underlying_allocation_and_cow_detaches_on_write() {
        let mut a: SharedMap<u32, String> = SharedMap::new();
        a.insert(1, "hello".to_string());
        let mut b = a.clone();
        assert!(a.ptr_eq(&b));
        assert_eq!(a.strong_count(), 2);
        assert_eq!(a, b);

        // 写入触发写时复制，不影响旧快照
        b.insert(2, "world".to_string());
        assert!(!a.ptr_eq(&b));
        assert_eq!(a.len(), 1);
        assert_eq!(b.len(), 2);
    }

    #[test]
    fn clear_on_shared_map_replaces_without_cloning_entries() {
        let mut a: SharedMap<u32, u32> = SharedMap::new();
        a.insert(7, 42);
        let b = a.clone();
        assert_eq!(b.strong_count(), 2);

        a.clear();
        assert!(a.is_empty());
        assert_eq!(b.len(), 1);
        assert_eq!(b.strong_count(), 1);
    }

    #[test]
    fn materialize_shares_read_only_tables_via_arc() {
        let mut state = crate::FrameDisplayState::new(80, 24, 8.0, 16.0);
        state.faces.insert(crate::FaceId::new(1), crate::Face::new(crate::FaceId::new(1)));
        state.fringe_bitmaps.insert(
            1,
            crate::FringeBitmapData {
                width: 8,
                height: 8,
                period: 0,
                align: 0,
                bits: vec![0xff; 8],
            },
        );
        let buf = state.materialize();
        assert!(buf.faces.ptr_eq(&state.faces));
        assert!(buf.fonts.ptr_eq(&state.fonts));
        assert!(buf.char_fonts.ptr_eq(&state.char_fonts));
        assert!(buf.shaped_clusters.ptr_eq(&state.shaped_clusters));
        assert!(buf.fringe_bitmaps.ptr_eq(&state.fringe_bitmaps));
        assert_eq!(state.faces.strong_count(), 2);
        assert_eq!(state.fringe_bitmaps.strong_count(), 2);
    }
}
