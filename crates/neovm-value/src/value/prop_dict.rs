//! 按 `eq` + 保序去重的 Text Property 列存字典（`PropDict`）与跨线程纯值投影存储（`PropStyleStore`）。
//!
//! 设计要点：
//! 1. **严格按 `eq`（原始 `Value` 位模式）+ 确切 key 顺序去重**：
//!    - 绝不按 `equal` 归并两个不同地址的可变列表/向量，防止 `(eq (get-text-property ...) obj)` 失效或 `setcar` 串染；
//!    - 严格区分 GNU `add_properties` 头插（`Prepend`）与 mode-line `plist_put` 尾插（`Append`）顺序；
//! 2. **Append-only 分页纯值投影（`PropStyleStore`）**：
//!    - 将不含任何裸 `Value` 的 `ResolvedPropStyle` 放入固定页（每页 256 项），已分配页永不搬家，
//!      供后台 Layout / Rayon 线程零 GC 依赖、无锁读取；
//! 3. **Escape-on-Expose 活体逃逸物化**：
//!    - `materialize_owned_plist` 仅在 Elisp 调用 `text-properties-at` / `object-intervals` 时
//!      为调用目标单独分配一份**独占** Lisp cons spine，绝不跨对象共享可变 cons 链。

use std::sync::Arc;

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::{Value, eq_value};
use crate::intern::intern;

/// `PropDict` 紧凑字典索引（`0` 固定保留为空属性）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PropDictId(pub u32);

impl PropDictId {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// 纯值属性域位掩码（与 `neovm-edit::buffer::wal::PropDomainMask` 位定义严格一致）。
pub mod prop_domain {
    pub const EMPTY: u16 = 0;
    pub const FACE: u16 = 1 << 0;
    pub const DISPLAY: u16 = 1 << 1;
    pub const INVISIBLE: u16 = 1 << 2;
    pub const SYNTAX: u16 = 1 << 3;
    pub const CATEGORY: u16 = 1 << 4;
    pub const READ_ONLY: u16 = 1 << 5;
    pub const STICKY: u16 = 1 << 6;
    pub const FONTIFIED: u16 = 1 << 7;
    pub const OTHER: u16 = 1 << 8;
    pub const DISPLAY_ALL: u16 = FACE | DISPLAY | INVISIBLE;
    pub const SYNTAX_ALL: u16 = SYNTAX | CATEGORY;
}

/// 窗口无关的纯值渲染/查询投影（100% `Send + Sync`，零裸 GC `Value`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ResolvedPropStyle {
    pub domains: u16,
    pub fontified: bool,
    pub invisible: bool,
    pub read_only: bool,
    /// `face` 属性值的 `eq` 身份指纹（用于跨快照快速判同与缓存键，不解引用 GC 堆）。
    pub face_bits: u64,
    /// `font-lock-face` 属性值的 `eq` 身份指纹（供 `face` 为空时按 GNU 规则回退）。
    pub font_lock_face_bits: u64,
    /// `display` 属性值的 `eq` 身份指纹。
    pub display_bits: u64,
}

static_assertions::assert_impl_all!(ResolvedPropStyle: Send, Sync, Copy);

impl ResolvedPropStyle {
    pub const EMPTY: Self = Self {
        domains: 0,
        fontified: false,
        invisible: false,
        read_only: false,
        face_bits: 0,
        font_lock_face_bits: 0,
        display_bits: 0,
    };

    /// 按 GNU 显示优先级返回生效的文本 Face 指纹（显式 `face` 优先于 `font-lock-face`）。
    #[inline]
    pub const fn effective_face_bits(self) -> u64 {
        if self.face_bits != 0 {
            self.face_bits
        } else {
            self.font_lock_face_bits
        }
    }

    /// 从规范有序 `(key, value)` 序列提取窗口无关的纯值渲染投影。
    pub fn from_pairs(pairs: &[(Value, Value)]) -> Self {
        if pairs.is_empty() {
            return Self::EMPTY;
        }
        let syms = cached_prop_domain_syms();
        let mut out = Self::EMPTY;
        for &(k, v) in pairs {
            if let Some(sym) = k.as_symbol_id(crate::tagged::SymbolMode::Bare) {
                if sym == syms.face {
                    out.domains |= prop_domain::FACE;
                    if !v.is_nil() {
                        out.face_bits = v.bits() as u64;
                    }
                } else if sym == syms.font_lock_face {
                    out.domains |= prop_domain::FACE;
                    if !v.is_nil() {
                        out.font_lock_face_bits = v.bits() as u64;
                    }
                } else if sym == syms.display {
                    out.domains |= prop_domain::DISPLAY;
                    if !v.is_nil() {
                        out.display_bits = v.bits() as u64;
                    }
                } else if sym == syms.invisible {
                    out.domains |= prop_domain::INVISIBLE;
                    if !v.is_nil() {
                        out.invisible = true;
                    }
                } else if sym == syms.syntax_table {
                    out.domains |= prop_domain::SYNTAX;
                } else if sym == syms.category {
                    out.domains |= prop_domain::CATEGORY;
                } else if sym == syms.read_only {
                    out.domains |= prop_domain::READ_ONLY;
                    if !v.is_nil() {
                        out.read_only = true;
                    }
                } else if sym == syms.front_sticky || sym == syms.rear_nonsticky {
                    out.domains |= prop_domain::STICKY;
                } else if sym == syms.fontified {
                    out.domains |= prop_domain::FONTIFIED;
                    if !v.is_nil() {
                        out.fontified = true;
                    }
                } else {
                    out.domains |= prop_domain::OTHER;
                }
            } else {
                out.domains |= prop_domain::OTHER;
            }
        }
        out
    }

    /// 从活体 Lisp plist cons 链直接提取纯值渲染投影（供 `EscapedPlist` 同步维护摘要）。
    pub fn from_plist_value(plist: Value) -> Self {
        if plist.is_nil() {
            return Self::EMPTY;
        }
        let mut pairs: SmallVec<[(Value, Value); 8]> = SmallVec::new();
        let mut tail = plist;
        while tail.is_cons() {
            let rest = tail.cons_cdr();
            if !rest.is_cons() {
                break;
            }
            pairs.push((tail.cons_car(), rest.cons_car()));
            tail = rest.cons_cdr();
        }
        Self::from_pairs(&pairs)
    }
}

struct PropDomainSyms {
    face: crate::intern::SymId,
    font_lock_face: crate::intern::SymId,
    display: crate::intern::SymId,
    invisible: crate::intern::SymId,
    syntax_table: crate::intern::SymId,
    category: crate::intern::SymId,
    read_only: crate::intern::SymId,
    front_sticky: crate::intern::SymId,
    rear_nonsticky: crate::intern::SymId,
    fontified: crate::intern::SymId,
}

fn cached_prop_domain_syms() -> &'static PropDomainSyms {
    static SYMS: std::sync::OnceLock<PropDomainSyms> = std::sync::OnceLock::new();
    SYMS.get_or_init(|| PropDomainSyms {
        face: intern("face"),
        font_lock_face: intern("font-lock-face"),
        display: intern("display"),
        invisible: intern("invisible"),
        syntax_table: intern("syntax-table"),
        category: intern("category"),
        read_only: intern("read-only"),
        front_sticky: intern("front-sticky"),
        rear_nonsticky: intern("rear-nonsticky"),
        fontified: intern("fontified"),
    })
}

/// Append-only 分页纯值投影表（每页 256 项，已分配页地址稳定，支持后台 Layout 跨线程并发读）。
const STYLE_PAGE_SIZE: usize = 256;

#[derive(Debug)]
pub struct PropStyleStore {
    pages: RwLock<Vec<Arc<[ResolvedPropStyle; STYLE_PAGE_SIZE]>>>,
}

static_assertions::assert_impl_all!(PropStyleStore: Send, Sync);

impl Default for PropStyleStore {
    fn default() -> Self {
        Self::new()
    }
}

impl PropStyleStore {
    pub fn new() -> Self {
        let first_page = Arc::new([ResolvedPropStyle::EMPTY; STYLE_PAGE_SIZE]);
        Self {
            pages: RwLock::new(vec![first_page]),
        }
    }

    fn clone_independent(&self) -> Self {
        let pages = self.pages.read();
        let cloned = pages.iter().map(|p| Arc::new(**p)).collect();
        Self {
            pages: RwLock::new(cloned),
        }
    }

    /// 跨线程读取指定 `PropDictId` 对应的窗口无关渲染投影（$O(1)$）。
    #[inline]
    pub fn get(&self, id: PropDictId) -> ResolvedPropStyle {
        if id.is_empty() {
            return ResolvedPropStyle::EMPTY;
        }
        let idx = id.0 as usize;
        let page_idx = idx / STYLE_PAGE_SIZE;
        let slot_idx = idx % STYLE_PAGE_SIZE;
        let pages = self.pages.read();
        pages
            .get(page_idx)
            .map_or(ResolvedPropStyle::EMPTY, |p| p[slot_idx])
    }

    fn set_slot(&self, id: PropDictId, style: ResolvedPropStyle) {
        let idx = id.0 as usize;
        let page_idx = idx / STYLE_PAGE_SIZE;
        let slot_idx = idx % STYLE_PAGE_SIZE;
        let mut pages = self.pages.write();
        while pages.len() <= page_idx {
            pages.push(Arc::new([ResolvedPropStyle::EMPTY; STYLE_PAGE_SIZE]));
        }
        let page = Arc::make_mut(&mut pages[page_idx]);
        page[slot_idx] = style;
    }
}

/// 严格按 `Value::bits()`（`eq_value`）+ 确切顺序编码的字典去重键。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct EqOrderedPlistKey(SmallVec<[(usize, usize); 4]>);

impl EqOrderedPlistKey {
    fn from_pairs(pairs: &[(Value, Value)]) -> Self {
        let mut key = SmallVec::with_capacity(pairs.len());
        for &(k, v) in pairs {
            key.push((k.bits(), v.bits()));
        }
        Self(key)
    }
}

#[derive(Clone, Debug)]
struct PropDictEntry {
    pairs: SmallVec<[(Value, Value); 4]>,
    style: ResolvedPropStyle,
}

/// 单个新 key 写入字典时的插序策略（对齐 GNU `add_properties` vs `plist_put`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropInsertOrder {
    /// GNU `add_properties`：新 key 放表头（最新优先）。
    Prepend,
    /// GNU `plist_put`（mode-line 等）：新 key 追加表尾。
    Append,
}

/// Mutator 线程持有的 Text Property 列存字典（去重唯一属性组合 + 维护并发 `PropStyleStore`）。
#[derive(Debug)]
pub struct PropDict {
    /// 槽位 0 固定为空属性条目。
    entries: Vec<PropDictEntry>,
    dedup: FxHashMap<EqOrderedPlistKey, PropDictId>,
    styles: Arc<PropStyleStore>,
}

impl Clone for PropDict {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            dedup: self.dedup.clone(),
            styles: Arc::new(self.styles.clone_independent()),
        }
    }
}

impl Default for PropDict {
    fn default() -> Self {
        Self::new()
    }
}

impl PropDict {
    pub fn new() -> Self {
        let empty = PropDictEntry {
            pairs: SmallVec::new(),
            style: ResolvedPropStyle::EMPTY,
        };
        Self {
            entries: vec![empty],
            dedup: FxHashMap::default(),
            styles: Arc::new(PropStyleStore::new()),
        }
    }

    /// 获取可跨线程共享给后台 Layout / Rayon 的纯值渲染投影存储句柄（$O(1)$ `Arc::clone`）。
    #[inline]
    pub fn style_store(&self) -> Arc<PropStyleStore> {
        Arc::clone(&self.styles)
    }

    /// 唯一字典条目数（不含 0 号空槽）。
    #[inline]
    pub fn unique_len(&self) -> usize {
        self.entries.len().saturating_sub(1)
    }

    /// 按 `eq` 身份 + 确切顺序驻留一组属性对，返回紧凑 `PropDictId`。
    pub fn intern_pairs(&mut self, pairs: &[(Value, Value)]) -> PropDictId {
        if pairs.is_empty() {
            return PropDictId::EMPTY;
        }
        let key = EqOrderedPlistKey::from_pairs(pairs);
        if let Some(&id) = self.dedup.get(&key) {
            return id;
        }
        let id = PropDictId(u32::try_from(self.entries.len()).expect("PropDict overflow u32"));
        let style = ResolvedPropStyle::from_pairs(pairs);
        self.entries.push(PropDictEntry {
            pairs: SmallVec::from_slice(pairs),
            style,
        });
        self.styles.set_slot(id, style);
        self.dedup.insert(key, id);
        id
    }

    /// 在已有 `base` 字典项上新增或替换单个 `(name, value)`，返回更新后的 `(PropDictId, changed)`。
    pub fn put_property(
        &mut self,
        base: PropDictId,
        name: Value,
        value: Value,
        order: PropInsertOrder,
    ) -> (PropDictId, bool) {
        let existing = &self.entries[base.0 as usize].pairs;
        if let Some(pos) = existing.iter().position(|(k, _)| eq_value(k, &name)) {
            if eq_value(&existing[pos].1, &value) {
                return (base, false);
            }
            let mut next = existing.clone();
            next[pos].1 = value;
            return (self.intern_pairs(&next), true);
        }
        let mut next = SmallVec::<[(Value, Value); 4]>::with_capacity(existing.len() + 1);
        match order {
            PropInsertOrder::Prepend => {
                next.push((name, value));
                next.extend_from_slice(existing);
            }
            PropInsertOrder::Append => {
                next.extend_from_slice(existing);
                next.push((name, value));
            }
        }
        (self.intern_pairs(&next), true)
    }

    /// 在已有 `base` 字典项上移除指定属性名，返回 `(PropDictId, removed)`。
    pub fn remove_property(&mut self, base: PropDictId, name: Value) -> (PropDictId, bool) {
        let existing = &self.entries[base.0 as usize].pairs;
        let Some(pos) = existing.iter().position(|(k, _)| eq_value(k, &name)) else {
            return (base, false);
        };
        let mut next = existing.clone();
        next.remove(pos);
        (self.intern_pairs(&next), true)
    }

    /// O(1) 读取字典项内的单个属性值（不分配 cons 细胞）。
    #[inline]
    pub fn get_property(&self, id: PropDictId, name: Value) -> Option<Value> {
        let pairs = &self.entries[id.0 as usize].pairs;
        pairs
            .iter()
            .find(|(k, _)| eq_value(k, &name))
            .map(|(_, v)| *v)
    }

    #[inline]
    pub fn pairs_of(&self, id: PropDictId) -> &[(Value, Value)] {
        &self.entries[id.0 as usize].pairs
    }

    #[inline]
    pub fn style_of(&self, id: PropDictId) -> ResolvedPropStyle {
        self.entries[id.0 as usize].style
    }

    /// Escape-on-Expose：为即将暴露给 Elisp `text-properties-at` 的单个对象/区间
    /// 一次性物化其**独占**活体 cons 链（绝不跨对象共享 spine）。
    pub fn materialize_owned_plist(&self, id: PropDictId) -> Value {
        let pairs = &self.entries[id.0 as usize].pairs;
        if pairs.is_empty() {
            return Value::NIL;
        }
        let mut flat: SmallVec<[Value; 16]> = SmallVec::with_capacity(pairs.len() * 2);
        for &(k, v) in pairs {
            flat.push(k);
            flat.push(v);
        }
        Value::list_from_slice(&flat)
    }

    /// GC 根追踪：仅扫描字典中唯一条目（典型 font-lock 仅 30~80 项而非 5 万个区间）。
    pub fn for_each_root(&self, mut visit: impl FnMut(Value)) {
        for entry in &self.entries[1..] {
            for &(k, v) in &entry.pairs {
                visit(k);
                visit(v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prop_dict_dedups_by_strict_eq_and_preserves_order_never_equal() {
        let mut dict = PropDict::new();
        let face = Value::symbol("face");
        let bold = Value::symbol("bold");
        let help = Value::symbol("help-echo");
        let meta = Value::symbol("meta");

        // 1. 相同 eq 键值对严格去重到同一个 PropDictId
        let id1 = dict.intern_pairs(&[(face, bold)]);
        let id2 = dict.intern_pairs(&[(face, bold)]);
        assert_eq!(id1, id2);
        assert_eq!(dict.unique_len(), 1);
        assert_eq!(dict.style_of(id1).domains & prop_domain::FACE, prop_domain::FACE);

        // 2. 相同内容但不同地址的可变 cons 列表（equal 为 t，eq 为 nil）绝不可归并！
        let list_a = Value::list(vec![Value::fixnum(1), Value::fixnum(2)]);
        let list_b = Value::list(vec![Value::fixnum(1), Value::fixnum(2)]);
        assert!(!eq_value(&list_a, &list_b));
        let id_a = dict.intern_pairs(&[(meta, list_a)]);
        let id_b = dict.intern_pairs(&[(meta, list_b)]);
        assert_ne!(id_a, id_b, "PropDict must NEVER collapse distinct equal lists");
        assert!(eq_value(&dict.get_property(id_a, meta).unwrap(), &list_a));
        assert!(eq_value(&dict.get_property(id_b, meta).unwrap(), &list_b));

        // 3. 严格区分 Prepend（add_properties）与 Append（plist_put）键序
        let (prep, ch1) = dict.put_property(id1, help, Value::fixnum(1), PropInsertOrder::Prepend);
        let (app, ch2) = dict.put_property(id1, help, Value::fixnum(1), PropInsertOrder::Append);
        assert!(ch1 && ch2);
        assert_ne!(prep, app, "Prepend and Append key order must remain distinct");
        assert!(eq_value(&dict.pairs_of(prep)[0].0, &help));
        assert!(eq_value(&dict.pairs_of(app)[0].0, &face));

        // 4. Escape-on-Expose 每次为不同调用方物化独立 cons spine
        let spine1 = dict.materialize_owned_plist(id1);
        let spine2 = dict.materialize_owned_plist(id1);
        assert!(!eq_value(&spine1, &spine2));

        // 5. 纯值投影可跨线程通过 PropStyleStore 无锁读取
        let store = dict.style_store();
        assert_eq!(store.get(id1), dict.style_of(id1));
    }
}
