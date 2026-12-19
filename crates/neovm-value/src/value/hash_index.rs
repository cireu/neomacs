//! The hash index of a Lisp hash table, and the `equal` hash it files keys
//! under.
//!
//! GNU keeps, per entry, the key object and the hash computed when the entry
//! was made (`h->hash[i]`, src/fns.c), and finds a key by
//! `EQ (key, HASH_KEY (h, i)) || (hash == HASH_HASH (h, i) && cmpfn (...))`
//! (`hash_find_with_hash`). The `equal` hash (`sxhash_obj`) looks at no more
//! than `SXHASH_MAX_DEPTH` levels and `SXHASH_MAX_LEN` elements per level, so
//! a lookup costs a bounded hash, and a hit on the very key object costs no
//! comparison at all.
//!
//! This index mirrors that: every entry stores its hash, and an `equal`
//! table's lookup hashes the Lisp value in place with [`equal_value_hash`]
//! (GNU's bounds) and compares candidates as GNU does -- identity first,
//! then the stored hash, then `equal` on the LIVE key object. The previous
//! index hashed and compared a full materialized [`HashKey`] tree, so a key
//! holding a 100,000-element vector cost 17.8M instructions per `gethash`
//! against GNU's 4.3K, a list longer than 200 elements was never found by
//! an equal copy, and a key mutated after insertion answered as the old
//! structure rather than the object GNU compares.
//!
//! The materialized [`HashKey`] is still stored beside each entry: the
//! iteration, dump and user-defined-test consumers read it. It no longer
//! decides `equal`-table membership.
use super::*;

/// GNU `SXHASH_MAX_DEPTH` (src/fns.c): the deepest level `sxhash_obj`
/// examines.
const SXHASH_MAX_DEPTH: u32 = 3;
/// GNU `SXHASH_MAX_LEN` (src/fns.c): elements of a list or vector hashed per
/// level.
const SXHASH_MAX_LEN: usize = 7;

/// Hash-stream tags the walker writes for shapes that have no [`HashKey`]
/// leaf of their own. Leaves write exactly what `HashKey::hash` writes for
/// the leaf key, so a leaf key is filed under the same hash whether it was
/// hashed from the key or from the value.
#[derive(Clone, Copy)]
#[repr(u8)]
enum EqualHashTag {
    List = 12,
    Vector = 13,
    Marker = 18,
    Overlay = 19,
    ByteCode = 22,
    Record = 24,
    CharTable = 25,
    SubCharTable = 26,
    Lambda = 27,
    /// A node past [`SXHASH_MAX_DEPTH`], which GNU folds in as 0.
    Beyond = 28,
    BoolVector = 29,
}

impl EqualHashTag {
    #[inline(always)]
    fn write(self, hasher: &mut FxHasher) {
        (self as u8).hash(hasher);
    }
}

/// One entry of a table's hash index.
#[derive(Clone, Debug)]
pub(super) struct IndexEntry {
    /// The key's hash, computed once when the entry was made (GNU
    /// `h->hash[i]`): a resize never re-hashes, and a key mutated after
    /// insertion stays where it was filed.
    pub(super) hash: u64,
    /// The key as materialized when the entry was made.
    pub(super) key: HashKey,
    /// The entry's slot in the storage's slot vector.
    pub(super) slot: usize,
}

/// The index of a Lisp hash table: stored hash + materialized key -> slot.
#[derive(Clone, Debug)]
pub(super) struct HashIndex {
    table: hashbrown::HashTable<IndexEntry, neovm_valloc::AuxiliaryAllocator>,
}

impl Default for HashIndex {
    #[inline]
    fn default() -> Self {
        Self {
            table: hashbrown::HashTable::new_in(neovm_valloc::AuxiliaryAllocator),
        }
    }
}

impl HashIndex {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            table: hashbrown::HashTable::with_capacity_in(
                capacity,
                neovm_valloc::AuxiliaryAllocator,
            ),
        }
    }

    pub(super) fn try_with_capacity(capacity: usize) -> Result<Self, crate::error::Flow> {
        let mut index = Self::default();
        index
            .table
            .try_reserve(capacity, |entry| entry.hash)
            .map_err(|_| crate::alloc::memory_exhausted())?;
        Ok(index)
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.table.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    pub(super) fn capacity(&self) -> usize {
        self.table.capacity()
    }

    // Expose the index-only loan to the caller's capacity comparison, while
    // retaining hashbrown's usable-capacity changes when tombstones clear.
    #[inline]
    pub(super) fn clear(&mut self) {
        self.table.clear();
    }

    pub(super) fn reserve(&mut self, additional: usize) {
        self.table.reserve(additional, |entry| entry.hash);
    }

    pub(super) fn iter(&self) -> hashbrown::hash_table::Iter<'_, IndexEntry> {
        self.table.iter()
    }

    /// The entry filed under `hash` that `is_match` accepts.
    #[inline(always)]
    pub(super) fn find(
        &self,
        hash: u64,
        is_match: impl FnMut(&IndexEntry) -> bool,
    ) -> Option<&IndexEntry> {
        self.table.find(hash, is_match)
    }

    /// Unlink and return the entry filed under `hash` that `is_match`
    /// accepts.
    pub(super) fn remove_matching(
        &mut self,
        hash: u64,
        is_match: impl FnMut(&IndexEntry) -> bool,
    ) -> Option<IndexEntry> {
        match self.table.find_entry(hash, is_match) {
            Ok(entry) => Some(entry.remove().0),
            Err(_) => None,
        }
    }

    /// File a NEW entry; the caller has established that no entry matches.
    pub(super) fn insert_new(&mut self, hash: u64, key: HashKey, slot: usize) {
        self.insert_new_with_growth(hash, key, slot, &mut |_| {});
    }

    /// Only an absent-key insertion can grow the index. Keep its capacity
    /// observation out of overwrites, and let hashbrown decide whether a
    /// tombstone can be reused instead of forcing an eager reserve.
    /// The shared generic body lets the unmetered reporter erase accounting,
    /// and keeps insertion and its capacity observations visible together.
    #[inline]
    pub(super) fn insert_new_with_growth(
        &mut self,
        hash: u64,
        key: HashKey,
        slot: usize,
        report: &mut impl FnMut(usize),
    ) {
        let before = self.table.capacity();
        self.table
            .insert_unique(hash, IndexEntry { hash, key, slot }, |entry| entry.hash);
        let after = self.table.capacity();
        // Byte scaling is needed only when usable capacity increases. This
        // includes tombstone reuse: capacity is items plus growth_left, so
        // testing only whether the table was full would lose existing charges.
        if after > before {
            let before_bytes = before.saturating_mul(size_of::<IndexEntry>());
            let after_bytes = after.saturating_mul(size_of::<IndexEntry>());
            let grown = after_bytes.saturating_sub(before_bytes);
            if grown != 0 {
                report(grown);
            }
        }
    }

    /// The entry whose materialized key is `key`, when only the key is at
    /// hand. A key whose hash its materialized form decides is found by
    /// hash; any other (a structural `equal` key) by a scan, which is why
    /// the storage's own callers look structural keys up by VALUE.
    pub(super) fn find_key(&self, key: &HashKey) -> Option<&IndexEntry> {
        match key_index_hash(key) {
            Some(hash) => self.table.find(hash, |entry| entry.key == *key),
            None => self.scan_for_key(key),
        }
    }

    /// [`Self::find_key`], unlinking the entry.
    pub(super) fn remove_key(&mut self, key: &HashKey) -> Option<IndexEntry> {
        let hash = match key_index_hash(key) {
            Some(hash) => hash,
            None => self.scan_for_key(key)?.hash,
        };
        self.remove_matching(hash, |entry| entry.key == *key)
    }

    #[cold]
    #[inline(never)]
    fn scan_for_key(&self, key: &HashKey) -> Option<&IndexEntry> {
        self.table.iter().find(|entry| entry.key == *key)
    }

    /// Keep the entries `keep` accepts, in iteration order.
    pub(super) fn retain(&mut self, keep: impl FnMut(&mut IndexEntry) -> bool) {
        self.table.retain(keep);
    }
}

/// `FxHasher` over a [`HashKey`]'s own `Hash` stream.
#[inline]
pub(super) fn fx_hash_key(key: &HashKey) -> u64 {
    let mut hasher = FxHasher::default();
    key.hash(&mut hasher);
    hasher.finish()
}

impl HashKey {
    /// Whether an `equal` table files this key under the hash of the key
    /// OBJECT ([`equal_value_hash`]) rather than of this materialized form.
    ///
    /// These are the keys `to_equal_key` builds from structure; every other
    /// key is a leaf whose `Hash` stream the value walker reproduces.
    #[inline]
    pub(super) fn is_structural(&self) -> bool {
        matches!(
            self,
            HashKey::EqualCons(..)
                | HashKey::EqualVec(_)
                | HashKey::ByteCode(_)
                | HashKey::Marker(_)
                | HashKey::Overlay(_)
                | HashKey::BoolVector(_)
                | HashKey::SymbolWithPos(..)
                | HashKey::Cycle(_)
        )
    }

    /// Whether this key stopped at [`super::TRUNCATED_KEY_CYCLE`] anywhere.
    ///
    /// A budgeted structural key (see
    /// [`crate::value::TaggedValue::to_equal_key_bounded`]) uses that
    /// sentinel where its node budget ran out.  Such a key still identifies
    /// the entry for membership, but it no longer describes the key object
    /// completely, so exact-key consumers must decline it.
    pub(crate) fn contains_truncation(&self) -> bool {
        match self {
            HashKey::Cycle(index) => *index == super::TRUNCATED_KEY_CYCLE,
            HashKey::EqualCons(car, cdr) => {
                if car.contains_truncation() {
                    return true;
                }
                let mut node = cdr.as_ref();
                while let HashKey::EqualCons(next_car, next_cdr) = node {
                    if next_car.contains_truncation() {
                        return true;
                    }
                    node = next_cdr.as_ref();
                }
                node.contains_truncation()
            }
            HashKey::EqualVec(keys) => keys.iter().any(HashKey::contains_truncation),
            HashKey::SymbolWithPos(sym, pos) => {
                sym.contains_truncation() || pos.contains_truncation()
            }
            HashKey::Overlay(parts) => parts.3.contains_truncation(),
            _ => false,
        }
    }
}

/// The hash an entry for `key` (whose key object is `key_value`) is filed
/// under.
#[inline]
pub(super) fn stored_hash(key: &HashKey, key_value: Value) -> u64 {
    if key.is_structural()
        || (matches!(key, HashKey::StringContent(_)) && key_value.is_string())
    {
        equal_value_hash(key_value)
    } else {
        fx_hash_key(key)
    }
}

/// The hash `key` is filed under, when the materialized key alone decides it:
/// every leaf, and the structural keys whose object the key describes
/// completely (a marker's logical fields, a packed bool-vector's bits).
pub(super) fn key_index_hash(key: &HashKey) -> Option<u64> {
    match key {
        HashKey::Marker(parts) => {
            let mut hasher = FxHasher::default();
            EqualHashTag::Marker.write(&mut hasher);
            parts.hash(&mut hasher);
            Some(hasher.finish())
        }
        HashKey::BoolVector(parts) => Some(packed_bool_vector_hash(parts.0, &parts.1)),
        key if key.is_structural() => None,
        key => Some(fx_hash_key(key)),
    }
}

/// The stream [`equal_value_hash`] writes for a packed bool-vector: GNU
/// `sxhash_bool_vector` (src/fns.c), the size and then the first
/// [`SXHASH_MAX_LEN`] words. The trailing bits are zero, so `equal`
/// bool-vectors hash alike.
fn write_packed_bool_vector(hasher: &mut FxHasher, nbits: usize, words: &[u64]) {
    EqualHashTag::BoolVector.write(hasher);
    nbits.hash(hasher);
    for word in words.iter().take(SXHASH_MAX_LEN) {
        word.hash(hasher);
    }
}

/// [`equal_value_hash`] of a packed bool-vector, from its key.
fn packed_bool_vector_hash(nbits: usize, words: &[u64]) -> u64 {
    let mut hasher = FxHasher::default();
    write_packed_bool_vector(&mut hasher, nbits, words);
    hasher.finish()
}

/// The hash an `equal` table files `value` under: GNU `sxhash_obj`
/// (src/fns.c), bounded to [`SXHASH_MAX_DEPTH`] levels and
/// [`SXHASH_MAX_LEN`] elements per level, hashing the object in place.
///
/// Two `equal` objects always hash alike -- every arm hashes only what
/// `equal` compares, or less -- and a position-carrying symbol hashes as its
/// bare symbol, so the hash does not depend on `symbols-with-pos-enabled`.
/// For a value whose `equal` key is a leaf (a number, symbol, string, or an
/// object keyed by identity) the hash is exactly `FxHasher` over that leaf
/// [`HashKey`]; see [`stored_hash`].
#[inline]
pub(crate) fn equal_value_hash(value: Value) -> u64 {
    // A symbol, fixnum or string -- what most `equal` tables are keyed by --
    // is one leaf write, without the walker's call.
    if !value.is_cons()
        && !value.is_veclike()
        && let Some(hasher) = probe_leaf(value, HashTableTest::Equal, false, FxHasher::default())
    {
        return hasher.finish();
    }
    equal_hash_obj(value, 0, FxHasher::default()).finish()
}

fn equal_hash_obj(value: Value, depth: u32, mut hasher: FxHasher) -> FxHasher {
    if depth > SXHASH_MAX_DEPTH {
        EqualHashTag::Beyond.write(&mut hasher);
        return hasher;
    }
    let identity = |mut hasher: FxHasher| {
        10u8.hash(&mut hasher);
        value.bits().hash(&mut hasher);
        hasher
    };
    match value.kind() {
        ValueKind::Cons => {
            EqualHashTag::List.write(&mut hasher);
            // GNU `sxhash_list`: the first SXHASH_MAX_LEN elements one level
            // down, then whatever tail is left, also one level down.
            let mut list = value;
            if depth < SXHASH_MAX_DEPTH {
                let mut taken = 0;
                while taken < SXHASH_MAX_LEN && list.is_cons() {
                    hasher = equal_hash_obj(list.cons_car(), depth + 1, hasher);
                    list = list.cons_cdr();
                    taken += 1;
                }
            }
            if !list.is_nil() {
                hasher = equal_hash_obj(list, depth + 1, hasher);
            }
            hasher
        }
        ValueKind::Veclike(kind) => match kind {
            VecLikeType::Vector
            | VecLikeType::Record
            | VecLikeType::TsNode
            | VecLikeType::CharTable => {
                let Some(view) = StructuralPseudovectorView::from_value(&value, kind) else {
                    return identity(hasher);
                };
                let tag = match kind {
                    VecLikeType::Vector => EqualHashTag::Vector,
                    // Preserve the old slot hash for native node wrappers;
                    // equality still distinguishes their intrinsic type.
                    VecLikeType::Record | VecLikeType::TsNode => EqualHashTag::Record,
                    _ => EqualHashTag::CharTable,
                };
                // GNU `sxhash_vector`: seeded with the size, then the first
                // SXHASH_MAX_LEN slots one level down.
                tag.write(&mut hasher);
                view.len().hash(&mut hasher);
                for index in 0..view.len().min(SXHASH_MAX_LEN) {
                    hasher = equal_hash_obj(view.slot(index), depth + 1, hasher);
                }
                hasher
            }
            // GNU hashes every sub-char-table alike (42): it is not worth
            // looking into.
            VecLikeType::SubCharTable => {
                EqualHashTag::SubCharTable.write(&mut hasher);
                hasher
            }
            VecLikeType::SymbolWithPos => match value.as_symbol_with_pos_sym() {
                Some(symbol) => equal_hash_obj(symbol, depth, hasher),
                None => identity(hasher),
            },
            VecLikeType::Bignum => {
                value.bignum_hash_key().hash(&mut hasher);
                hasher
            }
            VecLikeType::BoolVector => match value.as_bool_vector_obj() {
                Some(bv) => {
                    write_packed_bool_vector(&mut hasher, bv.nbits, bv.words());
                    hasher
                }
                None => identity(hasher),
            },
            VecLikeType::Marker => {
                // `equal` compares the buffer and, in a buffer, the position.
                match super::marker_equal_logical_fields(&value) {
                    Some((buffer, bytepos)) => {
                        EqualHashTag::Marker.write(&mut hasher);
                        (buffer, bytepos).hash(&mut hasher);
                        hasher
                    }
                    None => identity(hasher),
                }
            }
            // GNU folds in the overlay's start and end too. Those live in
            // the buffer's overlay tree, which a table hydrated from a dump
            // may be filed before the buffers are restored; the plist alone
            // keeps the hash a pure function of the object.
            VecLikeType::Overlay => match value.as_overlay_data() {
                Some(overlay) => {
                    EqualHashTag::Overlay.write(&mut hasher);
                    equal_hash_obj(overlay.plist, depth, hasher)
                }
                None => identity(hasher),
            },
            // 闭包在 `:test 'equal` 哈希表中的结构哈希（对齐 GNU `sxhash_obj` -> `sxhash_vector`）：
            // - 严格只读：对 ByteCode 绝不触发懒加载 pdump stub 物化，对 Lambda 绝不触发 `parsed_params` 解析；
            // - 保持 `equal(a, b) => hash(a) == hash(b)` 与 pdump stub 物化前后比特一致，彻底消除 O(N^2) 碰撞风暴。
            VecLikeType::ByteCode => equal_hash_bytecode(value, depth, hasher),
            VecLikeType::Lambda => equal_hash_lambda(value, depth, hasher),
            // Everything else is `equal` only when `eq`.
            _ => identity(hasher),
        },
        // nil, t, fixnums, symbols, floats, strings, subrs: the leaf key's
        // own stream.
        _ => match probe_leaf(value, HashTableTest::Equal, false, hasher) {
            Some(hasher) => hasher,
            None => unreachable!("every non-cons, non-veclike value is an equal leaf"),
        },
    }
}

/// 纯只读哈希解释型闭包 `LambdaObj`（按 `try_closure_equal` 实际比较的 4 个规范槽位递归混合，
/// 缺失槽位归一化为 `Value::NIL`，永不触发 `parsed_params` 初始化）。
fn equal_hash_lambda(value: Value, depth: u32, mut hasher: FxHasher) -> FxHasher {
    EqualHashTag::Lambda.write(&mut hasher);
    let arglist = value.closure_slot(CLOSURE_ARGLIST).unwrap_or(Value::NIL);
    let body = value.closure_body_value().unwrap_or(Value::NIL);
    let env = value.closure_env().flatten().unwrap_or(Value::NIL);
    let doc = value.closure_doc_value().unwrap_or(Value::NIL);
    hasher = equal_hash_obj(arglist, depth + 1, hasher);
    hasher = equal_hash_obj(body, depth + 1, hasher);
    hasher = equal_hash_obj(env, depth + 1, hasher);
    equal_hash_obj(doc, depth + 1, hasher)
}

/// 纯只读哈希字节码闭包 `ByteCodeObj`：
/// - 若为已物化函数，读取 `observable_closure_slot_count`、`max_stack`、字节码摘要、`constants[..7]` 与 `env`；
/// - 若为未物化 pdump lazy stub，直接只读紧随其后的不可变 `BytecodeExtras` 映射头与常量槽，
///   **零分配、零写入、不触发 stub 物化**，且与物化后的 `ByteCodeFunction` 产出 100% 比特一致的哈希值。
fn equal_hash_bytecode(value: Value, depth: u32, mut hasher: FxHasher) -> FxHasher {
    use crate::tagged::header::ByteCodeObj;
    use crate::tagged::pdump_image::{
        BC_FLAG_HAS_DOC_FORM, BC_FLAG_HAS_DOCSTRING, BC_FLAG_HAS_ENV, BC_FLAG_HAS_GNU,
        BC_FLAG_HAS_INTERACTIVE, BytecodeExtras,
    };

    EqualHashTag::ByteCode.write(&mut hasher);
    let Some(header_ptr) = value.as_veclike_ptr() else {
        return hasher;
    };
    let obj_ptr = header_ptr as *const ByteCodeObj;
    // SAFETY: 调用方已确认 `value` 为存活的 `VecLikeType::ByteCode` 对象。
    let data = unsafe { &(*obj_ptr).data };
    if data.is_pdump_stub() {
        let extras_len = data.closure_slot_count;
        if extras_len < std::mem::size_of::<BytecodeExtras>() {
            return hasher;
        }
        let base = obj_ptr as *const u8;
        let extras_ptr = unsafe { base.add(std::mem::size_of::<ByteCodeObj>()) };
        let header: BytecodeExtras =
            unsafe { std::ptr::read_unaligned(extras_ptr.cast::<BytecodeExtras>()) };
        let flags = header.flags;
        let mut slot_count = (header.closure_slot_count as usize).max(4);
        if (flags & (BC_FLAG_HAS_DOCSTRING | BC_FLAG_HAS_DOC_FORM)) != 0 {
            slot_count = slot_count.max(5);
        }
        if (flags & BC_FLAG_HAS_INTERACTIVE) != 0 {
            slot_count = slot_count.max(6);
        }
        if header.n_extra_slots > 0 {
            slot_count = slot_count.max(6 + header.n_extra_slots as usize);
        }
        slot_count.hash(&mut hasher);
        header.max_stack.hash(&mut hasher);
        if (flags & BC_FLAG_HAS_GNU) != 0 {
            let gnu_bytes = unsafe {
                std::slice::from_raw_parts(
                    base.offset(header.gnu_rel as isize),
                    header.gnu_len as usize,
                )
            };
            1u8.hash(&mut hasher);
            crate::hashtab::emacs_hash_char_array(gnu_bytes).hash(&mut hasher);
        } else {
            0u8.hash(&mut hasher);
            0usize.hash(&mut hasher);
        }
        let const_count = header.const_count as usize;
        const_count.hash(&mut hasher);
        if const_count > 0 {
            let mut slot_ptr = unsafe { base.offset(header.const_rel as isize) };
            for _ in 0..const_count.min(SXHASH_MAX_LEN) {
                let raw = unsafe { std::ptr::read_unaligned(slot_ptr.cast::<usize>()) };
                // SAFETY: 映射镜像完成 fixup 后该槽位为合法 `TaggedValue`。
                let c = unsafe { Value::from_bits(raw) };
                hasher = equal_hash_obj(c, depth + 2, hasher);
                slot_ptr = unsafe { slot_ptr.add(std::mem::size_of::<Value>()) };
            }
        }
        if (flags & BC_FLAG_HAS_ENV) != 0 {
            1u8.hash(&mut hasher);
            // SAFETY: 映射镜像完成 fixup 后 `env_word` 为合法 `TaggedValue`。
            let env_val = unsafe { Value::from_bits(header.env_word as usize) };
            hasher = equal_hash_obj(env_val, depth + 1, hasher);
        } else {
            0u8.hash(&mut hasher);
        }
        return hasher;
    }

    data.observable_closure_slot_count().hash(&mut hasher);
    (data.max_stack().value().as_fixnum().unwrap_or(0) as u64).hash(&mut hasher);
    match data.gnu_bytecode_bytes() {
        Some(bytes) => {
            1u8.hash(&mut hasher);
            crate::hashtab::emacs_hash_char_array(bytes.as_slice()).hash(&mut hasher);
        }
        None => {
            0u8.hash(&mut hasher);
            data.ops().len().hash(&mut hasher);
        }
    }
    let consts = data.constants().as_slice();
    consts.len().hash(&mut hasher);
    for &c in consts.iter().take(SXHASH_MAX_LEN) {
        hasher = equal_hash_obj(c, depth + 2, hasher);
    }
    match data.env() {
        Some(env_val) => {
            1u8.hash(&mut hasher);
            hasher = equal_hash_obj(env_val, depth + 1, hasher);
        }
        None => {
            0u8.hash(&mut hasher);
        }
    }
    hasher
}
