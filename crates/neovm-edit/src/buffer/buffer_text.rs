//! Buffer text storage.
//!
//! GNU Emacs separates per-buffer metadata from the underlying text object.
//! `BufferText` is the first local seam toward that design. It owns the
//! Lisp-visible text semantics while the concrete byte storage backend remains
//! hidden behind a private enum.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::{Rc, Weak};

use neovm_value::value::Value;
use neovm_value::value::prop_dict::PropDict;
use neovm_value::value::prop_tree::{PersistentPropTree, PropRun, TextPropsSnapshot};

#[cfg(any(test, feature = "test-support"))]
use super::buffer::Buffer;
use super::buffer::{BufferId, InsertionType};

/// A prepared interval table belongs to the calling Lisp mutator. Scratch
/// roots keep new plists alive through undo allocation until publication.
#[derive(Debug)]
#[must_use = "publish the prepared properties or abandon the edit before changing storage"]
pub(in crate::buffer) struct PreparedCasingProperties {
    state: PreparedCasingPropertyState,
    mutator: std::marker::PhantomData<*const ()>,
}

/// A detached table and its calling mutator's scratch roots are owned together.
/// Publication or abandonment drops the guard only after the table is consumed.
#[derive(Debug)]
enum PreparedCasingPropertyState {
    Unneeded,
    Inherit {
        replacement: TextPropertyTable,
        roots: crate::buffer::text_props::CasingPropertyRoots,
    },
}

/// What ends a line when lines are counted (GNU `display_count_lines`,
/// src/xdisp.c).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LineEnd {
    /// `\n` alone.
    Newline,
    /// `\n` or `\r`: `selective-display` is non-nil and not an integer, so a
    /// `\r` hides the rest of its line and counts as a line end.
    NewlineOrCarriageReturn,
}
use super::marker_data::{marker_data_anchor, set_marker_data_anchor};
use super::marker_table::{MarkerEntry, MarkerTable};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use super::position::{
    CharLen, CharPos0, CharRange, EmacsByteLen, EmacsBytePos, EmacsByteRange, TextPositionAnchor,
};
use super::syntax_cache::{Invalidation, SyntaxCacheState};
use super::text::{
    BufferTextBackendKind, BufferTextBytesSnapshot, GAP_BYTES_DFL, GAP_BYTES_MIN, GapCompatState,
    ImplementedBufferTextBackendKind, Rope, RopeByteReader, RopeLeafCache, SharedRopeSnapshot,
    TextEditRange, TextExtent, TextInsertion, TextMetrics, TextReplacement,
};
use super::wal::{
    BufferChange, DisplayVarMask, Lsn, OvlDomainMask, OwnedWalSlice, PropDomainMask, RingWal,
    WalSlice,
};
use super::text_props::{
    ObjectIntervalPlistRun, ObjectIntervalRun, PropertyInterval, TextPropertyTable,
};

#[cfg(any(test, feature = "test-support"))]
static CHAR_POS_TO_EMACS_BYTE_POS_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(any(test, feature = "test-support"))]
pub(crate) fn reset_char_pos_to_emacs_byte_pos_call_count() {
    CHAR_POS_TO_EMACS_BYTE_POS_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn char_pos_to_emacs_byte_pos_call_count() -> usize {
    CHAR_POS_TO_EMACS_BYTE_POS_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// Bytes copied out of buffer text on the current thread by
    /// [`BufferText::text_emacs_byte_range`] and
    /// [`BufferText::copy_emacs_byte_range_to`]: lets a test prove a reader
    /// scans in place instead of copying, without interference from parallel
    /// tests on other threads.
    static TEXT_BYTES_COPIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn text_bytes_copied() -> usize {
    TEXT_BYTES_COPIED.with(std::cell::Cell::get)
}

#[cfg(test)]
thread_local! {
    /// Nodes examined by explicit marker unlink walks on this test thread.
    /// Excludes edit adjustment and conversion scans; absent from release builds.
    static MARKER_UNLINK_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn marker_unlink_visit_count() -> usize {
    MARKER_UNLINK_VISITS.with(std::cell::Cell::get)
}

/// Last successful char↔byte conversion. Reused on a subsequent query if the
/// buffer text has not changed since the entry was stored. Mirrors GNU
/// `marker.c:202-203` but uses a `BufferText` content epoch rather than
/// `chars_modiff`, so direct `BufferText` tests and non-buffer callers get the
/// same invalidation semantics as full `insdel.rs` edits.
/// One memoized syntax-prop-free run (see
/// `syntax_prop_free_run_end_at_char_pos`). `epoch == 0` never matches a live
/// buffer epoch, so the default entry is inert.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VerifiedFontifiedSpan {
    content_epoch: u64,
    props_mutation_tick: u64,
    start: usize,
    end: usize,
}

#[derive(Clone, Copy, Default)]
struct SyntaxRunMemoEntry {
    epoch: u64,
    tick: u64,
    start: CharPos0,
    end: CharPos0,
}

/// Byte-coordinate twin of [`SyntaxRunMemoEntry`], carrying the RESOLVED
/// `syntax-table` value for the run so the byte-addressed scanners' refill
/// needs no byte<->char conversions and no interval lookup on a hit. Live
/// entries (matching `(epoch, tick)`) are traced as GC roots by
/// `BufferText::trace_text_prop_roots_with` and only populated when the
/// buffer resolves syntax properties directly without `category` / alias /
/// default fallbacks.
#[derive(Clone, Copy, Default)]
struct SyntaxByteRunMemoEntry {
    epoch: u64,
    tick: u64,
    start: u64,
    end: u64,
    value: Option<Value>,
}

/// Char-coordinate twin of [`SyntaxByteRunMemoEntry`], for the char-indexed
/// parse loop's `SyntaxPropRange`: a hit hands the resolved run to a fresh
/// scan with no interval descent and no coalescing walk. Same GC-rooting and
/// direct-property memoization contract as [`SyntaxByteRunMemoEntry`].
#[derive(Clone, Copy, Default)]
struct SyntaxCharRunMemoEntry {
    epoch: u64,
    tick: u64,
    start: u64,
    end: u64,
    value: Option<Value>,
}

#[cfg(not(any(test, feature = "test-support")))]
struct BufferTextStorage {
    metrics: TextMetrics,
    /// 直接内联的 Chunked B+ Rope 文本树（16 字节值类型，内置 `Arc` 路径复制 CoW）。
    rope: Rope,
    /// 统一 64 槽有界环形 CDC 变更日志（供 Layout / 搜索 / 语法等下游 MV 消费）。
    wal: RingWal,
    /// 单叶热游标与字符锚点缓存（任意写入前经 `rope_mut()` 自动清空）。
    leaf_cache: RopeLeafCache,
    content_epoch: u64,
    /// 轻量 16 字节虚拟 Gap 状态，仅为 GNU `gap-position` / `gap-size` 兼容而维护。
    virtual_gap: GapCompatState,
    modified_tick: i64,
    chars_modified_tick: i64,
    unchanged_modified: i64,
    props_modified_tick: i64,
    beg_unchanged: i64,
    end_unchanged: i64,
    prop_beg_unchanged: i64,
    save_modified_tick: i64,
    /// 独立于 `RopeNode` 的文本属性区间表：写属性不触发文本叶 CoW，不推进 `chars_modified_tick`。
    text_props: Rc<TextPropertyTable>,
    /// 按 `eq` + 保序去重的列存属性字典（按需同步快照时构建，正常编辑零开销）。
    prop_dict: PropDict,
    /// 持久化相对长度属性 SumTree（按需物化并按 `(content_epoch, mutation_tick)` 缓存，O(1) 切跨线程快照）。
    prop_tree: PersistentPropTree,
    /// `prop_tree` 最近一次与 `text_props` 同步时的 `(content_epoch, text_props.mutation_tick())`。
    prop_tree_synced_key: Option<(u64, u64)>,
    /// 侵入式 per-buffer marker 链表头（对齐 GNU `buffer->own_text.markers`，兼作 GC 弱链入口）。
    markers_head: *mut neovm_value::tagged::header::MarkerObj,
    /// 两级自适应 Marker 空间索引（`M <= 32` 紧凑小表 / `M > 32` 32 叉双坐标 Shift B+ 树）。
    marker_table: MarkerTable,
    /// 指向本存储的所有 `BufferId`（含 indirect buffer，用于 TLS 懒同步注册）。
    marker_owner_bufs: SmallVec<[BufferId; 2]>,
    /// 本存储当前是否已向全局 `PENDING_LAZY_MARKER_TABLES` 计入 1 笔挂起懒偏移。
    marker_lazy_registered: bool,
    syntax_run_memo: RefCell<[SyntaxRunMemoEntry; 4]>,
    syntax_run_memo_cursor: Cell<usize>,
    verified_fontified_span: Cell<VerifiedFontifiedSpan>,
    syntax_byte_run_memo: RefCell<[SyntaxByteRunMemoEntry; 4]>,
    syntax_byte_run_memo_cursor: Cell<usize>,
    syntax_char_run_memo: RefCell<[SyntaxCharRunMemoEntry; 4]>,
    syntax_char_run_memo_cursor: Cell<usize>,
    syntax_safe_positions: RefCell<SyntaxSafePositions>,
    syntax_cache: SyntaxCacheState,
    syntax_parse_body: RefCell<Option<Box<dyn std::any::Any>>>,
    #[cfg(debug_assertions)]
    syntax_parse_body_taken: Cell<bool>,
    mode_line_clipped: HashSet<BufferId>,
}
#[cfg(any(test, feature = "test-support"))]
pub struct BufferTextStorage {
    metrics: TextMetrics,
    /// 直接内联的 Chunked B+ Rope 文本树（16 字节值类型，内置 `Arc` 路径复制 CoW）。
    rope: Rope,
    /// 统一 64 槽有界环形 CDC 变更日志（供 Layout / 搜索 / 语法等下游 MV 消费）。
    wal: RingWal,
    /// 单叶热游标与字符锚点缓存（任意写入前经 `rope_mut()` 自动清空）。
    leaf_cache: RopeLeafCache,
    pub(crate) content_epoch: u64,
    /// 轻量 16 字节虚拟 Gap 状态，仅为 GNU `gap-position` / `gap-size` 兼容而维护。
    virtual_gap: GapCompatState,
    modified_tick: i64,
    chars_modified_tick: i64,
    unchanged_modified: i64,
    props_modified_tick: i64,
    beg_unchanged: i64,
    end_unchanged: i64,
    prop_beg_unchanged: i64,
    save_modified_tick: i64,
    /// 独立于 `RopeNode` 的文本属性区间表：写属性不触发文本叶 CoW，不推进 `chars_modified_tick`。
    text_props: Rc<TextPropertyTable>,
    /// 按 `eq` + 保序去重的列存属性字典（按需同步快照时构建，正常编辑零开销）。
    prop_dict: PropDict,
    /// 持久化相对长度属性 SumTree（按需物化并按 `(content_epoch, mutation_tick)` 缓存，O(1) 切跨线程快照）。
    prop_tree: PersistentPropTree,
    /// `prop_tree` 最近一次与 `text_props` 同步时的 `(content_epoch, text_props.mutation_tick())`。
    prop_tree_synced_key: Option<(u64, u64)>,
    /// 侵入式 per-buffer marker 链表头（对齐 GNU `buffer->own_text.markers`，兼作 GC 弱链入口）。
    markers_head: *mut neovm_value::tagged::header::MarkerObj,
    /// 两级自适应 Marker 空间索引（`M <= 32` 紧凑小表 / `M > 32` 32 叉双坐标 Shift B+ 树）。
    marker_table: MarkerTable,
    /// 指向本存储的所有 `BufferId`（含 indirect buffer，用于 TLS 懒同步注册）。
    marker_owner_bufs: SmallVec<[BufferId; 2]>,
    /// 本存储当前是否已向全局 `PENDING_LAZY_MARKER_TABLES` 计入 1 笔挂起懒偏移。
    marker_lazy_registered: bool,
    syntax_run_memo: RefCell<[SyntaxRunMemoEntry; 4]>,
    syntax_run_memo_cursor: Cell<usize>,
    verified_fontified_span: Cell<VerifiedFontifiedSpan>,
    syntax_byte_run_memo: RefCell<[SyntaxByteRunMemoEntry; 4]>,
    syntax_byte_run_memo_cursor: Cell<usize>,
    syntax_char_run_memo: RefCell<[SyntaxCharRunMemoEntry; 4]>,
    syntax_char_run_memo_cursor: Cell<usize>,
    syntax_safe_positions: RefCell<SyntaxSafePositions>,
    syntax_cache: SyntaxCacheState,
    syntax_parse_body: RefCell<Option<Box<dyn std::any::Any>>>,
    #[cfg(debug_assertions)]
    syntax_parse_body_taken: Cell<bool>,
    mode_line_clipped: HashSet<BufferId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct SyntaxSafeKey {
    pub(crate) content_epoch: u64,
    pub(crate) syntax_prop_tick: u64,
    pub(crate) begv: usize,
    pub(crate) table_bits: usize,
    pub(crate) char_table_tick: u64,
    pub(crate) honor_props: bool,
    pub(crate) escape_quotes_ender: bool,
}

/// Char positions (ascending) where a forward parse from BEGV, with no stop
/// conditions, was about to scan a character outside every comment and
/// string. A fresh parse started at such a position computes the same
/// comment/string state at every later position as the parse from BEGV did,
/// so `back_comment`'s lossage re-parse can start at the nearest one instead
/// of at BEGV. Recorded and consumed only in `syntax::back_comment_reparse`.
#[derive(Clone, Debug, Default)]
#[doc(hidden)]
pub struct SyntaxSafePositions {
    pub(crate) key: Option<SyntaxSafeKey>,
    pub(crate) points: Vec<usize>,
}

impl BufferTextStorage {
    /// 获取可变 `Rope` 前先清空单叶缓存，保证原地微 gap 写入时热叶子 `Arc::strong_count == 1` 且无脏锚点。
    #[inline(always)]
    fn rope_mut(&mut self) -> &mut Rope {
        self.leaf_cache.clear();
        &mut self.rope
    }

    /// 按需单趟 $O(K)$ 同步持久化属性树与列存字典：
    /// 仅在 `persistent_props_snapshot()` / `first_unfontified_char_pos()` / `all_fontified()`
    /// 实际被调用且 `(content_epoch, mutation_tick)` 失配时触发，正常 Elisp 编辑路径零成本且自动清理失效字典根。
    fn ensure_prop_tree_synced(&mut self) {
        let cur_key = (self.content_epoch, self.text_props.mutation_tick());
        if self.prop_tree_synced_key == Some(cur_key) {
            return;
        }
        if self.text_props.is_empty() {
            if self.prop_tree.total_chars() > 0 {
                self.prop_tree.clear();
            }
            if self.prop_dict.unique_len() > 0 {
                self.prop_dict = PropDict::new();
            }
            self.prop_tree_synced_key = Some(cur_key);
            return;
        }
        let total = self.metrics.char_len().get();
        let mut dict = PropDict::new();
        let mut runs: Vec<PropRun> = Vec::new();
        let mut cursor = 0usize;
        if total > 0 {
            let range = CharRange::new(CharPos0::ZERO, CharPos0::new(total));
            let _ = self
                .text_props
                .try_for_each_interval_in_char_range::<std::convert::Infallible>(range, |r, pairs| {
                    let s = r.start().get().min(total);
                    let e = r.end().get().min(total);
                    if s > cursor {
                        runs.push(PropRun::empty((s - cursor) as u32));
                        cursor = s;
                    }
                    if e > cursor {
                        let len = (e - cursor) as u32;
                        if pairs.is_empty() {
                            runs.push(PropRun::empty(len));
                        } else {
                            let id = dict.intern_pairs(pairs);
                            let style = dict.style_of(id);
                            runs.push(PropRun::with_dict(len, id, style));
                        }
                        cursor = e;
                    }
                    Ok(())
                });
            if cursor < total {
                runs.push(PropRun::empty((total - cursor) as u32));
            }
        }
        self.prop_dict = dict;
        self.prop_tree = PersistentPropTree::from_runs_bulk(runs);
        self.prop_tree_synced_key = Some(cur_key);
    }

    #[inline]
    fn gap_compat_state(&self) -> GapCompatState {
        self.virtual_gap
    }

    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    /// Copied content epoch (VIS read arm, lead #1052).  The field is
    /// `pub(crate)` in every arm; this getter is the only cross-crate route.
    pub(crate) fn content_epoch_for_test(&self) -> u64 {
        self.content_epoch
    }
}

#[cfg(test)]
fn emacs_multibyte_candidate_len(lead: u8) -> usize {
    if lead < 0x80 || (0x80..0xC0).contains(&lead) {
        1
    } else if lead < 0xE0 {
        2
    } else if lead < 0xF0 {
        3
    } else if lead < 0xF8 {
        4
    } else if lead == 0xF8 {
        neovm_value::emacs_char::MAX_MULTIBYTE_LENGTH
    } else {
        1
    }
}

#[cfg(test)]
fn multibyte_chunk_contains_char_code(chunk: &[u8], code: u32, carry: &mut Vec<u8>) -> bool {
    let mut pos = 0;
    if !carry.is_empty() {
        let expected = emacs_multibyte_candidate_len(carry[0]);
        let take = expected.saturating_sub(carry.len()).min(chunk.len());
        carry.extend_from_slice(&chunk[..take]);
        pos += take;
        if carry.len() < expected {
            return false;
        }

        let (decoded, len) = neovm_value::emacs_char::string_char(carry);
        if decoded.code() == code {
            return true;
        }
        if len < carry.len() {
            let remaining = carry[len..].to_vec();
            carry.clear();
            if multibyte_chunk_contains_char_code(&remaining, code, carry) {
                return true;
            }
            if !carry.is_empty() {
                if multibyte_chunk_contains_char_code(&chunk[pos..], code, carry) {
                    return true;
                }
                return false;
            }
        } else {
            carry.clear();
        }
    }

    while pos < chunk.len() {
        let expected = emacs_multibyte_candidate_len(chunk[pos]);
        let available = chunk.len() - pos;
        if available < expected {
            carry.extend_from_slice(&chunk[pos..]);
            return false;
        }

        let (decoded, len) = neovm_value::emacs_char::string_char(&chunk[pos..pos + expected]);
        if decoded.code() == code {
            return true;
        }
        pos += len;
    }
    false
}

impl Drop for BufferTextStorage {
    fn drop(&mut self) {
        if self.marker_lazy_registered {
            unregister_lazy_marker_storage(&self.marker_owner_bufs);
            neovm_value::marker_lazy_tables_dec();
            self.marker_lazy_registered = false;
        }
    }
}

thread_local! {
    /// 仅记录当前持有挂起 `lazy_shift` 的极少数重度 Buffer（普通场景下表为空）。
    static PENDING_LAZY_TABLES: RefCell<FxHashMap<BufferId, Weak<RefCell<BufferTextStorage>>>> =
        RefCell::new(FxHashMap::default());
}

fn register_lazy_marker_storage(
    buf_ids: &[BufferId],
    weak: &Weak<RefCell<BufferTextStorage>>,
) {
    neovm_value::install_marker_lazy_sync_hook(sync_marker_for_buffer_tls);
    PENDING_LAZY_TABLES.with(|map| {
        let mut m = map.borrow_mut();
        for &id in buf_ids {
            m.insert(id, Weak::clone(weak));
        }
    });
}

fn unregister_lazy_marker_storage(buf_ids: &[BufferId]) {
    PENDING_LAZY_TABLES.with(|map| {
        let mut m = map.borrow_mut();
        for &id in buf_ids {
            m.remove(&id);
        }
    });
}

fn sync_marker_for_buffer_tls(
    buf_id: BufferId,
    marker_ptr: *mut neovm_value::tagged::header::MarkerObj,
) {
    let weak = PENDING_LAZY_TABLES.with(|map| map.borrow().get(&buf_id).cloned());
    let Some(weak) = weak else {
        return;
    };
    let Some(rc) = weak.upgrade() else {
        PENDING_LAZY_TABLES.with(|map| {
            map.borrow_mut().remove(&buf_id);
        });
        return;
    };
    if let Ok(storage) = rc.try_borrow()
        && storage.marker_table.has_pending_lazy()
    {
        unsafe {
            let _ = storage.marker_table.sync_one_marker(marker_ptr);
        }
    }
}

impl Clone for BufferTextStorage {
    fn clone(&self) -> Self {
        Self {
            metrics: self.metrics,
            // Rope::clone 为 O(1) 根 Arc 引用计数递增，后续写入按路径 CoW 复制。
            rope: self.rope.clone(),
            wal: RingWal::new(),
            leaf_cache: RopeLeafCache::default(),
            content_epoch: self.content_epoch,
            virtual_gap: self.virtual_gap,
            modified_tick: self.modified_tick,
            chars_modified_tick: self.chars_modified_tick,
            unchanged_modified: self.unchanged_modified,
            props_modified_tick: self.props_modified_tick,
            beg_unchanged: self.beg_unchanged,
            end_unchanged: self.end_unchanged,
            prop_beg_unchanged: self.prop_beg_unchanged,
            save_modified_tick: self.save_modified_tick,
            text_props: Rc::clone(&self.text_props),
            prop_dict: PropDict::new(),
            prop_tree: PersistentPropTree::new(),
            prop_tree_synced_key: None,
            markers_head: std::ptr::null_mut(),
            marker_table: MarkerTable::new(),
            marker_owner_bufs: SmallVec::new(),
            marker_lazy_registered: false,
            syntax_run_memo: self.syntax_run_memo.clone(),
            syntax_run_memo_cursor: self.syntax_run_memo_cursor.clone(),
            verified_fontified_span: Cell::new(VerifiedFontifiedSpan::default()),
            syntax_byte_run_memo: RefCell::new([SyntaxByteRunMemoEntry::default(); 4]),
            syntax_byte_run_memo_cursor: Cell::new(0),
            syntax_char_run_memo: RefCell::new([SyntaxCharRunMemoEntry::default(); 4]),
            syntax_char_run_memo_cursor: Cell::new(0),
            syntax_safe_positions: RefCell::new(SyntaxSafePositions::default()),
            syntax_cache: SyntaxCacheState::fresh(),
            syntax_parse_body: RefCell::new(None),
            #[cfg(debug_assertions)]
            syntax_parse_body_taken: Cell::new(false),
            mode_line_clipped: self.mode_line_clipped.clone(),
        }
    }
}

#[cfg(not(any(test, feature = "test-support")))]
mod source_authority;
#[cfg(any(test, feature = "test-support"))]
pub mod source_authority;
pub use source_authority::{BufferSourceAuthority, BufferSourceReadLease};

#[cfg(not(any(test, feature = "test-support")))]
pub struct BufferText {
    storage: Rc<RefCell<BufferTextStorage>>,
}
#[cfg(any(test, feature = "test-support"))]
pub struct BufferText {
    storage: Rc<RefCell<BufferTextStorage>>,
}

#[cfg(any(test, feature = "test-support"))]
impl Buffer {
    /// Scoped read of the live text storage through the buffer (VIS read
    /// arm, lead #1052).  The `text` field is `pub(crate)` in every arm and
    /// the borrow cannot escape `observe`, so the storage's
    /// interior-mutability fields stay behind the existing
    /// `with_storage_observe` fence.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn with_text_storage_observe_for_test<R>(
        &self,
        observe: impl FnOnce(&BufferTextStorage) -> R,
    ) -> R {
        self.text.with_storage_observe(observe)
    }
}

#[cfg(any(test, feature = "test-support"))]
impl BufferText {
    /// Observe the live text storage in a read-only, scoped borrow.
    ///
    /// The `RefCell` carrier and every interior-mutability field of the
    /// storage stay private in both cfg arms, so this view exposes no
    /// `borrow_mut` route: the borrow is scoped to `observe`, the reference
    /// cannot escape the call, and the only cross-crate read of the storage
    /// is the copy getter `BufferTextStorage::content_epoch_for_test`.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn with_storage_observe<R>(
        &self,
        observe: impl FnOnce(&BufferTextStorage) -> R,
    ) -> R {
        observe(&self.storage.borrow())
    }

}

impl Clone for BufferText {
    fn clone(&self) -> Self {
        let storage = self.storage.borrow().clone();
        Self {
            storage: Rc::new(RefCell::new(storage)),
        }
    }
}

impl Default for BufferText {
    fn default() -> Self {
        Self::new()
    }
}

/// Clears the per-storage taken witness when a syntax-parse body take
/// returns or unwinds. The guard does not hold the storage borrow, so the
/// callback can re-borrow. Debug-only, same as the flag.
#[cfg(debug_assertions)]
struct SyntaxParseBodyTakenGuard<'a> {
    storage: &'a RefCell<BufferTextStorage>,
    /// Set only after this take has claimed the flag. A nested take panics
    /// before claiming, so its guard must not clear the outer take's flag.
    armed: bool,
}

#[cfg(debug_assertions)]
impl Drop for SyntaxParseBodyTakenGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.storage.borrow().syntax_parse_body_taken.set(false);
        }
    }
}

impl BufferText {
    fn gap_compat_at_text_end(metrics: TextMetrics, byte_len: EmacsByteLen) -> GapCompatState {
        GapCompatState::new(metrics.char_end(), byte_len)
    }

    fn from_rope(rope: Rope) -> Self {
        let metrics = rope.metrics();
        let virtual_gap = Self::gap_compat_at_text_end(metrics, EmacsByteLen::new(GAP_BYTES_MIN));
        Self {
            storage: Rc::new(RefCell::new(BufferTextStorage {
                metrics,
                rope,
                wal: RingWal::new(),
                leaf_cache: RopeLeafCache::default(),
                content_epoch: 1,
                virtual_gap,
                modified_tick: 1,
                chars_modified_tick: 1,
                unchanged_modified: 1,
                props_modified_tick: 1,
                beg_unchanged: i64::MAX,
                end_unchanged: i64::MAX,
                prop_beg_unchanged: i64::MAX,
                save_modified_tick: 1,
                text_props: Rc::new(TextPropertyTable::new()),
                prop_dict: PropDict::new(),
                prop_tree: PersistentPropTree::new(),
                prop_tree_synced_key: None,
                markers_head: std::ptr::null_mut(),
            marker_table: MarkerTable::new(),
            marker_owner_bufs: SmallVec::new(),
            marker_lazy_registered: false,
                syntax_run_memo: RefCell::new([SyntaxRunMemoEntry::default(); 4]),
                syntax_run_memo_cursor: Cell::new(0),
                verified_fontified_span: Cell::new(VerifiedFontifiedSpan::default()),
                syntax_byte_run_memo: RefCell::new([SyntaxByteRunMemoEntry::default(); 4]),
                syntax_byte_run_memo_cursor: Cell::new(0),
                syntax_char_run_memo: RefCell::new([SyntaxCharRunMemoEntry::default(); 4]),
                syntax_char_run_memo_cursor: Cell::new(0),
                syntax_safe_positions: RefCell::new(SyntaxSafePositions::default()),
                syntax_cache: SyntaxCacheState::fresh(),
                syntax_parse_body: RefCell::new(None),
                #[cfg(debug_assertions)]
                syntax_parse_body_taken: Cell::new(false),
                mode_line_clipped: HashSet::new(),
            })),
        }
    }

    fn refresh_metrics(storage: &mut BufferTextStorage) {
        storage.metrics = storage.rope.metrics();
    }

    fn finish_content_mutation(storage: &mut BufferTextStorage) {
        Self::refresh_metrics(storage);
        storage.content_epoch = storage.content_epoch.wrapping_add(1).max(1);
        Self::invalidate_syntax_run_memos(storage);
        storage.syntax_cache.clear();
    }

    fn finish_content_mutation_at(storage: &mut BufferTextStorage, edit_at_byte: EmacsBytePos) {
        Self::refresh_metrics(storage);
        storage.content_epoch = storage.content_epoch.wrapping_add(1).max(1);
        storage.syntax_cache.note_edit(edit_at_byte.get());
        Self::invalidate_syntax_run_memos(storage);
    }

    fn virtual_gap_consume_bytes(storage: &mut BufferTextStorage, bytes: EmacsByteLen) {
        let bytes = bytes.get();
        let mut size = storage.virtual_gap.byte_len().get();
        if size < bytes {
            let need = bytes - size;
            size += need.saturating_add(GAP_BYTES_DFL);
        }
        storage.virtual_gap = storage
            .virtual_gap
            .with_byte_len(EmacsByteLen::new(size.saturating_sub(bytes)));
    }

    fn note_virtual_gap_insert(
        storage: &mut BufferTextStorage,
        pos: EmacsBytePos,
        extent: TextExtent,
    ) {
        let start_char = storage
            .leaf_cache
            .emacs_byte_pos_to_char_pos(&storage.rope, pos);
        storage.virtual_gap = storage
            .virtual_gap
            .with_pos(start_char.add_len(extent.chars()));
        Self::virtual_gap_consume_bytes(storage, extent.emacs_bytes());
    }

    fn note_virtual_gap_delete(storage: &mut BufferTextStorage, range: TextEditRange) {
        storage.virtual_gap = GapCompatState::new(
            range.char_start(),
            storage.virtual_gap.byte_len().add_len(range.byte_len()),
        );
    }

    fn note_virtual_gap_replace(storage: &mut BufferTextStorage, replacement: TextReplacement) {
        let char_start = replacement.old_range().char_start();
        storage.virtual_gap = GapCompatState::new(
            char_start.add_len(replacement.new_extent().chars()),
            storage
                .virtual_gap
                .byte_len()
                .add_len(replacement.old_range().byte_len()),
        );
        Self::virtual_gap_consume_bytes(storage, replacement.new_extent().emacs_bytes());
    }

    fn note_virtual_gap_same_len_replace(
        storage: &mut BufferTextStorage,
        replacement: TextReplacement,
        bytes: &[u8],
    ) {
        let old_range = replacement.old_range();
        let gap_byte = storage
            .leaf_cache
            .char_pos_to_emacs_byte_pos(&storage.rope, storage.virtual_gap.pos());
        let before_gap_len = if old_range.byte_start() < gap_byte {
            old_range
                .byte_end()
                .min(gap_byte)
                .saturating_offset_from(old_range.byte_start())
        } else {
            EmacsByteLen::ZERO
        };
        if before_gap_len.is_empty() {
            return;
        }

        let split_char = if before_gap_len == old_range.byte_len() {
            old_range.char_end()
        } else {
            storage.leaf_cache.emacs_byte_pos_to_char_pos(
                &storage.rope,
                old_range.byte_start().add_len(before_gap_len),
            )
        };
        let old_before_chars = split_char.saturating_offset_from(old_range.char_start());
        let new_before_chars = TextExtent::from_emacs_bytes(
            &bytes[..before_gap_len.get()],
            storage.rope.is_multibyte(),
        )
        .chars();
        if old_before_chars != new_before_chars {
            let delta = new_before_chars.get() as isize - old_before_chars.get() as isize;
            let pos = storage.virtual_gap.pos().get().saturating_add_signed(delta);
            storage.virtual_gap = storage.virtual_gap.with_pos(CharPos0::new(pos));
        }
    }

    fn invalidate_syntax_run_memos(storage: &mut BufferTextStorage) {
        *storage.syntax_run_memo.borrow_mut() = [SyntaxRunMemoEntry::default(); 4];
        *storage.syntax_byte_run_memo.borrow_mut() = [SyntaxByteRunMemoEntry::default(); 4];
        *storage.syntax_char_run_memo.borrow_mut() = [SyntaxCharRunMemoEntry::default(); 4];
    }

    pub(crate) fn byte_range_to_char_range(&self, range: EmacsByteRange) -> CharRange {
        // Route through the anchored conversion (pos cache + stride anchors +
        // marker chain + CONSIDER interpolation), NOT the raw backend: the
        // backend path re-scans from its own sparse {0, gap, end} anchors,
        // and this helper sits under every byte-addressed text-property
        // query and the text-property writers.
        CharRange::new(
            self.emacs_byte_pos_to_char_pos(range.start()),
            self.emacs_byte_pos_to_char_pos(range.end()),
        )
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn edit_range_for_emacs_byte_range(
        &self,
        byte_range: EmacsByteRange,
    ) -> TextEditRange {
        let char_range = self.byte_range_to_char_range(byte_range);
        TextEditRange::from_start_end(
            TextPositionAnchor::new(char_range.start(), byte_range.start()),
            TextPositionAnchor::new(char_range.end(), byte_range.end()),
        )
    }

    pub(crate) fn edit_range_for_char_range(&self, char_range: CharRange) -> TextEditRange {
        let byte_range = EmacsByteRange::new(
            self.char_pos_to_emacs_byte_pos(char_range.start()),
            self.char_pos_to_emacs_byte_pos(char_range.end()),
        );
        TextEditRange::from_start_end(
            TextPositionAnchor::new(char_range.start(), byte_range.start()),
            TextPositionAnchor::new(char_range.end(), byte_range.end()),
        )
    }

    pub(crate) fn edit_range_at_emacs_byte_pos(&self, byte_pos: EmacsBytePos) -> TextEditRange {
        let char_pos = self.emacs_byte_pos_to_char_pos(byte_pos);
        TextEditRange::empty_at(byte_pos, char_pos)
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    pub(crate) fn insertion_at_emacs_byte_pos(
        &self,
        byte_pos: EmacsBytePos,
        extent: TextExtent,
    ) -> TextInsertion {
        TextInsertion::at_anchor(
            TextPositionAnchor::new(self.emacs_byte_pos_to_char_pos(byte_pos), byte_pos),
            extent,
        )
    }

    pub fn new() -> Self {
        Self::from_rope(Rope::new())
    }

    #[cfg(test)]
    pub(crate) fn try_new_with_backend_kind(
        kind: BufferTextBackendKind,
    ) -> Result<Self, BufferTextBackendKind> {
        let _ = ImplementedBufferTextBackendKind::try_from(kind)?;
        Ok(Self::new())
    }

    pub(crate) fn new_with_backend_kind(_kind: ImplementedBufferTextBackendKind) -> Self {
        Self::new()
    }

    pub fn from_str(text: &str) -> Self {
        Self::from_rope(Rope::from_str(text))
    }

    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn try_from_str_with_backend_kind(
        text: &str,
        kind: BufferTextBackendKind,
    ) -> Result<Self, BufferTextBackendKind> {
        let _ = ImplementedBufferTextBackendKind::try_from(kind)?;
        Ok(Self::from_str(text))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn from_str_with_backend_kind(
        text: &str,
        _kind: ImplementedBufferTextBackendKind,
    ) -> Self {
        Self::from_str(text)
    }

    pub fn from_lisp_string(text: &neovm_value::heap_types::LispString) -> Self {
        Self::from_rope(Rope::from_emacs_bytes(text.as_bytes(), text.is_multibyte()))
    }

    pub(crate) fn from_lisp_string_with_backend_kind(
        text: &neovm_value::heap_types::LispString,
        _kind: ImplementedBufferTextBackendKind,
    ) -> Self {
        Self::from_lisp_string(text)
    }

    pub fn backend_kind(&self) -> BufferTextBackendKind {
        BufferTextBackendKind::Rope
    }

    /// `O(1)` 拍取跨线程 `Send + Sync` 的不可变 Chunked B+ Rope 快照（零字节拷贝）。
    #[inline]
    pub fn shared_rope_snapshot(&self) -> SharedRopeSnapshot {
        self.storage.borrow().rope.shared_snapshot()
    }

    /// 构造覆盖 `[range.start(), range.end())` 的零拷贝流式字节读取器（脱离 `&Buffer` 借用）。
    #[inline]
    pub fn byte_reader(&self, range: EmacsByteRange) -> RopeByteReader {
        self.shared_rope_snapshot()
            .byte_reader(range.start().get(), range.end().get())
    }

    /// 提取轻量化不可变 [`super::buffer::BufferTextSnapshot`] 所需的只读句柄（`O(1)`、零堆分配）。
    #[inline]
    pub(crate) fn snapshot_parts(&self) -> (Rope, Rc<TextPropertyTable>) {
        let storage = self.storage.borrow();
        (storage.rope.clone(), Rc::clone(&storage.text_props))
    }

    pub(crate) fn implemented_backend_kind(&self) -> ImplementedBufferTextBackendKind {
        ImplementedBufferTextBackendKind::ROPE
    }

    #[cfg(test)]
    pub(crate) fn try_convert_backend_kind(
        &self,
        kind: BufferTextBackendKind,
    ) -> Result<(), BufferTextBackendKind> {
        let _ = ImplementedBufferTextBackendKind::try_from(kind)?;
        Ok(())
    }

    pub(crate) fn convert_backend_kind(&self, _kind: ImplementedBufferTextBackendKind) {}

    pub fn is_multibyte(&self) -> bool {
        self.storage.borrow().rope.is_multibyte()
    }

    pub(crate) fn set_multibyte(&self, multibyte: bool) {
        let mut storage = self.storage.borrow_mut();
        if storage.rope.is_multibyte() == multibyte {
            return;
        }
        storage.rope_mut().set_multibyte(multibyte);
        storage.wal.record_reset();
        Self::finish_content_mutation(&mut storage);
    }

    /// `O(1)` 根节点直读：整个 Buffer 是否全为 ASCII（`< 0x80`）。
    #[inline]
    pub fn is_all_ascii(&self) -> bool {
        self.storage.borrow().rope.is_all_ascii()
    }

    /// `O(1)` 根节点直读：整个 Buffer 最长单行（不含 `\n`）的字节长度。
    #[inline]
    pub fn max_line_bytes(&self) -> usize {
        self.storage.borrow().rope.max_line_bytes()
    }

    /// 返回当前 `RingWal` 的最新逻辑序列号 `LSN`。
    #[inline]
    pub fn current_lsn(&self) -> Lsn {
        self.storage.borrow().wal.current_lsn()
    }

    /// 以零拷贝回调方式借用 `applied_lsn` 之后的增量 WAL 切片。
    #[inline]
    pub fn with_wal_since<R>(&self, applied_lsn: Lsn, f: impl FnOnce(WalSlice<'_>) -> R) -> R {
        let storage = self.storage.borrow();
        f(storage.wal.slice_since(applied_lsn))
    }

    /// 读取 `applied_lsn` 之后的 WAL 摘要（脱离 `RefCell` 借用，常用 <= 8 条全在栈上）。
    #[inline]
    pub fn wal_slice_since(&self, applied_lsn: Lsn) -> OwnedWalSlice {
        self.storage.borrow().wal.slice_since(applied_lsn).into_owned()
    }

    /// 借用底层 `RingWal` 引用执行只读访问（供 `MvSlot::sync` 直接接入）。
    #[inline]
    pub fn with_wal<R>(&self, f: impl FnOnce(&RingWal) -> R) -> R {
        let storage = self.storage.borrow();
        f(&storage.wal)
    }

    /// 向统一 WAL 追加 Overlay 变更摘要。
    #[inline]
    pub fn record_overlay_change_wal(
        &self,
        range: EmacsByteRange,
        domains: OvlDomainMask,
        window_only: Option<u64>,
    ) -> Lsn {
        self.storage
            .borrow_mut()
            .wal
            .append(BufferChange::OverlayChange {
                range,
                domains,
                window_only,
            })
    }

    /// 向统一 WAL 追加全局显示变量变更摘要。
    #[inline]
    pub fn record_vars_changed_wal(&self, mask: DisplayVarMask) -> Lsn {
        self.storage
            .borrow_mut()
            .wal
            .append(BufferChange::VarsChanged { mask })
    }

    /// 向统一 WAL 追加 Narrowing 可见区间变更摘要。
    #[inline]
    pub fn record_restriction_changed_wal(&self, accessible: EmacsByteRange) -> Lsn {
        self.storage
            .borrow_mut()
            .wal
            .append(BufferChange::RestrictionChanged { accessible })
    }

    /// 向统一 WAL 发射全局重置事件（如 `buffer-swap-text`）。
    #[inline]
    pub fn record_wal_reset(&self) -> Lsn {
        self.storage.borrow_mut().wal.record_reset()
    }

    pub fn is_empty(&self) -> bool {
        self.storage.borrow().metrics.is_empty()
    }

    pub fn char_count(&self) -> CharLen {
        self.storage.borrow().metrics.char_len()
    }

    pub fn emacs_byte_len(&self) -> EmacsByteLen {
        self.storage.borrow().metrics.emacs_byte_len()
    }

    pub fn metrics(&self) -> TextMetrics {
        self.storage.borrow().metrics
    }

    pub(crate) fn gap_position_lisp(&self) -> i64 {
        self.storage.borrow().gap_compat_state().lisp_position()
    }

    pub(crate) fn gap_size_lisp(&self) -> i64 {
        self.storage.borrow().gap_compat_state().lisp_size()
    }

    pub fn modified_tick(&self) -> i64 {
        self.storage.borrow().modified_tick
    }

    pub fn chars_modified_tick(&self) -> i64 {
        self.storage.borrow().chars_modified_tick
    }

    pub fn unchanged_modified_tick(&self) -> i64 {
        self.storage.borrow().unchanged_modified
    }

    pub fn props_modified_tick(&self) -> i64 {
        self.storage.borrow().props_modified_tick
    }

    pub fn save_modified_tick(&self) -> i64 {
        self.storage.borrow().save_modified_tick
    }

    #[inline]
    fn emacs_byte_end_pos(&self) -> EmacsBytePos {
        self.storage.borrow().metrics.emacs_byte_end()
    }

    pub(crate) fn byte_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> u8 {
        self.storage.borrow().rope.byte_at_emacs_byte_pos(pos)
    }

    pub fn emacs_byte_at_pos(&self, pos: EmacsBytePos) -> Option<u8> {
        let storage = self.storage.borrow();
        storage.leaf_cache.emacs_byte_at_pos(&storage.rope, pos)
    }

    pub(crate) fn char_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> Option<char> {
        let storage = self.storage.borrow();
        storage
            .leaf_cache
            .char_at_emacs_byte_pos(&storage.rope, pos)
    }

    pub(crate) fn char_code_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> Option<u32> {
        let storage = self.storage.borrow();
        storage
            .leaf_cache
            .char_code_at_emacs_byte_pos(&storage.rope, pos)
    }

    pub(crate) fn char_code_and_len_at_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
    ) -> Option<(u32, usize)> {
        let storage = self.storage.borrow();
        storage
            .leaf_cache
            .char_code_and_len_at_emacs_byte_pos(&storage.rope, pos)
    }

    /// 返回包含 `pos` 的叶内连续物理切片窗口（仅限纯读扫描使用）。
    pub(crate) fn contiguous_window_at(&self, pos: usize) -> Option<(usize, *const u8, usize)> {
        self.storage.borrow().rope.contiguous_window_at(pos)
    }

    pub(crate) fn text_emacs_byte_range(&self, range: EmacsByteRange) -> String {
        #[cfg(test)]
        TEXT_BYTES_COPIED.with(|count| count.set(count.get() + range.len().get()));
        self.storage.borrow().rope.text_emacs_byte_range(range)
    }

    pub(crate) fn full_text_string(&self) -> String {
        self.text_emacs_byte_range(EmacsByteRange::from_start_len(
            EmacsBytePos::ZERO,
            self.emacs_byte_len(),
        ))
    }

    pub fn copy_emacs_byte_range_to(&self, range: EmacsByteRange, out: &mut Vec<u8>) {
        #[cfg(test)]
        TEXT_BYTES_COPIED.with(|count| count.set(count.get() + range.len().get()));
        let storage = self.storage.borrow();
        storage
            .leaf_cache
            .copy_emacs_byte_range_to(&storage.rope, range, out);
    }

    /// 导出 `range` 对应的无属性 [`LispString`]：
    /// - `<= 23B` 走栈数组直建 23B/22B SSO（零堆分配）；
    /// - `> 23B` 单趟收集进精确容量 `Vec<u8>` 后经 `into_boxed_slice()` 零二次拷贝转为独占 `Box<[u8]>`。
    pub fn export_lisp_string_for_range(
        &self,
        range: EmacsByteRange,
        known_chars: Option<CharLen>,
        multibyte: bool,
    ) -> neovm_value::heap_types::LispString {
        use neovm_value::heap_types::LispString;

        let len = range.len().get();
        if len == 0 {
            return if multibyte {
                LispString::from_utf8("")
            } else {
                LispString::from_unibyte_slice(&[])
            };
        }
        // 1. 短串 <= 23B：栈上拷贝直接走 23B/22B SSO，零堆分配
        if len <= LispString::SSO_MAX_BYTES {
            let mut stack = [0u8; LispString::SSO_MAX_BYTES];
            let mut written = 0usize;
            let _ = self.for_each_emacs_byte_range_chunk(range, |chunk| {
                stack[written..written + chunk.len()].copy_from_slice(chunk);
                written += chunk.len();
                Ok::<(), ()>(())
            });
            let slice = &stack[..written];
            return if multibyte {
                let chars = known_chars
                    .map(|c| c.get())
                    .unwrap_or_else(|| neovm_value::emacs_char::chars_in_multibyte(slice));
                LispString::from_emacs_bytes_slice_with_chars(slice, chars)
            } else {
                LispString::from_unibyte_slice(slice)
            };
        }

        // 2. 单趟 B+ 树收集到精确容量 Vec<u8>，经 into_boxed_slice() 零二次拷贝转 Box<[u8]>
        #[cfg(test)]
        TEXT_BYTES_COPIED.with(|count| count.set(count.get() + len));
        let (bytes, range_all_ascii) = self.storage.borrow().rope.collect_range_to_vec(range);
        if !multibyte {
            LispString::from_unibyte(bytes)
        } else if range_all_ascii {
            LispString::from_emacs_bytes_with_chars(bytes, len)
        } else if let Some(c) = known_chars {
            LispString::from_emacs_bytes_with_chars(bytes, c.get())
        } else {
            LispString::from_emacs_bytes(bytes)
        }
    }

    pub(crate) fn for_each_emacs_byte_range_chunk<E>(
        &self,
        range: EmacsByteRange,
        f: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        self.storage
            .borrow()
            .rope
            .for_each_emacs_byte_range_chunk(range, f)
    }

    /// Whether every byte of RANGE is below 0x80, read in place.
    pub(crate) fn emacs_byte_range_is_ascii(&self, range: EmacsByteRange) -> bool {
        if self.storage.borrow().rope.is_all_ascii() {
            return true;
        }
        self.for_each_emacs_byte_range_chunk(
            range,
            |chunk| {
                if chunk.is_ascii() { Ok(()) } else { Err(()) }
            },
        )
        .is_ok()
    }

    /// `O(log N)` 查找 `[from, limit)` 内第一个 `\n` 的字节偏移（命中热叶时 `O(1)` 零下降）。
    pub(crate) fn next_newline_emacs_byte(
        &self,
        from: EmacsBytePos,
        limit: EmacsBytePos,
    ) -> Option<EmacsBytePos> {
        let storage = self.storage.borrow();
        let total = storage.metrics.emacs_byte_end();
        let from = from.min(total);
        let limit = limit.min(total);
        if from >= limit {
            return None;
        }
        storage
            .leaf_cache
            .next_newline_in_range(&storage.rope, from, limit)
    }

    /// `O(log N)` 返回 `[from, limit)` 内第 `n` 个 `\n` 之后的位置与实际跨越的行数。
    #[doc(hidden)]
    pub fn nth_newline_emacs_byte(
        &self,
        from: EmacsBytePos,
        limit: EmacsBytePos,
        n: usize,
    ) -> (EmacsBytePos, usize) {
        let storage = self.storage.borrow();
        let total = storage.metrics.emacs_byte_end();
        let from = from.min(total);
        let limit = limit.min(total);
        if n == 0 || from >= limit {
            return (from, 0);
        }
        storage
            .leaf_cache
            .nth_newline_in_range(&storage.rope, from, limit, n)
    }

    /// `O(log N)` 对应 `forward-line -n`：在 `[floor, from]` 内回退最多 `n` 行。
    #[doc(hidden)]
    pub fn lines_backward_emacs_byte(
        &self,
        from: EmacsBytePos,
        floor: EmacsBytePos,
        n: usize,
    ) -> Option<(EmacsBytePos, usize)> {
        let storage = self.storage.borrow();
        let total = storage.metrics.emacs_byte_end();
        let from = from.min(total);
        let floor = floor.min(from);
        if n == 0 {
            return None;
        }
        Some(storage.rope.lines_backward_in_range(from, floor, n))
    }

    /// `O(log N)` 查找 `[floor, from)` 内最后一个 `\n` 的字节偏移（命中热叶时 `O(1)` 零下降）。
    #[doc(hidden)]
    pub fn prev_newline_emacs_byte(
        &self,
        from: EmacsBytePos,
        floor: EmacsBytePos,
    ) -> Option<EmacsBytePos> {
        let storage = self.storage.borrow();
        let total = storage.metrics.emacs_byte_end();
        let from = from.min(total);
        let floor = floor.min(total);
        if from <= floor {
            return None;
        }
        storage
            .leaf_cache
            .prev_newline_in_range(&storage.rope, from, floor)
    }

    /// `O(log N)` 统计 `[from, limit)` 内的 `\n` 数量。
    #[doc(hidden)]
    pub fn count_newlines_emacs_byte(&self, from: EmacsBytePos, limit: EmacsBytePos) -> usize {
        self.count_line_ends_emacs_byte(from, limit, LineEnd::Newline)
    }

    /// 统计 `[from, limit)` 内的行尾符数量（`\n` 走热叶/Rope 原生路径；`\r` selective-display 逐片 SIMD 扫描）。
    pub(crate) fn count_line_ends_emacs_byte(
        &self,
        from: EmacsBytePos,
        limit: EmacsBytePos,
        line_end: LineEnd,
    ) -> usize {
        let storage = self.storage.borrow();
        let total = storage.metrics.emacs_byte_end();
        let from = from.min(total);
        let limit = limit.min(total);
        if from >= limit {
            return 0;
        }
        match line_end {
            LineEnd::Newline => storage
                .leaf_cache
                .count_newlines_in_range(&storage.rope, from, limit),
            LineEnd::NewlineOrCarriageReturn => {
                let mut count = 0usize;
                let _ = storage.rope.for_each_emacs_byte_range_chunk(
                    EmacsByteRange::new(from, limit),
                    |chunk| {
                        count += memchr::memchr2_iter(b'\n', b'\r', chunk).count();
                        Ok::<(), ()>(())
                    },
                );
                count
            }
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn insert_measured_emacs_bytes(
        &mut self,
        pos: EmacsBytePos,
        bytes: &[u8],
        extent: TextExtent,
    ) {
        if bytes.is_empty() {
            return;
        }
        let mut storage = self.storage.borrow_mut();
        Self::note_virtual_gap_insert(&mut storage, pos, extent);
        storage
            .rope_mut()
            .insert_measured_emacs_bytes(pos, bytes, extent);
        storage.wal.append(BufferChange::TextEdit {
            old_bytes: EmacsByteRange::new(pos, pos),
            new_byte_len: extent.emacs_bytes().get(),
            old_chars: 0,
            new_chars: extent.chars().get(),
        });
        Self::finish_content_mutation_at(&mut storage, pos);
    }

    pub(crate) fn insert_measured_raw_unibyte_bytes(
        &mut self,
        pos: EmacsBytePos,
        bytes: &[u8],
        extent: TextExtent,
    ) {
        if bytes.is_empty() {
            return;
        }
        let mut storage = self.storage.borrow_mut();
        Self::note_virtual_gap_insert(&mut storage, pos, extent);
        storage
            .rope_mut()
            .insert_measured_raw_unibyte_bytes(pos, bytes, extent);
        storage.wal.append(BufferChange::TextEdit {
            old_bytes: EmacsByteRange::new(pos, pos),
            new_byte_len: extent.emacs_bytes().get(),
            old_chars: 0,
            new_chars: extent.chars().get(),
        });
        Self::finish_content_mutation_at(&mut storage, pos);
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn delete_measured_range(&mut self, range: TextEditRange) {
        if range.is_empty() {
            return;
        }
        let mut storage = self.storage.borrow_mut();
        Self::note_virtual_gap_delete(&mut storage, range);
        storage.rope_mut().delete_measured_range(range);
        storage.wal.append(BufferChange::TextEdit {
            old_bytes: range.byte_range(),
            new_byte_len: 0,
            old_chars: range.char_len().get(),
            new_chars: 0,
        });
        Self::finish_content_mutation_at(&mut storage, range.byte_start());
    }

    pub(crate) fn replace_measured_range(&mut self, replacement: TextReplacement, bytes: &[u8]) {
        if replacement.old_range().is_empty() && bytes.is_empty() {
            return;
        }
        let mut storage = self.storage.borrow_mut();
        Self::note_virtual_gap_replace(&mut storage, replacement);
        storage.rope_mut().replace_measured_range(replacement, bytes);
        storage.wal.append(BufferChange::TextEdit {
            old_bytes: replacement.old_range().byte_range(),
            new_byte_len: replacement.new_extent().emacs_bytes().get(),
            old_chars: replacement.old_range().char_len().get(),
            new_chars: replacement.new_extent().chars().get(),
        });
        Self::finish_content_mutation_at(&mut storage, replacement.byte_start());
    }

    pub(crate) fn replace_same_len_measured_range(
        &mut self,
        replacement: TextReplacement,
        bytes: &[u8],
    ) {
        if replacement.old_range().is_empty() {
            return;
        }
        assert_eq!(
            replacement.old_byte_len(),
            replacement.new_byte_len(),
            "replace_same_len_range: measured old and new byte lengths must match"
        );
        let mut storage = self.storage.borrow_mut();
        Self::note_virtual_gap_same_len_replace(&mut storage, replacement, bytes);
        storage
            .rope_mut()
            .replace_same_len_measured_range(replacement, bytes);
        storage.wal.append(BufferChange::TextEdit {
            old_bytes: replacement.old_range().byte_range(),
            new_byte_len: replacement.new_extent().emacs_bytes().get(),
            old_chars: replacement.old_range().char_len().get(),
            new_chars: replacement.new_extent().chars().get(),
        });
        Self::finish_content_mutation_at(&mut storage, replacement.byte_start());
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    pub(crate) fn replace_same_len_emacs_byte_range(
        &mut self,
        range: EmacsByteRange,
        replacement: &[u8],
    ) {
        if range.is_empty() {
            return;
        }
        let edit_range = self.edit_range_for_emacs_byte_range(range);
        let new_extent = TextExtent::from_emacs_bytes(replacement, self.is_multibyte());
        self.replace_same_len_measured_range(
            TextReplacement::new(edit_range, new_extent),
            replacement,
        );
    }

    pub(crate) fn shared_clone(&self) -> Self {
        Self {
            storage: Rc::clone(&self.storage),
        }
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    pub(crate) fn shares_storage_with(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.storage, &other.storage)
    }

    pub(crate) fn dump_text(&self) -> Vec<u8> {
        self.storage.borrow().rope.dump_text()
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    pub(in crate::buffer) fn from_snapshot(snapshot: BufferTextBytesSnapshot) -> Self {
        Self::from_rope(Rope::from_snapshot(snapshot))
    }

    #[doc(hidden)]
    pub fn from_snapshot_with_backend_kind(
        snapshot: BufferTextBytesSnapshot,
        _kind: ImplementedBufferTextBackendKind,
    ) -> Self {
        Self::from_snapshot(snapshot)
    }

    pub fn set_modification_state(
        &self,
        modified_tick: i64,
        chars_modified_tick: i64,
        save_modified_tick: i64,
    ) {
        let mut storage = self.storage.borrow_mut();
        storage.modified_tick = modified_tick;
        storage.chars_modified_tick = chars_modified_tick;
        storage.save_modified_tick = save_modified_tick;
    }

    pub(crate) fn set_modified_tick(&self, tick: i64) {
        self.storage.borrow_mut().modified_tick = tick;
    }

    pub(crate) fn set_save_modified_tick(&self, tick: i64) {
        self.storage.borrow_mut().save_modified_tick = tick;
    }

    pub(crate) fn increment_modified_tick(&self, delta: i64) {
        self.storage.borrow_mut().modified_tick += delta;
    }

    pub(crate) fn record_char_modification(&self, delta: i64) {
        let mut storage = self.storage.borrow_mut();
        storage.modified_tick += delta;
        storage.chars_modified_tick = storage.modified_tick;
    }

    /// Record a text-PROPERTY modification: advances `modified_tick` and
    /// rejoins `props_modified_tick` to it, leaving `chars_modified_tick`
    /// untouched. The single choke point for the props tick; mirrors
    /// [`Self::record_char_modification`] for char edits.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn record_text_property_modification(&self) {
        let mut storage = self.storage.borrow_mut();
        storage.modified_tick += 1;
        storage.props_modified_tick = storage.modified_tick;
    }

    /// Compose a changed char region `[start, end)` (OLD positions, before the
    /// edit) into the unchanged-region accumulator (GNU `BUF_COMPUTE_UNCHANGED`,
    /// incremental-layout Phase 3 / spec §6). `old_z` is the buffer's char count
    /// before the edit. The prefix `[0, start)` and suffix `[end, old_z)` remain
    /// unchanged; their lengths compose by `min` across multiple edits, so the
    /// accumulated dirty span is the union of every edit since the last ack.
    pub(crate) fn note_changed_char_region(&self, start: i64, end: i64, old_z: i64) {
        let mut storage = self.storage.borrow_mut();
        storage.beg_unchanged = storage.beg_unchanged.min(start.max(0));
        storage.end_unchanged = storage.end_unchanged.min((old_z - end).max(0));
    }

    /// Record the start of a non-empty text-PROPERTY change for the GNU
    /// `BEG_UNCHANGED` accounting (see `prop_beg_unchanged`). The caller also
    /// folds the change into the ordinary accumulator.
    pub(crate) fn note_changed_property_start(&self, start: i64) {
        let mut storage = self.storage.borrow_mut();
        storage.prop_beg_unchanged = storage.prop_beg_unchanged.min(start.max(0));
    }

    /// Reset the unchanged-region accumulator to "fully unchanged" — the
    /// redisplay ack, performed at the committed (accepted) layout break, NOT on
    /// a retry/`continue` (which would under-invalidate, spec §6).
    /// Also snaps `unchanged_modified` to `modified_tick`, matching GNU
    /// `mark_window_display_accurate_1` (`src/xdisp.c:18303`).
    pub fn reset_unchanged_region(&self) {
        let mut storage = self.storage.borrow_mut();
        storage.unchanged_modified = storage.modified_tick;
        storage.beg_unchanged = i64::MAX;
        storage.end_unchanged = i64::MAX;
        storage.prop_beg_unchanged = i64::MAX;
    }

    pub(crate) fn note_mode_line_clipped(&self, buffer: BufferId) {
        self.storage.borrow_mut().mode_line_clipped.insert(buffer);
    }

    pub(crate) fn mode_line_clipped(&self, buffer: BufferId) -> bool {
        self.storage.borrow().mode_line_clipped.contains(&buffer)
    }

    pub(crate) fn acknowledge_mode_line_clip(&self, buffer: BufferId) {
        self.storage.borrow_mut().mode_line_clipped.remove(&buffer);
    }

    /// GNU's `BEG_UNCHANGED` as a char count, with property changes counted
    /// from one char before their start exactly as `modify_text_properties`
    /// does (textprop.c:87). `None` when nothing changed since the ack.
    pub fn gnu_beg_unchanged(&self) -> Option<i64> {
        let storage = self.storage.borrow();
        if storage.beg_unchanged == i64::MAX && storage.end_unchanged == i64::MAX {
            return None;
        }
        let props = if storage.prop_beg_unchanged == i64::MAX {
            i64::MAX
        } else {
            (storage.prop_beg_unchanged - 1).max(0)
        };
        Some(storage.beg_unchanged.min(props))
    }

    /// The accumulated dirty char range `[beg, end)` since the last ack, or
    /// `None` when nothing changed. `current_z` is the buffer's CURRENT char
    /// count — the suffix length is measured from the end, so this stays correct
    /// after the edits' position shifts (insertions/deletions).
    pub fn changed_char_range(&self, current_z: i64) -> Option<(i64, i64)> {
        let storage = self.storage.borrow();
        if storage.beg_unchanged == i64::MAX && storage.end_unchanged == i64::MAX {
            return None;
        }
        let start = storage.beg_unchanged.min(current_z).max(0);
        let end = (current_z - storage.end_unchanged.min(current_z)).max(start);
        Some((start, end))
    }

    #[cfg(test)]
    pub(crate) fn emacs_byte_range_contains_char_code(
        &self,
        range: EmacsByteRange,
        code: u32,
    ) -> bool {
        if range.is_empty() {
            return false;
        }
        // Walk backend chunks directly, matching GNU's split-around-gap scan
        // shape without forcing piece-tree/rope ranges into one temporary
        // byte vector.
        let storage = self.storage.borrow();
        if !storage.rope.is_multibyte() {
            if code > 0xFF {
                return false;
            }
            return storage
                .rope
                .for_each_emacs_byte_range_chunk(range, |chunk| {
                    if chunk.iter().any(|&b| b as u32 == code) {
                        Err(())
                    } else {
                        Ok(())
                    }
                })
                .is_err();
        }

        let mut carry = Vec::with_capacity(neovm_value::emacs_char::MAX_MULTIBYTE_LENGTH);
        if storage
            .rope
            .for_each_emacs_byte_range_chunk(range, |chunk| {
                if multibyte_chunk_contains_char_code(chunk, code, &mut carry) {
                    Err(())
                } else {
                    Ok(())
                }
            })
            .is_err()
        {
            return true;
        }
        !carry.is_empty() && neovm_value::emacs_char::string_char(&carry).0.code() == code
    }

    pub fn text_props_is_empty(&self) -> bool {
        self.storage.borrow().text_props.is_empty()
    }

    /// GNU `buffer_intervals (buffer) != NULL`: the interval tree exists,
    /// even when it currently carries no properties. Sticky across property
    /// removal; cleared only where GNU sets the tree to NULL.
    pub fn text_props_tree_present(&self) -> bool {
        self.storage.borrow().text_props.interval_tree_present()
    }

    /// Return true when every character in `range` is already proven to have a
    /// non-nil raw `fontified` text property at the current monotonic
    /// `(content_epoch, text_props.mutation_tick())` revision.
    pub fn is_verified_fontified_in_char_range(&self, range: CharRange) -> bool {
        let start = range.start().get();
        let end = range.end().get();
        if start >= end {
            return true;
        }
        let storage = self.storage.borrow();
        let span = storage.verified_fontified_span.get();
        span.start < span.end
            && span.content_epoch == storage.content_epoch
            && span.props_mutation_tick == storage.text_props.mutation_tick()
            && span.start <= start
            && end <= span.end
    }

    /// Record that every character in `range` was verified to have a non-nil
    /// raw `fontified` text property at the current monotonic revision, merging
    /// adjacent or overlapping spans at the same revision.
    pub fn record_verified_fontified_char_range(&self, range: CharRange) {
        let start = range.start().get();
        let end = range.end().get();
        if start >= end {
            return;
        }
        let storage = self.storage.borrow();
        let content_epoch = storage.content_epoch;
        let props_mutation_tick = storage.text_props.mutation_tick();
        let prev = storage.verified_fontified_span.get();
        let next = if prev.start < prev.end
            && prev.content_epoch == content_epoch
            && prev.props_mutation_tick == props_mutation_tick
            && start <= prev.end
            && prev.start <= end
        {
            VerifiedFontifiedSpan {
                content_epoch,
                props_mutation_tick,
                start: prev.start.min(start),
                end: prev.end.max(end),
            }
        } else {
            VerifiedFontifiedSpan {
                content_epoch,
                props_mutation_tick,
                start,
                end,
            }
        };
        storage.verified_fontified_span.set(next);
    }

    /// GNU `set_buffer_intervals (buffer, NULL)` for the whole-text-delete
    /// site (`src/intervals.c:1324-1328`).
    pub(crate) fn clear_text_prop_tree_presence(&self) {
        Rc::make_mut(&mut self.storage.borrow_mut().text_props).clear_interval_tree_presence();
    }

    pub fn text_props_snapshot(&self) -> TextPropertyTable {
        // Callers here (transpose-regions, pdump, buffer-copy) want an owned,
        // independent table, so deep-clone the shared inner table -- not the Rc.
        self.storage.borrow().text_props.as_ref().clone()
    }

    /// O(1) 切出跨线程纯值 `TextPropsSnapshot`（100% `Send + Sync`，零裸 `Value`，供后台 Layout / `SpanScan`）。
    ///
    /// 若自上次拍快照以来未改动属性或文本，直接命中缓存 $O(1)$ `Arc::clone`；否则单趟 $O(K)$ 批量同步。
    pub fn persistent_props_snapshot(&self) -> TextPropsSnapshot {
        let mut storage = self.storage.borrow_mut();
        storage.ensure_prop_tree_synced();
        storage.prop_tree.snapshot(storage.prop_dict.style_store())
    }

    /// O(log N) 查询 `[from, to)` 内第一个未着色字符位置（利用 `PersistentPropTree` 的 `all_fontified` 幺半群）。
    pub fn first_unfontified_char_pos(&self, from: CharPos0, to: CharPos0) -> Option<CharPos0> {
        let mut storage = self.storage.borrow_mut();
        let total = storage.metrics.char_len().get();
        let clamped_to = to.get().min(total);
        if from.get() >= clamped_to {
            return None;
        }
        if storage.text_props.is_empty() {
            return Some(from);
        }
        storage.ensure_prop_tree_synced();
        storage
            .prop_tree
            .first_unfontified_char_pos(from.get(), clamped_to)
            .map(CharPos0::new)
    }

    /// O(1) 判断整份缓冲区是否已全部着色。
    pub fn all_fontified(&self) -> bool {
        let mut storage = self.storage.borrow_mut();
        let total = storage.metrics.char_len().get();
        if total == 0 {
            return true;
        }
        if storage.text_props.is_empty() {
            return false;
        }
        storage.ensure_prop_tree_synced();
        storage.prop_tree.total_chars() >= total && storage.prop_tree.all_fontified()
    }

    /// Install a prepared table after a byte-content mutation, or while
    /// constructing fresh unpublished text. This raw operation does not
    /// publish a standalone live property edit: table-local mutation numbers
    /// can collide. Live callers must pair it with the existing content epoch;
    /// the test-only raw replacement helper intentionally bypasses that rule.
    pub fn text_props_replace(&self, mut table: TextPropertyTable) {
        let mut storage = self.storage.borrow_mut();
        // GNU's interval tree is persistent across edits; a table rebuilt
        // from runs must not drop the presence bit.  The explicit
        // whole-text-delete clear runs after the replacement.
        table.inherit_interval_tree_presence(&storage.text_props);
        storage.text_props = Rc::new(table);
        storage.prop_tree_synced_key = None;
        // A swapped-in table carries its own mutation-tick lineage, which can
        // collide with the memo's stored ticks — drop the memo outright.
        *storage.syntax_run_memo.borrow_mut() = [SyntaxRunMemoEntry::default(); 4];
        *storage.syntax_byte_run_memo.borrow_mut() = [SyntaxByteRunMemoEntry::default(); 4];
        *storage.syntax_char_run_memo.borrow_mut() = [SyntaxCharRunMemoEntry::default(); 4];
        // Same reason: the new table's syntax tick is not comparable.
        *storage.syntax_safe_positions.borrow_mut() = SyntaxSafePositions::default();
        storage.syntax_cache.clear();
        storage
            .verified_fontified_span
            .set(VerifiedFontifiedSpan::default());
    }

    /// Mutate the text-property table. When the mutation moves the table's
    /// syntax tick, the syntax parse cache notes that syntax-relevant
    /// properties may have changed at or after `syntax_from` (the first
    /// character the mutation can touch).
    #[inline]
    fn mutate_text_props_wal<R>(
        &self,
        syntax_from: CharPos0,
        byte_range: Option<EmacsByteRange>,
        explicit_domains: Option<PropDomainMask>,
        f: impl FnOnce(&mut TextPropertyTable) -> R,
    ) -> R {
        let mut storage = self.storage.borrow_mut();
        let tick = storage.text_props.syntax_prop_tick();
        let mut_tick_before = storage.text_props.mutation_tick();
        let out = f(Rc::make_mut(&mut storage.text_props));
        // 无实质属性表写入（包括同值覆写、移除不存在属性或空表操作）直接跳过冗余 WAL 写入。
        if storage.text_props.mutation_tick() == mut_tick_before {
            return out;
        }
        storage.prop_tree_synced_key = None;
        let moved = storage.text_props.syntax_prop_tick().wrapping_sub(tick);
        if moved != 0 {
            storage
                .syntax_cache
                .note_prop_change(syntax_from.get(), moved);
        }
        let mut domains = explicit_domains.unwrap_or_else(|| {
            PropDomainMask::DISPLAY_ALL
                .union(PropDomainMask::CATEGORY)
                .union(PropDomainMask::FONTIFIED)
                .union(PropDomainMask::OTHER)
        });
        if moved != 0 {
            domains = domains.union(PropDomainMask::SYNTAX_ALL);
        }
        if domains.is_empty() {
            return out;
        }
        let wal_range = byte_range.unwrap_or_else(|| {
            let start = storage
                .leaf_cache
                .char_pos_to_emacs_byte_pos(&storage.rope, syntax_from);
            EmacsByteRange::new(start, storage.metrics.emacs_byte_end())
        });
        storage.wal.append(BufferChange::PropChange {
            range: wal_range,
            domains,
        });
        out
    }

    /// The identity of this storage's syntax parse cache (stage-3 C7).
    #[inline]
    #[doc(hidden)]
    pub fn syntax_cache_id(&self) -> super::syntax_cache::SyntaxCacheId {
        self.storage.borrow().syntax_cache.id()
    }

    /// What changed since the syntax parse cache last consumed the notes.
    ///
    /// The text layer applies this to the runs stored on this text before
    /// answering from them. This crate never names that cache type.
    #[doc(hidden)]
    pub fn take_syntax_invalidation(&self) -> Invalidation {
        let storage = self.storage.borrow();
        storage
            .syntax_cache
            .take_invalidation(storage.content_epoch, storage.text_props.syntax_prop_tick())
    }

    /// Hand the text crate its syntax-parse cache and the notes since the last
    /// use.
    ///
    /// The body is taken out for the callback and stored back when it returns.
    /// Takes never span Lisp, so a nested take cannot happen: a debug build
    /// asserts that. A panic drops the body: the next lookup misses, and does
    /// not answer from a cache that never saw this invalidation. Moving the
    /// box does not copy the runs.
    #[doc(hidden)]
    pub fn with_syntax_parse_body<R>(
        &self,
        f: impl FnOnce(&mut Option<Box<dyn std::any::Any>>, Invalidation) -> R,
    ) -> R {
        #[cfg(debug_assertions)]
        let mut taken = SyntaxParseBodyTakenGuard {
            storage: &self.storage,
            armed: false,
        };
        let (mut body, invalidation) = {
            let storage = self.storage.borrow();
            #[cfg(debug_assertions)]
            {
                debug_assert!(
                    !storage.syntax_parse_body_taken.get(),
                    "syntax parse body take must not nest; takes never span Lisp"
                );
                storage.syntax_parse_body_taken.set(true);
                taken.armed = true;
            }
            let invalidation = storage
                .syntax_cache
                .take_invalidation(storage.content_epoch, storage.text_props.syntax_prop_tick());
            let body = storage.syntax_parse_body.borrow_mut().take();
            (body, invalidation)
        };
        let out = f(&mut body, invalidation);
        *self.storage.borrow().syntax_parse_body.borrow_mut() = body;
        out
    }

    /// Read the syntax-parse cache without draining invalidation notes.
    ///
    /// Invalidation removes runs and never creates a FROM, so a pending clear
    /// can still report a stale hit. A real lookup has to drain the notes.
    #[doc(hidden)]
    pub fn with_syntax_parse_body_ref<R>(
        &self,
        f: impl FnOnce(Option<&dyn std::any::Any>) -> R,
    ) -> R {
        let storage = self.storage.borrow();
        let body = storage.syntax_parse_body.borrow();
        f(body.as_deref())
    }

    #[cfg(test)]
    pub(crate) fn syntax_parse_body_is_empty(&self) -> bool {
        self.storage.borrow().syntax_parse_body.borrow().is_none()
    }

    /// The content epoch and the text-property table's syntax tick: the
    /// text-side half of a [`SyntaxSafeKey`].
    #[doc(hidden)]
    pub fn syntax_content_key(&self) -> (u64, u64) {
        let storage = self.storage.borrow();
        (storage.content_epoch, storage.text_props.syntax_prop_tick())
    }

    /// Move the safe-position index out (no borrow is held while the caller
    /// parses); hand it back with [`Self::put_syntax_safe_positions`].
    #[doc(hidden)]
    pub fn take_syntax_safe_positions(&self) -> SyntaxSafePositions {
        std::mem::take(&mut *self.storage.borrow().syntax_safe_positions.borrow_mut())
    }

    #[doc(hidden)]
    pub fn put_syntax_safe_positions(&self, index: SyntaxSafePositions) {
        *self.storage.borrow().syntax_safe_positions.borrow_mut() = index;
    }

    #[cfg(test)]
    pub(crate) fn replace_storage(
        &self,
        text: &str,
        multibyte: bool,
        text_props: TextPropertyTable,
    ) {
        let bytes = crate::buffer::storage_string::storage_string_to_buffer_bytes(text, multibyte);
        let string = if multibyte {
            neovm_value::heap_types::LispString::from_emacs_bytes(bytes)
        } else {
            neovm_value::heap_types::LispString::from_unibyte(bytes)
        };
        self.replace_lisp_string(&string, text_props);
    }
    pub(crate) fn replace_lisp_string(
        &self,
        text: &neovm_value::heap_types::LispString,
        text_props: TextPropertyTable,
    ) {
        let mut storage = self.storage.borrow_mut();
        storage.leaf_cache.clear();
        storage.rope = Rope::from_emacs_bytes(text.as_bytes(), text.is_multibyte());
        Self::finish_content_mutation(&mut storage);
        storage.virtual_gap =
            Self::gap_compat_at_text_end(storage.metrics, EmacsByteLen::new(GAP_BYTES_DFL));
        storage.text_props = Rc::new(text_props);
        storage.prop_tree_synced_key = None;
        storage
            .verified_fontified_span
            .set(VerifiedFontifiedSpan::default());
    }

    /// 在 `transpose-regions` 前按 GNU 字符距离规则调整虚拟 Gap 兼容位置。
    pub(in crate::buffer) fn prepare_transposition_storage(&self, span: TextEditRange) {
        let mut storage = self.storage.borrow_mut();
        let gap = storage.gap_compat_state().pos();
        if gap <= span.char_start() || gap >= span.char_end() {
            return;
        }
        let destination = if gap.saturating_offset_from(span.char_start())
            < span.char_end().saturating_offset_from(gap)
        {
            span.start_anchor()
        } else {
            span.end_anchor()
        };
        storage.virtual_gap = storage.virtual_gap.with_pos(destination.char_pos());
    }

    /// Resolve a character position from storage alone while marker byte
    /// coordinates are stale (GNU insdel.c:413-455, count_bytes).
    pub(in crate::buffer) fn storage_anchor_for_char_pos(
        &self,
        pos: CharPos0,
    ) -> TextPositionAnchor {
        let storage = self.storage.borrow();
        TextPositionAnchor::new(
            pos,
            storage
                .leaf_cache
                .char_pos_to_emacs_byte_pos(&storage.rope, pos),
        )
    }

    /// Walk the intrusive marker chain and remap each marker's cached
    /// `(charpos, bytepos)` pair through the caller-supplied closure. GNU
    /// keeps those two coordinates together on `struct Lisp_Marker`; Neomacs
    /// uses `TextPositionAnchor` at this semantic boundary so callers cannot
    /// accidentally update one coordinate without the other.
    ///
    /// The closure must not run Lisp or collect. The next link is copied out
    /// before the call, and a collection could free that node.
    pub(crate) fn remap_marker_anchors<F>(&self, mut remap: F)
    where
        F: FnMut(TextPositionAnchor) -> TextPositionAnchor,
    {
        // 先冲刷挂起的惰性偏移，确保闭包看到的 `old_position` 为最新坐标。
        {
            let mut storage = self.storage.borrow_mut();
            self.flush_marker_table_if_pending(&mut storage);
        }
        let mut remapped = Vec::new();
        {
            let storage = self.storage.borrow();
            let mut curr = storage.markers_head;
            // SAFETY: `curr` walks live chain-owned MarkerObj pointers from
            // `markers_head` until null. Each non-null node was spliced in via
            // `chain_splice_at_head`, so its `data.next_marker` is a valid
            // chain link or null.
            unsafe {
                while !curr.is_null() {
                    // Copy the anchor and the next link out before the closure.
                    // The closure may read this marker through another `MarkerRef`,
                    // and that read must not alias a live `&mut` of the same node.
                    // 前方已执行 `flush_marker_table_if_pending`，此处节点坐标为最新权威值。
                    let old_position = marker_data_anchor((*curr).raw_data_unsynced());
                    let next = (*curr).next_marker_ptr();
                    let new_position = remap(old_position);
                    set_marker_data_anchor((*curr).raw_data_unsynced_mut(), new_position);
                    remapped.push((curr, new_position));
                    curr = next;
                }
            }
        }
        if !remapped.is_empty() {
            let mut storage = self.storage.borrow_mut();
            // 用重映射后的新坐标重建 `marker_table` 空间索引，确保后续惰性同步返回一致位置。
            storage.marker_table.rebuild_from_anchors(&remapped);
        }
    }

    pub fn text_props_put_property_in_emacs_byte_range(
        &self,
        byte_range: EmacsByteRange,
        name: Value,
        value: Value,
    ) -> bool {
        // GNU intervals are character-indexed; BufferText owns the conversion
        // from buffer byte offsets into interval positions.
        let range = self.byte_range_to_char_range(byte_range);
        let object_len = self.storage.borrow().metrics.char_len();
        let domains = super::buffer::prop_domain_mask_for_name(name);
        self.mutate_text_props_wal(range.start(), Some(byte_range), Some(domains), |props| {
            props.put_property_for_object_char_len(range, object_len, name, value)
        })
    }

    pub fn text_props_get_property_at_char_pos(&self, pos: CharPos0, name: Value) -> Option<Value> {
        self.storage
            .borrow()
            .text_props
            .get_property_at_char_pos(pos, name)
    }

    /// Conservative whole-table presence of property `name` (see
    /// [`TextProps::property_name_presence`]).
    pub fn text_props_property_name_presence(
        &self,
        name: Value,
    ) -> super::text_props::PropertyNamePresence {
        self.storage
            .borrow()
            .text_props
            .property_name_presence(name)
    }

    /// See [`text_props::TextPropertyTable::interval_plist_at_char_pos`].
    pub fn interval_plist_at_char_pos(&self, pos: CharPos0) -> Option<Value> {
        self.storage
            .borrow()
            .text_props
            .interval_plist_at_char_pos(pos)
    }

    /// See [`text_props::TextPropertyTable::interval_plist_at_char_pos`].
    pub fn interval_plist_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> Option<Value> {
        let pos = self.byte_range_to_char_range(EmacsByteRange::new(pos, pos));
        self.storage
            .borrow()
            .text_props
            .interval_plist_at_char_pos(pos.start())
    }

    pub fn text_props_get_property_at_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
        name: Value,
    ) -> Option<Value> {
        let pos = self.byte_range_to_char_range(EmacsByteRange::new(pos, pos));
        self.storage
            .borrow()
            .text_props
            .get_property_at_char_pos(pos.start(), name)
    }

    /// Returns property `name` at char `pos` plus the `[start, end)` char run
    /// over which it is constant.  Lets a per-char scanner cache the run (GNU
    /// `gl_state.b_property` / `e_property`) and avoid an interval lookup on
    /// every char; the bounds come straight from the interval containing
    /// `pos`, so a char-indexed scan range-checks without any conversion.
    pub fn get_property_run_at_char_pos(
        &self,
        pos: CharPos0,
        name: Value,
    ) -> (Option<Value>, CharPos0, CharPos0) {
        let storage = self.storage.borrow();
        let total = storage.metrics.char_len().get();
        storage
            .text_props
            .get_property_run_at_char_pos(pos, name, total)
    }

    /// See [`text_props::TextPropertyTable::interval_plist_run_at_char_pos`].
    pub fn interval_plist_run_at_char_pos(
        &self,
        pos: CharPos0,
    ) -> (Option<Value>, CharPos0, CharPos0) {
        let storage = self.storage.borrow();
        let total = storage.metrics.char_len().get();
        storage
            .text_props
            .interval_plist_run_at_char_pos(pos, total)
    }

    /// Next char position in `(pos, cap)` where any of `keys` changes value.
    /// See [`text_props::TextPropertyTable::next_watched_property_change`].
    pub fn next_watched_property_change_at_char_pos(
        &self,
        pos: CharPos0,
        cap: CharPos0,
        keys: &[Value],
    ) -> CharPos0 {
        self.storage
            .borrow()
            .text_props
            .next_watched_property_change(pos, cap, keys)
    }

    /// True when `name` may occur in any interval of this text.
    pub fn text_props_has_property_anywhere(&self, name: Value) -> bool {
        self.storage.borrow().text_props.has_property_anywhere(name)
    }

    /// Presence-aware display query: the next position after `pos` where any
    /// of `keys` changes presence or value. Returns `None` at the buffer end.
    pub fn next_watched_property_state_change_after_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
        keys: &[Value],
    ) -> Option<EmacsBytePos> {
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(pos, pos))
            .start();
        let cap = CharPos0::ZERO.add_len(self.char_count());
        let next = self
            .storage
            .borrow()
            .text_props
            .next_watched_property_state_change(char_pos, cap, keys);
        (next < cap).then(|| self.char_pos_to_emacs_byte_pos(next))
    }

    /// Presence-aware mirror of the next-state query above.
    pub fn previous_watched_property_state_change_before_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
        keys: &[Value],
    ) -> Option<EmacsBytePos> {
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(pos, pos))
            .start();
        self.storage
            .borrow()
            .text_props
            .previous_watched_property_state_change_before_char_pos(char_pos, keys)
            .map(|previous| self.char_pos_to_emacs_byte_pos(previous))
    }

    /// Test hook: see `TextPropertyTable::debug_syntax_caches_consistent`.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn debug_syntax_caches_consistent(&self) -> Result<(), String> {
        self.storage
            .borrow()
            .text_props
            .debug_syntax_caches_consistent()
    }

    /// See [`crate::buffer::text_props::TextPropertyTable::syntax_prop_free_run_end`].
    ///
    /// Memoized in a small ring keyed by (content epoch, property mutation
    /// tick): a fontification pass runs thousands of scans between edits, and
    /// each scan's per-scan run cache starts cold — without this memo every
    /// scan re-walked the same face-interval chain. A hit may return an end
    /// short of `cap` (the stored walk's own lookahead); that is a valid,
    /// merely conservative answer — the caller just refills again there.
    /// See [`text_props::TextPropertyTable::previous_syntax_prop_state_run_start_at_char_pos`].
    pub fn previous_syntax_prop_state_run_start_at_char_pos(&self, pos: CharPos0) -> CharPos0 {
        self.storage
            .borrow()
            .text_props
            .previous_syntax_prop_state_run_start_at_char_pos(pos)
    }

    pub fn syntax_prop_free_run_end_at_char_pos(&self, pos: CharPos0, cap: CharPos0) -> CharPos0 {
        let storage = self.storage.borrow();
        let epoch = storage.content_epoch;
        let tick = storage.text_props.syntax_prop_tick();
        for entry in storage.syntax_run_memo.borrow().iter() {
            if entry.epoch == epoch && entry.tick == tick && pos >= entry.start && pos < entry.end {
                return entry.end.min(cap);
            }
        }
        let end = storage.text_props.syntax_prop_free_run_end(pos, cap);
        if end > pos {
            let mut memo = storage.syntax_run_memo.borrow_mut();
            let slot = storage.syntax_run_memo_cursor.get() % memo.len();
            memo[slot] = SyntaxRunMemoEntry {
                epoch,
                tick,
                start: pos,
                end,
            };
            storage.syntax_run_memo_cursor.set(slot + 1);
        }
        end
    }

    /// Byte-run memo lookup for `Buffer::resolve_syntax_byte_run`: on a hit
    /// the refill needs no conversion and no interval lookup. Returns
    /// `(start_byte, end_byte, resolved_value)`.
    pub(crate) fn syntax_byte_run_memo_lookup(
        &self,
        byte_pos: EmacsBytePos,
    ) -> Option<(u64, u64, Option<Value>)> {
        let storage = self.storage.borrow();
        let epoch = storage.content_epoch;
        let tick = storage.text_props.syntax_prop_tick();
        let pos = byte_pos.get() as u64;
        for entry in storage.syntax_byte_run_memo.borrow().iter() {
            if entry.epoch == epoch && entry.tick == tick && pos >= entry.start && pos < entry.end {
                return Some((entry.start, entry.end, entry.value));
            }
        }
        None
    }

    /// Store a computed byte run (see `syntax_byte_run_memo_lookup`).
    /// Crate-private: external callers must go through
    /// `Buffer::resolve_syntax_byte_run`, which enforces direct-property
    /// memoization preconditions.
    pub(crate) fn syntax_byte_run_memo_store(&self, start: u64, end: u64, value: Option<Value>) {
        if end <= start {
            return;
        }
        let storage = self.storage.borrow();
        let epoch = storage.content_epoch;
        let tick = storage.text_props.syntax_prop_tick();
        let mut memo = storage.syntax_byte_run_memo.borrow_mut();
        let slot = storage.syntax_byte_run_memo_cursor.get() % memo.len();
        memo[slot] = SyntaxByteRunMemoEntry {
            epoch,
            tick,
            start,
            end,
            value,
        };
        storage.syntax_byte_run_memo_cursor.set(slot + 1);
    }

    /// Char-run memo lookup for `Buffer::resolve_syntax_char_run` (see
    /// [`Self::syntax_byte_run_memo_lookup`] — same contract in char
    /// coordinates). Returns `(start_char, end_char, resolved_value)`.
    pub(crate) fn syntax_char_run_memo_lookup(
        &self,
        pos: usize,
    ) -> Option<(u64, u64, Option<Value>)> {
        let storage = self.storage.borrow();
        let epoch = storage.content_epoch;
        let tick = storage.text_props.syntax_prop_tick();
        let pos = pos as u64;
        for entry in storage.syntax_char_run_memo.borrow().iter() {
            if entry.epoch == epoch && entry.tick == tick && pos >= entry.start && pos < entry.end {
                return Some((entry.start, entry.end, entry.value));
            }
        }
        None
    }

    /// Store a computed char run (see [`Self::syntax_char_run_memo_lookup`]).
    /// Crate-private: external callers must go through
    /// `Buffer::resolve_syntax_char_run`.
    pub(crate) fn syntax_char_run_memo_store(&self, start: u64, end: u64, value: Option<Value>) {
        if end <= start {
            return;
        }
        let storage = self.storage.borrow();
        let epoch = storage.content_epoch;
        let tick = storage.text_props.syntax_prop_tick();
        let mut memo = storage.syntax_char_run_memo.borrow_mut();
        let slot = storage.syntax_char_run_memo_cursor.get() % memo.len();
        memo[slot] = SyntaxCharRunMemoEntry {
            epoch,
            tick,
            start,
            end,
            value,
        };
        storage.syntax_char_run_memo_cursor.set(slot + 1);
    }

    /// See [`text_props::TextPropertyTable::has_any_non_nil_property_in_char_range`].
    pub fn has_any_non_nil_property_in_char_range(&self, range: CharRange, keys: &[Value]) -> bool {
        self.storage
            .borrow()
            .text_props
            .has_any_non_nil_property_in_char_range(range, keys)
    }

    pub fn text_props_get_properties_at_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
    ) -> HashMap<Value, Value> {
        let pos = self.byte_range_to_char_range(EmacsByteRange::new(pos, pos));
        self.storage
            .borrow()
            .text_props
            .get_properties_at_char_pos(pos.start())
    }

    pub(crate) fn text_props_get_properties_ordered_at_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
    ) -> Vec<(Value, Value)> {
        let pos = self.byte_range_to_char_range(EmacsByteRange::new(pos, pos));
        self.storage
            .borrow()
            .text_props
            .get_properties_ordered_at_char_pos(pos.start())
    }

    pub(crate) fn text_props_get_properties_plist_value_at_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
    ) -> Value {
        let pos = self.byte_range_to_char_range(EmacsByteRange::new(pos, pos));
        self.storage
            .borrow()
            .text_props
            .get_properties_plist_value_at_char_pos(pos.start())
    }

    pub(crate) fn text_props_range_has_all_properties_in_emacs_byte_range(
        &self,
        byte_range: EmacsByteRange,
        properties: &[(Value, Value)],
    ) -> bool {
        let range = self.byte_range_to_char_range(byte_range);
        self.storage
            .borrow()
            .text_props
            .range_has_all_properties_in_char_range(range, properties)
    }

    pub(crate) fn text_props_range_has_any_property_named_in_emacs_byte_range(
        &self,
        byte_range: EmacsByteRange,
        names: &[Value],
    ) -> bool {
        let range = self.byte_range_to_char_range(byte_range);
        self.storage
            .borrow()
            .text_props
            .range_has_any_property_named_in_char_range(range, names)
    }

    pub(crate) fn text_props_range_has_any_interval_in_emacs_byte_range(
        &self,
        byte_range: EmacsByteRange,
    ) -> bool {
        let range = self.byte_range_to_char_range(byte_range);
        self.storage
            .borrow()
            .text_props
            .range_has_any_interval_in_char_range(range)
    }

    #[cfg(feature = "test-support")]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn text_props_remove_property_in_emacs_byte_range(
        &self,
        byte_range: EmacsByteRange,
        name: Value,
    ) -> bool {
        let range = self.byte_range_to_char_range(byte_range);
        let domains = super::buffer::prop_domain_mask_for_name(name);
        self.mutate_text_props_wal(range.start(), Some(byte_range), Some(domains), |props| {
            props.remove_property_in_char_range(range, name)
        })
    }

    pub(crate) fn text_props_remove_properties_in_emacs_byte_range(
        &self,
        byte_range: EmacsByteRange,
        names: &[Value],
    ) -> bool {
        let range = self.byte_range_to_char_range(byte_range);
        let domains = super::buffer::prop_domain_mask_for_names(names);
        self.mutate_text_props_wal(range.start(), Some(byte_range), Some(domains), |props| {
            props.remove_properties_in_char_range(range, names)
        })
    }

    pub(crate) fn text_props_set_properties_in_emacs_byte_range(
        &self,
        byte_range: EmacsByteRange,
        plist: Vec<(Value, Value)>,
    ) {
        let range = self.byte_range_to_char_range(byte_range);
        let (object_len, had_any) = {
            let s = self.storage.borrow();
            (
                s.metrics.char_len(),
                s.text_props.range_has_any_interval_in_char_range(range),
            )
        };
        if !had_any && plist.is_empty() {
            return;
        }
        let domains = if had_any {
            // 覆盖原有区间可能移除任意显示/语法属性，保守上报全量域（区间本身已精确界定）。
            PropDomainMask::ALL
        } else {
            let mut m = PropDomainMask::EMPTY;
            for &(k, _) in &plist {
                m = m.union(super::buffer::prop_domain_mask_for_name(k));
            }
            m
        };
        self.mutate_text_props_wal(range.start(), Some(byte_range), Some(domains), |props| {
            props.set_properties_for_object_char_len(range, object_len, plist)
        });
    }

    /// Like `text_props_set_properties_in_emacs_byte_range` but takes the char
    /// range directly, skipping the byte->char conversion.
    pub(crate) fn text_props_set_properties_in_char_range(
        &self,
        range: CharRange,
        plist: Vec<(Value, Value)>,
    ) {
        let (object_len, had_any, byte_range) = {
            let s = self.storage.borrow();
            let had = s.text_props.range_has_any_interval_in_char_range(range);
            if !had && plist.is_empty() {
                return;
            }
            let b0 = s
                .leaf_cache
                .char_pos_to_emacs_byte_pos(&s.rope, range.start());
            let b1 = s
                .leaf_cache
                .char_pos_to_emacs_byte_pos(&s.rope, range.end());
            (s.metrics.char_len(), had, EmacsByteRange::new(b0, b1))
        };
        let domains = if had_any {
            PropDomainMask::ALL
        } else {
            let mut m = PropDomainMask::EMPTY;
            for &(k, _) in &plist {
                m = m.union(super::buffer::prop_domain_mask_for_name(k));
            }
            m
        };
        self.mutate_text_props_wal(range.start(), Some(byte_range), Some(domains), |props| {
            props.set_properties_for_object_char_len(range, object_len, plist)
        });
    }

    /// [`TextPropertyTable::first_char_pos_where`] over `range`.
    pub(crate) fn text_props_first_char_pos_where(
        &self,
        range: CharRange,
        differs: impl FnMut(Value) -> bool,
    ) -> Option<CharPos0> {
        self.storage
            .borrow()
            .text_props
            .first_char_pos_where(range, differs)
    }

    pub fn text_props_next_change_after_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
    ) -> Option<EmacsBytePos> {
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(pos, pos))
            .start();
        let next = {
            self.storage
                .borrow()
                .text_props
                .next_property_change_after_char_pos(char_pos)
        };
        next.map(|next| self.char_pos_to_emacs_byte_pos(next))
    }

    /// [`Self::text_props_next_change_after_emacs_byte_pos`] bounded by the
    /// character position `bound` (see
    /// `TextPropertyTable::next_property_change_after_char_pos_before`).
    pub(crate) fn text_props_next_change_after_emacs_byte_pos_before(
        &self,
        pos: EmacsBytePos,
        bound: CharPos0,
    ) -> Option<EmacsBytePos> {
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(pos, pos))
            .start();
        let next = {
            self.storage
                .borrow()
                .text_props
                .next_property_change_after_char_pos_before(char_pos, bound)
        };
        next.map(|next| self.char_pos_to_emacs_byte_pos(next))
    }

    /// Like `text_props_next_change_after_emacs_byte_pos`, but reports only a
    /// change of the single text property `name` (compared by `eq`), matching
    /// the text-property half of GNU `next_single_char_property_change`.
    pub fn text_props_next_single_change_after_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
        name: Value,
    ) -> Option<EmacsBytePos> {
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(pos, pos))
            .start();
        let next = {
            self.storage
                .borrow()
                .text_props
                .next_single_property_change_after_char_pos(char_pos, name)
        };
        next.map(|next| self.char_pos_to_emacs_byte_pos(next))
    }

    /// Char-native bounded query for native fontification admission. This
    /// borrows the existing property tree without converting or caching positions.
    pub(crate) fn text_props_next_single_change_after_char_pos_bounded(
        &self,
        pos: CharPos0,
        name: Value,
        limit: CharPos0,
    ) -> Option<CharPos0> {
        self.storage
            .borrow()
            .text_props
            .next_single_property_change_after_char_pos_bounded(pos, name, limit)
    }

    /// Direct GNU `get_property_and_range` (`src/intervals.c:2135-2168`) for a
    /// single text property at `pos`, unclipped by buffer narrowing (`BEGV`/`ZV`).
    ///
    /// Returns `(value, start, end)` when `name` is non-nil at `pos`. When
    /// `max_len` is `Some(len)`, the forward scan stops once the run extends
    /// past `start + len`, allowing exact-length validation (`end - start == len`)
    /// in `O(len)` time even when the property covers the rest of the buffer.
    pub fn text_props_single_property_unclipped_char_range(
        &self,
        pos: CharPos0,
        name: Value,
        max_len: Option<usize>,
    ) -> Option<(Value, CharPos0, CharPos0)> {
        let storage = self.storage.borrow();
        let props = &storage.text_props;
        let value = props.get_property_at_char_pos(pos, name)?;
        if value.is_nil() {
            return None;
        }
        let start = props
            .previous_single_property_change_before_char_pos(pos, name)
            .unwrap_or(CharPos0::ZERO);
        let end = match max_len {
            Some(len) => {
                let limit = start
                    .add_len(CharLen::new(len.saturating_add(1)))
                    .max(pos.add_len(CharLen::new(1)));
                props.next_single_property_change_after_char_pos_bounded(pos, name, limit)
            }
            None => props.next_single_property_change_after_char_pos(pos, name),
        }
        .unwrap_or_else(|| CharPos0::ZERO.add_len(self.char_count()));
        Some((value, start, end))
    }

    /// Display-engine bounded variant: like
    /// [`Self::text_props_next_single_change_after_emacs_byte_pos`] but stops
    /// scanning at `limit` (an emacs byte position), returning it as a soft
    /// boundary if `name` has not changed by then. Used only by the layout
    /// invisible/display scans; see
    /// `TextPropertyTable::next_single_property_change_after_char_pos_bounded`.
    pub fn text_props_next_single_change_after_emacs_byte_pos_bounded(
        &self,
        pos: EmacsBytePos,
        name: Value,
        limit: EmacsBytePos,
    ) -> Option<EmacsBytePos> {
        // Callers derive `limit` as `pos + distance`, which can run past the
        // buffer end; clamp before converting so byte->char never overflows.
        // A limit at the buffer end means "no cap in range", and the scan then
        // reduces to the exact unbounded answer.
        let mut limit = limit.min(self.emacs_byte_end_pos());
        // The same byte arithmetic can land INSIDE a multibyte character
        // (trailing bytes are 10xxxxxx, GNU CHAR_HEAD_P); converting an
        // unaligned byte position to a char position panics. Snap the soft
        // cap UP to the next character head — up, not down, so the cap never
        // collapses onto `pos` and the caller's re-scan always progresses.
        // The buffer end is always a boundary, so this loop terminates at
        // the clamp above at worst.
        let end = self.emacs_byte_end_pos();
        while limit < end && (self.byte_at_emacs_byte_pos(limit) & 0xC0) == 0x80 {
            limit = EmacsBytePos::new(limit.get() + 1);
        }
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(pos, pos))
            .start();
        let limit_char = self
            .byte_range_to_char_range(EmacsByteRange::new(limit, limit))
            .start();
        let next = {
            self.storage
                .borrow()
                .text_props
                .next_single_property_change_after_char_pos_bounded(char_pos, name, limit_char)
        };
        next.map(|next| self.char_pos_to_emacs_byte_pos(next))
    }

    pub fn text_props_previous_change_before_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
    ) -> Option<EmacsBytePos> {
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(pos, pos))
            .start();
        let prev = {
            self.storage
                .borrow()
                .text_props
                .previous_property_change_before_char_pos(char_pos)
        };
        prev.map(|prev| self.char_pos_to_emacs_byte_pos(prev))
    }

    pub fn text_props_previous_single_change_before_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
        name: Value,
    ) -> Option<EmacsBytePos> {
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(pos, pos))
            .start();
        let previous = self
            .storage
            .borrow()
            .text_props
            .previous_single_property_change_before_char_pos(char_pos, name);
        previous.map(|previous| self.char_pos_to_emacs_byte_pos(previous))
    }

    /// See `TextPropertyTable::for_each_interval_from_char_pos`.  The callback
    /// runs under the storage borrow, so it must not touch this buffer's text.
    pub(crate) fn text_props_for_each_interval_from_char_pos<F>(&self, pos: CharPos0, f: F)
    where
        F: FnMut(CharPos0, CharPos0, Value) -> bool,
    {
        self.storage
            .borrow()
            .text_props
            .for_each_interval_from_char_pos(pos, f)
    }

    pub(crate) fn text_props_next_interval_boundary_after_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
    ) -> Option<EmacsBytePos> {
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(pos, pos))
            .start();
        let next = {
            self.storage
                .borrow()
                .text_props
                .next_interval_boundary_after_char_pos(char_pos)
        };
        next.map(|next| self.char_pos_to_emacs_byte_pos(next))
    }

    pub(crate) fn text_props_previous_interval_boundary_before_emacs_byte_pos(
        &self,
        pos: EmacsBytePos,
    ) -> Option<EmacsBytePos> {
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(pos, pos))
            .start();
        let prev = {
            self.storage
                .borrow()
                .text_props
                .previous_interval_boundary_before_char_pos(char_pos)
        };
        prev.map(|prev| self.char_pos_to_emacs_byte_pos(prev))
    }

    fn summarize_shifted_table_wal(
        &self,
        other: &TextPropertyTable,
        byte_pos: EmacsBytePos,
        char_pos: CharPos0,
    ) -> Option<(EmacsByteRange, PropDomainMask)> {
        if other.is_empty() {
            return None;
        }
        let mut max_end_c = 0usize;
        let mut domains = PropDomainMask::EMPTY;
        let _ = other.try_for_each_interval_plist_in_char_range::<()>(
            CharRange::new(CharPos0::ZERO, CharPos0::new(usize::MAX)),
            |rng, plist| {
                max_end_c = max_end_c.max(rng.end().get());
                domains = domains.union(super::buffer::prop_domain_mask_for_plist(plist));
                Ok(())
            },
        );
        if max_end_c == 0 || domains.is_empty() {
            return None;
        }
        let s = self.storage.borrow();
        let total_chars = s.metrics.char_len().get();
        let end_char = CharPos0::new(char_pos.get().saturating_add(max_end_c).min(total_chars));
        let end_byte = s
            .leaf_cache
            .char_pos_to_emacs_byte_pos(&s.rope, end_char)
            .max(byte_pos);
        Some((EmacsByteRange::new(byte_pos, end_byte), domains))
    }

    pub(crate) fn text_props_append_shifted_at_emacs_byte_pos(
        &self,
        other: &TextPropertyTable,
        byte_pos: EmacsBytePos,
    ) {
        if other.is_empty() {
            return;
        }
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(byte_pos, byte_pos))
            .start();
        let (wal_range, domains) = self
            .summarize_shifted_table_wal(other, byte_pos, char_pos)
            .unwrap_or_else(|| {
                (
                    EmacsByteRange::new(byte_pos, byte_pos),
                    PropDomainMask::EMPTY,
                )
            });
        self.mutate_text_props_wal(char_pos, Some(wal_range), Some(domains), |props| {
            props.append_shifted_at_char_pos(other, char_pos)
        });
    }

    pub(crate) fn text_props_merge_missing_shifted_at_emacs_byte_pos(
        &self,
        other: &TextPropertyTable,
        byte_pos: EmacsBytePos,
    ) {
        if other.is_empty() {
            return;
        }
        let char_pos = self
            .byte_range_to_char_range(EmacsByteRange::new(byte_pos, byte_pos))
            .start();
        let (wal_range, domains) = self
            .summarize_shifted_table_wal(other, byte_pos, char_pos)
            .unwrap_or_else(|| {
                (
                    EmacsByteRange::new(byte_pos, byte_pos),
                    PropDomainMask::EMPTY,
                )
            });
        self.mutate_text_props_wal(char_pos, Some(wal_range), Some(domains), |props| {
            props.merge_missing_shifted_at_char_offset(other, CharLen::new(char_pos.get()))
        });
    }

    pub(crate) fn text_props_merge_adjacent_equal_around_emacs_byte_range(
        &self,
        byte_range: EmacsByteRange,
    ) {
        let range = self.byte_range_to_char_range(byte_range);
        // 合并相邻 `eq` 相等区间不改变任何字符的语义属性值，严禁向 WAL 发射 `[0, EOF]` 全缓冲假脏区！
        let mut storage = self.storage.borrow_mut();
        if storage.text_props.is_empty() {
            return;
        }
        let tick = storage.text_props.syntax_prop_tick();
        let mut_tick_before = storage.text_props.mutation_tick();
        Rc::make_mut(&mut storage.text_props)
            .merge_adjacent_equal_properties_around_char_range(range);
        if storage.text_props.mutation_tick() != mut_tick_before {
            storage.prop_tree_synced_key = None;
            let moved = storage.text_props.syntax_prop_tick().wrapping_sub(tick);
            if moved != 0 {
                storage.syntax_cache.note_prop_change(0, moved);
            }
        }
    }

    pub(crate) fn text_props_slice_emacs_byte_range(
        &self,
        byte_range: EmacsByteRange,
    ) -> TextPropertyTable {
        let range = self.byte_range_to_char_range(byte_range);
        self.storage.borrow().text_props.slice_char_range(range)
    }

    pub(crate) fn text_props_intervals_snapshot(&self) -> Vec<PropertyInterval> {
        self.storage.borrow().text_props.intervals_snapshot()
    }

    pub fn text_props_object_interval_runs(&self, len: CharLen) -> Vec<ObjectIntervalRun> {
        self.storage
            .borrow()
            .text_props
            .object_interval_runs_for_char_len(len)
    }

    pub(crate) fn text_props_object_interval_plist_runs(
        &self,
        len: CharLen,
    ) -> Vec<ObjectIntervalPlistRun> {
        self.storage
            .borrow()
            .text_props
            .object_interval_plist_runs_for_char_len(len)
    }

    pub(crate) fn text_props_try_for_each_interval_in_emacs_byte_range<E>(
        &self,
        byte_range: EmacsByteRange,
        f: impl FnMut(CharRange, &[(Value, Value)]) -> Result<(), E>,
    ) -> Result<(), E> {
        let range = self.byte_range_to_char_range(byte_range);
        self.storage
            .borrow()
            .text_props
            .try_for_each_interval_in_char_range(range, f)
    }

    /// Plist-Value twin of the above — no per-interval pair-slice
    /// materialization (see `try_for_each_interval_plist_in_char_range`).
    pub(crate) fn text_props_try_for_each_interval_plist_in_emacs_byte_range<E>(
        &self,
        byte_range: EmacsByteRange,
        f: impl FnMut(CharRange, Value) -> Result<(), E>,
    ) -> Result<(), E> {
        let range = self.byte_range_to_char_range(byte_range);
        self.storage
            .borrow()
            .text_props
            .try_for_each_interval_plist_in_char_range(range, f)
    }

    /// GNU's `offset_intervals' answers a buffer with no interval tree by
    /// returning before it does anything: `if (!buffer_intervals (buffer) ||
    /// length == 0) return;' (src/intervals.c:1358-1361). A buffer with no
    /// text properties is the ordinary case -- every keystroke in one runs
    /// this twice -- and asking first also keeps `Rc::make_mut', a refcount
    /// check and possibly a clone of the whole table, off that path.
    ///
    /// Nothing is skipped by doing so. The two things `adjust_for_insert_raw'
    /// does ahead of its own emptiness test are a `mutation_tick' bump, read
    /// only by the STRING property caches (overlay.rs, string_property_input)
    /// and never for buffer text, and a shift of the cached `syntax-table'
    /// property ranges, which an empty interval set cannot have produced and
    /// whose own tick guard already refuses a stale one.
    pub(crate) fn adjust_text_props_for_insert_at(&self, pos: CharPos0, len: CharLen) {
        let mut storage = self.storage.borrow_mut();
        storage.prop_tree_synced_key = None;
        if storage.text_props.is_empty() {
            return;
        }
        Rc::make_mut(&mut storage.text_props).adjust_for_insert_at_char_pos(pos, len);
    }

    /// Prepare detached interval edits before storage, undo or anchors change.
    /// Malformed policy values can signal without publishing a partial edit.
    pub(in crate::buffer) fn prepare_casify_properties(
        &self,
        start: CharPos0,
        expansions: &[crate::buffer::edit_transaction::CasifyExpansion],
        properties: &crate::buffer::text_props::CasingPropertyMode<'_>,
    ) -> Result<PreparedCasingProperties, neovm_value::error::Flow> {
        let crate::buffer::text_props::CasingPropertyMode::Inherit(context) = properties else {
            if !expansions.is_empty() && !self.text_props_is_empty() {
                return Err(neovm_value::error::signal(
                    neovm_value::error::LispCondition::Error,
                    vec![Value::string("Missing casing property context")],
                ));
            }
            return Ok(PreparedCasingProperties {
                state: PreparedCasingPropertyState::Unneeded,
                mutator: std::marker::PhantomData,
            });
        };
        let roots = crate::buffer::text_props::CasingPropertyRoots::new();
        let mut table = self.storage.borrow().text_props.as_ref().clone();
        table.invalidate_casify_syntax_caches();
        let mut object_len = self.char_count();
        let mut added = CharLen::new(0);
        for expansion in expansions {
            let pos = start
                .add_len(CharLen::new(expansion.source_pos().get()))
                .add_len(added);
            let growth = expansion.growth();
            table.adjust_for_casify_insertion(pos, growth, object_len, context, &roots)?;
            object_len = object_len.add_len(growth);
            added = added.add_len(growth);
        }
        // Preparation has no Lisp callbacks or evaluator GC safepoints. The
        // helper roots each newly allocated plist; collect the final table's
        // roots once before undo allocation, avoiding O(expansions * intervals).
        table.for_each_root(|value| roots.root(value));
        Ok(PreparedCasingProperties {
            state: PreparedCasingPropertyState::Inherit {
                replacement: table,
                roots,
            },
            mutator: std::marker::PhantomData,
        })
    }

    pub(in crate::buffer) fn install_casify_properties(&self, prepared: PreparedCasingProperties) {
        match prepared.state {
            PreparedCasingPropertyState::Unneeded => {}
            PreparedCasingPropertyState::Inherit {
                replacement,
                roots: _roots,
            } => {
                self.text_props_replace(replacement);
                // Keep the guard through publication of every prepared plist.
            }
        }
        // No evaluator callback runs between preparation and publication.
    }

    /// See [`Self::adjust_text_props_for_insert_at`] for why the empty table
    /// can be answered without touching it.
    pub(crate) fn adjust_text_props_for_delete_range(&self, range: CharRange) {
        let mut storage = self.storage.borrow_mut();
        storage.prop_tree_synced_key = None;
        if storage.text_props.is_empty() {
            return;
        }
        Rc::make_mut(&mut storage.text_props).adjust_for_delete_char_range(range);
    }

    pub(crate) fn adjust_text_props_for_replace_at(
        &self,
        start: CharPos0,
        old_len: CharLen,
        new_len: CharLen,
    ) {
        let mut storage = self.storage.borrow_mut();
        storage.prop_tree_synced_key = None;
        Rc::make_mut(&mut storage.text_props)
            .adjust_for_replace_at_char_pos(start, old_len, new_len);
    }

    pub(crate) fn weak_text_property_table(&self) -> Weak<TextPropertyTable> {
        Rc::downgrade(&self.storage.borrow().text_props)
    }

    pub(crate) fn text_property_table_identity(&self) -> usize {
        Rc::as_ptr(&self.storage.borrow().text_props) as usize
    }

    pub(crate) fn trace_text_prop_roots_with(&self, visit: &mut dyn FnMut(Value)) {
        let storage = self.storage.borrow();
        storage.text_props.for_each_root(&mut *visit);
        storage.prop_dict.for_each_root(&mut *visit);
        storage.prop_tree.for_each_escaped_root(&mut *visit);
        let epoch = storage.content_epoch;
        let tick = storage.text_props.syntax_prop_tick();
        for entry in storage.syntax_byte_run_memo.borrow_mut().iter_mut() {
            if entry.epoch == epoch && entry.tick == tick {
                if let Some(value) = entry.value {
                    visit(value);
                }
            } else {
                *entry = SyntaxByteRunMemoEntry::default();
            }
        }
        for entry in storage.syntax_char_run_memo.borrow_mut().iter_mut() {
            if entry.epoch == epoch && entry.tick == tick {
                if let Some(value) = entry.value {
                    visit(value);
                }
            } else {
                *entry = SyntaxCharRunMemoEntry::default();
            }
        }
    }

    /// Register a marker in this buffer. Updates `LispMarker` fields
    /// authoritatively (buffer/bytepos/charpos/insertion_type) and splices
    /// the marker into this buffer's intrusive chain at head.
    ///
    /// **Precondition:** `marker_ptr.data.next_marker_ptr()` is null, i.e.
    /// the marker is not currently on any chain. Callers re-binding a marker
    /// must `chain_unlink` from the old buffer first; the `debug_assert!` in
    /// `chain_splice_at_head` catches violations.
    ///
    /// # Safety
    /// `marker_ptr` must be a live `MarkerObj` allocated via
    /// `TaggedHeap::alloc_marker`, and must not currently be on any chain
    /// (`chain_unlink` first when re-binding). The body dereferences it.
    #[doc(hidden)]
    pub unsafe fn register_marker(
        &self,
        marker_ptr: *mut neovm_value::tagged::header::MarkerObj,
        buffer_id: BufferId,
        position: TextPositionAnchor,
        insertion_type: InsertionType,
    ) {
        // Update LispMarker so its fields are authoritative before the
        // chain ever exposes this marker.
        //
        // SAFETY: `marker_ptr` is a live MarkerObj allocated via
        // `TaggedHeap::alloc_marker`; writes through a raw pointer are
        // sound for the heap's lifetime. The chain precondition is
        // enforced by `chain_splice_at_head`'s debug_assert below.
        unsafe {
            (*marker_ptr).attach_to(buffer_id);
            set_marker_data_anchor((*marker_ptr).raw_data_unsynced_mut(), position);
            (*marker_ptr).set_last_position_valid(true);
            (*marker_ptr).set_insertion_type(insertion_type == InsertionType::After);
        }
        // SAFETY: `register_marker`'s contract is this splice's contract.
        unsafe { self.chain_splice_at_head(marker_ptr) };
    }

    /// 若 GC 在上次访问后实际摘除过死亡 Marker，则从存活 `markers_head` 链安全对账 `marker_table`。
    fn ensure_marker_table_reconciled(storage: &mut BufferTextStorage) {
        let gc_epoch = neovm_value::gc_marker_unchain_epoch();
        if storage.marker_table.seen_gc_epoch() == gc_epoch {
            return;
        }
        let mut live = Vec::new();
        let mut curr = storage.markers_head;
        unsafe {
            while !curr.is_null() {
                live.push(curr);
                curr = (*curr).next_marker_ptr();
            }
            storage.marker_table.reconcile_live_ptrs(&live);
        }
        if storage.marker_lazy_registered {
            unregister_lazy_marker_storage(&storage.marker_owner_bufs);
            neovm_value::marker_lazy_tables_dec();
            storage.marker_lazy_registered = false;
        }
    }

    fn note_marker_lazy_state(&self, storage: &mut BufferTextStorage, became_pending: bool) {
        if became_pending && !storage.marker_lazy_registered {
            let weak = Rc::downgrade(&self.storage);
            register_lazy_marker_storage(&storage.marker_owner_bufs, &weak);
            neovm_value::marker_lazy_tables_inc();
            storage.marker_lazy_registered = true;
        } else if !storage.marker_table.has_pending_lazy() && storage.marker_lazy_registered {
            unregister_lazy_marker_storage(&storage.marker_owner_bufs);
            neovm_value::marker_lazy_tables_dec();
            storage.marker_lazy_registered = false;
        }
    }

    fn flush_marker_table_if_pending(&self, storage: &mut BufferTextStorage) {
        Self::ensure_marker_table_reconciled(storage);
        if storage.marker_table.has_pending_lazy() {
            unsafe {
                storage.marker_table.flush_all_to_objs();
            }
        }
        self.note_marker_lazy_state(storage, false);
    }

    /// Walk the chain and invoke `f` with each node's raw pointer. The pdump
    /// needs the node identity, not only the payload, to assign dump-local
    /// marker ids from one table shared with Lisp marker Values.
    ///
    /// SAFETY: walks live chain-owned MarkerObj pointers from
    /// `storage.markers_head` until null; each `(*curr).data` reference
    /// stays valid for the duration of the call because the GC sweep
    /// runs `unchain_dead_markers` between mark and free.
    pub(crate) fn chain_walk_nodes<F: FnMut(*mut neovm_value::tagged::header::MarkerObj)>(
        &self,
        mut f: F,
    ) {
        {
            let mut storage = self.storage.borrow_mut();
            self.flush_marker_table_if_pending(&mut storage);
        }
        let storage = self.storage.borrow();
        let mut curr = storage.markers_head;
        unsafe {
            while !curr.is_null() {
                f(curr);
                curr = (*curr).next_marker_ptr();
            }
        }
    }

    /// Return GNU `record_marker_adjustments` entries for markers whose
    /// Lisp character positions are in the deleted range `[from, to]`.
    pub(crate) fn marker_adjustments_for_delete(
        &self,
        range: TextEditRange,
    ) -> Vec<(neovm_value::value::Value, i64)> {
        let mut storage = self.storage.borrow_mut();
        Self::ensure_marker_table_reconciled(&mut storage);
        unsafe { storage.marker_table.adjustments_for_delete(range) }
    }

    /// GNU `attach_marker's position write (src/marker.c): `m->charpos' and
    /// `m->bytepos', and nothing else.
    /// # Safety
    /// `marker` is a live `MarkerObj` on this buffer's chain. The caller
    /// roots it for the duration of the write.
    pub(crate) unsafe fn move_marker_ptr_to_anchor(
        &self,
        marker: *mut neovm_value::tagged::header::MarkerObj,
        position: TextPositionAnchor,
    ) {
        let mut storage = self.storage.borrow_mut();
        Self::ensure_marker_table_reconciled(&mut storage);
        // SAFETY: `marker` is a live GC-owned MarkerObj that the caller has
        // established is on THIS buffer's chain, so the heap still owns the
        // allocation and the write targets chain-owned fields only.
        unsafe {
            set_marker_data_anchor((*marker).raw_data_unsynced_mut(), position);
            (*marker).set_last_position_valid(true);
        }
        storage.marker_table.move_entry(marker, position);
    }

    /// Read a chained marker's position anchor and insertion type directly
    /// from its payload. `None` when the marker is detached from every chain
    /// (GNU `marker_position` reports nil for an unchained marker).
    /// # Safety
    /// `marker` is null, or it is a live `MarkerObj` the caller roots for
    /// the duration of the read.
    pub(crate) unsafe fn marker_chain_anchor_of(
        &self,
        marker: *mut neovm_value::tagged::header::MarkerObj,
    ) -> Option<(TextPositionAnchor, InsertionType)> {
        if marker.is_null() {
            return None;
        }
        let storage = self.storage.borrow();
        if storage.marker_table.has_pending_lazy() {
            unsafe {
                let _ = storage.marker_table.sync_one_marker(marker);
            }
        }
        // SAFETY: the caller obtained `marker` from a live buffer-chain node
        // (or from a Lisp marker Value the chain keeps alive); only the
        // payload's own fields are read.
        unsafe {
            if !(*marker).chained() {
                return None;
            }
            let ins = if (*marker).insertion_type() {
                InsertionType::After
            } else {
                InsertionType::Before
            };
            // 上方已在持锁期间按需完成 `sync_one_marker(marker)`，此处读取权威坐标。
            Some((marker_data_anchor((*marker).raw_data_unsynced()), ins))
        }
    }

    /// Unlink `marker` from this buffer's chain by object identity: one walk
    /// that finds and splices it (GNU `unchain_marker` keeps the predecessor
    /// as it goes). Between GC cycles every chain node is live:
    /// `unchain_dead_markers` splices unmarked MarkerObjs out between the
    /// mark and sweep phases.
    ///
    /// Returns whether the marker was found.
    pub(crate) fn remove_marker_ptr(
        &self,
        marker: *mut neovm_value::tagged::header::MarkerObj,
    ) -> bool {
        let mut storage = self.storage.borrow_mut();
        Self::ensure_marker_table_reconciled(&mut storage);
        if storage.marker_table.has_pending_lazy() {
            unsafe {
                let _ = storage.marker_table.sync_one_marker(marker);
            }
        }
        let _ = storage.marker_table.remove_ptr(marker);
        self.note_marker_lazy_state(&mut storage, false);
        let mut prev: *mut neovm_value::tagged::header::MarkerObj = std::ptr::null_mut();
        let mut curr = storage.markers_head;
        // SAFETY: `curr` walks live chain-owned MarkerObj pointers from
        // `storage.markers_head`; `prev` is the previous node (null at the
        // head). Writes go to chain-owned links and the leaving marker's
        // own fields.
        unsafe {
            while !curr.is_null() {
                #[cfg(test)]
                MARKER_UNLINK_VISITS.with(|visits| visits.set(visits.get() + 1));
                let next = (*curr).next_marker_ptr();
                if curr == marker {
                    if prev.is_null() {
                        storage.markers_head = next;
                    } else {
                        (*prev).set_next_marker(next);
                    }
                    (*curr).set_next_marker(std::ptr::null_mut());
                    (*curr).set_chained(false);
                    (*curr).detach();
                    return true;
                }
                prev = curr;
                curr = next;
            }
        }
        false
    }

    #[cfg(feature = "test-support")]
    /// Return true iff `marker` is currently spliced into this buffer's chain.
    /// Used by BufferManager to pick the correct buffer when updating
    /// insertion type across buffers.
    pub(crate) fn has_marker_ptr(
        &self,
        marker: *mut neovm_value::tagged::header::MarkerObj,
    ) -> bool {
        let mut storage = self.storage.borrow_mut();
        Self::ensure_marker_table_reconciled(&mut storage);
        if storage.marker_table.resolve_ptr(marker).is_some() {
            return true;
        }
        let mut curr = storage.markers_head;
        // SAFETY: chain walks live chain-owned MarkerObj pointers until null.
        unsafe {
            while !curr.is_null() {
                if curr == marker {
                    return true;
                }
                curr = (*curr).next_marker_ptr();
            }
        }
        false
    }

    /// GNU insdel.c:1793: retain marker character positions after casing.
    /// Read the backend directly: stale marker byte anchors must never seed a
    /// character-to-byte conversion while this resynchronization is in flight.
    /// The caller exclusively owns this buffer's mutation, as for other edits.
    pub(crate) fn resync_marker_byte_positions(&self) {
        let mut storage = self.storage.borrow_mut();
        self.flush_marker_table_if_pending(&mut storage);
        let mut markers = Vec::new();
        let mut curr = storage.markers_head;
        // SAFETY: every non-null chain node is a live chain-owned MarkerObj;
        // the exclusive buffer edit keeps the chain and allocations alive.
        unsafe {
            while !curr.is_null() {
                markers.push(curr);
                curr = (*curr).next_marker_ptr();
            }
            markers.sort_unstable_by_key(|marker| (**marker).raw_data_unsynced().charpos);
            let mut cursor = storage.rope.cursor();
            for &marker in &markers {
                let position = (*marker).raw_data_unsynced().charpos;
                let byte = EmacsBytePos::new(cursor.char_to_byte(position.get()));
                set_marker_data_anchor(
                    (*marker).raw_data_unsynced_mut(),
                    TextPositionAnchor::new(position, byte),
                );
            }
            // 重建空间索引以匹配新字节坐标
            storage.marker_table.reconcile_live_ptrs(&markers);
        }
    }

    pub(crate) fn adjust_markers_for_insert_extent(
        &self,
        insert_pos: EmacsBytePos,
        extent: TextExtent,
    ) {
        if extent.emacs_bytes().is_empty() {
            return;
        }
        let mut storage = self.storage.borrow_mut();
        if storage.markers_head.is_null() && storage.marker_table.is_empty() {
            return;
        }
        Self::ensure_marker_table_reconciled(&mut storage);
        let became_pending =
            unsafe { storage.marker_table.adjust_for_insert(insert_pos, extent, false) };
        self.note_marker_lazy_state(&mut storage, became_pending);
    }

    /// Like normal insert marker adjustment, but ignores `insertion_type` for
    /// markers AT `insert_pos`. Used by the GNU-equivalent replace path, where
    /// markers that ended up at `from_byte` (after the prior delete collapsed
    /// inside-region markers there) must NOT advance past the inserted text —
    /// matching GNU `adjust_markers_for_replace` (insdel.c:341).
    pub(crate) fn adjust_markers_for_insert_extent_strict_after(
        &self,
        insert_pos: EmacsBytePos,
        extent: TextExtent,
    ) {
        if extent.emacs_bytes().is_empty() {
            return;
        }
        let mut storage = self.storage.borrow_mut();
        if storage.markers_head.is_null() && storage.marker_table.is_empty() {
            return;
        }
        Self::ensure_marker_table_reconciled(&mut storage);
        let became_pending =
            unsafe { storage.marker_table.adjust_for_insert(insert_pos, extent, true) };
        self.note_marker_lazy_state(&mut storage, became_pending);
    }

    pub(crate) fn adjust_markers_for_delete_range(&self, range: TextEditRange) {
        if range.is_empty() {
            return;
        }
        let mut storage = self.storage.borrow_mut();
        if storage.markers_head.is_null() && storage.marker_table.is_empty() {
            return;
        }
        Self::ensure_marker_table_reconciled(&mut storage);
        let became_pending = unsafe { storage.marker_table.adjust_for_delete(range) };
        self.note_marker_lazy_state(&mut storage, became_pending);
    }

    pub(crate) fn adjust_markers_for_replace_range(
        &self,
        old_range: TextEditRange,
        new_extent: TextExtent,
    ) {
        if old_range.is_empty() {
            self.adjust_markers_for_insert_extent(old_range.byte_start(), new_extent);
            return;
        }
        let mut storage = self.storage.borrow_mut();
        if storage.markers_head.is_null() && storage.marker_table.is_empty() {
            return;
        }
        Self::ensure_marker_table_reconciled(&mut storage);
        let became_pending =
            unsafe { storage.marker_table.adjust_for_replace(old_range, new_extent) };
        self.note_marker_lazy_state(&mut storage, became_pending);
    }

    pub(crate) fn advance_markers_at_position(&self, pos: EmacsBytePos, extent: TextExtent) {
        if extent.emacs_bytes().is_empty() {
            return;
        }
        let mut storage = self.storage.borrow_mut();
        Self::ensure_marker_table_reconciled(&mut storage);
        unsafe { storage.marker_table.advance_at_position(pos, extent) };
    }

    /// Unlink every chain node whose `LispMarker.buffer` is in `killed`.
    /// Sole entry point for kill-buffer marker cleanup: covers both the
    /// kill-root case (killed_set contains the root and all its
    /// indirects, so every marker on the shared chain matches) and the
    /// kill-indirect case (killed_set is just the dying indirect; root
    /// and sibling-indirect markers stay attached).
    pub(crate) fn remove_markers_for_buffers(&self, killed: &std::collections::HashSet<BufferId>) {
        let mut storage = self.storage.borrow_mut();
        // 先刷齐所有懒偏移，确保被摘除 Marker 的 `marker-last-position` 严格保留 GNU 语义
        self.flush_marker_table_if_pending(&mut storage);
        storage.mode_line_clipped.retain(|id| !killed.contains(id));
        storage.marker_owner_bufs.retain(|id| !killed.contains(id));
        let mut prev: *mut neovm_value::tagged::header::MarkerObj = std::ptr::null_mut();
        let mut curr = storage.markers_head;
        let mut remaining_live = Vec::new();
        // SAFETY: `curr` walks live chain-owned MarkerObj pointers installed
        // via `chain_splice_at_head`; `prev` is the previous node (null at the
        // head). Writes go to chain links and the leaving marker's fields.
        unsafe {
            while !curr.is_null() {
                let next = (*curr).next_marker_ptr();
                let belongs_to_killed = (*curr)
                    .buffer_id()
                    .map(|id| killed.contains(&id))
                    .unwrap_or(false);
                if belongs_to_killed {
                    if prev.is_null() {
                        storage.markers_head = next;
                    } else {
                        (*prev).set_next_marker(next);
                    }
                    (*curr).set_next_marker(std::ptr::null_mut());
                    (*curr).set_chained(false);
                    (*curr).detach();
                    // Preserve charpos/bytepos and last_position_valid so
                    // `marker-last-position` keeps GNU semantics across
                    // kill-buffer (cf. unchain_marker, marker.c:684).
                } else {
                    remaining_live.push(curr);
                    prev = curr;
                }
                curr = next;
            }
            storage.marker_table.reconcile_live_ptrs(&remaining_live);
        }
    }

    /// Retarget marker owners after `buffer-swap-text` moves this whole
    /// text object to another buffer. GNU swaps the marker chains with
    /// `struct buffer_text`, then rewrites each marker's `buffer` slot to
    /// the new owning buffer.
    pub(crate) fn retarget_markers_for_buffer_swap(&self, from: BufferId, to: BufferId) {
        let mut storage = self.storage.borrow_mut();
        self.flush_marker_table_if_pending(&mut storage);
        storage.wal.record_reset();
        for id in storage.marker_owner_bufs.iter_mut() {
            if *id == from {
                *id = to;
            }
        }
        if !storage.marker_owner_bufs.contains(&to) {
            storage.marker_owner_bufs.push(to);
        }
        let mut curr = storage.markers_head;
        // SAFETY: same intrusive-chain invariant as `chain_unlink`; each node
        // was linked through this BufferText and remains live while present.
        unsafe {
            while !curr.is_null() {
                if (*curr).buffer_id() == Some(from) {
                    (*curr).attach_to(to);
                }
                curr = (*curr).next_marker_ptr();
            }
        }
    }

    /// Raw pointer to the `markers_head` slot inside this buffer's
    /// storage. ONLY for GC use — bypasses RefCell's runtime borrow
    /// checks. Callers must hold exclusive access to the tagged heap and
    /// have no outstanding storage borrows (GC is stop-the-world).
    ///
    /// Used by `TaggedHeap::unchain_dead_markers` to splice unmarked
    /// MarkerObj nodes out of the intrusive per-buffer chain before
    /// `sweep_objects` frees them.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) unsafe fn markers_head_slot_raw(
        &self,
    ) -> *mut *mut neovm_value::tagged::header::MarkerObj {
        let storage_ptr: *mut BufferTextStorage = self.storage.as_ptr();
        unsafe { &mut (*storage_ptr).markers_head as *mut _ }
    }

    /// Splice `marker` at the head of this buffer's marker chain.
    /// Overwrites `marker.next_marker` with the old head.
    /// Caller sets `marker.buffer` / `marker.bytepos` / `marker.charpos` —
    /// this helper only manipulates chain topology.
    ///
    /// **Precondition:** `marker.next_marker` must be null (marker is not
    /// currently on any chain). Violating this silently truncates the
    /// other chain. `debug_assert!` enforces it in debug builds.
    /// # Safety
    /// `marker` is a live `MarkerObj` allocated by `TaggedHeap::alloc_marker`,
    /// not currently on any chain, and not collected during this call.
    /// `next_marker` is null; a non-null link truncates the other chain.
    pub(crate) unsafe fn chain_splice_at_head(
        &self,
        marker: *mut neovm_value::tagged::header::MarkerObj,
    ) {
        let mut storage = self.storage.borrow_mut();
        Self::ensure_marker_table_reconciled(&mut storage);
        let old_head = storage.markers_head;
        let (anchor, maybe_buf_id) = unsafe {
            // SAFETY: `marker` must be a live MarkerObj allocated via
            // TaggedHeap::alloc_marker and not currently on any other chain
            // (see precondition above). Writing through the pointer is sound
            // because the heap retains ownership for the lifetime of the
            // MarkerObj.
            debug_assert!(
                (*marker).next_marker_ptr().is_null(),
                "chain_splice_at_head: marker is already on a chain"
            );
            debug_assert!(
                !(*marker).chained(),
                "chain_splice_at_head: marker is already flagged chained"
            );
            (*marker).set_next_marker(old_head);
            (*marker).set_chained(true);
            (
                marker_data_anchor((*marker).raw_data_unsynced()),
                (*marker).buffer_id(),
            )
        };
        storage.markers_head = marker;
        if let Some(buf_id) = maybe_buf_id {
            if !storage.marker_owner_bufs.contains(&buf_id) {
                storage.marker_owner_bufs.push(buf_id);
                if storage.marker_lazy_registered {
                    let weak = Rc::downgrade(&self.storage);
                    register_lazy_marker_storage(&[buf_id], &weak);
                }
            }
        }
        storage
            .marker_table
            .insert_entry(MarkerEntry::new(anchor, marker));
    }

    /// Unlink `marker` from this buffer's chain. Silent no-op if not present.
    /// Does NOT clear `marker.buffer` / positions — caller owns semantic cleanup.
    ///
    /// Unlike GNU `unchain_marker` (marker.c:684), which hard-asserts that
    /// the marker is in the chain, we tolerate absent markers. This is
    /// defensive: callers currently include code paths that may be
    /// double-invoked during GC sweep and kill-buffer cleanup in T8/T9.
    #[doc(hidden)]
    pub fn chain_unlink(&self, marker: *mut neovm_value::tagged::header::MarkerObj) {
        let mut storage = self.storage.borrow_mut();
        Self::ensure_marker_table_reconciled(&mut storage);
        if storage.marker_table.has_pending_lazy() {
            unsafe {
                let _ = storage.marker_table.sync_one_marker(marker);
            }
        }
        let _ = storage.marker_table.remove_ptr(marker);
        self.note_marker_lazy_state(&mut storage, false);
        let mut prev: *mut neovm_value::tagged::header::MarkerObj = std::ptr::null_mut();
        let mut curr = storage.markers_head;
        // SAFETY: `curr` walks live chain-owned MarkerObj pointers installed
        // via `chain_splice_at_head`; `prev` is the previous node (null at the
        // head). No read goes past a null terminator; mutations rewrite only
        // chain-owned links.
        unsafe {
            while !curr.is_null() {
                #[cfg(test)]
                MARKER_UNLINK_VISITS.with(|visits| visits.set(visits.get() + 1));
                let next = (*curr).next_marker_ptr();
                if curr == marker {
                    if prev.is_null() {
                        storage.markers_head = next;
                    } else {
                        (*prev).set_next_marker(next);
                    }
                    (*curr).set_next_marker(std::ptr::null_mut());
                    (*curr).set_chained(false);
                    return;
                }
                prev = curr;
                curr = next;
            }
        }
    }

    /// Walk the chain from head to tail, collecting raw pointers in order.
    /// Test-only helper.
    #[cfg(any(test, feature = "test-support"))]
    pub fn chain_walk_collect(&self) -> Vec<*mut neovm_value::tagged::header::MarkerObj> {
        let storage = self.storage.borrow();
        let mut out = Vec::new();
        let mut curr = storage.markers_head;
        // SAFETY: Same invariant as `chain_unlink` — `curr` walks live
        // chain-owned MarkerObj pointers from `storage.markers_head`
        // until a null terminator.
        unsafe {
            while !curr.is_null() {
                out.push(curr);
                curr = (*curr).next_marker_ptr();
            }
        }
        out
    }

    /// Remember a completed scan's endpoint as a reusable anchor, replacing
    /// round-robin once the ring is full.
    /// 0-based 字符位置转 0-based Emacs 字节位置：全 ASCII/Unibyte 缓冲 O(1)，
    /// 多字节缓冲走 Rope 原生 B+ 树单趟 `O(log N)`（纯 ASCII 叶内亦 O(1)）。
    #[inline]
    pub fn char_pos_to_emacs_byte_pos(&self, target: CharPos0) -> EmacsBytePos {
        #[cfg(test)]
        CHAR_POS_TO_EMACS_BYTE_POS_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        let storage = self.storage.borrow();
        let metrics = storage.metrics;
        if metrics.char_len().get() == metrics.emacs_byte_len().get() {
            return if target >= metrics.char_end() {
                metrics.emacs_byte_end()
            } else {
                EmacsBytePos::new(target.get())
            };
        }
        if target >= metrics.char_end() {
            return metrics.emacs_byte_end();
        }
        storage
            .leaf_cache
            .char_pos_to_emacs_byte_pos(&storage.rope, target)
    }

    /// GNU `Z == Z_BYTE`：当全文均为单字节字符时返回文本末尾字节位置，否则返回 `None`。
    #[inline]
    pub(crate) fn single_byte_chars_end(&self) -> Option<EmacsBytePos> {
        let metrics = self.storage.borrow().metrics;
        (metrics.char_len().get() == metrics.emacs_byte_len().get())
            .then(|| metrics.emacs_byte_end())
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn char_pos_to_emacs_byte_pos_no_alloc(&self, target: CharPos0) -> EmacsBytePos {
        self.storage.borrow().rope.char_pos_to_emacs_byte_pos(target)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn emacs_byte_pos_to_char_pos_no_alloc(&self, target: EmacsBytePos) -> CharPos0 {
        self.storage.borrow().rope.emacs_byte_pos_to_char_pos(target)
    }

    /// 0-based Emacs 字节位置转 0-based 字符位置：全 ASCII/Unibyte 缓冲 O(1)，
    /// 多字节缓冲走 Rope 原生 B+ 树单趟宽容 `O(log N)`（纯 ASCII 叶内 O(1)，续字节安全不 panic）。
    #[inline]
    pub fn emacs_byte_pos_to_char_pos(&self, target: EmacsBytePos) -> CharPos0 {
        let storage = self.storage.borrow();
        let metrics = storage.metrics;
        if metrics.char_len().get() == metrics.emacs_byte_len().get() {
            return if target >= metrics.emacs_byte_end() {
                metrics.char_end()
            } else {
                CharPos0::new(target.get())
            };
        }
        #[cfg(test)]
        MULTIBYTE_BYTE_TO_CHAR_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if target >= metrics.emacs_byte_end() {
            return metrics.char_end();
        }
        storage
            .leaf_cache
            .emacs_byte_pos_to_char_pos(&storage.rope, target)
    }

    #[cfg(test)]
    pub(crate) fn multibyte_byte_to_char_calls_for_test() -> usize {
        MULTIBYTE_BYTE_TO_CHAR_CALLS.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl fmt::Display for BufferText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.storage.borrow().rope.fmt(f)
    }
}

impl fmt::Debug for BufferText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferText")
            .field("emacs_byte_len", &self.emacs_byte_len().get())
            .field("chars", &self.char_count().get())
            .finish()
    }
}

#[cfg(test)]
static MULTIBYTE_BYTE_TO_CHAR_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
#[path = "buffer_text/tests/buffer_text_test.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/buffer_text_chain_test.rs"]
mod chain_test;

#[doc(hidden)]
impl SyntaxSafePositions {
    #[inline]
    pub fn key(&self) -> Option<SyntaxSafeKey> {
        self.key
    }
    #[inline]
    pub fn set_key(&mut self, value: Option<SyntaxSafeKey>) {
        self.key = value;
    }
    #[inline]
    pub fn points(&self) -> &Vec<usize> {
        &self.points
    }
    #[inline]
    pub fn points_mut(&mut self) -> &mut Vec<usize> {
        &mut self.points
    }
}

#[doc(hidden)]
impl SyntaxSafeKey {
    #[inline]
    pub const fn new(
        content_epoch: u64,
        syntax_prop_tick: u64,
        begv: usize,
        table_bits: usize,
        char_table_tick: u64,
        honor_props: bool,
        escape_quotes_ender: bool,
    ) -> Self {
        Self {
            content_epoch,
            syntax_prop_tick,
            begv,
            table_bits,
            char_table_tick,
            honor_props,
            escape_quotes_ender,
        }
    }
}
