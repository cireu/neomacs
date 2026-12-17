//! 持久化相对长度 `TextProps` 树（`PersistentPropTree`）与跨线程纯值快照（`TextPropsSnapshot`）。
//!
//! 基于通用内联定长 SoA [`SumTree`] 构建：
//! 1. **相对字符长度 `char_len`**：前部文本插删仅修改 1 个 `PropRun` 并上浮 3 层，后面 5 万区间 0 偏移改写；
//! 2. **$O(\log N)$ `all_fontified` 幺半群**：直接替代单区间 `verified_fontified_span` 缓存；
//! 3. **Escape-on-Expose 活体逃逸**：默认 `RunProps::Dict(PropDictId)`（0 cons 分配）；一旦被
//!    `text-properties-at` 暴露给 Elisp，原地升格为独占 `RunProps::EscapedPlist(Value)`，
//!    保证重复读 `eq`、`setcar` 跨对象隔离与 `put-text-property` 原地改格/头插尾共享 100% 匹配 GNU 31.1；
//! 4. **跨线程纯值快照 `TextPropsSnapshot`**：100% `Send + Sync`，零裸 `Value`，支持 `O(1)` `Arc` 克隆
//!    供后台 Layout / Rayon 3-Way `SpanScan` 无锁扫描。

use std::sync::Arc;

use smallvec::SmallVec;

use super::prop_dict::{PropDict, PropDictId, PropInsertOrder, PropStyleStore, ResolvedPropStyle};
use super::{Value, eq_value};
use crate::define_soa_summary;
use crate::sum_tree::{Bias, Dimension, SumTree, TreeItem};

define_soa_summary! {
    /// 持久化 TextProps 树的内联 SoA 幺半群摘要。
    pub struct PropTreeSummary / PropTreeSummarySoa {
        pub total_chars: usize,
        /// `&&` 幺半群：整棵子树全部已着色时为 `true`，供 O(log N) 定位首个未着色字符。
        pub all_fontified: bool,
        /// `|` 幺半群：聚合子树内所有出现过的属性域掩码（FACE/DISPLAY/INVISIBLE/SYNTAX 等）。
        pub domains: u16,
        /// 子树内是否存在已逃逸为活体 Lisp plist 的区间。
        pub has_escaped: bool,
    }
    zero = Self {
        total_chars: 0,
        all_fontified: true,
        domains: 0,
        has_escaped: false,
    };
    add(a, b) = Self {
        total_chars: a.total_chars + b.total_chars,
        all_fontified: a.all_fontified && b.all_fontified,
        domains: a.domains | b.domains,
        has_escaped: a.has_escaped || b.has_escaped,
    };
}

/// 寻址维度：按累计相对字符长度定位区间。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct PropCharDim(pub usize);

impl Dimension<PropTreeSummary> for PropCharDim {
    #[inline]
    fn from_summary(summary: &PropTreeSummary) -> Self {
        Self(summary.total_chars)
    }

    #[inline]
    fn add_summary(self, summary: &PropTreeSummary) -> Self {
        Self(self.0 + summary.total_chars)
    }
}

/// 单个属性区间的两态载荷：默认列存字典，仅在暴露裸 spine 后逃逸为独占活体 plist。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunProps {
    Dict(PropDictId),
    EscapedPlist(Value),
}

impl RunProps {
    #[inline]
    pub fn is_empty(self) -> bool {
        match self {
            Self::Dict(id) => id.is_empty(),
            Self::EscapedPlist(v) => v.is_nil(),
        }
    }

    #[inline]
    pub fn is_escaped(self) -> bool {
        matches!(self, Self::EscapedPlist(_))
    }
}

/// `PersistentPropTree` 的单个叶子段（仅存相对字符长度，无绝对坐标、无 parent 指针）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropRun {
    pub char_len: u32,
    pub props: RunProps,
    pub style: ResolvedPropStyle,
}

impl PropRun {
    #[inline]
    pub fn empty(char_len: u32) -> Self {
        Self {
            char_len,
            props: RunProps::Dict(PropDictId::EMPTY),
            style: ResolvedPropStyle::EMPTY,
        }
    }

    #[inline]
    pub fn with_dict(char_len: u32, id: PropDictId, style: ResolvedPropStyle) -> Self {
        Self {
            char_len,
            props: RunProps::Dict(id),
            style,
        }
    }

    /// 区间分裂时遵循 GNU `Fcopy_sequence` 拷贝边界：逃逸活体 plist 必须复制 cons spine 防止两段互踩。
    fn split_at(self, left_len: u32) -> (Self, Self) {
        debug_assert!(left_len > 0 && left_len < self.char_len);
        let right_len = self.char_len - left_len;
        let right_props = match self.props {
            RunProps::Dict(id) => RunProps::Dict(id),
            RunProps::EscapedPlist(plist) => RunProps::EscapedPlist(copy_plist_spine(plist)),
        };
        (
            Self {
                char_len: left_len,
                props: self.props,
                style: self.style,
            },
            Self {
                char_len: right_len,
                props: right_props,
                style: self.style,
            },
        )
    }

    #[inline]
    fn can_coalesce_with(&self, rhs: &Self) -> bool {
        // 已逃逸的活体区间保留各自独立 cons 链身份，不自动合并以免破坏外部持有的 `eq` 指针。
        match (self.props, rhs.props) {
            (RunProps::Dict(a), RunProps::Dict(b)) => {
                a == b && self.char_len.checked_add(rhs.char_len).is_some()
            }
            _ => false,
        }
    }
}

impl TreeItem for PropRun {
    type Summary = PropTreeSummary;

    #[inline]
    fn summary(&self) -> Self::Summary {
        PropTreeSummary {
            total_chars: self.char_len as usize,
            all_fontified: self.style.fontified,
            domains: self.style.domains,
            has_escaped: self.props.is_escaped(),
        }
    }
}

/// 纯值跨线程属性段（100% `Send + Sync`，零裸 `Value`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PurePropRun {
    pub char_len: u32,
    pub dict_id: PropDictId,
    pub style: ResolvedPropStyle,
}

static_assertions::assert_impl_all!(PurePropRun: Send, Sync, Copy);

impl TreeItem for PurePropRun {
    type Summary = PropTreeSummary;

    #[inline]
    fn summary(&self) -> Self::Summary {
        PropTreeSummary {
            total_chars: self.char_len as usize,
            all_fontified: self.style.fontified,
            domains: self.style.domains,
            has_escaped: false,
        }
    }
}

/// 跨线程强一致只读 TextProps MVCC 快照（$O(1)$ `Arc` 克隆，100% `Send + Sync`）。
#[derive(Clone, Debug)]
pub struct TextPropsSnapshot {
    tree: SumTree<PurePropRun>,
    styles: Arc<PropStyleStore>,
}

static_assertions::assert_impl_all!(TextPropsSnapshot: Send, Sync, Clone);

impl TextPropsSnapshot {
    pub fn empty() -> Self {
        Self {
            tree: SumTree::new(),
            styles: Arc::new(PropStyleStore::new()),
        }
    }

    #[inline]
    pub fn total_chars(&self) -> usize {
        self.tree.summary().total_chars
    }

    #[inline]
    pub fn all_fontified(&self) -> bool {
        self.tree.summary().all_fontified
    }

    #[inline]
    pub fn domains(&self) -> u16 {
        self.tree.summary().domains
    }

    /// $O(\log N)$ 查询字符位置 `char_pos` 所在的纯值属性段：返回 `(段起点, 段终点, PurePropRun)`。
    pub fn run_at_char(&self, char_pos: usize) -> Option<(usize, usize, PurePropRun)> {
        let (_, prefix, run) = self.tree.seek(PropCharDim(char_pos), Bias::Right)?;
        let start = prefix.total_chars;
        let end = start + run.char_len as usize;
        Some((start, end, *run))
    }

    /// $O(1)$ 从共享纯值表读取完整样式投影。
    #[inline]
    pub fn style_of(&self, id: PropDictId) -> ResolvedPropStyle {
        self.styles.get(id)
    }

    /// 顺序遍历所有纯值段（供 3-Way `SpanScan` 使用）。
    pub fn iter_runs(&self) -> impl Iterator<Item = &PurePropRun> {
        self.tree.iter()
    }

    /// $O(\log N)$ 在纯值快照内查找 `[from, to)` 中首个未着色字符位置（供后台 Layout 触发 `NeedFontify`）。
    pub fn first_unfontified_char_pos(&self, from: usize, to: usize) -> Option<usize> {
        if from >= to {
            return None;
        }
        let total = self.total_chars();
        if from >= total {
            return Some(from);
        }
        if self.all_fontified() {
            return (total < to).then_some(total);
        }
        let limit = to.min(total);
        let (mut idx, prefix, first_run) = self.tree.seek(PropCharDim(from), Bias::Right)?;
        let mut cursor_pos = prefix.total_chars;
        if !first_run.style.fontified {
            return Some(from);
        }
        cursor_pos += first_run.char_len as usize;
        idx += 1;
        while cursor_pos < limit {
            let run = self.tree.get(idx)?;
            if !run.style.fontified {
                return Some(cursor_pos);
            }
            cursor_pos += run.char_len as usize;
            idx += 1;
        }
        (limit < to).then_some(limit)
    }
}

/// Mutator 线程持有的持久化 TextProps 基表（底层双维护：`tree` + 同步投影 `pure_tree`）。
#[derive(Clone, Debug)]
pub struct PersistentPropTree {
    tree: SumTree<PropRun>,
    /// 纯值并行投影树（仅在写入时走相同 $O(\log N)$ `splice`，拍快照瞬间 $O(1)$ 零拷贝切给后台）。
    pure_tree: SumTree<PurePropRun>,
}

impl Default for PersistentPropTree {
    fn default() -> Self {
        Self::new()
    }
}

impl PersistentPropTree {
    pub fn new() -> Self {
        Self {
            tree: SumTree::new(),
            pure_tree: SumTree::new(),
        }
    }

    #[inline]
    pub fn total_chars(&self) -> usize {
        self.tree.summary().total_chars
    }

    #[inline]
    pub fn all_fontified(&self) -> bool {
        self.tree.summary().all_fontified
    }

    #[inline]
    pub fn domains(&self) -> u16 {
        self.tree.summary().domains
    }

    /// O(1) 切出跨线程 `Send + Sync` 的不可变属性快照（单次 `Arc::clone`）。
    #[inline]
    pub fn snapshot(&self, styles: Arc<PropStyleStore>) -> TextPropsSnapshot {
        TextPropsSnapshot {
            tree: self.pure_tree.clone(),
            styles,
        }
    }

    /// 单趟 $O(K)$ 批量构建持久化属性树与纯值投影树（供按需同步快照，彻底避免逐段 $O(K \log K)$ 重复 splice）。
    pub fn from_runs_bulk(runs: Vec<PropRun>) -> Self {
        if runs.is_empty() {
            return Self::new();
        }
        let mut coalesced: Vec<PropRun> = Vec::with_capacity(runs.len());
        for run in runs {
            if run.char_len == 0 {
                continue;
            }
            if let Some(last) = coalesced.last_mut()
                && last.can_coalesce_with(&run)
            {
                last.char_len += run.char_len;
            } else {
                coalesced.push(run);
            }
        }
        let pure_runs: Vec<PurePropRun> = coalesced
            .iter()
            .map(|r| PurePropRun {
                char_len: r.char_len,
                dict_id: match r.props {
                    RunProps::Dict(id) => id,
                    RunProps::EscapedPlist(_) => PropDictId::EMPTY,
                },
                style: r.style,
            })
            .collect();
        Self {
            tree: SumTree::from_vec_bulk(coalesced),
            pure_tree: SumTree::from_vec_bulk(pure_runs),
        }
    }

    /// 确保树总长度覆盖到 `object_len`（用空属性段补齐尾部，并与尾部已有空段自动合并防止碎片化）。
    pub fn ensure_len(&mut self, object_len: usize) {
        let cur = self.total_chars();
        if object_len <= cur {
            return;
        }
        let gap = (object_len - cur) as u32;
        if let Some(last_idx) = self.tree.len().checked_sub(1)
            && let Some(last) = self.tree.get(last_idx).copied()
            && last.props == RunProps::Dict(PropDictId::EMPTY)
            && let Some(merged_len) = last.char_len.checked_add(gap)
        {
            let merged = PropRun::empty(merged_len);
            self.replace_run_range(last_idx, last_idx + 1, vec![merged]);
            return;
        }
        self.tree.push(PropRun::empty(gap));
        self.pure_tree.push(PurePropRun {
            char_len: gap,
            dict_id: PropDictId::EMPTY,
            style: ResolvedPropStyle::EMPTY,
        });
    }

    /// $O(\log N)$ 文本插入：仅切分/扩张插入点 1 个 `PropRun`，后方 5 万区间 0 坐标改写。
    pub fn insert_chars(&mut self, pos: usize, len: usize) {
        if len == 0 {
            return;
        }
        let total = self.total_chars();
        if total == 0 {
            self.ensure_len(len);
            return;
        }
        let clamped = pos.min(total);
        if clamped == total {
            self.ensure_len(total + len);
            return;
        }
        let Some((idx, prefix, run)) = self.tree.seek(PropCharDim(clamped), Bias::Right) else {
            self.ensure_len(total + len);
            return;
        };
        let run = *run;
        let local = clamped - prefix.total_chars;
        let repl = if local == 0 {
            vec![PropRun::empty(len as u32), run]
        } else {
            let (l, r) = run.split_at(local as u32);
            vec![l, PropRun::empty(len as u32), r]
        };
        self.replace_run_range(idx, idx + 1, repl);
    }

    /// $O(\log N)$ 文本删除：精确裁剪 `[start, end)`，后方区间零坐标偏移。
    pub fn delete_chars(&mut self, start: usize, end: usize) {
        let total = self.total_chars();
        let lo = start.min(total);
        let hi = end.min(total);
        if lo >= hi {
            return;
        }
        let (start_idx, end_idx, mut repl) = self.collect_split_boundary(lo, hi);
        // 仅保留 `lo` 之前的前缀残片与 `hi` 之后的后缀残片，丢弃中间被删段
        repl.retain(|(tag, _)| *tag != BoundaryKind::Inside);
        let kept: Vec<PropRun> = repl.into_iter().map(|(_, r)| r).collect();
        self.replace_run_range(start_idx, end_idx, kept);
    }

    /// $O(\log N)$ 原地替换 `[start, start + old_len)` 为 `new_len` 字符。
    pub fn replace_chars(&mut self, start: usize, old_len: usize, new_len: usize) {
        if old_len > 0 {
            self.delete_chars(start, start.saturating_add(old_len));
        }
        if new_len > 0 {
            self.insert_chars(start, new_len);
        }
    }

    /// $O(\log N)$ 对 `[start, end)` 写入单个属性：
    /// - 对未逃逸 `Dict(id)` 走字典去重（0 cons 分配）；
    /// - 对已逃逸 `EscapedPlist(p)` 严格按 GNU `set_car` 原地改已有 key / 头插 `Fcons` 维护活体 spine！
    pub fn put_property(
        &mut self,
        start: usize,
        end: usize,
        object_len: usize,
        name: Value,
        value: Value,
        order: PropInsertOrder,
        dict: &mut PropDict,
    ) -> bool {
        if start >= end {
            return false;
        }
        self.ensure_len(object_len.max(end));
        let (start_idx, end_idx, parts) = self.collect_split_boundary(start, end);
        let mut changed = false;
        let mut out: Vec<PropRun> = Vec::with_capacity(parts.len());

        for (kind, mut run) in parts {
            if kind == BoundaryKind::Inside {
                match run.props {
                    RunProps::Dict(id) => {
                        let (new_id, c) = dict.put_property(id, name, value, order);
                        changed |= c;
                        run.props = RunProps::Dict(new_id);
                        run.style = dict.style_of(new_id);
                    }
                    RunProps::EscapedPlist(mut plist) => {
                        let c = plist_put_in_place(&mut plist, name, value, order);
                        changed |= c;
                        run.props = RunProps::EscapedPlist(plist);
                        run.style = ResolvedPropStyle::from_plist_value(plist);
                    }
                }
            }
            if let Some(last) = out.last_mut()
                && last.can_coalesce_with(&run)
            {
                last.char_len += run.char_len;
            } else {
                out.push(run);
            }
        }

        if changed {
            self.replace_run_range(start_idx, end_idx, out);
        }
        changed
    }

    /// $O(\log N)$ 移除 `[start, end)` 内的指定属性名列表。
    pub fn remove_properties(
        &mut self,
        start: usize,
        end: usize,
        names: &[Value],
        dict: &mut PropDict,
    ) -> bool {
        let total = self.total_chars();
        let lo = start.min(total);
        let hi = end.min(total);
        if lo >= hi || names.is_empty() {
            return false;
        }
        let (start_idx, end_idx, parts) = self.collect_split_boundary(lo, hi);
        let mut changed = false;
        let mut out: Vec<PropRun> = Vec::with_capacity(parts.len());

        for (kind, mut run) in parts {
            if kind == BoundaryKind::Inside {
                match run.props {
                    RunProps::Dict(mut id) => {
                        for &name in names {
                            let (nid, c) = dict.remove_property(id, name);
                            id = nid;
                            changed |= c;
                        }
                        run.props = RunProps::Dict(id);
                        run.style = dict.style_of(id);
                    }
                    RunProps::EscapedPlist(mut plist) => {
                        for &name in names {
                            changed |= plist_remove_in_place(&mut plist, name);
                        }
                        run.props = RunProps::EscapedPlist(plist);
                        run.style = ResolvedPropStyle::from_plist_value(plist);
                    }
                }
            }
            if let Some(last) = out.last_mut()
                && last.can_coalesce_with(&run)
            {
                last.char_len += run.char_len;
            } else {
                out.push(run);
            }
        }
        if changed {
            self.replace_run_range(start_idx, end_idx, out);
        }
        changed
    }

    /// $O(\log N)$ 整段覆写 `[start, end)` 的完整属性列表（`set-text-properties`）。
    pub fn set_properties(
        &mut self,
        start: usize,
        end: usize,
        object_len: usize,
        pairs: &[(Value, Value)],
        dict: &mut PropDict,
    ) {
        if start >= end {
            return;
        }
        self.ensure_len(object_len.max(end));
        let (start_idx, end_idx, parts) = self.collect_split_boundary(start, end);
        let new_id = dict.intern_pairs(pairs);
        let new_style = dict.style_of(new_id);
        let mut out: Vec<PropRun> = Vec::with_capacity(parts.len());
        let mut inside_len = 0u32;
        let mut after_parts = Vec::new();
        for (kind, run) in parts {
            match kind {
                BoundaryKind::Before => out.push(run),
                BoundaryKind::Inside => inside_len = inside_len.saturating_add(run.char_len),
                BoundaryKind::After => after_parts.push(run),
            }
        }
        if inside_len > 0 {
            let new_run = PropRun::with_dict(inside_len, new_id, new_style);
            if let Some(last) = out.last_mut()
                && last.can_coalesce_with(&new_run)
            {
                last.char_len += new_run.char_len;
            } else {
                out.push(new_run);
            }
        }
        for run in after_parts {
            if let Some(last) = out.last_mut()
                && last.can_coalesce_with(&run)
            {
                last.char_len += run.char_len;
            } else {
                out.push(run);
            }
        }
        self.replace_run_range(start_idx, end_idx, out);
    }

    /// 清空整棵树（用于 `set-buffer-multibyte` 或全替换重置）。
    pub fn clear(&mut self) {
        self.tree = SumTree::new();
        self.pure_tree = SumTree::new();
    }

    /// $O(\log N)$ 无分配读取字符位置 `pos` 的单个属性值（绝不触发 Escape-on-Expose）。
    pub fn get_property(&self, pos: usize, name: Value, dict: &PropDict) -> Option<Value> {
        let (_, _, run) = self.tree.seek(PropCharDim(pos), Bias::Right)?;
        match run.props {
            RunProps::Dict(id) => dict.get_property(id, name),
            RunProps::EscapedPlist(plist) => plist_get(plist, name),
        }
    }

    /// **Escape-on-Expose** 入口（对应 GNU `Ftext_properties_at`, `src/textprop.c:595`）：
    /// 若该区间仍为 `Dict(id)`，当场一次性物化该区间**独占**的活体 cons 链并原地升格为 `EscapedPlist`，
    /// 此后重复调用返回同一个 `eq` 指针，且 `setcar` 永不串染共享同一 `dict_id` 的其它区间或字符串。
    pub fn text_properties_at_escaped(&mut self, pos: usize, dict: &PropDict) -> Value {
        let Some((idx, _, run)) = self.tree.seek(PropCharDim(pos), Bias::Right) else {
            return Value::NIL;
        };
        let mut run = *run;
        match run.props {
            RunProps::EscapedPlist(plist) => plist,
            RunProps::Dict(id) if id.is_empty() => Value::NIL,
            RunProps::Dict(id) => {
                let owned_plist = dict.materialize_owned_plist(id);
                run.props = RunProps::EscapedPlist(owned_plist);
                self.replace_run_range(idx, idx + 1, vec![run]);
                owned_plist
            }
        }
    }

    /// $O(\log N)$ 查找 `[from, to)` 内第一个 `fontified == false` 的字符位置（跳过所有已着色子树）。
    pub fn first_unfontified_char_pos(&self, from: usize, to: usize) -> Option<usize> {
        if from >= to {
            return None;
        }
        let total = self.total_chars();
        if from >= total {
            return Some(from);
        }
        if self.all_fontified() {
            return (total < to).then_some(total);
        }
        let limit = to.min(total);
        let (mut idx, prefix, first_run) = self.tree.seek(PropCharDim(from), Bias::Right)?;
        let mut cursor_pos = prefix.total_chars;
        if !first_run.style.fontified {
            return Some(from);
        }
        cursor_pos += first_run.char_len as usize;
        idx += 1;
        while cursor_pos < limit {
            let run = self.tree.get(idx)?;
            if !run.style.fontified {
                return Some(cursor_pos);
            }
            cursor_pos += run.char_len as usize;
            idx += 1;
        }
        (limit < to).then_some(limit)
    }

    /// GC 根追踪：仅需追踪极少数已逃逸的 `EscapedPlist`（未逃逸项全由 `PropDict::for_each_root` 一次性覆盖）。
    pub fn for_each_escaped_root(&self, mut visit: impl FnMut(Value)) {
        if !self.tree.summary().has_escaped {
            return;
        }
        for run in self.tree.iter() {
            if let RunProps::EscapedPlist(plist) = run.props
                && !plist.is_nil()
            {
                visit(plist);
            }
        }
    }

    fn collect_split_boundary(
        &self,
        start: usize,
        end: usize,
    ) -> (usize, usize, Vec<(BoundaryKind, PropRun)>) {
        let Some((start_idx, prefix, _)) = self.tree.seek(PropCharDim(start), Bias::Right) else {
            return (self.tree.len(), self.tree.len(), Vec::new());
        };
        let mut parts = Vec::new();
        let mut idx = start_idx;
        let mut run_start = prefix.total_chars;
        while run_start < end {
            let Some(&run) = self.tree.get(idx) else {
                break;
            };
            let run_end = run_start + run.char_len as usize;
            let mut cur = run;
            let mut cur_start = run_start;
            if start > cur_start {
                let left_len = (start - cur_start) as u32;
                let (l, r) = cur.split_at(left_len);
                parts.push((BoundaryKind::Before, l));
                cur = r;
                cur_start = start;
            }
            if end < run_end {
                let inside_len = (end - cur_start) as u32;
                let (mid, r) = cur.split_at(inside_len);
                parts.push((BoundaryKind::Inside, mid));
                parts.push((BoundaryKind::After, r));
            } else {
                parts.push((BoundaryKind::Inside, cur));
            }
            run_start = run_end;
            idx += 1;
        }
        (start_idx, idx, parts)
    }

    fn replace_run_range(&mut self, start_idx: usize, end_idx: usize, repl: Vec<PropRun>) {
        let pure_repl: Vec<PurePropRun> = repl
            .iter()
            .map(|r| PurePropRun {
                char_len: r.char_len,
                dict_id: match r.props {
                    RunProps::Dict(id) => id,
                    RunProps::EscapedPlist(_) => PropDictId::EMPTY,
                },
                style: r.style,
            })
            .collect();
        self.tree = self.tree.splice_index_range(start_idx, end_idx, repl);
        self.pure_tree = self
            .pure_tree
            .splice_index_range(start_idx, end_idx, pure_repl);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundaryKind {
    Before,
    Inside,
    After,
}

fn copy_plist_spine(plist: Value) -> Value {
    if plist.is_nil() {
        return Value::NIL;
    }
    let mut items: SmallVec<[Value; 16]> = SmallVec::new();
    let mut tail = plist;
    while tail.is_cons() {
        let rest = tail.cons_cdr();
        if !rest.is_cons() {
            break;
        }
        items.push(tail.cons_car());
        items.push(rest.cons_car());
        tail = rest.cons_cdr();
    }
    Value::list_from_slice(&items)
}

fn plist_get(plist: Value, key: Value) -> Option<Value> {
    let mut tail = plist;
    while tail.is_cons() {
        let rest = tail.cons_cdr();
        if !rest.is_cons() {
            return None;
        }
        if eq_value(&tail.cons_car(), &key) {
            return Some(rest.cons_car());
        }
        tail = rest.cons_cdr();
    }
    None
}

fn plist_put_in_place(
    plist: &mut Value,
    key: Value,
    value: Value,
    order: PropInsertOrder,
) -> bool {
    let mut prev = Value::NIL;
    let mut tail = *plist;
    while tail.is_cons() {
        let rest = tail.cons_cdr();
        if !rest.is_cons() {
            break;
        }
        if eq_value(&tail.cons_car(), &key) {
            if eq_value(&rest.cons_car(), &value) {
                return false;
            }
            rest.set_car(value);
            return true;
        }
        prev = rest;
        tail = rest.cons_cdr();
    }
    match order {
        PropInsertOrder::Prepend => {
            let val_cell = Value::cons(value, *plist);
            *plist = Value::cons(key, val_cell);
        }
        PropInsertOrder::Append => {
            let val_cell = Value::cons(value, Value::NIL);
            let pair = Value::cons(key, val_cell);
            if prev.is_nil() {
                *plist = pair;
            } else {
                prev.set_cdr(pair);
            }
        }
    }
    true
}

fn plist_remove_in_place(plist: &mut Value, key: Value) -> bool {
    let mut prev_val_cell = Value::NIL;
    let mut tail = *plist;
    while tail.is_cons() {
        let rest = tail.cons_cdr();
        if !rest.is_cons() {
            break;
        }
        let next = rest.cons_cdr();
        if eq_value(&tail.cons_car(), &key) {
            if prev_val_cell.is_nil() {
                *plist = next;
            } else {
                prev_val_cell.set_cdr(next);
            }
            return true;
        }
        prev_val_cell = rest;
        tail = next;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistent_prop_tree_escape_on_expose_preserves_gnu_eq_and_isolation() {
        let mut dict = PropDict::new();
        let face = Value::symbol("face");
        let bold = Value::symbol("bold");
        let italic = Value::symbol("italic");
        let help = Value::symbol("help-echo");

        // 两个独立树写入相同属性，未逃逸前共享同一 PropDictId
        let mut t1 = PersistentPropTree::new();
        let mut t2 = PersistentPropTree::new();
        t1.put_property(0, 10, 10, face, bold, PropInsertOrder::Prepend, &mut dict);
        t2.put_property(0, 10, 10, face, bold, PropInsertOrder::Prepend, &mut dict);
        assert_eq!(dict.unique_len(), 1);
        assert!(!t1.tree.summary().has_escaped);

        // 1. 重复调用 text-properties-at 必须返回同一个 eq 指针（GNU src/textprop.c:595）
        let p1_a = t1.text_properties_at_escaped(0, &dict);
        let p1_b = t1.text_properties_at_escaped(0, &dict);
        assert!(eq_value(&p1_a, &p1_b), "repeated text-properties-at must be eq");

        // 2. 原地 setcar 改写 p1 的值格绝不能污染共享同一 PropDictId 的 t2！
        p1_a.cons_cdr().set_car(italic);
        assert!(eq_value(&t1.get_property(0, face, &dict).unwrap(), &italic));
        assert!(eq_value(&t2.get_property(0, face, &dict).unwrap(), &bold));

        // 3. 已逃逸区间上 put-text-property 改已有 key 原地改格（p1 同步可见且仍 eq）
        t1.put_property(0, 10, 10, face, bold, PropInsertOrder::Prepend, &mut dict);
        let p1_after = t1.text_properties_at_escaped(0, &dict);
        assert!(eq_value(&p1_a, &p1_after));
        assert!(eq_value(&p1_a.cons_cdr().cons_car(), &bold));

        // 4. 加新 key 头插共享原尾链：(eq (cddr new) old) => t
        t1.put_property(0, 10, 10, help, Value::fixnum(42), PropInsertOrder::Prepend, &mut dict);
        let p1_prepended = t1.text_properties_at_escaped(0, &dict);
        assert!(eq_value(&p1_prepended.cons_cdr().cons_cdr(), &p1_a));

        // 5. 区间分裂复制 spine：改前半段不污染后半段
        t1.put_property(0, 5, 10, face, italic, PropInsertOrder::Prepend, &mut dict);
        assert!(eq_value(&t1.get_property(2, face, &dict).unwrap(), &italic));
        assert!(eq_value(&t1.get_property(7, face, &dict).unwrap(), &bold));
    }

    #[test]
    fn persistent_prop_tree_relative_edits_snapshot_and_all_fontified_monoid() {
        let mut dict = PropDict::new();
        let fontified = Value::symbol("fontified");
        let face = Value::symbol("face");

        let mut tree = PersistentPropTree::new();
        tree.ensure_len(1000);
        assert!(!tree.all_fontified());
        assert_eq!(tree.first_unfontified_char_pos(0, 1000), Some(0));

        tree.put_property(0, 1000, 1000, fontified, Value::T, PropInsertOrder::Prepend, &mut dict);
        assert!(tree.all_fontified());
        assert_eq!(tree.first_unfontified_char_pos(0, 1000), None);

        // O(1) 拍取跨线程快照，后续写属性与插删绝不污染旧快照
        let snap = tree.snapshot(dict.style_store());
        assert!(snap.all_fontified());

        // 在开头插入 20 个未着色字符，后面 1000 字符零坐标重算
        tree.insert_chars(0, 20);
        assert_eq!(tree.total_chars(), 1020);
        assert!(!tree.all_fontified());
        assert_eq!(tree.first_unfontified_char_pos(0, 1020), Some(0));
        assert_eq!(tree.first_unfontified_char_pos(20, 1020), None);

        // 旧快照保持原样（1000 字符且全已着色），并可发送到后台线程安全读取
        let bg = std::thread::spawn(move || {
            assert_eq!(snap.total_chars(), 1000);
            assert!(snap.all_fontified());
            let (s, e, run) = snap.run_at_char(500).unwrap();
            assert_eq!((s, e), (0, 1000));
            assert!(run.style.fontified);
        });
        bg.join().unwrap();

        tree.put_property(500, 520, 1020, face, Value::symbol("bold"), PropInsertOrder::Prepend, &mut dict);
        tree.delete_chars(0, 20);
        assert_eq!(tree.total_chars(), 1000);
        assert!(tree.all_fontified());
        assert_eq!(tree.get_property(490, face, &dict), Some(Value::symbol("bold")));
    }
}
