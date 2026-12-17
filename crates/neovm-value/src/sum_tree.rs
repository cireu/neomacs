//! 通用 16 叉内联定长 SoA 持久化 B+ `SumTree<T>`。
//!
//! 为全栈物化视图与有序持久化索引提供统一底座：
//! - `neovm-value`：`TextProps` 相对长度属性树；
//! - `neovm-edit`：`TreeBlockModel` / `SumTreeView<M>` 通用增量视图适配器；
//! - `neovm-text`：`SearchBloomView`、`TrigramIndexView` 块长映射、`RegexMatchView`；
//! - `neomacs-layout-engine`：`BodyView` 虚拟化持久化排版块树。
//!
//! 设计特点：
//! 1. **零额外堆分配内联 SoA**：内部节点摘要数组由 [`define_soa_summary!`] 生成定长
//!    分离数组（如 `buf_bytes: [usize; 16]`），按单维 `seek` 仅扫 1~2 条 L1 Cache Line；
//! 2. **严格幺半群结合律（支持非交换边界拼接）**：`Summary::add(left, right)` 严守左右顺序，
//!    原生支持 `LongestLine`、`TrigramBloom`、`SyntaxDfa` 等边界拼接幺半群；
//! 3. **`Arc` 路径复制持久化**：`clone()` 为 $O(1)$；提供基于 B+ 树标准 `join` 的
//!    $O(\log N)$ `split`、`concat`、`splice_range` 与多点批量 `splice_patches`（未相交子树零拷贝直通）。

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

/// 内部节点与叶子最大分支/条目容量。
pub const SUM_TREE_B_MAX: usize = 16;
/// 非根节点最小填充度（保证树高严格 $O(\log_8 N)$，100 万条目仅 5~6 层）。
pub const SUM_TREE_B_MIN: usize = SUM_TREE_B_MAX / 2;

/// 寻找边界时的偏置方向（当累计维度恰好等于 `target` 时的切分点选择）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bias {
    /// 停在首个满足 `prefix + item >= target` 的条目之前（尽量靠左）。
    Left,
    /// 越过所有使 `prefix + item <= target` 的条目（尽量靠右）。
    Right,
}

/// 内联定长 SoA 摘要契约（`B = 16`）。
///
/// 推荐使用 [`define_soa_summary!`] 自动生成结构体与分离数组实现。
pub trait SoaSummary<const B: usize = SUM_TREE_B_MAX>:
    Copy + Default + PartialEq + Eq + fmt::Debug
{
    /// 内联定长 SoA 数组容器（栈/节点内平铺，零二次堆分配）。
    type Array: Copy + Default;

    /// 幺半群单位元（对任意 `x` 满足 `zero().add(x) == x && x.add(zero()) == x`）。
    fn zero() -> Self;

    /// 严格满足结合律的左右有序合并：`(a + b) + c == a + (b + c)`。
    fn add(self, rhs: Self) -> Self;

    fn get(arr: &Self::Array, idx: usize) -> Self;
    fn set(arr: &mut Self::Array, idx: usize, val: Self);
    fn shift_right(arr: &mut Self::Array, from: usize, len: usize);
    fn shift_left(arr: &mut Self::Array, from: usize, len: usize);
}

/// 放进 [`SumTree`] 的叶子条目契约。
pub trait TreeItem: Clone {
    type Summary: SoaSummary<SUM_TREE_B_MAX>;
    fn summary(&self) -> Self::Summary;
}

/// 单调非递减的寻址维度（供 `seek` / `split_at_dim` / `splice_range` 使用）。
pub trait Dimension<S>: Copy + Default + Ord {
    fn from_summary(summary: &S) -> Self;
    fn add_summary(self, summary: &S) -> Self;
}

/// 自动生成定长分离数组（Inline SoA）容器并实现 [`SoaSummary<16>`] 的声明宏。
///
/// 用法示例：
/// ```ignore
/// define_soa_summary! {
///     pub struct PropSummary / PropSummarySoa {
///         pub total_chars: usize,
///         pub all_fontified: bool,
///     }
///     zero = Self { total_chars: 0, all_fontified: true };
///     add(a, b) = Self {
///         total_chars: a.total_chars + b.total_chars,
///         all_fontified: a.all_fontified && b.all_fontified,
///     };
/// }
/// ```
#[macro_export]
macro_rules! define_soa_summary {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident / $soa:ident {
            $(
                $(#[$fmeta:meta])*
                $fvis:vis $field:ident : $fty:ty
            ),* $(,)?
        }
        zero = $zero_expr:expr;
        add($a:ident, $b:ident) = $add_expr:expr;
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        $vis struct $name {
            $(
                $(#[$fmeta])*
                $fvis $field: $fty,
            )*
        }

        #[derive(Clone, Copy, Debug)]
        $vis struct $soa {
            $(
                $fvis $field: [$fty; $crate::sum_tree::SUM_TREE_B_MAX],
            )*
        }

        impl Default for $soa {
            #[inline]
            fn default() -> Self {
                Self {
                    $(
                        $field: [Default::default(); $crate::sum_tree::SUM_TREE_B_MAX],
                    )*
                }
            }
        }

        impl $crate::sum_tree::SoaSummary<{ $crate::sum_tree::SUM_TREE_B_MAX }> for $name {
            type Array = $soa;

            #[inline]
            fn zero() -> Self {
                $zero_expr
            }

            #[inline]
            fn add(self, rhs: Self) -> Self {
                let $a = self;
                let $b = rhs;
                $add_expr
            }

            #[inline]
            fn get(arr: &Self::Array, idx: usize) -> Self {
                Self {
                    $(
                        $field: arr.$field[idx],
                    )*
                }
            }

            #[inline]
            fn set(arr: &mut Self::Array, idx: usize, val: Self) {
                $(
                    arr.$field[idx] = val.$field;
                )*
            }

            #[inline]
            fn shift_right(arr: &mut Self::Array, from: usize, len: usize) {
                for i in (from..len).rev() {
                    $(
                        arr.$field[i + 1] = arr.$field[i];
                    )*
                }
            }

            #[inline]
            fn shift_left(arr: &mut Self::Array, from: usize, len: usize) {
                for i in from..len {
                    $(
                        arr.$field[i - 1] = arr.$field[i];
                    )*
                }
            }
        }
    };
}

/// 内部节点与叶子的统一枚举（`Arc` 包装实现 $O(1)$ 快照与路径复制 CoW）。
#[derive(Clone)]
enum SumNode<T: TreeItem> {
    Leaf {
        len: u8,
        summary: T::Summary,
        items: [Option<T>; SUM_TREE_B_MAX],
    },
    Internal {
        height: u8,
        len: u8,
        item_count: usize,
        summary: T::Summary,
        child_summaries: <T::Summary as SoaSummary<SUM_TREE_B_MAX>>::Array,
        children: [Option<Arc<SumNode<T>>>; SUM_TREE_B_MAX],
    },
}

impl<T: TreeItem> SumNode<T> {
    #[inline]
    fn height(&self) -> u8 {
        match self {
            Self::Leaf { .. } => 0,
            Self::Internal { height, .. } => *height,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Leaf { len, .. } | Self::Internal { len, .. } => *len as usize,
        }
    }

    #[inline]
    fn item_count(&self) -> usize {
        match self {
            Self::Leaf { len, .. } => *len as usize,
            Self::Internal { item_count, .. } => *item_count,
        }
    }

    #[inline]
    fn summary(&self) -> T::Summary {
        match self {
            Self::Leaf { summary, .. } | Self::Internal { summary, .. } => *summary,
        }
    }

    fn leaf_from_slice(items_vec: Vec<T>) -> Self {
        debug_assert!(!items_vec.is_empty() && items_vec.len() <= SUM_TREE_B_MAX);
        let mut items: [Option<T>; SUM_TREE_B_MAX] = std::array::from_fn(|_| None);
        let mut summary = T::Summary::zero();
        let len = items_vec.len();
        for (i, item) in items_vec.into_iter().enumerate() {
            summary = summary.add(item.summary());
            items[i] = Some(item);
        }
        Self::Leaf {
            len: len as u8,
            summary,
            items,
        }
    }

    fn internal_from_children(children_vec: Vec<Arc<SumNode<T>>>) -> Self {
        debug_assert!(!children_vec.is_empty() && children_vec.len() <= SUM_TREE_B_MAX);
        let child_h = children_vec[0].height();
        let mut children: [Option<Arc<SumNode<T>>>; SUM_TREE_B_MAX] =
            std::array::from_fn(|_| None);
        let mut child_summaries = <T::Summary as SoaSummary<SUM_TREE_B_MAX>>::Array::default();
        let mut summary = T::Summary::zero();
        let mut item_count = 0usize;
        let len = children_vec.len();
        for (i, child) in children_vec.into_iter().enumerate() {
            debug_assert_eq!(child.height(), child_h);
            let cs = child.summary();
            T::Summary::set(&mut child_summaries, i, cs);
            summary = summary.add(cs);
            item_count += child.item_count();
            children[i] = Some(child);
        }
        Self::Internal {
            height: child_h + 1,
            len: len as u8,
            item_count,
            summary,
            child_summaries,
            children,
        }
    }

    fn clone_items_vec(&self) -> Vec<T> {
        match self {
            Self::Leaf { len, items, .. } => items[..*len as usize]
                .iter()
                .map(|x| x.as_ref().expect("valid leaf item").clone())
                .collect(),
            Self::Internal { .. } => unreachable!("expected leaf node"),
        }
    }

    fn clone_children_vec(&self) -> Vec<Arc<SumNode<T>>> {
        match self {
            Self::Internal { len, children, .. } => children[..*len as usize]
                .iter()
                .map(|c| Arc::clone(c.as_ref().expect("valid child")))
                .collect(),
            Self::Leaf { .. } => unreachable!("expected internal node"),
        }
    }

    fn recompute_internal_summary(
        len: usize,
        child_summaries: &<T::Summary as SoaSummary<SUM_TREE_B_MAX>>::Array,
    ) -> T::Summary {
        let mut acc = T::Summary::zero();
        for i in 0..len {
            acc = acc.add(T::Summary::get(child_summaries, i));
        }
        acc
    }
}

/// 持久化 16 叉内联定长 SoA B+ 树。
#[derive(Clone)]
pub struct SumTree<T: TreeItem> {
    root: Option<Arc<SumNode<T>>>,
}

impl<T: TreeItem> Default for SumTree<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: TreeItem + fmt::Debug> fmt::Debug for SumTree<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SumTree")
            .field("len", &self.len())
            .field("height", &self.height())
            .field("summary", &self.summary())
            .finish()
    }
}

impl<T: TreeItem> SumTree<T> {
    /// 构造空树。
    #[inline]
    pub const fn new() -> Self {
        Self { root: None }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    /// 树内叶子条目总数（$O(1)$ 根节点直读）。
    #[inline]
    pub fn len(&self) -> usize {
        self.root.as_ref().map_or(0, |r| r.item_count())
    }

    #[inline]
    pub fn height(&self) -> u8 {
        self.root.as_ref().map_or(0, |r| r.height())
    }

    /// 整棵树的总幺半群摘要（$O(1)$ 根节点直读）。
    #[inline]
    pub fn summary(&self) -> T::Summary {
        self.root
            .as_ref()
            .map_or_else(T::Summary::zero, |r| r.summary())
    }

    /// $O(N)$ 自底向上批量建树（均衡填充，适用于冷建、pdump 恢复与 Rayon 并行归约输出）。
    pub fn from_vec_bulk(items: Vec<T>) -> Self {
        if items.is_empty() {
            return Self::new();
        }
        let mut level: Vec<Arc<SumNode<T>>> = Vec::new();
        let total = items.len();
        let mut iter = items.into_iter();
        let mut remaining = total;
        while remaining > 0 {
            // 防止最后一片叶子下溢（< B_MIN）：当剩余量处于 (B_MAX, B_MAX + B_MIN) 时均分最后两片。
            let take = if remaining <= SUM_TREE_B_MAX {
                remaining
            } else if remaining < SUM_TREE_B_MAX + SUM_TREE_B_MIN {
                remaining / 2
            } else {
                SUM_TREE_B_MAX
            };
            let chunk: Vec<T> = iter.by_ref().take(take).collect();
            remaining -= take;
            level.push(Arc::new(SumNode::leaf_from_slice(chunk)));
        }

        while level.len() > 1 {
            let mut next_level = Vec::new();
            let mut rem = level.len();
            let mut it = level.into_iter();
            while rem > 0 {
                let take = if rem <= SUM_TREE_B_MAX {
                    rem
                } else if rem < SUM_TREE_B_MAX + SUM_TREE_B_MIN {
                    rem / 2
                } else {
                    SUM_TREE_B_MAX
                };
                let group: Vec<Arc<SumNode<T>>> = it.by_ref().take(take).collect();
                rem -= take;
                next_level.push(Arc::new(SumNode::internal_from_children(group)));
            }
            level = next_level;
        }
        Self {
            root: level.into_iter().next(),
        }
    }

    /// 从任意迭代器 $O(N)$ 批量构建。
    pub fn from_iter_bulk(iter: impl IntoIterator<Item = T>) -> Self {
        Self::from_vec_bulk(iter.into_iter().collect())
    }

    /// $O(\log N)$ 尾部追加单个条目。
    pub fn push(&mut self, item: T) {
        let Some(root) = self.root.take() else {
            self.root = Some(Arc::new(SumNode::leaf_from_slice(vec![item])));
            return;
        };
        let (left, overflow) = push_right_node(root, item);
        self.root = Some(match overflow {
            None => left,
            Some(right) => Arc::new(SumNode::internal_from_children(vec![left, right])),
        });
    }

    /// $O(\log N)$ 合并两棵任意高度的持久化 `SumTree`（严格保持 B+ 树平衡与填充度不变式）。
    pub fn concat(left: Self, right: Self) -> Self {
        match (left.root, right.root) {
            (None, r) => Self { root: r },
            (l, None) => Self { root: l },
            (Some(l), Some(r)) => Self {
                root: Some(join_roots(l, r)),
            },
        }
    }

    /// 按单调维度 `D` 在 $O(\log N)$ 内查找定位，返回 `(条目索引, 该条目前缀摘要, 条目引用)`。
    pub fn seek<D: Dimension<T::Summary>>(
        &self,
        target: D,
        bias: Bias,
    ) -> Option<(usize, T::Summary, &T)> {
        let mut node = self.root.as_ref()?.as_ref();
        let mut item_offset = 0usize;
        let mut prefix = T::Summary::zero();
        let mut prefix_dim = D::default();

        loop {
            match node {
                SumNode::Internal {
                    len,
                    child_summaries,
                    children,
                    ..
                } => {
                    let n = *len as usize;
                    let mut chosen = None;
                    for i in 0..n {
                        let cs = T::Summary::get(child_summaries, i);
                        let end_dim = prefix_dim.add_summary(&cs);
                        let stop = match bias {
                            Bias::Left => end_dim >= target,
                            Bias::Right => end_dim > target,
                        };
                        if stop {
                            chosen = Some(i);
                            break;
                        }
                        prefix = prefix.add(cs);
                        prefix_dim = end_dim;
                        item_offset += children[i].as_ref().expect("valid child").item_count();
                    }
                    let Some(chosen) = chosen else {
                        return None;
                    };
                    node = children[chosen].as_ref().expect("valid child").as_ref();
                }
                SumNode::Leaf { len, items, .. } => {
                    let n = *len as usize;
                    for i in 0..n {
                        let item = items[i].as_ref().expect("valid item");
                        let s = item.summary();
                        let end_dim = prefix_dim.add_summary(&s);
                        let hit = match bias {
                            Bias::Left => end_dim >= target,
                            Bias::Right => end_dim > target,
                        };
                        if hit {
                            return Some((item_offset + i, prefix, item));
                        }
                        prefix = prefix.add(s);
                        prefix_dim = end_dim;
                    }
                    return None;
                }
            }
        }
    }

    /// 按条目序号 `idx` 读取条目引用（$O(\log N)$）。
    pub fn get(&self, mut idx: usize) -> Option<&T> {
        let mut node = self.root.as_ref()?.as_ref();
        if idx >= node.item_count() {
            return None;
        }
        loop {
            match node {
                SumNode::Leaf { items, .. } => return items[idx].as_ref(),
                SumNode::Internal { len, children, .. } => {
                    for i in 0..*len as usize {
                        let c = children[i].as_ref().expect("valid child");
                        let cnt = c.item_count();
                        if idx < cnt {
                            node = c.as_ref();
                            break;
                        }
                        idx -= cnt;
                    }
                }
            }
        }
    }

    /// $O(\log N)$ 在第 `split_idx` 个条目之前切分为 `(左子树, 右子树)`（未触及子树 100% `Arc` 共享）。
    pub fn split_at_index(&self, split_idx: usize) -> (Self, Self) {
        let total = self.len();
        if split_idx == 0 {
            return (Self::new(), self.clone());
        }
        if split_idx >= total {
            return (self.clone(), Self::new());
        }
        let (l, r) = split_node_at_index(Arc::clone(self.root.as_ref().unwrap()), split_idx);
        (Self { root: l }, Self { root: r })
    }

    /// $O(\log N)$ 按维度 `D` 与偏置 `bias` 切分为 `(左子树, 右子树)`。
    pub fn split_at_dim<D: Dimension<T::Summary>>(&self, target: D, bias: Bias) -> (Self, Self) {
        match self.seek(target, bias) {
            Some((idx, _, _)) => self.split_at_index(idx),
            None => (self.clone(), Self::new()),
        }
    }

    /// $O(\log N + k)$ 替换条目区间 `[start_idx..end_idx)` 为 `replacement`。
    pub fn splice_index_range(
        &self,
        start_idx: usize,
        end_idx: usize,
        replacement: Vec<T>,
    ) -> Self {
        debug_assert!(start_idx <= end_idx && end_idx <= self.len());
        let (left, rest) = self.split_at_index(start_idx);
        let (_, right) = rest.split_at_index(end_idx - start_idx);
        let mid = Self::from_vec_bulk(replacement);
        Self::concat(Self::concat(left, mid), right)
    }

    /// $O(P \log N + K)$ 多点批量增量替换（如 `ABCD → AFBCDE`）：
    /// `patches` 须按原树条目序号严格升序且互不重叠：`(start_idx, end_idx, replacement)`。
    /// 未相交区间整棵 `Arc` 子树零拷贝直通。
    pub fn splice_index_patches(&self, patches: &[(usize, usize, Vec<T>)]) -> Self {
        if patches.is_empty() {
            return self.clone();
        }
        let mut out = Self::new();
        let mut rest = self.clone();
        let mut consumed = 0usize;
        for (start, end, repl) in patches {
            debug_assert!(*start >= consumed && *start <= *end && *end <= self.len());
            let keep_len = *start - consumed;
            let (unchanged, after_keep) = rest.split_at_index(keep_len);
            let (_, after_drop) = after_keep.split_at_index(*end - *start);
            out = Self::concat(out, unchanged);
            if !repl.is_empty() {
                out = Self::concat(out, Self::from_vec_bulk(repl.clone()));
            }
            rest = after_drop;
            consumed = *end;
        }
        Self::concat(out, rest)
    }

    /// 零分配正向遍历全部叶子条目。
    pub fn iter(&self) -> SumTreeIter<'_, T> {
        SumTreeIter::new(self)
    }

    /// 展平为 `Vec<T>`（主要用于测试或序列化）。
    pub fn to_vec(&self) -> Vec<T> {
        self.iter().cloned().collect()
    }

    /// 校验全部 B+ 树结构与幺半群摘要不变式（供测试与 proptest 断言）。
    #[cfg(any(test, feature = "test-support"))]
    pub fn assert_invariants(&self) {
        if let Some(root) = self.root.as_ref() {
            let _ = assert_sum_node_invariants(root, true);
        }
    }
}

/// 零堆分配正向游标迭代器（栈帧深度 <= 10）。
pub struct SumTreeIter<'a, T: TreeItem> {
    stack: [Option<(&'a SumNode<T>, usize)>; 10],
    depth: usize,
}

impl<'a, T: TreeItem> SumTreeIter<'a, T> {
    fn new(tree: &'a SumTree<T>) -> Self {
        let mut it = Self {
            stack: [None; 10],
            depth: 0,
        };
        if let Some(root) = tree.root.as_ref() {
            it.push_leftmost(root.as_ref());
        }
        it
    }

    fn push_leftmost(&mut self, mut node: &'a SumNode<T>) {
        loop {
            self.stack[self.depth] = Some((node, 0));
            self.depth += 1;
            match node {
                SumNode::Leaf { .. } => break,
                SumNode::Internal { children, .. } => {
                    node = children[0].as_ref().expect("valid leftmost child").as_ref();
                }
            }
        }
    }
}

impl<'a, T: TreeItem> Iterator for SumTreeIter<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        while self.depth > 0 {
            let top = self.depth - 1;
            let (node, idx) = self.stack[top].expect("valid stack frame");
            match node {
                SumNode::Leaf { len, items, .. } => {
                    if idx < *len as usize {
                        self.stack[top] = Some((node, idx + 1));
                        return items[idx].as_ref();
                    }
                    self.depth -= 1;
                }
                SumNode::Internal { len, children, .. } => {
                    let next_child = idx + 1;
                    if next_child < *len as usize {
                        self.stack[top] = Some((node, next_child));
                        let child = children[next_child].as_ref().expect("valid child").as_ref();
                        self.push_leftmost(child);
                    } else {
                        self.depth -= 1;
                    }
                }
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// 内部持久化树操作原语（严格维持 B_MIN..=B_MAX 填充与高度平衡）
// ---------------------------------------------------------------------------

fn push_right_node<T: TreeItem>(
    mut node: Arc<SumNode<T>>,
    item: T,
) -> (Arc<SumNode<T>>, Option<Arc<SumNode<T>>>) {
    match Arc::make_mut(&mut node) {
        SumNode::Leaf {
            len,
            summary,
            items,
        } => {
            let n = *len as usize;
            if n < SUM_TREE_B_MAX {
                *summary = summary.add(item.summary());
                items[n] = Some(item);
                *len = (n + 1) as u8;
                (node, None)
            } else {
                let mut all: Vec<T> = Vec::with_capacity(SUM_TREE_B_MAX + 1);
                for slot in items.iter_mut().take(n) {
                    all.push(slot.take().expect("valid leaf item"));
                }
                all.push(item);
                let right = all.split_off(SUM_TREE_B_MIN);
                (
                    Arc::new(SumNode::leaf_from_slice(all)),
                    Some(Arc::new(SumNode::leaf_from_slice(right))),
                )
            }
        }
        SumNode::Internal {
            len,
            item_count,
            summary,
            child_summaries,
            children,
            ..
        } => {
            let last_idx = *len as usize - 1;
            let last_child = children[last_idx].take().expect("valid last child");
            let old_count = last_child.item_count();
            let (new_left, overflow) = push_right_node(last_child, item);
            match overflow {
                None => {
                    let s = new_left.summary();
                    *item_count = *item_count - old_count + new_left.item_count();
                    T::Summary::set(child_summaries, last_idx, s);
                    children[last_idx] = Some(new_left);
                    *summary = SumNode::<T>::recompute_internal_summary(*len as usize, child_summaries);
                    (node, None)
                }
                Some(new_right) => {
                    let n = *len as usize;
                    if n < SUM_TREE_B_MAX {
                        *item_count =
                            *item_count - old_count + new_left.item_count() + new_right.item_count();
                        T::Summary::set(child_summaries, last_idx, new_left.summary());
                        T::Summary::set(child_summaries, n, new_right.summary());
                        children[last_idx] = Some(new_left);
                        children[n] = Some(new_right);
                        *len = (n + 1) as u8;
                        *summary = SumNode::<T>::recompute_internal_summary(*len as usize, child_summaries);
                        (node, None)
                    } else {
                        let mut all = Vec::with_capacity(SUM_TREE_B_MAX + 1);
                        for i in 0..last_idx {
                            all.push(children[i].take().expect("valid child"));
                        }
                        all.push(new_left);
                        all.push(new_right);
                        let right = all.split_off(SUM_TREE_B_MIN);
                        (
                            Arc::new(SumNode::internal_from_children(all)),
                            Some(Arc::new(SumNode::internal_from_children(right))),
                        )
                    }
                }
            }
        }
    }
}

/// 合并两个合法树根（高度任意），始终返回满足全部不变式的单一合法树根。
fn join_roots<T: TreeItem>(left: Arc<SumNode<T>>, right: Arc<SumNode<T>>) -> Arc<SumNode<T>> {
    let (a, b) = join_subtrees(left, right);
    match b {
        None => a,
        Some(right_node) => Arc::new(SumNode::internal_from_children(vec![a, right_node])),
    }
}

/// 合并两棵子树，返回 1 个或 2 个同高节点；若返回 2 个，两者必然均满足 `len >= B_MIN`。
fn join_subtrees<T: TreeItem>(
    left: Arc<SumNode<T>>,
    right: Arc<SumNode<T>>,
) -> (Arc<SumNode<T>>, Option<Arc<SumNode<T>>>) {
    match left.height().cmp(&right.height()) {
        Ordering::Equal => join_same_height(left, right),
        Ordering::Greater => {
            // `left` 更高：把 `right` 合并进 `left` 的最右孩子
            let mut children = left.clone_children_vec();
            let last = children.pop().expect("internal node has children");
            let (j1, j2) = join_subtrees(last, right);
            children.push(j1);
            if let Some(extra) = j2 {
                children.push(extra);
            }
            wrap_internal_children(children)
        }
        Ordering::Less => {
            // `right` 更高：把 `left` 合并进 `right` 的最左孩子
            let mut children = right.clone_children_vec();
            let first = children.remove(0);
            let (j1, j2) = join_subtrees(left, first);
            let mut merged = Vec::with_capacity(children.len() + 2);
            merged.push(j1);
            if let Some(extra) = j2 {
                merged.push(extra);
            }
            merged.extend(children);
            wrap_internal_children(merged)
        }
    }
}

fn join_same_height<T: TreeItem>(
    left: Arc<SumNode<T>>,
    right: Arc<SumNode<T>>,
) -> (Arc<SumNode<T>>, Option<Arc<SumNode<T>>>) {
    match (left.as_ref(), right.as_ref()) {
        (SumNode::Leaf { .. }, SumNode::Leaf { .. }) => {
            let total = left.len() + right.len();
            if total <= SUM_TREE_B_MAX {
                let mut items = left.clone_items_vec();
                items.extend(right.clone_items_vec());
                (Arc::new(SumNode::leaf_from_slice(items)), None)
            } else if left.len() < SUM_TREE_B_MIN || right.len() < SUM_TREE_B_MIN {
                let mut items = left.clone_items_vec();
                items.extend(right.clone_items_vec());
                let mid = items.len() / 2;
                let rhs = items.split_off(mid);
                (
                    Arc::new(SumNode::leaf_from_slice(items)),
                    Some(Arc::new(SumNode::leaf_from_slice(rhs))),
                )
            } else {
                (left, Some(right))
            }
        }
        (SumNode::Internal { .. }, SumNode::Internal { .. }) => {
            let total = left.len() + right.len();
            if total <= SUM_TREE_B_MAX {
                let mut children = left.clone_children_vec();
                children.extend(right.clone_children_vec());
                (Arc::new(SumNode::internal_from_children(children)), None)
            } else if left.len() < SUM_TREE_B_MIN || right.len() < SUM_TREE_B_MIN {
                let mut children = left.clone_children_vec();
                children.extend(right.clone_children_vec());
                let mid = children.len() / 2;
                let rhs = children.split_off(mid);
                (
                    Arc::new(SumNode::internal_from_children(children)),
                    Some(Arc::new(SumNode::internal_from_children(rhs))),
                )
            } else {
                (left, Some(right))
            }
        }
        _ => unreachable!("same height guarantees same node variant"),
    }
}

fn wrap_internal_children<T: TreeItem>(
    mut children: Vec<Arc<SumNode<T>>>,
) -> (Arc<SumNode<T>>, Option<Arc<SumNode<T>>>) {
    debug_assert!(!children.is_empty());
    if children.len() == 1 {
        return (children.pop().unwrap(), None);
    }
    if children.len() <= SUM_TREE_B_MAX {
        (Arc::new(SumNode::internal_from_children(children)), None)
    } else {
        let mid = children.len() / 2;
        let rhs = children.split_off(mid);
        (
            Arc::new(SumNode::internal_from_children(children)),
            Some(Arc::new(SumNode::internal_from_children(rhs))),
        )
    }
}

/// 将任意合法子树在条目索引 `split_idx` 处切分为两棵独立合法的树根（可能为 `None`）。
fn split_node_at_index<T: TreeItem>(
    node: Arc<SumNode<T>>,
    split_idx: usize,
) -> (Option<Arc<SumNode<T>>>, Option<Arc<SumNode<T>>>) {
    let total = node.item_count();
    if split_idx == 0 {
        return (None, Some(node));
    }
    if split_idx >= total {
        return (Some(node), None);
    }
    match node.as_ref() {
        SumNode::Leaf { .. } => {
            let mut left_items = node.clone_items_vec();
            let right_items = left_items.split_off(split_idx);
            (
                Some(Arc::new(SumNode::leaf_from_slice(left_items))),
                Some(Arc::new(SumNode::leaf_from_slice(right_items))),
            )
        }
        SumNode::Internal { len, children, .. } => {
            let n = *len as usize;
            let mut acc = 0usize;
            let mut target_child = 0usize;
            for i in 0..n {
                let cnt = children[i].as_ref().expect("valid child").item_count();
                if split_idx <= acc + cnt {
                    target_child = i;
                    break;
                }
                acc += cnt;
            }

            let child = Arc::clone(children[target_child].as_ref().expect("valid child"));
            let (mid_left, mid_right) = split_node_at_index(child, split_idx - acc);

            // 组装左侧合法子树
            let left_prefix = if target_child == 0 {
                None
            } else if target_child == 1 {
                Some(Arc::clone(children[0].as_ref().expect("valid child")))
            } else {
                let vec: Vec<_> = children[..target_child]
                    .iter()
                    .map(|c| Arc::clone(c.as_ref().expect("valid child")))
                    .collect();
                Some(Arc::new(SumNode::internal_from_children(vec)))
            };
            let left_root = match (left_prefix, mid_left) {
                (None, r) => r,
                (l, None) => l,
                (Some(l), Some(r)) => Some(join_roots(l, r)),
            };

            // 组装右侧合法子树
            let right_start = target_child + 1;
            let right_suffix = if right_start >= n {
                None
            } else if right_start + 1 == n {
                Some(Arc::clone(children[right_start].as_ref().expect("valid child")))
            } else {
                let vec: Vec<_> = children[right_start..n]
                    .iter()
                    .map(|c| Arc::clone(c.as_ref().expect("valid child")))
                    .collect();
                Some(Arc::new(SumNode::internal_from_children(vec)))
            };
            let right_root = match (mid_right, right_suffix) {
                (None, r) => r,
                (l, None) => l,
                (Some(l), Some(r)) => Some(join_roots(l, r)),
            };

            (left_root, right_root)
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
fn assert_sum_node_invariants<T: TreeItem>(node: &SumNode<T>, is_root: bool) -> (T::Summary, usize) {
    match node {
        SumNode::Leaf {
            len,
            summary,
            items,
        } => {
            let n = *len as usize;
            assert!(n <= SUM_TREE_B_MAX, "SumTree leaf overflow: {n}");
            if is_root {
                assert!(n >= 1, "SumTree root leaf must be non-empty");
            } else {
                assert!(n >= SUM_TREE_B_MIN, "SumTree leaf underflow: {n}");
            }
            let mut acc = T::Summary::zero();
            for i in 0..n {
                acc = acc.add(items[i].as_ref().expect("valid leaf item").summary());
            }
            assert_eq!(*summary, acc, "SumTree leaf summary diverged");
            (acc, n)
        }
        SumNode::Internal {
            height,
            len,
            item_count,
            summary,
            child_summaries,
            children,
        } => {
            let n = *len as usize;
            assert!(n <= SUM_TREE_B_MAX, "SumTree internal overflow: {n}");
            if is_root {
                assert!(n >= 2, "SumTree root internal must have >= 2 children, got {n}");
            } else {
                assert!(n >= SUM_TREE_B_MIN, "SumTree internal underflow: {n}");
            }
            let mut acc = T::Summary::zero();
            let mut cnt = 0usize;
            for i in 0..n {
                let c = children[i].as_ref().expect("valid child");
                assert_eq!(c.height() + 1, *height, "SumTree child height mismatch");
                let (cs, cc) = assert_sum_node_invariants(c, false);
                assert_eq!(T::Summary::get(child_summaries, i), cs, "child SoA summary mismatch");
                acc = acc.add(cs);
                cnt += cc;
            }
            assert_eq!(*summary, acc, "SumTree internal summary diverged");
            assert_eq!(*item_count, cnt, "SumTree internal item_count diverged");
            (acc, cnt)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    define_soa_summary! {
        #[derive(PartialOrd, Ord)]
        pub struct TestRunSummary / TestRunSummarySoa {
            pub len: usize,
            pub max_val: usize,
            pub all_even: bool,
        }
        zero = Self { len: 0, max_val: 0, all_even: true };
        add(a, b) = Self {
            len: a.len + b.len,
            max_val: if a.max_val >= b.max_val { a.max_val } else { b.max_val },
            all_even: a.all_even && b.all_even,
        };
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct TestRun {
        len: usize,
        val: usize,
    }

    impl TreeItem for TestRun {
        type Summary = TestRunSummary;

        fn summary(&self) -> Self::Summary {
            TestRunSummary {
                len: self.len,
                max_val: self.val,
                all_even: self.val % 2 == 0,
            }
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
    struct LenDim(usize);

    impl Dimension<TestRunSummary> for LenDim {
        fn from_summary(summary: &TestRunSummary) -> Self {
            Self(summary.len)
        }

        fn add_summary(self, summary: &TestRunSummary) -> Self {
            Self(self.0 + summary.len)
        }
    }

    #[test]
    fn sum_tree_bulk_push_split_concat_and_seek_preserve_invariants() {
        let items: Vec<TestRun> = (0..500)
            .map(|i| TestRun {
                len: (i % 7) + 1,
                val: i * 2,
            })
            .collect();
        let tree = SumTree::from_vec_bulk(items.clone());
        tree.assert_invariants();
        assert_eq!(tree.len(), 500);
        assert!(tree.summary().all_even);
        assert_eq!(tree.summary().max_val, 998);
        assert_eq!(tree.to_vec(), items);

        // 切分 + 合并还原，验证持久快照未被污染
        let snap = tree.clone();
        let (l, r) = tree.split_at_index(217);
        l.assert_invariants();
        r.assert_invariants();
        assert_eq!(l.len(), 217);
        assert_eq!(r.len(), 283);
        let rejoined = SumTree::concat(l, r);
        rejoined.assert_invariants();
        assert_eq!(rejoined.to_vec(), items);
        assert_eq!(snap.to_vec(), items);

        // 维度寻址与线性扫描逐一比对
        let total_len = tree.summary().len;
        let mut prefix = 0usize;
        for (idx, item) in items.iter().enumerate() {
            let (found_idx, found_prefix, found_item) =
                tree.seek(LenDim(prefix), Bias::Right).expect("seek hit");
            assert_eq!(found_idx, idx);
            assert_eq!(found_prefix.len, prefix);
            assert_eq!(found_item, item);
            prefix += item.len;
        }
        assert_eq!(prefix, total_len);
        assert!(tree.seek(LenDim(total_len), Bias::Right).is_none());
    }

    #[test]
    fn sum_tree_multi_point_splice_patches_and_random_ops_match_vec() {
        let mut model: Vec<TestRun> = (0..300)
            .map(|i| TestRun {
                len: (i % 5) + 1,
                val: i,
            })
            .collect();
        let mut tree = SumTree::from_vec_bulk(model.clone());
        tree.assert_invariants();

        // 模拟多点分散编辑 `ABCD -> AFBCDE`
        let patches = vec![
            (
                20,
                25,
                vec![TestRun { len: 10, val: 999 }, TestRun { len: 3, val: 888 }],
            ),
            (150, 150, vec![TestRun { len: 4, val: 777 }]),
            (280, 295, vec![]),
        ];
        tree = tree.splice_index_patches(&patches);
        for (s, e, repl) in patches.into_iter().rev() {
            model.splice(s..e, repl);
        }
        tree.assert_invariants();
        assert_eq!(tree.to_vec(), model);

        // 随机高压操作序列
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as usize
        };
        for step in 0..200 {
            let op = next() % 3;
            if op == 0 || model.is_empty() {
                let item = TestRun {
                    len: (next() % 11) + 1,
                    val: next() % 1000,
                };
                tree.push(item);
                model.push(item);
            } else if op == 1 {
                let a = next() % (model.len() + 1);
                let b = next() % (model.len() + 1);
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                let repl_len = next() % 12;
                let repl: Vec<TestRun> = (0..repl_len)
                    .map(|_| TestRun {
                        len: (next() % 9) + 1,
                        val: next() % 500,
                    })
                    .collect();
                tree = tree.splice_index_range(lo, hi, repl.clone());
                model.splice(lo..hi, repl);
            } else {
                let idx = next() % (model.len() + 1);
                let (l, r) = tree.split_at_index(idx);
                l.assert_invariants();
                r.assert_invariants();
                tree = SumTree::concat(l, r);
            }
            if step % 10 == 0 {
                tree.assert_invariants();
            }
            assert_eq!(tree.len(), model.len());
            let expected_len: usize = model.iter().map(|r| r.len).sum();
            let expected_max = model.iter().map(|r| r.val).max().unwrap_or(0);
            let expected_even = model.iter().all(|r| r.val % 2 == 0);
            assert_eq!(tree.summary().len, expected_len);
            assert_eq!(tree.summary().max_val, expected_max);
            assert_eq!(tree.summary().all_even, expected_even);
        }
        tree.assert_invariants();
        assert_eq!(tree.to_vec(), model);
    }
}
