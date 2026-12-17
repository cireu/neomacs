//! 两级自适应 Buffer Marker 空间索引（`MarkerTable`）。
//!
//! 彻底取代 GNU 侵入式单链表在每次 `insert` / `delete` / `replace` 上的 $O(M)$ 全链遍历：
//! - **小表（$M \le 32$，覆盖 95% 普通 Buffer）**：紧凑内联 `SmallVec<[MarkerEntry; 8]>`（全在 1~2 条
//!   L1 Cache Line 内），非移动 Marker 零堆解引用，移动项同步回写 `MarkerObj`；
//! - **大表（$M > 32$，重度 Org / Flymake / Eglot / Agent-Shell）**：32 叉有序双坐标
//!   **`MarkerShiftTree`**（支持 `(byte_delta, char_delta)` 子树 `lazy_shift` 与 `ptr -> leaf` 索引）：
//!   - 尾部打字（`pos > max_byte`）：$O(1)$ 直接跳过；
//!   - 中间插入/删除/替换：$O(\log_{32} M)$ 给右子树打懒偏移，$O(\log_{32} M + K)$ 精准摘取折叠项；
//!   - 单 Marker 读取（经 `Value::as_marker_data()` 懒回调）：沿 `ptr -> leaf` 向上爬 2~3 层
//!     累加 `lazy_shift` 即得精确坐标（$O(\log_{32} M)$，只读、不下推、不刷新其余 $M-1$ 个 Marker）；
//!   - GC 协同：凭全局 `gc_marker_unchain_epoch()` 与 `markers_head` 活链零开销对账，杜绝 UAF。

use neovm_value::tagged::header::MarkerObj;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use super::marker_data::{apply_marker_data_delta, set_marker_data_anchor};
use super::position::{CharPos0, EmacsBytePos, TextPositionAnchor};
use super::text::{TextEditRange, TextExtent, TextExtentDelta};

/// 小表自动升格为 32 叉 Shift B+ 树的阈值。
pub(crate) const MARKER_SMALL_CAP: usize = 32;
/// 仅在树缩水至此阈值以下时降级回小表，防止在 32 附近反复震荡。
const MARKER_DEMOTE_CAP: usize = 16;

const B_MAX: usize = 32;
const B_MIN: usize = B_MAX / 2;

/// 单条 Marker 索引项（不含 `insertion_type`：每次遇到 `== insert_pos` 时从 `MarkerObj` 现读，
/// 避免 `set-marker-insertion-type` 直接原地改位造成缓存漂移）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MarkerEntry {
    pub byte_pos: EmacsBytePos,
    pub char_pos: CharPos0,
    pub ptr: *mut MarkerObj,
}

impl MarkerEntry {
    #[inline]
    pub(crate) fn new(anchor: TextPositionAnchor, ptr: *mut MarkerObj) -> Self {
        Self {
            byte_pos: anchor.emacs_byte_pos(),
            char_pos: anchor.char_pos(),
            ptr,
        }
    }

    #[inline]
    pub(crate) fn anchor(self) -> TextPositionAnchor {
        TextPositionAnchor::new(self.char_pos, self.byte_pos)
    }

    #[inline]
    fn key(self) -> (usize, usize) {
        (self.byte_pos.get(), self.ptr as usize)
    }

    #[inline]
    fn apply_signed_delta(&mut self, db: isize, dc: isize) {
        self.byte_pos = EmacsBytePos::new((self.byte_pos.get() as isize + db) as usize);
        self.char_pos = CharPos0::new((self.char_pos.get() as isize + dc) as usize);
    }
}

/// B+ 树 arena 节点。
#[derive(Clone, Debug)]
struct ShiftNode {
    parent: Option<u32>,
    /// 本子树（含本节点所有后代）尚未下推的字节/字符懒偏移。
    lazy_byte: isize,
    lazy_char: isize,
    /// 在父节点坐标系下（已包含本节点自身的 `lazy_byte`）的最小/最大字节位置。
    min_byte: usize,
    max_byte: usize,
    kind: ShiftNodeKind,
}

#[derive(Clone, Debug)]
enum ShiftNodeKind {
    Leaf {
        entries: SmallVec<[MarkerEntry; B_MAX]>,
    },
    Internal {
        child_min: SmallVec<[usize; B_MAX]>,
        child_max: SmallVec<[usize; B_MAX]>,
        children: SmallVec<[u32; B_MAX]>,
    },
}

/// 32 叉有序双坐标懒偏移 B+ 树（Arena + `ptr -> leaf` 索引）。
#[derive(Clone, Debug)]
struct MarkerShiftTree {
    nodes: Vec<ShiftNode>,
    free_list: Vec<u32>,
    root: Option<u32>,
    len: usize,
    ptr_to_leaf: FxHashMap<usize, u32>,
}

impl MarkerShiftTree {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free_list: Vec::new(),
            root: None,
            len: 0,
            ptr_to_leaf: FxHashMap::default(),
        }
    }

    fn from_entries(mut entries: Vec<MarkerEntry>) -> Self {
        let mut tree = Self::new();
        if entries.is_empty() {
            return tree;
        }
        entries.sort_unstable_by_key(|e| e.key());
        tree.len = entries.len();
        tree.ptr_to_leaf.reserve(entries.len());

        // 自底向上构建均衡 32 叉叶子与内部层
        let mut level: Vec<u32> = Vec::new();
        let mut rem = entries.len();
        let mut it = entries.into_iter();
        while rem > 0 {
            let take = if rem <= B_MAX {
                rem
            } else if rem < B_MAX + B_MIN {
                rem / 2
            } else {
                B_MAX
            };
            let mut chunk: SmallVec<[MarkerEntry; B_MAX]> = SmallVec::with_capacity(take);
            for _ in 0..take {
                chunk.push(it.next().unwrap());
            }
            rem -= take;
            let min_b = chunk.first().unwrap().byte_pos.get();
            let max_b = chunk.last().unwrap().byte_pos.get();
            let id = tree.alloc_node(ShiftNode {
                parent: None,
                lazy_byte: 0,
                lazy_char: 0,
                min_byte: min_b,
                max_byte: max_b,
                kind: ShiftNodeKind::Leaf { entries: chunk },
            });
            if let ShiftNodeKind::Leaf { entries: ref es } = tree.nodes[id as usize].kind {
                for e in es {
                    tree.ptr_to_leaf.insert(e.ptr as usize, id);
                }
            }
            level.push(id);
        }

        while level.len() > 1 {
            let mut next_level = Vec::new();
            let mut r = level.len();
            let mut lit = level.into_iter();
            while r > 0 {
                let take = if r <= B_MAX {
                    r
                } else if r < B_MAX + B_MIN {
                    r / 2
                } else {
                    B_MAX
                };
                let mut children: SmallVec<[u32; B_MAX]> = SmallVec::with_capacity(take);
                let mut child_min: SmallVec<[usize; B_MAX]> = SmallVec::with_capacity(take);
                let mut child_max: SmallVec<[usize; B_MAX]> = SmallVec::with_capacity(take);
                for _ in 0..take {
                    let cid = lit.next().unwrap();
                    children.push(cid);
                    child_min.push(tree.nodes[cid as usize].min_byte);
                    child_max.push(tree.nodes[cid as usize].max_byte);
                }
                r -= take;
                let min_b = *child_min.first().unwrap();
                let max_b = *child_max.last().unwrap();
                let pid = tree.alloc_node(ShiftNode {
                    parent: None,
                    lazy_byte: 0,
                    lazy_char: 0,
                    min_byte: min_b,
                    max_byte: max_b,
                    kind: ShiftNodeKind::Internal {
                        child_min,
                        child_max,
                        children,
                    },
                });
                let cids: SmallVec<[u32; B_MAX]> = match &tree.nodes[pid as usize].kind {
                    ShiftNodeKind::Internal { children, .. } => children.clone(),
                    _ => unreachable!(),
                };
                for cid in cids {
                    tree.nodes[cid as usize].parent = Some(pid);
                }
                next_level.push(pid);
            }
            level = next_level;
        }
        tree.root = level.into_iter().next();
        tree
    }

    #[inline]
    fn alloc_node(&mut self, node: ShiftNode) -> u32 {
        if let Some(id) = self.free_list.pop() {
            self.nodes[id as usize] = node;
            id
        } else {
            let id = self.nodes.len() as u32;
            self.nodes.push(node);
            id
        }
    }

    #[inline]
    fn free_node(&mut self, id: u32) {
        self.nodes[id as usize].parent = None;
        self.free_list.push(id);
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    /// 零变异 $O(\log_{32} M)$ 查询单个 Marker 当前的精确逻辑坐标（只读沿父链累加懒偏移）。
    #[inline]
    fn resolve_ptr(&self, ptr: *mut MarkerObj) -> Option<TextPositionAnchor> {
        let leaf_id = *self.ptr_to_leaf.get(&(ptr as usize))?;
        let leaf = &self.nodes[leaf_id as usize];
        let ShiftNodeKind::Leaf { entries } = &leaf.kind else {
            return None;
        };
        let entry = entries.iter().find(|e| e.ptr == ptr)?;
        let mut db = 0isize;
        let mut dc = 0isize;
        let mut cur = Some(leaf_id);
        while let Some(id) = cur {
            let n = &self.nodes[id as usize];
            db += n.lazy_byte;
            dc += n.lazy_char;
            cur = n.parent;
        }
        Some(TextPositionAnchor::new(
            CharPos0::new((entry.char_pos.get() as isize + dc) as usize),
            EmacsBytePos::new((entry.byte_pos.get() as isize + db) as usize),
        ))
    }

    /// 下推单个节点的 `lazy_byte` / `lazy_char` 到其直接子层或叶子条目（不递归）。
    fn push_down_node(&mut self, id: u32) {
        let lb = self.nodes[id as usize].lazy_byte;
        let lc = self.nodes[id as usize].lazy_char;
        if lb == 0 && lc == 0 {
            return;
        }
        self.nodes[id as usize].lazy_byte = 0;
        self.nodes[id as usize].lazy_char = 0;
        match &mut self.nodes[id as usize].kind {
            ShiftNodeKind::Leaf { entries } => {
                for e in entries.iter_mut() {
                    e.apply_signed_delta(lb, lc);
                }
            }
            ShiftNodeKind::Internal {
                child_min,
                child_max,
                children,
            } => {
                for m in child_min.iter_mut() {
                    *m = (*m as isize + lb) as usize;
                }
                for m in child_max.iter_mut() {
                    *m = (*m as isize + lb) as usize;
                }
                let cids = children.clone();
                for cid in cids {
                    let c = &mut self.nodes[cid as usize];
                    c.lazy_byte += lb;
                    c.lazy_char += lc;
                    c.min_byte = (c.min_byte as isize + lb) as usize;
                    c.max_byte = (c.max_byte as isize + lb) as usize;
                }
            }
        }
    }

    /// 沿根到 `leaf_id` 路径自顶向下下推懒偏移（最多 4~5 节点）。
    fn push_down_path_to(&mut self, leaf_id: u32) {
        let mut path: SmallVec<[u32; 8]> = SmallVec::new();
        let mut cur = Some(leaf_id);
        while let Some(id) = cur {
            path.push(id);
            cur = self.nodes[id as usize].parent;
        }
        for &id in path.iter().rev() {
            self.push_down_node(id);
        }
    }

    /// 从 `start_id` 向上刷新祖先的 `child_min`/`child_max`/`min_byte`/`max_byte`（要求路径已无懒偏移）。
    fn refresh_ancestors(&mut self, mut id: u32) {
        loop {
            let (new_min, new_max, parent) = {
                let n = &self.nodes[id as usize];
                debug_assert_eq!(n.lazy_byte, 0);
                (n.min_byte, n.max_byte, n.parent)
            };
            let Some(pid) = parent else {
                break;
            };
            if let ShiftNodeKind::Internal {
                child_min,
                child_max,
                children,
            } = &mut self.nodes[pid as usize].kind
            {
                if let Some(pos) = children.iter().position(|&c| c == id) {
                    child_min[pos] = new_min;
                    child_max[pos] = new_max;
                }
                let pmin = *child_min.first().unwrap();
                let pmax = *child_max.last().unwrap();
                self.nodes[pid as usize].min_byte = pmin;
                self.nodes[pid as usize].max_byte = pmax;
            }
            id = pid;
        }
    }

    /// $O(\log_{32} M)$ 插入一条新的 `MarkerEntry`。
    fn insert(&mut self, entry: MarkerEntry) {
        let Some(root_id) = self.root else {
            let mut entries = SmallVec::new();
            entries.push(entry);
            let id = self.alloc_node(ShiftNode {
                parent: None,
                lazy_byte: 0,
                lazy_char: 0,
                min_byte: entry.byte_pos.get(),
                max_byte: entry.byte_pos.get(),
                kind: ShiftNodeKind::Leaf { entries },
            });
            self.root = Some(id);
            self.len = 1;
            self.ptr_to_leaf.insert(entry.ptr as usize, id);
            return;
        };

        // 沿树下降到归属叶子（边降边下推本路径懒偏移）
        let target_key = entry.key();
        let mut cur = root_id;
        loop {
            self.push_down_node(cur);
            match &self.nodes[cur as usize].kind {
                ShiftNodeKind::Leaf { .. } => break,
                ShiftNodeKind::Internal {
                    child_max,
                    children,
                    ..
                } => {
                    let mut idx = children.len() - 1;
                    for (i, &cmax) in child_max.iter().enumerate() {
                        if target_key.0 <= cmax {
                            idx = i;
                            break;
                        }
                    }
                    cur = children[idx];
                }
            }
        }

        // 插入叶子（保持有序）
        let split_right = {
            let leaf = &mut self.nodes[cur as usize];
            let ShiftNodeKind::Leaf { entries } = &mut leaf.kind else {
                unreachable!()
            };
            let pos = entries.partition_point(|e| e.key() < target_key);
            if pos < entries.len() && entries[pos].ptr == entry.ptr {
                entries[pos] = entry;
                leaf.min_byte = entries.first().unwrap().byte_pos.get();
                leaf.max_byte = entries.last().unwrap().byte_pos.get();
                self.refresh_ancestors(cur);
                return;
            }
            entries.insert(pos, entry);
            self.len += 1;
            if entries.len() <= B_MAX {
                leaf.min_byte = entries.first().unwrap().byte_pos.get();
                leaf.max_byte = entries.last().unwrap().byte_pos.get();
                self.ptr_to_leaf.insert(entry.ptr as usize, cur);
                None
            } else {
                let mid = entries.len() / 2;
                let right_entries: SmallVec<[MarkerEntry; B_MAX]> = entries.drain(mid..).collect();
                leaf.min_byte = entries.first().unwrap().byte_pos.get();
                leaf.max_byte = entries.last().unwrap().byte_pos.get();
                Some(right_entries)
            }
        };

        let Some(right_entries) = split_right else {
            self.refresh_ancestors(cur);
            return;
        };

        // 叶子满 33 项 → 均分并向父层传播分裂
        let right_min = right_entries.first().unwrap().byte_pos.get();
        let right_max = right_entries.last().unwrap().byte_pos.get();
        let right_id = self.alloc_node(ShiftNode {
            parent: self.nodes[cur as usize].parent,
            lazy_byte: 0,
            lazy_char: 0,
            min_byte: right_min,
            max_byte: right_max,
            kind: ShiftNodeKind::Leaf {
                entries: right_entries,
            },
        });
        if let ShiftNodeKind::Leaf { entries } = &self.nodes[cur as usize].kind {
            for e in entries {
                self.ptr_to_leaf.insert(e.ptr as usize, cur);
            }
        }
        if let ShiftNodeKind::Leaf { entries } = &self.nodes[right_id as usize].kind {
            for e in entries {
                self.ptr_to_leaf.insert(e.ptr as usize, right_id);
            }
        }
        self.insert_split_child(cur, right_id);
    }

    fn insert_split_child(&mut self, left_id: u32, right_id: u32) {
        let left_min = self.nodes[left_id as usize].min_byte;
        let left_max = self.nodes[left_id as usize].max_byte;
        let right_min = self.nodes[right_id as usize].min_byte;
        let right_max = self.nodes[right_id as usize].max_byte;

        let Some(pid) = self.nodes[left_id as usize].parent else {
            // 原根分裂，创建新根
            let mut children = SmallVec::new();
            children.push(left_id);
            children.push(right_id);
            let mut child_min = SmallVec::new();
            child_min.push(left_min);
            child_min.push(right_min);
            let mut child_max = SmallVec::new();
            child_max.push(left_max);
            child_max.push(right_max);
            let new_root = self.alloc_node(ShiftNode {
                parent: None,
                lazy_byte: 0,
                lazy_char: 0,
                min_byte: left_min,
                max_byte: right_max,
                kind: ShiftNodeKind::Internal {
                    child_min,
                    child_max,
                    children,
                },
            });
            self.nodes[left_id as usize].parent = Some(new_root);
            self.nodes[right_id as usize].parent = Some(new_root);
            self.root = Some(new_root);
            return;
        };

        let split_parent = {
            let p = &mut self.nodes[pid as usize];
            debug_assert_eq!(p.lazy_byte, 0);
            let ShiftNodeKind::Internal {
                child_min,
                child_max,
                children,
            } = &mut p.kind
            else {
                unreachable!()
            };
            let pos = children
                .iter()
                .position(|&c| c == left_id)
                .expect("left_id in parent");
            child_min[pos] = left_min;
            child_max[pos] = left_max;
            children.insert(pos + 1, right_id);
            child_min.insert(pos + 1, right_min);
            child_max.insert(pos + 1, right_max);

            if children.len() <= B_MAX {
                p.min_byte = *child_min.first().unwrap();
                p.max_byte = *child_max.last().unwrap();
                None
            } else {
                let mid = children.len() / 2;
                let r_children: SmallVec<[u32; B_MAX]> = children.drain(mid..).collect();
                let r_min: SmallVec<[usize; B_MAX]> = child_min.drain(mid..).collect();
                let r_max: SmallVec<[usize; B_MAX]> = child_max.drain(mid..).collect();
                p.min_byte = *child_min.first().unwrap();
                p.max_byte = *child_max.last().unwrap();
                Some((r_children, r_min, r_max))
            }
        };

        self.nodes[right_id as usize].parent = Some(pid);
        let Some((r_children, r_min, r_max)) = split_parent else {
            self.refresh_ancestors(pid);
            return;
        };

        let new_rmin = *r_min.first().unwrap();
        let new_rmax = *r_max.last().unwrap();
        let new_r_pid = self.alloc_node(ShiftNode {
            parent: self.nodes[pid as usize].parent,
            lazy_byte: 0,
            lazy_char: 0,
            min_byte: new_rmin,
            max_byte: new_rmax,
            kind: ShiftNodeKind::Internal {
                child_min: r_min,
                child_max: r_max,
                children: r_children.clone(),
            },
        });
        for cid in r_children {
            self.nodes[cid as usize].parent = Some(new_r_pid);
        }
        self.insert_split_child(pid, new_r_pid);
    }

    /// $O(\log_{32} M)$ 按指针精确移除单条 Marker，返回被删条目的精确逻辑坐标。
    fn remove_ptr(&mut self, ptr: *mut MarkerObj) -> Option<MarkerEntry> {
        let leaf_id = self.ptr_to_leaf.remove(&(ptr as usize))?;
        self.push_down_path_to(leaf_id);

        let (removed, empty_leaf) = {
            let leaf = &mut self.nodes[leaf_id as usize];
            let ShiftNodeKind::Leaf { entries } = &mut leaf.kind else {
                unreachable!()
            };
            let pos = entries.iter().position(|e| e.ptr == ptr)?;
            let entry = entries.remove(pos);
            self.len -= 1;
            if entries.is_empty() {
                (entry, true)
            } else {
                leaf.min_byte = entries.first().unwrap().byte_pos.get();
                leaf.max_byte = entries.last().unwrap().byte_pos.get();
                (entry, false)
            }
        };

        if !empty_leaf {
            self.refresh_ancestors(leaf_id);
        } else {
            self.detach_empty_node(leaf_id);
        }
        Some(removed)
    }

    /// 摘除空节点并在根坍缩时上提唯一子根。
    fn detach_empty_node(&mut self, mut node_id: u32) {
        loop {
            let Some(pid) = self.nodes[node_id as usize].parent else {
                self.free_node(node_id);
                self.root = None;
                return;
            };
            self.free_node(node_id);

            let state = {
                let p = &mut self.nodes[pid as usize];
                debug_assert_eq!(p.lazy_byte, 0);
                let ShiftNodeKind::Internal {
                    child_min,
                    child_max,
                    children,
                } = &mut p.kind
                else {
                    unreachable!()
                };
                if let Some(pos) = children.iter().position(|&c| c == node_id) {
                    children.remove(pos);
                    child_min.remove(pos);
                    child_max.remove(pos);
                }
                if children.is_empty() {
                    0u8
                } else if children.len() == 1 && p.parent.is_none() {
                    1u8
                } else {
                    p.min_byte = *child_min.first().unwrap();
                    p.max_byte = *child_max.last().unwrap();
                    2u8
                }
            };

            match state {
                0 => node_id = pid,
                1 => {
                    let only_child = match &self.nodes[pid as usize].kind {
                        ShiftNodeKind::Internal { children, .. } => children[0],
                        _ => unreachable!(),
                    };
                    self.free_node(pid);
                    self.nodes[only_child as usize].parent = None;
                    self.root = Some(only_child);
                    return;
                }
                _ => {
                    self.refresh_ancestors(pid);
                    return;
                }
            }
        }
    }

    /// $O(\log_{32} M)$ 对所有满足 `byte_pos > threshold`（若 `inclusive == true` 则 `>= threshold`）
    /// 的条目打上双坐标懒偏移 `(db, dc)`；返回是否有任何节点实际发生偏移。
    fn lazy_shift_suffix(
        &mut self,
        threshold: usize,
        inclusive: bool,
        db: isize,
        dc: isize,
    ) -> bool {
        if db == 0 && dc == 0 {
            return false;
        }
        let Some(root_id) = self.root else {
            return false;
        };
        self.lazy_shift_node(root_id, threshold, inclusive, db, dc)
    }

    fn lazy_shift_node(
        &mut self,
        id: u32,
        threshold: usize,
        inclusive: bool,
        db: isize,
        dc: isize,
    ) -> bool {
        let (min_b, max_b) = {
            let n = &self.nodes[id as usize];
            (n.min_byte, n.max_byte)
        };
        let all_before = if inclusive {
            max_b < threshold
        } else {
            max_b <= threshold
        };
        if all_before {
            return false;
        }
        let all_after = if inclusive {
            min_b >= threshold
        } else {
            min_b > threshold
        };
        if all_after {
            let n = &mut self.nodes[id as usize];
            n.lazy_byte += db;
            n.lazy_char += dc;
            n.min_byte = (n.min_byte as isize + db) as usize;
            n.max_byte = (n.max_byte as isize + db) as usize;
            return true;
        }

        // 跨越边界的单个节点：下推懒偏移并仅向下分叉
        self.push_down_node(id);
        let is_leaf = matches!(self.nodes[id as usize].kind, ShiftNodeKind::Leaf { .. });
        if is_leaf {
            let node = &mut self.nodes[id as usize];
            let ShiftNodeKind::Leaf { entries } = &mut node.kind else {
                unreachable!()
            };
            let mut changed = false;
            for e in entries.iter_mut() {
                let hit = if inclusive {
                    e.byte_pos.get() >= threshold
                } else {
                    e.byte_pos.get() > threshold
                };
                if hit {
                    e.apply_signed_delta(db, dc);
                    changed = true;
                }
            }
            if changed {
                node.min_byte = entries.first().unwrap().byte_pos.get();
                node.max_byte = entries.last().unwrap().byte_pos.get();
            }
            return changed;
        }
        let cids = match &self.nodes[id as usize].kind {
            ShiftNodeKind::Internal { children, .. } => children.clone(),
            ShiftNodeKind::Leaf { .. } => unreachable!(),
        };
        let mut any = false;
        for (i, cid) in cids.into_iter().enumerate() {
            if self.lazy_shift_node(cid, threshold, inclusive, db, dc) {
                any = true;
                let cmin = self.nodes[cid as usize].min_byte;
                let cmax = self.nodes[cid as usize].max_byte;
                if let ShiftNodeKind::Internal {
                    child_min,
                    child_max,
                    ..
                } = &mut self.nodes[id as usize].kind
                {
                    child_min[i] = cmin;
                    child_max[i] = cmax;
                }
            }
        }
        if any {
            let node = &mut self.nodes[id as usize];
            if let ShiftNodeKind::Internal {
                child_min,
                child_max,
                ..
            } = &node.kind
            {
                node.min_byte = *child_min.first().unwrap();
                node.max_byte = *child_max.last().unwrap();
            }
        }
        any
    }

    /// $O(\log_{32} M + K)$ 收集 `byte_pos` 落在 `[lo, hi]` 闭区间内的所有精确逻辑条目。
    fn collect_in_byte_range(&mut self, lo: usize, hi: usize, out: &mut Vec<MarkerEntry>) {
        if lo > hi {
            return;
        }
        let Some(root_id) = self.root else {
            return;
        };
        self.collect_range_node(root_id, lo, hi, out);
    }

    fn collect_range_node(&mut self, id: u32, lo: usize, hi: usize, out: &mut Vec<MarkerEntry>) {
        let (min_b, max_b) = {
            let n = &self.nodes[id as usize];
            (n.min_byte, n.max_byte)
        };
        if max_b < lo || min_b > hi {
            return;
        }
        self.push_down_node(id);
        match &self.nodes[id as usize].kind {
            ShiftNodeKind::Leaf { entries } => {
                for &e in entries {
                    let b = e.byte_pos.get();
                    if b >= lo && b <= hi {
                        out.push(e);
                    }
                }
            }
            ShiftNodeKind::Internal { children, .. } => {
                let cids = children.clone();
                for cid in cids {
                    self.collect_range_node(cid, lo, hi, out);
                }
            }
        }
    }

    /// 全树展平导出所有带精确逻辑坐标的条目（用于降级、全量刷写或 GC 对账）。
    fn drain_all_entries(&mut self) -> Vec<MarkerEntry> {
        let mut out = Vec::with_capacity(self.len);
        if let Some(root_id) = self.root {
            self.collect_all_pushed(root_id, &mut out);
        }
        out
    }

    fn collect_all_pushed(&mut self, id: u32, out: &mut Vec<MarkerEntry>) {
        self.push_down_node(id);
        match &self.nodes[id as usize].kind {
            ShiftNodeKind::Leaf { entries } => out.extend_from_slice(entries),
            ShiftNodeKind::Internal { children, .. } => {
                let cids = children.clone();
                for cid in cids {
                    self.collect_all_pushed(cid, out);
                }
            }
        }
    }
}

/// 两级自适应存储形态。
#[derive(Clone, Debug)]
enum MarkerStorage {
    Small(SmallVec<[MarkerEntry; 8]>),
    Tree(MarkerShiftTree),
}

/// 挂在 `BufferTextStorage` 上的两级自适应 Marker 表。
#[derive(Debug)]
pub(crate) struct MarkerTable {
    storage: MarkerStorage,
    /// 是否存在尚未同步回 `MarkerObj.data` 的挂起懒偏移（仅 `Tree` 态可能为 `true`）。
    has_pending_lazy: bool,
    /// 最近一次已完成 GC 对账时的全局 `gc_marker_unchain_epoch()`。
    seen_gc_epoch: u64,
}

impl Default for MarkerTable {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkerTable {
    pub(crate) fn new() -> Self {
        Self {
            storage: MarkerStorage::Small(SmallVec::new()),
            has_pending_lazy: false,
            seen_gc_epoch: neovm_value::gc_marker_unchain_epoch(),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match &self.storage {
            MarkerStorage::Small(v) => v.len(),
            MarkerStorage::Tree(t) => t.len(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(crate) fn has_pending_lazy(&self) -> bool {
        self.has_pending_lazy
    }

    #[inline]
    pub(crate) fn seen_gc_epoch(&self) -> u64 {
        self.seen_gc_epoch
    }

    #[inline]
    pub(crate) fn set_seen_gc_epoch(&mut self, epoch: u64) {
        self.seen_gc_epoch = epoch;
    }

    #[inline]
    pub(crate) fn clear_pending_lazy(&mut self) {
        self.has_pending_lazy = false;
    }

    /// 登记新 Marker（`M > 32` 时自动升格为 32 叉 Shift B+ 树）。
    pub(crate) fn insert_entry(&mut self, entry: MarkerEntry) {
        match &mut self.storage {
            MarkerStorage::Small(vec) => {
                if let Some(existing) = vec.iter_mut().find(|e| e.ptr == entry.ptr) {
                    *existing = entry;
                    return;
                }
                vec.push(entry);
                if vec.len() > MARKER_SMALL_CAP {
                    let drained: Vec<MarkerEntry> = vec.drain(..).collect();
                    self.storage = MarkerStorage::Tree(MarkerShiftTree::from_entries(drained));
                }
            }
            MarkerStorage::Tree(tree) => {
                tree.insert(entry);
            }
        }
    }

    /// 移动已有 Marker 到新锚点。
    pub(crate) fn move_entry(&mut self, ptr: *mut MarkerObj, anchor: TextPositionAnchor) {
        match &mut self.storage {
            MarkerStorage::Small(vec) => {
                if let Some(e) = vec.iter_mut().find(|e| e.ptr == ptr) {
                    e.byte_pos = anchor.emacs_byte_pos();
                    e.char_pos = anchor.char_pos();
                }
            }
            MarkerStorage::Tree(tree) => {
                if tree.remove_ptr(ptr).is_some() {
                    tree.insert(MarkerEntry::new(anchor, ptr));
                }
            }
        }
    }

    /// 移除指定 Marker 指针；树缩水至 `<= 16` 时自动降级回紧凑小表。
    pub(crate) fn remove_ptr(&mut self, ptr: *mut MarkerObj) -> Option<MarkerEntry> {
        match &mut self.storage {
            MarkerStorage::Small(vec) => {
                let pos = vec.iter().position(|e| e.ptr == ptr)?;
                Some(vec.swap_remove(pos))
            }
            MarkerStorage::Tree(tree) => {
                let removed = tree.remove_ptr(ptr);
                if tree.len() <= MARKER_DEMOTE_CAP {
                    let entries = tree.drain_all_entries();
                    // 降级前顺手刷齐剩余活节点，保持 Small 态 100% 实时一致
                    unsafe {
                        for e in &entries {
                            set_marker_data_anchor((*e.ptr).raw_data_unsynced_mut(), e.anchor());
                        }
                    }
                    self.storage = MarkerStorage::Small(entries.into_iter().collect());
                    self.has_pending_lazy = false;
                }
                removed
            }
        }
    }

    /// 查询单条 Marker 当前逻辑锚点（$O(\log_{32} M)$ 只读，不触碰其余 Marker）。
    #[inline]
    pub(crate) fn resolve_ptr(&self, ptr: *mut MarkerObj) -> Option<TextPositionAnchor> {
        match &self.storage {
            MarkerStorage::Small(vec) => vec.iter().find(|e| e.ptr == ptr).map(|e| e.anchor()),
            MarkerStorage::Tree(tree) => tree.resolve_ptr(ptr),
        }
    }

    /// 按需将单个 Marker 的精确逻辑坐标写回 `(*ptr).data`（供 `Value::as_marker_data()` 懒回调调用）。
    #[inline]
    pub(crate) unsafe fn sync_one_marker(&self, ptr: *mut MarkerObj) -> bool {
        if let Some(anchor) = self.resolve_ptr(ptr) {
            unsafe {
                set_marker_data_anchor((*ptr).raw_data_unsynced_mut(), anchor);
            }
            true
        } else {
            false
        }
    }

    /// 将所有挂起的懒偏移一次性刷写回 `MarkerObj.data`（仅在 `kill-buffer`/`pdump`/`resync` 等冷路径调用）。
    pub(crate) unsafe fn flush_all_to_objs(&mut self) {
        if !self.has_pending_lazy {
            return;
        }
        if let MarkerStorage::Tree(tree) = &mut self.storage {
            let entries = tree.drain_all_entries();
            unsafe {
                for e in &entries {
                    set_marker_data_anchor((*e.ptr).raw_data_unsynced_mut(), e.anchor());
                }
            }
        }
        self.has_pending_lazy = false;
    }

    /// 在 GC 实际摘除过死亡 Marker 后，基于 `markers_head` 活链集合安全对账（绝不解引用任何死指针！）。
    pub(crate) unsafe fn reconcile_live_ptrs(&mut self, live_ptrs: &[*mut MarkerObj]) {
        let live_set: FxHashSet<usize> = live_ptrs.iter().map(|&p| p as usize).collect();
        let mut rebuilt: Vec<MarkerEntry> = Vec::with_capacity(live_ptrs.len());

        // 对所有仍存活的指针，优先从 MarkerTable 自身安全节点中解析最新坐标并写回 MarkerObj，
        // 若某活指针尚未入表则从其自身底层坐标读取。
        for &ptr in live_ptrs {
            let anchor = if let Some(resolved) = self.resolve_ptr(ptr) {
                unsafe {
                    set_marker_data_anchor((*ptr).raw_data_unsynced_mut(), resolved);
                }
                resolved
            } else {
                unsafe {
                    let d = (*ptr).raw_data_unsynced();
                    TextPositionAnchor::new(d.charpos, d.bytepos)
                }
            };
            if live_set.contains(&(ptr as usize)) {
                rebuilt.push(MarkerEntry::new(anchor, ptr));
            }
        }

        if rebuilt.len() <= MARKER_SMALL_CAP {
            self.storage = MarkerStorage::Small(rebuilt.into_iter().collect());
        } else {
            self.storage = MarkerStorage::Tree(MarkerShiftTree::from_entries(rebuilt));
        }
        self.has_pending_lazy = false;
        self.seen_gc_epoch = neovm_value::gc_marker_unchain_epoch();
    }

    /// 按重映射后的权威 `(ptr, anchor)` 列表重建空间索引（供 `remap_marker_anchors` 在已 flush 且已写回 `MarkerObj` 后调用）。
    pub(crate) fn rebuild_from_anchors(&mut self, remapped: &[(*mut MarkerObj, TextPositionAnchor)]) {
        debug_assert!(
            !self.has_pending_lazy,
            "rebuild_from_anchors 调用前必须先 flush 挂起的惰性偏移"
        );
        let rebuilt: Vec<MarkerEntry> = remapped
            .iter()
            .map(|&(ptr, anchor)| MarkerEntry::new(anchor, ptr))
            .collect();
        if rebuilt.len() <= MARKER_SMALL_CAP {
            self.storage = MarkerStorage::Small(rebuilt.into_iter().collect());
        } else {
            self.storage = MarkerStorage::Tree(MarkerShiftTree::from_entries(rebuilt));
        }
        self.has_pending_lazy = false;
        self.seen_gc_epoch = neovm_value::gc_marker_unchain_epoch();
    }

    /// 插入调整：返回是否有 Tree 态懒偏移转为挂起态（调用方据此维护全局 `PENDING_LAZY_MARKER_TABLES`）。
    pub(crate) unsafe fn adjust_for_insert(
        &mut self,
        insert_pos: EmacsBytePos,
        extent: TextExtent,
        strict_after: bool,
    ) -> bool {
        if extent.emacs_bytes().is_empty() || self.is_empty() {
            return false;
        }
        let insert_delta = TextExtentDelta::insertion(extent);
        let db = extent.emacs_bytes().get() as isize;
        let dc = extent.chars().get() as isize;

        match &mut self.storage {
            MarkerStorage::Small(vec) => {
                for entry in vec.iter_mut() {
                    let should_move = if entry.byte_pos > insert_pos {
                        true
                    } else if !strict_after && entry.byte_pos == insert_pos {
                        unsafe { (*entry.ptr).insertion_type() }
                    } else {
                        false
                    };
                    if should_move {
                        entry.apply_signed_delta(db, dc);
                        unsafe {
                            apply_marker_data_delta(
                                (*entry.ptr).raw_data_unsynced_mut(),
                                insert_delta,
                            );
                        }
                    }
                }
                false
            }
            MarkerStorage::Tree(tree) => {
                // 1. 所有严格 `> insert_pos` 的子树一次性 O(log M) 懒偏移
                let moved_strict = tree.lazy_shift_suffix(insert_pos.get(), false, db, dc);
                // 2. 若非 `strict_after`，仅精确收集 `== insert_pos` 且 `insertion_type == After` 的少数项重插
                let mut moved_at = false;
                if !strict_after {
                    let mut at_pos = Vec::new();
                    tree.collect_in_byte_range(insert_pos.get(), insert_pos.get(), &mut at_pos);
                    for mut e in at_pos {
                        if unsafe { (*e.ptr).insertion_type() } {
                            tree.remove_ptr(e.ptr);
                            e.apply_signed_delta(db, dc);
                            tree.insert(e);
                            unsafe {
                                set_marker_data_anchor((*e.ptr).raw_data_unsynced_mut(), e.anchor());
                            }
                            moved_at = true;
                        }
                    }
                }
                if moved_strict {
                    let was_pending = self.has_pending_lazy;
                    self.has_pending_lazy = true;
                    return !was_pending;
                }
                let _ = moved_at;
                false
            }
        }
    }

    /// 删除调整（对齐 GNU `insdel.c:262-273`）：`(start, end]` 折叠至 `start`，`> end` 负偏移。
    pub(crate) unsafe fn adjust_for_delete(&mut self, range: TextEditRange) -> bool {
        if range.is_empty() || self.is_empty() {
            return false;
        }
        let delete_delta = TextExtentDelta::deletion(range.extent());
        let db = -(range.byte_len().get() as isize);
        let dc = -(range.char_len().get() as isize);

        match &mut self.storage {
            MarkerStorage::Small(vec) => {
                for entry in vec.iter_mut() {
                    if entry.byte_pos > range.byte_end() {
                        entry.apply_signed_delta(db, dc);
                        unsafe {
                            apply_marker_data_delta(
                                (*entry.ptr).raw_data_unsynced_mut(),
                                delete_delta,
                            );
                        }
                    } else if entry.byte_pos > range.byte_start() {
                        entry.byte_pos = range.byte_start();
                        entry.char_pos = range.char_start();
                        unsafe {
                            set_marker_data_anchor(
                                (*entry.ptr).raw_data_unsynced_mut(),
                                range.start_anchor(),
                            );
                        }
                    }
                }
                false
            }
            MarkerStorage::Tree(tree) => {
                // 1. 仅提取 `(byte_start, byte_end]` 内需要折叠的 $K_{\text{del}}$ 条 Marker
                let lo = range.byte_start().get().saturating_add(1);
                let hi = range.byte_end().get();
                let mut collapsed = Vec::new();
                if lo <= hi {
                    tree.collect_in_byte_range(lo, hi, &mut collapsed);
                }
                for e in &collapsed {
                    tree.remove_ptr(e.ptr);
                }
                // 2. 所有严格 `> byte_end` 的子树一次性 O(log M) 负懒偏移
                let moved_suffix = tree.lazy_shift_suffix(range.byte_end().get(), false, db, dc);
                // 3. 将折叠项重新插入至 `start_anchor` 并同步其 `MarkerObj`
                for e in collapsed {
                    let new_entry = MarkerEntry::new(range.start_anchor(), e.ptr);
                    tree.insert(new_entry);
                    unsafe {
                        set_marker_data_anchor((*e.ptr).raw_data_unsynced_mut(), range.start_anchor());
                    }
                }
                if moved_suffix {
                    let was_pending = self.has_pending_lazy;
                    self.has_pending_lazy = true;
                    return !was_pending;
                }
                false
            }
        }
    }

    /// 替换调整（对齐 GNU `insdel.c:367-376`）：`>= old_end` 偏移差值，`(old_start, old_end)` 折叠至 `old_start`。
    pub(crate) unsafe fn adjust_for_replace(
        &mut self,
        old_range: TextEditRange,
        new_extent: TextExtent,
    ) -> bool {
        if old_range.is_empty() {
            return unsafe { self.adjust_for_insert(old_range.byte_start(), new_extent, false) };
        }
        if self.is_empty() {
            return false;
        }
        let replace_delta = TextExtentDelta::replacement(old_range.extent(), new_extent);
        let db = new_extent.emacs_bytes().get() as isize - old_range.byte_len().get() as isize;
        let dc = new_extent.chars().get() as isize - old_range.char_len().get() as isize;

        match &mut self.storage {
            MarkerStorage::Small(vec) => {
                for entry in vec.iter_mut() {
                    if entry.byte_pos >= old_range.byte_end() {
                        entry.apply_signed_delta(db, dc);
                        unsafe {
                            apply_marker_data_delta(
                                (*entry.ptr).raw_data_unsynced_mut(),
                                replace_delta,
                            );
                        }
                    } else if entry.byte_pos > old_range.byte_start() {
                        entry.byte_pos = old_range.byte_start();
                        entry.char_pos = old_range.char_start();
                        unsafe {
                            set_marker_data_anchor(
                                (*entry.ptr).raw_data_unsynced_mut(),
                                old_range.start_anchor(),
                            );
                        }
                    }
                }
                false
            }
            MarkerStorage::Tree(tree) => {
                let lo = old_range.byte_start().get().saturating_add(1);
                let hi = old_range.byte_end().get().saturating_sub(1);
                let mut collapsed = Vec::new();
                if lo <= hi {
                    tree.collect_in_byte_range(lo, hi, &mut collapsed);
                }
                for e in &collapsed {
                    tree.remove_ptr(e.ptr);
                }
                let moved_suffix = tree.lazy_shift_suffix(old_range.byte_end().get(), true, db, dc);
                for e in collapsed {
                    tree.insert(MarkerEntry::new(old_range.start_anchor(), e.ptr));
                    unsafe {
                        set_marker_data_anchor(
                            (*e.ptr).raw_data_unsynced_mut(),
                            old_range.start_anchor(),
                        );
                    }
                }
                if moved_suffix {
                    let was_pending = self.has_pending_lazy;
                    self.has_pending_lazy = true;
                    return !was_pending;
                }
                false
            }
        }
    }

    /// 精准推进恰好位于 `pos` 的所有 Marker（$O(\log_{32} M + K_{\text{at}})$）。
    pub(crate) unsafe fn advance_at_position(&mut self, pos: EmacsBytePos, extent: TextExtent) {
        if extent.emacs_bytes().is_empty() || self.is_empty() {
            return;
        }
        let insert_delta = TextExtentDelta::insertion(extent);
        let db = extent.emacs_bytes().get() as isize;
        let dc = extent.chars().get() as isize;

        match &mut self.storage {
            MarkerStorage::Small(vec) => {
                for entry in vec.iter_mut() {
                    if entry.byte_pos == pos {
                        entry.apply_signed_delta(db, dc);
                        unsafe {
                            apply_marker_data_delta(
                                (*entry.ptr).raw_data_unsynced_mut(),
                                insert_delta,
                            );
                        }
                    }
                }
            }
            MarkerStorage::Tree(tree) => {
                let mut at_pos = Vec::new();
                tree.collect_in_byte_range(pos.get(), pos.get(), &mut at_pos);
                for mut e in at_pos {
                    tree.remove_ptr(e.ptr);
                    e.apply_signed_delta(db, dc);
                    tree.insert(e);
                    unsafe {
                        set_marker_data_anchor((*e.ptr).raw_data_unsynced_mut(), e.anchor());
                    }
                }
            }
        }
    }

    /// 精确提取删除区间 `[range.byte_start(), range.byte_end()]` 内的 Undo 折叠项（$O(\log_{32} M + K_{\text{del}})$）。
    pub(crate) unsafe fn adjustments_for_delete(
        &mut self,
        range: TextEditRange,
    ) -> Vec<(neovm_value::value::Value, i64)> {
        let from1 = range.char_start().to_lisp().as_i64();
        let to1 = range.char_end().to_lisp().as_i64();
        let mut adjustments = Vec::new();

        let mut push_if_affected = |entry: MarkerEntry| {
            let charpos1 = entry.char_pos.to_lisp().as_i64();
            if from1 <= charpos1 && charpos1 <= to1 {
                let ins = unsafe { (*entry.ptr).insertion_type() };
                let target = if ins { to1 } else { from1 };
                let adjustment = target - charpos1;
                if adjustment != 0 {
                    adjustments.push((
                        unsafe {
                            neovm_value::value::Value::from_veclike_ptr(
                                entry.ptr as *const neovm_value::tagged::header::VecLikeHeader,
                            )
                        },
                        adjustment,
                    ));
                }
            }
        };

        match &mut self.storage {
            MarkerStorage::Small(vec) => {
                for &entry in vec.iter() {
                    push_if_affected(entry);
                }
            }
            MarkerStorage::Tree(tree) => {
                let mut hits = Vec::new();
                tree.collect_in_byte_range(range.byte_start().get(), range.byte_end().get(), &mut hits);
                for entry in hits {
                    push_if_affected(entry);
                }
            }
        }
        adjustments
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::BufferId;
    use crate::buffer::position::{CharLen, EmacsByteLen, EmacsByteRange};
    use neovm_value::heap_types::{LispMarker, MarkerBuffer};
    use neovm_value::tagged::header::{VecLikeHeader, VecLikeType};

    fn make_boxed_marker(buf: BufferId, byte: usize, ch: usize, after: bool) -> Box<MarkerObj> {
        Box::new(MarkerObj::new(
            VecLikeHeader::new(VecLikeType::Marker),
            LispMarker::new(
                MarkerBuffer::attached(buf),
                CharPos0::new(ch),
                EmacsBytePos::new(byte),
                after,
                true,
            ),
        ))
    }

    #[test]
    fn marker_table_1000_markers_differential_vs_naive_chain() {
        let buf = BufferId(1);
        let mut owned: Vec<Box<MarkerObj>> = Vec::new();
        let mut naive: Vec<(usize, usize, bool, *mut MarkerObj)> = Vec::new();
        let mut table = MarkerTable::new();

        // 构造 1000 个混合 Before/After Marker（远超阈值 32，强制走 32 叉 Shift B+ 树）
        let mut seed: u64 = 0xCAFE_BABE_1234_5678;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as usize
        };
        let mut doc_len = 20_000usize;
        for i in 0..1000 {
            let pos = if i % 20 == 0 { 5000 } else { next() % (doc_len + 1) };
            let after = (i % 3) == 0;
            let mut m = make_boxed_marker(buf, pos, pos, after);
            let ptr = m.as_mut() as *mut MarkerObj;
            table.insert_entry(MarkerEntry::new(
                TextPositionAnchor::new(CharPos0::new(pos), EmacsBytePos::new(pos)),
                ptr,
            ));
            naive.push((pos, pos, after, ptr));
            owned.push(m);
        }
        assert!(matches!(table.storage, MarkerStorage::Tree(_)));

        // 随机混合 200 次 insert / strict_insert / delete / replace / move / advance / remove
        for step in 0..200 {
            let op = next() % 6;
            unsafe {
                match op {
                    0 | 1 => {
                        let strict = op == 1;
                        let pos = next() % (doc_len + 1);
                        let ins_b = (next() % 120) + 1;
                        let ins_c = ins_b;
                        let ext = TextExtent::new(CharLen::new(ins_c), EmacsByteLen::new(ins_b));
                        table.adjust_for_insert(EmacsBytePos::new(pos), ext, strict);
                        for (b, c, after, _) in &mut naive {
                            if *b > pos || (!strict && *b == pos && *after) {
                                *b += ins_b;
                                *c += ins_c;
                            }
                        }
                        doc_len += ins_b;
                    }
                    2 if doc_len > 10 => {
                        let a = next() % doc_len;
                        let len = ((next() % 300) + 1).min(doc_len - a);
                        let range = TextEditRange::new(
                            EmacsByteRange::new(EmacsBytePos::new(a), EmacsBytePos::new(a + len)),
                            CharPos0::new(a),
                            CharPos0::new(a + len),
                        );
                        // 对比 delete adjustments 集合
                        let got_adj = table.adjustments_for_delete(range);
                        let mut exp_adj = Vec::new();
                        let from1 = (a + 1) as i64;
                        let to1 = (a + len + 1) as i64;
                        for &(b, _, after, ptr) in &naive {
                            let c1 = (b + 1) as i64;
                            if from1 <= c1 && c1 <= to1 {
                                let tgt = if after { to1 } else { from1 };
                                if tgt - c1 != 0 {
                                    exp_adj.push((ptr as usize, tgt - c1));
                                }
                            }
                        }
                        let mut got_norm: Vec<(usize, i64)> = got_adj
                            .into_iter()
                            .map(|(v, d)| (v.as_veclike_ptr().unwrap() as usize, d))
                            .collect();
                        got_norm.sort_unstable();
                        exp_adj.sort_unstable();
                        assert_eq!(got_norm, exp_adj, "step {step} adjustments mismatch");

                        table.adjust_for_delete(range);
                        for (b, c, _, _) in &mut naive {
                            if *b > a + len {
                                *b -= len;
                                *c -= len;
                            } else if *b > a {
                                *b = a;
                                *c = a;
                            }
                        }
                        doc_len -= len;
                    }
                    3 if doc_len > 10 => {
                        let a = next() % doc_len;
                        let old_len = ((next() % 150) + 1).min(doc_len - a);
                        let new_len = next() % 200;
                        let range = TextEditRange::new(
                            EmacsByteRange::new(
                                EmacsBytePos::new(a),
                                EmacsBytePos::new(a + old_len),
                            ),
                            CharPos0::new(a),
                            CharPos0::new(a + old_len),
                        );
                        let ext =
                            TextExtent::new(CharLen::new(new_len), EmacsByteLen::new(new_len));
                        table.adjust_for_replace(range, ext);
                        for (b, c, _, _) in &mut naive {
                            if *b >= a + old_len {
                                *b = *b - old_len + new_len;
                                *c = *c - old_len + new_len;
                            } else if *b > a {
                                *b = a;
                                *c = a;
                            }
                        }
                        doc_len = doc_len - old_len + new_len;
                    }
                    4 if !naive.is_empty() => {
                        let idx = next() % naive.len();
                        let new_pos = next() % (doc_len + 1);
                        let ptr = naive[idx].3;
                        let anchor = TextPositionAnchor::new(
                            CharPos0::new(new_pos),
                            EmacsBytePos::new(new_pos),
                        );
                        table.move_entry(ptr, anchor);
                        naive[idx].0 = new_pos;
                        naive[idx].1 = new_pos;
                    }
                    5 if naive.len() > 40 => {
                        let idx = next() % naive.len();
                        let (_, _, _, ptr) = naive.swap_remove(idx);
                        assert!(table.remove_ptr(ptr).is_some());
                    }
                    _ => {}
                }
            }

            // 每 20 步逐条校验 resolve_ptr 与朴素模型 100% 一致
            if step % 20 == 0 {
                for &(eb, ec, _, ptr) in &naive {
                    let got = table.resolve_ptr(ptr).expect("marker in table");
                    assert_eq!(got.emacs_byte_pos().get(), eb, "step {step} byte mismatch");
                    assert_eq!(got.char_pos().get(), ec, "step {step} char mismatch");
                }
            }
        }

        // 最后全量 flush 回 MarkerObj 并验证全部字段一致
        unsafe {
            table.flush_all_to_objs();
        }
        assert!(!table.has_pending_lazy());
        for &(eb, ec, _, ptr) in &naive {
            unsafe {
                assert_eq!((*ptr).raw_data_unsynced().bytepos.get(), eb);
                assert_eq!((*ptr).raw_data_unsynced().charpos.get(), ec);
            }
        }
    }
}
