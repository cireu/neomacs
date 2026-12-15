//! 持久化分块 B+ Rope 文本后端（叶子内置微型 Gap Buffer + `Arc` 路径复制 CoW + SoA 摘要）。
//!
//! 设计目标：
//! - **叶子即微型 Gap Buffer**（`MAX_LEAF_BYTES = 2048`）：热编辑在独占叶子内原地移动空洞，
//!   连续打字、退格与 Delete 零树分裂、零堆重分配、最坏仅 `memmove <= 2 KiB`；
//!   冷叶子与短命临时 buffer（如 `with-temp-buffer`）默认紧凑存储、零空洞浪费；
//! - **16 叉 SoA B+ 树**：内部节点采用 `child_bytes` / `child_chars` / `child_newlines`
//!   分离数组（单数组占 2 条缓存行），128 MiB 文本树高仅 4 层，字节/字符/换行定位均 `O(log N)`；
//! - **`Arc` 持久化 CoW**：`clone()` 为 `O(1)` 引用计数递增；存在快照共享时写入仅复制根到叶
//!   路径节点及单叶（`< 4 KiB`），无共享时 `Arc::make_mut` 原地修改；
//! - **零拷贝连续窗口**：`contiguous_window_at` 与 `contiguous_window_before` 直接借出叶内
//!   前/后段连续物理切片，供导航、语法与正则扫描使用。

use std::fmt;
use std::sync::Arc;

use crate::buffer::position::{CharLen, CharPos0, EmacsByteLen, EmacsBytePos, EmacsByteRange};
#[cfg(test)]
use crate::buffer::text::TextBackendDebugLayout;
use crate::buffer::text::{
    BufferTextBytesSnapshot, TextEditRange, TextExtent, TextMetrics, TextReplacement,
    emacs_byte_to_char_in_slice, emacs_char_count_bytes, emacs_char_to_byte_in_slice,
    is_emacs_char_boundary,
};

/// 单片叶子最大逻辑字节数（2 KiB，完全装入 L1d 缓存）。
const MAX_LEAF_BYTES: EmacsByteLen = EmacsByteLen::new(2048);
/// 叶子下溢合并阈值（1/4 容量，避免边界反复分裂/合并抖动）。
const MIN_LEAF_BYTES: usize = MAX_LEAF_BYTES.get() / 4;
/// 热叶子首次原地插入时的最小预留空洞大小。
const LEAF_MIN_GROW_GAP: usize = 64;
/// 叶子物理缓冲区容量上限（不超过 `u16::MAX`）。
const LEAF_MAX_PHYSICAL_CAP: usize = MAX_LEAF_BYTES.get() + 256;
/// B+ 树内部节点最大分支因子。
const B_MAX: usize = 16;
/// B+ 树非根内部节点最小分支因子。
const B_MIN: usize = B_MAX / 2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NodeSummary {
    bytes: usize,
    chars: usize,
    newlines: usize,
}

impl NodeSummary {
    const ZERO: Self = Self {
        bytes: 0,
        chars: 0,
        newlines: 0,
    };

    #[inline]
    const fn add(self, other: Self) -> Self {
        Self {
            bytes: self.bytes + other.bytes,
            chars: self.chars + other.chars,
            newlines: self.newlines + other.newlines,
        }
    }

    #[inline]
    const fn to_text_metrics(self) -> TextMetrics {
        TextMetrics::from_lengths(CharLen::new(self.chars), EmacsByteLen::new(self.bytes))
    }
}

#[inline]
fn count_newlines(bytes: &[u8]) -> usize {
    memchr::memchr_iter(b'\n', bytes).count()
}

/// 叶子内置微型 Gap Buffer（`front = buf[..gap_start]`，`back = buf[gap_end..]`）。
///
/// 多字节且非 `raw_unibyte` 模式下，`gap_start` 始终保持在 Emacs 字符边界上，
/// 因此 `front()` 与 `back()` 各自为完整字符序列，且 `gap_chars` 精确记录 `front()` 字符数。
#[derive(Clone)]
struct LeafGapChunk {
    buf: Vec<u8>,
    gap_start: u16,
    gap_end: u16,
    gap_chars: u16,
    chars: u16,
    newlines: u16,
    raw_unibyte: bool,
}

impl LeafGapChunk {
    /// 紧凑构造叶子（冷叶子与小临时 buffer 零空洞浪费）。
    fn from_slice(bytes: &[u8], multibyte: bool, raw_unibyte: bool) -> Self {
        debug_assert!(!bytes.is_empty());
        debug_assert!(bytes.len() <= MAX_LEAF_BYTES.get());
        let effective_multibyte = multibyte && !raw_unibyte;
        let chars = emacs_char_count_bytes(bytes, effective_multibyte).get();
        let newlines = count_newlines(bytes);
        let len_u16 = u16::try_from(bytes.len()).expect("leaf bytes fit in u16");
        Self {
            buf: bytes.to_vec(),
            gap_start: len_u16,
            gap_end: len_u16,
            gap_chars: u16::try_from(chars).expect("leaf chars fit in u16"),
            chars: u16::try_from(chars).expect("leaf chars fit in u16"),
            newlines: u16::try_from(newlines).expect("leaf newlines fit in u16"),
            raw_unibyte,
        }
    }

    /// 合并两段字节构造紧凑叶子。
    fn from_two_slices(a: &[u8], b: &[u8], multibyte: bool, raw_unibyte: bool) -> Self {
        let total = a.len() + b.len();
        debug_assert!(total > 0 && total <= MAX_LEAF_BYTES.get());
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(a);
        buf.extend_from_slice(b);
        let effective_multibyte = multibyte && !raw_unibyte;
        let chars = emacs_char_count_bytes(&buf, effective_multibyte).get();
        let newlines = count_newlines(&buf);
        let len_u16 = u16::try_from(total).expect("leaf bytes fit in u16");
        Self {
            buf,
            gap_start: len_u16,
            gap_end: len_u16,
            gap_chars: u16::try_from(chars).expect("leaf chars fit in u16"),
            chars: u16::try_from(chars).expect("leaf chars fit in u16"),
            newlines: u16::try_from(newlines).expect("leaf newlines fit in u16"),
            raw_unibyte,
        }
    }

    #[inline]
    fn gs(&self) -> usize {
        self.gap_start as usize
    }

    #[inline]
    fn ge(&self) -> usize {
        self.gap_end as usize
    }

    #[inline]
    fn gap_len(&self) -> usize {
        self.ge() - self.gs()
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.buf.len() - self.gap_len()
    }

    #[inline]
    fn char_len(&self) -> usize {
        self.chars as usize
    }

    #[inline]
    fn newline_len(&self) -> usize {
        self.newlines as usize
    }

    #[inline]
    fn summary(&self) -> NodeSummary {
        NodeSummary {
            bytes: self.byte_len(),
            chars: self.char_len(),
            newlines: self.newline_len(),
        }
    }

    #[inline]
    fn front(&self) -> &[u8] {
        &self.buf[..self.gs()]
    }

    #[inline]
    fn back(&self) -> &[u8] {
        &self.buf[self.ge()..]
    }

    #[inline]
    fn byte_at(&self, local: usize) -> u8 {
        let gs = self.gs();
        if local < gs {
            self.buf[local]
        } else {
            self.buf[self.ge() + (local - gs)]
        }
    }

    #[inline]
    fn contiguous_slice(&self, local_start: usize, local_end: usize) -> Option<&[u8]> {
        if local_start == local_end {
            return Some(&[]);
        }
        let gs = self.gs();
        if local_end <= gs {
            Some(&self.buf[local_start..local_end])
        } else if local_start >= gs {
            let off = self.ge() - gs;
            Some(&self.buf[local_start + off..local_end + off])
        } else {
            None
        }
    }

    #[inline]
    fn contiguous_window_at(&self, leaf_base: usize, local: usize) -> (usize, *const u8, usize) {
        let gs = self.gs();
        if local < gs {
            (leaf_base, self.buf.as_ptr(), gs)
        } else {
            let back = self.back();
            (leaf_base + gs, back.as_ptr(), back.len())
        }
    }

    #[inline]
    fn contiguous_window_before(
        &self,
        leaf_base: usize,
        local_end: usize,
    ) -> (EmacsBytePos, &[u8]) {
        debug_assert!(local_end > 0 && local_end <= self.byte_len());
        let gs = self.gs();
        if local_end <= gs {
            (EmacsBytePos::new(leaf_base), &self.buf[..local_end])
        } else {
            let ge = self.ge();
            (
                EmacsBytePos::new(leaf_base + gs),
                &self.buf[ge..ge + (local_end - gs)],
            )
        }
    }

    fn for_each_slice<E>(
        &self,
        local_start: usize,
        local_end: usize,
        f: &mut impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        if local_start >= local_end {
            return Ok(());
        }
        let gs = self.gs();
        if local_start < gs {
            let first_end = local_end.min(gs);
            f(&self.buf[local_start..first_end])?;
        }
        if local_end > gs {
            let off = self.ge() - gs;
            let second_start = local_start.max(gs) + off;
            let second_end = local_end + off;
            f(&self.buf[second_start..second_end])?;
        }
        Ok(())
    }

    fn is_char_boundary(&self, local: usize, multibyte: bool) -> bool {
        if !multibyte || self.raw_unibyte {
            return local <= self.byte_len();
        }
        let gs = self.gs();
        if local <= gs {
            is_emacs_char_boundary(self.front(), local, true)
        } else {
            is_emacs_char_boundary(self.back(), local - gs, true)
        }
    }

    fn byte_to_char(&self, local: usize, multibyte: bool) -> usize {
        if !multibyte || self.raw_unibyte {
            return local;
        }
        let gs = self.gs();
        if local == gs {
            return self.gap_chars as usize;
        }
        if local == self.byte_len() {
            return self.chars as usize;
        }
        if local < gs {
            emacs_byte_to_char_in_slice(self.front(), local, true, "rope byte boundary")
        } else {
            self.gap_chars as usize
                + emacs_byte_to_char_in_slice(self.back(), local - gs, true, "rope byte boundary")
        }
    }

    fn char_to_byte(&self, local_char: usize, multibyte: bool) -> usize {
        if !multibyte || self.raw_unibyte {
            return local_char;
        }
        let gc = self.gap_chars as usize;
        if local_char == gc {
            return self.gs();
        }
        if local_char == self.chars as usize {
            return self.byte_len();
        }
        if local_char < gc {
            emacs_char_to_byte_in_slice(self.front(), local_char, true)
        } else {
            self.gs() + emacs_char_to_byte_in_slice(self.back(), local_char - gc, true)
        }
    }

    /// 统计本叶逻辑范围 `[0, local)` 内的 `\n` 数量。
    fn newlines_before(&self, local: usize) -> usize {
        if local == 0 || self.newlines == 0 {
            return 0;
        }
        if local >= self.byte_len() {
            return self.newlines as usize;
        }
        let gs = self.gs();
        if local <= gs {
            count_newlines(&self.buf[..local])
        } else {
            count_newlines(self.front()) + count_newlines(&self.back()[..local - gs])
        }
    }

    /// 返回本叶内第 `ordinal_1based` 个 `\n`（1-based）的逻辑字节偏移。
    fn nth_newline_local(&self, ordinal_1based: usize) -> Option<usize> {
        if ordinal_1based == 0 || ordinal_1based > self.newlines as usize {
            return None;
        }
        let mut remaining = ordinal_1based;
        for off in memchr::memchr_iter(b'\n', self.front()) {
            remaining -= 1;
            if remaining == 0 {
                return Some(off);
            }
        }
        let gs = self.gs();
        for off in memchr::memchr_iter(b'\n', self.back()) {
            remaining -= 1;
            if remaining == 0 {
                return Some(gs + off);
            }
        }
        None
    }

    /// 读取叶内 `local` 位置开始的完整 Emacs 字符码点（因叶边界与叶内 Gap 均对齐字符边界，零跨片拼接）。
    fn char_code_at(&self, local: usize, multibyte: bool) -> u32 {
        if !multibyte || self.raw_unibyte {
            return self.byte_at(local) as u32;
        }
        let gs = self.gs();
        let slice = if local < gs {
            &self.buf[local..gs]
        } else {
            &self.buf[self.ge() + (local - gs)..]
        };
        neovm_value::emacs_char::string_char(slice).0.code()
    }

    /// 将叶内 Gap 移动到逻辑字节偏移 `local_pos`（必须位于字符边界）。
    fn move_gap(&mut self, local_pos: usize, multibyte: bool) {
        let gs = self.gs();
        if local_pos == gs {
            return;
        }
        let ge = self.ge();
        let effective_multibyte = multibyte && !self.raw_unibyte;
        if local_pos < gs {
            let delta = gs - local_pos;
            let moved_chars = if effective_multibyte {
                emacs_char_count_bytes(&self.buf[local_pos..gs], true).get()
            } else {
                delta
            };
            self.buf.copy_within(local_pos..gs, ge - delta);
            self.gap_start = local_pos as u16;
            self.gap_end = (ge - delta) as u16;
            self.gap_chars = (self.gap_chars as usize - moved_chars) as u16;
        } else {
            let delta = local_pos - gs;
            let moved_chars = if effective_multibyte {
                emacs_char_count_bytes(&self.buf[ge..ge + delta], true).get()
            } else {
                delta
            };
            self.buf.copy_within(ge..ge + delta, gs);
            self.gap_start = local_pos as u16;
            self.gap_end = (ge + delta) as u16;
            self.gap_chars = (self.gap_chars as usize + moved_chars) as u16;
        }
    }

    /// 确保叶内空洞至少有 `need` 字节；仅在真正需要写入时才按需扩容。
    fn ensure_gap(&mut self, need: usize) {
        if self.gap_len() >= need {
            return;
        }
        let byte_len = self.byte_len();
        let gs = self.gs();
        let ge = self.ge();
        let back_len = self.buf.len() - ge;
        let min_total = byte_len + need;
        let desired = (min_total + LEAF_MIN_GROW_GAP)
            .next_power_of_two()
            .clamp(64, LEAF_MAX_PHYSICAL_CAP)
            .max(min_total);
        let new_len = desired.min(u16::MAX as usize);
        let new_ge = new_len - back_len;
        let old_len = self.buf.len();
        self.buf.resize(new_len, 0);
        if back_len > 0 {
            self.buf.copy_within(ge..old_len, new_ge);
        }
        self.gap_start = gs as u16;
        self.gap_end = new_ge as u16;
    }

    /// 在本叶内原地插入（调用方已保证 `byte_len + bytes.len() <= MAX_LEAF_BYTES` 且 `!raw_unibyte`）。
    fn insert_in_place(
        &mut self,
        local_pos: usize,
        bytes: &[u8],
        chars: usize,
        multibyte: bool,
    ) -> usize {
        debug_assert!(!self.raw_unibyte);
        debug_assert!(self.byte_len() + bytes.len() <= MAX_LEAF_BYTES.get());
        self.move_gap(local_pos, multibyte);
        self.ensure_gap(bytes.len());
        let gs = self.gs();
        self.buf[gs..gs + bytes.len()].copy_from_slice(bytes);
        let added_nl = count_newlines(bytes);
        self.gap_start = (gs + bytes.len()) as u16;
        self.gap_chars = (self.gap_chars as usize + chars) as u16;
        self.chars = (self.chars as usize + chars) as u16;
        self.newlines = (self.newlines as usize + added_nl) as u16;
        added_nl
    }

    /// 在本叶内原地删除 `[local_start, local_end)`，返回删除的换行符个数。
    /// 退格（删至 `gap_start`）与 Delete（自 `gap_start` 删）实现零 `memmove`。
    fn delete_in_place(
        &mut self,
        local_start: usize,
        local_end: usize,
        nchars: usize,
        multibyte: bool,
    ) -> usize {
        debug_assert!(local_start < local_end && local_end <= self.byte_len());
        let del_bytes = local_end - local_start;
        let gs = self.gs();
        let removed_nl = if local_end == gs {
            // 退格快路径：零 memmove
            let nl = count_newlines(&self.buf[local_start..gs]);
            self.gap_start = local_start as u16;
            self.gap_chars = (self.gap_chars as usize - nchars) as u16;
            nl
        } else if local_start == gs {
            // Delete 快路径：零 memmove
            let ge = self.ge();
            let nl = count_newlines(&self.buf[ge..ge + del_bytes]);
            self.gap_end = (ge + del_bytes) as u16;
            nl
        } else {
            self.move_gap(local_start, multibyte);
            let ge = self.ge();
            let nl = count_newlines(&self.buf[ge..ge + del_bytes]);
            self.gap_end = (ge + del_bytes) as u16;
            nl
        };
        self.chars = (self.chars as usize - nchars) as u16;
        self.newlines = (self.newlines as usize - removed_nl) as u16;
        removed_nl
    }

    /// 在本叶内原地替换 `[local_start, local_end)`，返回替换后与替换前的 `(bytes, chars, newlines)` 差值。
    fn replace_in_place(
        &mut self,
        local_start: usize,
        local_end: usize,
        old_chars: usize,
        bytes: &[u8],
        new_chars: usize,
        multibyte: bool,
    ) {
        debug_assert!(!self.raw_unibyte);
        let old_len = local_end - local_start;
        let gs = self.gs();
        if old_len == bytes.len() && (local_end <= gs || local_start >= gs) {
            // 等长且不跨叶内 Gap：直接原地覆写，零 Gap 移动
            let (phys_start, in_front) = if local_end <= gs {
                (local_start, true)
            } else {
                (self.ge() + (local_start - gs), false)
            };
            let old_nl = count_newlines(&self.buf[phys_start..phys_start + old_len]);
            let new_nl = count_newlines(bytes);
            self.buf[phys_start..phys_start + old_len].copy_from_slice(bytes);
            if in_front {
                self.gap_chars = (self.gap_chars as usize + new_chars - old_chars) as u16;
            }
            self.chars = (self.chars as usize + new_chars - old_chars) as u16;
            self.newlines = (self.newlines as usize + new_nl - old_nl) as u16;
            return;
        }
        if old_len > 0 {
            self.delete_in_place(local_start, local_end, old_chars, multibyte);
        }
        if !bytes.is_empty() {
            self.insert_in_place(local_start, bytes, new_chars, multibyte);
        }
    }

    /// 将当前叶子复制展平到连续 `Vec<u8>`。
    fn to_flat_vec(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len());
        out.extend_from_slice(self.front());
        out.extend_from_slice(self.back());
        out
    }

    /// 在逻辑偏移 `local_pos` 处将本叶一分为二。
    fn split_at(&self, local_pos: usize, multibyte: bool) -> (Self, Self) {
        debug_assert!(local_pos > 0 && local_pos < self.byte_len());
        let effective_multibyte = multibyte && !self.raw_unibyte;
        assert!(
            self.is_char_boundary(local_pos, multibyte),
            "rope chunk split position {local_pos} is not an Emacs character boundary",
        );
        let gs = self.gs();
        let left = if local_pos <= gs {
            Self::from_slice(&self.buf[..local_pos], effective_multibyte, self.raw_unibyte)
        } else {
            Self::from_two_slices(
                self.front(),
                &self.back()[..local_pos - gs],
                effective_multibyte,
                self.raw_unibyte,
            )
        };
        let right = if local_pos >= gs {
            Self::from_slice(
                &self.back()[local_pos - gs..],
                effective_multibyte,
                self.raw_unibyte,
            )
        } else {
            Self::from_two_slices(
                &self.front()[local_pos..],
                self.back(),
                effective_multibyte,
                self.raw_unibyte,
            )
        };
        (left, right)
    }

    /// 单叶温和溢出（`self.byte_len() + bytes.len() <= MAX_LEAF_BYTES * 2`）时的原地平衡分裂：
    /// 避免回退整树 `split/concat`，直接生成两片各约 50% 负载的叶子。
    fn insert_and_split(
        &self,
        local_pos: usize,
        bytes: &[u8],
        multibyte: bool,
    ) -> (Self, Self) {
        debug_assert!(!self.raw_unibyte);
        let total = self.byte_len() + bytes.len();
        debug_assert!(total > MAX_LEAF_BYTES.get() && total <= MAX_LEAF_BYTES.get() * 2);
        let mut combined = Vec::with_capacity(total);
        let gs = self.gs();
        if local_pos <= gs {
            combined.extend_from_slice(&self.buf[..local_pos]);
            combined.extend_from_slice(bytes);
            combined.extend_from_slice(&self.buf[local_pos..gs]);
            combined.extend_from_slice(self.back());
        } else {
            let back_off = local_pos - gs;
            combined.extend_from_slice(self.front());
            combined.extend_from_slice(&self.back()[..back_off]);
            combined.extend_from_slice(bytes);
            combined.extend_from_slice(&self.back()[back_off..]);
        }
        let mid = find_balanced_split_boundary(&combined, multibyte);
        let left = Self::from_slice(&combined[..mid], multibyte, false);
        let right = Self::from_slice(&combined[mid..], multibyte, false);
        (left, right)
    }

    /// 将另一片相邻同类型叶子追加到本叶末尾（要求合并后 `<= MAX_LEAF_BYTES`）。
    fn append_chunk(&mut self, other: &Self, multibyte: bool) {
        debug_assert!(!self.raw_unibyte && !other.raw_unibyte);
        debug_assert!(self.byte_len() + other.byte_len() <= MAX_LEAF_BYTES.get());
        let end = self.byte_len();
        let other_len = other.byte_len();
        self.move_gap(end, multibyte);
        self.ensure_gap(other_len);
        let gs = self.gs();
        let f = other.front();
        let b = other.back();
        self.buf[gs..gs + f.len()].copy_from_slice(f);
        self.buf[gs + f.len()..gs + other_len].copy_from_slice(b);
        self.gap_start = (gs + other_len) as u16;
        self.gap_chars = (self.gap_chars as usize + other.char_len()) as u16;
        self.chars = (self.chars as usize + other.char_len()) as u16;
        self.newlines = (self.newlines as usize + other.newline_len()) as u16;
    }
}

/// 在 `combined` 中找到尽量居中且确保左右均 `<= MAX_LEAF_BYTES` 的 Emacs 字符边界。
fn find_balanced_split_boundary(combined: &[u8], multibyte: bool) -> usize {
    let total = combined.len();
    let max_b = MAX_LEAF_BYTES.get();
    debug_assert!(total > max_b && total <= max_b * 2);
    let min_left = total - max_b;
    let max_left = max_b;
    let target = (total / 2).clamp(min_left, max_left);
    if !multibyte {
        return target;
    }
    // 优先在 target 附近向左找字符边界，找不到则向右找
    let mut pos = target;
    while pos >= min_left {
        if is_emacs_char_boundary(combined, pos, true) {
            return pos;
        }
        if pos == 0 {
            break;
        }
        pos -= 1;
    }
    let mut pos = target + 1;
    while pos <= max_left {
        if is_emacs_char_boundary(combined, pos, true) {
            return pos;
        }
        pos += 1;
    }
    panic!("no valid Emacs character boundary found when splitting leaf of len {total}");
}

/// SoA 布局的 16 叉 B+ 树内部节点。
#[derive(Clone)]
struct InternalNode {
    height: u8,
    len: u8,
    summary: NodeSummary,
    child_bytes: [usize; B_MAX],
    child_chars: [usize; B_MAX],
    child_newlines: [usize; B_MAX],
    children: [Option<Arc<RopeNode>>; B_MAX],
}

impl InternalNode {
    fn new(height: u8) -> Self {
        Self {
            height,
            len: 0,
            summary: NodeSummary::ZERO,
            child_bytes: [0; B_MAX],
            child_chars: [0; B_MAX],
            child_newlines: [0; B_MAX],
            children: std::array::from_fn(|_| None),
        }
    }

    fn from_children(children: Vec<Arc<RopeNode>>) -> Self {
        debug_assert!(!children.is_empty() && children.len() <= B_MAX);
        let child_h = children[0].height();
        let mut node = Self::new(child_h + 1);
        for child in children {
            debug_assert_eq!(child.height(), child_h);
            node.push(child);
        }
        node
    }

    #[inline]
    fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    fn child(&self, idx: usize) -> &Arc<RopeNode> {
        self.children[idx].as_ref().expect("valid child slot")
    }

    #[inline]
    fn child_mut(&mut self, idx: usize) -> &mut Arc<RopeNode> {
        self.children[idx].as_mut().expect("valid child slot")
    }

    #[inline]
    fn child_summary(&self, idx: usize) -> NodeSummary {
        NodeSummary {
            bytes: self.child_bytes[idx],
            chars: self.child_chars[idx],
            newlines: self.child_newlines[idx],
        }
    }

    #[inline]
    fn set_child_summary(&mut self, idx: usize, s: NodeSummary) {
        self.child_bytes[idx] = s.bytes;
        self.child_chars[idx] = s.chars;
        self.child_newlines[idx] = s.newlines;
    }

    /// 内部节点不会留死代码；仅通过 `push`/`insert_at`/`pop_*`/`refresh_child_summary` 增量维护摘要。

    #[inline]
    fn refresh_child_summary(&mut self, idx: usize) {
        let old = self.child_summary(idx);
        let new = self.child(idx).summary();
        self.set_child_summary(idx, new);
        self.summary.bytes = self.summary.bytes + new.bytes - old.bytes;
        self.summary.chars = self.summary.chars + new.chars - old.chars;
        self.summary.newlines = self.summary.newlines + new.newlines - old.newlines;
    }

    fn push(&mut self, child: Arc<RopeNode>) {
        let idx = self.len();
        debug_assert!(idx < B_MAX);
        debug_assert_eq!(child.height() + 1, self.height);
        let s = child.summary();
        self.child_bytes[idx] = s.bytes;
        self.child_chars[idx] = s.chars;
        self.child_newlines[idx] = s.newlines;
        self.children[idx] = Some(child);
        self.len = (idx + 1) as u8;
        self.summary = self.summary.add(s);
    }

    fn insert_at(&mut self, idx: usize, child: Arc<RopeNode>) -> Option<Self> {
        debug_assert_eq!(child.height() + 1, self.height);
        let n = self.len();
        debug_assert!(idx <= n);
        if n < B_MAX {
            for i in (idx..n).rev() {
                self.child_bytes[i + 1] = self.child_bytes[i];
                self.child_chars[i + 1] = self.child_chars[i];
                self.child_newlines[i + 1] = self.child_newlines[i];
                self.children[i + 1] = self.children[i].take();
            }
            let s = child.summary();
            self.child_bytes[idx] = s.bytes;
            self.child_chars[idx] = s.chars;
            self.child_newlines[idx] = s.newlines;
            self.children[idx] = Some(child);
            self.len = (n + 1) as u8;
            self.summary = self.summary.add(s);
            return None;
        }
        // 已满（B_MAX + 1 个孩子），均衡分裂为 B_MIN 和 B_MAX + 1 - B_MIN
        let mut all = Vec::with_capacity(B_MAX + 1);
        for i in 0..n {
            if i == idx {
                all.push(child.clone());
            }
            all.push(self.children[i].take().expect("valid child"));
        }
        if idx == n {
            all.push(child);
        }
        let right_children = all.split_off(B_MIN);
        *self = Self::from_children(all);
        Some(Self::from_children(right_children))
    }

    fn pop_last(&mut self) -> Arc<RopeNode> {
        let n = self.len();
        debug_assert!(n > 0);
        let idx = n - 1;
        let child = self.children[idx].take().expect("valid child");
        self.summary.bytes -= self.child_bytes[idx];
        self.summary.chars -= self.child_chars[idx];
        self.summary.newlines -= self.child_newlines[idx];
        self.child_bytes[idx] = 0;
        self.child_chars[idx] = 0;
        self.child_newlines[idx] = 0;
        self.len = idx as u8;
        child
    }

    fn pop_first(&mut self) -> Arc<RopeNode> {
        let n = self.len();
        debug_assert!(n > 0);
        let child = self.children[0].take().expect("valid child");
        self.summary.bytes -= self.child_bytes[0];
        self.summary.chars -= self.child_chars[0];
        self.summary.newlines -= self.child_newlines[0];
        for i in 1..n {
            self.child_bytes[i - 1] = self.child_bytes[i];
            self.child_chars[i - 1] = self.child_chars[i];
            self.child_newlines[i - 1] = self.child_newlines[i];
            self.children[i - 1] = self.children[i].take();
        }
        let last = n - 1;
        self.child_bytes[last] = 0;
        self.child_chars[last] = 0;
        self.child_newlines[last] = 0;
        self.len = last as u8;
        child
    }

    /// 定位包含 `byte_pos` 的孩子索引与该孩子起始字节偏移。
    /// `inclusive_end = true` 时，`byte_pos == child_end` 仍归属当前孩子（用于插入定位）。
    #[inline]
    fn locate_byte(&self, byte_pos: usize, inclusive_end: bool) -> (usize, usize) {
        let n = self.len();
        let mut offset = 0usize;
        for i in 0..n {
            let b = self.child_bytes[i];
            let end = offset + b;
            if byte_pos < end || (inclusive_end && byte_pos == end) || i + 1 == n {
                return (i, offset);
            }
            offset = end;
        }
        unreachable!("internal node is never empty")
    }

    #[inline]
    fn locate_char(&self, char_pos: usize) -> (usize, usize, usize) {
        let n = self.len();
        let mut byte_off = 0usize;
        let mut char_off = 0usize;
        for i in 0..n {
            let c = self.child_chars[i];
            let end_c = char_off + c;
            if char_pos <= end_c || i + 1 == n {
                return (i, byte_off, char_off);
            }
            byte_off += self.child_bytes[i];
            char_off = end_c;
        }
        unreachable!("internal node is never empty")
    }
}

#[derive(Clone)]
enum RopeNode {
    Leaf(LeafGapChunk),
    Internal(InternalNode),
}

impl RopeNode {
    #[inline]
    fn height(&self) -> u8 {
        match self {
            Self::Leaf(_) => 0,
            Self::Internal(n) => n.height,
        }
    }

    #[inline]
    fn summary(&self) -> NodeSummary {
        match self {
            Self::Leaf(l) => l.summary(),
            Self::Internal(n) => n.summary,
        }
    }
}

/// 持久化 Chunked B+ Rope 文本存储后端。
#[derive(Clone)]
pub(in crate::buffer) struct RopeTextBackend {
    root: Option<Arc<RopeNode>>,
    multibyte: bool,
}

impl RopeTextBackend {
    pub(in crate::buffer) fn new() -> Self {
        Self {
            root: None,
            multibyte: true,
        }
    }

    pub(in crate::buffer) fn from_str(text: &str) -> Self {
        let decoded = crate::buffer::text::storage_string_to_emacs_buffer_bytes(text);
        Self::from_emacs_bytes(decoded.bytes(), decoded.multibyte())
    }

    pub(in crate::buffer) fn from_emacs_bytes(bytes: &[u8], multibyte: bool) -> Self {
        Self {
            root: build_tree_from_bytes(bytes, multibyte, false),
            multibyte,
        }
    }

    pub(in crate::buffer) fn from_snapshot(snapshot: BufferTextBytesSnapshot) -> Self {
        Self::from_emacs_bytes(snapshot.bytes(), snapshot.is_multibyte())
    }

    #[cfg(test)]
    pub(in crate::buffer) fn debug_layout(&self) -> TextBackendDebugLayout {
        TextBackendDebugLayout::Rope(self.metrics())
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn len(&self) -> usize {
        self.summary().bytes
    }

    #[allow(dead_code)]
    pub(in crate::buffer) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(in crate::buffer) fn is_multibyte(&self) -> bool {
        self.multibyte
    }

    #[allow(dead_code)]
    pub(in crate::buffer) fn newline_count(&self) -> usize {
        self.summary().newlines
    }

    /// `O(log N)` 统计逻辑字节区间 `[0, byte_pos)` 内的 `\n` 个数。
    pub(in crate::buffer) fn newlines_before(&self, byte_pos: usize) -> usize {
        let summary = self.summary();
        if byte_pos == 0 || summary.newlines == 0 {
            return 0;
        }
        if byte_pos >= summary.bytes {
            return summary.newlines;
        }
        newlines_before_in_node(self.root.as_ref().unwrap(), byte_pos)
    }

    /// `O(log N)` 查找整棵 Rope 中第 `ordinal_1based`（1-based）个 `\n` 的逻辑字节偏移。
    pub(in crate::buffer) fn nth_newline_byte_pos(&self, ordinal_1based: usize) -> Option<usize> {
        let summary = self.summary();
        if ordinal_1based == 0 || ordinal_1based > summary.newlines {
            return None;
        }
        nth_newline_byte_in_node(self.root.as_ref().unwrap(), ordinal_1based)
    }

    /// `O(log N)` 统计 `[from, limit)` 内的 `\n` 数量。
    pub(in crate::buffer) fn count_newlines_in_range(
        &self,
        from: EmacsBytePos,
        limit: EmacsBytePos,
    ) -> usize {
        let from = from.get();
        let limit = limit.get();
        if from >= limit || self.summary().newlines == 0 {
            return 0;
        }
        self.newlines_before(limit) - self.newlines_before(from)
    }

    /// `O(log N)` 返回 `[from, limit)` 内第 `n` 个 `\n` 之后的位置与实际跨越的行数。
    pub(in crate::buffer) fn nth_newline_in_range(
        &self,
        from: EmacsBytePos,
        limit: EmacsBytePos,
        n: usize,
    ) -> (EmacsBytePos, usize) {
        let from_u = from.get();
        let limit_u = limit.get();
        if n == 0 || from_u >= limit_u || self.summary().newlines == 0 {
            return (from, 0);
        }
        let base = self.newlines_before(from_u);
        match self.nth_newline_byte_pos(base.saturating_add(n)) {
            Some(at) if at < limit_u => (EmacsBytePos::new(at + 1), n),
            _ => {
                let before_limit = self.newlines_before(limit_u);
                let crossed = before_limit - base;
                if crossed == 0 {
                    (from, 0)
                } else {
                    let last = self
                        .nth_newline_byte_pos(before_limit)
                        .expect("before_limit > base guarantees last newline exists");
                    (EmacsBytePos::new(last + 1), crossed)
                }
            }
        }
    }

    /// `O(log N)` 对应 `forward-line -n`：在 `[floor, from]` 范围内回退最多 `n` 行。
    pub(in crate::buffer) fn lines_backward_in_range(
        &self,
        from: EmacsBytePos,
        floor: EmacsBytePos,
        n: usize,
    ) -> (EmacsBytePos, usize) {
        let from_u = from.get();
        let floor_u = floor.get();
        if from_u <= floor_u || self.summary().newlines == 0 {
            return (floor, 0);
        }
        let base = self.newlines_before(floor_u);
        let above = self.newlines_before(from_u) - base;
        let moved = above.min(n);
        if above > moved {
            let nl = self
                .nth_newline_byte_pos(base + above - moved)
                .expect("above > moved guarantees target newline exists");
            (EmacsBytePos::new(nl + 1), moved)
        } else {
            (floor, moved)
        }
    }

    /// `O(log N)` 查找 `[from, limit)` 内第一个 `\n` 的字节偏移（自动跳过零换行子树）。
    pub(in crate::buffer) fn next_newline_in_range(
        &self,
        from: EmacsBytePos,
        limit: EmacsBytePos,
    ) -> Option<EmacsBytePos> {
        let from_u = from.get();
        let limit_u = limit.get();
        if from_u >= limit_u || self.summary().newlines == 0 {
            return None;
        }
        let base = self.newlines_before(from_u);
        self.nth_newline_byte_pos(base + 1)
            .filter(|&at| at < limit_u)
            .map(EmacsBytePos::new)
    }

    /// `O(log N)` 查找 `[floor, from)` 内最后一个 `\n` 的字节偏移（自动跳过零换行子树）。
    pub(in crate::buffer) fn prev_newline_in_range(
        &self,
        from: EmacsBytePos,
        floor: EmacsBytePos,
    ) -> Option<EmacsBytePos> {
        let from_u = from.get();
        let floor_u = floor.get();
        if from_u <= floor_u || self.summary().newlines == 0 {
            return None;
        }
        let before = self.newlines_before(from_u);
        if before == 0 {
            return None;
        }
        self.nth_newline_byte_pos(before)
            .filter(|&at| at >= floor_u)
            .map(EmacsBytePos::new)
    }

    pub(in crate::buffer) fn set_multibyte(&mut self, multibyte: bool) {
        if self.multibyte == multibyte {
            return;
        }
        let bytes = self.dump_text();
        self.multibyte = multibyte;
        self.root = build_tree_from_bytes(&bytes, multibyte, false);
    }

    pub(in crate::buffer) fn byte_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> u8 {
        let pos = pos.get();
        let len = self.len();
        assert!(
            pos < len,
            "byte_at: position {pos} out of range (len {len})"
        );
        let (leaf, local) = find_leaf_at_byte(self.root.as_ref().unwrap(), pos);
        leaf.byte_at(local)
    }

    pub(in crate::buffer) fn emacs_byte_at_pos(&self, pos: EmacsBytePos) -> Option<u8> {
        (pos.get() < self.len()).then(|| self.byte_at_emacs_byte_pos(pos))
    }

    pub(in crate::buffer) fn char_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> Option<char> {
        self.char_code_at_emacs_byte_pos(pos)
            .and_then(char::from_u32)
    }

    pub(in crate::buffer) fn char_code_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> Option<u32> {
        let pos_usize = pos.get();
        if pos_usize >= self.len() {
            return None;
        }
        // 校验字符边界（与旧实现及 GapBuffer 契约一致）
        let (leaf, local) = find_leaf_at_byte(self.root.as_ref().unwrap(), pos_usize);
        if self.multibyte && !leaf.raw_unibyte {
            let _ = leaf.byte_to_char(local, true);
        }
        Some(leaf.char_code_at(local, self.multibyte))
    }

    /// 返回包含逻辑字节 `pos` 的叶内连续物理切片窗口 `(logical_start, ptr, len)`。
    pub(in crate::buffer) fn contiguous_window_at(
        &self,
        pos: usize,
    ) -> Option<(usize, *const u8, usize)> {
        if pos >= self.len() {
            return None;
        }
        let (leaf, leaf_base, local) = find_leaf_with_base_at_byte(self.root.as_ref()?, pos);
        Some(leaf.contiguous_window_at(leaf_base, local))
    }

    /// 返回紧邻 `end`（不含）之前的叶内连续物理切片窗口，供反向扫描复用。
    pub(in crate::buffer) fn contiguous_window_before(
        &self,
        end: EmacsBytePos,
    ) -> Option<(EmacsBytePos, &[u8])> {
        let end = end.get();
        if end == 0 || end > self.len() {
            return None;
        }
        let (leaf, leaf_base, local_last) =
            find_leaf_with_base_at_byte(self.root.as_ref()?, end - 1);
        Some(leaf.contiguous_window_before(leaf_base, local_last + 1))
    }

    pub(in crate::buffer) fn emacs_byte_pos_to_char_pos(&self, byte_pos: EmacsBytePos) -> CharPos0 {
        let byte_pos = byte_pos.get();
        let len = self.len();
        assert!(
            byte_pos <= len,
            "byte_to_char: byte_pos ({byte_pos}) > len ({len})"
        );
        if byte_pos == 0 {
            return CharPos0::ZERO;
        }
        let summary = self.summary();
        if byte_pos == summary.bytes {
            return CharPos0::new(summary.chars);
        }
        if !self.multibyte {
            return CharPos0::new(byte_pos);
        }
        CharPos0::new(byte_to_char_in_node(
            self.root.as_ref().unwrap(),
            byte_pos,
            self.multibyte,
        ))
    }

    pub(in crate::buffer) fn char_pos_to_emacs_byte_pos(&self, char_pos: CharPos0) -> EmacsBytePos {
        let char_pos = char_pos.get();
        let summary = self.summary();
        if char_pos >= summary.chars {
            if char_pos > summary.chars {
                tracing::debug!(
                    "rope char_to_byte: char_pos ({char_pos}) exceeds char_count ({}), clamping",
                    summary.chars
                );
            }
            return EmacsBytePos::new(summary.bytes);
        }
        if char_pos == 0 {
            return EmacsBytePos::ZERO;
        }
        if !self.multibyte {
            return EmacsBytePos::new(char_pos);
        }
        EmacsBytePos::new(char_to_byte_in_node(
            self.root.as_ref().unwrap(),
            char_pos,
            self.multibyte,
        ))
    }

    pub(in crate::buffer) fn text_emacs_byte_range(&self, range: EmacsByteRange) -> String {
        let start = range.start().get();
        let end = range.end().get();
        assert!(start <= end, "text_range: start ({start}) > end ({end})");
        assert!(
            end <= self.len(),
            "text_range: end ({end}) > len ({})",
            self.len()
        );
        let mut out = Vec::with_capacity(end - start);
        self.copy_emacs_byte_range_to(range, &mut out);
        neovm_value::emacs_char::emacs_bytes_to_lossy_string(&out, self.multibyte)
    }

    pub(in crate::buffer) fn copy_emacs_byte_range_to(
        &self,
        range: EmacsByteRange,
        out: &mut Vec<u8>,
    ) {
        let start = range.start().get();
        let end = range.end().get();
        assert!(
            start <= end,
            "copy_emacs_bytes_to: start ({start}) > end ({end})"
        );
        assert!(
            end <= self.len(),
            "copy_emacs_bytes_to: end ({end}) > emacs len ({})",
            self.len()
        );
        out.clear();
        out.reserve(end - start);
        self.for_each_emacs_byte_range_chunk(range, |chunk| {
            out.extend_from_slice(chunk);
            Ok::<(), ()>(())
        })
        .expect("infallible byte copy");
    }

    pub(in crate::buffer) fn for_each_emacs_byte_range_chunk<E>(
        &self,
        range: EmacsByteRange,
        mut f: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        let start = range.start().get();
        let end = range.end().get();
        assert!(
            start <= end,
            "for_each_emacs_byte_chunk: start ({start}) > end ({end})"
        );
        assert!(
            end <= self.len(),
            "for_each_emacs_byte_chunk: end ({end}) > emacs len ({})",
            self.len()
        );
        if start == end {
            return Ok(());
        }
        if let Some(root) = self.root.as_ref() {
            for_each_range_in_node(root, start, end, &mut f)?;
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn has_contiguous_emacs_byte_range(&self, range: EmacsByteRange) -> bool {
        let start = range.start().get();
        let end = range.end().get();
        assert!(
            start <= end,
            "has_contiguous_emacs_bytes: start ({start}) > end ({end})"
        );
        assert!(
            end <= self.len(),
            "has_contiguous_emacs_bytes: end ({end}) > emacs len ({})",
            self.len()
        );
        start == end || self.contiguous_slice(start, end).is_some()
    }

    #[doc(hidden)]
    pub fn with_contiguous_emacs_byte_range<R>(
        &self,
        range: EmacsByteRange,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Option<R> {
        let start = range.start().get();
        let end = range.end().get();
        assert!(
            start <= end,
            "with_contiguous_emacs_bytes: start ({start}) > end ({end})"
        );
        assert!(
            end <= self.len(),
            "with_contiguous_emacs_bytes: end ({end}) > emacs len ({})",
            self.len()
        );
        if start == end {
            return Some(f(&[]));
        }
        self.contiguous_slice(start, end).map(f)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(in crate::buffer) fn insert_measured_emacs_bytes(
        &mut self,
        pos: EmacsBytePos,
        bytes: &[u8],
        extent: TextExtent,
    ) {
        let byte_pos = pos;
        let pos = byte_pos.get();
        assert!(
            pos <= self.len(),
            "insert_emacs_bytes_both: position {pos} out of range (len {})",
            self.len()
        );
        if bytes.is_empty() {
            return;
        }
        debug_assert_eq!(
            extent.emacs_bytes().get(),
            bytes.len(),
            "insert_emacs_bytes_both: caller-supplied byte count mismatches actual"
        );
        debug_assert_eq!(
            extent.chars(),
            emacs_char_count_bytes(bytes, self.multibyte),
            "insert_emacs_bytes_both: caller-supplied nchars mismatches actual"
        );
        if self.root.is_none() {
            self.root = build_tree_from_bytes(bytes, self.multibyte, false);
            return;
        }

        // 热路径：单叶内原地插入（独占时单趟 B+ 树下探并在叶内校验字符边界，零额外树遍历）
        if bytes.len() <= MAX_LEAF_BYTES.get() {
            let root = self.root.as_mut().unwrap();
            let exclusive = Arc::strong_count(root) == 1;
            let outcome = if exclusive {
                try_insert_small_exclusive(root, pos, bytes, extent.chars().get(), self.multibyte)
            } else if can_insert_small_in_node(root, pos, bytes.len()) {
                insert_small_in_node(root, pos, bytes, extent.chars().get(), self.multibyte)
            } else {
                SmallInsertOutcome::Fallback
            };
            match outcome {
                SmallInsertOutcome::Done => return,
                SmallInsertOutcome::Split(right_sibling) => {
                    let old_root = self.root.take().unwrap();
                    self.root = Some(Arc::new(RopeNode::Internal(InternalNode::from_children(
                        vec![old_root, right_sibling],
                    ))));
                    return;
                }
                SmallInsertOutcome::Fallback => {}
            }
        }

        // 通用大块粘贴/raw-unibyte 边界路径
        self.emacs_byte_pos_to_char_pos(byte_pos);
        let insertion = build_tree_from_bytes(bytes, self.multibyte, false);
        let root = self.root.take();
        let (left, right) = split_tree_at_byte(root, pos, self.multibyte);
        let merged = concat_trees(left, insertion, self.multibyte);
        self.root = concat_trees(merged, right, self.multibyte);
    }

    pub(in crate::buffer) fn insert_measured_raw_unibyte_bytes(
        &mut self,
        pos: EmacsBytePos,
        bytes: &[u8],
        extent: TextExtent,
    ) {
        let byte_pos = pos;
        let pos = byte_pos.get();
        assert!(
            pos <= self.len(),
            "insert_emacs_bytes_both: position {pos} out of range (len {})",
            self.len()
        );
        if bytes.is_empty() {
            return;
        }
        debug_assert_eq!(
            extent.emacs_bytes().get(),
            bytes.len(),
            "insert_emacs_bytes_both: caller-supplied byte count mismatches actual"
        );
        debug_assert_eq!(
            extent.chars(),
            emacs_char_count_bytes(bytes, false),
            "insert_emacs_bytes_both: caller-supplied nchars mismatches actual"
        );
        self.emacs_byte_pos_to_char_pos(byte_pos);

        // 保持与 GNU `insert_1_both` 加性字符数一致：raw-unibyte 块不与 multibyte 邻居合并
        let insertion = build_tree_from_bytes(bytes, false, true);
        let root = self.root.take();
        let (left, right) = split_tree_at_byte(root, pos, self.multibyte);
        let merged = concat_trees_no_coalesce(left, insertion);
        self.root = concat_trees_no_coalesce(merged, right);
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(in crate::buffer) fn delete_measured_range(&mut self, range: TextEditRange) {
        let start = range.byte_start().get();
        let end = range.byte_end().get();
        let nchars = range.char_len().get();
        assert!(
            start <= end,
            "delete_range_both: start ({start}) > end ({end})"
        );
        assert!(
            end <= self.len(),
            "delete_range_both: end ({end}) > len ({})",
            self.len()
        );
        if start == end {
            return;
        }
        debug_assert_eq!(
            nchars,
            self.emacs_byte_pos_to_char_pos(range.byte_end()).get()
                - self.emacs_byte_pos_to_char_pos(range.byte_start()).get(),
            "delete_range_both: caller-supplied nchars mismatches actual"
        );

        if start == 0 && end == self.len() {
            self.root = None;
            return;
        }

        // 热路径：单叶内原地删除（退格/Delete 零 memmove），仅当删后仍满足填充要求时走此路径
        if let Some(root) = self.root.as_mut() {
            let is_single_leaf_tree = matches!(root.as_ref(), RopeNode::Leaf(_));
            if delete_in_single_leaf(
                root,
                start,
                end,
                nchars,
                self.multibyte,
                is_single_leaf_tree,
            ) {
                return;
            }
        }

        let root = self.root.take();
        let (left, rest) = split_tree_at_byte(root, start, self.multibyte);
        let (_deleted, right) = split_tree_at_byte(rest, end - start, self.multibyte);
        self.root = concat_trees(left, right, self.multibyte);
    }

    pub(in crate::buffer) fn replace_measured_range(
        &mut self,
        replacement: TextReplacement,
        bytes: &[u8],
    ) {
        let old_range = replacement.old_range();
        let start = old_range.byte_start().get();
        let end = old_range.byte_end().get();
        assert!(
            start <= end,
            "replace_range_both: start ({start}) > end ({end})"
        );
        assert!(
            end <= self.len(),
            "replace_range_both: end ({end}) > len ({})",
            self.len()
        );
        if old_range.is_empty() && bytes.is_empty() {
            return;
        }
        debug_assert_eq!(
            replacement.new_byte_len().get(),
            bytes.len(),
            "replace_range_both: caller-supplied new byte count mismatches actual"
        );
        debug_assert_eq!(
            replacement.new_char_len(),
            emacs_char_count_bytes(bytes, self.multibyte),
            "replace_range_both: caller-supplied new char count mismatches actual"
        );
        self.emacs_byte_pos_to_char_pos(old_range.byte_start());
        self.emacs_byte_pos_to_char_pos(old_range.byte_end());

        // 热路径：同叶原地替换
        if let Some(root) = self.root.as_mut() {
            let is_single_leaf_tree = matches!(root.as_ref(), RopeNode::Leaf(_));
            if replace_in_single_leaf(
                root,
                start,
                end,
                old_range.char_len().get(),
                bytes,
                replacement.new_char_len().get(),
                self.multibyte,
                is_single_leaf_tree,
            ) {
                return;
            }
        }

        let root = self.root.take();
        let (left, rest) = split_tree_at_byte(root, start, self.multibyte);
        let (_deleted, right) = split_tree_at_byte(rest, end - start, self.multibyte);
        let inserted = build_tree_from_bytes(bytes, self.multibyte, false);
        let merged = concat_trees(left, inserted, self.multibyte);
        self.root = concat_trees(merged, right, self.multibyte);
    }

    pub(in crate::buffer) fn replace_same_len_measured_range(
        &mut self,
        replacement: TextReplacement,
        bytes: &[u8],
    ) {
        let old_range = replacement.old_range();
        let start = old_range.byte_start().get();
        let end = old_range.byte_end().get();
        assert!(
            start <= end,
            "replace_same_len_range: start ({start}) > end ({end})"
        );
        assert!(
            end <= self.len(),
            "replace_same_len_range: end ({end}) > len ({})",
            self.len()
        );
        assert_eq!(
            bytes.len(),
            end - start,
            "replace_same_len_range: replacement Emacs-byte length ({}) must match replaced length ({})",
            bytes.len(),
            end - start
        );
        assert_eq!(
            replacement.new_byte_len().get(),
            bytes.len(),
            "replace_same_len_range: measured new byte length ({}) mismatches replacement bytes ({})",
            replacement.new_byte_len().get(),
            bytes.len()
        );
        if start == end {
            return;
        }

        debug_assert_eq!(
            old_range.char_start(),
            self.emacs_byte_pos_to_char_pos(old_range.byte_start()),
            "replace_same_len_range: measured start char mismatches storage"
        );
        debug_assert_eq!(
            old_range.char_end(),
            self.emacs_byte_pos_to_char_pos(old_range.byte_end()),
            "replace_same_len_range: measured end char mismatches storage"
        );
        debug_assert_eq!(
            replacement.new_char_len().get(),
            TextExtent::from_emacs_bytes(bytes, self.multibyte)
                .chars()
                .get(),
            "replace_same_len_range: measured new char count mismatches replacement bytes"
        );
        self.replace_measured_range(replacement, bytes);
    }

    pub(in crate::buffer) fn dump_text(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.len());
        self.copy_emacs_byte_range_to(
            EmacsByteRange::new(EmacsBytePos::ZERO, self.metrics().emacs_byte_end()),
            &mut out,
        );
        out
    }

    pub(in crate::buffer) fn metrics(&self) -> TextMetrics {
        self.summary().to_text_metrics()
    }

    #[inline]
    fn summary(&self) -> NodeSummary {
        self.root
            .as_ref()
            .map(|r| r.summary())
            .unwrap_or(NodeSummary::ZERO)
    }

    fn contiguous_slice(&self, start: usize, end: usize) -> Option<&[u8]> {
        if start == end {
            return Some(&[]);
        }
        let root = self.root.as_ref()?;
        contiguous_slice_in_node(root, start, end)
    }

    #[cfg(test)]
    fn debug_chunk_lengths(&self) -> Vec<usize> {
        let mut lengths = Vec::new();
        if let Some(root) = self.root.as_ref() {
            collect_chunk_lengths(root, &mut lengths);
        }
        lengths
    }

    #[cfg(test)]
    fn debug_height(&self) -> u8 {
        self.root.as_ref().map(|r| r.height()).unwrap_or(0)
    }

    #[cfg(test)]
    fn assert_invariants(&self) {
        let Some(root) = self.root.as_ref() else {
            return;
        };
        let summary = assert_node_invariants(root, self.multibyte, true);
        assert_eq!(summary, self.summary());
    }
}

impl fmt::Display for RopeTextBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text_emacs_byte_range(EmacsByteRange::new(
            EmacsBytePos::ZERO,
            self.metrics().emacs_byte_end(),
        )))
    }
}

impl fmt::Debug for RopeTextBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.summary();
        f.debug_struct("RopeTextBackend")
            .field("bytes", &s.bytes)
            .field("chars", &s.chars)
            .field("newlines", &s.newlines)
            .field("height", &self.root.as_ref().map(|r| r.height()).unwrap_or(0))
            .field("multibyte", &self.multibyte)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// B+ 树查询原语
// ---------------------------------------------------------------------------

fn find_leaf_at_byte(mut node: &RopeNode, mut byte_pos: usize) -> (&LeafGapChunk, usize) {
    loop {
        match node {
            RopeNode::Leaf(leaf) => return (leaf, byte_pos),
            RopeNode::Internal(internal) => {
                let (idx, offset) = internal.locate_byte(byte_pos, false);
                byte_pos -= offset;
                node = internal.child(idx);
            }
        }
    }
}

fn find_leaf_with_base_at_byte(
    mut node: &RopeNode,
    mut byte_pos: usize,
) -> (&LeafGapChunk, usize, usize) {
    let mut base = 0usize;
    loop {
        match node {
            RopeNode::Leaf(leaf) => return (leaf, base, byte_pos),
            RopeNode::Internal(internal) => {
                let (idx, offset) = internal.locate_byte(byte_pos, false);
                base += offset;
                byte_pos -= offset;
                node = internal.child(idx);
            }
        }
    }
}

fn byte_to_char_in_node(mut node: &RopeNode, mut byte_pos: usize, multibyte: bool) -> usize {
    let mut char_acc = 0usize;
    loop {
        match node {
            RopeNode::Leaf(leaf) => {
                return char_acc + leaf.byte_to_char(byte_pos, multibyte);
            }
            RopeNode::Internal(internal) => {
                let n = internal.len();
                let mut offset = 0usize;
                for i in 0..n {
                    let b = internal.child_bytes[i];
                    let end = offset + b;
                    if byte_pos == end {
                        return char_acc + internal.child_chars[i];
                    }
                    if byte_pos < end || i + 1 == n {
                        byte_pos -= offset;
                        node = internal.child(i);
                        break;
                    }
                    offset = end;
                    char_acc += internal.child_chars[i];
                }
            }
        }
    }
}

fn newlines_before_in_node(mut node: &RopeNode, mut byte_pos: usize) -> usize {
    let mut nl_acc = 0usize;
    loop {
        match node {
            RopeNode::Leaf(leaf) => return nl_acc + leaf.newlines_before(byte_pos),
            RopeNode::Internal(internal) => {
                let n = internal.len();
                let mut offset = 0usize;
                for i in 0..n {
                    let b = internal.child_bytes[i];
                    let end = offset + b;
                    if byte_pos == end {
                        return nl_acc + internal.child_newlines[i];
                    }
                    if byte_pos < end || i + 1 == n {
                        byte_pos -= offset;
                        node = internal.child(i);
                        break;
                    }
                    offset = end;
                    nl_acc += internal.child_newlines[i];
                }
            }
        }
    }
}

fn nth_newline_byte_in_node(mut node: &RopeNode, mut ordinal_1based: usize) -> Option<usize> {
    let mut byte_acc = 0usize;
    loop {
        match node {
            RopeNode::Leaf(leaf) => {
                return leaf.nth_newline_local(ordinal_1based).map(|off| byte_acc + off);
            }
            RopeNode::Internal(internal) => {
                let n = internal.len();
                let mut found = None;
                for i in 0..n {
                    let nl = internal.child_newlines[i];
                    if ordinal_1based <= nl {
                        found = Some(i);
                        break;
                    }
                    ordinal_1based -= nl;
                    byte_acc += internal.child_bytes[i];
                }
                let idx = found?;
                node = internal.child(idx);
            }
        }
    }
}

fn char_to_byte_in_node(mut node: &RopeNode, mut char_pos: usize, multibyte: bool) -> usize {
    let mut byte_acc = 0usize;
    loop {
        match node {
            RopeNode::Leaf(leaf) => {
                return byte_acc + leaf.char_to_byte(char_pos, multibyte);
            }
            RopeNode::Internal(internal) => {
                let (idx, byte_off, char_off) = internal.locate_char(char_pos);
                byte_acc += byte_off;
                char_pos -= char_off;
                if char_pos == internal.child_chars[idx] {
                    return byte_acc + internal.child_bytes[idx];
                }
                node = internal.child(idx);
            }
        }
    }
}

fn for_each_range_in_node<E>(
    node: &RopeNode,
    start: usize,
    end: usize,
    f: &mut impl FnMut(&[u8]) -> Result<(), E>,
) -> Result<(), E> {
    if start >= end {
        return Ok(());
    }
    match node {
        RopeNode::Leaf(leaf) => leaf.for_each_slice(start, end, f),
        RopeNode::Internal(internal) => {
            let mut offset = 0usize;
            for i in 0..internal.len() {
                let child_len = internal.child_bytes[i];
                let child_end = offset + child_len;
                if child_end > start {
                    let local_start = start.saturating_sub(offset);
                    let local_end = end.min(child_end) - offset;
                    for_each_range_in_node(internal.child(i), local_start, local_end, f)?;
                }
                offset = child_end;
                if offset >= end {
                    break;
                }
            }
            Ok(())
        }
    }
}

fn contiguous_slice_in_node(mut node: &RopeNode, mut start: usize, mut end: usize) -> Option<&[u8]> {
    loop {
        match node {
            RopeNode::Leaf(leaf) => return leaf.contiguous_slice(start, end),
            RopeNode::Internal(internal) => {
                let (idx, offset) = internal.locate_byte(start, false);
                let child_end = offset + internal.child_bytes[idx];
                if end > child_end {
                    return None;
                }
                start -= offset;
                end -= offset;
                node = internal.child(idx);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// B+ 树原地热路径编辑（CoW `Arc::make_mut`）
// ---------------------------------------------------------------------------

/// 单叶温和溢出二分的最大合并字节数：预留 `MAX_MULTIBYTE_LENGTH` 保证区间内必然存在 Emacs 字符边界。
const MAX_SINGLE_SPLIT_TOTAL: usize =
    MAX_LEAF_BYTES.get() * 2 - neovm_value::emacs_char::MAX_MULTIBYTE_LENGTH;

fn can_insert_small_in_node(mut node: &RopeNode, mut byte_pos: usize, add_len: usize) -> bool {
    loop {
        match node {
            RopeNode::Leaf(leaf) => {
                return !leaf.raw_unibyte && leaf.byte_len() + add_len <= MAX_SINGLE_SPLIT_TOTAL;
            }
            RopeNode::Internal(internal) => {
                let (idx, offset) = internal.locate_byte(byte_pos, true);
                byte_pos -= offset;
                node = internal.child(idx);
            }
        }
    }
}

enum SmallInsertOutcome {
    Done,
    Split(Arc<RopeNode>),
    Fallback,
}

/// 独占所有权单趟热路径：沿 `Arc::get_mut` 下探一次，若中途遇到共享节点则退回 CoW 路径，
/// 避免在未确认可原地编辑前无谓克隆节点。
fn try_insert_small_exclusive(
    node: &mut Arc<RopeNode>,
    byte_pos: usize,
    bytes: &[u8],
    chars: usize,
    multibyte: bool,
) -> SmallInsertOutcome {
    if Arc::strong_count(node) > 1 {
        return if can_insert_small_in_node(node, byte_pos, bytes.len()) {
            insert_small_in_node(node, byte_pos, bytes, chars, multibyte)
        } else {
            SmallInsertOutcome::Fallback
        };
    }
    match Arc::get_mut(node).expect("unique Arc checked above") {
        RopeNode::Leaf(leaf) => {
            if leaf.raw_unibyte || leaf.byte_len() + bytes.len() > MAX_SINGLE_SPLIT_TOTAL {
                return SmallInsertOutcome::Fallback;
            }
            assert!(
                leaf.is_char_boundary(byte_pos, multibyte),
                "rope byte boundary: position {byte_pos} is not an Emacs character boundary"
            );
            if leaf.byte_len() + bytes.len() <= MAX_LEAF_BYTES.get() {
                leaf.insert_in_place(byte_pos, bytes, chars, multibyte);
                SmallInsertOutcome::Done
            } else {
                let (left_leaf, right_leaf) = leaf.insert_and_split(byte_pos, bytes, multibyte);
                *leaf = left_leaf;
                SmallInsertOutcome::Split(Arc::new(RopeNode::Leaf(right_leaf)))
            }
        }
        RopeNode::Internal(internal) => {
            let (idx, offset) = internal.locate_byte(byte_pos, true);
            let local_pos = byte_pos - offset;
            let outcome = try_insert_small_exclusive(
                internal.child_mut(idx),
                local_pos,
                bytes,
                chars,
                multibyte,
            );
            match outcome {
                SmallInsertOutcome::Done => {
                    internal.refresh_child_summary(idx);
                    SmallInsertOutcome::Done
                }
                SmallInsertOutcome::Split(right_child) => {
                    internal.refresh_child_summary(idx);
                    if let Some(split_right) = internal.insert_at(idx + 1, right_child) {
                        SmallInsertOutcome::Split(Arc::new(RopeNode::Internal(split_right)))
                    } else {
                        SmallInsertOutcome::Done
                    }
                }
                SmallInsertOutcome::Fallback => SmallInsertOutcome::Fallback,
            }
        }
    }
}

fn insert_small_in_node(
    node: &mut Arc<RopeNode>,
    byte_pos: usize,
    bytes: &[u8],
    chars: usize,
    multibyte: bool,
) -> SmallInsertOutcome {
    match Arc::make_mut(node) {
        RopeNode::Leaf(leaf) => {
            assert!(
                leaf.is_char_boundary(byte_pos, multibyte),
                "rope byte boundary: position {byte_pos} is not an Emacs character boundary"
            );
            if leaf.byte_len() + bytes.len() <= MAX_LEAF_BYTES.get() {
                leaf.insert_in_place(byte_pos, bytes, chars, multibyte);
                SmallInsertOutcome::Done
            } else {
                let (left_leaf, right_leaf) = leaf.insert_and_split(byte_pos, bytes, multibyte);
                *leaf = left_leaf;
                SmallInsertOutcome::Split(Arc::new(RopeNode::Leaf(right_leaf)))
            }
        }
        RopeNode::Internal(internal) => {
            // `byte_pos == child_end` 优先归属左侧叶子，利于末尾连续追加打字
            let (idx, offset) = internal.locate_byte(byte_pos, true);
            let local_pos = byte_pos - offset;
            let outcome = insert_small_in_node(
                internal.child_mut(idx),
                local_pos,
                bytes,
                chars,
                multibyte,
            );
            match outcome {
                SmallInsertOutcome::Done => {
                    internal.refresh_child_summary(idx);
                    SmallInsertOutcome::Done
                }
                SmallInsertOutcome::Split(right_child) => {
                    internal.refresh_child_summary(idx);
                    if let Some(split_right) = internal.insert_at(idx + 1, right_child) {
                        SmallInsertOutcome::Split(Arc::new(RopeNode::Internal(split_right)))
                    } else {
                        SmallInsertOutcome::Done
                    }
                }
                SmallInsertOutcome::Fallback => SmallInsertOutcome::Fallback,
            }
        }
    }
}

fn delete_in_single_leaf(
    node: &mut Arc<RopeNode>,
    start: usize,
    end: usize,
    nchars: usize,
    multibyte: bool,
    is_single_leaf_tree: bool,
) -> bool {
    if Arc::strong_count(node) == 1 {
        return try_delete_in_single_leaf_exclusive(
            node,
            start,
            end,
            nchars,
            multibyte,
            is_single_leaf_tree,
        );
    }
    // 共享路径先预检，避免回退时白做 CoW 克隆
    if !can_delete_in_single_leaf(node, start, end, is_single_leaf_tree) {
        return false;
    }
    delete_in_single_leaf_unchecked(node, start, end, nchars, multibyte);
    true
}

fn try_delete_in_single_leaf_exclusive(
    node: &mut Arc<RopeNode>,
    start: usize,
    end: usize,
    nchars: usize,
    multibyte: bool,
    is_single_leaf_tree: bool,
) -> bool {
    if Arc::strong_count(node) > 1 {
        if !can_delete_in_single_leaf(node, start, end, is_single_leaf_tree) {
            return false;
        }
        delete_in_single_leaf_unchecked(node, start, end, nchars, multibyte);
        return true;
    }
    match Arc::get_mut(node).expect("unique Arc checked above") {
        RopeNode::Leaf(leaf) => {
            let remaining = leaf.byte_len() - (end - start);
            let ok = if is_single_leaf_tree {
                remaining > 0
            } else {
                remaining >= MIN_LEAF_BYTES
            };
            if !ok {
                return false;
            }
            leaf.delete_in_place(start, end, nchars, multibyte);
            true
        }
        RopeNode::Internal(internal) => {
            let (idx, offset) = internal.locate_byte(start, false);
            let child_end = offset + internal.child_bytes[idx];
            if end > child_end {
                return false;
            }
            if try_delete_in_single_leaf_exclusive(
                internal.child_mut(idx),
                start - offset,
                end - offset,
                nchars,
                multibyte,
                false,
            ) {
                internal.refresh_child_summary(idx);
                true
            } else {
                false
            }
        }
    }
}

fn can_delete_in_single_leaf(
    mut node: &RopeNode,
    mut start: usize,
    mut end: usize,
    is_single_leaf_tree: bool,
) -> bool {
    loop {
        match node {
            RopeNode::Leaf(leaf) => {
                let remaining = leaf.byte_len() - (end - start);
                return if is_single_leaf_tree {
                    remaining > 0
                } else {
                    remaining >= MIN_LEAF_BYTES
                };
            }
            RopeNode::Internal(internal) => {
                let (idx, offset) = internal.locate_byte(start, false);
                let child_end = offset + internal.child_bytes[idx];
                if end > child_end {
                    return false;
                }
                start -= offset;
                end -= offset;
                node = internal.child(idx);
            }
        }
    }
}

fn delete_in_single_leaf_unchecked(
    node: &mut Arc<RopeNode>,
    start: usize,
    end: usize,
    nchars: usize,
    multibyte: bool,
) {
    match Arc::make_mut(node) {
        RopeNode::Leaf(leaf) => {
            leaf.delete_in_place(start, end, nchars, multibyte);
        }
        RopeNode::Internal(internal) => {
            let (idx, offset) = internal.locate_byte(start, false);
            delete_in_single_leaf_unchecked(
                internal.child_mut(idx),
                start - offset,
                end - offset,
                nchars,
                multibyte,
            );
            internal.refresh_child_summary(idx);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn replace_in_single_leaf(
    node: &mut Arc<RopeNode>,
    start: usize,
    end: usize,
    old_chars: usize,
    bytes: &[u8],
    new_chars: usize,
    multibyte: bool,
    is_single_leaf_tree: bool,
) -> bool {
    if !can_replace_in_single_leaf(node, start, end, bytes.len(), is_single_leaf_tree) {
        return false;
    }
    replace_in_single_leaf_unchecked(node, start, end, old_chars, bytes, new_chars, multibyte);
    true
}

fn can_replace_in_single_leaf(
    mut node: &RopeNode,
    mut start: usize,
    mut end: usize,
    new_len: usize,
    is_single_leaf_tree: bool,
) -> bool {
    loop {
        match node {
            RopeNode::Leaf(leaf) => {
                if leaf.raw_unibyte {
                    return false;
                }
                let old_len = end - start;
                let final_len = leaf.byte_len() + new_len - old_len;
                if final_len == 0 || final_len > MAX_LEAF_BYTES.get() {
                    return false;
                }
                return is_single_leaf_tree || final_len >= MIN_LEAF_BYTES;
            }
            RopeNode::Internal(internal) => {
                let (idx, offset) = internal.locate_byte(start, start == end);
                let child_end = offset + internal.child_bytes[idx];
                if end > child_end {
                    return false;
                }
                start -= offset;
                end -= offset;
                node = internal.child(idx);
            }
        }
    }
}

fn replace_in_single_leaf_unchecked(
    node: &mut Arc<RopeNode>,
    start: usize,
    end: usize,
    old_chars: usize,
    bytes: &[u8],
    new_chars: usize,
    multibyte: bool,
) {
    match Arc::make_mut(node) {
        RopeNode::Leaf(leaf) => {
            leaf.replace_in_place(start, end, old_chars, bytes, new_chars, multibyte);
        }
        RopeNode::Internal(internal) => {
            let (idx, offset) = internal.locate_byte(start, start == end);
            replace_in_single_leaf_unchecked(
                internal.child_mut(idx),
                start - offset,
                end - offset,
                old_chars,
                bytes,
                new_chars,
                multibyte,
            );
            internal.refresh_child_summary(idx);
        }
    }
}

// ---------------------------------------------------------------------------
// B+ 树自底向上构建、按字节分裂与按高度平衡合并
// ---------------------------------------------------------------------------

fn split_leaf_len(bytes: &[u8], multibyte: bool) -> EmacsByteLen {
    if bytes.len() <= MAX_LEAF_BYTES.get() {
        return EmacsByteLen::new(bytes.len());
    }
    if !multibyte {
        return MAX_LEAF_BYTES;
    }
    let mut end = MAX_LEAF_BYTES.get();
    while end > 0 && !is_emacs_char_boundary(bytes, end, true) {
        end -= 1;
    }
    assert!(end > 0, "Emacs multibyte character exceeds rope leaf size");
    EmacsByteLen::new(end)
}

/// 自底向上 O(N) 一次构造完全平衡的 B+ 树（无旋转、无反复拆合）。
fn build_tree_from_bytes(
    bytes: &[u8],
    multibyte: bool,
    raw_unibyte: bool,
) -> Option<Arc<RopeNode>> {
    if bytes.is_empty() {
        return None;
    }
    let mut level: Vec<Arc<RopeNode>> = Vec::with_capacity(bytes.len() / MAX_LEAF_BYTES.get() + 1);
    let mut rest = bytes;
    let effective_multibyte = multibyte && !raw_unibyte;
    while !rest.is_empty() {
        let take = split_leaf_len(rest, effective_multibyte).get();
        let leaf = LeafGapChunk::from_slice(&rest[..take], effective_multibyte, raw_unibyte);
        level.push(Arc::new(RopeNode::Leaf(leaf)));
        rest = &rest[take..];
    }
    Some(build_bplus_from_level(level))
}

/// 将同一高度的非空节点列表打包为严格满足 `B_MIN..=B_MAX` 的 B+ 树。
fn build_bplus_from_level(mut level: Vec<Arc<RopeNode>>) -> Arc<RopeNode> {
    debug_assert!(!level.is_empty());
    while level.len() > 1 {
        let n = level.len();
        let mut next_level = Vec::with_capacity(n.div_ceil(B_MAX));
        let mut iter = level.into_iter();
        let mut remaining = n;
        while remaining > 0 {
            // 防止尾节点不足 B_MIN：当剩余在 (B_MAX, B_MAX + B_MIN) 区间时均分最后两组
            let take = if remaining <= B_MAX {
                remaining
            } else if remaining < B_MAX + B_MIN {
                remaining / 2
            } else {
                B_MAX
            };
            let group: Vec<_> = iter.by_ref().take(take).collect();
            next_level.push(Arc::new(RopeNode::Internal(InternalNode::from_children(
                group,
            ))));
            remaining -= take;
        }
        level = next_level;
    }
    level.pop().unwrap()
}

fn leftmost_leaf(mut node: &RopeNode) -> &LeafGapChunk {
    loop {
        match node {
            RopeNode::Leaf(l) => return l,
            RopeNode::Internal(n) => node = n.child(0),
        }
    }
}

fn rightmost_leaf(mut node: &RopeNode) -> &LeafGapChunk {
    loop {
        match node {
            RopeNode::Leaf(l) => return l,
            RopeNode::Internal(n) => node = n.child(n.len() - 1),
        }
    }
}

/// 从树中弹出最右叶子并返回剩余合法 B+ 树。
fn pop_rightmost_leaf(tree: Arc<RopeNode>) -> (Option<Arc<RopeNode>>, LeafGapChunk) {
    match Arc::unwrap_or_clone(tree) {
        RopeNode::Leaf(leaf) => (None, leaf),
        RopeNode::Internal(mut internal) => {
            let last = internal.pop_last();
            let (rem_last, popped_leaf) = pop_rightmost_leaf(last);
            let prefix = internal_into_tree(internal);
            (concat_trees_no_coalesce(prefix, rem_last), popped_leaf)
        }
    }
}

/// 从树中弹出最左叶子并返回剩余合法 B+ 树。
fn pop_leftmost_leaf(tree: Arc<RopeNode>) -> (LeafGapChunk, Option<Arc<RopeNode>>) {
    match Arc::unwrap_or_clone(tree) {
        RopeNode::Leaf(leaf) => (leaf, None),
        RopeNode::Internal(mut internal) => {
            let first = internal.pop_first();
            let (popped_leaf, rem_first) = pop_leftmost_leaf(first);
            let suffix = internal_into_tree(internal);
            (popped_leaf, concat_trees_no_coalesce(rem_first, suffix))
        }
    }
}

/// 将经过裁剪的 `InternalNode`（可能有 0..=B_MAX 个孩子）规整为合法根树（1 孩子自动坍缩）。
fn internal_into_tree(mut internal: InternalNode) -> Option<Arc<RopeNode>> {
    match internal.len() {
        0 => None,
        1 => Some(internal.pop_last()),
        _ => Some(Arc::new(RopeNode::Internal(internal))),
    }
}

/// 在逻辑字节偏移 `byte_pos` 处分裂 B+ 树，两侧均为严格满足不变量的 B+ 树。
fn split_tree_at_byte(
    tree: Option<Arc<RopeNode>>,
    byte_pos: usize,
    multibyte: bool,
) -> (Option<Arc<RopeNode>>, Option<Arc<RopeNode>>) {
    let Some(node) = tree else {
        assert_eq!(byte_pos, 0, "split_at_byte: byte_pos out of empty tree");
        return (None, None);
    };
    let total = node.summary().bytes;
    assert!(
        byte_pos <= total,
        "split_at_byte: byte_pos ({byte_pos}) > subtree len ({total})"
    );
    if byte_pos == 0 {
        return (None, Some(node));
    }
    if byte_pos == total {
        return (Some(node), None);
    }

    match node.as_ref() {
        RopeNode::Leaf(leaf) => {
            let (l, r) = leaf.split_at(byte_pos, multibyte);
            (Some(Arc::new(RopeNode::Leaf(l))), Some(Arc::new(RopeNode::Leaf(r))))
        }
        RopeNode::Internal(internal) => {
            let (idx, offset) = internal.locate_byte(byte_pos, false);
            let local = byte_pos - offset;

            let left_children: Vec<Arc<RopeNode>> =
                (0..idx).map(|i| Arc::clone(internal.child(i))).collect();
            let right_children: Vec<Arc<RopeNode>> = ((idx + 1)..internal.len())
                .map(|i| Arc::clone(internal.child(i)))
                .collect();

            let (mid_left, mid_right) =
                split_tree_at_byte(Some(Arc::clone(internal.child(idx))), local, multibyte);

            let left_prefix = children_into_valid_tree(left_children);
            let right_suffix = children_into_valid_tree(right_children);
            let left = concat_trees_no_coalesce(left_prefix, mid_left);
            let right = concat_trees_no_coalesce(mid_right, right_suffix);
            (left, right)
        }
    }
}

fn children_into_valid_tree(mut children: Vec<Arc<RopeNode>>) -> Option<Arc<RopeNode>> {
    match children.len() {
        0 => None,
        1 => children.pop(),
        _ => Some(Arc::new(RopeNode::Internal(InternalNode::from_children(
            children,
        )))),
    }
}

/// 合并两棵合法 B+ 树，若边界相邻两片叶子均非 `raw_unibyte` 且总长 `<= MAX_LEAF_BYTES`，
/// 自动合并边界小叶以保持紧凑与高缓存命中率。
fn concat_trees(
    left: Option<Arc<RopeNode>>,
    right: Option<Arc<RopeNode>>,
    multibyte: bool,
) -> Option<Arc<RopeNode>> {
    let (left, right) = match (left, right) {
        (Some(l), Some(r)) => (l, r),
        (l, r) => return l.or(r),
    };
    let l_leaf = rightmost_leaf(&left);
    let r_leaf = leftmost_leaf(&right);
    if !l_leaf.raw_unibyte
        && !r_leaf.raw_unibyte
        && l_leaf.byte_len() + r_leaf.byte_len() <= MAX_LEAF_BYTES.get()
    {
        let (left_rest, mut merged_leaf) = pop_rightmost_leaf(left);
        let (right_leaf, right_rest) = pop_leftmost_leaf(right);
        merged_leaf.append_chunk(&right_leaf, multibyte);
        let mid = Some(Arc::new(RopeNode::Leaf(merged_leaf)));
        let merged = concat_trees_no_coalesce(left_rest, mid);
        return concat_trees(merged, right_rest, multibyte);
    }
    concat_trees_no_coalesce(Some(left), Some(right))
}

/// 按高度合并两棵 B+ 树（不做叶内容合并），严格维持：
/// - 所有叶子等深；
/// - 除根节点外所有内部节点满足 `B_MIN <= len <= B_MAX`；
/// - 根内部节点满足 `2 <= len <= B_MAX`。
fn concat_trees_no_coalesce(
    left: Option<Arc<RopeNode>>,
    right: Option<Arc<RopeNode>>,
) -> Option<Arc<RopeNode>> {
    let (left, right) = match (left, right) {
        (Some(l), Some(r)) => (l, r),
        (l, r) => return l.or(r),
    };
    Some(concat_non_empty(left, right))
}

fn concat_non_empty(left: Arc<RopeNode>, right: Arc<RopeNode>) -> Arc<RopeNode> {
    let lh = left.height();
    let rh = right.height();

    if lh == rh {
        // 同高度：若都是内部节点，优先合并或均分以保证两侧节点都 >= B_MIN
        if let (RopeNode::Internal(l_int), RopeNode::Internal(r_int)) = (left.as_ref(), right.as_ref()) {
            let total = l_int.len() + r_int.len();
            if total <= B_MAX {
                let mut children = Vec::with_capacity(total);
                for i in 0..l_int.len() {
                    children.push(Arc::clone(l_int.child(i)));
                }
                for i in 0..r_int.len() {
                    children.push(Arc::clone(r_int.child(i)));
                }
                return Arc::new(RopeNode::Internal(InternalNode::from_children(children)));
            }
            if l_int.len() < B_MIN || r_int.len() < B_MIN {
                // 任一侧为欠满根节点（2..B_MIN），重分配孩子使两个新节点都 >= B_MIN
                let mut children = Vec::with_capacity(total);
                for i in 0..l_int.len() {
                    children.push(Arc::clone(l_int.child(i)));
                }
                for i in 0..r_int.len() {
                    children.push(Arc::clone(r_int.child(i)));
                }
                let mid = total / 2;
                let right_children = children.split_off(mid);
                let l_new = Arc::new(RopeNode::Internal(InternalNode::from_children(children)));
                let r_new =
                    Arc::new(RopeNode::Internal(InternalNode::from_children(right_children)));
                return Arc::new(RopeNode::Internal(InternalNode::from_children(vec![
                    l_new, r_new,
                ])));
            }
        }
        return Arc::new(RopeNode::Internal(InternalNode::from_children(vec![
            left, right,
        ])));
    }

    if lh > rh {
        // 若右侧是欠满内部根节点（len < B_MIN），不能直接挂为非根子树：拆出孩子依次追加到左侧
        if let RopeNode::Internal(r_int) = right.as_ref()
            && r_int.len() < B_MIN
        {
            let mut acc = left;
            for i in 0..r_int.len() {
                acc = concat_non_empty(acc, Arc::clone(r_int.child(i)));
            }
            return acc;
        }
        let mut left = left;
        if let Some(split) = append_right_at_height(&mut left, right) {
            return Arc::new(RopeNode::Internal(InternalNode::from_children(vec![
                left, split,
            ])));
        }
        return left;
    }

    // lh < rh：对称处理
    if let RopeNode::Internal(l_int) = left.as_ref()
        && l_int.len() < B_MIN
    {
        let mut acc = right;
        for i in (0..l_int.len()).rev() {
            acc = concat_non_empty(Arc::clone(l_int.child(i)), acc);
        }
        return acc;
    }
    let mut right = right;
    if let Some(split) = prepend_left_at_height(&mut right, left) {
        return Arc::new(RopeNode::Internal(InternalNode::from_children(vec![
            split, right,
        ])));
    }
    right
}

/// 将 `sub`（合法满子树，高度 `< target.height()`）追加到 `target` 最右路径的匹配高度处。
/// 若分裂则返回新产生的右兄弟（同高度）。
fn append_right_at_height(
    target: &mut Arc<RopeNode>,
    sub: Arc<RopeNode>,
) -> Option<Arc<RopeNode>> {
    let sub_h = sub.height();
    let RopeNode::Internal(internal) = Arc::make_mut(target) else {
        unreachable!("target height > sub height guarantees Internal node");
    };
    if internal.height == sub_h + 1 {
        let idx = internal.len();
        return internal
            .insert_at(idx, sub)
            .map(|right| Arc::new(RopeNode::Internal(right)));
    }
    let last_idx = internal.len() - 1;
    let split = append_right_at_height(internal.child_mut(last_idx), sub);
    internal.refresh_child_summary(last_idx);
    if let Some(right_child) = split {
        let idx = internal.len();
        internal
            .insert_at(idx, right_child)
            .map(|right| Arc::new(RopeNode::Internal(right)))
    } else {
        None
    }
}

/// 将 `sub`（合法满子树，高度 `< target.height()`）前插到 `target` 最左路径的匹配高度处。
/// 若分裂则返回新产生的左兄弟（同高度，位于 `target` 之前）。
fn prepend_left_at_height(
    target: &mut Arc<RopeNode>,
    sub: Arc<RopeNode>,
) -> Option<Arc<RopeNode>> {
    let sub_h = sub.height();
    let RopeNode::Internal(internal) = Arc::make_mut(target) else {
        unreachable!("target height > sub height guarantees Internal node");
    };
    if internal.height == sub_h + 1 {
        if let Some(right_half) = internal.insert_at(0, sub) {
            // `internal` 为左半，`right_half` 为右半；交换使 `target` 保持右半，返回左半作为 split
            let left_half = std::mem::replace(internal, right_half);
            return Some(Arc::new(RopeNode::Internal(left_half)));
        }
        return None;
    }
    let split = prepend_left_at_height(internal.child_mut(0), sub);
    internal.refresh_child_summary(0);
    if let Some(left_child) = split {
        if let Some(right_half) = internal.insert_at(0, left_child) {
            let left_half = std::mem::replace(internal, right_half);
            return Some(Arc::new(RopeNode::Internal(left_half)));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 测试辅助与全量不变量校验
// ---------------------------------------------------------------------------

#[cfg(test)]
fn collect_chunk_lengths(node: &RopeNode, out: &mut Vec<usize>) {
    match node {
        RopeNode::Leaf(leaf) => out.push(leaf.byte_len()),
        RopeNode::Internal(internal) => {
            for i in 0..internal.len() {
                collect_chunk_lengths(internal.child(i), out);
            }
        }
    }
}

#[cfg(test)]
fn assert_node_invariants(node: &RopeNode, multibyte: bool, is_root: bool) -> NodeSummary {
    match node {
        RopeNode::Leaf(leaf) => {
            assert!(leaf.gs() <= leaf.ge(), "leaf gap_start > gap_end");
            assert!(leaf.ge() <= leaf.buf.len(), "leaf gap_end > buf.len");
            let byte_len = leaf.byte_len();
            assert!(byte_len > 0, "rope leaf must not be empty");
            assert!(
                byte_len <= MAX_LEAF_BYTES.get(),
                "rope leaf length {byte_len} exceeds max {}",
                MAX_LEAF_BYTES.get()
            );
            let eff_mb = multibyte && !leaf.raw_unibyte;
            let front_chars = emacs_char_count_bytes(leaf.front(), eff_mb).get();
            let back_chars = emacs_char_count_bytes(leaf.back(), eff_mb).get();
            assert_eq!(
                leaf.gap_chars as usize, front_chars,
                "leaf gap_chars diverged from front()"
            );
            assert_eq!(
                leaf.char_len(),
                front_chars + back_chars,
                "leaf char_len diverged"
            );
            let flat = leaf.to_flat_vec();
            assert_eq!(
                leaf.char_len(),
                emacs_char_count_bytes(&flat, eff_mb).get(),
                "leaf gap broke a multibyte Emacs character across front/back"
            );
            assert_eq!(
                leaf.newline_len(),
                count_newlines(&flat),
                "leaf newline count diverged"
            );
            leaf.summary()
        }
        RopeNode::Internal(internal) => {
            let n = internal.len();
            assert!(n <= B_MAX, "internal node overflow: {n} > {B_MAX}");
            if is_root {
                assert!(n >= 2, "root internal node must have >= 2 children, got {n}");
            } else {
                assert!(
                    n >= B_MIN,
                    "non-root internal node underflow: {n} < {B_MIN}"
                );
            }
            let mut sum = NodeSummary::ZERO;
            for i in 0..n {
                let child = internal.child(i);
                assert_eq!(
                    child.height() + 1,
                    internal.height,
                    "B+ tree height mismatch at child {i}"
                );
                let cs = assert_node_invariants(child, multibyte, false);
                assert_eq!(
                    internal.child_summary(i),
                    cs,
                    "internal child {i} cached summary diverged"
                );
                sum = sum.add(cs);
            }
            assert_eq!(internal.summary, sum, "internal cached total summary diverged");
            sum
        }
    }
}

#[cfg(test)]
#[path = "rope/tests/rope_test.rs"]
mod tests;
