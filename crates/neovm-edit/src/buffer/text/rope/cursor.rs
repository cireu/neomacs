//! Chunked B+ Rope 一等公民访问原语：[`RopeCursor`] 与 [`RopeByteReader`]。
//!
//! 设计目标：
//! - [`RopeCursor`]：在栈上维护根到叶的路径栈（高度上限 12，覆盖远超 64 位地址空间的文本）
//!   与当前 2 KiB 叶子元数据缓存。叶内随机/顺序读取为 `O(1)` 指针索引；跨叶前/后步进沿路径栈
//!   向上回溯再落叶，均摊 `O(1)`，彻底消除正则/语法/字面量扫描每步重走 `O(log N)` 或跨叶整段拷贝。
//! - [`RopeByteReader`]：持有 `SharedRopeSnapshot` 与当前叶子 `Arc<RopeNode>` 的零 `unsafe`
//!   流式读取器，实现 `std::io::Read` 与 `std::io::BufRead`（且 `Send + Sync`），服务文件写出、
//!   子进程管道发送、编码转换、哈希与压缩/JSON/XML 解析。

use std::io::{self, BufRead, Read};
use std::sync::Arc;

use super::{
    InternalNode, LeafGapChunk, MAX_LEAF_BYTES, Rope, RopeNode, SharedRopeSnapshot,
    find_leaf_arc_with_base_at_byte,
};

/// 16 叉 B+ 树（最小分支因子 8）在 12 层下即可容纳 > 2048 × 8^11 > 16 TiB 文本，远超实际内存上限。
const MAX_CURSOR_DEPTH: usize = 12;

#[derive(Clone, Copy)]
struct CursorFrame<'a> {
    node: &'a InternalNode,
    child_idx: u8,
}

/// 指向 [`Rope`] / [`SharedRopeSnapshot`] 的栈上轻量游标（零堆分配、可廉价克隆）。
#[derive(Clone)]
pub struct RopeCursor<'a> {
    root: Option<&'a RopeNode>,
    multibyte: bool,
    total_bytes: usize,
    total_chars: usize,
    total_newlines: usize,
    stack: [Option<CursorFrame<'a>>; MAX_CURSOR_DEPTH],
    depth: usize,
    leaf: Option<&'a LeafGapChunk>,
    leaf_base_byte: usize,
    leaf_base_char: usize,
    leaf_base_newline: usize,
    leaf_byte_len: usize,
}

impl<'a> RopeCursor<'a> {
    /// 构造游标（默认停在文本开头，若非空则定位到首叶）。
    pub(crate) fn new(rope: &'a Rope) -> Self {
        let s = rope.summary();
        let mut cursor = Self {
            root: rope.root.as_deref(),
            multibyte: rope.is_multibyte(),
            total_bytes: s.bytes,
            total_chars: s.chars,
            total_newlines: s.newlines,
            stack: [None; MAX_CURSOR_DEPTH],
            depth: 0,
            leaf: None,
            leaf_base_byte: 0,
            leaf_base_char: 0,
            leaf_base_newline: 0,
            leaf_byte_len: 0,
        };
        if s.bytes > 0 {
            cursor.descend_to_byte(0);
        }
        cursor
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    pub fn len_chars(&self) -> usize {
        self.total_chars
    }

    #[inline]
    pub fn is_multibyte(&self) -> bool {
        self.multibyte
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_bytes == 0
    }

    /// 返回当前缓存叶子的逻辑字节区间 `[start, end)`（位于 EOF 或空文本时返回 `None`）。
    #[inline]
    pub fn current_leaf_byte_range(&self) -> Option<(usize, usize)> {
        self.leaf
            .map(|_| (self.leaf_base_byte, self.leaf_base_byte + self.leaf_byte_len))
    }

    /// 定位到包含 `byte_pos` 的叶子；若 `byte_pos >= total_bytes` 则停在 EOF。
    ///
    /// - 若仍在当前叶内：`O(1)` 零成本直接命中；
    /// - 若刚越过当前叶右边界：沿路径栈 `step_next_leaf` 均摊 `O(1)`；
    /// - 若刚退回当前叶左边界相邻一叶内：沿路径栈 `step_prev_leaf` 均摊 `O(1)`；
    /// - 其余远距离跳转：`O(log N)` 从根重下探。
    #[inline]
    pub fn seek_byte(&mut self, byte_pos: usize) {
        if byte_pos >= self.total_bytes {
            self.set_eof();
            return;
        }
        if self.leaf.is_some() {
            let start = self.leaf_base_byte;
            let end = start + self.leaf_byte_len;
            if byte_pos >= start && byte_pos < end {
                return;
            }
            if byte_pos == end && self.step_next_leaf() {
                debug_assert!(
                    byte_pos >= self.leaf_base_byte
                        && byte_pos < self.leaf_base_byte + self.leaf_byte_len
                );
                return;
            }
            if byte_pos < start
                && start - byte_pos <= MAX_LEAF_BYTES.get()
                && self.step_prev_leaf()
                && byte_pos >= self.leaf_base_byte
                && byte_pos < self.leaf_base_byte + self.leaf_byte_len
            {
                return;
            }
        }
        self.descend_to_byte(byte_pos);
    }

    /// 定位到包含 `char_pos` 的叶子；若 `char_pos >= total_chars` 则停在 EOF。
    #[inline]
    pub fn seek_char(&mut self, char_pos: usize) {
        if char_pos >= self.total_chars {
            self.set_eof();
            return;
        }
        if !self.multibyte || self.total_bytes == self.total_chars {
            self.seek_byte(char_pos);
            return;
        }
        if let Some(leaf) = self.leaf {
            let start = self.leaf_base_char;
            let end = start + leaf.char_len();
            if char_pos >= start && char_pos < end {
                return;
            }
            if char_pos == end && self.step_next_leaf() {
                return;
            }
            if char_pos < start
                && start - char_pos <= MAX_LEAF_BYTES.get()
                && self.step_prev_leaf()
            {
                let new_start = self.leaf_base_char;
                let new_end = new_start + self.leaf.unwrap().char_len();
                if char_pos >= new_start && char_pos < new_end {
                    return;
                }
            }
        }
        self.descend_to_char(char_pos);
    }

    /// 前进到下一片叶子；若当前已在最右叶或 EOF 则停在 EOF 并返回 `false`。
    pub fn step_next_leaf(&mut self) -> bool {
        if self.leaf.is_none() {
            return false;
        }
        let next_base_byte = self.leaf_base_byte + self.leaf_byte_len;
        let next_base_char = self.leaf_base_char + self.leaf.unwrap().char_len();
        let next_base_nl = self.leaf_base_newline + self.leaf.unwrap().newline_len();

        while self.depth > 0 {
            let top = self.depth - 1;
            let frame = self.stack[top].expect("valid cursor stack frame");
            let next_idx = frame.child_idx as usize + 1;
            if next_idx < frame.node.len() {
                self.stack[top] = Some(CursorFrame {
                    node: frame.node,
                    child_idx: next_idx as u8,
                });
                let mut cur = frame.node.child(next_idx).as_ref();
                loop {
                    match cur {
                        RopeNode::Leaf(leaf) => {
                            self.leaf = Some(leaf);
                            self.leaf_base_byte = next_base_byte;
                            self.leaf_base_char = next_base_char;
                            self.leaf_base_newline = next_base_nl;
                            self.leaf_byte_len = leaf.byte_len();
                            return true;
                        }
                        RopeNode::Internal(internal) => {
                            self.stack[self.depth] = Some(CursorFrame {
                                node: internal,
                                child_idx: 0,
                            });
                            self.depth += 1;
                            cur = internal.child(0).as_ref();
                        }
                    }
                }
            }
            self.stack[top] = None;
            self.depth -= 1;
        }
        self.set_eof();
        false
    }

    /// 后退到上一片叶子；若当前已在最左叶则返回 `false`。若当前在 EOF 且树非空则落到最右叶。
    pub fn step_prev_leaf(&mut self) -> bool {
        if self.leaf.is_none() {
            if self.total_bytes == 0 {
                return false;
            }
            self.descend_to_byte(self.total_bytes - 1);
            return self.leaf.is_some();
        }
        let cur_base_byte = self.leaf_base_byte;
        let cur_base_char = self.leaf_base_char;
        let cur_base_nl = self.leaf_base_newline;

        while self.depth > 0 {
            let top = self.depth - 1;
            let frame = self.stack[top].expect("valid cursor stack frame");
            if frame.child_idx > 0 {
                let prev_idx = frame.child_idx as usize - 1;
                self.stack[top] = Some(CursorFrame {
                    node: frame.node,
                    child_idx: prev_idx as u8,
                });
                let mut cur = frame.node.child(prev_idx).as_ref();
                loop {
                    match cur {
                        RopeNode::Leaf(leaf) => {
                            let len = leaf.byte_len();
                            self.leaf = Some(leaf);
                            self.leaf_base_byte = cur_base_byte - len;
                            self.leaf_base_char = cur_base_char - leaf.char_len();
                            self.leaf_base_newline = cur_base_nl - leaf.newline_len();
                            self.leaf_byte_len = len;
                            return true;
                        }
                        RopeNode::Internal(internal) => {
                            let last = internal.len() - 1;
                            self.stack[self.depth] = Some(CursorFrame {
                                node: internal,
                                child_idx: last as u8,
                            });
                            self.depth += 1;
                            cur = internal.child(last).as_ref();
                        }
                    }
                }
            }
            self.stack[top] = None;
            self.depth -= 1;
        }
        // 已在最左叶，保持状态不变前先重新落回最左叶（防调用方继续读写）
        self.descend_to_byte(0);
        false
    }

    /// 读取 `byte_pos` 处的单字节（叶内 `O(1)`，顺序遍历均摊 `O(1)`）。
    #[inline]
    pub fn byte_at(&mut self, byte_pos: usize) -> Option<u8> {
        if byte_pos >= self.total_bytes {
            return None;
        }
        self.seek_byte(byte_pos);
        let leaf = self.leaf?;
        Some(leaf.byte_at(byte_pos - self.leaf_base_byte))
    }

    /// 读取 `byte_pos` 处的 Emacs 字符码点及其字节长度（不跨叶/Gap，叶内 `O(1)`）。
    #[inline]
    pub fn char_code_and_len_at(&mut self, byte_pos: usize) -> Option<(u32, usize)> {
        if byte_pos >= self.total_bytes {
            return None;
        }
        self.seek_byte(byte_pos);
        let leaf = self.leaf?;
        Some(leaf.char_code_and_len_at(byte_pos - self.leaf_base_byte, self.multibyte))
    }

    /// 返回自 `byte_pos` 起的最大连续物理切片（至多覆盖当前叶子的前段或后段，空当且仅当到达 EOF）。
    #[inline]
    pub fn chunk_from(&mut self, byte_pos: usize) -> &'a [u8] {
        if byte_pos >= self.total_bytes {
            return &[];
        }
        self.seek_byte(byte_pos);
        match self.leaf {
            Some(leaf) => leaf.slice_from(byte_pos - self.leaf_base_byte),
            None => &[],
        }
    }

    /// 返回自 `byte_pos` 起、且不超过 `limit` 的最大连续物理切片。
    #[inline]
    pub fn chunk_in_range(&mut self, byte_pos: usize, limit: usize) -> &'a [u8] {
        let clamped_limit = limit.min(self.total_bytes);
        if byte_pos >= clamped_limit {
            return &[];
        }
        let slice = self.chunk_from(byte_pos);
        let max_len = clamped_limit - byte_pos;
        &slice[..slice.len().min(max_len)]
    }

    /// 返回严格止于 `end_byte_pos`（不含）前的最大连续物理切片 `(slice_start_byte, slice)`。
    #[inline]
    pub fn chunk_before(&mut self, end_byte_pos: usize) -> (usize, &'a [u8]) {
        let end = end_byte_pos.min(self.total_bytes);
        if end == 0 {
            return (0, &[]);
        }
        self.seek_byte(end - 1);
        let Some(leaf) = self.leaf else {
            return (end, &[]);
        };
        let local_end = end - self.leaf_base_byte;
        let (local_start, slice) = leaf.slice_before(local_end);
        (self.leaf_base_byte + local_start, slice)
    }

    /// 返回 `[floor, end_byte_pos)` 内紧邻 `end_byte_pos` 的最大连续物理切片 `(slice_start_byte, slice)`。
    #[inline]
    pub fn chunk_before_in_range(&mut self, floor: usize, end_byte_pos: usize) -> (usize, &'a [u8]) {
        let end = end_byte_pos.min(self.total_bytes);
        if end <= floor {
            return (end, &[]);
        }
        let (start, slice) = self.chunk_before(end);
        if start < floor {
            let skip = floor - start;
            (floor, &slice[skip..])
        } else {
            (start, slice)
        }
    }

    /// 0-based 字节位置转 0-based 字符位置（利用游标叶缓存，叶内/纯 ASCII 叶 `O(1)`）。
    #[inline]
    pub fn byte_to_char(&mut self, byte_pos: usize) -> usize {
        if byte_pos == 0 {
            return 0;
        }
        if byte_pos >= self.total_bytes {
            return self.total_chars;
        }
        if !self.multibyte || self.total_bytes == self.total_chars {
            return byte_pos;
        }
        self.seek_byte(byte_pos);
        let leaf = self.leaf.expect("byte_pos < total_bytes has leaf");
        self.leaf_base_char
            + leaf.byte_to_char_lenient(byte_pos - self.leaf_base_byte, self.multibyte)
    }

    /// 0-based 字符位置转 0-based 字节位置（利用游标叶缓存，叶内/纯 ASCII 叶 `O(1)`）。
    #[inline]
    pub fn char_to_byte(&mut self, char_pos: usize) -> usize {
        if char_pos == 0 {
            return 0;
        }
        if char_pos >= self.total_chars {
            return self.total_bytes;
        }
        if !self.multibyte || self.total_bytes == self.total_chars {
            return char_pos;
        }
        self.seek_char(char_pos);
        let leaf = self.leaf.expect("char_pos < total_chars has leaf");
        self.leaf_base_byte + leaf.char_to_byte(char_pos - self.leaf_base_char, self.multibyte)
    }

    /// 统计 `[0, byte_pos)` 内的换行符数量（利用游标叶缓存，叶内零树下降）。
    #[inline]
    pub fn newlines_before(&mut self, byte_pos: usize) -> usize {
        if byte_pos == 0 || self.total_newlines == 0 {
            return 0;
        }
        if byte_pos >= self.total_bytes {
            return self.total_newlines;
        }
        self.seek_byte(byte_pos);
        let leaf = self.leaf.expect("byte_pos < total_bytes has leaf");
        self.leaf_base_newline + leaf.newlines_before(byte_pos - self.leaf_base_byte)
    }

    /// 判断自 `byte_pos` 起的文本是否以 `needle` 开头（叶内零拷贝 `starts_with`，跨叶无缝续比）。
    #[inline]
    pub fn matches_bytes_at(&mut self, byte_pos: usize, needle: &[u8]) -> bool {
        if needle.is_empty() {
            return byte_pos <= self.total_bytes;
        }
        if byte_pos.saturating_add(needle.len()) > self.total_bytes {
            return false;
        }
        let mut pos = byte_pos;
        let mut rest = needle;
        while !rest.is_empty() {
            let chunk = self.chunk_from(pos);
            if chunk.is_empty() {
                return false;
            }
            let take = chunk.len().min(rest.len());
            if &chunk[..take] != &rest[..take] {
                return false;
            }
            pos += take;
            rest = &rest[take..];
        }
        true
    }

    /// 零拷贝正向搜索字面量 `needle`，返回 `[start, limit)` 内首次匹配的起始字节偏移。
    ///
    /// 叶内直接走 SIMD `memchr::memmem::find`；仅当匹配可能跨过当前切片末尾时，在边界窗口内
    /// 逐候选验证（最多回退 `needle.len() - 1` 字节），彻底避免整段拷出 `Vec<u8>`。
    pub fn find_bytes_forward(
        &mut self,
        start: usize,
        limit: usize,
        needle: &[u8],
    ) -> Option<usize> {
        let limit = limit.min(self.total_bytes);
        if start > limit {
            return None;
        }
        if needle.is_empty() {
            return Some(start);
        }
        if limit - start < needle.len() {
            return None;
        }
        let first = needle[0];
        if needle.len() == 1 {
            let mut pos = start;
            while pos < limit {
                let chunk = self.chunk_in_range(pos, limit);
                if chunk.is_empty() {
                    break;
                }
                if let Some(off) = memchr::memchr(first, chunk) {
                    return Some(pos + off);
                }
                pos += chunk.len();
            }
            return None;
        }

        let finder = memchr::memmem::Finder::new(needle);
        let max_start = limit - needle.len();
        let mut seam_buf: Vec<u8> = Vec::new();
        let mut pos = start;
        while pos <= max_start {
            let chunk = self.chunk_in_range(pos, limit);
            if chunk.is_empty() {
                break;
            }
            // 1. 切片内部完整匹配（最快路径）
            if chunk.len() >= needle.len()
                && let Some(off) = finder.find(chunk)
            {
                return Some(pos + off);
            }
            let next_pos = pos + chunk.len();
            if next_pos >= limit {
                break;
            }
            // 2. 检查可能跨过本切片右边界的尾部候选（最多 needle.len() - 1 字节）
            let tail_start = chunk.len().saturating_sub(needle.len() - 1);
            let tail = &chunk[tail_start..];
            let mut scan = 0usize;
            let mut cross_checks = 0usize;
            while let Some(rel) = memchr::memchr(first, &tail[scan..]) {
                let tail_off = scan + rel;
                let cand = pos + tail_start + tail_off;
                if cand > max_start {
                    return None;
                }
                let in_chunk = &tail[tail_off..];
                if in_chunk == &needle[..in_chunk.len()] {
                    if self.matches_bytes_at(next_pos, &needle[in_chunk.len()..]) {
                        return Some(cand);
                    }
                    cross_checks += 1;
                    // 对抗性重复模式（如全 'a' 接缝匹配长 "aaa...b"）兜底：
                    // 最多尝试 2 次跨叶比对，超限则把剩余接缝窗口拷入小缓冲跑一次预编译
                    // Two-Way SIMD `finder.find`，严格保证 O(n + m) 线性最坏复杂度。
                    if cross_checks >= 2 {
                        let seam_start = cand + 1;
                        let seam_end = next_pos.saturating_add(needle.len() - 1).min(limit);
                        if seam_start <= max_start && seam_end - seam_start >= needle.len() {
                            seam_buf.clear();
                            let mut copy_pos = seam_start;
                            while copy_pos < seam_end {
                                let part = self.chunk_in_range(copy_pos, seam_end);
                                if part.is_empty() {
                                    break;
                                }
                                seam_buf.extend_from_slice(part);
                                copy_pos += part.len();
                            }
                            if let Some(hit) = finder.find(&seam_buf) {
                                return Some(seam_start + hit);
                            }
                        }
                        break;
                    }
                }
                scan = tail_off + 1;
            }
            pos = next_pos;
        }
        None
    }

    /// 零拷贝反向搜索字面量 `needle`，返回 `[floor, end)` 内最靠右匹配的起始字节偏移。
    pub fn find_bytes_backward(
        &mut self,
        floor: usize,
        end: usize,
        needle: &[u8],
    ) -> Option<usize> {
        let end = end.min(self.total_bytes);
        if end < floor {
            return None;
        }
        if needle.is_empty() {
            return Some(end);
        }
        if end - floor < needle.len() {
            return None;
        }
        let first = needle[0];
        if needle.len() == 1 {
            let mut hi = end;
            while hi > floor {
                let (chunk_start, chunk) = self.chunk_before_in_range(floor, hi);
                if chunk.is_empty() {
                    break;
                }
                if let Some(off) = memchr::memrchr(first, chunk) {
                    return Some(chunk_start + off);
                }
                hi = chunk_start;
            }
            return None;
        }

        let finder = memchr::memmem::FinderRev::new(needle);
        // `memchr::memmem::FinderRev` 为标量 Two-Way，不含 AVX2 prefilter；
        // 选取 `needle` 中最稀有的单字节做 AVX2 `memrchr` 预过滤，带线性预算耗尽后回退 `FinderRev`。
        let (rare_idx, rare_byte) = pick_rare_needle_byte(needle);
        let m = needle.len();
        let max_start = end - m;
        let mut seam_buf: Vec<u8> = Vec::new();
        let mut hi = end;
        while hi > floor {
            let (chunk_start, chunk) = self.chunk_before_in_range(floor, hi);
            if chunk.is_empty() {
                break;
            }
            // 1. 若本切片右侧之后还有足够字节（chunk_end < end），先从右到左检查跨右边界的候选起点
            let chunk_end = chunk_start + chunk.len();
            if chunk_end < end {
                let cross_lo = chunk_end.saturating_sub(m - 1).max(chunk_start);
                let cross_hi = chunk_end.min(max_start + 1);
                if cross_lo < cross_hi {
                    let tail = &chunk[(cross_lo - chunk_start)..(cross_hi - chunk_start)];
                    let mut search_end = tail.len();
                    let mut cross_checks = 0usize;
                    while search_end > 0 {
                        if let Some(rel) = memchr::memrchr(first, &tail[..search_end]) {
                            let cand = cross_lo + rel;
                            let in_chunk = &chunk[(cand - chunk_start)..];
                            if in_chunk == &needle[..in_chunk.len()] {
                                if self.matches_bytes_at(chunk_end, &needle[in_chunk.len()..]) {
                                    return Some(cand);
                                }
                                cross_checks += 1;
                                if cross_checks >= 2 {
                                    let seam_start = cross_lo;
                                    let seam_end = cand.saturating_add(m - 1).min(end);
                                    if seam_end > seam_start && seam_end - seam_start >= m {
                                        seam_buf.clear();
                                        let mut copy_pos = seam_start;
                                        while copy_pos < seam_end {
                                            let part = self.chunk_in_range(copy_pos, seam_end);
                                            if part.is_empty() {
                                                break;
                                            }
                                            seam_buf.extend_from_slice(part);
                                            copy_pos += part.len();
                                        }
                                        if let Some(hit) = finder.rfind(&seam_buf) {
                                            return Some(seam_start + hit);
                                        }
                                    }
                                    break;
                                }
                            }
                            search_end = rel;
                        } else {
                            break;
                        }
                    }
                }
            }
            // 2. 切片内部完整匹配：稀有单字节 AVX2 `memrchr` 预过滤 + `FinderRev` 线性兜底
            if chunk.len() >= m {
                let mut upto = chunk.len() - m + 1;
                let mut budget = chunk.len().saturating_mul(2).saturating_add(256);
                while upto > 0 {
                    let Some(rel) = memchr::memrchr(rare_byte, &chunk[rare_idx..upto + rare_idx])
                    else {
                        break;
                    };
                    let start = rel;
                    if chunk[start] == first
                        && chunk[start + m - 1] == needle[m - 1]
                        && &chunk[start..start + m] == needle
                    {
                        return Some(chunk_start + start);
                    }
                    budget = budget.saturating_sub(m);
                    if budget == 0 {
                        if let Some(off) = finder.rfind(&chunk[..start + m]) {
                            return Some(chunk_start + off);
                        }
                        break;
                    }
                    upto = start;
                }
            }
            hi = chunk_start;
        }
        None
    }

    #[inline]
    fn set_eof(&mut self) {
        self.depth = 0;
        self.leaf = None;
        self.leaf_base_byte = self.total_bytes;
        self.leaf_base_char = self.total_chars;
        self.leaf_base_newline = self.total_newlines;
        self.leaf_byte_len = 0;
    }

    fn descend_to_byte(&mut self, mut byte_pos: usize) {
        let Some(mut cur) = self.root else {
            self.set_eof();
            return;
        };
        self.depth = 0;
        let mut base_byte = 0usize;
        let mut base_char = 0usize;
        let mut base_nl = 0usize;
        loop {
            match cur {
                RopeNode::Leaf(leaf) => {
                    self.leaf = Some(leaf);
                    self.leaf_base_byte = base_byte;
                    self.leaf_base_char = base_char;
                    self.leaf_base_newline = base_nl;
                    self.leaf_byte_len = leaf.byte_len();
                    return;
                }
                RopeNode::Internal(internal) => {
                    let n = internal.len();
                    let mut chosen = n - 1;
                    for i in 0..n {
                        let b = internal.child_bytes[i];
                        if byte_pos < b || i + 1 == n {
                            chosen = i;
                            break;
                        }
                        byte_pos -= b;
                        base_byte += b;
                        base_char += internal.child_chars[i];
                        base_nl += internal.child_newlines[i];
                    }
                    self.stack[self.depth] = Some(CursorFrame {
                        node: internal,
                        child_idx: chosen as u8,
                    });
                    self.depth += 1;
                    cur = internal.child(chosen).as_ref();
                }
            }
        }
    }

    fn descend_to_char(&mut self, mut char_pos: usize) {
        let Some(mut cur) = self.root else {
            self.set_eof();
            return;
        };
        self.depth = 0;
        let mut base_byte = 0usize;
        let mut base_char = 0usize;
        let mut base_nl = 0usize;
        loop {
            match cur {
                RopeNode::Leaf(leaf) => {
                    self.leaf = Some(leaf);
                    self.leaf_base_byte = base_byte;
                    self.leaf_base_char = base_char;
                    self.leaf_base_newline = base_nl;
                    self.leaf_byte_len = leaf.byte_len();
                    return;
                }
                RopeNode::Internal(internal) => {
                    let n = internal.len();
                    let mut chosen = n - 1;
                    for i in 0..n {
                        let c = internal.child_chars[i];
                        if char_pos < c || i + 1 == n {
                            chosen = i;
                            break;
                        }
                        char_pos -= c;
                        base_byte += internal.child_bytes[i];
                        base_char += c;
                        base_nl += internal.child_newlines[i];
                    }
                    self.stack[self.depth] = Some(CursorFrame {
                        node: internal,
                        child_idx: chosen as u8,
                    });
                    self.depth += 1;
                    cur = internal.child(chosen).as_ref();
                }
            }
        }
    }
}

/// 零 `unsafe`、跨线程 `Send + Sync` 的 Rope 流式字节读取器（实现 `Read + BufRead`）。
///
/// 内部仅持有不可变 [`SharedRopeSnapshot`] 与当前正在读取的单叶 `Arc<RopeNode>`，
/// 脱离 `&Buffer` 借用即可将缓冲区区间直接喂给文件写出、子进程管道、编码器、哈希或解析器。
#[derive(Clone)]
pub struct RopeByteReader {
    snapshot: SharedRopeSnapshot,
    pos: usize,
    end: usize,
    leaf: Option<Arc<RopeNode>>,
    leaf_base_byte: usize,
    leaf_byte_len: usize,
}

static_assertions::assert_impl_all!(RopeByteReader: Send, Sync, Clone);

impl RopeByteReader {
    /// 构造覆盖 `[start, end)`（自动裁剪到快照长度内）的流式读取器。
    pub fn new(snapshot: SharedRopeSnapshot, start: usize, end: usize) -> Self {
        let total = snapshot.len_bytes();
        let clamped_end = end.min(total);
        let clamped_start = start.min(clamped_end);
        Self {
            snapshot,
            pos: clamped_start,
            end: clamped_end,
            leaf: None,
            leaf_base_byte: 0,
            leaf_byte_len: 0,
        }
    }

    /// 剩余未读字节数。
    #[inline]
    pub fn remaining(&self) -> usize {
        self.end.saturating_sub(self.pos)
    }

    /// 当前逻辑字节位置。
    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// 确保 `self.leaf` 缓存包含当前 `self.pos`。
    fn ensure_current_leaf(&mut self) {
        if self.pos >= self.end {
            self.leaf = None;
            return;
        }
        if self.leaf.is_some()
            && self.pos >= self.leaf_base_byte
            && self.pos < self.leaf_base_byte + self.leaf_byte_len
        {
            return;
        }
        if let Some(root) = self.snapshot.rope.root.as_ref() {
            let (leaf_arc, base) = find_leaf_arc_with_base_at_byte(root, self.pos);
            let len = match leaf_arc.as_ref() {
                RopeNode::Leaf(l) => l.byte_len(),
                RopeNode::Internal(_) => unreachable!("find_leaf_arc always returns leaf"),
            };
            self.leaf = Some(leaf_arc);
            self.leaf_base_byte = base;
            self.leaf_byte_len = len;
        } else {
            self.leaf = None;
        }
    }
}

impl BufRead for RopeByteReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.pos >= self.end {
            return Ok(&[]);
        }
        self.ensure_current_leaf();
        let Some(leaf_arc) = self.leaf.as_ref() else {
            return Ok(&[]);
        };
        let RopeNode::Leaf(leaf) = leaf_arc.as_ref() else {
            unreachable!("cached node must be Leaf");
        };
        let slice = leaf.slice_from(self.pos - self.leaf_base_byte);
        let avail = (self.end - self.pos).min(slice.len());
        Ok(&slice[..avail])
    }

    #[inline]
    fn consume(&mut self, amt: usize) {
        self.pos = self.pos.saturating_add(amt).min(self.end);
    }
}

impl Read for RopeByteReader {
    fn read(&mut self, mut buf: &mut [u8]) -> io::Result<usize> {
        let mut total_read = 0usize;
        while !buf.is_empty() && self.pos < self.end {
            let chunk = self.fill_buf()?;
            if chunk.is_empty() {
                break;
            }
            let take = chunk.len().min(buf.len());
            buf[..take].copy_from_slice(&chunk[..take]);
            self.consume(take);
            buf = &mut buf[take..];
            total_read += take;
        }
        Ok(total_read)
    }
}

/// 供 `RopeCursor::find_bytes_backward` 挑选最稀有的单字节做 AVX2 `memrchr` 预过滤
/// （值越小越稀有）。
#[inline]
fn byte_rarity_rank(b: u8) -> u8 {
    const ASCII_RANK: [u8; 128] = [
        10, 10, 10, 10, 10, 10, 10, 10, 10, 150, 225, 10, 10, 140, 10, 10,
        10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
        255, 35, 95, 45, 35, 35, 40, 75, 120, 120, 60, 50, 145, 190, 190, 160,
        205, 185, 175, 155, 150, 150, 145, 140, 145, 145, 205, 95, 65, 115, 70, 35,
        40, 120, 55, 90, 85, 130, 60, 60, 70, 110, 20, 35, 85, 75, 100, 100,
        80, 15, 100, 105, 115, 70, 35, 55, 20, 45, 15, 135, 50, 135, 25, 125,
        25, 215, 95, 145, 155, 240, 110, 105, 140, 205, 25, 55, 155, 120, 195, 200,
        130, 20, 190, 190, 225, 135, 60, 95, 35, 90, 20, 70, 45, 70, 30, 10,
    ];
    if b < 128 {
        ASCII_RANK[b as usize]
    } else if (0xE0..=0xEF).contains(&b) {
        // UTF-8 3 字节汉字首字节在 CJK 文本中高频，避免作为首选锚点
        120
    } else {
        // 续字节与其它多字节在纯 ASCII 日志中几乎为 0，在 CJK 文本中分布也较均匀
        30
    }
}

#[inline]
fn pick_rare_needle_byte(needle: &[u8]) -> (usize, u8) {
    let mut best_idx = 0usize;
    let mut best_byte = needle[0];
    let mut best_rank = byte_rarity_rank(best_byte);
    for (i, &b) in needle.iter().enumerate().skip(1) {
        let rank = byte_rarity_rank(b);
        if rank < best_rank {
            best_rank = rank;
            best_idx = i;
            best_byte = b;
        }
    }
    (best_idx, best_byte)
}
