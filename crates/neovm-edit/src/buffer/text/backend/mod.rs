//! 统一固定为持久化分块 B+ Rope 的 Buffer 物理文本后端。
//!
//! 生产路径不再包含 `GapBuffer` 或 `PieceTree` 变体与运行时切换分支：
//! 1. 消除热路径上的多态枚举分支；
//! 2. 强制保障任意时刻均可 $O(1)$ 拍下 `Send + Sync` 的不可变 [`SharedRopeSnapshot`]，
//!    供后台异步布局线程并发安全读取，而主线程 Process Filter / Timer 写入仅触发受影响路径的 CoW 复制。

mod contract;
mod rope;

use std::fmt;

#[doc(hidden)]
pub use super::ImplementedBufferTextBackendKind;
use crate::buffer::position::{
    CharPos0, EmacsBytePos, EmacsByteRange, TextPositionAnchor, TextPositionHint,
    TextPositionLookup,
};
#[cfg(test)]
use crate::buffer::text::TextBackendDebugLayout;
use crate::buffer::text::{
    BufferTextBytesSnapshot, GapCompatState, TextEditRange, TextExtent, TextMetrics,
    TextReplacement,
};
use contract::PhysicalTextBackend;
use rope::RopeTextBackend;

/// 跨线程 `Send + Sync` 的 $O(1)$ 不可变 Chunked B+ Rope 快照。
///
/// 底层仅递增 B+ 树根 `Arc` 引用计数（0 字节文本拷贝）；主线程后续对 Buffer 的任何插入/删除/替换
/// 均通过持久化 CoW 路径复制完成，绝不影响已发布给异步布局线程的快照视图。
#[derive(Clone)]
pub struct SharedRopeSnapshot {
    rope: RopeTextBackend,
}

static_assertions::assert_impl_all!(SharedRopeSnapshot: Send, Sync, Clone);

impl fmt::Debug for SharedRopeSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let m = PhysicalTextBackend::metrics(&self.rope);
        f.debug_struct("SharedRopeSnapshot")
            .field("bytes", &m.emacs_byte_len().get())
            .field("chars", &m.char_len().get())
            .field("multibyte", &PhysicalTextBackend::is_multibyte(&self.rope))
            .finish()
    }
}

impl SharedRopeSnapshot {
    /// 逻辑字节总长度（Emacs 内部字节表示）。
    #[inline]
    pub fn len_bytes(&self) -> usize {
        PhysicalTextBackend::metrics(&self.rope).emacs_byte_len().get()
    }

    /// 逻辑字符总数。
    #[inline]
    pub fn len_chars(&self) -> usize {
        PhysicalTextBackend::metrics(&self.rope).char_len().get()
    }

    /// 是否为多字节编码缓冲区。
    #[inline]
    pub fn is_multibyte(&self) -> bool {
        PhysicalTextBackend::is_multibyte(&self.rope)
    }

    /// 读取指定 0-based Emacs 字节位置处的单字节。
    #[inline]
    pub fn byte_at(&self, byte_pos: usize) -> Option<u8> {
        PhysicalTextBackend::emacs_byte_at_pos(&self.rope, EmacsBytePos::new(byte_pos))
    }

    /// 读取指定 0-based Emacs 字节位置处的 Emacs 字符码点。
    #[inline]
    pub fn char_code_at_byte(&self, byte_pos: usize) -> Option<u32> {
        PhysicalTextBackend::char_code_at_emacs_byte_pos(&self.rope, EmacsBytePos::new(byte_pos))
    }

    /// 0-based 字节位置转 0-based 字符位置（`O(log N)`）。
    #[inline]
    pub fn byte_to_char(&self, byte_pos: usize) -> usize {
        PhysicalTextBackend::emacs_byte_pos_to_char_pos(&self.rope, EmacsBytePos::new(byte_pos))
            .get()
    }

    /// 0-based 字符位置转 0-based 字节位置（`O(log N)`）。
    #[inline]
    pub fn char_to_byte(&self, char_pos: usize) -> usize {
        PhysicalTextBackend::char_pos_to_emacs_byte_pos(&self.rope, CharPos0::new(char_pos)).get()
    }

    /// 拷贝 `[start..end)` 范围的原始 Emacs 字节到 `out`。
    #[inline]
    pub fn copy_byte_range(&self, start: usize, end: usize, out: &mut Vec<u8>) {
        let len = end.saturating_sub(start);
        if len == 0 {
            return;
        }
        let range = EmacsByteRange::from_start_len(
            EmacsBytePos::new(start),
            crate::buffer::position::EmacsByteLen::new(len),
        );
        PhysicalTextBackend::copy_emacs_byte_range_to(&self.rope, range, out);
    }

    /// 零拷贝逐片遍历 `[start..end)` 范围内的物理字节切片。
    #[inline]
    pub fn for_each_byte_chunk<E>(
        &self,
        start: usize,
        end: usize,
        f: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        let len = end.saturating_sub(start);
        if len == 0 {
            return Ok(());
        }
        let range = EmacsByteRange::from_start_len(
            EmacsBytePos::new(start),
            crate::buffer::position::EmacsByteLen::new(len),
        );
        PhysicalTextBackend::for_each_emacs_byte_range_chunk(&self.rope, range, f)
    }

    /// `O(log N)` 统计 `[from..limit)` 内的换行符数量。
    #[inline]
    pub fn count_newlines(&self, from: usize, limit: usize) -> usize {
        self.rope
            .count_newlines_in_range(EmacsBytePos::new(from), EmacsBytePos::new(limit))
    }

    /// `O(log N)` 查找 `[from..limit)` 内的下一个换行符字节位置。
    #[inline]
    pub fn next_newline(&self, from: usize, limit: usize) -> Option<usize> {
        self.rope
            .next_newline_in_range(EmacsBytePos::new(from), EmacsBytePos::new(limit))
            .map(EmacsBytePos::get)
    }

    /// `O(log N)` 查找 `[floor..from)` 内的上一个换行符字节位置。
    #[inline]
    pub fn prev_newline(&self, from: usize, floor: usize) -> Option<usize> {
        self.rope
            .prev_newline_in_range(EmacsBytePos::new(from), EmacsBytePos::new(floor))
            .map(EmacsBytePos::get)
    }

    /// 导出全部字节（便于诊断与测试校验）。
    pub fn to_bytes(&self) -> Vec<u8> {
        PhysicalTextBackend::dump_text(&self.rope)
    }
}

/// 唯一固定为 Chunked B+ Rope 的 Buffer 物理文本存储（零枚举分发分支）。
#[derive(Clone)]
pub(in crate::buffer) struct TextBackend(RopeTextBackend);

impl TextBackend {
    pub(in crate::buffer) fn new(_kind: ImplementedBufferTextBackendKind) -> Self {
        Self(RopeTextBackend::new())
    }

    pub(in crate::buffer) fn from_str(text: &str, _kind: ImplementedBufferTextBackendKind) -> Self {
        Self(RopeTextBackend::from_str(text))
    }

    pub(in crate::buffer) fn from_emacs_bytes(
        bytes: &[u8],
        multibyte: bool,
        _kind: ImplementedBufferTextBackendKind,
    ) -> Self {
        Self(RopeTextBackend::from_emacs_bytes(bytes, multibyte))
    }

    pub(in crate::buffer) fn from_snapshot(
        snapshot: BufferTextBytesSnapshot,
        _kind: ImplementedBufferTextBackendKind,
    ) -> Self {
        Self(RopeTextBackend::from_snapshot(snapshot))
    }

    pub(in crate::buffer) fn from_snapshot_with_gap_compat_state(
        snapshot: BufferTextBytesSnapshot,
        _kind: ImplementedBufferTextBackendKind,
        _gap_state: GapCompatState,
    ) -> Self {
        Self(RopeTextBackend::from_snapshot(snapshot))
    }

    /// `O(1)` 拍取跨线程 `Send + Sync` 不可变快照（仅递增 `Arc` 引用计数）。
    #[inline]
    pub(in crate::buffer) fn shared_rope_snapshot(&self) -> SharedRopeSnapshot {
        SharedRopeSnapshot {
            rope: self.0.clone(),
        }
    }

    #[inline]
    pub(in crate::buffer) fn kind(&self) -> ImplementedBufferTextBackendKind {
        ImplementedBufferTextBackendKind::ROPE
    }

    #[cfg(test)]
    pub(in crate::buffer) fn debug_layout(&self) -> TextBackendDebugLayout {
        PhysicalTextBackend::debug_layout(&self.0)
    }

    #[inline]
    pub(in crate::buffer) fn metrics(&self) -> TextMetrics {
        PhysicalTextBackend::metrics(&self.0)
    }

    #[inline]
    pub(in crate::buffer) fn storage_position_hint(&self) -> TextPositionHint {
        PhysicalTextBackend::storage_position_hint(&self.0)
    }

    #[inline]
    pub(in crate::buffer) fn position_lookup(&self) -> TextPositionLookup {
        PhysicalTextBackend::position_lookup(&self.0)
    }

    #[inline]
    pub(in crate::buffer) fn real_gap_compat_state(&self) -> Option<GapCompatState> {
        None
    }

    #[inline]
    pub(in crate::buffer) fn is_multibyte(&self) -> bool {
        PhysicalTextBackend::is_multibyte(&self.0)
    }

    #[inline]
    pub(in crate::buffer) fn set_multibyte(&mut self, multibyte: bool) {
        PhysicalTextBackend::set_multibyte(&mut self.0, multibyte);
    }

    #[inline]
    pub(in crate::buffer) fn byte_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> u8 {
        PhysicalTextBackend::byte_at_emacs_byte_pos(&self.0, pos)
    }

    #[inline]
    pub(in crate::buffer) fn emacs_byte_at_pos(&self, pos: EmacsBytePos) -> Option<u8> {
        PhysicalTextBackend::emacs_byte_at_pos(&self.0, pos)
    }

    #[inline]
    pub(in crate::buffer) fn char_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> Option<char> {
        PhysicalTextBackend::char_at_emacs_byte_pos(&self.0, pos)
    }

    #[inline]
    pub(in crate::buffer) fn char_code_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> Option<u32> {
        PhysicalTextBackend::char_code_at_emacs_byte_pos(&self.0, pos)
    }

    #[inline]
    pub(in crate::buffer) fn contiguous_window_at(
        &self,
        pos: usize,
    ) -> Option<(usize, *const u8, usize)> {
        PhysicalTextBackend::contiguous_window_at(&self.0, pos)
    }

    #[inline]
    pub(in crate::buffer) fn contiguous_window_before(
        &self,
        end: EmacsBytePos,
    ) -> Option<(EmacsBytePos, &[u8])> {
        self.0.contiguous_window_before(end)
    }

    /// 原生 `O(log N)` 换行计数。
    #[inline]
    pub(in crate::buffer) fn native_count_newlines(
        &self,
        from: EmacsBytePos,
        limit: EmacsBytePos,
    ) -> Option<usize> {
        Some(self.0.count_newlines_in_range(from, limit))
    }

    /// 原生 `O(log N)` 前向第 `n` 个换行定位。
    #[inline]
    pub(in crate::buffer) fn native_nth_newline(
        &self,
        from: EmacsBytePos,
        limit: EmacsBytePos,
        n: usize,
    ) -> Option<(EmacsBytePos, usize)> {
        Some(self.0.nth_newline_in_range(from, limit, n))
    }

    /// 原生 `O(log N)` 后向回退 `n` 行定位。
    #[inline]
    pub(in crate::buffer) fn native_lines_backward(
        &self,
        from: EmacsBytePos,
        floor: EmacsBytePos,
        n: usize,
    ) -> Option<(EmacsBytePos, usize)> {
        Some(self.0.lines_backward_in_range(from, floor, n))
    }

    /// 原生 `O(log N)` 下一个换行查找。
    #[inline]
    pub(in crate::buffer) fn native_next_newline(
        &self,
        from: EmacsBytePos,
        limit: EmacsBytePos,
    ) -> Option<Option<EmacsBytePos>> {
        Some(self.0.next_newline_in_range(from, limit))
    }

    /// 原生 `O(log N)` 上一个换行查找。
    #[inline]
    pub(in crate::buffer) fn native_prev_newline(
        &self,
        from: EmacsBytePos,
        floor: EmacsBytePos,
    ) -> Option<Option<EmacsBytePos>> {
        Some(self.0.prev_newline_in_range(from, floor))
    }

    #[inline]
    pub(in crate::buffer) fn emacs_byte_pos_to_char_pos(&self, byte_pos: EmacsBytePos) -> CharPos0 {
        PhysicalTextBackend::emacs_byte_pos_to_char_pos(&self.0, byte_pos)
    }

    #[inline]
    pub(in crate::buffer) fn char_pos_to_emacs_byte_pos(&self, char_pos: CharPos0) -> EmacsBytePos {
        PhysicalTextBackend::char_pos_to_emacs_byte_pos(&self.0, char_pos)
    }

    #[inline]
    pub(in crate::buffer) fn text_emacs_byte_range(&self, range: EmacsByteRange) -> String {
        PhysicalTextBackend::text_emacs_byte_range(&self.0, range)
    }

    #[inline]
    pub(in crate::buffer) fn copy_emacs_byte_range_to(
        &self,
        range: EmacsByteRange,
        out: &mut Vec<u8>,
    ) {
        PhysicalTextBackend::copy_emacs_byte_range_to(&self.0, range, out);
    }

    #[inline]
    pub(in crate::buffer) fn for_each_emacs_byte_range_chunk<E>(
        &self,
        range: EmacsByteRange,
        f: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        PhysicalTextBackend::for_each_emacs_byte_range_chunk(&self.0, range, f)
    }

    #[doc(hidden)]
    #[inline]
    pub fn has_contiguous_emacs_byte_range(&self, range: EmacsByteRange) -> bool {
        PhysicalTextBackend::has_contiguous_emacs_byte_range(&self.0, range)
    }

    #[doc(hidden)]
    #[inline]
    pub fn try_make_emacs_byte_range_contiguous(&mut self, range: EmacsByteRange) -> bool {
        self.has_contiguous_emacs_byte_range(range)
    }

    #[inline]
    pub(in crate::buffer) fn move_physical_gap_to_anchor(&mut self, _anchor: TextPositionAnchor) {}

    #[doc(hidden)]
    #[inline]
    pub fn with_contiguous_emacs_byte_range<R>(
        &self,
        range: EmacsByteRange,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Option<R> {
        PhysicalTextBackend::with_contiguous_emacs_byte_range(&self.0, range, f)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline]
    pub(in crate::buffer) fn insert_measured_emacs_bytes(
        &mut self,
        pos: EmacsBytePos,
        bytes: &[u8],
        extent: TextExtent,
    ) {
        PhysicalTextBackend::insert_measured_emacs_bytes(&mut self.0, pos, bytes, extent);
    }

    #[inline]
    pub(in crate::buffer) fn insert_measured_raw_unibyte_bytes(
        &mut self,
        pos: EmacsBytePos,
        bytes: &[u8],
        extent: TextExtent,
    ) {
        PhysicalTextBackend::insert_measured_raw_unibyte_bytes(&mut self.0, pos, bytes, extent);
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[inline]
    pub(in crate::buffer) fn delete_measured_range(&mut self, range: TextEditRange) {
        PhysicalTextBackend::delete_measured_range(&mut self.0, range);
    }

    #[inline]
    pub(in crate::buffer) fn replace_measured_range(
        &mut self,
        replacement: TextReplacement,
        bytes: &[u8],
    ) {
        PhysicalTextBackend::replace_measured_range(&mut self.0, replacement, bytes);
    }

    #[inline]
    pub(in crate::buffer) fn replace_same_len_measured_range(
        &mut self,
        replacement: TextReplacement,
        bytes: &[u8],
    ) {
        PhysicalTextBackend::replace_same_len_measured_range(&mut self.0, replacement, bytes);
    }

    #[inline]
    pub(in crate::buffer) fn dump_text(&self) -> Vec<u8> {
        PhysicalTextBackend::dump_text(&self.0)
    }

    #[doc(hidden)]
    pub fn snapshot(&self) -> BufferTextBytesSnapshot {
        BufferTextBytesSnapshot::new(self.dump_text(), self.is_multibyte())
    }
}

impl fmt::Display for TextBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::BufferTextBackendKind;

    #[test]
    fn backend_is_permanently_locked_to_chunked_rope() {
        assert_eq!(BufferTextBackendKind::default(), BufferTextBackendKind::Rope);
        assert!(BufferTextBackendKind::Rope.implemented().is_some());
        assert!(BufferTextBackendKind::GapBuffer.implemented().is_none());
        assert!(BufferTextBackendKind::PieceTree.implemented().is_none());

        let backend = TextBackend::from_str("你好 Neomacs\nsecond line\n", ImplementedBufferTextBackendKind::ROPE);
        assert_eq!(backend.kind(), ImplementedBufferTextBackendKind::ROPE);
        let snap = backend.shared_rope_snapshot();
        assert_eq!(snap.count_newlines(0, snap.len_bytes()), 2);
        assert!(snap.is_multibyte());
    }

    #[test]
    fn shared_rope_snapshot_concurrent_reader_and_writer_cow() {
        let mut initial = String::new();
        for i in 0..400 {
            initial.push_str(&format!("line-{i:04}: 中文消息与 ASCII 混合内容 payload\n"));
        }
        let expected_bytes = initial.as_bytes().to_vec();
        let mut backend = TextBackend::from_str(&initial, ImplementedBufferTextBackendKind::ROPE);
        let snap = backend.shared_rope_snapshot();

        // 后台布局线程持续读取不可变 SharedRopeSnapshot，主线程模拟高频 Process Filter CoW 写入
        let reader = std::thread::spawn(move || {
            for _ in 0..20 {
                assert_eq!(snap.len_bytes(), expected_bytes.len());
                assert_eq!(snap.count_newlines(0, snap.len_bytes()), 400);
                let mut collected = Vec::with_capacity(snap.len_bytes());
                snap.for_each_byte_chunk::<()>(0, snap.len_bytes(), |chunk| {
                    collected.extend_from_slice(chunk);
                    Ok(())
                })
                .unwrap();
                assert_eq!(collected, expected_bytes);
            }
        });

        for i in 0..500 {
            let chunk = format!("[stream-{i}] 新消息到达\n");
            let end_pos = backend.metrics().emacs_byte_end();
            let extent = TextExtent::new(
                crate::buffer::position::CharLen::new(chunk.chars().count()),
                crate::buffer::position::EmacsByteLen::new(chunk.len()),
            );
            backend.insert_measured_emacs_bytes(end_pos, chunk.as_bytes(), extent);
        }

        reader.join().expect("reader thread must observe 100% immutable snapshot");
        assert_eq!(
            backend
                .native_count_newlines(EmacsBytePos::ZERO, backend.metrics().emacs_byte_end()),
            Some(900)
        );
    }
}
