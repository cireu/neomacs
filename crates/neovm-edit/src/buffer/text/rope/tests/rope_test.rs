use super::*;
use proptest::prelude::*;
use std::io::{BufRead, Read};

/// 仅用于单测对拍的极简扁平参考模型，彻底解耦旧 `FlatTextModel`。
#[derive(Clone)]
struct FlatTextModel {
    bytes: Vec<u8>,
    multibyte: bool,
}

impl FlatTextModel {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            multibyte: true,
        }
    }

    fn from_str(text: &str) -> Self {
        let decoded = crate::buffer::text::storage_string_to_emacs_buffer_bytes(text);
        Self {
            bytes: decoded.bytes().to_vec(),
            multibyte: decoded.multibyte(),
        }
    }

    fn from_emacs_bytes(bytes: &[u8], multibyte: bool) -> Self {
        Self {
            bytes: bytes.to_vec(),
            multibyte,
        }
    }

    fn len(&self) -> usize {
        self.bytes.len()
    }

    fn char_count(&self) -> usize {
        emacs_char_count_bytes(&self.bytes, self.multibyte).get()
    }

    fn set_multibyte(&mut self, multibyte: bool) {
        self.multibyte = multibyte;
    }

    fn copy_emacs_byte_range_to(&self, range: EmacsByteRange, out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(&self.bytes[range.start().get()..range.end().get()]);
    }

    fn emacs_byte_pos_to_char_pos(&self, byte_pos: EmacsBytePos) -> CharPos0 {
        let p = byte_pos.get();
        if !self.multibyte {
            CharPos0::new(p)
        } else {
            CharPos0::new(neovm_value::emacs_char::byte_to_char_pos(&self.bytes, p))
        }
    }

    fn char_pos_to_emacs_byte_pos(&self, char_pos: CharPos0) -> EmacsBytePos {
        let c = char_pos.get();
        if !self.multibyte {
            EmacsBytePos::new(c.min(self.bytes.len()))
        } else {
            EmacsBytePos::new(emacs_char_to_byte_in_slice(&self.bytes, c, true))
        }
    }

    fn byte_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> u8 {
        self.bytes[pos.get()]
    }

    fn emacs_byte_at_pos(&self, pos: EmacsBytePos) -> Option<u8> {
        self.bytes.get(pos.get()).copied()
    }

    fn char_code_at_emacs_byte_pos(&self, pos: EmacsBytePos) -> Option<u32> {
        let p = pos.get();
        if p >= self.bytes.len() {
            return None;
        }
        if !self.multibyte {
            return Some(self.bytes[p] as u32);
        }
        Some(neovm_value::emacs_char::string_char(&self.bytes[p..]).0.code())
    }

    fn insert_storage_string_at_emacs_byte_pos(&mut self, pos: EmacsBytePos, text: &str) {
        let bytes = crate::buffer::storage_string::storage_string_to_buffer_bytes(text, self.multibyte);
        let p = pos.get();
        self.bytes.splice(p..p, bytes);
    }

    fn insert_emacs_bytes_at_emacs_byte_pos_with_char_len(
        &mut self,
        pos: EmacsBytePos,
        bytes: &[u8],
        _nchars: CharLen,
    ) {
        let p = pos.get();
        self.bytes.splice(p..p, bytes.iter().copied());
    }

    fn delete_emacs_byte_range_with_char_len(&mut self, range: EmacsByteRange, _nchars: CharLen) {
        self.bytes.drain(range.start().get()..range.end().get());
    }

    fn replace_same_len_emacs_byte_range(&mut self, range: EmacsByteRange, replacement: &[u8]) {
        self.bytes[range.start().get()..range.end().get()].copy_from_slice(replacement);
    }
}

impl std::fmt::Display for FlatTextModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&neovm_value::emacs_char::emacs_bytes_to_lossy_string(
            &self.bytes,
            self.multibyte,
        ))
    }
}

fn byte_range(start: usize, end: usize) -> EmacsByteRange {
    assert!(start <= end);
    EmacsByteRange::from_start_len(EmacsBytePos::new(start), EmacsByteLen::new(end - start))
}

fn assert_matches_gap(rope: &Rope, gap: &FlatTextModel) {
    rope.assert_invariants();
    assert_eq!(rope.len(), gap.len());
    assert_eq!(rope.metrics().chars_usize(), gap.char_count());
    assert_eq!(rope.to_string(), gap.to_string());

    let mut rope_bytes = Vec::new();
    let mut gap_bytes = Vec::new();
    rope.copy_emacs_byte_range_to(byte_range(0, rope.len()), &mut rope_bytes);
    gap.copy_emacs_byte_range_to(byte_range(0, gap.len()), &mut gap_bytes);
    assert_eq!(rope_bytes, gap_bytes);

    for byte_pos in 0..rope.len() {
        assert_eq!(rope_byte_at(rope, byte_pos), gap_byte_at(gap, byte_pos));
        assert_eq!(
            rope_emacs_byte_at(rope, byte_pos),
            gap_emacs_byte_at(gap, byte_pos)
        );
    }
    assert_eq!(rope_emacs_byte_at(rope, rope.len()), None);
    assert_eq!(gap_emacs_byte_at(gap, gap.len()), None);

    for char_pos in 0..=rope.metrics().chars_usize() {
        let rope_byte = rope_char_to_byte(rope, char_pos);
        let gap_byte = gap_char_to_byte(gap, char_pos);
        assert_eq!(rope_byte, gap_byte, "char_to_byte({char_pos})");
        assert_eq!(rope_byte_to_char(rope, rope_byte), char_pos);
        assert_eq!(gap_byte_to_char(gap, gap_byte), char_pos);
        if char_pos < rope.metrics().chars_usize() {
            assert_eq!(
                rope_char_code_at(rope, rope_byte),
                gap_char_code_at(gap, gap_byte)
            );
        }
    }
}

fn gap_byte_to_char(gap: &FlatTextModel, byte_pos: usize) -> usize {
    gap.emacs_byte_pos_to_char_pos(EmacsBytePos::new(byte_pos))
        .get()
}

fn gap_char_to_byte(gap: &FlatTextModel, char_pos: usize) -> usize {
    gap.char_pos_to_emacs_byte_pos(CharPos0::new(char_pos))
        .get()
}

fn gap_byte_at(gap: &FlatTextModel, byte_pos: usize) -> u8 {
    gap.byte_at_emacs_byte_pos(EmacsBytePos::new(byte_pos))
}

fn gap_emacs_byte_at(gap: &FlatTextModel, byte_pos: usize) -> Option<u8> {
    gap.emacs_byte_at_pos(EmacsBytePos::new(byte_pos))
}

fn gap_char_code_at(gap: &FlatTextModel, byte_pos: usize) -> Option<u32> {
    gap.char_code_at_emacs_byte_pos(EmacsBytePos::new(byte_pos))
}

fn insert_gap_str(gap: &mut FlatTextModel, byte_pos: usize, text: &str) {
    gap.insert_storage_string_at_emacs_byte_pos(EmacsBytePos::new(byte_pos), text);
}

fn insert_gap_bytes_both(gap: &mut FlatTextModel, byte_pos: usize, bytes: &[u8], nchars: usize) {
    gap.insert_emacs_bytes_at_emacs_byte_pos_with_char_len(
        EmacsBytePos::new(byte_pos),
        bytes,
        crate::buffer::CharLen::new(nchars),
    );
}

fn delete_gap_range_both(gap: &mut FlatTextModel, start: usize, end: usize, nchars: usize) {
    gap.delete_emacs_byte_range_with_char_len(
        byte_range(start, end),
        crate::buffer::CharLen::new(nchars),
    );
}

fn replace_gap_same_len(gap: &mut FlatTextModel, start: usize, end: usize, replacement: &[u8]) {
    gap.replace_same_len_emacs_byte_range(byte_range(start, end), replacement);
}

fn rope_byte_to_char(rope: &Rope, byte_pos: usize) -> usize {
    rope.emacs_byte_pos_to_char_pos(EmacsBytePos::new(byte_pos))
        .get()
}

fn rope_char_to_byte(rope: &Rope, char_pos: usize) -> usize {
    rope.char_pos_to_emacs_byte_pos(CharPos0::new(char_pos))
        .get()
}

fn rope_byte_at(rope: &Rope, byte_pos: usize) -> u8 {
    rope.byte_at_emacs_byte_pos(EmacsBytePos::new(byte_pos))
}

fn rope_emacs_byte_at(rope: &Rope, byte_pos: usize) -> Option<u8> {
    rope.emacs_byte_at_pos(EmacsBytePos::new(byte_pos))
}

fn rope_char_code_at(rope: &Rope, byte_pos: usize) -> Option<u32> {
    rope.char_code_at_emacs_byte_pos(EmacsBytePos::new(byte_pos))
}

fn insert_rope_str(rope: &mut Rope, byte_pos: usize, text: &str) {
    let multibyte = rope.is_multibyte();
    let bytes = crate::buffer::storage_string::storage_string_to_buffer_bytes(text, multibyte);
    let extent = TextExtent::from_emacs_bytes(&bytes, multibyte);
    rope.insert_measured_emacs_bytes(EmacsBytePos::new(byte_pos), &bytes, extent);
}

fn insert_rope_bytes_both(
    rope: &mut Rope,
    byte_pos: usize,
    bytes: &[u8],
    nchars: usize,
) {
    rope.insert_measured_emacs_bytes(
        EmacsBytePos::new(byte_pos),
        bytes,
        TextExtent::new(CharLen::new(nchars), EmacsByteLen::new(bytes.len())),
    );
}

fn delete_rope_range_both(rope: &mut Rope, start: usize, end: usize, nchars: usize) {
    let start_char = rope_byte_to_char(rope, start);
    rope.delete_measured_range(TextEditRange::from_usize(
        start,
        end,
        start_char,
        start_char + nchars,
    ));
}

fn replace_rope_same_len(rope: &mut Rope, start: usize, end: usize, replacement: &[u8]) {
    let range = byte_range(start, end);
    let edit_range = TextEditRange::new(
        range,
        rope.emacs_byte_pos_to_char_pos(range.start()),
        rope.emacs_byte_pos_to_char_pos(range.end()),
    );
    rope.replace_same_len_measured_range(
        TextReplacement::new(
            edit_range,
            TextExtent::from_emacs_bytes(replacement, rope.is_multibyte()),
        ),
        replacement,
    );
}

fn sample_insert(seed: u8) -> &'static str {
    match seed % 8 {
        0 => "a",
        1 => "XYZ",
        2 => "é",
        3 => "日本",
        4 => "\n",
        5 => "🙂",
        6 => "ßΩ",
        _ => "end",
    }
}

fn replacement_bytes_for_len(len: usize, seed: u8) -> Option<Vec<u8>> {
    let candidates = ["Q", "z", "\n", "é", "ß", "日", "界", "🙂", "🚀"];
    let matches: Vec<Vec<u8>> = candidates
        .iter()
        .map(|candidate| {
            crate::buffer::storage_string::storage_string_to_buffer_bytes(candidate, true)
        })
        .filter(|bytes| bytes.len() == len)
        .collect();
    (!matches.is_empty()).then(|| matches[seed as usize % matches.len()].clone())
}

fn sample_unibyte_insert(seed: u8) -> Vec<u8> {
    match seed % 7 {
        0 => vec![b'a'],
        1 => vec![0xFF],
        2 => vec![b'\n'],
        3 => vec![0x80, b'Z'],
        4 => vec![b'X', b'Y', b'Z'],
        5 => vec![0, 1, 2],
        _ => vec![seed, seed.wrapping_add(1)],
    }
}

#[test]
fn rope_reports_metrics_and_layout() {
    let backend = Rope::from_str("éz");
    assert_eq!(rope_char_to_byte(&backend, 1), "é".len());
    assert_eq!(rope_byte_to_char(&backend, "é".len()), 1);
}

#[test]
fn rope_large_initial_text_uses_multiple_chunks_and_preserves_text() {
    let text = "a".repeat(MAX_LEAF_BYTES.get() * 2 + 17);
    let backend = Rope::from_str(&text);
    backend.assert_invariants();
    let mut chunks = Vec::new();
    backend
        .for_each_emacs_byte_range_chunk(byte_range(0, backend.len()), |chunk| {
            chunks.push(chunk.len());
            Ok::<(), ()>(())
        })
        .unwrap();
    assert!(
        chunks.len() > 1,
        "large rope text should be represented by multiple chunks"
    );
    assert_eq!(backend.to_string(), text);
}

#[test]
fn rope_coalesces_adjacent_small_chunks_after_edits() {
    let mut backend = Rope::from_str("abcdef");
    insert_rope_str(&mut backend, 3, "XY");
    assert_eq!(backend.debug_chunk_lengths(), vec![8]);

    delete_rope_range_both(&mut backend, 3, 5, 2);
    assert_eq!(backend.to_string(), "abcdef");
    assert_eq!(backend.debug_chunk_lengths(), vec![6]);
    backend.assert_invariants();
}

#[test]
fn rope_insert_delete_and_replace_match_gap_buffer() {
    let mut rope = Rope::from_str("abécd日本");
    let mut gap = FlatTextModel::from_str("abécd日本");
    assert_matches_gap(&rope, &gap);

    let pos = rope_char_to_byte(&rope, 2);
    insert_rope_str(&mut rope, pos, "XYZ");
    insert_gap_str(&mut gap, pos, "XYZ");
    assert_matches_gap(&rope, &gap);

    let start = rope_char_to_byte(&rope, 1);
    let end = rope_char_to_byte(&rope, 5);
    let nchars = rope_byte_to_char(&rope, end) - rope_byte_to_char(&rope, start);
    delete_rope_range_both(&mut rope, start, end, nchars);
    delete_gap_range_both(&mut gap, start, end, nchars);
    assert_matches_gap(&rope, &gap);

    let start = rope_char_to_byte(&rope, 1);
    let end = rope_char_to_byte(&rope, 2);
    replace_rope_same_len(&mut rope, start, end, "ß".as_bytes());
    replace_gap_same_len(&mut gap, start, end, "ß".as_bytes());
    assert_matches_gap(&rope, &gap);
}

#[test]
fn rope_unibyte_raw_bytes_round_trip() {
    let raw = vec![0xFF, b'A', 0x80];
    let mut backend = Rope::from_emacs_bytes(&raw, false);
    insert_rope_bytes_both(&mut backend, 1, b"\n", 1);

    assert!(!backend.is_multibyte());
    assert_eq!(backend.metrics().chars_usize(), 4);
    assert_eq!(backend.metrics().emacs_bytes_usize(), 4);
    assert_eq!(rope_byte_to_char(&backend, 3), 3);
    assert_eq!(rope_char_to_byte(&backend, 4), 4);

    let mut bytes = Vec::new();
    backend.copy_emacs_byte_range_to(byte_range(0, backend.len()), &mut bytes);
    assert_eq!(bytes, vec![0xFF, b'\n', b'A', 0x80]);
}

proptest! {
    #[test]
    fn rope_random_edit_sequences_match_gap_buffer(
        ops in prop::collection::vec((0u8..3, 0usize..200, 0usize..200, 0u8..32), 0..80)
    ) {
        let mut rope = Rope::from_str("abécd日本");
        let mut gap = FlatTextModel::from_str("abécd日本");
        assert_matches_gap(&rope, &gap);

        for (kind, a, b, seed) in ops {
            match kind {
                0 => {
                    let char_pos = a % (rope.metrics().chars_usize() + 1);
                    let byte_pos = rope_char_to_byte(&rope, char_pos);
                    let text = sample_insert(seed);
                    insert_rope_str(&mut rope, byte_pos, text);
                    insert_gap_str(&mut gap, byte_pos, text);
                }
                1 => {
                    if rope.metrics().chars_usize() > 0 {
                        let char_a = a % (rope.metrics().chars_usize() + 1);
                        let char_b = b % (rope.metrics().chars_usize() + 1);
                        let start_char = char_a.min(char_b);
                        let end_char = char_a.max(char_b);
                        let start = rope_char_to_byte(&rope, start_char);
                        let end = rope_char_to_byte(&rope, end_char);
                        let nchars = end_char - start_char;
                        delete_rope_range_both(&mut rope, start, end, nchars);
                        delete_gap_range_both(&mut gap, start, end, nchars);
                    }
                }
                _ => {
                    if rope.metrics().chars_usize() > 0 {
                        let char_pos = a % rope.metrics().chars_usize();
                        let start = rope_char_to_byte(&rope, char_pos);
                        let end = rope_char_to_byte(&rope, char_pos + 1);
                        if let Some(replacement) = replacement_bytes_for_len(end - start, seed) {
                            replace_rope_same_len(&mut rope, start, end, &replacement);
                            replace_gap_same_len(&mut gap, start, end, &replacement);
                        }
                    }
                }
            }
            assert_matches_gap(&rope, &gap);
        }
    }
}
proptest! {
    #[test]
    fn rope_unibyte_random_edit_sequences_match_gap_buffer(
        ops in prop::collection::vec((0u8..3, 0usize..200, 0usize..200, any::<u8>()), 0..80)
    ) {
        let initial = vec![0xFF, b'A', 0x80, b'\n', b'Z'];
        let mut rope = Rope::from_emacs_bytes(&initial, false);
        let mut gap = FlatTextModel::from_emacs_bytes(&initial, false);
        assert_matches_gap(&rope, &gap);

        for (kind, a, b, seed) in ops {
            match kind {
                0 => {
                    let byte_pos = a % (rope.len() + 1);
                    let bytes = sample_unibyte_insert(seed);
                    insert_rope_bytes_both(&mut rope, byte_pos, &bytes, bytes.len());
                    insert_gap_bytes_both(&mut gap, byte_pos, &bytes, bytes.len());
                }
                1 => {
                    if !rope.is_empty() {
                        let byte_a = a % (rope.len() + 1);
                        let byte_b = b % (rope.len() + 1);
                        let start = byte_a.min(byte_b);
                        let end = byte_a.max(byte_b);
                        delete_rope_range_both(&mut rope, start, end, end - start);
                        delete_gap_range_both(&mut gap, start, end, end - start);
                    }
                }
                _ => {
                    if !rope.is_empty() {
                        let start = a % rope.len();
                        let end = (start + 1 + (b % 4)).min(rope.len());
                        let replacement = vec![seed; end - start];
                        replace_rope_same_len(&mut rope, start, end, &replacement);
                        replace_gap_same_len(&mut gap, start, end, &replacement);
                    }
                }
            }
            assert_matches_gap(&rope, &gap);
        }
    }
}

#[test]
fn rope_cow_snapshot_shares_nodes_and_isolates_mutations() {
    // 构造跨多层 B+ 树的文本（> 80 KiB，含多字节与换行）
    let mut initial = String::new();
    for i in 0..2500 {
        initial.push_str(&format!("line {i:04}: 你好 Neomacs B+ Rope 🚀\n"));
    }
    let mut live = Rope::from_str(&initial);
    live.assert_invariants();
    assert!(
        live.debug_height() >= 2,
        "expected multi-level B+ tree, got height {}",
        live.debug_height()
    );

    // O(1) 快照克隆应共享同一根 Arc
    let snap = live.clone();
    assert!(Arc::ptr_eq(
        live.root.as_ref().unwrap(),
        snap.root.as_ref().unwrap()
    ));

    // 在中间编辑：触发路径 CoW，绝不污染快照
    let mid_char = live.metrics().chars_usize() / 2;
    let mid_byte = rope_char_to_byte(&live, mid_char);
    insert_rope_str(&mut live, mid_byte, "INSERTED-中文\n");
    delete_rope_range_both(&mut live, 0, 10, 10);

    live.assert_invariants();
    snap.assert_invariants();
    assert_eq!(snap.to_string(), initial);
    assert_ne!(live.to_string(), initial);
    assert_eq!(snap.newline_count(), 2500);
    assert_eq!(live.newline_count(), 2501);
}

#[test]
fn rope_leaf_gap_in_place_typing_backspace_and_delete_preserve_leaf() {
    let mut rope = Rope::from_str("hello world");
    let mut gap = FlatTextModel::from_str("hello world");
    assert_eq!(rope.debug_chunk_lengths(), vec![11]);

    // 在中间连续打字 200 次、退格 50 次、Delete 30 次、原地替换
    let mut pos = 5usize;
    for i in 0..200 {
        let s = if i % 5 == 0 { "中" } else { "a" };
        insert_rope_str(&mut rope, pos, s);
        insert_gap_str(&mut gap, pos, s);
        pos += s.len();
    }
    assert_eq!(
        rope.debug_chunk_lengths().len(),
        1,
        "typing inside 2 KiB leaf should stay in a single leaf without splitting"
    );
    assert_matches_gap(&rope, &gap);

    // 退格（删至 gap_start）
    for _ in 0..50 {
        let ch = rope_byte_to_char(&rope, pos);
        let prev = rope_char_to_byte(&rope, ch - 1);
        delete_rope_range_both(&mut rope, prev, pos, 1);
        delete_gap_range_both(&mut gap, prev, pos, 1);
        pos = prev;
    }
    // Delete（自 gap_start 向后删）
    for _ in 0..3 {
        let ch = rope_byte_to_char(&rope, pos);
        let next = rope_char_to_byte(&rope, ch + 1);
        delete_rope_range_both(&mut rope, pos, next, 1);
        delete_gap_range_both(&mut gap, pos, next, 1);
    }
    assert_eq!(rope.debug_chunk_lengths().len(), 1);
    assert_matches_gap(&rope, &gap);
}

#[test]
fn rope_contiguous_windows_cover_full_buffer_forward_and_backward() {
    // 构造多叶并在叶中执行编辑，制造叶内 Gap 处于开头、中间、末尾的混合状态
    let base = "abcde中文\n".repeat(600); // > 6 KiB，跨越多个叶子
    let mut rope = Rope::from_str(&base);
    let mid = rope_char_to_byte(&rope, 900);
    insert_rope_str(&mut rope, mid, "INSERT_MID\n");
    let head_del_end = rope_char_to_byte(&rope, 5);
    delete_rope_range_both(&mut rope, 0, head_del_end, 5);
    let tail_pos = rope.len();
    insert_rope_str(&mut rope, tail_pos, "TAIL");
    rope.assert_invariants();

    let expected = rope.dump_text();

    // 前向 contiguous_window_at 拼接必须与 dump_text 逐字节一致
    let mut forward = Vec::with_capacity(expected.len());
    let mut pos = 0usize;
    while pos < rope.len() {
        let (win_start, ptr, win_len) = rope
            .contiguous_window_at(pos)
            .expect("rope must return contiguous window for in-range pos");
        assert!(win_len > 0);
        assert!(pos >= win_start && pos < win_start + win_len);
        let slice = unsafe { std::slice::from_raw_parts(ptr, win_len) };
        forward.extend_from_slice(&slice[pos - win_start..]);
        pos = win_start + win_len;
    }
    assert_eq!(forward, expected);
    assert!(rope.contiguous_window_at(rope.len()).is_none());

    // 后向 contiguous_window_before 拼接必须与 dump_text 逐字节一致
    let mut segments: Vec<Vec<u8>> = Vec::new();
    let mut end = rope.len();
    while end > 0 {
        let (seg_start, slice) = rope
            .contiguous_window_before(EmacsBytePos::new(end))
            .expect("rope must return backward contiguous window");
        assert!(!slice.is_empty());
        assert_eq!(seg_start.get() + slice.len(), end);
        segments.push(slice.to_vec());
        end = seg_start.get();
    }
    segments.reverse();
    let backward: Vec<u8> = segments.into_iter().flatten().collect();
    assert_eq!(backward, expected);
    assert!(rope.contiguous_window_before(EmacsBytePos::ZERO).is_none());
}

#[test]
fn rope_large_multi_level_edits_and_leaf_splits_match_gap_buffer() {
    // 跨越 3 层 B+ 树的大文本上混合单叶溢出分裂、大块粘贴、跨叶删除与边界合并
    let mut text = String::new();
    for i in 0..1600 {
        text.push_str(&format!("row-{i:04}: αβγδ日本🙂\n"));
    }
    let mut rope = Rope::from_str(&text);
    let mut gap = FlatTextModel::from_str(&text);
    rope.assert_invariants();
    assert!(rope.debug_height() >= 2);

    // 1. 反复在同一位置小块插入触发多次单叶溢出与内部节点分裂
    let anchor = rope_char_to_byte(&rope, 5000);
    let chunk = "0123456789中文🙂\n".repeat(40); // ~800 bytes
    for _ in 0..8 {
        insert_rope_str(&mut rope, anchor, &chunk);
        insert_gap_str(&mut gap, anchor, &chunk);
        rope.assert_invariants();
    }

    // 2. 一次性大块粘贴（> 3 * MAX_LEAF_BYTES）
    let big_paste = "LARGE-BLOCK-测试\n".repeat(500);
    let paste_pos = rope_char_to_byte(&rope, 2000);
    insert_rope_str(&mut rope, paste_pos, &big_paste);
    insert_gap_str(&mut gap, paste_pos, &big_paste);
    rope.assert_invariants();

    // 3. 跨多叶大范围删除（触发 B+ 树下溢与边界合并）
    let del_start_c = 1500;
    let del_end_c = rope.metrics().chars_usize() - 1500;
    let del_start = rope_char_to_byte(&rope, del_start_c);
    let del_end = rope_char_to_byte(&rope, del_end_c);
    delete_rope_range_both(&mut rope, del_start, del_end, del_end_c - del_start_c);
    delete_gap_range_both(&mut gap, del_start, del_end, del_end_c - del_start_c);
    rope.assert_invariants();

    assert_eq!(rope.dump_text(), {
        let mut g = Vec::new();
        gap.copy_emacs_byte_range_to(byte_range(0, gap.len()), &mut g);
        g
    });
    assert_eq!(rope.metrics().chars_usize(), gap.char_count());
    assert_eq!(
        rope.newline_count(),
        memchr::memchr_iter(b'\n', &rope.dump_text()).count()
    );
}

#[test]
fn rope_raw_unibyte_preserves_additive_char_accounting() {
    let mut rope = Rope::from_str("ab中文cd");
    let insert_pos = rope_char_to_byte(&rope, 3);
    let raw = [0xFFu8, 0x80, 0xFE];
    rope.insert_measured_raw_unibyte_bytes(
        EmacsBytePos::new(insert_pos),
        &raw,
        TextExtent::new(CharLen::new(raw.len()), EmacsByteLen::new(raw.len())),
    );
    rope.assert_invariants();
    assert_eq!(rope.metrics().chars_usize(), 6 + 3);
    // 后续在相邻位置插入普通 multibyte 字节，不能破坏 raw_unibyte 块的独立计数
    insert_rope_str(&mut rope, insert_pos, "X");
    rope.assert_invariants();
    assert_eq!(rope.metrics().chars_usize(), 6 + 3 + 1);
}


#[test]
fn rope_cursor_sequential_and_random_access_across_leaves() {
    // 构造跨越多片 2 KiB 叶子的中英文混排 + 换行文本，并触发叶内微 Gap
    let mut rope = Rope::new();
    let mut flat = Vec::new();
    for i in 0..300 {
        let line = if i % 3 == 0 {
            format!("line-{i:04}: pure ascii text for fast path check\n")
        } else {
            format!("行-{i:04}: 中文与ASCII混合内容 alpha beta\n")
        };
        let end = rope.len();
        insert_rope_str(&mut rope, end, &line);
        flat.extend_from_slice(line.as_bytes());
    }
    // 在中间位置再执行几次编辑，制造活跃叶内 micro-gap
    let mid = rope_char_to_byte(&rope, rope.metrics().chars_usize() / 2);
    insert_rope_str(&mut rope, mid, "INSERTED_IN_GAP_中文\n");
    flat.splice(mid..mid, "INSERTED_IN_GAP_中文\n".as_bytes().iter().copied());
    rope.assert_invariants();

    let snap = rope.shared_snapshot();
    let mut cur = snap.cursor();

    // 1. 正向逐片遍历拼出全文
    let mut rebuilt_fwd = Vec::with_capacity(flat.len());
    let mut pos = 0;
    while pos < snap.len_bytes() {
        let chunk = cur.chunk_from(pos);
        assert!(!chunk.is_empty());
        rebuilt_fwd.extend_from_slice(chunk);
        pos += chunk.len();
    }
    assert_eq!(rebuilt_fwd, flat);

    // 2. 反向逐片遍历拼出全文
    let mut slices_rev = Vec::new();
    let mut hi = snap.len_bytes();
    while hi > 0 {
        let (start, chunk) = cur.chunk_before(hi);
        assert!(start < hi && chunk.len() == hi - start);
        slices_rev.push(chunk.to_vec());
        hi = start;
    }
    let mut rebuilt_rev = Vec::with_capacity(flat.len());
    for s in slices_rev.into_iter().rev() {
        rebuilt_rev.extend_from_slice(&s);
    }
    assert_eq!(rebuilt_rev, flat);

    // 3. 游标 byte_to_char / char_to_byte / newlines_before 与 Rope 严格一致
    for step in (0..=flat.len()).step_by(97) {
        assert_eq!(cur.byte_to_char(step), snap.byte_to_char(step));
        assert_eq!(cur.newlines_before(step), snap.count_newlines(0, step));
    }
    for ch in (0..=snap.len_chars()).step_by(73) {
        assert_eq!(cur.char_to_byte(ch), snap.char_to_byte(ch));
    }
}

#[test]
fn rope_cursor_literal_search_forward_and_backward_across_leaf_boundaries() {
    let mut text = "a".repeat(2040);
    text.push_str("NEEDLE_CROSS_LEAF_1");
    text.push_str(&"b".repeat(2040));
    text.push_str("NEEDLE_CROSS_LEAF_1");
    text.push_str(&"c".repeat(100));
    let mut rope = Rope::from_str(&text);
    // 在第一个匹配内部插入再删除形成叶内 gap 边界
    let mid = 2045;
    insert_rope_str(&mut rope, mid, "XYZ");
    delete_rope_range_both(&mut rope, mid, mid + 3, 3);
    rope.assert_invariants();

    let snap = rope.shared_snapshot();
    let bytes = snap.to_bytes();
    let needle = b"NEEDLE_CROSS_LEAF_1";
    let expected_first = bytes.windows(needle.len()).position(|w| w == needle);
    let expected_last = bytes.windows(needle.len()).rposition(|w| w == needle);

    assert_eq!(snap.find_bytes_forward(0, bytes.len(), needle), expected_first);
    assert_eq!(snap.find_bytes_backward(0, bytes.len(), needle), expected_last);
    // 跳过第一个匹配再向前搜，应命中第二个
    let after_first = expected_first.unwrap() + 1;
    assert_eq!(
        snap.find_bytes_forward(after_first, bytes.len(), needle),
        expected_last
    );
    // 在两个匹配之间向后搜，应命中第一个
    let before_last_end = expected_last.unwrap() + needle.len() - 1;
    assert_eq!(
        snap.find_bytes_backward(0, before_last_end, needle),
        expected_first
    );
    // 超长（跨 2 片以上叶子）字面量搜索
    let long_needle = &bytes[1800..4200];
    assert_eq!(
        snap.find_bytes_forward(0, bytes.len(), long_needle),
        Some(1800)
    );
    assert_eq!(
        snap.find_bytes_backward(0, bytes.len(), long_needle),
        Some(1800)
    );
}

#[test]
fn rope_byte_reader_read_and_bufread_concurrent_cow() {
    let mut initial = String::new();
    for i in 0..400 {
        initial.push_str(&format!("row-{i:04}: 你好 Neomacs RopeByteReader\n"));
    }
    let expected = initial.as_bytes().to_vec();
    let mut rope = Rope::from_str(&initial);
    let snap = rope.shared_snapshot();

    // 后台线程通过 Read 与 BufRead 读取快照区间，主线程同步高频修改原 Rope
    let reader_snap = snap.clone();
    let expected_clone = expected.clone();
    let t = std::thread::spawn(move || {
        let mut r1 = reader_snap.byte_reader(0, expected_clone.len());
        let mut got = Vec::new();
        r1.read_to_end(&mut got).unwrap();
        assert_eq!(got, expected_clone);

        // 局部区间 + 逐行 BufRead
        let slice_start = 1500;
        let slice_end = expected_clone.len() - 1500;
        let mut r2 = reader_snap.byte_reader(slice_start, slice_end);
        let mut collected = Vec::new();
        loop {
            let buf = r2.fill_buf().unwrap();
            if buf.is_empty() {
                break;
            }
            let n = buf.len();
            collected.extend_from_slice(buf);
            r2.consume(n);
        }
        assert_eq!(collected, expected_clone[slice_start..slice_end]);
    });

    for i in 0..200 {
        let end = rope.len();
        insert_rope_str(&mut rope, end, &format!("tail-{i}\n"));
    }
    t.join().unwrap();
    assert_eq!(rope.newline_count(), 600);
}

#[test]
fn rope_lenient_byte_to_char_handles_continuation_bytes() {
    // "a中b" -> bytes: [b'a', 0xE4, 0xB8, 0xAD, b'b']
    let rope = Rope::from_str("a中b");
    assert_eq!(rope_byte_to_char(&rope, 0), 0);
    assert_eq!(rope_byte_to_char(&rope, 1), 1);
    // 续字节偏移不 panic，返回与 emacs_char::byte_to_char_pos 一致的前导字节计数
    assert_eq!(rope_byte_to_char(&rope, 2), 2);
    assert_eq!(rope_byte_to_char(&rope, 3), 2);
    assert_eq!(rope_byte_to_char(&rope, 4), 2);
    assert_eq!(rope_byte_to_char(&rope, 5), 3);
}

#[test]
fn rope_leaf_cache_matches_uncached_rope_across_multibyte_gaps_and_leaves() {
    // 1. 单叶多字节：校验不增加根节点 Arc 强引用计数，且正/反/续字节与无缓存结果完全一致
    let mut single = Rope::from_str("前缀中文abc后缀测试🎯结束");
    insert_rope_str(&mut single, "前缀中文".len(), "插入");
    let single_cache = super::RopeLeafCache::default();
    for c in 0..=single.metrics().char_len().get() {
        assert_eq!(
            single_cache.char_pos_to_emacs_byte_pos(&single, CharPos0::new(c)),
            single.char_pos_to_emacs_byte_pos(CharPos0::new(c))
        );
    }
    for c in (0..=single.metrics().char_len().get()).rev() {
        assert_eq!(
            single_cache.char_pos_to_emacs_byte_pos(&single, CharPos0::new(c)),
            single.char_pos_to_emacs_byte_pos(CharPos0::new(c))
        );
    }
    for b in 0..=single.len() {
        assert_eq!(
            single_cache.emacs_byte_pos_to_char_pos(&single, EmacsBytePos::new(b)),
            single.emacs_byte_pos_to_char_pos(EmacsBytePos::new(b))
        );
    }
    assert_eq!(single.root_counts_for_test(), (1, 0));

    // 2. 多叶中英文混排 + 多处叶内微 gap：正/反/跨叶跳查 + 逐字节/逐字符读取全匹配
    let mut text = String::new();
    for i in 0..160 {
        text.push_str(&format!("行{i:03}：中文测试-alpha-{i:03}🎯end\n"));
    }
    let mut rope = Rope::from_str(&text);
    for off in [900usize, 2600, 5100] {
        let mut aligned = off.min(rope.len());
        while aligned > 0
            && rope
                .emacs_byte_at_pos(EmacsBytePos::new(aligned))
                .is_some_and(|b| (b & 0xC0) == 0x80)
        {
            aligned -= 1;
        }
        insert_rope_str(&mut rope, aligned, "插");
    }
    let mut cache = super::RopeLeafCache::default();
    let total_chars = rope.metrics().char_len().get();
    let total_bytes = rope.len();
    for c in 0..=total_chars {
        let got = cache.char_pos_to_emacs_byte_pos(&rope, CharPos0::new(c));
        let exp = rope.char_pos_to_emacs_byte_pos(CharPos0::new(c));
        assert_eq!(got, exp, "fwd char_to_byte({c})");
        if c < total_chars {
            assert_eq!(
                cache.char_code_and_len_at_emacs_byte_pos(&rope, got),
                rope.char_code_and_len_at_emacs_byte_pos(got),
                "char_code_and_len({c})"
            );
        }
    }
    for c in (0..=total_chars).rev() {
        assert_eq!(
            cache.char_pos_to_emacs_byte_pos(&rope, CharPos0::new(c)),
            rope.char_pos_to_emacs_byte_pos(CharPos0::new(c)),
            "rev char_to_byte({c})"
        );
    }
    for b in 0..=total_bytes {
        assert_eq!(
            cache.emacs_byte_pos_to_char_pos(&rope, EmacsBytePos::new(b)),
            rope.emacs_byte_pos_to_char_pos(EmacsBytePos::new(b)),
            "fwd byte_to_char({b})"
        );
        if b < total_bytes {
            assert_eq!(
                cache.emacs_byte_at_pos(&rope, EmacsBytePos::new(b)),
                rope.emacs_byte_at_pos(EmacsBytePos::new(b)),
                "byte_at({b})"
            );
        }
    }
    for b in (0..=total_bytes).rev() {
        assert_eq!(
            cache.emacs_byte_pos_to_char_pos(&rope, EmacsBytePos::new(b)),
            rope.emacs_byte_pos_to_char_pos(EmacsBytePos::new(b)),
            "rev byte_to_char({b})"
        );
    }
    // 写入前 clear 后校验根节点引用计数仍为 1
    cache.clear();
    assert_eq!(rope.root_counts_for_test(), (1, 0));
}

#[test]
fn rope_leaf_cache_newline_and_copy_fast_paths_match_uncached_rope() {
    // 构造含空行、短行、长跨叶行、多字节中文与多处叶内微 gap 的多叶 Rope
    let mut text = String::new();
    text.push_str("\n首行中文\n");
    for i in 0..80 {
        if i % 17 == 0 {
            // 超长跨叶单行（无换行），专门覆盖本叶未命中时的跨叶回退路径
            text.push_str(&"长行内容-".repeat(260));
            text.push('\n');
        } else {
            text.push_str(&format!("第{i:03}行: alpha-{i:03} 中文测试\n"));
        }
    }
    text.push_str("尾部无换行");

    let mut rope = Rope::from_str(&text);
    // 在若干叶内部制造微 gap（包含含 \n 与不含 \n 的插入）
    for off in [12usize, 1800, 4100, 7500] {
        let mut pos = off.min(rope.len());
        while pos > 0
            && rope
                .emacs_byte_at_pos(EmacsBytePos::new(pos))
                .is_some_and(|b| (b & 0xC0) == 0x80)
        {
            pos -= 1;
        }
        insert_rope_str(&mut rope, pos, "中\n插");
    }
    rope.assert_invariants();

    let total = rope.len();
    let cache = super::RopeLeafCache::default();
    let mut cached_out = Vec::new();
    let mut raw_out = Vec::new();

    // 确定性伪随机抽样 + 关键边界（0 / total / 跨叶 / 单叶 / 空区间）
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 33) as usize
    };
    let mut pairs = vec![
        (0, 0),
        (0, 1),
        (0, total),
        (total, total),
        (total.saturating_sub(1), total),
        (1, 200),
        (2040, 2060),
    ];
    for _ in 0..350 {
        let a = next_u() % (total + 1);
        let b = next_u() % (total + 1);
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        pairs.push((lo, hi));
        // 附加单行/短窗样本（高概率落在单叶内）
        let short_hi = (lo + (next_u() % 180)).min(total);
        pairs.push((lo, short_hi));
    }

    for (lo, hi) in pairs {
        let from = EmacsBytePos::new(lo);
        let limit = EmacsBytePos::new(hi);
        assert_eq!(
            cache.next_newline_in_range(&rope, from, limit),
            rope.next_newline_in_range(from, limit),
            "next_newline({lo}, {hi})"
        );
        assert_eq!(
            cache.prev_newline_in_range(&rope, limit, from),
            rope.prev_newline_in_range(limit, from),
            "prev_newline({hi}, {lo})"
        );
        assert_eq!(
            cache.nth_newline_in_range(&rope, from, limit, 1),
            rope.nth_newline_in_range(from, limit, 1),
            "nth_newline(1, {lo}, {hi})"
        );
        assert_eq!(
            cache.nth_newline_in_range(&rope, from, limit, 3),
            rope.nth_newline_in_range(from, limit, 3),
            "nth_newline(3, {lo}, {hi})"
        );
        assert_eq!(
            cache.count_newlines_in_range(&rope, from, limit),
            rope.count_newlines_in_range(from, limit),
            "count_newlines({lo}, {hi})"
        );
        // 故意先塞入脏数据验证 out.clear() 语义
        cached_out.extend_from_slice(b"STALE");
        raw_out.extend_from_slice(b"STALE");
        let range = EmacsByteRange::new(from, limit);
        cache.copy_emacs_byte_range_to(&rope, range, &mut cached_out);
        rope.copy_emacs_byte_range_to(range, &mut raw_out);
        assert_eq!(cached_out, raw_out, "copy_range({lo}, {hi})");
    }
}

#[test]
fn rope_longest_line_and_all_ascii_monoids_match_oracle_across_random_edits() {
    fn oracle_max_line(bytes: &[u8]) -> usize {
        if bytes.is_empty() {
            return 0;
        }
        bytes.split(|&b| b == b'\n').map(|line| line.len()).max().unwrap_or(0)
    }

    let mut rope = Rope::new();
    assert!(rope.is_all_ascii());
    assert_eq!(rope.max_line_bytes(), 0);

    // 1. 构造横跨多片 2 KiB 叶子的超长单行（验证跨叶边界拼接）
    let long_chunk = "A".repeat(1500);
    for _ in 0..5 {
        let end = rope.len();
        insert_rope_str(&mut rope, end, &long_chunk);
    }
    assert!(rope.is_all_ascii());
    assert_eq!(rope.max_line_bytes(), 7500);
    rope.assert_invariants();

    // 2. 在中间插入换行符把 7500 字节行劈开，随后插入中文破坏 all_ascii，再删掉中文恢复 all_ascii
    insert_rope_str(&mut rope, 3000, "\n");
    assert_eq!(rope.max_line_bytes(), 4500);
    assert!(rope.is_all_ascii());

    insert_rope_str(&mut rope, 10, "中文");
    assert!(!rope.is_all_ascii());
    assert_eq!(rope.max_line_bytes(), 4500);
    rope.assert_invariants();

    delete_rope_range_both(&mut rope, 10, 10 + "中文".len(), 2);
    assert!(rope.is_all_ascii());
    assert_eq!(rope.max_line_bytes(), 4500);
    rope.assert_invariants();

    // 3. 确定性伪随机高压混合插/删/等长替换，每步校验 O(1) 幺半群与全扫 oracle 一致
    let mut seed: u64 = 0x517C_C1B7_2722_0A95;
    let mut next_u = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 32) as usize
    };
    let payloads = [
        "x",
        "\n",
        "hello\nworld",
        "中文行\n测试",
        &"z".repeat(400),
        "\n\n\n",
    ];
    for step in 0..240 {
        let op = next_u() % 3;
        if op == 0 || rope.is_empty() {
            let total_chars = rope.metrics().chars_usize();
            let pos_c = next_u() % (total_chars + 1);
            let pos_b = rope_char_to_byte(&rope, pos_c);
            let s = payloads[next_u() % payloads.len()];
            insert_rope_str(&mut rope, pos_b, s);
        } else if op == 1 {
            let total_chars = rope.metrics().chars_usize();
            let a = next_u() % total_chars;
            let span = (next_u() % 300).min(total_chars - a).max(1);
            let lo = rope_char_to_byte(&rope, a);
            let hi = rope_char_to_byte(&rope, a + span);
            delete_rope_range_both(&mut rope, lo, hi, span);
        } else {
            let total_chars = rope.metrics().chars_usize();
            let a = next_u() % total_chars;
            let lo = rope_char_to_byte(&rope, a);
            let hi = rope_char_to_byte(&rope, a + 1);
            if hi - lo == 1 {
                let repl = if next_u() % 2 == 0 { b"\n" } else { b"Q" };
                let range = TextEditRange::new(
                    EmacsByteRange::new(EmacsBytePos::new(lo), EmacsBytePos::new(hi)),
                    CharPos0::new(a),
                    CharPos0::new(a + 1),
                );
                rope.replace_same_len_measured_range(
                    TextReplacement::new(range, TextExtent::new(CharLen::new(1), EmacsByteLen::new(1))),
                    repl,
                );
            }
        }
        let flat = rope.dump_text();
        assert_eq!(
            rope.max_line_bytes(),
            oracle_max_line(&flat),
            "step {step} max_line_bytes mismatch"
        );
        assert_eq!(
            rope.is_all_ascii(),
            flat.is_ascii(),
            "step {step} is_all_ascii mismatch"
        );
        if step % 20 == 0 {
            rope.assert_invariants();
        }
    }
    rope.assert_invariants();
}

#[test]
fn rope_shared_slab_zero_copy_mount_and_lazy_leaf_promotion() {
    use neovm_value::heap_types::LispString;
    use neovm_value::shared_slab::{SharedByteSlab, SharedSlabSlice};

    // 构造 16 KiB 文本，一次性装入 1 块 SharedByteSlab，再零拷贝转给 CoW LispString 与 Rope
    let raw = "0123456789abcdef\n".repeat(1000); // 17000 bytes => 9 片 2KiB 冷叶
    let slab = SharedByteSlab::from_bytes(raw.as_bytes());
    let s = LispString::from_shared_slab_utf8(SharedSlabSlice::from_slab(slab.clone(), 0, raw.len()));
    assert!(s.is_cow_slab());

    let exported = s.to_shared_slab_slice().expect("CoW LispString exports SharedSlabSlice");
    let mut rope = Rope::from_shared_slab_slice(exported, true);
    rope.assert_invariants();
    assert_eq!(rope.dump_text(), raw.as_bytes());
    let initial_shared_leaves = rope.shared_slab_leaf_count();
    assert!(initial_shared_leaves >= 8, "expected cold SharedSlice leaves, got {initial_shared_leaves}");
    // 原 SharedByteSlab 与 LispString 和 Rope 叶子共享同一物理块（refcount > 2）
    assert!(slab.refcount() > 2);

    // 仅在首叶原地插入 4 字节：仅该热叶升格为 UniqueGap，其余冷叶仍保持 Contiguous！
    insert_rope_str(&mut rope, 5, "EDIT");
    rope.assert_invariants();
    assert_eq!(rope.shared_slab_leaf_count(), initial_shared_leaves - 1);
    assert_eq!(&rope.dump_text()[..12], b"01234EDIT567");
    // 原 CoW LispString 保持纹丝不动
    assert_eq!(s.as_bytes(), raw.as_bytes());
}

#[test]
fn rope_bidirectional_cow_freeze_export_and_contiguous_tail_append() {
    use neovm_value::heap_types::LispString;
    use neovm_value::shared_slab::{SharedByteSlab, SharedSlabSlice};
    use neovm_value::text_meta::TextEncoding;

    // 1. 热编辑形成 UniqueGap 单叶（1200B >= 512B），调用 try_freeze_and_export_slab_slice
    //    原地将 UniqueGap 冻结回 Contiguous 并零拷贝导出 SharedSlabSlice。
    let mut rope = Rope::new();
    let payload = "abcdefghij".repeat(120); // 1200B
    insert_rope_str(&mut rope, 0, &payload);
    // 在中间打字触发 UniqueGap 升格
    insert_rope_str(&mut rope, 100, "HOT");
    rope.assert_invariants();
    assert_eq!(rope.shared_slab_leaf_count(), 0);

    let full_range = byte_range(0, rope.len());
    let (exported_slice, exported_meta) = rope
        .try_freeze_and_export_slab_slice(full_range, None)
        .expect("exclusive UniqueGap >= 512B should freeze in place and export zero-copy");
    assert_eq!(exported_meta.encoding, TextEncoding::Multibyte);
    assert_eq!(exported_meta.char_len, rope.len());
    assert!(exported_meta.all_ascii);
    assert_eq!(rope.shared_slab_leaf_count(), 1);
    assert_eq!(exported_slice.slab().refcount(), 2);

    let exported_str = LispString::from_shared_slab_with_meta(
        exported_slice.clone(),
        exported_meta,
    );
    assert_eq!(exported_str.as_bytes(), rope.dump_text().as_slice());
    assert_eq!(exported_slice.slab().refcount(), 3);

    // 2. 导出后再次在中间编辑：冷叶感知 rc > 1，CoW 分裂升格为 UniqueGap，原 LispString 不受影响
    insert_rope_str(&mut rope, 50, "COW");
    rope.assert_invariants();
    assert_eq!(rope.shared_slab_leaf_count(), 0);
    assert_eq!(exported_slice.slab().refcount(), 2); // 仅剩 exported_slice 与 exported_str
    assert_eq!(&exported_str.as_bytes()[50..56], b"abcdef");

    // 3. 大段 SharedSlabSlice 通过 insert_shared_slab_slice 零拷贝插进已有 Rope 中间
    let big_raw = "0123456789ABCDEF".repeat(300); // 4800B
    let big_slab = SharedByteSlab::from_bytes(big_raw.as_bytes());
    let big_slice = SharedSlabSlice::from_slab(big_slab.clone(), 0, big_raw.len());
    let extent = TextExtent::from_emacs_bytes(big_raw.as_bytes(), true);
    let insert_pos = 100;
    let before = rope.dump_text();
    rope.insert_shared_slab_slice(EmacsBytePos::new(insert_pos), big_slice, extent);
    rope.assert_invariants();
    assert!(
        rope.shared_slab_leaf_count() >= 2,
        "inserted 4800B slice should mount cold Contiguous leaves"
    );
    assert!(big_slab.refcount() >= 3);
    let mut expected = Vec::with_capacity(before.len() + big_raw.len());
    expected.extend_from_slice(&before[..insert_pos]);
    expected.extend_from_slice(big_raw.as_bytes());
    expected.extend_from_slice(&before[insert_pos..]);
    assert_eq!(rope.dump_text(), expected);

    // 4. 独占 Contiguous 叶尾追：通过预留富余容量的 slab 验证 try_append_in_place 原地追加不升级 UniqueGap
    let mut ubuf = neovm_value::shared_slab::UniqueSlabBuf::with_capacity(1024);
    ubuf.extend_from_slice(b"line-0001\n");
    let mut tail_rope = Rope::from_shared_slab_slice(ubuf.freeze_to_slice(), true);
    assert_eq!(tail_rope.shared_slab_leaf_count(), 1);
    for i in 0..20 {
        let line = format!("line-{i:04}\n");
        let end = tail_rope.len();
        insert_rope_str(&mut tail_rope, end, &line);
    }
    tail_rope.assert_invariants();
    assert_eq!(
        tail_rope.shared_slab_leaf_count(),
        1,
        "unique Contiguous leaf tail append should stay Contiguous via try_append_in_place"
    );
}
