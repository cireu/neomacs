use super::*;
use crate::buffer::gap_buffer::GapBuffer;
use proptest::prelude::*;

fn byte_range(start: usize, end: usize) -> EmacsByteRange {
    assert!(start <= end);
    EmacsByteRange::from_start_len(EmacsBytePos::new(start), EmacsByteLen::new(end - start))
}

fn assert_matches_gap(rope: &RopeTextBackend, gap: &GapBuffer) {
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

fn gap_byte_to_char(gap: &GapBuffer, byte_pos: usize) -> usize {
    gap.emacs_byte_pos_to_char_pos(EmacsBytePos::new(byte_pos))
        .get()
}

fn gap_char_to_byte(gap: &GapBuffer, char_pos: usize) -> usize {
    gap.char_pos_to_emacs_byte_pos(CharPos0::new(char_pos))
        .get()
}

fn gap_byte_at(gap: &GapBuffer, byte_pos: usize) -> u8 {
    gap.byte_at_emacs_byte_pos(EmacsBytePos::new(byte_pos))
}

fn gap_emacs_byte_at(gap: &GapBuffer, byte_pos: usize) -> Option<u8> {
    gap.emacs_byte_at_pos(EmacsBytePos::new(byte_pos))
}

fn gap_char_code_at(gap: &GapBuffer, byte_pos: usize) -> Option<u32> {
    gap.char_code_at_emacs_byte_pos(EmacsBytePos::new(byte_pos))
}

fn insert_gap_str(gap: &mut GapBuffer, byte_pos: usize, text: &str) {
    gap.insert_storage_string_at_emacs_byte_pos(EmacsBytePos::new(byte_pos), text);
}

fn insert_gap_bytes_both(gap: &mut GapBuffer, byte_pos: usize, bytes: &[u8], nchars: usize) {
    gap.insert_emacs_bytes_at_emacs_byte_pos_with_char_len(
        EmacsBytePos::new(byte_pos),
        bytes,
        crate::buffer::CharLen::new(nchars),
    );
}

fn delete_gap_range_both(gap: &mut GapBuffer, start: usize, end: usize, nchars: usize) {
    gap.delete_emacs_byte_range_with_char_len(
        byte_range(start, end),
        crate::buffer::CharLen::new(nchars),
    );
}

fn replace_gap_same_len(gap: &mut GapBuffer, start: usize, end: usize, replacement: &[u8]) {
    gap.replace_same_len_emacs_byte_range(byte_range(start, end), replacement);
}

fn rope_byte_to_char(rope: &RopeTextBackend, byte_pos: usize) -> usize {
    rope.emacs_byte_pos_to_char_pos(EmacsBytePos::new(byte_pos))
        .get()
}

fn rope_char_to_byte(rope: &RopeTextBackend, char_pos: usize) -> usize {
    rope.char_pos_to_emacs_byte_pos(CharPos0::new(char_pos))
        .get()
}

fn rope_byte_at(rope: &RopeTextBackend, byte_pos: usize) -> u8 {
    rope.byte_at_emacs_byte_pos(EmacsBytePos::new(byte_pos))
}

fn rope_emacs_byte_at(rope: &RopeTextBackend, byte_pos: usize) -> Option<u8> {
    rope.emacs_byte_at_pos(EmacsBytePos::new(byte_pos))
}

fn rope_char_code_at(rope: &RopeTextBackend, byte_pos: usize) -> Option<u32> {
    rope.char_code_at_emacs_byte_pos(EmacsBytePos::new(byte_pos))
}

fn insert_rope_str(rope: &mut RopeTextBackend, byte_pos: usize, text: &str) {
    let bytes = crate::buffer::storage_string::storage_string_to_buffer_bytes(text, rope.multibyte);
    let extent = TextExtent::from_emacs_bytes(&bytes, rope.multibyte);
    rope.insert_measured_emacs_bytes(EmacsBytePos::new(byte_pos), &bytes, extent);
}

fn insert_rope_bytes_both(
    rope: &mut RopeTextBackend,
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

fn delete_rope_range_both(rope: &mut RopeTextBackend, start: usize, end: usize, nchars: usize) {
    let start_char = rope_byte_to_char(rope, start);
    rope.delete_measured_range(TextEditRange::from_usize(
        start,
        end,
        start_char,
        start_char + nchars,
    ));
}

fn replace_rope_same_len(rope: &mut RopeTextBackend, start: usize, end: usize, replacement: &[u8]) {
    let range = byte_range(start, end);
    let edit_range = TextEditRange::new(
        range,
        rope.emacs_byte_pos_to_char_pos(range.start()),
        rope.emacs_byte_pos_to_char_pos(range.end()),
    );
    rope.replace_same_len_measured_range(
        TextReplacement::new(
            edit_range,
            TextExtent::from_emacs_bytes(replacement, rope.multibyte),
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
    let backend = RopeTextBackend::from_str("éz");
    assert_eq!(
        backend.debug_layout(),
        TextBackendDebugLayout::Rope(TextMetrics::from_usize(2, 3))
    );
    assert_eq!(rope_char_to_byte(&backend, 1), "é".len());
    assert_eq!(rope_byte_to_char(&backend, "é".len()), 1);
}

#[test]
fn rope_large_initial_text_uses_multiple_chunks_and_preserves_text() {
    let text = "a".repeat(MAX_LEAF_BYTES.get() * 2 + 17);
    let backend = RopeTextBackend::from_str(&text);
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
    let mut backend = RopeTextBackend::from_str("abcdef");
    insert_rope_str(&mut backend, 3, "XY");
    assert_eq!(backend.debug_chunk_lengths(), vec![8]);

    delete_rope_range_both(&mut backend, 3, 5, 2);
    assert_eq!(backend.to_string(), "abcdef");
    assert_eq!(backend.debug_chunk_lengths(), vec![6]);
    backend.assert_invariants();
}

#[test]
fn rope_insert_delete_and_replace_match_gap_buffer() {
    let mut rope = RopeTextBackend::from_str("abécd日本");
    let mut gap = GapBuffer::from_str("abécd日本");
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
    let mut backend = RopeTextBackend::from_emacs_bytes(&raw, false);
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
        let mut rope = RopeTextBackend::from_str("abécd日本");
        let mut gap = GapBuffer::from_str("abécd日本");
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
        let mut rope = RopeTextBackend::from_emacs_bytes(&initial, false);
        let mut gap = GapBuffer::from_emacs_bytes(&initial, false);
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
    let mut live = RopeTextBackend::from_str(&initial);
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
    let mut rope = RopeTextBackend::from_str("hello world");
    let mut gap = GapBuffer::from_str("hello world");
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
    let mut rope = RopeTextBackend::from_str(&base);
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
    let mut rope = RopeTextBackend::from_str(&text);
    let mut gap = GapBuffer::from_str(&text);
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
    let mut rope = RopeTextBackend::from_str("ab中文cd");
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
#[ignore]
fn bench_chunked_rope_vs_gap_buffer() {
    use std::time::Instant;

    // 2 MiB 含中文与换行的真实源码规模 buffer
    let unit = "fn sample_layout_row(idx: usize) -> &'static str { \"你好世界 Neomacs\" }\n";
    let text = unit.repeat(28_000); // ~2 MiB
    let mut rope = RopeTextBackend::from_str(&text);
    let mut gap = GapBuffer::from_str(&text);

    // 场景 1：远距离交替编辑（开头/中间/结尾各打字，模拟多窗口/远距跳转编辑）
    let t0 = Instant::now();
    for i in 0..400 {
        let total_c = rope.metrics().chars_usize();
        let ch = match i % 3 {
            0 => 16,
            1 => total_c / 2,
            _ => total_c - 16,
        };
        let bp = rope_char_to_byte(&rope, ch);
        insert_rope_str(&mut rope, bp, "x");
    }
    let rope_jump_us = t0.elapsed().as_micros();

    let t0 = Instant::now();
    for i in 0..400 {
        let total_c = gap.char_count();
        let ch = match i % 3 {
            0 => 16,
            1 => total_c / 2,
            _ => total_c - 16,
        };
        let bp = gap_char_to_byte(&gap, ch);
        insert_gap_str(&mut gap, bp, "x");
    }
    let gap_jump_us = t0.elapsed().as_micros();

    // 场景 2：单点连续打字 + 退格 20,000 次（测叶内小 Gap 热路径）
    let mid_r = rope_char_to_byte(&rope, rope.metrics().chars_usize() / 2);
    let t0 = Instant::now();
    let mut p = mid_r;
    for _ in 0..10_000 {
        insert_rope_str(&mut rope, p, "a");
        p += 1;
    }
    for _ in 0..10_000 {
        delete_rope_range_both(&mut rope, p - 1, p, 1);
        p -= 1;
    }
    let rope_type_us = t0.elapsed().as_micros();

    let mid_g = gap_char_to_byte(&gap, gap.char_count() / 2);
    let t0 = Instant::now();
    let mut pg = mid_g;
    for _ in 0..10_000 {
        insert_gap_str(&mut gap, pg, "a");
        pg += 1;
    }
    for _ in 0..10_000 {
        delete_gap_range_both(&mut gap, pg - 1, pg, 1);
        pg -= 1;
    }
    let gap_type_us = t0.elapsed().as_micros();

    // 场景 3：拍 100 次快照 + 每次快照后写 1 字（测 Arc CoW vs 整块拷贝）
    let t0 = Instant::now();
    let mut snaps_r = Vec::with_capacity(100);
    for _ in 0..100 {
        snaps_r.push(rope.clone());
        insert_rope_str(&mut rope, p, "b");
        p += 1;
    }
    let rope_cow_us = t0.elapsed().as_micros();

    let t0 = Instant::now();
    let mut snaps_g = Vec::with_capacity(100);
    for _ in 0..100 {
        snaps_g.push(gap.clone());
        insert_gap_str(&mut gap, pg, "b");
        pg += 1;
    }
    let gap_cow_us = t0.elapsed().as_micros();

    eprintln!(
        "[bench 2MiB] jump_edits(400): rope={rope_jump_us}us gap={gap_jump_us}us | \
         local_type+bs(20k): rope={rope_type_us}us gap={gap_type_us}us | \
         cow_snapshot+edit(100): rope={rope_cow_us}us gap={gap_cow_us}us"
    );
    assert_eq!(snaps_r.len(), snaps_g.len());
}
