#[doc(hidden)]
use crate::buffer::text::ImplementedBufferTextBackendKind;
use crate::buffer::{
    BufferTextBackendKind, CharLen, CharPos0, CharRange, EmacsByteLen, EmacsBytePos,
    EmacsByteRange, TextEditRange, TextExtent, TextMetrics,
};
use neovm_value::value::Value;

use super::BufferText;

fn implemented_kind(kind: BufferTextBackendKind) -> ImplementedBufferTextBackendKind {
    kind.implemented()
        .expect("test backend should be implemented")
}

fn emacs_byte_pos(pos: usize) -> EmacsBytePos {
    EmacsBytePos::new(pos)
}

fn emacs_byte_range(start: usize, end: usize) -> EmacsByteRange {
    EmacsByteRange::from_usize(start, end)
}

fn full_emacs_byte_range(text: &BufferText) -> EmacsByteRange {
    EmacsByteRange::from_start_len(EmacsBytePos::ZERO, text.emacs_byte_len())
}

fn char_pos_to_byte_pos(text: &BufferText, target: usize) -> usize {
    text.char_pos_to_emacs_byte_pos(CharPos0::new(target)).get()
}

fn byte_pos_to_char_pos(text: &BufferText, target: usize) -> usize {
    text.emacs_byte_pos_to_char_pos(EmacsBytePos::new(target))
        .get()
}

fn insert_storage_string(text: &mut BufferText, pos: EmacsBytePos, value: &str) {
    if value.is_empty() {
        return;
    }
    let multibyte = text.is_multibyte();
    let bytes = crate::buffer::storage_string::storage_string_to_buffer_bytes(value, multibyte);
    let extent = TextExtent::from_emacs_bytes(&bytes, multibyte);
    text.insert_measured_emacs_bytes(pos, &bytes, extent);
}

fn delete_emacs_byte_range(text: &mut BufferText, range: EmacsByteRange) {
    if range.is_empty() {
        return;
    }
    let edit_range = text.edit_range_for_emacs_byte_range(range);
    text.delete_measured_range(edit_range);
}

#[test]
fn bounded_text_property_scan_rounds_up_a_multibyte_limit_to_a_character_boundary() {
    crate::test_utils::init_test_tracing();
    for kind in BufferTextBackendKind::implemented_variants() {
        let text = BufferText::try_from_str_with_backend_kind("a好bc", kind)
            .expect("implemented text backend");
        let name = Value::symbol("invisible");
        let hidden = Value::symbol("hidden");
        let property_start = text.char_pos_to_emacs_byte_pos(CharPos0::new(2));
        let property_end = text.char_pos_to_emacs_byte_pos(CharPos0::new(3));
        assert!(text.text_props_put_property_in_emacs_byte_range(
            EmacsByteRange::new(property_start, property_end),
            name,
            hidden,
        ));

        let inside_multibyte_character = EmacsBytePos::new(2);
        assert_eq!(
            text.text_props_next_single_change_after_emacs_byte_pos_bounded(
                EmacsBytePos::ZERO,
                name,
                inside_multibyte_character,
            ),
            Some(text.char_pos_to_emacs_byte_pos(CharPos0::new(2))),
            "{kind:?} must publish a soft scan boundary at a valid character boundary",
        );
    }
}

#[test]
fn non_gap_backends_preserve_virtual_gap_compatibility_state() {
    crate::test_utils::init_test_tracing();
    let non_gap = BufferTextBackendKind::non_gap_implemented_variants().collect::<Vec<_>>();
    assert_eq!(
        non_gap,
        vec![BufferTextBackendKind::Rope],
        "Rope is the sole production buffer text backend"
    );

    for &kind in &non_gap {
        let mut text = BufferText::from_str("abc");
        let initial_gap_position = text.gap_position_lisp();
        let initial_gap_size = text.gap_size_lisp();
        assert_eq!(initial_gap_position, 4);

        text.try_convert_backend_kind(kind)
            .expect("backend should be implemented");
        assert_eq!(text.backend_kind(), kind);
        assert_eq!(text.gap_position_lisp(), initial_gap_position);
        assert_eq!(text.gap_size_lisp(), initial_gap_size);

        let end_pos = emacs_byte_pos(text.emacs_byte_len().get());
        insert_storage_string(&mut text, end_pos, "d");
        assert_eq!(text.gap_position_lisp(), initial_gap_position + 1);
        assert_eq!(text.gap_size_lisp(), initial_gap_size - 1);
    }
}

#[test]
fn non_gap_same_len_replace_preserves_virtual_gap_byte_position() {
    crate::test_utils::init_test_tracing();
    for kind in BufferTextBackendKind::non_gap_implemented_variants() {
        let mut text = BufferText::from_str("éxq");
        text.try_convert_backend_kind(kind)
            .expect("backend should be implemented");
        let initial_gap_size = text.gap_size_lisp();
        assert_eq!(text.gap_position_lisp(), 4);

        text.replace_same_len_emacs_byte_range(emacs_byte_range(0, "éx".len()), "€".as_bytes());

        assert_eq!(text.to_string(), "€q");
        assert_eq!(
            text.gap_position_lisp(),
            3,
            "{kind:?} should keep the virtual gap at the same byte position"
        );
        assert_eq!(text.gap_size_lisp(), initial_gap_size);
    }
}

#[test]
fn edit_measurement_boundary_is_backend_neutral() {
    crate::test_utils::init_test_tracing();
    for kind in BufferTextBackendKind::implemented_variants() {
        let text = BufferText::from_str_with_backend_kind("aé\n🙂z", implemented_kind(kind));
        let start = char_pos_to_byte_pos(&text, 1);
        let end = char_pos_to_byte_pos(&text, 4);

        let range = text.edit_range_for_emacs_byte_range(EmacsByteRange::from_usize(start, end));
        assert_eq!(
            range.byte_range(),
            EmacsByteRange::from_usize(start, end),
            "{kind:?} byte range changed while measuring edit range"
        );
        assert_eq!(
            range.char_start(),
            CharPos0::new(1),
            "{kind:?} edit start char position diverged"
        );
        assert_eq!(
            range.char_end(),
            CharPos0::new(4),
            "{kind:?} edit end char position diverged"
        );
        assert_eq!(
            range.extent(),
            TextExtent::from_usize(3, end - start),
            "{kind:?} edit extent diverged"
        );
        assert_eq!(
            text.edit_range_for_char_range(CharRange::from_usize(1, 4)),
            range,
            "{kind:?} char range edit measurement diverged"
        );

        let byte_pos = EmacsBytePos::new(start);
        let empty = text.edit_range_at_emacs_byte_pos(byte_pos);
        assert_eq!(
            empty,
            TextEditRange::empty_at(byte_pos, CharPos0::new(1)),
            "{kind:?} empty edit range diverged"
        );
        assert_eq!(
            text.edit_range_for_char_range(CharRange::from_usize(1, 1)),
            empty,
            "{kind:?} empty char range edit measurement diverged"
        );

        let extent = TextExtent::from_emacs_bytes("Ωx".as_bytes(), true);
        let insertion = text.insertion_at_emacs_byte_pos(byte_pos, extent);
        assert_eq!(insertion.byte_pos(), byte_pos, "{kind:?}");
        assert_eq!(insertion.char_pos(), CharPos0::new(1), "{kind:?}");
        assert_eq!(
            insertion.byte_end(),
            EmacsBytePos::new(start + "Ωx".len()),
            "{kind:?}"
        );
        assert_eq!(insertion.char_end(), CharPos0::new(3), "{kind:?}");
    }
}

#[test]
fn newline_scans_match_gap_backend_after_edits() {
    crate::test_utils::init_test_tracing();
    for kind in BufferTextBackendKind::implemented_variants() {
        let mut text =
            BufferText::from_str_with_backend_kind("α\nβγ\n🙂\nend", implemented_kind(kind));
        let mut gap = BufferText::from_str_with_backend_kind(
            "α\nβγ\n🙂\nend",
            ImplementedBufferTextBackendKind::ROPE,
        );

        let insert_pos = emacs_byte_pos("α\nβ".len());
        insert_storage_string(&mut text, insert_pos, "x\ny");
        insert_storage_string(&mut gap, insert_pos, "x\ny");

        let delete_start = emacs_byte_pos("α\nβx\n".len());
        let delete_end = emacs_byte_pos("α\nβx\nyγ".len());
        delete_emacs_byte_range(&mut text, EmacsByteRange::new(delete_start, delete_end));
        delete_emacs_byte_range(&mut gap, EmacsByteRange::new(delete_start, delete_end));

        assert_eq!(text.to_string(), gap.to_string(), "{kind:?}");
        let len = text.emacs_byte_len().get();
        let ranges = [
            (0, len),
            (0, "α\n".len()),
            (1, len.saturating_sub(1)),
            ("α\n".len(), len),
            ("α\nβx\n".len(), len),
            (len, len),
        ];

        for (from, limit) in ranges {
            let from = EmacsBytePos::new(from);
            let limit = EmacsBytePos::new(limit);
            assert_eq!(
                text.next_newline_emacs_byte(from, limit),
                gap.next_newline_emacs_byte(from, limit),
                "{kind:?} next newline diverged for {}..{}",
                from.get(),
                limit.get()
            );
            assert_eq!(
                text.prev_newline_emacs_byte(limit, from),
                gap.prev_newline_emacs_byte(limit, from),
                "{kind:?} previous newline diverged for {}..{}",
                from.get(),
                limit.get()
            );
            assert_eq!(
                text.count_newlines_emacs_byte(from, limit),
                gap.count_newlines_emacs_byte(from, limit),
                "{kind:?} newline count diverged for {}..{}",
                from.get(),
                limit.get()
            );
        }
    }
}

#[test]
fn non_gap_position_conversion_forward_scan_crosses_backend_chunks() {
    crate::test_utils::init_test_tracing();
    for kind in BufferTextBackendKind::non_gap_implemented_variants() {
        let mut char_scan =
            BufferText::from_str_with_backend_kind("aé日本🙂zzzz", implemented_kind(kind));
        insert_storage_string(&mut char_scan, emacs_byte_pos(1), "Ω");

        assert_eq!(char_scan.to_string(), "aΩé日本🙂zzzz");
        assert_eq!(
            char_pos_to_byte_pos(&char_scan, 4),
            "aΩé日".len(),
            "{kind:?} char-to-byte forward scan should cross edited chunks"
        );

        let mut byte_scan =
            BufferText::from_str_with_backend_kind("aé日本🙂zzzz", implemented_kind(kind));
        insert_storage_string(&mut byte_scan, emacs_byte_pos(1), "Ω");
        assert_eq!(byte_scan.to_string(), "aΩé日本🙂zzzz");
        assert_eq!(
            byte_pos_to_char_pos(&byte_scan, "aΩé日".len()),
            4,
            "{kind:?} byte-to-char forward scan should cross edited chunks"
        );
    }
}

#[test]
fn non_gap_lisp_string_preserves_unibyte_raw_bytes() {
    crate::test_utils::init_test_tracing();
    for kind in BufferTextBackendKind::non_gap_implemented_variants() {
        let raw = neovm_value::heap_types::LispString::from_unibyte(vec![0xFF, b'A', 0x80]);
        let text = BufferText::from_lisp_string_with_backend_kind(&raw, implemented_kind(kind));

        assert_eq!(text.backend_kind(), kind);
        assert!(!text.is_multibyte());
        assert_eq!(text.char_count(), CharLen::new(3));

        let mut bytes = Vec::new();
        text.copy_emacs_byte_range_to(full_emacs_byte_range(&text), &mut bytes);
        assert_eq!(bytes, vec![0xFF, b'A', 0x80]);
    }
}

#[test]
fn backend_conversion_preserves_text_side_data_after_edits() {
    crate::test_utils::init_test_tracing();
    let face = Value::symbol("face");
    let bold = Value::symbol("bold");

    for source_kind in BufferTextBackendKind::implemented_variants() {
        let mut text =
            BufferText::from_str_with_backend_kind("aé\n🙂z", implemented_kind(source_kind));
        insert_storage_string(&mut text, emacs_byte_pos(1), "Ω");
        let prop_start = char_pos_to_byte_pos(&text, 1);
        let prop_end = char_pos_to_byte_pos(&text, 5);
        assert!(text.text_props_put_property_in_emacs_byte_range(
            emacs_byte_range(prop_start, prop_end),
            face,
            bold,
        ));
        text.set_save_modified_tick(77);

        let expected_text = text.to_string();
        let expected_metrics = text.metrics();
        let expected_modified_tick = text.modified_tick();
        let expected_chars_modified_tick = text.chars_modified_tick();
        let expected_save_modified_tick = text.save_modified_tick();
        let expected_gap_position = text.gap_position_lisp();
        let expected_gap_size = text.gap_size_lisp();
        let inside_prop = emacs_byte_pos(char_pos_to_byte_pos(&text, 3));
        let outside_prop = emacs_byte_pos(0);

        for target_kind in BufferTextBackendKind::implemented_variants() {
            text.try_convert_backend_kind(target_kind)
                .expect("backend should be implemented");

            assert_eq!(text.backend_kind(), target_kind);
            assert_eq!(
                text.to_string(),
                expected_text,
                "{source_kind:?}->{target_kind:?}"
            );
            assert_eq!(
                text.metrics(),
                expected_metrics,
                "{source_kind:?}->{target_kind:?}"
            );
            assert_eq!(
                text.modified_tick(),
                expected_modified_tick,
                "{source_kind:?}->{target_kind:?}"
            );
            assert_eq!(
                text.chars_modified_tick(),
                expected_chars_modified_tick,
                "{source_kind:?}->{target_kind:?}"
            );
            assert_eq!(
                text.save_modified_tick(),
                expected_save_modified_tick,
                "{source_kind:?}->{target_kind:?}"
            );
            assert_eq!(
                text.gap_position_lisp(),
                expected_gap_position,
                "{source_kind:?}->{target_kind:?}"
            );
            assert_eq!(
                text.gap_size_lisp(),
                expected_gap_size,
                "{source_kind:?}->{target_kind:?}"
            );
            assert_eq!(
                text.text_props_get_property_at_emacs_byte_pos(inside_prop, face),
                Some(bold),
                "{source_kind:?}->{target_kind:?}"
            );
            assert_eq!(
                text.text_props_get_property_at_emacs_byte_pos(outside_prop, face),
                None,
                "{source_kind:?}->{target_kind:?}"
            );
        }
    }
}

#[test]
fn from_lisp_string_preserves_unibyte_raw_bytes() {
    crate::test_utils::init_test_tracing();
    let raw = neovm_value::heap_types::LispString::from_unibyte(vec![0xFF, b'A', 0x80]);
    let text = BufferText::from_lisp_string(&raw);

    assert!(!text.is_multibyte());
    assert_eq!(text.emacs_byte_len(), EmacsByteLen::new(3));
    assert_eq!(text.char_count(), CharLen::new(3));

    let mut bytes = Vec::new();
    text.copy_emacs_byte_range_to(full_emacs_byte_range(&text), &mut bytes);
    assert_eq!(bytes, vec![0xFF, b'A', 0x80]);
}

#[test]
fn char_count_tracks_multibyte_inserts_and_deletes() {
    crate::test_utils::init_test_tracing();
    let mut text = BufferText::from_str("ééz");
    assert_eq!(text.char_count(), CharLen::new(3));

    insert_storage_string(&mut text, emacs_byte_pos('é'.len_utf8()), "ß");
    assert_eq!(text.char_count(), CharLen::new(4));

    delete_emacs_byte_range(&mut text, emacs_byte_range(2, 4));
    assert_eq!(text.char_count(), CharLen::new(3));
    assert_eq!(text.to_string(), "ééz");
}

#[test]
fn shared_clone_observes_cached_char_count_updates() {
    crate::test_utils::init_test_tracing();
    let mut text = BufferText::from_str("ab");
    let shared = text.shared_clone();
    insert_storage_string(&mut text, emacs_byte_pos(2), "é");
    assert_eq!(text.char_count(), CharLen::new(3));
    assert_eq!(shared.char_count(), CharLen::new(3));
}

#[test]
fn deep_clone_keeps_independent_char_count_cache() {
    crate::test_utils::init_test_tracing();
    let mut text = BufferText::from_str("ab");
    let cloned = text.clone();
    insert_storage_string(&mut text, emacs_byte_pos(2), "é");
    assert_eq!(text.char_count(), CharLen::new(3));
    assert_eq!(cloned.char_count(), CharLen::new(2));
}

#[test]
fn range_contains_char_code_scans_non_contiguous_backend_chunks() {
    crate::test_utils::init_test_tracing();
    for kind in BufferTextBackendKind::non_gap_implemented_variants() {
        let mut text =
            BufferText::from_str_with_backend_kind(&"a".repeat(1100), implemented_kind(kind));
        let insert_at = text.char_pos_to_emacs_byte_pos(CharPos0::new(550));
        insert_storage_string(&mut text, insert_at, "é");

        let mut chunks = 0;
        text.for_each_emacs_byte_range_chunk(full_emacs_byte_range(&text), |_| {
            chunks += 1;
            Ok::<(), ()>(())
        })
        .unwrap();
        assert!(
            chunks > 1,
            "{kind:?} should expose a multi-chunk range for this test"
        );

        assert!(text.emacs_byte_range_contains_char_code(full_emacs_byte_range(&text), 'é' as u32));
        assert!(
            !text.emacs_byte_range_contains_char_code(full_emacs_byte_range(&text), '日' as u32)
        );
    }
}

#[test]
fn char_pos_to_emacs_byte_pos_matches_oracle() {
    let mut s = String::new();
    for i in 0..5000 {
        if i % 2 == 0 {
            s.push_str("hello ");
        } else {
            s.push_str("日本語 ");
        }
    }
    let text = BufferText::from_str(&s);

    // Oracle: contiguous bytes → char_to_byte_pos.
    let mut bytes = Vec::new();
    text.copy_emacs_byte_range_to(full_emacs_byte_range(&text), &mut bytes);

    for &cp in &[
        0usize,
        1,
        50,
        500,
        5000,
        12345,
        text.char_count().get() - 1,
        text.char_count().get(),
    ] {
        let got = char_pos_to_byte_pos(&text, cp);
        let expected = neovm_value::emacs_char::char_to_byte_pos(&bytes, cp);
        assert_eq!(
            got, expected,
            "charpos {cp}: char_pos_to_emacs_byte_pos returned {got}, oracle said {expected}"
        );
    }
}

#[test]
fn char_pos_to_emacs_byte_pos_invalidates_on_mutation() {
    let mut text = BufferText::from_str("abc");
    let first = char_pos_to_byte_pos(&text, 2);
    assert_eq!(first, 2);

    // Insert "é" (2 bytes in UTF-8) at pos 0 — now charpos 2 sits at bytepos 3.
    insert_storage_string(&mut text, emacs_byte_pos(0), "é");
    let second = char_pos_to_byte_pos(&text, 2);
    assert_eq!(second, 3);
    assert_ne!(first, second, "cache returned stale bytepos after mutation");
}

fn check_warmed_ascii_position_conversions(text: &BufferText, expected: &str) {
    let mut starts: Vec<usize> = expected.char_indices().map(|(byte, _)| byte).collect();
    starts.push(expected.len());
    // Long queries establish anchors on either side of the central ASCII
    // region. Alternate directions and positions inside/outside that region.
    for cp in [
        6000,
        14000,
        10000,
        12000,
        7500,
        12500,
        1,
        19999,
        9000,
        0,
        starts.len(),
    ] {
        let expected_byte = starts[cp.min(starts.len() - 1)];
        assert_eq!(char_pos_to_byte_pos(text, cp), expected_byte, "char {cp}");
        assert_eq!(
            byte_pos_to_char_pos(text, expected_byte),
            cp.min(starts.len() - 1)
        );
    }
    let mut bytes: Vec<usize> = (0..=expected.len()).step_by(229).collect();
    for pair in starts.windows(2).filter(|pair| pair[1] - pair[0] > 1) {
        bytes.extend(pair[0]..=pair[1]);
    }
    bytes.extend([expected.len(), expected.len() + 1]);
    for byte in bytes {
        if byte < expected.len() && starts.binary_search(&byte).is_err() {
            // Internal mid-character queries depend on scan direction (the
            // Lisp builtin snaps to a boundary first). They must not poison
            // a later conversion at an actual character boundary.
            let _ = byte_pos_to_char_pos(text, byte);
            let cp = starts.partition_point(|&start| start <= byte) - 1;
            assert_eq!(char_pos_to_byte_pos(text, cp), starts[cp]);
            assert_eq!(byte_pos_to_char_pos(text, starts[cp]), cp);
            continue;
        }
        let expected_char = starts.partition_point(|&start| start <= byte) - 1;
        assert_eq!(
            byte_pos_to_char_pos(text, byte),
            expected_char,
            "byte {byte}"
        );
    }
}

#[test]
fn warmed_ascii_position_conversions_follow_edits() {
    for kind in BufferTextBackendKind::implemented_variants() {
        let mut expected = format!("é{}日", "a".repeat(20_000));
        let mut text = BufferText::from_str_with_backend_kind(&expected, implemented_kind(kind));
        check_warmed_ascii_position_conversions(&text, &expected);

        // Insert a wide character inside the previously queried ASCII span.
        insert_storage_string(&mut text, emacs_byte_pos(9001), "λ");
        expected.insert(9001, 'λ');
        check_warmed_ascii_position_conversions(&text, &expected);

        // Removing the leading wide character changes every later offset.
        delete_emacs_byte_range(&mut text, emacs_byte_range(0, 2));
        expected.drain(..2);
        check_warmed_ascii_position_conversions(&text, &expected);

        // Same byte AND character counts, but a different wide-character
        // location: a cached arithmetic span must not survive this replacement.
        let replacement = format!("{}λ{}日", "a".repeat(7000), "a".repeat(13000));
        assert_eq!(expected.len(), replacement.len());
        assert_eq!(expected.chars().count(), replacement.chars().count());
        text.replace_same_len_emacs_byte_range(
            emacs_byte_range(0, expected.len()),
            replacement.as_bytes(),
        );
        check_warmed_ascii_position_conversions(&text, &replacement);
    }
}

#[test]
fn warmed_ascii_position_conversions_preserve_snapshot_and_shared_text() {
    let original = format!("é{}日", "a".repeat(20_000));
    let text = BufferText::from_str(&original);
    check_warmed_ascii_position_conversions(&text, &original);
    let snapshot = text.clone();
    let mut shared = text.shared_clone();
    insert_storage_string(&mut shared, emacs_byte_pos(8001), "中");
    let mut edited = original.clone();
    edited.insert(8001, '中');
    check_warmed_ascii_position_conversions(&text, &edited);
    check_warmed_ascii_position_conversions(&shared, &edited);
    check_warmed_ascii_position_conversions(&snapshot, &original);
}

#[test]
fn warmed_ascii_position_conversions_survive_storage_changes() {
    let original = format!("é{}日", "a".repeat(20_000));
    let text = BufferText::from_str(&original);
    for kind in BufferTextBackendKind::implemented_variants() {
        text.try_convert_backend_kind(kind)
            .expect("implemented backend");
        check_warmed_ascii_position_conversions(&text, &original);
        text.set_multibyte(false);
        for pos in [1, 6000, 12000, original.len()] {
            assert_eq!(char_pos_to_byte_pos(&text, pos), pos);
            assert_eq!(byte_pos_to_char_pos(&text, pos), pos);
        }
        text.set_multibyte(true);
        check_warmed_ascii_position_conversions(&text, &original);
    }
}

#[test]
fn emacs_byte_pos_to_char_pos_matches_oracle() {
    let mut s = String::new();
    for i in 0..5000 {
        if i % 2 == 0 {
            s.push_str("hello ");
        } else {
            s.push_str("日本語 ");
        }
    }
    let text = BufferText::from_str(&s);

    let mut bytes = Vec::new();
    text.copy_emacs_byte_range_to(full_emacs_byte_range(&text), &mut bytes);

    let byte_len = text.emacs_byte_len().get();
    for &bp in &[0usize, 1, 50, 500, 5000, 12345, byte_len - 1, byte_len] {
        // Oracle valid only on char boundaries — snap bp down to one.
        let mut bp_snapped = bp;
        while bp_snapped > 0 && bp_snapped < bytes.len() && (bytes[bp_snapped] & 0xC0) == 0x80 {
            bp_snapped -= 1;
        }
        let got = byte_pos_to_char_pos(&text, bp_snapped);
        let expected = neovm_value::emacs_char::byte_to_char_pos(&bytes, bp_snapped);
        assert_eq!(got, expected, "bytepos {bp_snapped}");
    }
}

#[test]
fn replace_lisp_string_invalidates_position_cache() {
    crate::test_utils::init_test_tracing();
    // Build a buffer with a known multibyte char at charpos 2.
    let text = BufferText::from_str("日日日"); // 3 chars, 9 bytes
    let cached_before = char_pos_to_byte_pos(&text, 2);
    assert_eq!(cached_before, 6);

    // Replace with different same-char-and-byte-count content.
    let lisp_string = neovm_value::heap_types::LispString::from_utf8("本本本");
    text.replace_lisp_string(
        &lisp_string,
        crate::buffer::text_props::TextPropertyTable::new(),
    );

    // Same-count replacement would leave a stale pos_cache; verify it was
    // cleared by confirming the conversion is recomputed correctly. (The
    // byte position of charpos 2 must match the new content's layout.)
    let after = char_pos_to_byte_pos(&text, 2);
    assert_eq!(after, 6, "charpos 2 in '本本本' is at bytepos 6");

    // Sanity: the actual bytes at that position are the lead byte of '本'.
    // '本' is 0xE6 0x9C 0xAC. So buffer[6] should be 0xE6.
    let b = text.byte_at_emacs_byte_pos(emacs_byte_pos(6));
    assert_eq!(
        b, 0xE6,
        "post-replace byte at position 6 should be 0xE6 (lead byte of 本)"
    );
}

#[test]
fn replace_lisp_string_handles_unibyte_raw_bytes() {
    crate::test_utils::init_test_tracing();
    let text = BufferText::from_str("ééz");
    let cached_before = char_pos_to_byte_pos(&text, 2);
    assert_eq!(cached_before, 4);

    let raw = neovm_value::heap_types::LispString::from_unibyte(vec![0xFF, b'A', 0x80]);
    text.replace_lisp_string(&raw, crate::buffer::text_props::TextPropertyTable::new());

    assert!(!text.is_multibyte());
    assert_eq!(text.char_count(), CharLen::new(3));
    assert_eq!(char_pos_to_byte_pos(&text, 2), 2);
    assert_eq!(text.byte_at_emacs_byte_pos(emacs_byte_pos(0)), 0xFF);
    assert_eq!(text.byte_at_emacs_byte_pos(emacs_byte_pos(1)), b'A');
    assert_eq!(text.byte_at_emacs_byte_pos(emacs_byte_pos(2)), 0x80);

    let mut bytes = Vec::new();
    text.copy_emacs_byte_range_to(full_emacs_byte_range(&text), &mut bytes);
    assert_eq!(bytes, vec![0xFF, b'A', 0x80]);
}

#[test]
fn unchanged_region_accumulator_composes_edits_and_resets() {
    let text = BufferText::new();
    // No edits since the last ack → no dirty region.
    assert_eq!(text.changed_char_range(100), None);

    // A single edit at [5, 10) in a 100-char buffer dirties exactly that span.
    text.note_changed_char_region(5, 10, 100);
    assert_eq!(text.changed_char_range(100), Some((5, 10)));

    // A second, disjoint edit at [50, 60) unions into [5, 60) (the prefix and
    // suffix unchanged-lengths each shrink to their minimum).
    text.note_changed_char_region(50, 60, 100);
    assert_eq!(text.changed_char_range(100), Some((5, 60)));

    // The suffix length is measured from the END, so an insertion that grew the
    // buffer (current_z larger) keeps the unchanged tail aligned.
    text.note_changed_char_region(50, 50, 100); // 4-char insert at 50
    assert_eq!(text.changed_char_range(104), Some((5, 64)));

    // Ack resets to fully-unchanged.
    text.reset_unchanged_region();
    assert_eq!(text.changed_char_range(104), None);
}

#[test]
fn unchanged_region_accumulator_edit_at_buffer_ends() {
    let text = BufferText::new();
    // Insert at the very beginning (start == end == 0): dirty starts at 0.
    text.note_changed_char_region(0, 0, 100);
    // After inserting 3 chars, current_z = 103, the unchanged suffix is all 100
    // original chars, so the dirty span is exactly the 3 inserted chars.
    assert_eq!(text.changed_char_range(103), Some((0, 3)));

    let text = BufferText::new();
    // Delete the last 5 chars [95, 100): dirty extends to the (new) end.
    text.note_changed_char_region(95, 100, 100);
    assert_eq!(text.changed_char_range(95), Some((95, 95)));
}

/// A layout snapshot starts without the syntax parse cache (P3.4 S3, P3.0
/// §3.9): the clone gets a fresh cache identity, an empty opaque run slot,
/// and its own invalidation account that has seen nothing and reports
/// everything changed, while the live text keeps its own state and its runs.
#[test]
fn a_text_clone_starts_without_the_syntax_parse_cache() {
    use crate::buffer::syntax_cache::Invalidation;
    crate::test_utils::init_test_tracing();
    let text = BufferText::from_str("(a b) ; c");
    let _ = text.take_syntax_invalidation();
    assert_eq!(text.take_syntax_invalidation(), Invalidation::Nothing);
    text.with_syntax_parse_body(|slot, invalidation| {
        assert_eq!(invalidation, Invalidation::Nothing);
        *slot = Some(Box::new(1u8));
    });
    let snapshot = text.clone();
    assert_ne!(snapshot.syntax_cache_id(), text.syntax_cache_id());
    assert_eq!(snapshot.take_syntax_invalidation(), Invalidation::All);
    assert_eq!(text.take_syntax_invalidation(), Invalidation::Nothing);
    assert!(snapshot.syntax_parse_body_is_empty());
    assert!(!text.syntax_parse_body_is_empty());
}

/// A nested take is a bug: takes never span Lisp. Debug builds assert, so a
/// future change that runs Lisp inside a take fails here instead of dropping
/// invalidation notes. Release builds omit the flag and this test.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "syntax parse body take must not nest; takes never span Lisp")]
fn a_nested_syntax_parse_body_take_panics() {
    crate::test_utils::init_test_tracing();
    let text = BufferText::from_str("x");
    text.with_syntax_parse_body(|_slot, _| {
        text.with_syntax_parse_body(|_inner, _| {});
    });
}

#[test]
fn backend_kind_is_permanently_rope_with_stable_symbol_spelling() {
    crate::test_utils::init_test_tracing();
    let text = BufferText::new();
    assert_eq!(text.backend_kind(), BufferTextBackendKind::Rope);
    assert_eq!(text.backend_kind().symbol_name(), "rope");
    assert!(BufferTextBackendKind::Rope.is_implemented());
    assert!(!BufferTextBackendKind::GapBuffer.is_implemented());
    assert!(!BufferTextBackendKind::PieceTree.is_implemented());
    assert_eq!(
        BufferTextBackendKind::implemented_variants().collect::<Vec<_>>(),
        vec![BufferTextBackendKind::Rope]
    );
    assert!(BufferText::try_new_with_backend_kind(BufferTextBackendKind::Rope).is_ok());
    assert!(BufferText::try_new_with_backend_kind(BufferTextBackendKind::GapBuffer).is_err());
    assert!(BufferText::try_new_with_backend_kind(BufferTextBackendKind::PieceTree).is_err());
}

#[test]
fn shared_clone_and_deep_clone_share_or_isolate_rope_edits() {
    crate::test_utils::init_test_tracing();
    let text = BufferText::from_str("aé\nz");
    let mut shared = text.shared_clone();
    let deep = text.clone();
    assert!(text.shares_storage_with(&shared));
    assert!(!text.shares_storage_with(&deep));

    let insert_at = emacs_byte_pos("aé".len());
    insert_storage_string(&mut shared, insert_at, "Ω");
    assert_eq!(text.to_string(), "aéΩ\nz");
    assert_eq!(shared.metrics(), text.metrics());
    assert_eq!(deep.to_string(), "aé\nz");

    let face = Value::symbol("face");
    let bold = Value::symbol("bold");
    let prop_start = emacs_byte_pos(char_pos_to_byte_pos(&text, 1));
    let prop_end = emacs_byte_pos(char_pos_to_byte_pos(&text, 4));
    assert!(text.text_props_put_property_in_emacs_byte_range(
        EmacsByteRange::new(prop_start, prop_end),
        face,
        bold,
    ));

    let inside_prop = emacs_byte_pos(char_pos_to_byte_pos(&shared, 2));
    assert_eq!(
        shared.text_props_get_property_at_emacs_byte_pos(inside_prop, face),
        Some(bold)
    );
    assert_eq!(
        deep.text_props_get_property_at_emacs_byte_pos(inside_prop, face),
        None
    );
}

#[test]
fn set_multibyte_and_same_size_replace_preserve_exact_positions() {
    let mut s = String::new();
    for _ in 0..2000 {
        s.push('日');
    }
    let mut text = BufferText::from_str(&s);
    assert_eq!(char_pos_to_byte_pos(&text, 1000), 3000);
    text.set_multibyte(false);
    assert_eq!(char_pos_to_byte_pos(&text, 1000), 1000);
    assert_eq!(byte_pos_to_char_pos(&text, 3000), 3000);
    text.set_multibyte(true);
    assert_eq!(char_pos_to_byte_pos(&text, 1000), 3000);

    // 等长替换多字节字符为 3 个 ASCII 字节：总字节不变，字符数 +2
    text.replace_same_len_emacs_byte_range(emacs_byte_range(0, 3), b"abc");
    assert_eq!(text.emacs_byte_len().get(), 6000);
    assert_eq!(text.char_count().get(), 2002);
    assert_eq!(char_pos_to_byte_pos(&text, 3), 3);
    assert_eq!(char_pos_to_byte_pos(&text, 4), 6);
}
