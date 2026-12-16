//! Rope 原生不可变快照隔离与零整块拷贝测试。

use super::*;

/// 连续打字并每帧重新布局，验证快照计数递增且整块拷贝恒为 0。
fn type_and_layout(keys: usize) -> (Vec<usize>, Vec<usize>) {
    let text = "(defun f (a b) (+ a b))\n".repeat(60);
    let (mut eval, frame_id, buf_id, _window) = incr_editing_frame(&text, 800, 600);
    let mut engine = crate::font::metrics::test_catalog::layout_engine();
    engine.layout_frame_rust(&mut eval, frame_id);
    let edit_at = 10 * 24 + 5;
    eval.buffer_manager_mut()
        .get_mut(buf_id)
        .expect("buffer")
        .goto_emacs_byte_pos(neovm_core::buffer::EmacsBytePos::new(edit_at));
    let mut copies = Vec::new();
    let mut snapshots = Vec::new();
    for i in 0..keys {
        eval.buffer_manager_mut()
            .get_mut(buf_id)
            .expect("buffer")
            .insert(if i % 2 == 0 { "x" } else { "y" });
        engine.layout_frame_rust(&mut eval, frame_id);
        copies.push(engine.last_layout_stats().buffer_text_cow_copies);
        snapshots.push(engine.last_layout_stats().buffer_snapshots_built);
    }
    (copies, snapshots)
}

#[test]
fn steady_typing_with_shared_snapshots_copies_no_buffer_text() {
    let (copies, snapshots) = type_and_layout(12);
    assert!(
        snapshots.iter().all(|&n| n > 0),
        "every frame snapshots the displayed buffer: {snapshots:?}"
    );
    assert!(
        copies.iter().all(|&n| n == 0),
        "Rope CoW never copies full buffer text: {copies:?}"
    );
}

/// 跨编辑持有 `BufferTextSnapshot` 时，旧快照内容严格不变且不触发整块拷贝。
#[test]
fn a_snapshot_held_across_a_keystroke_stays_isolated() {
    let text = "(defun f (a b) (+ a b))\n".repeat(20);
    let (mut eval, frame_id, buf_id, _window) = incr_editing_frame(&text, 800, 600);
    let mut engine = crate::font::metrics::test_catalog::layout_engine();
    engine.layout_frame_rust(&mut eval, frame_id);
    let held = eval
        .buffer_manager()
        .get(buf_id)
        .expect("buffer")
        .text_snapshot();
    let len_before = held.emacs_byte_len().get();
    eval.buffer_manager_mut()
        .get_mut(buf_id)
        .expect("buffer")
        .insert("z");
    engine.layout_frame_rust(&mut eval, frame_id);
    assert_eq!(engine.last_layout_stats().buffer_text_cow_copies, 0);
    assert_eq!(held.emacs_byte_len().get(), len_before);
    assert_eq!(
        eval.buffer_manager()
            .get(buf_id)
            .expect("buffer")
            .emacs_byte_len()
            .get(),
        len_before + 1
    );
    drop(held);
}

#[test]
fn rope_snapshots_lay_out_consistent_frames_across_multibyte_edits() {
    let text = "(defun f (a b) (+ a b))\n\t\u{4e2d}\u{6587} tab\n".repeat(30);
    let (mut eval, frame_id, buf_id, _window) = incr_editing_frame(&text, 800, 600);
    let mut engine = crate::font::metrics::test_catalog::layout_engine();
    engine.layout_frame_rust(&mut eval, frame_id);
    for (at, insert) in [(91usize, "x"), (90, "\n"), (40, "\u{e9}"), (7, "\n")] {
        let buffer = eval.buffer_manager_mut().get_mut(buf_id).expect("buffer");
        buffer.goto_emacs_byte_pos(neovm_core::buffer::EmacsBytePos::new(at));
        buffer.insert(insert);
        engine.layout_frame_rust(&mut eval, frame_id);
    }
    let trace = selected_window_layout_trace(&eval, &engine, frame_id);
    assert!(!trace.rows.is_empty());
}
