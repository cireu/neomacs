//! 回归测试：unibyte 缓冲区包含合法 UTF-8 原始字节（0x80..=0xFF）时，
//! 截断行跳过、row_route 快路径、invisible 跳过与 selective-display
//! 必须严格按 1 字节 = 1 字符步进，不得调用 UTF-8 解码导致 byte_idx/charpos 失步。

use neomacs_display_protocol::frame_glyphs::GlyphRowRole;
use neomacs_display_protocol::glyph_matrix::{GlyphArea, GlyphType};
use neomacs_layout_engine::LayoutEngine;
use neomacs_layout_engine::engine::WindowLayoutQueryEngine;
use neovm_core::emacs_core::Context;
use neovm_core::emacs_core::load::apply_runtime_startup_state;
use neovm_core::emacs_core::load_boot::create_bootstrap_evaluator_cached_with_features;
use neovm_core::emacs_core::value::Value;
use neovm_core::window::display::WindowDisplayContextExt;
use neovm_core::window::{DisplayFrameManagerExt, FrameId, WindowId, WindowLayoutQueryOutcome};

fn setup_gui_frame(width: u32, height: u32) -> (Context, FrameId, WindowId, LayoutEngine) {
    let mut eval = create_bootstrap_evaluator_cached_with_features(&["neomacs"])
        .expect("bootstrap evaluator");
    apply_runtime_startup_state(&mut eval).expect("runtime startup");
    let buffer = eval.buffer_manager().current_buffer().unwrap().id();
    let frame = eval
        .frame_manager_mut()
        .create_frame("unibyte-truncate-regression", width, height, buffer);
    eval.frame_manager_mut()
        .get_mut(frame)
        .unwrap()
        .window_system = Some(Value::symbol("neo"));
    let window = eval.frame_manager().get(frame).unwrap().selected_window;
    eval.store_variable_by_name("unibyte-test-frame", Value::make_frame(frame.0));
    let mut query = WindowLayoutQueryEngine::new_without_font_metrics();
    eval.install_window_layout_query(move |eval, frame, window, scope| {
        match query.query_window_layout(eval, frame, window, scope) {
            Ok(query) => WindowLayoutQueryOutcome::Ready(query),
            Err(error) => WindowLayoutQueryOutcome::Failed(error),
        }
    })
    .expect("install layout query handler");
    eval.eval_str("(setq noninteractive nil) (select-frame unibyte-test-frame)")
        .expect("select test frame");
    (eval, frame, window, LayoutEngine::new_without_font_metrics())
}

fn present_and_collect_rows(
    engine: &mut LayoutEngine,
    eval: &mut Context,
    frame: FrameId,
    window: WindowId,
) -> Vec<String> {
    let neomacs_layout_engine::engine::FrameLayoutAttempt::Prepared(state) =
        engine.redisplay_frame_attempt(eval, frame)
    else {
        panic!("redisplay aborted");
    };
    let mut row_texts = Vec::new();
    for entry in &state.window_matrices {
        if entry.window_id.get() as u64 == window.0 {
            for row in &entry.matrix.rows {
                if !row.enabled || row.role != GlyphRowRole::Text {
                    continue;
                }
                let mut s = String::new();
                for g in &row.glyphs[GlyphArea::Text as usize] {
                    match &g.glyph_type {
                        GlyphType::Char { ch } => s.push(*ch),
                        GlyphType::Composite { text }
                        | GlyphType::AutomaticComposite { text, .. } => s.push_str(text),
                        _ => {}
                    }
                }
                row_texts.push(s);
            }
        }
    }
    eval.frame_manager_mut()
        .get_mut(frame)
        .unwrap()
        .activate_display_presentation(neovm_core::window::geometry::PresentationId::new(
            state.presentation_id.get(),
        ))
        .expect("activate presentation");
    row_texts
}

#[test]
fn unibyte_truncated_line_with_utf8_bytes_keeps_rendering_following_rows() {
    let (mut eval, frame, window, mut engine) = setup_gui_frame(640, 520);
    // 构造精确复现 port23.log.1 literally 模式的 unibyte 缓冲区：
    // 第 5 行含 UTF-8 原始字节（\xe5\xbd\x93 等），在 80 列窗口右边界处触发截断。
    eval.eval_str(
        r#"
        (let ((buf (get-buffer-create "*unibyte-trunc*")))
          (switch-to-buffer buf)
          (set-buffer-multibyte nil)
          (setq-local truncate-lines t)
          (dotimes (i 4)
            (insert (format "[L%02d] plain ascii log line before raw bytes\r\n" (1+ i))))
          (insert (unibyte-string
                   ?\[ ?L ?0 ?5 ?\] ?\s
                   ?a ?b ?c ?d ?e ?f ?g ?h ?i ?j ?k ?l ?m ?n ?o ?p ?q ?r ?s ?t
                   ?u ?v ?w ?x ?y ?z ?0 ?1 ?2 ?3 ?4 ?5 ?6 ?7 ?8 ?9 ?0 ?1 ?2 ?3
                   ?\s
                   #xe5 #xbd #x93 #xe5 #x89 #x8d #xe7 #x8a #xb6 #xe6 #x80 #x81 ?: ?\s
                   #xe6 #x99 #x9a #xe4 #xb8 #x8a ?, ?\s
                   ?S ?h ?u ?t ?t ?e ?r ?: ?2 ?0 ?0 ?0 ?, ?\s ?G ?a ?i ?n ?: ?2 ?0 ?0
                   ?\r ?\n))
          (dotimes (i 30)
            (insert (format "[L%02d] following line must render normally\r\n" (+ i 6))))
          (goto-char (point-min))
          (set-window-start nil (point-min) t))
        "#,
    )
    .expect("build unibyte truncated buffer");

    let rows = present_and_collect_rows(&mut engine, &mut eval, frame, window);
    assert!(
        rows.len() >= 20,
        "小窗在截断含 UTF-8 原始字节的 unibyte 行后不应提前中止布局，实际仅渲染 {} 行：{rows:?}",
        rows.len()
    );
    assert!(
        rows[5].starts_with("[L06]"),
        "第 6 行应为 [L06] 而非截断残留碎片，实际为：{:?}",
        rows[5]
    );
    assert!(
        rows[15].starts_with("[L16]"),
        "第 16 行应为 [L16]，实际为：{:?}",
        rows[15]
    );

    // 向下滚动 2 行（窗口仍跨过第 5 行截断处），验证局部滚动与复用行不会出现空行或残留 "200^M"
    eval.eval_str("(scroll-up 2)").expect("scroll down 2");
    let scrolled_rows = present_and_collect_rows(&mut engine, &mut eval, frame, window);
    assert!(
        scrolled_rows.len() >= 20,
        "滚动跨过 unibyte 截断行后应保持满窗渲染，实际仅 {} 行：{scrolled_rows:?}",
        scrolled_rows.len()
    );
    assert!(
        scrolled_rows[2].starts_with("[L05]") && scrolled_rows[3].starts_with("[L06]"),
        "滚动后 [L05] 下一行必须紧跟 [L06]，实际为：{:?} / {:?}",
        scrolled_rows[2],
        scrolled_rows[3]
    );

    // 开启 hscroll 跨越含 UTF-8 字节的 unibyte 行，验证 hscroll 步进同样不失步
    eval.eval_str("(set-window-start nil (point-min) t) (set-window-hscroll nil 60)")
        .expect("set hscroll 60");
    let hscrolled_rows = present_and_collect_rows(&mut engine, &mut eval, frame, window);
    assert!(
        hscrolled_rows.len() >= 20,
        "hscroll 跳过 unibyte 高字节行后应继续满窗渲染，实际仅 {} 行：{hscrolled_rows:?}",
        hscrolled_rows.len()
    );

    // 模拟 M->（跳到末尾，末尾前若干行同样含会被截断的 UTF-8 原始字节），验证重居中后满窗渲染
    eval.eval_str(
        r#"
        (set-window-hscroll nil 0)
        (goto-char (point-max))
        (dotimes (i 8)
          (insert (unibyte-string
                   ?\[ ?E ?0 (+ ?1 i) ?\] ?\s
                   ?a ?b ?c ?d ?e ?f ?g ?h ?i ?j ?k ?l ?m ?n ?o ?p ?q ?r ?s ?t
                   ?u ?v ?w ?x ?y ?z ?0 ?1 ?2 ?3 ?4 ?5 ?6 ?7 ?8 ?9 ?0 ?1 ?2 ?3
                   ?\s
                   #xe5 #xbd #x93 #xe5 #x89 #x8d #xe7 #x8a #xb6 #xe6 #x80 #x81
                   ?\r ?\n)))
        (goto-char (point-max))
        (recenter -1)
        "#,
    )
    .expect("jump to EOF with unibyte truncated tail");
    let eof_rows = present_and_collect_rows(&mut engine, &mut eval, frame, window);
    assert!(
        eof_rows.len() >= 20,
        "跳到末尾（含 unibyte 截断行）后应满窗渲染而非提前截断，实际仅 {} 行：{eof_rows:?}",
        eof_rows.len()
    );
}

#[test]
fn unibyte_lf_line_with_utf8_bytes_renders_octal_not_utf8_via_row_route() {
    let (mut eval, frame, window, mut engine) = setup_gui_frame(640, 520);
    // Unix LF 行（无 \r，且光标不在第 1 行），确保覆盖 row_route 快路径：
    // unibyte 中的 \xe4\xb8\xad\xe6\x96\x87 必须渲染为八进制 \344\270\255\346\226\207，
    // 绝不可被 row_route 误解码为中文字符“中文”并造成后续行失步。
    eval.eval_str(
        r#"
        (let ((buf (get-buffer-create "*unibyte-row-route*")))
          (switch-to-buffer buf)
          (set-buffer-multibyte nil)
          (setq-local truncate-lines t)
          (insert (unibyte-string
                   ?\[ ?L ?0 ?1 ?\] ?\s #xe4 #xb8 #xad #xe6 #x96 #x87 ?\n))
          (dotimes (i 25)
            (insert (format "[L%02d] ascii unix lf line\n" (+ i 2))))
          (goto-char (point-min))
          (forward-line 18)
          (set-window-start nil (point-min) t))
        "#,
    )
    .expect("build unibyte LF buffer");

    let rows = present_and_collect_rows(&mut engine, &mut eval, frame, window);
    assert!(
        rows.len() >= 20,
        "unibyte LF 含高字节行后应继续渲染满屏，实际仅渲染 {} 行：{rows:?}",
        rows.len()
    );
    assert!(
        rows[0].contains("\\344\\270\\255\\346\\226\\207"),
        "unibyte 高字节行必须以八进制转义渲染，实际第 1 行为：{:?}",
        rows[0]
    );
    assert!(
        !rows[0].contains('中') && !rows[0].contains('文'),
        "unibyte 行绝不可被误按 UTF-8 解码为中文：{:?}",
        rows[0]
    );
    assert!(
        rows[1].starts_with("[L02]"),
        "第 2 行应为 [L02]，实际为：{:?}",
        rows[1]
    );
}

#[test]
fn unibyte_invisible_and_selective_display_over_utf8_bytes_stay_in_sync() {
    let (mut eval, frame, window, mut engine) = setup_gui_frame(640, 520);
    // 1. invisible 区域覆盖合法 UTF-8 原始字节序列
    eval.eval_str(
        r#"
        (let ((buf (get-buffer-create "*unibyte-invis*")))
          (switch-to-buffer buf)
          (set-buffer-multibyte nil)
          (insert "[L01] head ")
          (let ((s (point)))
            (insert (unibyte-string #xe5 #xbd #x93 #xe5 #x89 #x8d #xe7 #x8a #xb6 #xe6 #x80 #x81))
            (put-text-property s (point) 'invisible t))
          (insert " tail\n")
          (dotimes (i 15)
            (insert (format "[L%02d] after invisible\n" (+ i 2))))
          (goto-char (point-min))
          (set-window-start nil (point-min) t))
        "#,
    )
    .expect("build unibyte invisible buffer");

    let rows = present_and_collect_rows(&mut engine, &mut eval, frame, window);
    assert!(
        rows.len() >= 16,
        "unibyte invisible 跳过 UTF-8 字节后应继续渲染后续行，实际仅 {} 行：{rows:?}",
        rows.len()
    );
    assert!(
        rows[0].contains("[L01] head  tail"),
        "第 1 行应拼接隐藏段前后文本，实际为：{:?}",
        rows[0]
    );
    assert!(
        rows[1].starts_with("[L02]"),
        "第 2 行应为 [L02]，实际为：{:?}",
        rows[1]
    );

    // 2. selective-display = t 时 \r 后的 UTF-8 原始字节跳过
    eval.eval_str(
        r#"
        (let ((buf (get-buffer-create "*unibyte-sel*")))
          (switch-to-buffer buf)
          (set-buffer-multibyte nil)
          (setq-local selective-display t)
          (insert (unibyte-string
                   ?\[ ?L ?0 ?1 ?\] ?\r #xe5 #xbd #x93 #xe5 #x89 #x8d ?\n))
          (dotimes (i 15)
            (insert (format "[L%02d] after selective\n" (+ i 2))))
          (goto-char (point-min))
          (set-window-start nil (point-min) t))
        "#,
    )
    .expect("build unibyte selective-display buffer");

    let rows = present_and_collect_rows(&mut engine, &mut eval, frame, window);
    assert!(
        rows.len() >= 16,
        "unibyte selective-display 跳过 UTF-8 字节后应继续渲染后续行，实际仅 {} 行：{rows:?}",
        rows.len()
    );
    assert!(
        rows[1].starts_with("[L02]"),
        "selective-display 第 2 行应为 [L02]，实际为：{:?}",
        rows[1]
    );
}
