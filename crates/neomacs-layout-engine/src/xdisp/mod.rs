//! 新一代 GNU `xdisp.c` 蓝本五层 Layout 引擎（纯 Rust `DisplayIterator` + 双矩阵增量 + 异步多核池）。
//!
//! 分层架构：
//! 1. [`text_source`]：单源成对 `TextPos`/`DisplayPos`、强类型 `TextEncoding::{Multibyte, Unibyte}` 与 `stop_charpos` 事件地平线；
//! 2. [`iterator`]：可克隆 GNU `struct it`（`DisplayIterator`）、7 种数据源 + `SourceStack`、零分配 `move_it_to`；
//! 3. [`row_builder`]：单行排版 `display_line`（`WordWrap` 快照回退 / `WindowWrap` / `Truncate` / box / image / stretch）与 Scene IR 投影；
//! 4. [`window_matrix`]：双矩阵四级增量优化瀑布（`try_cursor_movement` → `try_window_id` → `scroll_reuse` → `try_window`）与无锁 `GeometryMailbox`；
//! 5. [`async_pool`]：后台异步多核 Layout 调度池、覆盖式合帧与 `NeedLispEval::Fontify` 协同通道。

pub mod async_pool;
pub mod body_view;
pub mod iterator;
pub mod line_cache;
mod query;
pub mod row_builder;
pub(crate) mod scene_assets;
pub mod scene_composer;
pub mod scheduler;
pub mod text_source;
pub mod window_manager;
pub mod window_matrix;

pub use async_pool::{
    AsyncLayoutPool, AsyncLayoutStats, AsyncLayoutStatsSnapshot, NeedLispEval, WindowLayoutJob,
};
pub use body_view::{
    BlockSlot, BodyBlockModel, BodyByteDim, BodyChunkWork, BodyFocusView, BodyHeightDim,
    BodyLayoutContext, BodyStyleEntry, BodyStylePalette, BodyView, BodyViewExt, BodyViewSlot,
    BodyVisualLine, BodyWorkerScratch, ByteRangeSegments, ByteRangeStyle, InvisibleByteRange,
    LayoutSummary, LineNumberConfig, PointAffix, ResolvedDisplayItem, ResolvedImageRun,
    ResolvedSpaceSpec, RichSegment, SceneBlock, WindowRenderAssets, merge_body_style,
};
pub use scene_composer::{PreparedSceneFrame, XdispSceneComposer};
pub use window_manager::{
    BrandedSharedDeps, BufferIncState, BufferSyntaxSummary, FrameDisplayVars, FrameFaceSummary,
    FrameIncState, FrameSharedInput, ReadCap, SharedWindowDeps, WindowBodyOutput,
    WindowChromeSnapshot, WindowEvalInput, WindowEvalOutput, WindowIncState, WindowIncStats,
    WindowManager, WindowPipelineArgs, WriteCap, window_pipeline,
};
pub use line_cache::{
    CacheStats, CachedGlyphAdvance, CachedLineMetrics, GlyphWidthKind, LONG_LINE_SPLIT_THRESHOLD,
    LineCacheKey, LineLayoutCache, RunCache, RunCacheKey,
};
pub use iterator::{
    DisplayElement, DisplayIterator, GlyphMeasurer, ItMethod, LineWrapMode, MonospaceMeasurer,
    MoveLineResult, MoveToMask, StepStatus, WindowLayoutParams,
};
pub use row_builder::{BuildRowOutcome, XdispGlyph, XdispRow, display_line};
pub use scheduler::{AsyncRedisplayScheduler, CooperativeRunReport};
pub use text_source::{
    DisplayPos, DisplayPropertySnapshot, DisplaySpec, OverlayRecord, PropertyRun, ResolvedStyle,
    SharedTextSnapshot, TextEncoding, TextPos,
};
pub use window_matrix::{
    BufferDirtyWindow, GeometryMailbox, LayoutFastPath, SealedWindowGeometry, WindowCursorPos,
    WindowDisplayMatrix, WindowGeometryEpoch, WindowLayoutReport,
};

#[cfg(test)]
mod tests {
    use super::*;
    use neomacs_display_protocol::types::{Color, DisplayWindowId, ImageId, Rect};
    use std::sync::Arc;

    #[test]
    fn unibyte_raw_bytes_and_truncated_long_lines_never_desync_or_hang() {
        // 构造类似 port23.log.1 的 unibyte 原始二进制日志（含 0x80..0xFF 非法 UTF-8 与超长截断行）
        let mut raw = Vec::new();
        for line_no in 0..500u32 {
            raw.extend_from_slice(format!("[{line_no:04}] ").as_bytes());
            raw.extend_from_slice(&[0xFF, 0xFE, 0x80, 0xC0, 0xE4, 0xB8]); // 非法 UTF-8 原始字节
            raw.extend(std::iter::repeat_n(b'A', 200));
            raw.push(b'\n');
        }
        let snap = SharedTextSnapshot::from_bytes(Arc::from(raw), TextEncoding::Unibyte, 1);
        let params = WindowLayoutParams {
            text_area_width: 320.0,
            text_area_height: 480.0,
            line_wrap: LineWrapMode::Truncate,
            ..WindowLayoutParams::default()
        };
        let mut it = DisplayIterator::new(
            snap.clone(),
            DisplayPropertySnapshot::default(),
            params.clone(),
            TextPos::ZERO,
        );
        let measurer = MonospaceMeasurer;
        // 向前移动 400 行，验证 O(1) 零分配模拟与严格 (charpos == bytepos) 不变量
        let res = it.move_it_by_lines(400, &measurer);
        assert_eq!(res, MoveLineResult::PosMatchOrZv);
        assert_eq!(it.vpos, 400);
        assert_eq!(it.pos.charpos, it.pos.bytepos);

        // 验证首行原始字节 0xFF 正确转义为 `\377`
        let mut row_it = DisplayIterator::new(
            snap,
            DisplayPropertySnapshot::default(),
            params,
            TextPos::ZERO,
        );
        let BuildRowOutcome::Row(row) = display_line(&mut row_it, &measurer) else {
            panic!("expected row");
        };
        assert!(row.truncated_right);
        assert!(row.plain_text().starts_with("[0000] \\377\\376\\200"));
    }

    #[test]
    fn word_wrap_snapshot_backtrack_splits_cleanly_at_space() {
        let snap = SharedTextSnapshot::from_str("hello world supercalifragilistic", 1);
        let params = WindowLayoutParams {
            text_area_width: 112.0, // 14 列（8px/列）
            text_area_height: 200.0,
            line_wrap: LineWrapMode::WordWrap,
            ..WindowLayoutParams::default()
        };
        let mut it = DisplayIterator::new(
            snap,
            DisplayPropertySnapshot::default(),
            params,
            TextPos::ZERO,
        );
        let measurer = MonospaceMeasurer;
        let BuildRowOutcome::Row(r0) = display_line(&mut it, &measurer) else {
            panic!("r0");
        };
        let BuildRowOutcome::Row(r1) = display_line(&mut it, &measurer) else {
            panic!("r1");
        };
        assert!(r0.continued);
        assert_eq!(r0.plain_text(), "hello world ");
        assert!(r1.plain_text().starts_with("supercalifragi"));
    }

    #[test]
    fn ewoc_high_frequency_local_edit_hits_try_window_id_and_reuses_rows() {
        // 模拟类 Telega ewoc 聊天流：40 条消息，仅修改中间第 10 条节点，验证 try_window_id 复用上下未变行
        let make_chat = |msg10: &str| -> String {
            let mut s = String::new();
            for i in 0..40 {
                if i == 10 {
                    s.push_str(&format!("[user-{i:02}] {msg10}\n"));
                } else {
                    s.push_str(&format!("[user-{i:02}] hello message #{i}\n"));
                }
            }
            s
        };

        let s1 = make_chat("original text");
        let snap1 = SharedTextSnapshot::from_str(&s1, 1);
        let params = WindowLayoutParams {
            text_area_width: 640.0,
            text_area_height: 480.0, // 30 行可见（16px/行）
            line_wrap: LineWrapMode::Truncate,
            ..WindowLayoutParams::default()
        };
        let mut matrix = WindowDisplayMatrix::new(1);
        let measurer = MonospaceMeasurer;

        let dirty1 = BufferDirtyWindow {
            buffer_id: 1,
            modified_tick: 1,
            chars_modified_tick: 1,
            overlay_modified_tick: 0,
            beg_unchanged_chars: 0,
            end_unchanged_chars: 0,
            char_delta: 0,
            byte_delta: 0,
        };
        let rep1 = matrix.redisplay_window(
            &snap1,
            &DisplayPropertySnapshot::default(),
            &params,
            &dirty1,
            TextPos::ZERO,
            0,
            &measurer,
        );
        assert_eq!(rep1.fast_path, LayoutFastPath::FullWindow);
        assert_eq!(rep1.total_rows, 30);

        // 仅修改第 10 条消息（字符数增加 15）
        let s2 = make_chat("updated streaming reply!!");
        let snap2 = SharedTextSnapshot::from_str(&s2, 2);
        let beg_unchanged = s1.find("original text").unwrap();
        let tail_start_old = beg_unchanged + "original text".len();
        let end_unchanged = s1.len() - tail_start_old;
        let char_delta = (s2.chars().count() as isize) - (s1.chars().count() as isize);
        let byte_delta = (s2.len() as isize) - (s1.len() as isize);

        let dirty2 = BufferDirtyWindow {
            buffer_id: 1,
            modified_tick: 2,
            chars_modified_tick: 2,
            overlay_modified_tick: 0,
            beg_unchanged_chars: beg_unchanged,
            end_unchanged_chars: end_unchanged,
            char_delta,
            byte_delta,
        };
        let rep2 = matrix.redisplay_window(
            &snap2,
            &DisplayPropertySnapshot::default(),
            &params,
            &dirty2,
            TextPos::ZERO,
            0,
            &measurer,
        );
        assert_eq!(rep2.fast_path, LayoutFastPath::WindowIdPartialReuse);
        // 30 行中仅重排 1 行，复用 29 行！
        assert_eq!(rep2.rebuilt_rows, 1);
        assert_eq!(rep2.reused_rows, 29);
        assert!(matrix.current_rows[10].plain_text().contains("updated streaming reply!!"));
    }

    #[test]
    fn customize_widget_overlay_box_image_and_scene_ir_projection() {
        // 模拟 customize UI：button box + overlay before/after-string + align-to stretch + icon image
        let text = "Show Value  [ Apply ]\n";
        let snap = SharedTextSnapshot::from_str(text, 1);
        let mut button_style = ResolvedStyle::default();
        button_style.face_id = 7;
        button_style.bg = Color::rgb(0.85, 0.85, 0.9);
        button_style.box_border = Some(Color::rgb(0.3, 0.3, 0.4));
        button_style.box_line_width = 1.0;

        let props = DisplayPropertySnapshot {
            runs: Arc::from(vec![
                PropertyRun {
                    start_char: 0,
                    end_char: 1,
                    fontified: true,
                    style: None,
                    display: Some(DisplaySpec::Image {
                        image_id: ImageId::new(42),
                        width: 16.0,
                        height: 16.0,
                        ascent: 13.0,
                    }),
                    invisible_ellipsis: None,
                    line_prefix: None,
                    wrap_prefix: None,
                },
                PropertyRun {
                    start_char: 12,
                    end_char: 21,
                    fontified: true,
                    style: Some(button_style),
                    display: None,
                    invisible_ellipsis: None,
                    line_prefix: None,
                    wrap_prefix: None,
                },
            ]),
            overlays: Arc::from(vec![OverlayRecord {
                start_char: 12,
                end_char: 21,
                priority: 10,
                style: None,
                before_string: Some((Arc::from("▸ "), None)),
                after_string: Some((Arc::from(" ✓"), None)),
                invisible_ellipsis: None,
                display: None,
            }]),
            fontification_enabled: false,
        };

        let mut it = DisplayIterator::new(snap, props, WindowLayoutParams::default(), TextPos::ZERO);
        let BuildRowOutcome::Row(row) = display_line(&mut it, &MonospaceMeasurer) else {
            panic!("expected widget row");
        };
        let scene_row = row.to_row_scene_node(
            DisplayWindowId::new(1),
            0.0,
            0.0,
            640.0,
            Some(Rect::new(0.0, 0.0, 640.0, 480.0)),
            Color::WHITE,
        );
        assert_eq!(scene_row.primitives.images.len(), 1);
        assert_eq!(scene_row.primitives.images[0].image_id, ImageId::new(42));
        assert!(!scene_row.primitives.border_quads.is_empty());
        assert!(row.plain_text().contains("▸ [ Apply ] ✓"));
    }

    #[test]
    fn async_layout_pool_coalesces_burst_and_serves_geometry_mailbox_and_fontify() {
        let mailbox = GeometryMailbox::new();
        let pool = AsyncLayoutPool::spawn(mailbox.clone());

        // 1. 触发未着色区间，验证后台绝不阻塞而是发出 NeedLispEval::Fontify
        let unfontified_props = DisplayPropertySnapshot {
            runs: Arc::from(vec![PropertyRun {
                start_char: 0,
                end_char: 12,
                fontified: false,
                style: None,
                display: None,
                invisible_ellipsis: None,
                line_prefix: None,
                wrap_prefix: None,
            }]),
            overlays: Arc::from(vec![]),
            fontification_enabled: true,
        };
        let epoch1 = WindowGeometryEpoch {
            buffer_id: 9,
            modified_tick: 1,
            overlay_modified_tick: 0,
            window_geom_epoch: 1,
        };
        let job1 = WindowLayoutJob {
            window_id: 99,
            epoch: epoch1,
            text: SharedTextSnapshot::from_str("hello world\n", 1),
            props: unfontified_props,
            params: WindowLayoutParams::default(),
            dirty: BufferDirtyWindow {
                buffer_id: 9,
                modified_tick: 1,
                chars_modified_tick: 1,
                overlay_modified_tick: 0,
                beg_unchanged_chars: 0,
                end_unchanged_chars: 0,
                char_delta: 0,
                byte_delta: 0,
            },
            window_start: TextPos::ZERO,
            point_charpos: 0,
            outer_bounds: Rect::new(0.0, 0.0, 640.0, 480.0),
        };
        let urgent_rx = pool.query_or_dispatch_urgent(job1).unwrap_err();
        let res1 = urgent_rx.recv().unwrap();
        assert_eq!(
            res1.unwrap_err(),
            NeedLispEval::Fontify {
                window_id: 99,
                buffer_id: 9,
                charpos: 0,
                epoch: epoch1,
            }
        );

        // 2. 主线程着色后再次提权查询 -> 发布到 GeometryMailbox，二次查询直接 Epoch 命中纳秒返回
        let epoch2 = WindowGeometryEpoch {
            buffer_id: 9,
            modified_tick: 2,
            overlay_modified_tick: 0,
            window_geom_epoch: 1,
        };
        let job2 = WindowLayoutJob {
            window_id: 99,
            epoch: epoch2,
            text: SharedTextSnapshot::from_str("hello world\nline two\n", 2),
            props: DisplayPropertySnapshot::default(),
            params: WindowLayoutParams::default(),
            dirty: BufferDirtyWindow {
                buffer_id: 9,
                modified_tick: 2,
                chars_modified_tick: 2,
                overlay_modified_tick: 0,
                beg_unchanged_chars: 0,
                end_unchanged_chars: 0,
                char_delta: 0,
                byte_delta: 0,
            },
            window_start: TextPos::ZERO,
            point_charpos: 6,
            outer_bounds: Rect::new(0.0, 0.0, 640.0, 480.0),
        };
        let rx2 = pool.query_or_dispatch_urgent(job2.clone()).unwrap_err();
        let geom = rx2.recv().unwrap().expect("fontified layout succeeds");
        assert_eq!(geom.row_count, 3);
        assert!(geom.cursor.is_some());

        // 再次查询同一 Epoch -> 零等待直接 Ok(Arc<SealedWindowGeometry>)
        let cached = pool.query_or_dispatch_urgent(job2).expect("mailbox hit");
        assert_eq!(cached.window_end, geom.window_end);
    }
}
