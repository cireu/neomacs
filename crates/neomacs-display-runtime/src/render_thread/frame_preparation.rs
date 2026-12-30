//! Prepare immutable presentations without occupying the native event loop.
//!
//! The active scene stays available while a worker materializes the next one.
//! The result owns glyphs, damage, and continuity metadata from one revision.

use super::frame_compositor::{ReflowImprintsByWindow, ScrollAnchorsByWindow};
use crossbeam_channel::{Receiver, Sender, bounded, select};
use neomacs_display_protocol::scene_ir::{FrameScene, RowSceneReuseCache};
use neomacs_display_protocol::{FrameGlyphBuffer, SealedFramePresentation};
use std::sync::Arc;

pub(super) struct PreparedFrame {
    pub state: SealedFramePresentation,
    pub frame: FrameGlyphBuffer,
    /// `renderer-scene-ir` 开启时直接携带按行增量复用的不可变 `FrameScene`（零整帧 `materialize`）。
    pub scene: Option<Arc<FrameScene>>,
    /// 旧 `LayoutEngine` 路径由 `FrameDisplayState` 产出的行级脏区；
    /// 直出 `FrameScene` 路径留空，交由渲染线程在真正上屏时相对“上一实际渲染帧”精确差分。
    pub damage: Option<neomacs_renderer_wgpu::FrameRowDamage>,
    pub scroll: ScrollAnchorsByWindow,
    pub reflow: ReflowImprintsByWindow,
    pub received: neomacs_display_protocol::frame_time::EventTime,
}

impl PreparedFrame {
    /// Damage is relative to the producer's preceding presentation. If that
    /// presentation was skipped, conservatively rebuild every row instead of
    /// treating a delta against an unseen scene as a delta against the active one.
    pub(super) fn invalidate_row_reuse(&mut self) {
        if let Some(damage) = &mut self.damage {
            for window in damage.windows.values_mut() {
                for row in &mut window.rows {
                    row.damage = neomacs_display_protocol::glyph_matrix::RowDamage::New;
                }
            }
        }
    }

    pub(super) fn from_queued(queued: crate::thread_comm::QueuedPresentation) -> Self {
        let mut reuse = RowSceneReuseCache::new();
        Self::from_queued_with_reuse(queued, &mut reuse)
    }

    pub(super) fn from_queued_with_reuse(
        queued: crate::thread_comm::QueuedPresentation,
        row_reuse: &mut RowSceneReuseCache,
    ) -> Self {
        let t0 = neomacs_display_protocol::slow_frame_trace::is_enabled()
            .then(std::time::Instant::now);
        let pres = queued.state.presentation();
        let _prof_prep = neomacs_display_protocol::timeline_profiler::enter_span(
            neomacs_display_protocol::timeline_profiler::SpanCategory::Prepare,
            "prepare_frame_alloc",
            pres.get(),
        );
        let skipped = queued.skipped_predecessor;
        let dump_glyphs = super::frame_ingest::dump_frame_glyphs_mode().is_some();
        // Root Frame 与 Child Frame 统一构建不可变 `FrameScene`（供 15 节点 SceneGraph 单 Encoder 渲染）；
        // 仅当显式开启 `NEOMACS_DUMP_FRAME_GLYPHS` 调试日志时额外执行 `materialize()` 供文本 dump。
        let (prepared, scene_build_us) = Self::new_scene_ir_timed(
            queued.state,
            row_reuse,
            t0.is_some(),
            dump_glyphs,
        );
        if let Some(t0) = t0 {
            let now = std::time::Instant::now();
            let (scene_rows, scene_reused_rows) = prepared
                .scene
                .as_ref()
                .map(|s| (s.build_stats.total_rows, s.build_stats.reused_rows))
                .unwrap_or((0, 0));
            neomacs_display_protocol::slow_frame_trace::record_prepare(
                pres,
                neomacs_display_protocol::slow_frame_trace::PrepareFrameTiming {
                    prep_us: now.saturating_duration_since(t0).as_micros() as u64,
                    scene_build_us,
                    skipped_predecessor: skipped,
                    scene_rows,
                    scene_reused_rows,
                    started_at: Some(t0),
                    finished_at: Some(now),
                },
            );
        }
        prepared
    }

    fn new_scene_ir_timed(
        state: SealedFramePresentation,
        row_reuse: &mut RowSceneReuseCache,
        measure_build: bool,
        materialize_for_dump: bool,
    ) -> (Self, u64) {
        let received = neomacs_display_protocol::frame_time::observe_platform_now();
        let scroll = super::frame_compositor::continuity::scroll::anchors_by_window(&state);
        let reflow = super::frame_compositor::continuity::reflow::imprints_by_window(&state);
        let build_t0 = measure_build.then(std::time::Instant::now);
        let (scene, damage) = if let Some(prebuilt) = state.prebuilt_scene() {
            // 新一代 Scene IR 引擎直出不可变 `Arc<FrameScene>`：零翻译直通 GPU；
            // 行级脏区推迟到渲染线程在真正上屏时相对“上一已渲染帧”差分，防止合批丢帧吞掉 New/Shifted。
            (Arc::clone(prebuilt), None)
        } else {
            let damage = neomacs_renderer_wgpu::FrameRowDamage::from_display_state(&state);
            let scene = state.state().to_scene(row_reuse);
            (scene, Some(damage))
        };
        let scene_build_us = build_t0.map_or(0, |t| t.elapsed().as_micros() as u64);
        let frame = if materialize_for_dump {
            state.materialize()
        } else {
            state.state().materialize_metadata_only()
        };
        (
            Self {
                state,
                frame,
                scene: Some(scene),
                damage,
                scroll,
                reflow,
                received,
            },
            scene_build_us,
        )
    }

    pub(super) fn new(state: SealedFramePresentation) -> Self {
        let received = neomacs_display_protocol::frame_time::observe_platform_now();
        let scroll = super::frame_compositor::continuity::scroll::anchors_by_window(&state);
        let reflow = super::frame_compositor::continuity::reflow::imprints_by_window(&state);
        let damage = neomacs_renderer_wgpu::FrameRowDamage::from_display_state(&state);
        let frame = state.materialize();
        Self {
            state,
            frame,
            scene: None,
            damage: Some(damage),
            scroll,
            reflow,
            received,
        }
    }
}

pub(super) struct FramePreparation {
    ready: Receiver<PreparedFrame>,
    stop: Sender<()>,
}

impl FramePreparation {
    /// Two materialized results may wait for the native loop. Upstream, the
    /// mailbox retains only the latest pending revision of each logical frame.
    pub(super) fn spawn(
        incoming: crate::thread_comm::FrameReceiver,
        wake: impl Fn() + Send + 'static,
    ) -> std::io::Result<Self> {
        let (completed, ready) = bounded(2);
        let (stop, stopped) = bounded(1);
        std::thread::Builder::new()
            .name("neomacs-frame-prepare".into())
            .spawn(move || {
                neomacs_display_protocol::timeline_profiler::register_current_thread("frame-prepare");
                let mut row_reuse = RowSceneReuseCache::new();
                loop {
                    if stopped.try_recv().is_ok() {
                        break;
                    }
                    let state = match incoming.try_recv() {
                        Ok(state) => state,
                        Err(crossbeam_channel::TryRecvError::Disconnected) => break,
                        Err(crossbeam_channel::TryRecvError::Empty) => {
                            select! {
                                recv(stopped) -> _ => break,
                                recv(incoming.available()) -> _ => {},
                            }
                            continue;
                        }
                    };
                    let prepared = PreparedFrame::from_queued_with_reuse(state, &mut row_reuse);
                    select! {
                        recv(stopped) -> _ => break,
                        send(completed, prepared) -> sent => if sent.is_err() { break; },
                    }
                    wake();
                }
            })?;
        Ok(Self { ready, stop })
    }

    pub(super) fn ready(&self) -> impl Iterator<Item = PreparedFrame> + '_ {
        // A producer replenishing the queue must not keep one native-loop
        // poll running indefinitely. Each subsequent send wakes the loop.
        self.ready.try_iter().take(2)
    }
}

impl Drop for FramePreparation {
    fn drop(&mut self) {
        // Never join from the native event loop. The worker owns only immutable
        // data and exits after its current finite materialization, even if its
        // result queue is full or the evaluator still owns the input sender.
        let _ = self.stop.try_send(());
    }
}
