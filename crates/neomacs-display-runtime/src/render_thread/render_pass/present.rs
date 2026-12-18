//! Handing one drawn frame to the platform, and publishing what it says about
//! the screen.
//!
//! Owns: the entry point the frame coordinator calls, the pre-present pacing
//! notification, the `queue().present` itself, the debug surface readbacks,
//! the child-frame lifecycle tracing around the present, and the one place the
//! interaction projection becomes visible.
//!
//! Must not: draw. Everything here runs after the draw order has either
//! produced a [`RenderedFrameSurface`] or given up with a typed failure, and
//! the split is load-bearing: the projection is published *after submission*,
//! never for a render attempt abandoned by an early return. Queue submission
//! is not proof of display. Input deliberately uses the latest submitted
//! projection without waiting for optional compositor confirmation.

use super::{RenderApp, RenderedFrameSurface};
use crate::render_thread::frame_sched::{DemandReasonSet, SubmissionResult};
use crate::render_thread::{frame_stats, surface_readback};

impl RenderApp {
    /// Render and present one top-level frame window, preserving the precise
    /// outcome for the frame coordinator.
    ///
    /// `compositor_only_hint` is set when the frame coordinator's plan is
    /// compositor-only; it enables the retained-static fast path (blit the
    /// retained scene, sample dynamic cursor/post state) when the scene is
    /// eligible, skipping the glyph pipeline.
    pub(in crate::render_thread) fn render_frame_window_hinted(
        &mut self,
        emacs_frame_id: u64,
        compositor_only_hint: bool,
        frame_reasons: DemandReasonSet,
    ) -> SubmissionResult {
        self.render_frame_window_impl(emacs_frame_id, compositor_only_hint, frame_reasons)
    }

    fn render_frame_window_impl(
        &mut self,
        emacs_frame_id: u64,
        compositor_only_hint: bool,
        frame_reasons: DemandReasonSet,
    ) -> SubmissionResult {
        if self.lifecycle_flags.is_shutting_down() {
            neomacs_display_protocol::slow_frame_trace::flush_summary();
            neomacs_display_protocol::timeline_profiler::shutdown_and_export();
            return SubmissionResult::Skipped;
        }
        let _prof_render = neomacs_display_protocol::timeline_profiler::enter_span(
            neomacs_display_protocol::timeline_profiler::SpanCategory::Render,
            "render_frame_alloc",
            0,
        );
        self.prepare_frame_state_for_render();
        self.refresh_frame_opacity();

        let bg_gradient = if self.effects.bg_gradient.enabled {
            Some((
                self.effects.bg_gradient.top,
                self.effects.bg_gradient.bottom,
            ))
        } else {
            None
        };

        let is_primary_frame = self.frame_windows.is_primary_frame_id(emacs_frame_id);
        let Some(renderer) = self.renderer.as_mut() else {
            return SubmissionResult::Timeout;
        };
        let Some(window_state) = self.frame_windows.get_mut(emacs_frame_id) else {
            return SubmissionResult::Timeout;
        };
        if window_state.render.native_resize_withheld() {
            // The surface is already at the new size, but the retained scene
            // was laid out for a different extent. Nothing drawn from it can
            // be a correct presentation; the evaluator's relaid presentation
            // is the producer of the next presentable demand, so consume any
            // competing demand (effects, expose) without presenting.
            //
            // GNU queues the native size in the GTK ConfigureNotify handler
            // (gtkutil.c:1159, delay=true; SET_FRAME_GARBAGED follows) and
            // applies it at the next redisplay (dispnew.c:6694-6742), so it
            // never draws the old layout on the resized surface.
            return SubmissionResult::AwaitingContent;
        }
        window_state.synchronize_window_chrome_and_publish(&self.comms, emacs_frame_id);
        #[cfg(feature = "video")]
        renderer.begin_video_surface_render();
        window_state
            .render
            .compositor
            .transitions
            .apply_policy(self.transition_policy);

        let slow_trace_on = neomacs_display_protocol::slow_frame_trace::is_enabled();
        let render_t0 = slow_trace_on.then(std::time::Instant::now);
        let rendered = super::render_frame_window_contents_to_surface(
            renderer,
            window_state,
            bg_gradient,
            &self.child_frame_style,
            self.scroll_indicators_enabled,
            &self.toolbar,
            self.extra_line_spacing,
            self.extra_letter_spacing,
            compositor_only_hint,
            frame_reasons,
            &self.render_policy,
            &mut self.device_lost,
        );
        let render_wall_us = render_t0.map_or(0, |t0| t0.elapsed().as_micros() as u64);
        // A lost device abandons this frame. The same event-loop turn's
        // about_to_wait observes the latch and rebuilds the GPU stack.
        if renderer.take_frame_device_lost() {
            self.device_lost.mark_lost_now();
            #[cfg(feature = "video")]
            renderer.cancel_video_surface_render();
            return SubmissionResult::SurfaceLost;
        }
        let RenderedFrameSurface {
            output,
            frame,
            projection,
            last_presented_frame,
            pass_timing,
        } = match rendered {
            Ok(rendered) => rendered,
            Err(failure) => {
                #[cfg(feature = "video")]
                renderer.cancel_video_surface_render();
                if matches!(
                    failure,
                    super::surface::FrameRenderFailure::SurfaceOutdated
                        | super::surface::FrameRenderFailure::SurfaceLost
                ) && !self.device_lost.is_latched()
                {
                    let mut reconfigured = false;
                    let mut consecutive_outdated = 0u32;
                    if let (Some(gpu), Some(ws)) =
                        (self.gpu.as_ref(), self.frame_windows.get_mut(emacs_frame_id))
                        && let crate::render_thread::frame_windows::FrameLifecycle::Active {
                            native,
                            ..
                        } = &mut ws.lifecycle
                    {
                        reconfigured =
                            native.reconfigure_surface_after_loss(&gpu.device, &gpu.instance);
                        if matches!(failure, super::surface::FrameRenderFailure::SurfaceOutdated) {
                            native.consecutive_surface_outdated =
                                native.consecutive_surface_outdated.saturating_add(1);
                            consecutive_outdated = native.consecutive_surface_outdated;
                        }
                    }
                    if matches!(failure, super::surface::FrameRenderFailure::SurfaceOutdated) {
                        return super::surface::outdated_submission_result(
                            reconfigured,
                            consecutive_outdated,
                        );
                    }
                    if !reconfigured {
                        return SubmissionResult::Timeout;
                    }
                }
                return failure.submission_result();
            }
        };
        if is_primary_frame {
            let (w, h) = self
                .frame_windows
                .get(emacs_frame_id)
                .map(|ws| ws.native_size())
                .unwrap_or((0, 0));
            surface_readback::maybe_log_first_frame_surface_readback(
                &mut self.debug_first_frame_readback_pending,
                &output.texture,
                renderer,
                &frame,
                w,
                h,
            );
            surface_readback::maybe_log_debug_surface_readback(
                &mut self.debug_surface_readback_frames_remaining,
                &output.texture,
                renderer,
                &frame,
                w,
                h,
            );
        }
        let (child_frame_ids, removed_child_frame_ids) = self
            .frame_windows
            .get_mut(emacs_frame_id)
            .map(|window_state| {
                if let crate::render_thread::frame_windows::FrameLifecycle::Active {
                    native, ..
                } = &mut window_state.lifecycle
                {
                    native.consecutive_surface_outdated = 0;
                }
                let child_frame_ids = window_state
                    .render
                    .compositor
                    .child_frames
                    .sorted_for_rendering()
                    .to_vec();
                let removed_child_frame_ids = std::mem::take(
                    &mut window_state
                        .render
                        .compositor
                        .pending_child_frame_removals_to_present,
                );
                (child_frame_ids, removed_child_frame_ids)
            })
            .unwrap_or_default();
        if !child_frame_ids.is_empty() || !removed_child_frame_ids.is_empty() {
            tracing::debug!(
                parent_frame_id = emacs_frame_id,
                child_frame_ids = ?child_frame_ids,
                removed_child_frame_ids = ?removed_child_frame_ids,
                "child_frame_lifecycle: present_begin"
            );
        }
        // Let winit arm platform pacing (the Wayland surface frame
        // callback) for the upcoming present; a no-op elsewhere.
        if let Some(window_state) = self.frame_windows.get(emacs_frame_id)
            && let Some(window) = window_state.window()
        {
            let (width, height) = window_state.content_size();
            let logical_size = crate::render_thread::state::emacs_pixels_from_window_size(
                width,
                height,
                window_state.scale_factor(),
            );
            self.presentation_observer.before_present(
                window.as_ref(),
                renderer.device(),
                &window_state
                    .lifecycle
                    .native()
                    .expect("live window")
                    .surface,
                window_state
                    .lifecycle
                    .native()
                    .expect("live window")
                    .surface_generation,
                emacs_frame_id,
                frame.presentation_id,
                logical_size,
                window_state.scale_factor(),
                window_state.render.compositor.input_scroll.staged_tokens(),
            );
            window.pre_present_notify();
        }
        let present_t0 = slow_trace_on.then(std::time::Instant::now);
        renderer.queue().present(output);
        let present_finished = present_t0.map(|_| std::time::Instant::now());
        let present_us = match (present_t0, present_finished) {
            (Some(t0), Some(t1)) => t1.saturating_duration_since(t0).as_micros() as u64,
            _ => 0,
        };
        let suppress_log = super::scene_debug::is_debug_decay_only(frame_reasons);
        if slow_trace_on {
            if !suppress_log
                && let Some(window_state) = self.frame_windows.get_mut(emacs_frame_id)
            {
                window_state
                    .render
                    .overlays
                    .scene_debug
                    .set_last_present_us(present_us);
            }
            let mode = match last_presented_frame.render_path {
                neomacs_display_protocol::PresentedRenderPath::RetainedStatic => "retained-static",
                neomacs_display_protocol::PresentedRenderPath::RetainedScroll => "retained-scroll",
                _ if pass_timing.used_scene_ir => "scene-ir",
                _ => "legacy",
            };
            let render_us = render_wall_us.saturating_sub(pass_timing.debug_overlay_us);
            neomacs_display_protocol::slow_frame_trace::record_render(
                frame.presentation_id,
                neomacs_display_protocol::slow_frame_trace::RenderFrameTiming {
                    mode,
                    render_us,
                    acquire_us: pass_timing.acquire_us,
                    compile_us: pass_timing.compile_us,
                    pack_upload_us: pass_timing.pack_upload_us,
                    encode_submit_us: pass_timing.encode_submit_us,
                    chrome_us: pass_timing.chrome_us,
                    debug_overlay_us: pass_timing.debug_overlay_us,
                    atlas_misses: pass_timing.atlas_misses,
                    atlas_raster_us: pass_timing.atlas_raster_us,
                    atlas_upload_us: pass_timing.atlas_upload_us,
                    atlas_upload_calls: pass_timing.atlas_upload_calls,
                    draw_calls: pass_timing.draw_calls,
                    scene_compiled_rows: pass_timing.scene_compiled_rows,
                    scene_cached_rows: pass_timing.scene_cached_rows,
                    present_us,
                    reasons: super::scene_debug::format_reasons(frame_reasons),
                    render_started_at: render_t0,
                    present_finished_at: present_finished,
                    suppress_log,
                },
            );
        }
        // This projection describes the frame just handed to the compositor.
        // Keep input publication at submission; native confirmation is separate.
        if let Some(window_state) = self.frame_windows.get_mut(emacs_frame_id) {
            window_state.render.presented_frame_seq = last_presented_frame.frame_seq;
            window_state.render.last_presented_frame = Some(last_presented_frame);
            window_state.render.publish_submitted_projection(projection);
        }
        #[cfg(feature = "video")]
        renderer.finish_submitted_video_surface();
        frame_stats::note_submission(neomacs_display_protocol::frame_time::observe_platform_now());

        if !child_frame_ids.is_empty() || !removed_child_frame_ids.is_empty() {
            tracing::debug!(
                parent_frame_id = emacs_frame_id,
                child_frame_ids = ?child_frame_ids,
                removed_child_frame_ids = ?removed_child_frame_ids,
                "child_frame_lifecycle: present_done"
            );
        }
        SubmissionResult::Submitted
    }
}
