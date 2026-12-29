//! 无 `winit` 的 Headless Scene IR 后端事件循环宿主。
//!
//! 负责：
//! 1. 向 `shared_monitors` 发布虚拟显示器快照，解除 evaluator 启动等待；
//! 2. 接收 `InitialWindowReceiver` 完成初始几何协商（如配置了 `NEOMACS_OFFSCREEN_SIZE` 则覆盖尺寸并回发 `WindowResize`）；
//! 3. 将 `FrameReceiver` 中的 `SealedFramePresentation` 零摊平转换为 `FrameScene`（Scene IR），
//!    交由具体的 `SceneIrBackend` 消费，并按配置落盘 PNG 与结构化 `.scene.json`；
//! 4. 正确应答同步 `RenderCommand`（`CaptureDisplayDebugState` 同步屏障、`PublishImageCacheUsage`、
//!    进程内内存 `ClipboardCommand`、`ResizeWindow` 确认等），防止 evaluator 阻塞；
//! 5. 在收到 `Shutdown` 或退出前先排空最后一帧待渲染的场景并落盘，确保短生命周期脚本（如 `--eval '... (redisplay t) (kill-emacs 0)'`）必出图。

use super::{SceneIrBackend, create_headless_scene_backend, write_frame_artifacts};
use crate::render_thread::{
    InitialWindowPreparation, InitialWindowReceiver, MonitorInfo, SharedImageRenderState,
    SharedMonitorInfo,
};
use crate::thread_comm::{
    AssetCommand, ClipboardCommand, ClipboardSelection, InputEvent, LifecycleCommand, RenderComms,
    RenderCommand, VideoSessionCommand, WindowCommand,
};
use crossbeam_channel::{Receiver, select};
use neomacs_display_protocol::scene_backend::SceneBackendConfig;
use neomacs_display_protocol::scene_ir::{FrameScene, RowSceneReuseCache};
use neomacs_display_protocol::{
    PresentedFrameDebugSnapshot, SelectionOwner, SelectionValue,
};
use neomacs_renderer_wgpu::{FrameRowDamage, ImageDecoder};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, thiserror::Error)]
pub enum SceneBackendHostError {
    #[error("scene backend startup failed: {0}")]
    Startup(String),
    #[error("scene backend render error: {0}")]
    Render(String),
}

struct HeadlessClipboard {
    clipboard: Option<String>,
    primary: Option<String>,
}

impl HeadlessClipboard {
    fn new() -> Self {
        Self {
            clipboard: None,
            primary: None,
        }
    }

    fn handle(&mut self, cmd: ClipboardCommand) {
        match cmd {
            ClipboardCommand::SetText {
                selection,
                text,
                reply,
                ..
            } => {
                match selection {
                    ClipboardSelection::Clipboard => self.clipboard = text,
                    ClipboardSelection::Primary => self.primary = text,
                }
                let _ = reply.send(Ok(()));
            }
            ClipboardCommand::GetText {
                selection, reply, ..
            } => {
                let stored = match selection {
                    ClipboardSelection::Clipboard => self.clipboard.clone(),
                    ClipboardSelection::Primary => self.primary.clone(),
                };
                let value = stored.map(SelectionValue::Decoded);
                let _ = reply.send(Ok(value));
            }
            ClipboardCommand::GetOwnership {
                selection, reply, ..
            } => {
                let owned = match selection {
                    ClipboardSelection::Clipboard => self.clipboard.is_some(),
                    ClipboardSelection::Primary => self.primary.is_some(),
                };
                let owner = if owned {
                    SelectionOwner::ThisProcess
                } else {
                    SelectionOwner::None
                };
                let _ = reply.send(Ok(owner));
            }
        }
    }
}

/// 在当前线程运行纯无头 Scene IR 消费循环（不创建 `winit::EventLoop` 或任何 OS 窗口）。
pub fn run_scene_backend_loop(
    config: &SceneBackendConfig,
    mut comms: RenderComms,
    startup_ready: InitialWindowReceiver,
    wake_rx: Receiver<()>,
    image_metadata: SharedImageRenderState,
    shared_monitors: SharedMonitorInfo,
) -> Result<(), SceneBackendHostError> {
    let scale = config.scale_factor.clamp(0.25, 8.0);
    let initial_monitor_w = config.width.max(64) as i32;
    let initial_monitor_h = config.height.max(64) as i32;

    // 1. 立即发布虚拟显示器快照，解除 evaluator 的 `prime_initial_monitor_snapshot` 等待。
    publish_virtual_monitor(&shared_monitors, initial_monitor_w, initial_monitor_h, scale);

    // 2. 等待 evaluator 发布初始帧准备结果（同时持续响应同步命令，避免死锁）。
    let mut clipboard = HeadlessClipboard::new();
    let mut deferred_commands = Vec::new();
    let mut shutdown_requested = false;
    let preparation = match wait_for_initial_window(
        &startup_ready,
        &comms,
        &wake_rx,
        &mut clipboard,
        &mut deferred_commands,
        &mut shutdown_requested,
    ) {
        Ok(Some(prep)) => prep,
        Ok(None) => return Ok(()),
        Err(err) => return Err(SceneBackendHostError::Startup(err)),
    };

    // 3. 决定逻辑画布尺寸：用户显式设置 NEOMACS_OFFSCREEN_SIZE 时优先锁定。
    let (mut logical_w, mut logical_h) = if config.explicit_size {
        (config.width.max(64), config.height.max(64))
    } else {
        (
            preparation.size.width.max(64),
            preparation.size.height.max(64),
        )
    };

    // 4. 构造 Scene IR 消费后端（WgpuOffscreen 或 SceneDump）。
    let image_decoder = comms.image_decoder.take().unwrap_or_else(ImageDecoder::new);
    let mut backend =
        create_headless_scene_backend(config, logical_w, logical_h, image_decoder)
            .map_err(SceneBackendHostError::Startup)?;

    // 5. 通知 evaluator 当前离屏画布的物理/逻辑几何与聚焦态。
    let mut primary_frame_id: u64 = 0;
    let _ = comms.input_tx.send(InputEvent::WindowResize {
        width: ((logical_w as f32) * scale).round().max(1.0) as u32,
        height: ((logical_h as f32) * scale).round().max(1.0) as u32,
        scale_factor: scale as f64,
        emacs_frame_id: primary_frame_id,
    });
    let _ = comms.input_tx.send(InputEvent::WindowFocus {
        focused: true,
        emacs_frame_id: primary_frame_id,
    });

    // 6. 正式主循环状态。
    let mut row_reuse = RowSceneReuseCache::new();
    let mut frame_index: u64 = 0;
    let mut last_scene: Option<Arc<FrameScene>> = None;
    let mut last_frame_buffers: HashMap<u64, neomacs_display_protocol::FrameGlyphBuffer> =
        HashMap::new();
    let mut pending_debug_captures: Vec<crossbeam_channel::Sender<Vec<PresentedFrameDebugSnapshot>>> =
        Vec::new();
    let mut exit_sent = false;

    // 先回放准备阶段暂存的命令。
    for cmd in deferred_commands {
        handle_runtime_command(
            cmd,
            backend.as_mut(),
            &comms,
            &image_metadata,
            &mut clipboard,
            &mut primary_frame_id,
            &mut logical_w,
            &mut logical_h,
            scale,
            &mut pending_debug_captures,
            &mut shutdown_requested,
        );
    }

    loop {
        // 先泵取后台图像解码完成事件，再排空所有待处理命令与帧。
        forward_pending_image_events(backend.as_mut(), &image_metadata, &comms);

        while let Ok(cmd) = comms.cmd_rx.try_recv() {
            handle_runtime_command(
                cmd,
                backend.as_mut(),
                &comms,
                &image_metadata,
                &mut clipboard,
                &mut primary_frame_id,
                &mut logical_w,
                &mut logical_h,
                scale.into(),
                &mut pending_debug_captures,
                &mut shutdown_requested,
            );
        }

        // 排空 frame_rx，将最新帧转换为 Scene IR 并渲染/落盘。
        drain_and_present_frames(
            config,
            backend.as_mut(),
            &comms,
            &mut row_reuse,
            scale,
            &mut frame_index,
            &mut last_scene,
            &mut last_frame_buffers,
        )?;

        // 所有待渲染帧已完成，立即应答排队中的同步调试快照请求（兼作同步屏障）。
        if !pending_debug_captures.is_empty() {
            let snapshots = build_debug_snapshots(
                &last_frame_buffers,
                primary_frame_id,
                logical_w,
                logical_h,
                scale.into(),
            );
            for reply in pending_debug_captures.drain(..) {
                let _ = reply.send(snapshots.clone());
            }
        }

        // 若设置了渲染满 N 帧自动退出，触发 WindowClose 请求 evaluator 干净退出。
        if !exit_sent
            && let Some(limit) = config.exit_after_frames
            && frame_index >= limit
        {
            exit_sent = true;
            tracing::info!(
                target: "neomacs::scene_backend",
                frame_index,
                limit,
                "Reached NEOMACS_OFFSCREEN_EXIT_AFTER_FRAMES, requesting clean exit"
            );
            let _ = comms.input_tx.send(InputEvent::WindowClose {
                emacs_frame_id: primary_frame_id,
            });
        }

        if shutdown_requested {
            // 退出前再次排空可能与 Shutdown 竞态到达的最后一帧，确保 `--eval '(redisplay t) (kill-emacs)'` 必出图。
            forward_pending_image_events(backend.as_mut(), &image_metadata, &comms);
            drain_and_present_frames(
                config,
                backend.as_mut(),
                &comms,
                &mut row_reuse,
                scale.into(),
                &mut frame_index,
                &mut last_scene,
                &mut last_frame_buffers,
            )?;
            break;
        }

        // 等待下一次帧提交、命令、唤醒或周期性资产泵取。
        let frame_avail = comms.frame_rx.available();
        let tick = crossbeam_channel::after(Duration::from_millis(16));
        select! {
            recv(frame_avail) -> res => {
                if res.is_err() {
                    shutdown_requested = true;
                }
            }
            recv(comms.cmd_rx) -> res => {
                match res {
                    Ok(cmd) => {
                        handle_runtime_command(
                            cmd,
                            backend.as_mut(),
                            &comms,
                            &image_metadata,
                            &mut clipboard,
                            &mut primary_frame_id,
                            &mut logical_w,
                            &mut logical_h,
                            scale.into(),
                            &mut pending_debug_captures,
                            &mut shutdown_requested,
                        );
                    }
                    Err(_) => {
                        shutdown_requested = true;
                    }
                }
            }
            recv(wake_rx) -> _ => {}
            recv(tick) -> _ => {}
        }
    }

    let _ = comms.input_tx.send(InputEvent::WindowClose {
        emacs_frame_id: primary_frame_id,
    });
    tracing::info!(
        target: "neomacs::scene_backend",
        backend = backend.name(),
        frames_rendered = frame_index,
        "Scene backend host loop exited cleanly"
    );
    Ok(())
}

fn publish_virtual_monitor(
    shared_monitors: &SharedMonitorInfo,
    width: i32,
    height: i32,
    scale: f32,
) {
    let (lock, cvar) = &**shared_monitors;
    let mut monitors = lock.lock().unwrap_or_else(|e| e.into_inner());
    // 按 96 DPI 推算合理的虚拟物理毫米尺寸，避免 `(display-mm-width)` 返回 0 或除零。
    let width_mm = ((width as f64) * 25.4 / 96.0).round().max(1.0) as i32;
    let height_mm = ((height as f64) * 25.4 / 96.0).round().max(1.0) as i32;
    monitors.clear();
    monitors.push(MonitorInfo {
        x: 0,
        y: 0,
        width,
        height,
        workarea: Some([0, 0, width, height]),
        scale: scale as f64,
        width_mm,
        height_mm,
        name: Some("neomacs-offscreen".to_string()),
    });
    cvar.notify_all();
}

fn wait_for_initial_window(
    startup_ready: &InitialWindowReceiver,
    comms: &RenderComms,
    wake_rx: &Receiver<()>,
    clipboard: &mut HeadlessClipboard,
    deferred_commands: &mut Vec<RenderCommand>,
    shutdown_requested: &mut bool,
) -> Result<Option<InitialWindowPreparation>, String> {
    let rx = startup_ready.as_receiver();
    loop {
        if let Ok(result) = rx.try_recv() {
            return result.map(Some);
        }
        select! {
            recv(rx) -> msg => {
                return match msg {
                    Ok(Ok(prep)) => Ok(Some(prep)),
                    Ok(Err(err)) => Err(err),
                    Err(_) => Ok(None),
                };
            }
            recv(comms.cmd_rx) -> msg => {
                match msg {
                    Ok(RenderCommand::Lifecycle(LifecycleCommand::Shutdown)) => {
                        *shutdown_requested = true;
                        return Ok(None);
                    }
                    Ok(RenderCommand::Clipboard(cmd)) => clipboard.handle(cmd),
                    Ok(RenderCommand::Asset(AssetCommand::PublishImageCacheUsage { ack })) => {
                        let _ = ack.send(());
                    }
                    Ok(RenderCommand::Asset(AssetCommand::CaptureDisplayDebugState { reply })) => {
                        let _ = reply.send(Vec::new());
                    }
                    Ok(RenderCommand::Window(WindowCommand::NsRunFilePanel { reply, .. })) => {
                        let _ = reply.send(None);
                    }
                    Ok(other) => deferred_commands.push(other),
                    Err(_) => {
                        *shutdown_requested = true;
                        return Ok(None);
                    }
                }
            }
            recv(wake_rx) -> _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_runtime_command(
    cmd: RenderCommand,
    backend: &mut dyn SceneIrBackend,
    comms: &RenderComms,
    image_metadata: &SharedImageRenderState,
    clipboard: &mut HeadlessClipboard,
    primary_frame_id: &mut u64,
    logical_w: &mut u32,
    logical_h: &mut u32,
    scale: f32,
    pending_debug_captures: &mut Vec<crossbeam_channel::Sender<Vec<PresentedFrameDebugSnapshot>>>,
    shutdown_requested: &mut bool,
) {
    match cmd {
        RenderCommand::Lifecycle(LifecycleCommand::Shutdown) => {
            *shutdown_requested = true;
        }
        RenderCommand::Clipboard(clip) => {
            clipboard.handle(clip);
        }
        RenderCommand::Asset(AssetCommand::CaptureDisplayDebugState { reply }) => {
            pending_debug_captures.push(reply);
        }
        RenderCommand::Asset(AssetCommand::Video(VideoSessionCommand::Diagnostics { reply })) => {
            let _ = reply.send(Err("video diagnostics unavailable in headless scene backend".into()));
        }
        RenderCommand::Asset(asset) => {
            backend.handle_asset_command(asset, image_metadata);
        }
        RenderCommand::Window(WindowCommand::AdoptPrimaryFrame { frame }) => {
            *primary_frame_id = frame.raw_id();
        }
        RenderCommand::Window(WindowCommand::SetWindowSize { width, height }) => {
            *logical_w = width.max(64);
            *logical_h = height.max(64);
            backend.resize(*logical_w, *logical_h, scale);
            let _ = comms.input_tx.send(InputEvent::WindowResize {
                width: ((*logical_w as f32) * scale).round().max(1.0) as u32,
                height: ((*logical_h as f32) * scale).round().max(1.0) as u32,
                scale_factor: scale as f64,
                emacs_frame_id: *primary_frame_id,
            });
        }
        RenderCommand::Window(WindowCommand::ResizeWindow {
            frame,
            width,
            height,
            resize_request_id,
            ..
        }) => {
            let target_id = if frame.raw_id() == 0 {
                *primary_frame_id
            } else {
                frame.raw_id()
            };
            *logical_w = width.max(64);
            *logical_h = height.max(64);
            backend.resize(*logical_w, *logical_h, scale);
            let _ = comms.input_tx.send(InputEvent::WindowResize {
                width: ((*logical_w as f32) * scale).round().max(1.0) as u32,
                height: ((*logical_h as f32) * scale).round().max(1.0) as u32,
                scale_factor: scale as f64,
                emacs_frame_id: target_id,
            });
            if let Some(request_id) = resize_request_id {
                let _ = comms
                    .input_tx
                    .send(InputEvent::WindowResizeRequestCompleted {
                        request_id,
                        emacs_frame_id: target_id,
                    });
            }
        }
        RenderCommand::Window(WindowCommand::NsRunFilePanel { reply, .. }) => {
            let _ = reply.send(None);
        }
        _ => {}
    }
}

fn forward_pending_image_events(
    backend: &mut dyn SceneIrBackend,
    image_metadata: &SharedImageRenderState,
    comms: &RenderComms,
) {
    let events = backend.process_pending_assets(image_metadata);
    for event in events {
        let _ = comms.input_tx.send(InputEvent::ImageStateChanged { event });
    }
}

#[allow(clippy::too_many_arguments)]
fn drain_and_present_frames(
    config: &SceneBackendConfig,
    backend: &mut dyn SceneIrBackend,
    comms: &RenderComms,
    row_reuse: &mut RowSceneReuseCache,
    scale: f32,
    frame_index: &mut u64,
    last_scene: &mut Option<Arc<FrameScene>>,
    last_frame_buffers: &mut HashMap<u64, neomacs_display_protocol::FrameGlyphBuffer>,
) -> Result<(), SceneBackendHostError> {
    let mut batch = Vec::new();
    while let Ok(queued) = comms.frame_rx.try_recv() {
        batch.push(queued);
    }
    if batch.is_empty() {
        return Ok(());
    }

    // 只呈现根帧（顶层 Frame），子帧后续可扩展到 Scene IR 子树合成。
    for queued in batch {
        let is_root = queued.state.state().frame_placement.parent().is_none();
        if !is_root {
            continue;
        }
        let state = queued.state;
        let (scene, damage) = if let Some(prebuilt) = state.prebuilt_scene() {
            (Arc::clone(prebuilt), FrameRowDamage::from_scene(prebuilt))
        } else {
            let damage = FrameRowDamage::from_display_state(&state);
            let scene = state.state().to_scene(row_reuse);
            (scene, damage)
        };
        let meta_buf = state.state().materialize_metadata_only();

        let summary = backend
            .present_scene(&scene, true, Some(&damage))
            .map_err(SceneBackendHostError::Render)?;

        *frame_index = frame_index.saturating_add(1);
        last_frame_buffers.insert(scene.frame_id.get(), meta_buf);
        *last_scene = Some(Arc::clone(&scene));

        let paths = config
            .output
            .resolve_paths(*frame_index, backend.supports_png(), config.export_json);
        if paths.png.is_some() || paths.json.is_some() {
            write_frame_artifacts(backend, &scene, *frame_index, scale, &paths)
                .map_err(SceneBackendHostError::Render)?;
        }

        tracing::info!(
            target: "neomacs::scene_backend",
            backend = backend.name(),
            frame_index = *frame_index,
            pres = scene.presentation_id.get(),
            total_rows = summary.total_rows,
            compiled_rows = summary.compiled_rows,
            cached_rows = summary.cached_rows,
            png = ?paths.png,
            json = ?paths.json,
            "Scene IR frame presented"
        );
    }

    Ok(())
}

fn build_debug_snapshots(
    frames: &HashMap<u64, neomacs_display_protocol::FrameGlyphBuffer>,
    primary_frame_id: u64,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
) -> Vec<PresentedFrameDebugSnapshot> {
    let pw = ((logical_w as f32) * scale).round().max(1.0) as u32;
    let ph = ((logical_h as f32) * scale).round().max(1.0) as u32;
    let mut snapshots: Vec<_> = frames
        .iter()
        .map(|(&frame_id, buf)| {
            PresentedFrameDebugSnapshot::from_frame_buffer(
                frame_id,
                frame_id == primary_frame_id || primary_frame_id == 0,
                buf,
                None,
                scale.into(),
                [pw, ph],
                true,
                false,
            )
        })
        .collect();
    snapshots.sort_by_key(|s| (!s.is_primary, s.frame_id));
    snapshots
}
