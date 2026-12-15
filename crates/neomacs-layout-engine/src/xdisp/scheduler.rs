//! Stage 5：Redisplay 异步布局 × 1-Shot 界定续体 × Timer/Process Filter 并发调度协同层。
//!
//! 将以下三大组件闭环整合：
//! 1. **Chunked B+ Rope $O(1)$ CoW 快照**（[`SharedTextSnapshot::from_buffer`]）：
//!    `redisplay` 拍取不可变文本快照耗时仅纳秒/微秒级，立即投递到 [`AsyncLayoutPool`] 后释放 Elisp 主线程；
//! 2. **Timer / Process Filter 并发插空执行**：
//!    在后台布局线程排版期间，Elisp 主线程可自由执行 Timer 回调与 Process Filter 流式写入（即便修改同一个 Buffer，
//!    也由 Rope CoW 与覆盖式帧 Mailbox 保证零锁、零撕裂、自动合帧）；
//! 3. **1-Shot 界定续体协作挂起（`neovm-call-with-prompt` / `neovm-suspend-to-prompt` / `neovm-call-in-continuation`）**：
//!    当 Elisp 几何查询未命中 [`GeometryMailbox`] Epoch 时，协程非破坏性挂起并把控制权交回调度器；
//!    调度器一边向 [`AsyncLayoutPool`] 提权派发 `UrgentQuery`，一边继续在 Elisp 线程派发就绪 Timer / Process Filter
//!    与非重入 `NeedLispEval::Fontify` 回调，几何就绪后立即精准恢复续体。

use std::sync::Arc;
use std::sync::mpsc::TryRecvError;
use std::time::{Duration, Instant};

use neomacs_display_protocol::types::Rect;
use neovm_core::buffer::Buffer;
use neovm_core::emacs_core::error::EvalError;
use neovm_core::emacs_core::eval::Context;
use neovm_core::emacs_core::value::Value;

use super::async_pool::{AsyncLayoutPool, AsyncLayoutStatsSnapshot, NeedLispEval, WindowLayoutJob};
use super::iterator::WindowLayoutParams;
use super::text_source::{DisplayPropertySnapshot, SharedTextSnapshot};
use super::window_matrix::{
    BufferDirtyWindow, GeometryMailbox, SealedWindowGeometry, WindowGeometryEpoch,
};

/// 协作式异步 Redisplay 调度器（持有 [`AsyncLayoutPool`] 与无锁 [`GeometryMailbox`]）。
pub struct AsyncRedisplayScheduler {
    pool: AsyncLayoutPool,
    mailbox: GeometryMailbox,
}

/// 一次协作式调度运行的实测统计（用于验收并发度、快照耗时、合帧率与行复用率）。
#[derive(Clone, Debug)]
pub struct CooperativeRunReport {
    pub final_value: Value,
    pub suspends_handled: usize,
    pub mailbox_hits: usize,
    pub urgent_queries_resolved: usize,
    pub events_run_during_layout: usize,
    pub fontify_callbacks_run: usize,
    pub snapshot_count: u64,
    pub snapshot_total_ns: u64,
    pub pool_stats: AsyncLayoutStatsSnapshot,
}

impl CooperativeRunReport {
    pub fn snapshot_avg_ns(&self) -> u64 {
        if self.snapshot_count == 0 {
            0
        } else {
            self.snapshot_total_ns / self.snapshot_count
        }
    }
}

impl AsyncRedisplayScheduler {
    pub fn new() -> Self {
        let mailbox = GeometryMailbox::new();
        let pool = AsyncLayoutPool::spawn(mailbox.clone());
        Self { pool, mailbox }
    }

    #[inline]
    pub fn pool(&self) -> &AsyncLayoutPool {
        &self.pool
    }

    #[inline]
    pub fn mailbox(&self) -> &GeometryMailbox {
        &self.mailbox
    }

    /// 构造单个活体 Buffer 窗口的不可变异步布局作业（`O(1)` 拍取 Chunked Rope CoW 快照）。
    #[allow(clippy::too_many_arguments)]
    pub fn build_buffer_window_job(
        buffer: &Buffer,
        window_id: u64,
        window_geom_epoch: u64,
        props: DisplayPropertySnapshot,
        params: WindowLayoutParams,
        window_start_char: usize,
        point_char: usize,
        outer_bounds: Rect,
        dirty: BufferDirtyWindow,
    ) -> (WindowLayoutJob, u64) {
        let t0 = Instant::now();
        let text = SharedTextSnapshot::from_buffer(buffer);
        let snap_ns = t0.elapsed().as_nanos() as u64;
        let window_start = text.text_pos_at_char(window_start_char);
        let epoch = WindowGeometryEpoch {
            buffer_id: buffer.id().0,
            modified_tick: buffer.modified_tick(),
            overlay_modified_tick: dirty.overlay_modified_tick,
            window_geom_epoch,
        };
        let job = WindowLayoutJob {
            window_id,
            epoch,
            text,
            props,
            params,
            dirty,
            window_start,
            point_charpos: point_char,
            outer_bounds,
        };
        (job, snap_ns)
    }

    /// 非阻塞提交活体 Buffer 异步布局作业，立即返回拍快照耗时（纳秒），不阻塞 Elisp 线程。
    #[allow(clippy::too_many_arguments)]
    pub fn submit_buffer_async(
        &self,
        buffer: &Buffer,
        window_id: u64,
        window_geom_epoch: u64,
        props: DisplayPropertySnapshot,
        params: WindowLayoutParams,
        window_start_char: usize,
        point_char: usize,
        outer_bounds: Rect,
        dirty: BufferDirtyWindow,
    ) -> (WindowGeometryEpoch, u64) {
        let (job, snap_ns) = Self::build_buffer_window_job(
            buffer,
            window_id,
            window_geom_epoch,
            props,
            params,
            window_start_char,
            point_char,
            outer_bounds,
            dirty,
        );
        let epoch = job.epoch;
        self.pool.submit_async(job);
        (epoch, snap_ns)
    }

    /// 协作式顶层驱动循环：
    /// 在 `prompt_tag` 下执行字节码协程 `entry_fn`；当协程因几何查询未命中而 `neovm-suspend-to-prompt` 时，
    /// 调度器非阻塞向 [`AsyncLayoutPool`] 提权派发，**并在等待后台计算期间持续运行 `on_concurrent_event`（Timer / Process Filter）**，
    /// 同时非重入排空 `NeedLispEval::Fontify`，最终将几何结果送回 1-shot 续体无缝恢复。
    #[allow(clippy::too_many_arguments)]
    pub fn drive_coroutine_with_concurrent_events<FJob, FEvent, FFontify>(
        &self,
        ctx: &mut Context,
        prompt_tag: Value,
        entry_fn: Value,
        resume_driver_fn: Value,
        resume_k_var: &str,
        resume_val_var: &str,
        mut build_query_job: FJob,
        mut on_concurrent_event: FEvent,
        mut on_fontify: FFontify,
    ) -> Result<CooperativeRunReport, EvalError>
    where
        FJob: FnMut(&mut Context, Value) -> (WindowLayoutJob, u64),
        FEvent: FnMut(&mut Context) -> usize,
        FFontify: FnMut(&mut Context, NeedLispEval),
    {
        ctx.set_variable("neovm--sched-tag", prompt_tag);
        ctx.set_variable("neovm--sched-entry", entry_fn);
        ctx.set_variable("neovm--sched-resume-fn", resume_driver_fn);

        let mut report = CooperativeRunReport {
            final_value: Value::NIL,
            suspends_handled: 0,
            mailbox_hits: 0,
            urgent_queries_resolved: 0,
            events_run_during_layout: 0,
            fontify_callbacks_run: 0,
            snapshot_count: 0,
            snapshot_total_ns: 0,
            pool_stats: AsyncLayoutStatsSnapshot::default(),
        };

        // 第一步：在 prompt 下启动字节码协程，捕获挂起为 (cons 'neovm--suspended (cons k payload))
        let mut step_val = ctx.eval_str(
            "(neovm-call-with-prompt neovm--sched-tag neovm--sched-entry (lambda (k req) (cons 'neovm--suspended (cons k req))))",
        )?;

        loop {
            let is_suspended = step_val.is_cons()
                && step_val.cons_car().as_bare_symbol_name() == Some("neovm--suspended");
            if !is_suspended {
                report.final_value = step_val;
                report.pool_stats = self.pool.stats();
                return Ok(report);
            }

            let pair = step_val.cons_cdr();
            let cont = pair.cons_car();
            let req = pair.cons_cdr();
            report.suspends_handled += 1;

            // 构建提权布局查询（先查 GeometryMailbox，未命中则异步提权）
            let geom: Arc<SealedWindowGeometry> = loop {
                let (job, snap_ns) = build_query_job(ctx, req);
                let fallback_epoch = job.epoch;
                report.snapshot_count += 1;
                report.snapshot_total_ns += snap_ns;

                match self.pool.query_or_dispatch_urgent(job) {
                    Ok(fresh) => {
                        report.mailbox_hits += 1;
                        break fresh;
                    }
                    Err(rx) => {
                        let resolved = loop {
                            // 排空后台发回的 NeedLispEval::Fontify（无锁、非重入）
                            for need in self.pool.drain_need_lisp() {
                                on_fontify(ctx, need);
                                report.fontify_callbacks_run += 1;
                            }
                            // 关键并发窗口：在后台布局线程计算期间，立即执行就绪 Timer / Process Filter！
                            let ran = on_concurrent_event(ctx);
                            report.events_run_during_layout += ran;

                            match rx.try_recv() {
                                Ok(res) => break res,
                                Err(TryRecvError::Empty) => {
                                    if ran == 0 {
                                        std::thread::sleep(Duration::from_micros(50));
                                    }
                                }
                                Err(TryRecvError::Disconnected) => {
                                    break Err(NeedLispEval::Fontify {
                                        window_id: 0,
                                        buffer_id: 0,
                                        charpos: 0,
                                        epoch: fallback_epoch,
                                    });
                                }
                            }
                        };
                        match resolved {
                            Ok(sealed) => {
                                report.urgent_queries_resolved += 1;
                                break Arc::new(sealed);
                            }
                            Err(need) => {
                                on_fontify(ctx, need);
                                report.fontify_callbacks_run += 1;
                            }
                        }
                    }
                }
            };

            // 以 1-based window-end 字符位置作为返回值，重新包裹在 prompt 下恢复 1-shot 续体
            let win_end_lisp = Value::fixnum((geom.window_end.charpos + 1) as i64);
            ctx.set_variable(resume_k_var, cont);
            ctx.set_variable(resume_val_var, win_end_lisp);
            step_val = ctx.eval_str(
                "(neovm-call-with-prompt neovm--sched-tag neovm--sched-resume-fn (lambda (k req) (cons 'neovm--suspended (cons k req))))",
            )?;
        }
    }
}

impl Default for AsyncRedisplayScheduler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xdisp::text_source::{PropertyRun, ResolvedStyle};
    use neovm_core::emacs_core::bytecode::value_api::TaggedValueBytecodeExt;
    use neovm_core::emacs_core::bytecode::{ByteCodeFunction, ByteCodeFunctionExt, Op, StackDepth};
    use neovm_core::emacs_core::intern::intern;
    use neovm_core::emacs_core::value::LambdaParams;

    fn make_bc(
        required: usize,
        ops: Vec<Op>,
        constants: Vec<Value>,
        max_stack: usize,
    ) -> Value {
        let mut bc = ByteCodeFunction::new(LambdaParams {
            required: (0..required)
                .map(|i| intern(&format!("sched-arg-{i}")))
                .collect(),
            optional: Vec::new(),
            rest: None,
        });
        bc.set_lexical(true);
        bc.set_arglist(Value::fixnum((required | (required << 8)) as i64));
        bc.set_ops(ops);
        bc.set_constants(constants.into());
        bc.set_max_stack(StackDepth::for_test(max_stack));
        bc.seal_hand_assembled_ops();
        Value::make_bytecode(bc)
    }

    fn dirty_from_buffer(
        buf: &Buffer,
        beg_unchanged_chars: usize,
        end_unchanged_chars: usize,
        char_delta: isize,
        byte_delta: isize,
    ) -> BufferDirtyWindow {
        let tick = buf.modified_tick();
        BufferDirtyWindow {
            buffer_id: buf.id().0,
            modified_tick: tick,
            chars_modified_tick: tick,
            overlay_modified_tick: 0,
            beg_unchanged_chars,
            end_unchanged_chars,
            char_delta,
            byte_delta,
        }
    }

    #[test]
    fn cow_snapshot_allows_process_filter_and_timers_during_active_layout() {
        let mut ctx =
            Context::new(neovm_core::emacs_core::eval_hook_installers::install_eval_hooks());
        let sched = AsyncRedisplayScheduler::new();

        // 初始化一个 4,000 行 (~220 KiB) 的流式聊天/ewoc 缓冲区
        let mut initial = String::with_capacity(240_000);
        for i in 0..4_000 {
            initial.push_str(&format!(
                "[msg-{i:04}] @alice: 你好 Neomacs 异步布局与 Rope CoW 并发测试\n"
            ));
        }
        {
            let buf = ctx.edit.buffers.current_buffer_mut().expect("current buffer");
            buf.insert(&initial);
        }

        let params = WindowLayoutParams {
            text_area_width: 720.0,
            text_area_height: 480.0,
            ..Default::default()
        };
        let bounds = Rect::new(0.0, 0.0, 720.0, 480.0);

        let mut total_snap_ns = 0u64;
        let mut timer_ticks = 0usize;
        let mut filter_writes = 0usize;
        let mut last_epoch = WindowGeometryEpoch {
            buffer_id: 0,
            modified_tick: 0,
            overlay_modified_tick: 0,
            window_geom_epoch: 1,
        };

        // 模拟 60 轮高频 ewoc / process-filter 到达 + redisplay 异步提交 + timer 并发触发
        for burst in 0..60 {
            let chunk = format!(
                "[stream-{burst:03}] @bob: 实时推送消息 payload-{burst} 并发写入\n"
            );
            let old_chars = {
                let buf = ctx.edit.buffers.current_buffer().expect("buf");
                buf.total_char_len().get()
            };
            // 1) Process Filter 直接通过 CoW 修改同一个活体 Buffer（尾部追加新消息）
            {
                let buf = ctx.edit.buffers.current_buffer_mut().expect("buf");
                let end = buf.point_max_emacs_byte_pos();
                buf.goto_emacs_byte_pos(end);
                buf.insert(&chunk);
                filter_writes += 1;
            }
            // 2) 触发一次非阻塞异步 redisplay 快照投递
            let (epoch, snap_ns) = {
                let buf = ctx.edit.buffers.current_buffer().expect("buf");
                let dirty = dirty_from_buffer(
                    buf,
                    if burst == 0 { 0 } else { old_chars },
                    0,
                    chunk.chars().count() as isize,
                    chunk.len() as isize,
                );
                sched.submit_buffer_async(
                    buf,
                    1,
                    1,
                    DisplayPropertySnapshot::default(),
                    params.clone(),
                    0,
                    0,
                    bounds,
                    dirty,
                )
            };
            last_epoch = epoch;
            total_snap_ns += snap_ns;

            // 3) 立即在 Elisp 线程并发运行 Timer 逻辑（不等待后台布局线程）
            let tick_res = ctx
                .eval_str(&format!("(+ {} 1)", timer_ticks))
                .expect("timer tick eval");
            timer_ticks = tick_res.as_fixnum().unwrap() as usize;
        }

        // 等待后台线程收敛到最新 Epoch
        let deadline = Instant::now() + Duration::from_secs(3);
        let final_geom = loop {
            if let Some(g) = sched.mailbox().get_if_fresh(1, last_epoch) {
                break g;
            }
            assert!(
                Instant::now() < deadline,
                "async layout pool must converge to latest epoch"
            );
            std::thread::sleep(Duration::from_millis(2));
        };

        let stats = sched.pool().stats();
        let avg_snap_us = (total_snap_ns as f64) / 60.0 / 1000.0;
        eprintln!(
            "[Stage5 CoW concurrency] 60 bursts: avg_snap={avg_snap_us:.2}us, filter_writes={filter_writes}, timer_ticks={timer_ticks}, submitted={}, coalesced={}, completed={}, rows_reused={}, window_id_hits={}",
            stats.jobs_submitted,
            stats.jobs_coalesced,
            stats.jobs_completed,
            stats.total_rows_reused,
            stats.window_id_fast_path_hits
        );

        assert_eq!(filter_writes, 60);
        assert_eq!(timer_ticks, 60);
        assert!(final_geom.row_count >= 25);
        assert!(
            avg_snap_us < 500.0,
            "O(1) Rope CoW snapshot must stay sub-millisecond, got {avg_snap_us:.2}us"
        );
        assert_eq!(stats.jobs_submitted, 60);
        assert!(stats.jobs_completed >= 1);
    }

    #[test]
    fn one_shot_continuation_suspends_on_layout_miss_and_runs_timers_and_filters_before_resume() {
        let mut ctx =
            Context::new(neovm_core::emacs_core::eval_hook_installers::install_eval_hooks());
        let sched = AsyncRedisplayScheduler::new();

        // 填充 2,500 行文本使后台布局工作真实可测
        let mut text = String::with_capacity(140_000);
        for i in 0..2_500 {
            text.push_str(&format!(
                "row-{i:04}: 中文与英文混合排版测试内容 abcdefghijklmnopqrstuvwxyz\n"
            ));
        }
        {
            let buf = ctx.edit.buffers.current_buffer_mut().expect("buf");
            buf.insert(&text);
        }

        ctx.set_variable("neovm--s5-dyn", Value::symbol("outer-env"));
        ctx.set_variable("neovm--s5-uwp", Value::fixnum(0));
        ctx.set_variable("neovm--s5-events", Value::fixnum(0));
        let tag = Value::make_prompt_tag(Value::symbol("layout-query"));

        let cleanup_bc = make_bc(
            0,
            vec![Op::VarRef(0), Op::Add1, Op::VarSet(0), Op::Return],
            vec![Value::symbol("neovm--s5-uwp")],
            4,
        );

        // 协程体：动态绑定 + unwind-protect + 挂起等待异步几何查询
        let coro_bc = make_bc(
            0,
            vec![
                Op::Constant(0), // 'in-coroutine
                Op::VarBind(1),  // neovm--s5-dyn
                Op::Constant(2), // cleanup_bc
                Op::UnwindProtectPop,
                Op::Constant(3), // 'neovm-suspend-to-prompt
                Op::Constant(4), // tag
                Op::Constant(5), // 'query-win-1
                Op::Call(2),     // -> 返回 window-end
                Op::VarRef(1),   // neovm--s5-dyn（必须恢复为 'in-coroutine）
                Op::List(2),
                Op::Unbind(2),
                Op::Return,
            ],
            vec![
                Value::symbol("in-coroutine"),
                Value::symbol("neovm--s5-dyn"),
                cleanup_bc,
                Value::symbol("neovm-suspend-to-prompt"),
                tag,
                Value::symbol("query-win-1"),
            ],
            8,
        );

        let send_thunk = make_bc(
            0,
            vec![Op::VarRef(0), Op::Return],
            vec![Value::symbol("neovm--s5-resume-val")],
            2,
        );
        let resume_driver = make_bc(
            0,
            vec![
                Op::Constant(0),
                Op::VarRef(1),
                Op::Constant(2),
                Op::Call(2),
                Op::Return,
            ],
            vec![
                Value::symbol("neovm-call-in-continuation"),
                Value::symbol("neovm--s5-resume-k"),
                send_thunk,
            ],
            6,
        );

        let params = WindowLayoutParams {
            text_area_width: 640.0,
            text_area_height: 480.0,
            ..Default::default()
        };
        let bounds = Rect::new(0.0, 0.0, 640.0, 480.0);
        let mut observed_outer_dyn_in_timer = false;
        let mut pending_events = 3usize;

        let report = sched
            .drive_coroutine_with_concurrent_events(
                &mut ctx,
                tag,
                coro_bc,
                resume_driver,
                "neovm--s5-resume-k",
                "neovm--s5-resume-val",
                |ctx, _req| {
                    let buf = ctx.edit.buffers.current_buffer().expect("buf");
                    let dirty = dirty_from_buffer(buf, 0, 0, 0, 0);
                    AsyncRedisplayScheduler::build_buffer_window_job(
                        buf,
                        7,
                        1,
                        DisplayPropertySnapshot::default(),
                        params.clone(),
                        0,
                        0,
                        bounds,
                        dirty,
                    )
                },
                |ctx| {
                    if pending_events == 0 {
                        return 0;
                    }
                    pending_events -= 1;
                    // 挂起期间运行的 Timer / Process Filter 必须看到外层动态绑定 'outer-env，且 uwp 尚未触发！
                    let cur_dyn = ctx.eval_str("neovm--s5-dyn").unwrap();
                    let cur_uwp = ctx.eval_str("neovm--s5-uwp").unwrap();
                    assert_eq!(cur_dyn, Value::symbol("outer-env"));
                    assert_eq!(cur_uwp, Value::fixnum(0));
                    observed_outer_dyn_in_timer = true;
                    // Process Filter 并发写入同一个 Buffer 尾部（CoW 绝不影响后台正在算的旧快照）
                    {
                        let buf = ctx.edit.buffers.current_buffer_mut().expect("buf");
                        let end = buf.point_max_emacs_byte_pos();
                        buf.goto_emacs_byte_pos(end);
                        buf.insert("[concurrent-process-filter-line]\n");
                    }
                    let _ = ctx.eval_str("(setq neovm--s5-events (1+ neovm--s5-events))");
                    1
                },
                |_ctx, _need| {},
            )
            .expect("cooperative suspend/resume must succeed");

        assert!(
            observed_outer_dyn_in_timer,
            "Timer/Process Filter must run while layout is in flight"
        );
        assert_eq!(report.suspends_handled, 1);
        assert_eq!(report.urgent_queries_resolved, 1);
        assert!(report.events_run_during_layout >= 1);
        assert_eq!(ctx.eval_str("neovm--s5-uwp").unwrap(), Value::fixnum(1));
        assert_eq!(
            ctx.eval_str("neovm--s5-dyn").unwrap(),
            Value::symbol("outer-env")
        );

        let win_end = report.final_value.cons_car().as_fixnum().unwrap();
        let inner_dyn = report.final_value.cons_cdr().cons_car();
        assert!(
            win_end > 500,
            "window-end should span ~30 visible rows, got {win_end}"
        );
        assert_eq!(inner_dyn, Value::symbol("in-coroutine"));
        eprintln!(
            "[Stage5 Cont+Layout] suspends={}, urgent_resolved={}, concurrent_events={}, avg_snap_ns={}, window_end={}",
            report.suspends_handled,
            report.urgent_queries_resolved,
            report.events_run_during_layout,
            report.snapshot_avg_ns(),
            win_end
        );
    }

    #[test]
    fn non_reentrant_fontify_callback_collaborates_without_deadlock() {
        let mut ctx =
            Context::new(neovm_core::emacs_core::eval_hook_installers::install_eval_hooks());
        let sched = AsyncRedisplayScheduler::new();

        {
            let buf = ctx.edit.buffers.current_buffer_mut().expect("buf");
            buf.insert("defun hello-world ()\n  (message \"fontified!\")\n");
        }
        let tag = Value::make_prompt_tag(Value::symbol("fontify-test"));
        let coro_bc = make_bc(
            0,
            vec![
                Op::Constant(0),
                Op::Constant(1),
                Op::Constant(2),
                Op::Call(2),
                Op::Return,
            ],
            vec![
                Value::symbol("neovm-suspend-to-prompt"),
                tag,
                Value::symbol("query-fontify"),
            ],
            6,
        );
        let send_thunk = make_bc(
            0,
            vec![Op::VarRef(0), Op::Return],
            vec![Value::symbol("neovm--f5-val")],
            2,
        );
        let resume_driver = make_bc(
            0,
            vec![
                Op::Constant(0),
                Op::VarRef(1),
                Op::Constant(2),
                Op::Call(2),
                Op::Return,
            ],
            vec![
                Value::symbol("neovm-call-in-continuation"),
                Value::symbol("neovm--f5-k"),
                send_thunk,
            ],
            6,
        );

        let params = WindowLayoutParams {
            text_area_width: 400.0,
            text_area_height: 200.0,
            ..Default::default()
        };
        let bounds = Rect::new(0.0, 0.0, 400.0, 200.0);
        let fontified_done = std::cell::Cell::new(false);

        let report = sched
            .drive_coroutine_with_concurrent_events(
                &mut ctx,
                tag,
                coro_bc,
                resume_driver,
                "neovm--f5-k",
                "neovm--f5-val",
                |ctx, _req| {
                    let buf = ctx.edit.buffers.current_buffer().expect("buf");
                    let done = fontified_done.get();
                    let runs = if !done {
                        vec![PropertyRun {
                            start_char: 0,
                            end_char: 100,
                            fontified: false,
                            style: None,
                            display: None,
                            invisible_ellipsis: None,
                            line_prefix: None,
                            wrap_prefix: None,
                        }]
                    } else {
                        vec![PropertyRun {
                            start_char: 0,
                            end_char: 5,
                            fontified: true,
                            style: Some(ResolvedStyle {
                                bold: true,
                                ..ResolvedStyle::default()
                            }),
                            display: None,
                            invisible_ellipsis: None,
                            line_prefix: None,
                            wrap_prefix: None,
                        }]
                    };
                    let props = DisplayPropertySnapshot {
                        runs: Arc::from(runs),
                        overlays: Arc::from(vec![]),
                        fontification_enabled: true,
                    };
                    let dirty = dirty_from_buffer(buf, 0, 0, 0, 0);
                    AsyncRedisplayScheduler::build_buffer_window_job(
                        buf,
                        9,
                        if done { 2 } else { 1 },
                        props,
                        params.clone(),
                        0,
                        0,
                        bounds,
                        dirty,
                    )
                },
                |_ctx| 0,
                |ctx, need| {
                    if let NeedLispEval::Fontify { .. } = need {
                        let _ = ctx.eval_str("(setq neovm--fontify-invoked t)");
                        fontified_done.set(true);
                    }
                },
            )
            .expect("non-reentrant fontify collaboration must succeed");

        assert!(fontified_done.get());
        assert_eq!(report.fontify_callbacks_run, 1);
        assert_eq!(report.urgent_queries_resolved, 1);
        assert_eq!(ctx.eval_str("neovm--fontify-invoked").unwrap(), Value::T);
        assert!(report.final_value.as_fixnum().unwrap() > 1);
    }
}
