//! Phase C3 / Stage D3 端到端集成测试：
//! 验证跨线程后台增量算子（`MvComputePool` / `MainLoopWakeNotifier` / `IncrementalWaitMailbox`）
//! 与 `wait_reading_process_output` CML 优先级仲裁（P4 `IncrementalHostEffect` / P5 `IncrementalViewReady`）
//! 的完整闭环：
//! 1. 后台线程投递 `NeedHostEffect` / `ViewReady` 经原生 OS Poller 唤醒休眠中的 `(read-event)`，
//!    并在真正的 Lisp 安全点按 P4 -> P5 顺序执行；
//! 2. 键盘输入（P3）严格抢占 P4/P5 增量通知，永不饿死交互且不丢失待处理通知；
//! 3. `accept-process-output`（`redisplay = false`）严格不触发也不吞掉待处理增量通知；
//! 4. 真实 Rayon `MvComputePool` 后台作业完成后经 `view_ready_notifier` 零粘合唤醒主循环。

use neovm_core::emacs_core::Value;
use neovm_core::emacs_core::eval::keyboard::{InputEvent, KeyEvent};
use neovm_core::host_input::HostInputPublisher;
use neovm_edit::buffer::position::{EmacsBytePos, EmacsByteRange};
use neovm_edit::mv::HostEffectReq;
use neovm_edit::mv_pool::MvComputePool;
use neovm_eval::host_effect::wake::IncrementalHostNotice;
use neovm_system::emacs_core::wait::{WaitContextExt, WaitRequest};
use neovm_value::tagged::gc::{EPOCH_INACTIVE, ParticipantRole, ReclaimRegistry};
use neovm_value::value::buffer_vocab::BufferId;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn wait_until_main_inactive(reg: &ReclaimRegistry, timeout: Duration, label: &str) {
    let deadline = Instant::now() + timeout;
    loop {
        if reg
            .participant_epochs_snapshot()
            .iter()
            .any(|&(role, epoch)| role == ParticipantRole::Main && epoch == EPOCH_INACTIVE)
        {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "等待 Main 进入 EPOCH_INACTIVE ({label}) 超时 ({timeout:?}); snapshot={:?}",
            reg.participant_epochs_snapshot()
        );
        thread::yield_now();
    }
}

#[test]
fn incremental_host_effect_and_view_ready_wake_sleeping_read_event() {
    let mut ctx = neovm_core::emacs_core::eval_hook_installers::new_context();
    let publisher = HostInputPublisher::install(&mut ctx);
    let reg = Arc::clone(ctx.tagged_heap().reclaim_registry());
    let mailbox = Arc::clone(ctx.processes().incremental_mailbox());

    let buf_id = BufferId(42);
    let req = HostEffectReq::NeedFontify(EmacsByteRange::new(
        EmacsBytePos::new(16),
        EmacsBytePos::new(64),
    ));

    let seen = Arc::new((Mutex::new(Vec::<IncrementalHostNotice>::new()), Condvar::new()));
    let seen_handler = Arc::clone(&seen);
    ctx.processes_mut()
        .set_incremental_notice_handler(Some(Box::new(move |ctx, notice| {
            // 在真正的 Lisp 安全点执行 Elisp 副作用，验证 `&mut Context` 可安全求值。
            if matches!(notice, IncrementalHostNotice::NeedHostEffect { .. }) {
                ctx.eval_str("(setq c3-host-effect-ran t)")
                    .expect("eval c3-host-effect-ran in safe point");
            }
            let (lock, cv) = &*seen_handler;
            let mut log = lock.lock().unwrap();
            log.push(notice);
            cv.notify_all();
            Ok(matches!(notice, IncrementalHostNotice::ViewReady { .. }))
        })));

    struct ReleaseKeyOnDrop(HostInputPublisher);
    impl Drop for ReleaseKeyOnDrop {
        fn drop(&mut self) {
            let _ = self.0.send(InputEvent::key_press(KeyEvent::char('q')));
        }
    }

    let seen_bg = Arc::clone(&seen);
    let mailbox_bg = Arc::clone(&mailbox);
    let worker = thread::spawn(move || {
        let _release = ReleaseKeyOnDrop(publisher);
        // 等待 Main 真正进入 `(read-event)` 的阻塞 OS wait。
        wait_until_main_inactive(&reg, Duration::from_secs(3), "read-event-incremental");

        // 同时投递 P4 NeedHostEffect 与 P5 ViewReady（经 view_ready_notifier）。
        mailbox_bg.push_host_effect(buf_id, req);
        mailbox_bg.view_ready_notifier(buf_id).wake();

        // 必须在极短时间内（非轮询超时）由主循环唤醒并处理完两条通知，然后才发送 'q' 结束 read-event。
        let (lock, cv) = &*seen_bg;
        let guard = lock.lock().unwrap();
        let (guard, timeout) = cv
            .wait_timeout_while(guard, Duration::from_secs(3), |log| log.len() < 2)
            .unwrap();
        assert!(
            !timeout.timed_out(),
            "后台增量通知未能在 3s 内唤醒休眠中的 (read-event)，已收到={:?}",
            *guard
        );
    });

    let ev = ctx
        .eval_str("(read-event)")
        .expect("read-event must succeed");
    worker.join().unwrap();

    assert_eq!(ev, Value::fixnum('q' as i64));
    assert_eq!(
        ctx.eval_str("c3-host-effect-ran").unwrap(),
        Value::T,
        "P4 NeedHostEffect 应在 Lisp 安全点完成 Elisp 求值"
    );
    let log = seen.0.lock().unwrap();
    assert_eq!(
        *log,
        vec![
            IncrementalHostNotice::NeedHostEffect {
                buffer_id: buf_id,
                req,
            },
            IncrementalHostNotice::ViewReady { buffer_id: buf_id },
        ],
        "同轮应严格按 P4 IncrementalHostEffect -> P5 IncrementalViewReady 顺序服务"
    );
    assert!(!mailbox.has_pending_host_effect());
    assert!(!mailbox.has_pending_view_ready());
}

#[test]
fn keyboard_input_strictly_preempts_pending_incremental_notices() {
    let mut ctx = neovm_core::emacs_core::eval_hook_installers::new_context();
    let mailbox = Arc::clone(ctx.processes().incremental_mailbox());

    let buf_id = BufferId(77);
    let req = HostEffectReq::NeedEvalDisplay(EmacsByteRange::new(
        EmacsBytePos::new(0),
        EmacsBytePos::new(32),
    ));
    let called = Arc::new(AtomicBool::new(false));
    let called_h = Arc::clone(&called);
    ctx.processes_mut()
        .set_incremental_notice_handler(Some(Box::new(move |_ctx, _notice| {
            called_h.store(true, Ordering::Release);
            Ok(false)
        })));

    // 同时存在待处理 P4/P5 增量通知与待读键盘事件。
    mailbox.push_host_effect(buf_id, req);
    mailbox.push_view_ready(buf_id);
    ctx.push_unread_command_event(Value::fixnum('k' as i64));

    let ev = ctx
        .eval_str("(read-event)")
        .expect("read-event must return queued key");
    assert_eq!(ev, Value::fixnum('k' as i64));
    assert!(
        !called.load(Ordering::Acquire),
        "P3 键盘输入必须严格抢占 P4/P5 增量通知，绝不可饿死键盘"
    );
    assert!(
        mailbox.has_pending_host_effect() && mailbox.has_pending_view_ready(),
        "键盘抢占后未服务的增量通知必须完整保留在信箱中，不可丢失"
    );
}

#[test]
fn accept_process_output_preserves_incremental_notices_without_servicing() {
    let mut ctx = neovm_core::emacs_core::eval_hook_installers::new_context();
    let mailbox = Arc::clone(ctx.processes().incremental_mailbox());

    let buf_id = BufferId(88);
    let req = HostEffectReq::NeedFontify(EmacsByteRange::new(
        EmacsBytePos::new(0),
        EmacsBytePos::new(64),
    ));
    let seen = Arc::new(Mutex::new(Vec::<IncrementalHostNotice>::new()));
    let seen_h = Arc::clone(&seen);
    ctx.processes_mut()
        .set_incremental_notice_handler(Some(Box::new(move |_ctx, notice| {
            seen_h.lock().unwrap().push(notice);
            Ok(false)
        })));

    mailbox.push_host_effect(buf_id, req);
    mailbox.push_view_ready(buf_id);

    // GNU accept-process-output 语义：`redisplay = false`，绝不介入增量渲染/副作用。
    let res = ctx
        .eval_str("(accept-process-output nil 0.02)")
        .expect("accept-process-output must succeed");
    assert_eq!(res, Value::NIL);
    assert!(
        seen.lock().unwrap().is_empty(),
        "accept-process-output (redisplay=false) 不得触发增量通知处理"
    );
    assert!(mailbox.has_pending_host_effect());
    assert!(mailbox.has_pending_view_ready());

    // 切回 `redisplay = true` 的服务轮次后，两条积压通知必须完整被消费且不丢失。
    ctx.service_wait_request_once(&WaitRequest::service_once(true))
        .expect("service_once(true) must succeed");
    assert_eq!(
        *seen.lock().unwrap(),
        vec![
            IncrementalHostNotice::NeedHostEffect {
                buffer_id: buf_id,
                req,
            },
            IncrementalHostNotice::ViewReady { buffer_id: buf_id },
        ]
    );
    assert!(!mailbox.has_pending_host_effect());
    assert!(!mailbox.has_pending_view_ready());
}

#[test]
fn mv_compute_pool_background_job_wakes_main_loop_view_ready() {
    let mut ctx = neovm_core::emacs_core::eval_hook_installers::new_context();
    let publisher = HostInputPublisher::install(&mut ctx);
    let reg = Arc::clone(ctx.tagged_heap().reclaim_registry());
    let mailbox = Arc::clone(ctx.processes().incremental_mailbox());

    let buf_id = BufferId(99);
    let view_ready_seen = Arc::new((Mutex::new(false), Condvar::new()));
    let seen_h = Arc::clone(&view_ready_seen);
    ctx.processes_mut()
        .set_incremental_notice_handler(Some(Box::new(move |_ctx, notice| {
            if notice == (IncrementalHostNotice::ViewReady { buffer_id: buf_id }) {
                let (lock, cv) = &*seen_h;
                *lock.lock().unwrap() = true;
                cv.notify_all();
            }
            Ok(true)
        })));

    struct ReleaseKeyOnDrop(HostInputPublisher);
    impl Drop for ReleaseKeyOnDrop {
        fn drop(&mut self) {
            let _ = self.0.send(InputEvent::key_press(KeyEvent::char('x')));
        }
    }

    let seen_bg = Arc::clone(&view_ready_seen);
    let wake = mailbox.view_ready_notifier(buf_id);
    let driver = thread::spawn(move || {
        let _release = ReleaseKeyOnDrop(publisher);
        wait_until_main_inactive(&reg, Duration::from_secs(3), "mv-pool-wake");

        let pool = MvComputePool::with_threads(1);
        let pending = pool.spawn_job_notifying(Some(wake), || 12345_usize);
        let (lock, cv) = &*seen_bg;
        let guard = lock.lock().unwrap();
        let (guard, timeout) = cv
            .wait_timeout_while(guard, Duration::from_secs(3), |done| !*done)
            .unwrap();
        assert!(
            !timeout.timed_out() && *guard,
            "Rayon MvComputePool 完算后应通过 view_ready_notifier 立即唤醒主循环"
        );
        assert_eq!(pending.wait_blocking(), Some(12345));
    });

    let ev = ctx
        .eval_str("(read-event)")
        .expect("read-event must succeed");
    driver.join().unwrap();
    assert_eq!(ev, Value::fixnum('x' as i64));
}
