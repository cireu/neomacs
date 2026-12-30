//! GNU-style wait policy for VM event servicing.
//!
//! GNU Emacs routes process waits, input waits, timer waits, and redisplay
//! through `wait_reading_process_output` with explicit policy flags.  This
//! module gives Neomacs the same shape: callers describe what may be serviced
//! and what should complete the wait; lower-level process/input code only
//! performs the service pass.

use crate::emacs_core::process::ProcessContextExt;
use crate::emacs_core::process::SystemProcessExt;
use std::time::{Duration, Instant};

use neovm_eval::emacs_core::eval::keyboard::SpecialInputServiceOutcome;

use super::process::{
    ProcessId, ProcessOutputServiceOutcome, ProcessOutputServiceRequest, ProcessOutputWaitRequest,
    ProcessOutputWaitTiming, ProcessWaitBackendInterest, ProcessWaitEvents,
};
use crate::emacs_core::timer::TimerContextExt;
use neovm_eval::emacs_core::eval::GnuTimerTimestamp;
use neovm_eval::emacs_core::reader::KeyboardInputRuntime;
use neovm_value::error::Flow;

mod cml_interp;

/// Upper bound on the zero-time MINIMUM drain that follows a live read.
///
/// GNU's loop (`process.c:6021-6032`) has no such counter; it returns when the
/// zero-time `select` reports no ready fd. That is the right exit for a ready
/// burst, but a producer that stays readable at every pass would keep an
/// `accept-process-output` that has already selected its completion inside the
/// drain indefinitely. 4096 passes is 256 MiB at the default 64 KiB
/// `read-process-output-max`, and still covers the 128-byte burst the
/// one-byte-read regression test builds.
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) const MAX_MINIMUM_DRAIN_PASSES: usize = 4096;

/// 连续异步进程输出触发 redisplay 的最小合并间隔（约 60Hz），
/// 避免高频突发回调（如 telega 同步 / compilation / LSP）1:1 驱动全帧重排。
const PROCESS_REDISPLAY_COALESCE_INTERVAL: Duration = Duration::from_millis(16);

/// 单轮非阻塞服务最多消费的后台增量通知数，防止回调重入自投递导致单轮自旋。
const MAX_INCREMENTAL_NOTICES_PER_PASS: u8 = 32;

/// GNU's `status_notify` call *inside* `wait_reading_process_output`
/// (src/process.c:5554 and :5854), as a capability that only this module can
/// hand out.
///
/// # The fact this type exists to enforce
///
/// GNU has exactly five `status_notify` call sites
/// (`grep -n 'status_notify' src/process.c`):
///
/// | GNU line | function | what it had just done |
/// |---|---|---|
/// | :1129 | `Fdelete_process`, connection arm | set the status itself |
/// | :1149 | `Fdelete_process`, child arm | set the status itself |
/// | :7181 | `process_send_signal`, SIGCONT arm | set the status itself |
/// | :5554 | `wait_reading_process_output`, top of loop | nothing -- the record is the SIGCHLD handler's |
/// | :5854 | `wait_reading_process_output`, after the select | nothing -- as above |
///
/// The three subr sites notify a status the subr wrote on the line above.
/// **Every status GNU discovered ASYNCHRONOUSLY is notified from the wait, and
/// from nowhere else.**  `process_pending_signals` -- what `maybe_quit` reaches
/// through `probably_quit` (src/lisp.h:3896-3900, src/eval.c:1868-1876) -- is
/// not on the list at all; its entire body is
///
/// ```c
///   pending_signals = false;
///   handle_async_input ();
///   do_pending_atimers ();                          src/keyboard.c:8367-8372
/// ```
///
/// and `grep -c status_notify` over it is **0**.  Nor does GNU's SIGCHLD reach
/// `pending_signals` in the first place: `grep -n 'pending_signals = '
/// src/*.c` returns eleven lines and **not one of them is in `process.c`**.
/// `handle_child_signal`'s wake is `child_signal_notify` (:7766-7767), one
/// `emacs_write` to a self-pipe that the `select` in the wait is watching.
/// GNU's own header for the handler names the destination in words:
/// *"That is saved for the next time keyboard input is done"* (:7669-7671) --
/// and the function that does keyboard input is `wait_reading_process_output`.
///
/// # Why a type rather than a comment
///
/// Ledger 193 drained the child-status record at `Context::maybe_quit`, and
/// the suites did not catch it: a green engine run and a green oracle run
/// prove nothing about *when* a sentinel runs.  What caught it is Lisp that
/// binds a variable around its wait -- `magit-run-post-commit-hook` is keyed on
/// `last-command` -- and finds the binding gone by the time the sentinel runs.
///
/// So the constructors below are private to this module.  `maybe_quit` cannot
/// build one; neither can a subr, a filter, or a future safe point.  Since
/// `ProcessManager::record_child_status_changes` and
/// `Context::record_and_notify_status_changes` both require one, "the child-status
/// record was drained at the wrong safe point" is not rejected by a check --
/// it is a sentence with no grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) struct WaitStatusNotifySite {
    gnu: &'static str,
}

impl WaitStatusNotifySite {
    /// GNU src/process.c:5540-5556 -- the top-of-loop notify, run BEFORE the
    /// block.
    ///
    /// GNU guards it with `if (update_tick != process_tick)`, *"If status of
    /// something has changed, and no input is available, notify the user of
    /// the change right away"*, and does a zero-timeout `thread_select` that
    /// deliberately clears the child-signal fd from the read mask first --
    /// *"If a process status has changed, the child signal pipe will likely be
    /// readable.  We want to ignore it for now, because otherwise we wouldn't
    /// run into a timeout below."*  The point of the placement is that a
    /// status recorded while Lisp was busy cannot sit out the wait's whole
    /// timeout unnotified.
    fn before_the_block() -> Self {
        Self {
            gnu: "src/process.c:5554",
        }
    }

    /// GNU src/process.c:5840-5856 -- the notify after the select returned.
    ///
    /// GNU's guard there is `nfds == 0 && !read_kbd && update_tick !=
    /// process_tick`, and its comment says it is the case the :5554 check
    /// bypassed.  This port reaches it on every wake rather than only on the
    /// empty one, because this port's block returns the READY SET rather than
    /// a count, and a process the drain records is not necessarily in it --
    /// GNU's `status_notify` walks the whole alist and is under no such
    /// restriction.
    fn after_the_block() -> Self {
        Self {
            gnu: "src/process.c:5854",
        }
    }

    /// The GNU line this drain stands for, so a log or a panic can name it.
    #[allow(dead_code)] // citation surface: the GNU line each constructor stands for; nothing logs it yet
    pub(crate) fn gnu(self) -> &'static str {
        self.gnu
    }

    /// A stand-in for the unit tests that exercise `handle_child_signal`'s
    /// BODY rather than its placement.
    ///
    /// `#[cfg(any(test, feature = "test-support"))]`, so it does not exist in the shipped crate.  The
    /// guarantee this type carries is about production code, and what enforces
    /// it is `cargo check -p neovm-core` on the library alone: with the two
    /// private constructors above and this one compiled out, `wait.rs` is the
    /// only module that can build the argument
    /// `ProcessManager::record_child_status_changes` and
    /// `Context::record_and_notify_status_changes` demand.  A unit test that drives
    /// a bare `ProcessManager` has no wait to be inside, and saying so here is
    /// better than letting it reach for `pub(crate)`.
    ///
    /// Only a lower crate's test-support build drives a bare ProcessManager
    /// through this site (core's moved process tests); this crate's own tests
    /// do not, so the constructor is narrowed to the feature that actually
    /// consumes it rather than every cfg(test) build.
    #[cfg(feature = "test-support")]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn for_a_unit_test_of_the_walk_itself() -> Self {
        Self {
            gnu: "src/process.c:7734 (the walk, without a wait around it)",
        }
    }
}

/// A finite wait has one elapsed-time authority: its fine monotonic `instant`.
/// Timeout completion cannot precede it, and poll timeouts must include its
/// entire fine remainder. Earlier completion requires an event allowed by the
/// request's policy (input, process activity/status, timer activity, or quit).
///
/// `timer_deadline` is a separate wall-clock domain used only to order GNU
/// timers against the wait boundary; it cannot decide elapsed-time expiration.
/// These immutable scalars contain no mutator-owned state and may cross threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
enum WaitDeadline {
    Poll,
    Until {
        instant: Instant,
        timer_deadline: GnuTimerTimestamp,
    },
    Forever,
}

impl WaitDeadline {
    fn until(instant: Instant) -> Self {
        let now = Instant::now();
        let remaining = instant.saturating_duration_since(now);
        Self::until_with_timer_deadline(instant, GnuTimerTimestamp::now().add_duration(remaining))
    }

    fn for_duration(duration: Duration) -> Self {
        Self::for_duration_with_timer_deadline(
            duration,
            GnuTimerTimestamp::now().add_duration(duration),
        )
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn for_duration_with_timer_deadline(
        duration: Duration,
        timer_deadline: GnuTimerTimestamp,
    ) -> Self {
        let Some(instant) = Instant::now().checked_add(duration) else {
            // GNU saturated timespec waits have no representable Rust Instant.
            // Keep servicing events with the explicit indefinite-wait state.
            return Self::Forever;
        };
        Self::until_with_timer_deadline(instant, timer_deadline)
    }

    fn until_with_timer_deadline(instant: Instant, timer_deadline: GnuTimerTimestamp) -> Self {
        Self::Until {
            instant,
            timer_deadline,
        }
    }

    fn expired(self, now: Instant) -> bool {
        match self {
            Self::Until { instant, .. } => now >= instant,
            Self::Poll | Self::Forever => false,
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn remaining(self, now: Instant) -> Option<Duration> {
        match self {
            Self::Poll => Some(Duration::ZERO),
            Self::Until { instant, .. } => Some(instant.saturating_duration_since(now)),
            Self::Forever => None,
        }
    }

    fn timer_deadline(self) -> Option<GnuTimerTimestamp> {
        match self {
            Self::Until { timer_deadline, .. } => Some(timer_deadline),
            Self::Poll | Self::Forever => None,
        }
    }
}

fn process_output_wait_deadline(timing: ProcessOutputWaitTiming) -> WaitDeadline {
    match timing {
        ProcessOutputWaitTiming::Poll => WaitDeadline::Poll,
        ProcessOutputWaitTiming::For(duration) => WaitDeadline::for_duration(duration),
        ProcessOutputWaitTiming::Forever => WaitDeadline::Forever,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyboardWaitPolicy {
    ServiceSpecialOnly,
    WaitForSpecialInput,
    YieldOnCommandInput,
    ReadCommandInput,
}

impl KeyboardWaitPolicy {
    fn input_query(
        self,
    ) -> Option<neovm_eval::emacs_core::eval::frontend_events::FrontendInputQuery> {
        use neovm_eval::emacs_core::eval::frontend_events::FrontendInputQuery;
        match self {
            // GNU process.c's command wait uses detect_input_pending_run_timers,
            // without READABLE_EVENTS_FILTER_EVENTS. Ignored focus events must
            // still reach read_char, or later presentation/resize work stalls.
            Self::ReadCommandInput => Some(FrontendInputQuery::Readable),
            Self::YieldOnCommandInput => Some(FrontendInputQuery::Pending(
                neovm_value::system_vocab::input::InputPendingFilter::ConfiguredIgnoreList,
            )),
            Self::ServiceSpecialOnly | Self::WaitForSpecialInput => None,
        }
    }

    fn waits_for_host_input(self) -> bool {
        matches!(
            self,
            Self::WaitForSpecialInput | Self::YieldOnCommandInput | Self::ReadCommandInput
        )
    }

    fn sets_waiting_for_user_input(self) -> bool {
        matches!(self, Self::ReadCommandInput)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProcessWaitPolicy {
    None,
    ServiceAny,
    Any,
    Target(ProcessId),
    TargetOnly(ProcessId),
    TlsHandshake(ProcessId),
}

impl ProcessWaitPolicy {
    fn target(process: ProcessId, just_this_one: bool) -> Self {
        if just_this_one {
            Self::TargetOnly(process)
        } else {
            Self::Target(process)
        }
    }

    fn target_process(self) -> Option<ProcessId> {
        match self {
            Self::Target(id) | Self::TargetOnly(id) | Self::TlsHandshake(id) => Some(id),
            Self::None | Self::ServiceAny | Self::Any => None,
        }
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    fn just_this_one(self) -> bool {
        matches!(self, Self::TargetOnly(_))
    }

    fn services_processes(self) -> bool {
        !matches!(self, Self::None)
    }

    fn satisfied_by(self, outcome: WaitServiceOutcome) -> bool {
        match self {
            Self::Any => outcome.has_any_process_activity(),
            Self::Target(_) | Self::TargetOnly(_) => outcome.has_target_process_activity(),
            Self::TlsHandshake(_) => outcome.handshake_ready,
            Self::None | Self::ServiceAny => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TimerWaitPolicy {
    Run,
    Suppress,
}

impl TimerWaitPolicy {
    fn allow(self) -> bool {
        matches!(self, Self::Run)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecialInputWaitPolicy {
    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    Suppress,
    ServiceOnly,
    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    CompleteOnAny,
    CompleteOnResize,
}

impl SpecialInputWaitPolicy {
    fn services_input(self) -> bool {
        !matches!(self, Self::Suppress)
    }
}

/// How a wait services quit requests relative to GNU `wait_reading_process_output`
/// (`src/process.c:5396-5402`):
///
/// ```c
///   if (read_kbd >= 0)
///     maybe_quit ();
///   else if (pending_signals)
///     process_pending_signals ();
/// ```
///
/// Intentionally has no `Default`: every `WaitRequest` constructor must declare
/// its policy explicitly against its GNU caller's `read_kbd` sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitQuitPolicy {
    /// GNU `read_kbd >= 0` (`accept-process-output`, `sleep-for`, `sit-for`,
    /// `input-pending-p`, external timer pumps, resize ack): poll `maybe_quit()`
    /// so pending quits interrupt the wait.
    CheckQuit,
    /// GNU `read_kbd < 0` (`read_char` / `kbd_buffer_get_event` waits and
    /// `read_char`'s preliminary timer/service passes): do NOT poll
    /// `maybe_quit()`, so a pending cross-thread `QuitRequest` is never
    /// drained into `Vquit_flag` under `command_loop_1`'s `inhibit-quit = t`
    /// binding before `try_synthesize_quit_char_for_read_char` runs its atomic
    /// `Control::claim_quit_for_idle_reader`. Only non-quit async signals run.
    PreserveForReadChar,
}

impl WaitQuitPolicy {
    fn service(self, context: &mut neovm_eval::emacs_core::eval::Context) -> Result<(), Flow> {
        match self {
            Self::CheckQuit => {
                // While Main is blocked in a Lisp wait (`sleep-for`, `sit-for`,
                // `accept-process-output`) and a `ParallelActive` peer is
                // running concurrently, that peer owns keyboard `C-g`
                // (#18052 S3). Still process Main's own `quit_flag` (e.g.
                // `thread-signal`) and OS signals without draining
                // `quit_requested` out from under the parallel peer.
                if context.is_main_owner() && context.has_parallel_active_peer() {
                    context.maybe_quit_preserving_quit_request()
                } else {
                    context.maybe_quit()
                }
            }
            Self::PreserveForReadChar => context.service_pending_non_quit_signals(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
struct WaitRequest {
    deadline: WaitDeadline,
    extra_deadlines: neovm_eval::emacs_core::eval::input_hooks::CommandInputDeadlines,
    keyboard: KeyboardWaitPolicy,
    processes: ProcessWaitPolicy,
    timers: TimerWaitPolicy,
    quit: WaitQuitPolicy,
    redisplay: bool,
    special_input: SpecialInputWaitPolicy,
    idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy,
}

impl WaitRequest {
    fn accept_process_output_request(request: ProcessOutputWaitRequest) -> Self {
        match (request.target_process(), request.allow_timers()) {
            (Some(id), true) => Self::accept_target_process_output_with_timers(
                request.timing(),
                id,
                request.just_this_one(),
            ),
            (Some(id), false) => Self::accept_target_process_output_without_timers(
                request.timing(),
                id,
                request.just_this_one(),
            ),
            (None, true) => Self::accept_any_process_output_with_timers(request.timing()),
            (None, false) => Self::accept_any_process_output_without_timers(request.timing()),
        }
    }

    /// GNU `Faccept_process_output` calls `wait_reading_process_output` with
    /// READ_KBD = 0 (process.c:4957-4959), and that value is exactly what
    /// suppresses the return-on-input path: when input is pending the loop only
    /// runs `swallow_events` and keeps waiting, with the `break` deliberately
    /// `#if 0`-ed out under the comment "Exiting when read_kbd doesn't request
    /// that seems wrong, though" (process.c:5930-5937).  The docstring states
    /// the same contract: "if PROCESS is nil, the function should not be
    /// expected to return before the timeout expires".
    ///
    /// So this wait services special input but never completes on pending
    /// command input.  Yielding there made `accept-process-output` a no-op for
    /// any caller pumping the event loop while ordinary input was queued --
    /// most visibly inside a keyboard macro, where the not-yet-executed macro
    /// events are pending input, so a package that waits for an asynchronous
    /// HTTP reply from `post-command-hook` returned instantly and never saw the
    /// reply.  `sit-for` keeps yielding: GNU passes a non-zero READ_KBD there
    /// (`sit_for`, dispnew.c).
    fn accept_process_output(
        deadline: WaitDeadline,
        processes: ProcessWaitPolicy,
        timers: TimerWaitPolicy,
    ) -> Self {
        Self {
            deadline,
            extra_deadlines: Default::default(),
            keyboard: KeyboardWaitPolicy::ServiceSpecialOnly,
            processes,
            timers,
            // GNU `Faccept_process_output` (`src/process.c:4957-4959`): read_kbd = 0 (>= 0).
            quit: WaitQuitPolicy::CheckQuit,
            redisplay: false,
            special_input: SpecialInputWaitPolicy::ServiceOnly,
            idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy::Manage,
        }
    }

    fn accept_process_output_with_timers(
        deadline: WaitDeadline,
        processes: ProcessWaitPolicy,
    ) -> Self {
        Self::accept_process_output(deadline, processes, TimerWaitPolicy::Run)
    }

    fn accept_process_output_without_timers(
        deadline: WaitDeadline,
        processes: ProcessWaitPolicy,
    ) -> Self {
        Self::accept_process_output(deadline, processes, TimerWaitPolicy::Suppress)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn accept_any_process_output_with_timers(timing: ProcessOutputWaitTiming) -> Self {
        Self::accept_process_output_with_timers(
            process_output_wait_deadline(timing),
            ProcessWaitPolicy::Any,
        )
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn accept_any_process_output_without_timers(timing: ProcessOutputWaitTiming) -> Self {
        Self::accept_process_output_without_timers(
            process_output_wait_deadline(timing),
            ProcessWaitPolicy::Any,
        )
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn accept_target_process_output_with_timers(
        timing: ProcessOutputWaitTiming,
        process: ProcessId,
        just_this_one: bool,
    ) -> Self {
        Self::accept_process_output_with_timers(
            process_output_wait_deadline(timing),
            ProcessWaitPolicy::target(process, just_this_one),
        )
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn accept_target_process_output_without_timers(
        timing: ProcessOutputWaitTiming,
        process: ProcessId,
        just_this_one: bool,
    ) -> Self {
        Self::accept_process_output_without_timers(
            process_output_wait_deadline(timing),
            ProcessWaitPolicy::target(process, just_this_one),
        )
    }

    fn read_command_input(deadline: WaitDeadline) -> Self {
        Self {
            deadline,
            extra_deadlines: Default::default(),
            keyboard: KeyboardWaitPolicy::ReadCommandInput,
            processes: ProcessWaitPolicy::ServiceAny,
            timers: TimerWaitPolicy::Run,
            // GNU `read_char` -> `kbd_buffer_get_event` (`src/process.c:5396-5402,5517`):
            // read_kbd = -1 (< 0).
            quit: WaitQuitPolicy::PreserveForReadChar,
            redisplay: true,
            special_input: SpecialInputWaitPolicy::ServiceOnly,
            idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy::Manage,
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn read_command_input_until(deadline: Instant) -> Self {
        Self::read_command_input(WaitDeadline::until(deadline))
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn read_command_input_forever() -> Self {
        Self::read_command_input(WaitDeadline::Forever)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn service_once(redisplay: bool) -> Self {
        Self {
            deadline: WaitDeadline::Poll,
            extra_deadlines: Default::default(),
            keyboard: KeyboardWaitPolicy::ServiceSpecialOnly,
            processes: ProcessWaitPolicy::ServiceAny,
            timers: TimerWaitPolicy::Run,
            // Generic non-read_char poll (read_kbd = 0); `read_char`'s
            // preliminary service overrides this to `PreserveForReadChar`.
            quit: WaitQuitPolicy::CheckQuit,
            redisplay,
            special_input: SpecialInputWaitPolicy::ServiceOnly,
            idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy::Manage,
        }
    }

    fn input_pending_poll(timers: TimerWaitPolicy) -> Self {
        Self {
            deadline: WaitDeadline::Poll,
            extra_deadlines: Default::default(),
            keyboard: KeyboardWaitPolicy::YieldOnCommandInput,
            processes: ProcessWaitPolicy::None,
            timers,
            // GNU `Finput_pending_p` / `detect_input_pending_run_timers`
            // (`src/keyboard.c:12042-12091`): Lisp-level poll, not read_kbd < 0.
            quit: WaitQuitPolicy::CheckQuit,
            redisplay: false,
            special_input: SpecialInputWaitPolicy::ServiceOnly,
            idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy::Manage,
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn input_pending_without_timers() -> Self {
        Self::input_pending_poll(TimerWaitPolicy::Suppress)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn input_pending_with_timers() -> Self {
        Self::input_pending_poll(TimerWaitPolicy::Run)
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn timer_service(redisplay: bool) -> Self {
        Self {
            deadline: WaitDeadline::Poll,
            extra_deadlines: Default::default(),
            keyboard: KeyboardWaitPolicy::ServiceSpecialOnly,
            processes: ProcessWaitPolicy::None,
            timers: TimerWaitPolicy::Run,
            // External timer service (`service_timers_with_redisplay`);
            // `read_char`'s preliminary/idle timer passes override this to
            // `PreserveForReadChar` (GNU `read_char` -> `timer_check`,
            // `src/keyboard.c:2693-2721`).
            quit: WaitQuitPolicy::CheckQuit,
            redisplay,
            special_input: SpecialInputWaitPolicy::Suppress,
            idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy::Manage,
        }
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn sleep_until(deadline: Instant) -> Self {
        Self {
            deadline: WaitDeadline::until(deadline),
            extra_deadlines: Default::default(),
            keyboard: KeyboardWaitPolicy::ServiceSpecialOnly,
            processes: ProcessWaitPolicy::ServiceAny,
            timers: TimerWaitPolicy::Run,
            // GNU `Fsleep_for` / `Fsit_for` (`src/process.c:5399`): read_kbd >= 0.
            quit: WaitQuitPolicy::CheckQuit,
            redisplay: false,
            special_input: SpecialInputWaitPolicy::ServiceOnly,
            idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy::Manage,
        }
    }

    fn sleep_for_duration_until_timer_deadline(
        duration: Duration,
        timer_deadline: GnuTimerTimestamp,
    ) -> Self {
        Self {
            deadline: WaitDeadline::for_duration_with_timer_deadline(duration, timer_deadline),
            extra_deadlines: Default::default(),
            keyboard: KeyboardWaitPolicy::ServiceSpecialOnly,
            processes: ProcessWaitPolicy::ServiceAny,
            timers: TimerWaitPolicy::Run,
            // GNU `Fsleep_for` (`src/process.c:5399`): read_kbd >= 0.
            quit: WaitQuitPolicy::CheckQuit,
            redisplay: false,
            special_input: SpecialInputWaitPolicy::ServiceOnly,
            idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy::Manage,
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn resize_ack(deadline: Instant) -> Self {
        Self {
            deadline: WaitDeadline::until(deadline),
            extra_deadlines: Default::default(),
            keyboard: KeyboardWaitPolicy::WaitForSpecialInput,
            processes: ProcessWaitPolicy::None,
            timers: TimerWaitPolicy::Suppress,
            // Neomacs renderer resize handshake (Lisp-level frame resize wait,
            // interruptible like read_kbd >= 0).
            quit: WaitQuitPolicy::CheckQuit,
            redisplay: false,
            special_input: SpecialInputWaitPolicy::CompleteOnResize,
            idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy::Manage,
        }
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn deadline(self) -> WaitDeadline {
        self.deadline
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn deadline_is_finite(self) -> bool {
        matches!(self.deadline, WaitDeadline::Until { .. })
    }

    fn timer_deadline(self) -> Option<GnuTimerTimestamp> {
        self.deadline.timer_deadline()
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn deadline_is_forever(self) -> bool {
        matches!(self.deadline, WaitDeadline::Forever)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn target_process(self) -> Option<ProcessId> {
        self.processes.target_process()
    }

    fn to_fd_wait_interest(
        &self,
        terminal_id: u64,
    ) -> neovm_eval::emacs_core::eval::WaiterInterest {
        use neovm_eval::emacs_core::eval::{ProcessSelectInterest, WaiterInterest};
        let processes = match self.processes {
            ProcessWaitPolicy::None => ProcessSelectInterest::None,
            ProcessWaitPolicy::ServiceAny | ProcessWaitPolicy::Any => ProcessSelectInterest::Any,
            ProcessWaitPolicy::Target(id) | ProcessWaitPolicy::TlsHandshake(id) => {
                ProcessSelectInterest::Target {
                    target: id,
                    just_this_one: false,
                }
            }
            ProcessWaitPolicy::TargetOnly(id) => ProcessSelectInterest::Target {
                target: id,
                just_this_one: true,
            },
        };
        let keyboard = if self.keyboard.waits_for_host_input() {
            Some(terminal_id)
        } else {
            None
        };
        WaiterInterest {
            processes,
            keyboard,
            is_read_char: self.keyboard.sets_waiting_for_user_input(),
        }
    }

    fn resumed_select_process_mask(&self) -> super::process::types::ResumedSelectProcessMask {
        match self.processes {
            ProcessWaitPolicy::None => super::process::types::ResumedSelectProcessMask::None,
            ProcessWaitPolicy::TargetOnly(id) => {
                super::process::types::ResumedSelectProcessMask::TargetOnly(id)
            }
            ProcessWaitPolicy::ServiceAny
            | ProcessWaitPolicy::Any
            | ProcessWaitPolicy::Target(_)
            | ProcessWaitPolicy::TlsHandshake(_) => {
                super::process::types::ResumedSelectProcessMask::Claimed
            }
        }
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn completes_on_any_process_activity(self) -> bool {
        matches!(self.processes, ProcessWaitPolicy::Any)
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn completes_on_target_process_activity(self, process: ProcessId) -> bool {
        matches!(
            self.processes,
            ProcessWaitPolicy::Target(id) | ProcessWaitPolicy::TargetOnly(id) if id == process
        )
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn restricts_process_service_to_target(self) -> bool {
        self.processes.just_this_one()
    }

    fn services_process_output(self) -> bool {
        self.processes.services_processes()
    }

    fn process_output_service_request(self) -> ProcessOutputServiceRequest {
        match self.processes {
            ProcessWaitPolicy::None => ProcessOutputServiceRequest::none(),
            ProcessWaitPolicy::ServiceAny | ProcessWaitPolicy::Any => {
                ProcessOutputServiceRequest::any(None)
            }
            ProcessWaitPolicy::Target(target) | ProcessWaitPolicy::TlsHandshake(target) => {
                ProcessOutputServiceRequest::any(Some(target))
            }
            ProcessWaitPolicy::TargetOnly(target) => {
                ProcessOutputServiceRequest::target_only(target)
            }
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn services_special_input(self) -> bool {
        self.special_input.services_input()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn waits_for_host_input(self) -> bool {
        self.keyboard.waits_for_host_input()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn completes_on_command_input(self) -> bool {
        self.keyboard.input_query().is_some()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn sets_waiting_for_user_input(self) -> bool {
        self.keyboard.sets_waiting_for_user_input()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn preserves_quit_for_read_char(self) -> bool {
        matches!(self.quit, WaitQuitPolicy::PreserveForReadChar)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn runs_timers(self) -> bool {
        self.timers.allow()
    }

    /// The specific process this wait targets (`accept-process-output PROC`),
    /// if any.
    fn target_pid(self) -> Option<ProcessId> {
        self.processes.target_process()
    }

    fn effective_finite_deadline(self) -> Option<Instant> {
        let base = match self.deadline {
            WaitDeadline::Until { instant, .. } => Some(instant),
            WaitDeadline::Poll | WaitDeadline::Forever => None,
        };
        [base, self.extra_deadlines.earliest()]
            .into_iter()
            .flatten()
            .min()
    }

    fn effective_timer_deadline(self, now: Instant) -> Option<GnuTimerTimestamp> {
        let earliest = self.effective_finite_deadline()?;
        if let WaitDeadline::Until {
            instant,
            timer_deadline,
        } = self.deadline
            && earliest == instant
        {
            return Some(timer_deadline);
        }
        Some(GnuTimerTimestamp::now().add_duration(earliest.saturating_duration_since(now)))
    }

    fn any_caller_deadline_elapsed(self, now: Instant) -> bool {
        self.deadline.expired(now) || self.extra_deadlines.any_expired(now)
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn poll_or_deadline_elapsed(self, now: Instant) -> bool {
        matches!(self.deadline, WaitDeadline::Poll) || self.any_caller_deadline_elapsed(now)
    }

    /// 按 GNU 优先级（调用者超时 > 延迟回显 > 空闲自动保存 > 显示空闲维护）检查已到期的外部截止点。
    fn expired_caller_completion(self, now: Instant) -> Option<WaitCompletion> {
        if self.deadline.expired(now) {
            return Some(WaitCompletion::DeadlineElapsed);
        }
        if self.extra_deadlines.key_echo.is_some_and(|at| now >= at) {
            return Some(WaitCompletion::KeyEchoDue);
        }
        if self
            .extra_deadlines
            .idle_auto_save
            .is_some_and(|at| now >= at)
        {
            return Some(WaitCompletion::IdleAutoSaveDue);
        }
        if self
            .extra_deadlines
            .display_idle
            .is_some_and(|at| now >= at)
        {
            return Some(WaitCompletion::DisplayIdleMaintenanceDue);
        }
        None
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn base_timeout(self, now: Instant) -> Duration {
        self.deadline
            .remaining(now)
            .unwrap_or_else(|| Duration::from_secs(100_000))
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn needs_redisplay_after_service(
        self,
        special_input: SpecialInputServiceOutcome,
        outcome: WaitServiceOutcome,
    ) -> bool {
        // GNU `wait_reading_process_output` runs `redisplay_preserve_echo_area`
        // at the top of every loop iteration when `do_display` is set
        // (process.c), so a process filter/sentinel that modifies a displayed
        // buffer during the wait is reflected on screen without waiting for the
        // next keystroke. Neomacs gates redisplay on activity (a battery-minded
        // divergence from GNU's unconditional per-iteration redisplay), but that
        // gate MUST include process activity: a filter running is exactly when a
        // buffer may have changed. Omitting it left async output — eww "Loading…"
        // never resolving, comint/async-shell output, LSP — stale on screen until
        // the user pressed a key. `redisplay()` still no-ops via the unchanged
        // `RedisplaySignature` when the filter changed nothing displayed, so this
        // is strictly less aggressive than GNU.
        self.redisplay
            && (special_input.redisplay_needed()
                || outcome.has_timer_activity()
                || outcome.ran_process_callbacks()
                || outcome.needs_incremental_redisplay())
    }

    fn needs_redisplay_after_command_input(
        self,
        special_input: SpecialInputServiceOutcome,
    ) -> bool {
        self.redisplay && special_input.redisplay_needed()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn completion_for(self, outcome: WaitServiceOutcome) -> Option<WaitCompletion> {
        if self.completes_on_command_input() && outcome.has_command_input_pending() {
            return Some(WaitCompletion::CommandInputPending);
        }

        // Timer and process callbacks can replace the displayed buffer. Return
        // to read_char so its bounded display maintenance can discover that
        // change even when its previous coverage request had no more work.
        // Only the command loop's UNBOUNDED read takes this exit: a bounded
        // read (a Lisp `read-char` timeout, the retirement wait) has a
        // deadline contract to honor, and GNU's loop keeps blocking until
        // that deadline when nothing but timers ran.
        if matches!(
            (self.keyboard, self.deadline),
            (KeyboardWaitPolicy::ReadCommandInput, WaitDeadline::Forever)
        ) && (outcome.has_timer_activity()
            || outcome.ran_process_callbacks()
            || outcome.has_incremental_activity())
        {
            return Some(WaitCompletion::DisplayActivity);
        }

        if self.processes.satisfied_by(outcome) {
            return Some(WaitCompletion::ProcessActivity);
        }

        match self.special_input {
            SpecialInputWaitPolicy::CompleteOnAny if outcome.has_special_input_activity() => {
                return Some(WaitCompletion::SpecialInputActivity);
            }
            SpecialInputWaitPolicy::CompleteOnResize if outcome.has_resize_activity() => {
                return Some(WaitCompletion::SpecialInputActivity);
            }
            SpecialInputWaitPolicy::Suppress
            | SpecialInputWaitPolicy::ServiceOnly
            | SpecialInputWaitPolicy::CompleteOnAny
            | SpecialInputWaitPolicy::CompleteOnResize => {}
        }

        None
    }

    fn needs_minimum_process_drain_before_completion(
        self,
        completion: WaitCompletion,
        outcome: WaitServiceOutcome,
    ) -> bool {
        completion == WaitCompletion::ProcessActivity && outcome.has_any_process_activity()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
enum WaitCompletion {
    DisplayActivity,
    ProcessActivity,
    CommandInputPending,
    SpecialInputActivity,
    DeadlineElapsed,
    KeyEchoDue,
    IdleAutoSaveDue,
    DisplayIdleMaintenanceDue,
    /// The wait's target process reached a status that ends the wait in GNU
    /// (`wait_reading_process_output` breaks when WAIT_PROC's status is
    /// neither `run` nor a pending connect) or no longer exists (reaped).
    /// `accept-process-output` returns nil for this, like a timeout.
    TargetProcessTerminated,
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) use neovm_eval::emacs_core::eval::input_hooks::{
    CommandInputDeadlines, CommandInputWaitOutcome,
};

#[cfg_attr(feature = "test-support", visibility::make(pub))]
fn command_input_outcome_from_completion(completion: WaitCompletion) -> CommandInputWaitOutcome {
    match completion {
        WaitCompletion::CommandInputPending => CommandInputWaitOutcome::InputPending,
        WaitCompletion::DeadlineElapsed | WaitCompletion::TargetProcessTerminated => {
            CommandInputWaitOutcome::DeadlineElapsed
        }
        WaitCompletion::KeyEchoDue => CommandInputWaitOutcome::KeyEchoDue,
        WaitCompletion::IdleAutoSaveDue => CommandInputWaitOutcome::IdleAutoSaveDue,
        WaitCompletion::DisplayIdleMaintenanceDue => {
            CommandInputWaitOutcome::DisplayIdleMaintenanceDue
        }
        WaitCompletion::DisplayActivity
        | WaitCompletion::ProcessActivity
        | WaitCompletion::SpecialInputActivity => CommandInputWaitOutcome::Interrupted,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) enum ProcessOutputWaitOutcome {
    ProcessActivity,
    NoProcessActivity,
}

impl ProcessOutputWaitOutcome {
    fn from_completion(completion: WaitCompletion) -> Self {
        match completion {
            WaitCompletion::ProcessActivity => Self::ProcessActivity,
            WaitCompletion::DisplayActivity
            | WaitCompletion::CommandInputPending
            | WaitCompletion::SpecialInputActivity
            | WaitCompletion::DeadlineElapsed
            | WaitCompletion::KeyEchoDue
            | WaitCompletion::IdleAutoSaveDue
            | WaitCompletion::DisplayIdleMaintenanceDue
            | WaitCompletion::TargetProcessTerminated => Self::NoProcessActivity,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WaitProcessActivity {
    #[default]
    None,
    Any,
    Target,
}

impl WaitProcessActivity {
    fn record(self, target: bool) -> Self {
        if target || matches!(self, Self::Target) {
            Self::Target
        } else {
            Self::Any
        }
    }

    fn any(self) -> bool {
        matches!(self, Self::Any | Self::Target)
    }

    fn target(self) -> bool {
        matches!(self, Self::Target)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WaitSpecialInputActivity {
    #[default]
    None,
    Any,
    Resize,
}

impl WaitSpecialInputActivity {
    fn record(self, activity: Self) -> Self {
        match (self, activity) {
            (Self::Resize, _) | (_, Self::Resize) => Self::Resize,
            (Self::Any, _) | (_, Self::Any) => Self::Any,
            (Self::None, Self::None) => Self::None,
        }
    }

    fn any(self) -> bool {
        matches!(self, Self::Any | Self::Resize)
    }

    fn resize(self) -> bool {
        matches!(self, Self::Resize)
    }
}

/// Evidence owned by this service pass, never a second input queue. Requeued
/// Lisp events remain with their canonical reader; staged events remain with
/// the keyboard/frontend owner. Neither case consumes the pending event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
enum WaitCommandInput {
    #[default]
    None,
    Requeued,
    Staged,
}

static_assertions::assert_eq_size!(WaitCommandInput, bool);
static_assertions::assert_impl_all!(WaitCommandInput: Copy, Send, Sync);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WaitTargetDrain {
    /// No targeted read in this pass requires another loop iteration.
    #[default]
    NotSelected,
    /// A normal targeted read must enter MINIMUM.
    Minimum,
    /// The ended-target branch already drained and must leave the loop.
    Finished,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
struct WaitServiceOutcome {
    handshake_ready: bool,
    target_drain: WaitTargetDrain,
    process_activity: WaitProcessActivity,
    /// Non-output servicing ran during the wait: a connect completed, a
    /// sentinel/status-notify fired, or an EOF was handled. Kept SEPARATE from
    /// `process_activity` (which is output-bytes-only and gates wait
    /// completion, matching GNU's `got_some_output`) because a sentinel must
    /// not complete an `accept-process-output` — but it CAN change a displayed
    /// buffer (eww's completion callback runs in url-http's EOF sentinel), so
    /// the redisplay decision must see it.
    process_serviced: bool,
    special_input_activity: WaitSpecialInputActivity,
    timers_fired: bool,
    command_input: WaitCommandInput,
    /// 本次纯异步进程回调触发的 redisplay 落入 16ms 合并窗口而延后，需由外层 wait 循环在到期或退出前补刷。
    deferred_process_redisplay: bool,
    /// 本轮在 Lisp 安全点服务了后台增量计算通知（`NeedHostEffect` / `ViewReady`）。
    incremental_serviced: bool,
    /// 后台增量计算通知要求在本轮结束时触发一次 `redisplay`。
    incremental_redisplay: bool,
}

impl WaitServiceOutcome {
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn has_any_process_activity(self) -> bool {
        self.process_activity.any()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn has_target_process_activity(self) -> bool {
        self.process_activity.target()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn absorb_process_activity(&mut self, process_outcome: ProcessOutputServiceOutcome) {
        if process_outcome.has_target_process_activity() {
            self.process_activity = self.process_activity.record(true);
        } else if process_outcome.has_any_process_activity() {
            self.process_activity = self.process_activity.record(false);
        }
        self.process_serviced |= process_outcome.has_serviced_activity();
    }

    /// Any process work ran that may have changed a displayed buffer — output
    /// bytes read (filters) or non-output servicing (sentinels/connects/EOF).
    /// Distinct from [`Self::has_any_process_activity`], which gates wait
    /// completion and stays output-only to match GNU's `got_some_output`.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn ran_process_callbacks(self) -> bool {
        self.process_activity.any() || self.process_serviced
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn absorb_special_input_activity(&mut self, special_input: SpecialInputServiceOutcome) {
        if special_input.has_resize_activity() {
            self.special_input_activity = self
                .special_input_activity
                .record(WaitSpecialInputActivity::Resize);
        } else if special_input.has_any_activity() {
            self.special_input_activity = self
                .special_input_activity
                .record(WaitSpecialInputActivity::Any);
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn has_special_input_activity(self) -> bool {
        self.special_input_activity.any()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn has_resize_activity(self) -> bool {
        self.special_input_activity.resize()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn record_command_input_pending(&mut self, input: WaitCommandInput) {
        match input {
            WaitCommandInput::None => {}
            WaitCommandInput::Requeued | WaitCommandInput::Staged => self.command_input = input,
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn has_command_input_pending(self) -> bool {
        match self.command_input {
            WaitCommandInput::None => false,
            WaitCommandInput::Requeued | WaitCommandInput::Staged => true,
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn record_timer_activity(&mut self, fired: bool) {
        self.timers_fired |= fired;
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn has_timer_activity(self) -> bool {
        self.timers_fired
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn record_incremental_activity(&mut self, request_redisplay: bool) {
        self.incremental_serviced = true;
        self.incremental_redisplay |= request_redisplay;
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn has_incremental_activity(self) -> bool {
        self.incremental_serviced
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn needs_incremental_redisplay(self) -> bool {
        self.incremental_redisplay
    }
}

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
enum WaitProcessService {
    Poll,
    /// Post-select fallback when the shared OS poller was leased by another
    /// owner (`IdleScheduler`/`NativeMain`) so `wait_for_backend_events`
    /// returned `None` instead of decoding OS readiness directly.
    PollContended,
    /// Post-`SelectTurn::Switched` contended fallback: poll ONLY the fds in
    /// THIS wait's select mask (never unclaimed descriptors whose lock changed
    /// while parked; R1B1/R1C), while preserving pre-r10 `PollContended`
    /// semantics (`has_external_activity() == false`, `#22572` L2).
    PollContendedMasked(ProcessWaitEvents),
    Ready(ProcessWaitEvents),
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct WaitMinimumDrain(());

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
struct WaitBlockActivity {
    notification_wakeup: bool,
    masked: bool,
    process_service: WaitProcessService,
}

impl WaitBlockActivity {
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn poll() -> Self {
        Self {
            notification_wakeup: false,
            masked: false,
            process_service: WaitProcessService::Poll,
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn poll_contended() -> Self {
        Self {
            notification_wakeup: false,
            masked: false,
            process_service: WaitProcessService::PollContended,
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn ready_processes(processes: Vec<ProcessId>) -> Self {
        Self {
            notification_wakeup: false,
            masked: false,
            process_service: WaitProcessService::Ready(ProcessWaitEvents::ready_processes(
                processes,
            )),
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn from_source_events(events: ProcessWaitEvents) -> Self {
        let notification_wakeup = events.has_notification_wakeup();
        let process_service = if !events.has_ready_processes()
            && !events.has_writable_processes()
            && !events.has_child_status_processes()
        {
            WaitProcessService::Poll
        } else {
            WaitProcessService::Ready(events)
        };
        Self {
            notification_wakeup,
            masked: false,
            process_service,
        }
    }

    /// Construct post-`SelectTurn::Switched` activity without widening an empty
    /// masked event set back to an unmasked `WaitProcessService::Poll` over all
    /// live processes (attested GNU Emacs 31.1 R1B1 / R1C,
    /// `src/process.c:5605-5625, 5964-6005`).
    fn from_masked_select_events(events: ProcessWaitEvents) -> Self {
        Self {
            notification_wakeup: events.has_notification_wakeup(),
            masked: true,
            process_service: WaitProcessService::Ready(events),
        }
    }

    /// Post-`SelectTurn::Switched` contended fallback: restrict polling to
    /// `select_mask` (R1B1/R1C) while preserving pre-r10 `PollContended`
    /// `has_external_activity() == false` so a contended zero-time poll does
    /// not spuriously flip `run_timers_after_block` (`#22572` L2).
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn from_contended_select_mask(select_mask: &[ProcessId]) -> Self {
        let mut events = ProcessWaitEvents::default();
        events.ready_processes.extend_from_slice(select_mask);
        events.writable_processes.extend_from_slice(select_mask);
        Self {
            notification_wakeup: false,
            masked: true,
            process_service: WaitProcessService::PollContendedMasked(events),
        }
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn has_notification_wakeup(&self) -> bool {
        self.notification_wakeup
    }

    fn is_masked(&self) -> bool {
        self.masked
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn has_external_activity(&self) -> bool {
        self.notification_wakeup
            || matches!(
                &self.process_service,
                WaitProcessService::Ready(events)
                    if events.has_ready_processes()
                        || events.has_writable_processes()
                        || events.has_child_status_processes()
            )
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn into_process_service(self) -> WaitProcessService {
        self.process_service
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
struct WaitTimeoutChoice {
    pub(crate) duration: Duration,
    pub(crate) finite_deadline_timeout: bool,
    pub(crate) shortened_by_timer: bool,
}

impl WaitTimeoutChoice {
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn run_timers_after_block(self, activity: &WaitBlockActivity, deadline_elapsed: bool) -> bool {
        if deadline_elapsed {
            return false;
        }

        self.shortened_by_timer || !self.finite_deadline_timeout || activity.has_external_activity()
    }
}

/// How the wait loop blocks for one iteration.
///
/// When a wait poller exists (the normal case on every OS) we block on it —
/// GNU's single `pselect` equivalent — watching input notifications and/or
/// process fds as the request requires (`Poller`). Without a poller (creation
/// failed / headless) we fall back to an explicit degraded primitive.
#[derive(Debug, PartialEq, Eq)]
enum WaitBlock {
    /// Zero timeout: service immediately, don't block.
    Poll,
    /// Block on the unified poller with the given interest.
    Poller(ProcessWaitBackendInterest),
    /// Block directly on the host-input channel (`recv_timeout`), ignoring
    /// process fds. Used when no poller exists, or when host input is wanted
    /// but process output is not *and* live process fds exist — polling those
    /// with no interest would spin (they stay readable), so we wait on the
    /// channel instead.
    HostInputChannel,
    /// No poller: poll process output via a short sleep + harvest all live.
    ProcessOutputSleep,
    /// No poller, pure timeout: blind sleep.
    Sleep,
}

/// Stage-4 W5/E13 upper extension trait over the eval-owned type.
#[doc(hidden)]
pub trait WaitContextExt {
    fn service_wait_request_once(&mut self, request: &WaitRequest) -> Result<(), Flow>;

    fn service_input_pending_without_timers(&mut self) -> Result<(), Flow>;

    fn service_input_pending_with_timers(
        &mut self,
    ) -> Result<neovm_eval::emacs_core::eval::GuiBoundaryServiceActivity, Flow>;

    fn service_read_char_preliminary_redisplay(
        &mut self,
        idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy,
        redisplay_phase: neovm_eval::emacs_core::eval::keyboard::ReadCharRedisplayPhase,
    ) -> Result<(), Flow>;

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    fn service_timers_with_redisplay(&mut self) -> Result<(), Flow>;

    fn service_timers_without_redisplay(&mut self) -> Result<(), Flow>;

    fn swallow_events(&mut self, do_display: bool) -> Result<(), Flow>;

    fn service_wait_request_once_outcome(
        &mut self,
        request: &WaitRequest,
    ) -> Result<WaitServiceOutcome, Flow>;

    #[cfg(feature = "test-support")]
    fn service_wait_request_first_pass_for_test(
        &mut self,
        request: &WaitRequest,
    ) -> Result<WaitServiceOutcome, Flow>;

    #[cfg(feature = "test-support")]
    fn service_wait_request_source_events_outcome_for_test(
        &mut self,
        request: &WaitRequest,
        events: ProcessWaitEvents,
    ) -> Result<WaitServiceOutcome, Flow>;

    #[cfg(feature = "test-support")]
    fn service_wait_request_block_activity_for_test(
        &mut self,
        request: &WaitRequest,
        activity: WaitBlockActivity,
        run_timers: bool,
    ) -> Result<WaitServiceOutcome, Flow>;

    fn wait_for_tls_handshake(&mut self, id: ProcessId) -> Result<(), Flow>;

    fn wait_reading_process_output(&mut self, request: WaitRequest)
    -> Result<WaitCompletion, Flow>;

    fn wait_for_process_output(
        &mut self,
        request: ProcessOutputWaitRequest,
    ) -> Result<ProcessOutputWaitOutcome, Flow>;

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    fn wait_until(&mut self, deadline: Instant) -> Result<(), Flow>;

    fn wait_for_duration_until_timer_deadline(
        &mut self,
        duration: Duration,
        timer_deadline: GnuTimerTimestamp,
    ) -> Result<(), Flow>;

    fn wait_for_resize_ack_until(&mut self, deadline: Instant) -> Result<bool, Flow>;

    #[cfg(any(test, feature = "test-support"))]
    fn wait_for_command_input(
        &mut self,
        deadline: Option<Instant>,
    ) -> Result<CommandInputWaitOutcome, Flow>;

    fn wait_for_command_input_with_idle_policy(
        &mut self,
        deadlines: CommandInputDeadlines,
        idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy,
    ) -> Result<CommandInputWaitOutcome, Flow>;

    fn block_for_wait_request(
        &mut self,
        request: &WaitRequest,
        wait_time: Duration,
        fd_release_guard: &mut neovm_eval::emacs_core::eval::WaitFdClaimReleaseGuard,
    ) -> Result<WaitBlockActivity, Flow>;

    fn green_resumed_select_activity(&self, select_mask: &[ProcessId]) -> WaitBlockActivity;

    fn next_gnu_timer_timeout(&self, timer_deadline: Option<GnuTimerTimestamp>)
    -> Option<Duration>;

    fn wait_block(&self, request: &WaitRequest, wait_time: Duration) -> WaitBlock;
}

// A phase can defer status publication only inside the wait loop that will
// perform the corresponding MINIMUM turn.
trait WaitProcessLoopExt {
    fn run_cml_nonblocking_pass(
        &mut self,
        request: &WaitRequest,
        scratch: WaitWakeScratch,
    ) -> Result<WaitServiceOutcome, Flow>;

    fn wait_request_target_terminated(&self, request: &WaitRequest) -> bool;

    fn requeued_command_input_for_wait_request(&self, request: &WaitRequest) -> WaitCommandInput;

    fn record_and_notify_status_changes(
        &mut self,
        request: &WaitRequest,
        site: WaitStatusNotifySite,
    ) -> Result<ProcessOutputServiceOutcome, Flow>;

    fn wait_reading_process_output_inner(
        &mut self,
        request: WaitRequest,
    ) -> Result<WaitCompletion, Flow>;
}

/// GNU `wait_reading_process_output` (`src/process.c:5561-5565`):
/// `wait_proc && !EQ (wait_proc->status, Qrun) && !connecting_status (wait_proc->status)`.
/// Unlike `wait_request_target_terminated`, this gates strictly on the GNU
/// status predicate and does not include a live `TlsHandshake` whose handshake
/// state retired while the process is still running.
fn wait_request_target_status_ended(
    context: &neovm_eval::emacs_core::eval::Context,
    request: &WaitRequest,
) -> bool {
    request
        .target_pid()
        .is_some_and(|pid| process_status_ends_wait_for_pid(context, pid))
}

fn process_status_ends_wait_for_pid(
    context: &neovm_eval::emacs_core::eval::Context,
    pid: ProcessId,
) -> bool {
    context
        .processes()
        .get(pid)
        .is_none_or(super::process::process_status_ends_target_wait)
}

/// GNU `wait_reading_process_output` (`src/process.c:5563-5601`): drain only
/// `wait_proc->infd` until exhausted, without polling sibling processes.
fn drain_terminated_target_output(
    context: &mut neovm_eval::emacs_core::eval::Context,
    target: ProcessId,
) -> Result<ProcessOutputServiceOutcome, Flow> {
    let mut total = ProcessOutputServiceOutcome::default();
    let target_only = ProcessOutputServiceRequest::target_only(target);
    for _ in 0..MAX_MINIMUM_DRAIN_PASSES {
        let drained = context.poll_process_output_for_service_request(&target_only)?;
        total.absorb(drained);
        if !drained.has_any_process_activity() && !drained.has_serviced_activity() {
            break;
        }
    }
    Ok(total)
}

/// After-select notification owns its redraw before a bounded wait can
/// return DeadlineElapsed. Folding the activity into completion afterward
/// cannot repair a callback's display debt (GNU process.c:5554-5555, 5854-5855).
/// Keep the sealed notification-site token required by the underlying call.
fn record_notify_and_redisplay_status_changes(
    context: &mut neovm_eval::emacs_core::eval::Context,
    request: &WaitRequest,
    site: WaitStatusNotifySite,
) -> Result<ProcessOutputServiceOutcome, Flow> {
    let notified = context.record_and_notify_status_changes(request, site)?;
    if request.redisplay && notified.has_serviced_activity() {
        context.redisplay()?;
    }
    Ok(notified)
}

impl WaitContextExt for neovm_eval::emacs_core::eval::Context {
    fn service_wait_request_once(&mut self, request: &WaitRequest) -> Result<(), Flow> {
        let _ = self.service_wait_request_once_outcome(request)?;
        Ok(())
    }

    fn service_input_pending_without_timers(&mut self) -> Result<(), Flow> {
        self.service_wait_request_once(&WaitRequest::input_pending_without_timers())
    }

    fn service_input_pending_with_timers(
        &mut self,
    ) -> Result<neovm_eval::emacs_core::eval::GuiBoundaryServiceActivity, Flow> {
        use neovm_eval::emacs_core::eval::GuiBoundaryServiceActivity;
        // timer_check also drains safe callbacks. Preserve their display
        // opportunity without branding them as fired timers for wait completion.
        let safe_callbacks_pending = self.has_pending_safe_funcalls();
        let outcome =
            self.service_wait_request_once_outcome(&WaitRequest::input_pending_with_timers())?;
        Ok(
            if safe_callbacks_pending
                || outcome.has_timer_activity()
                || outcome.ran_process_callbacks()
            {
                GuiBoundaryServiceActivity::CallbacksRan
            } else {
                GuiBoundaryServiceActivity::Idle
            },
        )
    }

    /// GNU read_char checks for pending input with timer service before its
    /// preliminary redisplay (keyboard.c:2693-2721, 12042-12052). Keep the
    /// phases together so display hooks see timer changes and timer-created
    /// unread events, while process and special-input service stays afterward.
    fn service_read_char_preliminary_redisplay(
        &mut self,
        idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy,
        redisplay_phase: neovm_eval::emacs_core::eval::keyboard::ReadCharRedisplayPhase,
    ) -> Result<(), Flow> {
        // GNU's initial-frame and inhibit guards are inside redisplay, not
        // around timer-aware detection (xdisp.c:17369-17387). Neither guard
        // suppresses this timer-only pass; it preserves the current idle epoch.
        // GNU `read_char` -> `timer_check` (`src/keyboard.c:2693-2721`) does not
        // poll `maybe_quit`; keep any pending `QuitRequest` intact for
        // `read_char`'s atomic `QuitClaim`. Any C-g landing while a timer or
        // redisplay `:eval` actually executes Lisp is claimed by
        // `Context::run_main_lisp_in_read_char` (#18052 F6).
        let mut timer_request = WaitRequest::timer_service(false);
        timer_request.quit = WaitQuitPolicy::PreserveForReadChar;
        let timers = self.service_wait_request_once_outcome(&timer_request)?;
        // GNU `read_char` (`src/keyboard.c:2700-2721`, `:12042-12053`):
        // `detect_input_pending_run_timers(0)` runs due timers without forcing
        // display; if input became pending while `input_was_pending` is set,
        // skip redisplay.
        self.pull_ready_host_events_into_pending_queue()?;
        let input_pending = self.has_pending_read_char_host_input();
        let skip_for_pending_input = input_pending && self.input_was_pending();
        // A native maintenance deadline resumes this read; it is not GNU's
        // next read_char entry. Actual timer callbacks still own a redisplay
        // unless input stays pending under `input_was_pending`.
        if !skip_for_pending_input
            && (redisplay_phase
                == neovm_eval::emacs_core::eval::keyboard::ReadCharRedisplayPhase::Preliminary
                || timers.has_timer_activity())
        {
            self.set_input_was_pending(input_pending);
            self.redisplay_for_input_wait()?;
        }

        // Initial batch frames suppress display, including redisplay caused
        // by service, while retaining the input/process service pass.
        let mut request = WaitRequest::service_once(self.input_wait_redisplay_allowed());
        // Do not take another timer snapshot before read_char's unread-event
        // and deadline checks. A timer created by the batch above belongs to
        // a later wait pass (GNU keyboard.c:4911-4943, 2992-3010, 3061-3064).
        request.timers = TimerWaitPolicy::Suppress;
        request.quit = WaitQuitPolicy::PreserveForReadChar;
        request.idle_policy = idle_policy;
        self.service_wait_request_once(&request)
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    fn service_timers_with_redisplay(&mut self) -> Result<(), Flow> {
        self.service_wait_request_once(&WaitRequest::timer_service(true))
    }

    fn service_timers_without_redisplay(&mut self) -> Result<(), Flow> {
        let mut request = WaitRequest::timer_service(false);
        request.quit = WaitQuitPolicy::PreserveForReadChar;
        self.service_wait_request_once(&request)
    }

    /// Mirrors GNU `swallow_events (bool do_display)` (`src/keyboard.c:4675-4686`),
    /// `get_input_pending (READABLE_EVENTS_DO_TIMERS_NOW)` (`src/keyboard.c:8049-8063`),
    /// and `readable_events (READABLE_EVENTS_DO_TIMERS_NOW)` (`src/keyboard.c:3637-3714`).
    ///
    /// Uniform owner rule across every timer-servicing wait path (`sit-for`,
    /// `sleep-for`, `accept-process-output`, `input-pending-p`, `redisplay`):
    /// ungated across Main, Green workers, and `ParallelActive` owners (the
    /// latter hold the serial `WorldTurn` lock via `ParallelClass::World`).
    /// All owners share the World's `CommandLoop` (`timers_run`, `keyboard`,
    /// `idle_start_time`) and `HostInputReceiver`, and route host-affine events
    /// through `Context::host_route_tier()`.
    fn swallow_events(&mut self, do_display: bool) -> Result<(), Flow> {
        // GNU `swallow_events` (`src/keyboard.c:4675-4686`) never re-syncs
        // `current_kboard`; frame/terminal switches already own kboard sync,
        // keeping the fast and slow paths identical after `select_input_terminal_kboard`.
        //
        // GNU `process_special_events ()` (`src/keyboard.c:4679`):
        // stage ready transport and thread events without discarding readable
        // command input or servicing internal media/presentation frontend
        // events (`PresentationRetired`, `LayoutInvalidated`,
        // `ImageStateChanged`). Internal frontend events stay queued for
        // command-loop / input-wait servicing so `Fredisplay` neither mutates
        // `media_generation` ahead of its own layout pass (breaking
        // cursor-only replay on unrelated async tool-bar decodes) nor loses
        // `ImageStateChanged`'s host half while `display_host` is taken.
        self.pull_ready_host_events_for_swallow_events()?;

        let old_timers_run = self.timers_run();
        // GNU `get_input_pending (READABLE_EVENTS_DO_TIMERS_NOW)` (`src/keyboard.c:8052-8060`):
        // `input_pending = (!NILP (Vquit_flag) || readable_events (flags));`
        // Short-circuit on `quit-flag` BEFORE `readable_events` / `timer_check`.
        //
        // GNU only runs a second `readable_events` pass after `gobble_input()`
        // when `!input_pending && (!interrupt_input || interrupts_deferred)`.
        // On Linux TTY/X11 (`interrupt_input == true`), input arrives
        // asynchronously and GNU runs `timer_check()` once per `swallow_events`
        // call. When no timer actually ran (`timers_run == old_timers_run`),
        // the trailing redisplay check is already false and we skip the
        // redundant second event pull and readability scan.
        if self.quit_flag_value().is_nil() {
            // GNU `readable_events (READABLE_EVENTS_DO_TIMERS_NOW)` (`src/keyboard.c:3639-3640`):
            // run `timer_check ()` before checking low-level readable events.
            let _ = self.service_pending_timers_with_wait_policy(false)?;
            if self.timers_run() != old_timers_run {
                self.pull_ready_host_events_for_swallow_events()?;
                if do_display && !self.has_pending_readable_events() {
                    // GNU `swallow_events` (`src/keyboard.c:4684-4685`):
                    // `redisplay_preserve_echo_area (7)`.
                    self.redisplay()?;
                }
            }
        }
        Ok(())
    }

    fn service_wait_request_once_outcome(
        &mut self,
        request: &WaitRequest,
    ) -> Result<WaitServiceOutcome, Flow> {
        self.run_cml_nonblocking_pass(request, WaitWakeScratch::for_poll())
    }

    #[cfg(feature = "test-support")]
    fn service_wait_request_first_pass_for_test(
        &mut self,
        request: &WaitRequest,
    ) -> Result<WaitServiceOutcome, Flow> {
        debug_assert!(request.target_pid().is_none());
        self.run_cml_nonblocking_pass(request, WaitWakeScratch::for_first_pass())
    }

    #[cfg(feature = "test-support")]
    fn service_wait_request_source_events_outcome_for_test(
        &mut self,
        request: &WaitRequest,
        events: ProcessWaitEvents,
    ) -> Result<WaitServiceOutcome, Flow> {
        debug_assert!(request.target_pid().is_none());
        self.service_wait_request_block_activity_for_test(
            request,
            WaitBlockActivity::from_source_events(events),
            true,
        )
    }

    #[cfg(feature = "test-support")]
    fn service_wait_request_block_activity_for_test(
        &mut self,
        request: &WaitRequest,
        activity: WaitBlockActivity,
        run_timers: bool,
    ) -> Result<WaitServiceOutcome, Flow> {
        debug_assert!(request.target_pid().is_none());
        self.run_cml_nonblocking_pass(
            request,
            WaitWakeScratch::for_post_block(request, activity, run_timers, false),
        )
    }

    fn wait_for_tls_handshake(&mut self, id: ProcessId) -> Result<(), Flow> {
        let mut request = WaitRequest::accept_target_process_output_with_timers(
            ProcessOutputWaitTiming::Forever,
            id,
            false,
        );
        request.processes = ProcessWaitPolicy::TlsHandshake(id);
        request.redisplay = true;
        self.wait_reading_process_output(request).map(|_| ())
    }

    fn wait_reading_process_output(
        &mut self,
        request: WaitRequest,
    ) -> Result<WaitCompletion, Flow> {
        // A reentrant wait must not repeatedly wake on its suspended caller's
        // TLS descriptor. 用栈托管 NackGuard 保证正常返回、Flow 展开或 panic 均恢复轮询。
        let candidates = self.processes().tls_handshake_process_ids();
        let suspended: Vec<_> = candidates
            .into_iter()
            .filter(|&id| {
                request.processes != ProcessWaitPolicy::TlsHandshake(id)
                    && self.processes_mut().suspend_tls_handshake_polling(id)
            })
            .collect();
        let mut tls_guard = neomacs_cml::NackGuard::new(
            (&mut *self, suspended),
            |(ctx, suspended), _| {
                for id in suspended {
                    ctx.processes_mut().resume_tls_handshake_polling(id);
                }
            },
        );
        let mut depth_guard = tls_guard
            .state_mut()
            .0
            .enter_wait_reading_process_output_depth();
        depth_guard
            .context_mut()
            .wait_reading_process_output_inner(request)
    }

    fn wait_for_process_output(
        &mut self,
        request: ProcessOutputWaitRequest,
    ) -> Result<ProcessOutputWaitOutcome, Flow> {
        self.wait_reading_process_output(WaitRequest::accept_process_output_request(request))
            .map(ProcessOutputWaitOutcome::from_completion)
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    fn wait_until(&mut self, deadline: Instant) -> Result<(), Flow> {
        let _ = self.wait_reading_process_output(WaitRequest::sleep_until(deadline))?;
        Ok(())
    }

    fn wait_for_duration_until_timer_deadline(
        &mut self,
        duration: Duration,
        timer_deadline: GnuTimerTimestamp,
    ) -> Result<(), Flow> {
        let _ = self.wait_reading_process_output(
            WaitRequest::sleep_for_duration_until_timer_deadline(duration, timer_deadline),
        )?;
        Ok(())
    }

    fn wait_for_resize_ack_until(&mut self, deadline: Instant) -> Result<bool, Flow> {
        let completion = self.wait_reading_process_output(WaitRequest::resize_ack(deadline))?;
        Ok(completion == WaitCompletion::SpecialInputActivity)
    }

    #[cfg(any(test, feature = "test-support"))]
    fn wait_for_command_input(
        &mut self,
        deadline: Option<Instant>,
    ) -> Result<CommandInputWaitOutcome, Flow> {
        self.wait_for_command_input_with_idle_policy(
            CommandInputDeadlines::caller_only(deadline),
            neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy::Manage,
        )
    }

    fn wait_for_command_input_with_idle_policy(
        &mut self,
        deadlines: CommandInputDeadlines,
        idle_policy: neovm_eval::emacs_core::eval::keyboard::IdleTransitionPolicy,
    ) -> Result<CommandInputWaitOutcome, Flow> {
        let now = Instant::now();
        let mut request = if let Some(caller) = deadlines.caller {
            WaitRequest::read_command_input_until(caller)
        } else {
            WaitRequest::read_command_input_forever()
        };
        request.extra_deadlines = CommandInputDeadlines {
            caller: None,
            ..deadlines
        };
        request.idle_policy = idle_policy;
        if let Some(expired) = request.expired_caller_completion(now) {
            return Ok(command_input_outcome_from_completion(expired));
        }
        self.wait_reading_process_output(request)
            .map(command_input_outcome_from_completion)
    }

    fn block_for_wait_request(
        &mut self,
        request: &WaitRequest,
        wait_time: Duration,
        fd_release_guard: &mut neovm_eval::emacs_core::eval::WaitFdClaimReleaseGuard,
    ) -> Result<WaitBlockActivity, Flow> {
        use neomacs_cml::NackGuard;

        // GNU computes this thread's select masks afresh for each select
        // (src/process.c:585-676): reads that a wait of another thread
        // withheld for a lock or claim that now admits this one go back into
        // the poller.
        super::process::types::rearm_lock_admitted_reads(self);
        // GNU `thread_select`: other Lisp threads run during the wait.
        // Mark Main idle in `read_char` ONLY across the non-Lisp wait window
        // (`green_select_switch` and the OS wait block) so parallel owners can
        // claim keyboard `C-g` while Main is parked in `read_char` (#18052 F5/S4).
        let read_char_idle = matches!(request.quit, WaitQuitPolicy::PreserveForReadChar);
        let prev_idle = read_char_idle.then(|| self.set_read_char_idle_state(true));
        let mut idle_guard = NackGuard::new((&mut *self, prev_idle), |(ctx, prev), _| {
            if let Some(prev) = prev {
                ctx.set_read_char_idle_state(prev);
            }
        });
        let interest =
            request.to_fd_wait_interest(idle_guard.state().0.active_keyboard_terminal_id());
        let wait_time = match idle_guard.state_mut().0.green_select_switch_with_interest(
            wait_time,
            interest,
            Some(fd_release_guard),
        )? {
            neovm_eval::emacs_core::eval::SelectTurn::Switched => {
                // Re-arm ONLY process fds in this wait's select mask (claimed by
                // this thread or its explicit `just-this-one` target) BEFORE
                // zero-time decoding so `green_resumed_select_activity` sees ready
                // masked fds immediately without reading descriptors whose lock
                // changed while this thread was parked (attested GNU Emacs 31.1
                // R1B1 / R1C, `src/process.c:5605-5625, 5964-6005`).
                let select_mask = super::process::types::rearm_claimed_reads_for_resumed_select(
                    idle_guard.state_mut().0,
                    request.resumed_select_process_mask(),
                );
                return Ok(idle_guard
                    .state()
                    .0
                    .green_resumed_select_activity(&select_mask));
            }
            neovm_eval::emacs_core::eval::SelectTurn::Block(wait_time) => wait_time,
        };
        // A simulated worker's finite select (`accept-process-output`,
        // `sit-for`, and any other `wait_reading_process_output` timeout)
        // must not occupy the one OS thread. The caller that released the
        // global lock continues. `thread-signal` does not wake the park
        // (src/thread.c:974-982). A poll or a forever wait stays here.
        if idle_guard.state().0.threads().current_thread_id() != 0
            && !idle_guard.state_mut().0.green_threads_running()
            && !idle_guard.state().0.green_runtime_started()
        {
            if let Some(remaining) = request.deadline.remaining(Instant::now()) {
                if !remaining.is_zero() {
                    return Err(neovm_value::error::Flow::thread_blocked(
                        neovm_eval::emacs_core::threads::make_sleep_blocker(
                            remaining.as_secs_f64(),
                        ),
                        neovm_value::value::Value::NIL,
                    ));
                }
            }
        }
        // The simulated backend has one OS thread, so the release
        // `thread_select` performs (src/thread.c:613-643) is its only
        // chance to run created workers and resume unblocked waiters.
        // Green (Baton and parallel owners) and no-thread cases skip this.
        if !idle_guard.state().0.green_runtime_started() {
            // Simulated threads execute Lisp on this OS thread, so drop the
            // non-Lisp idle marker before running `sim_release_point`.
            if read_char_idle {
                idle_guard.state_mut().0.set_read_char_idle_state(false);
            }
            idle_guard
                .state_mut()
                .0
                .sim_release_point(neovm_eval::emacs_core::threads::SimReleasePoint::Select)?;
            if read_char_idle {
                idle_guard.state_mut().0.set_read_char_idle_state(true);
            }
        }
        // GNU FD_CLRs skipping channels for this one select and bounds that
        // select by the minimum `read_output_delay` (src/process.c:5684-5709).
        let defer_adaptive = request.services_process_output()
            && request.target_process().is_none()
            && !wait_time.is_zero();
        let suspended = if defer_adaptive {
            super::process::types::suspend_skipping_adaptive_reads(
                idle_guard.state().0.processes(),
            )
        } else {
            Vec::new()
        };
        let _fd_block_guard = if !wait_time.is_zero() {
            idle_guard
                .state_mut()
                .0
                .green_fd_wait_claim_for_block(interest, Some(fd_release_guard))
        } else {
            None
        };
        // 栈托管 NackGuard：无论 already_ready 早退、正常返回还是 Flow 异常展开，
        // 均在 _fd_block_guard 释放前确定性恢复 adaptive read 跳过标记。
        let mut adaptive_guard = NackGuard::new(
            (&mut *idle_guard.state_mut().0, suspended),
            |(ctx, suspended), _| {
                if !suspended.is_empty() {
                    super::process::types::restore_skipping_adaptive_reads(
                        ctx.processes_mut(),
                        &suspended,
                    );
                }
            },
        );
        if _fd_block_guard
            .as_ref()
            .is_some_and(|g| g.outcome().already_ready)
        {
            return Ok(WaitBlockActivity::poll());
        }
        // Central F6 blocking-wait boundary: `block_for_wait_request` is the
        // one OS wait primitive under `read-event`, `read-char`, idle input
        // wait, `sleep-for`, `sit-for`, and `accept-process-output`.
        let ctx = &mut *adaptive_guard.state_mut().0;
        let block_kind = ctx.wait_block(request, wait_time);
        match block_kind {
            WaitBlock::Poll => Ok(WaitBlockActivity::poll()),
            WaitBlock::Poller(interest) => {
                // Mirror GNU: while blocked reading a command key,
                // `waiting-for-user-input-p` must report t.
                let prev_waiting = request.sets_waiting_for_user_input().then(|| {
                    let prev = ctx.waiting_for_user_input();
                    ctx.set_waiting_for_user_input(true);
                    prev
                });
                let mut waiting_guard = NackGuard::new((ctx, prev_waiting), |(ctx, prev), _| {
                    if let Some(prev) = prev {
                        ctx.set_waiting_for_user_input(prev);
                    }
                });
                let ctx = &mut *waiting_guard.state_mut().0;
                let snapshot = if interest.wants_processes() {
                    ctx.processes().snapshot_wait_interests()
                } else {
                    Default::default()
                };
                let raw_events = ctx.with_reclaim_suspended_for_wait_backend(
                    "block_for_wait_request::poller",
                    |backend| backend.wait_for_events_snapshot(&snapshot, wait_time, interest),
                );
                #[cfg(any(test, feature = "test-support"))]
                if let Some(events) = &raw_events {
                    ctx.processes()
                        .observe_native_connect_writable_for_test(events);
                }
                let activity = match raw_events {
                    Some(events) => {
                        if events.has_child_status_processes()
                            || (events.has_notification_wakeup()
                                && crate::emacs_core::os_signal::child_signal_seen())
                        {
                            ctx.green_wake_selects_for_os_signal();
                        }
                        WaitBlockActivity::from_source_events(events)
                    }
                    None => WaitBlockActivity::poll_contended(),
                };
                Ok(activity)
            }
            WaitBlock::HostInputChannel => ctx
                .wait_for_next_host_input_event(wait_time, request.sets_waiting_for_user_input())
                .map(|_| WaitBlockActivity::poll()),
            WaitBlock::ProcessOutputSleep => {
                let snapshot = ctx.processes().snapshot_wait_interests();
                let raw_events = ctx.with_reclaim_suspended_for_wait_backend(
                    "block_for_wait_request::process_output_sleep",
                    |backend| {
                        backend.wait_for_events_snapshot(
                            &snapshot,
                            wait_time,
                            ProcessWaitBackendInterest::ProcessesOnly,
                        )
                    },
                );
                #[cfg(any(test, feature = "test-support"))]
                if let Some(events) = &raw_events {
                    ctx.processes()
                        .observe_native_connect_writable_for_test(events);
                }
                let events = match raw_events {
                    Some(events) => events,
                    None => {
                        let fallback_sleep = wait_time.min(Duration::from_millis(10));
                        ctx.with_reclaim_suspended_for_os_wait(
                            "block_for_wait_request::process_output_sleep_fallback",
                            |_| {
                                std::thread::sleep(fallback_sleep);
                            },
                        );
                        ProcessWaitEvents::ready_processes(ctx.processes().live_process_ids())
                    }
                };
                Ok(WaitBlockActivity::from_source_events(events))
            }
            WaitBlock::Sleep => {
                ctx.with_reclaim_suspended_for_os_wait("block_for_wait_request::sleep", |_| {
                    std::thread::sleep(wait_time);
                });
                Ok(WaitBlockActivity::ready_processes(Vec::new()))
            }
        }
    }

    /// Decode readiness only after the Green owner reacquired the Baton.
    /// The idle scheduler observes raw OS events without borrowing the World.
    /// Process registrations are level-triggered, so a zero-time decode
    /// recovers writable connect/TLS interest as well as readable output.
    #[cold]
    #[inline(never)]
    fn green_resumed_select_activity(&self, select_mask: &[ProcessId]) -> WaitBlockActivity {
        self.processes()
            .wait_for_backend_events(
                Duration::ZERO,
                ProcessWaitBackendInterest::NotificationsAndProcesses,
            )
            .map_or_else(
                || {
                    // Shared OS poller is momentarily leased by `IdleScheduler` /
                    // `NativeMain`: fall back to nonblocking polling ONLY for
                    // the fds in THIS wait's select mask (never for unclaimed
                    // descriptors whose lock changed while this thread was
                    // parked; attested GNU Emacs 31.1 R1B1 / R1C), preserving
                    // pre-r10 `has_external_activity() == false` (`#22572` L2).
                    WaitBlockActivity::from_contended_select_mask(select_mask)
                },
                |mut events| {
                    // For any ready/writable process fd NOT in THIS wait's
                    // select mask: withhold it on the shared OS poller (preventing
                    // `MainNative` spin) and wake ONLY an existing parked
                    // `waiting_thread` claim holder (never waking an unclaimed
                    // fd's siblings; attested GNU Emacs 31.1 R1A/R1B1/R1C).
                    // Note (N1): latching `ready_pending = true` on a
                    // writable-only out-of-mask fd is intentional so a
                    // deferred connect/write never loses its wakeup if the
                    // holder exits before draining (at most one bounded empty
                    // `already_ready` pass on the next claim).
                    for &pid in events
                        .ready_processes
                        .iter()
                        .chain(events.writable_processes.iter())
                    {
                        if !select_mask.contains(&pid) {
                            self.green_fd_wait_withhold_claimed_process(pid);
                            self.green_fd_wait_wake_parked_claim_holder(pid);
                        }
                    }
                    // Restrict I/O readiness to the fds in THIS wait's select mask
                    // (GNU `Available` / `Writeok`, src/process.c:5964-6005). Keep
                    // `child_status_processes` and `notified` unfiltered: GNU
                    // unconditionally sets `child_signal_read_fd` in `Available`
                    // (`src/process.c:5633-5636`).
                    events
                        .ready_processes
                        .retain(|pid| select_mask.contains(pid));
                    events
                        .writable_processes
                        .retain(|pid| select_mask.contains(pid));
                    WaitBlockActivity::from_masked_select_events(events)
                },
            )
    }

    fn next_gnu_timer_timeout(
        &self,
        timer_deadline: Option<GnuTimerTimestamp>,
    ) -> Option<Duration> {
        let ordinary = self.next_ordinary_gnu_timer_timeout_before(timer_deadline);
        let idle = self.next_idle_gnu_timer_timeout();

        match (ordinary, idle) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(timeout), None) | (None, Some(timeout)) => Some(timeout),
            (None, None) => None,
        }
    }

    /// Choose how to block for one wait-loop iteration. See [`WaitBlock`].
    ///
    /// With a poller present (the normal case) this is GNU's single `pselect`:
    /// we accept input notifications whenever the request reads host input and
    /// the process fds whenever it services process output. The one wrinkle is
    /// `(host input, no process output)` while process fds are live: the poller
    /// is level-triggered, so polling readable-but-unserviced process fds with
    /// no interest would spin — there we block on the input channel instead.
    fn wait_block(&self, request: &WaitRequest, wait_time: Duration) -> WaitBlock {
        if wait_time.is_zero() {
            return WaitBlock::Poll;
        }

        let wants_input = request.waits_for_host_input();
        let wants_processes = request.services_process_output();

        if self.processes().has_wait_notification_backend() {
            use ProcessWaitBackendInterest::{
                NotificationsAndProcesses, NotificationsOnly, ProcessesOnly,
            };
            return match (wants_input, wants_processes) {
                (true, true) => WaitBlock::Poller(NotificationsAndProcesses),
                (true, false) => {
                    if self.processes().live_process_ids().is_empty() {
                        WaitBlock::Poller(NotificationsOnly)
                    } else if self.has_host_input() {
                        // Live process fds we won't service → channel, no spin.
                        WaitBlock::HostInputChannel
                    } else {
                        // No channel to drain; watch the live process fds.
                        WaitBlock::Poller(ProcessesOnly)
                    }
                }
                // Process output, or a pure timeout (sleep-for / sit-for timer
                // service): register notification interest too, so a cross-thread
                // `Poller::notify()` returns the block. For example, the input
                // bridge raises it on C-g and also sets `quit_requested`; the wait loop
                // then re-iterates and `maybe_quit()` raises Quit within one
                // iteration. This is neomacs' analogue of GNU's SIGINT
                // interrupting `pselect` inside `sleep-for` (read_kbd == 0): the
                // wait does not COMPLETE on the staged key (sleep-for's
                // `completes_on_command_input()` is false), it only wakes to
                // re-check the quit flag, and the key is reconciled later by the
                // command loop.
                (false, _) => WaitBlock::Poller(NotificationsAndProcesses),
            };
        }

        // No poller (creation failed / headless): explicit degraded fallbacks.
        if wants_input && self.has_host_input() {
            WaitBlock::HostInputChannel
        } else if wants_processes {
            WaitBlock::ProcessOutputSleep
        } else {
            WaitBlock::Sleep
        }
    }
}

// The default bodies above are the implementation; this binds them to the
// upper-layer type that owns the state.

/// 单轮非阻塞服务（`FirstPass` / `PostBlock` / `MinimumDrain` / `Poll`）的纯 Rust 暂存态。
///
/// 绝不跨越外层等待循环持久化任何裸 OS 句柄或 Lisp GC 根；高优先级 Lisp 回调胜出时，
/// `WaitNack::InvalidateProcessScratch` 将旧的非掩码 `Ready(events)` 降级为轮询（GNU `process.c:6016-6034`）。
#[derive(Default)]
struct WaitWakeScratch {
    after_block_status: Option<WaitStatusNotifySite>,
    notification_wakeup: bool,
    post_block_requeued_checked: bool,
    special_serviced: bool,
    timers_pending: bool,
    staged_input_checked: bool,
    quit_serviced: bool,
    before_block_status: Option<WaitStatusNotifySite>,
    redisplay_before_block_status: bool,
    minimum_drain_enabled: bool,
    process_service: Option<WaitProcessService>,
    process_service_masked: bool,
    incremental_budget: u8,
    special_input: SpecialInputServiceOutcome,
    outcome: WaitServiceOutcome,
}

impl WaitWakeScratch {
    fn for_poll() -> Self {
        Self {
            post_block_requeued_checked: true,
            timers_pending: true,
            process_service: Some(WaitProcessService::Poll),
            incremental_budget: MAX_INCREMENTAL_NOTICES_PER_PASS,
            ..Self::default()
        }
    }

    fn for_first_pass() -> Self {
        Self {
            before_block_status: Some(WaitStatusNotifySite::before_the_block()),
            minimum_drain_enabled: true,
            ..Self::for_poll()
        }
    }

    fn for_post_block(
        request: &WaitRequest,
        activity: WaitBlockActivity,
        allow_timers: bool,
        run_after_block_status: bool,
    ) -> Self {
        let mut outcome = WaitServiceOutcome::default();
        outcome.handshake_ready = match (request.processes, &activity.process_service) {
            (
                ProcessWaitPolicy::TlsHandshake(id),
                WaitProcessService::Ready(events) | WaitProcessService::PollContendedMasked(events),
            ) => {
                events.ready_processes_ref().contains(&id)
                    || events.writable_processes_ref().contains(&id)
            }
            (ProcessWaitPolicy::TlsHandshake(_), WaitProcessService::PollContended) => true,
            _ => false,
        };
        Self {
            after_block_status: run_after_block_status.then(WaitStatusNotifySite::after_the_block),
            notification_wakeup: activity.has_notification_wakeup(),
            timers_pending: allow_timers,
            minimum_drain_enabled: true,
            process_service_masked: activity.is_masked(),
            process_service: Some(activity.into_process_service()),
            incremental_budget: MAX_INCREMENTAL_NOTICES_PER_PASS,
            outcome,
            ..Self::default()
        }
    }

    fn for_minimum_drain(ctx: &mut neovm_eval::emacs_core::eval::Context) -> Result<Self, Flow> {
        let service = if ctx.processes().has_wait_notification_backend() {
            let activity = ctx
                .processes()
                .wait_for_backend_events(Duration::ZERO, ProcessWaitBackendInterest::ProcessesOnly)
                .map_or_else(
                    WaitBlockActivity::poll_contended,
                    WaitBlockActivity::from_source_events,
                );
            if activity.has_notification_wakeup() {
                let _ = ctx.stage_next_host_input_event_if_available()?;
            }
            activity.into_process_service()
        } else {
            WaitProcessService::Poll
        };
        Ok(Self {
            before_block_status: Some(WaitStatusNotifySite::before_the_block()),
            redisplay_before_block_status: true,
            minimum_drain_enabled: true,
            process_service: Some(service),
            incremental_budget: 0,
            ..Self::for_poll()
        })
    }

    fn ensure_quit_serviced(
        &mut self,
        ctx: &mut neovm_eval::emacs_core::eval::Context,
        request: &WaitRequest,
    ) -> Result<(), Flow> {
        if !self.quit_serviced {
            self.quit_serviced = true;
            request.quit.service(ctx)?;
        }
        Ok(())
    }

    fn dispatch_special_input(
        &mut self,
        ctx: &mut neovm_eval::emacs_core::eval::Context,
        request: &WaitRequest,
    ) -> Result<(), Flow> {
        self.special_serviced = true;
        ctx.drain_eval_tasks();
        ctx.stage_pending_thread_events()?;
        if request.services_special_input() {
            let special = ctx
                .service_wait_request_special_input_events_with_idle_policy(request.idle_policy)?;
            self.special_input = self.special_input.merge(special);
            self.outcome.absorb_special_input_activity(special);
        }
        Ok(())
    }

    fn dispatch_due_timers(
        &mut self,
        ctx: &mut neovm_eval::emacs_core::eval::Context,
        request: &WaitRequest,
    ) -> Result<(), Flow> {
        self.timers_pending = false;
        let safe_callbacks_pending = ctx.has_pending_safe_funcalls();
        self.outcome
            .record_timer_activity(ctx.service_pending_timers_with_wait_policy(false)?);
        if safe_callbacks_pending {
            self.special_input = self.special_input.after_callback();
        }
        self.quit_serviced = true;
        request.quit.service(ctx)
    }

    fn dispatch_process_status(
        &mut self,
        ctx: &mut neovm_eval::emacs_core::eval::Context,
        request: &WaitRequest,
        site: WaitStatusNotifySite,
        redisplay_status: bool,
        wrap_read_char: bool,
    ) -> Result<(), Flow> {
        let run = |ctx: &mut neovm_eval::emacs_core::eval::Context| {
            if redisplay_status {
                record_notify_and_redisplay_status_changes(ctx, request, site)
            } else {
                ctx.record_and_notify_status_changes(request, site)
            }
        };
        let notified =
            if wrap_read_char && matches!(request.quit, WaitQuitPolicy::PreserveForReadChar) {
                ctx.run_main_lisp_in_read_char(run)?
            } else {
                run(ctx)?
            };
        self.outcome.absorb_process_activity(notified);
        Ok(())
    }

    fn dispatch_process_io(
        &mut self,
        ctx: &mut neovm_eval::emacs_core::eval::Context,
        request: &WaitRequest,
        process_service: WaitProcessService,
    ) -> Result<(), Flow> {
        let mut process_request = request.process_output_service_request();
        if self.minimum_drain_enabled
            && matches!(
                request.processes,
                ProcessWaitPolicy::Target(_) | ProcessWaitPolicy::TargetOnly(_)
            )
        {
            process_request = process_request.with_minimum_drain(WaitMinimumDrain(()));
        }
        let output = match process_service {
            WaitProcessService::Poll => {
                ctx.poll_process_output_for_service_request(&process_request)?
            }
            WaitProcessService::PollContended => {
                ctx.poll_process_output_with_writable_for_service_request(&process_request)?
            }
            WaitProcessService::Ready(events) | WaitProcessService::PollContendedMasked(events) => {
                ctx.poll_ready_process_output_for_service_request(events, &process_request)?
            }
        };
        if process_request.minimum_drain().is_some() && output.has_target_process_activity() {
            self.outcome.target_drain = WaitTargetDrain::Minimum;
        }
        self.outcome.absorb_process_activity(output);
        Ok(())
    }

    fn dispatch_incremental_notice(
        &mut self,
        ctx: &mut neovm_eval::emacs_core::eval::Context,
        notice: neovm_eval::host_effect::wake::IncrementalHostNotice,
    ) -> Result<(), Flow> {
        use neovm_eval::host_effect::wake::IncrementalHostNotice;
        self.incremental_budget = self.incremental_budget.saturating_sub(1);
        let need_redisplay = if let Some(handler) =
            ctx.processes_mut().take_incremental_notice_handler()
        {
            let mut guard = neomacs_cml::NackGuard::new(
                (&mut *ctx, Some(handler)),
                |(ctx, mut slot), _| {
                    if let Some(h) = slot.take() {
                        ctx.processes_mut().restore_incremental_notice_handler(h);
                    }
                },
            );
            let (ctx_ref, slot) = guard.state_mut();
            let h = slot.as_mut().expect("incremental notice handler present");
            h(ctx_ref, notice)?
        } else {
            match notice {
                IncrementalHostNotice::ViewReady { .. } => true,
                IncrementalHostNotice::NeedHostEffect { .. } => false,
            }
        };
        self.outcome.record_incremental_activity(need_redisplay);
        Ok(())
    }

    fn finalize_redisplay(
        &mut self,
        ctx: &mut neovm_eval::emacs_core::eval::Context,
        request: &WaitRequest,
    ) -> Result<(), Flow> {
        if let Some(query) = request.keyboard.input_query()
            && ctx.stage_pending_command_input_for_wait_request(query)?
        {
            self.outcome
                .record_command_input_pending(WaitCommandInput::Staged);
            if request.needs_redisplay_after_command_input(self.special_input) {
                ctx.redisplay()?;
            }
            return Ok(());
        }
        if request.needs_redisplay_after_service(self.special_input, self.outcome) {
            let pure_process_activity = self.outcome.ran_process_callbacks()
                && !self.special_input.redisplay_needed()
                && !self.outcome.has_timer_activity()
                && !self.outcome.needs_incremental_redisplay();
            let coalescable_wait = !matches!(request.deadline, WaitDeadline::Poll)
                && request.target_process().is_none();
            let within_coalesce_window = pure_process_activity
                && coalescable_wait
                && ctx.processes().last_process_redisplay().is_some_and(|last| {
                    Instant::now().saturating_duration_since(last)
                        < PROCESS_REDISPLAY_COALESCE_INTERVAL
                });
            if within_coalesce_window {
                self.outcome.deferred_process_redisplay = true;
            } else {
                ctx.redisplay()?;
                if self.outcome.ran_process_callbacks() {
                    ctx.processes_mut().note_process_redisplay(Instant::now());
                }
            }
        }
        Ok(())
    }
}

/// 底层等待主循环的四阶段显式状态机（状态携带各自所有权数据，非法状态不可表示）。
enum WaitLoopPhase {
    FirstPass,
    Waiting,
    PostBlock {
        activity: WaitBlockActivity,
        wait_timeout: WaitTimeoutChoice,
        zero_wait_skips: Vec<ProcessId>,
    },
    MinimumDrain {
        completion: WaitCompletion,
        passes_left: usize,
        from_post_block: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassSrc {
    AfterBlockStatus,
    PostBlockRequeued,
    SpecialInput,
    TimerDue,
    CommandInputRequeued,
    CommandInputStaged,
    BeforeBlockStatus,
    TargetTerminated,
    ProcessIo,
    IncrementalHostEffect,
    IncrementalViewReady,
}

#[derive(Clone, Copy)]
enum PassEvent {
    AfterBlockStatus(WaitStatusNotifySite),
    PostBlockRequeued,
    SpecialInput,
    TimerDue,
    CommandInputRequeued,
    CommandInputStaged,
    BeforeBlockStatus(WaitStatusNotifySite),
    TargetTerminated(ProcessId),
    /// 进程 I/O 服务载荷留在 `scratch.process_service`，保持 `PassEvent` 紧凑（24B）。
    ProcessIo,
    /// 后台增量副作用请求载荷留在 `ProcessIdState::incremental_mailbox`，保持 `PassEvent` 紧凑且轮询无副作用。
    IncrementalHostEffect,
    /// 后台增量视图就绪通知载荷留在 `ProcessIdState::incremental_mailbox`，保持 `PassEvent` 紧凑且轮询无副作用。
    IncrementalViewReady,
    PassComplete,
}

const _: () = assert!(std::mem::size_of::<PassEvent>() <= 24);

struct NonblockingPassBackend<'a> {
    ctx: &'a mut neovm_eval::emacs_core::eval::Context,
    request: &'a WaitRequest,
    scratch: &'a mut WaitWakeScratch,
}

impl NonblockingPassBackend<'_> {
    /// 高优先级 Lisp 回调胜出或异常展开时使过期的进程 `Ready(events)` 快照失效（GNU `process.c:6025-6034`）；
    /// `SelectTurn::Switched` 的受限掩码保持受限，绝不扩宽为全量轮询（R1B1/R1C）。
    fn invalidate_process_scratch(&mut self, reason: neomacs_cml::NackReason) {
        use neomacs_cml::NackReason;
        match reason {
            NackReason::Unwound | NackReason::Closed => self.scratch.process_service = None,
            NackReason::LostChoice | NackReason::Cancelled | NackReason::TimedOut => {
                if !self.scratch.process_service_masked
                    && let Some(WaitProcessService::Ready(events)) = &self.scratch.process_service
                {
                    self.scratch.process_service = Some(if events.has_writable_processes() {
                        WaitProcessService::PollContended
                    } else {
                        WaitProcessService::Poll
                    });
                }
            }
        }
    }
}

impl neomacs_cml::CmlBackend for NonblockingPassBackend<'_> {
    type Time = ();
    type Source = PassSrc;
    type Payload = PassEvent;
    type Error = Flow;

    #[inline]
    fn now(&mut self) {}

    fn try_poll(&mut self, source: PassSrc, _now: ()) -> Result<Option<PassEvent>, Flow> {
        match source {
            PassSrc::AfterBlockStatus => {
                let Some(site) = self.scratch.after_block_status.take() else {
                    return Ok(None);
                };
                // 纯 Rust 记录子进程退出；仅确有未通知变化时胜出，维持 ledger 198 且避免无谓 nack。
                let _ = self.ctx.processes_mut().record_child_status_changes(site);
                let has_work = self.ctx.processes().has_unnotified_status_change()
                    || crate::emacs_core::os_signal::child_signal_seen();
                Ok(has_work.then_some(PassEvent::AfterBlockStatus(site)))
            }
            PassSrc::PostBlockRequeued => {
                if self.scratch.post_block_requeued_checked {
                    return Ok(None);
                }
                self.scratch.post_block_requeued_checked = true;
                if self.scratch.notification_wakeup {
                    self.scratch.notification_wakeup = false;
                    let _ = self.ctx.stage_next_host_input_event_if_available()?;
                }
                Ok((self
                    .ctx
                    .requeued_command_input_for_wait_request(self.request)
                    == WaitCommandInput::Requeued)
                    .then_some(PassEvent::PostBlockRequeued))
            }
            PassSrc::SpecialInput => Ok((!self.scratch.special_serviced
                && self
                    .ctx
                    .has_pending_special_input_work(self.request.services_special_input()))
            .then_some(PassEvent::SpecialInput)),
            PassSrc::TimerDue => Ok((self.scratch.timers_pending
                && self.request.runs_timers()
                && self.ctx.has_due_gnu_timer_or_safe_funcall())
            .then_some(PassEvent::TimerDue)),
            PassSrc::CommandInputRequeued => Ok((self
                .ctx
                .requeued_command_input_for_wait_request(self.request)
                == WaitCommandInput::Requeued)
                .then_some(PassEvent::CommandInputRequeued)),
            PassSrc::CommandInputStaged => {
                let quit_char_counts = self.ctx.has_pending_quit_char_for_read_char()
                    && (self.request.sets_waiting_for_user_input()
                        || (self.request.completes_on_command_input()
                            && self.ctx.is_inhibit_quit_live()));
                Ok((!self.scratch.staged_input_checked
                    && self.request.keyboard.input_query().is_some()
                    && (quit_char_counts || self.ctx.has_pending_command_input_candidate()))
                .then_some(PassEvent::CommandInputStaged))
            }
            PassSrc::BeforeBlockStatus => {
                let Some(site) = self.scratch.before_block_status.take() else {
                    return Ok(None);
                };
                let _ = self.ctx.processes_mut().record_child_status_changes(site);
                let has_work = self.ctx.processes().has_unnotified_status_change()
                    || crate::emacs_core::os_signal::child_signal_seen();
                Ok(has_work.then_some(PassEvent::BeforeBlockStatus(site)))
            }
            PassSrc::TargetTerminated => Ok(self
                .scratch
                .process_service
                .is_some()
                .then(|| {
                    self.request
                        .target_pid()
                        .filter(|&pid| process_status_ends_wait_for_pid(self.ctx, pid))
                })
                .flatten()
                .map(PassEvent::TargetTerminated)),
            PassSrc::ProcessIo => Ok(self
                .scratch
                .process_service
                .is_some()
                .then_some(PassEvent::ProcessIo)),
            PassSrc::IncrementalHostEffect => Ok((self.request.redisplay
                && self.scratch.incremental_budget > 0
                && self.ctx.processes().has_pending_incremental_host_effect())
            .then_some(PassEvent::IncrementalHostEffect)),
            PassSrc::IncrementalViewReady => Ok((self.request.redisplay
                && self.scratch.incremental_budget > 0
                && self.ctx.processes().has_pending_incremental_view_ready())
            .then_some(PassEvent::IncrementalViewReady)),
        }
    }

    fn wait_until(
        &mut self,
        _min_deadline: Option<()>,
        _armed_sources: &[PassSrc],
    ) -> Result<neomacs_cml::WaitStatus, Flow> {
        unreachable!("非阻塞 pass 始终武装 P5 PassComplete 保底臂，不会进入阻塞")
    }
}

fn flush_deferred_process_redisplay(
    ctx: &mut neovm_eval::emacs_core::eval::Context,
    deferred: &mut bool,
) -> Result<(), Flow> {
    if *deferred {
        *deferred = false;
        ctx.redisplay()?;
        ctx.processes_mut().note_process_redisplay(Instant::now());
    }
    Ok(())
}

fn notify_after_block_status(
    ctx: &mut neovm_eval::emacs_core::eval::Context,
    request: &WaitRequest,
) -> Result<ProcessOutputServiceOutcome, Flow> {
    let run = |ctx: &mut neovm_eval::emacs_core::eval::Context| {
        record_notify_and_redisplay_status_changes(
            ctx,
            request,
            WaitStatusNotifySite::after_the_block(),
        )
    };
    if matches!(request.quit, WaitQuitPolicy::PreserveForReadChar) {
        ctx.run_main_lisp_in_read_char(run)
    } else {
        run(ctx)
    }
}

fn with_adaptive_skip_guard<T>(
    ctx: &mut neovm_eval::emacs_core::eval::Context,
    skips: Vec<ProcessId>,
    f: impl FnOnce(&mut neovm_eval::emacs_core::eval::Context) -> Result<T, Flow>,
) -> Result<T, Flow> {
    let mut guard = neomacs_cml::NackGuard::new(
        (&mut *ctx, skips),
        |(ctx, skips), _| {
            if !skips.is_empty() {
                ctx.processes_mut().clear_adaptive_read_skips(&skips);
            }
        },
    );
    f(guard.state_mut().0)
}

fn classify_pass_completion(
    ctx: &mut neovm_eval::emacs_core::eval::Context,
    request: &WaitRequest,
    outcome: &mut WaitServiceOutcome,
) -> Result<Option<WaitCompletion>, Flow> {
    outcome.record_command_input_pending(ctx.requeued_command_input_for_wait_request(request));
    if request.completes_on_command_input()
        && !outcome.has_command_input_pending()
        && let Some(query) = request.keyboard.input_query()
        && ctx.stage_pending_command_input_for_wait_request(query)?
    {
        outcome.record_command_input_pending(WaitCommandInput::Staged);
    }
    if !outcome.has_command_input_pending()
        && ctx.has_pending_quit_char_for_read_char()
        && (request.sets_waiting_for_user_input()
            || (request.completes_on_command_input() && ctx.is_inhibit_quit_live()))
    {
        outcome.record_command_input_pending(WaitCommandInput::Staged);
    }
    Ok(request.completion_for(*outcome))
}

impl WaitProcessLoopExt for neovm_eval::emacs_core::eval::Context {
    /// 通过细粒度 Tagless Final CML（[`Cml`] + [`CmlInterpreter::sync`]）优先级仲裁驱动一轮非阻塞等待服务：
    /// `P1 AfterBlockStatus / PostBlockRequeued` > `P2 SpecialInput` >
    /// `P3 TimerDue / CommandInputRequeued / CommandInputStaged` >
    /// `P4 BeforeBlockStatus / TargetTerminated / with_nack(ProcessIo) / IncrementalHostEffect` >
    /// `P5 IncrementalViewReady / PassComplete`。
    fn run_cml_nonblocking_pass(
        &mut self,
        request: &WaitRequest,
        mut scratch: WaitWakeScratch,
    ) -> Result<WaitServiceOutcome, Flow> {
        use self::cml_interp::{NonblockingPassInterp, NonblockingPassMod};
        use neomacs_cml::prelude::*;

        loop {
            let event = {
                let mut interp = NonblockingPassInterp(NonblockingPassBackend {
                    ctx: self,
                    request,
                    scratch: &mut scratch,
                });
                let c = NonblockingPassMod::<NonblockingPassBackend<'_>>::NEW;
                // 必须用 `move` 按值捕获 0 字节 ZST 模块 witness，避免按引用捕获产生 8 字节堆分配。
                let pass_expr = c.guard(move |b| {
                    c.choose([
                        c.opt(b.scratch.after_block_status.is_some().then(|| {
                            c.base(EventPriority::UserInput, PassSrc::AfterBlockStatus)
                        })),
                        c.opt((!b.scratch.post_block_requeued_checked).then(|| {
                            c.base(EventPriority::UserInput, PassSrc::PostBlockRequeued)
                        })),
                        c.opt((!b.scratch.special_serviced).then(|| {
                            c.base(EventPriority::SystemNotification, PassSrc::SpecialInput)
                        })),
                        c.opt((b.scratch.timers_pending && b.request.runs_timers()).then(|| {
                            c.base(EventPriority::Timer, PassSrc::TimerDue)
                        })),
                        c.base(EventPriority::Timer, PassSrc::CommandInputRequeued),
                        c.opt(
                            (!b.scratch.staged_input_checked
                                && b.request.keyboard.input_query().is_some())
                            .then(|| {
                                c.base(EventPriority::Timer, PassSrc::CommandInputStaged)
                            }),
                        ),
                        c.opt(b.scratch.before_block_status.is_some().then(|| {
                            c.base(EventPriority::ProcessIo, PassSrc::BeforeBlockStatus)
                        })),
                        c.opt(b.scratch.process_service.is_some().then(|| {
                            c.choose([
                                c.base(EventPriority::ProcessIo, PassSrc::TargetTerminated),
                                c.with_nack(
                                    c.base(EventPriority::ProcessIo, PassSrc::ProcessIo),
                                    |b, reason| {
                                        b.invalidate_process_scratch(reason);
                                    },
                                ),
                            ])
                        })),
                        c.opt(
                            (b.request.redisplay
                                && b.scratch.incremental_budget > 0
                                && b.ctx.processes().has_pending_incremental_host_effect())
                            .then(|| {
                                c.base(EventPriority::ProcessIo, PassSrc::IncrementalHostEffect)
                            }),
                        ),
                        c.opt(
                            (b.request.redisplay
                                && b.scratch.incremental_budget > 0
                                && b.ctx.processes().has_pending_incremental_view_ready())
                            .then(|| {
                                c.base(EventPriority::Render, PassSrc::IncrementalViewReady)
                            }),
                        ),
                        c.always(EventPriority::Render, PassEvent::PassComplete),
                    ])
                });
                match interp.sync(pass_expr) {
                    Ok(ev) => ev,
                    Err(CmlSyncError::Backend(flow)) => return Err(flow),
                    Err(CmlSyncError::NoArmedEvents | CmlSyncError::TooManyNackScopes) => {
                        unreachable!("非阻塞 pass 始终武装 PassComplete 且仅 1 层 nack")
                    }
                }
            };

            // Step 5: Lisp 安全点分发当前唯一胜出事件。
            match event {
                PassEvent::AfterBlockStatus(site) => {
                    scratch.dispatch_process_status(self, request, site, true, true)?;
                }
                PassEvent::PostBlockRequeued => {
                    request.quit.service(self)?;
                    scratch
                        .outcome
                        .record_command_input_pending(WaitCommandInput::Requeued);
                    return Ok(scratch.outcome);
                }
                PassEvent::SpecialInput => scratch.dispatch_special_input(self, request)?,
                PassEvent::TimerDue => scratch.dispatch_due_timers(self, request)?,
                PassEvent::CommandInputRequeued => {
                    scratch.ensure_quit_serviced(self, request)?;
                    if request.needs_redisplay_after_service(scratch.special_input, scratch.outcome)
                    {
                        self.redisplay()?;
                    }
                    scratch.outcome.record_command_input_pending(
                        self.requeued_command_input_for_wait_request(request),
                    );
                    return Ok(scratch.outcome);
                }
                PassEvent::CommandInputStaged => {
                    // 按 GNU process.c:5903-5916 / keyboard.c:12074-12085，物理键盘输入在
                    // SpecialInput（swallow_events）与到期定时器之后、BeforeBlockStatus 与
                    // ProcessIo 之前抢占返回；若队首仅含被过滤事件则标记已查并继续进入 P4。
                    scratch.staged_input_checked = true;
                    let quit_char_counts = self.has_pending_quit_char_for_read_char()
                        && (request.sets_waiting_for_user_input()
                            || (request.completes_on_command_input()
                                && self.is_inhibit_quit_live()));
                    let staged = if quit_char_counts {
                        true
                    } else if let Some(query) = request.keyboard.input_query() {
                        self.stage_pending_command_input_for_wait_request(query)?
                    } else {
                        false
                    };
                    if staged {
                        scratch.ensure_quit_serviced(self, request)?;
                        if request.redisplay
                            && (scratch.special_input.redisplay_needed()
                                || scratch.outcome.has_timer_activity())
                        {
                            self.redisplay()?;
                        }
                        scratch
                            .outcome
                            .record_command_input_pending(WaitCommandInput::Staged);
                        return Ok(scratch.outcome);
                    }
                }
                PassEvent::BeforeBlockStatus(site) => {
                    scratch.ensure_quit_serviced(self, request)?;
                    let redisplay = scratch.redisplay_before_block_status;
                    scratch.dispatch_process_status(self, request, site, redisplay, false)?;
                }
                PassEvent::TargetTerminated(target) => {
                    scratch.ensure_quit_serviced(self, request)?;
                    scratch.process_service = None;
                    let drained = drain_terminated_target_output(self, target)?;
                    scratch.outcome.target_drain = WaitTargetDrain::Finished;
                    scratch.outcome.absorb_process_activity(drained);
                }
                PassEvent::ProcessIo => {
                    if let Some(service) = scratch.process_service.take() {
                        scratch.ensure_quit_serviced(self, request)?;
                        scratch.dispatch_process_io(self, request, service)?;
                    }
                }
                PassEvent::IncrementalHostEffect => {
                    if let Some((buffer_id, req)) = self.processes().pop_incremental_host_effect() {
                        scratch.ensure_quit_serviced(self, request)?;
                        scratch.dispatch_incremental_notice(
                            self,
                            neovm_eval::host_effect::wake::IncrementalHostNotice::NeedHostEffect {
                                buffer_id,
                                req,
                            },
                        )?;
                    }
                }
                PassEvent::IncrementalViewReady => {
                    if let Some(buffer_id) = self.processes().pop_incremental_view_ready() {
                        scratch.ensure_quit_serviced(self, request)?;
                        scratch.dispatch_incremental_notice(
                            self,
                            neovm_eval::host_effect::wake::IncrementalHostNotice::ViewReady {
                                buffer_id,
                            },
                        )?;
                    }
                }
                PassEvent::PassComplete => {
                    scratch.ensure_quit_serviced(self, request)?;
                    scratch.finalize_redisplay(self, request)?;
                    return Ok(scratch.outcome);
                }
            }
        }
    }

    fn wait_request_target_terminated(&self, request: &WaitRequest) -> bool {
        if let ProcessWaitPolicy::TlsHandshake(pid) = request.processes
            && !self.processes().has_pending_tls_handshake(pid)
        {
            return true;
        }
        wait_request_target_status_ended(self, request)
    }

    fn requeued_command_input_for_wait_request(&self, request: &WaitRequest) -> WaitCommandInput {
        if request.completes_on_command_input() && self.peek_unread_command_event().is_some() {
            WaitCommandInput::Requeued
        } else {
            WaitCommandInput::None
        }
    }

    fn record_and_notify_status_changes(
        &mut self,
        request: &WaitRequest,
        site: WaitStatusNotifySite,
    ) -> Result<ProcessOutputServiceOutcome, Flow> {
        let target = request.target_process();
        let mut outcome = ProcessOutputServiceOutcome::default();
        for _ in 0..4 {
            let _stamped = self.processes_mut().record_child_status_changes(site);
            outcome.absorb(self.notify_processes_with_unnotified_status_change(target)?);
            if !crate::emacs_core::os_signal::child_signal_seen() {
                break;
            }
        }
        Ok(outcome)
    }

    fn wait_reading_process_output_inner(
        &mut self,
        request: WaitRequest,
    ) -> Result<WaitCompletion, Flow> {
        use self::cml_interp::{BlockingWaitInterp, BlockingWaitMod};
        use neomacs_cml::prelude::*;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum BlockWaitSrc {
            PendingQuitChar,
            OsBlock,
        }

        /// 阻塞等待结算结果：`Blocked` 的实际载荷留在 `pending_block`，保持本枚举仅 2 字节。
        #[derive(Clone, Copy)]
        enum BlockWaitTurn {
            Immediate(WaitCompletion),
            FlushCoalescedRedisplay,
            ZeroTimeoutBlock { shortened_by_timer: bool },
            Blocked,
        }

        struct BlockingWaitCmlBackend<'a> {
            ctx: &'a mut neovm_eval::emacs_core::eval::Context,
            request: &'a WaitRequest,
            fd_release_guard: &'a mut neovm_eval::emacs_core::eval::WaitFdClaimReleaseGuard,
            turn_now: Instant,
            effective_finite_deadline: Option<Instant>,
            gnu_timer_at: Option<Instant>,
            pending_block: Option<(WaitBlockActivity, WaitTimeoutChoice)>,
        }

        impl CmlBackend for BlockingWaitCmlBackend<'_> {
            type Time = Instant;
            type Source = BlockWaitSrc;
            type Payload = BlockWaitTurn;
            type Error = Flow;

            #[inline]
            fn now(&mut self) -> Instant {
                self.turn_now
            }

            #[inline]
            fn try_poll(
                &mut self,
                source: BlockWaitSrc,
                _now: Instant,
            ) -> Result<Option<BlockWaitTurn>, Flow> {
                match source {
                    BlockWaitSrc::PendingQuitChar => Ok((self.request.sets_waiting_for_user_input()
                        && self.ctx.has_pending_quit_char_for_read_char())
                    .then_some(BlockWaitTurn::Immediate(
                        WaitCompletion::CommandInputPending,
                    ))),
                    BlockWaitSrc::OsBlock => {
                        Ok(self.pending_block.is_some().then_some(BlockWaitTurn::Blocked))
                    }
                }
            }

            fn wait_until(
                &mut self,
                min_deadline: Option<Instant>,
                _armed_sources: &[BlockWaitSrc],
            ) -> Result<WaitStatus, Flow> {
                let base_timeout = self.request.base_timeout(self.turn_now);
                let wait_time = min_deadline.map_or(base_timeout, |at| {
                    at.saturating_duration_since(self.turn_now)
                        .min(base_timeout)
                });
                let choice = WaitTimeoutChoice {
                    duration: wait_time,
                    finite_deadline_timeout: self
                        .effective_finite_deadline
                        .is_some_and(|d| min_deadline == Some(d)),
                    shortened_by_timer: self
                        .gnu_timer_at
                        .is_some_and(|t| t.saturating_duration_since(self.turn_now) < base_timeout),
                };
                let activity = self.ctx.block_for_wait_request(
                    self.request,
                    wait_time,
                    self.fd_release_guard,
                )?;
                self.pending_block = Some((activity, choice));
                Ok(WaitStatus::Woke)
            }
        }

        let mut fd_release_guard = self.new_wait_fd_claim_release_guard();
        let prev_wait_proc_nbytes_read = request
            .target_pid()
            .map(|pid| self.processes().nbytes_read(pid));
        let mut deferred_process_redisplay = false;
        let mut phase = WaitLoopPhase::FirstPass;

        loop {
            match phase {
                WaitLoopPhase::FirstPass | WaitLoopPhase::PostBlock { .. } => {
                    let (from_post_block, mut outcome) = match phase {
                        WaitLoopPhase::PostBlock {
                            activity,
                            wait_timeout,
                            zero_wait_skips,
                        } => (
                            true,
                            with_adaptive_skip_guard(self, zero_wait_skips, |ctx| {
                                let elapsed = request.any_caller_deadline_elapsed(Instant::now());
                                let allow_timers =
                                    wait_timeout.run_timers_after_block(&activity, elapsed);
                                let scratch = WaitWakeScratch::for_post_block(
                                    &request,
                                    activity,
                                    allow_timers,
                                    true,
                                );
                                ctx.run_cml_nonblocking_pass(&request, scratch)
                            })?,
                        ),
                        WaitLoopPhase::FirstPass => {
                            let skips = if matches!(request.deadline, WaitDeadline::Poll)
                                && request.target_process().is_none()
                            {
                                self.processes().skipping_adaptive_read_ids()
                            } else {
                                Vec::new()
                            };
                            (
                                false,
                                with_adaptive_skip_guard(self, skips, |ctx| {
                                    ctx.run_cml_nonblocking_pass(
                                        &request,
                                        WaitWakeScratch::for_first_pass(),
                                    )
                                })?,
                            )
                        }
                        WaitLoopPhase::Waiting | WaitLoopPhase::MinimumDrain { .. } => {
                            unreachable!()
                        }
                    };

                    if outcome.deferred_process_redisplay {
                        deferred_process_redisplay = true;
                    } else if request.redisplay
                        && (outcome.ran_process_callbacks()
                            || outcome.has_timer_activity()
                            || outcome.has_special_input_activity()
                            || outcome.needs_incremental_redisplay())
                    {
                        deferred_process_redisplay = false;
                    }

                    let completion = classify_pass_completion(self, &request, &mut outcome)?;
                    if from_post_block && outcome.target_drain == WaitTargetDrain::Finished {
                        flush_deferred_process_redisplay(self, &mut deferred_process_redisplay)?;
                        return Ok(completion.unwrap_or(WaitCompletion::TargetProcessTerminated));
                    }
                    if let Some(completion) = completion {
                        if outcome.target_drain != WaitTargetDrain::Finished
                            && request.needs_minimum_process_drain_before_completion(
                                completion, outcome,
                            )
                        {
                            phase = WaitLoopPhase::MinimumDrain {
                                completion,
                                passes_left: MAX_MINIMUM_DRAIN_PASSES,
                                from_post_block,
                            };
                            continue;
                        }
                        if deferred_process_redisplay
                            && completion == WaitCompletion::DisplayActivity
                        {
                            phase = WaitLoopPhase::Waiting;
                            continue;
                        }
                        if from_post_block
                            && !(completion == WaitCompletion::CommandInputPending
                                && !outcome.ran_process_callbacks())
                        {
                            let late = notify_after_block_status(self, &request)?;
                            outcome.absorb_process_activity(late);
                        }
                        if completion != WaitCompletion::CommandInputPending {
                            flush_deferred_process_redisplay(self, &mut deferred_process_redisplay)?;
                        }
                        return Ok(completion);
                    }
                    if let (Some(pid), Some(prev)) =
                        (request.target_pid(), prev_wait_proc_nbytes_read)
                        && self.processes().nbytes_read(pid) != prev
                    {
                        flush_deferred_process_redisplay(self, &mut deferred_process_redisplay)?;
                        return Ok(WaitCompletion::ProcessActivity);
                    }
                    if outcome.target_drain == WaitTargetDrain::Finished
                        || self.wait_request_target_terminated(&request)
                    {
                        if from_post_block {
                            let late = record_notify_and_redisplay_status_changes(
                                self,
                                &request,
                                WaitStatusNotifySite::after_the_block(),
                            )?;
                            outcome.absorb_process_activity(late);
                        }
                        flush_deferred_process_redisplay(self, &mut deferred_process_redisplay)?;
                        return Ok(WaitCompletion::TargetProcessTerminated);
                    }
                    if !from_post_block {
                        let first_now = Instant::now();
                        if request.poll_or_deadline_elapsed(first_now) {
                            flush_deferred_process_redisplay(self, &mut deferred_process_redisplay)?;
                            return Ok(request
                                .expired_caller_completion(first_now)
                                .unwrap_or(WaitCompletion::DeadlineElapsed));
                        }
                    }
                    phase = WaitLoopPhase::Waiting;
                }

                WaitLoopPhase::MinimumDrain {
                    completion,
                    passes_left,
                    from_post_block,
                } => {
                    let scratch = WaitWakeScratch::for_minimum_drain(self)?;
                    let mut drained = self.run_cml_nonblocking_pass(&request, scratch)?;
                    if drained.target_drain == WaitTargetDrain::NotSelected
                        && !drained.has_command_input_pending()
                    {
                        let late = record_notify_and_redisplay_status_changes(
                            self,
                            &request,
                            WaitStatusNotifySite::after_the_block(),
                        )?;
                        drained.absorb_process_activity(late);
                    }
                    if drained.target_drain == WaitTargetDrain::Finished
                        || !drained.has_any_process_activity()
                        || passes_left <= 1
                    {
                        if from_post_block && drained.target_drain != WaitTargetDrain::Finished {
                            let _ = notify_after_block_status(self, &request)?;
                        }
                        flush_deferred_process_redisplay(self, &mut deferred_process_redisplay)?;
                        return Ok(completion);
                    }
                    phase = WaitLoopPhase::MinimumDrain {
                        completion,
                        passes_left: passes_left - 1,
                        from_post_block,
                    };
                }

                WaitLoopPhase::Waiting => {
                    if request.sets_waiting_for_user_input()
                        && self.has_pending_quit_char_for_read_char()
                    {
                        return Ok(WaitCompletion::CommandInputPending);
                    }
                    request.quit.service(self)?;

                    let turn_now = Instant::now();
                    let effective_finite_deadline = request.effective_finite_deadline();
                    let coalesce_at = deferred_process_redisplay.then(|| {
                        self.processes()
                            .last_process_redisplay()
                            .map_or(turn_now, |last| last + PROCESS_REDISPLAY_COALESCE_INTERVAL)
                    });
                    let gnu_timer_at = request
                        .runs_timers()
                        .then(|| {
                            self.next_gnu_timer_timeout(request.effective_timer_deadline(turn_now))
                                .and_then(|d| turn_now.checked_add(d))
                        })
                        .flatten();
                    let periodic_poll_at = (request.runs_timers()
                        && self.processes().needs_periodic_process_poll())
                    .then(|| turn_now + Duration::from_millis(100));
                    let adaptive_read_at = (request.services_process_output()
                        && request.target_process().is_none())
                    .then(|| self.processes().adaptive_read_timeout())
                    .flatten()
                    .and_then(|d| turn_now.checked_add(d));

                    let c = BlockingWaitMod::<BlockingWaitCmlBackend<'_>>::NEW;
                    let wait_expr = c.choose([
                        c.base(EventPriority::Critical, BlockWaitSrc::PendingQuitChar),
                        c.base(EventPriority::UserInput, BlockWaitSrc::OsBlock),
                        c.opt_deadline(
                            EventPriority::Timer,
                            match request.deadline {
                                WaitDeadline::Until { instant, .. } => Some(instant),
                                WaitDeadline::Poll | WaitDeadline::Forever => None,
                            },
                            BlockWaitTurn::Immediate(WaitCompletion::DeadlineElapsed),
                        ),
                        c.opt_deadline(
                            EventPriority::Timer,
                            request.extra_deadlines.key_echo,
                            BlockWaitTurn::Immediate(WaitCompletion::KeyEchoDue),
                        ),
                        c.opt_deadline(
                            EventPriority::Timer,
                            request.extra_deadlines.idle_auto_save,
                            BlockWaitTurn::Immediate(WaitCompletion::IdleAutoSaveDue),
                        ),
                        c.opt_deadline(
                            EventPriority::Timer,
                            coalesce_at,
                            BlockWaitTurn::FlushCoalescedRedisplay,
                        ),
                        c.opt_deadline(
                            EventPriority::Timer,
                            gnu_timer_at,
                            BlockWaitTurn::ZeroTimeoutBlock {
                                shortened_by_timer: true,
                            },
                        ),
                        c.opt_deadline(
                            EventPriority::ProcessIo,
                            periodic_poll_at,
                            BlockWaitTurn::ZeroTimeoutBlock {
                                shortened_by_timer: false,
                            },
                        ),
                        c.opt_deadline(
                            EventPriority::ProcessIo,
                            adaptive_read_at,
                            BlockWaitTurn::ZeroTimeoutBlock {
                                shortened_by_timer: false,
                            },
                        ),
                        c.opt_deadline(
                            EventPriority::Render,
                            request.extra_deadlines.display_idle,
                            BlockWaitTurn::Immediate(WaitCompletion::DisplayIdleMaintenanceDue),
                        ),
                    ]);
                    let mut interp = BlockingWaitInterp(BlockingWaitCmlBackend {
                        ctx: self,
                        request: &request,
                        fd_release_guard: &mut fd_release_guard,
                        turn_now,
                        effective_finite_deadline,
                        gnu_timer_at,
                        pending_block: None,
                    });
                    let turn = match interp.sync(wait_expr) {
                        Ok(turn) => turn,
                        Err(CmlSyncError::Backend(flow)) => return Err(flow),
                        Err(CmlSyncError::NoArmedEvents | CmlSyncError::TooManyNackScopes) => {
                            unreachable!("阻塞等待始终武装 PendingQuitChar 与 OsBlock")
                        }
                    };
                    let blocked_payload = interp.pending_block.take();

                    match turn {
                        BlockWaitTurn::Immediate(completion) => {
                            if completion != WaitCompletion::CommandInputPending {
                                flush_deferred_process_redisplay(
                                    self,
                                    &mut deferred_process_redisplay,
                                )?;
                            }
                            return Ok(completion);
                        }
                        BlockWaitTurn::FlushCoalescedRedisplay => {
                            flush_deferred_process_redisplay(self, &mut deferred_process_redisplay)?;
                            if matches!(
                                (request.keyboard, request.deadline),
                                (KeyboardWaitPolicy::ReadCommandInput, WaitDeadline::Forever)
                            ) && request.extra_deadlines.is_empty()
                            {
                                return Ok(WaitCompletion::DisplayActivity);
                            }
                        }
                        BlockWaitTurn::ZeroTimeoutBlock { shortened_by_timer } => {
                            let zero_wait_skips = if request.target_process().is_none() {
                                self.processes().skipping_adaptive_read_ids()
                            } else {
                                Vec::new()
                            };
                            let activity = self.block_for_wait_request(
                                &request,
                                Duration::ZERO,
                                &mut fd_release_guard,
                            )?;
                            phase = WaitLoopPhase::PostBlock {
                                activity,
                                wait_timeout: WaitTimeoutChoice {
                                    duration: Duration::ZERO,
                                    finite_deadline_timeout: false,
                                    shortened_by_timer,
                                },
                                zero_wait_skips,
                            };
                        }
                        BlockWaitTurn::Blocked => {
                            let (activity, wait_timeout) = blocked_payload
                                .expect("OsBlock 胜出时 pending_block 必然就绪");
                            let zero_wait_skips = if wait_timeout.duration.is_zero()
                                && request.target_process().is_none()
                            {
                                self.processes().skipping_adaptive_read_ids()
                            } else {
                                Vec::new()
                            };
                            phase = WaitLoopPhase::PostBlock {
                                activity,
                                wait_timeout,
                                zero_wait_skips,
                            };
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "tests/fine_deadline.rs"]
mod fine_deadline_tests;
