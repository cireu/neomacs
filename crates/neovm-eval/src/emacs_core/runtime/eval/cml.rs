//! 栈托管零分配 Concurrent ML (`CML`) 组合子与底层单线程优先级调度引擎。
//!
//! 为 Neomacs 单线程事件循环与底层 `wait_reading_process_output` / `read_char`
//! 提供紧凑、零堆分配的一等事件同步抽象：
//! - [`NackGuard`]：栈托管线性负确认 RAII 守卫，覆盖所有早退、`Flow` 展开与 panic；
//! - [`CmlChoice`]：栈上 `SmallVec<[_; 8]>` 承载 `always`、`never`、`base`、`deadline`、
//!   `guard`、`wrap`、`with_nack`（支持 64 层 `u64` 位掩码嵌套）与任意模块组合；
//! - [`CmlReactor::sync`]：严格执行四步纯 Rust 调度（Step 1 懒展开 -> Step 2 按
//!   [`EventPriority`] 稳定轮询 -> Step 3 汇总 `min_deadline` 与去重源阻塞 -> Step 4
//!   按 LIFO 逆序触发落败臂 `NackReason::LostChoice` 并仅对胜出臂应用 `wrap`），
//!   Step 5 Lisp 安全点严格留在 `sync()` 之外。

use smallvec::SmallVec;

/// 单次 `CmlReactor::sync` 内支持的 `with_nack` 作用域上限（对应 `u64` 位掩码宽度）。
pub const MAX_NACK_SCOPES: usize = 64;

/// CML 多路选择（`choose`）的显式事件优先级层级（数值越小优先级越高）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EventPriority {
    /// P0 最高优先级：挂起 `C-g`、退出请求与未屏蔽中断信号。
    Critical = 0,
    /// P1 交互用户输入：键盘、宏、`unread-command-events`、IME 提交与目标进程终止排空。
    UserInput = 1,
    /// P2 系统状态与前端事件：窗口焦点/缩放、线程事件、`file-notify`、`dbus` 与 `eval_tasks`。
    SystemNotification = 2,
    /// P3 定时器域：调用者超时、回显、自动保存、重绘合并与 GNU 普通/空闲定时器。
    Timer = 3,
    /// P4 进程 I/O 域：子进程状态通知（Sentinel）、TLS 握手、进程读写（Filter/Accept）与轮询补偿。
    ProcessIo = 4,
    /// P5 最低优先级：显示空闲维护、`MINIMUM` 排空收敛、帧重绘与动画步进。
    Render = 5,
}

/// CML `withNack` 负确认回调触发原因。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NackReason {
    /// 同级 `choose` 竞争中另一分支胜出，当前分支落败被负确认。
    LostChoice,
    /// 显式取消（例如用户按 `C-g` 或被更高优先级分支抢占）。
    Cancelled,
    /// 等待超时（例如防抖或读键超时）。
    TimedOut,
    /// 作用域因异常控制流（Lisp `signal`/`throw` 等）非局部展开而退出。
    Unwound,
    /// 输入流结束、宏耗尽、无可执行分支或对应窗口/宿主关闭。
    Closed,
}

/// 零堆分配、栈托管的 CML `withNack` RAII 守卫。
///
/// - 正常完成调用 [`Self::commit`]：抑制 `on_nack` 并交回内部状态 `S`；
/// - 显式取消调用 [`Self::cancel`]：按给定 [`NackReason`] 触发一次 `on_nack`；
/// - 任意早退 / `?` / `Flow` 展开丢弃：[`Drop`] 自动按预设（默认 `Unwound`）触发一次 `on_nack`。
#[must_use = "NackGuard 必须被持有直至作用域结束并显式 commit() 或 cancel()"]
pub struct NackGuard<S, F: FnOnce(S, NackReason)> {
    inner: Option<(S, F)>,
    default_reason: NackReason,
}

impl<S, F: FnOnce(S, NackReason)> NackGuard<S, F> {
    #[inline]
    pub fn new(state: S, on_nack: F) -> Self {
        Self {
            inner: Some((state, on_nack)),
            default_reason: NackReason::Unwound,
        }
    }

    #[inline]
    pub fn state(&self) -> &S {
        &self.inner.as_ref().expect("NackGuard settled").0
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut S {
        &mut self.inner.as_mut().expect("NackGuard settled").0
    }

    #[inline]
    pub fn set_default_nack_reason(&mut self, reason: NackReason) {
        self.default_reason = reason;
    }

    #[inline]
    pub fn commit(mut self) -> S {
        self.inner.take().expect("NackGuard committed twice").0
    }

    #[inline]
    pub fn cancel(mut self, reason: NackReason) {
        if let Some((state, on_nack)) = self.inner.take() {
            on_nack(state, reason);
        }
    }
}

impl<S, F: FnOnce(S, NackReason)> Drop for NackGuard<S, F> {
    #[inline]
    fn drop(&mut self) {
        if let Some((state, on_nack)) = self.inner.take() {
            on_nack(state, self.default_reason);
        }
    }
}

/// [`CmlBackend::wait_until`] 的单次阻塞返回状态。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitStatus {
    /// 事件源或外部唤醒触发，回到 Step 2 按优先级重新轮询。
    Woke,
    /// 到达最早截止时间 `min_deadline`，回到 Step 2 结算到期时间臂。
    DeadlineElapsed,
}

/// [`CmlReactor::sync`] 错误类型。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CmlSyncError<E> {
    /// 后端在 `guard`、`try_poll` 或 `wait_until` 中返回错误（已按 LIFO 触发 `Unwound`）。
    Backend(E),
    /// 展开后没有任何可执行臂（例如仅含 `never`；已按 LIFO 触发 `Closed`）。
    NoArmedEvents,
    /// 单次 `sync()` 内 `with_nack` 超过 64 层上限（已按 LIFO 触发 `Unwound`）。
    TooManyNackScopes,
}

/// CML 同步等待后端：将时钟、事件源轮询、阻塞等待与负确认动作绑定到具体运行时。
pub trait CmlBackend {
    type Time: Copy + Ord + std::fmt::Debug;
    type Source: Copy + Eq + std::fmt::Debug;
    type Payload;
    type Nack: Copy;
    type Error;

    fn now(&mut self) -> Self::Time;

    fn try_poll(
        &mut self,
        source: Self::Source,
        now: Self::Time,
    ) -> Result<Option<Self::Payload>, Self::Error>;

    fn wait_until(
        &mut self,
        min_deadline: Option<Self::Time>,
        armed_sources: &[Self::Source],
    ) -> Result<WaitStatus, Self::Error>;

    /// Step 4a / 异常展开：按 LIFO 逆序结算落败或展开的 `with_nack` 令牌。
    fn on_nack(&mut self, _nack: Self::Nack, _reason: NackReason) {}
}

enum ArmKind<B: CmlBackend, Out> {
    Always(Option<Out>),
    Deadline {
        at: B::Time,
        out: Option<Out>,
    },
    Source {
        source: B::Source,
        wrap: fn(B::Payload) -> Out,
    },
}

struct ArmedBranch<B: CmlBackend, Out> {
    priority: EventPriority,
    owner_nack_mask: u64,
    kind: ArmKind<B, Out>,
}

/// 栈托管零分配 CML `choose` 选择集（≤ 8 个臂与 ≤ 8 层 `with_nack` 零堆分配）。
pub struct CmlChoice<B: CmlBackend, Out> {
    arms: SmallVec<[ArmedBranch<B, Out>; 8]>,
    nacks: SmallVec<[B::Nack; 8]>,
    cur_nack_mask: u64,
    all_nack_mask: u64,
}

impl<B: CmlBackend, Out> CmlChoice<B, Out> {
    #[inline]
    fn new() -> Self {
        Self {
            arms: SmallVec::new(),
            nacks: SmallVec::new(),
            cur_nack_mask: 0,
            all_nack_mask: 0,
        }
    }

    /// 永不就绪事件（`choose` 幺元，零开销剪枝）。
    #[inline]
    pub fn never(&mut self) {}

    /// 立即就绪事件（CML `always`）。
    #[inline]
    pub fn always(&mut self, priority: EventPriority, value: Out) {
        self.arms.push(ArmedBranch {
            priority,
            owner_nack_mask: self.cur_nack_mask,
            kind: ArmKind::Always(Some(value)),
        });
    }

    /// 基础事件源 + 胜出后纯变换（CML `base` + `wrap`，仅胜出臂调用 `wrap`）。
    #[inline]
    pub fn base(&mut self, priority: EventPriority, source: B::Source, wrap: fn(B::Payload) -> Out) {
        self.arms.push(ArmedBranch {
            priority,
            owner_nack_mask: self.cur_nack_mask,
            kind: ArmKind::Source { source, wrap },
        });
    }

    /// 单调时钟截止臂（CML `atTimeEvt`）。
    #[inline]
    pub fn deadline(&mut self, priority: EventPriority, at: B::Time, value: Out) {
        self.arms.push(ArmedBranch {
            priority,
            owner_nack_mask: self.cur_nack_mask,
            kind: ArmKind::Deadline {
                at,
                out: Some(value),
            },
        });
    }

    /// 可选截止臂：`None` 等价于 `never()` 直接剪枝。
    #[inline]
    pub fn opt_deadline(&mut self, priority: EventPriority, at: Option<B::Time>, value: Out) {
        if let Some(at) = at {
            self.deadline(priority, at, value);
        }
    }

    /// 负确认作用域（CML `withNack`）：为子树分配唯一 `u64` 位掩码，支持任意嵌套；
    /// 仅当胜出臂不属于该子树时（或等待展开时）按全局 LIFO 逆序触发 `backend.on_nack`。
    pub fn with_nack(
        &mut self,
        nack: B::Nack,
        build: impl FnOnce(&mut Self) -> Result<(), CmlSyncError<B::Error>>,
    ) -> Result<(), CmlSyncError<B::Error>> {
        if self.nacks.len() >= MAX_NACK_SCOPES {
            return Err(CmlSyncError::TooManyNackScopes);
        }
        let bit = self.nacks.len() as u32;
        self.nacks.push(nack);
        let bit_mask = 1_u64 << bit;
        self.all_nack_mask |= bit_mask;
        let prev = self.cur_nack_mask;
        self.cur_nack_mask = prev | bit_mask;
        let res = build(self);
        self.cur_nack_mask = prev;
        res
    }

    /// 汇总所有活跃截止臂中的最早时刻。
    #[inline]
    pub fn min_deadline(&self) -> Option<B::Time> {
        self.arms
            .iter()
            .filter_map(|arm| match arm.kind {
                ArmKind::Deadline { at, .. } => Some(at),
                ArmKind::Always(_) | ArmKind::Source { .. } => None,
            })
            .min()
    }

    #[inline]
    fn fire_nacks_lifo(&self, backend: &mut B, mask: u64, reason: NackReason) {
        if mask == 0 {
            return;
        }
        for bit in (0..self.nacks.len()).rev() {
            if (mask & (1_u64 << bit)) != 0 {
                backend.on_nack(self.nacks[bit], reason);
            }
        }
    }
}

/// 单线程零分配 CML 同步执行器（DESIGN §3.3 Step 1–4；Step 5 Lisp 安全点留给调用方）。
pub struct CmlReactor;

impl CmlReactor {
    /// 懒求值 `guard_build` 并同步执行多路选择，返回唯一胜出臂产出。
    pub fn sync<B, Out>(
        backend: &mut B,
        guard_build: impl FnOnce(&mut B, &mut CmlChoice<B, Out>) -> Result<(), CmlSyncError<B::Error>>,
    ) -> Result<Out, CmlSyncError<B::Error>>
    where
        B: CmlBackend,
    {
        let mut choice = CmlChoice::<B, Out>::new();

        // Step 1: Expand & Guard（懒构造事件集与 with_nack 位掩码）
        if let Err(err) = guard_build(backend, &mut choice) {
            choice.fire_nacks_lifo(backend, choice.all_nack_mask, NackReason::Unwound);
            return Err(err);
        }

        if choice.arms.is_empty() {
            choice.fire_nacks_lifo(backend, choice.all_nack_mask, NackReason::Closed);
            return Err(CmlSyncError::NoArmedEvents);
        }

        // 按 EventPriority 稳定排序（同优先级严格保持注册顺序）。
        choice.arms.sort_by_key(|arm| arm.priority);

        let min_deadline = choice.min_deadline();
        let mut armed_sources = SmallVec::<[B::Source; 8]>::new();
        for arm in &choice.arms {
            if let ArmKind::Source { source, .. } = arm.kind
                && !armed_sources.contains(&source)
            {
                armed_sources.push(source);
            }
        }

        let mut last_wait_status: Option<WaitStatus> = None;

        // Step 2 (Priority Poll) <-> Step 3 (Arm & OS Wait)
        let (winner_idx, winner_payload) = loop {
            let poll_now = match (last_wait_status, min_deadline) {
                (Some(WaitStatus::DeadlineElapsed), Some(target)) => backend.now().max(target),
                _ => backend.now(),
            };

            let mut ready = None;
            for (idx, arm) in choice.arms.iter().enumerate() {
                match arm.kind {
                    ArmKind::Always(_) => {
                        ready = Some((idx, None));
                        break;
                    }
                    ArmKind::Deadline { at, .. } if poll_now >= at => {
                        ready = Some((idx, None));
                        break;
                    }
                    ArmKind::Deadline { .. } => {}
                    ArmKind::Source { source, .. } => match backend.try_poll(source, poll_now) {
                        Ok(Some(payload)) => {
                            ready = Some((idx, Some(payload)));
                            break;
                        }
                        Ok(None) => {}
                        Err(err) => {
                            choice.fire_nacks_lifo(
                                backend,
                                choice.all_nack_mask,
                                NackReason::Unwound,
                            );
                            return Err(CmlSyncError::Backend(err));
                        }
                    },
                }
            }

            if let Some(hit) = ready {
                break hit;
            }

            // Step 3: 统一按最早截止时刻与去重活跃源阻塞
            match backend.wait_until(min_deadline, &armed_sources) {
                Ok(status) => last_wait_status = Some(status),
                Err(err) => {
                    choice.fire_nacks_lifo(backend, choice.all_nack_mask, NackReason::Unwound);
                    return Err(CmlSyncError::Backend(err));
                }
            }
        };

        // Step 4a: 严格按 LIFO 逆序负确认所有落败子树
        let winner_mask = choice.arms[winner_idx].owner_nack_mask;
        let lost_mask = choice.all_nack_mask & !winner_mask;
        choice.fire_nacks_lifo(backend, lost_mask, NackReason::LostChoice);

        // Step 4b: 仅对唯一胜出臂执行 wrap 变换并返回强类型结果
        let output = match &mut choice.arms[winner_idx].kind {
            ArmKind::Always(out) | ArmKind::Deadline { out, .. } => {
                out.take().expect("winning CML arm settled once")
            }
            ArmKind::Source { wrap, .. } => {
                wrap(winner_payload.expect("winning source arm carries payload"))
            }
        };
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::rc::Rc;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MockSrc {
        Quit,
        Input,
        Resize,
    }

    enum MockStep {
        Deliver {
            at: u64,
            src: MockSrc,
            payload: &'static str,
        },
        AdvanceToDeadline,
        Fail(&'static str),
    }

    struct MockBackend {
        now: u64,
        ready: VecDeque<(MockSrc, &'static str)>,
        script: VecDeque<MockStep>,
        wait_calls: Vec<(Option<u64>, Vec<MockSrc>)>,
        log: Vec<String>,
    }

    impl MockBackend {
        fn new(now: u64) -> Self {
            Self {
                now,
                ready: VecDeque::new(),
                script: VecDeque::new(),
                wait_calls: Vec::new(),
                log: Vec::new(),
            }
        }
    }

    impl CmlBackend for MockBackend {
        type Time = u64;
        type Source = MockSrc;
        type Payload = &'static str;
        type Nack = &'static str;
        type Error = &'static str;

        fn now(&mut self) -> u64 {
            self.now
        }

        fn try_poll(
            &mut self,
            source: MockSrc,
            _now: u64,
        ) -> Result<Option<&'static str>, &'static str> {
            if let Some(pos) = self.ready.iter().position(|(s, _)| *s == source) {
                Ok(Some(self.ready.remove(pos).unwrap().1))
            } else {
                Ok(None)
            }
        }

        fn wait_until(
            &mut self,
            min_deadline: Option<u64>,
            armed_sources: &[MockSrc],
        ) -> Result<WaitStatus, &'static str> {
            self.wait_calls.push((min_deadline, armed_sources.to_vec()));
            match self.script.pop_front().expect("script exhausted") {
                MockStep::Deliver { at, src, payload } => {
                    self.now = self.now.max(at);
                    self.ready.push_back((src, payload));
                    Ok(WaitStatus::Woke)
                }
                MockStep::AdvanceToDeadline => {
                    let target = min_deadline.expect("deadline required");
                    self.now = self.now.max(target);
                    Ok(WaitStatus::DeadlineElapsed)
                }
                MockStep::Fail(err) => Err(err),
            }
        }

        fn on_nack(&mut self, nack: &'static str, reason: NackReason) {
            self.log.push(format!("{nack}:{reason:?}"));
        }
    }

    #[test]
    fn nack_guard_commit_cancel_and_lifo_unwind() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let l1 = Rc::clone(&log);
        let mut g = NackGuard::new(41_u32, move |v, r| l1.borrow_mut().push((v, r)));
        *g.state_mut() += 1;
        assert_eq!(g.commit(), 42);
        assert!(log.borrow().is_empty());

        let l2 = Rc::clone(&log);
        NackGuard::new(7, move |v, r| l2.borrow_mut().push((v, r))).cancel(NackReason::Cancelled);
        assert_eq!(*log.borrow(), vec![(7, NackReason::Cancelled)]);

        log.borrow_mut().clear();
        let run = || -> Result<(), &'static str> {
            let lo = Rc::clone(&log);
            let _outer = NackGuard::new(1, move |v, r| lo.borrow_mut().push((v, r)));
            let li = Rc::clone(&log);
            let mut inner = NackGuard::new(2, move |v, r| li.borrow_mut().push((v, r)));
            inner.set_default_nack_reason(NackReason::TimedOut);
            Err("err")?;
            Ok(())
        };
        assert_eq!(run(), Err("err"));
        assert_eq!(
            *log.borrow(),
            vec![(2, NackReason::TimedOut), (1, NackReason::Unwound)]
        );
    }

    #[test]
    fn priority_ordering_prunes_never_and_preserves_same_priority_order() {
        assert!(EventPriority::Critical < EventPriority::UserInput);
        assert!(EventPriority::UserInput < EventPriority::SystemNotification);
        assert!(EventPriority::SystemNotification < EventPriority::Timer);
        assert!(EventPriority::Timer < EventPriority::ProcessIo);
        assert!(EventPriority::ProcessIo < EventPriority::Render);

        let mut b = MockBackend::new(100);
        b.ready.push_back((MockSrc::Input, "a"));
        b.ready.push_back((MockSrc::Quit, "C-g"));
        let winner = CmlReactor::sync(&mut b, |_, c| {
            c.never();
            c.always(EventPriority::Render, "render");
            c.deadline(EventPriority::Timer, 50, "timer");
            c.base(EventPriority::UserInput, MockSrc::Input, |s| s);
            c.base(EventPriority::Critical, MockSrc::Quit, |s| s);
            Ok(())
        })
        .unwrap();
        assert_eq!(winner, "C-g");
        assert!(b.wait_calls.is_empty());

        // 同优先级按注册顺序保序。
        let tie = CmlReactor::sync(&mut b, |_, c| {
            c.deadline(EventPriority::Timer, 90, "first");
            c.deadline(EventPriority::Timer, 10, "second");
            Ok(())
        })
        .unwrap();
        assert_eq!(tie, "first");
    }

    #[test]
    fn nested_with_nack_fires_only_losing_subtrees_in_strict_lifo_order() {
        let mut b = MockBackend::new(0);
        b.ready.push_back((MockSrc::Input, "k"));

        let out = CmlReactor::sync(&mut b, |_, c| {
            c.with_nack("shared-outer", |c| {
                c.with_nack("winner-nack", |c| {
                    c.base(EventPriority::UserInput, MockSrc::Input, |s| s);
                    Ok(())
                })?;
                c.with_nack("loser-outer", |c| {
                    c.with_nack("loser-inner", |c| {
                        c.deadline(EventPriority::Timer, 500, "timeout");
                        Ok(())
                    })
                })?;
                c.with_nack("sibling-never", |c| {
                    c.never();
                    Ok(())
                })
            })
        })
        .unwrap();

        assert_eq!(out, "k");
        assert_eq!(
            b.log,
            vec![
                "sibling-never:LostChoice",
                "loser-inner:LostChoice",
                "loser-outer:LostChoice",
            ]
        );
    }

    #[test]
    fn blocking_wait_aggregates_min_deadline_and_unwinds_on_error_or_empty() {
        let mut b = MockBackend::new(100);
        b.script.push_back(MockStep::AdvanceToDeadline);

        let out = CmlReactor::sync(&mut b, |_, c| {
            c.with_nack("input", |c| {
                c.base(EventPriority::UserInput, MockSrc::Input, |s| s);
                Ok(())
            })?;
            c.opt_deadline(EventPriority::Timer, Some(500), "caller");
            c.with_nack("echo", |c| {
                c.opt_deadline(EventPriority::Timer, Some(120), "key-echo");
                Ok(())
            })?;
            c.with_nack("idle", |c| {
                c.opt_deadline(EventPriority::Render, Some(120), "display-idle");
                Ok(())
            })
        })
        .unwrap();
        assert_eq!(out, "key-echo");
        assert_eq!(b.wait_calls, vec![(Some(120), vec![MockSrc::Input])]);
        assert_eq!(b.log, vec!["idle:LostChoice", "input:LostChoice"]);

        // 后端报错 -> 所有已挂载 nack 按 LIFO 触发 Unwound。
        b.log.clear();
        b.script.push_back(MockStep::Fail("lisp-throw"));
        let err = CmlReactor::sync(&mut b, |_, c| {
            c.with_nack("outer", |c| {
                c.with_nack("inner", |c| {
                    c.base(EventPriority::UserInput, MockSrc::Resize, |s| s);
                    Ok(())
                })
            })
        })
        .unwrap_err();
        assert_eq!(err, CmlSyncError::Backend("lisp-throw"));
        assert_eq!(b.log, vec!["inner:Unwound", "outer:Unwound"]);

        // 仅含 never -> 触发 Closed 并返回 NoArmedEvents。
        b.log.clear();
        let empty = CmlReactor::sync::<_, ()>(&mut b, |_, c| {
            c.with_nack("only-never", |c| {
                c.never();
                Ok(())
            })
        })
        .unwrap_err();
        assert_eq!(empty, CmlSyncError::NoArmedEvents);
        assert_eq!(b.log, vec!["only-never:Closed"]);
    }

    #[test]
    fn guard_is_lazy_and_reentrant_sync_frames_stay_isolated() {
        let mut b = MockBackend::new(10);
        b.script.push_back(MockStep::Deliver {
            at: 25,
            src: MockSrc::Input,
            payload: "outer",
        });

        let first = CmlReactor::sync(&mut b, |backend, c| {
            let now = backend.now();
            c.deadline(EventPriority::Timer, now + 50, "late");
            c.base(EventPriority::UserInput, MockSrc::Input, |s| s);
            Ok(())
        })
        .unwrap();
        assert_eq!(first, "outer");

        // 模拟 Step 5 回调内嵌套重入 sync()。
        b.ready.push_back((MockSrc::Quit, "inner-quit"));
        let second = CmlReactor::sync(&mut b, |_, c| {
            c.base(EventPriority::Critical, MockSrc::Quit, |s| s);
            c.with_nack("inner-timer", |c| {
                c.deadline(EventPriority::Timer, 100, "timeout");
                Ok(())
            })
        })
        .unwrap();
        assert_eq!(second, "inner-quit");
        assert_eq!(b.log, vec!["inner-timer:LostChoice"]);
    }
}
