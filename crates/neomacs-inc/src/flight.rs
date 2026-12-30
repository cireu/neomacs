//! 后台作业执行器抽象（`ChunkExecutor`）与并发解释器私有异构在途账本（`FlightScope`）。
//!
//! `FlightScope` 由宿主（如 `WindowManager` 各桶）托管并在构造并发解释器时借入，
//! 绝不出现在 DSL 表达式签名中；提供：
//! 1. 异构多类型按 `WorkKey` 跨帧/跨解释器在途去重与动态 `ParkWakeRelay` 无死锁接管；
//! 2. 活跃 `rev` 已完成块结果短缓存（保住 C7 部分完成与 C9 多轮 `Effect` 重试零重算）；
//! 3. 帧末 Mark-and-Sweep 自动取消不再触及的离屏旧在途作业与淘汰过期缓存；
//! 4. `Drop` 自动取消全部在途作业，彻底杜绝关窗/杀 Buffer 后台孤儿计算。

use crate::contracts::{
    CompositeCancelCheck, DepToken, IncAbort, NackReason, WakeNotifier, WorkKey,
};
use crate::work::WorkUnit;
use core::any::{Any, TypeId};
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};

/// 后台作业执行器抽象（解耦 `neomacs-inc` 与具体线程池；生产侧接入 `MvComputePool`，测试侧可注入确定性执行器）。
pub trait ChunkExecutor: Send + Sync {
    fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>);
}

/// 同步就地执行器（主要用于纯同步单测或无并发后端场景）。
#[derive(Clone, Copy, Debug, Default)]
pub struct InlineChunkExecutor;

impl ChunkExecutor for InlineChunkExecutor {
    #[inline]
    fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        task();
    }
}

/// 轻量操作系统线程执行器（不引入 Rayon 依赖即可在 `neomacs-inc` 单测中实测真并发）。
#[derive(Clone, Copy, Debug, Default)]
pub struct ThreadChunkExecutor;

impl ChunkExecutor for ThreadChunkExecutor {
    fn spawn_chunk(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        std::thread::spawn(task);
    }
}

/// 动态唤醒转发器：支持跨解释器（如 `BudgetedFrameInterp` -> `ImmediateInterp`）
/// 无竞态切换活跃等待者的唤醒目标，防止旧唤醒器退出后丢失完成通知。
pub(crate) struct ParkWakeRelay {
    active: Mutex<Option<Arc<dyn WakeNotifier>>>,
    tag_wakes: Mutex<HashMap<u32, Arc<dyn WakeNotifier>>>,
}

impl core::fmt::Debug for ParkWakeRelay {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ParkWakeRelay").finish()
    }
}

impl ParkWakeRelay {
    fn new() -> Self {
        Self {
            active: Mutex::new(None),
            tag_wakes: Mutex::new(HashMap::new()),
        }
    }

    fn set(&self, wake: Arc<dyn WakeNotifier>) {
        let mut g = self.active.lock().unwrap_or_else(|e| e.into_inner());
        *g = Some(wake);
    }

    fn set_tag_wake(&self, tag: u32, wake: Option<Arc<dyn WakeNotifier>>) {
        let mut g = self.tag_wakes.lock().unwrap_or_else(|e| e.into_inner());
        match wake {
            Some(w) => {
                g.insert(tag, w);
            }
            None => {
                g.remove(&tag);
            }
        }
    }

    fn wake_for(&self, id: FlightTicketId) {
        self.wake();
        if let FlightTicketId::Keyed(k) = id {
            let tag_target = {
                let g = self.tag_wakes.lock().unwrap_or_else(|e| e.into_inner());
                g.get(&k.tag).cloned()
            };
            if let Some(w) = tag_target {
                w.wake();
            }
        }
    }
}

impl WakeNotifier for ParkWakeRelay {
    fn wake(&self) {
        let target = {
            let g = self.active.lock().unwrap_or_else(|e| e.into_inner());
            g.clone()
        };
        if let Some(w) = target {
            w.wake();
        }
    }
}

/// `FlightScope` 内部在途任务标识：支持命名 `WorkKey`（可跨帧去重）与匿名一次性任务。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FlightTicketId {
    Keyed(WorkKey),
    Anon(u64),
}

struct InFlightEntry {
    generation: u64,
    cancelled: Arc<AtomicBool>,
    result_type: TypeId,
}

struct RawCompletion {
    id: FlightTicketId,
    generation: u64,
    /// 装箱的 `Result<W::Output, IncAbort<W::Effect, W::Error>>`。
    payload: Box<dyn Any + Send>,
    /// 若为命名任务且成功完成，附带一份 `CachedOkEntry` 供同 `rev` 下轮/C9 复用。
    cached_ok: Option<Box<dyn Any + Send>>,
}

struct CachedOkEntry {
    ok_type: TypeId,
    value: Box<dyn Any + Send>,
    clone_fn: fn(&dyn Any) -> Box<dyn Any + Send>,
}

fn clone_any<T: Clone + Send + 'static>(val: &dyn Any) -> Box<dyn Any + Send> {
    let typed = val
        .downcast_ref::<T>()
        .expect("FlightScope cached_ok type mismatch");
    Box::new(typed.clone())
}

/// `FlightScope::submit_or_claim` 的返回状态。
pub(crate) enum SubmitOutcome<O, H, E> {
    /// 已命中本轮或同 `rev` 完成缓存/收件箱，零派发直返。
    Ready(Result<O, IncAbort<H, E>>),
    /// 任务正在后台运行中（新派发或复用既有在途任务）。
    InFlight { id: FlightTicketId },
}

/// 并发解释器私有的异构在途作业账本（零业务状态、零 `working_view`、零 `Demand`）：
/// - 单窗口/单 Buffer 持有一份 `FlightScope`，可同时托管任意 `WorkUnit` 输出类型；
/// - 跨帧/跨解释器按 `WorkKey` 去重与无缝接管（内置动态 `ParkWakeRelay`）；
/// - 每次正常结算或降级帧末自动 mark-and-sweep 取消不再触及的离屏旧任务并回收过期缓存；
/// - 遇 `Effect` 中止时不清空本轮已触及且已完成的同 `rev` 缓存，保障 C9 重试零重算；
/// - `Drop` 时自动置位全部在途取消标志，零孤儿后台计算。
pub struct FlightScope {
    in_flight: HashMap<FlightTicketId, InFlightEntry>,
    /// 已收割但尚未被对应 `ReifyPendingNode` 取走的结果（避免多臂 `join` 队头阻塞）。
    ready_inbox: HashMap<FlightTicketId, Box<dyn Any + Send>>,
    /// 活跃 `WorkKey` 的已完成值短期缓存（按 `WorkKey` 保留，供 C7 部分推进与 C9 重试 O(1) 复用）。
    completed_cache: HashMap<WorkKey, CachedOkEntry>,
    /// 本次 `eval` 触及到的命名 `WorkKey` 集合（用于帧末 mark-and-sweep）。
    touched_keys: HashSet<WorkKey>,
    /// 可选单次 `eval` 清扫/取消标签作用域限制（多窗共享同一 `FlightScope` 时避免单窗 `eval` 误杀他窗任务）。
    scope_tag_filter: Option<SmallVec<[u32; 4]>>,
    next_gen: u64,
    next_anon: u64,
    tx: Sender<RawCompletion>,
    rx: Receiver<RawCompletion>,
    wake_relay: Arc<ParkWakeRelay>,
    last_cancel_reason: Option<NackReason>,
    total_dispatched: usize,
    total_cancelled: usize,
    total_cache_hits: usize,
    dispatched_by_tag: HashMap<u32, usize>,
    cancelled_by_tag: HashMap<u32, usize>,
}

impl core::fmt::Debug for FlightScope {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FlightScope")
            .field("in_flight", &self.in_flight.len())
            .field("ready_inbox", &self.ready_inbox.len())
            .field("completed_cache", &self.completed_cache.len())
            .field("total_dispatched", &self.total_dispatched)
            .field("total_cancelled", &self.total_cancelled)
            .field("total_cache_hits", &self.total_cache_hits)
            .field("last_cancel_reason", &self.last_cancel_reason)
            .finish()
    }
}

impl Default for FlightScope {
    fn default() -> Self {
        Self::new()
    }
}

impl FlightScope {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            in_flight: HashMap::new(),
            ready_inbox: HashMap::new(),
            completed_cache: HashMap::new(),
            touched_keys: HashSet::new(),
            scope_tag_filter: None,
            next_gen: 1,
            next_anon: 1,
            tx,
            rx,
            wake_relay: Arc::new(ParkWakeRelay::new()),
            last_cancel_reason: None,
            total_dispatched: 0,
            total_cancelled: 0,
            total_cache_hits: 0,
            dispatched_by_tag: HashMap::new(),
            cancelled_by_tag: HashMap::new(),
        }
    }

    /// 当前仍在后台运行中的作业总数。
    #[inline]
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// 指定业务标签 `tag` 当前仍在后台运行中的作业数。
    #[inline]
    pub fn in_flight_count_for_tag(&self, tag: u32) -> usize {
        self.in_flight
            .keys()
            .filter(|id| matches!(id, FlightTicketId::Keyed(k) if k.tag == tag))
            .count()
    }

    /// 查询指定 `WorkKey` 是否正在后台运行中。
    #[inline]
    pub fn is_in_flight(&self, key: &WorkKey) -> bool {
        self.in_flight.contains_key(&FlightTicketId::Keyed(*key))
    }

    /// 查询指定 `WorkKey` 是否已有同 `rev` 已完成缓存结果。
    #[inline]
    pub fn has_completed_cached(&self, key: &WorkKey) -> bool {
        self.completed_cache.contains_key(key)
    }

    /// 累计向执行器派发过的作业总数（用于双发检测与性能统计）。
    #[inline]
    pub fn total_dispatched(&self) -> usize {
        self.total_dispatched
    }

    /// 指定业务标签 `tag` 累计向执行器派发过的作业数。
    #[inline]
    pub fn total_dispatched_for_tag(&self, tag: u32) -> usize {
        self.dispatched_by_tag.get(&tag).copied().unwrap_or(0)
    }

    /// 累计取消过的在途作业总数。
    #[inline]
    pub fn total_cancelled(&self) -> usize {
        self.total_cancelled
    }

    /// 指定业务标签 `tag` 累计取消过的在途作业数。
    #[inline]
    pub fn total_cancelled_for_tag(&self, tag: u32) -> usize {
        self.cancelled_by_tag.get(&tag).copied().unwrap_or(0)
    }

    /// 累计命中已完成短缓存的次数（供 C7 / C9 复测验证零重算）。
    #[inline]
    pub fn total_cache_hits(&self) -> usize {
        self.total_cache_hits
    }

    /// 最近一次触发取消的原因。
    #[inline]
    pub fn last_cancel_reason(&self) -> Option<NackReason> {
        self.last_cancel_reason
    }

    /// 绑定当前等待者的唤醒目标（供解释器入口调用，保证跨解释器接管绝不丢唤醒）。
    #[inline]
    pub fn attach_wake(&self, wake: Arc<dyn WakeNotifier>) {
        self.wake_relay.set(wake);
    }

    /// 为指定业务标签 `tag` 注册或清除持久化外部唤醒器（例如多窗口共享同一 `FlightScope` 时的各窗主循环唤醒器）。
    #[inline]
    pub fn set_tag_wake(&self, tag: u32, wake: Option<Arc<dyn WakeNotifier>>) {
        self.wake_relay.set_tag_wake(tag, wake);
    }

    /// 将紧接着的一次 `eval` 的帧末清扫与异常取消作用域限定在给定 `tags` 集合内，
    /// 防止多窗口共享同一 `FlightScope` 时单窗求值误杀其他窗口正在后台运行的在途作业。
    /// 作用域过滤器在本次 `eval` 结束时自动消费复位。
    #[inline]
    pub fn restrict_next_scope_to(&mut self, tags: &[u32]) {
        self.scope_tag_filter = Some(tags.iter().copied().collect());
    }

    /// 取消全部在途作业并清空收件箱与完成缓存（典型用于上游硬失效或重置）。
    pub fn cancel_all(&mut self, reason: NackReason) {
        self.scope_tag_filter = None;
        self.last_cancel_reason = Some(reason);
        for (id, entry) in self.in_flight.drain() {
            entry.cancelled.store(true, Ordering::Release);
            self.total_cancelled += 1;
            if let FlightTicketId::Keyed(k) = id {
                *self.cancelled_by_tag.entry(k.tag).or_insert(0) += 1;
            }
        }
        self.ready_inbox.clear();
        self.completed_cache.clear();
    }

    /// 仅取消并清理指定业务标签 `tag` 的在途作业、收件箱回执与完成缓存（典型用于关窗或单窗 WAL 推进）。
    pub fn cancel_tag(&mut self, tag: u32, reason: NackReason) {
        let mut cancelled_any = false;
        self.in_flight.retain(|id, entry| {
            if matches!(id, FlightTicketId::Keyed(k) if k.tag == tag) {
                entry.cancelled.store(true, Ordering::Release);
                self.total_cancelled += 1;
                *self.cancelled_by_tag.entry(tag).or_insert(0) += 1;
                cancelled_any = true;
                false
            } else {
                true
            }
        });
        if cancelled_any {
            self.last_cancel_reason = Some(reason);
        }
        self.ready_inbox
            .retain(|id, _| !matches!(id, FlightTicketId::Keyed(k) if k.tag == tag));
        self.completed_cache.retain(|k, _| k.tag != tag);
    }

    /// 非阻塞排空通道并取出指定业务标签 `tag` 在收件箱中已就绪且匹配类型 `O` 的全部结果（供主循环 `P5` 收割）。
    pub fn drain_ready_for_tag<O, H, E>(
        &mut self,
        tag: u32,
    ) -> Vec<(WorkKey, Result<O, IncAbort<H, E>>)>
    where
        O: Send + 'static,
        H: Send + 'static,
        E: Send + 'static,
    {
        self.drain_completions();
        let matching_ids: Vec<(FlightTicketId, WorkKey)> = self
            .ready_inbox
            .keys()
            .filter_map(|&id| match id {
                FlightTicketId::Keyed(k) if k.tag == tag => Some((id, k)),
                _ => None,
            })
            .collect();
        let mut out = Vec::with_capacity(matching_ids.len());
        for (id, key) in matching_ids {
            if let Some(raw) = self.ready_inbox.remove(&id) {
                match raw.downcast::<Result<O, IncAbort<H, E>>>() {
                    Ok(typed) => out.push((key, *typed)),
                    Err(other) => {
                        self.ready_inbox.insert(id, other);
                    }
                }
            }
        }
        out
    }

    /// 清空指定 `rev` 之外的全部已完成缓存（在数据版本推进后主动瘦身）。
    pub fn retain_cache_for_rev(&mut self, rev: u64) {
        self.completed_cache.retain(|k, _| k.rev == rev);
    }

    /// 显式清空已完成短缓存（不影响仍在运行的在途任务）。
    pub fn clear_completed_cache(&mut self) {
        self.completed_cache.clear();
    }

    /// 一次并发 `eval` 开始前的准备：绑定唤醒器、排空已完成的晚到消息并重置本轮触及集。
    pub(crate) fn begin_eval(&mut self, wake: Arc<dyn WakeNotifier>) {
        self.wake_relay.set(wake);
        self.touched_keys.clear();
        self.drain_completions();
    }

    /// 排空后台通道全部就绪回执至 `ready_inbox` 与 `completed_cache`（零队头阻塞）。
    pub(crate) fn drain_completions(&mut self) -> bool {
        let mut any = false;
        loop {
            match self.rx.try_recv() {
                Ok(msg) => {
                    let matched = self
                        .in_flight
                        .get(&msg.id)
                        .is_some_and(|e| e.generation == msg.generation);
                    if !matched {
                        // 过期或已取消任务的晚到回执直接丢弃。
                        continue;
                    }
                    self.in_flight.remove(&msg.id);
                    if let (FlightTicketId::Keyed(key), Some(ok_val)) = (msg.id, msg.cached_ok) {
                        // clone_fn 已在提交时存入，这里仅对新建的命名成功条目留存。
                        // 注意：若 payload 为 Ok，cached_ok 必为 CachedOkEntry 装箱。
                        if let Ok(entry) = ok_val.downcast::<CachedOkEntry>() {
                            self.completed_cache.insert(key, *entry);
                        }
                    }
                    self.ready_inbox.insert(msg.id, msg.payload);
                    any = true;
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
        any
    }

    /// 提交新作业或复用既有在途/完成缓存结果（严格同 `WorkKey` 不双发）。
    pub(crate) fn submit_or_claim<W, D>(
        &mut self,
        unit: W,
        deps: &[D],
        executor: &dyn ChunkExecutor,
    ) -> SubmitOutcome<W::Output, W::Effect, W::Error>
    where
        W: WorkUnit,
        D: DepToken,
    {
        self.drain_completions();

        let result_type = TypeId::of::<Result<W::Output, IncAbort<W::Effect, W::Error>>>();
        let ok_type = TypeId::of::<W::Output>();

        let id = if let Some(key) = unit.work_key() {
            self.touched_keys.insert(key);
            let id = FlightTicketId::Keyed(key);

            // 1. 优先命中 ready_inbox（上一帧刚完成尚未消费）
            if let Some(raw) = self.ready_inbox.remove(&id) {
                if let Ok(typed) = raw.downcast::<Result<W::Output, IncAbort<W::Effect, W::Error>>>()
                {
                    self.total_cache_hits += 1;
                    return SubmitOutcome::Ready(*typed);
                }
            }

            // 2. 命中活跃 completed_cache（同 rev 已完成块，C7 部分收敛 / C9 重试零重算！）
            if let Some(entry) = self.completed_cache.get(&key) {
                if entry.ok_type == ok_type {
                    let cloned = (entry.clone_fn)(entry.value.as_ref());
                    if let Ok(val) = cloned.downcast::<W::Output>() {
                        self.total_cache_hits += 1;
                        return SubmitOutcome::Ready(Ok(*val));
                    }
                }
            }

            // 3. 若同键同类型已在途，直接复用（0 双发！）
            if let Some(existing) = self.in_flight.get(&id) {
                if existing.result_type == result_type {
                    return SubmitOutcome::InFlight { id };
                }
                // 极端情况：同 WorkKey 撞了不同输出类型（业务 tag 误复用），取消旧条目后重发。
                existing.cancelled.store(true, Ordering::Release);
                self.total_cancelled += 1;
                *self.cancelled_by_tag.entry(key.tag).or_insert(0) += 1;
                self.in_flight.remove(&id);
            }

            id
        } else {
            let anon = self.next_anon;
            self.next_anon = self.next_anon.wrapping_add(1).max(1);
            FlightTicketId::Anon(anon)
        };

        // 4. 新派发后台作业
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let dep_vec: SmallVec<[D; 4]> = deps.iter().cloned().collect();
        let cancel_check = CompositeCancelCheck::new(Arc::clone(&cancelled), dep_vec);
        let tx = self.tx.clone();
        let relay = Arc::clone(&self.wake_relay);
        let is_keyed = matches!(id, FlightTicketId::Keyed(_));

        self.in_flight.insert(
            id,
            InFlightEntry {
                generation,
                cancelled,
                result_type,
            },
        );
        self.total_dispatched += 1;
        if let FlightTicketId::Keyed(k) = id {
            *self.dispatched_by_tag.entry(k.tag).or_insert(0) += 1;
        }

        executor.spawn_chunk(Box::new(move || {
            let res = unit.run(&cancel_check);
            let cached_ok = if is_keyed {
                if let Ok(ref v) = res {
                    let entry = CachedOkEntry {
                        ok_type,
                        value: Box::new(v.clone()),
                        clone_fn: clone_any::<W::Output>,
                    };
                    Some(Box::new(entry) as Box<dyn Any + Send>)
                } else {
                    None
                }
            } else {
                None
            };
            let _ = tx.send(RawCompletion {
                id,
                generation,
                payload: Box::new(res),
                cached_ok,
            });
            relay.wake_for(id);
        }));

        SubmitOutcome::InFlight { id }
    }

    /// 尝试从收件箱取走指定在途任务的完成结果。
    pub(crate) fn try_take_ready<O, H, E>(
        &mut self,
        id: FlightTicketId,
    ) -> Option<Result<O, IncAbort<H, E>>>
    where
        O: Clone + Send + 'static,
        H: Clone + Send + Sync + 'static,
        E: Send + 'static,
    {
        self.drain_completions();
        if let Some(raw) = self.ready_inbox.remove(&id) {
            if let Ok(typed) = raw.downcast::<Result<O, IncAbort<H, E>>>() {
                return Some(*typed);
            }
        }
        // 兜底：若同键已被另一副本取走并落入 completed_cache，直接克隆命中！
        if let FlightTicketId::Keyed(key) = id {
            if !self.in_flight.contains_key(&id) {
                if let Some(entry) = self.completed_cache.get(&key) {
                    if entry.ok_type == TypeId::of::<O>() {
                        let cloned = (entry.clone_fn)(entry.value.as_ref());
                        if let Ok(val) = cloned.downcast::<O>() {
                            return Some(Ok(*val));
                        }
                    }
                }
            }
        }
        None
    }

    /// 取消单个在途作业（由兄弟臂短路或抢占触发）。
    pub(crate) fn cancel_ticket(&mut self, id: FlightTicketId, reason: NackReason) {
        if let Some(entry) = self.in_flight.remove(&id) {
            entry.cancelled.store(true, Ordering::Release);
            self.total_cancelled += 1;
            if let FlightTicketId::Keyed(k) = id {
                *self.cancelled_by_tag.entry(k.tag).or_insert(0) += 1;
            }
            self.last_cancel_reason = Some(reason);
        }
        self.ready_inbox.remove(&id);
    }

    /// 帧末 Mark-and-Sweep（仅在非中止结算 `Ready` / `Degraded` 帧末调用）：
    /// - 取消所有处于当前作用域内且本帧未再触及的离屏旧在途 `WorkKey`（零业务手写 `retains_in_flight`！）；
    /// - 同步淘汰作用域内未再触及的旧 `completed_cache` 与遗留 `ready_inbox`，杜绝内存泄漏。
    fn sweep_untouched_with_filter(&mut self, filter: Option<&[u32]>, reason: NackReason) {
        self.drain_completions();
        let touched = &self.touched_keys;
        let in_scope = |tag: u32| filter.is_none_or(|tags| tags.contains(&tag));
        let mut cancelled_any = false;
        self.in_flight.retain(|id, entry| {
            let keep = match id {
                FlightTicketId::Keyed(k) => !in_scope(k.tag) || touched.contains(k),
                // 匿名任务若已退出本次 eval 且无活跃节点引用，则由 finish_eval_settled(true) 清理；
                // 若本次 eval 返回 Degraded 且有匿名任务仍在途，保留之。
                FlightTicketId::Anon(_) => true,
            };
            if !keep {
                entry.cancelled.store(true, Ordering::Release);
                self.total_cancelled += 1;
                if let FlightTicketId::Keyed(k) = id {
                    *self.cancelled_by_tag.entry(k.tag).or_insert(0) += 1;
                }
                cancelled_any = true;
            }
            keep
        });
        if cancelled_any {
            self.last_cancel_reason = Some(reason);
        }
        self.ready_inbox.retain(|id, _| match id {
            FlightTicketId::Keyed(k) => !in_scope(k.tag) || touched.contains(k),
            FlightTicketId::Anon(_) => false,
        });
        self.completed_cache
            .retain(|k, _| !in_scope(k.tag) || touched.contains(k));
    }

    /// 在 `Ready` / `Degraded` 结算时清理不再活跃的匿名遗留条目，随后按作用域执行离屏命名键清扫。
    pub(crate) fn finish_eval_settled(&mut self, clear_anon: bool) {
        let filter = self.scope_tag_filter.take();
        if clear_anon {
            let mut cancelled_any = false;
            self.in_flight.retain(|id, entry| {
                if matches!(id, FlightTicketId::Anon(_)) {
                    entry.cancelled.store(true, Ordering::Release);
                    self.total_cancelled += 1;
                    cancelled_any = true;
                    false
                } else {
                    true
                }
            });
            if cancelled_any {
                self.last_cancel_reason = Some(NackReason::Cancelled);
            }
        }
        self.sweep_untouched_with_filter(filter.as_deref(), NackReason::Cancelled);
    }

    /// 在 `Effect` 中止时复位本次作用域过滤器，同时保留本轮同 `rev` 已完成短缓存（保障 C9 零重算）。
    pub(crate) fn finish_eval_effect(&mut self) {
        self.scope_tag_filter = None;
    }

    /// 在非 `Effect` 硬中止（如 `Preempted` / `Backend`）时按当前作用域取消在途作业。
    pub(crate) fn finish_eval_abort(&mut self, reason: NackReason) {
        match self.scope_tag_filter.take() {
            None => self.cancel_all(reason),
            Some(tags) => {
                // 先清理本次 eval 派发的匿名任务，再精确按 tag 取消当前作用域内的命名任务。
                let mut cancelled_any = false;
                self.in_flight.retain(|id, entry| {
                    if matches!(id, FlightTicketId::Anon(_)) {
                        entry.cancelled.store(true, Ordering::Release);
                        self.total_cancelled += 1;
                        cancelled_any = true;
                        false
                    } else {
                        true
                    }
                });
                self.ready_inbox
                    .retain(|id, _| !matches!(id, FlightTicketId::Anon(_)));
                if cancelled_any {
                    self.last_cancel_reason = Some(reason);
                }
                for tag in tags {
                    self.cancel_tag(tag, reason);
                }
            }
        }
    }
}

impl Drop for FlightScope {
    fn drop(&mut self) {
        self.cancel_all(NackReason::Closed);
    }
}
