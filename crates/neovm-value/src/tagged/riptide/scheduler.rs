//! Riptide `SpaceTimeMutatorScheduler`（时空节流调度器）与 Sticky 分代决策器。
//!
//! 核心职责：
//! 1. **防止 Mutator 跑飞（Wavefront 必收敛）**：将堆分配压力、外部 Rust 内存增量和
//!    Fixpoint 重扫轮次合并为综合压力 $p \in [0, 1]$，分绿/黄/红三区平滑施加分配税与协助标记；
//! 2. **Sticky-Mark-Bit 分代选择**：默认优先执行 Eden（Minor）回收，只有当老年代估算增长
//!    超过阈值或用户显式调用 `(garbage-collect)` 时才执行 Full 回收。

use std::time::Instant;

/// 调度器在并发标记安全点上给出的动作决策。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleDecision {
    /// 绿区（$p < 0.5$）：Mutator 全速继续，不做阻塞。
    Continue,
    /// 黄区（$0.5 \le p < 0.9$）：Mutator 支付分配税，协助消化 `budget_objects` 个标记对象
    /// 并顺带执行一次 `MarkBuffer` 排空/握手，平滑压制 wavefront 增长。
    AssistMark { budget_objects: usize },
    /// 红区（$p \ge 0.9$ 或后台 Marker 已完成）：进入 Final Mark STW 收口，确保绝不 OOM。
    FinishStw { forced_by_pressure: bool },
}

/// Riptide 回收周期类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiptideCycleKind {
    /// Sticky-Mark-Bit Eden 回收：不清零黑对象，仅扫描根 + Remembered Set + 新生代。
    Eden,
    /// Full 回收：重置全堆非 `PERMANENT_BLACK` 状态并全量标记。
    Full,
}

/// 默认并发重扫上限：超过该轮次说明 Mutator 疯狂把黑对象写灰，直接拉升红区压力强制收敛。
const MAX_CONCURRENT_RESCANS: u32 = 6;
/// 黄区单次协助标记最小/最大对象预算。
const ASSIST_MIN_OBJECTS: usize = 64;
const ASSIST_MAX_OBJECTS: usize = 2048;
/// 黄区 Allocation Tax 冷却步长：每新分配 256 KiB 才触发一次协助握手，避免每条回边空转进安全点。
const ASSIST_STRIDE_BYTES: usize = 256 * 1024;
/// Full GC 触发下限（避免小堆频繁做 Full GC）：16 MiB。
const FULL_GC_LIVE_FLOOR_BYTES: usize = 16 * 1024 * 1024;

/// `SpaceTimeMutatorScheduler` 的可观测统计信息。
#[derive(Clone, Copy, Debug, Default)]
pub struct SchedulerStats {
    pub eden_cycles: u64,
    pub full_cycles: u64,
    pub assist_steps: u64,
    pub assist_objects: u64,
    pub forced_stw_finishes: u64,
    pub clean_concurrent_finishes: u64,
    pub max_pressure_milli: u32,
    pub last_cycle_us: u64,
    pub max_cycle_us: u64,
}

/// WebKit Riptide 风格的时空节流调度器。
#[derive(Debug)]
pub struct SpaceTimeScheduler {
    /// 当前并发周期开始时的已分配字节数基线。
    bytes_at_cycle_start: usize,
    /// 当前并发周期允许的最大额外分配预算（超过则进入红区强制收口）。
    cycle_alloc_budget: usize,
    /// 周期开始时的外部 Rust 内存估算（手工记账部分，如 Buffer 缓冲）。
    external_bytes_at_start: usize,
    /// 当前手工记录的外部 Rust 内存总量。
    external_bytes_now: usize,
    /// 周期开始时 `neovm-valloc` 域 2 (`AuxiliaryHeap`) 的活跃字节基线。
    aux_bytes_at_start: usize,
    /// 本轮并发标记已触发的 Handshake / Rescan 轮次。
    rescan_rounds: u32,
    /// 黄区下一次允许触发 `AssistMark` 的 `bytes_since_gc` 门槛（Allocation Tax 冷却）。
    next_assist_bytes: usize,
    /// 上次 Full GC 后的存活字节数（用于决定下一次是否升级为 Full GC）。
    last_full_live_bytes: usize,
    /// 连续 Eden 周期计数（防止极端长寿老垃圾无限堆积）。
    consecutive_eden_cycles: u32,
    /// 当前周期开始时间。
    cycle_start: Option<Instant>,
    /// 当前活跃周期类型。
    active_kind: RiptideCycleKind,
    /// 是否开启 `NEOVM_RIPTIDE_TRACE=1` 诊断输出。
    trace_enabled: bool,
    /// 累计统计。
    pub stats: SchedulerStats,
}

impl SpaceTimeScheduler {
    pub fn new() -> Self {
        let trace_enabled = std::env::var("NEOVM_RIPTIDE_TRACE").as_deref() == Ok("1");
        Self {
            bytes_at_cycle_start: 0,
            cycle_alloc_budget: 8 * 1024 * 1024,
            external_bytes_at_start: 0,
            external_bytes_now: 0,
            aux_bytes_at_start: 0,
            rescan_rounds: 0,
            next_assist_bytes: 0,
            last_full_live_bytes: 0,
            consecutive_eden_cycles: 0,
            cycle_start: None,
            active_kind: RiptideCycleKind::Full,
            trace_enabled,
            stats: SchedulerStats::default(),
        }
    }

    /// 记账外部 Rust 堆内存增长（Buffer gap buffer、String 缓冲、HashTable bucket 等）。
    #[inline]
    pub fn report_external_alloc(&mut self, bytes: usize) {
        self.external_bytes_now = self.external_bytes_now.saturating_add(bytes);
    }

    /// 记账外部 Rust 堆内存释放。
    #[inline]
    pub fn report_external_free(&mut self, bytes: usize) {
        self.external_bytes_now = self.external_bytes_now.saturating_sub(bytes);
    }

    /// 决定新一轮 GC 应该跑 Eden 还是 Full。
    pub fn choose_cycle_kind(
        &self,
        force_full: bool,
        live_bytes: usize,
        has_completed_bootstrap: bool,
    ) -> RiptideCycleKind {
        if force_full || !has_completed_bootstrap {
            return RiptideCycleKind::Full;
        }
        // 连续 8 次 Eden 后强制做一次 Full，避免老年代死对象长期滞留。
        if self.consecutive_eden_cycles >= 8 {
            return RiptideCycleKind::Full;
        }
        let full_trigger = self
            .last_full_live_bytes
            .saturating_mul(2)
            .max(FULL_GC_LIVE_FLOOR_BYTES);
        let aux_live = neovm_valloc::AuxiliaryHeap::global().live_bytes();
        if live_bytes
            .saturating_add(self.external_bytes_now)
            .saturating_add(aux_live)
            >= full_trigger
        {
            RiptideCycleKind::Full
        } else {
            RiptideCycleKind::Eden
        }
    }

    /// 标记一轮并发周期启动。
    pub fn begin_cycle(
        &mut self,
        kind: RiptideCycleKind,
        bytes_since_gc: usize,
        gc_threshold: usize,
    ) {
        self.active_kind = kind;
        self.bytes_at_cycle_start = bytes_since_gc;
        // 预算设为 3x gc_threshold（至少 4 MiB），为黄区平滑协助留足缓冲区。
        self.cycle_alloc_budget = gc_threshold.saturating_mul(3).max(4 * 1024 * 1024);
        self.external_bytes_at_start = self.external_bytes_now;
        self.aux_bytes_at_start = neovm_valloc::AuxiliaryHeap::global().live_bytes();
        self.rescan_rounds = 0;
        self.next_assist_bytes = bytes_since_gc;
        self.cycle_start = Some(Instant::now());
        match kind {
            RiptideCycleKind::Eden => {
                self.stats.eden_cycles += 1;
                self.consecutive_eden_cycles += 1;
            }
            RiptideCycleKind::Full => {
                self.stats.full_cycles += 1;
                self.consecutive_eden_cycles = 0;
            }
        }
    }

    /// 记录本轮并发标记发生了一次 Rescan / Handshake 回流。
    #[inline]
    pub fn note_rescan_round(&mut self) {
        self.rescan_rounds = self.rescan_rounds.saturating_add(1);
    }

    /// 计算当前综合时空压力 $p \in [0.0, 1.0]$。
    pub fn compute_pressure(&self, bytes_since_gc: usize) -> f64 {
        let heap_delta = bytes_since_gc.saturating_sub(self.bytes_at_cycle_start);
        let ext_delta = self
            .external_bytes_now
            .saturating_sub(self.external_bytes_at_start);
        // 自动纳入 `neovm-valloc` 域 2 (`AuxiliaryHeap`) 本周期新增的 String/Vector Payload 压力。
        let aux_delta = neovm_valloc::AuxiliaryHeap::global()
            .live_bytes()
            .saturating_sub(self.aux_bytes_at_start);
        let total_delta = heap_delta
            .saturating_add(ext_delta)
            .saturating_add(aux_delta);
        let u_space = (total_delta as f64) / (self.cycle_alloc_budget.max(1) as f64);
        let u_rescan = (self.rescan_rounds as f64) / (MAX_CONCURRENT_RESCANS as f64);
        u_space.max(u_rescan).clamp(0.0, 1.0)
    }

    /// 在并发标记期间的安全点上评估 Mutator 应执行的节流动作。
    pub fn evaluate_safepoint(
        &mut self,
        bytes_since_gc: usize,
        mark_done: bool,
        _pending_dirty: usize,
    ) -> ScheduleDecision {
        // 后台并发 Marker 已退出时，立刻进入 Final Mark STW 排空残余脏缓冲并收口，绝不空转 AssistMark。
        if mark_done {
            self.stats.clean_concurrent_finishes += 1;
            return ScheduleDecision::FinishStw {
                forced_by_pressure: false,
            };
        }

        let p = self.compute_pressure(bytes_since_gc);
        let p_milli = (p * 1000.0) as u32;
        if p_milli > self.stats.max_pressure_milli {
            self.stats.max_pressure_milli = p_milli;
        }

        if p >= 0.90 {
            self.stats.forced_stw_finishes += 1;
            return ScheduleDecision::FinishStw {
                forced_by_pressure: true,
            };
        }

        if p >= 0.50 && bytes_since_gc >= self.next_assist_bytes {
            let frac = ((p - 0.50) / 0.40).clamp(0.0, 1.0);
            // 二次曲线：压力越靠近 0.90，单次协助标记预算增长越快，保证平滑收敛。
            let span = (ASSIST_MAX_OBJECTS - ASSIST_MIN_OBJECTS) as f64;
            let budget = ASSIST_MIN_OBJECTS + (span * frac * frac) as usize;
            // 按 Allocation Tax 步长冷却，防止高频回边连续触发空转。
            self.next_assist_bytes = bytes_since_gc.saturating_add(ASSIST_STRIDE_BYTES);
            self.stats.assist_steps += 1;
            return ScheduleDecision::AssistMark {
                budget_objects: budget,
            };
        }

        ScheduleDecision::Continue
    }

    /// 供安全点热路径快速判断是否需要停下来进入调度逻辑。
    /// 返回 `true` 表示当前处于绿区或黄区冷却期且后台仍在标，Mutator 可直接跳过安全点。
    #[inline]
    pub fn mutator_can_skip_safepoint(
        &self,
        bytes_since_gc: usize,
        mark_done: bool,
        _pending_dirty: usize,
    ) -> bool {
        if mark_done {
            return false;
        }
        let p = self.compute_pressure(bytes_since_gc);
        if p >= 0.90 {
            return false;
        }
        if p >= 0.50 {
            return bytes_since_gc < self.next_assist_bytes;
        }
        true
    }

    /// 记录本次协助标记实际消化了多少对象。
    #[inline]
    pub fn note_assist_work(&mut self, marked_objects: usize) {
        self.stats.assist_objects = self
            .stats
            .assist_objects
            .saturating_add(marked_objects as u64);
    }

    /// 结束当前回收周期并更新基线与可观测日志。
    pub fn finish_cycle(
        &mut self,
        live_bytes: usize,
        barrier_slow_hits: u64,
        membarrier_count: u64,
    ) {
        if self.active_kind == RiptideCycleKind::Full {
            self.last_full_live_bytes = live_bytes;
        }
        if let Some(t0) = self.cycle_start.take() {
            let us = t0.elapsed().as_micros() as u64;
            self.stats.last_cycle_us = us;
            if us > self.stats.max_cycle_us {
                self.stats.max_cycle_us = us;
            }
            if self.trace_enabled {
                eprintln!(
                    "[riptide-gc] kind={:?} cycle_us={} live={}B eden={} full={} assist_steps={} assist_objs={} forced_stw={} wb_slow={} membarriers={}",
                    self.active_kind,
                    us,
                    live_bytes,
                    self.stats.eden_cycles,
                    self.stats.full_cycles,
                    self.stats.assist_steps,
                    self.stats.assist_objects,
                    self.stats.forced_stw_finishes,
                    barrier_slow_hits,
                    membarrier_count,
                );
            }
        }
    }

    #[inline]
    pub fn active_kind(&self) -> RiptideCycleKind {
        self.active_kind
    }
}

impl Default for SpaceTimeScheduler {
    fn default() -> Self {
        Self::new()
    }
}
