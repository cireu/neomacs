//! MiniJIT 编译缓存、反向依赖直接抛弃表与 GC 根管理。
//!
//! 核心机制：
//! - 每次跨函数整体 parse 收集该编译单元依赖的所有符号 `deps: SmallVec<[SymId; 8]>`；
//! - `fset` / `advice-add` / `advice-remove` 触发 `invalidate_symbol(sym)` 时，
//!   顺着反向依赖表直接摘除受影响编译单元并置位 `invalidated = true`，热路径免函数守卫；
//! - 若作废时该单元仍有栈帧在运行（`active_frames > 0`），移入 `retired` 延迟回收，确保零 UAF。

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::OnceLock;

use cranelift_jit::JITModule;
use neovm_value::error::Flow;
use neovm_value::intern::SymId;
use neovm_value::tagged::gc::WatchSignal;
use neovm_value::value::Value;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

/// OSR-Exit 槽位来源（编译完成后的运行时形态）。
#[derive(Clone, Debug)]
pub(crate) enum RuntimeExitSlot {
    /// 编译期常量，恢复时直接填入。
    Const(Value),
    /// 机器码冷路径写入 `exit_buf[idx]` 的运行时值。
    BufSlot(u16),
    /// 未逃逸的 `&rest` 列表，恢复时按各元素依次在堆上物化为 cons 链表。
    VirtualRest(Vec<RuntimeExitSlot>),
}

/// 单个逻辑帧的运行时 OSR-Exit 恢复描述。
#[derive(Clone, Debug)]
pub(crate) struct RuntimeLogicalFrame {
    pub(crate) func_val: Value,
    pub(crate) resume_pc: usize,
    pub(crate) slots: SmallVec<[RuntimeExitSlot; 8]>,
}

/// 单个 `ExitId` 对应的完整逻辑调用栈恢复描述（从外到内）。
#[derive(Clone, Debug)]
pub(crate) struct OsrExitDesc {
    pub(crate) frames: SmallVec<[RuntimeLogicalFrame; 4]>,
    pub(crate) buf_len: u16,
    /// 是否由循环回边 `PollQuit` 触发（恢复前需先执行一次 `ctx.maybe_quit()`）。
    pub(crate) poll_quit: bool,
}

/// MiniJIT 统一机器码入口签名：
/// - `ctx`: `*mut u8`（`&mut Context`）
/// - `args_ptr`: `*const usize`（实参切片指针）
/// - `nargs`: `usize`
/// - `out_val`: `*mut usize`（`STATUS_OK` 时写入返回 `Value`）
/// - `exit_buf`: `*mut usize`（`STATUS_OSR_EXIT` 时冷路径写入活值）
/// - `root_slots`: `*mut usize`（safepoint 前后存放活跃 GC 根的 `bc_buf` 尾部区域）
/// 返回状态码 `i64`：
/// - `0` => `STATUS_OK`
/// - `1` => `STATUS_SIGNAL`（异常 `Flow` 存于 thread-local `pending_flow`）
/// - `(exit_id << 2) | 2` => `STATUS_OSR_EXIT`
pub(crate) type MiniJitEntryFn = unsafe extern "C" fn(
    ctx: *mut u8,
    args_ptr: *const usize,
    nargs: usize,
    out_val: *mut usize,
    exit_buf: *mut usize,
    root_slots: *mut usize,
) -> i64;

pub(crate) const STATUS_OK: i64 = 0;
pub(crate) const STATUS_SIGNAL: i64 = 1;
pub(crate) const STATUS_OSR_TAG: i64 = 2;

/// 单个已编译的 MiniJIT 单元。
pub(crate) struct MiniJitUnit {
    pub(crate) id: u64,
    /// 入口字节码函数对象（作为 GC 根固定，防止地址复用导致 ABA）。
    pub(crate) entry_func: Value,
    /// 期望的必填实参个数。
    pub(crate) min_args: usize,
    /// 非 rest 形参总数（`mandatory + optional`）。
    pub(crate) nonrest: usize,
    /// 是否带 `&rest` 形参（true 时 `max_args` 无上限）。
    pub(crate) has_rest: bool,
    /// Cranelift 编译出的本地机器码入口指针。
    pub(crate) code_ptr: MiniJitEntryFn,
    /// 编译时依赖的所有符号（任何符号被重定义/改 advice 即直接抛弃本单元）。
    pub(crate) deps: SmallVec<[SymId; 8]>,
    /// 本单元内联穿透的所有字节码函数与常量 GC 根。
    pub(crate) pinned_values: Vec<Value>,
    /// 所有 OSR-Exit 出口描述。
    pub(crate) exits: Vec<OsrExitDesc>,
    /// 所有出口所需的最大 `exit_buf` 长度。
    pub(crate) max_exit_buf: usize,
    /// safepoint 所需的最大 `root_slots` 槽位数。
    pub(crate) max_root_slots: usize,
    /// 统一 `WatchParkingLot` 作废信号（`Arc<AtomicU64>` 堆上固定地址，机器码仅在 `has_reentrant_call` 时内联判脏；
    /// 单元被 Drop 时自动令全部弱柄作废，无需额外反注册）。
    pub(crate) watch_signal: WatchSignal,
    /// 当前原生调用栈上正在执行本单元的活跃层数（归零后才可安全释放）。
    pub(crate) active_frames: Cell<u32>,
}

/// 运行统计计数器（便于测试与 benchmark 观察命中、编译、抛弃与 OSR 情况）。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MiniJitStats {
    pub(crate) compiled: u64,
    pub(crate) refused: u64,
    pub(crate) hits: u64,
    pub(crate) invalidations: u64,
    pub(crate) osr_exits: u64,
    pub(crate) signals: u64,
}

/// 线程本地 MiniJIT 状态（与现有 `jit::cache` 对齐，直接响应无参 `FunctionCellObserver` 回调）。
pub(crate) struct MiniJitState {
    next_id: u64,
    /// `entry_func.bits() -> 调用热度`
    heat: FxHashMap<usize, u32>,
    /// 已拒绝编译的 `entry_func.bits()`（避免冷热反复解析；符号失效时清空）
    refused: FxHashSet<usize>,
    /// 拒绝原因分类计数（用于 `NEOVM_MINI_JIT_STATS=1` 诊断）
    pub(crate) refusal_reasons: FxHashMap<&'static str, u64>,
    /// 当前生效的编译单元索引：`entry_func.bits() -> Unit`
    by_entry: FxHashMap<usize, Rc<MiniJitUnit>>,
    /// 按 unit_id 索引，供反向依赖表删除使用
    by_id: FxHashMap<u64, Rc<MiniJitUnit>>,
    /// 反向依赖表：`SymId -> 依赖该符号的 unit_id 列表`
    dep_map: FxHashMap<SymId, SmallVec<[u64; 4]>>,
    /// 已作废但仍有原生栈帧在执行的单元（等 `active_frames == 0` 自动清理）
    retired: Vec<Rc<MiniJitUnit>>,
    /// 复用的 Cranelift JITModule（拥有全部可执行代码页）
    pub(crate) jit_module: Option<JITModule>,
    /// 最近一次 host helper 抛出的 `Flow`
    pub(crate) pending_flow: Option<Flow>,
    /// OSR-Exit 活值暂存缓冲（受 `trace_roots` 保护）
    pub(crate) exit_buf: Vec<usize>,
    /// 活跃机器码帧的定址 safepoint 根表切片（地址永不移动，支持任意递归重入）
    pub(crate) active_root_frames: Vec<(*const usize, usize)>,
    pub(crate) stats: MiniJitStats,
}

impl MiniJitState {
    fn new() -> Self {
        Self {
            next_id: 1,
            heat: FxHashMap::default(),
            refused: FxHashSet::default(),
            refusal_reasons: FxHashMap::default(),
            by_entry: FxHashMap::default(),
            by_id: FxHashMap::default(),
            dep_map: FxHashMap::default(),
            retired: Vec::new(),
            jit_module: None,
            pending_flow: None,
            exit_buf: Vec::new(),
            active_root_frames: Vec::new(),
            stats: MiniJitStats::default(),
        }
    }

    pub(crate) fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    pub(crate) fn lookup(&mut self, entry_bits: usize) -> Option<Rc<MiniJitUnit>> {
        let unit = self.by_entry.get(&entry_bits)?.clone();
        if unit.watch_signal.is_dirty() {
            self.stats.invalidations += 1;
            self.refused.clear();
            self.retire_unit_inner(unit);
            return None;
        }
        Some(unit)
    }

    pub(crate) fn is_refused(&self, entry_bits: usize) -> bool {
        self.refused.contains(&entry_bits)
    }

    pub(crate) fn mark_refused(&mut self, entry_bits: usize, reason: &'static str) {
        self.heat.remove(&entry_bits);
        self.refused.insert(entry_bits);
        self.stats.refused += 1;
        *self.refusal_reasons.entry(reason).or_insert(0) += 1;
    }

    pub(crate) fn bump_heat(&mut self, entry_bits: usize) -> u32 {
        if self.heat.len() >= 16_384 && !self.heat.contains_key(&entry_bits) {
            self.heat.clear();
        }
        let c = self.heat.entry(entry_bits).or_insert(0);
        *c = c.saturating_add(1);
        *c
    }

    /// 注册一个新编译完成的单元及其所有符号依赖。
    pub(crate) fn insert_unit(&mut self, unit: Rc<MiniJitUnit>) {
        let entry_bits = unit.entry_func.bits();
        let id = unit.id;
        if let Some(old) = self.by_entry.remove(&entry_bits) {
            self.retire_unit_inner(old);
        }
        for &sym in &unit.deps {
            let list = self.dep_map.entry(sym).or_default();
            if !list.contains(&id) {
                list.push(id);
            }
        }
        self.by_entry.insert(entry_bits, Rc::clone(&unit));
        self.by_id.insert(id, unit);
        self.heat.remove(&entry_bits);
        self.refused.remove(&entry_bits);
        self.stats.compiled += 1;
    }

    fn retire_unit_inner(&mut self, unit: Rc<MiniJitUnit>) {
        if !unit.watch_signal.is_dirty() {
            unit.watch_signal.bump();
        }
        self.by_id.remove(&unit.id);
        let entry_bits = unit.entry_func.bits();
        if self
            .by_entry
            .get(&entry_bits)
            .is_some_and(|cur| cur.id == unit.id)
        {
            self.by_entry.remove(&entry_bits);
        }
        for &sym in &unit.deps {
            if let Some(list) = self.dep_map.get_mut(&sym) {
                list.retain(|uid| *uid != unit.id);
                if list.is_empty() {
                    self.dep_map.remove(&sym);
                }
            }
        }
        if unit.active_frames.get() > 0 {
            self.retired.push(unit);
        }
    }

    /// 符号函数槽发生变更（`fset`/`advice-add`/`advice-remove`）：直接抛弃所有依赖该符号的编译单元。
    pub(crate) fn invalidate_symbol(&mut self, sym: SymId) {
        // 符号定义变化后，之前因该符号不可穿透而拒绝的函数也允许重新尝试编译
        self.refused.clear();
        let Some(unit_ids) = self.dep_map.remove(&sym) else {
            return;
        };
        for uid in unit_ids {
            if let Some(unit) = self.by_id.remove(&uid) {
                self.stats.invalidations += 1;
                self.retire_unit_inner(unit);
            }
        }
    }

    /// 回收已无人执行的 `retired` 单元。
    pub(crate) fn sweep_retired(&mut self) {
        if !self.retired.is_empty() {
            self.retired.retain(|u| u.active_frames.get() > 0);
        }
    }

    /// 向 GC 汇报 MiniJIT 持有的全部活跃 `Value` 根。
    pub(crate) fn trace_roots(&self, visit: &mut dyn FnMut(Value)) {
        fn trace_unit(unit: &MiniJitUnit, visit: &mut dyn FnMut(Value)) {
            visit(unit.entry_func);
            for &v in &unit.pinned_values {
                visit(v);
            }
            for ex in &unit.exits {
                for frame in &ex.frames {
                    visit(frame.func_val);
                    for slot in &frame.slots {
                        trace_exit_slot(slot, visit);
                    }
                }
            }
        }
        for unit in self.by_entry.values() {
            trace_unit(unit, visit);
        }
        for unit in &self.retired {
            trace_unit(unit, visit);
        }
        for &bits in &self.exit_buf {
            if bits != 0 {
                // SAFETY: `exit_buf` 中在活跃窗口内仅存放合法 tagged `Value` 位模式。
                let v = unsafe { Value::from_bits(bits) };
                visit(v);
            }
        }
        for &(ptr, len) in &self.active_root_frames {
            for i in 0..len {
                // SAFETY: 活跃机器码帧在退出前保证定址切片存活，未用槽位清零为 0。
                let bits = unsafe { *ptr.add(i) };
                if bits != 0 {
                    let v = unsafe { Value::from_bits(bits) };
                    visit(v);
                }
            }
        }
    }
}

fn trace_exit_slot(slot: &RuntimeExitSlot, visit: &mut dyn FnMut(Value)) {
    match slot {
        RuntimeExitSlot::Const(v) => visit(*v),
        RuntimeExitSlot::BufSlot(_) => {}
        RuntimeExitSlot::VirtualRest(elems) => {
            for e in elems {
                trace_exit_slot(e, visit);
            }
        }
    }
}

impl Drop for MiniJitState {
    fn drop(&mut self) {
        if stats_enabled() && (self.stats.compiled > 0 || self.stats.refused > 0) {
            let mut reasons: Vec<(&'static str, u64)> =
                self.refusal_reasons.iter().map(|(&k, &v)| (k, v)).collect();
            reasons.sort_by(|a, b| b.1.cmp(&a.1));
            let top: Vec<String> = reasons
                .iter()
                .take(12)
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            eprintln!(
                "[mini_jit] compiled={} hits={} refused={} invalidations={} osr_exits={} signals={} | top_refusals: {}",
                self.stats.compiled,
                self.stats.hits,
                self.stats.refused,
                self.stats.invalidations,
                self.stats.osr_exits,
                self.stats.signals,
                top.join(", ")
            );
        }
    }
}

thread_local! {
    pub(crate) static MINI_JIT: RefCell<MiniJitState> = RefCell::new(MiniJitState::new());
}

static ENABLED: OnceLock<bool> = OnceLock::new();
static STATS_ENABLED: OnceLock<bool> = OnceLock::new();
static THRESHOLD: OnceLock<u32> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static TEST_FORCE_ENABLED: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn set_enabled_for_test(on: bool) {
    TEST_FORCE_ENABLED.with(|c| c.set(on));
}

/// 是否启用 MiniJIT（由单一环境变量 `NEOVM_MINI_JIT=1/on/true` 控制，默认关闭）。
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_FORCE_ENABLED.with(Cell::get) {
        return true;
    }
    *ENABLED.get_or_init(|| {
        std::env::var("NEOVM_MINI_JIT")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    })
}

/// 是否在线程退出时输出 MiniJIT 统计与拒绝原因分布（`NEOVM_MINI_JIT_STATS=1`）。
#[inline]
pub(crate) fn stats_enabled() -> bool {
    *STATS_ENABLED.get_or_init(|| {
        std::env::var("NEOVM_MINI_JIT_STATS")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    })
}

/// 触发 MiniJIT 编译的调用次数阈值（默认 32，可通过 `NEOVM_MINI_JIT_THRESHOLD` 调整）。
#[inline]
pub(crate) fn compile_threshold() -> u32 {
    #[cfg(test)]
    if TEST_FORCE_ENABLED.with(Cell::get) {
        return 1;
    }
    *THRESHOLD.get_or_init(|| {
        std::env::var("NEOVM_MINI_JIT_THRESHOLD")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(32)
    })
}

/// 由 `FunctionCellObserver::evict_inline_dependents` 调用：直接抛弃受影响的 MiniJIT 编译单元。
#[inline]
pub(crate) fn invalidate_symbol(sym: SymId) {
    if !enabled() {
        return;
    }
    MINI_JIT.with(|cell| {
        if let Ok(mut st) = cell.try_borrow_mut() {
            st.invalidate_symbol(sym);
        }
    });
}

/// 由 `Context::trace_roots` 调用：向 GC 汇报 MiniJIT 根对象。
#[inline]
pub(crate) fn trace_roots(visit: &mut dyn FnMut(Value)) {
    if !enabled() {
        return;
    }
    MINI_JIT.with(|cell| {
        if let Ok(st) = cell.try_borrow() {
            st.trace_roots(visit);
        }
    });
}

/// 打印当前 MiniJIT 运行统计（便于测试与 REPL 诊断）。
pub(crate) fn stats_snapshot() -> MiniJitStats {
    MINI_JIT.with(|cell| cell.borrow().stats)
}
