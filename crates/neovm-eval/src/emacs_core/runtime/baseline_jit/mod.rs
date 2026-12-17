//! Baseline JIT：基于 `dynasm-rs` 的字节码 1:1 模板机器码后端。
//!
//! 通过单开关 `NEOVM_BASELINE_JIT=1` 启用（默认关闭），与原有 `jit/` 及 `mini_jit/`
//! 完全物理隔离，核心特征：
//! 1. **零不可控 OSR**：每条 `Op` 发射「确定性内联快路径 + 原位 `extern "C"` 慢路径」，
//!    永不因类型猜测落空而整帧退回 Tier-0 解释器；
//! 2. **100% 字节码指令覆盖**：涵盖算术、列表（`Car`/`Cdr`/`CarSafe`/`CdrSafe` 全内联）、
//!    向量 `Aref` 快路径、动态变量绑定（`VarBind`/`Unbind`）、`condition-case`/`catch`/`throw`/
//!    `unwind-protect`、`save-*`、`switch` 跳转表与闭包构造；
//! 3. **天然 GC 安全**：直接复用 `ctx.bc_buf` 作为操作数栈并遵守 publish-before-GC 契约，
//!    无需维护额外 safepoint 根表或 `exit_buf`；
//! 4. **微秒级编译与闭包代码共享**：`constants` 通过 `r14` 运行时传入，同一字节码源派生
//!    的所有闭包共享同一份可执行机器码。

#[cfg(target_arch = "x86_64")]
mod emit_x64;
#[cfg(target_arch = "x86_64")]
mod helpers;
#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::OnceLock;
#[cfg(test)]
use std::cell::Cell;

use crate::emacs_core::bytecode::function_slots::{
    ArgTemplateExt as _, FunctionParamsExt as _, StackParamShapeExt as _,
};
use crate::emacs_core::bytecode::vm::{
    BindStack, HandlerStack, charge_bytecode_frame, copy_frame_arguments, invalid_bytecode_flow,
    stack_call_shape_flow,
};
use crate::emacs_core::bytecode::{
    ByteCodeFunction, ByteCodeFunctionExt as _, FunctionParams, Vm,
};
use crate::emacs_core::eval::{BcFrame, Context, SpecBinding};
use neovm_value::error::{EvalResult, LispCondition, signal};
use neovm_value::value::{Value, ValueKind};
use rustc_hash::{FxHashMap, FxHashSet};

#[cfg(target_arch = "x86_64")]
use self::emit_x64::CompiledBaseline;
#[cfg(target_arch = "x86_64")]
use self::helpers::{BaselineFrame, STATUS_OK};

#[cfg(target_arch = "x86_64")]
type BaselineEntryFn = unsafe extern "C" fn(*mut BaselineFrame) -> i64;

static BASELINE_JIT_ENABLED: OnceLock<bool> = OnceLock::new();
static BASELINE_JIT_THRESHOLD: OnceLock<u32> = OnceLock::new();
static BASELINE_JIT_STATS: OnceLock<bool> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static TEST_FORCE_ENABLED: Cell<bool> = const { Cell::new(false) };
}

/// 是否启用 `NEOVM_BASELINE_JIT=1`。
#[inline(always)]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_FORCE_ENABLED.with(Cell::get) {
        return true;
    }
    *BASELINE_JIT_ENABLED.get_or_init(|| {
        std::env::var("NEOVM_BASELINE_JIT")
            .map(|v| matches!(v.as_str(), "1" | "on" | "true" | "yes"))
            .unwrap_or(false)
    })
}

/// 测试专用：强制开关 Baseline JIT。
#[cfg(test)]
pub(crate) fn set_enabled_for_test(on: bool) {
    TEST_FORCE_ENABLED.with(|c| c.set(on));
}

/// 模板 JIT 触发编译阈值（`NEOVM_BASELINE_JIT_THRESHOLD`，默认 4 次调用）。
#[inline(always)]
pub(crate) fn compile_threshold() -> u32 {
    #[cfg(test)]
    if TEST_FORCE_ENABLED.with(Cell::get) {
        return 1;
    }
    *BASELINE_JIT_THRESHOLD.get_or_init(|| {
        std::env::var("NEOVM_BASELINE_JIT_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(4)
    })
}

fn stats_enabled() -> bool {
    *BASELINE_JIT_STATS.get_or_init(|| {
        std::env::var("NEOVM_BASELINE_JIT_STATS")
            .map(|v| matches!(v.as_str(), "1" | "on" | "true" | "yes"))
            .unwrap_or(false)
    })
}

/// Baseline JIT 运行期统计。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BaselineStats {
    pub(crate) compiled: u64,
    pub(crate) hits: u64,
    pub(crate) refused: u64,
    pub(crate) code_bytes: u64,
    pub(crate) flows: u64,
}

/// 单个已编译的 Baseline JIT 模板单元（同一 `source_id` 的所有闭包共享）。
#[cfg(target_arch = "x86_64")]
struct BaselineUnit {
    _compiled: CompiledBaseline,
    entry_fn: BaselineEntryFn,
    pc_addrs: Vec<usize>,
    _has_handlers: bool,
}

/// 线程本地 Baseline JIT 缓存。
struct BaselineCache {
    heat: FxHashMap<(u64, usize), u32>,
    refused: FxHashSet<(u64, usize)>,
    refusal_reasons: FxHashMap<&'static str, u64>,
    #[cfg(target_arch = "x86_64")]
    units: FxHashMap<(u64, usize), Rc<BaselineUnit>>,
    stats: BaselineStats,
}

impl BaselineCache {
    fn new() -> Self {
        Self {
            heat: FxHashMap::default(),
            refused: FxHashSet::default(),
            refusal_reasons: FxHashMap::default(),
            #[cfg(target_arch = "x86_64")]
            units: FxHashMap::default(),
            stats: BaselineStats::default(),
        }
    }
}

impl Drop for BaselineCache {
    fn drop(&mut self) {
        if stats_enabled()
            && (self.stats.compiled > 0 || self.stats.hits > 0 || self.stats.refused > 0)
        {
            let mut reasons: Vec<(&&'static str, &u64)> = self.refusal_reasons.iter().collect();
            reasons.sort_by(|a, b| b.1.cmp(a.1));
            let top: String = reasons
                .into_iter()
                .take(8)
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!(
                "[baseline_jit] compiled={} hits={} refused={} code_bytes={} flows={} | top_refusals: {}",
                self.stats.compiled,
                self.stats.hits,
                self.stats.refused,
                self.stats.code_bytes,
                self.stats.flows,
                top
            );
        }
    }
}

thread_local! {
    static BASELINE_CACHE: RefCell<BaselineCache> = RefCell::new(BaselineCache::new());
}

/// 导出给上层 REPL / 测试的 Baseline JIT 统计摘要。
pub fn stats_summary() -> String {
    BASELINE_CACHE.with(|cell| {
        let s = cell.borrow().stats;
        format!(
            "baseline_jit(enabled={} compiled={} hits={} refused={} code_bytes={} flows={})",
            enabled(),
            s.compiled,
            s.hits,
            s.refused,
            s.code_bytes,
            s.flows
        )
    })
}

/// 获取或按需编译 `bc` 对应的 `BaselineUnit`。
#[cfg(target_arch = "x86_64")]
fn get_or_compile(bc: &ByteCodeFunction) -> Option<Rc<BaselineUnit>> {
    // 仅编译已通过静态栈深度验证的字节码；未验证畸形字节码交给 Tier-0 VM 报标准错
    if !bc.executes_verified_ops() {
        return None;
    }
    let ops = bc.executable_ops();
    let key = (bc.source_id(), ops.len());

    BASELINE_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(u) = cache.units.get(&key).cloned() {
            cache.stats.hits += 1;
            return Some(u);
        }
        if cache.refused.contains(&key) {
            return None;
        }
        let h = cache.heat.entry(key).or_insert(0);
        *h = h.saturating_add(1);
        if *h < compile_threshold() {
            return None;
        }
        match emit_x64::compile_x64(ops) {
            Ok(compiled) => {
                let code_bytes = compiled.code_len as u64;
                let entry_ptr = unsafe { compiled.code.rx_ptr.as_ptr().add(compiled.entry.0) };
                // SAFETY: `entry_ptr` 指向刚刚 finalize 完成、匹配 `BaselineEntryFn` 平台 C ABI 的可执行机器码，
                // 且其生命周期由 `BaselineUnit._compiled` 持有直至所有活动栈帧返回。
                let entry_fn: BaselineEntryFn = unsafe { core::mem::transmute(entry_ptr) };
                let pc_addrs = compiled.pc_addrs.clone();
                let has_handlers = compiled.has_handlers;
                let unit = Rc::new(BaselineUnit {
                    _compiled: compiled,
                    entry_fn,
                    pc_addrs,
                    _has_handlers: has_handlers,
                });
                cache.units.insert(key, Rc::clone(&unit));
                cache.stats.compiled += 1;
                cache.stats.code_bytes += code_bytes;
                cache.stats.hits += 1;
                Some(unit)
            }
            Err(reason) => {
                cache.refused.insert(key);
                cache.stats.refused += 1;
                *cache.refusal_reasons.entry(reason).or_insert(0) += 1;
                None
            }
        }
    })
}

/// 入口 1：从切片实参调用字节码函数（`apply` / 1-arg / 2-arg 等外部入口）。
pub(crate) fn try_call_bytecode(
    ctx: &mut Context,
    bc: &ByteCodeFunction,
    args: &[Value],
    func_value: Value,
) -> Option<EvalResult> {
    if !enabled() {
        return None;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ctx, bc, args, func_value);
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let unit = get_or_compile(bc)?;
        let args_start = ctx.bc_buf.len();
        ctx.bc_buf.extend_from_slice(args);
        let result = run_from_stack_args_checked(ctx, bc, &unit, args_start, args.len(), func_value);
        ctx.bc_buf.truncate(args_start);
        Some(result)
    }
}

/// 入口 2：直接从 `ctx.bc_buf[args_start..args_start + nargs]` 零拷贝调用字节码函数。
pub(crate) fn try_call_bytecode_from_stack(
    ctx: &mut Context,
    bc: &ByteCodeFunction,
    args_start: usize,
    nargs: usize,
    func_value: Value,
) -> Option<EvalResult> {
    if !enabled() {
        return None;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ctx, bc, args_start, nargs, func_value);
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let unit = get_or_compile(bc)?;
        Some(run_from_stack_args_checked(
            ctx, bc, &unit, args_start, nargs, func_value,
        ))
    }
}

/// 执行 GNU 字节码栈预算检查与原生栈深按需扩容（对齐 `Vm::execute_from_stack_args`）。
#[cfg(target_arch = "x86_64")]
fn run_from_stack_args_checked(
    ctx: &mut Context,
    bc: &ByteCodeFunction,
    unit: &Rc<BaselineUnit>,
    args_start: usize,
    nargs: usize,
    func_value: Value,
) -> EvalResult {
    let Some(saved_position) = charge_bytecode_frame(ctx, bc.max_stack().get()) else {
        return Err(signal(
            "error",
            vec![Value::string("Bytecode stack overflow")],
        ));
    };
    let bc_position = ctx.bytecode_stack_position;
    let depth = ctx.depth;
    let result = if depth >= 16 && depth.is_multiple_of(16) {
        stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || {
            run_baseline_frame(ctx, bc, unit, args_start, nargs, func_value, bc_position)
        })
    } else {
        run_baseline_frame(ctx, bc, unit, args_start, nargs, func_value, bc_position)
    };
    ctx.bytecode_stack_position = saved_position;
    result
}

/// 安装字节码活动帧并执行 `dynasm-rs` 编译出的模板机器码（严格对齐 `Vm::run_frame`）。
#[cfg(target_arch = "x86_64")]
fn run_baseline_frame(
    ctx: &mut Context,
    bc: &ByteCodeFunction,
    unit: &Rc<BaselineUnit>,
    args_start: usize,
    nargs: usize,
    func_value: Value,
    bc_position: usize,
) -> EvalResult {
    let condition_stack_base = ctx.condition_stack_len();
    let frame_base = ctx.bc_buf.len();
    debug_assert!(
        args_start + nargs <= frame_base,
        "caller args must live at or below the new frame base"
    );
    ctx.bc_frames.push(BcFrame {
        base: frame_base,
        fun: func_value,
    });
    if !ctx.itu.active_frames_is_empty() {
        ctx.itu.vm_enter_frame(func_value, frame_base);
    }
    let specpdl_base = ctx.specpdl.len();
    let mut handlers = HandlerStack::new();
    let mut bind_stack = BindStack::new();

    let params_on_stack = match bc.params() {
        FunctionParams::Stack(_) => true,
        FunctionParams::Dynamic(_) => false,
        FunctionParams::Named(_) => {
            bc.lexical() || bc.env().is_some() || matches!(bc.arglist().kind(), ValueKind::Fixnum(_))
        }
    };

    let shape = match bc.params() {
        FunctionParams::Stack(template) => match template.call_shape(nargs) {
            Ok(shape) => Some(shape),
            Err(error) => {
                return Vm::from_context(ctx).cleanup_bytecode_frame(
                    Err(stack_call_shape_flow(*template, nargs, error)),
                    condition_stack_base,
                    specpdl_base,
                    frame_base,
                );
            }
        },
        FunctionParams::Dynamic(params) => {
            if let Err(flow) =
                Vm::from_context(ctx).bind_dynamic_bytecode_formals(*params, args_start, nargs, func_value)
            {
                return Vm::from_context(ctx).cleanup_bytecode_frame(
                    Err(flow),
                    condition_stack_base,
                    specpdl_base,
                    frame_base,
                );
            }
            None
        }
        FunctionParams::Named(_) => {
            let Some(shape) = bc.params().stack_shape() else {
                return Vm::from_context(ctx).cleanup_bytecode_frame(
                    Err(invalid_bytecode_flow()),
                    condition_stack_base,
                    specpdl_base,
                    frame_base,
                );
            };
            if !(shape.required() <= nargs
                && (shape.rest().is_present() || nargs <= shape.nonrest()))
            {
                let arity = Value::cons(
                    Value::fixnum(shape.required() as i64),
                    Value::fixnum(shape.nonrest() as i64),
                );
                return Vm::from_context(ctx).cleanup_bytecode_frame(
                    Err(signal(
                        LispCondition::WrongNumberOfArguments,
                        vec![arity, Value::fixnum(nargs as i64)],
                    )),
                    condition_stack_base,
                    specpdl_base,
                    frame_base,
                );
            }
            Some(shape)
        }
    };

    let nonrest = shape.map_or(0, |s| s.nonrest());
    let has_rest = shape.is_some_and(|s| s.rest().is_present());

    let frame_limit = match frame_base.checked_add(bc.max_stack().get()) {
        Some(limit) => limit,
        None => {
            return Vm::from_context(ctx).cleanup_bytecode_frame(
                Err(crate::emacs_core::bytecode::function_slots::FrameStorageError::Overflow
                    .into_flow()),
                condition_stack_base,
                specpdl_base,
                frame_base,
            );
        }
    };
    if ctx.bc_buf.capacity() < frame_limit
        && let Err(error) = ctx.bc_buf.try_reserve_exact(frame_limit - ctx.bc_buf.len())
    {
        return Vm::from_context(ctx).cleanup_bytecode_frame(
            Err(crate::emacs_core::bytecode::function_slots::FrameStorageError::from(error)
                .into_flow()),
            condition_stack_base,
            specpdl_base,
            frame_base,
        );
    }

    let has_named_params = nonrest > 0 || has_rest;
    if params_on_stack {
        let seed_slots = shape.and_then(|s| s.entry_depth().ok());
        if seed_slots.is_none_or(|slots| slots > bc.max_stack().get()) {
            ctx.bc_buf.truncate(frame_base);
            ctx.bc_frames.pop();
            return Err(invalid_bytecode_flow());
        }
        let copied = nargs.min(nonrest);
        copy_frame_arguments(&mut ctx.bc_buf, args_start, copied);
        for _ in copied..nonrest {
            ctx.bc_buf.push(Value::NIL);
        }
        if has_rest {
            let rest_list = if nargs > nonrest {
                ctx.tagged_heap
                    .list_from_slice(&ctx.bc_buf[args_start + nonrest..args_start + nargs])
            } else {
                Value::NIL
            };
            ctx.bc_buf.push(rest_list);
        }
    }

    if has_named_params && !params_on_stack {
        let FunctionParams::Named(named_params) = bc.params() else {
            return Vm::from_context(ctx).cleanup_bytecode_frame(
                Err(invalid_bytecode_flow()),
                condition_stack_base,
                specpdl_base,
                frame_base,
            );
        };
        let mut arg_idx = 0;
        for param in &named_params.required {
            let val = if arg_idx < nargs {
                ctx.bc_buf[args_start + arg_idx]
            } else {
                Value::NIL
            };
            if let Err(flow) = ctx.try_specbind(*param, val) {
                return Vm::from_context(ctx).cleanup_bytecode_frame(
                    Err(flow),
                    condition_stack_base,
                    specpdl_base,
                    frame_base,
                );
            }
            arg_idx += 1;
        }
        for param in &named_params.optional {
            let val = if arg_idx < nargs {
                ctx.bc_buf[args_start + arg_idx]
            } else {
                Value::NIL
            };
            if let Err(flow) = ctx.try_specbind(*param, val) {
                return Vm::from_context(ctx).cleanup_bytecode_frame(
                    Err(flow),
                    condition_stack_base,
                    specpdl_base,
                    frame_base,
                );
            }
            arg_idx += 1;
        }
        if let Some(rest_name) = named_params.rest {
            let rest_list = if arg_idx < nargs {
                ctx.tagged_heap
                    .list_from_slice(&ctx.bc_buf[args_start + arg_idx..args_start + nargs])
            } else {
                Value::NIL
            };
            if let Err(flow) = ctx.try_specbind(rest_name, rest_list) {
                return Vm::from_context(ctx).cleanup_bytecode_frame(
                    Err(flow),
                    condition_stack_base,
                    specpdl_base,
                    frame_base,
                );
            }
        }
    }

    // 闭包捕获词法环境安装（对齐 Vm::run_frame）
    if let Some(env) = bc.env() {
        let old_lexenv = ctx.lexenv;
        ctx.push_specpdl_with(|| SpecBinding::LexicalEnv { old_lexenv });
        ctx.lexenv = env;
    }

    // 构造活动帧并进入 dynasm-rs 模板机器码
    let mut frame = BaselineFrame {
        ctx: ctx as *mut Context,
        func: bc as *const ByteCodeFunction,
        bc_buf_ptr: ctx.bc_buf.as_mut_ptr() as *mut usize,
        sp_idx: ctx.bc_buf.len(),
        frame_base,
        frame_limit,
        bc_position,
        consts_ptr: bc.constants().as_ptr() as *const usize,
        pc_addrs: unit.pc_addrs.as_ptr(),
        pc_addrs_len: unit.pc_addrs.len(),
        handlers: &mut handlers as *mut HandlerStack,
        bind_stack: &mut bind_stack as *mut BindStack,
        result_bits: Value::NIL.bits(),
        quit_counter: 0,
        pending_flow: None,
    };

    // SAFETY: `unit` 在整个调用期间被局部 `Rc` 持有，代码页有效；`frame` 驻留于当前 Rust 栈；
    // `bc_buf` 已预留至 `frame_limit` 且 `func_value` 由 `ctx.bc_frames` 持有 GC 根。
    let status = unsafe { (unit.entry_fn)(&mut frame as *mut BaselineFrame) };

    let eval_res = if status == STATUS_OK {
        // SAFETY: 机器码 `Op::Return` 写入的是来自 `bc_buf` 的合法 tagged `Value` 位模式。
        Ok(unsafe { Value::from_bits(frame.result_bits) })
    } else {
        BASELINE_CACHE.with(|c| c.borrow_mut().stats.flows += 1);
        match frame.pending_flow.take() {
            Some(flow) => Err(flow),
            None => Err(signal(
                LispCondition::Error,
                vec![Value::string("baseline_jit: missing pending flow")],
            )),
        }
    };

    let eval_res = ctx.dispatch_signal_result_if_needed(eval_res);
    Vm::from_context(ctx).cleanup_bytecode_frame(
        eval_res,
        condition_stack_base,
        specpdl_base,
        frame_base,
    )
}
