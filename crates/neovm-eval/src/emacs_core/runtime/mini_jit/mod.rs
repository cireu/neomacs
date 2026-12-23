//! MiniJIT：Bytecode-First + 跨函数整体解析 SSA JIT（实验性极简后端）。
//!
//! 通过单开关 `NEOVM_MINI_JIT=1` 启用；启用后在字节码调用入口完全绕开原有 `jit/`，
//! 采用以下极简架构：
//! 1. 跨函数字节码整体 parse 进同一张 Block-Parameter SSA IR（无独立内联规划器）；
//! 2. 符号定义/`advice-add`/`advice-remove` 变更经反向依赖表直接抛弃受影响单元（热路径 0 函数守卫）；
//! 3. 仅动态数据假设（类型检查、62 位溢出、动态闭包值、执行途中被作废）使用 `Guard + OSR-Exit`，
//!    OSR-Exit 通过 Unroll-and-Resume 直接复用 `Vm::run_resumed_frame_latched` 退回 Tier-0 VM。

mod codegen;
mod deps;
mod expand_primitives;
mod ir;
mod parser;

use std::rc::Rc;

use crate::emacs_core::bytecode::value_api::TaggedValueBytecodeExt;
use crate::emacs_core::bytecode::{ByteCodeFunction, Vm};
use crate::emacs_core::eval::{Context, LispArgVec};
use neovm_value::error::EvalResult;
use neovm_value::intern::SymId;
use neovm_value::tagged::gc::WatchSignal;
use neovm_value::value::Value;
use smallvec::SmallVec;

pub(crate) use deps::{
    MINI_JIT, MiniJitUnit, OsrExitDesc, RuntimeExitSlot, STATUS_OK, STATUS_OSR_TAG, STATUS_SIGNAL,
    compile_threshold, enabled, trace_roots,
};
#[cfg(test)]
pub(crate) use deps::set_enabled_for_test;

/// 导出给上层 REPL / 测试的 MiniJIT 统计摘要。
pub fn stats_summary() -> String {
    let s = deps::stats_snapshot();
    format!(
        "mini_jit(enabled={} compiled={} hits={} refused={} invalidations={} osr_exits={} signals={})",
        enabled(),
        s.compiled,
        s.hits,
        s.refused,
        s.invalidations,
        s.osr_exits,
        s.signals
    )
}

/// 宿主辅助函数：从机器码调用任意 Lisp 函数或 C/Rust 原语。
unsafe extern "C" fn mini_jit_call_host(
    ctx_ptr: *mut u8,
    callee_bits: i64,
    args_ptr: *const usize,
    nargs: i64,
    out_val: *mut usize,
) -> i64 {
    // SAFETY: `ctx_ptr` 由外层 `try_call_bytecode` 传入的有效 `&mut Context`。
    let ctx = unsafe { &mut *(ctx_ptr as *mut Context) };
    // SAFETY: `callee_bits` 来源于被 `pinned_values` 固定的合法 `Value`。
    let callee = unsafe { Value::from_bits(callee_bits as usize) };
    let n = nargs as usize;
    let mut args = LispArgVec::new();
    for i in 0..n {
        // SAFETY: `args_ptr` 指向机器码栈槽中连续的 `n` 个 tagged `Value` 位。
        let v = unsafe { Value::from_bits(*args_ptr.add(i)) };
        args.push(v);
    }
    match ctx.apply(callee, args) {
        Ok(v) => {
            unsafe { *out_val = v.bits() };
            STATUS_OK
        }
        Err(flow) => {
            MINI_JIT.with(|cell| {
                cell.borrow_mut().pending_flow = Some(flow);
            });
            STATUS_SIGNAL
        }
    }
}

/// 宿主辅助函数：`VirtualRest` 逃逸或 `Op::List` 时在堆上构造 cons 链表。
unsafe extern "C" fn mini_jit_build_list(
    ctx_ptr: *mut u8,
    elems_ptr: *const usize,
    n: i64,
    out_val: *mut usize,
) -> i64 {
    let ctx = unsafe { &mut *(ctx_ptr as *mut Context) };
    let count = n as usize;
    let mut vals: SmallVec<[Value; 8]> = SmallVec::with_capacity(count);
    for i in 0..count {
        let v = unsafe { Value::from_bits(*elems_ptr.add(i)) };
        vals.push(v);
    }
    let list = ctx.tagged_heap.list_from_slice(&vals);
    unsafe { *out_val = list.bits() };
    STATUS_OK
}

/// 宿主辅助函数：动态变量读取（`Op::VarRef`）。
unsafe extern "C" fn mini_jit_var_ref(
    ctx_ptr: *mut u8,
    sym_raw: i64,
    out_val: *mut usize,
) -> i64 {
    let ctx = unsafe { &mut *(ctx_ptr as *mut Context) };
    // SAFETY: `sym_raw` 为编译期 intern 的合法 `SymId`。
    let sym = unsafe { SymId::from_raw(sym_raw as u32) };
    match ctx.eval_symbol_by_id(sym) {
        Ok(v) => {
            unsafe { *out_val = v.bits() };
            STATUS_OK
        }
        Err(flow) => {
            MINI_JIT.with(|cell| {
                cell.borrow_mut().pending_flow = Some(flow);
            });
            STATUS_SIGNAL
        }
    }
}

/// 宿主辅助函数：动态变量写入（`Op::VarSet`）。
unsafe extern "C" fn mini_jit_var_set(
    ctx_ptr: *mut u8,
    sym_raw: i64,
    val_bits: i64,
    out_val: *mut usize,
) -> i64 {
    let ctx = unsafe { &mut *(ctx_ptr as *mut Context) };
    let sym = unsafe { SymId::from_raw(sym_raw as u32) };
    let val = unsafe { Value::from_bits(val_bits as usize) };
    let res = if ctx.try_set_plain_variable(sym, val) || ctx.try_set_var_cached(sym, val) {
        Ok(())
    } else {
        let mut vm = Vm::from_context(ctx);
        vm.assign_var_id(sym, val)
    };
    match res {
        Ok(()) => {
            unsafe { *out_val = val.bits() };
            STATUS_OK
        }
        Err(flow) => {
            MINI_JIT.with(|cell| {
                cell.borrow_mut().pending_flow = Some(flow);
            });
            STATUS_SIGNAL
        }
    }
}

/// 宿主辅助函数：直调 `cons(car, cdr)`（跳过 `ctx.apply` 与 `obarray` 查找，永不 signal）。
unsafe extern "C" fn mini_jit_cons(ctx_ptr: *mut u8, car_bits: i64, cdr_bits: i64) -> i64 {
    let ctx = unsafe { &mut *(ctx_ptr as *mut Context) };
    let car = unsafe { Value::from_bits(car_bits as usize) };
    let cdr = unsafe { Value::from_bits(cdr_bits as usize) };
    ctx.tagged_heap.alloc_cons(car, cdr).bits() as i64
}

/// 宿主辅助函数：单参原语统一直调入口（`Length` / `Nreverse`，跳过 `ctx.apply`）。
unsafe extern "C" fn mini_jit_prim1(
    ctx_ptr: *mut u8,
    kind_raw: i64,
    arg_bits: i64,
    out_val: *mut usize,
) -> i64 {
    let ctx = unsafe { &mut *(ctx_ptr as *mut Context) };
    let arg = unsafe { Value::from_bits(arg_bits as usize) };
    let res = match kind_raw as u8 {
        0 => crate::emacs_core::builtins::builtin_length_1(ctx, arg),
        1 => crate::emacs_core::builtins::builtin_nreverse_1(ctx, arg),
        _ => unreachable!("invalid mini_jit_prim1 kind: {kind_raw}"),
    };
    match res {
        Ok(v) => {
            unsafe { *out_val = v.bits() };
            STATUS_OK
        }
        Err(flow) => {
            MINI_JIT.with(|cell| {
                cell.borrow_mut().pending_flow = Some(flow);
            });
            STATUS_SIGNAL
        }
    }
}

/// 宿主辅助函数：双参列表原语统一直调入口（`Nth` / `Nthcdr` / `Elt` / `Setcar` / `Setcdr` / `Nconc`）。
unsafe extern "C" fn mini_jit_prim2(
    ctx_ptr: *mut u8,
    kind_raw: i64,
    a_bits: i64,
    b_bits: i64,
    out_val: *mut usize,
) -> i64 {
    let ctx = unsafe { &mut *(ctx_ptr as *mut Context) };
    let a = unsafe { Value::from_bits(a_bits as usize) };
    let b = unsafe { Value::from_bits(b_bits as usize) };
    let res = match kind_raw as u8 {
        0 => crate::emacs_core::builtins::bytecode_nth_values(a, b),
        1 => crate::emacs_core::builtins::builtin_nthcdr_2(ctx, a, b),
        2 => crate::emacs_core::builtins::builtin_elt_2(ctx, a, b),
        3 => crate::emacs_core::builtins::builtin_setcar_2(ctx, a, b),
        4 => crate::emacs_core::builtins::builtin_setcdr_2(ctx, a, b),
        5 => crate::emacs_core::builtins::builtin_nconc_slice_values(&[a, b]),
        _ => unreachable!("invalid mini_jit_prim2 kind: {kind_raw}"),
    };
    match res {
        Ok(v) => {
            unsafe { *out_val = v.bits() };
            STATUS_OK
        }
        Err(flow) => {
            MINI_JIT.with(|cell| {
                cell.borrow_mut().pending_flow = Some(flow);
            });
            STATUS_SIGNAL
        }
    }
}

/// 宿主辅助函数：`symbols-with-pos-enabled` 开启且操作数含 veclike 时的 `eq` 冷路径（纯只读，无分配、永不 signal）。
unsafe extern "C" fn mini_jit_eq_swp(a_bits: i64, b_bits: i64) -> i64 {
    // SAFETY: `a_bits`/`b_bits` 均为机器码寄存器中存活的合法 tagged `Value`。
    let a = unsafe { Value::from_bits(a_bits as usize) };
    let b = unsafe { Value::from_bits(b_bits as usize) };
    i64::from(neovm_value::value::eq_value_swp(&a, &b, true))
}

/// 尝试将入口字节码函数整体解析、优化并编译为 `MiniJitUnit`。
fn compile_entry(
    ctx: &mut Context,
    bc: &ByteCodeFunction,
    func_value: Value,
) -> Result<Rc<MiniJitUnit>, &'static str> {
    let mut parsed = parser::parse_entry_function(ctx, bc, func_value)?;
    ir::optimize(&mut parsed.ir);

    let unit_id = MINI_JIT.with(|cell| cell.borrow_mut().alloc_id());
    let watch_signal = WatchSignal::new();

    let compiled = MINI_JIT.with(|cell| -> Result<codegen::CompiledCode, String> {
        let mut st = cell.borrow_mut();
        if st.jit_module.is_none() {
            let m = codegen::create_jit_module(
                mini_jit_call_host as *const () as *const u8,
                mini_jit_build_list as *const () as *const u8,
                mini_jit_var_ref as *const () as *const u8,
                mini_jit_var_set as *const () as *const u8,
                mini_jit_cons as *const () as *const u8,
                mini_jit_prim1 as *const () as *const u8,
                mini_jit_prim2 as *const () as *const u8,
                mini_jit_eq_swp as *const () as *const u8,
            )?;
            st.jit_module = Some(m);
        }
        let module = st.jit_module.as_mut().unwrap();
        codegen::compile_ir(module, unit_id, func_value, &parsed.ir, &watch_signal)
    });

    let compiled = match compiled {
        Ok(c) => c,
        Err(_) => return Err("codegen_err"),
    };

    // 将本编译单元依赖的全部符号函数槽经封闭写边界 `ObarrayWriteAccess::watch_symbol` 挂入 `WatchParkingLot`。
    let mut obarray = ctx.obarray_mut();
    for &sym in &parsed.deps {
        obarray.watch_symbol(
            sym,
            neovm_value::tagged::gc::SymbolSlot::Function,
            &watch_signal,
        );
    }

    let unit = Rc::new(MiniJitUnit {
        id: unit_id,
        entry_func: func_value,
        min_args: parsed.min_args,
        nonrest: parsed.nonrest,
        has_rest: parsed.has_rest,
        code_ptr: compiled.code_ptr,
        pinned_values: parsed.pinned_values,
        exits: compiled.exits,
        max_exit_buf: compiled.max_exit_buf,
        max_root_slots: compiled.max_root_slots,
        watch_signal,
        active_frames: std::cell::Cell::new(0),
    });

    MINI_JIT.with(|cell| {
        cell.borrow_mut().insert_unit(Rc::clone(&unit));
    });
    Ok(unit)
}

/// 根据 `RuntimeExitSlot` 和 `exit_buf` 还原单个栈槽值（`VirtualRest` 现场物化为 cons 链表）。
fn reconstruct_slot(ctx: &mut Context, slot: &RuntimeExitSlot, buf: &[usize]) -> Value {
    match slot {
        RuntimeExitSlot::Const(v) => *v,
        RuntimeExitSlot::BufSlot(idx) => {
            // SAFETY: 机器码冷路径写入的是已 re-box 的合法 tagged `Value`。
            unsafe { Value::from_bits(buf[*idx as usize]) }
        }
        RuntimeExitSlot::VirtualRest(elems) => {
            if elems.is_empty() {
                return Value::NIL;
            }
            let mut vals: SmallVec<[Value; 8]> = SmallVec::with_capacity(elems.len());
            for e in elems {
                vals.push(reconstruct_slot(ctx, e, buf));
            }
            ctx.tagged_heap.list_from_slice(&vals)
        }
    }
}

/// OSR-Exit 驱动：Unroll-and-Resume，将跨函数多层逻辑帧从最内层向外逐层交给 Tier-0 `Vm` 续跑。
fn osr_exit_resume(ctx: &mut Context, desc: &OsrExitDesc, exit_buf: &[usize]) -> EvalResult {
    debug_assert!(!desc.frames.is_empty());

    // 先一次性把所有逻辑帧的栈槽还原为 `Value`（避免内层执行触发 GC 影响 `exit_buf`）
    let mut restored_frames: SmallVec<[(Value, usize, SmallVec<[Value; 8]>); 4]> =
        SmallVec::with_capacity(desc.frames.len());
    for frame in &desc.frames {
        let mut stk: SmallVec<[Value; 8]> = SmallVec::with_capacity(frame.slots.len());
        for s in &frame.slots {
            stk.push(reconstruct_slot(ctx, s, exit_buf));
        }
        restored_frames.push((frame.func_val, frame.resume_pc, stk));
    }

    // 把所有待恢复帧的 `func_val` 与 `stk` 压入 `bc_buf` 保活，防止最内层执行触发 GC 回收外层待恢复对象
    let root_base = ctx.bc_buf.len();
    for (fval, _, stk) in &restored_frames {
        ctx.bc_buf.push(*fval);
        ctx.bc_buf.extend_from_slice(stk);
    }

    // 若由循环回边 `PollQuit` 触发退回，先在此合法轮询点执行一次 `maybe_quit()`：
    // - 真有 C-g / 未屏蔽异步中断时直接返回 `Err(quit)`；
    // - 若 `inhibit-quit` 为 t 或仅消费了异步 tick，则继续由 Tier-0 VM 续跑剩余迭代。
    if desc.poll_quit
        && let Err(flow) = ctx.maybe_quit()
    {
        ctx.bc_buf.truncate(root_base);
        return Err(flow);
    }

    let mut last_res: Option<EvalResult> = None;

    // 从最内层逻辑帧逐层向外续跑，每层返回结果压回外层栈顶后从 `call_pc + 1` 继续执行
    while let Some((func_val, resume_pc, mut stk)) = restored_frames.pop() {
        if let Some(prev) = last_res.take() {
            match prev {
                Ok(val) => stk.push(val),
                Err(flow) => {
                    // Phase 1 穿透的帧不包含 catch/condition-case，异常直接继续向上冒泡
                    ctx.bc_buf.truncate(root_base);
                    return Err(flow);
                }
            }
        }
        let Some(bc_ptr) = func_val
            .get_bytecode_data()
            .map(|b| b as *const ByteCodeFunction)
        else {
            ctx.bc_buf.truncate(root_base);
            return Err(neovm_value::error::signal(
                neovm_value::error::LispCondition::InvalidFunction,
                vec![func_val],
            ));
        };
        let specpdl_base = ctx.specpdl.len();
        let cond_base = ctx.condition_stack.len();
        let mut vm = Vm::from_context(ctx);
        // SAFETY: `func_val` 已被 `bc_buf[root_base..]` 牢牢固定在 GC 根集合中。
        let res = vm.run_resumed_frame_latched(
            unsafe { &*bc_ptr },
            func_val,
            resume_pc,
            &stk,
            0,
            &[],
            specpdl_base,
            cond_base,
            true,
        );
        last_res = Some(res);
    }

    ctx.bc_buf.truncate(root_base);
    last_res.unwrap()
}

/// MiniJIT 统一字节码调用入口。
///
/// 返回 `Some(EvalResult)` 表示已由 MiniJIT 执行完毕（含 OSR-Exit 退回完成）；
/// 返回 `None` 表示本次暂交回 Tier-0 VM（未达热阈值、参数不匹配或暂不支持的字节码）。
pub(crate) fn try_call_bytecode(
    ctx: &mut Context,
    bc: &ByteCodeFunction,
    args: &[Value],
    func_value: Value,
) -> Option<EvalResult> {
    if !enabled() || !func_value.is_heap_object() {
        return None;
    }
    let entry_bits = func_value.bits();

    // 1. 快速查表；未命中则推进热度并在达阈值时编译
    let fn_epoch = ctx.obarray.function_epoch();
    let unit = MINI_JIT.with(|cell| {
        let mut st = cell.borrow_mut();
        st.sync_function_epoch(fn_epoch);
        if let Some(u) = st.lookup(entry_bits) {
            st.stats.hits += 1;
            return Some(u);
        }
        if st.is_refused(entry_bits) {
            return None;
        }
        let heat = st.bump_heat(entry_bits);
        if heat < compile_threshold() {
            return None;
        }
        drop(st);
        match compile_entry(ctx, bc, func_value) {
            Ok(u) => {
                MINI_JIT.with(|c| c.borrow_mut().stats.hits += 1);
                Some(u)
            }
            Err(reason) => {
                MINI_JIT.with(|c| c.borrow_mut().mark_refused(entry_bits, reason));
                None
            }
        }
    })?;

    // 2. 参数个数检查与 &optional / &rest 规范化（不匹配时交回 VM 报标准错）
    let nargs = args.len();
    if nargs < unit.min_args || (!unit.has_rest && nargs > unit.nonrest) {
        return None;
    }
    let mut normalized_args: SmallVec<[Value; 16]> = SmallVec::new();
    let args_ptr = if !unit.has_rest && nargs == unit.nonrest {
        // 固定实参零拷贝直传
        args.as_ptr() as *const usize
    } else {
        let fixed = nargs.min(unit.nonrest);
        normalized_args.extend_from_slice(&args[..fixed]);
        for _ in fixed..unit.nonrest {
            normalized_args.push(Value::NIL);
        }
        if unit.has_rest {
            let rest = if nargs > unit.nonrest {
                ctx.tagged_heap.list_from_slice(&args[unit.nonrest..nargs])
            } else {
                Value::NIL
            };
            normalized_args.push(rest);
        }
        normalized_args.as_ptr() as *const usize
    };

    // 3. 分配定址 safepoint 根槽切片（<=32 槽直接放栈上零堆分配！）
    let mut stack_roots = [0usize; 32];
    let mut heap_roots: Box<[usize]> = if unit.max_root_slots > stack_roots.len() {
        vec![0usize; unit.max_root_slots].into_boxed_slice()
    } else {
        Box::new([])
    };
    let root_slots_ptr = if unit.max_root_slots > 0 {
        let ptr = if unit.max_root_slots <= stack_roots.len() {
            stack_roots.as_mut_ptr()
        } else {
            heap_roots.as_mut_ptr()
        };
        MINI_JIT.with(|cell| {
            cell.borrow_mut()
                .active_root_frames
                .push((ptr as *const usize, unit.max_root_slots));
        });
        ptr
    } else {
        std::ptr::null_mut()
    };

    // 准备本次调用专用的 exit_buf（使用局部 SmallVec，避免递归重入相互覆盖！）
    let mut local_exit_buf: SmallVec<[usize; 16]> = SmallVec::new();
    if unit.max_exit_buf > 0 {
        local_exit_buf.resize(unit.max_exit_buf, 0);
    }
    let exit_buf_ptr = if unit.max_exit_buf > 0 {
        local_exit_buf.as_mut_ptr()
    } else {
        std::ptr::null_mut()
    };

    let mut out_val: usize = 0;
    // 第 3 个参数传入自递归剩余深度预算（800 层，归零后自动 OSR-Exit 交回 VM 报 max-lisp-eval-depth）
    const MAX_SELF_RECURSION_DEPTH: usize = 800;

    // 递增活跃帧计数，保证运行期间即使被 `WatchParkingLot` 置脏淘汰也不释放本单元内存与 GC 根
    unit.active_frames.set(unit.active_frames.get() + 1);
    let status = unsafe {
        (unit.code_ptr)(
            ctx as *mut Context as *mut u8,
            args_ptr,
            MAX_SELF_RECURSION_DEPTH,
            &mut out_val as *mut usize,
            exit_buf_ptr,
            root_slots_ptr,
        )
    };
    let rem = unit.active_frames.get() - 1;
    unit.active_frames.set(rem);
    if unit.watch_signal.is_dirty() {
        MINI_JIT.with(|cell| cell.borrow_mut().retire_if_dirty(&unit));
    }

    if unit.max_root_slots > 0 {
        MINI_JIT.with(|cell| {
            cell.borrow_mut().active_root_frames.pop();
        });
    }
    drop(heap_roots);
    drop(normalized_args);

    let res = if status == STATUS_OK {
        // SAFETY: 机器码按 ABI 写入合法 tagged `Value`。
        Ok(unsafe { Value::from_bits(out_val) })
    } else if status == STATUS_SIGNAL {
        let flow = MINI_JIT.with(|cell| {
            let mut st = cell.borrow_mut();
            st.stats.signals += 1;
            st.pending_flow.take()
        });
        match flow {
            Some(f) => Err(f),
            None => Err(neovm_value::error::signal(
                neovm_value::error::LispCondition::Error,
                vec![Value::string("mini_jit: missing pending flow")],
            )),
        }
    } else if (status & 3) == STATUS_OSR_TAG {
        let exit_id = (status >> 2) as usize;
        MINI_JIT.with(|cell| cell.borrow_mut().stats.osr_exits += 1);
        let desc = &unit.exits[exit_id];
        osr_exit_resume(ctx, desc, &local_exit_buf[..desc.buf_len as usize])
    } else {
        unreachable!("unexpected mini_jit status code: {status}");
    };

    if rem == 0 {
        MINI_JIT.with(|cell| cell.borrow_mut().sweep_retired());
    }
    Some(res)
}
