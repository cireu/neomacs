//! Baseline JIT 运行期帧定义与 `extern "C"` 宿主辅助函数集合。
//!
//! 设计原则：
//! - 模板机器码不产生任何不可控 OSR-Exit；所有类型慢路径、溢出、异常、动态绑定、
//!   处理器栈与通用函数调用全部通过本模块原位完成，返回后继续在机器码下一条指令执行。
//! - 严格遵守 `ctx.bc_buf` 的 publish-before-GC 契约：
//!   每次进入可能触发 GC、分配或重入 Lisp 的辅助函数时，先用 `sync_in` 将机器码当前
//!   栈指针长度写回 `ctx.bc_buf`；退出前用 `sync_out` 把最新的 `bc_buf.as_mut_ptr()`
//!   与 `bc_buf.len()` 回写到 `BaselineFrame`，机器码侧随即重载 `r15` / `r13`。

use crate::emacs_core::builtins;
use crate::emacs_core::bytecode::value_api::TaggedValueBytecodeExt as _;
use crate::emacs_core::bytecode::vm::{
    BindStack, Handler, HandlerStack, publish_primitive_position, release_bytecode_frame,
    resolve_switch_target, sym_id_at, vm_switch_target,
};
use crate::emacs_core::bytecode::{
    ArithGenericKind, ByteCodeFunction, ByteCodeFunctionExt as _, Vm,
};
use crate::emacs_core::eval::{
    ConditionFrame, Context, InlineSubrKind, LispArgVec, NativeUnwindAction, PrimitiveReentry,
    ResumeTarget, SpecBinding,
};
use neovm_value::error::{Flow, LispCondition, signal};
use neovm_value::intern::SymId;
use neovm_value::tagged::header::VecLikeType;
use neovm_value::value::{Value, ValueKind};

/// 辅助函数正常返回码：继续执行机器码下一条指令。
pub(crate) const STATUS_OK: i64 = 0;
/// 辅助函数异常/非局部跳转返回码：需进入本帧异常分发或向上冒泡。
pub(crate) const STATUS_FLOW: i64 = 1;

/// `bj_prim1` 分发标签（单操作数原语与慢路径类型谓词）。
#[repr(u64)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Prim1Kind {
    Length = 0,
    Nreverse = 1,
    SymbolValue = 2,
    SymbolFunction = 3,
    IntegerpSlow = 4,
    NumberpSlow = 5,
    SymbolpSlow = 6,
}

/// `bj_prim2` 分发标签（双操作数原语与慢路径比较/索引）。
#[repr(u64)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Prim2Kind {
    Nth = 0,
    Nthcdr = 1,
    Elt = 2,
    Setcar = 3,
    Setcdr = 4,
    Nconc = 5,
    Member = 6,
    Memq = 7,
    Assq = 8,
    Equal = 9,
    EqSlow = 10,
    StringEqual = 11,
    StringLessp = 12,
    ArefSlow = 13,
    Set = 14,
    Fset = 15,
    Get = 16,
}

/// `bj_prim3` 分发标签（三操作数原语）。
#[repr(u64)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Prim3Kind {
    Substring = 0,
    Aset = 1,
    Put = 2,
}

/// `bj_push_handler` 分发标签。
#[repr(u64)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum HandlerPushKind {
    ConditionCase = 0,
    ConditionCaseRaw = 1,
    Catch = 2,
}

/// `bj_save_op` 分发标签。
#[repr(u64)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum SaveOpKind {
    SaveCurrentBuffer = 0,
    SaveExcursion = 1,
    SaveRestriction = 2,
    SaveWindowExcursion = 3,
}

/// `bj_arith1` / `bj_arith2` 算术操作标签（对应 `ArithGenericKind`）。
#[repr(u64)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum ArithOpKind {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Rem = 4,
    Add1 = 5,
    Sub1 = 6,
    Negate = 7,
    Eqlsign = 8,
    Gtr = 9,
    Lss = 10,
    Leq = 11,
    Geq = 12,
    Max = 13,
    Min = 14,
}

impl ArithOpKind {
    fn from_u64(raw: u64) -> Self {
        match raw {
            0 => Self::Add,
            1 => Self::Sub,
            2 => Self::Mul,
            3 => Self::Div,
            4 => Self::Rem,
            5 => Self::Add1,
            6 => Self::Sub1,
            7 => Self::Negate,
            8 => Self::Eqlsign,
            9 => Self::Gtr,
            10 => Self::Lss,
            11 => Self::Leq,
            12 => Self::Geq,
            13 => Self::Max,
            14 => Self::Min,
            _ => unreachable!("invalid ArithOpKind: {raw}"),
        }
    }

    fn into_generic(self) -> ArithGenericKind {
        match self {
            Self::Add => ArithGenericKind::Add,
            Self::Sub => ArithGenericKind::Sub,
            Self::Mul => ArithGenericKind::Mul,
            Self::Div => ArithGenericKind::Div,
            Self::Rem => ArithGenericKind::Rem,
            Self::Add1 => ArithGenericKind::Add1,
            Self::Sub1 => ArithGenericKind::Sub1,
            Self::Negate => ArithGenericKind::Negate,
            Self::Eqlsign => ArithGenericKind::NumEq,
            Self::Gtr => ArithGenericKind::Gt,
            Self::Lss => ArithGenericKind::Lt,
            Self::Leq => ArithGenericKind::Le,
            Self::Geq => ArithGenericKind::Ge,
            Self::Max => ArithGenericKind::Max,
            Self::Min => ArithGenericKind::Min,
        }
    }
}

/// 驻留在 Rust 栈上的 Baseline JIT 活动帧上下文（`#[repr(C)]`，通过 `rbx` 传入机器码）。
#[repr(C)]
pub(crate) struct BaselineFrame {
    /// 当前求值器上下文 `&mut Context`。
    pub(crate) ctx: *mut Context,
    /// 当前执行的字节码函数元数据（由 `bc_frames` 持有 GC 根保活）。
    pub(crate) func: *const ByteCodeFunction,
    /// `ctx.bc_buf.as_mut_ptr()` 快照，供机器码加载 `r15`。
    pub(crate) bc_buf_ptr: *mut usize,
    /// 当前操作数栈长度（`ctx.bc_buf.len()`），在进入/离开 helper 时双向同步。
    pub(crate) sp_idx: usize,
    /// 本帧在 `ctx.bc_buf` 中的起始槽位下标。
    pub(crate) frame_base: usize,
    /// 本帧所需的最低 `ctx.bc_buf` 容量（`frame_base + max_stack`）。
    pub(crate) frame_limit: usize,
    /// 当前帧在 GNU 字节码栈预算体系中的位置。
    pub(crate) bc_position: usize,
    /// `bc.constants().as_ptr()` 快照，供机器码加载 `r14`。
    pub(crate) consts_ptr: *const usize,
    /// 每条字节码指令 `pc` 对应的原生机器码绝对地址表（用于 `Switch` 与 `condition-case/catch` 跳转）。
    pub(crate) pc_addrs: *const usize,
    /// `pc_addrs` 长度（等于 `ops.len()`）。
    pub(crate) pc_addrs_len: usize,
    /// 本帧 `condition-case`/`catch` 本地标记栈。
    pub(crate) handlers: *mut HandlerStack,
    /// 本帧拥有的动态绑定 / `unwind-protect` / `save-*` 标记栈。
    pub(crate) bind_stack: *mut BindStack,
    /// 正常 `Op::Return` 写入的返回值位模式。
    pub(crate) result_bits: usize,
    /// 循环回边 `C-g` 轮询计数器（低 8 位每 256 次向后跳转溢出一次，对齐 GNU `quitcounter`）。
    pub(crate) quit_counter: u32,
    /// 最近一次 helper 产生的 `Flow`（`STATUS_FLOW` 时有效）。
    pub(crate) pending_flow: Option<Flow>,
}

/// 进入 helper 前，把机器码更新过的栈顶下标同步回 `ctx.bc_buf.len()`。
#[inline(always)]
unsafe fn sync_in<'a>(frame: *mut BaselineFrame) -> (&'a mut Context, &'a ByteCodeFunction) {
    let f = unsafe { &mut *frame };
    let ctx = unsafe { &mut *f.ctx };
    debug_assert!(f.sp_idx <= ctx.bc_buf.capacity());
    unsafe { ctx.bc_buf.set_len(f.sp_idx) };
    let func = unsafe { &*f.func };
    (ctx, func)
}

/// 离开 helper 前，确保 `ctx.bc_buf` 仍有足够容量，并把最新指针和长度写回 `BaselineFrame`。
#[inline(always)]
unsafe fn sync_out(frame: *mut BaselineFrame) {
    let f = unsafe { &mut *frame };
    let ctx = unsafe { &mut *f.ctx };
    if ctx.bc_buf.capacity() < f.frame_limit {
        ctx.bc_buf.reserve(f.frame_limit - ctx.bc_buf.len());
    }
    f.bc_buf_ptr = ctx.bc_buf.as_mut_ptr() as *mut usize;
    f.sp_idx = ctx.bc_buf.len();
}

/// 记录 helper 抛出的 `Flow` 并返回 `STATUS_FLOW`。
#[cold]
#[inline(never)]
unsafe fn record_flow(frame: *mut BaselineFrame, flow: Flow) -> i64 {
    let f = unsafe { &mut *frame };
    f.pending_flow = Some(flow);
    unsafe { sync_out(frame) };
    STATUS_FLOW
}

/// 向后跳转每 256 次触发一次 GC 与 `C-g` 轮询（对齐 GNU `bytecode.c:op_branch`）。
pub(crate) unsafe extern "C" fn bj_poll_quit(frame: *mut BaselineFrame) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let f = unsafe { &*frame };
    release_bytecode_frame(ctx, f.bc_position);
    if let Err(flow) = ctx.bytecode_branch_maybe_gc_and_quit() {
        return unsafe { record_flow(frame, flow) };
    }
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// 当本帧包含 `condition-case` / `catch` 时处理 `pending_flow`：
/// - 若被本帧处理器捕获：直接复用 `Vm::resume_nonlocal` 完成解绑、截栈与压入负载，
///   返回目标字节码 `pc` 对应的原生机器码绝对地址；
/// - 若未被本帧捕获：把更新后的 `flow` 存回 `pending_flow` 并返回 `0`（由外层继续冒泡）。
pub(crate) unsafe extern "C" fn bj_handle_flow(frame: *mut BaselineFrame) -> usize {
    let (ctx, func) = unsafe { sync_in(frame) };
    let f = unsafe { &mut *frame };
    let Some(flow) = f.pending_flow.take() else {
        unsafe { sync_out(frame) };
        return 0;
    };
    let handlers = unsafe { &mut *f.handlers };
    let bind_stack = unsafe { &mut *f.bind_stack };
    let mut target_pc: usize = 0;
    let mut vm = Vm::from_context(ctx);
    match vm.resume_nonlocal(func, &mut target_pc, handlers, bind_stack, flow) {
        Ok(()) => {
            unsafe { sync_out(frame) };
            let f = unsafe { &*frame };
            if target_pc < f.pc_addrs_len {
                unsafe { *f.pc_addrs.add(target_pc) }
            } else {
                // 极端非法目标偏移，转为标准 Invalid byte-code 冒泡
                let f = unsafe { &mut *frame };
                f.pending_flow = Some(crate::emacs_core::bytecode::vm::invalid_bytecode_flow());
                0
            }
        }
        Err(flow) => {
            let f = unsafe { &mut *frame };
            f.pending_flow = Some(flow);
            unsafe { sync_out(frame) };
            0
        }
    }
}

/// `Op::VarRef(idx)` 辅助函数。
pub(crate) unsafe extern "C" fn bj_var_ref(frame: *mut BaselineFrame, const_idx: u64) -> i64 {
    let (ctx, func) = unsafe { sync_in(frame) };
    let name_id = sym_id_at(func.constants(), const_idx as u16);
    let mut vm = Vm::from_context(ctx);
    match vm.fast_path_var_ref(name_id) {
        Ok(val) => {
            ctx.bc_buf.push(val);
            unsafe { sync_out(frame) };
            STATUS_OK
        }
        Err(flow) => unsafe { record_flow(frame, flow) },
    }
}

/// `Op::VarSet(idx)` 辅助函数（先走 plain/cached 快路径，未命中再走可触发 watcher 的通用赋值）。
pub(crate) unsafe extern "C" fn bj_var_set(frame: *mut BaselineFrame, const_idx: u64) -> i64 {
    let (ctx, func) = unsafe { sync_in(frame) };
    let name_id = sym_id_at(func.constants(), const_idx as u16);
    let val = ctx.bc_buf.pop().unwrap_or(Value::NIL);
    if !ctx.try_set_plain_variable(name_id, val) && !ctx.try_set_var_cached(name_id, val) {
        let f = unsafe { &*frame };
        release_bytecode_frame(ctx, f.bc_position);
        let extra = [val];
        let mut vm = Vm::from_context(ctx);
        if let Err(flow) = vm.with_frame_roots(func, &extra, |vm| vm.assign_var_id(name_id, val)) {
            return unsafe { record_flow(frame, flow) };
        }
    }
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// `Op::VarBind(idx)` 辅助函数（严格按 GNU 动态绑定语义执行 `try_specbind` 并记录 `bind_stack`）。
pub(crate) unsafe extern "C" fn bj_var_bind(frame: *mut BaselineFrame, const_idx: u64) -> i64 {
    let (ctx, func) = unsafe { sync_in(frame) };
    let name_id = sym_id_at(func.constants(), const_idx as u16);
    let val = ctx.bc_buf.pop().unwrap_or(Value::NIL);
    let bind_depth = ctx.specpdl.len();
    let f = unsafe { &mut *frame };
    release_bytecode_frame(ctx, f.bc_position);
    if let Err(flow) = ctx.try_specbind(name_id, val) {
        return unsafe { record_flow(frame, flow) };
    }
    unsafe { (*f.bind_stack).push(bind_depth) };
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// `Op::Unbind(n)` 辅助函数。
pub(crate) unsafe extern "C" fn bj_unbind(frame: *mut BaselineFrame, count: u64) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let f = unsafe { &mut *frame };
    let target = unsafe { (*f.bind_stack).consume(count as usize, ctx.specpdl.len()) };
    release_bytecode_frame(ctx, f.bc_position);
    let mut vm = Vm::from_context(ctx);
    if let Err(flow) = vm.unbind_frame_target(target) {
        return unsafe { record_flow(frame, flow) };
    }
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// `Op::Call(n)` 辅助函数：直接零拷贝从 `ctx.bc_buf` 切片发起调用，自动重入 Baseline JIT。
pub(crate) unsafe extern "C" fn bj_call(frame: *mut BaselineFrame, n: u64) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let n = n as usize;
    let len = ctx.bc_buf.len();
    let args_start = len - n;
    let stack_after_call = args_start - 1;
    let func_val = ctx.bc_buf[stack_after_call];
    let f = unsafe { &*frame };
    release_bytecode_frame(ctx, f.bc_position);
    // 对齐 GNU `bytecode.c:Bcall` 与 `Vm::run_loop`：进入被调函数前轮询 `maybe_quit`。
    if let Err(flow) = ctx.maybe_quit() {
        return unsafe { record_flow(frame, flow) };
    }

    let mut vm = Vm::from_context(ctx);
    if let Err(flow) = vm.enter_published_bytecode_call_depth() {
        return unsafe { record_flow(frame, flow) };
    }
    let result = if ctx.debug_on_next_call_is_armed() {
        let mut args = LispArgVec::new();
        args.extend_from_slice(&ctx.bc_buf[args_start..args_start + n]);
        let mut vm = Vm::from_context(ctx);
        vm.call_function_debugged(func_val, args)
    } else {
        let mut vm = Vm::from_context(ctx);
        // SAFETY: `ctx.bc_buf[args_start..args_start + n]` 已发布且受 GC 根保护。
        unsafe { vm.call_function_from_stack_args(func_val, args_start, n, true) }
    };
    {
        let mut vm = Vm::from_context(ctx);
        vm.leave_bytecode_call_depth();
    }
    match result {
        Ok(val) => {
            ctx.bc_buf.truncate(stack_after_call);
            ctx.bc_buf.push(val);
            unsafe { sync_out(frame) };
            STATUS_OK
        }
        Err(flow) => unsafe { record_flow(frame, flow) },
    }
}

/// `Op::Apply(n)` 辅助函数。
pub(crate) unsafe extern "C" fn bj_apply(frame: *mut BaselineFrame, n: u64) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let n = n as usize;
    let f = unsafe { &*frame };
    release_bytecode_frame(ctx, f.bc_position);
    if let Err(flow) = ctx.maybe_quit() {
        return unsafe { record_flow(frame, flow) };
    }
    let res = if n == 0 {
        let stack_after_call = ctx.bc_buf.len().saturating_sub(1);
        let func_val = ctx.bc_buf.last().copied().unwrap_or(Value::NIL);
        let mut vm = Vm::from_context(ctx);
        let r = vm.call_function(func_val, LispArgVec::new());
        r.map(|v| (stack_after_call, v))
    } else {
        let args_start = ctx.bc_buf.len().saturating_sub(n);
        let stack_after_call = args_start.saturating_sub(1);
        let func_val = if args_start > 0 {
            ctx.bc_buf[args_start - 1]
        } else {
            Value::NIL
        };
        let mut vm = Vm::from_context(ctx);
        let r = vm.apply_arguments_from_stack(func_val, args_start, n);
        r.map(|v| (stack_after_call, v))
    };
    match res {
        Ok((stack_after_call, val)) => {
            ctx.bc_buf.truncate(stack_after_call);
            ctx.bc_buf.push(val);
            unsafe { sync_out(frame) };
            STATUS_OK
        }
        Err(flow) => unsafe { record_flow(frame, flow) },
    }
}

/// `Op::CallBuiltin(const_idx, n)` 辅助函数。
pub(crate) unsafe extern "C" fn bj_call_builtin(
    frame: *mut BaselineFrame,
    const_idx: u64,
    n: u64,
) -> i64 {
    let (ctx, func) = unsafe { sync_in(frame) };
    let name_id = sym_id_at(func.constants(), const_idx as u16);
    let n = n as usize;
    let args_start = ctx.bc_buf.len().saturating_sub(n);
    let f = unsafe { &*frame };
    if crate::emacs_core::eval::inline_subr_reentry(name_id) == PrimitiveReentry::MayRunLisp {
        publish_primitive_position(ctx, f.bc_position);
    }
    let res = {
        let mut vm = Vm::from_context(ctx);
        // SAFETY: `ctx.bc_buf[args_start..args_start + n]` 已发布且受 GC 根保护。
        unsafe { vm.dispatch_vm_builtin_by_id_from_stack(func, name_id, args_start, n) }
    };
    match res {
        Ok(val) => {
            ctx.bc_buf.truncate(args_start);
            ctx.bc_buf.push(val);
            if let Err(flow) = ctx.maybe_quit() {
                return unsafe { record_flow(frame, flow) };
            }
            unsafe { sync_out(frame) };
            STATUS_OK
        }
        Err(flow) => unsafe { record_flow(frame, flow) },
    }
}

/// `Op::CallBuiltinSym(sym_raw, n)` 辅助函数（严格按 GNU 原语直调，绕开 advice）。
pub(crate) unsafe extern "C" fn bj_call_builtin_sym(
    frame: *mut BaselineFrame,
    sym_raw: u64,
    n: u64,
) -> i64 {
    let (ctx, func) = unsafe { sync_in(frame) };
    // SAFETY: `sym_raw` 来源于已验证 `Op::CallBuiltinSym(SymId, u8)`。
    let sym = unsafe { SymId::from_raw(sym_raw as u32) };
    let n = n as usize;
    let args_start = ctx.bc_buf.len().saturating_sub(n);
    let f = unsafe { &*frame };
    let inline = crate::emacs_core::eval::inline_subr(sym);
    let res = match inline.kind {
        InlineSubrKind::Point => Vm::from_context(ctx).op_point(),
        InlineSubrKind::PointMin => Vm::from_context(ctx).op_point_min(),
        InlineSubrKind::PointMax => Vm::from_context(ctx).op_point_max(),
        InlineSubrKind::CurrentBuffer => Vm::from_context(ctx).op_current_buffer(),
        InlineSubrKind::Direct => {
            if inline.reentry == PrimitiveReentry::MayRunLisp {
                publish_primitive_position(ctx, f.bc_position);
            }
            Vm::call_fixed_builtin_direct(ctx, inline.function, sym, args_start, n)
        }
        InlineSubrKind::Generic => {
            if inline.reentry == PrimitiveReentry::MayRunLisp {
                publish_primitive_position(ctx, f.bc_position);
            }
            let mut vm = Vm::from_context(ctx);
            // SAFETY: `ctx.bc_buf[args_start..args_start + n]` 已发布且受 GC 根保护。
            unsafe { vm.dispatch_call_builtin_sym(func, sym, args_start, n) }
        }
    };
    match res {
        Ok(val) => {
            ctx.bc_buf.truncate(args_start);
            ctx.bc_buf.push(val);
            if let Err(flow) = ctx.maybe_quit() {
                return unsafe { record_flow(frame, flow) };
            }
            unsafe { sync_out(frame) };
            STATUS_OK
        }
        Err(flow) => unsafe { record_flow(frame, flow) },
    }
}

/// `Op::Switch` 辅助函数：
/// - 返回 `>= 0`：目标字节码 `pc` 对应的原生机器码绝对地址（可直接 `jmp rax`）；
/// - 返回 `0`：未命中跳转表，顺序执行下一条指令（fallthrough）；
/// - 返回 `1`：发生 `Flow`（写入 `pending_flow`），需走异常分发。
pub(crate) unsafe extern "C" fn bj_switch(frame: *mut BaselineFrame, fallthrough_pc: u64) -> usize {
    let (ctx, func) = unsafe { sync_in(frame) };
    let jump_table = ctx.bc_buf.pop().unwrap_or(Value::NIL);
    let dispatch = ctx.bc_buf.pop().unwrap_or(Value::NIL);

    if !matches!(jump_table.kind(), ValueKind::Veclike(VecLikeType::HashTable)) {
        let _ = unsafe {
            record_flow(
                frame,
                signal(
                    LispCondition::WrongTypeArgument,
                    vec![Value::symbol("hash-table-p"), jump_table],
                ),
            )
        };
        return 1;
    }

    let ht = jump_table.as_hash_table().unwrap();
    let target = vm_switch_target(ht, dispatch, ctx.symbols_with_pos_enabled);
    if let Some(target_val) = target {
        match target_val.kind() {
            ValueKind::Fixnum(addr) => {
                match resolve_switch_target(func, fallthrough_pc as usize, addr) {
                    Ok(target_pc) => {
                        unsafe { sync_out(frame) };
                        let f = unsafe { &*frame };
                        if target_pc < f.pc_addrs_len {
                            return unsafe { *f.pc_addrs.add(target_pc) };
                        }
                        let _ = unsafe {
                            record_flow(
                                frame,
                                crate::emacs_core::bytecode::vm::invalid_bytecode_flow(),
                            )
                        };
                        return 1;
                    }
                    Err(flow) => {
                        let _ = unsafe { record_flow(frame, flow) };
                        return 1;
                    }
                }
            }
            _ => {
                let _ = unsafe {
                    record_flow(
                        frame,
                        signal(
                            LispCondition::WrongTypeArgument,
                            vec![Value::symbol("integerp"), target_val],
                        ),
                    )
                };
                return 1;
            }
        }
    }
    unsafe { sync_out(frame) };
    0
}

/// 一元/二元算术与数值比较慢路径（遇到 float / bignum / marker / 溢出 / 非法类型时原位调用，零 OSR）。
pub(crate) unsafe extern "C" fn bj_arith(
    frame: *mut BaselineFrame,
    op_kind: u64,
    pc: u64,
) -> i64 {
    let (ctx, func) = unsafe { sync_in(frame) };
    let kind = ArithOpKind::from_u64(op_kind);
    let nargs = match kind {
        ArithOpKind::Add1 | ArithOpKind::Sub1 | ArithOpKind::Negate => 1usize,
        _ => 2usize,
    };
    let args_start = ctx.bc_buf.len() - nargs;
    let res = {
        let mut vm = Vm::from_context(ctx);
        vm.call_arith_builtin_from_stack_args(func, pc as usize, kind.into_generic(), args_start, nargs)
    };
    match res {
        Ok(val) => {
            ctx.bc_buf.truncate(args_start);
            ctx.bc_buf.push(val);
            unsafe { sync_out(frame) };
            STATUS_OK
        }
        Err(flow) => unsafe { record_flow(frame, flow) },
    }
}

/// `Op::Car` / `Op::Cdr` 遇到既非 cons 又非 nil 时的标准报错路径（正常 cons 与 nil 全走内联快路径）。
pub(crate) unsafe extern "C" fn bj_car_cdr_wrong_type(frame: *mut BaselineFrame) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let val = ctx.bc_buf.last().copied().unwrap_or(Value::NIL);
    let flow = signal(
        LispCondition::WrongTypeArgument,
        vec![Value::symbol("listp"), val],
    );
    unsafe { record_flow(frame, flow) }
}

/// `Op::Cons` 直调堆分配（永不 signal）。
pub(crate) unsafe extern "C" fn bj_cons(frame: *mut BaselineFrame) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let len = ctx.bc_buf.len();
    let car = ctx.bc_buf[len - 2];
    let cdr = ctx.bc_buf[len - 1];
    let cons = ctx.tagged_heap.alloc_cons(car, cdr);
    ctx.bc_buf[len - 2] = cons;
    ctx.bc_buf.pop();
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// `Op::List(n)` 辅助函数。
pub(crate) unsafe extern "C" fn bj_list(frame: *mut BaselineFrame, n: u64) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let n = n as usize;
    let start = ctx.bc_buf.len().saturating_sub(n);
    let list = ctx.tagged_heap.list_from_slice(&ctx.bc_buf[start..]);
    ctx.bc_buf.truncate(start);
    ctx.bc_buf.push(list);
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// `Op::Concat(n)` 辅助函数。
pub(crate) unsafe extern "C" fn bj_concat(frame: *mut BaselineFrame, n: u64) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let n = n as usize;
    let start = ctx.bc_buf.len().saturating_sub(n);
    match builtins::builtin_concat_slice(&ctx.bc_buf[start..]) {
        Ok(val) => {
            ctx.bc_buf.truncate(start);
            ctx.bc_buf.push(val);
            unsafe { sync_out(frame) };
            STATUS_OK
        }
        Err(flow) => unsafe { record_flow(frame, flow) },
    }
}

/// 单操作数原语与慢路径谓词分发。
pub(crate) unsafe extern "C" fn bj_prim1(frame: *mut BaselineFrame, kind_raw: u64) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let len = ctx.bc_buf.len();
    let a = ctx.bc_buf[len - 1];
    let res = match kind_raw {
        0 => builtins::builtin_length_1(ctx, a),
        1 => builtins::builtin_nreverse_1(ctx, a),
        2 => builtins::builtin_symbol_value_1(ctx, a),
        3 => builtins::builtin_symbol_function_1(ctx, a),
        4 => Ok(if a.is_integer() { Value::T } else { Value::NIL }),
        5 => Ok(if a.is_number() { Value::T } else { Value::NIL }),
        6 => Ok(if a.is_symbol(ctx.symbol_mode()) {
            Value::T
        } else {
            Value::NIL
        }),
        _ => unreachable!("invalid bj_prim1 kind: {kind_raw}"),
    };
    match res {
        Ok(val) => {
            ctx.bc_buf[len - 1] = val;
            unsafe { sync_out(frame) };
            STATUS_OK
        }
        Err(flow) => unsafe { record_flow(frame, flow) },
    }
}

/// 双操作数原语与慢路径比较/索引分发。
pub(crate) unsafe extern "C" fn bj_prim2(frame: *mut BaselineFrame, kind_raw: u64) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let len = ctx.bc_buf.len();
    let a = ctx.bc_buf[len - 2];
    let b = ctx.bc_buf[len - 1];
    let res = match kind_raw {
        0 => builtins::bytecode_nth_values(a, b),
        1 => builtins::builtin_nthcdr_2(ctx, a, b),
        2 => builtins::builtin_elt_2(ctx, a, b),
        3 => builtins::builtin_setcar_2(ctx, a, b),
        4 => builtins::builtin_setcdr_2(ctx, a, b),
        5 => builtins::builtin_nconc_slice_values(&ctx.bc_buf[len - 2..]),
        6 => builtins::builtin_member_2(ctx, a, b),
        7 => builtins::builtin_memq_2(ctx, a, b),
        8 => builtins::builtin_assq_2(ctx, a, b),
        9 => builtins::builtin_equal_2(ctx, a, b),
        10 => {
            let eq = if a.bits() == b.bits() {
                true
            } else if ctx.symbols_with_pos_enabled {
                neovm_value::value::eq_value_swp(&a, &b, true)
            } else {
                false
            };
            Ok(if eq { Value::T } else { Value::NIL })
        }
        11 => builtins::builtin_string_equal_2(ctx, a, b),
        12 => builtins::builtin_string_lessp_2(ctx, a, b),
        13 => builtins::builtin_aref_values_in_vm_context_slot(&ctx, a, b),
        14 => {
            let f = unsafe { &*frame };
            release_bytecode_frame(ctx, f.bc_position);
            builtins::builtin_set_2(ctx, a, b)
        }
        15 => builtins::builtin_fset_2(ctx, a, b),
        16 => builtins::builtin_get_2(ctx, a, b),
        _ => unreachable!("invalid bj_prim2 kind: {kind_raw}"),
    };
    match res {
        Ok(val) => {
            ctx.bc_buf[len - 2] = val;
            ctx.bc_buf.pop();
            unsafe { sync_out(frame) };
            STATUS_OK
        }
        Err(flow) => unsafe { record_flow(frame, flow) },
    }
}

/// 三操作数原语分发（`Substring` / `Aset` / `Put`）。
pub(crate) unsafe extern "C" fn bj_prim3(frame: *mut BaselineFrame, kind_raw: u64) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let start = ctx.bc_buf.len() - 3;
    let res = match kind_raw {
        0 => builtins::builtin_substring_slice(&ctx.bc_buf[start..]),
        1 => {
            let args = [ctx.bc_buf[start], ctx.bc_buf[start + 1], ctx.bc_buf[start + 2]];
            builtins::builtin_aset_args_in_vm_context_slot(&ctx, &args)
        }
        2 => {
            let sym = ctx.bc_buf[start];
            let prop = ctx.bc_buf[start + 1];
            let val = ctx.bc_buf[start + 2];
            builtins::builtin_put_3(ctx, sym, prop, val)
        }
        _ => unreachable!("invalid bj_prim3 kind: {kind_raw}"),
    };
    match res {
        Ok(val) => {
            ctx.bc_buf.truncate(start);
            ctx.bc_buf.push(val);
            unsafe { sync_out(frame) };
            STATUS_OK
        }
        Err(flow) => unsafe { record_flow(frame, flow) },
    }
}

/// `Op::PushConditionCase` / `Op::PushConditionCaseRaw` / `Op::PushCatch`。
pub(crate) unsafe extern "C" fn bj_push_handler(
    frame: *mut BaselineFrame,
    kind_raw: u64,
    target: u64,
) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let f = unsafe { &mut *frame };
    let handlers = unsafe { &mut *f.handlers };
    let bind_stack = unsafe { &*f.bind_stack };
    let target = target as u32;
    match kind_raw {
        0 => {
            let stack_len = ctx.bc_buf.len();
            let spec_depth = ctx.specpdl.len();
            let bsl = bind_stack.len();
            let resume_id = ctx.allocate_resume_id();
            handlers.push(Handler::Condition);
            ctx.push_condition_frame(ConditionFrame::ConditionCase {
                conditions: Value::symbol("error"),
                resume: ResumeTarget::VmConditionCase {
                    resume_id,
                    target,
                    stack_len,
                    spec_depth,
                    bind_stack_len: bsl,
                },
            });
        }
        1 => {
            let conditions = ctx.bc_buf.pop().unwrap_or(Value::NIL);
            let stack_len = ctx.bc_buf.len();
            let spec_depth = ctx.specpdl.len();
            let bsl = bind_stack.len();
            let resume_id = ctx.allocate_resume_id();
            handlers.push(Handler::Condition);
            ctx.push_condition_frame(ConditionFrame::ConditionCase {
                conditions,
                resume: ResumeTarget::VmConditionCase {
                    resume_id,
                    target,
                    stack_len,
                    spec_depth,
                    bind_stack_len: bsl,
                },
            });
        }
        2 => {
            let tag = ctx.bc_buf.pop().unwrap_or(Value::NIL);
            let stack_len = ctx.bc_buf.len();
            let spec_depth = ctx.specpdl.len();
            let bsl = bind_stack.len();
            let resume_id = ctx.allocate_resume_id();
            handlers.push(Handler::Condition);
            ctx.push_condition_frame(ConditionFrame::Catch {
                tag,
                resume: ResumeTarget::VmCatch {
                    resume_id,
                    target,
                    stack_len,
                    spec_depth,
                    bind_stack_len: bsl,
                },
            });
        }
        _ => unreachable!("invalid bj_push_handler kind: {kind_raw}"),
    }
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// `Op::PopHandler`。
pub(crate) unsafe extern "C" fn bj_pop_handler(frame: *mut BaselineFrame) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let f = unsafe { &mut *frame };
    let handlers = unsafe { &mut *f.handlers };
    if handlers.pop().is_some() {
        ctx.pop_condition_frame();
    }
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// `Op::UnwindProtectPop`。
pub(crate) unsafe extern "C" fn bj_unwind_protect_pop(frame: *mut BaselineFrame) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let cleanup = ctx.bc_buf.pop().unwrap_or(Value::NIL);
    let f = unsafe { &mut *frame };
    unsafe { (*f.bind_stack).push(ctx.specpdl.len()) };
    let lexenv = ctx.lexenv;
    ctx.push_specpdl_with(|| SpecBinding::UnwindProtect {
        forms: cleanup,
        lexenv,
    });
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// `Op::Throw`。
pub(crate) unsafe extern "C" fn bj_throw(frame: *mut BaselineFrame) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let val = ctx.bc_buf.pop().unwrap_or(Value::NIL);
    let tag = ctx.bc_buf.pop().unwrap_or(Value::NIL);
    let flow = Flow::throw_with_symbols(tag, val, ctx.symbol_mode());
    unsafe { record_flow(frame, flow) }
}

/// `Op::SaveCurrentBuffer` / `SaveExcursion` / `SaveRestriction` / `SaveWindowExcursion`。
pub(crate) unsafe extern "C" fn bj_save_op(frame: *mut BaselineFrame, kind_raw: u64) -> i64 {
    let (ctx, _) = unsafe { sync_in(frame) };
    let f = unsafe { &mut *frame };
    match kind_raw {
        0 => {
            if let Some(buffer_id) = ctx.edit.buffers.current_buffer().map(|b| b.id()) {
                unsafe { (*f.bind_stack).push(ctx.specpdl.len()) };
                ctx.specpdl
                    .push(SpecBinding::SaveCurrentBuffer { buffer_id });
            }
        }
        1 => {
            if let Some(count) = ctx.record_save_excursion() {
                unsafe { (*f.bind_stack).push(count) };
            }
        }
        2 => {
            if let Some(saved) = ctx.edit.buffers.save_current_restriction_state() {
                unsafe { (*f.bind_stack).push(ctx.specpdl.len()) };
                ctx.specpdl.push(SpecBinding::save_restriction(saved));
            }
        }
        3 => {
            let body = ctx.bc_buf.pop().unwrap_or(Value::NIL);
            let progn_form = Value::cons(Value::symbol("progn"), body);
            let saved = match builtins::SavedWindowConfiguration::capture(ctx, Value::NIL) {
                Ok(s) => s,
                Err(flow) => return unsafe { record_flow(frame, flow) },
            };
            release_bytecode_frame(ctx, f.bc_position);
            let root_scope = ctx.save_vm_roots();
            ctx.push_vm_frame_root(progn_form);
            let body_result = ctx.with_unwind_scope(|ctx| {
                ctx.record_native_unwind(NativeUnwindAction::RestoreWindowConfiguration {
                    configuration: saved,
                    options: builtins::WindowConfigurationRestoreOptions::default(),
                });
                ctx.eval_sub(progn_form)
            });
            ctx.restore_vm_roots(root_scope);
            match body_result {
                Ok(val) => ctx.bc_buf.push(val),
                Err(flow) => return unsafe { record_flow(frame, flow) },
            }
        }
        _ => unreachable!("invalid bj_save_op kind: {kind_raw}"),
    }
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// `Op::MakeClosure(idx)`。
pub(crate) unsafe extern "C" fn bj_make_closure(frame: *mut BaselineFrame, idx: u64) -> i64 {
    let (ctx, func) = unsafe { sync_in(frame) };
    let val = func.constants()[idx as usize];
    let out = if let Some(bc_data) = val.get_bytecode_data() {
        let mut closure = bc_data.clone();
        let keep_seal = closure.ops_sealed();
        closure.set_env(Some(ctx.lexenv));
        if keep_seal {
            // SAFETY: ops 字节序列未变，仅克隆并设置 lexenv，随后立即刷新栈校验。
            unsafe { closure.mark_ops_sealed() };
            closure.refresh_stack_verification();
        }
        Value::make_bytecode(closure)
    } else {
        val
    };
    ctx.bc_buf.push(out);
    unsafe { sync_out(frame) };
    STATUS_OK
}

/// `Op::TrapOutOfRangeConstant(idx)`：精确复现 VM 越界常量报错。
pub(crate) unsafe extern "C" fn bj_trap_const(frame: *mut BaselineFrame, _idx: u64) -> i64 {
    let _ = unsafe { sync_in(frame) };
    let flow = crate::emacs_core::bytecode::vm::invalid_bytecode_flow();
    unsafe { record_flow(frame, flow) }
}
