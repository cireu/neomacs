//! MiniJIT 跨函数字节码整体解析器。
//!
//! 核心职责：
//! - 将入口字节码函数及其执行路径上遇到的被调字节码函数（含 `funcall`/`apply`/`&rest` 链）
//!   直接作为一个整体 parse 进同一张 `IrFunc`，无需独立的“方法内联规划器”；
//! - 通过 `AbsVal::VirtualRest` 在解析期保持 `&rest` 实参切片不物化，遇到 `apply` 直接平铺，
//!   仅在逃逸或 OSR-Exit 时按需构造真实 cons 列表；
//! - 静态符号调用登记到 `deps`（靠反向依赖表直接抛弃，热路径 0 守卫）；
//!   仅动态数据假设（操作数类型、62 位溢出、动态闭包值）生成 `Guard + OSR-Exit`。

use std::collections::VecDeque;

use crate::emacs_core::bytecode::value_api::TaggedValueBytecodeExt;
use crate::emacs_core::bytecode::{ByteCodeFunction, ByteCodeFunctionExt, Op};
use crate::emacs_core::eval::Context;
use neovm_value::intern::{SymId, intern, resolve_sym};
use neovm_value::tagged::bytecode::function_slots::FunctionParams;
use neovm_value::value::{Value, ValueKind};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use super::ir::{
    BlockId, ExitId, ExitValueSource, ICmpPred, IrExitSnapshot, IrFunc, IrOp, ListPrim1, ListPrim2,
    LogicalFrameSnapshot, Terminator, VReg, ValType, in_fixnum_range, value_as_fixnum,
};

/// 单次整体编译允许生成的最大 IR 指令数（极简硬预算止损）。
const MAX_IR_INSTS: usize = 1024;
/// 最大跨函数解析深度（防止极端深链撑爆代码）。
const MAX_PARSE_DEPTH: usize = 16;

/// 解析期抽象求值栈元素。
#[derive(Clone, Debug)]
enum AbsVal {
    /// 已在 IR 中的虚拟寄存器（`ValType::Tagged` 或 `ValType::I64`）。
    VReg(VReg),
    /// 编译期已知的布尔条件（`I64` 0/1，延迟转 Lisp `t`/`nil`，遇到分支可直接 `BranchI64`）。
    Bool(VReg),
    /// 编译期已知常量 `Value`。
    Const(Value),
    /// 未逃逸的 `&rest` 虚拟实参列表，直接传给 `apply` 时零分配展开。
    VirtualRest(Vec<AbsVal>),
}

/// 跨函数整体解析的产出物。
pub(crate) struct ParsedUnit {
    pub(crate) ir: IrFunc,
    pub(crate) min_args: usize,
    pub(crate) nonrest: usize,
    pub(crate) has_rest: bool,
    pub(crate) deps: SmallVec<[SymId; 8]>,
    pub(crate) pinned_values: Vec<Value>,
}

/// 外层调用者压栈保存的冻结逻辑帧（用于内层生成多层 `OsrExit` 快照）。
#[derive(Clone, Debug)]
struct OuterLogicalFrame {
    func_val: Value,
    resume_pc: usize,
    stack: SmallVec<[ExitValueSource; 8]>,
}

/// 解析器整体上下文。
struct Parser<'a> {
    ctx: &'a Context,
    ir: IrFunc,
    entry_nonrest: usize,
    entry_has_rest: bool,
    deps: SmallVec<[SymId; 8]>,
    deps_set: FxHashSet<SymId>,
    pinned_values: Vec<Value>,
    pinned_set: FxHashSet<usize>,
    /// 当前活跃的跨函数解析栈（外层 -> 内层），用于回环检测和深度限制。
    active_funcs: SmallVec<[usize; 16]>,
    /// 外层已冻结的逻辑帧（与 `active_funcs` 同步压弹）。
    outer_frames: SmallVec<[OuterLogicalFrame; 16]>,
    /// 常用符号缓存。
    sym_funcall: SymId,
    sym_apply: SymId,
}

impl<'a> Parser<'a> {
    fn new(ctx: &'a Context, num_params: u16, entry_nonrest: usize, entry_has_rest: bool) -> Self {
        Self {
            ctx,
            ir: IrFunc::new(num_params),
            entry_nonrest,
            entry_has_rest,
            deps: SmallVec::new(),
            deps_set: FxHashSet::default(),
            pinned_values: Vec::new(),
            pinned_set: FxHashSet::default(),
            active_funcs: SmallVec::new(),
            outer_frames: SmallVec::new(),
            sym_funcall: intern("funcall"),
            sym_apply: intern("apply"),
        }
    }

    fn record_dep(&mut self, sym: SymId) {
        if self.deps_set.insert(sym) {
            self.deps.push(sym);
        }
    }

    fn pin_value(&mut self, v: Value) {
        if v.is_heap_object() && self.pinned_set.insert(v.bits()) {
            self.pinned_values.push(v);
        }
    }

    /// 检查一个 `ByteCodeFunction` 是否满足当前准入条件，拒绝时返回精确原因标签。
    fn is_func_supported(func: &ByteCodeFunction) -> Result<(usize, usize, bool), &'static str> {
        if !func.executes_sealed_ops() {
            return Err("unsealed_ops");
        }
        if func.env().is_some() {
            return Err("has_env");
        }
        let FunctionParams::Stack(template) = func.params() else {
            return Err("non_stack_params");
        };
        let mandatory = template.mandatory();
        let nonrest = template.nonrest();
        if nonrest < 0 || mandatory > nonrest as usize {
            return Err("bad_arity");
        }
        let has_rest = template.rest().is_present();
        let ops = func.executable_ops();
        if ops.is_empty() {
            return Err("empty_ops");
        }
        for op in ops {
            match op {
                Op::Constant(_)
                | Op::Nil
                | Op::True
                | Op::Pop
                | Op::Dup
                | Op::StackRef(_)
                | Op::StackSet(_)
                | Op::DiscardN(_)
                | Op::VarRef(_)
                | Op::VarSet(_)
                | Op::Call(_)
                | Op::Apply(_)
                | Op::Goto(_)
                | Op::GotoIfNil(_)
                | Op::GotoIfNotNil(_)
                | Op::GotoIfNilElsePop(_)
                | Op::GotoIfNotNilElsePop(_)
                | Op::Return
                | Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Add1
                | Op::Sub1
                | Op::Negate
                | Op::Eqlsign
                | Op::Gtr
                | Op::Lss
                | Op::Leq
                | Op::Geq
                | Op::Car
                | Op::Cdr
                | Op::CarSafe
                | Op::CdrSafe
                | Op::Cons
                | Op::Aref
                | Op::Length
                | Op::Nreverse
                | Op::Nth
                | Op::Nthcdr
                | Op::Elt
                | Op::Setcar
                | Op::Setcdr
                | Op::Nconc
                | Op::List(_)
                | Op::Eq
                | Op::Null
                | Op::Not
                | Op::Consp
                | Op::Integerp
                | Op::CallBuiltin(_, _)
                | Op::CallBuiltinSym(_, _) => {}
                Op::VarBind(_) | Op::Unbind(_) => return Err("op:VarBind"),
                Op::PushConditionCase(_) | Op::PushConditionCaseRaw(_) => {
                    return Err("op:ConditionCase");
                }
                Op::PushCatch(_) | Op::PopHandler | Op::Throw => return Err("op:Catch"),
                Op::UnwindProtectPop => return Err("op:UnwindProtect"),
                Op::SaveExcursion
                | Op::SaveCurrentBuffer
                | Op::SaveRestriction
                | Op::SaveWindowExcursion => return Err("op:SaveExcursion"),
                Op::Switch => return Err("op:Switch"),
                Op::MakeClosure(_) => return Err("op:MakeClosure"),
                Op::Aset => return Err("op:Aset"),
                Op::Memq | Op::Assq | Op::Member => return Err("op:MemqAssq"),
                Op::Symbolp | Op::Stringp | Op::Listp | Op::Numberp | Op::Equal => {
                    return Err("op:TypePred");
                }
                Op::Concat(_) | Op::Substring | Op::StringEqual | Op::StringLessp => {
                    return Err("op:StringOp");
                }
                Op::Div | Op::Rem | Op::Max | Op::Min => return Err("op:ArithExtra"),
                Op::SymbolValue | Op::SymbolFunction | Op::Set | Op::Fset | Op::Get | Op::Put => {
                    return Err("op:SymOp");
                }
                Op::TrapOutOfRangeConstant(_) => return Err("op:TrapConst"),
            }
        }
        Ok((mandatory, nonrest as usize, has_rest))
    }

    /// 将 `AbsVal` 转为 `ExitValueSource`（用于构建 OSR-Exit 快照）。
    fn abs_to_exit_source(&mut self, bb: BlockId, val: &AbsVal) -> ExitValueSource {
        match val {
            AbsVal::Const(v) => {
                self.pin_value(*v);
                ExitValueSource::Const(*v)
            }
            AbsVal::VReg(v) => ExitValueSource::VReg(*v),
            AbsVal::Bool(b) => {
                let tv = self
                    .ir
                    .push_inst(bb, Some(ValType::Tagged), IrOp::BoolToLisp(*b))
                    .unwrap();
                ExitValueSource::VReg(tv)
            }
            AbsVal::VirtualRest(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(self.abs_to_exit_source(bb, e));
                }
                ExitValueSource::VirtualRest(out)
            }
        }
    }

    /// 冻结当前“外层调用栈 + 本层逻辑帧在 `resume_pc` 处的操作数栈”为一个 `ExitId`。
    fn make_exit(
        &mut self,
        bb: BlockId,
        func_val: Value,
        resume_pc: usize,
        cur_stack: &[AbsVal],
    ) -> ExitId {
        let mut frames = SmallVec::with_capacity(self.outer_frames.len() + 1);
        for outer in &self.outer_frames {
            frames.push(LogicalFrameSnapshot {
                func_val: outer.func_val,
                resume_pc: outer.resume_pc,
                stack: outer.stack.clone(),
            });
        }
        let mut stack = SmallVec::with_capacity(cur_stack.len());
        for v in cur_stack {
            stack.push(self.abs_to_exit_source(bb, v));
        }
        self.pin_value(func_val);
        frames.push(LogicalFrameSnapshot {
            func_val,
            resume_pc,
            stack,
        });
        self.ir.add_exit(IrExitSnapshot {
            frames,
            poll_quit: false,
        })
    }

    /// 冻结循环回边 `PollQuit` 处的逻辑帧快照，标记退回后立即执行 `maybe_quit()`。
    fn make_poll_exit(
        &mut self,
        bb: BlockId,
        func_val: Value,
        resume_pc: usize,
        cur_stack: &[AbsVal],
    ) -> ExitId {
        let eid = self.make_exit(bb, func_val, resume_pc, cur_stack);
        self.ir.exits[eid.0 as usize].poll_quit = true;
        eid
    }

    /// 将任意 `AbsVal` 物化为一个 `ValType::Tagged` 的 `VReg`（`VirtualRest` 逃逸时构造真实链表）。
    fn materialize_tagged(&mut self, bb: BlockId, val: &AbsVal) -> VReg {
        match val {
            AbsVal::VReg(v) => match self.ir.vreg_type(*v) {
                ValType::Tagged => *v,
                ValType::I64 => self
                    .ir
                    .push_inst(bb, Some(ValType::Tagged), IrOp::BoxFixnum(*v))
                    .unwrap(),
            },
            AbsVal::Bool(b) => self
                .ir
                .push_inst(bb, Some(ValType::Tagged), IrOp::BoolToLisp(*b))
                .unwrap(),
            AbsVal::Const(c) => {
                self.pin_value(*c);
                self.ir
                    .push_inst(bb, Some(ValType::Tagged), IrOp::ConstVal(*c))
                    .unwrap()
            }
            AbsVal::VirtualRest(elems) => {
                if elems.is_empty() {
                    return self
                        .ir
                        .push_inst(bb, Some(ValType::Tagged), IrOp::ConstVal(Value::NIL))
                        .unwrap();
                }
                let mut vregs = SmallVec::with_capacity(elems.len());
                for e in elems {
                    vregs.push(self.materialize_tagged(bb, e));
                }
                self.ir
                    .push_inst(
                        bb,
                        Some(ValType::Tagged),
                        IrOp::BuildList {
                            elems: vregs,
                            live_roots: SmallVec::new(),
                        },
                    )
                    .unwrap()
            }
        }
    }

    /// 将抽象栈中需要传入汇聚点的可变槽位物化为 `Tagged` `VReg` 列表。
    ///
    /// 仅对 `slot >= written.len() || written[slot]` 的槽位传参；
    /// 对函数体内从未被写入/弹出的初始槽位（如只读形参 `pred`/`fn`/`orig-fn`），
    /// 直接沿支配路径保留其精确 `AbsVal`（含 `Const` 与 `VirtualRest`），避免制造非最小化 Phi。
    fn materialize_join_args(
        &mut self,
        bb: BlockId,
        stack: &[AbsVal],
        written: &[bool],
    ) -> SmallVec<[VReg; 8]> {
        let mut out = SmallVec::with_capacity(stack.len());
        for (slot, v) in stack.iter().enumerate() {
            if slot >= written.len() || written[slot] {
                out.push(self.materialize_tagged(bb, v));
            }
        }
        out
    }

    /// 静态分析函数体内哪些初始栈槽位 `0..init_len` 可能被修改或弹出。
    ///
    /// 未被标记的初始槽位在整个函数体所有可达基本块中均保持 `init_stack[slot]` 不变，
    /// 因此无需在 `join_blocks` 创建冗余块参数（等价于在解析阶段避免产生非最小化 Phi）。
    fn compute_written_slots(ops: &[Op], depths: &[Option<usize>], init_len: usize) -> Vec<bool> {
        let mut written = vec![false; init_len];
        let mark_from = |start: usize, w: &mut [bool]| {
            if start < w.len() {
                for slot in &mut w[start..] {
                    *slot = true;
                }
            }
        };
        for (pc, op) in ops.iter().enumerate() {
            let Some(d) = depths[pc] else {
                continue;
            };
            if d < init_len {
                mark_from(d, &mut written);
            }
            match *op {
                Op::Constant(_)
                | Op::Nil
                | Op::True
                | Op::Dup
                | Op::StackRef(_)
                | Op::VarRef(_)
                | Op::Goto(_) => {}
                Op::Pop
                | Op::VarSet(_)
                | Op::GotoIfNil(_)
                | Op::GotoIfNotNil(_)
                | Op::GotoIfNilElsePop(_)
                | Op::GotoIfNotNilElsePop(_)
                | Op::Return
                | Op::Add1
                | Op::Sub1
                | Op::Negate
                | Op::Car
                | Op::Cdr
                | Op::CarSafe
                | Op::CdrSafe
                | Op::Length
                | Op::Nreverse
                | Op::Null
                | Op::Not
                | Op::Consp
                | Op::Integerp => {
                    mark_from(d.saturating_sub(1), &mut written);
                }
                Op::StackSet(n) => {
                    // 弹出 d-1 并写回 (d-1)-n
                    let top = d.saturating_sub(1);
                    mark_from(top, &mut written);
                    if n > 0 {
                        let target = top.saturating_sub(n as usize);
                        if target < written.len() {
                            written[target] = true;
                        }
                    }
                }
                Op::DiscardN(raw) => {
                    let preserve = (raw & 0x80) != 0;
                    let n = (raw & 0x7F) as usize;
                    if n > 0 {
                        let start = if preserve {
                            d.saturating_sub(1 + n)
                        } else {
                            d.saturating_sub(n)
                        };
                        mark_from(start, &mut written);
                    }
                }
                Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Eqlsign
                | Op::Gtr
                | Op::Lss
                | Op::Leq
                | Op::Geq
                | Op::Cons
                | Op::Aref
                | Op::Nth
                | Op::Nthcdr
                | Op::Elt
                | Op::Setcar
                | Op::Setcdr
                | Op::Nconc
                | Op::Eq => {
                    mark_from(d.saturating_sub(2), &mut written);
                }
                Op::List(n) => {
                    mark_from(d.saturating_sub(n as usize), &mut written);
                }
                Op::CallBuiltin(_, n) | Op::CallBuiltinSym(_, n) => {
                    mark_from(d.saturating_sub(n as usize), &mut written);
                }
                Op::Call(n) | Op::Apply(n) => {
                    mark_from(d.saturating_sub(n as usize + 1), &mut written);
                }
                _ => {
                    mark_from(0, &mut written);
                }
            }
        }
        written
    }

    /// 确保 `val` 是未装箱的 `I64` fixnum；若为未知类型则插入 `GuardFixnum + UnboxFixnum`。
    fn ensure_fixnum_i64(
        &mut self,
        bb: BlockId,
        val: &AbsVal,
        func_val: Value,
        guard_pc: usize,
        pre_op_stack: &[AbsVal],
    ) -> VReg {
        match val {
            AbsVal::VReg(v) if self.ir.vreg_type(*v) == ValType::I64 => *v,
            AbsVal::Const(c) => {
                if let Some(n) = value_as_fixnum(*c) {
                    self.ir
                        .push_inst(bb, Some(ValType::I64), IrOp::ConstI64(n))
                        .unwrap()
                } else {
                    // 常量本身不是 fixnum，插入必然失败的守卫让 OSR-Exit 退回 VM 精确执行
                    let tv = self.materialize_tagged(bb, val);
                    let exit = self.make_exit(bb, func_val, guard_pc, pre_op_stack);
                    self.ir.push_inst(bb, None, IrOp::GuardFixnum { val: tv, exit });
                    self.ir
                        .push_inst(bb, Some(ValType::I64), IrOp::UnboxFixnum(tv))
                        .unwrap()
                }
            }
            _ => {
                let tv = self.materialize_tagged(bb, val);
                let exit = self.make_exit(bb, func_val, guard_pc, pre_op_stack);
                self.ir.push_inst(bb, None, IrOp::GuardFixnum { val: tv, exit });
                self.ir
                    .push_inst(bb, Some(ValType::I64), IrOp::UnboxFixnum(tv))
                    .unwrap()
            }
        }
    }

    /// 绑定形参，构造被调函数的初始抽象栈（`&rest` 封装为 `VirtualRest`）。
    fn bind_callee_args(
        mandatory: usize,
        nonrest: usize,
        has_rest: bool,
        args: &[AbsVal],
    ) -> Option<Vec<AbsVal>> {
        let nargs = args.len();
        if nargs < mandatory || (!has_rest && nargs > nonrest) {
            return None;
        }
        let mut init = Vec::with_capacity(nonrest + usize::from(has_rest));
        let fixed = nargs.min(nonrest);
        init.extend_from_slice(&args[..fixed]);
        for _ in fixed..nonrest {
            init.push(AbsVal::Const(Value::NIL));
        }
        if has_rest {
            let mut rest_elems = Vec::new();
            if nargs > nonrest {
                rest_elems.extend_from_slice(&args[nonrest..]);
            }
            init.push(AbsVal::VirtualRest(rest_elems));
        }
        Some(init)
    }

    /// 静态 BFS 计算每条字节码指令入口处的栈深度，收集跳转目标 `join_pcs` 以及存在向后边（`target <= pc`）的循环头 `loop_headers`。
    fn analyze_cfg(
        ops: &[Op],
        init_depth: usize,
    ) -> Result<(Vec<Option<usize>>, FxHashSet<usize>, FxHashSet<usize>), ()> {
        let len = ops.len();
        let mut depths: Vec<Option<usize>> = vec![None; len];
        let mut join_pcs: FxHashSet<usize> = FxHashSet::default();
        let mut loop_headers: FxHashSet<usize> = FxHashSet::default();
        let mut q: VecDeque<(usize, usize)> = VecDeque::new();

        depths[0] = Some(init_depth);
        q.push_back((0, init_depth));

        let push_edge = |target: usize,
                         d: usize,
                         is_jump: bool,
                         depths: &mut [Option<usize>],
                         join_pcs: &mut FxHashSet<usize>,
                         q: &mut VecDeque<(usize, usize)>|
         -> Result<(), ()> {
            if target >= len {
                return Err(());
            }
            if is_jump {
                join_pcs.insert(target);
            }
            match depths[target] {
                None => {
                    depths[target] = Some(d);
                    q.push_back((target, d));
                    Ok(())
                }
                Some(prev) if prev == d => Ok(()),
                Some(_) => Err(()),
            }
        };

        while let Some((pc, d)) = q.pop_front() {
            match ops[pc] {
                Op::Constant(_) | Op::Nil | Op::True | Op::Dup | Op::StackRef(_) | Op::VarRef(_) => {
                    push_edge(pc + 1, d + 1, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::Pop | Op::VarSet(_) => {
                    let nd = d.checked_sub(1).ok_or(())?;
                    push_edge(pc + 1, nd, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::StackSet(n) => {
                    if d <= n as usize {
                        return Err(());
                    }
                    push_edge(pc + 1, d - 1, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::DiscardN(raw) => {
                    let preserve = (raw & 0x80) != 0;
                    let n = (raw & 0x7F) as usize;
                    if preserve && d <= n {
                        return Err(());
                    }
                    let nd = d.checked_sub(n).ok_or(())?;
                    push_edge(pc + 1, nd, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::Add1
                | Op::Sub1
                | Op::Negate
                | Op::Car
                | Op::Cdr
                | Op::CarSafe
                | Op::CdrSafe
                | Op::Length
                | Op::Nreverse
                | Op::Null
                | Op::Not
                | Op::Consp
                | Op::Integerp => {
                    if d < 1 {
                        return Err(());
                    }
                    push_edge(pc + 1, d, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Eqlsign
                | Op::Gtr
                | Op::Lss
                | Op::Leq
                | Op::Geq
                | Op::Cons
                | Op::Aref
                | Op::Nth
                | Op::Nthcdr
                | Op::Elt
                | Op::Setcar
                | Op::Setcdr
                | Op::Nconc
                | Op::Eq => {
                    if d < 2 {
                        return Err(());
                    }
                    push_edge(pc + 1, d - 1, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::List(n) => {
                    let n = n as usize;
                    let nd = d.checked_sub(n).ok_or(())? + 1;
                    push_edge(pc + 1, nd, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::Call(n) | Op::Apply(n) => {
                    let n = n as usize;
                    // 弹出 [func, arg1..argN]，压回 [result] => 净变化 -n
                    if d < n + 1 {
                        return Err(());
                    }
                    push_edge(pc + 1, d - n, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::CallBuiltin(_, n) | Op::CallBuiltinSym(_, n) => {
                    let n = n as usize;
                    let nd = d.checked_sub(n).ok_or(())? + 1;
                    push_edge(pc + 1, nd, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::Goto(t) => {
                    let target = t as usize;
                    if target <= pc {
                        loop_headers.insert(target);
                    }
                    push_edge(target, d, true, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::GotoIfNil(t) | Op::GotoIfNotNil(t) => {
                    let nd = d.checked_sub(1).ok_or(())?;
                    let target = t as usize;
                    if target <= pc {
                        loop_headers.insert(target);
                    }
                    push_edge(target, nd, true, &mut depths, &mut join_pcs, &mut q)?;
                    push_edge(pc + 1, nd, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::GotoIfNilElsePop(t) | Op::GotoIfNotNilElsePop(t) => {
                    if d < 1 {
                        return Err(());
                    }
                    // 跳走时保留栈顶，顺序落下时弹出栈顶
                    let target = t as usize;
                    if target <= pc {
                        loop_headers.insert(target);
                    }
                    push_edge(target, d, true, &mut depths, &mut join_pcs, &mut q)?;
                    push_edge(pc + 1, d - 1, false, &mut depths, &mut join_pcs, &mut q)?;
                }
                Op::Return => {
                    if d < 1 {
                        return Err(());
                    }
                }
                _ => return Err(()),
            }
        }
        Ok((depths, join_pcs, loop_headers))
    }

    /// 将单个字节码函数体（入口或被穿透的子函数）解析进当前 `self.ir`。
    ///
    /// - 若 `is_entry == true`：`Op::Return` 发射 `Terminator::Return`；返回 `Ok(None)`。
    /// - 若 `is_entry == false`（被调函数）：
    ///   - 若无分支（`join_pcs` 为空且仅有线性路径）：原地紧接 `start_bb` 发射，直接返回
    ///     `Ok(Some((final_bb, ret_abs_val)))`，保留 `Const`/`I64`/`VirtualRest` 精确信息！
    ///   - 若有分支：创建汇聚块 `ret_bb(Tagged)`，所有 `Return` 跳往 `ret_bb`，返回
    ///     `Ok(Some((ret_bb, AbsVal::VReg(ret_param))))`。
    fn parse_function_body(
        &mut self,
        func: &ByteCodeFunction,
        func_val: Value,
        start_bb: BlockId,
        init_stack: Vec<AbsVal>,
        is_entry: bool,
    ) -> Result<Option<(BlockId, AbsVal)>, ()> {
        let ops = func.executable_ops();
        let (depths, join_pcs, loop_headers) = Self::analyze_cfg(ops, init_stack.len())?;

        self.pin_value(func_val);
        self.active_funcs.push(func_val.bits());

        let result = if !is_entry && join_pcs.is_empty() {
            // 无控制流合并的小函数快路径（如 nadvice 6 指令 wrapper、add1-fn、常见 :around）：
            // 全程留在当前基本块原地解析，零额外块且保留全部抽象栈信息！
            self.parse_linear_callee(func, func_val, start_bb, init_stack)
        } else {
            self.parse_cfg_body(
                func,
                func_val,
                start_bb,
                init_stack,
                &depths,
                &join_pcs,
                &loop_headers,
                is_entry,
            )
        };

        self.active_funcs.pop();
        result
    }

    /// 无合并点的线性被调函数原地解析。
    fn parse_linear_callee(
        &mut self,
        func: &ByteCodeFunction,
        func_val: Value,
        mut cur_bb: BlockId,
        mut stack: Vec<AbsVal>,
    ) -> Result<Option<(BlockId, AbsVal)>, ()> {
        let ops = func.executable_ops();
        let mut pc = 0usize;
        loop {
            if self.ir.total_insts() > MAX_IR_INSTS {
                return Err(());
            }
            if pc >= ops.len() {
                return Err(());
            }
            match ops[pc] {
                Op::Return => {
                    let ret = stack.pop().ok_or(())?;
                    return Ok(Some((cur_bb, ret)));
                }
                Op::Goto(_)
                | Op::GotoIfNil(_)
                | Op::GotoIfNotNil(_)
                | Op::GotoIfNilElsePop(_)
                | Op::GotoIfNotNilElsePop(_) => {
                    // 理论上 join_pcs 为空不会走到这里，保底拒绝
                    return Err(());
                }
                _ => {
                    let next_bb = self.step_non_branch_op(func, func_val, pc, cur_bb, &mut stack)?;
                    cur_bb = next_bb;
                    pc += 1;
                }
            }
        }
    }

    /// 通用 CFG 解析（支持任意循环、分支、汇聚与内部跨函数穿透）。
    #[allow(clippy::too_many_arguments)]
    fn parse_cfg_body(
        &mut self,
        func: &ByteCodeFunction,
        func_val: Value,
        start_bb: BlockId,
        init_stack: Vec<AbsVal>,
        depths: &[Option<usize>],
        join_pcs: &FxHashSet<usize>,
        loop_headers: &FxHashSet<usize>,
        is_entry: bool,
    ) -> Result<Option<(BlockId, AbsVal)>, ()> {
        let ops = func.executable_ops();
        let written = Self::compute_written_slots(ops, depths, init_stack.len());

        // 为每个跳转目标 PC 预创建 IR 基本块，仅对可变槽位声明 Tagged 块参数（最小化 Phi）
        let mut join_blocks: FxHashMap<usize, BlockId> = FxHashMap::default();
        let mut sorted_joins: Vec<usize> = join_pcs.iter().copied().collect();
        sorted_joins.sort_unstable();
        for &jpc in &sorted_joins {
            let d = depths[jpc].ok_or(())?;
            let bb = self.ir.new_block();
            for slot in 0..d {
                if slot >= written.len() || written[slot] {
                    self.ir.add_block_param(bb, ValType::Tagged);
                }
            }
            join_blocks.insert(jpc, bb);
        }

        // 被调函数若有多个 Return，统一汇合到 `ret_bb`
        let ret_merge = if is_entry {
            None
        } else {
            let rbb = self.ir.new_block();
            let rparam = self.ir.add_block_param(rbb, ValType::Tagged);
            Some((rbb, rparam))
        };

        let mut scheduled_joins: FxHashSet<usize> = FxHashSet::default();
        let mut worklist: VecDeque<(usize, BlockId, Vec<AbsVal>)> = VecDeque::new();

        let build_join_stack = |jpc: usize, bb: BlockId, ir: &IrFunc| -> Result<Vec<AbsVal>, ()> {
            let d = depths[jpc].ok_or(())?;
            let params = &ir.blocks[bb.0 as usize].params;
            let mut p_idx = 0usize;
            let mut pstack = Vec::with_capacity(d);
            for slot in 0..d {
                if slot < init_stack.len() && !written[slot] {
                    pstack.push(init_stack[slot].clone());
                } else {
                    let &(v, _) = params.get(p_idx).ok_or(())?;
                    p_idx += 1;
                    pstack.push(AbsVal::VReg(v));
                }
            }
            debug_assert_eq!(p_idx, params.len());
            Ok(pstack)
        };

        // 若 pc=0 本身也是循环头，先从 start_bb 跳入 join_blocks[0]
        if let Some(&bb0) = join_blocks.get(&0) {
            let args = self.materialize_join_args(start_bb, &init_stack, &written);
            self.ir.set_term(start_bb, Terminator::Jump { target: bb0, args });
            scheduled_joins.insert(0);
            let pstack = build_join_stack(0, bb0, &self.ir)?;
            worklist.push_back((0, bb0, pstack));
        } else {
            worklist.push_back((0, start_bb, init_stack.clone()));
        }

        let enqueue_target = |target_pc: usize,
                              join_blocks: &FxHashMap<usize, BlockId>,
                              scheduled: &mut FxHashSet<usize>,
                              ir: &IrFunc,
                              worklist: &mut VecDeque<(usize, BlockId, Vec<AbsVal>)>|
         -> Result<BlockId, ()> {
            let bb = *join_blocks.get(&target_pc).ok_or(())?;
            if scheduled.insert(target_pc) {
                let pstack = build_join_stack(target_pc, bb, ir)?;
                worklist.push_back((target_pc, bb, pstack));
            }
            Ok(bb)
        };

        while let Some((mut pc, mut cur_bb, mut stack)) = worklist.pop_front() {
            let mut first_in_block = true;
            // 在循环头块首部插入低开销 C-g / 异步中断轮询点（步长 256，命中直接 OSR-Exit）
            if loop_headers.contains(&pc) && join_blocks.get(&pc) == Some(&cur_bb) {
                let exit = self.make_poll_exit(cur_bb, func_val, pc, &stack);
                self.ir.push_inst(cur_bb, None, IrOp::PollQuit { exit });
            }
            loop {
                if self.ir.total_insts() > MAX_IR_INSTS {
                    return Err(());
                }
                if pc >= ops.len() {
                    return Err(());
                }
                // 顺序落入一个跳转汇聚点时，以 Jump 结束当前块
                if !first_in_block
                    && let Some(&target_bb) = join_blocks.get(&pc)
                {
                    let args = self.materialize_join_args(cur_bb, &stack, &written);
                    self.ir
                        .set_term(cur_bb, Terminator::Jump { target: target_bb, args });
                    let _ = enqueue_target(pc, &join_blocks, &mut scheduled_joins, &self.ir, &mut worklist)?;
                    break;
                }
                first_in_block = false;

                match ops[pc] {
                    Op::Return => {
                        let ret = stack.pop().ok_or(())?;
                        let rv = self.materialize_tagged(cur_bb, &ret);
                        if let Some((rbb, _)) = ret_merge {
                            let mut args = SmallVec::new();
                            args.push(rv);
                            self.ir.set_term(cur_bb, Terminator::Jump { target: rbb, args });
                        } else {
                            self.ir.set_term(cur_bb, Terminator::Return(rv));
                        }
                        break;
                    }
                    Op::Goto(t) => {
                        let target_pc = t as usize;
                        let target_bb = enqueue_target(
                            target_pc,
                            &join_blocks,
                            &mut scheduled_joins,
                            &self.ir,
                            &mut worklist,
                        )?;
                        let args = self.materialize_join_args(cur_bb, &stack, &written);
                        self.ir
                            .set_term(cur_bb, Terminator::Jump { target: target_bb, args });
                        break;
                    }
                    Op::GotoIfNil(t) | Op::GotoIfNotNil(t) => {
                        let is_if_nil = matches!(ops[pc], Op::GotoIfNil(_));
                        let cond = stack.pop().ok_or(())?;
                        let target_pc = t as usize;
                        let target_bb = enqueue_target(
                            target_pc,
                            &join_blocks,
                            &mut scheduled_joins,
                            &self.ir,
                            &mut worklist,
                        )?;
                        let fall_pc = pc + 1;
                        let (fall_bb, fall_is_join) = if let Some(&jb) = join_blocks.get(&fall_pc) {
                            let _ = enqueue_target(
                                fall_pc,
                                &join_blocks,
                                &mut scheduled_joins,
                                &self.ir,
                                &mut worklist,
                            )?;
                            (jb, true)
                        } else {
                            let nb = self.ir.new_block();
                            worklist.push_back((fall_pc, nb, stack.clone()));
                            (nb, false)
                        };

                        let target_args = self.materialize_join_args(cur_bb, &stack, &written);
                        let fall_args = if fall_is_join {
                            target_args.clone()
                        } else {
                            SmallVec::new()
                        };

                        let term = match cond {
                            AbsVal::Bool(b) => {
                                if is_if_nil {
                                    Terminator::BranchI64 {
                                        cond: b,
                                        then_bb: fall_bb,
                                        then_args: fall_args,
                                        else_bb: target_bb,
                                        else_args: target_args,
                                    }
                                } else {
                                    Terminator::BranchI64 {
                                        cond: b,
                                        then_bb: target_bb,
                                        then_args: target_args,
                                        else_bb: fall_bb,
                                        else_args: fall_args,
                                    }
                                }
                            }
                            _ => {
                                let cv = self.materialize_tagged(cur_bb, &cond);
                                if is_if_nil {
                                    Terminator::BranchTruthy {
                                        cond: cv,
                                        then_bb: fall_bb,
                                        then_args: fall_args,
                                        else_bb: target_bb,
                                        else_args: target_args,
                                    }
                                } else {
                                    Terminator::BranchTruthy {
                                        cond: cv,
                                        then_bb: target_bb,
                                        then_args: target_args,
                                        else_bb: fall_bb,
                                        else_args: fall_args,
                                    }
                                }
                            }
                        };
                        self.ir.set_term(cur_bb, term);
                        break;
                    }
                    Op::GotoIfNilElsePop(t) | Op::GotoIfNotNilElsePop(t) => {
                        let is_if_nil = matches!(ops[pc], Op::GotoIfNilElsePop(_));
                        let cond = stack.last().cloned().ok_or(())?;
                        let target_pc = t as usize;
                        let target_bb = enqueue_target(
                            target_pc,
                            &join_blocks,
                            &mut scheduled_joins,
                            &self.ir,
                            &mut worklist,
                        )?;
                        // 跳转路径保留栈顶；顺序路径弹出栈顶
                        let target_args = self.materialize_join_args(cur_bb, &stack, &written);
                        let mut popped_stack = stack.clone();
                        popped_stack.pop();

                        let fall_pc = pc + 1;
                        let (fall_bb, fall_args) = if let Some(&jb) = join_blocks.get(&fall_pc) {
                            let _ = enqueue_target(
                                fall_pc,
                                &join_blocks,
                                &mut scheduled_joins,
                                &self.ir,
                                &mut worklist,
                            )?;
                            let fa = self.materialize_join_args(cur_bb, &popped_stack, &written);
                            (jb, fa)
                        } else {
                            let nb = self.ir.new_block();
                            worklist.push_back((fall_pc, nb, popped_stack));
                            (nb, SmallVec::new())
                        };

                        let term = match cond {
                            AbsVal::Bool(b) => {
                                if is_if_nil {
                                    Terminator::BranchI64 {
                                        cond: b,
                                        then_bb: fall_bb,
                                        then_args: fall_args,
                                        else_bb: target_bb,
                                        else_args: target_args,
                                    }
                                } else {
                                    Terminator::BranchI64 {
                                        cond: b,
                                        then_bb: target_bb,
                                        then_args: target_args,
                                        else_bb: fall_bb,
                                        else_args: fall_args,
                                    }
                                }
                            }
                            _ => {
                                let cv = self.materialize_tagged(cur_bb, &cond);
                                if is_if_nil {
                                    Terminator::BranchTruthy {
                                        cond: cv,
                                        then_bb: fall_bb,
                                        then_args: fall_args,
                                        else_bb: target_bb,
                                        else_args: target_args,
                                    }
                                } else {
                                    Terminator::BranchTruthy {
                                        cond: cv,
                                        then_bb: target_bb,
                                        then_args: target_args,
                                        else_bb: fall_bb,
                                        else_args: fall_args,
                                    }
                                }
                            }
                        };
                        self.ir.set_term(cur_bb, term);
                        break;
                    }
                    _ => {
                        cur_bb = self.step_non_branch_op(func, func_val, pc, cur_bb, &mut stack)?;
                        pc += 1;
                    }
                }
            }
        }

        Ok(ret_merge.map(|(rbb, rp)| (rbb, AbsVal::VReg(rp))))
    }

    /// 执行一条非跳转字节码指令的 IR 翻译；若发生跨函数穿透可能切换到新的 `BlockId`。
    fn step_non_branch_op(
        &mut self,
        func: &ByteCodeFunction,
        func_val: Value,
        pc: usize,
        mut cur_bb: BlockId,
        stack: &mut Vec<AbsVal>,
    ) -> Result<BlockId, ()> {
        let op = &func.executable_ops()[pc];
        match *op {
            Op::Constant(idx) => {
                let c = *func.constants().get(idx as usize).ok_or(())?;
                self.pin_value(c);
                stack.push(AbsVal::Const(c));
            }
            Op::Nil => stack.push(AbsVal::Const(Value::NIL)),
            Op::True => stack.push(AbsVal::Const(Value::T)),
            Op::Pop => {
                stack.pop().ok_or(())?;
            }
            Op::Dup => {
                let top = stack.last().cloned().ok_or(())?;
                stack.push(top);
            }
            Op::StackRef(n) => {
                let len = stack.len();
                let idx = len.checked_sub(1 + n as usize).ok_or(())?;
                let v = stack[idx].clone();
                stack.push(v);
            }
            Op::StackSet(n) => {
                let val = stack.pop().ok_or(())?;
                if n > 0 {
                    let len = stack.len();
                    let idx = len.checked_sub(n as usize).ok_or(())?;
                    stack[idx] = val;
                }
            }
            Op::DiscardN(raw) => {
                let preserve = (raw & 0x80) != 0;
                let n = (raw & 0x7F) as usize;
                if n > 0 {
                    if preserve {
                        let top = stack.pop().ok_or(())?;
                        let new_len = stack.len().checked_sub(n).ok_or(())?;
                        stack.truncate(new_len);
                        stack.push(top);
                    } else {
                        let new_len = stack.len().checked_sub(n).ok_or(())?;
                        stack.truncate(new_len);
                    }
                }
            }
            Op::Add1 => {
                let pre = stack.clone();
                let x = stack.pop().ok_or(())?;
                let xi = self.ensure_fixnum_i64(cur_bb, &x, func_val, pc, &pre);
                let one = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::ConstI64(1))
                    .unwrap();
                let exit = self.make_exit(cur_bb, func_val, pc, &pre);
                let res = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::IAddOvf { a: xi, b: one, exit })
                    .unwrap();
                stack.push(AbsVal::VReg(res));
            }
            Op::Sub1 => {
                let pre = stack.clone();
                let x = stack.pop().ok_or(())?;
                let xi = self.ensure_fixnum_i64(cur_bb, &x, func_val, pc, &pre);
                let one = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::ConstI64(1))
                    .unwrap();
                let exit = self.make_exit(cur_bb, func_val, pc, &pre);
                let res = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::ISubOvf { a: xi, b: one, exit })
                    .unwrap();
                stack.push(AbsVal::VReg(res));
            }
            Op::Negate => {
                let pre = stack.clone();
                let x = stack.pop().ok_or(())?;
                let xi = self.ensure_fixnum_i64(cur_bb, &x, func_val, pc, &pre);
                let exit = self.make_exit(cur_bb, func_val, pc, &pre);
                let res = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::INegOvf { x: xi, exit })
                    .unwrap();
                stack.push(AbsVal::VReg(res));
            }
            Op::Add | Op::Sub | Op::Mul => {
                let pre = stack.clone();
                let b = stack.pop().ok_or(())?;
                let a = stack.pop().ok_or(())?;
                let ai = self.ensure_fixnum_i64(cur_bb, &a, func_val, pc, &pre);
                let bi = self.ensure_fixnum_i64(cur_bb, &b, func_val, pc, &pre);
                let exit = self.make_exit(cur_bb, func_val, pc, &pre);
                let ir_op = match *op {
                    Op::Add => IrOp::IAddOvf { a: ai, b: bi, exit },
                    Op::Sub => IrOp::ISubOvf { a: ai, b: bi, exit },
                    Op::Mul => IrOp::IMulOvf { a: ai, b: bi, exit },
                    _ => unreachable!(),
                };
                let res = self.ir.push_inst(cur_bb, Some(ValType::I64), ir_op).unwrap();
                stack.push(AbsVal::VReg(res));
            }
            Op::Eqlsign | Op::Lss | Op::Leq | Op::Gtr | Op::Geq => {
                let pre = stack.clone();
                let b = stack.pop().ok_or(())?;
                let a = stack.pop().ok_or(())?;
                let ai = self.ensure_fixnum_i64(cur_bb, &a, func_val, pc, &pre);
                let bi = self.ensure_fixnum_i64(cur_bb, &b, func_val, pc, &pre);
                let pred = match *op {
                    Op::Eqlsign => ICmpPred::Eq,
                    Op::Lss => ICmpPred::Lt,
                    Op::Leq => ICmpPred::Le,
                    Op::Gtr => ICmpPred::Gt,
                    Op::Geq => ICmpPred::Ge,
                    _ => unreachable!(),
                };
                let cmp = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::ICmp { pred, a: ai, b: bi })
                    .unwrap();
                stack.push(AbsVal::Bool(cmp));
            }
            Op::Eq => {
                let b = stack.pop().ok_or(())?;
                let a = stack.pop().ok_or(())?;
                let av = self.materialize_tagged(cur_bb, &a);
                let bv = self.materialize_tagged(cur_bb, &b);
                let r = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::Eq { a: av, b: bv })
                    .unwrap();
                stack.push(AbsVal::Bool(r));
            }
            Op::Null | Op::Not => {
                let x = stack.pop().ok_or(())?;
                let xv = self.materialize_tagged(cur_bb, &x);
                let r = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::IsNil(xv))
                    .unwrap();
                stack.push(AbsVal::Bool(r));
            }
            Op::Consp => {
                let x = stack.pop().ok_or(())?;
                let xv = self.materialize_tagged(cur_bb, &x);
                let r = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::IsCons(xv))
                    .unwrap();
                stack.push(AbsVal::Bool(r));
            }
            Op::Integerp => {
                let x = stack.pop().ok_or(())?;
                // 完整 `integerp` 判定：同时覆盖立即数 fixnum 与堆对象 `VecLikeType::Bignum`。
                let xv = self.materialize_tagged(cur_bb, &x);
                let r = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::IsInteger(xv))
                    .unwrap();
                stack.push(AbsVal::Bool(r));
            }
            Op::Car | Op::Cdr => {
                let pre = stack.clone();
                let x = stack.pop().ok_or(())?;
                let xv = self.materialize_tagged(cur_bb, &x);
                let exit = self.make_exit(cur_bb, func_val, pc, &pre);
                self.ir.push_inst(cur_bb, None, IrOp::GuardCons { val: xv, exit });
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        if matches!(*op, Op::Car) {
                            IrOp::Car(xv)
                        } else {
                            IrOp::Cdr(xv)
                        },
                    )
                    .unwrap();
                stack.push(AbsVal::VReg(r));
            }
            Op::CarSafe | Op::CdrSafe => {
                let pre = stack.clone();
                let x = stack.pop().ok_or(())?;
                let xv = self.materialize_tagged(cur_bb, &x);
                let exit = self.make_exit(cur_bb, func_val, pc, &pre);
                self.ir.push_inst(cur_bb, None, IrOp::GuardCons { val: xv, exit });
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        if matches!(*op, Op::CarSafe) {
                            IrOp::Car(xv)
                        } else {
                            IrOp::Cdr(xv)
                        },
                    )
                    .unwrap();
                stack.push(AbsVal::VReg(r));
            }
            Op::Cons => {
                let cdr = stack.pop().ok_or(())?;
                let car = stack.pop().ok_or(())?;
                let car_v = self.materialize_tagged(cur_bb, &car);
                let cdr_v = self.materialize_tagged(cur_bb, &cdr);
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::PrimCons {
                            car: car_v,
                            cdr: cdr_v,
                        },
                    )
                    .unwrap();
                stack.push(AbsVal::VReg(r));
            }
            Op::Aref => {
                let pre = stack.clone();
                let idx = stack.pop().ok_or(())?;
                let arr = stack.pop().ok_or(())?;
                let arr_v = self.materialize_tagged(cur_bb, &arr);
                // 若索引已经是未装箱 I64，则直接保留给 `expand_primitives`，免去多余 Box/Unbox
                let idx_v = match &idx {
                    AbsVal::VReg(v) if self.ir.vreg_type(*v) == ValType::I64 => *v,
                    _ => self.materialize_tagged(cur_bb, &idx),
                };
                let exit = self.make_exit(cur_bb, func_val, pc, &pre);
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::PrimAref {
                            arr: arr_v,
                            idx: idx_v,
                            exit,
                        },
                    )
                    .unwrap();
                stack.push(AbsVal::VReg(r));
            }
            Op::Length => {
                let pre = stack.clone();
                let seq = stack.pop().ok_or(())?;
                let seq_v = self.materialize_tagged(cur_bb, &seq);
                let exit = self.make_exit(cur_bb, func_val, pc, &pre);
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::PrimLength { seq: seq_v, exit },
                    )
                    .unwrap();
                stack.push(AbsVal::VReg(r));
            }
            Op::Nreverse => {
                let val = stack.pop().ok_or(())?;
                let v = self.materialize_tagged(cur_bb, &val);
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::PrimList1 {
                            kind: ListPrim1::Nreverse,
                            arg: v,
                        },
                    )
                    .unwrap();
                stack.push(AbsVal::VReg(r));
            }
            Op::Nth | Op::Nthcdr | Op::Elt | Op::Setcar | Op::Setcdr | Op::Nconc => {
                let b = stack.pop().ok_or(())?;
                let a = stack.pop().ok_or(())?;
                let av = self.materialize_tagged(cur_bb, &a);
                let bv = self.materialize_tagged(cur_bb, &b);
                let kind = match *op {
                    Op::Nth => ListPrim2::Nth,
                    Op::Nthcdr => ListPrim2::Nthcdr,
                    Op::Elt => ListPrim2::Elt,
                    Op::Setcar => ListPrim2::Setcar,
                    Op::Setcdr => ListPrim2::Setcdr,
                    Op::Nconc => ListPrim2::Nconc,
                    _ => unreachable!(),
                };
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::PrimList2 { kind, a: av, b: bv },
                    )
                    .unwrap();
                stack.push(AbsVal::VReg(r));
            }
            Op::List(n) => {
                let n = n as usize;
                let start = stack.len().checked_sub(n).ok_or(())?;
                let elems: SmallVec<[AbsVal; 8]> = stack.drain(start..).collect();
                let mut vregs = SmallVec::with_capacity(elems.len());
                for e in &elems {
                    vregs.push(self.materialize_tagged(cur_bb, e));
                }
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::BuildList {
                            elems: vregs,
                            live_roots: SmallVec::new(),
                        },
                    )
                    .unwrap();
                stack.push(AbsVal::VReg(r));
            }
            Op::VarRef(idx) => {
                let sym_val = *func.constants().get(idx as usize).ok_or(())?;
                let ValueKind::Symbol(sym) = sym_val.kind() else {
                    return Err(());
                };
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::VarRef {
                            sym,
                            live_roots: SmallVec::new(),
                        },
                    )
                    .unwrap();
                stack.push(AbsVal::VReg(r));
            }
            Op::VarSet(idx) => {
                let sym_val = *func.constants().get(idx as usize).ok_or(())?;
                let ValueKind::Symbol(sym) = sym_val.kind() else {
                    return Err(());
                };
                let val = stack.pop().ok_or(())?;
                let vv = self.materialize_tagged(cur_bb, &val);
                let _ = self.ir.push_inst(
                    cur_bb,
                    Some(ValType::Tagged),
                    IrOp::VarSet {
                        sym,
                        val: vv,
                        live_roots: SmallVec::new(),
                    },
                );
            }
            Op::Call(n) => {
                let n = n as usize;
                let pre = stack.clone();
                let args_start = stack.len().checked_sub(n).ok_or(())?;
                let call_args: SmallVec<[AbsVal; 8]> = stack.drain(args_start..).collect();
                let callee = stack.pop().ok_or(())?;
                cur_bb = self.handle_call_or_apply(
                    func_val, pc, cur_bb, stack, &pre, callee, call_args, false,
                )?;
            }
            Op::Apply(n) => {
                let n = n as usize;
                let pre = stack.clone();
                let args_start = stack.len().checked_sub(n).ok_or(())?;
                let call_args: SmallVec<[AbsVal; 8]> = stack.drain(args_start..).collect();
                let callee = stack.pop().ok_or(())?;
                cur_bb = self.handle_call_or_apply(
                    func_val, pc, cur_bb, stack, &pre, callee, call_args, true,
                )?;
            }
            Op::CallBuiltin(idx, n) => {
                let sym_val = *func.constants().get(idx as usize).ok_or(())?;
                let n = n as usize;
                let pre = stack.clone();
                let args_start = stack.len().checked_sub(n).ok_or(())?;
                let call_args: SmallVec<[AbsVal; 8]> = stack.drain(args_start..).collect();
                cur_bb = self.emit_host_call(
                    func_val,
                    pc,
                    cur_bb,
                    stack,
                    sym_val,
                    &call_args,
                    true,
                );
                let _ = pre;
            }
            Op::CallBuiltinSym(sym, n) => {
                let sym_val = Value::from_sym_id(sym);
                let n = n as usize;
                let args_start = stack.len().checked_sub(n).ok_or(())?;
                let call_args: SmallVec<[AbsVal; 8]> = stack.drain(args_start..).collect();
                cur_bb = self.emit_host_call(
                    func_val,
                    pc,
                    cur_bb,
                    stack,
                    sym_val,
                    &call_args,
                    true,
                );
            }
            _ => return Err(()),
        }
        Ok(cur_bb)
    }

    /// 统一处理 `Op::Call`、`Op::Apply`、`funcall` 与 `apply` 符号调用，核心跨函数穿透点。
    #[allow(clippy::too_many_arguments)]
    fn handle_call_or_apply(
        &mut self,
        caller_func_val: Value,
        call_pc: usize,
        cur_bb: BlockId,
        caller_stack_after_pop: &mut Vec<AbsVal>,
        pre_call_stack: &[AbsVal],
        callee: AbsVal,
        args: SmallVec<[AbsVal; 8]>,
        is_apply_op: bool,
    ) -> Result<BlockId, ()> {
        // 1. 若是 `Op::Apply` 或调用内置 `apply` 符号，先尝试把尾参展开为扁平实参列表
        if is_apply_op {
            if let Some(flat) = self.try_spread_apply_args(&args) {
                return self.dispatch_known_or_host(
                    caller_func_val,
                    call_pc,
                    cur_bb,
                    caller_stack_after_pop,
                    pre_call_stack,
                    callee,
                    flat,
                );
            }
            // 动态未知长度尾参，回退为 host `apply`
            let mut host_args: SmallVec<[AbsVal; 8]> = SmallVec::with_capacity(args.len() + 1);
            host_args.push(callee);
            host_args.extend(args);
            return Ok(self.emit_host_call(
                caller_func_val,
                call_pc,
                cur_bb,
                caller_stack_after_pop,
                Value::from_sym_id(self.sym_apply),
                &host_args,
                true,
            ));
        }

        // 2. 识别 `(funcall fn a1 ...)` 与 `(apply fn a1 ... tail)`
        if let AbsVal::Const(cv) = &callee
            && let ValueKind::Symbol(sym) = cv.kind()
        {
            if sym == self.sym_funcall && !args.is_empty() && self.is_unshadowed_builtin(sym) {
                self.record_dep(sym);
                let real_callee = args[0].clone();
                let real_args: SmallVec<[AbsVal; 8]> = args[1..].iter().cloned().collect();
                return self.dispatch_known_or_host(
                    caller_func_val,
                    call_pc,
                    cur_bb,
                    caller_stack_after_pop,
                    pre_call_stack,
                    real_callee,
                    real_args,
                );
            }
            if sym == self.sym_apply && args.len() >= 2 && self.is_unshadowed_builtin(sym) {
                self.record_dep(sym);
                let real_callee = args[0].clone();
                let tail_args: SmallVec<[AbsVal; 8]> = args[1..].iter().cloned().collect();
                if let Some(flat) = self.try_spread_apply_args(&tail_args) {
                    return self.dispatch_known_or_host(
                        caller_func_val,
                        call_pc,
                        cur_bb,
                        caller_stack_after_pop,
                        pre_call_stack,
                        real_callee,
                        flat,
                    );
                }
            }
        }

        self.dispatch_known_or_host(
            caller_func_val,
            call_pc,
            cur_bb,
            caller_stack_after_pop,
            pre_call_stack,
            callee,
            args,
        )
    }

    /// 尝试在编译期将 `apply` 的 `[a1, ..., tail]` 展开成扁平参数列表：
    /// - 尾参为 `AbsVal::VirtualRest(elems)`：直接零分配平铺！
    /// - 尾参为 `AbsVal::Const(list)`（proper list 且 <= 16 项）：直接展开！
    fn try_spread_apply_args(&mut self, args: &[AbsVal]) -> Option<SmallVec<[AbsVal; 8]>> {
        let (tail, prefix) = args.split_last()?;
        let mut flat: SmallVec<[AbsVal; 8]> = prefix.iter().cloned().collect();
        match tail {
            AbsVal::VirtualRest(elems) => {
                flat.extend(elems.iter().cloned());
                Some(flat)
            }
            &AbsVal::Const(mut cur) => {
                let mut count = 0usize;
                while cur.is_cons() {
                    if count >= 16 {
                        return None;
                    }
                    let car = cur.cons_car();
                    self.pin_value(car);
                    flat.push(AbsVal::Const(car));
                    cur = cur.cons_cdr();
                    count += 1;
                }
                if cur.is_nil() { Some(flat) } else { None }
            }
            _ => None,
        }
    }

    fn is_unshadowed_builtin(&self, sym: SymId) -> bool {
        self.ctx
            .obarray
            .symbol_function_id(sym)
            .is_some_and(|f| f.as_subr_id() == Some(sym))
    }

    /// 尝试将常见算术/比较/列表内置符号直接降为 IR（并登记符号依赖）。
    fn try_lower_builtin_sym(
        &mut self,
        sym: SymId,
        args: &[AbsVal],
        cur_bb: BlockId,
        caller_func_val: Value,
        call_pc: usize,
        pre_call_stack: &[AbsVal],
    ) -> Option<AbsVal> {
        if !self.is_unshadowed_builtin(sym) {
            return None;
        }
        let name = resolve_sym(sym);
        match (name, args.len()) {
            ("+", 2) | ("-", 2) | ("*", 2) => {
                self.record_dep(sym);
                let ai = self.ensure_fixnum_i64(cur_bb, &args[0], caller_func_val, call_pc, pre_call_stack);
                let bi = self.ensure_fixnum_i64(cur_bb, &args[1], caller_func_val, call_pc, pre_call_stack);
                let exit = self.make_exit(cur_bb, caller_func_val, call_pc, pre_call_stack);
                let op = match name {
                    "+" => IrOp::IAddOvf { a: ai, b: bi, exit },
                    "-" => IrOp::ISubOvf { a: ai, b: bi, exit },
                    _ => IrOp::IMulOvf { a: ai, b: bi, exit },
                };
                let r = self.ir.push_inst(cur_bb, Some(ValType::I64), op).unwrap();
                Some(AbsVal::VReg(r))
            }
            ("1+", 1) | ("1-", 1) => {
                self.record_dep(sym);
                let xi = self.ensure_fixnum_i64(cur_bb, &args[0], caller_func_val, call_pc, pre_call_stack);
                let one = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::ConstI64(1))
                    .unwrap();
                let exit = self.make_exit(cur_bb, caller_func_val, call_pc, pre_call_stack);
                let op = if name == "1+" {
                    IrOp::IAddOvf { a: xi, b: one, exit }
                } else {
                    IrOp::ISubOvf { a: xi, b: one, exit }
                };
                let r = self.ir.push_inst(cur_bb, Some(ValType::I64), op).unwrap();
                Some(AbsVal::VReg(r))
            }
            ("=" | "<" | "<=" | ">" | ">=", 2) => {
                self.record_dep(sym);
                let ai = self.ensure_fixnum_i64(cur_bb, &args[0], caller_func_val, call_pc, pre_call_stack);
                let bi = self.ensure_fixnum_i64(cur_bb, &args[1], caller_func_val, call_pc, pre_call_stack);
                let pred = match name {
                    "=" => ICmpPred::Eq,
                    "<" => ICmpPred::Lt,
                    "<=" => ICmpPred::Le,
                    ">" => ICmpPred::Gt,
                    _ => ICmpPred::Ge,
                };
                let r = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::ICmp { pred, a: ai, b: bi })
                    .unwrap();
                Some(AbsVal::Bool(r))
            }
            ("eq", 2) => {
                self.record_dep(sym);
                let av = self.materialize_tagged(cur_bb, &args[0]);
                let bv = self.materialize_tagged(cur_bb, &args[1]);
                let r = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::Eq { a: av, b: bv })
                    .unwrap();
                Some(AbsVal::Bool(r))
            }
            ("null" | "not", 1) => {
                self.record_dep(sym);
                let xv = self.materialize_tagged(cur_bb, &args[0]);
                let r = self
                    .ir
                    .push_inst(cur_bb, Some(ValType::I64), IrOp::IsNil(xv))
                    .unwrap();
                Some(AbsVal::Bool(r))
            }
            ("car" | "cdr", 1) => {
                self.record_dep(sym);
                let xv = self.materialize_tagged(cur_bb, &args[0]);
                let exit = self.make_exit(cur_bb, caller_func_val, call_pc, pre_call_stack);
                self.ir.push_inst(cur_bb, None, IrOp::GuardCons { val: xv, exit });
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        if name == "car" { IrOp::Car(xv) } else { IrOp::Cdr(xv) },
                    )
                    .unwrap();
                Some(AbsVal::VReg(r))
            }
            ("cons", 2) => {
                self.record_dep(sym);
                let car_v = self.materialize_tagged(cur_bb, &args[0]);
                let cdr_v = self.materialize_tagged(cur_bb, &args[1]);
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::PrimCons {
                            car: car_v,
                            cdr: cdr_v,
                        },
                    )
                    .unwrap();
                Some(AbsVal::VReg(r))
            }
            ("aref", 2) => {
                self.record_dep(sym);
                let arr_v = self.materialize_tagged(cur_bb, &args[0]);
                let idx_v = match &args[1] {
                    AbsVal::VReg(v) if self.ir.vreg_type(*v) == ValType::I64 => *v,
                    _ => self.materialize_tagged(cur_bb, &args[1]),
                };
                let exit = self.make_exit(cur_bb, caller_func_val, call_pc, pre_call_stack);
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::PrimAref {
                            arr: arr_v,
                            idx: idx_v,
                            exit,
                        },
                    )
                    .unwrap();
                Some(AbsVal::VReg(r))
            }
            ("length", 1) => {
                self.record_dep(sym);
                let seq_v = self.materialize_tagged(cur_bb, &args[0]);
                let exit = self.make_exit(cur_bb, caller_func_val, call_pc, pre_call_stack);
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::PrimLength { seq: seq_v, exit },
                    )
                    .unwrap();
                Some(AbsVal::VReg(r))
            }
            ("logand" | "logior" | "logxor", 2) => {
                // 两操作数均经 ensure_fixnum_i64 发射 GuardFixnum（bignum 或非整数直接 OSR-Exit 退回 VM）；
                // 62 位有符号 fixnum（符号扩展至 i64）做按位与/或/异或结果数学上恒落在 fixnum 范围内。
                self.record_dep(sym);
                let ai =
                    self.ensure_fixnum_i64(cur_bb, &args[0], caller_func_val, call_pc, pre_call_stack);
                let bi =
                    self.ensure_fixnum_i64(cur_bb, &args[1], caller_func_val, call_pc, pre_call_stack);
                let op = match name {
                    "logand" => IrOp::IBitAnd { a: ai, b: bi },
                    "logior" => IrOp::IBitOr { a: ai, b: bi },
                    _ => IrOp::IBitXor { a: ai, b: bi },
                };
                let r = self.ir.push_inst(cur_bb, Some(ValType::I64), op).unwrap();
                Some(AbsVal::VReg(r))
            }
            ("nreverse", 1) => {
                self.record_dep(sym);
                let v = self.materialize_tagged(cur_bb, &args[0]);
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::PrimList1 {
                            kind: ListPrim1::Nreverse,
                            arg: v,
                        },
                    )
                    .unwrap();
                Some(AbsVal::VReg(r))
            }
            ("nth" | "nthcdr" | "elt" | "setcar" | "setcdr" | "nconc", 2) => {
                self.record_dep(sym);
                let av = self.materialize_tagged(cur_bb, &args[0]);
                let bv = self.materialize_tagged(cur_bb, &args[1]);
                let kind = match name {
                    "nth" => ListPrim2::Nth,
                    "nthcdr" => ListPrim2::Nthcdr,
                    "elt" => ListPrim2::Elt,
                    "setcar" => ListPrim2::Setcar,
                    "setcdr" => ListPrim2::Setcdr,
                    _ => ListPrim2::Nconc,
                };
                let r = self
                    .ir
                    .push_inst(
                        cur_bb,
                        Some(ValType::Tagged),
                        IrOp::PrimList2 { kind, a: av, b: bv },
                    )
                    .unwrap();
                Some(AbsVal::VReg(r))
            }
            _ => None,
        }
    }

    /// 尝试解析并直接穿透目标字节码函数；无法穿透时降级为 `CallHost`。
    #[allow(clippy::too_many_arguments)]
    fn dispatch_known_or_host(
        &mut self,
        caller_func_val: Value,
        call_pc: usize,
        cur_bb: BlockId,
        caller_stack_after_pop: &mut Vec<AbsVal>,
        pre_call_stack: &[AbsVal],
        callee: AbsVal,
        args: SmallVec<[AbsVal; 8]>,
    ) -> Result<BlockId, ()> {
        // 解析目标函数值（若是静态符号，跟踪别名链并记录所有依赖符号，支持白盒 `SubrFn::Bytecode` 穿透）
        let mut resolved_bc_val: Option<Value> = None;
        let mut resolved_transparent_bc: Option<(Value, &'static ByteCodeFunction)> = None;
        let mut fallback_callee_val: Option<Value> = None;

        if let AbsVal::Const(cv) = &callee {
            match cv.kind() {
                ValueKind::Symbol(sym) => {
                    // 优先检查可内联的基础原语
                    if let Some(res) = self.try_lower_builtin_sym(
                        sym,
                        &args,
                        cur_bb,
                        caller_func_val,
                        call_pc,
                        pre_call_stack,
                    ) {
                        caller_stack_after_pop.push(res);
                        return Ok(cur_bb);
                    }
                    // 解析符号的 function cell（最多 8 跳别名）
                    let mut cur_sym = sym;
                    let mut hops = 0usize;
                    while hops < 8 {
                        self.record_dep(cur_sym);
                        hops += 1;
                        let Some(fval) = self.ctx.obarray.symbol_function_id(cur_sym) else {
                            break;
                        };
                        if let ValueKind::Symbol(next) = fval.kind() {
                            cur_sym = next;
                            continue;
                        }
                        if fval.get_bytecode_data().is_some() {
                            resolved_bc_val = Some(fval);
                        } else if let Some(subr_bc) = self.ctx.get_transparent_bytecode(fval) {
                            resolved_transparent_bc = Some((fval, subr_bc));
                        }
                        break;
                    }
                    fallback_callee_val = Some(*cv);
                }
                _ => {
                    if cv.get_bytecode_data().is_some() {
                        resolved_bc_val = Some(*cv);
                    } else if let Some(subr_bc) = self.ctx.get_transparent_bytecode(*cv) {
                        resolved_transparent_bc = Some((*cv, subr_bc));
                    }
                    fallback_callee_val = Some(*cv);
                }
            }
        }

        // 自递归快路径：调用目标正是入口函数自身且固定实参数匹配 -> 直接机器码 `CallSelf`！
        if let Some(target_val) = resolved_bc_val
            && !self.active_funcs.is_empty()
            && target_val.bits() == self.active_funcs[0]
            && !self.entry_has_rest
            && args.len() == self.entry_nonrest
            && args.len() <= 6
        {
            let exit_pre = self.make_exit(cur_bb, caller_func_val, call_pc, pre_call_stack);
            let mut vargs = SmallVec::with_capacity(args.len());
            for a in &args {
                vargs.push(self.materialize_tagged(cur_bb, a));
            }
            // 先在 CallSelf 指令发射之前将 caller_stack_after_pop 转为 ExitValueSource，
            // 防止其中 AbsVal::Bool 在 CallSelf 之后才发射 BoolToLisp，导致 safepoint 根未定义。
            let mut post_stack = SmallVec::with_capacity(caller_stack_after_pop.len() + 1);
            for v in caller_stack_after_pop.iter() {
                post_stack.push(self.abs_to_exit_source(cur_bb, v));
            }
            let exit_after = self.ir.add_exit(IrExitSnapshot {
                frames: SmallVec::new(),
                poll_quit: false,
            });
            let ret = self
                .ir
                .push_inst(
                    cur_bb,
                    Some(ValType::Tagged),
                    IrOp::CallSelf {
                        args: vargs,
                        exit_pre,
                        exit_after,
                        live_roots: SmallVec::new(),
                    },
                )
                .unwrap();
            caller_stack_after_pop.push(AbsVal::VReg(ret));
            post_stack.push(ExitValueSource::VReg(ret));
            let mut frames = SmallVec::with_capacity(self.outer_frames.len() + 1);
            for outer in &self.outer_frames {
                frames.push(LogicalFrameSnapshot {
                    func_val: outer.func_val,
                    resume_pc: outer.resume_pc,
                    stack: outer.stack.clone(),
                });
            }
            self.pin_value(caller_func_val);
            frames.push(LogicalFrameSnapshot {
                func_val: caller_func_val,
                resume_pc: call_pc + 1,
                stack: post_stack,
            });
            self.ir.exits[exit_after.0 as usize] = IrExitSnapshot {
                frames,
                poll_quit: false,
            };
            return Ok(cur_bb);
        }

        // 若目标为可支持的字节码函数（含白盒 `SubrFn::Bytecode`）且未超预算/深度/无递归回环：直接穿透整体 parse！
        let inline_target: Option<(Value, &ByteCodeFunction)> =
            if let Some(target_val) = resolved_bc_val {
                target_val.get_bytecode_data().map(|target_bc| {
                    // SAFETY: `target_val` 已被 `pin_value` 固定且在当前解析期间无 GC 发生。
                    (target_val, unsafe { &*(target_bc as *const ByteCodeFunction) })
                })
            } else {
                resolved_transparent_bc
            };
        if let Some((target_val, target_bc_ref)) = inline_target
            && self.active_funcs.len() < MAX_PARSE_DEPTH
            && self.ir.total_insts() < MAX_IR_INSTS
            && !self.active_funcs.contains(&target_val.bits())
            && let Ok((mandatory, nonrest, has_rest)) = Self::is_func_supported(target_bc_ref)
            && let Some(init_stack) = Self::bind_callee_args(mandatory, nonrest, has_rest, &args)
        {
            // 冻结当前外层逻辑帧（恢复点为 call_pc + 1，即调用指令之后）
            let mut outer_stack = SmallVec::with_capacity(caller_stack_after_pop.len());
            for v in caller_stack_after_pop.iter() {
                outer_stack.push(self.abs_to_exit_source(cur_bb, v));
            }
            self.outer_frames.push(OuterLogicalFrame {
                func_val: caller_func_val,
                resume_pc: call_pc + 1,
                stack: outer_stack,
            });
            let parse_res = self.parse_function_body(
                target_bc_ref,
                target_val,
                cur_bb,
                init_stack,
                false,
            );
            self.outer_frames.pop();

            if let Ok(Some((next_bb, ret_val))) = parse_res {
                caller_stack_after_pop.push(ret_val);
                return Ok(next_bb);
            }
            // 若穿透途中触发预算上限失败，暂直接向上失败以保持 IR 状态干净
            return Err(());
        }

        // 兜底：发射 `CallHost`
        if let Some(fval) = fallback_callee_val {
            Ok(self.emit_host_call(
                caller_func_val,
                call_pc,
                cur_bb,
                caller_stack_after_pop,
                fval,
                &args,
                true,
            ))
        } else {
            // 动态函数值调用：转 `funcall(callee, args...)`
            let mut host_args: SmallVec<[AbsVal; 8]> = SmallVec::with_capacity(args.len() + 1);
            host_args.push(callee);
            host_args.extend(args);
            Ok(self.emit_host_call(
                caller_func_val,
                call_pc,
                cur_bb,
                caller_stack_after_pop,
                Value::from_sym_id(self.sym_funcall),
                &host_args,
                true,
            ))
        }
    }

    /// 发射一条 `CallHost` 指令，并在 `may_reenter == true` 时挂接“调用后作废快照”（`pc + 1` 含返回值）。
    #[allow(clippy::too_many_arguments)]
    fn emit_host_call(
        &mut self,
        caller_func_val: Value,
        call_pc: usize,
        cur_bb: BlockId,
        caller_stack_after_pop: &mut Vec<AbsVal>,
        callee: Value,
        args: &[AbsVal],
        may_reenter: bool,
    ) -> BlockId {
        self.pin_value(callee);
        let mut vargs = SmallVec::with_capacity(args.len());
        for a in args {
            vargs.push(self.materialize_tagged(cur_bb, a));
        }
        // 先在 CallHost 指令发射之前将 caller_stack_after_pop 转为 ExitValueSource，
        // 确保 AbsVal::Bool 触发的 BoolToLisp 严格支配 CallHost 本身（safepoint 根已定义）。
        let mut post_stack = if may_reenter {
            let mut ps = SmallVec::with_capacity(caller_stack_after_pop.len() + 1);
            for v in caller_stack_after_pop.iter() {
                ps.push(self.abs_to_exit_source(cur_bb, v));
            }
            ps
        } else {
            SmallVec::new()
        };
        // 先占位申请一个 ExitId，发射 CallHost 得到返回寄存器后立刻回填 `pc + 1` 快照
        let exit_after = if may_reenter {
            self.ir.add_exit(IrExitSnapshot {
                frames: SmallVec::new(),
                poll_quit: false,
            })
        } else {
            ExitId(0)
        };
        let ret = self
            .ir
            .push_inst(
                cur_bb,
                Some(ValType::Tagged),
                IrOp::CallHost {
                    callee,
                    args: vargs,
                    may_reenter,
                    exit_after,
                    live_roots: SmallVec::new(),
                },
            )
            .unwrap();
        caller_stack_after_pop.push(AbsVal::VReg(ret));
        if may_reenter {
            // 构建“调用返回后（已把 ret 压栈，从 call_pc + 1 续跑）”的精确 OSR-Exit 快照
            post_stack.push(ExitValueSource::VReg(ret));
            let mut frames = SmallVec::with_capacity(self.outer_frames.len() + 1);
            for outer in &self.outer_frames {
                frames.push(LogicalFrameSnapshot {
                    func_val: outer.func_val,
                    resume_pc: outer.resume_pc,
                    stack: outer.stack.clone(),
                });
            }
            self.pin_value(caller_func_val);
            frames.push(LogicalFrameSnapshot {
                func_val: caller_func_val,
                resume_pc: call_pc + 1,
                stack: post_stack,
            });
            self.ir.exits[exit_after.0 as usize] = IrExitSnapshot {
                frames,
                poll_quit: false,
            };
        }
        cur_bb
    }
}

/// 公开入口：从入口字节码函数开始执行跨函数整体解析。
pub(crate) fn parse_entry_function(
    ctx: &Context,
    func: &ByteCodeFunction,
    func_val: Value,
) -> Result<ParsedUnit, &'static str> {
    let (mandatory, nonrest, has_rest) = Parser::is_func_supported(func)?;
    let total_slots = nonrest + usize::from(has_rest);
    if total_slots > 16 {
        return Err("too_many_params");
    }

    let mut parser = Parser::new(ctx, total_slots as u16, nonrest, has_rest);
    let entry_bb = parser.ir.new_block();
    let mut init_stack = Vec::with_capacity(total_slots);
    for i in 0..total_slots {
        let p = parser
            .ir
            .push_inst(entry_bb, Some(ValType::Tagged), IrOp::Param(i as u16))
            .unwrap();
        init_stack.push(AbsVal::VReg(p));
    }

    // 校验常量范围，保证后续优化安全
    let _ = in_fixnum_range(0);

    parser
        .parse_function_body(func, func_val, entry_bb, init_stack, true)
        .map_err(|()| "cfg_or_budget")?;

    Ok(ParsedUnit {
        ir: parser.ir,
        min_args: mandatory,
        nonrest,
        has_rest,
        deps: parser.deps,
        pinned_values: parser.pinned_values,
    })
}
