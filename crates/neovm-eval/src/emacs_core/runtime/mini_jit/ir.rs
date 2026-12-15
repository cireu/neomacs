//! MiniJIT 精简 SSA IR 与 3-Pass 优化器。
//!
//! 设计原则：
//! - 采用与 Cranelift 一致的 Block-Parameter SSA（无显式 Phi 指令），降低编译复杂度；
//! - 仅区分两种值表示：`Tagged`（64 位 Lisp `Value`）与 `I64`（拆箱后的 62 位有符号 fixnum）；
//! - 优化器只做最高性价比的 3 遍：常量折叠、循环头块参数拆箱 + 冗余 Box/Unbox/Guard 消除、反向 DCE。

use neovm_value::intern::SymId;
use neovm_value::tagged::value::{
    FIXNUM_CHECK_MASK, FIXNUM_CHECK_VALUE, FIXNUM_SHIFT, TaggedValue,
};
use neovm_value::value::Value;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

/// SSA 虚拟寄存器编号。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VReg(pub(crate) u32);

/// IR 基本块编号。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BlockId(pub(crate) u32);

/// OSR-Exit 退出口编号（索引到 `OsrExitDesc` 表）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ExitId(pub(crate) u32);

/// IR 值表示类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ValType {
    /// 64 位带标签的 Lisp `Value`。
    Tagged,
    /// 已拆箱的 62 位有符号整数（存放在 i64 中，范围在 `[MOST_NEGATIVE_FIXNUM, MOST_POSITIVE_FIXNUM]`）。
    I64,
}

/// 整数比较谓词。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ICmpPred {
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
}

/// 高层单参列表原语（由 `expand_primitives` pass 展开）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ListPrim1 {
    Nreverse,
}

/// 高层双参列表原语（由 `expand_primitives` pass 展开）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ListPrim2 {
    Nth,
    Nthcdr,
    Elt,
    Setcar,
    Setcdr,
    Nconc,
}

/// 低层直调单参原语编号（传给 `mini_jit_prim1`）。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DirectUnaryKind {
    Length = 0,
    Nreverse = 1,
}

/// 低层直调双参原语编号（传给 `mini_jit_prim2`）。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DirectBinaryKind {
    Nth = 0,
    Nthcdr = 1,
    Elt = 2,
    Setcar = 3,
    Setcdr = 4,
    Nconc = 5,
}

/// 单条 SSA IR 指令。
#[derive(Clone, Debug)]
pub(crate) enum IrOp {
    /// 入口第 k 个 tagged 实参。
    Param(u16),
    /// 64 位带标签常量值。
    ConstVal(Value),
    /// 64 位未装箱整数常量（保证处于 62 位 fixnum 范围内）。
    ConstI64(i64),

    // --- 动态数据守卫与拆装箱（唯一产生 OSR-Exit 的路径） ---
    /// 守卫 `(val & 3) == 2`，失败时触发 OSR-Exit。
    GuardFixnum { val: VReg, exit: ExitId },
    /// 守卫 `(val & 7) == 3`，失败时触发 OSR-Exit。
    GuardCons { val: VReg, exit: ExitId },
    /// 守卫普通 Vector（`TAG_VECLIKE` + `VecLikeType::Vector` 且非 char-table / bool-vector）。
    GuardPlainVector { val: VReg, exit: ExitId },
    /// 守卫 `val == expected`（用于动态传入的闭包/高阶函数值），失败时触发 OSR-Exit。
    GuardEq {
        val: VReg,
        expected: Value,
        exit: ExitId,
    },
    /// 循环回边 `C-g` / 异步中断轮询点（步长归零且检测到退出标志时触发 OSR-Exit）。
    PollQuit { exit: ExitId },
    /// 无检查拆箱 `val >> 2`（要求前置已由 `GuardFixnum` 或常量证明）。
    UnboxFixnum(VReg),
    /// 装箱 `(x << 2) | 2`（输入 `x` 已在 62 位 fixnum 范围内，零溢出检查）。
    BoxFixnum(VReg),

    // --- 未装箱 62 位整数运算（带溢出 OSR-Exit） ---
    IAddOvf { a: VReg, b: VReg, exit: ExitId },
    ISubOvf { a: VReg, b: VReg, exit: ExitId },
    IMulOvf { a: VReg, b: VReg, exit: ExitId },
    INegOvf { x: VReg, exit: ExitId },
    /// 62 位整数按位运算（不会溢出 62 位范围）。
    IBitAnd { a: VReg, b: VReg },
    IBitOr { a: VReg, b: VReg },
    IBitXor { a: VReg, b: VReg },
    /// 比较两个 `I64`，返回 `I64`（0 或 1）。
    ICmp { pred: ICmpPred, a: VReg, b: VReg },
    /// 将 `I64` 布尔值（0/非0）转为 Lisp `nil`/`t`。
    BoolToLisp(VReg),

    // --- 通用值与堆快路径 ---
    /// 两个 tagged `Value` 按位相等，输出 `I64`（0/1）。
    Eq { a: VReg, b: VReg },
    /// `val == nil`，输出 `I64`（0/1）。
    IsNil(VReg),
    /// `(val & 3) == 2`，输出 `I64`（0/1）。
    IsFixnum(VReg),
    /// `fixnum` 或 `VecLikeType::Bignum`，输出 `I64`（0/1）。
    IsInteger(VReg),
    /// `(val & 7) == 3`，输出 `I64`（0/1）。
    IsCons(VReg),
    /// 直接读取 ConsCell 的 car（前置已 `GuardCons`）。
    Car(VReg),
    /// 直接读取 ConsCell 的 cdr（前置已 `GuardCons`）。
    Cdr(VReg),
    /// 直接按未装箱 `I64` 索引读取普通 Vector 元素（含越界 OSR-Exit）。
    VecLoad { vec: VReg, idx: VReg, exit: ExitId },

    // --- 高层语义原语（由 `expand_primitives` pass 展开） ---
    /// 高层 `Op::Cons`。
    PrimCons { car: VReg, cdr: VReg },
    /// 高层 `Op::Aref`。
    PrimAref { arr: VReg, idx: VReg, exit: ExitId },
    /// 高层 `Op::Length`。
    PrimLength { seq: VReg, exit: ExitId },
    /// 高层单参列表原语（`Nreverse` 等）。
    PrimList1 { kind: ListPrim1, arg: VReg },
    /// 高层双参列表原语（`Nth`/`Nthcdr`/`Elt`/`Setcar`/`Setcdr`/`Nconc`）。
    PrimList2 { kind: ListPrim2, a: VReg, b: VReg },

    // --- 展开后的直调原语与自递归 ---
    /// 直调 `mini_jit_cons(ctx, car, cdr)`（零重入、零 signal）。
    DirectCons {
        car: VReg,
        cdr: VReg,
        live_roots: SmallVec<[VReg; 8]>,
    },
    /// 直调单参原语 `mini_jit_prim1(ctx, kind, arg, out)`（零重入）。
    DirectUnary {
        kind: DirectUnaryKind,
        arg: VReg,
        live_roots: SmallVec<[VReg; 8]>,
    },
    /// 直调双参原语 `mini_jit_prim2(ctx, kind, a, b, out)`（零重入，含 SATB 写屏障）。
    DirectBinary {
        kind: DirectBinaryKind,
        a: VReg,
        b: VReg,
        live_roots: SmallVec<[VReg; 8]>,
    },
    /// 直接机器码自递归调用本函数（跳过 `ctx.apply` 与 `obarray` 查找）。
    CallSelf {
        args: SmallVec<[VReg; 6]>,
        /// 递归深度归零或内部触发 OSR-Exit 时退回 VM 重跑本条调用指令。
        exit_pre: ExitId,
        /// 自身或被依赖符号在递归中被重定义时，调用返回后由此出口退回 VM。
        exit_after: ExitId,
        live_roots: SmallVec<[VReg; 8]>,
    },

    // --- 宿主边界（可能分配内存、触发 GC 或重入 Elisp） ---
    /// VirtualRest 逃逸时按需在堆上构造 cons 列表。
    BuildList {
        elems: SmallVec<[VReg; 8]>,
        /// 需要在此 safepoint 存活的 tagged 寄存器列表（供 GC 扫描）。
        live_roots: SmallVec<[VReg; 8]>,
    },
    /// 通用宿主函数调用（含未穿透的 Lisp 函数与复杂 C/Rust 原语）。
    CallHost {
        callee: Value,
        args: SmallVec<[VReg; 6]>,
        /// 调用时可能重入 Elisp 触发 `fset`/`advice-remove`，返回后需检查 1-bit `invalidated`。
        may_reenter: bool,
        /// 若返回后发现编译单元已作废，由此出口退回字节码 VM。
        exit_after: ExitId,
        /// 需要在此 safepoint 存活的 tagged 寄存器列表。
        live_roots: SmallVec<[VReg; 8]>,
    },
    /// 动态读取变量（可能触发 unbound 错误）。
    VarRef {
        sym: SymId,
        live_roots: SmallVec<[VReg; 8]>,
    },
    /// 动态设置变量。
    VarSet {
        sym: SymId,
        val: VReg,
        live_roots: SmallVec<[VReg; 8]>,
    },
}

/// 一条带结果寄存器的 IR 语句（纯守卫指令的 `dst` 为 `None`）。
#[derive(Clone, Debug)]
pub(crate) struct IrInst {
    pub(crate) dst: Option<VReg>,
    pub(crate) op: IrOp,
}

/// 基本块终结指令。
#[derive(Clone, Debug)]
pub(crate) enum Terminator {
    Jump {
        target: BlockId,
        args: SmallVec<[VReg; 8]>,
    },
    /// 若 `cond`（I64）非 0 则跳 `then_bb`，否则跳 `else_bb`。
    BranchI64 {
        cond: VReg,
        then_bb: BlockId,
        then_args: SmallVec<[VReg; 8]>,
        else_bb: BlockId,
        else_args: SmallVec<[VReg; 8]>,
    },
    /// 若 `cond`（Tagged）不为 `nil`(0) 则跳 `then_bb`，否则跳 `else_bb`。
    BranchTruthy {
        cond: VReg,
        then_bb: BlockId,
        then_args: SmallVec<[VReg; 8]>,
        else_bb: BlockId,
        else_args: SmallVec<[VReg; 8]>,
    },
    /// 正常返回 tagged `Value`。
    Return(VReg),
    /// 无条件退回字节码 VM。
    OsrExit(ExitId),
}

/// IR 基本块。
#[derive(Clone, Debug)]
pub(crate) struct IrBlock {
    pub(crate) params: Vec<(VReg, ValType)>,
    pub(crate) insts: Vec<IrInst>,
    pub(crate) term: Terminator,
}

/// OSR-Exit 时需要冻结的一个槽位值来源。
#[derive(Clone, Debug)]
pub(crate) enum ExitValueSource {
    /// 常量值，恢复时直接填入，无需机器码写缓冲。
    Const(Value),
    /// 来自 IR 虚拟寄存器（机器码冷路径写入 `exit_buf[buf_idx]`）。
    VReg(VReg),
    /// 未逃逸的 `&rest` 列表，恢复时按各元素依次在堆上重建 cons 链表。
    VirtualRest(Vec<ExitValueSource>),
}

/// 单个逻辑字节码帧的恢复元数据。
#[derive(Clone, Debug)]
pub(crate) struct LogicalFrameSnapshot {
    pub(crate) func_val: Value,
    pub(crate) resume_pc: usize,
    pub(crate) stack: SmallVec<[ExitValueSource; 8]>,
}

/// 单个 OSR-Exit 出口的完整逻辑调用栈快照（从外到内）。
#[derive(Clone, Debug)]
pub(crate) struct IrExitSnapshot {
    pub(crate) frames: SmallVec<[LogicalFrameSnapshot; 4]>,
    /// 是否由循环回边 `PollQuit` 生成。
    pub(crate) poll_quit: bool,
}

/// 完整的 MiniJIT IR 函数（可能融合了多层跨函数字节码）。
#[derive(Clone, Debug)]
pub(crate) struct IrFunc {
    pub(crate) num_params: u16,
    pub(crate) blocks: Vec<IrBlock>,
    pub(crate) vreg_types: Vec<ValType>,
    pub(crate) exits: Vec<IrExitSnapshot>,
    pub(crate) has_reentrant_call: bool,
}

impl IrFunc {
    pub(crate) fn new(num_params: u16) -> Self {
        Self {
            num_params,
            blocks: Vec::new(),
            vreg_types: Vec::new(),
            exits: Vec::new(),
            has_reentrant_call: false,
        }
    }

    pub(crate) fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(IrBlock {
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::OsrExit(ExitId(0)),
        });
        id
    }

    pub(crate) fn new_vreg(&mut self, ty: ValType) -> VReg {
        let id = VReg(self.vreg_types.len() as u32);
        self.vreg_types.push(ty);
        id
    }

    #[inline]
    pub(crate) fn vreg_type(&self, v: VReg) -> ValType {
        self.vreg_types[v.0 as usize]
    }

    pub(crate) fn add_block_param(&mut self, bb: BlockId, ty: ValType) -> VReg {
        let v = self.new_vreg(ty);
        self.blocks[bb.0 as usize].params.push((v, ty));
        v
    }

    pub(crate) fn push_inst(&mut self, bb: BlockId, ty: Option<ValType>, op: IrOp) -> Option<VReg> {
        if matches!(
            op,
            IrOp::CallHost {
                may_reenter: true,
                ..
            }
        ) {
            self.has_reentrant_call = true;
        }
        let dst = ty.map(|t| self.new_vreg(t));
        self.blocks[bb.0 as usize].insts.push(IrInst { dst, op });
        dst
    }

    pub(crate) fn set_term(&mut self, bb: BlockId, term: Terminator) {
        self.blocks[bb.0 as usize].term = term;
    }

    pub(crate) fn add_exit(&mut self, snap: IrExitSnapshot) -> ExitId {
        let id = ExitId(self.exits.len() as u32);
        self.exits.push(snap);
        id
    }

    pub(crate) fn total_insts(&self) -> usize {
        self.blocks.iter().map(|b| b.insts.len()).sum()
    }

    /// 计算从入口块 `BlockId(0)` 出发的所有可达基本块的逆后序（RPO）。
    /// 保证支配块永远排在被支配块之前，且自动过滤掉常量折叠后产生的不可达死块。
    pub(crate) fn reachable_rpo(&self) -> Vec<usize> {
        let n = self.blocks.len();
        if n == 0 {
            return Vec::new();
        }
        let mut visited = vec![false; n];
        let mut postorder = Vec::with_capacity(n);

        fn dfs(func: &IrFunc, bi: usize, visited: &mut [bool], post: &mut Vec<usize>) {
            if visited[bi] {
                return;
            }
            visited[bi] = true;
            match func.blocks[bi].term {
                Terminator::Jump { target, .. } => {
                    dfs(func, target.0 as usize, visited, post);
                }
                Terminator::BranchI64 {
                    then_bb, else_bb, ..
                }
                | Terminator::BranchTruthy {
                    then_bb, else_bb, ..
                } => {
                    dfs(func, else_bb.0 as usize, visited, post);
                    dfs(func, then_bb.0 as usize, visited, post);
                }
                Terminator::Return(_) | Terminator::OsrExit(_) => {}
            }
            post.push(bi);
        }

        dfs(self, 0, &mut visited, &mut postorder);
        postorder.reverse();
        postorder
    }
}

/// 检查有符号整数是否落在 GNU Emacs 62 位 fixnum 范围内。
#[inline]
pub(crate) fn in_fixnum_range(v: i64) -> bool {
    (TaggedValue::MOST_NEGATIVE_FIXNUM..=TaggedValue::MOST_POSITIVE_FIXNUM).contains(&v)
}

/// 从 tagged `Value` 中尝试提取 fixnum 整数。
#[inline]
pub(crate) fn value_as_fixnum(v: Value) -> Option<i64> {
    let bits = v.bits();
    if (bits & FIXNUM_CHECK_MASK) == FIXNUM_CHECK_VALUE {
        Some((bits as i64) >> FIXNUM_SHIFT)
    } else {
        None
    }
}

/// 对 IR 执行极简优化流水线：
/// 1. Braun Trivial Block-Param Reduce + 常量折叠与 Box/Unbox/Guard 冗余消除；
/// 2. `expand_primitives` pass：将高层原语展开为内联快路径或直调原语；
/// 3. 循环头块参数自动拆箱（消除热循环内的 tag 检查与移位）+ 二次 reduce 与 peephole 清理；
/// 4. 反向死代码消除（DCE）+ 为所有 safepoint 计算精确的活跃 GC 根集合。
pub(crate) fn optimize(func: &mut IrFunc) {
    // 第一轮：先消除非最小化 trivial block-params（Braun reduce）+ 常量传播
    pass_remove_trivial_block_params(func);
    pass_const_and_peephole(func);
    // 常量分支折叠可能使部分边消失，再跑一次 trivial phi reduce
    if pass_remove_trivial_block_params(func) {
        pass_const_and_peephole(func);
    }
    // 第二轮：高层原语展开 pass（PrimCons / PrimAref / PrimLength / ListOp）
    let expanded = super::expand_primitives::run(func);
    // 第三轮：循环头块参数拆箱（最关键的热循环优化）
    let unboxed = pass_unbox_loop_params(func);
    if expanded || unboxed {
        // 再跑一遍局部对消与 reduce，把新露出来的 Unbox(Box(x)) 与重复 Guard 消干净
        pass_const_and_peephole(func);
        if pass_remove_trivial_block_params(func) {
            pass_const_and_peephole(func);
        }
    }
    // 第四轮：反向死代码消除
    pass_dce(func);
    // 最后一遍：给每个 safepoint 填上精确的活跃 tagged 根
    compute_safepoint_live_roots(func);
}

/// Braun Trivial Block-Param（最小化 Phi）消除 pass（迭代至不动点）。
///
/// 对任意可达块 `B` 的第 `k` 个块参数 `p`：
/// - 收集所有可达前驱边传给 `B` 槽 `k` 的实参；
/// - 忽略等于 `p` 自身的自环边；
/// - 若剩余实参全部指向同一个 `VReg` `u`（或全部等价于同一个常量），则 `p` 是 Trivial Phi：
///   删除该块参数与所有入边上的对应实参，并将全函数对 `p` 的引用替换为 `u`。
fn pass_remove_trivial_block_params(func: &mut IrFunc) -> bool {
    let mut any_changed = false;

    loop {
        let rpo = func.reachable_rpo();
        // 收集所有可达前驱边传向每个块的实参列表
        let mut incoming: Vec<Vec<SmallVec<[VReg; 8]>>> = vec![Vec::new(); func.blocks.len()];
        for &bi in &rpo {
            match &func.blocks[bi].term {
                Terminator::Jump { target, args } => {
                    incoming[target.0 as usize].push(args.clone());
                }
                Terminator::BranchI64 {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                }
                | Terminator::BranchTruthy {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                } => {
                    incoming[then_bb.0 as usize].push(then_args.clone());
                    incoming[else_bb.0 as usize].push(else_args.clone());
                }
                Terminator::Return(_) | Terminator::OsrExit(_) => {}
            }
        }

        // 记录每个 VReg 所在基本块（仅当 unique 定义在支配路径或常量时才安全替换；
        // 在单入口 CFG 中，若 `unique` 所在块是入口块 0 或在 RPO 中严格位于目标块之前且非同一循环内，
        // 进一步保守要求：所有入边传入同一 VReg `u` 即保证 `u` 支配所有前驱，从而严格支配 `bb`！）
        let mut alias: FxHashMap<VReg, VReg> = FxHashMap::default();
        let mut drop_slots: Vec<Vec<bool>> = func
            .blocks
            .iter()
            .map(|b| vec![false; b.params.len()])
            .collect();

        let mut round_changed = false;
        for &bi in &rpo {
            if bi == 0 || func.blocks[bi].params.is_empty() {
                continue;
            }
            let preds = &incoming[bi];
            if preds.is_empty() {
                continue;
            }
            for (p_idx, &(p_vreg, _)) in func.blocks[bi].params.iter().enumerate() {
                let mut unique: Option<VReg> = None;
                let mut is_trivial = true;
                for edge_args in preds {
                    let arg = edge_args[p_idx];
                    if arg == p_vreg {
                        continue;
                    }
                    match unique {
                        None => unique = Some(arg),
                        Some(prev) if prev == arg => {}
                        Some(_) => {
                            is_trivial = false;
                            break;
                        }
                    }
                }
                if is_trivial && let Some(u) = unique {
                    // 防止不可约循环中两个互为唯一前驱的块参数在同一轮互相替换成环
                    let u_root = resolve_alias(&alias, u);
                    if u_root != p_vreg {
                        // 数学性质：若每条进入 `bi` 的前驱边要么传自身 `p_vreg`，要么传同一个 `u`，
                        // 则 `u` 必支配所有非自环前驱，从而严格支配 `bi`（Braun 2013 Lemma 1）！
                        alias.insert(p_vreg, u_root);
                        drop_slots[bi][p_idx] = true;
                        round_changed = true;
                    }
                }
            }
        }

        if !round_changed {
            break;
        }
        any_changed = true;

        // 1. 删除被消除的块参数
        for (bi, bb) in func.blocks.iter_mut().enumerate() {
            if drop_slots[bi].iter().any(|&d| d) {
                let mut kept = Vec::with_capacity(bb.params.len());
                for (idx, param) in bb.params.iter().copied().enumerate() {
                    if !drop_slots[bi][idx] {
                        kept.push(param);
                    }
                }
                bb.params = kept;
            }
        }

        // 2. 删除所有跳转边上对应槽位的实参，并应用 alias 替换
        let filter_args = |target: BlockId, args: &mut SmallVec<[VReg; 8]>| {
            let drops = &drop_slots[target.0 as usize];
            if drops.iter().any(|&d| d) {
                let mut kept = SmallVec::with_capacity(args.len());
                for (idx, &a) in args.iter().enumerate() {
                    if !drops[idx] {
                        kept.push(a);
                    }
                }
                *args = kept;
            }
        };

        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                remap_op_uses(&mut inst.op, &alias);
            }
            match &mut bb.term {
                Terminator::Jump { target, args } => filter_args(*target, args),
                Terminator::BranchI64 {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                }
                | Terminator::BranchTruthy {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                } => {
                    filter_args(*then_bb, then_args);
                    filter_args(*else_bb, else_args);
                }
                Terminator::Return(_) | Terminator::OsrExit(_) => {}
            }
            remap_term_uses(&mut bb.term, &alias);
        }
        remap_all_exits(&mut func.exits, &alias);
    }

    any_changed
}

/// 替换操作数映射表辅助函数。
fn resolve_alias(map: &FxHashMap<VReg, VReg>, mut v: VReg) -> VReg {
    let mut hops = 0;
    while let Some(&next) = map.get(&v) {
        if next == v || hops > 32 {
            break;
        }
        v = next;
        hops += 1;
    }
    v
}

fn remap_op_uses(op: &mut IrOp, alias: &FxHashMap<VReg, VReg>) {
    let r = |v: &mut VReg| *v = resolve_alias(alias, *v);
    match op {
        IrOp::Param(_) | IrOp::ConstVal(_) | IrOp::ConstI64(_) | IrOp::PollQuit { .. } => {}
        IrOp::GuardFixnum { val, .. }
        | IrOp::GuardCons { val, .. }
        | IrOp::GuardPlainVector { val, .. }
        | IrOp::GuardEq { val, .. }
        | IrOp::UnboxFixnum(val)
        | IrOp::BoxFixnum(val)
        | IrOp::INegOvf { x: val, .. }
        | IrOp::BoolToLisp(val)
        | IrOp::IsNil(val)
        | IrOp::IsFixnum(val)
        | IrOp::IsInteger(val)
        | IrOp::IsCons(val)
        | IrOp::Car(val)
        | IrOp::Cdr(val)
        | IrOp::PrimLength { seq: val, .. }
        | IrOp::PrimList1 { arg: val, .. } => r(val),
        IrOp::IAddOvf { a, b, .. }
        | IrOp::ISubOvf { a, b, .. }
        | IrOp::IMulOvf { a, b, .. }
        | IrOp::IBitAnd { a, b }
        | IrOp::IBitOr { a, b }
        | IrOp::IBitXor { a, b }
        | IrOp::ICmp { a, b, .. }
        | IrOp::Eq { a, b }
        | IrOp::VecLoad { vec: a, idx: b, .. }
        | IrOp::PrimCons { car: a, cdr: b }
        | IrOp::PrimAref { arr: a, idx: b, .. }
        | IrOp::PrimList2 { a, b, .. } => {
            r(a);
            r(b);
        }
        IrOp::DirectCons {
            car,
            cdr,
            live_roots,
        } => {
            r(car);
            r(cdr);
            for v in live_roots.iter_mut() {
                r(v);
            }
        }
        IrOp::DirectUnary {
            arg, live_roots, ..
        } => {
            r(arg);
            for v in live_roots.iter_mut() {
                r(v);
            }
        }
        IrOp::DirectBinary {
            a, b, live_roots, ..
        } => {
            r(a);
            r(b);
            for v in live_roots.iter_mut() {
                r(v);
            }
        }
        IrOp::CallSelf {
            args, live_roots, ..
        } => {
            for v in args.iter_mut() {
                r(v);
            }
            for v in live_roots.iter_mut() {
                r(v);
            }
        }
        IrOp::BuildList { elems, live_roots } => {
            for v in elems.iter_mut() {
                r(v);
            }
            for v in live_roots.iter_mut() {
                r(v);
            }
        }
        IrOp::CallHost {
            args, live_roots, ..
        } => {
            for v in args.iter_mut() {
                r(v);
            }
            for v in live_roots.iter_mut() {
                r(v);
            }
        }
        IrOp::VarRef { live_roots, .. } => {
            for v in live_roots.iter_mut() {
                r(v);
            }
        }
        IrOp::VarSet {
            val, live_roots, ..
        } => {
            r(val);
            for v in live_roots.iter_mut() {
                r(v);
            }
        }
    }
}

fn remap_term_uses(term: &mut Terminator, alias: &FxHashMap<VReg, VReg>) {
    let r = |v: &mut VReg| *v = resolve_alias(alias, *v);
    match term {
        Terminator::Jump { args, .. } => {
            for v in args.iter_mut() {
                r(v);
            }
        }
        Terminator::BranchI64 {
            cond,
            then_args,
            else_args,
            ..
        }
        | Terminator::BranchTruthy {
            cond,
            then_args,
            else_args,
            ..
        } => {
            r(cond);
            for v in then_args.iter_mut() {
                r(v);
            }
            for v in else_args.iter_mut() {
                r(v);
            }
        }
        Terminator::Return(v) => r(v),
        Terminator::OsrExit(_) => {}
    }
}

fn remap_exit_source(src: &mut ExitValueSource, alias: &FxHashMap<VReg, VReg>) {
    match src {
        ExitValueSource::Const(_) => {}
        ExitValueSource::VReg(v) => *v = resolve_alias(alias, *v),
        ExitValueSource::VirtualRest(elems) => {
            for e in elems.iter_mut() {
                remap_exit_source(e, alias);
            }
        }
    }
}

fn remap_all_exits(exits: &mut [IrExitSnapshot], alias: &FxHashMap<VReg, VReg>) {
    for ex in exits.iter_mut() {
        for f in ex.frames.iter_mut() {
            for s in f.stack.iter_mut() {
                remap_exit_source(s, alias);
            }
        }
    }
}

/// Pass 1：常量折叠、Box/Unbox 对消与同块冗余守卫消除。
fn pass_const_and_peephole(func: &mut IrFunc) {
    let mut alias: FxHashMap<VReg, VReg> = FxHashMap::default();
    let mut const_val: FxHashMap<VReg, Value> = FxHashMap::default();
    let mut const_i64: FxHashMap<VReg, i64> = FxHashMap::default();
    // 记录 `BoxFixnum(x) -> dst` 的反向映射，用于消除 `UnboxFixnum(BoxFixnum(x)) -> x`
    let mut boxed_from: FxHashMap<VReg, VReg> = FxHashMap::default();
    // 记录 `UnboxFixnum(v) -> dst` 的反向映射，用于消除 `BoxFixnum(UnboxFixnum(v)) -> v`
    let mut unboxed_from: FxHashMap<VReg, VReg> = FxHashMap::default();

    let rpo = func.reachable_rpo();
    for bb_idx in rpo {
        let mut known_fixnum: FxHashSet<VReg> = FxHashSet::default();
        let mut known_cons: FxHashSet<VReg> = FxHashSet::default();
        let mut known_vec: FxHashSet<VReg> = FxHashSet::default();
        let mut new_insts = Vec::with_capacity(func.blocks[bb_idx].insts.len());

        let old_insts = std::mem::take(&mut func.blocks[bb_idx].insts);
        for mut inst in old_insts {
            remap_op_uses(&mut inst.op, &alias);

            match inst.op {
                IrOp::ConstVal(v) => {
                    if let Some(d) = inst.dst {
                        const_val.insert(d, v);
                        if value_as_fixnum(v).is_some() {
                            known_fixnum.insert(d);
                        }
                    }
                    new_insts.push(inst);
                }
                IrOp::ConstI64(n) => {
                    if let Some(d) = inst.dst {
                        const_i64.insert(d, n);
                    }
                    new_insts.push(inst);
                }
                IrOp::GuardFixnum { val, .. } => {
                    if known_fixnum.contains(&val)
                        || boxed_from.contains_key(&val)
                        || const_val
                            .get(&val)
                            .is_some_and(|v| value_as_fixnum(*v).is_some())
                    {
                        // 已知一定是 fixnum，消除冗余守卫
                        continue;
                    }
                    known_fixnum.insert(val);
                    new_insts.push(inst);
                }
                IrOp::GuardCons { val, .. } => {
                    if known_cons.contains(&val) {
                        continue;
                    }
                    known_cons.insert(val);
                    new_insts.push(inst);
                }
                IrOp::GuardPlainVector { val, .. } => {
                    if known_vec.contains(&val) {
                        continue;
                    }
                    known_vec.insert(val);
                    new_insts.push(inst);
                }
                IrOp::GuardEq { val, expected, .. } => {
                    if const_val.get(&val).is_some_and(|&v| v == expected) {
                        continue;
                    }
                    new_insts.push(inst);
                }
                IrOp::UnboxFixnum(val) => {
                    if let Some(d) = inst.dst {
                        if let Some(&orig_i64) = boxed_from.get(&val) {
                            // UnboxFixnum(BoxFixnum(x)) => x
                            alias.insert(d, orig_i64);
                            continue;
                        }
                        if let Some(n) = const_val.get(&val).and_then(|v| value_as_fixnum(*v)) {
                            const_i64.insert(d, n);
                            new_insts.push(IrInst {
                                dst: Some(d),
                                op: IrOp::ConstI64(n),
                            });
                            continue;
                        }
                        unboxed_from.insert(d, val);
                    }
                    new_insts.push(inst);
                }
                IrOp::BoxFixnum(x) => {
                    if let Some(d) = inst.dst {
                        if let Some(&orig_tagged) = unboxed_from.get(&x) {
                            // BoxFixnum(UnboxFixnum(v)) => v
                            alias.insert(d, orig_tagged);
                            continue;
                        }
                        if let Some(&n) = const_i64.get(&x) {
                            let tv = Value::fixnum(n);
                            const_val.insert(d, tv);
                            known_fixnum.insert(d);
                            new_insts.push(IrInst {
                                dst: Some(d),
                                op: IrOp::ConstVal(tv),
                            });
                            continue;
                        }
                        boxed_from.insert(d, x);
                        known_fixnum.insert(d);
                    }
                    new_insts.push(inst);
                }
                IrOp::IAddOvf { a, b, .. } => {
                    if let (Some(d), Some(&na), Some(&nb)) =
                        (inst.dst, const_i64.get(&a), const_i64.get(&b))
                        && let Some(sum) = na.checked_add(nb)
                        && in_fixnum_range(sum)
                    {
                        const_i64.insert(d, sum);
                        new_insts.push(IrInst {
                            dst: Some(d),
                            op: IrOp::ConstI64(sum),
                        });
                        continue;
                    }
                    new_insts.push(inst);
                }
                IrOp::ISubOvf { a, b, .. } => {
                    if let (Some(d), Some(&na), Some(&nb)) =
                        (inst.dst, const_i64.get(&a), const_i64.get(&b))
                        && let Some(diff) = na.checked_sub(nb)
                        && in_fixnum_range(diff)
                    {
                        const_i64.insert(d, diff);
                        new_insts.push(IrInst {
                            dst: Some(d),
                            op: IrOp::ConstI64(diff),
                        });
                        continue;
                    }
                    new_insts.push(inst);
                }
                IrOp::IMulOvf { a, b, .. } => {
                    if let (Some(d), Some(&na), Some(&nb)) =
                        (inst.dst, const_i64.get(&a), const_i64.get(&b))
                        && let Some(prod) = na.checked_mul(nb)
                        && in_fixnum_range(prod)
                    {
                        const_i64.insert(d, prod);
                        new_insts.push(IrInst {
                            dst: Some(d),
                            op: IrOp::ConstI64(prod),
                        });
                        continue;
                    }
                    new_insts.push(inst);
                }
                IrOp::IBitAnd { a, b } | IrOp::IBitOr { a, b } | IrOp::IBitXor { a, b } => {
                    if let (Some(d), Some(&na), Some(&nb)) =
                        (inst.dst, const_i64.get(&a), const_i64.get(&b))
                    {
                        let val = match inst.op {
                            IrOp::IBitAnd { .. } => na & nb,
                            IrOp::IBitOr { .. } => na | nb,
                            _ => na ^ nb,
                        };
                        const_i64.insert(d, val);
                        new_insts.push(IrInst {
                            dst: Some(d),
                            op: IrOp::ConstI64(val),
                        });
                        continue;
                    }
                    new_insts.push(inst);
                }
                IrOp::ICmp { pred, a, b } => {
                    if let (Some(d), Some(&na), Some(&nb)) =
                        (inst.dst, const_i64.get(&a), const_i64.get(&b))
                    {
                        let res = match pred {
                            ICmpPred::Eq => na == nb,
                            ICmpPred::Lt => na < nb,
                            ICmpPred::Le => na <= nb,
                            ICmpPred::Gt => na > nb,
                            ICmpPred::Ge => na >= nb,
                        };
                        let iv = i64::from(res);
                        const_i64.insert(d, iv);
                        new_insts.push(IrInst {
                            dst: Some(d),
                            op: IrOp::ConstI64(iv),
                        });
                        continue;
                    }
                    new_insts.push(inst);
                }
                IrOp::BoolToLisp(b) => {
                    if let (Some(d), Some(&iv)) = (inst.dst, const_i64.get(&b)) {
                        let tv = if iv != 0 { Value::T } else { Value::NIL };
                        const_val.insert(d, tv);
                        new_insts.push(IrInst {
                            dst: Some(d),
                            op: IrOp::ConstVal(tv),
                        });
                        continue;
                    }
                    new_insts.push(inst);
                }
                _ => new_insts.push(inst),
            }
        }
        func.blocks[bb_idx].insts = new_insts;
        remap_term_uses(&mut func.blocks[bb_idx].term, &alias);

        // 常量条件分支折叠为无条件跳转
        match func.blocks[bb_idx].term.clone() {
            Terminator::BranchI64 {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                if let Some(&c) = const_i64.get(&cond) {
                    func.blocks[bb_idx].term = if c != 0 {
                        Terminator::Jump {
                            target: then_bb,
                            args: then_args,
                        }
                    } else {
                        Terminator::Jump {
                            target: else_bb,
                            args: else_args,
                        }
                    };
                }
            }
            Terminator::BranchTruthy {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                if let Some(&v) = const_val.get(&cond) {
                    func.blocks[bb_idx].term = if !v.is_nil() {
                        Terminator::Jump {
                            target: then_bb,
                            args: then_args,
                        }
                    } else {
                        Terminator::Jump {
                            target: else_bb,
                            args: else_args,
                        }
                    };
                }
            }
            _ => {}
        }
    }

    if !alias.is_empty() {
        remap_all_exits(&mut func.exits, &alias);
    }
    // 将 OSR-Exit 快照中对 `BoxFixnum(x)` 的引用直接改为未装箱的 `x`，
    // 让后续 DCE 彻底删除热循环内多余的 `BoxFixnum`（冷路径会自动 re-box）。
    if !boxed_from.is_empty() {
        remap_all_exits(&mut func.exits, &boxed_from);
    }
}

/// Pass 2：循环头块参数自动拆箱。
///
/// 如果某个块 `B` 的第 `k` 个 `Tagged` 块参数 `p` 的所有传入边实参都是“已知 fixnum”
/// （即 `BoxFixnum(x)`、`ConstVal(fixnum)` 或自身 `p`），则：
/// - 将 `p` 的类型直接改为 `ValType::I64`；
/// - 将所有传入该参数槽的边实参替换成对应的 `I64` 值；
/// - 在块 `B` 入口插一条 `p_boxed = BoxFixnum(p)`，把块内及 `exits` 中原本引用 `p` 的地方改写为 `p_boxed`。
/// 紧接着再跑一轮 `pass_const_and_peephole`，块内 `GuardFixnum(p_boxed)` 和 `UnboxFixnum(p_boxed)` 会全部被秒杀！
fn pass_unbox_loop_params(func: &mut IrFunc) -> bool {
    let rpo = func.reachable_rpo();
    // 1. 收集所有可达块中的定义来源：`vreg -> BoxFixnum(x)` 或 `ConstVal(fixnum)`
    let mut boxed_src: FxHashMap<VReg, VReg> = FxHashMap::default();
    let mut const_fix: FxHashMap<VReg, i64> = FxHashMap::default();
    for &bi in &rpo {
        for inst in &func.blocks[bi].insts {
            if let Some(d) = inst.dst {
                match inst.op {
                    IrOp::BoxFixnum(x) => {
                        boxed_src.insert(d, x);
                    }
                    IrOp::ConstVal(v) => {
                        if let Some(n) = value_as_fixnum(v) {
                            const_fix.insert(d, n);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // 2. 收集每个可达块的所有入边参数
    let mut incoming: Vec<Vec<SmallVec<[VReg; 8]>>> = vec![Vec::new(); func.blocks.len()];
    for &bi in &rpo {
        match &func.blocks[bi].term {
            Terminator::Jump { target, args } => {
                incoming[target.0 as usize].push(args.clone());
            }
            Terminator::BranchI64 {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            }
            | Terminator::BranchTruthy {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                incoming[then_bb.0 as usize].push(then_args.clone());
                incoming[else_bb.0 as usize].push(else_args.clone());
            }
            Terminator::Return(_) | Terminator::OsrExit(_) => {}
        }
    }

    let mut changed = false;
    let mut promote_targets: Vec<(usize, usize, VReg)> = Vec::new();

    for bb_idx in 0..func.blocks.len() {
        let preds = &incoming[bb_idx];
        if preds.is_empty() {
            continue;
        }
        for (p_idx, &(p_vreg, p_ty)) in func.blocks[bb_idx].params.iter().enumerate() {
            if p_ty != ValType::Tagged {
                continue;
            }
            let mut has_boxed_edge = false;
            let all_fixnum = preds.iter().all(|args| {
                let arg = args[p_idx];
                if arg == p_vreg {
                    true
                } else if boxed_src.contains_key(&arg) {
                    has_boxed_edge = true;
                    true
                } else {
                    const_fix.contains_key(&arg)
                }
            });
            if all_fixnum && has_boxed_edge {
                promote_targets.push((bb_idx, p_idx, p_vreg));
            }
        }
    }

    if promote_targets.is_empty() {
        return false;
    }

    let mut alias_to_boxed: FxHashMap<VReg, VReg> = FxHashMap::default();
    let mut promoted_set: FxHashMap<(usize, usize), VReg> = FxHashMap::default();

    for (bb_idx, p_idx, p_vreg) in promote_targets {
        // 将该块参数本身改为 I64，并在块首补一个 BoxFixnum 给原有 Tagged 使用者
        func.blocks[bb_idx].params[p_idx].1 = ValType::I64;
        func.vreg_types[p_vreg.0 as usize] = ValType::I64;
        let boxed_vreg = func.new_vreg(ValType::Tagged);
        func.blocks[bb_idx].insts.insert(
            0,
            IrInst {
                dst: Some(boxed_vreg),
                op: IrOp::BoxFixnum(p_vreg),
            },
        );
        alias_to_boxed.insert(p_vreg, boxed_vreg);
        promoted_set.insert((bb_idx, p_idx), p_vreg);
        changed = true;
    }

    // 改写所有指令中对原 Tagged 块参数的引用（但保留新插入的 `BoxFixnum(p_vreg)` 和跳转边！）
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if let (Some(d), IrOp::BoxFixnum(src)) = (inst.dst, &inst.op)
                && alias_to_boxed.get(src) == Some(&d)
            {
                continue;
            }
            remap_op_uses(&mut inst.op, &alias_to_boxed);
        }
        // 终结指令的条件/返回值改写为 boxed，跳转参数按目标槽位类型分别处理
        match &mut bb.term {
            Terminator::BranchI64 { cond, .. } | Terminator::BranchTruthy { cond, .. } => {
                *cond = resolve_alias(&alias_to_boxed, *cond);
            }
            Terminator::Return(v) => {
                *v = resolve_alias(&alias_to_boxed, *v);
            }
            Terminator::Jump { .. } | Terminator::OsrExit(_) => {}
        }
    }
    remap_all_exits(&mut func.exits, &alias_to_boxed);

    // 改写所有跳向被拆箱块参数的实参边，传入对应 I64 值
    for bb_idx in 0..func.blocks.len() {
        let mut extra_consts: Vec<IrInst> = Vec::new();
        let rewrite_args = |target: BlockId,
                            args: &mut SmallVec<[VReg; 8]>,
                            vreg_types: &mut Vec<ValType>,
                            extra_consts: &mut Vec<IrInst>| {
            let t = target.0 as usize;
            for (slot, arg) in args.iter_mut().enumerate() {
                if let Some(&target_p) = promoted_set.get(&(t, slot)) {
                    if *arg == target_p {
                        // 自环直接传 I64 块参数自身
                    } else if let Some(&raw_i64) = boxed_src.get(arg) {
                        *arg = raw_i64;
                    } else if let Some(&n) = const_fix.get(arg) {
                        let cid = VReg(vreg_types.len() as u32);
                        vreg_types.push(ValType::I64);
                        extra_consts.push(IrInst {
                            dst: Some(cid),
                            op: IrOp::ConstI64(n),
                        });
                        *arg = cid;
                    }
                } else {
                    *arg = resolve_alias(&alias_to_boxed, *arg);
                }
            }
        };

        let mut term = func.blocks[bb_idx].term.clone();
        match &mut term {
            Terminator::Jump { target, args } => {
                rewrite_args(*target, args, &mut func.vreg_types, &mut extra_consts);
            }
            Terminator::BranchI64 {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            }
            | Terminator::BranchTruthy {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                rewrite_args(*then_bb, then_args, &mut func.vreg_types, &mut extra_consts);
                rewrite_args(*else_bb, else_args, &mut func.vreg_types, &mut extra_consts);
            }
            Terminator::Return(_) | Terminator::OsrExit(_) => {}
        }
        func.blocks[bb_idx].insts.extend(extra_consts);
        func.blocks[bb_idx].term = term;
    }

    changed
}

/// 判定指令是否为无副作用纯计算（可被 DCE 删除）。
fn is_pure_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Param(_)
            | IrOp::ConstVal(_)
            | IrOp::ConstI64(_)
            | IrOp::UnboxFixnum(_)
            | IrOp::BoxFixnum(_)
            | IrOp::IBitAnd { .. }
            | IrOp::IBitOr { .. }
            | IrOp::IBitXor { .. }
            | IrOp::ICmp { .. }
            | IrOp::BoolToLisp(_)
            | IrOp::Eq { .. }
            | IrOp::IsNil(_)
            | IrOp::IsFixnum(_)
            | IrOp::IsInteger(_)
            | IrOp::IsCons(_)
            | IrOp::Car(_)
            | IrOp::Cdr(_)
    )
}

fn collect_op_uses(op: &IrOp, out: &mut FxHashSet<VReg>) {
    match op {
        IrOp::Param(_) | IrOp::ConstVal(_) | IrOp::ConstI64(_) | IrOp::PollQuit { .. } => {}
        IrOp::GuardFixnum { val, .. }
        | IrOp::GuardCons { val, .. }
        | IrOp::GuardPlainVector { val, .. }
        | IrOp::GuardEq { val, .. }
        | IrOp::UnboxFixnum(val)
        | IrOp::BoxFixnum(val)
        | IrOp::INegOvf { x: val, .. }
        | IrOp::BoolToLisp(val)
        | IrOp::IsNil(val)
        | IrOp::IsFixnum(val)
        | IrOp::IsInteger(val)
        | IrOp::IsCons(val)
        | IrOp::Car(val)
        | IrOp::Cdr(val)
        | IrOp::PrimLength { seq: val, .. }
        | IrOp::PrimList1 { arg: val, .. }
        | IrOp::DirectUnary { arg: val, .. } => {
            out.insert(*val);
        }
        IrOp::IAddOvf { a, b, .. }
        | IrOp::ISubOvf { a, b, .. }
        | IrOp::IMulOvf { a, b, .. }
        | IrOp::IBitAnd { a, b }
        | IrOp::IBitOr { a, b }
        | IrOp::IBitXor { a, b }
        | IrOp::ICmp { a, b, .. }
        | IrOp::Eq { a, b }
        | IrOp::VecLoad { vec: a, idx: b, .. }
        | IrOp::PrimCons { car: a, cdr: b }
        | IrOp::PrimAref { arr: a, idx: b, .. }
        | IrOp::PrimList2 { a, b, .. }
        | IrOp::DirectCons {
            car: a, cdr: b, ..
        }
        | IrOp::DirectBinary { a, b, .. } => {
            out.insert(*a);
            out.insert(*b);
        }
        IrOp::CallSelf { args, .. } => {
            for &v in args {
                out.insert(v);
            }
        }
        IrOp::BuildList { elems, .. } => {
            for &v in elems {
                out.insert(v);
            }
        }
        IrOp::CallHost { args, .. } => {
            for &v in args {
                out.insert(v);
            }
        }
        IrOp::VarRef { .. } => {}
        IrOp::VarSet { val, .. } => {
            out.insert(*val);
        }
    }
}

fn collect_exit_source_uses(src: &ExitValueSource, out: &mut FxHashSet<VReg>) {
    match src {
        ExitValueSource::Const(_) => {}
        ExitValueSource::VReg(v) => {
            out.insert(*v);
        }
        ExitValueSource::VirtualRest(elems) => {
            for e in elems {
                collect_exit_source_uses(e, out);
            }
        }
    }
}

/// 收集一条指令对应的所有 OSR-Exit（若有）。
fn op_exit_ids(op: &IrOp) -> SmallVec<[ExitId; 2]> {
    let mut out = SmallVec::new();
    match *op {
        IrOp::GuardFixnum { exit, .. }
        | IrOp::GuardCons { exit, .. }
        | IrOp::GuardPlainVector { exit, .. }
        | IrOp::GuardEq { exit, .. }
        | IrOp::PollQuit { exit }
        | IrOp::IAddOvf { exit, .. }
        | IrOp::ISubOvf { exit, .. }
        | IrOp::IMulOvf { exit, .. }
        | IrOp::INegOvf { exit, .. }
        | IrOp::VecLoad { exit, .. }
        | IrOp::PrimAref { exit, .. }
        | IrOp::PrimLength { exit, .. } => out.push(exit),
        IrOp::CallHost {
            may_reenter: true,
            exit_after,
            ..
        } => out.push(exit_after),
        IrOp::CallSelf {
            exit_pre,
            exit_after,
            ..
        } => {
            out.push(exit_pre);
            out.push(exit_after);
        }
        _ => {}
    }
    out
}

/// Pass 3：反向死代码消除（保留所有副作用、终结指令及 OSR-Exit 快照引用的值）。
fn pass_dce(func: &mut IrFunc) {
    let mut used: FxHashSet<VReg> = FxHashSet::default();

    // 1. 标记所有 OSR-Exit 快照（仅被实际指令/终结指令引用的 ExitId）中的 VReg
    let mut active_exits: FxHashSet<ExitId> = FxHashSet::default();
    for bb in &func.blocks {
        for inst in &bb.insts {
            for eid in op_exit_ids(&inst.op) {
                active_exits.insert(eid);
            }
        }
        if let Terminator::OsrExit(eid) = bb.term {
            active_exits.insert(eid);
        }
    }
    for eid in active_exits {
        if let Some(snap) = func.exits.get(eid.0 as usize) {
            for f in &snap.frames {
                for s in &f.stack {
                    collect_exit_source_uses(s, &mut used);
                }
            }
        }
    }

    // 2. 标记终结指令和副作用指令的直接使用
    for bb in &func.blocks {
        match &bb.term {
            Terminator::Jump { args, .. } => {
                for &v in args {
                    used.insert(v);
                }
            }
            Terminator::BranchI64 {
                cond,
                then_args,
                else_args,
                ..
            }
            | Terminator::BranchTruthy {
                cond,
                then_args,
                else_args,
                ..
            } => {
                used.insert(*cond);
                for &v in then_args {
                    used.insert(v);
                }
                for &v in else_args {
                    used.insert(v);
                }
            }
            Terminator::Return(v) => {
                used.insert(*v);
            }
            Terminator::OsrExit(_) => {}
        }
        for inst in &bb.insts {
            if !is_pure_op(&inst.op) {
                collect_op_uses(&inst.op, &mut used);
            }
        }
    }

    // 3. 迭代传播依赖（纯指令结果被用则其操作数也被用）
    let mut defs: FxHashMap<VReg, (usize, usize)> = FxHashMap::default();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst {
                defs.insert(d, (bi, ii));
            }
        }
    }
    let mut worklist: Vec<VReg> = used.iter().copied().collect();
    while let Some(v) = worklist.pop() {
        if let Some(&(bi, ii)) = defs.get(&v) {
            let mut sub = FxHashSet::default();
            collect_op_uses(&func.blocks[bi].insts[ii].op, &mut sub);
            for sv in sub {
                if used.insert(sv) {
                    worklist.push(sv);
                }
            }
        }
    }

    // 4. 清理死纯指令
    for bb in &mut func.blocks {
        bb.insts
            .retain(|inst| !is_pure_op(&inst.op) || inst.dst.is_some_and(|d| used.contains(&d)));
    }
}

/// 计算每个 safepoint（`CallHost` / `BuildList` / `VarRef` / `VarSet`）处需要被 GC 扫描的活跃 `Tagged` 寄存器。
fn compute_safepoint_live_roots(func: &mut IrFunc) {
    let n = func.blocks.len();
    let rpo = func.reachable_rpo();
    // 快速路径：若可达块中没有任何 safepoint 指令，直接返回零开销
    let has_safepoint = rpo.iter().any(|&bi| {
        func.blocks[bi].insts.iter().any(|inst| {
            matches!(
                inst.op,
                IrOp::CallHost { .. }
                    | IrOp::BuildList { .. }
                    | IrOp::VarRef { .. }
                    | IrOp::VarSet { .. }
                    | IrOp::DirectCons { .. }
                    | IrOp::DirectUnary { .. }
                    | IrOp::DirectBinary { .. }
                    | IrOp::CallSelf { .. }
            )
        })
    });
    if !has_safepoint {
        return;
    }

    // 标准反向数据流活跃分析（只针对可达块，只关心 ValType::Tagged 的 VReg）
    let mut live_in: Vec<FxHashSet<VReg>> = vec![FxHashSet::default(); n];
    let mut live_out: Vec<FxHashSet<VReg>> = vec![FxHashSet::default(); n];

    let is_tagged = |v: VReg| func.vreg_types[v.0 as usize] == ValType::Tagged;

    let mut changed = true;
    while changed {
        changed = false;
        for &bi in rpo.iter().rev() {
            let mut out_set: FxHashSet<VReg> = FxHashSet::default();
            match &func.blocks[bi].term {
                Terminator::Jump { target, args } => {
                    for &v in &live_in[target.0 as usize] {
                        out_set.insert(v);
                    }
                    // 目标块参数由边参数提供，不向上穿透
                    for &(p, _) in &func.blocks[target.0 as usize].params {
                        out_set.remove(&p);
                    }
                    for &a in args {
                        if is_tagged(a) {
                            out_set.insert(a);
                        }
                    }
                }
                Terminator::BranchI64 {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                }
                | Terminator::BranchTruthy {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    for &(t, args) in &[(*then_bb, then_args), (*else_bb, else_args)] {
                        let mut edge_in = live_in[t.0 as usize].clone();
                        for &(p, _) in &func.blocks[t.0 as usize].params {
                            edge_in.remove(&p);
                        }
                        for v in edge_in {
                            out_set.insert(v);
                        }
                        for &a in args {
                            if is_tagged(a) {
                                out_set.insert(a);
                            }
                        }
                    }
                    if is_tagged(*cond) {
                        out_set.insert(*cond);
                    }
                }
                Terminator::Return(v) => {
                    if is_tagged(*v) {
                        out_set.insert(*v);
                    }
                }
                Terminator::OsrExit(eid) => {
                    if let Some(snap) = func.exits.get(eid.0 as usize) {
                        let mut tmp = FxHashSet::default();
                        for f in &snap.frames {
                            for s in &f.stack {
                                collect_exit_source_uses(s, &mut tmp);
                            }
                        }
                        for v in tmp {
                            if is_tagged(v) {
                                out_set.insert(v);
                            }
                        }
                    }
                }
            }

            let mut cur = out_set.clone();
            for inst in func.blocks[bi].insts.iter().rev() {
                if let Some(d) = inst.dst {
                    cur.remove(&d);
                }
                let mut uses = FxHashSet::default();
                collect_op_uses(&inst.op, &mut uses);
                for eid in op_exit_ids(&inst.op) {
                    if let Some(snap) = func.exits.get(eid.0 as usize) {
                        for f in &snap.frames {
                            for s in &f.stack {
                                collect_exit_source_uses(s, &mut uses);
                            }
                        }
                    }
                }
                for u in uses {
                    // 排除指令自身刚刚定义的 dst（如 CallHost / CallSelf 的 exit_after 引用返回值）
                    if Some(u) != inst.dst && is_tagged(u) {
                        cur.insert(u);
                    }
                }
            }
            for &(p, _) in &func.blocks[bi].params {
                cur.remove(&p);
            }

            if cur != live_in[bi] || out_set != live_out[bi] {
                live_in[bi] = cur;
                live_out[bi] = out_set;
                changed = true;
            }
        }
    }

    // 反向遍历每个可达块，填充每条 safepoint 指令的 `live_roots`
    for &bi in &rpo {
        let mut cur = live_out[bi].clone();
        for inst in func.blocks[bi].insts.iter_mut().rev() {
            if let Some(d) = inst.dst {
                cur.remove(&d);
            }
            let is_sp = matches!(
                inst.op,
                IrOp::CallHost { .. }
                    | IrOp::BuildList { .. }
                    | IrOp::VarRef { .. }
                    | IrOp::VarSet { .. }
                    | IrOp::DirectCons { .. }
                    | IrOp::DirectUnary { .. }
                    | IrOp::DirectBinary { .. }
                    | IrOp::CallSelf { .. }
            );
            if is_sp {
                // safepoint 发生时，既要保活调用之后仍被使用的 tagged 值，也要保活本指令刚传入的参数本身
                let mut roots: SmallVec<[VReg; 8]> = cur.iter().copied().collect();
                let mut own_uses = FxHashSet::default();
                collect_op_uses(&inst.op, &mut own_uses);
                for eid in op_exit_ids(&inst.op) {
                    if let Some(snap) = func.exits.get(eid.0 as usize) {
                        for f in &snap.frames {
                            for s in &f.stack {
                                collect_exit_source_uses(s, &mut own_uses);
                            }
                        }
                    }
                }
                for u in own_uses {
                    // 排除本指令自身返回值（在调用前尚未产生）
                    if Some(u) != inst.dst && is_tagged(u) && !roots.contains(&u) {
                        roots.push(u);
                    }
                }
                roots.sort_by_key(|v| v.0);
                match &mut inst.op {
                    IrOp::CallHost { live_roots, .. }
                    | IrOp::BuildList { live_roots, .. }
                    | IrOp::VarRef { live_roots, .. }
                    | IrOp::VarSet { live_roots, .. }
                    | IrOp::DirectCons { live_roots, .. }
                    | IrOp::DirectUnary { live_roots, .. }
                    | IrOp::DirectBinary { live_roots, .. }
                    | IrOp::CallSelf { live_roots, .. } => {
                        *live_roots = roots;
                    }
                    _ => {}
                }
            }
            let mut uses = FxHashSet::default();
            collect_op_uses(&inst.op, &mut uses);
            for eid in op_exit_ids(&inst.op) {
                if let Some(snap) = func.exits.get(eid.0 as usize) {
                    for f in &snap.frames {
                        for s in &f.stack {
                            collect_exit_source_uses(s, &mut uses);
                        }
                    }
                }
            }
            for u in uses {
                if Some(u) != inst.dst && is_tagged(u) {
                    cur.insert(u);
                }
            }
        }
    }
}
