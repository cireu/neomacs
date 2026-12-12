//! MiniJIT `expand_primitives` Pass：将高层语义原语指令展开为低层快路径或直调原语。
//!
//! 分层原则：
//! - `parser.rs` 只发射高层原语指令（`PrimCons` / `PrimAref` / `PrimLength` / `PrimList1` / `PrimList2`），
//!   不耦合底层堆布局、向量偏移或辅助函数 ABI；
//! - 本 pass 在常量折叠之后统一将高层原语展开：
//!   - `PrimCons`   → `DirectCons`（直接分配 cons，跳过 `ctx.apply` 与 `obarray` 查找，零重入）
//!   - `PrimAref`   → `GuardFixnum` + `UnboxFixnum` + `GuardPlainVector` + `VecLoad`（0-call 向量内联加载，
//!                    若遇字符串/char-table/越界则走 `OSR-Exit` 退回 VM 精确执行）
//!   - `PrimLength` → `DirectUnary(Length)`（直调 `builtin_length_1`，兼容 vector/list/string 全类型且零重入）
//!   - `PrimList1`  → `DirectUnary(Nreverse)`
//!   - `PrimList2`  → `DirectBinary(Nth / Nthcdr / Elt / Setcar / Setcdr / Nconc)`（含并发 GC SATB 写屏障）

use smallvec::SmallVec;

use super::ir::{
    DirectBinaryKind, DirectUnaryKind, IrFunc, IrInst, IrOp, ListPrim1, ListPrim2, ValType,
};

/// 执行 `expand_primitives` pass，返回是否发生了任意展开。
pub(crate) fn run(func: &mut IrFunc) -> bool {
    let rpo = func.reachable_rpo();
    let mut changed = false;

    for bi in rpo {
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());

        for inst in old_insts {
            match inst.op {
                IrOp::PrimCons { car, cdr } => {
                    new_insts.push(IrInst {
                        dst: inst.dst,
                        op: IrOp::DirectCons {
                            car,
                            cdr,
                            live_roots: SmallVec::new(),
                        },
                    });
                    changed = true;
                }
                IrOp::PrimAref { arr, idx, exit } => {
                    // 1. 索引必须是 fixnum（若已在循环中拆箱成 I64，则直接复用，免守卫）
                    let idx_i64 = if func.vreg_type(idx) == ValType::I64 {
                        idx
                    } else {
                        new_insts.push(IrInst {
                            dst: None,
                            op: IrOp::GuardFixnum { val: idx, exit },
                        });
                        let unboxed = func.new_vreg(ValType::I64);
                        new_insts.push(IrInst {
                            dst: Some(unboxed),
                            op: IrOp::UnboxFixnum(idx),
                        });
                        unboxed
                    };
                    // 2. 守卫数组为普通 Vector（非 char-table / bool-vector），
                    //    后续 peephole pass 会自动消除同块内重复的 GuardPlainVector
                    new_insts.push(IrInst {
                        dst: None,
                        op: IrOp::GuardPlainVector { val: arr, exit },
                    });
                    // 3. 无符号边界检查 + 直接从 #[repr(C)] VectorObj 缓冲区加载元素
                    new_insts.push(IrInst {
                        dst: inst.dst,
                        op: IrOp::VecLoad {
                            vec: arr,
                            idx: idx_i64,
                            exit,
                        },
                    });
                    changed = true;
                }
                IrOp::PrimLength { seq, .. } => {
                    new_insts.push(IrInst {
                        dst: inst.dst,
                        op: IrOp::DirectUnary {
                            kind: DirectUnaryKind::Length,
                            arg: seq,
                            live_roots: SmallVec::new(),
                        },
                    });
                    changed = true;
                }
                IrOp::PrimList1 { kind, arg } => {
                    let dk = match kind {
                        ListPrim1::Nreverse => DirectUnaryKind::Nreverse,
                    };
                    new_insts.push(IrInst {
                        dst: inst.dst,
                        op: IrOp::DirectUnary {
                            kind: dk,
                            arg,
                            live_roots: SmallVec::new(),
                        },
                    });
                    changed = true;
                }
                IrOp::PrimList2 { kind, a, b } => {
                    let dk = match kind {
                        ListPrim2::Nth => DirectBinaryKind::Nth,
                        ListPrim2::Nthcdr => DirectBinaryKind::Nthcdr,
                        ListPrim2::Elt => DirectBinaryKind::Elt,
                        ListPrim2::Setcar => DirectBinaryKind::Setcar,
                        ListPrim2::Setcdr => DirectBinaryKind::Setcdr,
                        ListPrim2::Nconc => DirectBinaryKind::Nconc,
                    };
                    new_insts.push(IrInst {
                        dst: inst.dst,
                        op: IrOp::DirectBinary {
                            kind: dk,
                            a,
                            b,
                            live_roots: SmallVec::new(),
                        },
                    });
                    changed = true;
                }
                _ => new_insts.push(inst),
            }
        }

        func.blocks[bi].insts = new_insts;
    }

    changed
}
