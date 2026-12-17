//! 基于 `dynasm-rs` 的 x86-64 模板式 Baseline JIT 机器码发射器。
//!
//! 寄存器约定（同时兼容 SysV64 Linux/macOS 与 Win64 Windows）：
//! - `rbx`（callee-saved）：`frame_ptr: *mut BaselineFrame`
//! - `r12`（callee-saved）：`ctx_ptr: *mut Context`
//! - `r13`（callee-saved）：`sp_ptr: *mut u64`（直接指向 `&mut ctx.bc_buf[len]`）
//! - `r14`（callee-saved）：`consts_ptr: *const u64`（`bc.constants().as_ptr()`）
//! - `r15`（callee-saved）：`bc_buf_ptr: *mut u64`（`ctx.bc_buf.as_mut_ptr()`）
//! - `rax/rcx/rdx/r8/r9/r10/r11`：caller-saved 临时寄存器。
//!
//! 栈对齐约定：
//! - 进入函数时 `rsp % 16 == 8`；
//! - Win64 压栈 8 个寄存器（`rbp/rbx/r12..r15/rsi/rdi`）再 `sub rsp, 40`（32B shadow space + 8B 对齐）；
//! - SysV64 压栈 6 个寄存器（`rbp/rbx/r12..r15`）再 `sub rsp, 8`（8B 对齐）；
//! - 因此每次 `call rax` 时 `rsp % 16 == 0` 严格成立。
//!
//! 零不可控 OSR 契约：
//! - 每条字节码指令 1:1 发射固定模板：高频路径内联机器码，低频/慢路径原位调用 `helpers::bj_*`
//!   后继续执行下一条指令，绝不产生不可控 OSR-Exit。

use dynasm::dynasm;
use dynasmrt::{AssemblyOffset, DynamicLabel, DynasmApi, DynasmLabelApi};
use neovm_valloc::{JitCodeAllocation, JitCodeHeap};
use neovm_value::tagged::header::{ConsCell, LispValueVec, VecLikeHeader, VecLikeType, VectorObj};
use neovm_value::tagged::value::{
    FIXNUM_CHECK_MASK, FIXNUM_CHECK_VALUE, FIXNUM_SHIFT, TAG_CONS, TAG_FLOAT, TAG_MASK,
    TAG_STRING, TAG_SYMBOL, TAG_VECLIKE,
};

use crate::emacs_core::bytecode::Op;

use super::helpers::{
    ArithOpKind, BaselineFrame, HandlerPushKind, Prim1Kind, Prim2Kind, Prim3Kind, SaveOpKind,
    bj_apply, bj_arith, bj_call, bj_call_builtin, bj_call_builtin_sym, bj_car_cdr_wrong_type,
    bj_concat, bj_cons, bj_handle_flow, bj_list, bj_make_closure, bj_poll_quit, bj_pop_handler,
    bj_prim1, bj_prim2, bj_prim3, bj_push_handler, bj_save_op, bj_switch, bj_throw, bj_trap_const,
    bj_unbind, bj_unwind_protect_pop, bj_var_bind, bj_var_ref, bj_var_set,
};

/// 模板 JIT 编译产物（由 `neovm-valloc` 16 KiB Bitfit 代码页紧凑托管，Drop 时自动安全回收）。
pub(crate) struct CompiledBaseline {
    /// `neovm-valloc` `JitCodeHeap` 分配句柄（Drop 时释放回代码堆供复用或 decommit）。
    pub(crate) code: JitCodeAllocation,
    /// 原始机器码字节长度（用于遥测统计）。
    pub(crate) code_len: usize,
    /// 入口偏移。
    pub(crate) entry: AssemblyOffset,
    /// 每条字节码 `pc` 对应的原生机器码绝对地址表。
    pub(crate) pc_addrs: Vec<usize>,
    /// 本函数是否包含 `PushConditionCase` / `PushConditionCaseRaw` / `PushCatch`。
    pub(crate) has_handlers: bool,
}

impl Drop for CompiledBaseline {
    fn drop(&mut self) {
        // `BaselineUnit` 由 `Rc<BaselineUnit>` 持有，每次进入机器码外层 Rust 帧都持有强引用；
        // 因此 `Drop` 触发时 100% 证明栈上与缓存均无活跃引用，可直接归还 `JitCodeHeap`。
        JitCodeHeap::global().free_code_immediate(self.code);
    }
}

/// 生成 `BaselineFrame` 各字段编译期字节偏移常量，杜绝手写偏移。
const OFF_CTX: i32 = core::mem::offset_of!(BaselineFrame, ctx) as i32;
const OFF_BC_BUF_PTR: i32 = core::mem::offset_of!(BaselineFrame, bc_buf_ptr) as i32;
const OFF_SP_IDX: i32 = core::mem::offset_of!(BaselineFrame, sp_idx) as i32;
const OFF_FRAME_BASE: i32 = core::mem::offset_of!(BaselineFrame, frame_base) as i32;
const OFF_CONSTS_PTR: i32 = core::mem::offset_of!(BaselineFrame, consts_ptr) as i32;
const OFF_RESULT_BITS: i32 = core::mem::offset_of!(BaselineFrame, result_bits) as i32;
const OFF_QUIT_COUNTER: i32 = core::mem::offset_of!(BaselineFrame, quit_counter) as i32;

/// 辅助：发布 `sp_ptr`（`r13`）为下标写入 `frame.sp_idx`。
#[inline(always)]
fn emit_publish_sp(a: &mut dynasmrt::x64::Assembler) {
    dynasm!(a
        ; .arch x64
        ; mov rax, r13
        ; sub rax, r15
        ; shr rax, 3
        ; mov [rbx + OFF_SP_IDX], rax
    );
}

/// 辅助：从 `frame` 重载最新的 `bc_buf_ptr`（`r15`）和 `sp_ptr`（`r13`）。
#[inline(always)]
fn emit_reload_sp(a: &mut dynasmrt::x64::Assembler) {
    dynasm!(a
        ; .arch x64
        ; mov r15, [rbx + OFF_BC_BUF_PTR]
        ; mov r13, [rbx + OFF_SP_IDX]
        ; lea r13, [r15 + r13 * 8]
    );
}

/// 辅助：按平台 ABI（Win64 / SysV64）调用 1 参 helper `fn(frame)`。
#[inline(always)]
fn emit_raw_call_0(a: &mut dynasmrt::x64::Assembler, fn_addr: usize) {
    #[cfg(windows)]
    dynasm!(a
        ; .arch x64
        ; mov rcx, rbx
        ; mov rax, QWORD fn_addr as i64
        ; call rax
    );
    #[cfg(not(windows))]
    dynasm!(a
        ; .arch x64
        ; mov rdi, rbx
        ; mov rax, QWORD fn_addr as i64
        ; call rax
    );
}

/// 辅助：按平台 ABI 调用 2 参 helper `fn(frame, arg1)`。
#[inline(always)]
fn emit_raw_call_1(a: &mut dynasmrt::x64::Assembler, fn_addr: usize, arg1: u64) {
    #[cfg(windows)]
    dynasm!(a
        ; .arch x64
        ; mov rcx, rbx
        ; mov rdx, QWORD arg1 as i64
        ; mov rax, QWORD fn_addr as i64
        ; call rax
    );
    #[cfg(not(windows))]
    dynasm!(a
        ; .arch x64
        ; mov rdi, rbx
        ; mov rsi, QWORD arg1 as i64
        ; mov rax, QWORD fn_addr as i64
        ; call rax
    );
}

/// 辅助：按平台 ABI 调用 3 参 helper `fn(frame, arg1, arg2)`。
#[inline(always)]
fn emit_raw_call_2(a: &mut dynasmrt::x64::Assembler, fn_addr: usize, arg1: u64, arg2: u64) {
    #[cfg(windows)]
    dynasm!(a
        ; .arch x64
        ; mov rcx, rbx
        ; mov rdx, QWORD arg1 as i64
        ; mov r8, QWORD arg2 as i64
        ; mov rax, QWORD fn_addr as i64
        ; call rax
    );
    #[cfg(not(windows))]
    dynasm!(a
        ; .arch x64
        ; mov rdi, rbx
        ; mov rsi, QWORD arg1 as i64
        ; mov rdx, QWORD arg2 as i64
        ; mov rax, QWORD fn_addr as i64
        ; call rax
    );
}

/// 完整调用序列：publish `sp` → 调用 1 参 helper → 检查 `STATUS_FLOW` → reload `sp`。
#[inline(always)]
fn emit_helper_0(
    a: &mut dynasmrt::x64::Assembler,
    fn_addr: usize,
    flow_label: DynamicLabel,
    can_signal: bool,
) {
    emit_publish_sp(a);
    emit_raw_call_0(a, fn_addr);
    if can_signal {
        dynasm!(a
            ; .arch x64
            ; test rax, rax
            ; jnz =>flow_label
        );
    }
    emit_reload_sp(a);
}

/// 完整调用序列：publish `sp` → 调用 2 参 helper → 检查 `STATUS_FLOW` → reload `sp`。
#[inline(always)]
fn emit_helper_1(
    a: &mut dynasmrt::x64::Assembler,
    fn_addr: usize,
    arg1: u64,
    flow_label: DynamicLabel,
    can_signal: bool,
) {
    emit_publish_sp(a);
    emit_raw_call_1(a, fn_addr, arg1);
    if can_signal {
        dynasm!(a
            ; .arch x64
            ; test rax, rax
            ; jnz =>flow_label
        );
    }
    emit_reload_sp(a);
}

/// 完整调用序列：publish `sp` → 调用 3 参 helper → 检查 `STATUS_FLOW` → reload `sp`。
#[inline(always)]
fn emit_helper_2(
    a: &mut dynasmrt::x64::Assembler,
    fn_addr: usize,
    arg1: u64,
    arg2: u64,
    flow_label: DynamicLabel,
    can_signal: bool,
) {
    emit_publish_sp(a);
    emit_raw_call_2(a, fn_addr, arg1, arg2);
    if can_signal {
        dynasm!(a
            ; .arch x64
            ; test rax, rax
            ; jnz =>flow_label
        );
    }
    emit_reload_sp(a);
}

/// 发射二元 fixnum 数值比较模板（`Eqlsign`/`Lss`/`Leq`/`Gtr`/`Geq`）：
/// 两个操作数均为 fixnum 时直接按有符号 64 位比较（tagged 编码保序），否则原位走 `bj_arith`。
fn emit_fixnum_cmp(
    a: &mut dynasmrt::x64::Assembler,
    cc: ArithOpKind,
    pc: usize,
    flow_label: DynamicLabel,
) {
    dynasm!(a
        ; .arch x64
        ; mov rax, [r13 - 16]
        ; mov rcx, [r13 - 8]
        ; mov rdx, rax
        ; xor rdx, FIXNUM_CHECK_VALUE as i32
        ; mov r8, rcx
        ; xor r8, FIXNUM_CHECK_VALUE as i32
        ; or rdx, r8
        ; test rdx, FIXNUM_CHECK_MASK as i32
        ; jnz >slow
        ; xor edx, edx
        ; cmp rax, rcx
    );
    match cc {
        ArithOpKind::Eqlsign => dynasm!(a ; .arch x64 ; sete dl),
        ArithOpKind::Lss => dynasm!(a ; .arch x64 ; setl dl),
        ArithOpKind::Leq => dynasm!(a ; .arch x64 ; setle dl),
        ArithOpKind::Gtr => dynasm!(a ; .arch x64 ; setg dl),
        ArithOpKind::Geq => dynasm!(a ; .arch x64 ; setge dl),
        _ => unreachable!(),
    }
    dynasm!(a
        ; .arch x64
        ; shl rdx, 3
        ; mov [r13 - 16], rdx
        ; sub r13, 8
        ; jmp >done
        ; slow:
    );
    emit_helper_2(a, bj_arith as *const () as usize, cc as u64, pc as u64, flow_label, true);
    dynasm!(a
        ; .arch x64
        ; done:
    );
}

/// 发射单操作数位标签谓词快路径（`Null`/`Not`/`Consp`/`Stringp`）——无分支。
fn emit_tag_pred_eq(a: &mut dynasmrt::x64::Assembler, mask: i32, expected: i32) {
    dynasm!(a
        ; .arch x64
        ; mov rax, [r13 - 8]
        ; and eax, mask
        ; xor ecx, ecx
        ; cmp eax, expected
        ; sete cl
        ; shl rcx, 3
        ; mov [r13 - 8], rcx
    );
}

/// 将已验证字节码指令流 1:1 线性编译为 x86-64 模板机器码。
pub(crate) fn compile_x64(ops: &[Op]) -> Result<CompiledBaseline, &'static str> {
    if ops.is_empty() {
        return Err("empty_ops");
    }

    let mut asm = dynasmrt::x64::Assembler::new().map_err(|_| "asm_init")?;
    let a = &mut asm;
    let entry = a.offset();

    // 预分配每条指令的动态跳转标签，以及共享的异常分发与尾声标签
    let pc_labels: Vec<DynamicLabel> = (0..ops.len()).map(|_| a.new_dynamic_label()).collect();
    let flow_label = a.new_dynamic_label();
    let epilogue_label = a.new_dynamic_label();

    let has_handlers = ops.iter().any(|op| {
        matches!(
            op,
            Op::PushConditionCase(_) | Op::PushConditionCaseRaw(_) | Op::PushCatch(_)
        )
    });

    // 堆对象固定偏移（编译期确定，零运行时探测）
    let car_off_minus_tag = (ConsCell::CAR_OFFSET as i32) - (TAG_CONS as i32);
    let cdr_off_minus_tag = (ConsCell::CDR_OFFSET as i32) - (TAG_CONS as i32);
    let vec_data_off = core::mem::offset_of!(VectorObj, data);
    let vec_ptr_off = (vec_data_off + LispValueVec::PTR_OFFSET) as i32;
    let vec_len_off = (vec_data_off + LispValueVec::LEN_OFFSET) as i32;
    let veclike_type_off = core::mem::offset_of!(VecLikeHeader, type_tag) as i32;
    let vec_type_u8 = VecLikeType::Vector as u8 as i8;
    let (char_table_tag, bool_vector_tag, char_table_min_len) =
        neovm_text::emacs_core::chartable::inline_vector_tag_shape();

    // --- 函数序言（保存 callee-saved 寄存器 + 建立 16 字节对齐栈帧 + 加载热寄存器） ---
    #[cfg(windows)]
    dynasm!(a
        ; .arch x64
        ; push rbp
        ; mov rbp, rsp
        ; push rbx
        ; push r12
        ; push r13
        ; push r14
        ; push r15
        ; push rsi
        ; push rdi
        ; sub rsp, 40
        ; mov rbx, rcx
    );
    #[cfg(not(windows))]
    dynasm!(a
        ; .arch x64
        ; push rbp
        ; mov rbp, rsp
        ; push rbx
        ; push r12
        ; push r13
        ; push r14
        ; push r15
        ; sub rsp, 8
        ; mov rbx, rdi
    );

    // 从 BaselineFrame 加载常驻寄存器：ctx(r12), consts(r14), bc_buf_ptr(r15), sp_ptr(r13)
    dynasm!(a
        ; .arch x64
        ; mov r12, [rbx + OFF_CTX]
        ; mov r14, [rbx + OFF_CONSTS_PTR]
        ; mov r15, [rbx + OFF_BC_BUF_PTR]
        ; mov r13, [rbx + OFF_SP_IDX]
        ; lea r13, [r15 + r13 * 8]
    );

    let mut pc_offsets: Vec<AssemblyOffset> = Vec::with_capacity(ops.len());

    // --- 逐条字节码 1:1 发射模板（全枚举穷尽匹配，禁止兜底分支） ---
    for (pc, op) in ops.iter().enumerate() {
        let lbl = pc_labels[pc];
        dynasm!(a
            ; .arch x64
            ; =>lbl
        );
        pc_offsets.push(a.offset());

        match *op {
            // ================= 常量与操作数栈 =================
            Op::Constant(idx) => {
                let off = (idx as i32) * 8;
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r14 + off]
                    ; mov [r13], rax
                    ; add r13, 8
                );
            }
            Op::TrapOutOfRangeConstant(idx) => {
                emit_helper_1(a, bj_trap_const as *const () as usize, idx as u64, flow_label, true);
            }
            Op::Nil => {
                dynasm!(a
                    ; .arch x64
                    ; mov QWORD [r13], 0
                    ; add r13, 8
                );
            }
            Op::True => {
                dynasm!(a
                    ; .arch x64
                    ; mov QWORD [r13], 8
                    ; add r13, 8
                );
            }
            Op::Pop => {
                dynasm!(a
                    ; .arch x64
                    ; sub r13, 8
                );
            }
            Op::Dup => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; mov [r13], rax
                    ; add r13, 8
                );
            }
            Op::StackRef(n) => {
                let off = -((n as i32 + 1) * 8);
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 + off]
                    ; mov [r13], rax
                    ; add r13, 8
                );
            }
            Op::StackSet(n) => {
                if n == 0 {
                    dynasm!(a
                        ; .arch x64
                        ; sub r13, 8
                    );
                } else {
                    let off = -(n as i32 * 8);
                    dynasm!(a
                        ; .arch x64
                        ; sub r13, 8
                        ; mov rax, [r13]
                        ; mov [r13 + off], rax
                    );
                }
            }
            Op::DiscardN(raw) => {
                let preserve_tos = (raw & 0x80) != 0;
                let n = (raw & 0x7F) as i32;
                if n > 0 {
                    let bytes = n * 8;
                    if preserve_tos {
                        dynasm!(a
                            ; .arch x64
                            ; mov rax, [r13 - 8]
                            ; sub r13, bytes
                            ; mov [r13 - 8], rax
                        );
                    } else {
                        dynasm!(a
                            ; .arch x64
                            ; sub r13, bytes
                        );
                    }
                }
            }

            // ================= 动态变量读写与绑定 =================
            Op::VarRef(idx) => {
                emit_helper_1(a, bj_var_ref as *const () as usize, idx as u64, flow_label, true);
            }
            Op::VarSet(idx) => {
                emit_helper_1(a, bj_var_set as *const () as usize, idx as u64, flow_label, true);
            }
            Op::VarBind(idx) => {
                emit_helper_1(a, bj_var_bind as *const () as usize, idx as u64, flow_label, true);
            }
            Op::Unbind(n) => {
                if n > 0 {
                    emit_helper_1(a, bj_unbind as *const () as usize, n as u64, flow_label, true);
                }
            }

            // ================= 函数调用与原语直调 =================
            Op::Call(n) => {
                emit_helper_1(a, bj_call as *const () as usize, n as u64, flow_label, true);
            }
            Op::Apply(n) => {
                emit_helper_1(a, bj_apply as *const () as usize, n as u64, flow_label, true);
            }
            Op::CallBuiltin(const_idx, n) => {
                emit_helper_2(
                    a,
                    bj_call_builtin as *const () as usize,
                    const_idx as u64,
                    n as u64,
                    flow_label,
                    true,
                );
            }
            Op::CallBuiltinSym(sym, n) => {
                emit_helper_2(
                    a,
                    bj_call_builtin_sym as *const () as usize,
                    sym.to_raw() as u64,
                    n as u64,
                    flow_label,
                    true,
                );
            }

            // ================= 控制流（回边含 256 步 quit/GC 轮询） =================
            Op::Goto(addr) => {
                let target = addr as usize;
                if target >= pc_labels.len() {
                    return Err("bad_jump_target");
                }
                let tgt = pc_labels[target];
                if target <= pc {
                    dynasm!(a
                        ; .arch x64
                        ; inc BYTE [rbx + OFF_QUIT_COUNTER]
                        ; jnz =>tgt
                    );
                    emit_helper_0(a, bj_poll_quit as *const () as usize, flow_label, true);
                }
                dynasm!(a
                    ; .arch x64
                    ; jmp =>tgt
                );
            }
            Op::GotoIfNil(addr) => {
                let target = addr as usize;
                if target >= pc_labels.len() {
                    return Err("bad_jump_target");
                }
                let tgt = pc_labels[target];
                if target <= pc {
                    dynasm!(a
                        ; .arch x64
                        ; sub r13, 8
                        ; mov rax, [r13]
                        ; test rax, rax
                        ; jnz >fall
                        ; inc BYTE [rbx + OFF_QUIT_COUNTER]
                        ; jnz =>tgt
                    );
                    emit_helper_0(a, bj_poll_quit as *const () as usize, flow_label, true);
                    dynasm!(a
                        ; .arch x64
                        ; jmp =>tgt
                        ; fall:
                    );
                } else {
                    dynasm!(a
                        ; .arch x64
                        ; sub r13, 8
                        ; mov rax, [r13]
                        ; test rax, rax
                        ; jz =>tgt
                    );
                }
            }
            Op::GotoIfNotNil(addr) => {
                let target = addr as usize;
                if target >= pc_labels.len() {
                    return Err("bad_jump_target");
                }
                let tgt = pc_labels[target];
                if target <= pc {
                    dynasm!(a
                        ; .arch x64
                        ; sub r13, 8
                        ; mov rax, [r13]
                        ; test rax, rax
                        ; jz >fall
                        ; inc BYTE [rbx + OFF_QUIT_COUNTER]
                        ; jnz =>tgt
                    );
                    emit_helper_0(a, bj_poll_quit as *const () as usize, flow_label, true);
                    dynasm!(a
                        ; .arch x64
                        ; jmp =>tgt
                        ; fall:
                    );
                } else {
                    dynasm!(a
                        ; .arch x64
                        ; sub r13, 8
                        ; mov rax, [r13]
                        ; test rax, rax
                        ; jnz =>tgt
                    );
                }
            }
            Op::GotoIfNilElsePop(addr) => {
                let target = addr as usize;
                if target >= pc_labels.len() {
                    return Err("bad_jump_target");
                }
                let tgt = pc_labels[target];
                if target <= pc {
                    dynasm!(a
                        ; .arch x64
                        ; mov rax, [r13 - 8]
                        ; test rax, rax
                        ; jnz >pop_fall
                        ; inc BYTE [rbx + OFF_QUIT_COUNTER]
                        ; jnz =>tgt
                    );
                    emit_helper_0(a, bj_poll_quit as *const () as usize, flow_label, true);
                    dynasm!(a
                        ; .arch x64
                        ; jmp =>tgt
                        ; pop_fall:
                        ; sub r13, 8
                    );
                } else {
                    dynasm!(a
                        ; .arch x64
                        ; mov rax, [r13 - 8]
                        ; test rax, rax
                        ; jz =>tgt
                        ; sub r13, 8
                    );
                }
            }
            Op::GotoIfNotNilElsePop(addr) => {
                let target = addr as usize;
                if target >= pc_labels.len() {
                    return Err("bad_jump_target");
                }
                let tgt = pc_labels[target];
                if target <= pc {
                    dynasm!(a
                        ; .arch x64
                        ; mov rax, [r13 - 8]
                        ; test rax, rax
                        ; jz >pop_fall
                        ; inc BYTE [rbx + OFF_QUIT_COUNTER]
                        ; jnz =>tgt
                    );
                    emit_helper_0(a, bj_poll_quit as *const () as usize, flow_label, true);
                    dynasm!(a
                        ; .arch x64
                        ; jmp =>tgt
                        ; pop_fall:
                        ; sub r13, 8
                    );
                } else {
                    dynasm!(a
                        ; .arch x64
                        ; mov rax, [r13 - 8]
                        ; test rax, rax
                        ; jnz =>tgt
                        ; sub r13, 8
                    );
                }
            }
            Op::Switch => {
                emit_publish_sp(a);
                emit_raw_call_1(a, bj_switch as *const () as usize, (pc + 1) as u64);
                dynasm!(a
                    ; .arch x64
                    ; cmp rax, 1
                    ; je =>flow_label
                );
                emit_reload_sp(a);
                dynasm!(a
                    ; .arch x64
                    ; test rax, rax
                    ; jz >fall
                    ; jmp rax
                    ; fall:
                );
            }
            Op::Return => {
                dynasm!(a
                    ; .arch x64
                    ; mov rcx, [rbx + OFF_FRAME_BASE]
                    ; lea rcx, [r15 + rcx * 8]
                    ; xor eax, eax
                    ; cmp r13, rcx
                    ; jbe >ret_empty
                    ; sub r13, 8
                    ; mov rax, [r13]
                    ; ret_empty:
                    ; mov [rbx + OFF_RESULT_BITS], rax
                    ; xor eax, eax
                    ; jmp =>epilogue_label
                );
            }

            // ================= 算术（fixnum 快路径 + 原位慢路径，零 OSR） =================
            Op::Add => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 16]
                    ; mov rcx, [r13 - 8]
                    ; mov rdx, rax
                    ; xor rdx, FIXNUM_CHECK_VALUE as i32
                    ; mov r8, rcx
                    ; xor r8, FIXNUM_CHECK_VALUE as i32
                    ; or rdx, r8
                    ; test rdx, FIXNUM_CHECK_MASK as i32
                    ; jnz >slow
                    ; sub rcx, FIXNUM_CHECK_VALUE as i32
                    ; add rax, rcx
                    ; jo >slow
                    ; mov [r13 - 16], rax
                    ; sub r13, 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_2(
                    a,
                    bj_arith as *const () as usize,
                    ArithOpKind::Add as u64,
                    pc as u64,
                    flow_label,
                    true,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Sub => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 16]
                    ; mov rcx, [r13 - 8]
                    ; mov rdx, rax
                    ; xor rdx, FIXNUM_CHECK_VALUE as i32
                    ; mov r8, rcx
                    ; xor r8, FIXNUM_CHECK_VALUE as i32
                    ; or rdx, r8
                    ; test rdx, FIXNUM_CHECK_MASK as i32
                    ; jnz >slow
                    ; sub rcx, FIXNUM_CHECK_VALUE as i32
                    ; sub rax, rcx
                    ; jo >slow
                    ; mov [r13 - 16], rax
                    ; sub r13, 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_2(
                    a,
                    bj_arith as *const () as usize,
                    ArithOpKind::Sub as u64,
                    pc as u64,
                    flow_label,
                    true,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Mul => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 16]
                    ; mov rcx, [r13 - 8]
                    ; mov rdx, rax
                    ; xor rdx, FIXNUM_CHECK_VALUE as i32
                    ; mov r8, rcx
                    ; xor r8, FIXNUM_CHECK_VALUE as i32
                    ; or rdx, r8
                    ; test rdx, FIXNUM_CHECK_MASK as i32
                    ; jnz >slow
                    ; sar rax, FIXNUM_SHIFT as i8
                    ; sar rcx, FIXNUM_SHIFT as i8
                    ; imul rax, rcx
                    ; jo >slow
                    ; mov rdx, rax
                    ; shl rdx, FIXNUM_SHIFT as i8
                    ; sar rdx, FIXNUM_SHIFT as i8
                    ; cmp rax, rdx
                    ; jne >slow
                    ; shl rax, FIXNUM_SHIFT as i8
                    ; or rax, FIXNUM_CHECK_VALUE as i32
                    ; mov [r13 - 16], rax
                    ; sub r13, 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_2(
                    a,
                    bj_arith as *const () as usize,
                    ArithOpKind::Mul as u64,
                    pc as u64,
                    flow_label,
                    true,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Div => {
                emit_helper_2(
                    a,
                    bj_arith as *const () as usize,
                    ArithOpKind::Div as u64,
                    pc as u64,
                    flow_label,
                    true,
                );
            }
            Op::Rem => {
                emit_helper_2(
                    a,
                    bj_arith as *const () as usize,
                    ArithOpKind::Rem as u64,
                    pc as u64,
                    flow_label,
                    true,
                );
            }
            Op::Add1 => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; mov edx, eax
                    ; and edx, FIXNUM_CHECK_MASK as i32
                    ; cmp edx, FIXNUM_CHECK_VALUE as i32
                    ; jne >slow
                    ; add rax, 4
                    ; jo >slow
                    ; mov [r13 - 8], rax
                    ; jmp >done
                    ; slow:
                );
                emit_helper_2(
                    a,
                    bj_arith as *const () as usize,
                    ArithOpKind::Add1 as u64,
                    pc as u64,
                    flow_label,
                    true,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Sub1 => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; mov edx, eax
                    ; and edx, FIXNUM_CHECK_MASK as i32
                    ; cmp edx, FIXNUM_CHECK_VALUE as i32
                    ; jne >slow
                    ; sub rax, 4
                    ; jo >slow
                    ; mov [r13 - 8], rax
                    ; jmp >done
                    ; slow:
                );
                emit_helper_2(
                    a,
                    bj_arith as *const () as usize,
                    ArithOpKind::Sub1 as u64,
                    pc as u64,
                    flow_label,
                    true,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Negate => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; mov edx, eax
                    ; and edx, FIXNUM_CHECK_MASK as i32
                    ; cmp edx, FIXNUM_CHECK_VALUE as i32
                    ; jne >slow
                    ; sub rax, FIXNUM_CHECK_VALUE as i32
                    ; neg rax
                    ; jo >slow
                    ; or rax, FIXNUM_CHECK_VALUE as i32
                    ; mov [r13 - 8], rax
                    ; jmp >done
                    ; slow:
                );
                emit_helper_2(
                    a,
                    bj_arith as *const () as usize,
                    ArithOpKind::Negate as u64,
                    pc as u64,
                    flow_label,
                    true,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }

            // ================= 数值比较与极值 =================
            Op::Eqlsign => emit_fixnum_cmp(a, ArithOpKind::Eqlsign, pc, flow_label),
            Op::Gtr => emit_fixnum_cmp(a, ArithOpKind::Gtr, pc, flow_label),
            Op::Lss => emit_fixnum_cmp(a, ArithOpKind::Lss, pc, flow_label),
            Op::Leq => emit_fixnum_cmp(a, ArithOpKind::Leq, pc, flow_label),
            Op::Geq => emit_fixnum_cmp(a, ArithOpKind::Geq, pc, flow_label),
            Op::Max => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 16]
                    ; mov rcx, [r13 - 8]
                    ; mov rdx, rax
                    ; xor rdx, FIXNUM_CHECK_VALUE as i32
                    ; mov r8, rcx
                    ; xor r8, FIXNUM_CHECK_VALUE as i32
                    ; or rdx, r8
                    ; test rdx, FIXNUM_CHECK_MASK as i32
                    ; jnz >slow
                    ; cmp rax, rcx
                    ; cmovl rax, rcx
                    ; mov [r13 - 16], rax
                    ; sub r13, 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_2(
                    a,
                    bj_arith as *const () as usize,
                    ArithOpKind::Max as u64,
                    pc as u64,
                    flow_label,
                    true,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Min => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 16]
                    ; mov rcx, [r13 - 8]
                    ; mov rdx, rax
                    ; xor rdx, FIXNUM_CHECK_VALUE as i32
                    ; mov r8, rcx
                    ; xor r8, FIXNUM_CHECK_VALUE as i32
                    ; or rdx, r8
                    ; test rdx, FIXNUM_CHECK_MASK as i32
                    ; jnz >slow
                    ; cmp rax, rcx
                    ; cmovg rax, rcx
                    ; mov [r13 - 16], rax
                    ; sub r13, 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_2(
                    a,
                    bj_arith as *const () as usize,
                    ArithOpKind::Min as u64,
                    pc as u64,
                    flow_label,
                    true,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }

            // ================= 列表原语（Car/Cdr/CarSafe/CdrSafe 全内联，零 OSR） =================
            Op::Car => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; mov ecx, eax
                    ; and ecx, TAG_MASK as i32
                    ; cmp ecx, TAG_CONS as i32
                    ; jne >not_cons
                    ; mov rax, [rax + car_off_minus_tag]
                    ; mov [r13 - 8], rax
                    ; jmp >done
                    ; not_cons:
                    ; test rax, rax
                    ; jz >done
                );
                emit_helper_0(a, bj_car_cdr_wrong_type as *const () as usize, flow_label, true);
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Cdr => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; mov ecx, eax
                    ; and ecx, TAG_MASK as i32
                    ; cmp ecx, TAG_CONS as i32
                    ; jne >not_cons
                    ; mov rax, [rax + cdr_off_minus_tag]
                    ; mov [r13 - 8], rax
                    ; jmp >done
                    ; not_cons:
                    ; test rax, rax
                    ; jz >done
                );
                emit_helper_0(a, bj_car_cdr_wrong_type as *const () as usize, flow_label, true);
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::CarSafe => {
                // 永不报错、永不 OSR：is_cons(x) ? x.car : nil
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; mov ecx, eax
                    ; and ecx, TAG_MASK as i32
                    ; cmp ecx, TAG_CONS as i32
                    ; jne >not_cons
                    ; mov rax, [rax + car_off_minus_tag]
                    ; jmp >done
                    ; not_cons:
                    ; xor eax, eax
                    ; done:
                    ; mov [r13 - 8], rax
                );
            }
            Op::CdrSafe => {
                // 永不报错、永不 OSR：is_cons(x) ? x.cdr : nil
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; mov ecx, eax
                    ; and ecx, TAG_MASK as i32
                    ; cmp ecx, TAG_CONS as i32
                    ; jne >not_cons
                    ; mov rax, [rax + cdr_off_minus_tag]
                    ; jmp >done
                    ; not_cons:
                    ; xor eax, eax
                    ; done:
                    ; mov [r13 - 8], rax
                );
            }
            Op::Cons => {
                emit_helper_0(a, bj_cons as *const () as usize, flow_label, false);
            }
            Op::List(n) => {
                if n == 0 {
                    dynasm!(a
                        ; .arch x64
                        ; mov QWORD [r13], 0
                        ; add r13, 8
                    );
                } else {
                    emit_helper_1(a, bj_list as *const () as usize, n as u64, flow_label, false);
                }
            }
            Op::Length => {
                emit_helper_1(
                    a,
                    bj_prim1 as *const () as usize,
                    Prim1Kind::Length as u64,
                    flow_label,
                    true,
                );
            }
            Op::Nth => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Nth as u64,
                    flow_label,
                    true,
                );
            }
            Op::Nthcdr => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Nthcdr as u64,
                    flow_label,
                    true,
                );
            }
            Op::Setcar => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Setcar as u64,
                    flow_label,
                    true,
                );
            }
            Op::Setcdr => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Setcdr as u64,
                    flow_label,
                    true,
                );
            }
            Op::Elt => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Elt as u64,
                    flow_label,
                    true,
                );
            }
            Op::Nconc => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Nconc as u64,
                    flow_label,
                    true,
                );
            }
            Op::Nreverse => {
                emit_helper_1(
                    a,
                    bj_prim1 as *const () as usize,
                    Prim1Kind::Nreverse as u64,
                    flow_label,
                    true,
                );
            }
            Op::Member => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Member as u64,
                    flow_label,
                    true,
                );
            }
            Op::Memq => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Memq as u64,
                    flow_label,
                    true,
                );
            }
            Op::Assq => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Assq as u64,
                    flow_label,
                    true,
                );
            }

            // ================= 类型谓词与相等性 =================
            Op::Null | Op::Not => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; xor ecx, ecx
                    ; test rax, rax
                    ; sete cl
                    ; shl rcx, 3
                    ; mov [r13 - 8], rcx
                );
            }
            Op::Consp => emit_tag_pred_eq(a, TAG_MASK as i32, TAG_CONS as i32),
            Op::Stringp => emit_tag_pred_eq(a, TAG_MASK as i32, TAG_STRING as i32),
            Op::Listp => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; test rax, rax
                    ; jz >is_list
                    ; and eax, TAG_MASK as i32
                    ; cmp eax, TAG_CONS as i32
                    ; je >is_list
                    ; mov QWORD [r13 - 8], 0
                    ; jmp >done
                    ; is_list:
                    ; mov QWORD [r13 - 8], 8
                    ; done:
                );
            }
            Op::Symbolp => {
                // 普通符号 (tag==0) 直接返回 T；非 veclike 直接返回 NIL；veclike 走慢路径处理 symbol-with-pos
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; and eax, TAG_MASK as i32
                    ; cmp eax, TAG_SYMBOL as i32
                    ; je >is_sym
                    ; cmp eax, TAG_VECLIKE as i32
                    ; je >slow
                    ; mov QWORD [r13 - 8], 0
                    ; jmp >done
                    ; is_sym:
                    ; mov QWORD [r13 - 8], 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_1(
                    a,
                    bj_prim1 as *const () as usize,
                    Prim1Kind::SymbolpSlow as u64,
                    flow_label,
                    false,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Integerp => {
                // fixnum 直接 T；非 veclike 直接 NIL；veclike 走慢路径判断 Bignum
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; mov ecx, eax
                    ; and ecx, FIXNUM_CHECK_MASK as i32
                    ; cmp ecx, FIXNUM_CHECK_VALUE as i32
                    ; je >is_int
                    ; and eax, TAG_MASK as i32
                    ; cmp eax, TAG_VECLIKE as i32
                    ; je >slow
                    ; mov QWORD [r13 - 8], 0
                    ; jmp >done
                    ; is_int:
                    ; mov QWORD [r13 - 8], 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_1(
                    a,
                    bj_prim1 as *const () as usize,
                    Prim1Kind::IntegerpSlow as u64,
                    flow_label,
                    false,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Numberp => {
                // fixnum 或 float 直接 T；非 veclike 直接 NIL；veclike 走慢路径判断 Bignum
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 8]
                    ; mov ecx, eax
                    ; and ecx, FIXNUM_CHECK_MASK as i32
                    ; cmp ecx, FIXNUM_CHECK_VALUE as i32
                    ; je >is_num
                    ; and eax, TAG_MASK as i32
                    ; cmp eax, TAG_FLOAT as i32
                    ; je >is_num
                    ; cmp eax, TAG_VECLIKE as i32
                    ; je >slow
                    ; mov QWORD [r13 - 8], 0
                    ; jmp >done
                    ; is_num:
                    ; mov QWORD [r13 - 8], 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_1(
                    a,
                    bj_prim1 as *const () as usize,
                    Prim1Kind::NumberpSlow as u64,
                    flow_label,
                    false,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Eq => {
                // 位相等直接 T；两操作数都不是 veclike 则直接 NIL；含 veclike 时慢路径处理 symbols-with-pos
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 16]
                    ; mov rcx, [r13 - 8]
                    ; cmp rax, rcx
                    ; je >is_eq
                    ; and eax, TAG_MASK as i32
                    ; cmp eax, TAG_VECLIKE as i32
                    ; je >slow
                    ; and ecx, TAG_MASK as i32
                    ; cmp ecx, TAG_VECLIKE as i32
                    ; je >slow
                    ; mov QWORD [r13 - 16], 0
                    ; sub r13, 8
                    ; jmp >done
                    ; is_eq:
                    ; mov QWORD [r13 - 16], 8
                    ; sub r13, 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::EqSlow as u64,
                    flow_label,
                    false,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Equal => {
                dynasm!(a
                    ; .arch x64
                    ; mov rax, [r13 - 16]
                    ; mov rcx, [r13 - 8]
                    ; cmp rax, rcx
                    ; jne >slow
                    ; mov QWORD [r13 - 16], 8
                    ; sub r13, 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Equal as u64,
                    flow_label,
                    true,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }

            // ================= 字符串操作 =================
            Op::Concat(n) => {
                emit_helper_1(a, bj_concat as *const () as usize, n as u64, flow_label, true);
            }
            Op::Substring => {
                emit_helper_1(
                    a,
                    bj_prim3 as *const () as usize,
                    Prim3Kind::Substring as u64,
                    flow_label,
                    true,
                );
            }
            Op::StringEqual => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::StringEqual as u64,
                    flow_label,
                    true,
                );
            }
            Op::StringLessp => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::StringLessp as u64,
                    flow_label,
                    true,
                );
            }

            // ================= 向量/数组操作（plain vector 0-call 快路径 + 原位慢路径，零 OSR） =================
            Op::Aref => {
                dynasm!(a
                    ; .arch x64
                    ; mov rcx, [r13 - 8]
                    ; mov edx, ecx
                    ; and edx, FIXNUM_CHECK_MASK as i32
                    ; cmp edx, FIXNUM_CHECK_VALUE as i32
                    ; jne >slow
                    ; mov rax, [r13 - 16]
                    ; mov edx, eax
                    ; and edx, TAG_MASK as i32
                    ; cmp edx, TAG_VECLIKE as i32
                    ; jne >slow
                    ; sub rax, TAG_VECLIKE as i32
                    ; cmp BYTE [rax + veclike_type_off], vec_type_u8
                    ; jne >slow
                    ; mov rdx, [rax + vec_len_off]
                    ; mov r8, [rax + vec_ptr_off]
                    ; cmp rdx, 2
                    ; jb >plain_ok
                    ; mov r9, [r8]
                    ; mov r10, QWORD bool_vector_tag as i64
                    ; cmp r9, r10
                    ; je >slow
                    ; mov r10, QWORD char_table_tag as i64
                    ; cmp r9, r10
                    ; jne >plain_ok
                    ; cmp rdx, char_table_min_len as i32
                    ; jae >slow
                    ; plain_ok:
                    ; sar rcx, FIXNUM_SHIFT as i8
                    ; cmp rcx, rdx
                    ; jae >slow
                    ; mov rax, [r8 + rcx * 8]
                    ; mov [r13 - 16], rax
                    ; sub r13, 8
                    ; jmp >done
                    ; slow:
                );
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::ArefSlow as u64,
                    flow_label,
                    true,
                );
                dynasm!(a
                    ; .arch x64
                    ; done:
                );
            }
            Op::Aset => {
                emit_helper_1(
                    a,
                    bj_prim3 as *const () as usize,
                    Prim3Kind::Aset as u64,
                    flow_label,
                    true,
                );
            }

            // ================= 符号属性与函数槽 =================
            Op::SymbolValue => {
                emit_helper_1(
                    a,
                    bj_prim1 as *const () as usize,
                    Prim1Kind::SymbolValue as u64,
                    flow_label,
                    true,
                );
            }
            Op::SymbolFunction => {
                emit_helper_1(
                    a,
                    bj_prim1 as *const () as usize,
                    Prim1Kind::SymbolFunction as u64,
                    flow_label,
                    true,
                );
            }
            Op::Set => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Set as u64,
                    flow_label,
                    true,
                );
            }
            Op::Fset => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Fset as u64,
                    flow_label,
                    true,
                );
            }
            Op::Get => {
                emit_helper_1(
                    a,
                    bj_prim2 as *const () as usize,
                    Prim2Kind::Get as u64,
                    flow_label,
                    true,
                );
            }
            Op::Put => {
                emit_helper_1(
                    a,
                    bj_prim3 as *const () as usize,
                    Prim3Kind::Put as u64,
                    flow_label,
                    true,
                );
            }

            // ================= 异常处理、catch/throw 与 unwind-protect =================
            Op::PushConditionCase(target) => {
                emit_helper_2(
                    a,
                    bj_push_handler as *const () as usize,
                    HandlerPushKind::ConditionCase as u64,
                    target as u64,
                    flow_label,
                    false,
                );
            }
            Op::PushConditionCaseRaw(target) => {
                emit_helper_2(
                    a,
                    bj_push_handler as *const () as usize,
                    HandlerPushKind::ConditionCaseRaw as u64,
                    target as u64,
                    flow_label,
                    false,
                );
            }
            Op::PushCatch(target) => {
                emit_helper_2(
                    a,
                    bj_push_handler as *const () as usize,
                    HandlerPushKind::Catch as u64,
                    target as u64,
                    flow_label,
                    false,
                );
            }
            Op::PopHandler => {
                emit_helper_0(a, bj_pop_handler as *const () as usize, flow_label, false);
            }
            Op::UnwindProtectPop => {
                emit_helper_0(a, bj_unwind_protect_pop as *const () as usize, flow_label, false);
            }
            Op::Throw => {
                emit_helper_0(a, bj_throw as *const () as usize, flow_label, true);
            }

            // ================= Buffer/Excursion/Restriction/Window 保存 =================
            Op::SaveCurrentBuffer => {
                emit_helper_1(
                    a,
                    bj_save_op as *const () as usize,
                    SaveOpKind::SaveCurrentBuffer as u64,
                    flow_label,
                    false,
                );
            }
            Op::SaveExcursion => {
                emit_helper_1(
                    a,
                    bj_save_op as *const () as usize,
                    SaveOpKind::SaveExcursion as u64,
                    flow_label,
                    false,
                );
            }
            Op::SaveRestriction => {
                emit_helper_1(
                    a,
                    bj_save_op as *const () as usize,
                    SaveOpKind::SaveRestriction as u64,
                    flow_label,
                    false,
                );
            }
            Op::SaveWindowExcursion => {
                emit_helper_1(
                    a,
                    bj_save_op as *const () as usize,
                    SaveOpKind::SaveWindowExcursion as u64,
                    flow_label,
                    true,
                );
            }

            // ================= 闭包构造 =================
            Op::MakeClosure(idx) => {
                emit_helper_1(
                    a,
                    bj_make_closure as *const () as usize,
                    idx as u64,
                    flow_label,
                    false,
                );
            }
        }
    }

    // --- 共享异常/非局部跳转分发尾块 ---
    dynasm!(a
        ; .arch x64
        ; =>flow_label
    );
    if has_handlers {
        // 本帧内含 condition-case/catch：调用 bj_handle_flow 尝试就地捕获并跳转至 handler PC
        emit_raw_call_0(a, bj_handle_flow as *const () as usize);
        dynasm!(a
            ; .arch x64
            ; test rax, rax
            ; jz >uncaught
        );
        emit_reload_sp(a);
        dynasm!(a
            ; .arch x64
            ; jmp rax
            ; uncaught:
            ; mov eax, 1
            ; jmp =>epilogue_label
        );
    } else {
        dynasm!(a
            ; .arch x64
            ; mov eax, 1
        );
    }

    // --- 函数尾声（恢复 callee-saved 寄存器并返回 STATUS_OK=0 / STATUS_FLOW=1） ---
    dynasm!(a
        ; .arch x64
        ; =>epilogue_label
    );
    #[cfg(windows)]
    dynasm!(a
        ; .arch x64
        ; add rsp, 40
        ; pop rdi
        ; pop rsi
        ; pop r15
        ; pop r14
        ; pop r13
        ; pop r12
        ; pop rbx
        ; pop rbp
        ; ret
    );
    #[cfg(not(windows))]
    dynasm!(a
        ; .arch x64
        ; add rsp, 8
        ; pop r15
        ; pop r14
        ; pop r13
        ; pop r12
        ; pop rbx
        ; pop rbp
        ; ret
    );

    let tmp_buf = asm.finalize().map_err(|_| "asm_finalize")?;
    let code_bytes: &[u8] = &tmp_buf;
    let code_len = code_bytes.len();
    // 拷贝至 `neovm-valloc` 统一 `JitCodeHeap`（16 KiB Bitfit 紧凑拼页），随即释放临时 `ExecutableBuffer`。
    let code = JitCodeHeap::global()
        .alloc_and_publish(code_bytes, 16)
        .map_err(|_| "valloc_jit_alloc")?;
    let base_rx = code.rx_ptr.as_ptr() as usize;
    let pc_addrs: Vec<usize> = pc_offsets
        .into_iter()
        .map(|off| base_rx + off.0)
        .collect();

    Ok(CompiledBaseline {
        code,
        code_len,
        entry,
        pc_addrs,
        has_handlers,
    })
}
