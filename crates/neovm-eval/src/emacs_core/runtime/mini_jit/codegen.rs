//! MiniJIT Cranelift 后端降级器。
//!
//! 将优化后的 `IrFunc` 1:1 翻译为 Cranelift IR 并提交到复用的 `JITModule`：
//! - 统一 ABI：`(ctx, args_ptr, nargs, out_val, exit_buf, root_slots) -> status_i64`；
//! - 精确 62 位 fixnum 算术溢出检测：加/减采用 `(r << 2) >> 2 == r`，乘法用 `smul_overflow + 62 位范围检测`；
//! - 每个实际被引用的 `ExitId` 对应一个冷路径退出口基本块，将活值（unboxed `I64` 自动 re-box）写入 `exit_buf` 后返回。

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, FuncRef, InstBuilder, MemFlagsData, Signature, UserFuncName,
    Value as ClVal, types,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, default_libcall_names};
use crate::emacs_core::eval::AttentionMask;
use crate::emacs_core::eval::runtime_projection::{
    CONTEXT_ATTENTION_OFFSET, CONTEXT_SYMBOLS_WITH_POS_ENABLED_OFFSET,
};
use neovm_value::quit::ASYNC_ATTENTION;
use neovm_value::tagged::header::{ConsCell, LispValueVec, VecLikeHeader, VecLikeType, VectorObj};
use neovm_value::tagged::value::{
    FIXNUM_CHECK_MASK, FIXNUM_CHECK_VALUE, FIXNUM_SHIFT, TAG_CONS, TAG_MASK, TAG_VECLIKE,
};
use neovm_value::value::Value;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use super::deps::{
    MiniJitEntryFn, OsrExitDesc, RuntimeExitSlot, RuntimeLogicalFrame, STATUS_OK, STATUS_OSR_TAG,
    STATUS_SIGNAL,
};
use super::ir::{
    ExitId, ExitValueSource, ICmpPred, IrExitSnapshot, IrFunc, IrOp, Terminator, VReg, ValType,
};

/// Cranelift 编译结果。
pub(crate) struct CompiledCode {
    pub(crate) code_ptr: MiniJitEntryFn,
    pub(crate) exits: Vec<OsrExitDesc>,
    pub(crate) max_exit_buf: usize,
    pub(crate) max_root_slots: usize,
}

/// 初始化并返回一个带有 MiniJIT 宿主 helper 符号表的 `JITModule`。
pub(crate) fn create_jit_module(
    helper_call_host: *const u8,
    helper_build_list: *const u8,
    helper_var_ref: *const u8,
    helper_var_set: *const u8,
    helper_cons: *const u8,
    helper_prim1: *const u8,
    helper_prim2: *const u8,
    helper_eq_swp: *const u8,
) -> Result<JITModule, String> {
    let mut flag_builder = settings::builder();
    let _ = flag_builder.set("opt_level", "speed");
    let _ = flag_builder.set("use_colocated_libcalls", "false");
    let _ = flag_builder.set("is_pic", "false");
    let isa_builder = cranelift_native::builder().map_err(|e| format!("ISA init failed: {e}"))?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| format!("ISA finish failed: {e}"))?;
    let mut builder = JITBuilder::with_isa(isa, default_libcall_names());
    builder.symbol("mini_jit_call_host", helper_call_host);
    builder.symbol("mini_jit_build_list", helper_build_list);
    builder.symbol("mini_jit_var_ref", helper_var_ref);
    builder.symbol("mini_jit_var_set", helper_var_set);
    builder.symbol("mini_jit_cons", helper_cons);
    builder.symbol("mini_jit_prim1", helper_prim1);
    builder.symbol("mini_jit_prim2", helper_prim2);
    builder.symbol("mini_jit_eq_swp", helper_eq_swp);
    Ok(JITModule::new(builder))
}

/// 声明导入的宿主 helper 函数。
struct HostFuncIds {
    call_host: FuncId,
    build_list: FuncId,
    var_ref: FuncId,
    var_set: FuncId,
    cons: FuncId,
    prim1: FuncId,
    prim2: FuncId,
    eq_swp: FuncId,
}

fn declare_host_helpers(module: &mut JITModule) -> Result<HostFuncIds, String> {
    let cc = module.target_config().default_call_conv;
    let ptr_ty = module.target_config().pointer_type();

    // mini_jit_call_host(ctx, callee_bits, args_ptr, nargs, out_val) -> i64
    let mut sig_call = Signature::new(cc);
    sig_call.params.push(AbiParam::new(ptr_ty));
    sig_call.params.push(AbiParam::new(types::I64));
    sig_call.params.push(AbiParam::new(ptr_ty));
    sig_call.params.push(AbiParam::new(types::I64));
    sig_call.params.push(AbiParam::new(ptr_ty));
    sig_call.returns.push(AbiParam::new(types::I64));
    let call_host = module
        .declare_function("mini_jit_call_host", Linkage::Import, &sig_call)
        .map_err(|e| e.to_string())?;

    // mini_jit_build_list(ctx, elems_ptr, n, out_val) -> i64
    let mut sig_list = Signature::new(cc);
    sig_list.params.push(AbiParam::new(ptr_ty));
    sig_list.params.push(AbiParam::new(ptr_ty));
    sig_list.params.push(AbiParam::new(types::I64));
    sig_list.params.push(AbiParam::new(ptr_ty));
    sig_list.returns.push(AbiParam::new(types::I64));
    let build_list = module
        .declare_function("mini_jit_build_list", Linkage::Import, &sig_list)
        .map_err(|e| e.to_string())?;

    // mini_jit_var_ref(ctx, sym_raw, out_val) -> i64
    let mut sig_vref = Signature::new(cc);
    sig_vref.params.push(AbiParam::new(ptr_ty));
    sig_vref.params.push(AbiParam::new(types::I64));
    sig_vref.params.push(AbiParam::new(ptr_ty));
    sig_vref.returns.push(AbiParam::new(types::I64));
    let var_ref = module
        .declare_function("mini_jit_var_ref", Linkage::Import, &sig_vref)
        .map_err(|e| e.to_string())?;

    // mini_jit_var_set(ctx, sym_raw, val_bits, out_val) -> i64
    let mut sig_vset = Signature::new(cc);
    sig_vset.params.push(AbiParam::new(ptr_ty));
    sig_vset.params.push(AbiParam::new(types::I64));
    sig_vset.params.push(AbiParam::new(types::I64));
    sig_vset.params.push(AbiParam::new(ptr_ty));
    sig_vset.returns.push(AbiParam::new(types::I64));
    let var_set = module
        .declare_function("mini_jit_var_set", Linkage::Import, &sig_vset)
        .map_err(|e| e.to_string())?;

    // mini_jit_cons(ctx, car_bits, cdr_bits) -> cons_bits（永不 signal）
    let mut sig_cons = Signature::new(cc);
    sig_cons.params.push(AbiParam::new(ptr_ty));
    sig_cons.params.push(AbiParam::new(types::I64));
    sig_cons.params.push(AbiParam::new(types::I64));
    sig_cons.returns.push(AbiParam::new(types::I64));
    let cons = module
        .declare_function("mini_jit_cons", Linkage::Import, &sig_cons)
        .map_err(|e| e.to_string())?;

    // mini_jit_prim1(ctx, kind_i64, arg_bits, out_val) -> i64
    let mut sig_p1 = Signature::new(cc);
    sig_p1.params.push(AbiParam::new(ptr_ty));
    sig_p1.params.push(AbiParam::new(types::I64));
    sig_p1.params.push(AbiParam::new(types::I64));
    sig_p1.params.push(AbiParam::new(ptr_ty));
    sig_p1.returns.push(AbiParam::new(types::I64));
    let prim1 = module
        .declare_function("mini_jit_prim1", Linkage::Import, &sig_p1)
        .map_err(|e| e.to_string())?;

    // mini_jit_prim2(ctx, kind_i64, a_bits, b_bits, out_val) -> i64
    let mut sig_p2 = Signature::new(cc);
    sig_p2.params.push(AbiParam::new(ptr_ty));
    sig_p2.params.push(AbiParam::new(types::I64));
    sig_p2.params.push(AbiParam::new(types::I64));
    sig_p2.params.push(AbiParam::new(types::I64));
    sig_p2.params.push(AbiParam::new(ptr_ty));
    sig_p2.returns.push(AbiParam::new(types::I64));
    let prim2 = module
        .declare_function("mini_jit_prim2", Linkage::Import, &sig_p2)
        .map_err(|e| e.to_string())?;

    // mini_jit_eq_swp(a_bits, b_bits) -> 0|1（纯只读无分配，永不 signal）
    let mut sig_eq_swp = Signature::new(cc);
    sig_eq_swp.params.push(AbiParam::new(types::I64));
    sig_eq_swp.params.push(AbiParam::new(types::I64));
    sig_eq_swp.returns.push(AbiParam::new(types::I64));
    let eq_swp = module
        .declare_function("mini_jit_eq_swp", Linkage::Import, &sig_eq_swp)
        .map_err(|e| e.to_string())?;

    Ok(HostFuncIds {
        call_host,
        build_list,
        var_ref,
        var_set,
        cons,
        prim1,
        prim2,
        eq_swp,
    })
}

/// 将 `IrExitSnapshot` 中的 `VReg` 映射为紧凑的 `exit_buf` 槽位，返回 `(OsrExitDesc, 活VReg有序列表)`。
fn lower_exit_snapshot(snap: &IrExitSnapshot) -> (OsrExitDesc, Vec<VReg>) {
    let mut vreg_to_slot: FxHashMap<VReg, u16> = FxHashMap::default();
    let mut ordered_vregs: Vec<VReg> = Vec::new();

    fn convert_src(
        src: &ExitValueSource,
        map: &mut FxHashMap<VReg, u16>,
        ordered: &mut Vec<VReg>,
    ) -> RuntimeExitSlot {
        match src {
            ExitValueSource::Const(v) => RuntimeExitSlot::Const(*v),
            ExitValueSource::VReg(vr) => {
                let idx = *map.entry(*vr).or_insert_with(|| {
                    let i = ordered.len() as u16;
                    ordered.push(*vr);
                    i
                });
                RuntimeExitSlot::BufSlot(idx)
            }
            ExitValueSource::VirtualRest(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(convert_src(e, map, ordered));
                }
                RuntimeExitSlot::VirtualRest(out)
            }
        }
    }

    let mut frames = SmallVec::with_capacity(snap.frames.len());
    for f in &snap.frames {
        let mut slots = SmallVec::with_capacity(f.stack.len());
        for s in &f.stack {
            slots.push(convert_src(s, &mut vreg_to_slot, &mut ordered_vregs));
        }
        frames.push(RuntimeLogicalFrame {
            func_val: f.func_val,
            resume_pc: f.resume_pc,
            slots,
        });
    }
    let buf_len = ordered_vregs.len() as u16;
    (
        OsrExitDesc {
            frames,
            buf_len,
            poll_quit: snap.poll_quit,
        },
        ordered_vregs,
    )
}

/// 将单个 `IrFunc` 降级编译为原生机器码。
pub(crate) fn compile_ir(
    module: &mut JITModule,
    unit_id: u64,
    entry_func: Value,
    ir: &IrFunc,
    watch_signal: &neovm_value::tagged::gc::WatchSignal,
) -> Result<CompiledCode, String> {
    let helpers = declare_host_helpers(module)?;
    let frontend_config = module.target_config();
    let cc = frontend_config.default_call_conv;
    let ptr_ty = frontend_config.pointer_type();
    // 直接使用 `#[repr(C)] LispValueVec` 的编译期固定偏移常量，彻底零运行时探测
    let vec_data_off = core::mem::offset_of!(VectorObj, data);
    let vec_ptr_off = (vec_data_off + LispValueVec::PTR_OFFSET) as i32;
    let vec_len_off = (vec_data_off + LispValueVec::LEN_OFFSET) as i32;
    let veclike_type_off = core::mem::offset_of!(VecLikeHeader, type_tag) as i32;
    let (char_table_tag, bool_vector_tag, char_table_min_len) =
        neovm_text::emacs_core::chartable::inline_vector_tag_shape();

    // 签名: (ctx, args_ptr, nargs, out_val, exit_buf, root_slots) -> i64
    let mut sig = Signature::new(cc);
    for _ in 0..6 {
        sig.params.push(AbiParam::new(ptr_ty));
    }
    sig.returns.push(AbiParam::new(types::I64));

    let fn_name = format!("mini_jit_unit_{unit_id}");
    let func_id = module
        .declare_function(&fn_name, Linkage::Local, &sig)
        .map_err(|e| e.to_string())?;

    let mut ctx = module.make_context();
    ctx.func.signature = sig;
    ctx.func.name = UserFuncName::user(0, unit_id as u32);

    // 计算可达块逆后序（RPO），确保支配块严格先于被支配块翻译，并跳过不可达死块
    let rpo = ir.reachable_rpo();

    // 统计最大 safepoint root 槽位、最大宿主调用参数个数、是否可能触发 GC 以及实际被使用的 ExitId
    let mut max_root_slots = 0usize;
    let mut max_host_args = 8usize;
    let mut ir_may_alloc_gc = false;
    let mut has_poll_quit = false;
    let mut used_exits: FxHashSet<ExitId> = FxHashSet::default();
    for &bi in &rpo {
        let bb = &ir.blocks[bi];
        for inst in &bb.insts {
            match &inst.op {
                IrOp::GuardFixnum { exit, .. }
                | IrOp::GuardCons { exit, .. }
                | IrOp::GuardPlainVector { exit, .. }
                | IrOp::GuardEq { exit, .. }
                | IrOp::IAddOvf { exit, .. }
                | IrOp::ISubOvf { exit, .. }
                | IrOp::IMulOvf { exit, .. }
                | IrOp::INegOvf { exit, .. }
                | IrOp::VecLoad { exit, .. } => {
                    used_exits.insert(*exit);
                }
                IrOp::PollQuit { exit } => {
                    has_poll_quit = true;
                    used_exits.insert(*exit);
                }
                IrOp::CallHost {
                    args,
                    may_reenter,
                    exit_after,
                    live_roots,
                    ..
                } => {
                    ir_may_alloc_gc = true;
                    max_root_slots = max_root_slots.max(live_roots.len());
                    max_host_args = max_host_args.max(args.len());
                    if *may_reenter {
                        used_exits.insert(*exit_after);
                    }
                }
                IrOp::BuildList { elems, live_roots } => {
                    ir_may_alloc_gc = true;
                    max_root_slots = max_root_slots.max(live_roots.len());
                    max_host_args = max_host_args.max(elems.len());
                }
                IrOp::VarRef { live_roots, .. }
                | IrOp::VarSet { live_roots, .. }
                | IrOp::DirectCons { live_roots, .. }
                | IrOp::DirectUnary { live_roots, .. }
                | IrOp::DirectBinary { live_roots, .. } => {
                    ir_may_alloc_gc = true;
                    max_root_slots = max_root_slots.max(live_roots.len());
                }
                IrOp::CallSelf {
                    args,
                    exit_pre,
                    exit_after,
                    live_roots,
                } => {
                    max_root_slots = max_root_slots.max(live_roots.len());
                    max_host_args = max_host_args.max(args.len());
                    used_exits.insert(*exit_pre);
                    used_exits.insert(*exit_after);
                }
                _ => {}
            }
        }
        if let Terminator::OsrExit(eid) = bb.term {
            used_exits.insert(eid);
        }
    }
    // 若全函数永不分配堆内存/不重入 Elisp，则 CallSelf 无需任何 GC root_slots
    if !ir_may_alloc_gc {
        max_root_slots = 0;
    }

    // 预生成所有 ExitId 的运行时描述
    let mut runtime_exits: Vec<OsrExitDesc> = Vec::with_capacity(ir.exits.len());
    let mut exit_vregs: Vec<Vec<VReg>> = Vec::with_capacity(ir.exits.len());
    let mut max_exit_buf = 0usize;
    for snap in &ir.exits {
        let (desc, vregs) = lower_exit_snapshot(snap);
        max_exit_buf = max_exit_buf.max(vregs.len());
        runtime_exits.push(desc);
        exit_vregs.push(vregs);
    }

    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);

    let call_host_ref: FuncRef = module.declare_func_in_func(helpers.call_host, b.func);
    let build_list_ref: FuncRef = module.declare_func_in_func(helpers.build_list, b.func);
    let var_ref_ref: FuncRef = module.declare_func_in_func(helpers.var_ref, b.func);
    let var_set_ref: FuncRef = module.declare_func_in_func(helpers.var_set, b.func);
    let cons_ref: FuncRef = module.declare_func_in_func(helpers.cons, b.func);
    let prim1_ref: FuncRef = module.declare_func_in_func(helpers.prim1, b.func);
    let prim2_ref: FuncRef = module.declare_func_in_func(helpers.prim2, b.func);
    let eq_swp_ref: FuncRef = module.declare_func_in_func(helpers.eq_swp, b.func);
    let self_ref: FuncRef = module.declare_func_in_func(func_id, b.func);

    // 为所有 IR 基本块创建对应的 Cranelift Block
    let cl_blocks: Vec<Block> = (0..ir.blocks.len()).map(|_| b.create_block()).collect();
    // 异常退出公共块（直接返回 STATUS_SIGNAL）
    let sig_exit_bb = b.create_block();
    b.set_cold_block(sig_exit_bb);

    // 入口块声明函数参数
    let entry_bb = cl_blocks[0];
    b.append_block_params_for_function_params(entry_bb);
    let fn_params = b.block_params(entry_bb);
    let p_ctx = fn_params[0];
    let p_args = fn_params[1];
    let p_depth = fn_params[2];
    let p_out = fn_params[3];
    let p_exit_buf = fn_params[4];
    let p_roots = fn_params[5];

    // 宿主调用临时栈槽（按本函数实际最大参数个数分配，避免越界）
    let host_args_slot = b.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
        cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
        (max_host_args * 8) as u32,
        3,
    ));
    let host_ret_slot = b.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
        cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
        8,
        3,
    ));

    // 为非入口块声明 Block Parameters，并建立 VReg -> Cranelift Value 映射
    let mut vmap: Vec<Option<ClVal>> = vec![None; ir.vreg_types.len()];
    for (bi, ir_bb) in ir.blocks.iter().enumerate() {
        if bi == 0 {
            continue;
        }
        let cl_bb = cl_blocks[bi];
        for &(vr, _ty) in &ir_bb.params {
            let p = b.append_block_param(cl_bb, types::I64);
            vmap[vr.0 as usize] = Some(p);
        }
    }

    // 延迟记录需要生成的 OSR-Exit 冷块（因为跳转发生时所有活 VReg 已在支配路径上定义完毕）
    let mut pending_exit_blocks: Vec<(Block, ExitId)> = Vec::new();
    let invalidated_addr = watch_signal.as_ptr() as usize as i64;
    let async_attn_addr = ASYNC_ATTENTION.addr() as i64;
    let ctx_attn_off = CONTEXT_ATTENTION_OFFSET as i32;
    let ctx_swp_off = CONTEXT_SYMBOLS_WITH_POS_ENABLED_OFFSET as i32;
    let quit_attn_mask = i64::from(AttentionMask::QUIT.bits());
    /// 循环回边中断轮询步长（与 GNU Emacs 256 次向后跳转轮询周期一致）。
    const POLL_QUIT_STRIDE: i64 = 256;
    let poll_ctr_var = if has_poll_quit {
        Some(b.declare_var(types::I32))
    } else {
        None
    };

    let mut spawn_exit_block = |b: &mut FunctionBuilder, exit_id: ExitId| -> Block {
        let ebb = b.create_block();
        b.set_cold_block(ebb);
        pending_exit_blocks.push((ebb, exit_id));
        ebb
    };

    // 辅助闭包：在 safepoint 前保存活跃 tagged 根到 `p_roots`，返回后清零防陈旧引用
    let write_roots = |b: &mut FunctionBuilder, roots: &[VReg], vmap: &[Option<ClVal>]| {
        for (idx, &vr) in roots.iter().enumerate() {
            let v = vmap[vr.0 as usize].expect("safepoint root vreg undefined");
            b.ins()
                .store(MemFlagsData::trusted(), v, p_roots, (idx * 8) as i32);
        }
    };
    let clear_roots = |b: &mut FunctionBuilder, count: usize| {
        if count > 0 {
            let zero = b.ins().iconst(types::I64, 0);
            for idx in 0..count {
                b.ins()
                    .store(MemFlagsData::trusted(), zero, p_roots, (idx * 8) as i32);
            }
        }
    };

    // 按可达块逆后序（RPO）翻译每条 IR 指令，确保所有支配定义先于使用
    for &bi in &rpo {
        let ir_bb = &ir.blocks[bi];
        b.switch_to_block(cl_blocks[bi]);
        if bi == 0
            && let Some(ctr_var) = poll_ctr_var
        {
            let init_ctr = b.ins().iconst(types::I32, POLL_QUIT_STRIDE);
            b.def_var(ctr_var, init_ctr);
        }

        for inst in &ir_bb.insts {
            let res: Option<ClVal> = match &inst.op {
                IrOp::Param(k) => {
                    let v = b.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        p_args,
                        (*k as i32) * 8,
                    );
                    Some(v)
                }
                IrOp::ConstVal(val) => Some(b.ins().iconst(types::I64, val.bits() as i64)),
                IrOp::ConstI64(n) => Some(b.ins().iconst(types::I64, *n)),

                IrOp::GuardFixnum { val, exit } => {
                    let v = vmap[val.0 as usize].unwrap();
                    let masked = b.ins().band_imm(v, FIXNUM_CHECK_MASK as i64);
                    let ok = b
                        .ins()
                        .icmp_imm(IntCC::Equal, masked, FIXNUM_CHECK_VALUE as i64);
                    let exit_bb = spawn_exit_block(&mut b, *exit);
                    let cont_bb = b.create_block();
                    b.ins().brif(ok, cont_bb, &[], exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    None
                }
                IrOp::PollQuit { exit } => {
                    // 热路径仅 1 次寄存器自减 + 冷分支；每 256 次回边进入冷块检查 C-g / 异步中断
                    let ctr_var = poll_ctr_var.expect("poll_ctr_var must exist for PollQuit");
                    let ctr = b.use_var(ctr_var);
                    let next = b.ins().iadd_imm(ctr, -1);
                    b.def_var(ctr_var, next);
                    let hit_zero = b.ins().icmp_imm(IntCC::Equal, next, 0);
                    let check_bb = b.create_block();
                    b.set_cold_block(check_bb);
                    let cont_bb = b.create_block();
                    b.ins().brif(hit_zero, check_bb, &[], cont_bb, &[]);

                    b.switch_to_block(check_bb);
                    let reload = b.ins().iconst(types::I32, POLL_QUIT_STRIDE);
                    b.def_var(ctr_var, reload);
                    let attn = b.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        p_ctx,
                        ctx_attn_off,
                    );
                    let quit_attn = b.ins().band_imm(attn, quit_attn_mask);
                    let async_ptr = b.ins().iconst(ptr_ty, async_attn_addr);
                    let async_word = b
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), async_ptr, 0);
                    let pending = b.ins().bor(quit_attn, async_word);
                    let need_quit = b.ins().icmp_imm(IntCC::NotEqual, pending, 0);
                    let exit_bb = spawn_exit_block(&mut b, *exit);
                    b.ins().brif(need_quit, exit_bb, &[], cont_bb, &[]);

                    b.switch_to_block(cont_bb);
                    None
                }
                IrOp::GuardCons { val, exit } => {
                    let v = vmap[val.0 as usize].unwrap();
                    let masked = b.ins().band_imm(v, TAG_MASK as i64);
                    let ok = b.ins().icmp_imm(IntCC::Equal, masked, TAG_CONS as i64);
                    let exit_bb = spawn_exit_block(&mut b, *exit);
                    let cont_bb = b.create_block();
                    b.ins().brif(ok, cont_bb, &[], exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    None
                }
                IrOp::GuardPlainVector { val, exit } => {
                    let exit_bb = spawn_exit_block(&mut b, *exit);
                    let v = vmap[val.0 as usize].unwrap();
                    let masked = b.ins().band_imm(v, TAG_MASK as i64);
                    let is_vl = b.ins().icmp_imm(IntCC::Equal, masked, TAG_VECLIKE as i64);
                    let bb_type = b.create_block();
                    b.ins().brif(is_vl, bb_type, &[], exit_bb, &[]);
                    b.switch_to_block(bb_type);

                    let obj = b.ins().band_imm(v, !(TAG_MASK as i64));
                    let tag_byte =
                        b.ins()
                            .load(types::I8, MemFlagsData::trusted(), obj, veclike_type_off);
                    let is_vec = b.ins().icmp_imm(
                        IntCC::Equal,
                        tag_byte,
                        VecLikeType::Vector as u8 as i64,
                    );
                    let bb_len = b.create_block();
                    b.ins().brif(is_vec, bb_len, &[], exit_bb, &[]);
                    b.switch_to_block(bb_len);

                    // 检查 slot 0 排除编码为普通 VectorObj 的 bool-vector / char-table
                    let len = b
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), obj, vec_len_off);
                    let has_two =
                        b.ins()
                            .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, len, 2);
                    let bb_slot0 = b.create_block();
                    let cont_bb = b.create_block();
                    b.ins().brif(has_two, bb_slot0, &[], cont_bb, &[]);
                    b.switch_to_block(bb_slot0);

                    let slots = b
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), obj, vec_ptr_off);
                    let first = b.ins().load(types::I64, MemFlagsData::trusted(), slots, 0);
                    let is_bv = b
                        .ins()
                        .icmp_imm(IntCC::Equal, first, bool_vector_tag as i64);
                    let is_ct_tag =
                        b.ins()
                            .icmp_imm(IntCC::Equal, first, char_table_tag as i64);
                    let long_enough = b.ins().icmp_imm(
                        IntCC::UnsignedGreaterThanOrEqual,
                        len,
                        char_table_min_len as i64,
                    );
                    let is_ct = b.ins().band(is_ct_tag, long_enough);
                    let is_special = b.ins().bor(is_bv, is_ct);
                    b.ins().brif(is_special, exit_bb, &[], cont_bb, &[]);
                    b.switch_to_block(cont_bb);
                    None
                }
                IrOp::GuardEq {
                    val,
                    expected,
                    exit,
                } => {
                    let v = vmap[val.0 as usize].unwrap();
                    let ok = b.ins().icmp_imm(IntCC::Equal, v, expected.bits() as i64);
                    let exit_bb = spawn_exit_block(&mut b, *exit);
                    let cont_bb = b.create_block();
                    b.ins().brif(ok, cont_bb, &[], exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    None
                }
                IrOp::UnboxFixnum(val) => {
                    let v = vmap[val.0 as usize].unwrap();
                    Some(b.ins().sshr_imm(v, FIXNUM_SHIFT as i64))
                }
                IrOp::BoxFixnum(x) => {
                    let xv = vmap[x.0 as usize].unwrap();
                    let shifted = b.ins().ishl_imm(xv, FIXNUM_SHIFT as i64);
                    Some(b.ins().bor_imm(shifted, FIXNUM_CHECK_VALUE as i64))
                }

                IrOp::IAddOvf { a, b: rhs, exit } => {
                    let av = vmap[a.0 as usize].unwrap();
                    let bv = vmap[rhs.0 as usize].unwrap();
                    let sum = b.ins().iadd(av, bv);
                    // 两个 62 位有符号整数之和不会在 64 位溢出，只需检查是否仍留在 62 位有符号范围内
                    let shl = b.ins().ishl_imm(sum, FIXNUM_SHIFT as i64);
                    let back = b.ins().sshr_imm(shl, FIXNUM_SHIFT as i64);
                    let ok = b.ins().icmp(IntCC::Equal, sum, back);
                    let exit_bb = spawn_exit_block(&mut b, *exit);
                    let cont_bb = b.create_block();
                    b.ins().brif(ok, cont_bb, &[], exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    Some(sum)
                }
                IrOp::ISubOvf { a, b: rhs, exit } => {
                    let av = vmap[a.0 as usize].unwrap();
                    let bv = vmap[rhs.0 as usize].unwrap();
                    let diff = b.ins().isub(av, bv);
                    let shl = b.ins().ishl_imm(diff, FIXNUM_SHIFT as i64);
                    let back = b.ins().sshr_imm(shl, FIXNUM_SHIFT as i64);
                    let ok = b.ins().icmp(IntCC::Equal, diff, back);
                    let exit_bb = spawn_exit_block(&mut b, *exit);
                    let cont_bb = b.create_block();
                    b.ins().brif(ok, cont_bb, &[], exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    Some(diff)
                }
                IrOp::IMulOvf { a, b: rhs, exit } => {
                    let av = vmap[a.0 as usize].unwrap();
                    let bv = vmap[rhs.0 as usize].unwrap();
                    let (prod, ovf64) = b.ins().smul_overflow(av, bv);
                    let shl = b.ins().ishl_imm(prod, FIXNUM_SHIFT as i64);
                    let back = b.ins().sshr_imm(shl, FIXNUM_SHIFT as i64);
                    let in62 = b.ins().icmp(IntCC::Equal, prod, back);
                    let zero = b.ins().iconst(types::I8, 0);
                    let no_ovf64 = b.ins().icmp(IntCC::Equal, ovf64, zero);
                    let ok = b.ins().band(in62, no_ovf64);
                    let exit_bb = spawn_exit_block(&mut b, *exit);
                    let cont_bb = b.create_block();
                    b.ins().brif(ok, cont_bb, &[], exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    Some(prod)
                }
                IrOp::INegOvf { x, exit } => {
                    let xv = vmap[x.0 as usize].unwrap();
                    let neg = b.ins().ineg(xv);
                    let shl = b.ins().ishl_imm(neg, FIXNUM_SHIFT as i64);
                    let back = b.ins().sshr_imm(shl, FIXNUM_SHIFT as i64);
                    let ok = b.ins().icmp(IntCC::Equal, neg, back);
                    let exit_bb = spawn_exit_block(&mut b, *exit);
                    let cont_bb = b.create_block();
                    b.ins().brif(ok, cont_bb, &[], exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    Some(neg)
                }
                IrOp::IBitAnd { a, b: rhs } => {
                    let av = vmap[a.0 as usize].unwrap();
                    let bv = vmap[rhs.0 as usize].unwrap();
                    Some(b.ins().band(av, bv))
                }
                IrOp::IBitOr { a, b: rhs } => {
                    let av = vmap[a.0 as usize].unwrap();
                    let bv = vmap[rhs.0 as usize].unwrap();
                    Some(b.ins().bor(av, bv))
                }
                IrOp::IBitXor { a, b: rhs } => {
                    let av = vmap[a.0 as usize].unwrap();
                    let bv = vmap[rhs.0 as usize].unwrap();
                    Some(b.ins().bxor(av, bv))
                }
                IrOp::ICmp { pred, a, b: rhs } => {
                    let av = vmap[a.0 as usize].unwrap();
                    let bv = vmap[rhs.0 as usize].unwrap();
                    let cc = match pred {
                        ICmpPred::Eq => IntCC::Equal,
                        ICmpPred::Lt => IntCC::SignedLessThan,
                        ICmpPred::Le => IntCC::SignedLessThanOrEqual,
                        ICmpPred::Gt => IntCC::SignedGreaterThan,
                        ICmpPred::Ge => IntCC::SignedGreaterThanOrEqual,
                    };
                    let c = b.ins().icmp(cc, av, bv);
                    Some(b.ins().uextend(types::I64, c))
                }
                IrOp::BoolToLisp(cond) => {
                    let cv = vmap[cond.0 as usize].unwrap();
                    let t_val = b.ins().iconst(types::I64, Value::T.bits() as i64);
                    let nil_val = b.ins().iconst(types::I64, Value::NIL.bits() as i64);
                    Some(b.ins().select(cv, t_val, nil_val))
                }
                IrOp::Eq { a, b: rhs } => {
                    // 1. 快路径：位相等直接返回 1；
                    // 2. 不等时先读 ctx.symbols_with_pos_enabled（常态为 0，单字节判定直接返回 0）；
                    // 3. 仅当开启 symbols-with-pos-enabled 且至少一侧为 TAG_VECLIKE（SymbolWithPos）
                    //    时进入冷路径调用纯只读 helper `mini_jit_eq_swp`。
                    let av = vmap[a.0 as usize].unwrap();
                    let bv = vmap[rhs.0 as usize].unwrap();
                    let bit_eq = b.ins().icmp(IntCC::Equal, av, bv);
                    let neq_bb = b.create_block();
                    let check_a_vl_bb = b.create_block();
                    let check_b_vl_bb = b.create_block();
                    let slow_bb = b.create_block();
                    let done_bb = b.create_block();
                    b.set_cold_block(check_a_vl_bb);
                    b.set_cold_block(check_b_vl_bb);
                    b.set_cold_block(slow_bb);
                    b.append_block_param(done_bb, types::I64);
                    let one = b.ins().iconst(types::I64, 1);
                    let zero = b.ins().iconst(types::I64, 0);
                    b.ins()
                        .brif(bit_eq, done_bb, &[BlockArg::Value(one)], neq_bb, &[]);

                    b.switch_to_block(neq_bb);
                    let swp_flag = b.ins().load(
                        types::I8,
                        MemFlagsData::trusted(),
                        p_ctx,
                        ctx_swp_off,
                    );
                    let swp_on = b.ins().icmp_imm(IntCC::NotEqual, swp_flag, 0);
                    b.ins().brif(
                        swp_on,
                        check_a_vl_bb,
                        &[],
                        done_bb,
                        &[BlockArg::Value(zero)],
                    );

                    b.switch_to_block(check_a_vl_bb);
                    let a_tag = b.ins().band_imm(av, TAG_MASK as i64);
                    let a_vl = b.ins().icmp_imm(IntCC::Equal, a_tag, TAG_VECLIKE as i64);
                    b.ins().brif(a_vl, slow_bb, &[], check_b_vl_bb, &[]);

                    b.switch_to_block(check_b_vl_bb);
                    let b_tag = b.ins().band_imm(bv, TAG_MASK as i64);
                    let b_vl = b.ins().icmp_imm(IntCC::Equal, b_tag, TAG_VECLIKE as i64);
                    b.ins().brif(
                        b_vl,
                        slow_bb,
                        &[],
                        done_bb,
                        &[BlockArg::Value(zero)],
                    );

                    b.switch_to_block(slow_bb);
                    let call = b.ins().call(eq_swp_ref, &[av, bv]);
                    let slow_res = b.inst_results(call)[0];
                    b.ins().jump(done_bb, &[BlockArg::Value(slow_res)]);

                    b.switch_to_block(done_bb);
                    Some(b.block_params(done_bb)[0])
                }
                IrOp::IsNil(val) => {
                    let v = vmap[val.0 as usize].unwrap();
                    let c = b.ins().icmp_imm(IntCC::Equal, v, Value::NIL.bits() as i64);
                    Some(b.ins().uextend(types::I64, c))
                }
                IrOp::IsFixnum(val) => {
                    let v = vmap[val.0 as usize].unwrap();
                    let masked = b.ins().band_imm(v, FIXNUM_CHECK_MASK as i64);
                    let c = b
                        .ins()
                        .icmp_imm(IntCC::Equal, masked, FIXNUM_CHECK_VALUE as i64);
                    Some(b.ins().uextend(types::I64, c))
                }
                IrOp::IsInteger(val) => {
                    let v = vmap[val.0 as usize].unwrap();
                    let fix_masked = b.ins().band_imm(v, FIXNUM_CHECK_MASK as i64);
                    let is_fix = b
                        .ins()
                        .icmp_imm(IntCC::Equal, fix_masked, FIXNUM_CHECK_VALUE as i64);
                    let check_vl_bb = b.create_block();
                    let load_tag_bb = b.create_block();
                    let done_bb = b.create_block();
                    b.append_block_param(done_bb, types::I64);
                    let one = b.ins().iconst(types::I64, 1);
                    let zero = b.ins().iconst(types::I64, 0);
                    b.ins()
                        .brif(is_fix, done_bb, &[BlockArg::Value(one)], check_vl_bb, &[]);

                    b.switch_to_block(check_vl_bb);
                    let tag_masked = b.ins().band_imm(v, TAG_MASK as i64);
                    let is_vl = b.ins().icmp_imm(IntCC::Equal, tag_masked, TAG_VECLIKE as i64);
                    b.ins()
                        .brif(is_vl, load_tag_bb, &[], done_bb, &[BlockArg::Value(zero)]);

                    b.switch_to_block(load_tag_bb);
                    let obj = b.ins().band_imm(v, !(TAG_MASK as i64));
                    let tag_byte =
                        b.ins()
                            .load(types::I8, MemFlagsData::trusted(), obj, veclike_type_off);
                    let is_big = b.ins().icmp_imm(
                        IntCC::Equal,
                        tag_byte,
                        VecLikeType::Bignum as u8 as i64,
                    );
                    let big_i64 = b.ins().uextend(types::I64, is_big);
                    b.ins().jump(done_bb, &[BlockArg::Value(big_i64)]);

                    b.switch_to_block(done_bb);
                    Some(b.block_params(done_bb)[0])
                }
                IrOp::IsCons(val) => {
                    let v = vmap[val.0 as usize].unwrap();
                    let masked = b.ins().band_imm(v, TAG_MASK as i64);
                    let c = b.ins().icmp_imm(IntCC::Equal, masked, TAG_CONS as i64);
                    Some(b.ins().uextend(types::I64, c))
                }
                IrOp::Car(val) => {
                    let v = vmap[val.0 as usize].unwrap();
                    let ptr = b.ins().band_imm(v, !(TAG_MASK as i64));
                    Some(b.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        ptr,
                        ConsCell::CAR_OFFSET as i32,
                    ))
                }
                IrOp::Cdr(val) => {
                    let v = vmap[val.0 as usize].unwrap();
                    let ptr = b.ins().band_imm(v, !(TAG_MASK as i64));
                    Some(b.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        ptr,
                        ConsCell::CDR_OFFSET as i32,
                    ))
                }
                IrOp::VecLoad { vec, idx, exit } => {
                    let exit_bb = spawn_exit_block(&mut b, *exit);
                    let vv = vmap[vec.0 as usize].unwrap();
                    let iv = vmap[idx.0 as usize].unwrap();
                    let obj = b.ins().band_imm(vv, !(TAG_MASK as i64));
                    let len = b
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), obj, vec_len_off);
                    // 无符号比较同时拦截 idx < 0 与 idx >= len
                    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, iv, len);
                    let cont_bb = b.create_block();
                    b.ins().brif(in_bounds, cont_bb, &[], exit_bb, &[]);
                    b.switch_to_block(cont_bb);

                    let slots = b
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), obj, vec_ptr_off);
                    let byte_off = b.ins().ishl_imm(iv, 3);
                    let elem_ptr = b.ins().iadd(slots, byte_off);
                    Some(b.ins().load(types::I64, MemFlagsData::trusted(), elem_ptr, 0))
                }
                IrOp::PrimCons { .. }
                | IrOp::PrimAref { .. }
                | IrOp::PrimLength { .. }
                | IrOp::PrimList1 { .. }
                | IrOp::PrimList2 { .. } => {
                    return Err("unexpanded Prim* op reached codegen".to_string());
                }
                IrOp::DirectCons {
                    car,
                    cdr,
                    live_roots,
                } => {
                    write_roots(&mut b, live_roots, &vmap);
                    let car_v = vmap[car.0 as usize].unwrap();
                    let cdr_v = vmap[cdr.0 as usize].unwrap();
                    let call = b.ins().call(cons_ref, &[p_ctx, car_v, cdr_v]);
                    let res = b.inst_results(call)[0];
                    clear_roots(&mut b, live_roots.len());
                    Some(res)
                }
                IrOp::DirectUnary {
                    kind,
                    arg,
                    live_roots,
                } => {
                    write_roots(&mut b, live_roots, &vmap);
                    let kind_v = b.ins().iconst(types::I64, *kind as u8 as i64);
                    let arg_v = vmap[arg.0 as usize].unwrap();
                    let ret_ptr = b.ins().stack_addr(ptr_ty, host_ret_slot, 0);
                    let call = b.ins().call(prim1_ref, &[p_ctx, kind_v, arg_v, ret_ptr]);
                    let status = b.inst_results(call)[0];
                    clear_roots(&mut b, live_roots.len());
                    let is_ok = b.ins().icmp_imm(IntCC::Equal, status, STATUS_OK);
                    let cont_bb = b.create_block();
                    b.ins().brif(is_ok, cont_bb, &[], sig_exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    Some(b.ins().stack_load(ptr_ty, types::I64, host_ret_slot, 0))
                }
                IrOp::DirectBinary {
                    kind,
                    a,
                    b: rhs,
                    live_roots,
                } => {
                    write_roots(&mut b, live_roots, &vmap);
                    let kind_v = b.ins().iconst(types::I64, *kind as u8 as i64);
                    let av = vmap[a.0 as usize].unwrap();
                    let bv = vmap[rhs.0 as usize].unwrap();
                    let ret_ptr = b.ins().stack_addr(ptr_ty, host_ret_slot, 0);
                    let call = b
                        .ins()
                        .call(prim2_ref, &[p_ctx, kind_v, av, bv, ret_ptr]);
                    let status = b.inst_results(call)[0];
                    clear_roots(&mut b, live_roots.len());
                    let is_ok = b.ins().icmp_imm(IntCC::Equal, status, STATUS_OK);
                    let cont_bb = b.create_block();
                    b.ins().brif(is_ok, cont_bb, &[], sig_exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    Some(b.ins().stack_load(ptr_ty, types::I64, host_ret_slot, 0))
                }
                IrOp::CallSelf {
                    args,
                    exit_pre,
                    exit_after,
                    live_roots,
                } => {
                    if !ir_may_alloc_gc || live_roots.is_empty() {
                        // 纯数值/无 GC 分配自递归快路径：原生 CPU `call self`，同时检查递归深度与 C-g 中断
                        let pre_exit_bb = spawn_exit_block(&mut b, *exit_pre);
                        let has_depth = b.ins().icmp_imm(IntCC::SignedGreaterThan, p_depth, 0);
                        let attn = b.ins().load(
                            types::I32,
                            MemFlagsData::trusted(),
                            p_ctx,
                            ctx_attn_off,
                        );
                        let quit_attn = b.ins().band_imm(attn, quit_attn_mask);
                        let async_ptr = b.ins().iconst(ptr_ty, async_attn_addr);
                        let async_word =
                            b.ins()
                                .load(types::I32, MemFlagsData::trusted(), async_ptr, 0);
                        let pending = b.ins().bor(quit_attn, async_word);
                        let no_quit = b.ins().icmp_imm(IntCC::Equal, pending, 0);
                        let can_call = b.ins().band(has_depth, no_quit);
                        let call_bb = b.create_block();
                        b.ins().brif(can_call, call_bb, &[], pre_exit_bb, &[]);
                        b.switch_to_block(call_bb);

                        for (i, &av) in args.iter().enumerate() {
                            let v = vmap[av.0 as usize].unwrap();
                            b.ins().stack_store(ptr_ty, v, host_args_slot, (i * 8) as i32);
                        }
                        let args_ptr = b.ins().stack_addr(ptr_ty, host_args_slot, 0);
                        let next_depth = b.ins().iadd_imm(p_depth, -1);
                        let ret_ptr = b.ins().stack_addr(ptr_ty, host_ret_slot, 0);
                        let call = b.ins().call(
                            self_ref,
                            &[p_ctx, args_ptr, next_depth, ret_ptr, p_exit_buf, p_roots],
                        );
                        let status = b.inst_results(call)[0];
                        let is_ok = b.ins().icmp_imm(IntCC::Equal, status, STATUS_OK);
                        let ok_bb = b.create_block();
                        let slow_bb = b.create_block();
                        b.set_cold_block(slow_bb);
                        b.ins().brif(is_ok, ok_bb, &[], slow_bb, &[]);

                        b.switch_to_block(slow_bb);
                        let is_sig = b.ins().icmp_imm(IntCC::Equal, status, STATUS_SIGNAL);
                        b.ins().brif(is_sig, sig_exit_bb, &[], pre_exit_bb, &[]);

                        b.switch_to_block(ok_bb);
                        let ret_val = b.ins().stack_load(ptr_ty, types::I64, host_ret_slot, 0);
                        if let Some(d) = inst.dst {
                            vmap[d.0 as usize] = Some(ret_val);
                        }
                        if ir.has_reentrant_call {
                            let flag_ptr = b.ins().iconst(ptr_ty, invalidated_addr);
                            let inv_word =
                                b.ins().load(types::I64, MemFlagsData::trusted(), flag_ptr, 0);
                            let still_valid = b.ins().icmp_imm(IntCC::Equal, inv_word, 0);
                            let after_exit_bb = spawn_exit_block(&mut b, *exit_after);
                            let next_bb = b.create_block();
                            b.ins().brif(still_valid, next_bb, &[], after_exit_bb, &[]);
                            b.switch_to_block(next_bb);
                        }
                        Some(ret_val)
                    } else {
                        // 存在活跃堆 GC 根时，走安全宿主通道防止多层 root_slots 越界
                        write_roots(&mut b, live_roots, &vmap);
                        for (i, &av) in args.iter().enumerate() {
                            let v = vmap[av.0 as usize].unwrap();
                            b.ins().stack_store(ptr_ty, v, host_args_slot, (i * 8) as i32);
                        }
                        let callee_v = b.ins().iconst(types::I64, entry_func.bits() as i64);
                        let args_ptr = b.ins().stack_addr(ptr_ty, host_args_slot, 0);
                        let nargs_v = b.ins().iconst(types::I64, args.len() as i64);
                        let ret_ptr = b.ins().stack_addr(ptr_ty, host_ret_slot, 0);
                        let call = b.ins().call(
                            call_host_ref,
                            &[p_ctx, callee_v, args_ptr, nargs_v, ret_ptr],
                        );
                        let status = b.inst_results(call)[0];
                        clear_roots(&mut b, live_roots.len());
                        let is_ok = b.ins().icmp_imm(IntCC::Equal, status, STATUS_OK);
                        let cont_bb = b.create_block();
                        b.ins().brif(is_ok, cont_bb, &[], sig_exit_bb, &[]);
                        b.switch_to_block(cont_bb);
                        let ret_val = b.ins().stack_load(ptr_ty, types::I64, host_ret_slot, 0);
                        if let Some(d) = inst.dst {
                            vmap[d.0 as usize] = Some(ret_val);
                        }
                        let flag_ptr = b.ins().iconst(ptr_ty, invalidated_addr);
                        let inv_word =
                            b.ins().load(types::I64, MemFlagsData::trusted(), flag_ptr, 0);
                        let still_valid = b.ins().icmp_imm(IntCC::Equal, inv_word, 0);
                        let after_exit_bb = spawn_exit_block(&mut b, *exit_after);
                        let next_bb = b.create_block();
                        b.ins().brif(still_valid, next_bb, &[], after_exit_bb, &[]);
                        b.switch_to_block(next_bb);
                        Some(ret_val)
                    }
                }
                IrOp::BuildList { elems, live_roots } => {
                    write_roots(&mut b, live_roots, &vmap);
                    // 将元素写入局部栈缓冲
                    for (i, &ev) in elems.iter().enumerate() {
                        let v = vmap[ev.0 as usize].unwrap();
                        b.ins().stack_store(ptr_ty, v, host_args_slot, (i * 8) as i32);
                    }
                    let elems_ptr = b.ins().stack_addr(ptr_ty, host_args_slot, 0);
                    let n_val = b.ins().iconst(types::I64, elems.len() as i64);
                    let ret_ptr = b.ins().stack_addr(ptr_ty, host_ret_slot, 0);
                    let call = b
                        .ins()
                        .call(build_list_ref, &[p_ctx, elems_ptr, n_val, ret_ptr]);
                    let status = b.inst_results(call)[0];
                    clear_roots(&mut b, live_roots.len());
                    let is_ok = b.ins().icmp_imm(IntCC::Equal, status, STATUS_OK);
                    let cont_bb = b.create_block();
                    b.ins().brif(is_ok, cont_bb, &[], sig_exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    Some(b.ins().stack_load(ptr_ty, types::I64, host_ret_slot, 0))
                }
                IrOp::CallHost {
                    callee,
                    args,
                    may_reenter,
                    exit_after,
                    live_roots,
                } => {
                    write_roots(&mut b, live_roots, &vmap);
                    for (i, &av) in args.iter().enumerate() {
                        let v = vmap[av.0 as usize].unwrap();
                        b.ins().stack_store(ptr_ty, v, host_args_slot, (i * 8) as i32);
                    }
                    let callee_v = b.ins().iconst(types::I64, callee.bits() as i64);
                    let args_ptr = b.ins().stack_addr(ptr_ty, host_args_slot, 0);
                    let nargs_v = b.ins().iconst(types::I64, args.len() as i64);
                    let ret_ptr = b.ins().stack_addr(ptr_ty, host_ret_slot, 0);
                    let call = b.ins().call(
                        call_host_ref,
                        &[p_ctx, callee_v, args_ptr, nargs_v, ret_ptr],
                    );
                    let status = b.inst_results(call)[0];
                    clear_roots(&mut b, live_roots.len());
                    let is_ok = b.ins().icmp_imm(IntCC::Equal, status, STATUS_OK);
                    let cont_bb = b.create_block();
                    b.ins().brif(is_ok, cont_bb, &[], sig_exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    let ret_val = b.ins().stack_load(ptr_ty, types::I64, host_ret_slot, 0);
                    // 先把返回寄存器写入 vmap，确保若下面触发“执行途中自毁 OSR-Exit”时能读到刚返回的 ret_val！
                    if let Some(d) = inst.dst {
                        vmap[d.0 as usize] = Some(ret_val);
                    }
                    if *may_reenter {
                        let flag_ptr = b.ins().iconst(ptr_ty, invalidated_addr);
                        let inv_word =
                            b.ins().load(types::I64, MemFlagsData::trusted(), flag_ptr, 0);
                        let still_valid = b.ins().icmp_imm(IntCC::Equal, inv_word, 0);
                        let exit_bb = spawn_exit_block(&mut b, *exit_after);
                        let next_bb = b.create_block();
                        b.ins().brif(still_valid, next_bb, &[], exit_bb, &[]);
                        b.switch_to_block(next_bb);
                    }
                    Some(ret_val)
                }
                IrOp::VarRef { sym, live_roots } => {
                    write_roots(&mut b, live_roots, &vmap);
                    let sym_v = b.ins().iconst(types::I64, sym.to_raw() as i64);
                    let ret_ptr = b.ins().stack_addr(ptr_ty, host_ret_slot, 0);
                    let call = b.ins().call(var_ref_ref, &[p_ctx, sym_v, ret_ptr]);
                    let status = b.inst_results(call)[0];
                    clear_roots(&mut b, live_roots.len());
                    let is_ok = b.ins().icmp_imm(IntCC::Equal, status, STATUS_OK);
                    let cont_bb = b.create_block();
                    b.ins().brif(is_ok, cont_bb, &[], sig_exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    Some(b.ins().stack_load(ptr_ty, types::I64, host_ret_slot, 0))
                }
                IrOp::VarSet {
                    sym,
                    val,
                    live_roots,
                } => {
                    write_roots(&mut b, live_roots, &vmap);
                    let sym_v = b.ins().iconst(types::I64, sym.to_raw() as i64);
                    let vv = vmap[val.0 as usize].unwrap();
                    let ret_ptr = b.ins().stack_addr(ptr_ty, host_ret_slot, 0);
                    let call = b.ins().call(var_set_ref, &[p_ctx, sym_v, vv, ret_ptr]);
                    let status = b.inst_results(call)[0];
                    clear_roots(&mut b, live_roots.len());
                    let is_ok = b.ins().icmp_imm(IntCC::Equal, status, STATUS_OK);
                    let cont_bb = b.create_block();
                    b.ins().brif(is_ok, cont_bb, &[], sig_exit_bb, &[]);
                    b.switch_to_block(cont_bb);
                    Some(b.ins().stack_load(ptr_ty, types::I64, host_ret_slot, 0))
                }
            };

            if let (Some(d), Some(val)) = (inst.dst, res) {
                vmap[d.0 as usize] = Some(val);
            }
        }

        // 翻译基本块终结指令
        match &ir_bb.term {
            Terminator::Jump { target, args } => {
                let cl_args: SmallVec<[BlockArg; 8]> = args
                    .iter()
                    .map(|v| BlockArg::Value(vmap[v.0 as usize].unwrap()))
                    .collect();
                b.ins().jump(cl_blocks[target.0 as usize], &cl_args);
            }
            Terminator::BranchI64 {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let cv = vmap[cond.0 as usize].unwrap();
                let ta: SmallVec<[BlockArg; 8]> = then_args
                    .iter()
                    .map(|v| BlockArg::Value(vmap[v.0 as usize].unwrap()))
                    .collect();
                let ea: SmallVec<[BlockArg; 8]> = else_args
                    .iter()
                    .map(|v| BlockArg::Value(vmap[v.0 as usize].unwrap()))
                    .collect();
                b.ins().brif(
                    cv,
                    cl_blocks[then_bb.0 as usize],
                    &ta,
                    cl_blocks[else_bb.0 as usize],
                    &ea,
                );
            }
            Terminator::BranchTruthy {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let cv = vmap[cond.0 as usize].unwrap();
                let truthy = b.ins().icmp_imm(IntCC::NotEqual, cv, Value::NIL.bits() as i64);
                let ta: SmallVec<[BlockArg; 8]> = then_args
                    .iter()
                    .map(|v| BlockArg::Value(vmap[v.0 as usize].unwrap()))
                    .collect();
                let ea: SmallVec<[BlockArg; 8]> = else_args
                    .iter()
                    .map(|v| BlockArg::Value(vmap[v.0 as usize].unwrap()))
                    .collect();
                b.ins().brif(
                    truthy,
                    cl_blocks[then_bb.0 as usize],
                    &ta,
                    cl_blocks[else_bb.0 as usize],
                    &ea,
                );
            }
            Terminator::Return(v) => {
                let rv = vmap[v.0 as usize].unwrap();
                b.ins().store(MemFlagsData::trusted(), rv, p_out, 0);
                let ok = b.ins().iconst(types::I64, STATUS_OK);
                b.ins().return_(&[ok]);
            }
            Terminator::OsrExit(eid) => {
                let ebb = spawn_exit_block(&mut b, *eid);
                b.ins().jump(ebb, &[]);
            }
        }
    }

    // 填充异常公共出口块
    b.switch_to_block(sig_exit_bb);
    let sig_code = b.ins().iconst(types::I64, STATUS_SIGNAL);
    b.ins().return_(&[sig_code]);

    // 填充所有 OSR-Exit 冷路径退出口块
    for (ebb, exit_id) in pending_exit_blocks {
        b.switch_to_block(ebb);
        let live_vregs = &exit_vregs[exit_id.0 as usize];
        for (slot_idx, &vr) in live_vregs.iter().enumerate() {
            let raw = vmap[vr.0 as usize].expect("OSR exit live vreg undefined");
            let tagged = match ir.vreg_type(vr) {
                ValType::Tagged => raw,
                ValType::I64 => {
                    // 进入触发失败指令前的活 I64 均已是合法 62 位 fixnum，直接 re-box
                    let shl = b.ins().ishl_imm(raw, FIXNUM_SHIFT as i64);
                    b.ins().bor_imm(shl, FIXNUM_CHECK_VALUE as i64)
                }
            };
            b.ins()
                .store(MemFlagsData::trusted(), tagged, p_exit_buf, (slot_idx * 8) as i32);
        }
        let code_imm = ((exit_id.0 as i64) << 2) | STATUS_OSR_TAG;
        let code = b.ins().iconst(types::I64, code_imm);
        b.ins().return_(&[code]);
    }

    b.seal_all_blocks();
    b.finalize(frontend_config);

    module
        .define_function(func_id, &mut ctx)
        .map_err(|e| format!("define_function failed: {e}"))?;
    module.clear_context(&mut ctx);
    module
        .finalize_definitions()
        .map_err(|e| format!("finalize_definitions failed: {e}"))?;

    let raw_ptr = module.get_finalized_function(func_id);
    // SAFETY: 签名与 `MiniJitEntryFn` 完全一致，且 `JITModule` 长期存活于 thread-local 状态中。
    let code_ptr: MiniJitEntryFn = unsafe { std::mem::transmute(raw_ptr) };

    Ok(CompiledCode {
        code_ptr,
        exits: runtime_exits,
        max_exit_buf,
        max_root_slots,
    })
}
