//! Phase 1 全 VM 平铺执行（`funcall`/`apply`/`Op::Apply`/`Op::Unbind`、`SubrFn::Bytecode`）
//! 与双层 JIT / GNU 31.1 语义差异回归单测。

use super::*;
use crate::emacs_core::bytecode::{ByteCodeFunction, Op, StackDepth};
use crate::emacs_core::eval::Context;
use crate::emacs_core::print::print_value;
use neovm_value::intern::intern;
use neovm_value::value::{LambdaParams, Value};
use std::sync::atomic::{AtomicPtr, Ordering};

#[cfg(feature = "jit")]
struct JitOffGuard;

#[cfg(feature = "jit")]
impl JitOffGuard {
    fn new() -> Self {
        crate::emacs_core::jit::force_jit_off_for_test(true);
        Self
    }
}

#[cfg(feature = "jit")]
impl Drop for JitOffGuard {
    fn drop(&mut self) {
        crate::emacs_core::jit::force_jit_off_for_test(false);
    }
}

fn make_sealed_bc(
    required: usize,
    optional: usize,
    ops: Vec<Op>,
    constants: Vec<Value>,
    max_stack: usize,
) -> ByteCodeFunction {
    let mut bc = ByteCodeFunction::new(LambdaParams {
        required: (0..required)
            .map(|i| intern(&format!("flat-req-{i}")))
            .collect(),
        optional: (0..optional)
            .map(|i| intern(&format!("flat-opt-{i}")))
            .collect(),
        rest: None,
    });
    let nonrest = required + optional;
    bc.set_lexical(true);
    bc.set_arglist(Value::fixnum((required | (nonrest << 8)) as i64));
    bc.set_ops(ops);
    bc.set_constants(constants.into());
    bc.set_max_stack(StackDepth::for_test(max_stack));
    bc.seal_hand_assembled_ops_for_test();
    bc
}

#[test]
fn flattened_funcall_apply_and_unbind_keep_run_loop_depth_one() {
    crate::test_utils::init_test_tracing();
    #[cfg(feature = "jit")]
    let _jit_off = JitOffGuard::new();

    let mut ctx = Context::new(crate::test_utils::unit_runtime());
    ctx.set_variable("max-lisp-eval-depth", Value::fixnum(30_000));

    let sum_fc = Value::make_bytecode(make_sealed_bc(
        2,
        0,
        vec![
            Op::StackRef(1),
            Op::Constant(0),
            Op::Leq,
            Op::GotoIfNil(6),
            Op::StackRef(0),
            Op::Return,
            Op::Constant(1),
            Op::Constant(2),
            Op::StackRef(3),
            Op::Sub1,
            Op::StackRef(3),
            Op::Add1,
            Op::Call(3),
            Op::Return,
        ],
        vec![
            Value::fixnum(0),
            Value::symbol("funcall"),
            Value::symbol("flat-sum-fc"),
        ],
        8,
    ));
    ctx.obarray.set_symbol_function("flat-sum-fc", sum_fc);

    reset_run_loop_max_depth();
    let res_fc = ctx
        .apply(sum_fc, vec![Value::fixnum(3000), Value::fixnum(0)])
        .expect("3000-deep bytecode funcall recursion");
    assert_eq!(res_fc, Value::fixnum(3000));
    assert_eq!(
        run_loop_max_depth(),
        1,
        "bytecode funcall chain must execute in a single flat Vm::run_loop"
    );

    let sum_ap = Value::make_bytecode(make_sealed_bc(
        2,
        0,
        vec![
            Op::StackRef(1),
            Op::Constant(0),
            Op::Leq,
            Op::GotoIfNil(6),
            Op::StackRef(0),
            Op::Return,
            Op::Constant(1),
            Op::Constant(2),
            Op::StackRef(3),
            Op::Sub1,
            Op::StackRef(3),
            Op::Add1,
            Op::List(2),
            Op::Call(2),
            Op::Return,
        ],
        vec![
            Value::fixnum(0),
            Value::symbol("apply"),
            Value::symbol("flat-sum-ap"),
        ],
        8,
    ));
    ctx.obarray.set_symbol_function("flat-sum-ap", sum_ap);

    reset_run_loop_max_depth();
    let res_ap = ctx
        .apply(sum_ap, vec![Value::fixnum(2000), Value::fixnum(0)])
        .expect("2000-deep bytecode apply recursion");
    assert_eq!(res_ap, Value::fixnum(2000));
    assert_eq!(
        run_loop_max_depth(),
        1,
        "bytecode apply chain must execute in a single flat Vm::run_loop"
    );

    ctx.set_variable("flat-cleanup-count", Value::fixnum(0));
    let cleanup_fn = Value::make_bytecode(make_sealed_bc(
        0,
        0,
        vec![
            Op::VarRef(0),
            Op::Add1,
            Op::VarSet(0),
            Op::Constant(1),
            Op::Return,
        ],
        vec![Value::symbol("flat-cleanup-count"), Value::fixnum(999)],
        4,
    ));
    let body_with_unwind = Value::make_bytecode(make_sealed_bc(
        0,
        0,
        vec![
            Op::Constant(0),
            Op::UnwindProtectPop,
            Op::Constant(1),
            Op::Unbind(1),
            Op::Return,
        ],
        vec![cleanup_fn, Value::fixnum(42)],
        4,
    ));

    reset_run_loop_max_depth();
    let res_uw = ctx
        .apply(body_with_unwind, vec![])
        .expect("iterative bytecode unwind-protect");
    assert_eq!(res_uw, Value::fixnum(42));
    assert_eq!(
        ctx.eval_str("flat-cleanup-count").expect("cleanup count"),
        Value::fixnum(1)
    );
    assert_eq!(
        run_loop_max_depth(),
        1,
        "bytecode Op::Unbind cleanup must execute iteratively without re-entering Vm::run_loop"
    );
}

#[test]
fn white_box_bytecode_subr_exposes_transparent_bytecode_and_runs_flat() {
    crate::test_utils::init_test_tracing();
    #[cfg(feature = "jit")]
    let _jit_off = JitOffGuard::new();

    fn sample_whitebox_bc() -> &'static ByteCodeFunction {
        static PTR: AtomicPtr<ByteCodeFunction> = AtomicPtr::new(std::ptr::null_mut());
        let cur = PTR.load(Ordering::Acquire);
        if !cur.is_null() {
            // SAFETY: 一次性泄露的只读无常量 `ByteCodeFunction`，进程生命周期内有效。
            return unsafe { &*cur };
        }
        let leaked = Box::into_raw(Box::new(make_sealed_bc(
            1,
            0,
            vec![Op::StackRef(0), Op::Add1, Op::Return],
            vec![],
            3,
        )));
        match PTR.compare_exchange(
            std::ptr::null_mut(),
            leaked,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => unsafe { &*leaked },
            Err(existing) => {
                unsafe { drop(Box::from_raw(leaked)) };
                unsafe { &*existing }
            }
        }
    }

    let mut ctx = Context::new(crate::test_utils::unit_runtime());
    let sym = intern("neovm--test-whitebox-inc");
    crate::emacs_core::eval::register_global_subr_entry(
        sym,
        crate::emacs_core::eval::SubrEntry {
            function: Some(crate::emacs_core::eval::subr_abi::SubrFn::Bytecode(
                sample_whitebox_bc,
            )),
            min_args: 1,
            max_args: Some(1),
            dispatch_kind: neovm_value::tagged::header::SubrDispatchKind::Builtin,
            interactive_spec: None,
        },
    );
    let subr_val =
        <Value as crate::emacs_core::eval::subr_abi::SubrValueExt>::subr_from_sym_id(sym);
    ctx.obarray
        .set_symbol_function("neovm--test-whitebox-inc", subr_val);

    let pred_str = ctx
        .eval_str("(list (subrp (symbol-function 'neovm--test-whitebox-inc)) (byte-code-function-p (symbol-function 'neovm--test-whitebox-inc)))")
        .map(|v| print_value(&v))
        .expect("subr predicates");
    assert_eq!(pred_str, "(t nil)");
    assert!(
        ctx.get_transparent_bytecode(Value::symbol("neovm--test-whitebox-inc"))
            .is_some()
    );

    let caller = Value::make_bytecode(make_sealed_bc(
        1,
        0,
        vec![Op::Constant(0), Op::StackRef(1), Op::Call(1), Op::Return],
        vec![Value::symbol("neovm--test-whitebox-inc")],
        4,
    ));
    reset_run_loop_max_depth();
    let out = ctx
        .apply(caller, vec![Value::fixnum(41)])
        .expect("call whitebox subr");
    assert_eq!(out, Value::fixnum(42));
    assert_eq!(run_loop_max_depth(), 1);
}

#[test]
fn manhood_regressions_unwind_override_key_description_and_mini_jit_integerp() {
    crate::test_utils::init_test_tracing();
    let mut ctx = Context::new(crate::test_utils::unit_runtime());

    let cleanup_throw = Value::make_bytecode(make_sealed_bc(
        0,
        0,
        vec![
            Op::Constant(0),
            Op::Constant(1),
            Op::Constant(2),
            Op::Call(2),
            Op::Return,
        ],
        vec![
            Value::symbol("throw"),
            Value::symbol("rescue"),
            Value::symbol("cleanup-rescued"),
        ],
        5,
    ));
    let outer_catch_fn = Value::make_bytecode(make_sealed_bc(
        0,
        0,
        vec![
            Op::Constant(0),
            Op::PushCatch(10),
            Op::Constant(1),
            Op::UnwindProtectPop,
            Op::Constant(2),
            Op::Constant(3),
            Op::Constant(4),
            Op::Call(2),
            Op::Unbind(1),
            Op::PopHandler,
            Op::Return,
        ],
        vec![
            Value::symbol("rescue"),
            cleanup_throw,
            Value::symbol("signal"),
            Value::symbol("error"),
            Value::list(vec![Value::string("orig-err")]),
        ],
        6,
    ));
    assert_eq!(
        ctx.apply(outer_catch_fn, vec![])
            .expect("cleanup throw caught by outer same-frame catch"),
        Value::symbol("cleanup-rescued")
    );

    let kd_printed = ctx
        .eval_str(
            "(list (multibyte-string-p (key-description [tab]))                    (multibyte-string-p (key-description [tab return]))                    (multibyte-string-p (key-description []))                    (multibyte-string-p (key-description [?a]))                    (multibyte-string-p (key-description [tab ?a])))",
        )
        .map(|v| print_value(&v))
        .expect("key-description multibyte flags");
    assert_eq!(kd_printed, "(nil nil nil t t)");

    let intp_bc = make_sealed_bc(
        1,
        0,
        vec![Op::StackRef(0), Op::Integerp, Op::Return],
        vec![],
        3,
    );
    let intp_val = Value::make_bytecode(intp_bc);
    ctx.obarray.set_symbol_function("neovm--test-intp", intp_val);
    let big = ctx
        .eval_str(r#"(string-to-number "999999999999999999999999999999")"#)
        .expect("parse bignum");
    crate::emacs_core::mini_jit::set_enabled_for_test(true);
    let mut last_big = Value::NIL;
    let mut last_fix = Value::NIL;
    let mut last_str = Value::NIL;
    for _ in 0..8 {
        last_big = ctx.apply(intp_val, vec![big]).expect("intp bignum");
        last_fix = ctx.apply(intp_val, vec![Value::fixnum(123)]).expect("intp fixnum");
        last_str = ctx.apply(intp_val, vec![Value::string("no")]).expect("intp str");
    }
    crate::emacs_core::mini_jit::set_enabled_for_test(false);
    assert_eq!(
        last_big,
        Value::T,
        "mini_jit Op::Integerp must return t for bignum"
    );
    assert_eq!(last_fix, Value::T);
    assert_eq!(last_str, Value::NIL);
}

struct MiniJitTestGuard;

impl MiniJitTestGuard {
    fn new() -> Self {
        crate::emacs_core::mini_jit::set_enabled_for_test(true);
        Self
    }
}

impl Drop for MiniJitTestGuard {
    fn drop(&mut self) {
        crate::emacs_core::mini_jit::set_enabled_for_test(false);
    }
}

/// 构造一个满足 MiniJIT 准入条件的 `FunctionParams::Stack` 词法字节码函数。
fn make_stack_bc(
    n_args: u16,
    max_stack: usize,
    ops: Vec<Op>,
    constants: Vec<Value>,
) -> (ByteCodeFunction, Value) {
    let tmpl = crate::emacs_core::bytecode::ArgTemplate::from(
        ((i64::from(n_args)) << 8) | i64::from(n_args),
    );
    let mut bc = ByteCodeFunction::new(crate::emacs_core::bytecode::FunctionParams::Stack(tmpl));
    bc.set_ops(ops);
    bc.set_constants(constants.into());
    bc.set_max_stack(StackDepth::for_test(max_stack));
    bc.seal_hand_assembled_ops_for_test();
    let fval = Value::make_bytecode(bc.clone());
    (bc, fval)
}

/// 回归测试：MiniJIT 的 `IrOp::Eq`（`Op::Eq` 字节码与内联 `eq` 调用）必须遵循
/// GNU Emacs `symbols-with-pos-enabled` 语义，且 `Op::Null`/`Op::Not` 不解包带位置符号。
#[test]
fn mini_jit_eq_respects_symbols_with_pos_enabled() {
    crate::test_utils::init_test_tracing();
    let mut ctx = Context::new(crate::test_utils::unit_runtime());
    let _mini_guard = MiniJitTestGuard::new();

    // 路径 1：直接走 `Op::Eq` 字节码
    let (eq_op_bc, eq_op_fn) =
        make_stack_bc(2, 4, vec![Op::StackRef(1), Op::StackRef(1), Op::Eq, Op::Return], vec![]);
    // 路径 2：经 `Op::Call(2)` 内联为 `IrOp::Eq` 的 `(eq a b)`
    let (eq_call_bc, eq_call_fn) = make_stack_bc(
        2,
        5,
        vec![
            Op::Constant(0),
            Op::StackRef(2),
            Op::StackRef(2),
            Op::Call(2),
            Op::Return,
        ],
        vec![Value::symbol("eq")],
    );
    // 路径 3：`Op::Null` 对 `(position-symbol nil 10)` 必须仍返 nil（与 GNU Emacs 31.1 一致）
    let (null_op_bc, null_op_fn) =
        make_stack_bc(1, 3, vec![Op::StackRef(0), Op::Null, Op::Return], vec![]);

    let swp_progn_1 = ctx
        .eval_str("(position-symbol 'progn 10)")
        .expect("position-symbol progn 10");
    let swp_progn_2 = ctx
        .eval_str("(position-symbol 'progn 20)")
        .expect("position-symbol progn 20");
    let swp_other = ctx
        .eval_str("(position-symbol 'other 10)")
        .expect("position-symbol other 10");
    let swp_nil_1 = ctx
        .eval_str("(position-symbol nil 10)")
        .expect("position-symbol nil 10");
    let swp_nil_2 = ctx
        .eval_str("(position-symbol nil 20)")
        .expect("position-symbol nil 20");
    let vec_a = ctx.eval_str("[1]").expect("vec a");
    let vec_b = ctx.eval_str("[1]").expect("vec b");
    let bare_progn = Value::symbol("progn");

    let run_mini = |ctx: &mut Context, bc: &ByteCodeFunction, fval: Value, args: &[Value]| -> Value {
        crate::emacs_core::mini_jit::try_call_bytecode(ctx, bc, args, fval)
            .expect("must compile and execute directly in mini_jit")
            .expect("mini_jit call must succeed without signaling")
    };

    // 验证同一份 MiniJIT 机器码在 `symbols-with-pos-enabled` 动态切换
    // `nil -> t -> nil` 时始终与 GNU Emacs 31.1 语义一致。
    for (enabled_lisp, expect_swp_eq) in [("nil", Value::NIL), ("t", Value::T), ("nil", Value::NIL)]
    {
        ctx.eval_str(&format!("(setq symbols-with-pos-enabled {enabled_lisp})"))
            .expect("toggle symbols-with-pos-enabled");
        for _ in 0..4 {
            for (bc, fn_val) in [(&eq_op_bc, eq_op_fn), (&eq_call_bc, eq_call_fn)] {
                assert_eq!(
                    run_mini(&mut ctx, bc, fn_val, &[swp_progn_1, bare_progn]),
                    expect_swp_eq,
                    "swp vs bare when symbols-with-pos-enabled={enabled_lisp}"
                );
                assert_eq!(
                    run_mini(&mut ctx, bc, fn_val, &[bare_progn, swp_progn_1]),
                    expect_swp_eq,
                    "bare vs swp when symbols-with-pos-enabled={enabled_lisp}"
                );
                assert_eq!(
                    run_mini(&mut ctx, bc, fn_val, &[swp_progn_1, swp_progn_2]),
                    expect_swp_eq,
                    "swp vs swp same sym when symbols-with-pos-enabled={enabled_lisp}"
                );
                assert_eq!(
                    run_mini(&mut ctx, bc, fn_val, &[swp_progn_1, swp_progn_1]),
                    Value::T,
                    "identical swp object must always be eq"
                );
                assert_eq!(
                    run_mini(&mut ctx, bc, fn_val, &[swp_progn_1, swp_other]),
                    Value::NIL,
                    "different symbols must never be eq"
                );
                assert_eq!(
                    run_mini(&mut ctx, bc, fn_val, &[swp_nil_1, Value::NIL]),
                    expect_swp_eq,
                    "swp(nil) vs nil when symbols-with-pos-enabled={enabled_lisp}"
                );
                assert_eq!(
                    run_mini(&mut ctx, bc, fn_val, &[Value::NIL, swp_nil_1]),
                    expect_swp_eq,
                    "nil vs swp(nil) when symbols-with-pos-enabled={enabled_lisp}"
                );
                assert_eq!(
                    run_mini(&mut ctx, bc, fn_val, &[swp_nil_1, swp_nil_2]),
                    expect_swp_eq,
                    "swp(nil) vs swp(nil) when symbols-with-pos-enabled={enabled_lisp}"
                );
                assert_eq!(
                    run_mini(&mut ctx, bc, fn_val, &[vec_a, vec_b]),
                    Value::NIL,
                    "distinct vectors must not be eq"
                );
                assert_eq!(
                    run_mini(&mut ctx, bc, fn_val, &[vec_a, vec_a]),
                    Value::T,
                    "identical vector must be eq"
                );
            }
            assert_eq!(
                run_mini(&mut ctx, &null_op_bc, null_op_fn, &[swp_nil_1]),
                Value::NIL,
                "Op::Null must not unwrap SymbolWithPos even when symbols-with-pos-enabled={enabled_lisp}"
            );
        }
    }
}

/// 回归测试：MiniJIT 经 `LispSymbol` 的 `SYM_WATCH_FN` + `WatchParkingLot` 挂表后，
/// 在已编译机器码重入宿主调用并执行 `fset` 重定义被内联符号时，
/// 64 位 `WatchSignal` 指针检查必须立刻观测到脏状态并 OSR-Exit 回退执行新定义。
#[test]
fn mini_jit_symbol_fn_watch_wakes_signal_on_reentrant_fset() {
    crate::test_utils::init_test_tracing();
    let mut ctx = Context::new(crate::test_utils::unit_runtime());
    let _mini_guard = MiniJitTestGuard::new();

    let (_v1_bc, v1_fn) = make_stack_bc(1, 3, vec![Op::StackRef(0), Op::Add1, Op::Return], vec![]);
    let (_v2_bc, v2_fn) = make_stack_bc(
        1,
        4,
        vec![Op::StackRef(0), Op::Constant(0), Op::Add, Op::Return],
        vec![Value::fixnum(100)],
    );
    ctx.obarray.set_symbol_function("mj-watch-callee", v1_fn);
    ctx.set_variable("mj-watch-v2", v2_fn);
    ctx.set_variable("mj-watch-do-redef", Value::NIL);
    ctx.eval_str(
        "(fset 'mj-watch-redef \
           (lambda () \
             (if mj-watch-do-redef \
                 (fset 'mj-watch-callee mj-watch-v2) \
               nil)))",
    )
    .expect("define mj-watch-redef");

    // 逻辑等价于 (lambda (x) (let ((r1 (mj-watch-callee x))) (mj-watch-redef) (cons r1 (mj-watch-callee x))))
    let (caller_bc, caller_fn) = make_stack_bc(
        1,
        8,
        vec![
            Op::Constant(0),
            Op::StackRef(1),
            Op::Call(1),
            Op::Constant(1),
            Op::Call(0),
            Op::DiscardN(1),
            Op::Constant(0),
            Op::StackRef(2),
            Op::Call(1),
            Op::Cons,
            Op::Return,
        ],
        vec![
            Value::symbol("mj-watch-callee"),
            Value::symbol("mj-watch-redef"),
        ],
    );

    // 第 1 轮：编译并缓存 `caller`（内联 v1，并挂入 `mj-watch-callee` 的 `SYM_WATCH_FN` 监听）。
    let r_warm = crate::emacs_core::mini_jit::try_call_bytecode(
        &mut ctx,
        &caller_bc,
        &[Value::fixnum(10)],
        caller_fn,
    )
    .expect("compile caller in mini_jit")
    .expect("warm call succeeds");
    assert_eq!(print_value(&r_warm), "(11 . 11)");

    // 第 2 轮：命中已编译机器码；中段重入宿主 `fset` 触发 `WatchSignal` 唤醒并 OSR-Exit，
    // 第一次调用走已内联的 v1 (11)，第二次调用必须看到重定义后的 v2 (110)。
    ctx.set_variable("mj-watch-do-redef", Value::T);
    let r_redef = crate::emacs_core::mini_jit::try_call_bytecode(
        &mut ctx,
        &caller_bc,
        &[Value::fixnum(10)],
        caller_fn,
    )
    .expect("hit compiled caller in mini_jit")
    .expect("reentrant fset call succeeds via OSR-Exit");
    assert_eq!(print_value(&r_redef), "(11 . 110)");

    // 第 3 轮：旧单元已被作废淘汰，重新编译/执行必须两次都走 v2 (110 . 110)。
    ctx.set_variable("mj-watch-do-redef", Value::NIL);
    let r_after = crate::emacs_core::mini_jit::try_call_bytecode(
        &mut ctx,
        &caller_bc,
        &[Value::fixnum(10)],
        caller_fn,
    )
    .expect("recompile caller in mini_jit")
    .expect("post-redef call succeeds");
    assert_eq!(print_value(&r_after), "(110 . 110)");
}
