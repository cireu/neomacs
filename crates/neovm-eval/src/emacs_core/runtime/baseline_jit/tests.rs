//! Baseline JIT（`dynasm-rs` 模板后端）与 Tier-0 VM 对拍单元测试。

use super::*;
use crate::emacs_core::bytecode::value_api::TaggedValueBytecodeExt as _;
use crate::emacs_core::bytecode::{ArgTemplate, ByteCodeFunctionExt as _, Op, StackDepth};
use neovm_value::tagged::header::LispValueVec;
use neovm_value::value::Value;

/// 构造一个已封装且通过静态栈深校验的词法字节码函数。
fn make_verified_bc(
    n_args: u16,
    max_stack: usize,
    ops: Vec<Op>,
    constants: Vec<Value>,
) -> (ByteCodeFunction, Value) {
    let tmpl = ArgTemplate::from(((i64::from(n_args)) << 8) | i64::from(n_args));
    let mut bc = ByteCodeFunction::new(FunctionParams::Stack(tmpl));
    bc.set_ops(ops);
    bc.set_constants(constants.into());
    bc.set_max_stack(StackDepth::for_test(max_stack));
    bc.seal_hand_assembled_ops_for_test();
    bc.refresh_stack_verification();
    assert!(
        bc.executes_verified_ops(),
        "test bytecode must pass stack verifier"
    );
    let fval = Value::make_bytecode(bc.clone());
    (bc, fval)
}

/// 同一字节码分别在 Tier-0 VM 与 Baseline JIT 上执行，校验返回值完全一致（或同为报错）。
fn assert_parity(
    ctx: &mut Context,
    bc: &ByteCodeFunction,
    fval: Value,
    args: &[Value],
) -> EvalResult {
    set_enabled_for_test(false);
    let vm_res = {
        let mut vm = Vm::from_context(ctx);
        vm.execute_with_func_value(bc, args.to_vec(), fval)
    };
    set_enabled_for_test(true);
    let jit_res = try_call_bytecode(ctx, bc, args, fval)
        .expect("baseline_jit must compile verified bytecode when test-enabled");
    set_enabled_for_test(false);

    match (&vm_res, &jit_res) {
        (Ok(a), Ok(b)) => {
            assert!(
                neovm_value::value::equal_value(a, b, 0),
                "VM={a:?} vs BaselineJIT={b:?} mismatch for args={args:?}"
            );
        }
        (Err(e1), Err(e2)) => {
            assert_eq!(
                format!("{e1:?}"),
                format!("{e2:?}"),
                "error mismatch for args={args:?}"
            );
        }
        _ => panic!("outcome mismatch: VM={vm_res:?} vs BaselineJIT={jit_res:?}"),
    }
    jit_res
}

#[test]
#[cfg(target_arch = "x86_64")]
fn baseline_arith_fixnum_overflow_and_float_parity() {
    let mut ctx = Context::new(crate::test_utils::unit_runtime());
    // (lambda (a b) (+ a b))
    let (bc_add, fv_add) = make_verified_bc(
        2,
        4,
        vec![Op::StackRef(1), Op::StackRef(1), Op::Add, Op::Return],
        vec![],
    );
    let r1 = assert_parity(&mut ctx, &bc_add, fv_add, &[Value::fixnum(10), Value::fixnum(32)]).unwrap();
    assert_eq!(r1, Value::fixnum(42));
    // 62 位 fixnum 正溢出 → bignum（原位慢路径，零 OSR）
    assert_parity(
        &mut ctx,
        &bc_add,
        fv_add,
        &[Value::fixnum(Value::MOST_POSITIVE_FIXNUM), Value::fixnum(1)],
    )
    .unwrap();
    // 62 位 fixnum 负溢出 → bignum
    assert_parity(
        &mut ctx,
        &bc_add,
        fv_add,
        &[Value::fixnum(Value::MOST_NEGATIVE_FIXNUM), Value::fixnum(-1)],
    )
    .unwrap();
    // 浮点混合加法
    assert_parity(
        &mut ctx,
        &bc_add,
        fv_add,
        &[Value::fixnum(3), Value::make_float(1.5)],
    )
    .unwrap();

    // (lambda (a) (- a)) 测试 MOST_NEGATIVE_FIXNUM 取反溢出
    let (bc_neg, fv_neg) = make_verified_bc(1, 3, vec![Op::StackRef(0), Op::Negate, Op::Return], vec![]);
    assert_parity(&mut ctx, &bc_neg, fv_neg, &[Value::fixnum(7)]).unwrap();
    assert_parity(
        &mut ctx,
        &bc_neg,
        fv_neg,
        &[Value::fixnum(Value::MOST_NEGATIVE_FIXNUM)],
    )
    .unwrap();

    // (lambda (a b) (* a b)) 含 62 位乘法溢出
    let (bc_mul, fv_mul) = make_verified_bc(
        2,
        4,
        vec![Op::StackRef(1), Op::StackRef(1), Op::Mul, Op::Return],
        vec![],
    );
    assert_parity(&mut ctx, &bc_mul, fv_mul, &[Value::fixnum(-6), Value::fixnum(7)]).unwrap();
    assert_parity(
        &mut ctx,
        &bc_mul,
        fv_mul,
        &[Value::fixnum(1 << 40), Value::fixnum(1 << 40)],
    )
    .unwrap();
}

#[test]
#[cfg(target_arch = "x86_64")]
fn baseline_car_cdr_and_safe_variants_zero_osr() {
    let mut ctx = Context::new(crate::test_utils::unit_runtime());
    let pair = Value::cons(Value::fixnum(11), Value::fixnum(22));

    let (bc_car, fv_car) = make_verified_bc(1, 2, vec![Op::StackRef(0), Op::Car, Op::Return], vec![]);
    let (bc_cdr, fv_cdr) = make_verified_bc(1, 2, vec![Op::StackRef(0), Op::Cdr, Op::Return], vec![]);
    let (bc_cars, fv_cars) =
        make_verified_bc(1, 2, vec![Op::StackRef(0), Op::CarSafe, Op::Return], vec![]);
    let (bc_cdrs, fv_cdrs) =
        make_verified_bc(1, 2, vec![Op::StackRef(0), Op::CdrSafe, Op::Return], vec![]);

    assert_eq!(assert_parity(&mut ctx, &bc_car, fv_car, &[pair]).unwrap(), Value::fixnum(11));
    assert_eq!(assert_parity(&mut ctx, &bc_car, fv_car, &[Value::NIL]).unwrap(), Value::NIL);
    assert!(assert_parity(&mut ctx, &bc_car, fv_car, &[Value::fixnum(9)]).is_err());

    assert_eq!(assert_parity(&mut ctx, &bc_cdr, fv_cdr, &[pair]).unwrap(), Value::fixnum(22));
    assert_eq!(assert_parity(&mut ctx, &bc_cdr, fv_cdr, &[Value::NIL]).unwrap(), Value::NIL);
    assert!(assert_parity(&mut ctx, &bc_cdr, fv_cdr, &[Value::fixnum(9)]).is_err());

    // CarSafe / CdrSafe 对任意非 cons 均直接返回 NIL，绝不报错也绝不 OSR
    assert_eq!(assert_parity(&mut ctx, &bc_cars, fv_cars, &[pair]).unwrap(), Value::fixnum(11));
    assert_eq!(assert_parity(&mut ctx, &bc_cars, fv_cars, &[Value::NIL]).unwrap(), Value::NIL);
    assert_eq!(assert_parity(&mut ctx, &bc_cars, fv_cars, &[Value::fixnum(9)]).unwrap(), Value::NIL);

    assert_eq!(assert_parity(&mut ctx, &bc_cdrs, fv_cdrs, &[pair]).unwrap(), Value::fixnum(22));
    assert_eq!(assert_parity(&mut ctx, &bc_cdrs, fv_cdrs, &[Value::NIL]).unwrap(), Value::NIL);
    assert_eq!(assert_parity(&mut ctx, &bc_cdrs, fv_cdrs, &[Value::fixnum(9)]).unwrap(), Value::NIL);
}

#[test]
#[cfg(target_arch = "x86_64")]
fn baseline_loop_and_aref_and_handlers_parity() {
    let mut ctx = Context::new(crate::test_utils::unit_runtime());
    // 累加循环 (>300 轮，覆盖回边 quit_counter 256 步翻转)：
    // (lambda (n) (let ((i 0) (s 0)) (while (< i n) (setq s (+ s i)) (setq i (1+ i))) s))
    // 栈布局：[n, i, s] -> n=StackRef(2), i=StackRef(1), s=StackRef(0)
    let (bc_sum, fv_sum) = make_verified_bc(
        1,
        6,
        vec![
            Op::Constant(0), // 0: push i=0
            Op::Constant(0), // 1: push s=0
            Op::StackRef(1), // 2: loop head -> push i
            Op::StackRef(3), // 3: push n
            Op::Lss,         // 4: (< i n)
            Op::GotoIfNil(14), // 5: break
            Op::StackRef(0), // 6: push s
            Op::StackRef(2), // 7: push i
            Op::Add,         // 8: (+ s i)
            Op::StackSet(1), // 9: s = (+ s i)
            Op::StackRef(1), // 10: push i
            Op::Add1,        // 11: (1+ i)
            Op::StackSet(2), // 12: i = (1+ i)
            Op::Goto(2),     // 13: back-edge
            Op::StackRef(0), // 14: result s
            Op::Return,      // 15
        ],
        vec![Value::fixnum(0)],
    );
    let r = assert_parity(&mut ctx, &bc_sum, fv_sum, &[Value::fixnum(400)]).unwrap();
    assert_eq!(r, Value::fixnum(400 * 399 / 2));

    // Aref：普通 vector 快路径 + 字符串慢路径 + 越界报错
    let (bc_aref, fv_aref) = make_verified_bc(
        2,
        4,
        vec![Op::StackRef(1), Op::StackRef(1), Op::Aref, Op::Return],
        vec![],
    );
    let vec_val = Value::vector(vec![Value::fixnum(10), Value::fixnum(20), Value::fixnum(30)]);
    let str_val = Value::string("ABC");
    assert_eq!(
        assert_parity(&mut ctx, &bc_aref, fv_aref, &[vec_val, Value::fixnum(1)]).unwrap(),
        Value::fixnum(20)
    );
    assert_eq!(
        assert_parity(&mut ctx, &bc_aref, fv_aref, &[str_val, Value::fixnum(2)]).unwrap(),
        Value::fixnum('C' as i64)
    );
    assert!(assert_parity(&mut ctx, &bc_aref, fv_aref, &[vec_val, Value::fixnum(9)]).is_err());

    // 同帧 condition-case 捕获 (car 123) 的 wrong-type-argument，零 OSR 原地跳转至 handler PC
    let (bc_cc, fv_cc) = make_verified_bc(
        1,
        4,
        vec![
            Op::PushConditionCase(5), // 0: handler -> pc 5
            Op::StackRef(0),          // 1: push arg
            Op::Car,                  // 2: 传入非 list 时报错
            Op::PopHandler,           // 3
            Op::Return,               // 4
            Op::Pop,                  // 5: 丢弃 err 绑定
            Op::Constant(0),          // 6: 返回兜底值 999
            Op::Return,               // 7
        ],
        vec![Value::fixnum(999)],
    );
    let pair = Value::cons(Value::fixnum(77), Value::NIL);
    assert_eq!(assert_parity(&mut ctx, &bc_cc, fv_cc, &[pair]).unwrap(), Value::fixnum(77));
    assert_eq!(
        assert_parity(&mut ctx, &bc_cc, fv_cc, &[Value::fixnum(123)]).unwrap(),
        Value::fixnum(999)
    );
}
