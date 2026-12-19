//! 自标记内联浮点（`0b1111 + rotl(6)`）与 16B 装箱浮点（`0b0111`）穷举单测。

use crate::tagged::gc::{TaggedHeap, set_tagged_heap};
use crate::tagged::transport::ImmediateValue;
use crate::tagged::value::{
    FLOAT_SUBTAG_MASK, INLINE_FLOAT_EXP_COUNT, INLINE_FLOAT_EXP_MIN, INLINE_FLOAT_NEG_ZERO_BITS,
    INLINE_FLOAT_POS_ZERO_BITS, TAG_BOXED_FLOAT, TAG_FLOAT, TAG_INLINE_FLOAT, TAG_MASK,
    TaggedValue, ValueKind,
};

#[test]
fn inline_float_roundtrip_exhaustive_over_all_exponents_and_mantissa_edges() {
    let mantissas: [u64; 8] = [
        0,
        1,
        0x0000_0000_0000_000F,
        0x0000_0000_0000_003F,
        0x0008_0000_0000_0000,
        0x000A_AAAA_AAAA_AAAA,
        0x0005_5555_5555_5555,
        0x000F_FFFF_FFFF_FFFF,
    ];
    let mut inline_count = 0usize;
    let mut spilled_count = 0usize;

    for sign in [0u64, 1u64] {
        for exp in 0u64..2048u64 {
            for &mant in &mantissas {
                let bits = (sign << 63) | (exp << 52) | mant;
                let f = f64::from_bits(bits);
                let in_normal_range =
                    exp >= INLINE_FLOAT_EXP_MIN && exp < INLINE_FLOAT_EXP_MIN + INLINE_FLOAT_EXP_COUNT;
                let is_signed_zero = exp == 0 && mant == 0;
                let expect_inline = in_normal_range || is_signed_zero;

                let encoded = TaggedValue::from_f64_inline(f);
                assert_eq!(
                    encoded.is_some(),
                    expect_inline,
                    "sign={sign} exp={exp:#x} mant={mant:#x} f={f:?}"
                );

                if let Some(v) = encoded {
                    inline_count += 1;
                    assert!(v.is_float());
                    assert!(v.is_inline_float());
                    assert!(!v.is_boxed_float());
                    assert!(!v.is_heap_object());
                    assert!(v.as_float_ptr().is_none());
                    assert!(v.heap_ptr().is_none());
                    assert_eq!(v.bits() & TAG_MASK, TAG_FLOAT);
                    assert_eq!(v.bits() & FLOAT_SUBTAG_MASK, TAG_INLINE_FLOAT);
                    assert!(matches!(v.kind(), ValueKind::Float));
                    assert_eq!(
                        v.xfloat().to_bits(),
                        bits,
                        "bit-exact decode mismatch for sign={sign} exp={exp:#x} mant={mant:#x}"
                    );
                    assert_eq!(TaggedValue::try_immediate_from_bits(v.bits()).map(|x| x.bits()), Some(v.bits()));
                    assert!(ImmediateValue::try_from(v).is_ok());
                } else {
                    spilled_count += 1;
                }
            }
        }
    }

    assert_eq!(inline_count, 2 * (127 * 8 + 1));
    assert_eq!(spilled_count, 2 * 2048 * 8 - inline_count);
}

#[test]
fn inline_float_signed_zeros_distinct_and_preserved() {
    let pos_zero = TaggedValue::from_f64_inline(0.0).expect("+0.0 must be inline");
    let neg_zero = TaggedValue::from_f64_inline(-0.0).expect("-0.0 must be inline");
    assert_eq!(pos_zero.bits(), INLINE_FLOAT_POS_ZERO_BITS);
    assert_eq!(neg_zero.bits(), INLINE_FLOAT_NEG_ZERO_BITS);
    assert_ne!(pos_zero.bits(), neg_zero.bits());
    assert_eq!(pos_zero.xfloat().to_bits(), 0.0_f64.to_bits());
    assert_eq!(neg_zero.xfloat().to_bits(), (-0.0_f64).to_bits());
    assert!(pos_zero.xfloat().is_sign_positive());
    assert!(neg_zero.xfloat().is_sign_negative());
}

#[test]
fn make_float_allocates_zero_heap_slots_for_inline_and_boxes_extremes() {
    let mut heap = TaggedHeap::new();
    set_tagged_heap(&mut heap);
    let bytes_before = heap.bytes_since_gc_exact();

    for &x in &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        std::f64::consts::PI,
        -std::f64::consts::E,
        f64::from_bits(INLINE_FLOAT_EXP_MIN << 52),
        f64::from_bits(((INLINE_FLOAT_EXP_MIN + INLINE_FLOAT_EXP_COUNT - 1) << 52) | 0x000F_FFFF_FFFF_FFFF),
    ] {
        let v = TaggedValue::make_float(x);
        assert!(v.is_inline_float(), "expected inline float for {x:?}");
        assert_eq!(v.xfloat().to_bits(), x.to_bits());
    }
    assert_eq!(
        heap.bytes_since_gc_exact(),
        bytes_before,
        "内联浮点不应分配任何 float_arena 槽位"
    );

    // 极端指数、亚正规数、Inf 与 NaN 回落到 16B 对齐堆 FloatObj (`0b0111`)
    for &x in &[
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        1e-300,
        1e100,
        -1e308,
        f64::from_bits(1), // 最小亚正规数
        f64::from_bits((INLINE_FLOAT_EXP_MIN - 1) << 52), // 紧邻下界 2^-63
        f64::from_bits((INLINE_FLOAT_EXP_MIN + INLINE_FLOAT_EXP_COUNT) << 52), // 紧邻上界 2^65
    ] {
        let v = TaggedValue::make_float(x);
        assert!(v.is_float());
        assert!(v.is_boxed_float(), "expected boxed float for {x:?}");
        assert!(!v.is_inline_float());
        assert!(v.is_heap_object());
        assert_eq!(v.bits() & FLOAT_SUBTAG_MASK, TAG_BOXED_FLOAT);
        let ptr = v.as_float_ptr().expect("boxed float must have FloatObj ptr");
        assert_eq!(ptr as usize & FLOAT_SUBTAG_MASK, 0, "FloatObj must be 16B aligned");
        assert_eq!(v.xfloat().to_bits(), x.to_bits());
        assert!(ImmediateValue::try_from(v).is_err());
    }
    assert!(heap.bytes_since_gc_exact() > bytes_before);
}
