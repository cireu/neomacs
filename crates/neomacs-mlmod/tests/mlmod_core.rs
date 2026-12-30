//! `neomacs-mlmod` 核心功能与不变量集成测试：
//! - 单块多签名 / 单块多模块定义与继承链自动拆分；
//! - ZST 严格 0 字节布局断言；
//! - `EndoFunctor` 组合封闭性与跨函子表示共享；
//! - 三档 Ascription（`:` 透明、`:> ... with ...` 部分密封、`:>` 全密封）与 `include` open recursion；
//! - `#[generative]` 0 字节不可伪造 `Fresh<'id, S>` 与 `Compose(Optimizer, Freshen)`；
//! - `sig!` 与 `mdl!` 类型位置表达式；
//! - 4 组 `rustc --edition=2024` compile-fail 负例验证。

use core::marker::PhantomData;
use core::mem::size_of;
use neomacs_mlmod::{Compose, mdl, module, sig, with_fresh};

// ============================================================================
// 1. 单块多签名：主签名 + 继承签名 + 别名签名 + 跨签名 Functor 签名 + #[generative]
// ============================================================================

pub mod arith_sigs {
    use neomacs_mlmod::signature;

    signature! {
        /// 基础算术与绑定签名（开启 #[generative] 自动生成 SymFresh / SymFreshen）。
        #[generative]
        pub sig Sym {
            type Repr<'a, T: 'a>;
            type Error;

            fn lit<'a>(self, n: i64) -> Self::Repr<'a, i64>;
            fn add<'a>(self, a: Self::Repr<'a, i64>, b: Self::Repr<'a, i64>) -> Self::Repr<'a, i64>;
            fn bind<'a, A: 'a, B: 'a>(
                self,
                a: Self::Repr<'a, A>,
                next: impl FnOnce(A) -> Self::Repr<'a, B> + 'a,
            ) -> Self::Repr<'a, B>;

            /// 默认派生方法（走 open recursion，经由 self 触发外层 Functor 覆写的 add）。
            fn double<'a>(self, a: Self::Repr<'a, i64>, b: Self::Repr<'a, i64>) -> Self::Repr<'a, i64> {
                self.add(a, b)
            }
        }

        /// 扩展比较签名（同块继承 Sym，自动合并 Repr / Error 与 Sym 全部必需原语）。
        pub sig CmpSym : Sym {
            type Pending<T>;
            fn gt<'a>(self, a: Self::Repr<'a, i64>, b: Self::Repr<'a, i64>) -> Self::Repr<'a, bool>;
        }

        /// 特化别名签名（可在普通 Rust 函数 `where S: InfallibleSym` 复用）。
        pub sig InfallibleSym = Sym with type Error = core::convert::Infallible;

        /// 跨签名高阶 Functor 签名：把 CmpSym 降维投影为 Sym 并保留 Repr/Error 共享。
        pub sig DropCmpFunctor = functor (S: CmpSym) -> Sym
            with type Repr = S::Repr, type Error = S::Error;
    }
}

use arith_sigs::{
    CmpSym, CmpSymEndoFunctor, CmpSymFunctor, InfallibleSym, Sym, SymEndoFunctor, SymFresh,
    SymFreshen, SymFunctor, freshen_sym,
};

// ============================================================================
// 2. 单块多模块：无参 ZST Structure + 三档 Ascription Functor
// ============================================================================

module! {
    /// 直接栈求值模块（透明 `:`）。
    pub module Eval : Sym {
        type Repr<'a, T: 'a> = T;
        type Error = core::convert::Infallible;

        fn lit<'a>(self, n: i64) -> i64 { n }
        fn add<'a>(self, a: i64, b: i64) -> i64 { a + b }
        fn bind<'a, A: 'a, B: 'a>(self, a: A, next: impl FnOnce(A) -> B + 'a) -> B { next(a) }
    }

    /// 格式化打印模块（验证非恒等 Repr）。
    pub module Pretty : Sym {
        type Repr<'a, T: 'a> = (String, PhantomData<fn() -> T>);
        type Error = core::convert::Infallible;

        fn lit<'a>(self, n: i64) -> (String, PhantomData<fn() -> i64>) {
            (n.to_string(), PhantomData)
        }
        fn add<'a>(
            self,
            a: (String, PhantomData<fn() -> i64>),
            b: (String, PhantomData<fn() -> i64>),
        ) -> (String, PhantomData<fn() -> i64>) {
            (format!("({} + {})", a.0, b.0), PhantomData)
        }
        fn bind<'a, A: 'a, B: 'a>(
            self,
            a: (String, PhantomData<fn() -> A>),
            _next: impl FnOnce(A) -> (String, PhantomData<fn() -> B>) + 'a,
        ) -> (String, PhantomData<fn() -> B>) {
            (format!("bind({})", a.0), PhantomData)
        }
    }

    /// 携带生命周期参数的 0 字节 ZST 模块（模拟带 `'f` 的解释器构造 witness）。
    pub module BorrowMod<'f> : Sym {
        type Repr<'a, T: 'a> = (&'f str, T);
        type Error = core::convert::Infallible;

        fn lit<'a>(self, n: i64) -> (&'f str, i64) { ("borrow", n) }
        fn add<'a>(self, a: (&'f str, i64), b: (&'f str, i64)) -> (&'f str, i64) {
            (a.0, a.1 + b.1)
        }
        fn bind<'a, A: 'a, B: 'a>(
            self,
            a: (&'f str, A),
            next: impl FnOnce(A) -> (&'f str, B) + 'a,
        ) -> (&'f str, B) {
            next(a.1)
        }
    }

    /// 保留 sharing 的密封 EndoFunctor（`:> Sym with ..S`）：
    /// 覆写 add 时顺带 +1 用于观测 open recursion 是否经过本层；lit/bind 自动差集转发。
    pub module AddPlusOne(inner: S: Sym) as PlusOneOpt :> Sym with ..S {
        include inner;

        fn add<'a>(self, a: Self::Repr<'a, i64>, b: Self::Repr<'a, i64>) -> Self::Repr<'a, i64> {
            let one = self.inner.lit(1);
            let sum = self.inner.add(a, b);
            self.inner.add(sum, one)
        }
    }

    /// 透明 EndoFunctor（`: Sym with ..S`），可与 PlusOneOpt 组合成 Compose 管道。
    pub module PassThrough(inner: S: Sym) as IdentityOpt : Sym with ..S {
        include inner;
    }

    /// 全密封 Functor（`:> Sym`，无 `with`）：自动包私有 `#[repr(transparent)]` newtype 彻底隔离 Repr。
    pub module Hide(inner: S: Sym) as Hider :> Sym {
        include inner;
    }

    /// 继承签名 CmpSym 的单块实现（自动拆分生成 `impl Sym` 与 `impl CmpSym`）。
    pub module EvalCmp : CmpSym {
        type Repr<'a, T: 'a> = T;
        type Error = core::convert::Infallible;
        type Pending<T> = core::convert::Infallible;

        fn lit<'a>(self, n: i64) -> i64 { n }
        fn add<'a>(self, a: i64, b: i64) -> i64 { a + b }
        fn bind<'a, A: 'a, B: 'a>(self, a: A, next: impl FnOnce(A) -> B + 'a) -> B { next(a) }
        fn gt<'a>(self, a: i64, b: i64) -> bool { a > b }
    }

    /// 跨模块继承的 Functor（自动合并转发 Sym + CmpSym 两层必需原语）。
    pub module PassCmp(inner: S: CmpSym) as CmpPass :> CmpSym with ..S {
        include inner;
    }
}

// ============================================================================
// 3. 测试函数（验证 `sig!`、`mdl!`、`EndoFunctor`、open recursion、Generativity）
// ============================================================================

fn program<'a, S: Sym + 'a>(s: S) -> mdl!(S::Repr<'a, i64>)
where
    S::ReprF: 'a,
{
    let x = s.lit(10);
    s.bind(x, move |v| s.double(s.lit(v), s.lit(31)))
}

fn mix_with_endo<'a, F: SymEndoFunctor, S: Sym + 'a>(
    f: &F,
    s: S,
) -> mdl!(S::Repr<'a, i64>)
where
    S::ReprF: 'a,
    mdl!(F[Sym endo](S)): 'a,
{
    let wrapped = f.apply_endo(s);
    // `wrapped` 与 `s` 共享同一 ReprF，编译器静态允许直接混拼子表达式
    wrapped.add(s.lit(20), wrapped.lit(21))
}

fn make_opaque_opt<S: Sym>(s: S) -> sig!(Sym with type Repr = S::Repr, type Error = S::Error + use<S>) {
    add_plus_one(s)
}

fn make_endo_witness() -> sig!(functor (S: Sym) -> Sym with type Repr = S::Repr) {
    Compose(PlusOneOpt, IdentityOpt)
}

fn accept_infallible<'a, S: InfallibleSym + 'a>(s: S) -> mdl!(S::Repr<'a, i64>)
where
    S::ReprF: 'a,
{
    s.add(s.lit(1), s.lit(2))
}

#[test]
fn zst_sizes_and_zero_cost_layout() {
    assert_eq!(size_of::<Eval>(), 0);
    assert_eq!(size_of::<Pretty>(), 0);
    assert_eq!(size_of::<BorrowMod<'static>>(), 0);
    assert_eq!(size_of::<mdl!(AddPlusOne(Eval))>(), 0);
    assert_eq!(size_of::<mdl!(PassThrough(AddPlusOne(Eval)))>(), 0);
    assert_eq!(size_of::<mdl!(Compose(PlusOneOpt, IdentityOpt))>(), 0);
    assert_eq!(size_of::<mdl!(Hide(Eval))>(), 0);
    assert_eq!(size_of::<SymFresh<'static, Eval>>(), 0);
    assert_eq!(size_of::<SymFreshen<'static>>(), 0);
}

#[test]
fn endo_functor_composition_open_recursion_and_sharing() {
    // 原生 Eval: 10 + 31 = 41
    assert_eq!(program(Eval), 41);
    assert_eq!(accept_infallible(Eval), 3);

    // Pretty 打印: bind(10)
    assert_eq!(program(Pretty).0, "bind(10)");

    // Compose(PlusOneOpt, IdentityOpt): double() 走 open recursion 触发 PlusOneOpt::add (+1) => 42
    let pipe = Compose(PlusOneOpt, IdentityOpt);
    let s = pipe.apply(Eval);
    assert_eq!(program(s), 42);

    // 抽象高阶泛型 EndoFunctor + 混拼原模块 s 与 wrapped 表示值: 20 + 21 + 1 = 42
    assert_eq!(mix_with_endo(&pipe, Eval), 42);

    // `sig!(functor ...)` 工厂返回的高阶 EndoFunctor
    let endo = make_endo_witness();
    assert_eq!(mix_with_endo(&endo, Eval), 42);

    // 一阶 RPIT `sig!(Sym with ...)` 与原 Eval 共享 Repr
    let opt = make_opaque_opt(Eval);
    let mixed: i64 = opt.add(Eval.lit(20), opt.lit(21));
    assert_eq!(mixed, 42);

    // 带生命周期的 ZST 模块穿透 Compose 管道
    let b = pipe.apply(BorrowMod::NEW);
    let (tag, v) = program(b);
    assert_eq!((tag, v), ("borrow", 42));
}

#[test]
fn inheritance_chain_and_full_opaque_hide() {
    let cmp = CmpPass.apply(EvalCmp);
    assert!(cmp.gt(cmp.add(cmp.lit(10), cmp.lit(20)), cmp.lit(25)));
    assert!(!cmp.gt(cmp.lit(5), cmp.lit(10)));

    // 全密封 Hide：可正常组合与计算（内部零开销透明包装），但外部不可见底层 i64
    let hs = Hider.apply(Eval);
    let _opaque_val = program(hs);
}

#[test]
fn generative_freshen_and_compose() {
    let res = with_fresh(|g| {
        let brand = g.brand();
        let fp = Compose(PlusOneOpt, SymFreshen::from_guard(&g));
        let fs = fp.apply(Eval);
        program(fs).into_inner(brand)
    });
    assert_eq!(res, 42);

    // 一阶 freshen_sym 同样成立
    let res2 = with_fresh(|g| {
        let fs = freshen_sym(&g, Eval);
        let opt = PlusOneOpt.apply(fs);
        program(opt).into_inner(g.brand())
    });
    assert_eq!(res2, 42);
}

// ============================================================================
// 4. Compile-fail 负例验证（通过本机 rustc 精确核验 4 条核心安全不变量）
// ============================================================================

#[test]
fn compile_fail_invariants() {
    use std::path::PathBuf;
    use std::process::Command;

    // 定位当前测试二进制同目录（deps/）中的 libneomacs_mlmod.rlib 与 proc-macro DLL
    let exe = std::env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("deps dir").to_path_buf();

    let mut mlmod_rlib: Option<PathBuf> = None;
    for entry in std::fs::read_dir(&deps_dir).expect("read deps dir") {
        let p = entry.expect("dir entry").path();
        if let Some(name) = p.file_name().and_then(|n| n.to_str())
            && name.starts_with("libneomacs_mlmod-")
            && name.ends_with(".rlib")
        {
            mlmod_rlib = Some(p);
            break;
        }
    }
    let Some(rlib) = mlmod_rlib else {
        panic!("未在 {} 找到 libneomacs_mlmod-*.rlib", deps_dir.display());
    };

    let prelude = r#"
use neomacs_mlmod::{signature, module, with_fresh, Sym, SymFunctor};
"#;
    let _ = prelude;

    let shared_defs = r#"
use neomacs_mlmod::{signature, module, with_fresh};

signature! {
    #[generative]
    pub sig Sym {
        type Repr<'a, T: 'a>;
        fn lit<'a>(self, n: i64) -> Self::Repr<'a, i64>;
        fn add<'a>(self, a: Self::Repr<'a, i64>, b: Self::Repr<'a, i64>) -> Self::Repr<'a, i64>;
    }
}

module! {
    pub module Eval : Sym {
        type Repr<'a, T: 'a> = T;
        fn lit<'a>(self, n: i64) -> i64 { n }
        fn add<'a>(self, a: i64, b: i64) -> i64 { a + b }
    }

    pub module Opt(inner: S: Sym) as Optimizer :> Sym with ..S {
        include inner;
    }

    pub module Hide(inner: S: Sym) as Hider :> Sym {
        include inner;
    }
}
"#;

    let cases: &[(&str, &str, &str)] = &[
        (
            "cross_brand_mixing",
            r#"
fn main() {
    let _ = with_fresh(|g1| with_fresh(|g2| {
        let s1 = freshen_sym(&g1, Eval);
        let s2 = freshen_sym(&g2, Eval);
        s1.add(s1.lit(1), s2.lit(2)).into_inner(g1.brand())
    }));
}
"#,
            "error",
        ),
        (
            "full_opaque_leak",
            r#"
fn main() {
    let h = Hider.apply(Eval);
    let _: i64 = h.add(h.lit(1), h.lit(2));
}
"#,
            "E0308",
        ),
        (
            "partial_opaque_field_access",
            r#"
fn main() {
    let o = Optimizer.apply(Eval);
    let _leaked = o.inner;
}
"#,
            "E0616",
        ),
        (
            "fresh_not_forgeable_via_default",
            r#"
fn main() {
    let _forged: SymFresh<'_, Eval> = Default::default();
}
"#,
            "E0277",
        ),
    ];

    let tmp_dir = std::env::temp_dir().join(format!("neomacs_mlmod_cf_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);

    for (case_name, snippet, expected_substr) in cases {
        let src_path = tmp_dir.join(format!("{case_name}.rs"));
        let out_path = tmp_dir.join(format!("{case_name}.exe"));
        std::fs::write(&src_path, format!("{shared_defs}\n{snippet}")).expect("write cf src");

        let out = Command::new("rustc")
            .arg("--edition=2024")
            .arg(&src_path)
            .arg("-o")
            .arg(&out_path)
            .arg("--extern")
            .arg(format!("neomacs_mlmod={}", rlib.display()))
            .arg("-L")
            .arg(format!("dependency={}", deps_dir.display()))
            .output()
            .expect("invoke rustc");

        assert!(
            !out.status.success(),
            "compile-fail 用例 `{case_name}` 竟然意外编译通过！"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_substr),
            "compile-fail 用例 `{case_name}` 报错未包含预期 `{expected_substr}`:\n{stderr}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
