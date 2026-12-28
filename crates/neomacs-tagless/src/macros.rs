//! 纯 `macro_rules!` GAT Tagless Final 批量生成宏集合。

/// 内部卫生 TT 替换器：将任意原生 token 序列中的 `Self` 替换为指定解释器标识符（通常为 `__Interp`），
/// 递归穿透 `(...)`、`[...]`、`{...}` 分组。因所有类型与 `where` 均以原生 `tt` 捕获（避免 `:ty`
/// 片段不透明），可完整改写 `Self::Dep`、`Option<Self::Time>`、`&'a mut IncSlot<T, Self::Dep, K>`、
/// `impl FnOnce(&mut Self, ...)` 与复杂 `where` 子句中任意位置的 `Self`。
#[doc(hidden)]
#[macro_export]
macro_rules! __tagless_subst_self {
    // 1 步快路径：覆盖 80% 以上常见简单类型（空、`()`、`Self`、单标识符），大幅压低宏递归深度。
    ($to:ident; [] => $cb:path [$($cb_args:tt)*]) => {
        $cb!($($cb_args)* []);
    };
    ($to:ident; [()] => $cb:path [$($cb_args:tt)*]) => {
        $cb!($($cb_args)* [()]);
    };
    ($to:ident; [Self] => $cb:path [$($cb_args:tt)*]) => {
        $cb!($($cb_args)* [$to]);
    };
    ($to:ident; [Self :: $assoc:ident] => $cb:path [$($cb_args:tt)*]) => {
        $cb!($($cb_args)* [$to :: $assoc]);
    };
    ($to:ident; [$single:ident] => $cb:path [$($cb_args:tt)*]) => {
        $cb!($($cb_args)* [$single]);
    };
    ($to:ident; [($a:ident, $b:ident)] => $cb:path [$($cb_args:tt)*]) => {
        $cb!($($cb_args)* [($a, $b)]);
    };

    // 通用递归入口。
    ($to:ident; [$($input:tt)*] => $cb:path [$($cb_args:tt)*]) => {
        $crate::__tagless_subst_self!(@munch $to [] [$($input)*] => $cb [$($cb_args)*]);
    };

    (@munch $to:ident [$($out:tt)*] [] => $cb:path [$($cb_args:tt)*]) => {
        $cb!($($cb_args)* [$($out)*]);
    };

    (@munch $to:ident [$($out:tt)*] [Self $($rest:tt)*] => $cb:path [$($cb_args:tt)*]) => {
        $crate::__tagless_subst_self!(@munch $to [$($out)* $to] [$($rest)*] => $cb [$($cb_args)*]);
    };

    (@munch $to:ident [$($out:tt)*] [($($inner:tt)*) $($rest:tt)*] => $cb:path [$($cb_args:tt)*]) => {
        $crate::__tagless_subst_self!(
            @munch $to [] [$($inner)*]
            => $crate::__tagless_subst_self [@wrap_paren $to [$($out)*] [$($rest)*] => $cb [$($cb_args)*]]
        );
    };
    (@wrap_paren $to:ident [$($out:tt)*] [$($rest:tt)*] => $cb:path [$($cb_args:tt)*] [$($mapped:tt)*]) => {
        $crate::__tagless_subst_self!(@munch $to [$($out)* ($($mapped)*)] [$($rest)*] => $cb [$($cb_args)*]);
    };

    (@munch $to:ident [$($out:tt)*] [[$($inner:tt)*] $($rest:tt)*] => $cb:path [$($cb_args:tt)*]) => {
        $crate::__tagless_subst_self!(
            @munch $to [] [$($inner)*]
            => $crate::__tagless_subst_self [@wrap_bracket $to [$($out)*] [$($rest)*] => $cb [$($cb_args)*]]
        );
    };
    (@wrap_bracket $to:ident [$($out:tt)*] [$($rest:tt)*] => $cb:path [$($cb_args:tt)*] [$($mapped:tt)*]) => {
        $crate::__tagless_subst_self!(@munch $to [$($out)* [$($mapped)*]] [$($rest)*] => $cb [$($cb_args)*]);
    };

    (@munch $to:ident [$($out:tt)*] [{$($inner:tt)*} $($rest:tt)*] => $cb:path [$($cb_args:tt)*]) => {
        $crate::__tagless_subst_self!(
            @munch $to [] [$($inner)*]
            => $crate::__tagless_subst_self [@wrap_brace $to [$($out)*] [$($rest)*] => $cb [$($cb_args)*]]
        );
    };
    (@wrap_brace $to:ident [$($out:tt)*] [$($rest:tt)*] => $cb:path [$($cb_args:tt)*] [$($mapped:tt)*]) => {
        $crate::__tagless_subst_self!(@munch $to [$($out)* {$($mapped)*}] [$($rest)*] => $cb [$($cb_args)*]);
    };

    (@munch $to:ident [$($out:tt)*] [$head:tt $($rest:tt)*] => $cb:path [$($cb_args:tt)*]) => {
        $crate::__tagless_subst_self!(@munch $to [$($out)* $head] [$($rest)*] => $cb [$($cb_args)*]);
    };
}

/// 内部卫生辅助宏：基于原生 TT 解析 trait 体、参数类型、返回类型与 `where` 子句并生成全部项。
#[doc(hidden)]
#[macro_export]
macro_rules! __tagless_emit_items {
    // ========================================================================
    // 1. 解析 trait 主体：关联类型、`postfix fn`、普通 `fn`
    // ========================================================================
    (
        @parse_body
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        rest: []
    ) => {
        $crate::__tagless_emit_items!(
            @generate
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)*]
            postfix: [$($postfix)*]
        );
    };

    // 关联类型：`type Name [: arbitrary bounds];`
    (
        @parse_body
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        rest: [
            $(#[$a_attr:meta])*
            type $a_name:ident $($tail:tt)*
        ]
    ) => {
        $crate::__tagless_emit_items!(
            @collect_assoc
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)*]
            postfix: [$($postfix)*]
            cur: [$(#[$a_attr])* type $a_name]
            tail: [$($tail)*]
        );
    };
    (
        @collect_assoc
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        cur: [$($cur:tt)*]
        tail: [; $($rest:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @parse_body
            meta: [$($meta)*]
            assoc: [$($assoc)* $($cur)* ;]
            methods: [$($methods)*]
            postfix: [$($postfix)*]
            rest: [$($rest)*]
        );
    };
    (
        @collect_assoc
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        cur: [$($cur:tt)*]
        tail: [$tok:tt $($rest:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @collect_assoc
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)*]
            postfix: [$($postfix)*]
            cur: [$($cur)* $tok]
            tail: [$($rest)*]
        );
    };

    // `postfix fn` 方法
    (
        @parse_body
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        rest: [
            $(#[$m_attr:meta])*
            postfix fn $m_name:ident $(<$($g:ident),* $(,)?>)? (
                expr $recv:ident : This $(, $($params:tt)*)?
            ) -> $($tail:tt)*
        ]
    ) => {
        $crate::__tagless_emit_items!(
            @collect_ret
            kind: postfix
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)*]
            postfix: [$($postfix)*]
            head: [
                attrs: [$(#[$m_attr])*]
                name: $m_name
                generics: [$($($g),*)?]
                recv: $recv
                params: [$($($params)*)?]
            ]
            ret_acc: []
            tail: [$($tail)*]
        );
    };

    // 普通 `fn` 方法
    (
        @parse_body
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        rest: [
            $(#[$m_attr:meta])*
            fn $m_name:ident $(<$($g:ident),* $(,)?>)? (
                $($params:tt)*
            ) -> $($tail:tt)*
        ]
    ) => {
        $crate::__tagless_emit_items!(
            @collect_ret
            kind: normal
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)*]
            postfix: [$($postfix)*]
            head: [
                attrs: [$(#[$m_attr])*]
                name: $m_name
                generics: [$($($g),*)?]
                params: [$($params)*]
            ]
            ret_acc: []
            tail: [$($tail)*]
        );
    };

    // ---- 以原生 TT 收集返回类型（遇 `where` 或 `;` 停止） ----
    (
        @collect_ret
        kind: $kind:ident
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        head: [$($head:tt)*]
        ret_acc: [$($ret:tt)+]
        tail: [where $($tail:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @collect_where
            kind: $kind
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)*]
            postfix: [$($postfix)*]
            head: [$($head)* ret: [$($ret)+]]
            where_acc: []
            tail: [$($tail)*]
        );
    };
    (
        @collect_ret
        kind: normal
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        head: [$($head:tt)*]
        ret_acc: [$($ret:tt)+]
        tail: [; $($rest:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @parse_body
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)* { normal $($head)* ret: [$($ret)+] where_clause: [] }]
            postfix: [$($postfix)*]
            rest: [$($rest)*]
        );
    };
    (
        @collect_ret
        kind: postfix
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        head: [$($head:tt)*]
        ret_acc: [$($ret:tt)+]
        tail: [; $($rest:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @parse_body
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)* { postfix $($head)* ret: [$($ret)+] where_clause: [] }]
            postfix: [$($postfix)* { $($head)* ret: [$($ret)+] where_clause: [] }]
            rest: [$($rest)*]
        );
    };
    (
        @collect_ret
        kind: $kind:ident
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        head: [$($head:tt)*]
        ret_acc: [$($ret:tt)*]
        tail: [$tok:tt $($rest:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @collect_ret
            kind: $kind
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)*]
            postfix: [$($postfix)*]
            head: [$($head)*]
            ret_acc: [$($ret)* $tok]
            tail: [$($rest)*]
        );
    };

    // ---- 以原生 TT 收集 `where ...;` ----
    (
        @collect_where
        kind: normal
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        head: [$($head:tt)*]
        where_acc: [$($w:tt)*]
        tail: [; $($rest:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @parse_body
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)* { normal $($head)* where_clause: [$($w)*] }]
            postfix: [$($postfix)*]
            rest: [$($rest)*]
        );
    };
    (
        @collect_where
        kind: postfix
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        head: [$($head:tt)*]
        where_acc: [$($w:tt)*]
        tail: [; $($rest:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @parse_body
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)* { postfix $($head)* where_clause: [$($w)*] }]
            postfix: [$($postfix)* { $($head)* where_clause: [$($w)*] }]
            rest: [$($rest)*]
        );
    };
    (
        @collect_where
        kind: $kind:ident
        meta: [$($meta:tt)*]
        assoc: [$($assoc:tt)*]
        methods: [$($methods:tt)*]
        postfix: [$($postfix:tt)*]
        head: [$($head:tt)*]
        where_acc: [$($w:tt)*]
        tail: [$tok:tt $($rest:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @collect_where
            kind: $kind
            meta: [$($meta)*]
            assoc: [$($assoc)*]
            methods: [$($methods)*]
            postfix: [$($postfix)*]
            head: [$($head)*]
            where_acc: [$($w)* $tok]
            tail: [$($rest)*]
        );
    };

    // ========================================================================
    // 2. 基于尖括号深度的原生 TT 类型收集器（永不退化为不透明 `:ty`）
    // ========================================================================
    (
        @take_ty
        depth: []
        acc: [$($acc:tt)+]
        rest: [, $($rest:tt)*]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $cb!($($cb_args)* ty: [$($acc)+] rest: [$($rest)*]);
    };
    (
        @take_ty
        depth: []
        acc: [$($acc:tt)+]
        rest: []
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $cb!($($cb_args)* ty: [$($acc)+] rest: []);
    };
    (
        @take_ty
        depth: [$($d:tt)*]
        acc: [$($acc:tt)*]
        rest: [< $($rest:tt)*]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty
            depth: [$($d)* .]
            acc: [$($acc)* <]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };
    (
        @take_ty
        depth: [. . $($d:tt)*]
        acc: [$($acc:tt)*]
        rest: [>> $($rest:tt)*]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty
            depth: [$($d)*]
            acc: [$($acc)* >>]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };
    (
        @take_ty
        depth: [. $($d:tt)*]
        acc: [$($acc:tt)*]
        rest: [> $($rest:tt)*]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty
            depth: [$($d)*]
            acc: [$($acc)* >]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };
    (
        @take_ty
        depth: [$($d:tt)*]
        acc: [$($acc:tt)*]
        rest: [$tok:tt $($rest:tt)*]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty
            depth: [$($d)*]
            acc: [$($acc)* $tok]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };

    // ========================================================================
    // 3. 参数列表归一化（仅对用户原始类型切片运行 `__tagless_subst_self!`，极低递归深度）
    // ========================================================================
    (
        @norm_params
        mode: $mode:ident
        alg: [$($alg_p:tt)*]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
        rest: []
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $cb!($($cb_args)* alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]);
    };
    (
        @norm_params
        mode: $mode:ident
        alg: [$($alg_p:tt)*]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
        rest: [,]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $cb!($($cb_args)* alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]);
    };

    // 1. `expr name: T`
    (
        @norm_params mode: $mode:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        rest: [expr $p:ident : $($rest:tt)+]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty depth: [] acc: [] rest: [$($rest)+]
            => $crate::__tagless_emit_items [
                @push_param mode: $mode kind: expr name: $p
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
            ]
        );
    };
    // 2. `opt_expr name: T`
    (
        @norm_params mode: $mode:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        rest: [opt_expr $p:ident : $($rest:tt)+]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty depth: [] acc: [] rest: [$($rest)+]
            => $crate::__tagless_emit_items [
                @push_param mode: $mode kind: opt_expr name: $p
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
            ]
        );
    };
    // 3. `iter_expr name: T`
    (
        @norm_params mode: $mode:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        rest: [iter_expr $p:ident : $($rest:tt)+]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty depth: [] acc: [] rest: [$($rest)+]
            => $crate::__tagless_emit_items [
                @push_param mode: $mode kind: iter_expr name: $p
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
            ]
        );
    };
    // 4. `thunk name: T`
    (
        @norm_params mode: $mode:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        rest: [thunk $p:ident : $($rest:tt)+]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty depth: [] acc: [] rest: [$($rest)+]
            => $crate::__tagless_emit_items [
                @push_param mode: $mode kind: thunk name: $p
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
            ]
        );
    };
    // 5. `cont name(A) -> B`
    (
        @norm_params mode: $mode:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        rest: [cont $p:ident ($($a:tt)+) -> $($rest:tt)+]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty depth: [] acc: [] rest: [$($rest)+]
            => $crate::__tagless_emit_items [
                @push_cont mode: $mode name: $p arg_ty: [$($a)+]
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
            ]
        );
    };
    // 6. `guard_fn name -> T`
    (
        @norm_params mode: $mode:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        rest: [guard_fn $p:ident -> $($rest:tt)+]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty depth: [] acc: [] rest: [$($rest)+]
            => $crate::__tagless_emit_items [
                @push_param mode: $mode kind: guard_fn name: $p
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
            ]
        );
    };
    // 7. `try_guard_fn name -> T`
    (
        @norm_params mode: $mode:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        rest: [try_guard_fn $p:ident -> $($rest:tt)+]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty depth: [] acc: [] rest: [$($rest)+]
            => $crate::__tagless_emit_items [
                @push_param mode: $mode kind: try_guard_fn name: $p
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
            ]
        );
    };
    // 8. 普通值参数：`name: Type`
    (
        @norm_params mode: $mode:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        rest: [$p:ident : $($rest:tt)+]
        => $cb:path [$($cb_args:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @take_ty depth: [] acc: [] rest: [$($rest)+]
            => $crate::__tagless_emit_items [
                @push_param mode: $mode kind: plain name: $p
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
            ]
        );
    };

    // ---- `@push_param`：Algebra 模式直接保留 `Self`；Ops/Ext 模式仅对原始 `$t` 替换 `Self -> __Interp` ----
    (
        @push_param mode: alg kind: $kind:ident name: $p:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]]
        ty: [$($t:tt)+] rest: [$($rest:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @commit_param mode: alg kind: $kind name: $p
            alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
            next: [$cb [$($cb_args)*]]
            rest: [$($rest)*]
            [$($t)+]
        );
    };
    (
        @push_param mode: ops kind: $kind:ident name: $p:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]]
        ty: [$($t:tt)+] rest: [$($rest:tt)*]
    ) => {
        $crate::__tagless_subst_self!(
            __Interp; [$($t)+]
            => $crate::__tagless_emit_items [
                @commit_param mode: ops kind: $kind name: $p
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
                rest: [$($rest)*]
            ]
        );
    };

    (
        @commit_param mode: $mode:ident kind: expr name: $p:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]] rest: [$($rest:tt)*]
        [$($t:tt)+]
    ) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: $mode
            alg: [$($alg_p)* $p: Self::Repr<'a, $($t)+>,]
            ops: [$($ops_p)* $p: $crate::Expr<'a, __Interp, $($t)+>,]
            fwd: [$($fwd_a)* $p.into_repr(),]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };
    (
        @commit_param mode: $mode:ident kind: opt_expr name: $p:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]] rest: [$($rest:tt)*]
        [$($t:tt)+]
    ) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: $mode
            alg: [$($alg_p)* $p: ::core::option::Option<Self::Repr<'a, $($t)+>>,]
            ops: [$($ops_p)* $p: ::core::option::Option<$crate::Expr<'a, __Interp, $($t)+>>,]
            fwd: [$($fwd_a)* $p.map($crate::Expr::into_repr),]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };
    (
        @commit_param mode: $mode:ident kind: iter_expr name: $p:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]] rest: [$($rest:tt)*]
        [$($t:tt)+]
    ) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: $mode
            alg: [$($alg_p)* $p: impl ::core::iter::IntoIterator<Item = Self::Repr<'a, $($t)+>>,]
            ops: [$($ops_p)* $p: impl ::core::iter::IntoIterator<Item = $crate::Expr<'a, __Interp, $($t)+>>,]
            fwd: [$($fwd_a)* $p.into_iter().map($crate::Expr::into_repr),]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };
    (
        @commit_param mode: $mode:ident kind: thunk name: $p:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]] rest: [$($rest:tt)*]
        [$($t:tt)+]
    ) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: $mode
            alg: [$($alg_p)* $p: impl ::core::ops::FnOnce() -> Self::Repr<'a, $($t)+> + 'a,]
            ops: [$($ops_p)* $p: impl ::core::ops::FnOnce() -> $crate::Expr<'a, __Interp, $($t)+> + 'a,]
            fwd: [$($fwd_a)* move || $p().into_repr(),]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };
    (
        @commit_param mode: $mode:ident kind: guard_fn name: $p:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]] rest: [$($rest:tt)*]
        [$($t:tt)+]
    ) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: $mode
            alg: [$($alg_p)* $p: impl ::core::ops::FnOnce(&mut Self) -> Self::Repr<'a, $($t)+> + 'a,]
            ops: [$($ops_p)* $p: impl ::core::ops::FnOnce(&mut __Interp) -> $crate::Expr<'a, __Interp, $($t)+> + 'a,]
            fwd: [$($fwd_a)* move |__tagless_interp| $p(__tagless_interp).into_repr(),]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };
    (
        @commit_param mode: $mode:ident kind: try_guard_fn name: $p:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]] rest: [$($rest:tt)*]
        [$($t:tt)+]
    ) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: $mode
            alg: [$($alg_p)* $p: impl ::core::ops::FnOnce(&mut Self) -> ::core::result::Result<Self::Repr<'a, $($t)+>, Self::Error> + 'a,]
            ops: [$($ops_p)* $p: impl ::core::ops::FnOnce(&mut __Interp) -> ::core::result::Result<$crate::Expr<'a, __Interp, $($t)+>, __Interp::Error> + 'a,]
            fwd: [$($fwd_a)* move |__tagless_interp| $p(__tagless_interp).map($crate::Expr::into_repr),]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };
    (
        @commit_param mode: $mode:ident kind: plain name: $p:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]] rest: [$($rest:tt)*]
        [$($t:tt)+]
    ) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: $mode
            alg: [$($alg_p)* $p: $($t)+,]
            ops: [$($ops_p)* $p: $($t)+,]
            fwd: [$($fwd_a)* $p,]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };

    // ---- `@push_cont`：`cont name(A) -> B` ----
    (
        @push_cont mode: alg name: $p:ident arg_ty: [$($a:tt)+]
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]]
        ty: [$($b:tt)+] rest: [$($rest:tt)*]
    ) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: alg
            alg: [$($alg_p)* $p: impl ::core::ops::FnOnce($($a)+) -> Self::Repr<'a, $($b)+> + 'a,]
            ops: [$($ops_p)*]
            fwd: [$($fwd_a)*]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };
    (
        @push_cont mode: ops name: $p:ident arg_ty: [$($a:tt)+]
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]]
        ty: [$($b:tt)+] rest: [$($rest:tt)*]
    ) => {
        $crate::__tagless_subst_self!(
            __Interp; [$($a)+]
            => $crate::__tagless_emit_items [
                @push_cont_b name: $p
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
                ty: [$($b)+] rest: [$($rest)*]
            ]
        );
    };
    (
        @push_cont_b name: $p:ident
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]]
        ty: [$($b:tt)+] rest: [$($rest:tt)*]
        [$($a_sub:tt)+]
    ) => {
        $crate::__tagless_subst_self!(
            __Interp; [$($b)+]
            => $crate::__tagless_emit_items [
                @commit_cont name: $p arg_ty: [$($a_sub)+]
                alg: [$($alg_p)*] ops: [$($ops_p)*] fwd: [$($fwd_a)*]
                next: [$cb [$($cb_args)*]]
                rest: [$($rest)*]
            ]
        );
    };
    (
        @commit_cont name: $p:ident arg_ty: [$($a_sub:tt)+]
        alg: [$($alg_p:tt)*] ops: [$($ops_p:tt)*] fwd: [$($fwd_a:tt)*]
        next: [$cb:path [$($cb_args:tt)*]] rest: [$($rest:tt)*]
        [$($b_sub:tt)+]
    ) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: ops
            alg: [$($alg_p)*]
            ops: [$($ops_p)* $p: impl ::core::ops::FnOnce($($a_sub)+) -> $crate::Expr<'a, __Interp, $($b_sub)+> + 'a,]
            fwd: [$($fwd_a)* move |__tagless_arg| $p(__tagless_arg).into_repr(),]
            rest: [$($rest)*]
            => $cb [$($cb_args)*]
        );
    };

    // ========================================================================
    // 4. 逐方法渲染：Algebra / Ops / ExprExt（仅对 `ret` 和 `where_clause` 做替换）
    // ========================================================================
    (@emit_alg_method {
        normal
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        params: [$($params:tt)*]
        ret: [$($ret:tt)+]
        where_clause: [$($w:tt)*]
    }) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: alg
            alg: [] ops: [] fwd: []
            rest: [$($params)*]
            => $crate::__tagless_emit_items [
                @finish_alg_method
                attrs: [$(#[$m_attr])*]
                name: $m_name
                generics: [$($g),*]
                ret: [$($ret)+]
                where_clause: [$($w)*]
            ]
        );
    };
    (@emit_alg_method {
        postfix
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        recv: $recv:ident
        params: [$($params:tt)*]
        ret: [$($ret:tt)+]
        where_clause: [$($w:tt)*]
    }) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: alg
            alg: [$recv: Self::Repr<'a, This>,] ops: [] fwd: []
            rest: [$($params)*]
            => $crate::__tagless_emit_items [
                @finish_alg_method
                attrs: [$(#[$m_attr])*]
                name: $m_name
                generics: [This $(, $g)*]
                ret: [$($ret)+]
                where_clause: [$($w)*]
            ]
        );
    };
    (
        @finish_alg_method
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        ret: [$($ret:tt)+]
        where_clause: [$($w:tt)*]
        alg: [$($alg_p:tt)*]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
    ) => {
        $(#[$m_attr])*
        fn $m_name<'a $(, $g)*>($($alg_p)*) -> Self::Repr<'a, $($ret)+>
        where
            Self: 'a,
            $($g: 'a,)*
            $($w)* ;
    };

    // ---- Ops 签名与转发实现 ----
    (@emit_ops_sig {
        normal
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        params: [$($params:tt)*]
        ret: [$($ret:tt)+]
        where_clause: [$($w:tt)*]
    }) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: ops
            alg: [] ops: [] fwd: []
            rest: [$($params)*]
            => $crate::__tagless_emit_items [
                @subst_ret_where target: ops_sig
                attrs: [$(#[$m_attr])*]
                name: $m_name
                generics: [$($g),*]
                ret: [$($ret)+]
                where_clause: [$($w)*]
            ]
        );
    };
    (@emit_ops_sig {
        postfix
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        recv: $recv:ident
        params: [$($params:tt)*]
        ret: [$($ret:tt)+]
        where_clause: [$($w:tt)*]
    }) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: ops
            alg: [] ops: [$recv: $crate::Expr<'a, __Interp, This>,] fwd: []
            rest: [$($params)*]
            => $crate::__tagless_emit_items [
                @subst_ret_where target: ops_sig
                attrs: [$(#[$m_attr])*]
                name: $m_name
                generics: [This $(, $g)*]
                ret: [$($ret)+]
                where_clause: [$($w)*]
            ]
        );
    };

    (@emit_ops_impl {
        normal
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        params: [$($params:tt)*]
        ret: [$($ret:tt)+]
        where_clause: [$($w:tt)*]
    }) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: ops
            alg: [] ops: [] fwd: []
            rest: [$($params)*]
            => $crate::__tagless_emit_items [
                @subst_ret_where target: ops_impl
                attrs: []
                name: $m_name
                generics: [$($g),*]
                ret: [$($ret)+]
                where_clause: [$($w)*]
            ]
        );
    };
    (@emit_ops_impl {
        postfix
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        recv: $recv:ident
        params: [$($params:tt)*]
        ret: [$($ret:tt)+]
        where_clause: [$($w:tt)*]
    }) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: ops
            alg: [] ops: [$recv: $crate::Expr<'a, __Interp, This>,] fwd: [$recv.into_repr(),]
            rest: [$($params)*]
            => $crate::__tagless_emit_items [
                @subst_ret_where target: ops_impl
                attrs: []
                name: $m_name
                generics: [This $(, $g)*]
                ret: [$($ret)+]
                where_clause: [$($w)*]
            ]
        );
    };

    // ---- ExprExt 后缀链签名与转发实现 ----
    (@emit_ext_sig {
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        recv: $recv:ident
        params: [$($params:tt)*]
        ret: [$($ret:tt)+]
        where_clause: [$($w:tt)*]
    }) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: ops
            alg: [] ops: [] fwd: []
            rest: [$($params)*]
            => $crate::__tagless_emit_items [
                @subst_ret_where target: ext_sig
                attrs: [$(#[$m_attr])*]
                name: $m_name
                generics: [$($g),*]
                ret: [$($ret)+]
                where_clause: [$($w)*]
            ]
        );
    };
    (@emit_ext_impl {
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        recv: $recv:ident
        params: [$($params:tt)*]
        ret: [$($ret:tt)+]
        where_clause: [$($w:tt)*]
    }) => {
        $crate::__tagless_emit_items!(
            @norm_params mode: ops
            alg: [] ops: [] fwd: []
            rest: [$($params)*]
            => $crate::__tagless_emit_items [
                @subst_ret_where target: ext_impl
                attrs: []
                name: $m_name
                generics: [$($g),*]
                ret: [$($ret)+]
                where_clause: [$($w)*]
            ]
        );
    };

    // ---- 统一替换 `ret` 与 `where_clause` 中的 `Self -> __Interp` 后发射最终方法 ----
    (
        @subst_ret_where target: $target:ident
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        ret: [$($ret:tt)+]
        where_clause: [$($w:tt)*]
        alg: [$($alg_p:tt)*]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
    ) => {
        $crate::__tagless_subst_self!(
            __Interp; [$($ret)+]
            => $crate::__tagless_emit_items [
                @subst_where target: $target
                attrs: [$(#[$m_attr])*]
                name: $m_name
                generics: [$($g),*]
                where_clause: [$($w)*]
                ops: [$($ops_p)*]
                fwd: [$($fwd_a)*]
            ]
        );
    };
    (
        @subst_where target: $target:ident
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        where_clause: [$($w:tt)*]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
        [$($ret_sub:tt)+]
    ) => {
        $crate::__tagless_subst_self!(
            __Interp; [$($w)*]
            => $crate::__tagless_emit_items [
                @finish_method target: $target
                attrs: [$(#[$m_attr])*]
                name: $m_name
                generics: [$($g),*]
                ret: [$($ret_sub)+]
                ops: [$($ops_p)*]
                fwd: [$($fwd_a)*]
            ]
        );
    };

    (
        @finish_method target: ops_sig
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        ret: [$($ret:tt)+]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
        [$($w:tt)*]
    ) => {
        $(#[$m_attr])*
        fn $m_name<'a $(, $g)*>(self, $($ops_p)*) -> $crate::Expr<'a, __Interp, $($ret)+>
        where
            __Interp: 'a,
            $($g: 'a,)*
            $($w)* ;
    };
    (
        @finish_method target: ops_impl
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        ret: [$($ret:tt)+]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
        [$($w:tt)*]
    ) => {
        #[inline]
        fn $m_name<'a $(, $g)*>(self, $($ops_p)*) -> $crate::Expr<'a, __Interp, $($ret)+>
        where
            __Interp: 'a,
            $($g: 'a,)*
            $($w)*
        {
            $crate::Expr::from_repr(__Interp::$m_name($($fwd_a)*))
        }
    };
    (
        @finish_method target: ext_sig
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        ret: [$($ret:tt)+]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
        []
    ) => {
        $(#[$m_attr])*
        fn $m_name<$($g),*>(self, $($ops_p)*) -> $crate::Expr<'a, __Interp, $($ret)+>
        where
            $($g: 'a,)* ;
    };
    (
        @finish_method target: ext_sig
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        ret: [$($ret:tt)+]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
        [$($w:tt)+]
    ) => {
        $(#[$m_attr])*
        fn $m_name<$($g),*>(self, $($ops_p)*) -> $crate::Expr<'a, __Interp, $($ret)+>
        where
            $($g: 'a,)*
            $($w)+ ;
    };
    (
        @finish_method target: ext_impl
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        ret: [$($ret:tt)+]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
        []
    ) => {
        #[inline]
        fn $m_name<$($g),*>(self, $($ops_p)*) -> $crate::Expr<'a, __Interp, $($ret)+>
        where
            $($g: 'a,)*
        {
            $crate::Expr::from_repr(__Interp::$m_name(self.into_repr(), $($fwd_a)*))
        }
    };
    (
        @finish_method target: ext_impl
        attrs: [$(#[$m_attr:meta])*]
        name: $m_name:ident
        generics: [$($g:ident),*]
        ret: [$($ret:tt)+]
        ops: [$($ops_p:tt)*]
        fwd: [$($fwd_a:tt)*]
        [$($w:tt)+]
    ) => {
        #[inline]
        fn $m_name<$($g),*>(self, $($ops_p)*) -> $crate::Expr<'a, __Interp, $($ret)+>
        where
            $($g: 'a,)*
            $($w)+
        {
            $crate::Expr::from_repr(__Interp::$m_name(self.into_repr(), $($fwd_a)*))
        }
    };

    // ========================================================================
    // 5. 汇总生成最终 Trait / Ops / ExprExt 与头部解析
    // ========================================================================
    (
        @generate
        meta: [
            attrs: [$(#[$t_attr:meta])*]
            vis: $vis:vis
            trait_name: $trait_name:ident
            supers: [$($supers:tt)*]
            ops: $ops_name:ident
            expr_ext: [$($ext_name:ident)?]
        ]
        assoc: [$($assoc:tt)*]
        methods: [$($method:tt)*]
        postfix: [$($postfix:tt)*]
    ) => {
        $(#[$t_attr])*
        $vis trait $trait_name: $($supers)* {
            $($assoc)*
            $($crate::__tagless_emit_items!(@emit_alg_method $method);)*
        }

        #[doc = concat!("面向 [`", stringify!($trait_name), "`] 的 0 字节见证句柄扩展构造接口。")]
        $vis trait $ops_name<__Interp: $trait_name>: Copy {
            $($crate::__tagless_emit_items!(@emit_ops_sig $method);)*
        }

        impl<__Interp: $trait_name> $ops_name<__Interp> for $crate::Dsl<__Interp> {
            $($crate::__tagless_emit_items!(@emit_ops_impl $method);)*
        }

        $crate::__tagless_emit_items!(
            @generate_ext
            vis: $vis
            trait_name: $trait_name
            expr_ext: [$($ext_name)?]
            postfix: [$($postfix)*]
        );
    };

    (
        @generate_ext
        vis: $vis:vis
        trait_name: $trait_name:ident
        expr_ext: []
        postfix: [$($postfix:tt)*]
    ) => {};
    (
        @generate_ext
        vis: $vis:vis
        trait_name: $trait_name:ident
        expr_ext: [$ext_name:ident]
        postfix: [$($postfix:tt)*]
    ) => {
        #[doc = concat!("面向 [`", stringify!($trait_name), "`] 的 `Expr` 链式后缀扩展接口。")]
        $vis trait $ext_name<'a, __Interp: $trait_name + 'a, This: 'a> {
            $($crate::__tagless_emit_items!(@emit_ext_sig $postfix);)*
        }

        impl<'a, __Interp: $trait_name + 'a, This: 'a> $ext_name<'a, __Interp, This>
            for $crate::Expr<'a, __Interp, This>
        {
            $($crate::__tagless_emit_items!(@emit_ext_impl $postfix);)*
        }
    };

    (
        @parse_header
        attrs: [$(#[$t_attr:meta])*]
        vis: $vis:vis
        trait_name: $trait_name:ident
        supers: [$($supers:tt)*]
        tail: [{
            ops = $ops_name:ident;
            expr_ext = $ext_name:ident;
            $($body:tt)*
        }]
    ) => {
        $crate::__tagless_emit_items!(
            @parse_body
            meta: [
                attrs: [$(#[$t_attr])*]
                vis: $vis
                trait_name: $trait_name
                supers: [$($supers)*]
                ops: $ops_name
                expr_ext: [$ext_name]
            ]
            assoc: []
            methods: []
            postfix: []
            rest: [$($body)*]
        );
    };
    (
        @parse_header
        attrs: [$(#[$t_attr:meta])*]
        vis: $vis:vis
        trait_name: $trait_name:ident
        supers: [$($supers:tt)*]
        tail: [{
            ops = $ops_name:ident;
            $($body:tt)*
        }]
    ) => {
        $crate::__tagless_emit_items!(
            @parse_body
            meta: [
                attrs: [$(#[$t_attr])*]
                vis: $vis
                trait_name: $trait_name
                supers: [$($supers)*]
                ops: $ops_name
                expr_ext: []
            ]
            assoc: []
            methods: []
            postfix: []
            rest: [$($body)*]
        );
    };
    (
        @parse_header
        attrs: [$(#[$t_attr:meta])*]
        vis: $vis:vis
        trait_name: $trait_name:ident
        supers: [$($supers:tt)*]
        tail: [$tok:tt $($rest:tt)+]
    ) => {
        $crate::__tagless_emit_items!(
            @parse_header
            attrs: [$(#[$t_attr])*]
            vis: $vis
            trait_name: $trait_name
            supers: [$($supers)* $tok]
            tail: [$($rest)+]
        );
    };
}

/// 一键批量定义 GAT Tagless Final 代数：从单份声明自动生成
/// 1. 带完整生命周期约束的代数 Trait；
/// 2. 挂在 [`crate::Dsl`] 上的 0 字节句柄扩展 `Ops` Trait 与自动转发 `impl`；
/// 3. （可选）挂在 [`crate::Expr`] 上的 `postfix` 链式后缀扩展 Trait 与自动转发 `impl`。
///
/// # 参数种类
/// - `name: Type`：普通值参数（自动将任意嵌套位置的 `Self` 改写为解释器类型，如 `Self::Dep`、`Option<Self::Time>`、`&'a mut Slot<T, Self::Dep>`、`impl FnOnce(&mut Self, ...)`）；
/// - `expr name: T`：子表达式（Trait 为 `Self::Repr<'a, T>`，句柄端自动解包 `Expr`）；
/// - `opt_expr name: T`：可选子表达式；
/// - `iter_expr name: T`：子表达式迭代器（如 `choose`）；
/// - `thunk name: T`：懒求值闭包 `impl FnOnce() -> Repr<T> + 'a`（如 `memo` / `ifte` fallback）；
/// - `cont name(A) -> B`：续延闭包 `impl FnOnce(A) -> Repr<B> + 'a`（如 `bind` / `ifte` on_hit）；
/// - `guard_fn name -> T`：访问解释器的懒构造 `impl FnOnce(&mut Self) -> Repr<T> + 'a`；
/// - `try_guard_fn name -> T`：可失败懒构造 `impl FnOnce(&mut Self) -> Result<Repr<T>, Self::Error> + 'a`。
///
/// # 链式后缀方法（`postfix fn`）
/// 标记 `postfix fn op<...>(expr this: This, ...) -> Ret;` 的操作，使用 `This` 指代接收者表达式的逻辑类型，
/// 会同时生成：代数方法、句柄方法 `d.op(e, ...)`、以及 `Expr` 链式方法 `e.op(...)`。
#[macro_export]
macro_rules! define_algebra {
    // 形式 1：显式声明超 Trait（支持任意 `A + B<T> + ...`）
    (
        $(#[$t_attr:meta])*
        $vis:vis trait $trait_name:ident : $($tail:tt)+
    ) => {
        $crate::__tagless_emit_items!(
            @parse_header
            attrs: [$(#[$t_attr])*]
            vis: $vis
            trait_name: $trait_name
            supers: []
            tail: [$($tail)+]
        );
    };

    // 形式 2：根代数（自动继承 `neomacs_tagless::TaglessBase`）
    (
        $(#[$t_attr:meta])*
        $vis:vis trait $trait_name:ident {
            $($body:tt)*
        }
    ) => {
        $crate::__tagless_emit_items!(
            @parse_header
            attrs: [$(#[$t_attr])*]
            vis: $vis
            trait_name: $trait_name
            supers: [$crate::TaglessBase]
            tail: [{ $($body)* }]
        );
    };
}

/// 面向具备 `.bind(move |pat| ...)` 后缀链的 Tagless Final 表达式的 `do`-notation 语法糖。
///
/// 支持：
/// - `let pat = rust_expr;` / `let ident: Ty = rust_expr;`：普通宿主语言局部变量绑定；
/// - `pat <- dsl_expr;`（任意 Rust 模式，如 `x <-`、`(a, b) <-`、`Some(v) <-`）：展平为 `dsl_expr.bind(move |pat| { ... })`；
/// - `do dsl_expr;`：忽略结果并顺序执行（展平为 `dsl_expr.bind(move |_| { ... })`）；
/// - 末尾表达式作为整体返回值。
#[macro_export]
macro_rules! tagless_do {
    (@maybe_bind [$($pat:tt)+] [<- $eff:expr; $($rest:tt)+]) => {
        ($eff).bind(move |$($pat)+| $crate::tagless_do!($($rest)+))
    };
    (@maybe_bind [$($expr_toks:tt)+] []) => {
        $($expr_toks)+
    };
    (@maybe_bind [$($acc:tt)*] [$tok:tt $($rest:tt)*]) => {
        $crate::tagless_do!(@maybe_bind [$($acc)* $tok] [$($rest)*])
    };
    (let $pat:ident : $ty:ty = $val:expr; $($rest:tt)+) => {{
        let $pat: $ty = $val;
        $crate::tagless_do!($($rest)+)
    }};
    (let $pat:pat = $val:expr; $($rest:tt)+) => {{
        let $pat = $val;
        $crate::tagless_do!($($rest)+)
    }};
    (do $eff:expr; $($rest:tt)+) => {
        ($eff).bind(move |_| $crate::tagless_do!($($rest)+))
    };
    ($($tokens:tt)+) => {
        $crate::tagless_do!(@maybe_bind [] [$($tokens)+])
    };
}

/// 为装饰器/包装解释器一行透传 [`crate::TaglessBase`]（共享内层 `Repr` 表示）。
#[macro_export]
macro_rules! delegate_tagless_base {
    (impl < $($tail:tt)+) => {
        $crate::delegate_tagless_base!(@collect_gen depth: [] acc: [] tail: [$($tail)+]);
    };
    (impl for $wrapper:ty => $inner:ty) => {
        impl $crate::TaglessBase for $wrapper {
            type Repr<'a, T: 'a>
                = <$inner as $crate::TaglessBase>::Repr<'a, T>
            where
                Self: 'a;
        }
    };
    (@collect_gen depth: [] acc: [$($g:tt)*] tail: [> for $wrapper:ty => $inner:ty $(where $($w:tt)*)?]) => {
        impl<$($g)*> $crate::TaglessBase for $wrapper $(where $($w)*)? {
            type Repr<'a, T: 'a>
                = <$inner as $crate::TaglessBase>::Repr<'a, T>
            where
                Self: 'a;
        }
    };
    (@collect_gen depth: [$($d:tt)*] acc: [$($g:tt)*] tail: [< $($rest:tt)+]) => {
        $crate::delegate_tagless_base!(@collect_gen depth: [$($d)* .] acc: [$($g)* <] tail: [$($rest)+]);
    };
    (@collect_gen depth: [. . $($d:tt)*] acc: [$($g:tt)*] tail: [>> $($rest:tt)+]) => {
        $crate::delegate_tagless_base!(@collect_gen depth: [$($d)*] acc: [$($g)* >>] tail: [$($rest)+]);
    };
    (@collect_gen depth: [. $($d:tt)*] acc: [$($g:tt)*] tail: [> $($rest:tt)+]) => {
        $crate::delegate_tagless_base!(@collect_gen depth: [$($d)*] acc: [$($g)* >] tail: [$($rest)+]);
    };
    (@collect_gen depth: [$($d:tt)*] acc: [$($g:tt)*] tail: [$tok:tt $($rest:tt)+]) => {
        $crate::delegate_tagless_base!(@collect_gen depth: [$($d)*] acc: [$($g)* $tok] tail: [$($rest)+]);
    };
}
