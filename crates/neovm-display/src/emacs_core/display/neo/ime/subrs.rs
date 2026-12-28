//! Neomacs 原生 IME 与前缀键自动切英原语的 Lisp 注册声明。

use super::{
    ime_prefix_policy, ime_set_prefix_policy, w32_ime_cancel_composition, w32_ime_state,
    w32_set_focus_ime_policy, w32_set_ime_state,
};
use neovm_eval::emacs_core::subr::{NativeFn, SubrArity, SubrSpec};

neovm_eval::emacs_core::subr::define_subrs! {
    neovm_eval::emacs_core::subr::world_subr!(SubrSpec::new(
        "neomacs-w32-ime-state",
        NativeFn::ContextVec(w32_ime_state),
        SubrArity::new(0, Some(1)),
    )),
    neovm_eval::emacs_core::subr::world_subr!(SubrSpec::new(
        "neomacs-w32-set-ime-state",
        NativeFn::ContextVec(w32_set_ime_state),
        SubrArity::new(1, Some(4)),
    )),
    neovm_eval::emacs_core::subr::world_subr!(SubrSpec::new(
        "neomacs-w32-ime-cancel-composition",
        NativeFn::ContextVec(w32_ime_cancel_composition),
        SubrArity::new(0, Some(1)),
    )),
    neovm_eval::emacs_core::subr::world_subr!(SubrSpec::new(
        "neomacs-w32-set-focus-ime-policy",
        NativeFn::ContextVec(w32_set_focus_ime_policy),
        SubrArity::new(1, Some(3)),
    )),
    neovm_eval::emacs_core::subr::world_subr!(SubrSpec::new(
        "neomacs-ime-set-prefix-policy",
        NativeFn::ContextVec(ime_set_prefix_policy),
        SubrArity::new(1, Some(2)),
    )),
    neovm_eval::emacs_core::subr::world_subr!(SubrSpec::fixed0(
        "neomacs-ime-prefix-policy",
        ime_prefix_policy,
    )),
}
