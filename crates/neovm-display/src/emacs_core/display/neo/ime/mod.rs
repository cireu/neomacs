//! Neomacs 原生 IME 与前缀键自动切英策略 Lisp 接口。
//!
//! 本模块提供的原语不改变 GNU Emacs 默认行为（所有策略默认关闭），仅当用户显式调用
//! 或启用 `neomacs-ime-smart-mode` 时生效，且完全独立于 Emacs 内部 `current-input-method`
//!（如 `pyim`）。

mod subrs;
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(any(test, feature = "test-support"), visibility::make(pub))]
pub(crate) use subrs::SUBRS;
#[doc(hidden)]
pub use subrs::register_subrs;

use crate::emacs_core::window_cmds::{FrameDomain, resolve_frame_id};
use neomacs_display_protocol::ime::{
    PrefixImePolicy, W32AsciiSwitchStrategy, W32FocusImePolicy, W32ImeSnapshot, W32ImeTargetState,
};
use neovm_eval::emacs_core::eval::Context;
use neovm_value::error::{EvalResult, Flow, LispCondition, expect_max_args, expect_min_args, signal};
use neovm_value::value::{Value, ValueKind};

fn snapshot_to_plist(snap: W32ImeSnapshot) -> Value {
    let lang_id = snap.lang_id();
    let layout_id = snap.layout_id();
    Value::list(vec![
        Value::symbol(":open"),
        Value::bool_val(snap.open_status),
        Value::symbol(":native"),
        Value::bool_val(snap.is_native_active()),
        Value::symbol(":conversion"),
        Value::fixnum(i64::from(snap.conversion_mode)),
        Value::symbol(":sentence"),
        Value::fixnum(i64::from(snap.sentence_mode)),
        Value::symbol(":hkl"),
        Value::cons(
            Value::fixnum(i64::from(lang_id)),
            Value::fixnum(i64::from(layout_id)),
        ),
    ])
}

fn parse_hkl_cons(value: Value) -> Result<usize, Flow> {
    if !value.is_cons() {
        return Err(signal(
            LispCondition::WrongTypeArgument,
            vec![Value::symbol("consp"), value],
        ));
    }
    let car = value.cons_car();
    let cdr = value.cons_cdr();
    let lang = match car.kind() {
        ValueKind::Fixnum(n) => (n as u64 & 0xFFFF) as usize,
        _ => {
            return Err(signal(
                LispCondition::WrongTypeArgument,
                vec![Value::symbol("fixnump"), car],
            ));
        }
    };
    let layout = match cdr.kind() {
        ValueKind::Fixnum(n) => (n as u64 & 0xFFFF) as usize,
        _ => {
            return Err(signal(
                LispCondition::WrongTypeArgument,
                vec![Value::symbol("fixnump"), cdr],
            ));
        }
    };
    Ok((layout << 16) | lang)
}

fn parse_ascii_strategy(
    eval: &Context,
    value: Option<Value>,
) -> Result<W32AsciiSwitchStrategy, Flow> {
    let Some(val) = value else {
        return Ok(W32AsciiSwitchStrategy::default());
    };
    if val.is_nil() {
        return Ok(W32AsciiSwitchStrategy::default());
    }
    if val.is_cons() {
        let hkl = parse_hkl_cons(val)?;
        return Ok(W32AsciiSwitchStrategy::CloseAndClearNative {
            fallback_ascii_hkl: Some(hkl),
        });
    }
    if let Some(name) = val.as_symbol_name(eval.symbol_mode()) {
        return match name {
            ":close-and-clear-native" | "close-and-clear-native" => {
                Ok(W32AsciiSwitchStrategy::CloseAndClearNative {
                    fallback_ascii_hkl: None,
                })
            }
            ":close-open-status" | "close-open-status" => {
                Ok(W32AsciiSwitchStrategy::CloseOpenStatus)
            }
            ":clear-native-bit" | "clear-native-bit" => {
                Ok(W32AsciiSwitchStrategy::ClearNativeConversionBit)
            }
            _ => Err(signal(
                LispCondition::WrongTypeArgument,
                vec![Value::symbol("neomacs-ime-ascii-strategy-p"), val],
            )),
        };
    }
    Err(signal(
        LispCondition::WrongTypeArgument,
        vec![Value::symbol("neomacs-ime-ascii-strategy-p"), val],
    ))
}

fn parse_snapshot_plist(eval: &Context, plist: Value) -> Result<W32ImeSnapshot, Flow> {
    let mut snap = W32ImeSnapshot {
        hkl_raw: 0,
        open_status: false,
        conversion_mode: 0,
        sentence_mode: 0,
    };
    let mut seen_any = false;
    let mut cursor = plist;
    while cursor.is_cons() {
        let key = cursor.cons_car();
        let rest = cursor.cons_cdr();
        if !rest.is_cons() {
            return Err(signal(
                LispCondition::WrongTypeArgument,
                vec![Value::symbol("plistp"), plist],
            ));
        }
        let val = rest.cons_car();
        cursor = rest.cons_cdr();
        let Some(kname) = key.as_symbol_name(eval.symbol_mode()) else {
            return Err(signal(
                LispCondition::WrongTypeArgument,
                vec![Value::symbol("symbolp"), key],
            ));
        };
        match kname {
            ":open" => {
                snap.open_status = !val.is_nil();
                seen_any = true;
            }
            ":conversion" => {
                if let ValueKind::Fixnum(n) = val.kind() {
                    snap.conversion_mode = n as u32;
                    seen_any = true;
                } else {
                    return Err(signal(
                        LispCondition::WrongTypeArgument,
                        vec![Value::symbol("fixnump"), val],
                    ));
                }
            }
            ":sentence" => {
                if let ValueKind::Fixnum(n) = val.kind() {
                    snap.sentence_mode = n as u32;
                    seen_any = true;
                } else {
                    return Err(signal(
                        LispCondition::WrongTypeArgument,
                        vec![Value::symbol("fixnump"), val],
                    ));
                }
            }
            ":hkl" => {
                if !val.is_nil() {
                    snap.hkl_raw = parse_hkl_cons(val)?;
                }
                seen_any = true;
            }
            ":native" => {
                // 只读派生字段，允许原样回传 neomacs-w32-ime-state 的返回值。
                seen_any = true;
            }
            _ => {}
        }
    }
    if !cursor.is_nil() || !seen_any {
        return Err(signal(
            LispCondition::WrongTypeArgument,
            vec![Value::symbol("plistp"), plist],
        ));
    }
    Ok(snap)
}

fn parse_prefix_policy(eval: &Context, value: Value) -> Result<PrefixImePolicy, Flow> {
    if value.is_nil() {
        return Ok(PrefixImePolicy::Disabled);
    }
    if let Some(name) = value.as_symbol_name(eval.symbol_mode()) {
        return match name {
            "disabled" | ":disabled" => Ok(PrefixImePolicy::Disabled),
            "keep-ascii" | ":keep-ascii" => Ok(PrefixImePolicy::KeepAscii),
            "restore-after-command" | ":restore-after-command" => {
                Ok(PrefixImePolicy::RestoreAfterCommand)
            }
            _ => Err(signal(
                LispCondition::WrongTypeArgument,
                vec![Value::symbol("neomacs-ime-prefix-policy-p"), value],
            )),
        };
    }
    Err(signal(
        LispCondition::WrongTypeArgument,
        vec![Value::symbol("neomacs-ime-prefix-policy-p"), value],
    ))
}

fn prefix_policy_to_value(policy: PrefixImePolicy) -> Value {
    match policy {
        PrefixImePolicy::Disabled => Value::NIL,
        PrefixImePolicy::KeepAscii => Value::symbol("keep-ascii"),
        PrefixImePolicy::RestoreAfterCommand => Value::symbol("restore-after-command"),
    }
}

/// `(neomacs-w32-ime-state &optional FRAME)` — 返回指定 frame 当前 Windows IME 状态 plist 或 `nil`。
pub(crate) fn w32_ime_state(eval: &mut Context, args: Vec<Value>) -> EvalResult {
    expect_max_args("neomacs-w32-ime-state", &args, 1)?;
    let fid = resolve_frame_id(eval, args.first(), FrameDomain::Live)?;
    let snap = eval
        .with_reclaim_suspended_for_display_host("neomacs-w32-ime-state", |host| {
            host.w32_query_ime_snapshot(fid)
        })
        .flatten();
    Ok(match snap {
        Some(s) => snapshot_to_plist(s),
        None => Value::NIL,
    })
}

/// `(neomacs-w32-set-ime-state STATE &optional FRAME STRATEGY CANCEL-PREEDIT)` —
/// 原子切换指定 frame 的 Windows IME 状态（`:ascii` / `:native` / 快照 plist），成功返回 `t`。
pub(crate) fn w32_set_ime_state(eval: &mut Context, args: Vec<Value>) -> EvalResult {
    expect_min_args("neomacs-w32-set-ime-state", &args, 1)?;
    expect_max_args("neomacs-w32-set-ime-state", &args, 4)?;
    let state_arg = args[0];
    let fid = resolve_frame_id(eval, args.get(1), FrameDomain::Live)?;
    let strategy = parse_ascii_strategy(eval, args.get(2).copied())?;
    let cancel_preedit = args.get(3).is_some_and(|v| !v.is_nil());

    let target = if state_arg.is_nil() {
        W32ImeTargetState::Ascii(strategy)
    } else if state_arg.is_t() {
        W32ImeTargetState::Native
    } else if state_arg.is_cons() {
        W32ImeTargetState::Snapshot(parse_snapshot_plist(eval, state_arg)?)
    } else if let Some(name) = state_arg.as_symbol_name(eval.symbol_mode()) {
        match name {
            ":ascii" | "ascii" => W32ImeTargetState::Ascii(strategy),
            ":native" | "native" => W32ImeTargetState::Native,
            _ => {
                return Err(signal(
                    LispCondition::WrongTypeArgument,
                    vec![Value::symbol("neomacs-ime-state-p"), state_arg],
                ));
            }
        }
    } else {
        return Err(signal(
            LispCondition::WrongTypeArgument,
            vec![Value::symbol("neomacs-ime-state-p"), state_arg],
        ));
    };

    let ok = eval
        .with_reclaim_suspended_for_display_host("neomacs-w32-set-ime-state", |host| {
            host.w32_apply_ime_target(fid, target, cancel_preedit)
        })
        .unwrap_or(false);
    Ok(Value::bool_val(ok))
}

/// `(neomacs-w32-ime-cancel-composition &optional FRAME)` — 取消正在进行的 IME 组合串。
pub(crate) fn w32_ime_cancel_composition(eval: &mut Context, args: Vec<Value>) -> EvalResult {
    expect_max_args("neomacs-w32-ime-cancel-composition", &args, 1)?;
    let fid = resolve_frame_id(eval, args.first(), FrameDomain::Live)?;
    let _ = eval.with_local_display_host(|_ctx, host| {
        host.w32_cancel_ime_composition(fid);
    });
    Ok(Value::NIL)
}

/// `(neomacs-w32-set-focus-ime-policy ENABLED &optional DEBOUNCE-MS STRATEGY)` —
/// 配置渲染/UI 线程本地焦点自动关/防抖恢复系统 IME 策略。
pub(crate) fn w32_set_focus_ime_policy(eval: &mut Context, args: Vec<Value>) -> EvalResult {
    expect_min_args("neomacs-w32-set-focus-ime-policy", &args, 1)?;
    expect_max_args("neomacs-w32-set-focus-ime-policy", &args, 3)?;
    let enabled = !args[0].is_nil();
    let debounce_ms = match args.get(1) {
        None => 50u32,
        Some(v) if v.is_nil() => 50u32,
        Some(v) => match v.kind() {
            ValueKind::Fixnum(n) if n >= 0 => (n as u64).min(5_000) as u32,
            _ => {
                return Err(signal(
                    LispCondition::WrongTypeArgument,
                    vec![Value::symbol("wholenump"), *v],
                ));
            }
        },
    };
    let ascii_strategy = parse_ascii_strategy(eval, args.get(2).copied())?;
    let policy = W32FocusImePolicy {
        enabled,
        restore_debounce_ms: debounce_ms,
        ascii_strategy,
    };
    let _ = eval.with_local_display_host(|_ctx, host| {
        host.w32_set_focus_ime_policy(policy);
    });
    Ok(Value::NIL)
}

/// `(neomacs-ime-set-prefix-policy POLICY &optional STRATEGY)` —
/// 设置前缀键自动切英策略（`nil` / `'keep-ascii` / `'restore-after-command`）。
pub(crate) fn ime_set_prefix_policy(eval: &mut Context, args: Vec<Value>) -> EvalResult {
    expect_min_args("neomacs-ime-set-prefix-policy", &args, 1)?;
    expect_max_args("neomacs-ime-set-prefix-policy", &args, 2)?;
    let policy = parse_prefix_policy(eval, args[0])?;
    if let Some(strategy_val) = args.get(1).copied()
        && !strategy_val.is_nil()
    {
        let parsed = parse_ascii_strategy(eval, Some(strategy_val))?;
        eval.command_loop_mut().prefix_ime_ascii_strategy = parsed;
    }
    eval.command_loop_mut().prefix_ime_policy = policy;
    if policy == PrefixImePolicy::Disabled {
        eval.command_loop_mut().pending_command_ime_lease = None;
    }
    Ok(prefix_policy_to_value(policy))
}

/// `(neomacs-ime-prefix-policy)` — 返回当前前缀键自动切英策略符号。
pub(crate) fn ime_prefix_policy(eval: &mut Context) -> EvalResult {
    Ok(prefix_policy_to_value(eval.command_loop().prefix_ime_policy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::FrameId;
    use neovm_eval::emacs_core::eval::DisplayHost;
    use std::sync::{Arc, Mutex};

    struct MockNeoImeHost {
        snapshot: Arc<Mutex<W32ImeSnapshot>>,
        focus_policy: Arc<Mutex<Option<W32FocusImePolicy>>>,
        cancel_count: Arc<Mutex<usize>>,
    }

    impl DisplayHost for MockNeoImeHost {
        fn realize_gui_frame(
            &mut self,
            _request: neovm_eval::emacs_core::eval::GuiFrameHostRequest,
        ) -> Result<(), String> {
            Ok(())
        }

        fn resize_gui_frame(
            &mut self,
            _request: neovm_eval::emacs_core::eval::GuiFrameHostRequest,
        ) -> Result<(), String> {
            Ok(())
        }

        fn w32_query_ime_snapshot(&mut self, _frame_id: FrameId) -> Option<W32ImeSnapshot> {
            Some(*self.snapshot.lock().unwrap())
        }

        fn w32_apply_ime_target(
            &mut self,
            _frame_id: FrameId,
            target: W32ImeTargetState,
            _cancel_preedit: bool,
        ) -> bool {
            let mut s = self.snapshot.lock().unwrap();
            match target {
                W32ImeTargetState::Ascii(_) => {
                    s.open_status = false;
                    s.conversion_mode &= !W32ImeSnapshot::IME_CMODE_NATIVE;
                }
                W32ImeTargetState::Native => {
                    s.open_status = true;
                    s.conversion_mode |= W32ImeSnapshot::IME_CMODE_NATIVE;
                }
                W32ImeTargetState::Snapshot(restored) => {
                    *s = restored;
                }
            }
            true
        }

        fn w32_cancel_ime_composition(&mut self, _frame_id: FrameId) {
            *self.cancel_count.lock().unwrap() += 1;
        }

        fn w32_set_focus_ime_policy(&mut self, policy: W32FocusImePolicy) {
            *self.focus_policy.lock().unwrap() = Some(policy);
        }
    }

    #[test]
    fn neomacs_ime_subrs_are_registered() {
        let mut ctx = Context::new(crate::test_utils::unit_runtime());
        let found = ctx
            .eval_str(
                "(list (fboundp 'neomacs-w32-ime-state)
                       (fboundp 'neomacs-w32-set-ime-state)
                       (fboundp 'neomacs-w32-ime-cancel-composition)
                       (fboundp 'neomacs-w32-set-focus-ime-policy)
                       (fboundp 'neomacs-ime-set-prefix-policy)
                       (fboundp 'neomacs-ime-prefix-policy))",
            )
            .expect("evaluation");
        assert_eq!(
            found,
            Value::list(vec![
                Value::T,
                Value::T,
                Value::T,
                Value::T,
                Value::T,
                Value::T
            ])
        );
    }

    #[test]
    fn neomacs_ime_state_snapshot_roundtrip_and_policies() {
        let mut ctx = Context::new(crate::test_utils::unit_runtime());
        let snap_store = Arc::new(Mutex::new(W32ImeSnapshot {
            hkl_raw: (0x0804 << 16) | 0x0804,
            open_status: true,
            conversion_mode: W32ImeSnapshot::IME_CMODE_NATIVE | 0x400,
            sentence_mode: 0x0008,
        }));
        let policy_store = Arc::new(Mutex::new(None));
        let cancel_store = Arc::new(Mutex::new(0));
        ctx.set_display_host(Box::new(MockNeoImeHost {
            snapshot: Arc::clone(&snap_store),
            focus_policy: Arc::clone(&policy_store),
            cancel_count: Arc::clone(&cancel_store),
        }));

        // 查询完整快照 -> 切英 -> 用返回的 plist 原样恢复
        let initial_plist = w32_ime_state(&mut ctx, vec![]).unwrap();
        assert!(initial_plist.is_cons());

        assert_eq!(
            w32_set_ime_state(&mut ctx, vec![Value::symbol(":ascii")]).unwrap(),
            Value::T
        );
        assert!(!snap_store.lock().unwrap().is_native_active());

        assert_eq!(
            w32_set_ime_state(&mut ctx, vec![initial_plist]).unwrap(),
            Value::T
        );
        let restored = *snap_store.lock().unwrap();
        assert!(restored.open_status);
        assert_eq!(
            restored.conversion_mode,
            W32ImeSnapshot::IME_CMODE_NATIVE | 0x400
        );
        assert_eq!(restored.sentence_mode, 0x0008);

        // 取消组合与焦点策略下发
        assert_eq!(w32_ime_cancel_composition(&mut ctx, vec![]).unwrap(), Value::NIL);
        assert_eq!(*cancel_store.lock().unwrap(), 1);

        assert_eq!(
            w32_set_focus_ime_policy(
                &mut ctx,
                vec![Value::T, Value::fixnum(80), Value::symbol(":clear-native-bit")]
            )
            .unwrap(),
            Value::NIL
        );
        let applied = policy_store.lock().unwrap().unwrap();
        assert!(applied.enabled);
        assert_eq!(applied.restore_debounce_ms, 80);
        assert_eq!(
            applied.ascii_strategy,
            W32AsciiSwitchStrategy::ClearNativeConversionBit
        );

        // 前缀策略默认禁用，可切换为 keep-ascii / restore-after-command / nil
        assert_eq!(ime_prefix_policy(&mut ctx).unwrap(), Value::NIL);
        assert_eq!(
            ime_set_prefix_policy(&mut ctx, vec![Value::symbol("restore-after-command")]).unwrap(),
            Value::symbol("restore-after-command")
        );
        assert_eq!(
            ctx.command_loop().prefix_ime_policy,
            PrefixImePolicy::RestoreAfterCommand
        );
        assert_eq!(
            ime_set_prefix_policy(&mut ctx, vec![Value::NIL]).unwrap(),
            Value::NIL
        );
        assert_eq!(ctx.command_loop().prefix_ime_policy, PrefixImePolicy::Disabled);
    }
}
