use super::pure::{
    KEY_CHAR_CTRL, describe_single_key_value, event_modifier_bit, event_modifier_prefix,
    key_sequence_values, reorder_event_symbol_modifiers, resolve_control_code,
};
use crate::emacs_core::value::Value;

#[test]
fn describe_int_key_succeeds() {
    crate::test_utils::init_test_tracing();
    let value = Value::fixnum(97);
    assert_eq!(
        describe_single_key_value(&value, false, crate::tagged::value::SymbolMode::Bare).unwrap(),
        b"a"
    );
}

#[test]
fn key_sequence_values_accept_string_and_list() {
    crate::test_utils::init_test_tracing();
    let string = Value::string("abc");
    let list: Value =
        crate::emacs_core::value::Value::list(vec![Value::fixnum(97), Value::fixnum(98)]);
    assert_eq!(
        key_sequence_values(&string, crate::tagged::value::SymbolMode::Bare).unwrap(),
        vec![Value::fixnum(97), Value::fixnum(98), Value::fixnum(99)]
    );
    assert_eq!(
        key_sequence_values(&list, crate::tagged::value::SymbolMode::Bare).unwrap(),
        vec![Value::fixnum(97), Value::fixnum(98)]
    );
}

#[test]
fn symbol_modifier_helpers() {
    crate::test_utils::init_test_tracing();
    assert_eq!(event_modifier_bit("control"), Some(KEY_CHAR_CTRL));
    assert!(event_modifier_prefix(KEY_CHAR_CTRL).starts_with("C-"));

    // The production consumer of the modifier-prefix recognizer is
    // `reorder_event_symbol_modifiers` (keymap_lookup.rs:468,2246). A
    // reversed prefix order must canonicalize to GNU's A,C,H,M,S,s order,
    // which exercises every prefix the old test-only predicate listed.
    let bare = crate::tagged::value::SymbolMode::Bare;
    for (input, canonical) in [("M-C-a", "C-M-a"), ("S-H-a", "H-S-a"), ("s-A-a", "A-s-a")] {
        assert_eq!(
            reorder_event_symbol_modifiers(Value::symbol(input), bare),
            Value::symbol(canonical),
            "{input} must reorder to the canonical modifier spelling"
        );
    }
    for name in ["C-x", "M-x", "S-left", "s-a", "H-a", "A-a", "foo", "left"] {
        assert_eq!(
            reorder_event_symbol_modifiers(Value::symbol(name), bare),
            Value::symbol(name),
            "{name} is already canonical and must pass through"
        );
    }
}

#[test]
fn control_code_resolution() {
    crate::test_utils::init_test_tracing();
    assert_eq!(resolve_control_code(65), Some(1));
    assert_eq!(resolve_control_code(97), Some(1));
    assert!(resolve_control_code(999).is_none());
}

#[test]
fn event_basic_type_matches_gnu_for_integer_events() {
    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::runtime_startup_context();

    // The old value-side `basic_char_code` model was a copy of GNU
    // `event-basic-type`'s numeric branch (lisp/subr.el:1865-1883). Exercise
    // the production path instead: the loaded Elisp function itself, with
    // expectations read from the pinned GNU 31.1 oracle:
    // (event-basic-type 0/1/26/27/31/65/999) => (64 97 122 91 95 97 999).
    for (arg, expected) in [
        (0, 64),
        (1, 97),
        (26, 122),
        (27, 91),
        (31, 95),
        (65, 97),
        (999, 999),
    ] {
        assert_eq!(
            eval.eval_str(&format!("(event-basic-type {arg})"))
                .expect("event-basic-type"),
            Value::fixnum(expected),
            "(event-basic-type {arg}) must match GNU"
        );
    }
}

#[test]
fn tty_erase_char_defaults_to_nil_and_is_special_like_gnu() {
    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::new_context();

    // GNU declares this with DEFVAR_LISP in `syms_of_keyboard'
    // (src/keyboard.c:13925) and leaves the value to `init_sys_modes'
    // (src/sysdep.c:1112), which starts it at Qnil and only assigns
    // c_cc[VERASE] for a live tty. A batch session therefore reads nil, not a
    // number: `normal-erase-is-backspace-setup-frame' (lisp/simple.el) tests
    // (eq tty-erase-char ?\^H), so a hardcoded 0 is a value GNU never has.
    assert_eq!(
        eval.eval_str("tty-erase-char").expect("tty-erase-char"),
        Value::NIL,
        "tty-erase-char starts nil, as init_sys_modes leaves it off a tty"
    );

    // DEFVAR_LISP is also what makes the symbol special, so a `let' around it
    // in a lexical-binding file binds dynamically and callees observe it.
    let seen = eval
        .eval_str("(let ((tty-erase-char 8)) (funcall (lambda () tty-erase-char)))")
        .expect("let over tty-erase-char");
    assert_eq!(
        seen,
        Value::fixnum(8),
        "a let of tty-erase-char must bind dynamically, as DEFVAR_LISP makes it special"
    );
}

#[cfg(windows)]
#[test]
fn w32_ime_gnu_subrs_and_window_id_integration() {
    use crate::emacs_core::display_host::DisplayHost;
    use crate::emacs_core::eval::GuiFrameHostRequest;
    use crate::window::FrameId;
    use neomacs_display_protocol::ime::{
        PrefixImePolicy, W32AsciiSwitchStrategy, W32FocusImePolicy, W32ImeSnapshot,
        W32ImeTargetState,
    };
    use neovm_display::window::DisplayFrameManagerExt;
    use std::sync::{Arc, Mutex};

    #[derive(Clone)]
    struct MockCoreImeHost {
        snapshot: Arc<Mutex<W32ImeSnapshot>>,
        layout: Arc<Mutex<(u16, u16)>>,
        focus_policy: Arc<Mutex<Option<W32FocusImePolicy>>>,
        cancel_count: Arc<Mutex<usize>>,
        native_hwnd: u64,
    }

    impl DisplayHost for MockCoreImeHost {
        fn realize_gui_frame(&mut self, _request: GuiFrameHostRequest) -> Result<(), String> {
            Ok(())
        }
        fn resize_gui_frame(&mut self, _request: GuiFrameHostRequest) -> Result<(), String> {
            Ok(())
        }
        fn w32_get_ime_open_status(&mut self, _frame_id: FrameId) -> Option<bool> {
            Some(self.snapshot.lock().unwrap().open_status)
        }
        fn w32_set_ime_open_status(&mut self, _frame_id: FrameId, open: bool) {
            self.snapshot.lock().unwrap().open_status = open;
        }
        fn w32_get_keyboard_layout(&mut self) -> Option<(u16, u16)> {
            Some(*self.layout.lock().unwrap())
        }
        fn w32_set_keyboard_layout(&mut self, lang_id: u16, layout_id: u16) -> Option<(u16, u16)> {
            let next = (lang_id, layout_id);
            *self.layout.lock().unwrap() = next;
            Some(next)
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
        fn native_frame_window_id(&mut self, _frame_id: FrameId) -> Option<u64> {
            Some(self.native_hwnd)
        }
    }

    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::new_context();
    let buf_id = eval.edit.buffers.current_buffer_id().expect("initial buffer");
    let fid = eval.frame_manager_mut().create_frame("F1", 960, 640, buf_id);
    if let Some(frame) = eval.frame_manager_mut().get_mut(fid) {
        frame.window_system = Some(Value::symbol("w32"));
    }
    let host = MockCoreImeHost {
        snapshot: Arc::new(Mutex::new(W32ImeSnapshot {
            hkl_raw: (0x0804 << 16) | 0x0804,
            open_status: false,
            conversion_mode: W32ImeSnapshot::IME_CMODE_NATIVE | 0x400,
            sentence_mode: 0x0008,
        })),
        layout: Arc::new(Mutex::new((0x0804, 0x0804))),
        focus_policy: Arc::new(Mutex::new(None)),
        cancel_count: Arc::new(Mutex::new(0)),
        native_hwnd: 1193046,
    };
    eval.set_display_host(Box::new(host.clone()));

    // 1. 全部 5 个 GNU w32-* 与 6 个 neomacs-* 原语均已注册为 fboundp
    let fbound = eval
        .eval_str(
            "(list (fboundp 'w32-get-ime-open-status)
                   (fboundp 'w32-set-ime-open-status)
                   (fboundp 'w32-get-valid-keyboard-layouts)
                   (fboundp 'w32-get-keyboard-layout)
                   (fboundp 'w32-set-keyboard-layout)
                   (fboundp 'neomacs-w32-ime-state)
                   (fboundp 'neomacs-w32-set-ime-state)
                   (fboundp 'neomacs-w32-ime-cancel-composition)
                   (fboundp 'neomacs-w32-set-focus-ime-policy)
                   (fboundp 'neomacs-ime-set-prefix-policy)
                   (fboundp 'neomacs-ime-prefix-policy))",
        )
        .expect("fboundp check");
    assert_eq!(fbound, Value::list(vec![Value::T; 11]));

    // 2. w32-get/set-ime-open-status 契约（set 始终返回 nil）
    assert_eq!(
        eval.eval_str("(w32-get-ime-open-status)").unwrap(),
        Value::NIL
    );
    assert_eq!(
        eval.eval_str("(w32-set-ime-open-status t)").unwrap(),
        Value::NIL
    );
    assert_eq!(
        eval.eval_str("(w32-get-ime-open-status)").unwrap(),
        Value::T
    );
    assert_eq!(
        eval.eval_str("(w32-set-ime-open-status nil)").unwrap(),
        Value::NIL
    );
    assert_eq!(
        eval.eval_str("(w32-get-ime-open-status)").unwrap(),
        Value::NIL
    );

    // 3. w32-get/set-keyboard-layout 与类型校验（consp / fixnump）
    let cur = eval.eval_str("(w32-get-keyboard-layout)").unwrap();
    assert_eq!(cur, Value::cons(Value::fixnum(0x0804), Value::fixnum(0x0804)));
    let next = eval
        .eval_str("(w32-set-keyboard-layout '(1033 . 1033))")
        .unwrap();
    assert_eq!(
        next,
        Value::cons(Value::fixnum(1033), Value::fixnum(1033))
    );
    let err_non_cons = eval.eval_str("(w32-set-keyboard-layout 42)").unwrap_err();
    assert!(format!("{err_non_cons:?}").contains("wrong-type-argument"));
    let err_bad_car = eval
        .eval_str("(w32-set-keyboard-layout '(nil . 0))")
        .unwrap_err();
    assert!(format!("{err_bad_car:?}").contains("wrong-type-argument"));

    // 4. w32-get-valid-keyboard-layouts 返回非空 cons 对列表
    let valid = eval.eval_str("(w32-get-valid-keyboard-layouts)").unwrap();
    assert!(valid.is_cons());
    assert!(valid.cons_car().is_cons());

    // 5. GUI frame `'window-id` 与 `'outer-window-id` 返回十进制原生 HWND 字符串
    assert_eq!(
        eval.eval_str("(frame-parameter nil 'window-id)").unwrap(),
        Value::string("1193046")
    );
    assert_eq!(
        eval.eval_str("(frame-parameter nil 'outer-window-id)").unwrap(),
        Value::string("1193046")
    );
    assert_eq!(
        eval.eval_str("(cdr (assq 'window-id (frame-parameters)))")
            .unwrap(),
        Value::string("1193046")
    );

    // 6. 6 个 neomacs-* 扩展原语端到端测试（快照保存/切英/恢复 + 取消组合 + 焦点策略 + 前缀策略）
    eval.eval_str("(neomacs-w32-set-ime-state :native)").unwrap();
    let snap_roundtrip = eval
        .eval_str(
            "(let ((saved (neomacs-w32-ime-state)))
               (neomacs-w32-set-ime-state :ascii nil :close-and-clear-native t)
               (let ((after-ascii (plist-get (neomacs-w32-ime-state) :native)))
                 (neomacs-w32-set-ime-state saved)
                 (list after-ascii (plist-get (neomacs-w32-ime-state) :native))))",
        )
        .unwrap();
    assert_eq!(snap_roundtrip, Value::list(vec![Value::NIL, Value::T]));

    eval.eval_str("(neomacs-w32-ime-cancel-composition)").unwrap();
    assert_eq!(*host.cancel_count.lock().unwrap(), 1);

    eval.eval_str("(neomacs-w32-set-focus-ime-policy t 80 :clear-native-bit)")
        .unwrap();
    let focus = host.focus_policy.lock().unwrap().unwrap();
    assert!(focus.enabled);
    assert_eq!(focus.restore_debounce_ms, 80);
    assert_eq!(focus.ascii_strategy, W32AsciiSwitchStrategy::ClearNativeConversionBit);

    assert_eq!(eval.eval_str("(neomacs-ime-prefix-policy)").unwrap(), Value::NIL);
    assert_eq!(
        eval.eval_str("(neomacs-ime-set-prefix-policy 'restore-after-command)")
            .unwrap(),
        Value::symbol("restore-after-command")
    );
    assert_eq!(
        eval.command_loop().prefix_ime_policy,
        PrefixImePolicy::RestoreAfterCommand
    );
    assert_eq!(
        eval.eval_str("(neomacs-ime-set-prefix-policy nil)").unwrap(),
        Value::NIL
    );
}

#[test]
fn prefix_ime_shield_end_to_end_lifecycle_and_guards() {
    use crate::emacs_core::display_host::DisplayHost;
    use crate::emacs_core::eval::GuiFrameHostRequest;
    use crate::window::FrameId;
    use neomacs_display_protocol::ime::{
        PrefixImePolicy, W32AsciiSwitchStrategy, W32ImeSnapshot, W32ImeTargetState,
    };
    use neovm_display::window::DisplayFrameManagerExt;
    use neovm_value::system_vocab::input::ReadKeySequenceOptions;
    use std::sync::{Arc, Mutex};

    #[derive(Clone)]
    struct MockPrefixImeHost {
        state: Arc<Mutex<W32ImeSnapshot>>,
        events: Arc<Mutex<Vec<&'static str>>>,
    }

    impl MockPrefixImeHost {
        fn new_chinese() -> Self {
            Self {
                state: Arc::new(Mutex::new(W32ImeSnapshot {
                    hkl_raw: (0x0804 << 16) | 0x0804,
                    open_status: true,
                    conversion_mode: W32ImeSnapshot::IME_CMODE_NATIVE,
                    sentence_mode: 0x0008,
                })),
                events: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn is_native(&self) -> bool {
            self.state.lock().unwrap().is_native_active()
        }
    }

    impl DisplayHost for MockPrefixImeHost {
        fn realize_gui_frame(&mut self, _request: GuiFrameHostRequest) -> Result<(), String> {
            Ok(())
        }
        fn resize_gui_frame(&mut self, _request: GuiFrameHostRequest) -> Result<(), String> {
            Ok(())
        }
        fn w32_query_ime_snapshot(&mut self, _frame_id: FrameId) -> Option<W32ImeSnapshot> {
            Some(*self.state.lock().unwrap())
        }
        fn w32_suspend_ime_to_ascii(
            &mut self,
            _frame_id: FrameId,
            _strategy: W32AsciiSwitchStrategy,
            _cancel_preedit: bool,
        ) -> Option<W32ImeSnapshot> {
            let mut s = self.state.lock().unwrap();
            let before = *s;
            s.open_status = false;
            s.conversion_mode &= !W32ImeSnapshot::IME_CMODE_NATIVE;
            self.events.lock().unwrap().push("suspend");
            Some(before)
        }
        fn w32_apply_ime_target(
            &mut self,
            _frame_id: FrameId,
            target: W32ImeTargetState,
            _cancel_preedit: bool,
        ) -> bool {
            let mut s = self.state.lock().unwrap();
            match target {
                W32ImeTargetState::Ascii(_) => {
                    s.open_status = false;
                    s.conversion_mode &= !W32ImeSnapshot::IME_CMODE_NATIVE;
                    self.events.lock().unwrap().push("ascii");
                }
                W32ImeTargetState::Native => {
                    s.open_status = true;
                    s.conversion_mode |= W32ImeSnapshot::IME_CMODE_NATIVE;
                    self.events.lock().unwrap().push("native");
                }
                W32ImeTargetState::Snapshot(snap) => {
                    *s = snap;
                    self.events.lock().unwrap().push("restore");
                }
            }
            true
        }
    }

    crate::test_utils::init_test_tracing();
    let mut ctx = crate::test_utils::new_context();
    let buf_id = ctx.edit.buffers.current_buffer_id().expect("initial buffer");
    let fid = ctx.frame_manager_mut().create_frame("F1", 800, 600, buf_id);
    if let Some(frame) = ctx.frame_manager_mut().get_mut(fid) {
        frame.window_system = Some(Value::symbol("w32"));
    }
    let host = MockPrefixImeHost::new_chinese();
    ctx.set_display_host(Box::new(host.clone()));

    ctx.eval_str(
        "(progn
           (use-global-map (make-sparse-keymap))
           (defvar neomacs-prefix-key-enter-hook nil)
           (defvar neomacs-prefix-key-exit-hook nil)
           (defvar prefix-ime-log nil)
           (setq neomacs-prefix-key-enter-hook
                 (list (lambda () (setq prefix-ime-log (cons 'enter prefix-ime-log)))))
           (setq neomacs-prefix-key-exit-hook
                 (list (lambda () (setq prefix-ime-log (cons 'exit prefix-ime-log)))))
           (let ((sub (make-sparse-keymap)))
             (define-key sub [102] 'ignore)
             (define-key (current-global-map) [3] sub)))",
    )
    .expect("setup prefix keymap");

    // 1. 默认 Disabled：绝不干扰 IME。
    ctx.command_loop_mut().unread_event(Value::fixnum(3));
    ctx.command_loop_mut().unread_event(Value::fixnum(102));
    let disabled_read = ctx
        .read_command_key_sequence_with_options(ReadKeySequenceOptions::for_command_loop())
        .expect("disabled read");
    assert!(matches!(
        disabled_read,
        crate::keyboard::CommandKeySequenceRead::Command { ref keys, .. }
            if *keys == vec![Value::fixnum(3), Value::fixnum(102)]
    ));
    assert!(host.is_native());
    assert!(host.events.lock().unwrap().is_empty());

    // 2. RestoreAfterCommand：C-c 进入前缀即切英，读键提交后由 command_loop 结算恢复中文并触发 hooks。
    ctx.eval_str("(neomacs-ime-set-prefix-policy 'restore-after-command)")
        .unwrap();
    ctx.command_loop_mut().unread_event(Value::fixnum(3));
    ctx.command_loop_mut().unread_event(Value::fixnum(102));
    let read = ctx
        .read_command_key_sequence_with_options(ReadKeySequenceOptions::for_command_loop())
        .expect("read C-c f");
    assert!(matches!(
        read,
        crate::keyboard::CommandKeySequenceRead::Command { ref keys, ref binding }
            if *keys == vec![Value::fixnum(3), Value::fixnum(102)]
                && binding.executed() == Value::symbol("ignore")
    ));
    assert!(!host.is_native(), "must stay ASCII until command settles");
    let lease = ctx.command_loop_mut().pending_command_ime_lease.take();
    assert!(lease.is_some());
    ctx.settle_prefix_ime_lease_after_command(lease);
    assert!(host.is_native(), "must restore Chinese after command");
    assert_eq!(*host.events.lock().unwrap(), vec!["suspend", "restore"]);
    assert_eq!(
        ctx.eval_str("prefix-ime-log").unwrap(),
        Value::list(vec![Value::symbol("exit"), Value::symbol("enter")])
    );

    // 3. 键盘宏回放期间完全免疫，不切 IME。
    host.events.lock().unwrap().clear();
    ctx.eval_str("(setq executing-kbd-macro [3 102])").unwrap();
    ctx.command_loop_mut().unread_event(Value::fixnum(3));
    ctx.command_loop_mut().unread_event(Value::fixnum(102));
    let macro_read = ctx
        .read_command_key_sequence_with_options(ReadKeySequenceOptions::for_command_loop())
        .expect("macro read");
    assert!(matches!(
        macro_read,
        crate::keyboard::CommandKeySequenceRead::Command { ref keys, .. }
            if *keys == vec![Value::fixnum(3), Value::fixnum(102)]
    ));
    assert!(host.is_native());
    assert!(host.events.lock().unwrap().is_empty());
    ctx.eval_str("(setq executing-kbd-macro nil)").unwrap();

    // 4. 半截前缀 C-c 后遇 EOF -> CML NackGuard 自动取消并恢复中文。
    host.events.lock().unwrap().clear();
    ctx.command_loop_mut().unread_event(Value::fixnum(3));
    let eof_read = ctx
        .read_command_key_sequence_with_options(ReadKeySequenceOptions::for_command_loop())
        .expect("eof after prefix");
    assert!(
        matches!(eof_read, crate::keyboard::CommandKeySequenceRead::End(_)),
        "expected End on EOF after prefix, got {eof_read:?}"
    );
    assert!(host.is_native());
    assert_eq!(*host.events.lock().unwrap(), vec!["suspend", "restore"]);

    // 5. 瞬态键映射（overriding-terminal-local-map）激活期间暂缓恢复，退出后恢复中文。
    host.events.lock().unwrap().clear();
    ctx.command_loop_mut().unread_event(Value::fixnum(3));
    ctx.command_loop_mut().unread_event(Value::fixnum(102));
    let _ = ctx
        .read_command_key_sequence_with_options(ReadKeySequenceOptions::for_command_loop())
        .unwrap();
    let lease_tr = ctx.command_loop_mut().pending_command_ime_lease.take();
    ctx.eval_str("(setq overriding-terminal-local-map (make-sparse-keymap))")
        .unwrap();
    ctx.settle_prefix_ime_lease_after_command(lease_tr);
    assert!(!host.is_native(), "transient map active must remain ASCII");
    assert!(ctx.command_loop().pending_command_ime_lease.is_some());
    ctx.eval_str("(setq overriding-terminal-local-map nil)")
        .unwrap();
    let deferred = ctx.command_loop_mut().pending_command_ime_lease.take();
    ctx.settle_prefix_ime_lease_after_command(deferred);
    assert!(host.is_native());

    // 6. 只读 buffer 下不恢复中文（dired/help/magit 友好）。
    host.events.lock().unwrap().clear();
    ctx.command_loop_mut().unread_event(Value::fixnum(3));
    ctx.command_loop_mut().unread_event(Value::fixnum(102));
    let _ = ctx
        .read_command_key_sequence_with_options(ReadKeySequenceOptions::for_command_loop())
        .unwrap();
    let lease_ro = ctx.command_loop_mut().pending_command_ime_lease.take();
    ctx.eval_str("(setq buffer-read-only t)").unwrap();
    ctx.settle_prefix_ime_lease_after_command(lease_ro);
    assert!(!host.is_native(), "read-only buffer must stay ASCII");
    assert_eq!(*host.events.lock().unwrap(), vec!["suspend"]);

    // 7. 用户在命令期间手动切回中文时，结算阶段尊重用户状态不强行覆写。
    ctx.eval_str("(setq buffer-read-only nil)").unwrap();
    host.state.lock().unwrap().open_status = true;
    host.state.lock().unwrap().conversion_mode = W32ImeSnapshot::IME_CMODE_NATIVE;
    host.events.lock().unwrap().clear();
    ctx.command_loop_mut().unread_event(Value::fixnum(3));
    ctx.command_loop_mut().unread_event(Value::fixnum(102));
    let _ = ctx
        .read_command_key_sequence_with_options(ReadKeySequenceOptions::for_command_loop())
        .unwrap();
    let lease_manual = ctx.command_loop_mut().pending_command_ime_lease.take();
    // 模拟用户在命令期间手动切换回中文（带上不同的 sentence_mode）
    {
        let mut s = host.state.lock().unwrap();
        s.open_status = true;
        s.conversion_mode = W32ImeSnapshot::IME_CMODE_NATIVE;
        s.sentence_mode = 0x1234;
    }
    ctx.settle_prefix_ime_lease_after_command(lease_manual);
    assert_eq!(host.state.lock().unwrap().sentence_mode, 0x1234);
    assert_eq!(*host.events.lock().unwrap(), vec!["suspend"]);

    // 8. KeepAscii 策略下命令完成后保持英文。
    host.events.lock().unwrap().clear();
    ctx.command_loop_mut().prefix_ime_policy = PrefixImePolicy::KeepAscii;
    ctx.command_loop_mut().unread_event(Value::fixnum(3));
    ctx.command_loop_mut().unread_event(Value::fixnum(102));
    let _ = ctx
        .read_command_key_sequence_with_options(ReadKeySequenceOptions::for_command_loop())
        .unwrap();
    let lease_keep = ctx.command_loop_mut().pending_command_ime_lease.take();
    ctx.settle_prefix_ime_lease_after_command(lease_keep);
    assert!(!host.is_native());
    assert_eq!(*host.events.lock().unwrap(), vec!["suspend"]);
}

#[test]
fn cml_read_char_timed_timeout_and_sit_for_complete_via_reactor() {
    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::runtime_startup_context();

    // 1. 限时 read-char 无输入时经 CmlReactor CallerTimeout 返回 nil，不阻塞挂起。
    let timed_nil = eval
        .eval_str("(read-char nil nil 0.02)")
        .expect("timed read-char");
    assert_eq!(timed_nil, Value::NIL);

    // 2. 交互模式下 sit-for 超时经 read-event -> CmlReactor::sync 返回 t；
    //    有待读输入时立即返回 nil（UserInput 优先于 CallerTimeout），且不消费该输入。
    let sit_done = eval
        .eval_str("(let ((noninteractive nil)) (sit-for 0.02 t))")
        .expect("interactive sit-for timeout");
    assert_eq!(sit_done, Value::T);

    let sit_interrupted = eval
        .eval_str(
            "(let ((noninteractive nil) (unread-command-events '(?a)))
               (list (sit-for 0.5 t) (read-event nil nil 0.5)))",
        )
        .expect("interactive sit-for interrupted by unread input");
    assert_eq!(
        sit_interrupted,
        Value::list(vec![Value::NIL, Value::fixnum(b'a' as i64)])
    );
}

#[test]
fn cml_read_char_no_source_ordinary_and_idle_timer_race() {
    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::runtime_startup_context();

    // 1. 无外源无界等待下，with-timeout 普通定时器胜出并在 Step 5 安全点抛出非局部跳转。
    let timed_out = eval
        .eval_str("(with-timeout (0.02 'timed-out) (read-key-sequence \"p: \"))")
        .expect("with-timeout over read-key-sequence");
    assert_eq!(timed_out, Value::symbol("timed-out"));

    // 2. 无外源无界等待下，0 延迟空闲定时器必须在 EOF 之前触发。
    let idle_ran = eval
        .eval_str(
            "(let ((ran nil))
               (run-with-idle-timer 0 nil (lambda () (setq ran 'idle-ok)))
               (ignore-errors (read-char))
               ran)",
        )
        .expect("idle timer before EOF");
    assert_eq!(idle_ran, Value::symbol("idle-ok"));
}

#[cfg(windows)]
#[test]
fn cml_with_timeout_unwind_mid_prefix_restores_ime() {
    use crate::emacs_core::display_host::DisplayHost;
    use crate::emacs_core::eval::GuiFrameHostRequest;
    use crate::window::FrameId;
    use neomacs_display_protocol::ime::{
        W32AsciiSwitchStrategy, W32ImeSnapshot, W32ImeTargetState,
    };
    use neovm_display::window::DisplayFrameManagerExt;
    use std::sync::{Arc, Mutex};

    #[derive(Clone)]
    struct MockUnwindImeHost {
        state: Arc<Mutex<W32ImeSnapshot>>,
        events: Arc<Mutex<Vec<&'static str>>>,
    }

    impl DisplayHost for MockUnwindImeHost {
        fn realize_gui_frame(&mut self, _request: GuiFrameHostRequest) -> Result<(), String> {
            Ok(())
        }
        fn resize_gui_frame(&mut self, _request: GuiFrameHostRequest) -> Result<(), String> {
            Ok(())
        }
        fn w32_query_ime_snapshot(&mut self, _frame_id: FrameId) -> Option<W32ImeSnapshot> {
            Some(*self.state.lock().unwrap())
        }
        fn w32_suspend_ime_to_ascii(
            &mut self,
            _frame_id: FrameId,
            _strategy: W32AsciiSwitchStrategy,
            _cancel_preedit: bool,
        ) -> Option<W32ImeSnapshot> {
            let mut s = self.state.lock().unwrap();
            let before = *s;
            s.open_status = false;
            s.conversion_mode &= !W32ImeSnapshot::IME_CMODE_NATIVE;
            self.events.lock().unwrap().push("suspend");
            Some(before)
        }
        fn w32_apply_ime_target(
            &mut self,
            _frame_id: FrameId,
            target: W32ImeTargetState,
            _cancel_preedit: bool,
        ) -> bool {
            let mut s = self.state.lock().unwrap();
            match target {
                W32ImeTargetState::Snapshot(snap) => {
                    *s = snap;
                    self.events.lock().unwrap().push("restore");
                }
                W32ImeTargetState::Ascii(_) => {
                    s.open_status = false;
                    s.conversion_mode &= !W32ImeSnapshot::IME_CMODE_NATIVE;
                    self.events.lock().unwrap().push("ascii");
                }
                W32ImeTargetState::Native => {
                    s.open_status = true;
                    s.conversion_mode |= W32ImeSnapshot::IME_CMODE_NATIVE;
                    self.events.lock().unwrap().push("native");
                }
            }
            true
        }
    }

    crate::test_utils::init_test_tracing();
    let mut ctx = crate::test_utils::runtime_startup_context();
    let buf_id = ctx.edit.buffers.current_buffer_id().expect("initial buffer");
    let fid = ctx.frame_manager_mut().create_frame("F1", 800, 600, buf_id);
    if let Some(frame) = ctx.frame_manager_mut().get_mut(fid) {
        frame.window_system = Some(Value::symbol("w32"));
    }
    let host = MockUnwindImeHost {
        state: Arc::new(Mutex::new(W32ImeSnapshot {
            hkl_raw: (0x0804 << 16) | 0x0804,
            open_status: true,
            conversion_mode: W32ImeSnapshot::IME_CMODE_NATIVE,
            sentence_mode: 0x0008,
        })),
        events: Arc::new(Mutex::new(Vec::new())),
    };
    ctx.set_display_host(Box::new(host.clone()));

    // 构造 C-c 前缀键映射并开启 restore-after-command，仅塞入前缀键 C-c（无续键），
    // 再经 with-timeout 在 read_char 的 CmlReactor::sync 等待中抛非局部跳转展开栈，
    // 验证 KeySeqScope 的 CML NackGuard 在 Flow::Throw 展开时确定性恢复中文 IME。
    let outcome = ctx
        .eval_str(
            "(progn
               (use-global-map (make-sparse-keymap))
               (let ((sub (make-sparse-keymap)))
                 (define-key sub [102] 'ignore)
                 (define-key (current-global-map) [3] sub))
               (neomacs-ime-set-prefix-policy 'restore-after-command)
               (let ((unread-command-events '(3)))
                 (with-timeout (0.02 'timeout-unwound)
                   (read-key-sequence nil))))",
        )
        .expect("with-timeout mid-prefix unwind");

    assert_eq!(outcome, Value::symbol("timeout-unwound"));
    assert!(
        host.state.lock().unwrap().is_native_active(),
        "mid-prefix with-timeout unwind must restore Chinese IME via NackGuard"
    );
    assert_eq!(*host.events.lock().unwrap(), vec!["suspend", "restore"]);
}

/// 构造跨平台真实异步子进程命令（Windows 用 `cmd.exe /c`，Unix 用 `/bin/sh -c`）。
fn shell_async_command(win_cmd: &str, unix_cmd: &str) -> String {
    #[cfg(windows)]
    {
        let _ = unix_cmd;
        let escaped = win_cmd.replace('\\', "\\\\").replace('"', "\\\"");
        format!("(list \"cmd.exe\" \"/c\" \"{escaped}\")")
    }
    #[cfg(not(windows))]
    {
        let _ = win_cmd;
        let escaped = unix_cmd.replace('\\', "\\\\").replace('"', "\\\"");
        format!("(list \"/bin/sh\" \"-c\" \"{escaped}\")")
    }
}

#[test]
fn cml_wait_timer_beats_process_io_and_invalidates_stale_snapshot() {
    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::runtime_startup_context();

    // 1. TimerDue (P3) 优先于 ProcessIoReady (P4)：0-delay 定时器删除目标进程时，
    //    ProcessIoReady 的 with_nack(InvalidateProcessScratch) 使旧 fd 快照失效，安全退出不崩溃。
    let cmd = shell_async_command("echo from-proc", "echo from-proc");
    let timer_deletes_proc = format!(
        "(let* ((log nil)
                (proc (make-process
                       :name \"cml-timer-del\"
                       :command {cmd}
                       :connection-type 'pipe
                       :filter (lambda (_p out) (push (cons 'filter out) log))
                       :sentinel (lambda (_p _ev) (push 'sentinel log)))))
           (run-at-time 0 nil (lambda ()
                                (push 'timer log)
                                (when (process-live-p proc)
                                  (delete-process proc))))
           (accept-process-output proc 1.0)
           (list (memq 'timer log) (not (process-live-p proc))))"
    );
    let res = eval
        .eval_str(&timer_deletes_proc)
        .expect("timer deleting process during accept-process-output");
    assert_eq!(
        res,
        Value::list(vec![
            Value::list(vec![Value::symbol("timer")]),
            Value::T
        ])
    );

    // 2. TimerDue 入队 unread-command-events 后，按 GNU process.c:5501-5504 立刻由
    //    CommandInputRequeued 截断等待，不继续阻塞等待进程输出。
    let cmd2 = shell_async_command("ping -n 3 127.0.0.1 >nul", "sleep 2");
    let timer_requeues_input = format!(
        "(let* ((proc (make-process
                       :name \"cml-timer-unread\"
                       :command {cmd2}
                       :connection-type 'pipe
                       :filter #'ignore)))
           (unwind-protect
               (let ((noninteractive nil)
                     (unread-command-events nil))
                 (run-at-time 0 nil (lambda ()
                                      (setq unread-command-events (list ?z))))
                 (list (sit-for 0.5 t) (read-event nil nil 0.5)))
             (when (process-live-p proc)
               (delete-process proc))))"
    );
    let res2 = eval
        .eval_str(&timer_requeues_input)
        .expect("timer queueing unread-command-events interrupts sit-for");
    assert_eq!(
        res2,
        Value::list(vec![Value::NIL, Value::fixnum(b'z' as i64)])
    );
}

#[test]
fn cml_wait_deadline_suppresses_timer_when_run_timers_false_but_drains_process() {
    use neovm_system::emacs_core::wait::{WaitBlockActivity, WaitContextExt, WaitRequest};

    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::runtime_startup_context();

    // 1. 真实限时等待：短截止先于晚到期定时器返回，不提前触发定时器；随后继续等待才触发。
    let deadline_order = eval
        .eval_str(
            "(let ((fired nil))
               (run-at-time 0.12 nil (lambda () (setq fired t)))
               (let ((before (progn (accept-process-output nil 0.02) fired)))
                 (sleep-for 0.18)
                 (list before fired)))",
        )
        .expect("deadline before later timer");
    assert_eq!(deadline_order, Value::list(vec![Value::NIL, Value::T]));

    // 2. 强制核验 I2（GNU process.c:5469-5499）：当 deadline_elapsed 使 PostBlock 的
    //    run_timers = false 时，即便存在已到期的 0-delay 定时器也不触发 TimerDue，
    //    但仍完整排空就绪进程输出。
    let cmd = shell_async_command("echo i2-output", "echo i2-output");
    let setup = format!(
        "(progn
           (setq cml-i2-timer-fired nil
                 cml-i2-proc-output \"\")
           (setq cml-i2-proc
                 (make-process
                  :name \"cml-i2-proc\"
                  :command {cmd}
                  :connection-type 'pipe
                  :filter (lambda (_p s) (setq cml-i2-proc-output (concat cml-i2-proc-output s)))
                  :sentinel #'ignore))
           ;; 给子进程片刻将管道写入内核缓冲区，但不运行本次等待的 timer
           (accept-process-output cml-i2-proc 0.001 nil t)
           (run-at-time 0 nil (lambda () (setq cml-i2-timer-fired t)))
           t)"
    );
    eval.eval_str(&setup).expect("setup I2 test");

    // 显式走 Stage B 统一的 service_wait_request_block_activity_for_test(..., run_timers=false)
    let req = WaitRequest::service_once(false);
    let outcome = eval
        .service_wait_request_block_activity_for_test(&req, WaitBlockActivity::poll(), false)
        .expect("post-block with run_timers=false");
    assert!(
        !outcome.has_timer_activity(),
        "I2: run_timers=false must suppress TimerDue arm"
    );
    let timer_fired_now = eval
        .eval_str("cml-i2-timer-fired")
        .expect("read cml-i2-timer-fired");
    assert_eq!(
        timer_fired_now,
        Value::NIL,
        "I2: 0-delay timer must not execute when allow_timers is false"
    );

    // 放开 timer 并收尾清理子进程，确认该定时器随后正常执行。
    let cleanup = eval
        .eval_str(
            "(progn
               (sleep-for 0.02)
               (let ((saw-timer cml-i2-timer-fired))
                 (when (process-live-p cml-i2-proc)
                   (accept-process-output cml-i2-proc 1.0)
                   (when (process-live-p cml-i2-proc)
                     (delete-process cml-i2-proc)))
                 saw-timer))",
        )
        .expect("cleanup I2 test");
    assert_eq!(cleanup, Value::T);
}

#[test]
fn cml_wait_keyboard_input_beats_active_process_filter() {
    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::runtime_startup_context();

    let cmd = shell_async_command(
        "for /L %i in (1,1,15) do @echo burst-%i",
        "i=1; while [ $i -le 15 ]; do echo burst-$i; i=$((i+1)); done",
    );
    let form = format!(
        "(let* ((chunks 0)
                (proc (make-process
                       :name \"cml-kbd-vs-proc\"
                       :command {cmd}
                       :connection-type 'pipe
                       :filter (lambda (_p _s) (setq chunks (1+ chunks)))
                       :sentinel #'ignore)))
           (unwind-protect
               (let ((noninteractive nil)
                     (unread-command-events (list ?k)))
                 (list (sit-for 1.0 t) (read-event nil nil 0.5)))
             (when (process-live-p proc)
               (delete-process proc))))"
    );
    let res = eval
        .eval_str(&form)
        .expect("keyboard input preempts active process output");
    assert_eq!(res, Value::list(vec![Value::NIL, Value::fixnum(b'k' as i64)]));
}

#[test]
fn cml_wait_sentinel_and_minimum_drain_deliver_full_burst_and_exit() {
    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::runtime_startup_context();

    let cmd = shell_async_command(
        "echo L1& echo L2& echo L3& echo L4",
        "printf 'L1\\nL2\\nL3\\nL4\\n'",
    );
    let form = format!(
        "(let* ((output \"\")
                (events nil)
                (proc (make-process
                       :name \"cml-min-drain\"
                       :command {cmd}
                       :connection-type 'pipe
                       :filter (lambda (_p s) (setq output (concat output s)))
                       :sentinel (lambda (_p ev) (push ev events))))
                (guard 0))
           (while (and (or (process-live-p proc) (null events))
                       (< guard 40))
             (setq guard (1+ guard))
             (accept-process-output proc 0.2))
           (list (not (process-live-p proc))
                 (and (string-match-p \"L1\" output)
                      (string-match-p \"L2\" output)
                      (string-match-p \"L3\" output)
                      (string-match-p \"L4\" output)
                      t)
                 (and events
                      (string-match-p \"finished\" (car events))
                      t)))"
    );
    let res = eval
        .eval_str(&form)
        .expect("sentinel and MINIMUM drain full burst");
    assert_eq!(res, Value::list(vec![Value::T, Value::T, Value::T]));
}

#[test]
fn cml_wait_physical_host_key_preempts_process_io_before_filter() {
    use crate::keyboard::{InputEvent, KeyEvent};
    use neovm_system::emacs_core::wait::{WaitBlockActivity, WaitContextExt, WaitRequest};

    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::runtime_startup_context();
    let publisher = crate::host_input::HostInputPublisher::install(&mut eval);

    // 1. 启动会立刻吐出数据的真实异步子进程，留出短窗口让内核/读线程把输出送达管道缓冲，
    //    同时注册 0-delay 定时器并经真实宿主输入通道发送物理按键 ?z（不走 unread-command-events）。
    let cmd = shell_async_command("echo payload-ready", "echo payload-ready");
    let setup = format!(
        "(progn
           (setq cml-phys-filter-ran 0
                 cml-phys-output \"\"
                 cml-phys-timer-ran nil
                 cml-phys-proc
                 (make-process
                  :name \"cml-phys-kbd-vs-proc\"
                  :command {cmd}
                  :connection-type 'pipe
                  :filter (lambda (_p s)
                            (setq cml-phys-filter-ran (1+ cml-phys-filter-ran)
                                  cml-phys-output (concat cml-phys-output s)))
                  :sentinel #'ignore))
           (run-at-time 0 nil (lambda () (setq cml-phys-timer-ran t)))
           t)"
    );
    eval.eval_str(&setup).expect("setup physical key preemption");
    std::thread::sleep(std::time::Duration::from_millis(80));

    publisher
        .send(InputEvent::KeyPress {
            key: KeyEvent::char('z'),
            emacs_frame_id: 0,
        })
        .expect("publish physical host key");

    // 2. read_command_input 醒来服务：
    //    - P3 TimerDue 仍须先于 P3 CommandInputStaged 运行（GNU detect_input_pending_run_timers）；
    //    - P3 CommandInputStaged 必须抢在 P4 ProcessIo 之前返回 CommandInputPending，
    //      不得在返回按键前先执行进程 filter。
    let req = WaitRequest::read_command_input_forever();
    let outcome = eval
        .service_wait_request_block_activity_for_test(&req, WaitBlockActivity::poll(), true)
        .expect("post-block with physical host key");
    assert!(
        outcome.has_command_input_pending(),
        "physical host key must report CommandInputPending"
    );
    assert!(
        outcome.has_timer_activity(),
        "P3 TimerDue must run ahead of P3 CommandInputStaged"
    );
    assert!(
        !outcome.has_any_process_activity(),
        "P3 CommandInputStaged must preempt P4 ProcessIo before running filter"
    );
    assert_eq!(
        eval.eval_str("cml-phys-filter-ran")
            .expect("read cml-phys-filter-ran"),
        Value::fixnum(0),
        "process filter must not execute ahead of pending physical host key"
    );
    assert_eq!(
        eval.eval_str("cml-phys-timer-ran")
            .expect("read cml-phys-timer-ran"),
        Value::T
    );

    // 3. 物理按键被正常消费；随后 accept-process-output（read_kbd == 0）即使通道有新物理按键，
    //    也绝不能被按键截胡，管道残留数据完整送达 filter 且新按键保持未消费。
    let key = eval
        .eval_str("(let ((noninteractive nil)) (read-event nil nil 0.2))")
        .expect("read physical host key");
    assert_eq!(key, Value::fixnum(b'z' as i64));

    publisher
        .send(InputEvent::KeyPress {
            key: KeyEvent::char('q'),
            emacs_frame_id: 0,
        })
        .expect("publish second physical host key");

    let after = eval
        .eval_str(
            "(let ((guard 0))
               (while (and (not (string-match-p \"payload-ready\" cml-phys-output))
                           (< guard 20))
                 (setq guard (1+ guard))
                 (accept-process-output cml-phys-proc 0.1))
               (when (process-live-p cml-phys-proc)
                 (delete-process cml-phys-proc))
               (list (and (string-match-p \"payload-ready\" cml-phys-output) t)
                     (let ((noninteractive nil)) (read-event nil nil 0.2))))",
        )
        .expect("accept-process-output drains payload without consuming key");
    assert_eq!(
        after,
        Value::list(vec![Value::T, Value::fixnum(b'q' as i64)])
    );
}

#[cfg(windows)]
#[test]
fn windows_child_status_source_wakes_and_shortcuts_idle_walks() {
    use neovm_system::emacs_core::process::{
        SystemProcessExt, child_status::status_notify_totals,
    };
    use neovm_system::emacs_core::wait::{WaitBlockActivity, WaitContextExt, WaitRequest};

    crate::test_utils::init_test_tracing();
    let mut eval = crate::test_utils::runtime_startup_context();

    // 1. 启动常驻静默 Windows 子进程（直接起 ping.exe 避免 cmd.exe 孙进程句柄残留）：
    //    必须挂上原生 ChildStatusSource，不再依赖 100ms 周期轮询。
    eval.eval_str(
        "(setq cml-w32-long-proc
               (make-process
                :name \"cml-w32-long\"
                :command '(\"ping.exe\" \"-n\" \"6\" \"127.0.0.1\")
                :connection-type 'pipe
                :filter #'ignore
                :sentinel #'ignore))",
    )
    .expect("spawn long-lived windows child");

    assert!(
        !eval.processes().needs_periodic_process_poll(),
        "Windows live child with native ChildStatusSource must not require 100ms periodic poll"
    );

    // 2. 子进程存活且未退出期间，连续等待轮次必须 O(1) 短路 record_child_status_changes（零全表扫描）。
    let (walks_before, _, _) = status_notify_totals();
    let req = WaitRequest::read_command_input_forever();
    let _ = eval
        .service_wait_request_first_pass_for_test(&req)
        .expect("first pass while child live");
    let _ = eval
        .service_wait_request_block_activity_for_test(&req, WaitBlockActivity::poll(), false)
        .expect("post-block pass while child live");
    let _ = eval
        .service_wait_request_once_outcome(&WaitRequest::service_once(false))
        .expect("poll pass while child live");
    let (walks_after, _, _) = status_notify_totals();
    assert_eq!(
        walks_after, walks_before,
        "Windows wait passes must short-circuit record_child_status_changes while no child exited"
    );

    // 3. 启动静默快速退出的子进程：原生 RegisterWaitForSingleObject 回调必须立刻唤醒阻塞等待并派发 sentinel。
    eval.eval_str(
        "(progn
           (setq cml-w32-fast-sentinel nil
                 cml-w32-fast-proc
                 (make-process
                  :name \"cml-w32-fast\"
                  :command '(\"cmd.exe\" \"/c\" \"exit 0\")
                  :connection-type 'pipe
                  :filter #'ignore
                  :sentinel (lambda (_p ev) (setq cml-w32-fast-sentinel ev))))
           t)",
    )
    .expect("spawn fast quiet windows child");

    let start = std::time::Instant::now();
    let res = eval
        .eval_str(
            "(let ((guard 0))
               (while (and (or (process-live-p cml-w32-fast-proc)
                               (null cml-w32-fast-sentinel))
                           (< guard 20))
                 (setq guard (1+ guard))
                 (accept-process-output cml-w32-fast-proc 1.0))
               (list (not (process-live-p cml-w32-fast-proc))
                     (and cml-w32-fast-sentinel
                          (string-match-p \"finished\" cml-w32-fast-sentinel)
                          t)))",
        )
        .expect("wait for fast quiet windows child exit");
    let elapsed = start.elapsed();
    assert_eq!(res, Value::list(vec![Value::T, Value::T]));
    assert!(
        elapsed < std::time::Duration::from_millis(800),
        "Windows child exit must wake promptly via native event, took {elapsed:?}"
    );

    // 4. 验证原生退出锁存同步打通 reap_observed_child：子进程静默退出后不经 accept-process-output，
    //    直接查询 (process-status) 也能观察到 'exit（对齐 GNU SIGCHLD 语义）。
    eval.eval_str(
        "(setq cml-w32-obs-proc
               (make-process
                :name \"cml-w32-obs\"
                :command '(\"cmd.exe\" \"/c\" \"exit 0\")
                :connection-type 'pipe
                :filter #'ignore
                :sentinel #'ignore))",
    )
    .expect("spawn observed windows child");
    std::thread::sleep(std::time::Duration::from_millis(120));
    let obs_status = eval
        .eval_str(
            "(prog1 (process-status cml-w32-obs-proc)
               (accept-process-output cml-w32-obs-proc 0.2)
               (when (process-live-p cml-w32-obs-proc)
                 (delete-process cml-w32-obs-proc)))",
        )
        .expect("observe exited windows child status");
    assert_eq!(obs_status, Value::symbol("exit"));

    // 5. 清理常驻子进程并回收其句柄。
    eval.eval_str(
        "(when (process-live-p cml-w32-long-proc)
           (delete-process cml-w32-long-proc))",
    )
    .expect("cleanup long-lived windows child");
}
