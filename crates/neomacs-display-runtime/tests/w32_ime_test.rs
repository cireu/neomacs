//! `FocusImeController` 状态机集成测试（使用 Mock 后端，零真实桌面窗口依赖）。

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use neomacs_display_protocol::ime::{
    W32AsciiSwitchStrategy, W32FocusImePolicy, W32ImeSnapshot, W32ImeTargetState,
};
use neomacs_display_runtime::render_thread::w32_ime::{
    FocusImeController, ImeWindowId, NativeWindowHandle, PlatformImeBackend,
};

#[derive(Default)]
struct MockImeBackend {
    ime_wnd_map: HashMap<NativeWindowHandle, ImeWindowId>,
    owned: HashSet<usize>,
    snapshots: HashMap<ImeWindowId, W32ImeSnapshot>,
    fail_restore_once: bool,
    cancel_calls: usize,
    layout: (u16, u16),
}

impl MockImeBackend {
    fn with_chinese_window(win: usize, ime_wnd: usize) -> Self {
        let mut m = Self {
            layout: (0x0804, 0x0804),
            ..Self::default()
        };
        m.add_window(
            win,
            ime_wnd,
            W32ImeSnapshot {
                hkl_raw: (0x0804 << 16) | 0x0804,
                open_status: true,
                conversion_mode: W32ImeSnapshot::IME_CMODE_NATIVE | 0x400,
                sentence_mode: 0x0008,
            },
        );
        m
    }

    fn add_window(&mut self, win: usize, ime_wnd: usize, snap: W32ImeSnapshot) {
        self.ime_wnd_map
            .insert(NativeWindowHandle(win), ImeWindowId(ime_wnd));
        self.owned.insert(win);
        self.owned.insert(ime_wnd);
        self.snapshots.entry(ImeWindowId(ime_wnd)).or_insert(snap);
    }

    fn snapshot_of(&self, ime_wnd: usize) -> W32ImeSnapshot {
        self.snapshots[&ImeWindowId(ime_wnd)]
    }
}

impl PlatformImeBackend for MockImeBackend {
    fn ime_window_for(&self, win: NativeWindowHandle) -> Option<ImeWindowId> {
        self.ime_wnd_map.get(&win).copied()
    }

    fn is_owned_by_current_process(&self, hwnd_raw: usize) -> bool {
        self.owned.contains(&hwnd_raw)
    }

    fn get_open_status(&self, win: NativeWindowHandle) -> bool {
        self.query_snapshot(win).is_some_and(|s| s.open_status)
    }

    fn set_open_status(&mut self, win: NativeWindowHandle, open: bool) -> bool {
        let Some(ime) = self.ime_window_for(win) else {
            return false;
        };
        if let Some(s) = self.snapshots.get_mut(&ime) {
            s.open_status = open;
            return true;
        }
        false
    }

    fn query_snapshot(&self, win: NativeWindowHandle) -> Option<W32ImeSnapshot> {
        let ime = self.ime_window_for(win)?;
        self.snapshots.get(&ime).copied()
    }

    fn switch_to_ascii(
        &mut self,
        win: NativeWindowHandle,
        strategy: W32AsciiSwitchStrategy,
        cancel_preedit: bool,
    ) -> Option<W32ImeSnapshot> {
        if cancel_preedit {
            self.cancel_calls += 1;
        }
        let ime = self.ime_window_for(win)?;
        let s = self.snapshots.get_mut(&ime)?;
        let before = *s;
        match strategy {
            W32AsciiSwitchStrategy::CloseOpenStatus => s.open_status = false,
            W32AsciiSwitchStrategy::ClearNativeConversionBit => {
                s.conversion_mode &= !W32ImeSnapshot::IME_CMODE_NATIVE;
            }
            W32AsciiSwitchStrategy::CloseAndClearNative { .. } => {
                s.conversion_mode &= !W32ImeSnapshot::IME_CMODE_NATIVE;
                s.open_status = false;
            }
        }
        Some(before)
    }

    fn switch_to_native(&mut self, win: NativeWindowHandle) -> bool {
        let Some(ime) = self.ime_window_for(win) else {
            return false;
        };
        if let Some(s) = self.snapshots.get_mut(&ime) {
            s.open_status = true;
            s.conversion_mode |= W32ImeSnapshot::IME_CMODE_NATIVE;
            return true;
        }
        false
    }

    fn restore_snapshot(&mut self, win: NativeWindowHandle, snap: W32ImeSnapshot) -> bool {
        if self.fail_restore_once {
            self.fail_restore_once = false;
            return false;
        }
        let Some(ime) = self.ime_window_for(win) else {
            return false;
        };
        self.snapshots.insert(ime, snap);
        true
    }

    fn cancel_composition(&mut self, _win: NativeWindowHandle) {
        self.cancel_calls += 1;
    }

    fn get_keyboard_layout(&self) -> Option<(u16, u16)> {
        Some(self.layout)
    }

    fn set_keyboard_layout(&mut self, lang_id: u16, layout_id: u16) -> Option<(u16, u16)> {
        self.layout = (lang_id, layout_id);
        Some(self.layout)
    }
}

#[test]
fn focus_gain_saves_closes_and_debounced_blur_restores_without_intra_frame_flicker() {
    let mut backend = MockImeBackend::with_chinese_window(100, 900);
    backend.add_window(
        200,
        900,
        backend.snapshot_of(900),
    );
    let mut ctrl = FocusImeController::new(backend);
    let t0 = Instant::now();

    ctrl.set_policy(
        W32FocusImePolicy {
            enabled: true,
            restore_debounce_ms: 50,
            ascii_strategy: W32AsciiSwitchStrategy::default(),
        },
        t0,
    );

    // 1. Frame 1 获焦：保存原中文快照并切英。
    ctrl.on_focus_change(1, NativeWindowHandle(100), true, t0);
    assert!(!ctrl.query_snapshot(NativeWindowHandle(100)).unwrap().is_native_active());
    assert!(ctrl.next_deadline().is_none());

    // 2. Frame 1 失焦 -> 启动 50ms 防抖；20ms 后 Frame 2 获焦 -> 取消防抖不闪回中文！
    ctrl.on_focus_change(1, NativeWindowHandle(100), false, t0 + Duration::from_millis(10));
    assert!(ctrl.next_deadline().is_some());
    ctrl.on_focus_change(2, NativeWindowHandle(200), true, t0 + Duration::from_millis(30));
    assert!(ctrl.next_deadline().is_none());
    assert!(!ctrl.query_snapshot(NativeWindowHandle(200)).unwrap().is_native_active());

    // 3. Frame 2 也失焦 -> 40ms 未到期保持英文；50ms 到期后准确恢复原中文态。
    ctrl.on_focus_change(2, NativeWindowHandle(200), false, t0 + Duration::from_millis(40));
    assert!(!ctrl.poll_due_restore(t0 + Duration::from_millis(80)));
    assert!(!ctrl.query_snapshot(NativeWindowHandle(200)).unwrap().is_native_active());
    assert!(ctrl.poll_due_restore(t0 + Duration::from_millis(90)));
    let restored = ctrl.query_snapshot(NativeWindowHandle(200)).unwrap();
    assert!(restored.is_native_active());
    assert_eq!(restored.conversion_mode, W32ImeSnapshot::IME_CMODE_NATIVE | 0x400);
    assert_eq!(restored.sentence_mode, 0x0008);
}

#[test]
fn adopt_frame_id_migrates_pending_focus_key_and_exit_always_restores() {
    let backend = MockImeBackend::with_chinese_window(100, 900);
    let mut ctrl = FocusImeController::new(backend);
    let t0 = Instant::now();
    ctrl.set_policy(
        W32FocusImePolicy {
            enabled: true,
            restore_debounce_ms: 50,
            ascii_strategy: W32AsciiSwitchStrategy::default(),
        },
        t0,
    );

    // 窗口领养前先按临时 ID 0 获焦
    ctrl.on_focus_change(0, NativeWindowHandle(100), true, t0);
    assert!(!ctrl.query_snapshot(NativeWindowHandle(100)).unwrap().is_native_active());

    // 领养为主 frame ID 42：旧键 0 被迁移，之后 42 失焦应能正常进入防抖恢复
    ctrl.adopt_frame_id(0, 42, NativeWindowHandle(100), true, t0 + Duration::from_millis(5));
    ctrl.on_focus_change(42, NativeWindowHandle(100), false, t0 + Duration::from_millis(10));
    assert!(ctrl.next_deadline().is_some());

    // 未等防抖到期即退出进程 -> restore_all_on_exit 同步立即恢复原中文快照
    ctrl.restore_all_on_exit();
    assert!(ctrl.query_snapshot(NativeWindowHandle(100)).unwrap().is_native_active());
}

#[test]
fn failed_restore_keeps_entry_for_retry_and_apply_target_roundtrips() {
    let mut backend = MockImeBackend::with_chinese_window(100, 900);
    backend.fail_restore_once = true;
    let mut ctrl = FocusImeController::new(backend);
    let t0 = Instant::now();
    ctrl.set_policy(
        W32FocusImePolicy {
            enabled: true,
            restore_debounce_ms: 10,
            ascii_strategy: W32AsciiSwitchStrategy::default(),
        },
        t0,
    );
    ctrl.on_focus_change(1, NativeWindowHandle(100), true, t0);
    ctrl.on_focus_change(1, NativeWindowHandle(100), false, t0);
    // 第一次到期恢复模拟失败：不应丢弃记录
    assert!(ctrl.poll_due_restore(t0 + Duration::from_millis(20)));
    assert!(!ctrl.query_snapshot(NativeWindowHandle(100)).unwrap().is_native_active());
    // 退出时重试应成功恢复
    ctrl.restore_all_on_exit();
    assert!(ctrl.query_snapshot(NativeWindowHandle(100)).unwrap().is_native_active());

    // 显式切英 -> 显式切中
    assert!(ctrl.apply_target_state(
        NativeWindowHandle(100),
        W32ImeTargetState::Ascii(W32AsciiSwitchStrategy::CloseOpenStatus),
        true,
    ));
    assert!(!ctrl.get_open_status(NativeWindowHandle(100)));
    assert!(ctrl.apply_target_state(NativeWindowHandle(100), W32ImeTargetState::Native, false));
    assert!(ctrl.query_snapshot(NativeWindowHandle(100)).unwrap().is_native_active());
}
