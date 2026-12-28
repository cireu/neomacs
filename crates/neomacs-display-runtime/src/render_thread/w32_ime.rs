//! 渲染/UI 线程原生 Windows IME 控制器与焦点防抖状态机。
//!
//! 职责边界：
//! - 通过 [`PlatformImeBackend`] 抽象隔离 Win32 IMM32/`WM_IME_CONTROL` 调用与状态机逻辑，
//!   便于在不依赖真实桌面窗口的单元测试中注入 `MockImeBackend`；
//! - 全部对 `DefaultIMEWnd` 的跨窗口控制消息一律走 `SendMessageTimeoutW(..., SMTO_ABORTIFHUNG, 50ms)`，
//!   防止故障第三方输入法阻塞渲染/UI 主线程；
//! - [`FocusImeController`] 以 CML 风格的 `choose([FocusIn, Deadline(debounce_ms), Exit])`
//!   在 UI 线程本地实现“获焦保存并关系统 IME、全失焦 50ms 防抖恢复、退出必恢复”，
//!   彻底取代外部常驻 Python helper 且保持 0% 静止 CPU。

use std::collections::HashMap;
use std::time::{Duration, Instant};

use neomacs_display_protocol::ime::{
    W32AsciiSwitchStrategy, W32FocusImePolicy, W32ImeSnapshot, W32ImeTargetState,
};

/// 平台无关的原生窗口句柄包装（Windows 上承载 `HWND as usize`，0 表示无效）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct NativeWindowHandle(pub usize);

impl NativeWindowHandle {
    pub const INVALID: Self = Self(0);

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

/// 默认 IME 窗口标识（Windows 上为 `ImmGetDefaultIMEWnd(hwnd)`，用于多 frame 共享 IME 上下文去重）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ImeWindowId(pub usize);

/// 平台 IME 底层访问接口（隔离 Win32 API 与可测状态机）。
pub trait PlatformImeBackend {
    /// 获取窗口对应的默认 IME 窗口标识；窗口不属于本进程或无效时返回 `None`。
    fn ime_window_for(&self, win: NativeWindowHandle) -> Option<ImeWindowId>;

    /// 检查给定窗口或 IME 窗口是否仍归属于当前进程。
    fn is_owned_by_current_process(&self, hwnd_raw: usize) -> bool;

    /// 读取 GNU 语义的 IME OpenStatus（`ImmGetOpenStatus` + `DefaultIMEWnd` 兜底）。
    fn get_open_status(&self, win: NativeWindowHandle) -> bool;

    /// 设置 GNU 语义的 IME OpenStatus（`ImmSetOpenStatus` + `DefaultIMEWnd` 同步）。
    fn set_open_status(&mut self, win: NativeWindowHandle, open: bool) -> bool;

    /// 查询完整 IME 状态快照（HKL + OpenStatus + ConversionMode + SentenceMode）。
    fn query_snapshot(&self, win: NativeWindowHandle) -> Option<W32ImeSnapshot>;

    /// 原子保存原快照并切换到英文/ASCII 态（可选同时取消未上屏组合串）。
    fn switch_to_ascii(
        &mut self,
        win: NativeWindowHandle,
        strategy: W32AsciiSwitchStrategy,
        cancel_preedit: bool,
    ) -> Option<W32ImeSnapshot>;

    /// 切换到中文/本土输入态（打开 OpenStatus 并置位 `IME_CMODE_NATIVE`）。
    fn switch_to_native(&mut self, win: NativeWindowHandle) -> bool;

    /// 按先前保存的快照恢复 IME 状态。
    fn restore_snapshot(&mut self, win: NativeWindowHandle, snap: W32ImeSnapshot) -> bool;

    /// 取消当前窗口正在进行的 IME 组合（避免幽灵 preedit）。
    fn cancel_composition(&mut self, win: NativeWindowHandle);

    /// 获取当前 UI 线程键盘布局 `(lang_id, layout_id)`。
    fn get_keyboard_layout(&self) -> Option<(u16, u16)>;

    /// 激活当前 UI 线程键盘布局，成功返回实际激活的 `(lang_id, layout_id)`。
    fn set_keyboard_layout(&mut self, lang_id: u16, layout_id: u16) -> Option<(u16, u16)>;
}

/// 焦点防抖 + 命令分发的上层控制器（平台无关，可在全平台编译与单测）。
pub struct FocusImeController<B: PlatformImeBackend> {
    backend: B,
    policy: W32FocusImePolicy,
    /// 当前持有 OS 焦点的 frame 映射（frame_id -> 原生窗口句柄）。
    focused_frames: HashMap<u64, NativeWindowHandle>,
    /// 已保存待恢复的系统 IME 快照，按默认 IME 窗口去重（多 frame 共用同一 IME 窗只记录一次原值）。
    saved_by_ime_wnd: HashMap<ImeWindowId, (NativeWindowHandle, W32ImeSnapshot)>,
    /// 全部 frame 失焦后的防抖恢复截止点（合入 winit `ControlFlow::WaitUntil`）。
    restore_deadline: Option<Instant>,
}

impl<B: PlatformImeBackend> FocusImeController<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            policy: W32FocusImePolicy::default(),
            focused_frames: HashMap::new(),
            saved_by_ime_wnd: HashMap::new(),
            restore_deadline: None,
        }
    }

    pub fn policy(&self) -> W32FocusImePolicy {
        self.policy
    }

    /// 返回下一次需要唤醒事件循环执行延迟恢复的截止时间；无挂起恢复时返回 `None`（0% 静止 CPU）。
    #[inline]
    pub fn next_deadline(&self) -> Option<Instant> {
        self.restore_deadline
    }

    /// 更新焦点自动关系统 IME 策略：
    /// - 启用且当前已有聚焦 frame：立即保存快照并切英；
    /// - 禁用：取消防抖并立即恢复全部已保存快照。
    pub fn set_policy(&mut self, policy: W32FocusImePolicy, _now: Instant) {
        self.policy = policy;
        self.restore_deadline = None;
        if policy.enabled {
            let active: Vec<NativeWindowHandle> = self.focused_frames.values().copied().collect();
            for win in active {
                self.capture_and_close_for_focus(win);
            }
        } else {
            self.restore_all_saved();
        }
    }

    /// 处理 winit `WindowEvent::Focused(focused)`。
    pub fn on_focus_change(
        &mut self,
        frame_id: u64,
        win: NativeWindowHandle,
        focused: bool,
        now: Instant,
    ) {
        if focused {
            if win.is_valid() {
                self.focused_frames.insert(frame_id, win);
            }
            // 任意 frame 重新获焦：等价于 CML choose([FocusIn, Deadline]) 中 FocusIn 胜出，
            // 立刻 nack 取消挂起的失焦恢复截止点，避免内部切窗闪回中文。
            self.restore_deadline = None;
            if self.policy.enabled && win.is_valid() {
                self.capture_and_close_for_focus(win);
            }
        } else {
            self.focused_frames.remove(&frame_id);
            if self.policy.enabled
                && self.focused_frames.is_empty()
                && !self.saved_by_ime_wnd.is_empty()
            {
                let delay = Duration::from_millis(u64::from(self.policy.restore_debounce_ms));
                self.restore_deadline = Some(now + delay);
            }
        }
    }

    /// 当某个顶层 frame 窗口被销毁时同步清理其焦点记录。
    pub fn on_frame_destroyed(&mut self, frame_id: u64, now: Instant) {
        if self.focused_frames.remove(&frame_id).is_some()
            && self.policy.enabled
            && self.focused_frames.is_empty()
            && !self.saved_by_ime_wnd.is_empty()
        {
            let delay = Duration::from_millis(u64::from(self.policy.restore_debounce_ms));
            self.restore_deadline = Some(now + delay);
        }
    }

    /// 主窗口从启动期临时 ID（0）领养为正式 Emacs `frame_id` 时迁移焦点表键，
    /// 避免旧键残留导致全部 frame 失焦后 `focused_frames` 误判为非空。
    pub fn adopt_frame_id(
        &mut self,
        old_id: u64,
        new_id: u64,
        win: NativeWindowHandle,
        has_focus: bool,
        now: Instant,
    ) {
        let had_old = self.focused_frames.remove(&old_id).is_some();
        if has_focus && win.is_valid() {
            self.focused_frames.insert(new_id, win);
            self.restore_deadline = None;
            if self.policy.enabled {
                self.capture_and_close_for_focus(win);
            }
        } else if had_old
            && self.policy.enabled
            && self.focused_frames.is_empty()
            && !self.saved_by_ime_wnd.is_empty()
        {
            let delay = Duration::from_millis(u64::from(self.policy.restore_debounce_ms));
            self.restore_deadline = Some(now + delay);
        }
    }

    /// 在 `handle_about_to_wait` 中轮询到期防抖恢复；返回是否实际执行了到期恢复检查。
    pub fn poll_due_restore(&mut self, now: Instant) -> bool {
        let Some(deadline) = self.restore_deadline else {
            return false;
        };
        if now < deadline {
            return false;
        }
        self.restore_deadline = None;
        if self.focused_frames.is_empty() {
            self.restore_all_saved();
        }
        true
    }

    /// 进程退出前（`handle_exiting`）在销毁窗口前同步恢复全部已保存的系统 IME 快照。
    pub fn restore_all_on_exit(&mut self) {
        self.restore_deadline = None;
        self.focused_frames.clear();
        self.restore_all_saved();
    }

    fn capture_and_close_for_focus(&mut self, win: NativeWindowHandle) {
        let Some(ime_wnd) = self.backend.ime_window_for(win) else {
            return;
        };
        if !self.saved_by_ime_wnd.contains_key(&ime_wnd)
            && let Some(snap) = self.backend.query_snapshot(win)
        {
            self.saved_by_ime_wnd.insert(ime_wnd, (win, snap));
        }
        let _ = self
            .backend
            .switch_to_ascii(win, self.policy.ascii_strategy, false);
    }

    fn restore_all_saved(&mut self) {
        let keys: Vec<ImeWindowId> = self.saved_by_ime_wnd.keys().copied().collect();
        for ime_wnd in keys {
            let Some(&(win, snap)) = self.saved_by_ime_wnd.get(&ime_wnd) else {
                continue;
            };
            if !self.backend.is_owned_by_current_process(ime_wnd.0)
                || !self.backend.is_owned_by_current_process(win.0)
            {
                // 目标窗口已销毁或不再属于本进程，直接清理避免永久滞留。
                self.saved_by_ime_wnd.remove(&ime_wnd);
                continue;
            }
            if self.backend.restore_snapshot(win, snap) {
                self.saved_by_ime_wnd.remove(&ime_wnd);
            } else {
                // 保留失败项，留待下次失焦、停用或退出时重试（对齐 windows-ime-focus.py:84）。
                tracing::warn!(
                    ime_wnd = ime_wnd.0,
                    "failed to restore saved Windows IME snapshot; keeping for retry"
                );
            }
        }
    }

    // ---- 显式 Lisp / DisplayHost 命令直通接口 ----

    pub fn get_open_status(&self, win: NativeWindowHandle) -> bool {
        self.backend.get_open_status(win)
    }

    pub fn set_open_status(&mut self, win: NativeWindowHandle, open: bool) -> bool {
        self.backend.set_open_status(win, open)
    }

    pub fn query_snapshot(&self, win: NativeWindowHandle) -> Option<W32ImeSnapshot> {
        self.backend.query_snapshot(win)
    }

    pub fn suspend_to_ascii(
        &mut self,
        win: NativeWindowHandle,
        strategy: W32AsciiSwitchStrategy,
        cancel_preedit: bool,
    ) -> Option<W32ImeSnapshot> {
        self.backend
            .switch_to_ascii(win, strategy, cancel_preedit)
    }

    pub fn apply_target_state(
        &mut self,
        win: NativeWindowHandle,
        target: W32ImeTargetState,
        cancel_preedit: bool,
    ) -> bool {
        match target {
            W32ImeTargetState::Ascii(strategy) => self
                .backend
                .switch_to_ascii(win, strategy, cancel_preedit)
                .is_some(),
            W32ImeTargetState::Native => self.backend.switch_to_native(win),
            W32ImeTargetState::Snapshot(snap) => self.backend.restore_snapshot(win, snap),
        }
    }

    pub fn restore_snapshot(&mut self, win: NativeWindowHandle, snap: W32ImeSnapshot) -> bool {
        self.backend.restore_snapshot(win, snap)
    }

    pub fn cancel_composition(&mut self, win: NativeWindowHandle) {
        self.backend.cancel_composition(win);
    }

    pub fn get_keyboard_layout(&self) -> Option<(u16, u16)> {
        self.backend.get_keyboard_layout()
    }

    pub fn set_keyboard_layout(&mut self, lang_id: u16, layout_id: u16) -> Option<(u16, u16)> {
        self.backend.set_keyboard_layout(lang_id, layout_id)
    }
}

/// 从 winit 窗口提取原生窗口句柄（Windows 上为 `HWND`，其他平台暂返回 `INVALID`）。
pub(super) fn native_window_handle_from_winit(window: &dyn winit::window::Window) -> NativeWindowHandle {
    #[cfg(windows)]
    {
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};
        if let Ok(handle) = window.window_handle()
            && let RawWindowHandle::Win32(win32) = handle.as_raw()
        {
            return NativeWindowHandle(win32.hwnd.get() as usize);
        }
        NativeWindowHandle::INVALID
    }
    #[cfg(not(windows))]
    {
        let _ = window;
        NativeWindowHandle::INVALID
    }
}

// ============================================================================
// Windows 真实后端实现（IMM32 + DefaultIMEWnd WM_IME_CONTROL 50ms 超时保护）
// ============================================================================

#[cfg(windows)]
#[derive(Default)]
pub struct Win32ImeBackend;

#[cfg(windows)]
impl Win32ImeBackend {
    const WM_IME_CONTROL: u32 = 0x0283;
    const IMC_GETCONVERSIONMODE: usize = 0x0001;
    const IMC_SETCONVERSIONMODE: usize = 0x0002;
    const IMC_GETOPENSTATUS: usize = 0x0005;
    const IMC_SETOPENSTATUS: usize = 0x0006;
    const IME_SEND_TIMEOUT_MS: u32 = 50;

    /// 当指定窗口句柄无效时，对齐 GNU `w32fns.c:3804` 尝试回退到本进程当前 `GetFocus()` 窗口。
    pub(super) fn resolve_hwnd(&self, win: NativeWindowHandle) -> windows_sys::Win32::Foundation::HWND {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetFocus;
        let hwnd = if win.is_valid() {
            win.0 as windows_sys::Win32::Foundation::HWND
        } else {
            // SAFETY: Win32 `GetFocus()` 查询当前 UI 线程的焦点窗口，无指针解引用。
            unsafe { GetFocus() }
        };
        if hwnd.is_null() || !self.is_owned_by_current_process(hwnd as usize) {
            return std::ptr::null_mut();
        }
        hwnd
    }

    fn send_ime_control(
        &self,
        ime_wnd: windows_sys::Win32::Foundation::HWND,
        command: usize,
        value: isize,
    ) -> Option<usize> {
        use windows_sys::Win32::UI::WindowsAndMessaging::{SMTO_ABORTIFHUNG, SendMessageTimeoutW};
        if ime_wnd.is_null() || !self.is_owned_by_current_process(ime_wnd as usize) {
            return None;
        }
        let mut result: usize = 0;
        // SAFETY: `ime_wnd` 经所属进程校验；使用 `SMTO_ABORTIFHUNG` + 50ms 超时确保故障输入法不卡死主线程。
        let ok = unsafe {
            SendMessageTimeoutW(
                ime_wnd,
                Self::WM_IME_CONTROL,
                command,
                value,
                SMTO_ABORTIFHUNG,
                Self::IME_SEND_TIMEOUT_MS,
                &mut result,
            )
        };
        (ok != 0).then_some(result)
    }

    fn default_ime_hwnd(
        &self,
        hwnd: windows_sys::Win32::Foundation::HWND,
    ) -> windows_sys::Win32::Foundation::HWND {
        use windows_sys::Win32::UI::Input::Ime::ImmGetDefaultIMEWnd;
        if hwnd.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: `hwnd` 已校验归属本进程。
        unsafe { ImmGetDefaultIMEWnd(hwnd) }
    }

    fn set_conversion_mode_both(
        &self,
        hwnd: windows_sys::Win32::Foundation::HWND,
        ime_wnd: windows_sys::Win32::Foundation::HWND,
        conv: u32,
        sent: u32,
    ) -> bool {
        use windows_sys::Win32::UI::Input::Ime::{
            ImmGetContext, ImmReleaseContext, ImmSetConversionStatus,
        };
        let mut any_ok = false;
        // SAFETY: 成对调用 `ImmGetContext` / `ImmReleaseContext`。
        unsafe {
            let himc = ImmGetContext(hwnd);
            if !himc.is_null() {
                if ImmSetConversionStatus(himc, conv, sent) != 0 {
                    any_ok = true;
                }
                ImmReleaseContext(hwnd, himc);
            }
        }
        if self
            .send_ime_control(ime_wnd, Self::IMC_SETCONVERSIONMODE, conv as isize)
            .is_some()
        {
            any_ok = true;
        }
        any_ok
    }

    fn set_open_status_both(
        &self,
        hwnd: windows_sys::Win32::Foundation::HWND,
        ime_wnd: windows_sys::Win32::Foundation::HWND,
        open: bool,
    ) -> bool {
        use windows_sys::Win32::UI::Input::Ime::{ImmGetContext, ImmReleaseContext, ImmSetOpenStatus};
        let mut any_ok = false;
        let open_flag = i32::from(open);
        // SAFETY: 成对调用 `ImmGetContext` / `ImmReleaseContext`。
        unsafe {
            let himc = ImmGetContext(hwnd);
            if !himc.is_null() {
                if ImmSetOpenStatus(himc, open_flag) != 0 {
                    any_ok = true;
                }
                ImmReleaseContext(hwnd, himc);
            }
        }
        if self
            .send_ime_control(ime_wnd, Self::IMC_SETOPENSTATUS, open_flag as isize)
            .is_some()
        {
            any_ok = true;
        }
        any_ok
    }
}

#[cfg(windows)]
impl PlatformImeBackend for Win32ImeBackend {
    fn ime_window_for(&self, win: NativeWindowHandle) -> Option<ImeWindowId> {
        let hwnd = self.resolve_hwnd(win);
        if hwnd.is_null() {
            return None;
        }
        let ime_wnd = self.default_ime_hwnd(hwnd);
        if !ime_wnd.is_null() && self.is_owned_by_current_process(ime_wnd as usize) {
            Some(ImeWindowId(ime_wnd as usize))
        } else {
            Some(ImeWindowId(hwnd as usize))
        }
    }

    fn is_owned_by_current_process(&self, hwnd_raw: usize) -> bool {
        use windows_sys::Win32::System::Threading::GetCurrentProcessId;
        use windows_sys::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId;
        if hwnd_raw == 0 {
            return false;
        }
        let mut pid: u32 = 0;
        // SAFETY: 仅查询指定窗口所属 PID，对无效句柄 Windows 返回 0 并将 `pid` 保持为 0。
        let tid = unsafe {
            GetWindowThreadProcessId(hwnd_raw as windows_sys::Win32::Foundation::HWND, &mut pid)
        };
        if tid == 0 {
            return false;
        }
        // SAFETY: `GetCurrentProcessId` 无副作用。
        pid == unsafe { GetCurrentProcessId() }
    }

    fn get_open_status(&self, win: NativeWindowHandle) -> bool {
        use windows_sys::Win32::UI::Input::Ime::{ImmGetContext, ImmGetOpenStatus, ImmReleaseContext};
        let hwnd = self.resolve_hwnd(win);
        if hwnd.is_null() {
            return false;
        }
        // SAFETY: 对齐 GNU `Fw32_get_ime_open_status` (`src/w32fns.c:10804-10810`)。
        let himc_result = unsafe {
            let himc = ImmGetContext(hwnd);
            if !himc.is_null() {
                let open = ImmGetOpenStatus(himc) != 0;
                ImmReleaseContext(hwnd, himc);
                Some(open)
            } else {
                None
            }
        };
        if let Some(open) = himc_result {
            return open;
        }
        let ime_wnd = self.default_ime_hwnd(hwnd);
        self.send_ime_control(ime_wnd, Self::IMC_GETOPENSTATUS, 0)
            .is_some_and(|v| v != 0)
    }

    fn set_open_status(&mut self, win: NativeWindowHandle, open: bool) -> bool {
        let hwnd = self.resolve_hwnd(win);
        if hwnd.is_null() {
            return false;
        }
        let ime_wnd = self.default_ime_hwnd(hwnd);
        self.set_open_status_both(hwnd, ime_wnd, open)
    }

    fn query_snapshot(&self, win: NativeWindowHandle) -> Option<W32ImeSnapshot> {
        use windows_sys::Win32::UI::Input::Ime::{
            ImmGetContext, ImmGetConversionStatus, ImmGetOpenStatus, ImmReleaseContext,
        };
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetKeyboardLayout;
        let hwnd = self.resolve_hwnd(win);
        if hwnd.is_null() {
            return None;
        }
        // SAFETY: 在 UI 线程查询当前线程键盘布局。
        let hkl_raw = unsafe { GetKeyboardLayout(0) } as usize;
        let ime_wnd = self.default_ime_hwnd(hwnd);

        let mut open_status = false;
        let mut conversion_mode = 0u32;
        let mut sentence_mode = 0u32;
        let mut got_himc = false;

        // SAFETY: 成对获取并释放 HIMC。
        unsafe {
            let himc = ImmGetContext(hwnd);
            if !himc.is_null() {
                open_status = ImmGetOpenStatus(himc) != 0;
                let _ = ImmGetConversionStatus(himc, &mut conversion_mode, &mut sentence_mode);
                ImmReleaseContext(hwnd, himc);
                got_himc = true;
            }
        }

        // DefaultIMEWnd 复核：部分 Win10/11 TSF 输入法（微软拼音/小狼毫）在 DefaultIMEWnd 处
        // 维护真实状态，如 HIMC 不可用或结果缺失时以 DefaultIMEWnd 为准。
        if let Some(ctrl_open) = self.send_ime_control(ime_wnd, Self::IMC_GETOPENSTATUS, 0)
            && !got_himc
        {
            open_status = ctrl_open != 0;
        }
        if let Some(ctrl_conv) = self.send_ime_control(ime_wnd, Self::IMC_GETCONVERSIONMODE, 0)
            && (!got_himc || conversion_mode == 0)
        {
            conversion_mode = ctrl_conv as u32;
        }

        Some(W32ImeSnapshot {
            hkl_raw,
            open_status,
            conversion_mode,
            sentence_mode,
        })
    }

    fn switch_to_ascii(
        &mut self,
        win: NativeWindowHandle,
        strategy: W32AsciiSwitchStrategy,
        cancel_preedit: bool,
    ) -> Option<W32ImeSnapshot> {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{ActivateKeyboardLayout, HKL};
        let hwnd = self.resolve_hwnd(win);
        if hwnd.is_null() {
            return None;
        }
        let before = self.query_snapshot(win)?;
        if cancel_preedit {
            self.cancel_composition(win);
        }
        let ime_wnd = self.default_ime_hwnd(hwnd);
        let cleared_conv = before.conversion_mode & !W32ImeSnapshot::IME_CMODE_NATIVE;

        match strategy {
            W32AsciiSwitchStrategy::CloseOpenStatus => {
                self.set_open_status_both(hwnd, ime_wnd, false);
            }
            W32AsciiSwitchStrategy::ClearNativeConversionBit => {
                self.set_conversion_mode_both(hwnd, ime_wnd, cleared_conv, before.sentence_mode);
            }
            W32AsciiSwitchStrategy::CloseAndClearNative { fallback_ascii_hkl } => {
                // 先关闭 OpenStatus：在 Win11 微软拼音上单独先调 SETCONVERSIONMODE(0) 会触发
                // TSF 异步通知把 OpenStatus 弹回 true；先关 OpenStatus 可让微软拼音稳态停留在
                // closed，仅当输入法忽略 OpenStatus 仍处于 native 态（如部分第三方 IME）时
                // 再清 IME_CMODE_NATIVE 位兜底。
                self.set_open_status_both(hwnd, ime_wnd, false);
                if self
                    .query_snapshot(win)
                    .is_some_and(W32ImeSnapshot::is_native_active)
                {
                    self.set_conversion_mode_both(
                        hwnd,
                        ime_wnd,
                        cleared_conv,
                        before.sentence_mode,
                    );
                    self.set_open_status_both(hwnd, ime_wnd, false);
                }
                if let Some(ascii_hkl) = fallback_ascii_hkl
                    && ascii_hkl != 0
                    && self
                        .query_snapshot(win)
                        .is_some_and(W32ImeSnapshot::is_native_active)
                {
                    // SAFETY: 在 UI 线程激活用户指定的英文键盘布局。
                    unsafe {
                        let _ = ActivateKeyboardLayout(ascii_hkl as HKL, 0);
                    }
                }
            }
        }
        Some(before)
    }

    fn switch_to_native(&mut self, win: NativeWindowHandle) -> bool {
        let hwnd = self.resolve_hwnd(win);
        if hwnd.is_null() {
            return false;
        }
        let before = self.query_snapshot(win);
        let ime_wnd = self.default_ime_hwnd(hwnd);
        let sent = before.map_or(0, |s| s.sentence_mode);
        let conv = before.map_or(0, |s| s.conversion_mode) | W32ImeSnapshot::IME_CMODE_NATIVE;
        let ok_open = self.set_open_status_both(hwnd, ime_wnd, true);
        let ok_conv = self.set_conversion_mode_both(hwnd, ime_wnd, conv, sent);
        ok_open || ok_conv
    }

    fn restore_snapshot(&mut self, win: NativeWindowHandle, snap: W32ImeSnapshot) -> bool {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            ActivateKeyboardLayout, GetKeyboardLayout, HKL,
        };
        let hwnd = self.resolve_hwnd(win);
        if hwnd.is_null() {
            return false;
        }
        if snap.hkl_raw != 0 {
            // SAFETY: 在 UI 线程比对并按需恢复先前的 HKL。
            unsafe {
                let current_hkl = GetKeyboardLayout(0) as usize;
                if current_hkl != snap.hkl_raw {
                    let _ = ActivateKeyboardLayout(snap.hkl_raw as HKL, 0);
                }
            }
        }
        let ime_wnd = self.default_ime_hwnd(hwnd);
        if snap.is_native_active() {
            let ok_open = self.set_open_status_both(hwnd, ime_wnd, true);
            let ok_conv = self.set_conversion_mode_both(
                hwnd,
                ime_wnd,
                snap.conversion_mode,
                snap.sentence_mode,
            );
            ok_open && ok_conv
        } else {
            // 原快照处于英文态（含 Win11 微软拼音的 open=true, conversion=0 英文态）：
            // 直接关闭 OpenStatus 即可保持英文，避免向微软拼音回写 SetOpenStatus(true) 误切回中文。
            self.set_open_status_both(hwnd, ime_wnd, false)
        }
    }

    fn cancel_composition(&mut self, win: NativeWindowHandle) {
        use windows_sys::Win32::UI::Input::Ime::{
            CPS_CANCEL, ImmGetContext, ImmNotifyIME, ImmReleaseContext, NI_COMPOSITIONSTR,
        };
        let hwnd = self.resolve_hwnd(win);
        if hwnd.is_null() {
            return;
        }
        // SAFETY: 成对调用 `ImmGetContext` / `ImmReleaseContext` 取消未提交组合串。
        unsafe {
            let himc = ImmGetContext(hwnd);
            if !himc.is_null() {
                let _ = ImmNotifyIME(himc, NI_COMPOSITIONSTR, CPS_CANCEL, 0);
                ImmReleaseContext(hwnd, himc);
            }
        }
    }

    fn get_keyboard_layout(&self) -> Option<(u16, u16)> {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetKeyboardLayout;
        // SAFETY: 查询当前 UI 线程键盘布局，无指针解引用。
        let hkl = unsafe { GetKeyboardLayout(0) } as usize;
        Some(((hkl & 0xffff) as u16, ((hkl >> 16) & 0xffff) as u16))
    }

    fn set_keyboard_layout(&mut self, lang_id: u16, layout_id: u16) -> Option<(u16, u16)> {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{ActivateKeyboardLayout, HKL};
        let hkl_raw = (usize::from(lang_id)) | (usize::from(layout_id) << 16);
        // SAFETY: 对齐 GNU `Fw32_set_keyboard_layout` (`src/w32proc.c:4523-4542`) 在 UI 线程激活布局。
        let prev = unsafe { ActivateKeyboardLayout(hkl_raw as HKL, 0) };
        if prev.is_null() {
            return None;
        }
        self.get_keyboard_layout()
    }
}

/// 非 Windows 平台占位后端（保持 `RenderApp` 跨平台结构统一）。
#[cfg(not(windows))]
#[derive(Default)]
pub struct NoopImeBackend;

#[cfg(not(windows))]
impl PlatformImeBackend for NoopImeBackend {
    fn ime_window_for(&self, _win: NativeWindowHandle) -> Option<ImeWindowId> {
        None
    }
    fn is_owned_by_current_process(&self, _hwnd_raw: usize) -> bool {
        false
    }
    fn get_open_status(&self, _win: NativeWindowHandle) -> bool {
        false
    }
    fn set_open_status(&mut self, _win: NativeWindowHandle, _open: bool) -> bool {
        false
    }
    fn query_snapshot(&self, _win: NativeWindowHandle) -> Option<W32ImeSnapshot> {
        None
    }
    fn switch_to_ascii(
        &mut self,
        _win: NativeWindowHandle,
        _strategy: W32AsciiSwitchStrategy,
        _cancel_preedit: bool,
    ) -> Option<W32ImeSnapshot> {
        None
    }
    fn switch_to_native(&mut self, _win: NativeWindowHandle) -> bool {
        false
    }
    fn restore_snapshot(&mut self, _win: NativeWindowHandle, _snap: W32ImeSnapshot) -> bool {
        false
    }
    fn cancel_composition(&mut self, _win: NativeWindowHandle) {}
    fn get_keyboard_layout(&self) -> Option<(u16, u16)> {
        None
    }
    fn set_keyboard_layout(&mut self, _lang_id: u16, _layout_id: u16) -> Option<(u16, u16)> {
        None
    }
}

#[cfg(windows)]
pub(super) type PlatformFocusImeController = FocusImeController<Win32ImeBackend>;

#[cfg(not(windows))]
pub(super) type PlatformFocusImeController = FocusImeController<NoopImeBackend>;

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockImeBackend {
        ime_wnd_map: HashMap<NativeWindowHandle, ImeWindowId>,
        owned: std::collections::HashSet<usize>,
        snapshots: HashMap<ImeWindowId, W32ImeSnapshot>,
        fail_restore_once: bool,
        cancel_calls: usize,
        layout: (u16, u16),
        ignore_open_close: bool,
    }

    impl MockImeBackend {
        fn with_chinese_window(win: usize, ime_wnd: usize) -> Self {
            let mut m = Self {
                layout: (0x0804, 0x0804),
                ..Self::default()
            };
            m.register_window(win, ime_wnd);
            m.snapshots.insert(
                ImeWindowId(ime_wnd),
                W32ImeSnapshot {
                    hkl_raw: 0x0804_0804,
                    open_status: true,
                    conversion_mode: W32ImeSnapshot::IME_CMODE_NATIVE | 0x0400,
                    sentence_mode: 0x0008,
                },
            );
            m
        }

        fn register_window(&mut self, win: usize, ime_wnd: usize) {
            self.ime_wnd_map
                .insert(NativeWindowHandle(win), ImeWindowId(ime_wnd));
            self.owned.insert(win);
            self.owned.insert(ime_wnd);
        }

        fn state_of(&self, ime_wnd: usize) -> W32ImeSnapshot {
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
            self.ime_window_for(win)
                .and_then(|id| self.snapshots.get(&id))
                .is_some_and(|s| s.open_status)
        }

        fn set_open_status(&mut self, win: NativeWindowHandle, open: bool) -> bool {
            let Some(id) = self.ime_window_for(win) else {
                return false;
            };
            if let Some(s) = self.snapshots.get_mut(&id) {
                s.open_status = open;
                return true;
            }
            false
        }

        fn query_snapshot(&self, win: NativeWindowHandle) -> Option<W32ImeSnapshot> {
            let id = self.ime_window_for(win)?;
            self.snapshots.get(&id).copied()
        }

        fn switch_to_ascii(
            &mut self,
            win: NativeWindowHandle,
            strategy: W32AsciiSwitchStrategy,
            cancel_preedit: bool,
        ) -> Option<W32ImeSnapshot> {
            let id = self.ime_window_for(win)?;
            let before = *self.snapshots.get(&id)?;
            if cancel_preedit {
                self.cancel_calls += 1;
            }
            if let Some(cur) = self.snapshots.get_mut(&id) {
                match strategy {
                    W32AsciiSwitchStrategy::CloseOpenStatus => {
                        if !self.ignore_open_close {
                            cur.open_status = false;
                        }
                    }
                    W32AsciiSwitchStrategy::ClearNativeConversionBit => {
                        cur.conversion_mode &= !W32ImeSnapshot::IME_CMODE_NATIVE;
                    }
                    W32AsciiSwitchStrategy::CloseAndClearNative { fallback_ascii_hkl } => {
                        if !self.ignore_open_close {
                            cur.conversion_mode &= !W32ImeSnapshot::IME_CMODE_NATIVE;
                            cur.open_status = false;
                        }
                        if cur.is_native_active()
                            && let Some(hkl) = fallback_ascii_hkl
                        {
                            cur.hkl_raw = hkl;
                            cur.open_status = false;
                            cur.conversion_mode = 0;
                        }
                    }
                }
            }
            Some(before)
        }

        fn switch_to_native(&mut self, win: NativeWindowHandle) -> bool {
            let Some(id) = self.ime_window_for(win) else {
                return false;
            };
            if let Some(cur) = self.snapshots.get_mut(&id) {
                cur.open_status = true;
                cur.conversion_mode |= W32ImeSnapshot::IME_CMODE_NATIVE;
                return true;
            }
            false
        }

        fn restore_snapshot(&mut self, win: NativeWindowHandle, snap: W32ImeSnapshot) -> bool {
            if self.fail_restore_once {
                self.fail_restore_once = false;
                return false;
            }
            let Some(id) = self.ime_window_for(win) else {
                return false;
            };
            self.snapshots.insert(id, snap);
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
    fn focus_switch_saves_closes_and_debounces_restore() {
        let now = Instant::now();
        let mut ctrl = FocusImeController::new(MockImeBackend::with_chinese_window(100, 900));
        ctrl.set_policy(
            W32FocusImePolicy {
                enabled: true,
                restore_debounce_ms: 50,
                ascii_strategy: W32AsciiSwitchStrategy::default(),
            },
            now,
        );

        // 获焦：立刻切到英文，无挂起恢复截止点
        ctrl.on_focus_change(1, NativeWindowHandle(100), true, now);
        assert!(!ctrl.backend.state_of(900).is_native_active());
        assert!(!ctrl.backend.state_of(900).open_status);
        assert!(ctrl.next_deadline().is_none());

        // 失焦：进入 50ms 防抖竞争期，此时尚未恢复中文
        ctrl.on_focus_change(1, NativeWindowHandle(100), false, now);
        let deadline = ctrl.next_deadline().expect("debounce deadline armed");
        assert!(!ctrl.poll_due_restore(now + Duration::from_millis(20)));
        assert!(!ctrl.backend.state_of(900).open_status);

        // 50ms 到期：完整恢复原中文快照（含 sentence_mode 与 conversion_mode）
        assert!(ctrl.poll_due_restore(deadline));
        let restored = ctrl.backend.state_of(900);
        assert!(restored.is_native_active());
        assert_eq!(restored.sentence_mode, 0x0008);
        assert!(ctrl.next_deadline().is_none());
    }

    #[test]
    fn switching_between_two_frames_sharing_ime_wnd_cancels_debounce_and_preserves_original() {
        let now = Instant::now();
        let mut backend = MockImeBackend::with_chinese_window(100, 900);
        backend.register_window(200, 900); // 第二个 frame 共用同一 DefaultIMEWnd
        let mut ctrl = FocusImeController::new(backend);
        ctrl.set_policy(
            W32FocusImePolicy {
                enabled: true,
                restore_debounce_ms: 50,
                ascii_strategy: W32AsciiSwitchStrategy::default(),
            },
            now,
        );

        ctrl.on_focus_change(1, NativeWindowHandle(100), true, now);
        assert!(!ctrl.backend.state_of(900).open_status);

        // Frame 1 失焦，5ms 后 Frame 2 获焦：防抖截止点必须被 nack 取消，原中文快照不被英文覆写
        ctrl.on_focus_change(1, NativeWindowHandle(100), false, now);
        assert!(ctrl.next_deadline().is_some());
        ctrl.on_focus_change(
            2,
            NativeWindowHandle(200),
            true,
            now + Duration::from_millis(5),
        );
        assert!(ctrl.next_deadline().is_none());
        assert!(!ctrl.backend.state_of(900).open_status);

        // 最终切走全部 frame，50ms 后恢复的仍是最初保存的中文态
        let t_out = now + Duration::from_millis(10);
        ctrl.on_focus_change(2, NativeWindowHandle(200), false, t_out);
        assert!(ctrl.poll_due_restore(t_out + Duration::from_millis(60)));
        assert!(ctrl.backend.state_of(900).is_native_active());
    }

    #[test]
    fn restore_failure_is_retained_and_retried_on_exit() {
        let now = Instant::now();
        let mut backend = MockImeBackend::with_chinese_window(100, 900);
        backend.fail_restore_once = true;
        let mut ctrl = FocusImeController::new(backend);
        ctrl.set_policy(
            W32FocusImePolicy {
                enabled: true,
                restore_debounce_ms: 10,
                ascii_strategy: W32AsciiSwitchStrategy::default(),
            },
            now,
        );

        ctrl.on_focus_change(1, NativeWindowHandle(100), true, now);
        ctrl.on_focus_change(1, NativeWindowHandle(100), false, now);
        // 首次到期恢复失败，快照应保留
        assert!(ctrl.poll_due_restore(now + Duration::from_millis(20)));
        assert!(!ctrl.backend.state_of(900).open_status);
        assert!(!ctrl.saved_by_ime_wnd.is_empty());

        // 退出时重试成功恢复
        ctrl.restore_all_on_exit();
        assert!(ctrl.backend.state_of(900).is_native_active());
        assert!(ctrl.saved_by_ime_wnd.is_empty());
    }

    #[test]
    fn disabling_policy_immediately_restores_and_cancels_debounce() {
        let now = Instant::now();
        let mut ctrl = FocusImeController::new(MockImeBackend::with_chinese_window(100, 900));
        ctrl.set_policy(
            W32FocusImePolicy {
                enabled: true,
                restore_debounce_ms: 50,
                ascii_strategy: W32AsciiSwitchStrategy::default(),
            },
            now,
        );
        ctrl.on_focus_change(1, NativeWindowHandle(100), true, now);
        assert!(!ctrl.backend.state_of(900).open_status);

        ctrl.set_policy(W32FocusImePolicy::default(), now);
        assert!(ctrl.backend.state_of(900).is_native_active());
        assert!(ctrl.next_deadline().is_none());
    }

    #[test]
    fn suspend_to_ascii_cancels_preedit_and_supports_hkl_fallback() {
        let mut backend = MockImeBackend::with_chinese_window(100, 900);
        backend.ignore_open_close = true;
        let mut ctrl = FocusImeController::new(backend);

        let prev = ctrl
            .suspend_to_ascii(
                NativeWindowHandle(100),
                W32AsciiSwitchStrategy::CloseAndClearNative {
                    fallback_ascii_hkl: Some(0x0409_0409),
                },
                true,
            )
            .expect("snapshot returned");
        assert!(prev.is_native_active());
        assert_eq!(ctrl.backend.cancel_calls, 1);
        assert_eq!(ctrl.backend.state_of(900).hkl_raw, 0x0409_0409);
        assert!(!ctrl.backend.state_of(900).is_native_active());
    }
}
