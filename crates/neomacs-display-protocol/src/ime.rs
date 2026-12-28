//! 跨线程平台输入法（IME）与前缀键智能切换协议类型。
//!
//! 本模块仅包含零 GC、零平台句柄依赖的纯值结构，供 `neovm-eval`、
//! `neovm-system`、`neovm-display` 与 `neomacs-display-runtime` 共享。

/// Windows IME 完整快照（可跨线程传递并在退出或恢复时无损回放）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W32ImeSnapshot {
    /// 键盘布局 HKL 原始值（低 16 位为语言 ID，高 16 位为布局 ID）。
    pub hkl_raw: usize,
    /// IMM32 / DefaultIMEWnd 的 OpenStatus（输入法总开关）。
    pub open_status: bool,
    /// IMM32 ConversionMode（bit 0 = `IME_CMODE_NATIVE` 表示本土/中文输入模式）。
    pub conversion_mode: u32,
    /// IMM32 SentenceMode（恢复时原样写回，避免破坏输入法内部词句选项）。
    pub sentence_mode: u32,
}

impl W32ImeSnapshot {
    /// Win32 `IME_CMODE_NATIVE` 标志位（中文/日文/韩文本土输入态）。
    pub const IME_CMODE_NATIVE: u32 = 0x0001;

    /// 判断当前快照是否处于会拦截普通字母键的中文/本土输入态。
    #[inline]
    pub const fn is_native_active(self) -> bool {
        self.open_status && (self.conversion_mode & Self::IME_CMODE_NATIVE) != 0
    }

    /// 键盘布局的低 16 位语言 ID（对齐 GNU `LOWORD (kl)`）。
    #[inline]
    pub const fn lang_id(self) -> u16 {
        (self.hkl_raw & 0xffff) as u16
    }

    /// 键盘布局的高 16 位布局 ID（对齐 GNU `HIWORD (kl)`）。
    #[inline]
    pub const fn layout_id(self) -> u16 {
        ((self.hkl_raw >> 16) & 0xffff) as u16
    }
}

/// 切回英文/ASCII 状态时采用的底层 Win32 动作策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W32AsciiSwitchStrategy {
    /// 仅关闭 OpenStatus（对齐 GNU `w32-set-ime-open-status` 与 `IMC_SETOPENSTATUS`）。
    CloseOpenStatus,
    /// 保持 OpenStatus，仅清除 `IME_CMODE_NATIVE` 位（适合 Win11 单布局微软拼音丝滑切中/英）。
    ClearNativeConversionBit,
    /// 组合模式（默认）：先清 `IME_CMODE_NATIVE` 位再关闭 OpenStatus 并经 DefaultIMEWnd 复核；
    /// 如提供 `fallback_ascii_hkl`，在仍处于本土态时激活指定英文 HKL 兜底。
    CloseAndClearNative { fallback_ascii_hkl: Option<usize> },
}

impl Default for W32AsciiSwitchStrategy {
    fn default() -> Self {
        Self::CloseAndClearNative {
            fallback_ascii_hkl: None,
        }
    }
}

/// 渲染/UI 线程原生焦点 IME 策略（零常驻子进程替代 `windows-ime-focus.py`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W32FocusImePolicy {
    /// 是否启用“获焦自动保存并关闭系统 IME，全部失焦后延迟恢复”。
    pub enabled: bool,
    /// 全部 frame 失焦后的防抖延迟（毫秒，默认 50ms，防止内部多 frame 切换闪烁）。
    pub restore_debounce_ms: u32,
    /// 切回英文时使用的 Win32 动作策略。
    pub ascii_strategy: W32AsciiSwitchStrategy,
}

impl Default for W32FocusImePolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            restore_debounce_ms: 50,
            ascii_strategy: W32AsciiSwitchStrategy::default(),
        }
    }
}

/// `neomacs-w32-set-ime-state` 的目标状态描述。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W32ImeTargetState {
    /// 切换到英文/ASCII 态。
    Ascii(W32AsciiSwitchStrategy),
    /// 切换到中文/本土输入态（打开 OpenStatus 并置位 `IME_CMODE_NATIVE`）。
    Native,
    /// 按先前保存的快照无损恢复。
    Snapshot(W32ImeSnapshot),
}

/// 前缀键（如 `C-c`/`C-x`/`C-h`/任意前缀 keymap）触发后的自动关 IME 结算策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PrefixImePolicy {
    /// 禁用（默认，保持 100% 原生 GNU 行为）。
    #[default]
    Disabled,
    /// 任意前缀键触发后立刻切英并保持英文（类 `mac-auto-ascii-mode`）。
    KeepAscii,
    /// 任意前缀键触发后切英；整条命令在 `post-command-hook` 结束后，
    /// 若未进入 minibuffer / transient / 只读态且用户未手动改动 IME，则恢复原快照。
    RestoreAfterCommand,
}
