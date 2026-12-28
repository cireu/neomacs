//! GNU Emacs 31.1 兼容的 Windows IME 与键盘布局原语。
//!
//! 源码契约对照（GNU Emacs 31.1, commit `a360712c9d272d950d8d8255ef74570f7e90b7d9`）：
//! - `w32-get-ime-open-status` / `w32-set-ime-open-status`: `src/w32fns.c:10787-10830`
//! - `w32-get-valid-keyboard-layouts`: `src/w32proc.c:4471-4491`
//! - `w32-get-keyboard-layout`: `src/w32proc.c:4494-4504`
//! - `w32-set-keyboard-layout`: `src/w32proc.c:4507-4540`
//!
//! 所有需要跨线程阻塞等待 UI 线程响应的查询均通过
//! `Context::with_reclaim_suspended_for_display_host` 包裹，确保等待期间
//! Riptide GC 不会因 Lisp 线程停在同步通道上而被阻塞。

use neovm_eval::emacs_core::eval::Context;
use neovm_value::error::{EvalResult, LispCondition, signal};
use neovm_value::value::Value;

use super::expect_fixnump;

/// `(w32-get-ime-open-status)` — 返回当前选中 frame 的 Windows IME 是否处于打开态（`t` / `nil`）。
pub(crate) fn w32_get_ime_open_status(ctx: &mut Context) -> EvalResult {
    let Some(fid) = ctx.frame_manager().selected_frame().map(|frame| frame.id) else {
        return Ok(Value::NIL);
    };
    let status = ctx
        .with_reclaim_suspended_for_display_host("w32-get-ime-open-status", |host| {
            host.w32_get_ime_open_status(fid)
        })
        .flatten();
    Ok(Value::bool_val(status.unwrap_or(false)))
}

/// `(w32-set-ime-open-status STATUS)` — 按 `STATUS` 非 `nil` 与否开启/关闭当前 frame 的 Windows IME，
/// 按 GNU `Fw32_set_ime_open_status` 契约始终返回 `nil`。
pub(crate) fn w32_set_ime_open_status(ctx: &mut Context, status: Value) -> EvalResult {
    if let Some(fid) = ctx.frame_manager().selected_frame().map(|frame| frame.id) {
        let open = !status.is_nil();
        let _ = ctx.with_local_display_host(|_ctx, host| {
            host.w32_set_ime_open_status(fid, open);
        });
    }
    Ok(Value::NIL)
}

/// 将 Win32 `HKL` 拆解为 GNU 约定的 `(LOWORD . HIWORD)` 16 位无符号数值对。
#[inline]
fn split_hkl(hkl_raw: usize) -> (u16, u16) {
    let lang_id = (hkl_raw & 0xFFFF) as u16;
    let layout_id = ((hkl_raw >> 16) & 0xFFFF) as u16;
    (lang_id, layout_id)
}

#[inline]
fn layout_cons(lang_id: u16, layout_id: u16) -> Value {
    Value::cons(Value::fixnum(i64::from(lang_id)), Value::fixnum(i64::from(layout_id)))
}

/// `(w32-get-valid-keyboard-layouts)` — 返回系统已安装键盘布局列表 `((LANG-ID . LAYOUT-ID) ...)`。
pub(crate) fn w32_get_valid_keyboard_layouts(_ctx: &mut Context) -> EvalResult {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetKeyboardLayoutList, HKL};

    // SAFETY: 首次传 `(0, null)` 查询系统已加载键盘布局个数。
    let count = unsafe { GetKeyboardLayoutList(0, std::ptr::null_mut()) };
    if count <= 0 {
        return Ok(Value::NIL);
    }
    let mut layouts: Vec<HKL> = vec![std::ptr::null_mut(); count as usize];
    // SAFETY: 缓冲区容量至少为 `count`，与传入长度一致。
    let copied = unsafe { GetKeyboardLayoutList(count, layouts.as_mut_ptr()) };
    if copied <= 0 {
        return Ok(Value::NIL);
    }
    let valid_len = (copied as usize).min(layouts.len());
    // 对齐 GNU `w32proc.c:4480-4487` 保持正序列表。
    let items: Vec<Value> = layouts[..valid_len]
        .iter()
        .map(|&hkl| {
            let (lang_id, layout_id) = split_hkl(hkl as usize);
            layout_cons(lang_id, layout_id)
        })
        .collect();
    Ok(Value::list(items))
}

/// `(w32-get-keyboard-layout)` — 返回当前键盘布局 `(LANG-ID . LAYOUT-ID)`。
///
/// 有 GUI `DisplayHost` 时优先从窗口所在 UI 线程读取（因为 Windows 键盘布局按线程隔离）；
/// 无 GUI 时（batch / 控制台）直接回退到当前线程 `GetKeyboardLayout(0)`。
pub(crate) fn w32_get_keyboard_layout(ctx: &mut Context) -> EvalResult {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetKeyboardLayout;

    if let Some((lang_id, layout_id)) = ctx
        .with_reclaim_suspended_for_display_host("w32-get-keyboard-layout", |host| {
            host.w32_get_keyboard_layout()
        })
        .flatten()
    {
        return Ok(layout_cons(lang_id, layout_id));
    }

    // SAFETY: `GetKeyboardLayout(0)` 读取当前线程的激活键盘布局。
    let hkl = unsafe { GetKeyboardLayout(0) } as usize;
    let (lang_id, layout_id) = split_hkl(hkl);
    Ok(layout_cons(lang_id, layout_id))
}

/// 在本线程执行键盘布局激活的兜底路径（仅无 GUI `DisplayHost` 时使用）。
fn activate_layout_current_thread(lang_id: u16, layout_id: u16) -> Option<(u16, u16)> {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        ActivateKeyboardLayout, GetKeyboardLayout, GetKeyboardLayoutList, HKL,
    };

    // 优先在系统已加载 HKL 列表中匹配精确的 64 位句柄，规避高 32 位符号扩展差异。
    let mut target: HKL =
        (((usize::from(layout_id)) << 16) | usize::from(lang_id)) as HKL;
    // SAFETY: Win32 查询已加载键盘布局列表。
    let count = unsafe { GetKeyboardLayoutList(0, std::ptr::null_mut()) };
    if count > 0 {
        let mut list: Vec<HKL> = vec![std::ptr::null_mut(); count as usize];
        // SAFETY: `list` 长度等于 `count`。
        let copied = unsafe { GetKeyboardLayoutList(count, list.as_mut_ptr()) };
        if copied > 0 {
            for &hkl in &list[..(copied as usize).min(list.len())] {
                if split_hkl(hkl as usize) == (lang_id, layout_id) {
                    target = hkl;
                    break;
                }
            }
        }
    }
    // SAFETY: 激活当前线程的键盘布局并读取激活后的实际 HKL。
    let prev = unsafe { ActivateKeyboardLayout(target, 0) };
    if prev.is_null() {
        return None;
    }
    let current = unsafe { GetKeyboardLayout(0) } as usize;
    Some(split_hkl(current))
}

/// `(w32-set-keyboard-layout LAYOUT)` — 将 Emacs 当前键盘布局切换为 `(LANG-ID . LAYOUT-ID)`；
/// 成功返回新激活的 `(LANG-ID . LAYOUT-ID)`，失败返回 `nil`。
pub(crate) fn w32_set_keyboard_layout(ctx: &mut Context, layout: Value) -> EvalResult {
    if !layout.is_cons() {
        return Err(signal(
            LispCondition::WrongTypeArgument,
            vec![Value::symbol("consp"), layout],
        ));
    }
    let car = layout.cons_car();
    let cdr = layout.cons_cdr();
    let lang_raw = expect_fixnump(&car)?;
    let layout_raw = expect_fixnump(&cdr)?;
    let lang_id = (lang_raw as u64 & 0xFFFF) as u16;
    let layout_id = (layout_raw as u64 & 0xFFFF) as u16;

    // 存在 GUI host 时必须把键盘布局切到窗口所在的 UI 线程，对齐 GNU `dwWindowsThreadId` 路由。
    if let Some(host_result) = ctx.with_reclaim_suspended_for_display_host(
        "w32-set-keyboard-layout",
        |host| host.w32_set_keyboard_layout(lang_id, layout_id),
    ) {
        return Ok(match host_result {
            Some((new_lang, new_layout)) => layout_cons(new_lang, new_layout),
            None => Value::NIL,
        });
    }

    Ok(match activate_layout_current_thread(lang_id, layout_id) {
        Some((new_lang, new_layout)) => layout_cons(new_lang, new_layout),
        None => Value::NIL,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_hkl_matches_win32_loword_hiword() {
        assert_eq!(split_hkl(0x0409_0409), (0x0409, 0x0409));
        assert_eq!(split_hkl(0x0804_0804), (0x0804, 0x0804));
        assert_eq!(split_hkl(0xFFFF_FFFF_F0C0_0804usize), (0x0804, 0xF0C0));
    }

    #[test]
    fn win32_valid_keyboard_layouts_and_current_layout_are_queryable() {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            GetKeyboardLayout, GetKeyboardLayoutList, HKL,
        };
        let count = unsafe { GetKeyboardLayoutList(0, std::ptr::null_mut()) };
        assert!(count > 0, "Windows 系统至少应有一个已安装键盘布局");
        let mut layouts: Vec<HKL> = vec![std::ptr::null_mut(); count as usize];
        let copied = unsafe { GetKeyboardLayoutList(count, layouts.as_mut_ptr()) };
        assert_eq!(copied, count);
        let current = split_hkl(unsafe { GetKeyboardLayout(0) } as usize);
        assert_ne!(current.0, 0, "当前线程语言 ID 不应为 0");
    }
}
