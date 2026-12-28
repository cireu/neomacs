//! 轻量栈托管 Concurrent ML (`CML`) 组合原语。
//!
//! 设计参考 John Reppy *Concurrent Programming in ML* 与 eXene：
//! - Neomacs 的输入与交互作用域在单线程求值器与渲染线程上以极低开销运行，
//!   不需要引入 SML/NJ 风格的微线程调度器或堆分配通道；
//! - 本模块提供零堆分配、栈托管的 [`EventPriority`]、[`NackReason`] 与 [`NackGuard`]，
//!   用于以 RAII 方式实现 CML 的 `withNack` 语义：
//!   任意分支未提交（正常 `commit()`）即离开作用域（包括 `C-g`、EOF、`Flow` 非局部跳转、
//!   Lisp error 展开或更早分支胜出），均保证且仅保证触发一次 `on_nack` 清理回调，
//!   彻底杜绝前缀键 IME 租约、缓冲区临时切换或延迟选择事件在多分支早退中泄漏。

/// CML 风格多路选择（`choose`）的显式事件优先级层级（数值越小优先级越高）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EventPriority {
    /// 最高优先级：退出请求与 `C-g` 中断信号。
    Critical = 0,
    /// 交互用户输入：键盘、指针、IME 提交与菜单选择。
    UserInput = 1,
    /// 系统状态变更通知：窗口焦点、DPI 缩放、显示器拓扑、键盘布局变更。
    SystemNotification = 2,
    /// 定时器与防抖截止点、后台进程输出。
    Timer = 3,
    /// 最低优先级：帧重绘与动画步进。
    Render = 4,
}

/// CML `withNack` 负确认回调触发原因。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NackReason {
    /// 显式取消（例如用户按 `C-g` 或被更高优先级分支抢占）。
    Cancelled,
    /// 等待超时（例如防抖或读键超时）。
    TimedOut,
    /// 作用域因异常控制流（Lisp `signal`/`throw` 等）非局部展开而退出。
    Unwound,
    /// 输入流结束、宏耗尽或对应窗口/宿主关闭。
    Closed,
}

/// 零堆分配、栈托管的 CML `withNack` 守卫。
///
/// 持有作用域状态 `S` 与负确认回调 `F`：
/// - 当对应操作成功提交时调用 [`Self::commit`]，消费自身并返回状态 `S`，抑制 `on_nack`；
/// - 当分支被显式取消时调用 [`Self::cancel`]，立即按给定 [`NackReason`] 触发一次 `on_nack`；
/// - 若作用域因任何 `?` / `return` / 非局部跳转提前丢弃而既未 `commit` 也未 `cancel`，
///   [`Drop`] 会自动以预设（默认 [`NackReason::Unwound`]）原因执行一次 `on_nack`。
#[must_use = "NackGuard 必须被持有直至作用域结束并显式 commit() 或 cancel()"]
pub struct NackGuard<S, F: FnOnce(S, NackReason)> {
    inner: Option<(S, F)>,
    default_reason: NackReason,
}

impl<S, F: FnOnce(S, NackReason)> NackGuard<S, F> {
    /// 创建新的栈托管 `NackGuard`，默认未提交丢弃原因为 [`NackReason::Unwound`]。
    #[inline]
    pub fn new(state: S, on_nack: F) -> Self {
        Self {
            inner: Some((state, on_nack)),
            default_reason: NackReason::Unwound,
        }
    }

    /// 读取守卫内部状态。
    #[inline]
    pub fn state(&self) -> &S {
        &self
            .inner
            .as_ref()
            .expect("NackGuard state accessed after settlement")
            .0
    }

    /// 可变借用守卫内部状态。
    #[inline]
    pub fn state_mut(&mut self) -> &mut S {
        &mut self
            .inner
            .as_mut()
            .expect("NackGuard state accessed after settlement")
            .0
    }

    /// 更新未显式 `commit`/`cancel` 而在 `Drop` 时使用的默认 [`NackReason`]。
    #[inline]
    pub fn set_default_nack_reason(&mut self, reason: NackReason) {
        self.default_reason = reason;
    }

    /// 提交当前分支：抑制 `on_nack` 回调并交回内部状态 `S`。
    #[inline]
    pub fn commit(mut self) -> S {
        let (state, _on_nack) = self
            .inner
            .take()
            .expect("NackGuard committed more than once");
        state
    }

    /// 显式按指定原因取消当前分支：立即触发一次 `on_nack`，后续 `Drop` 不再重复触发。
    #[inline]
    pub fn cancel(mut self, reason: NackReason) {
        if let Some((state, on_nack)) = self.inner.take() {
            on_nack(state, reason);
        }
    }
}

impl<S, F: FnOnce(S, NackReason)> Drop for NackGuard<S, F> {
    #[inline]
    fn drop(&mut self) {
        if let Some((state, on_nack)) = self.inner.take() {
            on_nack(state, self.default_reason);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn commit_suppresses_nack_and_returns_state() {
        let fired = Rc::new(RefCell::new(Vec::new()));
        let fired_clone = Rc::clone(&fired);
        let mut guard = NackGuard::new(41_u32, move |val, reason| {
            fired_clone.borrow_mut().push((val, reason));
        });
        *guard.state_mut() += 1;
        let committed = guard.commit();
        assert_eq!(committed, 42);
        assert!(fired.borrow().is_empty());
    }

    #[test]
    fn drop_without_commit_invokes_nack_once_with_unwound() {
        let fired = Rc::new(RefCell::new(Vec::new()));
        {
            let fired_clone = Rc::clone(&fired);
            let _guard = NackGuard::new("ime-lease", move |val, reason| {
                fired_clone.borrow_mut().push((val, reason));
            });
        }
        assert_eq!(*fired.borrow(), vec![("ime-lease", NackReason::Unwound)]);
    }

    #[test]
    fn explicit_cancel_fires_once_with_given_reason() {
        let fired = Rc::new(RefCell::new(Vec::new()));
        let fired_clone = Rc::clone(&fired);
        let guard = NackGuard::new(7_i32, move |val, reason| {
            fired_clone.borrow_mut().push((val, reason));
        });
        guard.cancel(NackReason::Cancelled);
        assert_eq!(*fired.borrow(), vec![(7, NackReason::Cancelled)]);
    }

    #[test]
    fn nested_guards_unwind_in_strict_lifo_order_on_early_error() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let run = || -> Result<(), &'static str> {
            let log1 = Rc::clone(&log);
            let _outer = NackGuard::new("outer", move |name, reason| {
                log1.borrow_mut().push((name, reason));
            });
            let log2 = Rc::clone(&log);
            let mut inner = NackGuard::new("inner", move |name, reason| {
                log2.borrow_mut().push((name, reason));
            });
            inner.set_default_nack_reason(NackReason::TimedOut);
            Err("simulated-lisp-error")?;
            Ok(())
        };
        assert_eq!(run(), Err("simulated-lisp-error"));
        assert_eq!(
            *log.borrow(),
            vec![
                ("inner", NackReason::TimedOut),
                ("outer", NackReason::Unwound),
            ]
        );
    }

    #[test]
    fn event_priority_orders_critical_above_user_input_and_render() {
        assert!(EventPriority::Critical < EventPriority::UserInput);
        assert!(EventPriority::UserInput < EventPriority::SystemNotification);
        assert!(EventPriority::SystemNotification < EventPriority::Timer);
        assert!(EventPriority::Timer < EventPriority::Render);
    }
}
