//! 窗格位移投影元数据类型（供 `neomacs-display-runtime` 交互投影与窗格连续性计算复用）。
//!
//! 旧离屏位块搬移绘制逻辑已随旧即时模式后端剥离。

use neomacs_display_protocol::types::Rect;

/// 窗格像素来源。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaneSource {
    Destination,
    Previous,
}

/// 单个窗格的逻辑放置区域描述。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PaneBlit {
    pub bounds: Rect,
    pub content_origin: (f32, f32),
    pub source: PaneSource,
    pub opacity: f32,
}
