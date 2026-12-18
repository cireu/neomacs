//! Keep obsolete frames out of the interactive presentation queue.
//! The frame coordinator still paces work; mailbox replaces pending images
//! instead of making the newest input wait behind them. FIFO is universal.
/// Windows DXGI 在 `desired_maximum_frame_latency = 1` 下容易让 `get_current_texture` /
/// `present` 与 DWM VSync 抢锁并阻塞 Win32 主线程消息泵，设为 2 可在不明显增加延迟的前提下避免卡顿。
#[cfg(target_os = "windows")]
pub(crate) const MAXIMUM_FRAME_LATENCY: u32 = 2;

#[cfg(not(target_os = "windows"))]
pub(crate) const MAXIMUM_FRAME_LATENCY: u32 = 1;

pub(crate) fn present_mode(supported: &[wgpu::PresentMode]) -> wgpu::PresentMode {
    if supported.contains(&wgpu::PresentMode::Mailbox) {
        wgpu::PresentMode::Mailbox
    } else {
        wgpu::PresentMode::Fifo
    }
}

#[cfg(test)]
#[path = "tests/pacing_test.rs"]
mod tests;
