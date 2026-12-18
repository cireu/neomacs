use super::*;
#[test]
fn latest_frame_mode_is_selected_only_when_supported() {
    use wgpu::PresentMode::*;
    assert_eq!(present_mode(&[Fifo, Immediate, Mailbox]), Mailbox);
    assert_eq!(present_mode(&[Fifo, Immediate]), Fifo);
    assert_eq!(present_mode(&[Fifo]), Fifo);
}

#[test]
fn frame_latency_matches_platform_budget() {
    #[cfg(target_os = "windows")]
    assert_eq!(MAXIMUM_FRAME_LATENCY, 2);
    #[cfg(not(target_os = "windows"))]
    assert_eq!(MAXIMUM_FRAME_LATENCY, 1);
}
