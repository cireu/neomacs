use neomacs_display_protocol::types::ImageId;
use neomacs_display_runtime::{MemoryPressureCoordinator, MemoryPressureLevel};
use neomacs_renderer_cpu::SceneCpuRenderer;
use neomacs_renderer_wgpu::ImageAssetManager;
use neovm_valloc::{AssetHeap, AssetMemoryClass};

#[test]
fn two_tier_memory_pressure_reclaims_image_and_cpu_renderer_assets() {
    let dir = tempfile::tempdir().expect("tempdir");
    let img = dir.path().join("pressure_integration.bin");
    std::fs::write(&img, vec![0x3Cu8; 128 * 1024]).expect("write test image");

    let encoded = ImageAssetManager::global()
        .read_encoded_file(&img)
        .expect("read encoded image into AssetHeap");
    assert_eq!(encoded.len(), 128 * 1024);
    drop(encoded);

    let mut cpu_renderer = SceneCpuRenderer::new(64, 64, 1.0);
    let rgba = vec![0xFFu8; 64 * 64 * 4];
    assert!(cpu_renderer.images.insert_rgba8(ImageId::new(1), 64, 64, &rgba));
    assert!(
        AssetHeap::global().live_bytes_for(AssetMemoryClass::ImageDecoded) >= 64 * 64 * 4
    );

    // Tier 1: 非临界泄压不清空全部有效图像，但会回收空闲页并收缩热缓存。
    let _noncritical = MemoryPressureCoordinator::release_with_cpu_renderer(
        MemoryPressureLevel::NonCritical,
        &mut cpu_renderer,
    );

    // Tier 2: 临界泄压清空 CPU 图像表与编码热缓存并触发激进物理页回收。
    let critical = MemoryPressureCoordinator::release_with_cpu_renderer(
        MemoryPressureLevel::Critical,
        &mut cpu_renderer,
    );
    assert_eq!(cpu_renderer.images.len(), 0);
    assert_eq!(ImageAssetManager::global().stats().hot_encoded_blobs, 0);
    assert!(critical.asset_live_bytes_after <= critical.asset_live_bytes_before);
}
