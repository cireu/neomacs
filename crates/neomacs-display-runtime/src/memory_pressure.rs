//! 进程级两级内存压力编排器（对标 WebKitGTK `MemoryPressureHandler` / `MemoryRelease.cpp`）。
//!
//! 将字体资产管理器（`FontAssetManager`）、图片资产管理器（`ImageAssetManager`）、
//! 渲染端缓存（`ImageCache` / `SceneCpuRenderer`）与 `neovm-valloc` 域 4 `AssetHeap`
//! 及 `AuxiliaryHeap` 大块缓存统一纳入 `NonCritical` / `Critical` 两级泄压流水线，
//! 均不递增 `FontCatalogGeneration`，不会触发整帧重排。

use neomacs_font_materializer::FontAssetManager;
use neomacs_renderer_cpu::SceneCpuRenderer;
use neomacs_renderer_wgpu::{ImageAssetManager, ImageCache};
use neovm_valloc::{AssetHeap, AssetScavengeReport, AuxiliaryHeap};

/// 内存压力等级。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryPressureLevel {
    /// Tier 1（非临界）：窗口长时间空闲、周期性轻量维护或软水位触发。
    /// 收缩热 LRU 缓存并执行空闲 `decommit`，不影响热路径命中。
    NonCritical,
    /// Tier 2（临界）：系统低内存告警、硬水位逼近或手动清理缓存。
    /// 清空全部非活跃热缓存、释放已物化动画序列，并激进归还物理页给操作系统。
    Critical,
}

/// 单次两级泄压执行的汇总观测报告。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryPressureReport {
    pub asset_live_bytes_before: usize,
    pub asset_live_bytes_after: usize,
    pub font_scavenge: AssetScavengeReport,
    pub image_scavenge: AssetScavengeReport,
    pub final_asset_scavenge: AssetScavengeReport,
    pub aux_large_cache_scavenged: bool,
}

/// 进程级资产内存压力协调器。
pub struct MemoryPressureCoordinator;

/// 向底层 `neovm-valloc` 注册全局系统分配器（如 `mimalloc`）的闲置回收回调。
pub fn register_system_allocator_collect_hook(hook: fn(bool)) {
    neovm_valloc::register_system_allocator_collect_hook(hook);
}

impl MemoryPressureCoordinator {
    /// 触发全局资产层（字体 + 图片编码 + `AssetHeap` + `Critical` 下的 `AuxiliaryHeap`）泄压。
    ///
    /// 可安全从任意线程调用（各子管理器内部均线程安全）。
    pub fn release(level: MemoryPressureLevel) -> MemoryPressureReport {
        let heap = AssetHeap::global();
        let asset_live_bytes_before = heap.total_live_bytes();

        let (font_scavenge, image_scavenge, final_asset_scavenge, aux_large_cache_scavenged) =
            match level {
                MemoryPressureLevel::NonCritical => {
                    let font = FontAssetManager::global().release_noncritical();
                    let image = ImageAssetManager::global().release_noncritical();
                    let final_report = heap.scavenge_idle();
                    (font, image, final_report, false)
                }
                MemoryPressureLevel::Critical => {
                    let font = FontAssetManager::global().release_critical();
                    let image = ImageAssetManager::global().release_critical();
                    let final_report = heap.scavenge_aggressive();
                    let aux_scavenged = AuxiliaryHeap::try_global()
                        .map(|aux| {
                            aux.scavenge_large_cache(true);
                            true
                        })
                        .unwrap_or(false);
                    (font, image, final_report, aux_scavenged)
                }
            };

        let asset_live_bytes_after = heap.total_live_bytes();
        // 联动触发全局系统分配器（如 Windows/macOS 上的 mimalloc）归还闲置提交页。
        neovm_valloc::collect_system_allocator(matches!(level, MemoryPressureLevel::Critical));
        tracing::info!(
            target: "memory_pressure",
            ?level,
            asset_live_bytes_before,
            asset_live_bytes_after,
            decommitted_blocks = final_asset_scavenge.released_large_blocks,
            decommitted_bytes = final_asset_scavenge.released_large_bytes,
            aux_large_cache_scavenged,
            "executed asset memory pressure release"
        );

        MemoryPressureReport {
            asset_live_bytes_before,
            asset_live_bytes_after,
            font_scavenge,
            image_scavenge,
            final_asset_scavenge,
            aux_large_cache_scavenged,
        }
    }

    /// 渲染线程专用入口：先联动释放 `ImageCache` 内的动画流/序列帧，再执行全局泄压。
    pub fn release_with_image_cache(
        level: MemoryPressureLevel,
        image_cache: &mut ImageCache,
    ) -> MemoryPressureReport {
        match level {
            MemoryPressureLevel::NonCritical => image_cache.release_noncritical(),
            MemoryPressureLevel::Critical => image_cache.release_critical(),
        }
        Self::release(level)
    }

    /// CPU 离屏渲染后端专用入口：先释放 `SceneCpuRenderer` 图像表，再执行全局泄压。
    pub fn release_with_cpu_renderer(
        level: MemoryPressureLevel,
        renderer: &mut SceneCpuRenderer,
    ) -> MemoryPressureReport {
        match level {
            MemoryPressureLevel::NonCritical => renderer.images.release_noncritical(),
            MemoryPressureLevel::Critical => renderer.images.release_critical(),
        }
        Self::release(level)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinator_noncritical_and_critical_release_reclaim_cached_assets() {
        let dir = tempfile::tempdir().expect("tempdir");
        let img = dir.path().join("pressure_sample.bin");
        std::fs::write(&img, vec![0x5Au8; 128 * 1024]).unwrap();

        let _ = ImageAssetManager::global()
            .read_encoded_file(&img)
            .expect("load into global image manager");
        let before = ImageAssetManager::global().stats().hot_encoded_bytes;
        assert!(before >= 128 * 1024);

        let _r1 = MemoryPressureCoordinator::release(MemoryPressureLevel::NonCritical);
        let r2 = MemoryPressureCoordinator::release(MemoryPressureLevel::Critical);
        assert!(r2.asset_live_bytes_after <= r2.asset_live_bytes_before);
        assert_eq!(ImageAssetManager::global().stats().hot_encoded_blobs, 0);
    }
}
