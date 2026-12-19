//! Neomacs 零 WGPU 依赖的纯 CPU SIMD Scene Graph IR v3 软件渲染后端。
//!
//! 复用 `tiny-skia 0.12`（内置 SSE2/AVX2/NEON SIMD 宽像素流水线）、`wide::f32x4` SIMD 向量混合、
//! `rayon` 多核并行与 `cosmic-text` / `swash` 字体光栅化，直接消费与 WGPU 后端完全相同的 Scene Graph IR v3。

pub mod glyph_cache;
pub mod quad_raster;
pub mod renderer;
pub mod simd_ops;

pub use glyph_cache::{CpuBitmapBytes, CpuGlyphBitmap, CpuGlyphCache};
pub use renderer::{CpuImageStore, CpuRenderStats, SceneCpuRenderer};
