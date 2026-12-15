//! 显示表面子像素几何与默认平台渲染参数查询（统一由 `neomacs-font-materializer` 提供并在此重导出）。

#[cfg(any(target_os = "windows", test))]
pub use neomacs_font_materializer::subpixel::DirectWriteRenderingParams;
#[cfg(target_os = "windows")]
pub use neomacs_font_materializer::subpixel::query_windows_rendering_params;
pub use neomacs_font_materializer::subpixel::{FontconfigSubpixelOrder, default_subpixel_order};

#[cfg(all(test, target_os = "macos"))]
#[path = "tests/subpixel_test.rs"]
mod subpixel_test;
