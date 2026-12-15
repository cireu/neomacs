//! 排版与光栅化共享的字体族匹配与字重归一化（统一由 `neomacs-font-materializer` 提供并在此重导出）。

pub use neomacs_font_materializer::font_match::{
    CosmicFamilySelection, family_exists, named_instance_wght_values, resolve_weight_in_family,
    select_cosmic_family, should_use_monospace_fallback,
};

#[cfg(test)]
#[path = "font_match/tests/font_match_test.rs"]
mod tests;
