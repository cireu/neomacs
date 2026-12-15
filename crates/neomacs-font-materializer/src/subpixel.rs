//! 显示表面子像素几何排列与平台默认渲染参数查询（独立于语义字体发现）。

/// LCD 子像素掩码光栅化所使用的物理颜色通道排列顺序。
///
/// 保留历史命名以兼容既有协议，但该类型描述显示表面属性，在 macOS 与 Windows 上并非来自 Fontconfig。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontconfigSubpixelOrder {
    Unknown,
    None,
    Rgb,
    Bgr,
    VRgb,
    VBgr,
}

impl FontconfigSubpixelOrder {
    pub fn allows_horizontal_subpixel(self) -> bool {
        matches!(self, Self::Rgb | Self::Bgr | Self::Unknown)
    }
}

pub fn default_subpixel_order() -> FontconfigSubpixelOrder {
    #[cfg(target_os = "linux")]
    {
        crate::fontconfig::default_subpixel_order()
    }
    #[cfg(target_os = "macos")]
    {
        // macOS 文本使用灰度抗锯齿；此处返回 None 避免 Swash 在 Retina 屏幕上开启三通道掩码。
        FontconfigSubpixelOrder::None
    }
    #[cfg(target_os = "windows")]
    {
        windows_subpixel_order()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        FontconfigSubpixelOrder::Unknown
    }
}

/// 单次 `IDWriteRenderingParams`（及 `IDWriteRenderingParams1`）查询得到的 Windows DirectWrite 显示渲染参数快照。
///
/// 在显示子像素几何与 DirectWrite 轮廓光栅化器之间共享同一次查询，避免 ClearType 配置变更后两者不一致。
#[cfg(any(target_os = "windows", test))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectWriteRenderingParams {
    pub subpixel_order: FontconfigSubpixelOrder,
    pub enhanced_contrast: f32,
    pub grayscale_enhanced_contrast: f32,
    pub clear_type_level: f32,
}

/// 将 DirectWrite 的 `DWRITE_PIXEL_GEOMETRY`（`0 = FLAT`, `1 = RGB`, `2 = BGR`）
/// 与 `clear_type_level` 映射为 Neomacs 子像素几何枚举。
#[cfg(any(target_os = "windows", test))]
pub(crate) fn subpixel_order_from_dwrite_params(
    pixel_geometry: u32,
    clear_type_level: f32,
) -> FontconfigSubpixelOrder {
    const DWRITE_PIXEL_GEOMETRY_FLAT: u32 = 0;
    const DWRITE_PIXEL_GEOMETRY_RGB: u32 = 1;
    const DWRITE_PIXEL_GEOMETRY_BGR: u32 = 2;

    if !clear_type_level.is_finite() || clear_type_level <= 0.0 {
        return FontconfigSubpixelOrder::None;
    }
    match pixel_geometry {
        DWRITE_PIXEL_GEOMETRY_FLAT => FontconfigSubpixelOrder::None,
        DWRITE_PIXEL_GEOMETRY_RGB => FontconfigSubpixelOrder::Rgb,
        DWRITE_PIXEL_GEOMETRY_BGR => FontconfigSubpixelOrder::Bgr,
        _ => FontconfigSubpixelOrder::Rgb,
    }
}

/// 查询 Windows 主显示器的 DirectWrite 渲染参数。
#[cfg(target_os = "windows")]
pub fn query_windows_rendering_params() -> DirectWriteRenderingParams {
    use winapi::Interface as _;
    use winapi::shared::winerror::SUCCEEDED;
    use winapi::um::dwrite_1::IDWriteRenderingParams1;

    let params = dwrote::RenderingParams::create_for_primary_monitor();
    // SAFETY: `params` 持有存活的 `IDWriteRenderingParams` COM 对象。
    unsafe {
        let raw = params.as_ptr();
        let geometry = (*raw).GetPixelGeometry();
        let enhanced_contrast = (*raw).GetEnhancedContrast();
        let clear_type_level = (*raw).GetClearTypeLevel();
        let mut params1: *mut IDWriteRenderingParams1 = std::ptr::null_mut();
        let grayscale_enhanced_contrast = if SUCCEEDED((*raw).QueryInterface(
            &IDWriteRenderingParams1::uuidof(),
            (&mut params1 as *mut *mut IDWriteRenderingParams1).cast(),
        )) && !params1.is_null()
        {
            let value = (*params1).GetGrayscaleEnhancedContrast();
            (*params1).Release();
            value
        } else {
            // 当 IDWriteRenderingParams1 不可用时采用 DirectWrite 文档规定默认值 1.0。
            1.0
        };
        DirectWriteRenderingParams {
            subpixel_order: subpixel_order_from_dwrite_params(geometry, clear_type_level),
            enhanced_contrast,
            grayscale_enhanced_contrast,
            clear_type_level,
        }
    }
}

#[cfg(target_os = "windows")]
fn windows_subpixel_order() -> FontconfigSubpixelOrder {
    query_windows_rendering_params().subpixel_order
}

#[cfg(all(test, target_os = "macos"))]
mod subpixel_test {
    #[test]
    fn default_rasterization_does_not_assume_an_rgb_lcd() {
        assert!(!super::default_subpixel_order().allows_horizontal_subpixel());
    }
}

#[cfg(test)]
mod dwrite_subpixel_tests {
    use super::{FontconfigSubpixelOrder, subpixel_order_from_dwrite_params};

    #[test]
    fn directwrite_rendering_params_map_pixel_geometry_and_cleartype_level() {
        assert_eq!(
            subpixel_order_from_dwrite_params(0, 1.0),
            FontconfigSubpixelOrder::None
        );
        assert_eq!(
            subpixel_order_from_dwrite_params(1, 1.0),
            FontconfigSubpixelOrder::Rgb
        );
        assert_eq!(
            subpixel_order_from_dwrite_params(2, 1.0),
            FontconfigSubpixelOrder::Bgr
        );
        assert_eq!(
            subpixel_order_from_dwrite_params(99, 1.0),
            FontconfigSubpixelOrder::Rgb
        );
        assert_eq!(
            subpixel_order_from_dwrite_params(1, 0.0),
            FontconfigSubpixelOrder::None
        );
        assert_eq!(
            subpixel_order_from_dwrite_params(2, -0.5),
            FontconfigSubpixelOrder::None
        );
        assert_eq!(
            subpixel_order_from_dwrite_params(1, f32::NAN),
            FontconfigSubpixelOrder::None
        );
    }
}
