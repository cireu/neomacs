//! 平台颜色查询 trait (`PlatformColorLookup`)、主线程零分配实时 `w32-color-map`
//! 直读 (`LivePlatformColors`) 以及帧同步零分配快照复用的端到端回归测试。

use std::sync::Arc;

use neomacs_display_protocol::{PlatformColorLookup, PlatformColorMap, RGB8};
use neovm_core::emacs_core::value::Value;
use neovm_core::face::{Color as FaceColor, Face};
use neovm_core::window::DisplayFrameManagerExt;

#[test]
fn win32_live_platform_colors_reads_in_place_mutations_and_cycles_without_rgb_txt_fallback() {
    let mut eval = neovm_core::emacs_core::eval_hook_installers::new_context();
    eval.set_platform_colors(PlatformColorMap::win32(vec![(
        "SystemWindow".to_string(),
        RGB8 { r: 1, g: 2, b: 3 },
    )]));

    eval.eval_str(r#"(setq w32-color-map (list (cons (copy-sequence "CustomA") #x332211)))"#)
        .unwrap();

    // 通过 `&dyn PlatformColorLookup` 原地直读实时 alist（含尾部数字剥离，不回退 etc/rgb.txt）
    {
        let live = eval.live_platform_colors();
        let dyn_lookup: &dyn PlatformColorLookup = &live;
        assert_eq!(
            dyn_lookup.resolve_rgb8("CustomA"),
            Some(RGB8 {
                r: 0x11,
                g: 0x22,
                b: 0x33
            })
        );
        assert_eq!(
            dyn_lookup.resolve_rgb8("customa7"),
            Some(RGB8 {
                r: 0x11,
                g: 0x22,
                b: 0x33
            })
        );
        assert_eq!(dyn_lookup.resolve_rgb8("red"), None);
        assert_eq!(
            FaceColor::parse_with_platform("CustomA", dyn_lookup),
            Some(FaceColor::rgb(0x11, 0x22, 0x33))
        );
    }

    // 就地 `setcdr` 改色值应立即反映，无需重建快照
    eval.eval_str(r#"(setcdr (car w32-color-map) #x665544)"#)
        .unwrap();
    assert_eq!(
        eval.live_platform_colors().resolve_rgb8("CustomA"),
        Some(RGB8 {
            r: 0x44,
            g: 0x55,
            b: 0x66
        })
    );

    // 验证 Face::from_plist_realized_with_platform 主线程入口直接接受 `&LivePlatformColors` 并即时读到变更
    let plist = [Value::keyword("foreground"), Value::string("CustomA")];
    let realized = Face::from_plist_realized_with_platform(
        "custom-face",
        &plist,
        None,
        &eval.live_platform_colors(),
    );
    assert_eq!(realized.foreground, Some(FaceColor::rgb(0x44, 0x55, 0x66)));

    // 就地 `aset` 改字符串键内容也应立即反映
    eval.eval_str(r#"(aset (car (car w32-color-map)) 6 ?B)"#)
        .unwrap();
    assert_eq!(eval.live_platform_colors().resolve_rgb8("CustomA"), None);
    assert_eq!(
        eval.live_platform_colors().resolve_rgb8("CustomB"),
        Some(RGB8 {
            r: 0x44,
            g: 0x55,
            b: 0x66
        })
    );

    // 循环 alist 必须经 Floyd 环检测安全终止
    eval.eval_str(r#"(setcdr w32-color-map w32-color-map)"#)
        .unwrap();
    assert_eq!(
        eval.live_platform_colors().resolve_rgb8("CustomB"),
        Some(RGB8 {
            r: 0x44,
            g: 0x55,
            b: 0x66
        })
    );
    assert_eq!(
        eval.live_platform_colors()
            .resolve_rgb8("MissingCyclicColor"),
        None
    );

    // 显式置 `nil` 时仍不回退 `etc/rgb.txt`，仅保留数值字面量解析
    eval.eval_str(r#"(setq w32-color-map nil)"#).unwrap();
    assert_eq!(eval.live_platform_colors().resolve_rgb8("red"), None);
    assert_eq!(
        eval.live_platform_colors().resolve_rgb8("#010203"),
        Some(RGB8 { r: 1, g: 2, b: 3 })
    );
}

#[test]
fn win32_sync_runtime_faces_and_live_arc_reuse_snapshot_when_unchanged_and_invalidate_on_mutation()
{
    let mut eval = neovm_core::emacs_core::eval_hook_installers::new_context();
    let buf_id = eval
        .buffer_manager()
        .current_buffer()
        .expect("current buffer")
        .id();
    let frame_id = eval
        .frame_manager_mut()
        .create_frame("win32-live-sync-test", 320, 120, buf_id);
    eval.frame_manager_mut()
        .get_mut(frame_id)
        .expect("selected frame")
        .set_window_system(Some(Value::symbol("neo")));
    eval.set_platform_colors(PlatformColorMap::win32(vec![(
        "SystemWindow".to_string(),
        RGB8 { r: 1, g: 2, b: 3 },
    )]));
    eval.eval_str(
        r#"(setq w32-color-map (list (cons (copy-sequence "AlphaColor") #x332211)
                                     (cons (copy-sequence "BetaColor")  #x665544)))"#,
    )
    .unwrap();

    // 首次同步：将 Win32Overlay 切换为扁平 Win32LiveAlist 快照
    assert!(eval.sync_runtime_faces_for_frame(frame_id));
    let arc1 = eval.platform_colors_arc();
    assert!(arc1.win32_live_entries().is_some());
    assert_eq!(
        arc1.resolve_rgb8("AlphaColor"),
        Some(RGB8 {
            r: 0x11,
            g: 0x22,
            b: 0x33
        })
    );

    // 二次同步（未改 `w32-color-map`）：零分配原地比对命中，直接复用同一 Arc 且不重刷 face
    assert!(!eval.sync_runtime_faces_for_frame(frame_id));
    assert!(Arc::ptr_eq(&arc1, &eval.platform_colors_arc()));
    assert!(Arc::ptr_eq(&arc1, &eval.live_platform_colors_arc()));

    // 就地 `setcdr` 修改颜色值：live_platform_colors_arc 与 sync_runtime_faces_for_frame 均检测到变化
    eval.eval_str(r#"(setcdr (car w32-color-map) #x998877)"#)
        .unwrap();
    let live_after_setcdr = eval.live_platform_colors_arc();
    assert!(!Arc::ptr_eq(&arc1, &live_after_setcdr));
    assert_eq!(
        live_after_setcdr.resolve_rgb8("AlphaColor"),
        Some(RGB8 {
            r: 0x77,
            g: 0x88,
            b: 0x99
        })
    );

    assert!(eval.sync_runtime_faces_for_frame(frame_id));
    let arc2 = eval.platform_colors_arc();
    assert!(!Arc::ptr_eq(&arc1, &arc2));
    assert_eq!(
        arc2.resolve_rgb8("AlphaColor"),
        Some(RGB8 {
            r: 0x77,
            g: 0x88,
            b: 0x99
        })
    );
    assert!(!eval.sync_runtime_faces_for_frame(frame_id));
    assert!(Arc::ptr_eq(&arc2, &eval.platform_colors_arc()));

    // 就地 `aset` 修改字符串键字节：同样必须触发快照刷新
    eval.eval_str(r#"(aset (car (car w32-color-map)) 0 ?Z)"#)
        .unwrap();
    assert!(eval.sync_runtime_faces_for_frame(frame_id));
    let arc3 = eval.platform_colors_arc();
    assert!(!Arc::ptr_eq(&arc2, &arc3));
    assert_eq!(arc3.resolve_rgb8("AlphaColor"), None);
    assert_eq!(
        arc3.resolve_rgb8("ZlphaColor"),
        Some(RGB8 {
            r: 0x77,
            g: 0x88,
            b: 0x99
        })
    );
}
