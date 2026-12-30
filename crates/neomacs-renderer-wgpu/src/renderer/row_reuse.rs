//! 逐行布局脏标记摘要（供 `frame_preparation` 与 `scene_debug` 视觉调试屏读取）。
//!
//! 旧即时模式顶点拼接缓存 `RowReuseCache` 已随即时模式后端一并剥离；
//! 增量行复用现由 `SceneGraph` 渲染器的内容寻址 `CacheNode`（`node_cache` / `CompiledRowCache`）承担。

use std::collections::HashMap;

use neomacs_display_protocol::glyph_matrix::{FrameDisplayState, RowDamage};
use neomacs_display_protocol::scene_ir::FrameScene;
use neomacs_display_protocol::types::Px;

/// 单帧逐行布局脏标记摘要。
#[derive(Debug, Default, Clone)]
pub struct FrameRowDamage {
    pub windows: HashMap<i64, WindowRowDamage>,
}

/// 单个窗口内按行槽位索引的脏标记列表。
#[derive(Debug, Default, Clone)]
pub struct WindowRowDamage {
    pub rows: Vec<RowDamageInfo>,
}

/// 单行脏标记与内容哈希。
#[derive(Debug, Clone, Copy)]
pub struct RowDamageInfo {
    pub damage: RowDamage,
    pub row_hash: u64,
}

impl FrameRowDamage {
    pub fn from_display_state(state: &FrameDisplayState) -> Self {
        let mut windows = HashMap::new();
        for entry in &state.window_matrices {
            let rows = entry
                .matrix
                .rows
                .iter()
                .enumerate()
                .map(|(idx, row)| RowDamageInfo {
                    damage: entry.matrix.row_damage(idx),
                    row_hash: row.hash,
                })
                .collect();
            windows.insert(entry.window_id.get(), WindowRowDamage { rows });
        }
        Self { windows }
    }

    /// 无前驱历史时的单帧默认损毁视图（首次渲染或无状态导出时保守标为 `RowDamage::New`）。
    pub fn from_scene(scene: &FrameScene) -> Self {
        let mut windows = HashMap::with_capacity(scene.windows.len());
        for win in &scene.windows {
            let mut rows = Vec::with_capacity(win.body_rows.len() + win.chrome_rows.len());
            for row in &win.body_rows {
                rows.push(RowDamageInfo {
                    damage: RowDamage::New,
                    row_hash: row.content_hash,
                });
            }
            for row in &win.chrome_rows {
                rows.push(RowDamageInfo {
                    damage: RowDamage::New,
                    row_hash: row.content_hash,
                });
            }
            windows.insert(win.window_id.get(), WindowRowDamage { rows });
        }
        Self { windows }
    }

    pub fn invalidate_pointer_rows(
        &mut self,
        rows: &[neomacs_display_protocol::PresentedPointerDamageRow],
    ) -> usize {
        for row in rows {
            if let Some(info) = self
                .windows
                .get_mut(&row.window_id().get())
                .and_then(|window| window.rows.get_mut(row.row() as usize))
            {
                info.damage = RowDamage::New;
            }
        }
        rows.len()
    }
}

#[derive(Debug, Default, Clone)]
struct PrevWindowSceneRows {
    /// 上一帧按 `row_slot` 排列的正文行 `(content_hash, bounds.y)`。
    body_by_slot: Vec<(u64, f32)>,
    /// 上一帧全部正文行 `content_hash -> bounds.y`（O(1) 识别滚动/插入平移复用行）。
    body_hash_to_y: HashMap<u64, f32>,
    /// 上一帧按 `GlyphRowRole as u8` 索引的 chrome 行 `(content_hash, bounds.y)`。
    chrome_by_role: HashMap<u8, (u64, f32)>,
}

/// 跨帧直出 [`FrameScene`] 精确行级损毁追踪器。
///
/// 通过对比同一窗口前后两帧各行的 `content_hash` 与纵向像素位置 `bounds.y`，精确区分：
/// - 同槽同哈希同位置 → [`RowDamage::Reused`]（无色静默零开销复用）；
/// - 换槽或移位但上一帧存在同哈希 → [`RowDamage::ReusedShifted`]（调试屏橙黄色平移复用）；
/// - 新内容哈希或新窗口首帧 → [`RowDamage::New`]（调试屏红色真实脏行重绘）。
/// 只有当追踪器判定为复用而 GPU 仍未命中缓存时，调试屏才亮品红/紫色告警。
#[derive(Debug, Default, Clone)]
pub struct SceneDamageTracker {
    prev_windows: HashMap<(u64, i64), PrevWindowSceneRows>,
}

impl SceneDamageTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// 对比新帧与上一帧，产出精确 [`FrameRowDamage`] 并推进历史快照。
    pub fn diff_scene(&mut self, scene: &FrameScene) -> FrameRowDamage {
        let frame_key = scene.frame_id.get();
        let mut live_win_ids: Vec<i64> = Vec::with_capacity(scene.windows.len());
        let mut windows = HashMap::with_capacity(scene.windows.len());

        for win in &scene.windows {
            let wid = win.window_id.get();
            live_win_ids.push(wid);
            let prev = self.prev_windows.get(&(frame_key, wid));
            let mut rows = Vec::with_capacity(win.body_rows.len() + win.chrome_rows.len());

            let mut next_body_by_slot = Vec::with_capacity(win.body_rows.len());
            let mut next_body_hash_to_y = HashMap::with_capacity(win.body_rows.len());
            for (slot, row) in win.body_rows.iter().enumerate() {
                let h = row.content_hash;
                let y = row.bounds.y;
                let damage = match prev {
                    None => RowDamage::New,
                    Some(p) => {
                        if let Some(&(ph, py)) = p.body_by_slot.get(slot)
                            && ph == h
                            && (py - y).abs() < 0.5
                        {
                            RowDamage::Reused
                        } else if let Some(&py) = p.body_hash_to_y.get(&h) {
                            RowDamage::ReusedShifted { dvpos: Px(y - py) }
                        } else {
                            RowDamage::New
                        }
                    }
                };
                rows.push(RowDamageInfo { damage, row_hash: h });
                next_body_by_slot.push((h, y));
                next_body_hash_to_y.entry(h).or_insert(y);
            }

            let mut next_chrome_by_role = HashMap::with_capacity(win.chrome_rows.len());
            for row in &win.chrome_rows {
                let role_code = row.id.role as u8;
                let h = row.content_hash;
                let y = row.bounds.y;
                let damage = match prev.and_then(|p| p.chrome_by_role.get(&role_code)) {
                    Some(&(ph, py)) if ph == h && (py - y).abs() < 0.5 => RowDamage::Reused,
                    Some(&(ph, py)) if ph == h => RowDamage::ReusedShifted { dvpos: Px(y - py) },
                    _ => RowDamage::New,
                };
                rows.push(RowDamageInfo { damage, row_hash: h });
                next_chrome_by_role.insert(role_code, (h, y));
            }

            self.prev_windows.insert(
                (frame_key, wid),
                PrevWindowSceneRows {
                    body_by_slot: next_body_by_slot,
                    body_hash_to_y: next_body_hash_to_y,
                    chrome_by_role: next_chrome_by_role,
                },
            );
            windows.insert(wid, WindowRowDamage { rows });
        }

        // 清理该 Frame 已关闭的窗口历史，防长会话泄漏
        self.prev_windows
            .retain(|&(fid, wid), _| fid != frame_key || live_win_ids.contains(&wid));

        FrameRowDamage { windows }
    }
}

/// 保留的行复用统计计数结构体（兼容旧统计导出字段）。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RowReuseStats {
    pub rows_reused: u64,
    pub rows_reused_shifted: u64,
    pub rows_tessellated: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use neomacs_display_protocol::frame_chrome::PresentationId;
    use neomacs_display_protocol::frame_glyphs::GlyphRowRole;
    use neomacs_display_protocol::scene_ir::{
        ActiveDynamicSurfaces, FrameSceneResources, RowPrimitives, RowSceneId, RowSceneNode,
        SceneBuildStats, WindowSceneNode,
    };
    use neomacs_display_protocol::types::{
        Color, DisplayFrameId, DisplayWindowId, Point, Rect, Size,
    };
    use std::sync::Arc;

    fn make_scene(rows: &[(u64, f32)], mode_line_hash: u64) -> FrameScene {
        let wid = DisplayWindowId::new(1);
        let body_rows: Vec<Arc<RowSceneNode>> = rows
            .iter()
            .enumerate()
            .map(|(slot, &(hash, y))| {
                Arc::new(RowSceneNode::new(
                    RowSceneId {
                        window_id: wid,
                        role: GlyphRowRole::Text,
                        row_slot: slot as u32,
                    },
                    hash,
                    Rect::new(0.0, y, 400.0, 20.0),
                    None,
                    RowPrimitives::default(),
                ))
            })
            .collect();
        let chrome_rows = vec![Arc::new(RowSceneNode::new(
            RowSceneId {
                window_id: wid,
                role: GlyphRowRole::ModeLine,
                row_slot: 0,
            },
            mode_line_hash,
            Rect::new(0.0, 200.0, 400.0, 20.0),
            None,
            RowPrimitives::default(),
        ))];
        FrameScene {
            presentation_id: PresentationId::new(1),
            frame_id: DisplayFrameId::new(1),
            size_px: Size::new(400.0, 240.0),
            char_width: 8.0,
            char_height: 20.0,
            font_pixel_size: 14.0,
            background: Color::BLACK,
            background_alpha: 1.0,
            font_catalog_generation: Default::default(),
            desktop_font_render_options: Default::default(),
            resources: Arc::new(FrameSceneResources {
                faces: Default::default(),
                fonts: Default::default(),
                char_fonts: Default::default(),
                shaped_clusters: Default::default(),
                fringe_bitmaps: Default::default(),
            }),
            background_quads: Vec::new(),
            frame_chrome: Vec::new(),
            windows: vec![WindowSceneNode {
                window_id: wid,
                outer_bounds: Rect::new(0.0, 0.0, 400.0, 220.0),
                body_clip: Rect::new(0.0, 0.0, 400.0, 200.0),
                scroll_offset_px: Point::ZERO,
                is_selected: true,
                body_rows,
                chrome_rows,
                native_views: Vec::new(),
                layer_effect: None,
            }],
            frame_borders: Vec::new(),
            scroll_bars: Vec::new(),
            cursors: Vec::new(),
            active_dynamic_surfaces: ActiveDynamicSurfaces::default(),
            build_stats: SceneBuildStats::default(),
            input_checkpoint: Vec::new(),
        }
    }

    #[test]
    fn scene_damage_tracker_distinguishes_new_reused_and_shifted() {
        let mut tracker = SceneDamageTracker::new();

        // 帧 1（首帧）：全部行均为 New（红）
        let s1 = make_scene(&[(10, 0.0), (20, 20.0), (30, 40.0)], 900);
        let d1 = tracker.diff_scene(&s1);
        let w1 = &d1.windows[&1].rows;
        assert!(w1.iter().all(|r| matches!(r.damage, RowDamage::New)));

        // 帧 2（编辑第 1 行：hash 20 -> 21）：仅第 1 行为 New，其余和 mode-line 均为 Reused
        let s2 = make_scene(&[(10, 0.0), (21, 20.0), (30, 40.0)], 900);
        let d2 = tracker.diff_scene(&s2);
        let w2 = &d2.windows[&1].rows;
        assert!(matches!(w2[0].damage, RowDamage::Reused));
        assert!(matches!(w2[1].damage, RowDamage::New));
        assert!(matches!(w2[2].damage, RowDamage::Reused));
        assert!(matches!(w2[3].damage, RowDamage::Reused));

        // 帧 3（向下滚动 1 行：21/30 上移 -20px，底部滚入新行 40，mode-line 变更）：
        // 行 0/1 为 ReusedShifted(-20px)（橙黄），行 2 与 mode-line 为 New（红）！
        let s3 = make_scene(&[(21, 0.0), (30, 20.0), (40, 40.0)], 901);
        let d3 = tracker.diff_scene(&s3);
        let w3 = &d3.windows[&1].rows;
        assert!(
            matches!(w3[0].damage, RowDamage::ReusedShifted { dvpos } if (dvpos.0 + 20.0).abs() < 0.01)
        );
        assert!(
            matches!(w3[1].damage, RowDamage::ReusedShifted { dvpos } if (dvpos.0 + 20.0).abs() < 0.01)
        );
        assert!(matches!(w3[2].damage, RowDamage::New));
        assert!(matches!(w3[3].damage, RowDamage::New));
    }
}
