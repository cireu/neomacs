//! 逐行布局脏标记摘要（供 `frame_preparation` 与 `scene_debug` 视觉调试屏读取）。
//!
//! 旧即时模式顶点拼接缓存 `RowReuseCache` 已随即时模式后端一并剥离；
//! 增量行复用现由 `SceneGraph` 渲染器的内容寻址 `CacheNode`（`node_cache` / `CompiledRowCache`）承担。

use std::collections::HashMap;

use neomacs_display_protocol::glyph_matrix::{FrameDisplayState, RowDamage};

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

/// 保留的行复用统计计数结构体（兼容旧统计导出字段）。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RowReuseStats {
    pub rows_reused: u64,
    pub rows_reused_shifted: u64,
    pub rows_tessellated: u64,
}
