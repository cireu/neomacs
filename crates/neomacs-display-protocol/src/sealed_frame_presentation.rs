//! Immutable publication boundary for a completed display presentation.
//!
//! Layout builders use [`FrameDisplayState`] while a frame is speculative.
//! GUI and TTY adapters accept this wrapper instead, which proves the frame's
//! revision, placement, window regions, and hit index were validated together
//! and prevents downstream mutation after publication.

use std::ops::Deref;
use std::sync::Arc;

use crate::scene_ir::FrameScene;
use crate::{
    DisplayFrameId, FrameDisplayState, FrameGlyphBuffer, PresentationId, PresentedHitError,
    RetainedImageSet,
};

#[derive(Clone, Debug)]
pub struct SealedFramePresentation {
    presentation: PresentationId,
    state: FrameDisplayState,
    /// 新一代直出 Scene IR 引擎预构建的不可变 [`FrameScene`]；
    /// 存在时渲染准备线程直接零拷贝透传给 GPU，彻底跳过 `GlyphMatrix` 与 `to_scene()` 翻译。
    prebuilt_scene: Option<Arc<FrameScene>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SealFramePresentationError {
    MissingRevision,
    StaleFramePlacement {
        frame: DisplayFrameId,
        expected: PresentationId,
        available: PresentationId,
    },
    Spatial(PresentedHitError),
    /// A presented window carried the `0` placeholder as its identity.
    ///
    /// Zero means "no window" across the display engine, and presentation
    /// continuity keys on window identity: admitting it would let two unrelated
    /// entries pair as the same window and be animated as one thing that moved.
    PlaceholderWindowIdentity {
        index: usize,
    },
}

impl From<PresentedHitError> for SealFramePresentationError {
    fn from(error: PresentedHitError) -> Self {
        Self::Spatial(error)
    }
}

impl SealedFramePresentation {
    pub fn seal(state: FrameDisplayState) -> Result<Self, SealFramePresentationError> {
        Self::seal_inner(state, None)
    }

    /// 封存由新一代 Scene IR 引擎直出的帧呈现（元数据壳 + 预构建不可变 `Arc<FrameScene>`）。
    pub fn seal_with_scene(
        state: FrameDisplayState,
        scene: Arc<FrameScene>,
    ) -> Result<Self, SealFramePresentationError> {
        Self::seal_inner(state, Some(scene))
    }

    fn seal_inner(
        state: FrameDisplayState,
        prebuilt_scene: Option<Arc<FrameScene>>,
    ) -> Result<Self, SealFramePresentationError> {
        let presentation = state.presentation_id;
        if presentation == PresentationId::default() {
            return Err(SealFramePresentationError::MissingRevision);
        }
        let placement = state.frame_placement;
        if placement.presentation() != presentation {
            return Err(SealFramePresentationError::StaleFramePlacement {
                frame: placement.frame(),
                expected: presentation,
                available: placement.presentation(),
            });
        }
        if let Some(index) = state
            .window_infos
            .iter()
            .position(|info| info.window_id == crate::types::DisplayWindowId::default())
        {
            return Err(SealFramePresentationError::PlaceholderWindowIdentity { index });
        }
        state.validate_spatial_projections()?;
        Ok(Self {
            presentation,
            state,
            prebuilt_scene,
        })
    }

    /// 获取直出 Scene IR 引擎预构建的不可变 [`FrameScene`]（若存在）。
    #[must_use]
    pub fn prebuilt_scene(&self) -> Option<&Arc<FrameScene>> {
        self.prebuilt_scene.as_ref()
    }

    #[must_use]
    pub const fn presentation(&self) -> PresentationId {
        self.presentation
    }

    #[must_use]
    pub const fn state(&self) -> &FrameDisplayState {
        &self.state
    }

    #[must_use]
    pub fn into_state(self) -> FrameDisplayState {
        self.state
    }

    #[must_use]
    pub fn materialize(&self) -> FrameGlyphBuffer {
        self.state.materialize()
    }

    /// Image identities pinned by this queued presentation.
    #[must_use]
    pub fn referenced_images(&self) -> RetainedImageSet {
        self.state.referenced_images()
    }
}

impl Deref for SealedFramePresentation {
    type Target = FrameDisplayState;

    fn deref(&self) -> &Self::Target {
        self.state()
    }
}

#[cfg(test)]
#[path = "sealed_frame_presentation/tests/sealed_frame_presentation_test.rs"]
mod tests;
