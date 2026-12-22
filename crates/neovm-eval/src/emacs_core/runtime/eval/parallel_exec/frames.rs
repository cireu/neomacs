//! The root vocabulary and the `nmjit` root sources of a parallel owner.
//!
//! [`RootGroup`] is the canonical E3 private-root roster
//! (`gc_pacing::trace_root_groups`) the native frame walk reports its values
//! under. [`NmjitRootSource`] is what the parallel-owner `nmjit` runner asks
//! of the owner engine (the serial VM's owner mode) at a native boundary, and
//! [`CarriedNmjitRoots`] adds the values the runner itself holds.
//!
//! The owned frame arena that also lived here (`FrameArena`, its frame,
//! handler, bind and slot records) belonged to the deleted VmExec engine;
//! the serial owner's frames are its `Context`.

use neovm_value::tagged::gc::{HeapIdentity, RendezvousError};
use neovm_value::tagged::transport::SharedRoot;
use neovm_value::value::Value;

/// The canonical E3 private-root groups (`gc_pacing::trace_root_groups`) an
/// owner's native frames report their values under. The names are exactly
/// that roster so the owner publication shares one vocabulary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[doc(hidden)]
pub enum RootGroup {
    VmFrames,
    EvalTemp,
    Bc,
    JitWindow,
    Handlers,
    Specpdl,
    Misc,
}

impl RootGroup {
    /// The complete roster, in `gc_pacing` order.
    #[doc(hidden)]
    pub const ALL: [Self; 7] = [
        Self::VmFrames,
        Self::EvalTemp,
        Self::Bc,
        Self::JitWindow,
        Self::Handlers,
        Self::Specpdl,
        Self::Misc,
    ];

    #[doc(hidden)]
    pub const fn name(self) -> &'static str {
        match self {
            Self::VmFrames => "vm_frames",
            Self::EvalTemp => "eval_temp",
            Self::Bc => "bc",
            Self::JitWindow => "jit_window",
            Self::Handlers => "handlers",
            Self::Specpdl => "specpdl",
            Self::Misc => "misc",
        }
    }
}

