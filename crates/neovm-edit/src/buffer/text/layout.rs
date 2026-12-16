//! GNU `gap-position` / `gap-size` 兼容状态（纯轻量 16 字节模拟，不依赖物理 Gap Buffer）。

use crate::buffer::position::{CharPos0, EmacsByteLen};

/// 对齐 GNU Emacs `GAP_BYTES_DFL`（`src/buffer.h:205`）。
pub(in crate::buffer) const GAP_BYTES_DFL: usize = 2000;

/// 对齐 GNU Emacs `GAP_BYTES_MIN`（`src/buffer.h`）。
pub(in crate::buffer) const GAP_BYTES_MIN: usize = 20;

#[cfg(not(any(test, feature = "test-support")))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::buffer) struct GapCompatState {
    pos: CharPos0,
    byte_len: EmacsByteLen,
}
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GapCompatState {
    pos: CharPos0,
    byte_len: EmacsByteLen,
}

impl GapCompatState {
    pub(in crate::buffer) const fn new(pos: CharPos0, byte_len: EmacsByteLen) -> Self {
        Self { pos, byte_len }
    }

    pub(in crate::buffer) const fn pos(self) -> CharPos0 {
        self.pos
    }

    pub(in crate::buffer) const fn byte_len(self) -> EmacsByteLen {
        self.byte_len
    }

    pub(in crate::buffer) fn lisp_position(self) -> i64 {
        self.pos.to_lisp().as_i64()
    }

    pub(in crate::buffer) fn lisp_size(self) -> i64 {
        self.byte_len.get() as i64
    }

    pub(in crate::buffer) const fn with_pos(self, pos: CharPos0) -> Self {
        Self {
            pos,
            byte_len: self.byte_len,
        }
    }

    pub(in crate::buffer) const fn with_byte_len(self, byte_len: EmacsByteLen) -> Self {
        Self {
            pos: self.pos,
            byte_len,
        }
    }
}
