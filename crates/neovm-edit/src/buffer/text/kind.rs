use num_enum::{IntoPrimitive, TryFromPrimitive};
use strum::{EnumIter, EnumString, IntoEnumIterator, IntoStaticStr};

#[repr(u8)]
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    EnumIter,
    EnumString,
    IntoPrimitive,
    IntoStaticStr,
    TryFromPrimitive,
)]
#[strum(serialize_all = "kebab-case")]
pub enum BufferTextBackendKind {
    GapBuffer = 0,
    PieceTree = 1,
    #[default]
    Rope = 2,
}

/// Buffer backend kind after rejecting unsupported public choices.
///
/// Keep this as a private wrapper instead of a second enum: Lisp-visible
/// symbol spelling and pdump tag values belong to `BufferTextBackendKind`,
/// while internal constructors require this validated type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
#[doc(hidden)]
pub struct ImplementedBufferTextBackendKind(BufferTextBackendKind);

impl BufferTextBackendKind {
    pub fn variants() -> impl Iterator<Item = Self> {
        Self::iter()
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn implemented_variants() -> impl Iterator<Item = Self> {
        Self::variants().filter(|kind| kind.is_implemented())
    }

    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn non_gap_implemented_variants() -> impl Iterator<Item = Self> {
        Self::implemented_variants().filter(|kind| !kind.is_gap_buffer())
    }

    pub fn symbol_name(self) -> &'static str {
        self.into()
    }

    pub(crate) const fn is_gap_buffer(self) -> bool {
        matches!(self, Self::GapBuffer)
    }

    pub(crate) fn is_implemented(self) -> bool {
        self.implemented().is_some()
    }

    #[doc(hidden)]
    pub fn implemented(self) -> Option<ImplementedBufferTextBackendKind> {
        // Neomacs 永久锁定 Chunked B+ Rope 为唯一生产文本后端，确保后台异步布局与 Process Filter
        // 并发写入始终满足 O(1) Arc CoW 不可变快照假设。
        match self {
            Self::Rope => Some(ImplementedBufferTextBackendKind::ROPE),
            Self::GapBuffer | Self::PieceTree => None,
        }
    }
}

impl ImplementedBufferTextBackendKind {
    pub const ROPE: Self = Self(BufferTextBackendKind::Rope);

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    pub(crate) fn variants() -> impl Iterator<Item = Self> {
        BufferTextBackendKind::implemented_variants().filter_map(BufferTextBackendKind::implemented)
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    pub(crate) fn non_gap_variants() -> impl Iterator<Item = Self> {
        Self::variants().filter(|kind| !kind.is_gap_buffer())
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    pub(crate) fn symbol_name(self) -> &'static str {
        self.0.symbol_name()
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    pub(crate) const fn is_gap_buffer(self) -> bool {
        self.0.is_gap_buffer()
    }

    #[doc(hidden)]
    pub fn public_kind(self) -> BufferTextBackendKind {
        self.0
    }
}

impl TryFrom<BufferTextBackendKind> for ImplementedBufferTextBackendKind {
    type Error = BufferTextBackendKind;

    fn try_from(kind: BufferTextBackendKind) -> Result<Self, Self::Error> {
        kind.implemented().ok_or(kind)
    }
}

impl From<ImplementedBufferTextBackendKind> for BufferTextBackendKind {
    fn from(kind: ImplementedBufferTextBackendKind) -> Self {
        kind.public_kind()
    }
}
