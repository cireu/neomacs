use neovm_value::text_meta::TextEncoding;

#[derive(Clone, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct BufferTextBytesSnapshot {
    bytes: Vec<u8>,
    encoding: TextEncoding,
}

impl BufferTextBytesSnapshot {
    #[doc(hidden)]
    pub const fn new(bytes: Vec<u8>, multibyte: bool) -> Self {
        Self {
            bytes,
            encoding: TextEncoding::from_multibyte(multibyte),
        }
    }

    #[doc(hidden)]
    pub const fn from_encoding(bytes: Vec<u8>, encoding: TextEncoding) -> Self {
        Self { bytes, encoding }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) const fn encoding(&self) -> TextEncoding {
        self.encoding
    }

    pub(crate) const fn is_multibyte(&self) -> bool {
        self.encoding.is_multibyte()
    }

    #[doc(hidden)]
    pub fn into_parts(self) -> (Vec<u8>, bool) {
        (self.bytes, self.encoding.is_multibyte())
    }
}
