//! 统一文本编码与度量元信息（`TextEncoding`、`TextMeta`）。
//!
//! 作为 `LispString`、`Rope`、`BufferTextStorage`、`BufferTextBytesSnapshot` 以及
//! 正则/布局引擎共享的单一事实来源，确保跨界 `buffer-substring` / `insert` 保留
//! 精确编码与已验证的 `char_len` / `all_ascii` 见证，避免重复全扫与编码错判。

use crate::emacs_char;

/// Emacs 文本的权威编码模式（空串与空 buffer 同样严格区分二者）。
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum TextEncoding {
    /// 单字节模式：每字节恰为 1 个字符（码值 `0..=255`），严禁按 UTF-8 解码。
    Unibyte = 0,
    /// 多字节模式：Emacs 内部扩展 UTF-8（含 `0xC0`/`0xC1` 编码的 raw 8-bit 字节）。
    Multibyte = 1,
}

impl TextEncoding {
    #[inline(always)]
    pub const fn from_multibyte(multibyte: bool) -> Self {
        if multibyte {
            Self::Multibyte
        } else {
            Self::Unibyte
        }
    }

    #[inline(always)]
    pub const fn is_multibyte(self) -> bool {
        matches!(self, Self::Multibyte)
    }

    #[inline(always)]
    pub const fn is_unibyte(self) -> bool {
        matches!(self, Self::Unibyte)
    }
}

static_assertions::assert_impl_all!(TextEncoding: Send, Sync, Copy);

/// 文本字节/字符度量与快路径见证。
///
/// 不变量：
/// - `encoding == TextEncoding::Unibyte || all_ascii` => `char_len == byte_len`（byte↔char 恒等映射）。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextMeta {
    pub encoding: TextEncoding,
    pub byte_len: usize,
    pub char_len: usize,
    pub all_ascii: bool,
}

impl TextMeta {
    /// 构造并验证已知度量的 `TextMeta`。
    #[inline]
    pub const fn new(
        encoding: TextEncoding,
        byte_len: usize,
        char_len: usize,
        all_ascii: bool,
    ) -> Self {
        debug_assert!(
            matches!(encoding, TextEncoding::Multibyte) || char_len == byte_len,
            "unibyte TextMeta must satisfy char_len == byte_len"
        );
        debug_assert!(
            !all_ascii || char_len == byte_len,
            "all_ascii TextMeta must satisfy char_len == byte_len"
        );
        Self {
            encoding,
            byte_len,
            char_len,
            all_ascii,
        }
    }

    /// 扫描字节切片计算精确的 `TextMeta`。
    #[inline]
    pub fn from_bytes(bytes: &[u8], encoding: TextEncoding) -> Self {
        let byte_len = bytes.len();
        let all_ascii = bytes.is_ascii();
        let char_len = match encoding {
            TextEncoding::Unibyte => byte_len,
            TextEncoding::Multibyte if all_ascii => byte_len,
            TextEncoding::Multibyte => emacs_char::chars_in_multibyte(bytes),
        };
        Self {
            encoding,
            byte_len,
            char_len,
            all_ascii,
        }
    }

    /// 单字节文本快捷构造。
    #[inline]
    pub fn unibyte(bytes: &[u8]) -> Self {
        Self::from_bytes(bytes, TextEncoding::Unibyte)
    }

    /// 多字节文本快捷构造。
    #[inline]
    pub fn multibyte(bytes: &[u8]) -> Self {
        Self::from_bytes(bytes, TextEncoding::Multibyte)
    }

    /// 是否满足每字符恰占 1 字节的恒等映射快路径。
    #[inline(always)]
    pub const fn is_one_byte_per_char(&self) -> bool {
        self.encoding.is_unibyte() || self.all_ascii || self.char_len == self.byte_len
    }
}

static_assertions::assert_impl_all!(TextMeta: Send, Sync, Copy);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_meta_tracks_encoding_and_ascii_fast_path() {
        let ascii_u = TextMeta::unibyte(b"hello");
        assert_eq!(ascii_u.encoding, TextEncoding::Unibyte);
        assert_eq!((ascii_u.byte_len, ascii_u.char_len), (5, 5));
        assert!(ascii_u.all_ascii);
        assert!(ascii_u.is_one_byte_per_char());

        let raw_u = TextMeta::unibyte(&[0xff, 0x80, b'a']);
        assert_eq!(raw_u.encoding, TextEncoding::Unibyte);
        assert_eq!((raw_u.byte_len, raw_u.char_len), (3, 3));
        assert!(!raw_u.all_ascii);
        assert!(raw_u.is_one_byte_per_char());

        let utf8_m = TextMeta::multibyte("a中文".as_bytes());
        assert_eq!(utf8_m.encoding, TextEncoding::Multibyte);
        assert_eq!((utf8_m.byte_len, utf8_m.char_len), (7, 3));
        assert!(!utf8_m.all_ascii);
        assert!(!utf8_m.is_one_byte_per_char());

        let empty_u = TextMeta::unibyte(b"");
        let empty_m = TextMeta::multibyte(b"");
        assert_ne!(empty_u.encoding, empty_m.encoding);
        assert!(empty_u.all_ascii && empty_m.all_ascii);
    }
}
