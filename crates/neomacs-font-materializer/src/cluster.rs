//! 字素簇（grapheme cluster）字体回退代表字符规则，供排版线程与渲染线程共享。

/// 判断 `ch` 是否为零宽组合连接符或变体选择符（GNU Emacs 在 `composition_it` 中将其并入当前字素簇）。
///
/// 覆盖 ZWJ/ZWNJ、变体选择符（含补充平面）以及旗帜细分标签序列字符；
/// 刻意排除双向控制符（LRM/RLM）、零宽空格（ZWSP/ZWNBSP）、行/段分隔符与 C1 控制符。
pub fn is_composition_joiner(ch: char) -> bool {
    matches!(
        ch as u32,
        0x200C | 0x200D            // ZERO WIDTH NON-JOINER / JOINER
            | 0xFE00..=0xFE0F      // variation selectors 1-16
            | 0xE0001              // language tag
            | 0xE0020..=0xE007F    // tag characters (tag sequences)
            | 0xE0100..=0xE01EF    // variation selectors supplement
    )
}

/// 决定整个字素簇走哪一款回退字体的代表字符。
///
/// 排版侧逐字符字体解析与渲染侧光栅化共用同一判定规则，保证双线程回退决策一致：
/// - 含 `U+FE0F`（Emoji 变体选择符）的簇请求整簇 Emoji 呈现（如按键帽序列 `数字 + U+FE0F + U+20E3`），
///   统一以典型彩色 Emoji（`U+1F600`）探测以命中彩色 Emoji 字体；
/// - 否则取首个承载字形的非 ASCII 字符（跳过不决定字体的零宽连接符与选择符）；
/// - 返回 `None` 表示纯 ASCII 簇，直接使用当前 Face 的主字体。
pub fn representative_char_for_cluster(text: &str) -> Option<char> {
    if text.contains('\u{FE0F}') {
        return Some('\u{1F600}');
    }
    text.chars()
        .find(|&ch| !ch.is_ascii() && !is_composition_joiner(ch))
}

#[cfg(test)]
mod tests {
    use super::{is_composition_joiner, representative_char_for_cluster};

    #[test]
    fn ascii_only_cluster_uses_primary_font() {
        assert_eq!(representative_char_for_cluster("abc"), None);
        assert!(is_composition_joiner('\u{200D}'));
        assert!(!is_composition_joiner('A'));
    }

    #[test]
    fn emoji_variation_selector_probes_canonical_emoji() {
        // 按键帽序列 "1\u{FE0F}\u{20E3}" 必须按 Emoji 探测而非按 ASCII '1' 选单色字体
        assert_eq!(
            representative_char_for_cluster("1\u{FE0F}\u{20E3}"),
            Some('\u{1F600}')
        );
    }

    #[test]
    fn non_ascii_cluster_skips_leading_joiners() {
        assert_eq!(
            representative_char_for_cluster("\u{200D}好a"),
            Some('好')
        );
    }
}
