//! Regex engine and search primitives for the Elisp VM.
//!
//! Uses a direct translation of GNU Emacs's `regex-emacs.c` as the backend.
//! All pattern compilation, matching, and searching goes through the
//! `regex_emacs` module, ensuring 100% semantic compatibility with GNU.
//! Any pattern originating from Lisp must enter through this module; the
//! separately named `native-regex` dependency is reserved for patterns defined
//! entirely by Rust implementation code.
//!
//! # Audit-tracked boundaries vs GNU
//!
//! The audit at `drafts/regex-search-audit.md` tracks divergences
//! from GNU `src/search.c`. Audit findings 1, 2, 3, 4, 7, 8, 9, 10,
//! 11, 12, 14, 16, and 20 have been addressed. The remaining
//! intentionally-deferred items are:
//!
//! - **#5** (translate table byte-only) — full Unicode case-canon
//!   table refactor; covered by a doc comment in `regex_compile`.
//! - **#13** (replace-match multibyte/unibyte) — still routed
//!   through a storage-string compatibility seam instead of a
//!   direct GNU-style byte conversion loop; documented inline.
//! - **#15** (cache key narrow) — extra cache axes (syntax table
//!   identity, multibyte flag) are placeholders for features
//!   neomacs does not have yet; documented inline.
//! - **#17** (gap-aware `re_match_2`) — perf, not correctness.
//!   Each search currently materializes the buffer text via
//!   `Buffer::buffer_substring_range(Buffer::accessible_emacs_byte_range())`
//!   instead of walking across the gap boundary. GNU `regex-emacs.c:re_match_2` would save
//!   a buffer-sized allocation per search. Audit Phase D Task 4.1.
//! - **#18** (boyer_moore literal search) — perf, not correctness.
//!   `literal_find` uses naive `str::find` instead of GNU's
//!   Boyer-Moore-with-skip-table from `src/search.c:1761+`. Audit
//!   Phase D Task 4.2.
//! - **#19** (internal C helpers) — `save_search_regs`,
//!   `update_search_regs`, `freeze_pattern` / `unfreeze_pattern`,
//!   `find_newline1`, and `wordify` are GNU-internal helpers used
//!   on the `running_asynch_code` path and during async-signal
//!   handling. neomacs does not run user signal handlers in C
//!   code or expose `running_asynch_code`, so these helpers have
//!   no consumers. `wordify` (`\bword\b` from a literal word) is
//!   already implemented in elisp via the `wordify` function
//!   defined in `subr.el`.

use neovm_value::tagged::SymbolMode;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

#[doc(hidden)]
pub use super::regex_emacs::RegexQuitControl;
use crate::emacs_core::casefiddle::apply_replace_match_case;
use crate::emacs_core::regex_emacs::{
    self, BufferSyntaxLookup, CaseTranslation, CompiledPattern, DefaultSyntaxLookup,
    MatchRegisters, SyntaxCacheKey, SyntaxLookup,
};
use neovm_edit::buffer::{
    Buffer, BufferId, CharPos0, CharRange, EmacsBytePos, EmacsByteRange, LispCharPos1,
};
use neovm_value::heap_types::{GnuStringCharPos, LispString};

#[doc(hidden)]
pub const REPLACE_MATCH_SUBEXP_MISSING: &str = "replace-match subexpression does not exist";
#[cfg(not(any(test, feature = "test-support")))]
const GNU_SEARCH_REGS_BASE_CAPACITY: usize = 7;
#[cfg(any(test, feature = "test-support"))]
pub const GNU_SEARCH_REGS_BASE_CAPACITY: usize = 7;
// Compiled-pattern LRU caches. GNU's `regexp_cache` (search.c) holds 20 entries
// and that suffices there because GNU compiles a pattern into a cheap 256-byte
// fastmap. neomacs compiles into a `regex_automata` Teddy prefilter, which is far
// more expensive to build, so an eviction re-pays a much higher cost. font-lock
// searches with *every* regexp in `font-lock-keywords` per fontified region — a
// typical major mode has well over 20 — so a 20-entry cache thrashes and rebuilds
// prefilters on every redisplay. Size these to comfortably hold a few modes'
// worth of keyword patterns; the lookup is a short linear scan of small byte
// slices, negligible next to a single prefilter rebuild. Each cache has its own
// constant so they can be tuned independently.
const SEARCH_PATTERN_CACHE_SIZE: usize = 128;
const LISP_REGEX_PATTERN_CACHE_SIZE: usize = 128;
// GNU's `\=` assertion compares against the current buffer's PT_BYTE even
// during `string-match` (`regex-emacs.c:5201`). A standalone string has no
// matching buffer byte address, so pass an unreachable point to the translated
// matcher instead of treating the START argument as point.
#[cfg(not(any(test, feature = "test-support")))]
const STRING_MATCH_AT_DOT_UNREACHABLE: usize = usize::MAX;
#[cfg(any(test, feature = "test-support"))]
pub const STRING_MATCH_AT_DOT_UNREACHABLE: usize = usize::MAX;

/// Failure while applying a Lisp-visible regexp as a boolean predicate.
///
/// Keeping this error at the Emacs-regexp boundary prevents callers from
/// exposing errors from an implementation-specific native regexp dialect.
#[derive(Clone, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum EmacsRegexpError {
    Compile(String),
    MatcherOverflow,
}

impl std::fmt::Display for EmacsRegexpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(message) => f.write_str(message),
            Self::MatcherOverflow => f.write_str(regex_emacs::MATCHER_OVERFLOW_MESSAGE),
        }
    }
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
fn buffer_syntax_lookup(buf: &Buffer) -> BufferSyntaxLookup {
    buffer_syntax_lookup_with_word_boundary(
        buf,
        crate::emacs_core::regex_emacs::WordBoundaryLookup::default(),
    )
}

fn buffer_syntax_lookup_with_word_boundary(
    buf: &Buffer,
    word_boundary: crate::emacs_core::regex_emacs::WordBoundaryLookup,
) -> BufferSyntaxLookup {
    let category_table = crate::emacs_core::category::active_category_table_for_buffer(Some(buf))
        .ok()
        .filter(|table| !table.is_nil());
    BufferSyntaxLookup {
        syntax_table: crate::emacs_core::syntax::SyntaxTable::for_buffer(buf),
        category_table,
        word_boundary,
    }
}

/// Position-aware syntax lookup for regexp matching over an accessible buffer.
///
/// `BufferSyntaxLookup` itself remains position-independent: it is the base
/// table both objects share, since GNU's `RE_SETUP_SYNTAX_TABLE_FOR_OBJECT`
/// calls `SETUP_BUFFER_SYNTAX_TABLE` whatever the object is. This wrapper adds
/// the buffer's own positional properties; [`StringRegexpSyntaxLookup`] adds a
/// searched string's.
struct BufferRegexpSyntaxLookup<'a> {
    base: BufferSyntaxLookup,
    buffer: &'a Buffer,
    input_start: EmacsBytePos,
    /// One property-run cache for the whole match. GNU arms the same `gl_state`
    /// runs for a regexp over a buffer (`RE_SETUP_SYNTAX_TABLE_FOR_OBJECT`,
    /// src/syntax.c:277); without it every `\s` test did a fresh interval
    /// lookup and a byte->char conversion.
    property_lookup: crate::emacs_core::syntax::SyntaxPropByteRun<'a>,
    /// The lazy `syntax-propertize` frontier, when the caller propertizes on
    /// demand (see [`PropertizeFrontier`]).
    frontier: Option<PropertizeFrontier<'a>>,
}

/// GNU propertizes lazily: `UPDATE_SYNTAX_TABLE_FORWARD` inside the matcher's
/// syntax-reading ops calls `parse_sexp_propertize` the moment a read reaches
/// `syntax-propertize--done`. The Rust matcher cannot re-enter Lisp mid-match,
/// so a buffer lookup armed with a frontier instead RECORDS the first positional
/// syntax read at or past it; the builtin then propertizes that far and re-runs
/// the match. Only syntax-reading ops consult this (exactly the ops GNU's macro
/// guards), so a pattern that never reads syntax past the frontier never
/// propertizes — the `\s<\s<\s<` of `lisp-indent-line` reads three chars,
/// not the buffer tail.
#[derive(Clone, Copy)]
#[doc(hidden)]
pub struct PropertizeFrontier<'a> {
    /// First absolute buffer byte that is NOT yet propertized.
    pub(crate) byte: EmacsBytePos,
    /// Lowest byte at/after `byte` the matcher read syntax for, if any.
    pub(crate) crossed: &'a std::cell::Cell<Option<EmacsBytePos>>,
}

impl PropertizeFrontier<'_> {
    #[inline]
    fn note_read(&self, abs: EmacsBytePos) {
        if abs >= self.byte && self.crossed.get().is_none_or(|seen| abs < seen) {
            self.crossed.set(Some(abs));
        }
    }
}

impl SyntaxLookup for BufferRegexpSyntaxLookup<'_> {
    fn symbol_mode(&self) -> SymbolMode {
        self.base.symbol_mode()
    }

    fn emacs_char_syntax(
        &self,
        c: neovm_value::emacs_char::EmacsChar,
    ) -> crate::emacs_core::syntax::SyntaxClass {
        self.base.emacs_char_syntax(c)
    }

    fn emacs_char_syntax_at(
        &self,
        c: neovm_value::emacs_char::EmacsChar,
        input_pos: usize,
    ) -> crate::emacs_core::syntax::SyntaxClass {
        let abs = EmacsBytePos::new(self.input_start.get().saturating_add(input_pos));
        if let Some(frontier) = self.frontier {
            frontier.note_read(abs);
        }
        crate::emacs_core::syntax::regexp_syntax_class_for_emacs_char_at_buffer_byte(
            self.buffer,
            &self.base.syntax_table,
            c,
            abs,
            &self.property_lookup,
            self.symbol_mode(),
        )
    }

    fn emacs_word_boundary_between(
        &self,
        c1: neovm_value::emacs_char::EmacsChar,
        c2: neovm_value::emacs_char::EmacsChar,
    ) -> bool {
        self.base.emacs_word_boundary_between(c1, c2)
    }

    fn char_syntax(&self, c: char) -> crate::emacs_core::syntax::SyntaxClass {
        self.base.char_syntax(c)
    }

    fn char_syntax_at(&self, c: char, input_pos: usize) -> crate::emacs_core::syntax::SyntaxClass {
        let abs = EmacsBytePos::new(self.input_start.get().saturating_add(input_pos));
        if let Some(frontier) = &self.frontier {
            frontier.note_read(abs);
        }
        crate::emacs_core::syntax::regexp_syntax_class_at_emacs_byte_with_symbols(
            self.buffer,
            &self.base.syntax_table,
            c,
            abs,
            &self.property_lookup,
            self.symbol_mode(),
        )
    }

    fn char_has_category(&self, c: char, cat: u8) -> bool {
        self.base.char_has_category(c, cat)
    }

    fn word_boundary_between(&self, c1: char, c2: char) -> bool {
        self.base.word_boundary_between(c1, c2)
    }

    fn cache_key(&self) -> SyntaxCacheKey {
        self.base.cache_key()
    }

    fn class_cache_key(&self) -> Option<regex_emacs::LookupClassKey> {
        self.base.class_cache_key()
    }

    fn position_dependent(&self) -> bool {
        self.property_lookup.honors_properties()
    }

    fn plain_syntax_until(&self, pos: usize) -> usize {
        if !self.property_lookup.honors_properties() {
            return usize::MAX;
        }
        let origin = self.input_start.get();
        let abs = EmacsBytePos::new(origin.saturating_add(pos));
        self.property_lookup
            .property_free_until(self.buffer, abs)
            .saturating_sub(origin)
    }

    fn syntax_read_limit(&self) -> usize {
        self.frontier.map_or(usize::MAX, |frontier| {
            frontier.byte.get().saturating_sub(self.input_start.get())
        })
    }
}

/// Position-aware syntax lookup for a regexp over a searched STRING.
///
/// GNU sets up syntax state for the object being searched, not only for buffers
/// (`RE_SETUP_SYNTAX_TABLE_FOR_OBJECT`, src/syntax.c:277, armed from
/// `re_match_object` in src/search.c), so `string-match` over a propertized
/// string honours that string's own `syntax-table` property exactly as a buffer
/// search honours the buffer's. The base table still comes from the current
/// buffer, and so does the `parse-sexp-lookup-properties` gate that decided
/// whether `syntax_properties` is a resolver at all.
///
/// The matcher's `input_pos` is already a byte offset from the string's first
/// byte -- the string path passes the whole string to `re_search` -- so no
/// origin shift is needed here, unlike the buffer wrapper above.
pub(crate) struct StringRegexpSyntaxLookup<'a> {
    base: BufferSyntaxLookup,
    property_lookup: crate::emacs_core::syntax::StringSyntaxPropByteRun<'a>,
}

/// Run one matcher with GNU's string-object syntax setup (syntax.c:277–311).
///
/// Keeping each adapter local avoids returning a property-sized enum for an
/// ordinary table lookup. The higher-ranked callback borrow cannot escape in R.
/// The callback may run matcher/compile work only: it must not run Lisp or
/// publish match data before this helper has rejected the first deferred error.
/// Supplied-count state and property resolution keep their existing ownership.
#[inline]
#[doc(hidden)]
pub fn with_string_syntax_lookup<'a, R>(
    base: Option<BufferSyntaxLookup>,
    source: crate::emacs_core::syntax::StringSyntaxPositionSource<'a>,
    syntax_properties: crate::emacs_core::syntax::SyntaxProperties<'a>,
    with_lookup: impl for<'scan> FnOnce(&'scan dyn SyntaxLookup) -> R,
) -> Result<R, crate::emacs_core::syntax::StringSyntaxPositionError> {
    let Some(base) = base else {
        return Ok(with_lookup(&DefaultSyntaxLookup));
    };
    match syntax_properties {
        crate::emacs_core::syntax::SyntaxProperties::Ignore
        | crate::emacs_core::syntax::SyntaxProperties::PositionedIgnore => {
            // GNU syntax.h:154–167 skips object coordinates when properties are ignored.
            return Ok(with_lookup(&base));
        }
        crate::emacs_core::syntax::SyntaxProperties::Honor(_)
        | crate::emacs_core::syntax::SyntaxProperties::PositionedHonor(_) => {}
    }
    let string = source.string();
    let intervals = source.intervals();
    let supplied_nonidentity = string.character_count_kind()
        == neovm_value::heap_types::StringCharacterCountKind::Supplied
        && string.is_multibyte()
        && string.schars() != string.sbytes();
    if intervals.is_empty() && !supplied_nonidentity {
        return Ok(with_lookup(&base));
    }
    with_string_property_syntax_lookup(
        base,
        source,
        syntax_properties,
        intervals.as_table(),
        with_lookup,
    )
}

/// Keep property-sized scan state off ordinary string matcher frames.
///
/// Threading: the existing adapter and callback remain mutator-local borrows.
/// Its first deferred position error still precedes match-data publication.
#[cold]
#[inline(never)]
fn with_string_property_syntax_lookup<'a, R>(
    base: BufferSyntaxLookup,
    source: crate::emacs_core::syntax::StringSyntaxPositionSource<'a>,
    syntax_properties: crate::emacs_core::syntax::SyntaxProperties<'a>,
    intervals: Option<&'a neovm_edit::buffer::TextPropertyTable>,
    with_lookup: impl for<'scan> FnOnce(&'scan dyn SyntaxLookup) -> R,
) -> Result<R, crate::emacs_core::syntax::StringSyntaxPositionError> {
    let lookup = StringRegexpSyntaxLookup {
        property_lookup: crate::emacs_core::syntax::StringSyntaxPropByteRun::for_source(
            syntax_properties,
            source,
            intervals,
        ),
        base,
    };
    let result = with_lookup(&lookup);
    // GNU signals during syntax lookup, even when matching ultimately fails.
    // Preserve that error before returning a successful or failed match result.
    match lookup.property_lookup.position_error() {
        Some(error) => Err(error),
        None => Ok(result),
    }
}

impl SyntaxLookup for StringRegexpSyntaxLookup<'_> {
    fn symbol_mode(&self) -> SymbolMode {
        self.base.symbol_mode()
    }

    fn boundary_syntax_mode(&self) -> regex_emacs::BoundarySyntaxMode {
        self.property_lookup.boundary_syntax_mode()
    }

    fn emacs_char_syntax(
        &self,
        c: neovm_value::emacs_char::EmacsChar,
    ) -> crate::emacs_core::syntax::SyntaxClass {
        self.base.emacs_char_syntax(c)
    }

    fn emacs_char_syntax_at(
        &self,
        c: neovm_value::emacs_char::EmacsChar,
        input_pos: usize,
    ) -> crate::emacs_core::syntax::SyntaxClass {
        crate::emacs_core::syntax::regexp_syntax_class_for_emacs_char_at_string_byte(
            &self.base.syntax_table,
            c,
            input_pos,
            &self.property_lookup,
            self.symbol_mode(),
        )
    }

    fn emacs_word_boundary_between(
        &self,
        c1: neovm_value::emacs_char::EmacsChar,
        c2: neovm_value::emacs_char::EmacsChar,
    ) -> bool {
        self.base.emacs_word_boundary_between(c1, c2)
    }

    fn boundary_syntax_at(
        &self,
        request: crate::emacs_core::regex_emacs::BoundarySyntaxRequest,
    ) -> crate::emacs_core::regex_emacs::BoundarySyntaxClasses {
        self.property_lookup.boundary_syntax(
            &self.base.syntax_table,
            request,
            self.base.symbol_mode(),
            || request.physical_lookup(self),
        )
    }

    fn char_syntax(&self, c: char) -> crate::emacs_core::syntax::SyntaxClass {
        self.base.char_syntax(c)
    }

    fn char_syntax_at(&self, c: char, input_pos: usize) -> crate::emacs_core::syntax::SyntaxClass {
        crate::emacs_core::syntax::regexp_syntax_class_at_string_byte_with_symbols(
            &self.base.syntax_table,
            c,
            input_pos,
            &self.property_lookup,
            self.symbol_mode(),
        )
    }

    fn char_has_category(&self, c: char, cat: u8) -> bool {
        self.base.char_has_category(c, cat)
    }

    fn word_boundary_between(&self, c1: char, c2: char) -> bool {
        self.base.word_boundary_between(c1, c2)
    }

    fn cache_key(&self) -> SyntaxCacheKey {
        self.base.cache_key()
    }

    fn class_cache_key(&self) -> Option<regex_emacs::LookupClassKey> {
        self.base.class_cache_key()
    }

    fn plain_syntax_until(&self, pos: usize) -> usize {
        self.property_lookup.property_free_until(pos)
    }
}

fn buffer_regexp_syntax_lookup<'a>(
    buf: &'a Buffer,
    input_start: EmacsBytePos,
    context: BufferRegexpMatchContext<'a>,
) -> BufferRegexpSyntaxLookup<'a> {
    BufferRegexpSyntaxLookup {
        base: buffer_syntax_lookup_with_word_boundary(buf, context.word_boundary),
        buffer: buf,
        input_start,
        property_lookup: crate::emacs_core::syntax::SyntaxPropByteRun::new(
            context.syntax_properties,
        ),
        frontier: context.frontier,
    }
}

/// Convert GNU engine registers into private zero-based Emacs-byte ranges.
///
/// This type cannot be stored in evaluator state.  Buffer and string search
/// paths must publish it into source-specific character coordinates first.
fn engine_match_data_from_registers(regs: &MatchRegisters, offset: usize) -> EngineMatchData {
    // Build the byte-range groups directly: routing through
    // `EngineMatchData::new` would re-map the whole Vec a second time, per
    // match, on the hottest search path.
    let num_groups = regs.num_regs();
    let mut groups =
        smallvec::SmallVec::<[Option<EmacsByteRange>; GNU_SEARCH_REGS_BASE_CAPACITY]>::new();
    groups.reserve(gnu_search_regs_capacity(num_groups));
    for i in 0..num_groups {
        if regs.start[i] >= 0 && regs.end[i] >= 0 {
            groups.push(Some(
                MatchGroup::new(
                    regs.start[i] as usize + offset,
                    regs.end[i] as usize + offset,
                )
                .emacs_byte_range(),
            ));
        } else {
            groups.push(None);
        }
    }
    groups.resize(gnu_search_regs_capacity(groups.len()), None);
    EngineMatchData { groups }
}

fn buffer_engine_match_data_from_registers(
    regs: &MatchRegisters,
    base_emacs_byte: usize,
) -> EngineMatchData {
    engine_match_data_from_registers(regs, base_emacs_byte)
}

fn gnu_search_regs_capacity(required: usize) -> usize {
    if required <= GNU_SEARCH_REGS_BASE_CAPACITY {
        GNU_SEARCH_REGS_BASE_CAPACITY
    } else {
        required.max(GNU_SEARCH_REGS_BASE_CAPACITY + (GNU_SEARCH_REGS_BASE_CAPACITY >> 1))
    }
}

/// Inline-capacity group storage sized to GNU's base `search_regs`
/// allocation: patterns with <= 7 groups (the overwhelming majority,
/// and every literal search) publish match data with ZERO heap
/// allocations. GNU reuses a global `search_regs` and never allocates
/// per match; two mallocs per match showed up on single-char
/// literal-search sweeps.
pub(crate) type MatchGroupVec =
    smallvec::SmallVec<[Option<MatchGroup>; GNU_SEARCH_REGS_BASE_CAPACITY]>;

fn extend_to_gnu_search_regs_capacity(groups: &mut MatchGroupVec) {
    groups.resize(gnu_search_regs_capacity(groups.len()), None);
}

fn gnu_single_group_vec(group: Option<MatchGroup>) -> MatchGroupVec {
    let mut groups = MatchGroupVec::new();
    groups.push(group);
    extend_to_gnu_search_regs_capacity(&mut groups);
    groups
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
#[derive(Clone)]
enum CompiledSearchPattern {
    /// GNU-translated engine (primary path for all patterns).
    Emacs(Rc<CompiledPattern>),
    /// Simple literal search. Holds the literal as Emacs internal-encoding bytes
    /// (issue #131: no storage round-trip).
    Literal(Vec<u8>),
}

/// Whether matching a compiled regexp depends on the current buffer's syntax.
///
/// Keep this as a semantic enum instead of leaking `CompiledPattern::uses_syntax`
/// to evaluator code.  A buffer-syntax-dependent pattern may need to call Lisp
/// to prepare `syntax-table` text properties before the matcher takes an
/// immutable buffer borrow; an independent pattern must not trigger that
/// observable work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumIs)]
#[doc(hidden)]
pub enum BufferRegexpSyntaxDependency {
    SyntaxIndependent,
    BufferSyntaxDependent,
}

/// Whether a buffer regexp may read positional `syntax-table` properties.
///
/// A semantic enum keeps this evaluator decision distinct from regexp syntax
/// dependency and prevents boolean argument swaps at the search/matcher seam.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumIs)]
#[doc(hidden)]
pub enum BufferRegexpSyntaxProperties {
    Ignore,
    Honor,
}

/// Match-time Lisp state consulted by a regexp over buffer text.
///
/// This state is deliberately separate from the compiled pattern: GNU reads
/// both positional syntax properties and word-boundary tables when matching,
/// so cached bytecode must remain reusable when either one changes.
///
/// The syntax properties are a resolver snapshot, not a flag: the matcher reads
/// each character's `syntax-table` property through the same GNU `textget`
/// fallbacks the sexp scanner and `get-char-property` use. It is taken AFTER
/// [`prepare_current_buffer_regexp_syntax_to`] has run `syntax-propertize`,
/// which is the last Lisp to run before the match.
#[derive(Clone, Copy)]
#[doc(hidden)]
pub struct BufferRegexpMatchContext<'a> {
    syntax_properties: crate::emacs_core::syntax::SyntaxProperties<'a>,
    word_boundary: crate::emacs_core::regex_emacs::WordBoundaryLookup,
    frontier: Option<PropertizeFrontier<'a>>,
}

impl<'a> BufferRegexpMatchContext<'a> {
    #[doc(hidden)]
    pub fn new(
        syntax_properties: crate::emacs_core::syntax::SyntaxProperties<'a>,
        word_boundary: crate::emacs_core::regex_emacs::WordBoundaryLookup,
    ) -> Self {
        Self {
            syntax_properties,
            word_boundary,
            frontier: None,
        }
    }

    /// Arm the lazy-propertize frontier (see [`PropertizeFrontier`]).
    #[doc(hidden)]
    pub fn with_frontier(mut self, frontier: PropertizeFrontier<'a>) -> Self {
        self.frontier = Some(frontier);
        self
    }
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
/// Entry of [`SEARCH_PATTERN_CACHE`]:
/// `(posix, case_fold, pattern_multibyte, pattern_bytes, syntax_key, compiled)`.
type SearchPatternCacheEntry = (
    bool,
    bool,
    bool,
    Vec<u8>,
    Option<SyntaxCacheKey>,
    CompiledSearchPattern,
);

/// Packed request identity keeps symbol policy in the existing target byte.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
struct RegexTargetKey(u8);

impl RegexTargetKey {
    fn new(multibyte: bool, mode: SymbolMode) -> Self {
        Self((multibyte as u8) | (((mode == SymbolMode::Positioned) as u8) << 1))
    }
}

const _: () = assert!(std::mem::size_of::<RegexTargetKey>() == std::mem::size_of::<bool>());

#[cfg(not(any(test, feature = "test-support")))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
/// Entry of [`LISP_REGEX_PATTERN_CACHE`]; target_key includes symbol policy.
struct LispRegexPatternCacheEntry {
    posix: bool,
    case_fold: bool,
    translation_key: Option<usize>,
    pattern_multibyte: bool,
    target_key: RegexTargetKey,
    pattern: Vec<u8>,
    syntax_key: Option<SyntaxCacheKey>,
    compiled: Rc<CompiledPattern>,
}
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
/// Entry of [`LISP_REGEX_PATTERN_CACHE`]; target_key includes symbol policy.
pub struct LispRegexPatternCacheEntry {
    posix: bool,
    case_fold: bool,
    translation_key: Option<usize>,
    pattern_multibyte: bool,
    target_key: RegexTargetKey,
    pattern: Vec<u8>,
    syntax_key: Option<SyntaxCacheKey>,
    pub(crate) compiled: Rc<CompiledPattern>,
}

// Gate the exact entry footprint against its prior shape in the core build.
#[cfg(test)]
const _: () = {
    #[allow(dead_code)]
    struct BeforeTypedTargetKey {
        posix: bool,
        case_fold: bool,
        translation_key: Option<usize>,
        pattern_multibyte: bool,
        target_multibyte: bool,
        pattern: Vec<u8>,
        syntax_key: Option<SyntaxCacheKey>,
        compiled: Rc<CompiledPattern>,
    }
    assert!(
        std::mem::size_of::<LispRegexPatternCacheEntry>()
            == std::mem::size_of::<BeforeTypedTargetKey>()
    );
};

/// Does a cached entry compiled under `stored` serve a request running
/// under `current`?
///
/// Mirrors GNU `compile_pattern`'s probe (search.c:222-224):
/// `EQ (cp->syntax_table, Qt) || EQ (cp->syntax_table, BVAR
/// (current_buffer, syntax_table))` — `None` is GNU's `Qt`
/// (table-independent pattern), and the epoch inside
/// [`SyntaxCacheKey::Table`] stands in for GNU's `clear_regexp_cache`
/// on `modify-syntax-entry`.
fn syntax_key_matches(stored: Option<SyntaxCacheKey>, current: SyntaxCacheKey) -> bool {
    match stored {
        None => true,
        Some(key) => key == current,
    }
}

thread_local! {
    // GNU `src/search.c:61` (`searchbuf_head`) uses a `regexp_cache`
    // record keyed on:
    //
    //   - the pattern Lisp string,
    //   - the buffer's syntax table for `used_syntax` patterns (the
    //     `[[:word:]]` / `[[:space:]]` classes bake table content into
    //     the compiled artifacts — for neomacs, into the fastmap),
    //   - the `whitespace-regexp` transform flag,
    //   - the `posix` flag,
    //   - the `multibyte` flag,
    //   - the translate table identity.
    //
    // Neomacs tracks (posix, case_fold[/translate identity], pattern
    // multibyteness, pattern bytes, syntax-table key). Remaining
    // intentional gaps vs GNU:
    //
    //   - We don't expose `whitespace-regexp`.
    //   - `charset_unibyte` has no neomacs analog (UTF-8 internal).
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    static SEARCH_PATTERN_CACHE: RefCell<Vec<SearchPatternCacheEntry>> =
        const { RefCell::new(Vec::new()) };

    // Boxed so the move-to-front on a hit (GNU `compile_pattern` relinks a
    // list pointer) rotates 8-byte pointers, not ~80-byte entries; the hot
    // ~20 font-lock patterns then stay in the first slots and a scan is short.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    #[allow(clippy::vec_box)] // boxed for the cheap MRU rotation above, not for heap placement
    static LISP_REGEX_PATTERN_CACHE: RefCell<Vec<Box<LispRegexPatternCacheEntry>>> =
        const { RefCell::new(Vec::new()) };
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    static LITERAL_TRT_CACHE: RefCell<Option<(usize, Rc<CaseTranslation>)>> =
        const { RefCell::new(None) };
    /// 4-slot 折叠字面量预编译计划缓存：不持有任何 GC `Value`，以
    /// `(table_bits, write_tick, symbol_mode, multibyte, literal)` 为键，
    /// 消除高频循环 `while (search-forward ...)` 的重复建表与锚点枚举开销。
    static FOLD_LITERAL_PLAN_CACHE: RefCell<Vec<FoldLiteralPlanCacheEntry>> =
        const { RefCell::new(Vec::new()) };
    // Activation establishes cache ownership once, outside every search lookup.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    static REGEX_CACHE_HEAP: Cell<usize> = const { Cell::new(0) };
    // Last collection whose root enumeration included this thread's cache,
    // or the completed count at which an empty cache was activated.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    static REGEX_CACHE_COLLECTION_EPOCH: Cell<Option<usize>> = const { Cell::new(None) };
}

#[doc(hidden)]
pub mod retirement;

pub(crate) fn clear_regex_caches() {
    SEARCH_PATTERN_CACHE.with(|cache| cache.borrow_mut().clear());
    LISP_REGEX_PATTERN_CACHE.with(|cache| cache.borrow_mut().clear());
    LITERAL_TRT_CACHE.with(|cache| *cache.borrow_mut() = None);
    FOLD_LITERAL_PLAN_CACHE.with(|cache| cache.borrow_mut().clear());
    regex_emacs::clear_char_table_ascii_fold_memo();
}

#[doc(hidden)]
pub fn reset_regex_thread_locals() {
    clear_regex_caches();
    REGEX_CACHE_COLLECTION_EPOCH.with(|epoch| epoch.set(None));
    REGEX_CACHE_HEAP.with(|owner| {
        owner.set(neovm_value::tagged::gc::current_tagged_heap_identity().unwrap_or(0))
    });
}

#[doc(hidden)]
pub fn activate_regex_thread_locals(
    heap_identity: usize,
    collection_epoch: usize,
    collection_in_progress: bool,
) {
    let covered = REGEX_CACHE_COLLECTION_EPOCH.with(Cell::get);
    let valid = covered == Some(collection_epoch + 1)
        || (!collection_in_progress && covered == Some(collection_epoch));
    if REGEX_CACHE_HEAP.with(Cell::get) != heap_identity || !valid {
        clear_regex_caches();
        REGEX_CACHE_HEAP.with(|owner| owner.set(heap_identity));
        REGEX_CACHE_COLLECTION_EPOCH.with(|epoch| epoch.set(Some(collection_epoch)));
    }
}

/// GNU roots both regexp-cache syntax identities and case translation tables.
/// Filter the cache's owner before reconstructing a Lisp word from a syntax key.
#[doc(hidden)]
pub fn collect_regex_gc_roots(
    roots: &mut Vec<neovm_value::value::Value>,
    heap_identity: usize,
    collection_epoch: usize,
    scan: neovm_value::tagged::gc::CacheRootScan,
) {
    if REGEX_CACHE_HEAP.with(Cell::get) != heap_identity {
        return;
    }
    match scan {
        neovm_value::tagged::gc::CacheRootScan::Collection => {
            // Every completed collection must have included us. A repeated
            // seed in this same collection also preserves the warm entries.
            REGEX_CACHE_COLLECTION_EPOCH.with(|epoch| {
                if epoch.get() != Some(collection_epoch)
                    && epoch.get() != Some(collection_epoch + 1)
                {
                    clear_regex_caches();
                }
                epoch.set(Some(collection_epoch + 1));
            });
        }
        neovm_value::tagged::gc::CacheRootScan::Parked => {
            // A publication preserves roots without advancing a collection stamp.
            activate_regex_thread_locals(heap_identity, collection_epoch, false);
        }
        neovm_value::tagged::gc::CacheRootScan::Snapshot {
            collection_in_progress,
            ..
        } => {
            activate_regex_thread_locals(heap_identity, collection_epoch, collection_in_progress);
        }
    }
    fn syntax_root(roots: &mut Vec<neovm_value::value::Value>, key: Option<SyntaxCacheKey>) {
        if let Some(SyntaxCacheKey::Table { id, .. }) = key {
            roots.push(unsafe {
                /* SAFETY: real Value word */
                neovm_value::value::Value::from_bits(id)
            });
        }
    }
    SEARCH_PATTERN_CACHE.with(|cache| {
        for entry in cache.borrow().iter() {
            syntax_root(roots, entry.4);
            if let CompiledSearchPattern::Emacs(pattern) = &entry.5 {
                roots.extend(
                    pattern
                        .translate
                        .as_ref()
                        .and_then(CaseTranslation::gc_root),
                );
            }
        }
    });
    LISP_REGEX_PATTERN_CACHE.with(|cache| {
        for entry in cache.borrow().iter() {
            syntax_root(roots, entry.syntax_key);
            roots.extend(
                entry
                    .compiled
                    .translate
                    .as_ref()
                    .and_then(CaseTranslation::gc_root),
            );
        }
    });
    LITERAL_TRT_CACHE.with(|cache| {
        if let Some((_, translation)) = cache.borrow().as_ref() {
            roots.extend(translation.gc_root());
        }
    });
}

// ---------------------------------------------------------------------------
// MatchData
// ---------------------------------------------------------------------------

/// Match data from the last successful search.
#[derive(Clone, Debug)]
pub struct MatchData {
    kind: MatchDataKind,
    /// Debug-only stats: bit N set once group N returned Some to a reader.
    /// Sizes the DISTINCT conversion demand for the lazy-match-data
    /// question (see `match_stats`); absent from optimized builds.
    #[cfg(debug_assertions)]
    read_mask: std::cell::Cell<u64>,
}

/// Lisp-visible provenance of published match positions.
///
/// Keep buffer identity attached to the buffer variant so callers cannot
/// represent the impossible combination "buffer match with no buffer ID" by
/// pairing a boolean with an `Option<BufferId>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumIs)]
#[doc(hidden)]
pub enum MatchDataSource {
    String,
    Buffer(BufferId),
}

/// Published match provenance and coordinates.
///
/// Raw regexp-engine byte registers deliberately have no variant here: every
/// value that can enter evaluator state is already in Lisp-visible character
/// coordinates for its source.
#[derive(Clone, Debug)]
enum MatchDataKind {
    /// GNU uses `last_thing_searched = Qt` for string match data.  A searched
    /// string object is available after `string-match`, but not after
    /// `set-match-data` restores an integer list saved by `match-data`.
    StringChars {
        groups: smallvec::SmallVec<[Option<StringMatchRange>; GNU_SEARCH_REGS_BASE_CAPACITY]>,
        searched: Option<SearchedString>,
    },
    /// Published Lisp positions retained in place across a failed string
    /// search. Provenance determines how extraction interprets the numbers.
    LispRegisters {
        source: LispRegisterSource,
        groups: smallvec::SmallVec<[Option<LispCharMatchRange>; GNU_SEARCH_REGS_BASE_CAPACITY]>,
    },
}

/// GNU retains register numbers when a failed string search changes
/// `last_thing_searched` from a buffer to `Qt` (search.c:422-427).
#[derive(Clone, Copy, Debug)]
enum LispRegisterSource {
    Buffer(BufferId),
    RetainedString,
}

/// Private, zero-based Emacs-byte ranges returned by the regexp engine.
///
/// Keeping this outside `MatchDataKind` makes it impossible to publish raw
/// registers accidentally.  It is consumed by a source-specific conversion
/// before a search success crosses the regex module's interface.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
struct EngineMatchData {
    groups: smallvec::SmallVec<[Option<EmacsByteRange>; GNU_SEARCH_REGS_BASE_CAPACITY]>,
}

/// The engine registers of a buffer search, held by the caller across the
/// search and its commit: the `_into` search entry points fill it and
/// return only where point goes, and [`Self::publish_buffer_into`] writes it
/// into the evaluator's match data in place -- GNU's global `search_regs`,
/// without the ~180-byte result a by-value search success copied at every
/// hop between the matcher and the match-data slot.
#[cfg(not(any(test, feature = "test-support")))]
#[doc(hidden)]
pub struct SearchRegisters(SearchRegistersKind);
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub struct SearchRegisters(pub SearchRegistersKind);

#[cfg_attr(feature = "test-support", visibility::make(pub))]
enum SearchRegistersKind {
    /// Registers as buffer byte ranges: a literal search, the zero-count
    /// match, and every regexp search with the U2.8 knob off.
    Groups(EngineMatchData),
    /// The regexp engine's registers, moved in untouched, and the buffer
    /// byte position their offsets count from. Publishing converts them to
    /// Lisp positions in one pass (U2.8), where the byte-range form walked
    /// them twice: into byte ranges here, then into positions at publish.
    Engine { regs: MatchRegisters, offset: usize },
}

impl Default for SearchRegisters {
    fn default() -> Self {
        Self(SearchRegistersKind::Groups(EngineMatchData::default()))
    }
}

impl SearchRegisters {
    /// An empty match at POS and no other register: GNU `search_buffer`'s
    /// `set_search_regs (pos_byte, 0)` for a search made zero times.
    #[doc(hidden)]
    pub fn empty_match_at(pos: EmacsBytePos) -> Self {
        Self(SearchRegistersKind::Groups(EngineMatchData::new(
            gnu_single_group_vec(Some(MatchGroup::new(pos.get(), pos.get()))),
        )))
    }

    /// A literal match: one register, GNU's padded register count.
    fn set_single_group(&mut self, group: MatchGroup) {
        match &mut self.0 {
            SearchRegistersKind::Groups(groups) => groups.set_single_group(group),
            SearchRegistersKind::Engine { .. } => {
                let mut groups = EngineMatchData::default();
                groups.set_single_group(group);
                self.0 = SearchRegistersKind::Groups(groups);
            }
        }
    }

    /// Take a buffer regexp search's registers, found in text starting at
    /// buffer byte OFFSET, and answer where the match's group 0 lies.
    fn set_engine_registers(&mut self, regs: MatchRegisters, offset: usize) -> EmacsByteRange {
        let group0 = EmacsByteRange::new(
            EmacsBytePos::new(regs.start[0] as usize + offset),
            EmacsBytePos::new(regs.end[0] as usize + offset),
        );
        self.0 = if neovm_value::builtin_frontend::builtin_frontend_on() {
            SearchRegistersKind::Engine { regs, offset }
        } else {
            SearchRegistersKind::Groups(buffer_engine_match_data_from_registers(&regs, offset))
        };
        group0
    }

    /// These registers as byte ranges, for a caller that publishes a
    /// [`BufferSearchSuccess`].
    fn into_engine_match_data(self) -> EngineMatchData {
        match self.0 {
            SearchRegistersKind::Groups(groups) => groups,
            SearchRegistersKind::Engine { regs, offset } => {
                buffer_engine_match_data_from_registers(&regs, offset)
            }
        }
    }

    /// Publish these registers, in Lisp character positions of BUF, as the
    /// match data in TARGET, reusing TARGET's register storage when it
    /// already holds Lisp registers, including those retained by a failed
    /// string search.
    #[doc(hidden)]
    pub fn publish_buffer_into(&self, buf: &Buffer, target: &mut Option<MatchData>) {
        if let Some(match_data) = target
            && let MatchDataKind::LispRegisters { source, groups } = &mut match_data.kind
        {
            *source = LispRegisterSource::Buffer(buf.id());
            groups.clear();
            self.fill_buffer_groups(buf, groups);
            #[cfg(debug_assertions)]
            {
                match_data.read_mask = Default::default();
            }
            return;
        }
        let mut groups = smallvec::SmallVec::new();
        self.fill_buffer_groups(buf, &mut groups);
        *target = Some(MatchData {
            kind: MatchDataKind::LispRegisters {
                source: LispRegisterSource::Buffer(buf.id()),
                groups,
            },
            #[cfg(debug_assertions)]
            read_mask: Default::default(),
        });
    }

    fn fill_buffer_groups(
        &self,
        buf: &Buffer,
        groups: &mut smallvec::SmallVec<
            [Option<LispCharMatchRange>; GNU_SEARCH_REGS_BASE_CAPACITY],
        >,
    ) {
        match &self.0 {
            SearchRegistersKind::Groups(engine_match) => {
                engine_match.fill_buffer_groups(buf, groups)
            }
            SearchRegistersKind::Engine { regs, offset } => {
                fill_buffer_groups_from_registers(buf, regs, *offset, groups)
            }
        }
    }
}

impl SearchRegisters {
    /// Publish a string search's registers (filled by
    /// [`string_search_compiled_into`]) as match data over SEARCHED, in
    /// place when TARGET already holds string match data, and answer where
    /// the match starts: what `string-match` returns. `None` for TARGET
    /// (INHIBIT-MODIFY, `inhibit-changing-match-data`) publishes nothing.
    #[doc(hidden)]
    pub fn publish_string_into(
        &self,
        searched: SearchedString,
        target: Option<&mut Option<MatchData>>,
    ) -> GnuStringCharPos {
        let SearchRegistersKind::Engine { regs, offset } = &self.0 else {
            unreachable!("a string search fills engine registers");
        };
        debug_assert_eq!(*offset, 0, "string registers count from the string's start");
        let string = searched.as_lisp_string();
        let identity = string
            .is_some_and(|string| !string.is_multibyte() || string.schars() == string.sbytes());
        // Engine byte registers are nonnegative indexes into initialized data,
        // whose length fits ptrdiff_t. This identity route changes no encoding.
        let to_char = |byte: i64| {
            if identity {
                GnuStringCharPos::new(byte)
            } else {
                searched_byte_to_gnu_char(&searched, byte as usize)
            }
        };
        let Some(target) = target else {
            return to_char(regs.start[0]);
        };
        let fill = |groups: &mut smallvec::SmallVec<
            [Option<StringMatchRange>; GNU_SEARCH_REGS_BASE_CAPACITY],
        >| {
            let capacity = gnu_search_regs_capacity(regs.num_regs());
            groups.reserve(capacity);
            for (&start, &end) in regs.start.iter().zip(regs.end.iter()) {
                groups.push(
                    (start >= 0 && end >= 0)
                        .then(|| StringMatchRange::new(to_char(start), to_char(end))),
                );
            }
            groups.resize(groups.len().max(capacity), None);
        };
        // GNU search.c:430-439 converts registers before converting VAL again.
        // The shared cache makes this order observable for supplied counts.
        if let Some(data) = target
            && let MatchDataKind::StringChars {
                groups,
                searched: previous,
            } = &mut data.kind
        {
            groups.clear();
            fill(groups);
            let start = to_char(regs.start[0]);
            *previous = Some(searched);
            #[cfg(debug_assertions)]
            {
                data.read_mask = Default::default();
            }
            return start;
        }
        let mut groups = smallvec::SmallVec::new();
        fill(&mut groups);
        let start = to_char(regs.start[0]);
        *target = Some(MatchData {
            kind: MatchDataKind::StringChars {
                groups,
                searched: Some(searched),
            },
            #[cfg(debug_assertions)]
            read_mask: Default::default(),
        });
        start
    }
}

/// Compile PATTERN for a search over STRING, through the pattern cache,
/// exactly as `string_search_full_with_case_fold_source_lisp_pattern_posix_
/// syntax` compiles it: SYNTAX supplies only the cache key (the current
/// buffer's syntax table) and the table a `[[:word:]]` fastmap is baked
/// against.
#[doc(hidden)]
pub fn compile_string_search_pattern(
    pattern: &LispString,
    string: &LispString,
    case_fold: bool,
    posix: bool,
    translation_table: Option<neovm_value::value::Value>,
    syntax: &dyn SyntaxLookup,
) -> Result<Rc<CompiledPattern>, String> {
    compile_lisp_pattern_with_posix_translation(
        pattern,
        case_fold,
        posix,
        string.is_multibyte(),
        translation_table,
        syntax,
    )
}

/// `string-match`'s search for a pattern the caller compiled
/// ([`compile_string_search_pattern`]): the matcher run of
/// `string_search_full_with_case_fold_source_lisp_pattern_posix_syntax`,
/// its registers left in OUT for [`SearchRegisters::publish_string_into`].
#[doc(hidden)]
pub fn string_search_compiled_into(
    compiled: &CompiledPattern,
    string: &LispString,
    start: usize,
    syntax: &dyn SyntaxLookup,
    out: &mut SearchRegisters,
) -> Result<bool, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    string_search_compiled_into_with_quit(compiled, string, start, syntax, out, &mut quit_ctrl)
}

#[doc(hidden)]
pub fn string_search_compiled_into_with_quit(
    compiled: &CompiledPattern,
    string: &LispString,
    start: usize,
    syntax: &dyn SyntaxLookup,
    out: &mut SearchRegisters,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<bool, String> {
    if start > string.byte_len() {
        return Ok(false);
    }
    let text_bytes = string.as_bytes();
    let range = (text_bytes.len() - start) as isize;
    if let Some((_pos, regs)) = regex_emacs::re_search_with_quit(
        compiled,
        text_bytes,
        start,
        range,
        syntax,
        STRING_MATCH_AT_DOT_UNREACHABLE,
        quit_ctrl,
    ) {
        out.0 = SearchRegistersKind::Engine { regs, offset: 0 };
        Ok(true)
    } else if regex_emacs::take_matcher_overflow() {
        Err(regex_emacs::MATCHER_OVERFLOW_MESSAGE.to_string())
    } else {
        Ok(false)
    }
}

/// [`EngineMatchData::fill_buffer_groups`] of
/// [`buffer_engine_match_data_from_registers`]`(REGS, OFFSET)`, in one pass:
/// each participating register pair converted straight to Lisp positions of
/// BUF, then GNU's padding of unset registers.
fn fill_buffer_groups_from_registers(
    buf: &Buffer,
    regs: &MatchRegisters,
    offset: usize,
    groups: &mut smallvec::SmallVec<[Option<LispCharMatchRange>; GNU_SEARCH_REGS_BASE_CAPACITY]>,
) {
    let num_regs = regs.num_regs();
    let capacity = gnu_search_regs_capacity(num_regs);
    groups.reserve(capacity);
    #[cfg(debug_assertions)]
    match_stats::count_publish(&buffer_engine_match_data_from_registers(regs, offset).groups);
    let registers = regs.start.iter().zip(regs.end.iter());
    // As `EngineMatchData::fill_buffer_groups`: one `Z == Z_BYTE` test for
    // the whole set.
    if let Some(end) = buf.text_single_byte_chars_end() {
        let lisp = |pos: i64| {
            LispMatchPosition::new(EmacsBytePos::new(pos as usize + offset).min(end).get() + 1)
        };
        for (&start, &stop) in registers {
            groups.push((start >= 0 && stop >= 0).then(|| LispCharMatchRange {
                start: lisp(start),
                end: lisp(stop),
            }));
        }
    } else {
        let lisp = |pos: i64| {
            LispMatchPosition::from_buffer_position(
                buf.emacs_byte_pos_to_lisp_char_pos(EmacsBytePos::new(pos as usize + offset)),
            )
        };
        for (&start, &stop) in registers {
            groups.push((start >= 0 && stop >= 0).then(|| LispCharMatchRange {
                start: lisp(start),
                end: lisp(stop),
            }));
        }
    }
    groups.resize(groups.len().max(capacity), None);
}

/// A successful buffer search ready to commit to evaluator state.
///
/// Construction consumes private engine registers and publishes them against
/// the still-unchanged buffer, so callers can move point and store match data
/// without knowing any coordinate-conversion rules.
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct BufferSearchSuccess {
    point: EmacsBytePos,
    match_data: MatchData,
}

/// A successful byte match awaiting optional string-register publication.
/// Predicate callers consume only the signed return position; stateful callers
/// publish registers first. No callback or GC boundary may outlive the source.
/// Threading: this carrier retains a mutator-owned searched Value and is confined.
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct StringSearchSuccess {
    byte_start: EmacsBytePos,
    bytes: EngineMatchData,
    searched: SearchedString,
    _mutator: std::marker::PhantomData<*const ()>,
}

/// GNU string match registers are signed and need not be ordered after
/// a declared SCHARS/SBYTES conversion. They are not substring bounds.
/// Threading: numeric metadata only, with no Lisp state or heap borrow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StringMatchRange {
    start: GnuStringCharPos,
    end: GnuStringCharPos,
}

impl StringMatchRange {
    fn new(start: GnuStringCharPos, end: GnuStringCharPos) -> Self {
        Self { start, end }
    }

    fn from_char_range(range: CharRange) -> Option<Self> {
        Self::try_from(range).ok()
    }

    fn checked_char_range(self) -> Option<CharRange> {
        CharRange::try_from(self).ok()
    }

    fn lisp_endpoints(self) -> Option<LispMatchEndpoints> {
        (self.start.get() >= 0).then(|| LispMatchEndpoints {
            start: self.start.get(),
            end: self.end.get(),
        })
    }
}

/// A signed register pair that cannot be used as substring bounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
enum StringMatchRangeError {
    #[error(transparent)]
    Position(#[from] neovm_value::heap_types::GnuStringCharPosError),
    #[error("String match endpoints are reversed")]
    Reversed,
}

impl TryFrom<CharRange> for StringMatchRange {
    type Error = neovm_value::heap_types::GnuStringCharPosError;
    fn try_from(range: CharRange) -> Result<Self, Self::Error> {
        Ok(Self::new(
            GnuStringCharPos::try_from(range.start())?,
            GnuStringCharPos::try_from(range.end())?,
        ))
    }
}

impl TryFrom<StringMatchRange> for CharRange {
    type Error = StringMatchRangeError;
    fn try_from(range: StringMatchRange) -> Result<Self, Self::Error> {
        let start = CharPos0::try_from(range.start)?;
        let end = CharPos0::try_from(range.end)?;
        if start > end {
            return Err(StringMatchRangeError::Reversed);
        }
        Ok(CharRange::new(start, end))
    }
}
static_assertions::assert_impl_all!(StringMatchRangeError: Send, Sync);

/// Lisp-visible match endpoints. Buffer origins remain one-based; string
/// origins remain zero-based signed GNU registers. Only start<0 means unset.
/// Threading: immutable numeric metadata, containing no Lisp state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct LispMatchEndpoints {
    start: i64,
    end: i64,
}

impl LispMatchEndpoints {
    #[doc(hidden)]
    pub fn start(self) -> i64 {
        self.start
    }
    #[doc(hidden)]
    pub fn end(self) -> i64 {
        self.end
    }
}

/// Saved string registers contain no searched source Value or property table.
/// GNU unwind restoration keeps signed metadata independently of Lisp parsing.
/// Threading: owned numeric metadata only; no Lisp state or callback lifetime.
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct StringMatchRegisterSnapshot {
    groups: smallvec::SmallVec<[Option<StringMatchRange>; GNU_SEARCH_REGS_BASE_CAPACITY]>,
}
static_assertions::assert_impl_all!(StringMatchRegisterSnapshot: Send, Sync);
static_assertions::assert_impl_all!(StringMatchRange: Send, Sync);
static_assertions::assert_impl_all!(LispMatchEndpoints: Send, Sync);

/// Convert only a byte position produced within the searched payload. All
/// payload lengths fit GNU ptrdiff_t; owned/mapped bytes never exceed isizeMAX.
fn searched_byte_to_gnu_char(searched: &SearchedString, byte: usize) -> GnuStringCharPos {
    match searched {
        SearchedString::Heap(value) => {
            let string = value
                .as_lisp_string()
                .expect("searched heap string remains rooted");
            neovm_value::string_pos_cache::string_byte_to_gnu_char(*value, string, byte)
        }
        SearchedString::Owned(string) => string.byte_to_gnu_char_pos(byte),
    }
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LispCharMatchRange {
    start: LispMatchPosition,
    end: LispMatchPosition,
}

/// A character position as stored in Lisp-visible match registers.
///
/// Successful buffer searches produce ordinary 1-based buffer positions, but
/// `match-data--translate` may subsequently move them to zero.  Keeping this
/// distinct from both `LispCharPos1` and zero-based string `CharPos0` prevents
/// either coordinate convention from silently clamping or reinterpreting it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LispMatchPosition(usize);

impl LispMatchPosition {
    const fn new(position: usize) -> Self {
        Self(position)
    }

    const fn get(self) -> usize {
        self.0
    }

    fn from_buffer_position(position: LispCharPos1) -> Self {
        Self(
            usize::try_from(position.as_i64())
                .expect("a buffer match position is nonnegative and fits usize"),
        )
    }

    const fn zero_based(self) -> CharPos0 {
        CharPos0::new(self.0.saturating_sub(1))
    }
}

impl LispCharMatchRange {
    fn from_match_group(group: MatchGroup) -> Self {
        Self {
            start: LispMatchPosition::new(group.start()),
            end: LispMatchPosition::new(group.end()),
        }
    }

    fn into_match_group(self) -> MatchGroup {
        MatchGroup::new(self.start.get(), self.end.get())
    }

    const fn zero_based(self) -> CharRange {
        CharRange::new(self.start.zero_based(), self.end.zero_based())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchGroup {
    start: usize,
    end: usize,
}

impl MatchGroup {
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    pub const fn start(self) -> usize {
        self.start
    }

    pub const fn end(self) -> usize {
        self.end
    }

    pub const fn string_char_range(self) -> CharRange {
        CharRange::new(CharPos0::new(self.start), CharPos0::new(self.end))
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) const fn emacs_byte_range(self) -> EmacsByteRange {
        EmacsByteRange::new(EmacsBytePos::new(self.start), EmacsBytePos::new(self.end))
    }

    pub(crate) const fn from_char_range(range: CharRange) -> Self {
        Self::new(range.start().get(), range.end().get())
    }

    pub(crate) const fn from_emacs_byte_range(range: EmacsByteRange) -> Self {
        Self::new(range.start().get(), range.end().get())
    }

    pub fn shift(self, delta: usize) -> Self {
        Self::new(self.start + delta, self.end + delta)
    }

    pub fn saturating_sub(self, delta: usize) -> Self {
        Self::new(
            self.start.saturating_sub(delta),
            self.end.saturating_sub(delta),
        )
    }

    pub fn translate_saturating(self, delta: i64) -> Self {
        if delta >= 0 {
            let delta = delta as usize;
            Self::new(
                self.start.saturating_add(delta),
                self.end.saturating_add(delta),
            )
        } else {
            let delta = (-delta) as usize;
            Self::new(
                self.start.saturating_sub(delta),
                self.end.saturating_sub(delta),
            )
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SearchedString {
    Heap(neovm_value::value::Value),
    Owned(LispString),
}

impl SearchedString {
    #[doc(hidden)]
    pub fn as_lisp_string(&self) -> Option<&LispString> {
        match self {
            Self::Heap(val) => val.as_lisp_string(),
            Self::Owned(text) => Some(text),
        }
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    pub(crate) fn to_owned(&self) -> String {
        let Some(string) = self.as_lisp_string() else {
            return String::new();
        };
        string
            .as_utf8_str()
            .map(str::to_owned)
            .unwrap_or_else(|| String::from_utf8_lossy(string.as_bytes()).into_owned())
    }
}

pub fn char_pos_to_byte_lisp_string(
    s: &neovm_value::heap_types::LispString,
    char_pos: usize,
) -> usize {
    s.char_to_byte_pos(char_pos)
}

impl MatchData {
    #[doc(hidden)]
    pub fn string_register_snapshot(&self) -> Option<StringMatchRegisterSnapshot> {
        match &self.kind {
            MatchDataKind::StringChars { groups, .. } => Some(StringMatchRegisterSnapshot {
                groups: groups.clone(),
            }),
            MatchDataKind::LispRegisters { .. } => None,
        }
    }

    #[doc(hidden)]
    pub fn from_string_register_snapshot(snapshot: StringMatchRegisterSnapshot) -> Self {
        Self {
            kind: MatchDataKind::StringChars {
                groups: snapshot.groups,
                searched: None,
            },
            #[cfg(debug_assertions)]
            read_mask: Default::default(),
        }
    }

    #[doc(hidden)]
    pub fn string(groups: Vec<Option<MatchGroup>>, searched: Option<SearchedString>) -> Self {
        Self {
            kind: MatchDataKind::StringChars {
                groups: groups
                    .into_iter()
                    .map(|group| {
                        group.and_then(|group| {
                            StringMatchRange::from_char_range(group.string_char_range())
                        })
                    })
                    .collect(),
                searched,
            },
            #[cfg(debug_assertions)]
            read_mask: Default::default(),
        }
    }

    #[doc(hidden)]
    pub fn buffer_lisp_chars(groups: Vec<Option<MatchGroup>>, buffer_id: BufferId) -> Self {
        Self {
            kind: MatchDataKind::LispRegisters {
                source: LispRegisterSource::Buffer(buffer_id),
                groups: groups
                    .into_iter()
                    .map(|group| group.map(LispCharMatchRange::from_match_group))
                    .collect(),
            },
            #[cfg(debug_assertions)]
            read_mask: Default::default(),
        }
    }

    #[doc(hidden)]
    pub fn searched_string(&self) -> Option<&SearchedString> {
        match &self.kind {
            MatchDataKind::StringChars { searched, .. } => searched.as_ref(),
            MatchDataKind::LispRegisters { .. } => None,
        }
    }

    #[doc(hidden)]
    pub fn source(&self) -> MatchDataSource {
        match self.kind {
            MatchDataKind::StringChars { .. } => MatchDataSource::String,
            MatchDataKind::LispRegisters { source, .. } => match source {
                LispRegisterSource::Buffer(id) => MatchDataSource::Buffer(id),
                LispRegisterSource::RetainedString => MatchDataSource::String,
            },
        }
    }

    /// A failed string search changes GNU's `last_thing_searched` to `Qt`
    /// while retaining the register numbers (search.c:422-427). The old
    /// buffer positions now name string indices; do not subtract one.
    #[doc(hidden)]
    pub fn record_failed_string_search(&mut self) {
        match &mut self.kind {
            MatchDataKind::StringChars { searched, .. } => *searched = None,
            MatchDataKind::LispRegisters { source, .. } => {
                *source = LispRegisterSource::RetainedString;
            }
        }
    }

    #[doc(hidden)]
    pub fn group_count(&self) -> usize {
        match &self.kind {
            MatchDataKind::StringChars { groups, .. } => groups.len(),
            MatchDataKind::LispRegisters { groups, .. } => groups.len(),
        }
    }

    #[doc(hidden)]
    pub fn group(&self, index: usize) -> Option<MatchGroup> {
        #[cfg(debug_assertions)]
        match_stats::count_group_read(index);
        let result = match &self.kind {
            MatchDataKind::StringChars { groups, .. } => groups
                .get(index)
                .copied()
                .flatten()
                .and_then(StringMatchRange::checked_char_range)
                .map(MatchGroup::from_char_range),
            MatchDataKind::LispRegisters { groups, .. } => groups
                .get(index)
                .copied()
                .flatten()
                .map(LispCharMatchRange::into_match_group),
        };
        #[cfg(debug_assertions)]
        if result.is_some() {
            match_stats::count_first_some_read(&self.read_mask, index);
        }
        result
    }

    /// GNU match_limit/Fmatch_data filter only the signed start register.
    /// A negative end or reversed endpoints still belong to a matched group.
    #[doc(hidden)]
    pub fn lisp_group(&self, index: usize) -> Option<LispMatchEndpoints> {
        #[cfg(debug_assertions)]
        match_stats::count_group_read(index);
        let result = match &self.kind {
            MatchDataKind::StringChars { groups, .. } => groups
                .get(index)
                .copied()
                .flatten()
                .and_then(StringMatchRange::lisp_endpoints),
            MatchDataKind::LispRegisters { groups, .. } => groups
                .get(index)
                .copied()
                .flatten()
                .map(|range| LispMatchEndpoints {
                    start: range.start.get() as i64,
                    end: range.end.get() as i64,
                }),
        };
        #[cfg(debug_assertions)]
        if result.is_some() {
            match_stats::count_first_some_read(&self.read_mask, index);
        }
        result
    }

    /// Return a group's endpoints as zero-based character offsets into its
    /// source text, regardless of the Lisp-visible coordinate convention.
    ///
    /// String registers are already zero-based. Buffer registers are stored as
    /// one-based Lisp positions and are converted here, keeping that convention
    /// out of replacement and extraction code.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn group_zero_based_char_range(&self, index: usize) -> Option<CharRange> {
        match &self.kind {
            MatchDataKind::StringChars { groups, .. } => groups
                .get(index)
                .copied()
                .flatten()
                .and_then(StringMatchRange::checked_char_range),
            MatchDataKind::LispRegisters { source, groups } => groups
                .get(index)
                .copied()
                .flatten()
                .map(|range| match source {
                    LispRegisterSource::Buffer(_) => range.zero_based(),
                    LispRegisterSource::RetainedString => {
                        range.into_match_group().string_char_range()
                    }
                }),
        }
    }

    #[doc(hidden)]
    pub fn groups_snapshot(&self) -> Vec<Option<MatchGroup>> {
        (0..self.group_count())
            .map(|index| self.group(index))
            .collect()
    }

    #[doc(hidden)]
    pub fn translate_positions(
        &mut self,
        delta: i64,
    ) -> Result<(), neovm_value::heap_types::GnuStringCharPosError> {
        let map = |group: MatchGroup| group.translate_saturating(delta);
        match &mut self.kind {
            MatchDataKind::StringChars { groups, .. } => {
                for range in groups.iter_mut().flatten() {
                    if range.start.get() < 0 {
                        continue;
                    }
                    // GNU search.c:3073 explicitly applies max(0, position+N).
                    let shifted = |position: GnuStringCharPos| {
                        i64::try_from((position.get() as i128 + delta as i128).max(0))
                            .map(GnuStringCharPos::new)
                            .map_err(|_| neovm_value::heap_types::GnuStringCharPosError::TooLarge)
                    };
                    *range = StringMatchRange::new(shifted(range.start)?, shifted(range.end)?);
                }
            }
            MatchDataKind::LispRegisters { groups, .. } => {
                for range in groups.iter_mut().flatten() {
                    *range = LispCharMatchRange::from_match_group(map(range.into_match_group()));
                }
            }
        }
        Ok(())
    }

    /// Rewrite every group through MAP, in the same Lisp-visible coordinates
    /// `match-beginning' reports.
    ///
    /// Both origins are mapped.  `replace-match' adjusts the registers after
    /// editing (GNU's `update_search_regs', search.c) no matter what the match
    /// data records as its origin, because with STRING nil the registers name
    /// buffer positions however they were installed -- `set-match-data' from
    /// plain integers records string-sourced data that still describes the
    /// buffer.  Skipping the adjustment there leaves a caller that replaces in
    /// a loop reading the same stale registers forever.
    #[doc(hidden)]
    pub fn map_lisp_positions(&mut self, mut map: impl FnMut(MatchGroup) -> MatchGroup) {
        match &mut self.kind {
            MatchDataKind::StringChars { groups, .. } => {
                for range in groups.iter_mut().flatten() {
                    if let Some(valid) = range.checked_char_range() {
                        let mapped = map(MatchGroup::from_char_range(valid)).string_char_range();
                        if let Some(mapped) = StringMatchRange::from_char_range(mapped) {
                            *range = mapped;
                        }
                    }
                }
            }
            MatchDataKind::LispRegisters { groups, .. } => {
                for range in groups.iter_mut().flatten() {
                    *range = LispCharMatchRange::from_match_group(map(range.into_match_group()));
                }
            }
        }
    }

    #[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
    pub(crate) fn searched_string_text(&self) -> Option<String> {
        self.searched_string().map(SearchedString::to_owned)
    }
}

impl EngineMatchData {
    /// Fill a literal result directly into the caller's register storage.
    /// Keep GNU's padded register count and clear all captures from a prior
    /// result; avoid a MatchGroupVec -> EngineMatchData by-value conversion.
    fn set_single_group(&mut self, group: MatchGroup) {
        self.groups.clear();
        self.groups.push(Some(group.emacs_byte_range()));
        // Supply the complete padding length to SmallVec's bulk extension,
        // with a distinct iterator from the regexp converter's Clone helper.
        self.groups
            .extend(std::iter::repeat_with(|| None).take(GNU_SEARCH_REGS_BASE_CAPACITY - 1));
    }

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    fn new(groups: MatchGroupVec) -> Self {
        Self {
            groups: groups
                .into_iter()
                .map(|group| group.map(MatchGroup::emacs_byte_range))
                .collect(),
        }
    }

    fn group(&self, index: usize) -> Option<MatchGroup> {
        self.groups
            .get(index)
            .copied()
            .flatten()
            .map(MatchGroup::from_emacs_byte_range)
    }

    fn publish_string(self, searched_string: SearchedString) -> MatchData {
        crate::emacs_core::substrate_hooks::time_op(
            crate::emacs_core::substrate_hooks::TextPerfOp::RegexMatchDataChars,
            || {
                let string = searched_string.as_lisp_string();
                let identity = string.is_some_and(|string| {
                    !string.is_multibyte() || string.schars() == string.sbytes()
                });
                let to_char = |byte: usize| {
                    if identity {
                        GnuStringCharPos::new(byte as i64)
                    } else {
                        searched_byte_to_gnu_char(&searched_string, byte)
                    }
                };
                let groups = self
                    .groups
                    .into_iter()
                    .map(|range| {
                        range.map(|range| {
                            StringMatchRange::new(
                                to_char(range.start().get()),
                                to_char(range.end().get()),
                            )
                        })
                    })
                    .collect();
                MatchData {
                    kind: MatchDataKind::StringChars {
                        groups,
                        searched: Some(searched_string),
                    },
                    #[cfg(debug_assertions)]
                    read_mask: Default::default(),
                }
            },
        )
    }

    fn publish_buffer(&self, buf: &Buffer) -> MatchData {
        let mut groups = smallvec::SmallVec::<
            [Option<LispCharMatchRange>; GNU_SEARCH_REGS_BASE_CAPACITY],
        >::with_capacity(self.groups.len());
        self.fill_buffer_groups(buf, &mut groups);
        MatchData {
            kind: MatchDataKind::LispRegisters {
                source: LispRegisterSource::Buffer(buf.id()),
                groups,
            },
            #[cfg(debug_assertions)]
            read_mask: Default::default(),
        }
    }

    /// Append these registers to GROUPS in Lisp character positions of BUF.
    fn fill_buffer_groups(
        &self,
        buf: &Buffer,
        groups: &mut smallvec::SmallVec<
            [Option<LispCharMatchRange>; GNU_SEARCH_REGS_BASE_CAPACITY],
        >,
    ) {
        #[cfg(debug_assertions)]
        match_stats::count_publish(&self.groups);
        groups.reserve(self.groups.len());
        // GNU `search_buffer_re` converts each register with `BYTE_TO_CHAR`,
        // whose first test is `Z == Z_BYTE`. That test is made once for the
        // whole set here: where every character is one byte, a register's
        // Lisp position is its clamped byte position plus one.
        if let Some(end) = buf.text_single_byte_chars_end() {
            let lisp = |pos: EmacsBytePos| LispMatchPosition::new(pos.min(end).get() + 1);
            for range in &self.groups {
                groups.push(range.map(|range| LispCharMatchRange {
                    start: lisp(range.start()),
                    end: lisp(range.end()),
                }));
            }
        } else {
            let lisp = |pos: EmacsBytePos| {
                LispMatchPosition::from_buffer_position(buf.emacs_byte_pos_to_lisp_char_pos(pos))
            };
            for range in &self.groups {
                groups.push(range.map(|range| LispCharMatchRange {
                    start: lisp(range.start()),
                    end: lisp(range.end()),
                }));
            }
        }
    }
}

impl BufferSearchSuccess {
    fn new(buf: &Buffer, point: EmacsBytePos, engine_match: EngineMatchData) -> Self {
        Self {
            point,
            match_data: engine_match.publish_buffer(buf),
        }
    }

    #[doc(hidden)]
    pub fn into_parts(self) -> (BufferId, EmacsBytePos, MatchData) {
        let MatchDataSource::Buffer(buffer_id) = self.match_data.source() else {
            unreachable!("buffer search success always carries buffer match data");
        };
        (buffer_id, self.point, self.match_data)
    }
}

impl StringSearchSuccess {
    fn from_byte_match(searched: SearchedString, bytes: EngineMatchData) -> Self {
        let byte_start = engine_match_byte_start(&bytes);
        Self {
            byte_start,
            bytes,
            searched,
            _mutator: std::marker::PhantomData,
        }
    }

    /// Consume GNU `fast_string_match_internal`'s byte result without
    /// publishing registers or touching the string-position cache
    /// (`search.c:485-499`). This domain is distinct from public string-match.
    pub(crate) fn into_byte_start(self) -> EmacsBytePos {
        self.byte_start
    }

    /// An inhibited search converts only its returned position, as GNU does.
    #[doc(hidden)]
    pub fn into_start(self) -> GnuStringCharPos {
        searched_byte_to_gnu_char(&self.searched, self.byte_start.get())
    }

    /// Publish registers first, then convert VAL again using the same source.
    #[doc(hidden)]
    pub fn into_parts(self) -> (GnuStringCharPos, MatchData) {
        let match_data = self.bytes.publish_string(self.searched);
        let start = searched_byte_to_gnu_char(
            match_data
                .searched_string()
                .expect("published string search retains its source"),
            self.byte_start.get(),
        );
        (start, match_data)
    }
}

// ---------------------------------------------------------------------------
// Emacs → Rust regex translation
// ---------------------------------------------------------------------------

#[cfg(test)]
/// Translate basic Emacs regex syntax to Rust regex syntax.
///
/// Key differences handled:
/// - Emacs `\(` `\)` for groups  →  Rust `(` `)`
/// - Emacs `\|` for alternation  →  Rust `|`
/// - Emacs `\{` `\}` for repetition  →  Rust `{` `}`
/// - Emacs `\1`..`\9` for back-references  →  not supported by `regex` crate,
///   but we translate the syntax anyway for completeness
/// - Emacs literal `(` `)` `{` `}` `|`  →  Rust `\(` `\)` `\{` `\}` `\|`
/// - Emacs `\w` (word char)  →  Rust `\w`
/// - Emacs `\W` (non-word char)  →  Rust `\W`
/// - Emacs `\b` (word boundary)  →  Rust `\b`
/// - Emacs `\B` (non-word boundary)  →  Rust `\B`
/// - Emacs `\s-` etc. (syntax classes)  →  simplified to `\s` (whitespace)
/// - Emacs `\<` `\>` (word boundaries)  →  Rust `\b`
/// - Emacs character classes inside `[...]` are kept as-is.
pub(crate) fn translate_emacs_regex(pattern: &str) -> String {
    fn next_char_at(s: &str, byte_idx: usize) -> Option<(char, usize)> {
        s.get(byte_idx..)
            .and_then(|tail| tail.chars().next().map(|ch| (ch, ch.len_utf8())))
    }

    fn push_rust_class_char(out: &mut String, ch: char) {
        match ch {
            '\\' => out.push_str("\\\\"),
            '[' => out.push_str("\\["),
            _ => out.push(ch),
        }
    }

    let mut out = String::with_capacity(pattern.len() + 8);
    let bytes = pattern.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut in_bracket = false;
    let mut bracket_negated = false;
    // Position in `out` where bracket content starts (after `[` / `[^`).
    // Used to detect empty classes after removing reversed ranges.
    let mut bracket_content_start: usize = 0;

    while i < len {
        let (ch, ch_len) = next_char_at(pattern, i).expect("byte index must be char boundary");

        // Non-ASCII literal bytes should be preserved as full UTF-8 scalar values.
        if !ch.is_ascii() {
            out.push(ch);
            i += ch_len;
            continue;
        }

        // Inside a character class [...], handle Emacs/Rust differences:
        //  - `\` is literal in Emacs and can still participate in ranges
        //  - Reversed ranges like `z-a` are empty in Emacs but error in Rust → remove
        //  - `]` at first position is literal in Emacs → escape it for Rust
        if in_bracket {
            if ch == ']' {
                in_bracket = false;
                if out.len() == bracket_content_start {
                    // Bracket has no content (all ranges were reversed/removed).
                    // [^] → matches anything, [] → matches nothing.
                    // Truncate the opening `[` or `[^` and emit a replacement.
                    let open_len = if bracket_negated { 2 } else { 1 };
                    out.truncate(bracket_content_start - open_len);
                    if bracket_negated {
                        out.push_str("[\\s\\S]");
                    } else {
                        // Empty positive class — can never match.
                        // Use a character class that accepts no character to
                        // avoid unsupported look-around constructs.
                        out.push_str("[^\\s\\S]");
                    }
                } else {
                    out.push(']');
                }
                i += 1;
                continue;
            }
            if ch == '\\' {
                if i + 1 < len && bytes[i + 1] == b']' {
                    // GNU Emacs does not treat \] inside [...] as a literal ].
                    // Keep the backslash as a literal class member and let the
                    // following ] close the class on the next iteration.
                    push_rust_class_char(&mut out, ch);
                    i += 1;
                    continue;
                }
                if i + 2 < len && bytes[i + 1] == b'-' && bytes[i + 2] != b']' {
                    let (end_ch, end_len) =
                        next_char_at(pattern, i + 2).expect("byte index must be char boundary");
                    if ch > end_ch {
                        // GNU Emacs treats `\-x` like a range from `\` to `x`.
                        // If the range is reversed, it is empty.
                        i += 1 + 1 + end_len;
                        continue;
                    }
                    push_rust_class_char(&mut out, ch);
                    out.push('-');
                    push_rust_class_char(&mut out, end_ch);
                    i += 1 + 1 + end_len;
                } else {
                    push_rust_class_char(&mut out, ch);
                    i += 1;
                }
                continue;
            }
            if ch == '[' {
                // In Emacs, `[` inside [...] is literal.  In Rust regex
                // it starts a nested character class.  Escape it.
                // Exception: POSIX classes like [:alpha:] — pass through.
                if i + 1 < len && bytes[i + 1] == b':' {
                    // Looks like a POSIX class `[:...:` — pass through.
                    out.push('[');
                } else {
                    out.push_str("\\[");
                }
                i += 1;
                continue;
            }
            // Check for ranges: if next is `-` and then a non-`]` char,
            // validate the range direction.
            if i + 2 < len && bytes[i + 1] == b'-' && bytes[i + 2] != b']' {
                let (end_ch, end_len) =
                    next_char_at(pattern, i + 2).expect("byte index must be char boundary");
                if ch > end_ch {
                    // Reversed range (e.g. z-a): empty in Emacs, skip entirely.
                    i += 1 + 1 + end_len;
                    continue;
                }
            }
            out.push(ch);
            i += ch_len;
            continue;
        }

        match ch {
            '[' => {
                in_bracket = true;
                bracket_negated = false;
                out.push('[');
                i += 1;
                // Handle `[^` — consume the negation prefix.
                if i < len && bytes[i] == b'^' {
                    out.push('^');
                    bracket_negated = true;
                    i += 1;
                }
                bracket_content_start = out.len();
                // `]` as first char (or first after `^`) is literal in Emacs.
                // In Rust regex it would close the class.  Escape it.
                if i < len && bytes[i] == b']' {
                    out.push_str("\\]");
                    i += 1;
                }
            }
            // Emacs uses literal `(`, `)`, `{`, `}`, `|` — escape them for Rust regex.
            '(' => {
                out.push_str("\\(");
                i += 1;
            }
            ')' => {
                out.push_str("\\)");
                i += 1;
            }
            '{' => {
                out.push_str("\\{");
                i += 1;
            }
            '}' => {
                out.push_str("\\}");
                i += 1;
            }
            '|' => {
                out.push_str("\\|");
                i += 1;
            }
            '\\' if i + 1 < len => {
                let (next, next_len) =
                    next_char_at(pattern, i + 1).expect("byte index must be char boundary");
                match next {
                    // Emacs group → Rust group
                    '(' => {
                        let group_idx = i + 1 + next_len;
                        if group_idx < len && bytes[group_idx] == b'?' {
                            if group_idx + 1 < len && bytes[group_idx + 1] == b':' {
                                out.push_str("(?:");
                                i = group_idx + 2;
                                continue;
                            }

                            let digits_start = group_idx + 1;
                            let mut digits_end = digits_start;
                            while digits_end < len && bytes[digits_end].is_ascii_digit() {
                                digits_end += 1;
                            }
                            if digits_end > digits_start
                                && digits_end < len
                                && bytes[digits_end] == b':'
                            {
                                out.push('(');
                                i = digits_end + 1;
                                continue;
                            }
                        }

                        out.push('(');
                        i += 1 + next_len;
                    }
                    ')' => {
                        out.push(')');
                        i += 1 + next_len;
                    }
                    // Emacs alternation → Rust alternation
                    '|' => {
                        out.push('|');
                        i += 1 + next_len;
                    }
                    // Emacs repetition braces → Rust repetition braces
                    '{' => {
                        let interval_start = i + 1 + next_len;
                        let mut scan = interval_start;
                        let mut closed_interval = false;
                        while scan < len {
                            if bytes[scan] == b'\\' && scan + 1 < len && bytes[scan + 1] == b'}' {
                                let interval = &pattern[interval_start..scan];
                                out.push('{');
                                if let Some(rest) = interval.strip_prefix(',') {
                                    out.push('0');
                                    out.push(',');
                                    out.push_str(rest);
                                } else {
                                    out.push_str(interval);
                                }
                                out.push('}');
                                i = scan + 2;
                                closed_interval = true;
                                break;
                            }
                            scan += 1;
                        }
                        if closed_interval {
                            continue;
                        }
                        out.push('{');
                        i += 1 + next_len;
                    }
                    '}' => {
                        out.push('}');
                        i += 1 + next_len;
                    }
                    // GNU regex.c: \` matches beginning of string (like \A in PCRE)
                    '`' => {
                        out.push_str("\\A");
                        i += 1 + next_len;
                    }
                    // GNU regex.c: \' matches end of string (like \z in PCRE)
                    '\'' => {
                        out.push_str("\\z");
                        i += 1 + next_len;
                    }
                    // Word boundaries
                    '<' => {
                        out.push_str("\\b");
                        i += 1 + next_len;
                    }
                    '>' => {
                        out.push_str("\\b");
                        i += 1 + next_len;
                    }
                    '_' => {
                        i += 1 + next_len;
                        if i < len {
                            let (boundary_ch, boundary_len) =
                                next_char_at(pattern, i).expect("byte index must be char boundary");
                            match boundary_ch {
                                '<' | '>' => {
                                    i += boundary_len;
                                    out.push_str("\\b");
                                }
                                _ => {
                                    out.push('_');
                                }
                            }
                        } else {
                            out.push('_');
                        }
                    }
                    // Back-references (1-9) — not supported by `regex` crate,
                    // but translate the syntax for pattern acceptance.
                    '1'..='9' => {
                        // Rust `regex` doesn't support back-refs; drop silently.
                        // In practice, patterns using \1..\9 will fail to compile
                        // which is acceptable for now.
                        out.push('\\');
                        out.push(next);
                        i += 1 + next_len;
                    }
                    // Emacs syntax classes (\s-, \sw, etc.)
                    // Map to the closest Rust regex equivalents.
                    's' => {
                        i += 1 + next_len;
                        // Consume the syntax-class character and map appropriately
                        if i < len {
                            let (class_ch, class_len) =
                                next_char_at(pattern, i).expect("byte index must be char boundary");
                            match class_ch {
                                '-' | ' ' => {
                                    // \s- or \s  → whitespace
                                    i += class_len;
                                    out.push_str("\\s");
                                }
                                'w' => {
                                    // \sw → word constituent
                                    i += class_len;
                                    out.push_str("\\w");
                                }
                                '_' => {
                                    // \s_ → symbol constituent (word + underscore)
                                    i += class_len;
                                    out.push_str("[\\w_]");
                                }
                                '.' => {
                                    // \s. → punctuation
                                    i += class_len;
                                    out.push_str("[[:punct:]]");
                                }
                                '(' => {
                                    // \s( → open delimiter
                                    i += class_len;
                                    out.push_str("[\\[\\(\\{]");
                                }
                                ')' => {
                                    // \s) → close delimiter
                                    i += class_len;
                                    out.push_str("[\\]\\)\\}]");
                                }
                                '"' => {
                                    // \s" → string quote character
                                    i += class_len;
                                    out.push_str("[\"']");
                                }
                                '\'' | '<' | '>' | '!' | '|' | '/' => {
                                    // Other syntax classes — approximate as whitespace
                                    i += class_len;
                                    out.push_str("\\s");
                                }
                                _ => {
                                    // No valid syntax-class char follows; treat as bare \s
                                    out.push_str("\\s");
                                }
                            }
                        } else {
                            out.push_str("\\s");
                        }
                    }
                    'S' => {
                        i += 1 + next_len;
                        // Consume the syntax-class character and map appropriately
                        if i < len {
                            let (class_ch, class_len) =
                                next_char_at(pattern, i).expect("byte index must be char boundary");
                            match class_ch {
                                '-' | ' ' => {
                                    // \S- or \S  → non-whitespace
                                    i += class_len;
                                    out.push_str("\\S");
                                }
                                'w' => {
                                    // \Sw → non-word constituent
                                    i += class_len;
                                    out.push_str("\\W");
                                }
                                '_' => {
                                    // \S_ → non-symbol constituent
                                    i += class_len;
                                    out.push_str("[^\\w_]");
                                }
                                '.' => {
                                    // \S. → non-punctuation
                                    i += class_len;
                                    out.push_str("[^[:punct:]]");
                                }
                                '(' => {
                                    // \S( → non-open-delimiter
                                    i += class_len;
                                    out.push_str("[^\\[\\(\\{]");
                                }
                                ')' => {
                                    // \S) → non-close-delimiter
                                    i += class_len;
                                    out.push_str("[^\\]\\)\\}]");
                                }
                                '"' => {
                                    // \S" → non-string-quote
                                    i += class_len;
                                    out.push_str("[^\"']");
                                }
                                '\'' | '<' | '>' | '!' | '|' | '/' => {
                                    // Other syntax classes — approximate as non-whitespace
                                    i += class_len;
                                    out.push_str("\\S");
                                }
                                _ => {
                                    // No valid syntax-class char follows; treat as bare \S
                                    out.push_str("\\S");
                                }
                            }
                        } else {
                            out.push_str("\\S");
                        }
                    }
                    'c' => {
                        i += 1 + next_len;
                        if i < len {
                            let (_, class_len) =
                                next_char_at(pattern, i).expect("byte index must be char boundary");
                            i += class_len;
                        }
                        // GNU Emacs category regexps are implemented in C and depend on
                        // the active category table. Rust's `regex` backend has no
                        // equivalent dynamic character-category predicate, so approximate
                        // category escapes as non-ASCII until the native engine is ported.
                        out.push_str("[^\\x00-\\x7F]");
                    }
                    // \= (match at point) → \A (match at start of search region)
                    '=' => {
                        out.push_str("\\A");
                        i += 1 + next_len;
                    }
                    // Known escape sequences — pass through
                    'w' | 'W' | 'b' | 'B' | 'd' | 'D' | 'n' | 't' | 'r' => {
                        out.push('\\');
                        out.push(next);
                        i += 1 + next_len;
                    }
                    // Literal backslash
                    '\\' => {
                        out.push_str("\\\\");
                        i += 1 + next_len;
                    }
                    // Anything else after `\` — pass through the escape
                    _ => {
                        if next.is_ascii() {
                            out.push('\\');
                        }
                        out.push(next);
                        i += 1 + next_len;
                    }
                }
            }
            // Lone trailing backslash — pass through
            '\\' => {
                out.push('\\');
                i += 1;
            }
            // All other chars — pass through as-is
            _ => {
                out.push(ch);
                i += 1;
            }
        }
    }

    out
}

fn trivial_regexp_p(pattern: &[u8]) -> bool {
    // Issue #131: pattern is Emacs internal-encoding bytes; every regex
    // metacharacter is ASCII (< 0x80) and UTF-8 / eight-bit bytes are >= 0x80,
    // so scanning raw bytes never false-matches a metacharacter.
    let mut i = 0;
    while i < pattern.len() {
        match pattern[i] {
            b'.' | b'*' | b'+' | b'?' | b'[' | b'^' | b'$' => return false,
            b'\\' => {
                i += 1;
                let Some(&next) = pattern.get(i) else {
                    return false;
                };
                match next {
                    b'|' | b'(' | b')' | b'`' | b'\'' | b'b' | b'B' | b'<' | b'>' | b'w' | b'W'
                    | b's' | b'S' | b'=' | b'{' | b'}' | b'_' | b'c' | b'C' | b'1' | b'2'
                    | b'3' | b'4' | b'5' | b'6' | b'7' | b'8' | b'9' | b'n' | b't' | b'r' => {
                        return false;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        i += 1;
    }
    true
}

fn literal_from_trivial_regexp(pattern: &[u8]) -> Option<Vec<u8>> {
    if !trivial_regexp_p(pattern) {
        return None;
    }

    let mut out = Vec::with_capacity(pattern.len());
    let mut pos = 0;
    while pos < pattern.len() {
        let (code, len) = neovm_value::emacs_char::string_char(&pattern[pos..]);
        if code.code() == '\\' as u32 {
            pos += len;
            if pos >= pattern.len() {
                return None;
            }
            let (_next, next_len) = neovm_value::emacs_char::string_char(&pattern[pos..]);
            out.extend_from_slice(&pattern[pos..pos + next_len]);
            pos += next_len;
        } else {
            out.extend_from_slice(&pattern[pos..pos + len]);
            pos += len;
        }
    }
    Some(out)
}

/// Issue #131: build the multibyte `LispString` to compile a search pattern from
/// (GNU/the old `from_utf8` path always compiled multibyte; a unibyte pattern
/// promotes its raw bytes to eight-bit characters).
#[allow(dead_code)] // crate-private raw search seam exercised by unit tests
fn pattern_for_compile(pattern: &LispString) -> LispString {
    if pattern.is_multibyte() {
        LispString::from_emacs_bytes(pattern.as_bytes().to_vec())
    } else {
        LispString::from_emacs_bytes(neovm_value::emacs_char::str_to_multibyte(
            pattern.as_bytes(),
        ))
    }
}

#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
fn compile_search_pattern(
    pattern: &LispString,
    case_fold: bool,
) -> Result<CompiledSearchPattern, String> {
    compile_search_pattern_with_posix(pattern, case_fold, false, &DefaultSyntaxLookup)
}

/// Compile PATTERN for a `posix-*` search builtin.
///
/// GNU's `posix-looking-at`, `posix-search-forward`, `posix-search-backward`,
/// and `posix-string-match` all pass `posix=1` to the underlying
/// `looking_at_1` / `search_buffer` / `string_match_1` helpers
/// (see GNU `src/search.c:Fposix_looking_at` etc.). That flag is then
/// threaded through `compile_pattern` into `regex_compile` and
/// ultimately into `re_match_2_internal`, where the POSIX longest-
/// match algorithm (regex-emacs.c:4143-4344, 5278) kicks in.
///
/// Neomacs's `compile_search_pattern` used to hardcode `posix=false`
/// on the call to `regex_emacs::regex_compile`, which is audit
/// finding #2 in `drafts/regex-search-audit.md`. Callers that want
/// POSIX semantics must go through this helper. The pattern cache is
/// keyed on `(posix, case_fold, pattern)` so a non-POSIX entry never
/// satisfies a POSIX request or vice versa.
#[cfg_attr(feature = "test-support", visibility::make(pub))]
fn compile_search_pattern_with_posix(
    pattern: &LispString,
    case_fold: bool,
    posix: bool,
    syntax: &dyn SyntaxLookup,
) -> Result<CompiledSearchPattern, String> {
    let syntax_key = syntax.cache_key();
    if let Some(cached) = crate::emacs_core::substrate_hooks::time_op(
        crate::emacs_core::substrate_hooks::TextPerfOp::RegexCompileHit,
        || {
            SEARCH_PATTERN_CACHE.with(|cache| {
                let mut cache = cache.borrow_mut();
                let index = cache.iter().position(
                    |(
                        cached_posix,
                        cached_case_fold,
                        cached_multibyte,
                        cached_pattern,
                        cached_syntax_key,
                        _,
                    )| {
                        *cached_posix == posix
                            && *cached_case_fold == case_fold
                            && *cached_multibyte == pattern.is_multibyte()
                            && cached_pattern.as_slice() == pattern.as_bytes()
                            && syntax_key_matches(*cached_syntax_key, syntax_key)
                    },
                )?;
                // Same MRU relink as the Lisp-pattern cache above.
                cache[..=index].rotate_right(1);
                Some(cache[0].5.clone())
            })
        },
    ) {
        return Ok(cached);
    }

    let compiled = crate::emacs_core::substrate_hooks::time_op(
        crate::emacs_core::substrate_hooks::TextPerfOp::RegexCompileMiss,
        || {
            // Use the GNU-translated engine for all patterns.
            // Only optimize plain literals (no regex metacharacters).
            // A trivial literal is unaffected by POSIX vs non-POSIX
            // semantics because there is nothing to backtrack over,
            // so we can keep the Literal fast-path even when posix
            // is requested.
            if let Some(literal) = literal_from_trivial_regexp(pattern.as_bytes())
                && (!case_fold || literal.is_ascii())
            {
                Ok(CompiledSearchPattern::Literal(literal))
            } else {
                regex_emacs::regex_compile_lisp(pattern, posix, case_fold)
                    .map_err(|e| e.message)
                    .map(|mut cp| {
                        // `used_syntax`: the fastmap bakes ASCII
                        // membership of `[[:word:]]`/`[[:space:]]`.
                        // `regex_compile_lisp` baked the standard
                        // mapping; rebake against the active table
                        // (GNU bakes the buffer table directly at
                        // compile time, regex-emacs.c:2081-2092).
                        if cp.used_syntax && syntax_key != SyntaxCacheKey::Standard {
                            regex_emacs::recompute_fastmap(&mut cp, syntax);
                        }
                        CompiledSearchPattern::Emacs(Rc::new(cp))
                    })
            }
        },
    )?;

    // GNU `compile_pattern_1`: `cp->syntax_table = cp->buf.used_syntax
    // ? BVAR (current_buffer, syntax_table) : Qt;` — only patterns whose
    // compiled artifacts hardcode table content get the syntax axis.
    let entry_syntax_key = match &compiled {
        CompiledSearchPattern::Emacs(cp) if cp.used_syntax => Some(syntax_key),
        _ => None,
    };

    SEARCH_PATTERN_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.insert(
            0,
            (
                posix,
                case_fold,
                pattern.is_multibyte(),
                pattern.as_bytes().to_vec(),
                entry_syntax_key,
                compiled.clone(),
            ),
        );
        if cache.len() > SEARCH_PATTERN_CACHE_SIZE {
            cache.truncate(SEARCH_PATTERN_CACHE_SIZE);
        }
    });

    Ok(compiled)
}

#[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn compile_lisp_pattern_with_posix(
    pattern: &LispString,
    case_fold: bool,
    posix: bool,
    target_multibyte: bool,
) -> Result<Rc<CompiledPattern>, String> {
    compile_lisp_pattern_with_posix_translation(
        pattern,
        case_fold,
        posix,
        target_multibyte,
        None,
        &DefaultSyntaxLookup,
    )
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
fn compile_lisp_pattern_with_posix_translation(
    pattern: &LispString,
    case_fold: bool,
    posix: bool,
    target_multibyte: bool,
    // The case-canon CHAR-TABLE, not a built CaseTranslation: a
    // CaseTranslation is a 1KB memo the cache-hit path never reads, and
    // building + cloning one per search call was ~170 Ir of pure waste.
    // The compiled pattern (cached) owns the built translation instead,
    // so its memo warms across calls.
    translation_table: Option<neovm_value::value::Value>,
    syntax: &dyn SyntaxLookup,
) -> Result<Rc<CompiledPattern>, String> {
    // The standard translation's cache key is a constant (its table is
    // None), so the cache probe never needs the table built; materializing
    // it copied a 1KB byte map per call, cache hits included. Build it on
    // the miss path only.
    let translation_key = if case_fold {
        Some(translation_table.map_or(0, |table| table.bits()))
    } else {
        None
    };
    let syntax_key = syntax.cache_key();
    let mode = syntax.symbol_mode();
    let target_key = RegexTargetKey::new(target_multibyte, mode);

    if let Some(cached) = crate::emacs_core::substrate_hooks::time_op(
        crate::emacs_core::substrate_hooks::TextPerfOp::RegexCompileHit,
        || {
            LISP_REGEX_PATTERN_CACHE.with(|cache| {
                let mut cache = cache.borrow_mut();
                let bytes = pattern.as_bytes();
                // Length first rejects most candidates before flags or bytes.
                let matches = |entry: &LispRegexPatternCacheEntry| {
                    entry.pattern.len() == bytes.len()
                        && entry.posix == posix
                        && entry.case_fold == case_fold
                        && entry.translation_key == translation_key
                        && entry.pattern_multibyte == pattern.is_multibyte()
                        && entry.target_key == target_key
                        && syntax_key_matches(entry.syntax_key, syntax_key)
                        && entry.pattern.as_slice() == bytes
                };
                let index = cache.iter().position(|entry| matches(entry))?;
                // 校验编译期绑定的 `case-canon-table` 是否已被原地修改（1 次 relaxed load），
                // 彻底修复 #1298 缓存冻结并淘汰陈旧 fastmap/prefilter/bytecode。
                if !cache[index].compiled.translation_is_fresh() {
                    cache.remove(index);
                    return None;
                }
                if index != 0 {
                    cache[..=index].rotate_right(1);
                }
                Some(cache[0].compiled.clone())
            })
        },
    ) {
        return Ok(cached);
    }
    let effective_translation = if case_fold {
        translation_table
            .map(|table| CaseTranslation::from_char_table_with_symbols(table, mode))
            .or_else(|| Some(CaseTranslation::standard()))
    } else {
        None
    };
    let mut compiled = crate::emacs_core::substrate_hooks::time_op(
        crate::emacs_core::substrate_hooks::TextPerfOp::RegexCompileMiss,
        || {
            regex_emacs::regex_compile_lisp_with_translation(pattern, posix, effective_translation)
                .map_err(|e| e.message)
        },
    )?;
    compiled.target_multibyte = target_multibyte;
    // Rebake the fastmap of `[[:word:]]`/`[[:space:]]` patterns against
    // the active syntax table (GNU compiles them with the buffer table
    // directly; see `compile_search_pattern_with_posix`).
    if compiled.used_syntax && syntax_key != SyntaxCacheKey::Standard {
        regex_emacs::recompute_fastmap(&mut compiled, syntax);
    }
    let entry_syntax_key = compiled.used_syntax.then_some(syntax_key);
    let compiled = Rc::new(compiled);

    LISP_REGEX_PATTERN_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.insert(
            0,
            Box::new(LispRegexPatternCacheEntry {
                posix,
                case_fold,
                translation_key,
                pattern_multibyte: pattern.is_multibyte(),
                target_key,
                pattern: pattern.as_bytes().to_vec(),
                syntax_key: entry_syntax_key,
                compiled: compiled.clone(),
            }),
        );
        cache.truncate(LISP_REGEX_PATTERN_CACHE_SIZE);
    });
    Ok(compiled)
}

/// Classify a Lisp regexp using the same compilation and cache path as a
/// subsequent buffer search, returned together with the compiled pattern
/// the classification was read from.
///
/// GNU's matcher can call `internal--syntax-propertize` lazily from
/// `UPDATE_SYNTAX_TABLE_*`.  Neomacs cannot run re-entrant Lisp while its Rust
/// matcher holds a buffer borrow, so evaluator-facing search builtins use this
/// classification to prepare syntax properties before entering the matcher.
///
/// Handing back the compiled pattern lets a caller that goes on to match pass
/// it straight to `looking_at_compiled` instead of probing the pattern cache
/// a second time (~300 Ir per probe; `looking-at` did it twice per call).
/// GNU's `Flooking_at` compiles once (`compile_pattern`) and matches with
/// that.
#[doc(hidden)]
pub fn buffer_regexp_syntax_dependency_compiled_with_symbols(
    buf: &Buffer,
    pattern: &LispString,
    case_fold: bool,
    posix: bool,
    mode: SymbolMode,
) -> Result<(BufferRegexpSyntaxDependency, Rc<CompiledPattern>), String> {
    let syntax = buffer_syntax_lookup_with_word_boundary(
        buf,
        regex_emacs::WordBoundaryLookup::default().with_symbol_mode(mode),
    );
    let compiled = compile_lisp_pattern_with_posix_translation(
        pattern,
        case_fold,
        posix,
        buf.get_multibyte(),
        buffer_search_translation_table_with_symbols(buf, case_fold, mode),
        &syntax,
    )?;
    let dependency = if compiled.uses_syntax {
        BufferRegexpSyntaxDependency::BufferSyntaxDependent
    } else {
        BufferRegexpSyntaxDependency::SyntaxIndependent
    };
    Ok((dependency, compiled))
}

/// The [`buffer_regexp_syntax_dependency_compiled_with_symbols`] classification plus the
/// pattern's finite maximum per-attempt span in characters (`None` when
/// unbounded), for callers that can propertize a bounded window instead of
/// the whole tail.
#[doc(hidden)]
pub fn buffer_regexp_syntax_dependency_and_span(
    buf: &Buffer,
    pattern: &LispString,
    case_fold: bool,
    posix: bool,
) -> Result<(BufferRegexpSyntaxDependency, Option<usize>), String> {
    let syntax = buffer_syntax_lookup(buf);
    let compiled = compile_lisp_pattern_with_posix_translation(
        pattern,
        case_fold,
        posix,
        buf.get_multibyte(),
        buffer_search_translation_table(buf, case_fold),
        &syntax,
    )?;
    let dependency = if compiled.uses_syntax {
        BufferRegexpSyntaxDependency::BufferSyntaxDependent
    } else {
        BufferRegexpSyntaxDependency::SyntaxIndependent
    };
    let span = regex_emacs::pattern_max_match_chars(&compiled);
    Ok((dependency, span))
}

#[cfg(test)]
fn string_char_match_data(searched_string: SearchedString, byte_md: EngineMatchData) -> MatchData {
    byte_md.publish_string(searched_string)
}

fn single_group_match_data(start: usize, end: usize) -> EngineMatchData {
    EngineMatchData::new(gnu_single_group_vec(Some(MatchGroup::new(start, end))))
}

/// ASCII 字节背景频率估计（值越小越稀有），供大小写折叠 SIMD 扫描挑选稀有锚点。
/// 参考英文文本、代码与日志语料，降低 `memchr`/`memchr2` 的假阳性回调次数。
const ASCII_BYTE_FREQ_RANK: [u8; 128] = [
    // 0x00..0x0F: 控制字符极稀有，\t(0x09)/\n(0x0A)/\r(0x0D) 较常见
    10, 10, 10, 10, 10, 10, 10, 10, 10, 150, 225, 10, 10, 140, 10, 10,
    // 0x10..0x1F
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    // 0x20..0x2F: ' ' ! " # $ % & ' ( ) * + , - . /
    255, 35, 95, 45, 35, 35, 40, 75, 120, 120, 60, 50, 145, 190, 190, 160,
    // 0x30..0x3F: 0..9 : ; < = > ?
    205, 185, 175, 155, 150, 150, 145, 140, 145, 145, 205, 95, 65, 115, 70, 35,
    // 0x40..0x4F: @ A B C D E F G H I J K L M N O
    40, 120, 55, 90, 85, 130, 60, 60, 70, 110, 20, 35, 85, 75, 100, 100,
    // 0x50..0x5F: P Q R S T U V W X Y Z [ \ ] ^ _
    80, 15, 100, 105, 115, 70, 35, 55, 20, 45, 15, 135, 50, 135, 25, 125,
    // 0x60..0x6F: ` a b c d e f g h i j k l m n o
    25, 215, 95, 145, 155, 240, 110, 105, 140, 205, 25, 55, 155, 120, 195, 200,
    // 0x70..0x7F: p q r s t u v w x y z { | } ~ DEL
    130, 20, 190, 190, 225, 135, 60, 95, 35, 90, 20, 70, 45, 70, 30, 10,
];

/// 在 `ascii_fold[0..128]` 中枚举所有折叠后等于 `canon` 的 ASCII 字节（至多 2 个；超过则返回 `None`）。
#[inline]
fn ascii_anchors_from_fold(ascii_fold: &[u32; 128], canon: u32) -> Option<(usize, [u8; 2])> {
    let mut anchors = [0u8; 2];
    let mut n = 0usize;
    for (b, &folded) in ascii_fold.iter().enumerate() {
        if folded == canon {
            if n == 2 {
                return None;
            }
            anchors[n] = b as u8;
            n += 1;
        }
    }
    Some((n, anchors))
}

#[inline]
fn anchor_rarity_score(count: usize, anchors: [u8; 2]) -> u16 {
    match count {
        0 => 0,
        1 => ASCII_BYTE_FREQ_RANK[anchors[0] as usize] as u16,
        _ => {
            // 大小写字母对在同一位置互斥出现，总命中率约等于高频项 + 低频项/3；
            // AVX2 `memchr2` 吞吐与单字节 `memchr` 相近，故不额外加惩罚避免误选日志高频标点如 `:`。
            let r0 = ASCII_BYTE_FREQ_RANK[anchors[0] as usize] as u16;
            let r1 = ASCII_BYTE_FREQ_RANK[anchors[1] as usize] as u16;
            r0.max(r1) + r0.min(r1) / 3
        }
    }
}

/// 折叠字面量预编译计划（纯值结构，无 GC 指针，可安全缓存在线程局部 4-slot 缓存中）。
struct PreparedFoldPlan {
    multibyte: bool,
    /// 经 `trt.translate` 规范化后的模式字符码点序列。
    pat: smallvec::SmallVec<[u32; 32]>,
    /// 0..128 的 ASCII 折叠表（供混合路径 L1 快速查表）。
    ascii_fold: [u32; 128],
    /// 0..256 的字节折叠表：0..128 为 `ascii_fold[b]`，128..256 为 `u32::MAX` 哨兵
    /// （在 `ascii_only_byte_lane` 或纯 ASCII 块上免分支查表）。
    ascii_fold_256: [u32; 256],
    /// 首字符 `pat[0]` 的 ASCII 原像锚点（0/1/2 个；>=3 个为 `None`）。
    first_anchors: Option<(usize, [u8; 2])>,
    /// 纯字节快路径选出的最稀有锚点 `(pat_idx, count, anchors)`（`count` 为 1 或 2）。
    rare_anchor: Option<(usize, usize, [u8; 2])>,
    /// 模式中是否存在任何在 0..128 中没有原像的字符；为 true 时，任何纯 ASCII 整叶都不可能匹配。
    any_char_non_ascii_only: bool,
    /// 模式纯 ASCII 且整个 `trt` 对 ASCII 目标不存在非 ASCII 原像（无 `K->k` / `ſ->s` 等）：
    /// 此时即使文本含非 ASCII 字节，也可整叶直走纯字节 SIMD + KMP 路径。
    ascii_only_byte_lane: bool,
    /// 模式中每个字符在当前表下均为单元素等价类（如纯中文、数字、符号），
    /// 此时折叠搜索在数学上 100% 等价于精确字节搜索，可直接走 `RopeCursor::find_bytes_*`。
    all_chars_case_invariant: bool,
    /// 是否已在 `span >= CHAR_TABLE_WALK_MIN_SPAN` 条件下探测过 `ascii_preimage`。
    walked_preimage: bool,
}

const FOLD_LITERAL_PLAN_CACHE_CAP: usize = 4;
const FOLD_LITERAL_PLAN_CACHE_MAX_BYTES: usize = 64;

#[derive(Clone)]
enum FoldPlanValidity {
    /// `CaseTranslation::standard()`（无 Lisp 表，永不失效）。
    Static,
    /// 单张 `CharTable` 的 `WatchSignal` 凭据（写其它表 0 误杀，GC 回收自动唤醒防 ABA）。
    Watched {
        sig: neovm_value::tagged::gc::WatchSignal,
        epoch: u64,
    },
    /// 无堆兜底（全局 `char_table_write_tick`）。
    Tick(u64),
}

impl FoldPlanValidity {
    #[inline]
    fn is_valid(&self) -> bool {
        match self {
            Self::Static => true,
            Self::Watched { sig, epoch } => sig.epoch() == *epoch,
            Self::Tick(tick) => crate::emacs_core::chartable::char_table_write_tick() == *tick,
        }
    }
}

struct FoldLiteralPlanCacheEntry {
    table_bits: usize,
    validity: FoldPlanValidity,
    symbol_mode: SymbolMode,
    multibyte: bool,
    literal: smallvec::SmallVec<[u8; 64]>,
    plan: Rc<PreparedFoldPlan>,
}

impl PreparedFoldPlan {
    fn build(literal: &[u8], multibyte: bool, trt: &CaseTranslation, total_span: usize) -> Self {
        let mut ascii_fold = [0u32; 128];
        let mut ascii_fold_256 = [u32::MAX; 256];
        for b in 0..128usize {
            let folded = trt.translate(b as u32);
            ascii_fold[b] = folded;
            ascii_fold_256[b] = folded;
        }

        let mut pat = smallvec::SmallVec::<[u32; 32]>::new();
        let mut all_chars_case_invariant = !literal.is_empty();
        let mut i = 0usize;
        while i < literal.len() {
            let b = literal[i];
            if b < 0x80 {
                let code = b as u32;
                pat.push(ascii_fold[b as usize]);
                if all_chars_case_invariant && !trt.char_is_case_invariant(code) {
                    all_chars_case_invariant = false;
                }
                i += 1;
            } else {
                let (code, len) = next_char_at(literal, i, multibyte);
                pat.push(trt.translate(code));
                if all_chars_case_invariant && !trt.char_is_case_invariant(code) {
                    all_chars_case_invariant = false;
                }
                i += len;
            }
        }

        let walked_preimage = total_span >= regex_emacs::CHAR_TABLE_WALK_MIN_SPAN;
        let ascii_only_byte_lane = literal.is_ascii()
            && trt.ascii_preimage_for_span(total_span) == regex_emacs::AsciiPreimage::AsciiOnly;

        let mut first_anchors = None;
        let mut rare_anchor: Option<(usize, usize, [u8; 2])> = None;
        let mut best_score = u16::MAX;
        let mut any_char_non_ascii_only = false;

        for (idx, &pc) in pat.iter().enumerate() {
            let anchors = ascii_anchors_from_fold(&ascii_fold, pc);
            if idx == 0 {
                first_anchors = anchors;
            }
            match anchors {
                Some((0, _)) => {
                    any_char_non_ascii_only = true;
                }
                Some((count, bytes)) => {
                    let score = anchor_rarity_score(count, bytes);
                    if score < best_score {
                        best_score = score;
                        rare_anchor = Some((idx, count, bytes));
                    }
                }
                None => {}
            }
        }

        Self {
            multibyte,
            pat,
            ascii_fold,
            ascii_fold_256,
            first_anchors,
            rare_anchor,
            any_char_non_ascii_only,
            ascii_only_byte_lane,
            all_chars_case_invariant,
            walked_preimage: walked_preimage || ascii_only_byte_lane || all_chars_case_invariant,
        }
    }

    /// 优先复用线程局部 4-slot 缓存中的预编译折叠计划，由单表 `WatchSignal` 驱动精准失效，
    /// 消除全局 `CHAR_TABLE_WRITE_TICK` 误杀并同步根治 #1298 原地修改 `case-canon-table` 漏失效。
    fn cached_or_build(
        literal: &[u8],
        multibyte: bool,
        trt: &CaseTranslation,
        total_span: usize,
    ) -> Rc<Self> {
        if literal.len() > FOLD_LITERAL_PLAN_CACHE_MAX_BYTES {
            return Rc::new(Self::build(literal, multibyte, trt, total_span));
        }
        let table_bits = trt.table_identity_bits();
        let symbol_mode = trt.symbol_mode();
        let need_walk = total_span >= regex_emacs::CHAR_TABLE_WALK_MIN_SPAN;

        FOLD_LITERAL_PLAN_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            if let Some(pos) = cache.iter().position(|e| {
                e.table_bits == table_bits
                    && e.symbol_mode == symbol_mode
                    && e.multibyte == multibyte
                    && e.literal.as_slice() == literal
            }) {
                if cache[pos].validity.is_valid() {
                    if !need_walk || cache[pos].plan.walked_preimage {
                        if pos > 0 {
                            let entry = cache.remove(pos);
                            cache.insert(0, entry);
                        }
                        return cache[0].plan.clone();
                    }
                    let plan = Rc::new(Self::build(literal, multibyte, trt, total_span));
                    cache[pos].plan = plan.clone();
                    if pos > 0 {
                        let entry = cache.remove(pos);
                        cache.insert(0, entry);
                    }
                    return plan;
                }
                cache.remove(pos);
            }
            // R2 -> R3：先捕获已重装的单表监听凭据，再构建计划。
            let validity = if table_bits == 0 {
                FoldPlanValidity::Static
            } else if let Some((sig, epoch)) = trt.whole_watch_snapshot() {
                FoldPlanValidity::Watched { sig, epoch }
            } else {
                FoldPlanValidity::Tick(crate::emacs_core::chartable::char_table_write_tick())
            };
            let plan = Rc::new(Self::build(literal, multibyte, trt, total_span));
            if validity.is_valid() {
                if cache.len() >= FOLD_LITERAL_PLAN_CACHE_CAP {
                    cache.pop();
                }
                let mut key_bytes = smallvec::SmallVec::<[u8; 64]>::new();
                key_bytes.extend_from_slice(literal);
                cache.insert(
                    0,
                    FoldLiteralPlanCacheEntry {
                        table_bits,
                        validity,
                        symbol_mode,
                        multibyte,
                        literal: key_bytes,
                        plan: plan.clone(),
                    },
                );
            }
            plan
        })
    }
}

/// 绑定了当前搜索 `CaseTranslation` 的折叠字面量执行视图。
struct PreparedFoldLiteral<'a> {
    plan: &'a PreparedFoldPlan,
    trt: &'a CaseTranslation,
}

impl<'a> PreparedFoldLiteral<'a> {
    #[inline]
    fn from_plan(plan: &'a PreparedFoldPlan, trt: &'a CaseTranslation) -> Self {
        Self { plan, trt }
    }

    #[inline]
    fn nchars(&self) -> usize {
        self.plan.pat.len()
    }

    #[inline]
    fn multibyte(&self) -> bool {
        self.plan.multibyte
    }

    /// 接缝快速剪枝：判断 `left_tail` 中是否可能存在跨界匹配的起始字符。
    /// 返回 `false` 时，数学上保证不存在任何以 `left_tail` 内字符开头的匹配。
    #[inline]
    fn left_tail_may_start_match(&self, left_tail: &[u8]) -> bool {
        if left_tail.is_empty() {
            return false;
        }
        if !self.plan.ascii_only_byte_lane && !left_tail.is_ascii() {
            return true;
        }
        match self.plan.first_anchors {
            Some((0, _)) => false,
            Some((1, [a, _])) => memchr::memchr(a, left_tail).is_some(),
            Some((_, [a, b])) => memchr::memchr2(a, b, left_tail).is_some(),
            None => true,
        }
    }

    /// 在 `text[at..]` 处逐字符折叠校验 `self.plan.pat`，匹配成功返回结束字节偏移。
    #[inline]
    fn match_at(&self, text: &[u8], at: usize) -> Option<usize> {
        let mut ti = at;
        for &pc in &self.plan.pat {
            if ti >= text.len() {
                return None;
            }
            let b = text[ti];
            if b < 0x80 {
                if self.plan.ascii_fold[b as usize] != pc {
                    return None;
                }
                ti += 1;
            } else {
                let (code, len) = next_char_at(text, ti, self.plan.multibyte);
                if self.trt.translate(code) != pc {
                    return None;
                }
                ti += len;
            }
        }
        Some(ti)
    }

    /// 纯字节快路径（`ascii_only_byte_lane` 或 `text.is_ascii()`）的逐字节验证。
    #[inline]
    fn byte_lane_verify(&self, haystack: &[u8], start: usize) -> (bool, usize) {
        let pat = &self.plan.pat;
        let fold = &self.plan.ascii_fold_256;
        let m = pat.len();
        // 先核对首末两字节以快速过滤常见碰撞
        if fold[haystack[start] as usize] != pat[0] {
            return (false, 1);
        }
        if m > 1 && fold[haystack[start + m - 1] as usize] != pat[m - 1] {
            return (false, 2);
        }
        let mut used = 2usize;
        for i in 1..m.saturating_sub(1) {
            used += 1;
            if fold[haystack[start + i] as usize] != pat[i] {
                return (false, used);
            }
        }
        (true, used)
    }

    /// 保证 O(n + m) 的正向 KMP 兜底（用于对抗性重复输入或 >=3 ASCII 锚点的特殊表）。
    fn byte_lane_find_kmp(&self, haystack: &[u8]) -> Option<usize> {
        let pat = &self.plan.pat;
        let fold = &self.plan.ascii_fold_256;
        let m = pat.len();
        if m == 0 {
            return Some(0);
        }
        if m > haystack.len() {
            return None;
        }
        let mut table: smallvec::SmallVec<[usize; 32]> = smallvec::smallvec![0usize; m];
        let mut k = 0usize;
        for i in 1..m {
            let b = pat[i];
            while k > 0 && pat[k] != b {
                k = table[k - 1];
            }
            if pat[k] == b {
                k += 1;
            }
            table[i] = k;
        }
        let mut k = 0usize;
        for (i, &hb) in haystack.iter().enumerate() {
            let hb = fold[hb as usize];
            while k > 0 && pat[k] != hb {
                k = table[k - 1];
            }
            if pat[k] == hb {
                k += 1;
                if k == m {
                    return Some(i + 1 - m);
                }
            }
        }
        None
    }

    /// 保证 O(n + m) 的反向 KMP 兜底。
    fn byte_lane_rfind_kmp(&self, haystack: &[u8]) -> Option<usize> {
        let pat = &self.plan.pat;
        let fold = &self.plan.ascii_fold_256;
        let n = haystack.len();
        let m = pat.len();
        if m == 0 {
            return Some(n);
        }
        if m > n {
            return None;
        }
        let mut table: smallvec::SmallVec<[usize; 32]> = smallvec::smallvec![0usize; m];
        let mut k = 0usize;
        for i in 1..m {
            let b = pat[m - 1 - i];
            while k > 0 && pat[m - 1 - k] != b {
                k = table[k - 1];
            }
            if pat[m - 1 - k] == b {
                k += 1;
            }
            table[i] = k;
        }
        let mut k = 0usize;
        for i in 0..n {
            let hb = fold[haystack[n - 1 - i] as usize];
            while k > 0 && pat[m - 1 - k] != hb {
                k = table[k - 1];
            }
            if pat[m - 1 - k] == hb {
                k += 1;
                if k == m {
                    return Some(n - 1 - i);
                }
            }
        }
        None
    }

    /// 纯字节快路径正向搜索（稀有锚点 SIMD + KMP 线性兜底）。
    fn byte_lane_find(&self, haystack: &[u8]) -> Option<usize> {
        let m = self.plan.pat.len();
        if m == 0 {
            return Some(0);
        }
        let n = haystack.len();
        if m > n || self.plan.any_char_non_ascii_only {
            return None;
        }
        let Some((rare_idx, count, anchors)) = self.plan.rare_anchor else {
            return self.byte_lane_find_kmp(haystack);
        };
        let lo = anchors[0];
        let up = if count == 2 { anchors[1] } else { lo };
        let max_start = n - m;
        let search_end = max_start + rare_idx + 1;
        let mut budget = n.saturating_mul(2).saturating_add(256);
        let mut at = 0usize;
        while at <= max_start {
            let slice = &haystack[at + rare_idx..search_end];
            let rel = if lo == up {
                memchr::memchr(lo, slice)
            } else {
                memchr::memchr2(lo, up, slice)
            };
            let Some(rel) = rel else {
                return None;
            };
            let start = at + rel;
            if m == 1 {
                return Some(start);
            }
            let (ok, used) = self.byte_lane_verify(haystack, start);
            if ok {
                return Some(start);
            }
            budget = budget.saturating_sub(used);
            if budget == 0 {
                return self
                    .byte_lane_find_kmp(&haystack[start..])
                    .map(|found| start + found);
            }
            at = start + 1;
        }
        None
    }

    /// 纯字节快路径反向搜索（稀有锚点 `memrchr`/`memrchr2` SIMD + 反向 KMP 线性兜底）。
    fn byte_lane_rfind(&self, haystack: &[u8]) -> Option<usize> {
        let m = self.plan.pat.len();
        let n = haystack.len();
        if m == 0 {
            return Some(n);
        }
        if m > n || self.plan.any_char_non_ascii_only {
            return None;
        }
        let Some((rare_idx, count, anchors)) = self.plan.rare_anchor else {
            return self.byte_lane_rfind_kmp(haystack);
        };
        let lo = anchors[0];
        let up = if count == 2 { anchors[1] } else { lo };
        let mut budget = n.saturating_mul(2).saturating_add(256);
        let mut upto = n - m + 1;
        while upto > 0 {
            let slice = &haystack[rare_idx..upto + rare_idx];
            let rel = if lo == up {
                memchr::memrchr(lo, slice)
            } else {
                memchr::memrchr2(lo, up, slice)
            };
            let Some(rel) = rel else {
                return None;
            };
            let start = rel;
            if m == 1 {
                return Some(start);
            }
            let (ok, used) = self.byte_lane_verify(haystack, start);
            if ok {
                return Some(start);
            }
            budget = budget.saturating_sub(used);
            if budget == 0 {
                return self.byte_lane_rfind_kmp(&haystack[..start + m]);
            }
            upto = start;
        }
        None
    }

    /// 在整段切片 `text` 上执行正向折叠查找（自动识别整片纯 ASCII / `ascii_only_byte_lane`）。
    fn find(&self, text: &[u8]) -> Option<MatchGroup> {
        let m = self.plan.pat.len();
        if m == 0 {
            return Some(MatchGroup::new(0, 0));
        }
        if text.len() < m {
            return None;
        }
        if self.plan.ascii_only_byte_lane || text.is_ascii() {
            return self
                .byte_lane_find(text)
                .map(|start| MatchGroup::new(start, start + m));
        }
        // 含非 ASCII 字节的混合切片：保留 512B 窗口策略，纯 ASCII 子窗口走首字符锚点 SIMD，
        // 含非 ASCII 字节的子窗口逐字符枚举所有 >=0x80 字节与首字符锚点。
        if let Some((n_anchors, anchors)) = self.plan.first_anchors {
            const WINDOW: usize = 512;
            let mut at = 0usize;
            let limit = text.len() - m + 1;
            while at < limit {
                let wend = at.saturating_add(WINDOW).min(limit);
                let window = &text[at..wend];
                if window.is_ascii() {
                    let hit = match n_anchors {
                        0 => None,
                        1 => memchr::memchr(anchors[0], window),
                        _ => memchr::memchr2(anchors[0], anchors[1], window),
                    };
                    match hit {
                        Some(rel) => {
                            let cand = at + rel;
                            if let Some(end) = self.match_at(text, cand) {
                                return Some(MatchGroup::new(cand, end));
                            }
                            at = cand + 1;
                        }
                        None => at = wend,
                    }
                } else {
                    let mut wat = at;
                    while wat < wend {
                        let b = text[wat];
                        if b < 0x80 {
                            if ((n_anchors >= 1 && b == anchors[0])
                                || (n_anchors == 2 && b == anchors[1]))
                                && let Some(end) = self.match_at(text, wat)
                            {
                                return Some(MatchGroup::new(wat, end));
                            }
                            wat += 1;
                        } else {
                            if let Some(end) = self.match_at(text, wat) {
                                return Some(MatchGroup::new(wat, end));
                            }
                            let (_code, len) = next_char_at(text, wat, self.plan.multibyte);
                            wat += len;
                        }
                    }
                    at = wat;
                }
            }
            return None;
        }
        // 特殊表（>=3 个 ASCII 映射到 pat[0]）：逐字符遍历。
        let mut at = 0usize;
        let limit = text.len() - m + 1;
        while at < limit {
            if let Some(end) = self.match_at(text, at) {
                return Some(MatchGroup::new(at, end));
            }
            let b = text[at];
            if b < 0x80 {
                at += 1;
            } else {
                let (_code, len) = next_char_at(text, at, self.plan.multibyte);
                at += len;
            }
        }
        None
    }

    /// 在整段切片 `text` 上执行反向折叠查找（返回最靠右匹配）。
    fn rfind(&self, text: &[u8]) -> Option<MatchGroup> {
        let m = self.plan.pat.len();
        if m == 0 {
            return Some(MatchGroup::new(text.len(), text.len()));
        }
        if text.len() < m {
            return None;
        }
        if self.plan.ascii_only_byte_lane || text.is_ascii() {
            return self
                .byte_lane_rfind(text)
                .map(|start| MatchGroup::new(start, start + m));
        }
        let max_wend = text.len() - m + 1;
        let Some((n_anchors, anchors)) = self.plan.first_anchors else {
            let mut last = None;
            let mut at = 0usize;
            while at < max_wend {
                if let Some(end) = self.match_at(text, at) {
                    last = Some(MatchGroup::new(at, end));
                }
                let b = text[at];
                if b < 0x80 {
                    at += 1;
                } else {
                    let (_code, len) = next_char_at(text, at, self.plan.multibyte);
                    at += len;
                }
            }
            return last;
        };
        const WINDOW: usize = 512;
        let mut wend = max_wend;
        while wend > 0 {
            let mut wstart = wend.saturating_sub(WINDOW);
            if self.plan.multibyte {
                let mut steps = 0usize;
                while wstart > 0 && steps < 5 && text[wstart] & 0xC0 == 0x80 {
                    wstart -= 1;
                    steps += 1;
                }
            }
            let window = &text[wstart..wend];
            if window.is_ascii() {
                let mut upto = window.len();
                while upto > 0 {
                    let rel = match n_anchors {
                        0 => None,
                        1 => memchr::memrchr(anchors[0], &window[..upto]),
                        _ => memchr::memrchr2(anchors[0], anchors[1], &window[..upto]),
                    };
                    let Some(rel) = rel else { break };
                    let cand = wstart + rel;
                    if let Some(end) = self.match_at(text, cand) {
                        return Some(MatchGroup::new(cand, end));
                    }
                    upto = rel;
                }
            } else {
                let mut cands: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
                let mut wat = wstart;
                while wat < wend {
                    let b = text[wat];
                    if b < 0x80 {
                        if (n_anchors >= 1 && b == anchors[0])
                            || (n_anchors == 2 && b == anchors[1])
                        {
                            cands.push(wat);
                        }
                        wat += 1;
                    } else {
                        cands.push(wat);
                        let (_code, len) = next_char_at(text, wat, self.plan.multibyte);
                        wat += len;
                    }
                }
                for &cand in cands.iter().rev() {
                    if let Some(end) = self.match_at(text, cand) {
                        return Some(MatchGroup::new(cand, end));
                    }
                }
            }
            wend = wstart;
        }
        None
    }
}

/// Find a literal using the same representation-aware translation as search.
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn literal_find(text: &str, literal: &str, case_fold: bool) -> Option<MatchGroup> {
    literal_find_emacs_bytes(text.as_bytes(), literal.as_bytes(), true, case_fold)
}

/// Decode the next character at byte offset `at`. In a unibyte target every
/// byte is its own character (raw bytes must not be decoded as multibyte leads);
/// in a multibyte target
/// decode one Emacs char.
fn next_char_at(text: &[u8], at: usize, multibyte: bool) -> (u32, usize) {
    if multibyte {
        let (code, len) = neovm_value::emacs_char::string_char(&text[at..]);
        (code.code(), len.max(1))
    } else {
        (text[at] as u32, 1)
    }
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
/// Forward literal search that folds through the buffer's case-canon table
/// (including the installed standard table). GNU's
/// `simple_search` canonicalizes each char through the search `trt`.
fn canon_fold_literal_find(
    text: &[u8],
    literal: &[u8],
    multibyte: bool,
    trt: &CaseTranslation,
) -> Option<MatchGroup> {
    let plan = PreparedFoldPlan::cached_or_build(literal, multibyte, trt, text.len());
    PreparedFoldLiteral::from_plan(&plan, trt).find(text)
}

#[allow(dead_code)]
fn canon_fold_literal_rfind(
    text: &[u8],
    literal: &[u8],
    multibyte: bool,
    trt: &CaseTranslation,
) -> Option<MatchGroup> {
    let plan = PreparedFoldPlan::cached_or_build(literal, multibyte, trt, text.len());
    PreparedFoldLiteral::from_plan(&plan, trt).rfind(text)
}

/// Internal literal seam without an installed buffer table. Folded callers
/// use the matcher's standard translation; public buffer searches select the
/// actual installed case-canon table before reaching this fallback.
fn literal_find_emacs_bytes(
    text: &[u8],
    literal: &[u8],
    multibyte: bool,
    case_fold: bool,
) -> Option<MatchGroup> {
    crate::emacs_core::substrate_hooks::time_op(
        crate::emacs_core::substrate_hooks::TextPerfOp::RegexLiteralFind,
        || {
            if !case_fold {
                return memchr::memmem::find(text, literal)
                    .map(|start| MatchGroup::new(start, start + literal.len()));
            }
            let translation = CaseTranslation::standard();
            let plan =
                PreparedFoldPlan::cached_or_build(literal, multibyte, &translation, text.len());
            PreparedFoldLiteral::from_plan(&plan, &translation).find(text)
        },
    )
}

#[allow(dead_code)]
fn literal_rfind_emacs_bytes(
    text: &[u8],
    literal: &[u8],
    multibyte: bool,
    case_fold: bool,
) -> Option<MatchGroup> {
    crate::emacs_core::substrate_hooks::time_op(
        crate::emacs_core::substrate_hooks::TextPerfOp::RegexLiteralFind,
        || {
            if !case_fold {
                return memchr::memmem::rfind(text, literal)
                    .map(|start| MatchGroup::new(start, start + literal.len()));
            }
            let translation = CaseTranslation::standard();
            let plan =
                PreparedFoldPlan::cached_or_build(literal, multibyte, &translation, text.len());
            PreparedFoldLiteral::from_plan(&plan, &translation).rfind(text)
        },
    )
}

#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
fn next_search_char_boundary(text: &[u8], pos: usize) -> Option<usize> {
    if pos >= text.len() {
        return None;
    }
    let (_code, len) = neovm_value::emacs_char::string_char(&text[pos..]);
    Some(pos + len)
}

// ---------------------------------------------------------------------------
// Buffer search primitives
// ---------------------------------------------------------------------------

/// Bytes a buffer search has copied out of a buffer because the range was not
/// contiguous: the literal [`search_literal_in_buffer`] fallback and
/// [`with_buffer_emacs_bytes`].  Test-only: the literal-search gap tests
/// assert that a search loop copies nothing.
#[cfg(test)]
static SEARCH_COPIED_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// 直接在不可变 [`neovm_edit::buffer::SharedRopeSnapshot`] 上零拷贝执行正则搜索（对齐 GNU `re_search_2`）。
///
/// 彻底摆脱旧 GapBuffer 两段假设与跨 2 KiB 叶子的整段 `Vec<u8>` 拷贝。
fn re_search_buffer_regexp<S: SyntaxLookup>(
    buf: &Buffer,
    compiled: &CompiledPattern,
    accessible: EmacsByteRange,
    start: EmacsBytePos,
    limit: EmacsBytePos,
    forward: bool,
    syntax_at: impl Fn(EmacsBytePos) -> S,
) -> Option<(EmacsBytePos, MatchRegisters)> {
    let mut quit_ctrl = RegexQuitControl::default();
    re_search_buffer_regexp_with_quit(
        buf,
        compiled,
        accessible,
        start,
        limit,
        forward,
        syntax_at,
        &mut quit_ctrl,
    )
}

/// 计算 `[slice_from, slice_to]` 包含前后 1 字符断言上下文的安全窗口；
/// 若该窗口完全落在单个 Rope 物理连续切片内，返回 `(region_start, slice)` 供单段快路径直走 `&[u8]` 引擎。
fn rope_contiguous_context_slice<'a>(
    snap: &'a neovm_edit::buffer::SharedRopeSnapshot,
    accessible: EmacsByteRange,
    slice_from: EmacsBytePos,
    slice_to: EmacsBytePos,
    multibyte: bool,
) -> Option<(EmacsBytePos, &'a [u8])> {
    let begv = accessible.start().get();
    let zv = accessible.end().get();
    let mut cursor = snap.cursor();

    let mut context_end = zv;
    if slice_to.get() < zv {
        let context_len = if multibyte {
            cursor
                .byte_at(slice_to.get())
                .filter(|&head| neovm_value::emacs_char::char_head_p(head) && head <= 0xf8)
                .map(neovm_value::emacs_char::bytes_by_char_head)
        } else {
            Some(1)
        };
        if let Some(len) = context_len {
            context_end = slice_to.get().saturating_add(len).min(zv);
        }
    }

    let full = cursor.chunk_in_range(begv, context_end);
    if full.len() == context_end - begv {
        return Some((accessible.start(), full));
    }

    if slice_from.get() <= begv {
        return None;
    }
    let mut context_start = slice_from.get() - 1;
    if multibyte {
        while context_start > begv
            && cursor
                .byte_at(context_start)
                .is_some_and(|b| (b & 0xC0) == 0x80)
        {
            context_start -= 1;
        }
    }
    let slice = cursor.chunk_in_range(context_start, context_end);
    if slice.len() == context_end - context_start {
        Some((EmacsBytePos::new(context_start), slice))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn re_search_buffer_regexp_with_quit<S: SyntaxLookup>(
    buf: &Buffer,
    compiled: &CompiledPattern,
    accessible: EmacsByteRange,
    start: EmacsBytePos,
    limit: EmacsBytePos,
    _forward: bool,
    syntax_at: impl Fn(EmacsBytePos) -> S,
    quit_ctrl: &mut RegexQuitControl,
) -> Option<(EmacsBytePos, MatchRegisters)> {
    let snap = buf.shared_rope_snapshot();
    let slice_from = start.min(limit);
    let slice_to = start.max(limit);
    if let Some((region_start, text)) =
        rope_contiguous_context_slice(&snap, accessible, slice_from, slice_to, buf.get_multibyte())
    {
        let slice_start = start.get() - region_start.get();
        let slice_limit = limit.get() - region_start.get();
        let syntax = syntax_at(region_start);
        return regex_emacs::re_search_with_quit(
            compiled,
            text,
            slice_start,
            slice_limit as isize - slice_start as isize,
            &syntax,
            slice_start,
            quit_ctrl,
        )
        .map(|(_pos, regs)| (region_start, regs));
    }
    let origin = accessible.start().get();
    let len = accessible.len().get();
    let start_rel = start.get() - origin;
    let range_signed = limit.get() as isize - start.get() as isize;
    let syntax = syntax_at(accessible.start());
    regex_emacs::re_search_rope_with_quit(
        compiled,
        &snap,
        origin,
        len,
        start_rel,
        range_signed,
        &syntax,
        start_rel,
        quit_ctrl,
    )
    .map(|(_pos, regs)| (accessible.start(), regs))
}

/// `looking-at` 对应的零拷贝 Rope 单点匹配（对齐 GNU `re_match_2` stop = ZV）。
fn re_match_buffer_regexp<S: SyntaxLookup>(
    buf: &Buffer,
    compiled: &CompiledPattern,
    accessible: EmacsByteRange,
    point_pos: EmacsBytePos,
    syntax_at: impl Fn(EmacsBytePos) -> S,
) -> Option<(EmacsBytePos, MatchRegisters)> {
    let mut quit_ctrl = RegexQuitControl::default();
    re_match_buffer_regexp_with_quit(
        buf,
        compiled,
        accessible,
        point_pos,
        syntax_at,
        &mut quit_ctrl,
    )
}

fn re_match_buffer_regexp_with_quit<S: SyntaxLookup>(
    buf: &Buffer,
    compiled: &CompiledPattern,
    accessible: EmacsByteRange,
    point_pos: EmacsBytePos,
    syntax_at: impl Fn(EmacsBytePos) -> S,
    quit_ctrl: &mut RegexQuitControl,
) -> Option<(EmacsBytePos, MatchRegisters)> {
    let snap = buf.shared_rope_snapshot();
    if let Some((region_start, text)) = rope_contiguous_context_slice(
        &snap,
        accessible,
        point_pos,
        accessible.end(),
        buf.get_multibyte(),
    ) {
        let slice_start = point_pos.get() - region_start.get();
        let syntax = syntax_at(region_start);
        return regex_emacs::re_match_with_quit(
            compiled,
            text,
            slice_start,
            text.len(),
            &syntax,
            slice_start,
            quit_ctrl,
        )
        .map(|(_end, regs)| (region_start, regs));
    }
    let origin = accessible.start().get();
    let len = accessible.len().get();
    let start_rel = point_pos.get() - origin;
    let syntax = syntax_at(accessible.start());
    regex_emacs::re_match_rope_with_quit(
        compiled,
        &snap,
        origin,
        len,
        start_rel,
        len,
        &syntax,
        start_rel,
        quit_ctrl,
    )
    .map(|(_end, regs)| (accessible.start(), regs))
}

/// Apply a Lisp-originated regexp to UTF-8 text as a boolean predicate.
///
/// This is the compatibility seam for Lisp-facing APIs that receive an Emacs
/// regexp but do not need match data.  It mirrors GNU's `fast_c_string_match`:
/// matching is case-sensitive, uses the standard syntax table, and reuses the
/// shared compiled-pattern cache.
#[doc(hidden)]
pub fn predicate_match(pattern: &LispString, text: &str) -> Result<bool, EmacsRegexpError> {
    if pattern.is_multibyte() {
        let unibyte_pattern =
            LispString::from_unibyte(neovm_value::emacs_char::str_to_unibyte(pattern.as_bytes()));
        predicate_match_with_case_fold(&unibyte_pattern, text, false, false)
    } else {
        predicate_match_with_case_fold(pattern, text, false, false)
    }
}

/// Case-insensitive counterpart to [`predicate_match`].
///
/// GNU's font APIs use `fast_string_match_ignore_case` for Lisp-supplied
/// patterns.  Keeping that policy as a named operation avoids exposing engine
/// flags or translation tables to callers.
#[doc(hidden)]
pub fn predicate_match_ignore_case(
    pattern: &LispString,
    text: &str,
) -> Result<bool, EmacsRegexpError> {
    predicate_match_with_case_fold(pattern, text, true, true)
}

fn predicate_match_with_case_fold(
    pattern: &LispString,
    text: &str,
    case_fold: bool,
    target_multibyte: bool,
) -> Result<bool, EmacsRegexpError> {
    let syntax = DefaultSyntaxLookup;
    let compiled = compile_lisp_pattern_with_posix_translation(
        pattern,
        case_fold,
        false,
        target_multibyte,
        None,
        &syntax,
    )
    .map_err(EmacsRegexpError::Compile)?;
    let found = regex_emacs::re_search(
        compiled.as_ref(),
        text.as_bytes(),
        0,
        text.len() as isize,
        &syntax,
        STRING_MATCH_AT_DOT_UNREACHABLE,
    );
    if found.is_none() && regex_emacs::take_matcher_overflow() {
        return Err(EmacsRegexpError::MatcherOverflow);
    }
    Ok(found.is_some())
}

/// Match a Tree-sitter predicate regexp against a captured buffer region.
///
/// GNU narrows the parser buffer to the captured node and calls its buffer
/// regexp engine.  Supplying only that region to the matcher gives anchors
/// the same narrowed-buffer bounds while retaining the buffer's syntax and
/// current point for assertions such as `\\=`.
#[doc(hidden)]
pub fn treesit_predicate_match_lisp(
    buf: &Buffer,
    pattern: &LispString,
    range: EmacsByteRange,
) -> Result<bool, String> {
    let syntax = buffer_syntax_lookup(buf);
    let compiled = compile_lisp_pattern_with_posix_translation(
        pattern,
        false,
        false,
        buf.get_multibyte(),
        None,
        &syntax,
    )?;
    let point = buf.point_emacs_byte_pos();
    let point_relative = if point >= range.start() && point <= range.end() {
        point.get() - range.start().get()
    } else {
        usize::MAX
    };
    let snap = buf.shared_rope_snapshot();
    let mut quit_ctrl = RegexQuitControl::default();
    let found = regex_emacs::re_search_rope_with_quit(
        compiled.as_ref(),
        &snap,
        range.start().get(),
        range.len().get(),
        0,
        range.len().get() as isize,
        &syntax,
        point_relative,
        &mut quit_ctrl,
    );
    if found.is_none() && regex_emacs::take_matcher_overflow() {
        return Err(regex_emacs::MATCHER_OVERFLOW_MESSAGE.to_string());
    }
    Ok(found.is_some())
}

/// Search forward from point for a literal string PATTERN.
///
/// If found, returns the end of match as the point position the caller should
/// apply. If not found, behaviour depends on `noerror`:
/// - `noerror` false: signals `search-failed`
/// - `noerror` true: returns `None` without signaling
///
/// `bound` optionally limits the search to positions <= bound.
/// [`search_forward_into`] with its registers published into a
/// [`BufferSearchSuccess`].
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn search_forward(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
) -> Result<Option<BufferSearchSuccess>, String> {
    let mut regs = SearchRegisters::default();
    let point = search_forward_into(buf, pattern, bound, noerror, case_fold, &mut regs)?;
    Ok(point.map(|point| BufferSearchSuccess::new(buf, point, regs.into_engine_match_data())))
}

#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn search_forward_into(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    out: &mut SearchRegisters,
) -> Result<Option<EmacsBytePos>, String> {
    search_forward_into_with_symbols(
        buf,
        pattern,
        bound,
        noerror,
        case_fold,
        out,
        SymbolMode::Bare,
    )
}

fn emacs_char_step(bytes: &[u8], at: usize, multibyte: bool) -> usize {
    if !multibyte || at >= bytes.len() {
        return 1;
    }
    let (_code, len) = neovm_value::emacs_char::string_char(&bytes[at..]);
    len.max(1)
}

/// 在 `cursor` 上从 `split` 向前最多回退 `nchars` 个字符，返回起始字节偏移（不越过 `floor`）。
fn rope_rewind_emacs_chars(
    cursor: &mut neovm_edit::buffer::RopeCursor<'_>,
    floor: usize,
    split: usize,
    nchars: usize,
    multibyte: bool,
) -> usize {
    if nchars == 0 || split <= floor {
        return split;
    }
    if !multibyte {
        return split.saturating_sub(nchars).max(floor);
    }
    let mut remaining = nchars;
    let mut hi = split;
    while hi > floor && remaining > 0 {
        let (chunk_start, chunk) = cursor.chunk_before_in_range(floor, hi);
        if chunk.is_empty() {
            break;
        }
        for (idx, &b) in chunk.iter().enumerate().rev() {
            if (b & 0xC0) != 0x80 {
                remaining -= 1;
                if remaining == 0 {
                    return chunk_start + idx;
                }
            }
        }
        hi = chunk_start;
    }
    floor
}

/// 在 `cursor` 上从 `split` 向后最多前进 `nchars` 个字符，返回结束字节偏移（不越过 `limit`）。
fn rope_advance_emacs_chars(
    cursor: &mut neovm_edit::buffer::RopeCursor<'_>,
    split: usize,
    limit: usize,
    nchars: usize,
    multibyte: bool,
) -> usize {
    if nchars == 0 || split >= limit {
        return split;
    }
    if !multibyte {
        return split.saturating_add(nchars).min(limit);
    }
    let mut remaining = nchars;
    let mut pos = split;
    while pos < limit && remaining > 0 {
        let chunk = cursor.chunk_in_range(pos, limit);
        if chunk.is_empty() {
            break;
        }
        let mut off = 0usize;
        while off < chunk.len() && remaining > 0 {
            let step = emacs_char_step(chunk, off, true);
            off = (off + step).min(chunk.len());
            remaining -= 1;
        }
        pos += off;
    }
    pos.min(limit)
}

/// 在单个切片尾部回退最多 `nchars` 个 Emacs 字符，返回 `(起始字节偏移, 实际回退字符数)`。
#[inline]
fn slice_tail_emacs_chars(chunk: &[u8], nchars: usize, multibyte: bool) -> (usize, usize) {
    if nchars == 0 || chunk.is_empty() {
        return (chunk.len(), 0);
    }
    if !multibyte || chunk.is_ascii() {
        let take = chunk.len().min(nchars);
        return (chunk.len() - take, take);
    }
    let mut count = 0usize;
    for (idx, &b) in chunk.iter().enumerate().rev() {
        if (b & 0xC0) != 0x80 {
            count += 1;
            if count == nchars {
                return (idx, count);
            }
        }
    }
    (0, count)
}

/// 在单个切片头部前进最多 `nchars` 个 Emacs 字符，返回 `(结束字节偏移, 实际前进字符数)`。
#[inline]
fn slice_head_emacs_chars(chunk: &[u8], nchars: usize, multibyte: bool) -> (usize, usize) {
    if nchars == 0 || chunk.is_empty() {
        return (0, 0);
    }
    if !multibyte || chunk.is_ascii() {
        let take = chunk.len().min(nchars);
        return (take, take);
    }
    let mut count = 0usize;
    let mut off = 0usize;
    while off < chunk.len() && count < nchars {
        let step = emacs_char_step(chunk, off, true);
        off = (off + step).min(chunk.len());
        count += 1;
    }
    (off, count)
}

/// 在跨越物理分片边界 `split` 的极小字符窗口 `[seam_start, seam_end)` 上查找跨界折叠匹配。
///
/// 数学不变量：左侧 `[seam_start, split)` 与右侧 `[split, seam_end)` 各至多含 `nchars - 1`
/// 个字符，而任何 1-to-1 字符折叠匹配必然消耗恰好 `nchars` 个字符，因此窗口内任意命中
/// 必严格跨越 `split` —— 整窗只需单次 `find`/`rfind`，彻底消除旧实现的 `L - 1` 次循环。
#[allow(clippy::too_many_arguments)]
fn rope_straddling_folded_match(
    snap: &neovm_edit::buffer::SharedRopeSnapshot,
    cursor: &mut neovm_edit::buffer::RopeCursor<'_>,
    range_start: usize,
    range_end: usize,
    left_pos: usize,
    left_chunk: &[u8],
    split: usize,
    right_chunk: &[u8],
    prepared: &PreparedFoldLiteral<'_>,
    forward: bool,
    seam_buf: &mut Vec<u8>,
) -> Option<MatchGroup> {
    let keep_chars = prepared.nchars().saturating_sub(1);
    if keep_chars == 0 || split <= range_start || split >= range_end {
        return None;
    }
    let multibyte = prepared.multibyte();
    let (left_off, left_chars) = slice_tail_emacs_chars(left_chunk, keep_chars, multibyte);
    let left_complete = left_chars == keep_chars || left_pos == range_start;
    if left_complete {
        // 跨界匹配的起点必落在 `[seam_start, split)` 内；若其中无任何首字符锚点，直接免拷贝跳过。
        let left_tail = &left_chunk[left_off..];
        if !prepared.left_tail_may_start_match(left_tail) {
            return None;
        }
    }
    let (right_end, right_chars) = slice_head_emacs_chars(right_chunk, keep_chars, multibyte);
    let right_complete =
        right_chars == keep_chars || split.saturating_add(right_chunk.len()) >= range_end;

    let seam_start = if left_complete && right_complete {
        // 99.99% 快路径：直接拼接相邻两叶的首尾切片，零树下钻、零 cursor seek。
        seam_buf.clear();
        seam_buf.extend_from_slice(&left_chunk[left_off..]);
        seam_buf.extend_from_slice(&right_chunk[..right_end]);
        left_pos + left_off
    } else {
        // 慢路径：仅当某片叶子极短（不足 `keep_chars` 个字符）或模式跨越多片叶子时触发。
        let seam_start = rope_rewind_emacs_chars(cursor, range_start, split, keep_chars, multibyte);
        let seam_end = rope_advance_emacs_chars(cursor, split, range_end, keep_chars, multibyte);
        if seam_start >= split || seam_end <= split {
            return None;
        }
        seam_buf.clear();
        snap.copy_byte_range(seam_start, seam_end, seam_buf);
        seam_start
    };

    let matched = if forward {
        prepared.find(seam_buf)
    } else {
        prepared.rfind(seam_buf)
    }?;
    let boundary = split - seam_start;
    debug_assert!(
        matched.start() < boundary && matched.end() > boundary,
        "接缝窗口内匹配必然严格跨越分片边界: matched={matched:?} boundary={boundary}"
    );
    Some(matched.shift(seam_start - range_start))
}

/// 零拷贝流式大小写折叠字面量搜索：整次搜索前预编译 `PreparedFoldLiteral`，
/// 遍历 Rope 叶子时预取相邻切片以零树下钻构造接缝，并用首字符锚点剪枝绝大多数无命中接缝。
fn search_folded_literal_span(
    buf: &Buffer,
    range: EmacsByteRange,
    prepared: &PreparedFoldLiteral<'_>,
    forward: bool,
) -> Option<MatchGroup> {
    let range_start = range.start().get();
    let range_end = range.end().get();
    if prepared.nchars() == 0 {
        return if forward {
            Some(MatchGroup::new(0, 0))
        } else {
            let len = range_end.saturating_sub(range_start);
            Some(MatchGroup::new(len, len))
        };
    }
    if range_start >= range_end || range_end - range_start < prepared.nchars() {
        return None;
    }

    let snap = buf.shared_rope_snapshot();
    let keep_chars = prepared.nchars().saturating_sub(1);
    let mut seam_buf = Vec::new();

    if forward {
        let mut cursor = snap.cursor_at_byte(range_start);
        let mut pos = range_start;
        let mut cur_chunk = cursor.chunk_in_range(pos, range_end);
        while !cur_chunk.is_empty() {
            if let Some(matched) = prepared.find(cur_chunk) {
                return Some(matched.shift(pos - range_start));
            }
            let next_pos = pos + cur_chunk.len();
            if next_pos >= range_end {
                break;
            }
            let next_chunk = cursor.chunk_in_range(next_pos, range_end);
            if next_chunk.is_empty() {
                break;
            }
            if keep_chars > 0
                && let Some(matched) = rope_straddling_folded_match(
                    &snap,
                    &mut cursor,
                    range_start,
                    range_end,
                    pos,
                    cur_chunk,
                    next_pos,
                    next_chunk,
                    prepared,
                    true,
                    &mut seam_buf,
                )
            {
                return Some(matched);
            }
            pos = next_pos;
            cur_chunk = next_chunk;
        }
        None
    } else {
        let mut cursor = snap.cursor_at_byte(range_end.saturating_sub(1));
        let (mut cur_start, mut cur_chunk) = cursor.chunk_before_in_range(range_start, range_end);
        while !cur_chunk.is_empty() {
            if let Some(matched) = prepared.rfind(cur_chunk) {
                return Some(matched.shift(cur_start - range_start));
            }
            if cur_start <= range_start {
                break;
            }
            let (prev_start, prev_chunk) = cursor.chunk_before_in_range(range_start, cur_start);
            if prev_chunk.is_empty() {
                break;
            }
            if keep_chars > 0
                && let Some(matched) = rope_straddling_folded_match(
                    &snap,
                    &mut cursor,
                    range_start,
                    range_end,
                    prev_start,
                    prev_chunk,
                    cur_start,
                    cur_chunk,
                    prepared,
                    false,
                    &mut seam_buf,
                )
            {
                return Some(matched);
            }
            cur_start = prev_start;
            cur_chunk = prev_chunk;
        }
        None
    }
}

/// Buffer 字面量搜索统一入口（覆盖 `search-forward`/`search-backward` 与
/// `CompiledSearchPattern::Literal`）：
/// - `case_fold == false` 直走 `RopeCursor::find_bytes_forward`/`backward`，预编译
///   `memmem::Finder`/`FinderRev` 一次，零分配、零拷贝、纯 AVX2 扫描；
/// - `case_fold == true` 预编译 `PreparedFoldLiteral` 一次，走稀有锚点整叶 SIMD 与
///   零树下钻单次接缝验证。
fn search_literal_in_buffer(
    buf: &Buffer,
    range: EmacsByteRange,
    literal: &[u8],
    multibyte: bool,
    forward: bool,
    case_fold: bool,
    translation: Option<&CaseTranslation>,
) -> Option<MatchGroup> {
    crate::emacs_core::substrate_hooks::time_op(
        crate::emacs_core::substrate_hooks::TextPerfOp::RegexLiteralFind,
        || {
            let range_start = range.start().get();
            let range_end = range.end().get();
            if !case_fold {
                if literal.is_empty() {
                    return if forward {
                        Some(MatchGroup::new(0, 0))
                    } else {
                        let len = range_end.saturating_sub(range_start);
                        Some(MatchGroup::new(len, len))
                    };
                }
                if range_start >= range_end || range_end - range_start < literal.len() {
                    return None;
                }
                let snap = buf.shared_rope_snapshot();
                let hit = if forward {
                    let mut cursor = snap.cursor_at_byte(range_start);
                    cursor.find_bytes_forward(range_start, range_end, literal)
                } else {
                    let mut cursor = snap.cursor_at_byte(range_end.saturating_sub(1));
                    cursor.find_bytes_backward(range_start, range_end, literal)
                }?;
                let rel = hit - range_start;
                return Some(MatchGroup::new(rel, rel + literal.len()));
            }

            let fallback_trt;
            let trt = match translation {
                Some(t) => t,
                None => {
                    fallback_trt = CaseTranslation::standard();
                    &fallback_trt
                }
            };
            let plan = PreparedFoldPlan::cached_or_build(
                literal,
                multibyte,
                trt,
                range_end.saturating_sub(range_start),
            );
            if plan.all_chars_case_invariant {
                // 模式中所有字符均为单元素等价类（如纯 CJK、数字、符号），
                // 折叠搜索与精确字节搜索 100% 等价，直走 RopeCursor AVX2 精确搜索。
                if range_start >= range_end || range_end - range_start < literal.len() {
                    return None;
                }
                let snap = buf.shared_rope_snapshot();
                let hit = if forward {
                    let mut cursor = snap.cursor_at_byte(range_start);
                    cursor.find_bytes_forward(range_start, range_end, literal)
                } else {
                    let mut cursor = snap.cursor_at_byte(range_end.saturating_sub(1));
                    cursor.find_bytes_backward(range_start, range_end, literal)
                }?;
                let rel = hit - range_start;
                return Some(MatchGroup::new(rel, rel + literal.len()));
            }
            let prepared = PreparedFoldLiteral::from_plan(&plan, trt);
            search_folded_literal_span(buf, range, &prepared, forward)
        },
    )
}

#[doc(hidden)]
pub fn search_forward_into_with_symbols(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    out: &mut SearchRegisters,
    mode: SymbolMode,
) -> Result<Option<EmacsBytePos>, String> {
    let start = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    let limit = bound
        .map(EmacsBytePos::new)
        .unwrap_or(accessible.end())
        .min(accessible.end());

    if start > limit {
        if noerror {
            return Ok(None);
        }
        return Err(format!(
            "Search failed: \"{}\"",
            neovm_value::emacs_char::to_utf8_lossy(pattern.as_bytes())
        ));
    }

    let multibyte = buf.get_multibyte();
    let literal = coerce_pattern_to_buffer_bytes(pattern, multibyte);
    // Both standard and buffer-local tables define the folding equivalence.
    // The fallback is only for a buffer without a valid installed table.
    let translation = buffer_search_translation_with_symbols(buf, case_fold, mode);
    let found = search_literal_in_buffer(
        buf,
        EmacsByteRange::new(start, limit),
        &literal,
        multibyte,
        true,
        case_fold,
        translation.as_deref(),
    );

    if let Some(found) = found {
        let matched = found.shift(start.get());
        let match_end = matched.end();
        out.set_single_group(matched);
        Ok(Some(EmacsBytePos::new(match_end)))
    } else if noerror {
        // When noerror is t, don't move point.
        // When noerror is a value, move point to bound.
        Ok(None)
    } else {
        Err(format!(
            "Search failed: \"{}\"",
            neovm_value::emacs_char::to_utf8_lossy(pattern.as_bytes())
        ))
    }
}

/// Search backward from point for a literal string PATTERN.
///
/// If found, returns the beginning of match as the point position the caller
/// should apply.
/// [`search_backward_into`] with its registers published into a
/// [`BufferSearchSuccess`].
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn search_backward(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
) -> Result<Option<BufferSearchSuccess>, String> {
    let mut regs = SearchRegisters::default();
    let point = search_backward_into(buf, pattern, bound, noerror, case_fold, &mut regs)?;
    Ok(point.map(|point| BufferSearchSuccess::new(buf, point, regs.into_engine_match_data())))
}

#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn search_backward_into(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    out: &mut SearchRegisters,
) -> Result<Option<EmacsBytePos>, String> {
    search_backward_into_with_symbols(
        buf,
        pattern,
        bound,
        noerror,
        case_fold,
        out,
        SymbolMode::Bare,
    )
}

#[doc(hidden)]
pub fn search_backward_into_with_symbols(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    out: &mut SearchRegisters,
    mode: SymbolMode,
) -> Result<Option<EmacsBytePos>, String> {
    let end = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    let limit = bound
        .map(EmacsBytePos::new)
        .unwrap_or(accessible.start())
        .max(accessible.start());

    if end < limit {
        if noerror {
            return Ok(None);
        }
        return Err(format!(
            "Search failed: \"{}\"",
            neovm_value::emacs_char::to_utf8_lossy(pattern.as_bytes())
        ));
    }

    let multibyte = buf.get_multibyte();
    let literal = coerce_pattern_to_buffer_bytes(pattern, multibyte);
    let translation = buffer_search_translation_with_symbols(buf, case_fold, mode);
    let found = search_literal_in_buffer(
        buf,
        EmacsByteRange::new(limit, end),
        &literal,
        multibyte,
        false,
        case_fold,
        translation.as_deref(),
    );

    if let Some(found) = found {
        let matched = found.shift(limit.get());
        let point = matched.start();
        out.set_single_group(matched);
        Ok(Some(EmacsBytePos::new(point)))
    } else if noerror {
        Ok(None)
    } else {
        Err(format!(
            "Search failed: \"{}\"",
            neovm_value::emacs_char::to_utf8_lossy(pattern.as_bytes())
        ))
    }
}

/// Issue #131: coerce a literal search pattern to the buffer's multibyteness the
/// way GNU does, producing Emacs internal-encoding bytes directly — no storage
/// round-trip.
///
/// This mirrors GNU `search_buffer_non_re` (search.c:1319-1343), which coerces
/// the *pattern* to the *buffer's* multibyteness via `copy_text` before the
/// byte/char comparison:
///   - same multibyteness  → raw bytes as-is;
///   - unibyte pattern, multibyte buffer → widen via `str_to_multibyte`
///     (each raw byte becomes an eight-bit character);
///   - multibyte pattern, unibyte buffer → narrow via `str_to_unibyte`
///     (each char collapses to its low byte `c & 0xFF`, one byte per char).
///
/// The last case is what makes a genuine multibyte sequence fail to match the
/// equal raw bytes in a unibyte buffer: e.g. searching for the multibyte char
/// é (internal bytes C3 A9) in a unibyte buffer narrows the pattern to the
/// single byte 0xE9, so it cannot spuriously match the C3 A9 byte pair. (GNU
/// uses `copy_text`, NOT `string-as-unibyte`, which would reinterpret the
/// internal bytes and produce the wrong, raw-byte match.)
fn coerce_pattern_to_buffer_bytes(
    pattern: &neovm_value::heap_types::LispString,
    buf_multibyte: bool,
) -> std::borrow::Cow<'_, [u8]> {
    // U2.8: the pattern's own bytes whenever the coercion is the identity --
    // the same multibyteness, or all ASCII, whose bytes both conversions
    // keep -- instead of a copy per search call.
    if neovm_value::builtin_frontend::builtin_frontend_on()
        && (pattern.is_multibyte() == buf_multibyte || pattern.as_bytes().is_ascii())
    {
        return std::borrow::Cow::Borrowed(pattern.as_bytes());
    }
    std::borrow::Cow::Owned(if pattern.is_multibyte() == buf_multibyte {
        pattern.as_bytes().to_vec()
    } else if buf_multibyte {
        neovm_value::emacs_char::str_to_multibyte(pattern.as_bytes())
    } else {
        neovm_value::emacs_char::str_to_unibyte(pattern.as_bytes())
    })
}

/// Search forward from point for a regex PATTERN.
///
/// If found, returns the end of match as the point position the caller should
/// apply.
/// Updates match data with capture groups.
#[allow(dead_code)] // crate-private raw search seam exercised by unit tests
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn re_search_forward(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
) -> Result<Option<BufferSearchSuccess>, String> {
    re_search_forward_with_posix(buf, pattern, bound, noerror, case_fold, false)
}

/// POSIX longest-match variant of [`re_search_forward`] used by
/// `posix-search-forward`. See GNU `src/search.c:Fposix_search_forward`.
#[allow(dead_code)] // crate-private raw search seam exercised by unit tests
pub(crate) fn re_search_forward_with_posix(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    posix: bool,
) -> Result<Option<BufferSearchSuccess>, String> {
    let start = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    let limit = bound
        .map(EmacsBytePos::new)
        .unwrap_or(accessible.end())
        .min(accessible.end());

    if start > limit {
        if noerror {
            return Ok(None);
        }
        return Err(format!(
            "Search failed: \"{}\"",
            neovm_value::emacs_char::to_utf8_lossy(pattern.as_bytes())
        ));
    }

    let multibyte = buf.get_multibyte();
    let syn = buffer_syntax_lookup(buf);
    let compiled =
        compile_search_pattern_with_posix(&pattern_for_compile(pattern), case_fold, posix, &syn)?;

    let md_opt = match &compiled {
        // A literal pattern is searched over the gap halves in place, like
        // `search-forward`: GNU's literal search reads both halves through
        // BYTE_POS_ADDR and never moves the gap (search.c:1298/1556).
        CompiledSearchPattern::Literal(literal) => search_literal_in_buffer(
            buf,
            EmacsByteRange::new(start, limit),
            literal,
            multibyte,
            true,
            case_fold,
            None,
        )
        .map(|matched| {
            EngineMatchData::new(gnu_single_group_vec(Some(matched.shift(start.get()))))
        }),
        CompiledSearchPattern::Emacs(cp) => re_search_buffer_regexp(
            buf,
            cp.as_ref(),
            accessible.range(),
            start,
            limit,
            true,
            |_| buffer_syntax_lookup(buf),
        )
        .map(|(base, regs)| buffer_engine_match_data_from_registers(&regs, base.get())),
    };

    if md_opt.is_none()
        && matches!(compiled, CompiledSearchPattern::Emacs(_))
        && regex_emacs::take_matcher_overflow()
    {
        // GNU search.c:matcher_overflow — a -2 from the matcher is an
        // error, not a search failure.
        return Err(regex_emacs::MATCHER_OVERFLOW_MESSAGE.to_string());
    }
    if let Some(engine_match) = md_opt {
        let point = EmacsBytePos::new(engine_match.group(0).unwrap().end());
        Ok(Some(BufferSearchSuccess::new(buf, point, engine_match)))
    } else if noerror {
        Ok(None)
    } else {
        Err(format!(
            "Search failed: \"{}\"",
            neovm_value::emacs_char::to_utf8_lossy(pattern.as_bytes())
        ))
    }
}

/// Search backward from point for a regex PATTERN.
///
/// If found, returns the beginning of match as the point position the caller
/// should apply.
/// Updates match data with capture groups.
#[allow(dead_code)] // crate-private raw search seam exercised by unit tests
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn re_search_backward(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
) -> Result<Option<BufferSearchSuccess>, String> {
    re_search_backward_with_posix(buf, pattern, bound, noerror, case_fold, false)
}

/// POSIX longest-match variant of [`re_search_backward`] used by
/// `posix-search-backward`. See GNU `src/search.c:Fposix_search_backward`.
#[allow(dead_code)] // crate-private raw search seam exercised by unit tests
pub(crate) fn re_search_backward_with_posix(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    posix: bool,
) -> Result<Option<BufferSearchSuccess>, String> {
    let end = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    let limit = bound
        .map(EmacsBytePos::new)
        .unwrap_or(accessible.start())
        .max(accessible.start());

    if end < limit {
        if noerror {
            return Ok(None);
        }
        return Err(format!(
            "Search failed: \"{}\"",
            neovm_value::emacs_char::to_utf8_lossy(pattern.as_bytes())
        ));
    }

    let multibyte = buf.get_multibyte();
    let syn = buffer_syntax_lookup(buf);
    let compiled =
        compile_search_pattern_with_posix(&pattern_for_compile(pattern), case_fold, posix, &syn)?;

    let md_opt = match &compiled {
        CompiledSearchPattern::Literal(literal) => search_literal_in_buffer(
            buf,
            EmacsByteRange::new(limit, end),
            literal,
            multibyte,
            false,
            case_fold,
            None,
        )
        .map(|matched| {
            EngineMatchData::new(gnu_single_group_vec(Some(matched.shift(limit.get()))))
        }),
        CompiledSearchPattern::Emacs(cp) => re_search_buffer_regexp(
            buf,
            cp.as_ref(),
            accessible.range(),
            end,
            limit,
            false,
            |_| buffer_syntax_lookup(buf),
        )
        .map(|(base, regs)| buffer_engine_match_data_from_registers(&regs, base.get())),
    };

    if md_opt.is_none()
        && matches!(compiled, CompiledSearchPattern::Emacs(_))
        && regex_emacs::take_matcher_overflow()
    {
        return Err(regex_emacs::MATCHER_OVERFLOW_MESSAGE.to_string());
    }
    if let Some(engine_match) = md_opt {
        let point = EmacsBytePos::new(engine_match.group(0).unwrap().start());
        Ok(Some(BufferSearchSuccess::new(buf, point, engine_match)))
    } else if noerror {
        Ok(None)
    } else {
        Err(format!(
            "Search failed: \"{}\"",
            neovm_value::emacs_char::to_utf8_lossy(pattern.as_bytes())
        ))
    }
}

/// Build the case-fold translate table for a search in `buf`: the buffer's
/// case-canon table (GNU's search `trt`), including an installed standard
/// table. Mirrors GNU search.c installing `BVAR (current_buffer, case_canon_table)`.
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(feature = "test-support", visibility::make(pub))]
fn buffer_search_translation(
    buf: &Buffer,
    case_fold: bool,
) -> Option<std::rc::Rc<CaseTranslation>> {
    buffer_search_translation_with_symbols(buf, case_fold, SymbolMode::Bare)
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
fn buffer_search_translation_with_symbols(
    buf: &Buffer,
    case_fold: bool,
    mode: SymbolMode,
) -> Option<std::rc::Rc<CaseTranslation>> {
    let table = buffer_search_translation_table_with_symbols(buf, case_fold, mode)?;
    // One-entry per-thread cache keyed by table IDENTITY: rebuilding the
    // translation per search left its lazy 0..256 memo permanently cold, so
    // every anchor-enumeration and verify lookup walked the char-table
    // (+650M Ir on a literal-search sweep). Identity keying is the
    // established policy — the compiled-pattern cache and GNU's own
    // `compile_pattern` (search.c, `EQ (cp->buf.translate, translate)`)
    // both key cached translations the same way. The existing translation
    // owns its policy, so checking it also prevents cross-policy memo reuse.
    Some(LITERAL_TRT_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some((bits, trt)) = cache.as_ref()
            && *bits == table.bits()
            && trt.symbol_mode() == mode
        {
            return trt.clone();
        }
        let trt = std::rc::Rc::new(CaseTranslation::from_char_table_with_symbols(table, mode));
        *cache = Some((table.bits(), trt.clone()));
        trt
    }))
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
/// The case-canon table alone, for the regexp-compile path: the compiled
/// pattern builds (and caches) its own `CaseTranslation`, so handing compile
/// a prebuilt 1KB memo per call would be waste the cache-hit path discards.
fn buffer_search_translation_table(
    buf: &Buffer,
    case_fold: bool,
) -> Option<neovm_value::value::Value> {
    if !case_fold {
        return None;
    }
    crate::emacs_core::casetab::buffer_case_canon_table(buf)
}

/// [`re_search_forward_lisp_with_posix_into`] with its registers published into a
/// [`BufferSearchSuccess`].
#[doc(hidden)]
pub fn re_search_forward_lisp_with_posix(
    buf: &Buffer,
    pattern: &LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    posix: bool,
    match_context: BufferRegexpMatchContext<'_>,
) -> Result<Option<BufferSearchSuccess>, String> {
    let mut regs = SearchRegisters::default();
    let point = re_search_forward_lisp_with_posix_into(
        buf,
        pattern,
        bound,
        noerror,
        case_fold,
        posix,
        match_context,
        &mut regs,
    )?;
    Ok(point.map(|point| BufferSearchSuccess::new(buf, point, regs.into_engine_match_data())))
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn re_search_forward_lisp_with_posix_into(
    buf: &Buffer,
    pattern: &LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    posix: bool,
    match_context: BufferRegexpMatchContext<'_>,
    out: &mut SearchRegisters,
) -> Result<Option<EmacsBytePos>, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    re_search_forward_lisp_with_posix_into_with_quit(
        buf,
        pattern,
        bound,
        noerror,
        case_fold,
        posix,
        match_context,
        out,
        &mut quit_ctrl,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn re_search_forward_lisp_with_posix_into_with_quit(
    buf: &Buffer,
    pattern: &LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    posix: bool,
    match_context: BufferRegexpMatchContext<'_>,
    out: &mut SearchRegisters,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<EmacsBytePos>, String> {
    // GNU `re-search-forward` on a buffer drives the matcher with raw buffer
    // byte positions (`PT_BYTE`, `BEGV_BYTE`, `ZV_BYTE`), even when the
    // pattern itself is a Lisp string.
    let start = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    let limit = bound
        .map(EmacsBytePos::new)
        .unwrap_or(accessible.end())
        .min(accessible.end());

    if start > limit {
        if noerror {
            return Ok(None);
        }
        return Err("Search failed".to_string());
    }

    let syn = buffer_regexp_syntax_lookup(buf, accessible.start(), match_context);
    let compiled = compile_lisp_pattern_with_posix_translation(
        pattern,
        case_fold,
        posix,
        buf.get_multibyte(),
        buffer_search_translation_table_with_symbols(buf, case_fold, syn.symbol_mode()),
        &syn,
    )?;

    let search_result = re_search_buffer_regexp_with_quit(
        buf,
        compiled.as_ref(),
        accessible.range(),
        start,
        limit,
        true,
        |input_start| buffer_regexp_syntax_lookup(buf, input_start, match_context),
        quit_ctrl,
    );
    if search_result.is_none() && regex_emacs::take_matcher_overflow() {
        return Err(regex_emacs::MATCHER_OVERFLOW_MESSAGE.to_string());
    }
    if let Some((base, regs)) = search_result {
        let group0 = out.set_engine_registers(regs, base.get());
        Ok(Some(group0.end()))
    } else if noerror {
        Ok(None)
    } else {
        Err("Search failed".to_string())
    }
}

/// `re_search_forward_lisp_with_posix` for a pattern the caller already
/// compiled: the same search, no second pattern-cache probe.
#[doc(hidden)]
pub fn re_search_forward_compiled_into(
    buf: &Buffer,
    compiled: &CompiledPattern,
    bound: Option<usize>,
    noerror: bool,
    match_context: BufferRegexpMatchContext<'_>,
    out: &mut SearchRegisters,
) -> Result<Option<EmacsBytePos>, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    re_search_forward_compiled_into_with_quit(
        buf,
        compiled,
        bound,
        noerror,
        match_context,
        out,
        &mut quit_ctrl,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn re_search_forward_compiled_into_with_quit(
    buf: &Buffer,
    compiled: &CompiledPattern,
    bound: Option<usize>,
    noerror: bool,
    match_context: BufferRegexpMatchContext<'_>,
    out: &mut SearchRegisters,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<EmacsBytePos>, String> {
    // GNU `re-search-forward` on a buffer drives the matcher with raw buffer
    // byte positions (`PT_BYTE`, `BEGV_BYTE`, `ZV_BYTE`), even when the
    // pattern itself is a Lisp string.
    let start = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    let limit = bound
        .map(EmacsBytePos::new)
        .unwrap_or(accessible.end())
        .min(accessible.end());

    if start > limit {
        if noerror {
            return Ok(None);
        }
        return Err("Search failed".to_string());
    }

    let search_result = re_search_buffer_regexp_with_quit(
        buf,
        compiled,
        accessible.range(),
        start,
        limit,
        true,
        |input_start| buffer_regexp_syntax_lookup(buf, input_start, match_context),
        quit_ctrl,
    );
    if search_result.is_none() && regex_emacs::take_matcher_overflow() {
        return Err(regex_emacs::MATCHER_OVERFLOW_MESSAGE.to_string());
    }
    if let Some((base, regs)) = search_result {
        let group0 = out.set_engine_registers(regs, base.get());
        Ok(Some(group0.end()))
    } else if noerror {
        Ok(None)
    } else {
        Err("Search failed".to_string())
    }
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn re_search_backward_lisp_with_posix_into(
    buf: &Buffer,
    pattern: &LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    posix: bool,
    match_context: BufferRegexpMatchContext<'_>,
    out: &mut SearchRegisters,
) -> Result<Option<EmacsBytePos>, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    re_search_backward_lisp_with_posix_into_with_quit(
        buf,
        pattern,
        bound,
        noerror,
        case_fold,
        posix,
        match_context,
        out,
        &mut quit_ctrl,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn re_search_backward_lisp_with_posix_into_with_quit(
    buf: &Buffer,
    pattern: &LispString,
    bound: Option<usize>,
    noerror: bool,
    case_fold: bool,
    posix: bool,
    match_context: BufferRegexpMatchContext<'_>,
    out: &mut SearchRegisters,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<EmacsBytePos>, String> {
    // GNU `re-search-backward` likewise uses buffer byte positions
    // throughout, not character positions.
    let end = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    let limit = bound
        .map(EmacsBytePos::new)
        .unwrap_or(accessible.start())
        .max(accessible.start());

    if end < limit {
        if noerror {
            return Ok(None);
        }
        return Err("Search failed".to_string());
    }

    let syn = buffer_regexp_syntax_lookup(buf, accessible.start(), match_context);
    let compiled = compile_lisp_pattern_with_posix_translation(
        pattern,
        case_fold,
        posix,
        buf.get_multibyte(),
        buffer_search_translation_table_with_symbols(buf, case_fold, syn.symbol_mode()),
        &syn,
    )?;

    let search_result = re_search_buffer_regexp_with_quit(
        buf,
        compiled.as_ref(),
        accessible.range(),
        end,
        limit,
        false,
        |input_start| buffer_regexp_syntax_lookup(buf, input_start, match_context),
        quit_ctrl,
    );
    if search_result.is_none() && regex_emacs::take_matcher_overflow() {
        return Err(regex_emacs::MATCHER_OVERFLOW_MESSAGE.to_string());
    }
    if let Some((base, regs)) = search_result {
        let group0 = out.set_engine_registers(regs, base.get());
        Ok(Some(group0.start()))
    } else if noerror {
        Ok(None)
    } else {
        Err("Search failed".to_string())
    }
}

/// Backward search with an already prepared pattern; no second cache probe.
#[doc(hidden)]
pub fn re_search_backward_compiled_into(
    buf: &Buffer,
    compiled: &CompiledPattern,
    bound: Option<usize>,
    noerror: bool,
    match_context: BufferRegexpMatchContext<'_>,
    out: &mut SearchRegisters,
) -> Result<Option<EmacsBytePos>, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    re_search_backward_compiled_into_with_quit(
        buf,
        compiled,
        bound,
        noerror,
        match_context,
        out,
        &mut quit_ctrl,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn re_search_backward_compiled_into_with_quit(
    buf: &Buffer,
    compiled: &CompiledPattern,
    bound: Option<usize>,
    noerror: bool,
    match_context: BufferRegexpMatchContext<'_>,
    out: &mut SearchRegisters,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<EmacsBytePos>, String> {
    // GNU `re-search-backward` likewise uses buffer byte positions
    // throughout, not character positions.
    let end = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    let limit = bound
        .map(EmacsBytePos::new)
        .unwrap_or(accessible.start())
        .max(accessible.start());

    if end < limit {
        if noerror {
            return Ok(None);
        }
        return Err("Search failed".to_string());
    }

    let search_result = re_search_buffer_regexp_with_quit(
        buf,
        compiled,
        accessible.range(),
        end,
        limit,
        false,
        |input_start| buffer_regexp_syntax_lookup(buf, input_start, match_context),
        quit_ctrl,
    );
    if search_result.is_none() && regex_emacs::take_matcher_overflow() {
        return Err(regex_emacs::MATCHER_OVERFLOW_MESSAGE.to_string());
    }
    if let Some((base, regs)) = search_result {
        let group0 = out.set_engine_registers(regs, base.get());
        Ok(Some(group0.start()))
    } else if noerror {
        Ok(None)
    } else {
        Err("Search failed".to_string())
    }
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
/// Test if text after point matches PATTERN (without moving point).
///
/// Returns `true` if the regex matches starting exactly at point, and
/// updates match data.
#[allow(dead_code)] // crate-private raw search seam exercised by unit tests
pub(crate) fn looking_at(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    case_fold: bool,
) -> Result<Option<MatchData>, String> {
    looking_at_with_posix(buf, pattern, case_fold, false)
}

/// POSIX longest-match variant of [`looking_at`] used by
/// `posix-looking-at`. See GNU `src/search.c:Fposix_looking_at`.
#[allow(dead_code)] // crate-private raw search seam exercised by unit tests
pub(crate) fn looking_at_with_posix(
    buf: &Buffer,
    pattern: &neovm_value::heap_types::LispString,
    case_fold: bool,
    posix: bool,
) -> Result<Option<MatchData>, String> {
    let start = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    if start > accessible.end() {
        return Ok(None);
    }

    let multibyte = buf.get_multibyte();
    let syn = buffer_syntax_lookup(buf);
    let compiled =
        compile_search_pattern_with_posix(&pattern_for_compile(pattern), case_fold, posix, &syn)?;

    let engine_match = match &compiled {
        CompiledSearchPattern::Literal(literal) => {
            // `looking-at' compares only a bounded prefix at point. Gather
            // just that prefix: a literal whose match crosses the gap needs
            // no region copy, and the gap never moves. Case folding may map
            // a literal character to a haystack character of up to four
            // bytes, hence the 4x bound.
            let window_end = start
                .get()
                .saturating_add(literal.len().saturating_mul(4))
                .saturating_add(4)
                .min(accessible.end().get());
            let snap = buf.shared_rope_snapshot();
            let mut cursor = snap.cursor_at_byte(start.get());
            let first = cursor.chunk_in_range(start.get(), window_end);
            let matched = if first.len() == window_end - start.get() {
                literal_find_emacs_bytes(first, literal, multibyte, case_fold)
                    .is_some_and(|matched| matched.start() == 0)
            } else {
                let mut text = Vec::with_capacity(window_end - start.get());
                snap.copy_byte_range(start.get(), window_end, &mut text);
                literal_find_emacs_bytes(&text, literal, multibyte, case_fold)
                    .is_some_and(|matched| matched.start() == 0)
            };
            matched.then(|| {
                let full_match = MatchGroup::new(start.get(), start.get() + literal.len());
                EngineMatchData::new(gnu_single_group_vec(Some(full_match)))
            })
        }
        CompiledSearchPattern::Emacs(cp) => {
            re_match_buffer_regexp(buf, cp.as_ref(), accessible.range(), start, |_| {
                buffer_syntax_lookup(buf)
            })
            .map(|(base, regs)| buffer_engine_match_data_from_registers(&regs, base.get()))
        }
    };
    Ok(engine_match.map(|engine_match| engine_match.publish_buffer(buf)))
}

#[doc(hidden)]
pub fn looking_at_lisp_with_posix(
    buf: &Buffer,
    pattern: &LispString,
    case_fold: bool,
    posix: bool,
    match_context: BufferRegexpMatchContext<'_>,
) -> Result<Option<MatchData>, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    looking_at_lisp_with_posix_with_quit(
        buf,
        pattern,
        case_fold,
        posix,
        match_context,
        &mut quit_ctrl,
    )
}

#[doc(hidden)]
pub fn looking_at_lisp_with_posix_with_quit(
    buf: &Buffer,
    pattern: &LispString,
    case_fold: bool,
    posix: bool,
    match_context: BufferRegexpMatchContext<'_>,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<MatchData>, String> {
    // GNU `Flooking_at` (`src/search.c:fast_looking_at`) operates on
    // byte offsets throughout: `BEGV_BYTE`, `PT_BYTE`, `ZV_BYTE`, and
    // the matcher's start/limit are all byte positions into the raw
    // gap-buffer text. Neomacs `buf.pt` / `buf.begv` / `buf.zv` are
    // *character* positions, so feeding them straight into the
    // byte-based regex engine breaks on any multibyte buffer — the
    // start position lands mid-UTF-8-sequence and the pattern fails
    // to match even when the char at `buf.pt` would have matched.
    let start = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    if start > accessible.end() {
        return Ok(None);
    }

    let syn = buffer_regexp_syntax_lookup(buf, accessible.start(), match_context);
    let compiled = compile_lisp_pattern_with_posix_translation(
        pattern,
        case_fold,
        posix,
        buf.get_multibyte(),
        buffer_search_translation_table_with_symbols(buf, case_fold, syn.symbol_mode()),
        &syn,
    )?;

    let engine_match = re_match_buffer_regexp_with_quit(
        buf,
        compiled.as_ref(),
        accessible.range(),
        start,
        |input_start| buffer_regexp_syntax_lookup(buf, input_start, match_context),
        quit_ctrl,
    )
    .map(|(base, regs)| buffer_engine_match_data_from_registers(&regs, base.get()));
    Ok(engine_match.map(|engine_match| engine_match.publish_buffer(buf)))
}

/// `looking_at_lisp_with_posix` for a pattern the caller already compiled
/// (from `buffer_regexp_syntax_dependency_compiled`): the same match with no
/// second pattern-cache probe.
#[doc(hidden)]
pub fn looking_at_compiled(
    buf: &Buffer,
    compiled: &CompiledPattern,
    match_context: BufferRegexpMatchContext<'_>,
) -> Result<Option<MatchData>, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    looking_at_compiled_with_quit(buf, compiled, match_context, &mut quit_ctrl)
}

#[doc(hidden)]
pub fn looking_at_compiled_with_quit(
    buf: &Buffer,
    compiled: &CompiledPattern,
    match_context: BufferRegexpMatchContext<'_>,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<MatchData>, String> {
    let start = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    if start > accessible.end() {
        return Ok(None);
    }
    let engine_match = re_match_buffer_regexp_with_quit(
        buf,
        compiled,
        accessible.range(),
        start,
        |input_start| buffer_regexp_syntax_lookup(buf, input_start, match_context),
        quit_ctrl,
    )
    .map(|(base, regs)| buffer_engine_match_data_from_registers(&regs, base.get()));
    Ok(engine_match.map(|engine_match| engine_match.publish_buffer(buf)))
}

/// [`looking_at_compiled`] into the caller's register storage: `true` when
/// the pattern matches at point, with the match's registers in OUT for
/// [`SearchRegisters::publish_buffer_into`]. The match data is published in
/// place instead of built and moved (U2.8).
#[doc(hidden)]
pub fn looking_at_compiled_into(
    buf: &Buffer,
    compiled: &CompiledPattern,
    match_context: BufferRegexpMatchContext<'_>,
    out: &mut SearchRegisters,
) -> bool {
    let mut quit_ctrl = RegexQuitControl::default();
    looking_at_compiled_into_with_quit(buf, compiled, match_context, out, &mut quit_ctrl)
}

#[doc(hidden)]
pub fn looking_at_compiled_into_with_quit(
    buf: &Buffer,
    compiled: &CompiledPattern,
    match_context: BufferRegexpMatchContext<'_>,
    out: &mut SearchRegisters,
    quit_ctrl: &mut RegexQuitControl,
) -> bool {
    let start = buf.point_emacs_byte_pos();
    let accessible = buf.accessible_emacs_byte_region();
    if start > accessible.end() {
        return false;
    }
    match re_match_buffer_regexp_with_quit(
        buf,
        compiled,
        accessible.range(),
        start,
        |input_start| buffer_regexp_syntax_lookup(buf, input_start, match_context),
        quit_ctrl,
    ) {
        Some((base, regs)) => {
            out.set_engine_registers(regs, base.get());
            true
        }
        None => false,
    }
}

#[cfg(test)]
/// Test whether STRING matches PATTERN starting at byte offset 0.
///
/// Returns `true` if the regex matches at the beginning of STRING and updates
/// match data using character positions, mirroring `looking-at` semantics on a
/// string-backed source.
pub(crate) fn looking_at_string(
    pattern: &str,
    string: &str,
    case_fold: bool,
    match_data: &mut Option<MatchData>,
) -> Result<bool, String> {
    looking_at_string_with_syntax(pattern, string, case_fold, &DefaultSyntaxLookup, match_data)
}

/// Match a native Lisp regexp against a Rust-owned Unicode string using the
/// explicitly captured syntax and category tables, without case folding.
///
/// The `LispString` pattern preserves Emacs multibyte and raw-byte regexp
/// characters.  Lisp-generated regexps can be valid Lisp strings without
/// being valid UTF-8; forcing them through `&str` would either reject or alter
/// the pattern before the Emacs regexp compiler sees it.  GNU's internal
/// `fast_looking_at` also classifies `\s` and `\c` through the current buffer
/// even when its bytes come from a separate string, so its classification
/// remains an explicit input instead of falling back to standard tables.
///
/// Return only the match's character length. Composition tries rules against
/// successive suffixes of a layout chunk; owning each searched suffix and
/// publishing all capture groups would repeatedly copy and count the whole
/// remaining chunk even when the rule fails immediately.
pub(crate) fn looking_at_lisp_pattern_length_with_syntax(
    pattern: &LispString,
    string: &str,
    syntax: &dyn SyntaxLookup,
) -> Result<Option<usize>, String> {
    let compiled =
        compile_lisp_pattern_with_posix_translation(pattern, false, false, true, None, syntax)?;
    let text_bytes = string.as_bytes();
    Ok(regex_emacs::re_match(
        compiled.as_ref(),
        text_bytes,
        0,
        text_bytes.len(),
        syntax,
        0,
    )
    .map(|(end, _regs)| neovm_value::emacs_char::byte_to_char_pos(text_bytes, end)))
}

#[cfg(test)]
fn looking_at_string_with_syntax(
    pattern: &str,
    string: &str,
    case_fold: bool,
    syntax: &dyn SyntaxLookup,
    match_data: &mut Option<MatchData>,
) -> Result<bool, String> {
    match compile_search_pattern_with_posix(
        &neovm_value::heap_types::LispString::from_utf8(pattern),
        case_fold,
        false,
        syntax,
    )? {
        CompiledSearchPattern::Literal(literal) => {
            let matched = literal_find_emacs_bytes(string.as_bytes(), &literal, true, case_fold)
                .is_some_and(|matched| matched.start() == 0);
            if !matched {
                return Ok(false);
            }
            *match_data = Some(string_char_match_data(
                SearchedString::Owned(LispString::from_utf8(string)),
                single_group_match_data(0, literal.len()),
            ));
            Ok(true)
        }
        CompiledSearchPattern::Emacs(cp) => {
            let text_bytes = string.as_bytes();
            if let Some((_end, regs)) =
                regex_emacs::re_match(cp.as_ref(), text_bytes, 0, text_bytes.len(), syntax, 0)
            {
                let byte_md = engine_match_data_from_registers(&regs, 0);
                *match_data = Some(string_char_match_data(
                    SearchedString::Owned(LispString::from_utf8(string)),
                    byte_md,
                ));
                Ok(true)
            } else {
                Ok(false)
            }
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
/// Match a regex against a string (not a buffer).
///
/// `start` is the byte offset within `string` to begin matching.
/// Returns the CHARACTER position of the start of the match (relative
/// to the whole string, not `start`), or `None` if no match.
/// Updates match data with capture groups in CHARACTER positions;
/// stores the searched string.
pub(crate) fn string_match_full_with_case_fold(
    pattern: &str,
    string: &str,
    start: usize,
    case_fold: bool,
    match_data: &mut Option<MatchData>,
) -> Result<Option<usize>, String> {
    string_match_full_with_case_fold_and_posix(pattern, string, start, case_fold, false, match_data)
}

#[cfg(any(test, feature = "test-support"))]
/// POSIX longest-match variant of [`string_match_full_with_case_fold`]
/// used by `posix-string-match`. See GNU `src/search.c:Fposix_string_match`.
pub(crate) fn string_match_full_with_case_fold_and_posix(
    pattern: &str,
    string: &str,
    start: usize,
    case_fold: bool,
    posix: bool,
    match_data: &mut Option<MatchData>,
) -> Result<Option<usize>, String> {
    string_match_full_with_case_fold_source_posix(
        pattern,
        string,
        SearchedString::Owned(LispString::from_utf8(string)),
        start,
        case_fold,
        posix,
        match_data,
    )
}

/// Engine-test convenience: match under [`DefaultSyntaxLookup`]. Production
/// string matches must carry their syntax state -- the `string-match`
/// builtins thread the current buffer's tables explicitly, and the internal
/// `fast_string_match` analogues go through
/// `crate::emacs_core::builtins::search::FastStringMatchSyntax` -- so this
/// bypass exists only for tests of the matcher itself.
#[cfg(test)]
pub(crate) fn string_match_full_with_case_fold_source_lisp(
    pattern: &str,
    string: &neovm_value::heap_types::LispString,
    searched_string: SearchedString,
    start: usize,
    case_fold: bool,
    match_data: &mut Option<MatchData>,
) -> Result<Option<usize>, String> {
    string_match_full_with_case_fold_source_lisp_posix(
        pattern,
        string,
        searched_string,
        start,
        case_fold,
        false,
        match_data,
    )
}

/// POSIX longest-match variant of
/// [`string_match_full_with_case_fold_source_lisp`]; same test-only bypass.
#[cfg(test)]
pub(crate) fn string_match_full_with_case_fold_source_lisp_posix(
    pattern: &str,
    string: &neovm_value::heap_types::LispString,
    searched_string: SearchedString,
    start: usize,
    case_fold: bool,
    posix: bool,
    match_data: &mut Option<MatchData>,
) -> Result<Option<usize>, String> {
    let pattern = LispString::from_utf8(pattern);
    string_match_full_with_case_fold_source_lisp_pattern_posix(
        &pattern,
        string,
        searched_string,
        start,
        case_fold,
        posix,
        match_data,
    )
}

/// Engine-test convenience: see
/// [`string_match_full_with_case_fold_source_lisp`] for why this
/// [`DefaultSyntaxLookup`] bypass is test-only.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn string_match_full_with_case_fold_source_lisp_pattern_posix(
    pattern: &LispString,
    string: &neovm_value::heap_types::LispString,
    searched_string: SearchedString,
    start: usize,
    case_fold: bool,
    posix: bool,
    match_data: &mut Option<MatchData>,
) -> Result<Option<usize>, String> {
    string_match_full_with_case_fold_source_lisp_pattern_posix_syntax(
        pattern,
        string,
        searched_string,
        start,
        case_fold,
        posix,
        None,
        &DefaultSyntaxLookup,
        match_data,
    )
}

#[cfg(any(test, feature = "test-support"))] // production match-data callers commit through StringSearchSuccess
#[allow(clippy::too_many_arguments)] // matching options remain explicit at the GNU-regexp boundary
pub(crate) fn string_match_full_with_case_fold_source_lisp_pattern_posix_syntax(
    pattern: &LispString,
    string: &neovm_value::heap_types::LispString,
    searched_string: SearchedString,
    start: usize,
    case_fold: bool,
    posix: bool,
    translation_table: Option<neovm_value::value::Value>,
    syntax: &dyn SyntaxLookup,
    match_data: &mut Option<MatchData>,
) -> Result<Option<usize>, String> {
    let success = string_search_full_with_case_fold_source_lisp_pattern_posix_syntax(
        pattern,
        string,
        searched_string,
        start,
        case_fold,
        posix,
        translation_table,
        syntax,
    )?;
    success
        .map(|success| {
            let (start, published_match_data) = success.into_parts();
            // These inherited Rust APIs promise unsigned positions. Their Lisp
            // callers use StringSearchSuccess directly and retain signed results.
            let start = CharPos0::try_from(start).map_err(|error| error.to_string())?;
            *match_data = Some(published_match_data);
            Ok(start.get())
        })
        .transpose()
}

/// The engine search behind every string `re_search` entry: compile the
/// Lisp pattern for this string's text representation, run the engine, and
/// hand back the raw register set. The caller decides whether the searched
/// payload must be retained (`StringSearchSuccess`) or only its start is
/// wanted (`string_search_start_...`), so a caller that publishes no match
/// data never copies the string into a `SearchedString` just to retain it.
#[allow(clippy::too_many_arguments)] // matching options remain explicit at the GNU-regexp boundary
fn string_search_engine(
    pattern: &LispString,
    string: &neovm_value::heap_types::LispString,
    start: usize,
    case_fold: bool,
    posix: bool,
    translation_table: Option<neovm_value::value::Value>,
    syntax: &dyn SyntaxLookup,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<EngineMatchData>, String> {
    if start > string.byte_len() {
        return Ok(None);
    }

    let compiled = compile_lisp_pattern_with_posix_translation(
        pattern,
        case_fold,
        posix,
        string.is_multibyte(),
        translation_table,
        syntax,
    )?;
    let text_bytes = string.as_bytes();
    let range = (text_bytes.len() - start) as isize;
    if let Some((_pos, regs)) = regex_emacs::re_search_with_quit(
        compiled.as_ref(),
        text_bytes,
        start,
        range,
        syntax,
        STRING_MATCH_AT_DOT_UNREACHABLE,
        quit_ctrl,
    ) {
        Ok(Some(engine_match_data_from_registers(&regs, 0)))
    } else if regex_emacs::take_matcher_overflow() {
        Err(regex_emacs::MATCHER_OVERFLOW_MESSAGE.to_string())
    } else {
        Ok(None)
    }
}

fn engine_match_byte_start(bytes: &EngineMatchData) -> EmacsBytePos {
    EmacsBytePos::new(
        bytes
            .group(0)
            .expect("successful engine search has group zero")
            .start(),
    )
}

#[allow(clippy::too_many_arguments)] // matching options remain explicit at the GNU-regexp boundary
#[doc(hidden)]
pub fn string_search_full_with_case_fold_source_lisp_pattern_posix_syntax(
    pattern: &LispString,
    string: &neovm_value::heap_types::LispString,
    searched_string: SearchedString,
    start: usize,
    case_fold: bool,
    posix: bool,
    translation_table: Option<neovm_value::value::Value>,
    syntax: &dyn SyntaxLookup,
) -> Result<Option<StringSearchSuccess>, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    string_search_full_with_case_fold_source_lisp_pattern_posix_syntax_with_quit(
        pattern,
        string,
        searched_string,
        start,
        case_fold,
        posix,
        translation_table,
        syntax,
        &mut quit_ctrl,
    )
}

#[allow(clippy::too_many_arguments)] // matching options remain explicit at the GNU-regexp boundary
#[doc(hidden)]
pub fn string_search_full_with_case_fold_source_lisp_pattern_posix_syntax_with_quit(
    pattern: &LispString,
    string: &neovm_value::heap_types::LispString,
    searched_string: SearchedString,
    start: usize,
    case_fold: bool,
    posix: bool,
    translation_table: Option<neovm_value::value::Value>,
    syntax: &dyn SyntaxLookup,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<StringSearchSuccess>, String> {
    Ok(string_search_engine(
        pattern,
        string,
        start,
        case_fold,
        posix,
        translation_table,
        syntax,
        quit_ctrl,
    )?
    .map(|bytes| StringSearchSuccess::from_byte_match(searched_string, bytes)))
}

/// Engine search that publishes no match data: only the match's byte start.
/// GNU `fast_string_match_internal` answers exactly this to
/// `find-file-name-handler` and consumes the string by pointer, so callers
/// with a borrowed `&LispString` need no owned copy to match.
#[allow(clippy::too_many_arguments)] // matching options remain explicit at the GNU-regexp boundary
#[doc(hidden)]
pub fn string_search_start_with_case_fold_source_lisp_pattern_posix_syntax(
    pattern: &LispString,
    string: &neovm_value::heap_types::LispString,
    start: usize,
    case_fold: bool,
    posix: bool,
    translation_table: Option<neovm_value::value::Value>,
    syntax: &dyn SyntaxLookup,
) -> Result<Option<EmacsBytePos>, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    Ok(string_search_engine(
        pattern,
        string,
        start,
        case_fold,
        posix,
        translation_table,
        syntax,
        &mut quit_ctrl,
    )?
    .map(|bytes| engine_match_byte_start(&bytes)))
}

#[cfg(any(test, feature = "test-support"))]
pub(crate) fn string_match_full_with_case_fold_source_posix(
    pattern: &str,
    string: &str,
    searched_string: SearchedString,
    start: usize,
    case_fold: bool,
    posix: bool,
    match_data: &mut Option<MatchData>,
) -> Result<Option<usize>, String> {
    let success = string_search_full_with_case_fold_source_posix(
        pattern,
        string,
        searched_string,
        start,
        case_fold,
        posix,
    )?;
    success
        .map(|success| {
            let (start, published_match_data) = success.into_parts();
            // These inherited Rust APIs promise unsigned positions. Their Lisp
            // callers use StringSearchSuccess directly and retain signed results.
            let start = CharPos0::try_from(start).map_err(|error| error.to_string())?;
            *match_data = Some(published_match_data);
            Ok(start.get())
        })
        .transpose()
}

#[doc(hidden)]
pub fn string_search_full_with_case_fold_and_posix(
    pattern: &str,
    string: &str,
    start: usize,
    case_fold: bool,
    posix: bool,
) -> Result<Option<StringSearchSuccess>, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    string_search_full_with_case_fold_and_posix_with_quit(
        pattern,
        string,
        start,
        case_fold,
        posix,
        &mut quit_ctrl,
    )
}

#[doc(hidden)]
pub fn string_search_full_with_case_fold_and_posix_with_quit(
    pattern: &str,
    string: &str,
    start: usize,
    case_fold: bool,
    posix: bool,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<StringSearchSuccess>, String> {
    string_search_full_with_case_fold_source_posix_with_quit(
        pattern,
        string,
        SearchedString::Owned(LispString::from_utf8(string)),
        start,
        case_fold,
        posix,
        quit_ctrl,
    )
}

fn string_search_full_with_case_fold_source_posix(
    pattern: &str,
    string: &str,
    searched_string: SearchedString,
    start: usize,
    case_fold: bool,
    posix: bool,
) -> Result<Option<StringSearchSuccess>, String> {
    let mut quit_ctrl = RegexQuitControl::default();
    string_search_full_with_case_fold_source_posix_with_quit(
        pattern,
        string,
        searched_string,
        start,
        case_fold,
        posix,
        &mut quit_ctrl,
    )
}

fn string_search_full_with_case_fold_source_posix_with_quit(
    pattern: &str,
    string: &str,
    searched_string: SearchedString,
    start: usize,
    case_fold: bool,
    posix: bool,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<StringSearchSuccess>, String> {
    if start > string.len() {
        return Ok(None);
    }

    string_search_full_with_case_fold_source_compiled_syntax(
        compile_search_pattern_with_posix(
            &neovm_value::heap_types::LispString::from_utf8(pattern),
            case_fold,
            posix,
            &DefaultSyntaxLookup,
        )?,
        string,
        searched_string,
        start,
        case_fold,
        &DefaultSyntaxLookup,
        quit_ctrl,
    )
}

fn string_search_full_with_case_fold_source_compiled_syntax(
    compiled: CompiledSearchPattern,
    string: &str,
    searched_string: SearchedString,
    start: usize,
    _case_fold: bool,
    syntax: &dyn SyntaxLookup,
    quit_ctrl: &mut RegexQuitControl,
) -> Result<Option<StringSearchSuccess>, String> {
    if quit_ctrl.poll_abort() {
        return Ok(None);
    }
    match compiled {
        CompiledSearchPattern::Literal(literal) => {
            let byte_match =
                literal_find_emacs_bytes(&string.as_bytes()[start..], &literal, true, _case_fold)
                    .map(|matched| matched.shift(start));
            if let Some(byte_match) = byte_match {
                Ok(Some(StringSearchSuccess::from_byte_match(
                    searched_string,
                    single_group_match_data(byte_match.start(), byte_match.end()),
                )))
            } else {
                Ok(None)
            }
        }
        CompiledSearchPattern::Emacs(cp) => {
            let text_bytes = string.as_bytes();
            let range = (text_bytes.len() - start) as isize;
            if let Some((_pos, regs)) = regex_emacs::re_search_with_quit(
                cp.as_ref(),
                text_bytes,
                start,
                range,
                syntax,
                STRING_MATCH_AT_DOT_UNREACHABLE,
                quit_ctrl,
            ) {
                let byte_md = engine_match_data_from_registers(&regs, 0);
                Ok(Some(StringSearchSuccess::from_byte_match(
                    searched_string,
                    byte_md,
                )))
            } else if regex_emacs::take_matcher_overflow() {
                Err(regex_emacs::MATCHER_OVERFLOW_MESSAGE.to_string())
            } else {
                Ok(None)
            }
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
/// Match a regex against a string using Emacs default case-fold behavior.
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn string_match_full(
    pattern: &str,
    string: &str,
    start: usize,
    match_data: &mut Option<MatchData>,
) -> Result<Option<usize>, String> {
    string_match_full_with_case_fold(pattern, string, start, true, match_data)
}

/// Replace the last match in a buffer and return `nil`-style success.
#[cfg(any(test, feature = "test-support"))]
pub fn replace_match_buffer(
    buf: &mut Buffer,
    newtext: &str,
    fixedcase: bool,
    literal: bool,
    subexp: usize,
    match_data: &Option<MatchData>,
) -> Result<(), String> {
    replace_match_buffer_with_syntax(buf, newtext, fixedcase, literal, subexp, match_data, false)
}

/// Variant that also honors `case-symbols-as-words` for the
/// `fixedcase=nil` path. Mirrors GNU `src/search.c:2485,2494,2504`;
/// the buffer's own syntax table is always consulted via `buf`.
/// See audit findings #14/#20 in `drafts/regex-search-audit.md`.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn replace_match_buffer_with_syntax(
    buf: &mut Buffer,
    newtext: &str,
    fixedcase: bool,
    literal: bool,
    subexp: usize,
    match_data: &Option<MatchData>,
    case_symbols_as_words: bool,
) -> Result<(), String> {
    let (match_start, match_end, replacement) = compute_buffer_replacement_with_syntax(
        buf,
        newtext,
        fixedcase,
        literal,
        subexp,
        match_data,
        case_symbols_as_words,
    )?;

    let match_range =
        EmacsByteRange::new(EmacsBytePos::new(match_start), EmacsBytePos::new(match_end));
    buf.replace_emacs_byte_range_lisp_string(match_range, &replacement);
    Ok(())
}

#[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn compute_buffer_replacement_with_syntax(
    buf: &Buffer,
    newtext: &str,
    fixedcase: bool,
    literal: bool,
    subexp: usize,
    match_data: &Option<MatchData>,
    case_symbols_as_words: bool,
) -> Result<(usize, usize, neovm_value::heap_types::LispString), String> {
    let md = match match_data {
        Some(md) => md,
        None => return Err(REPLACE_MATCH_SUBEXP_MISSING.to_string()),
    };

    // Faithful Emacs-bytes view of the whole buffer; the replace core now
    // indexes/slices it by Emacs-byte offsets directly (issue #131).
    let source = buf.buffer_substring_bytes_range(buf.full_emacs_byte_range());
    let buf_syntax = crate::emacs_core::syntax::SyntaxTable::for_buffer(buf);
    if md.group(subexp).is_none() {
        return Err(REPLACE_MATCH_SUBEXP_MISSING.to_string());
    }
    let char_range = md
        .group_zero_based_char_range(subexp)
        .expect("group existence checked above");
    let buffer_start = buf
        .char_pos_to_emacs_byte_pos_clamped(char_range.start())
        .get();
    let buffer_end = buf
        .char_pos_to_emacs_byte_pos_clamped(char_range.end())
        .get();

    let (_byte_start, _byte_end, replacement_bytes) = compute_replacement_with_syntax(
        newtext,
        fixedcase,
        literal,
        subexp,
        match_data,
        &source,
        buf.get_multibyte(),
        Some(&buf_syntax),
        case_symbols_as_words,
    )?;
    let replacement = if buf.get_multibyte() {
        neovm_value::heap_types::LispString::from_emacs_bytes(replacement_bytes)
    } else {
        neovm_value::heap_types::LispString::from_unibyte(replacement_bytes)
    };

    Ok((buffer_start, buffer_end, replacement))
}

#[cfg(feature = "test-support")]
/// Replace the last match in SOURCE (Emacs-bytes) and return the resulting
/// Emacs-bytes. `source_multibyte` mirrors the source Lisp string's
/// `STRING_MULTIBYTE` flag and governs how the result is reassembled.
#[cfg_attr(feature = "test-support", visibility::make(pub))]
pub(crate) fn replace_match_string(
    source: &[u8],
    source_multibyte: bool,
    newtext: &str,
    fixedcase: bool,
    literal: bool,
    subexp: usize,
    match_data: &Option<MatchData>,
) -> Result<Vec<u8>, String> {
    replace_match_string_with_syntax(
        source,
        source_multibyte,
        newtext,
        fixedcase,
        literal,
        subexp,
        match_data,
        None,
        false,
    )
}

#[cfg(feature = "test-support")]
/// Variant of [`replace_match_string`] that threads the syntax table
/// and `case-symbols-as-words` into the case-preservation decision.
/// For pure string replacement (no buffer in scope), pass `None` for
/// the table to get GNU's standard-table baseline behavior.
#[allow(clippy::too_many_arguments)] // public replacement options mirror Lisp replace-match semantics
pub(crate) fn replace_match_string_with_syntax(
    source: &[u8],
    source_multibyte: bool,
    newtext: &str,
    fixedcase: bool,
    literal: bool,
    subexp: usize,
    match_data: &Option<MatchData>,
    syntax_table: Option<&crate::emacs_core::syntax::SyntaxTable>,
    case_symbols_as_words: bool,
) -> Result<Vec<u8>, String> {
    let (byte_start, byte_end, replacement) = compute_replacement_with_syntax(
        newtext,
        fixedcase,
        literal,
        subexp,
        match_data,
        source,
        source_multibyte,
        syntax_table,
        case_symbols_as_words,
    )?;
    if byte_end > source.len() || byte_start > byte_end {
        return Err(REPLACE_MATCH_SUBEXP_MISSING.to_string());
    }
    let mut out = Vec::with_capacity(byte_start + replacement.len() + (source.len() - byte_end));
    out.extend_from_slice(&source[..byte_start]);
    out.extend_from_slice(&replacement);
    out.extend_from_slice(&source[byte_end..]);
    Ok(out)
}

/// Convert a character position to a byte offset in a string.
pub fn char_pos_to_byte(s: &str, char_pos: usize) -> usize {
    s.char_indices()
        .nth(char_pos)
        .map(|(byte_pos, _)| byte_pos)
        .unwrap_or(s.len())
}

#[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
fn compute_replacement(
    newtext: &str,
    fixedcase: bool,
    literal: bool,
    subexp: usize,
    match_data: &Option<MatchData>,
    source: &[u8],
    source_multibyte: bool,
) -> Result<(usize, usize, Vec<u8>), String> {
    compute_replacement_with_syntax(
        newtext,
        fixedcase,
        literal,
        subexp,
        match_data,
        source,
        source_multibyte,
        None,
        false,
    )
}

/// Variant of [`compute_replacement`] that also threads a syntax
/// table and the `case-symbols-as-words` flag into
/// `apply_replace_match_case`.
///
/// GNU `src/search.c:2485-2505` checks `SYNTAX(prevc) == Sword` (or
/// `Ssymbol` when `case-symbols-as-words` is non-nil) on the buffer
/// syntax table. Audit findings #14 and #20 in
/// `drafts/regex-search-audit.md` track neomacs's divergence; this
/// helper is the threading point callers must hit to keep parity.
///
/// # Multibyte / unibyte handling (audit #13, issue #131)
///
/// GNU `src/search.c:2622-2720` runs an explicit byte conversion
/// loop over the replacement, branching on both the replacement
/// string's representation and the target buffer's
/// `enable-multibyte-characters` flag.
///
/// `source` is now the faithful Emacs-bytes view of the searched
/// text and is indexed/sliced directly by Emacs-byte offsets. The
/// match-group positions are converted to Emacs-byte offsets the same
/// way the matcher decodes characters (`emacs_char::string_char`), so
/// eight-bit raw bytes and Private-Use-Area glyphs survive intact
/// instead of round-tripping through the legacy PUA-sentinel storage
/// form.
#[allow(clippy::too_many_arguments)] // private worker carries the same explicit replacement semantics
fn compute_replacement_with_syntax(
    newtext: &str,
    fixedcase: bool,
    literal: bool,
    subexp: usize,
    match_data: &Option<MatchData>,
    source: &[u8],
    source_multibyte: bool,
    syntax_table: Option<&crate::emacs_core::syntax::SyntaxTable>,
    case_symbols_as_words: bool,
) -> Result<(usize, usize, Vec<u8>), String> {
    use neovm_value::emacs_char::char_to_byte_pos;

    let md = match match_data {
        Some(md) => md,
        None => return Err(REPLACE_MATCH_SUBEXP_MISSING.to_string()),
    };

    if md.group(subexp).is_none() {
        return Err(REPLACE_MATCH_SUBEXP_MISSING.to_string());
    }
    let char_range = md
        .group_zero_based_char_range(subexp)
        .expect("group existence checked above");
    let byte_start = char_to_byte_pos(source, char_range.start().get());
    let byte_end = char_to_byte_pos(source, char_range.end().get());

    if byte_end > source.len() || byte_start > byte_end {
        return Err(REPLACE_MATCH_SUBEXP_MISSING.to_string());
    }

    let mut replacement = if literal {
        newtext.as_bytes().to_vec()
    } else {
        build_replacement(newtext, md, source)?
    };

    if !fixedcase {
        let matched = &source[byte_start..byte_end];
        replacement = apply_match_case_with_syntax(
            replacement,
            matched,
            source_multibyte,
            syntax_table,
            case_symbols_as_words,
        );
    }

    Ok((byte_start, byte_end, replacement))
}

/// Build a replacement string handling `\&` (whole match) and
/// `\N` (group N, 1-9 only).
///
/// Error semantics mirror GNU `src/search.c:2545-2714` exactly:
///
/// - `\&` → the whole match (`md.groups[0]`). See search.c:2560
///   and search.c:2701.
/// - `\1`..`\9` → the Nth subgroup. `\0` is NOT accepted: GNU's
///   `Freplace_match` loop at search.c:2565 explicitly checks
///   `c >= '1' && c <= '9'`, mirrored at search.c:2703. Any `\0`
///   falls into the `"Invalid use of \\ in replacement text"`
///   error branch at search.c:2584 and 2713. This was audit
///   finding #11 in `drafts/regex-search-audit.md`: before this
///   fix, our `'0'..='9'` range accepted `\0` and returned the
///   whole match.
/// - `\\` → a literal backslash (search.c:2581-2582 and 2708-2709).
/// - `\?` → GNU's string path at search.c:2583 has an explicit
///   `else if (c != '?')` exception: when `c == '?'` neither
///   `substart >= 0` nor `delbackslash` is set, so `lastpos`
///   doesn't advance and the `\?` bytes fall through into the
///   next "middle" copy, effectively emitting the literal `\?`.
///   We mirror that here for both code paths (buffer/string).
/// - Any other `\X` → the same "Invalid use of `\\' in replacement
///   text" error. This was audit finding #12: before this fix, our
///   catch-all silently emitted the literal `\X`.
///
/// The caller (`compute_replacement`) propagates the error; the
/// outer search builtin signals a Lisp error with the GNU-shaped
/// message.
fn build_replacement(template: &str, md: &MatchData, source: &[u8]) -> Result<Vec<u8>, String> {
    use neovm_value::emacs_char::char_to_byte_pos;

    const INVALID_BACKSLASH_MSG: &str = "Invalid use of `\\' in replacement text";

    fn next_char_at(s: &str, byte_idx: usize) -> Option<(char, usize)> {
        s.get(byte_idx..)
            .and_then(|tail| tail.chars().next().map(|ch| (ch, ch.len_utf8())))
    }

    /// Extract the matched group's Emacs-bytes from `source`.
    fn extract_group<'a>(source: &'a [u8], md: &MatchData, group: usize) -> Option<&'a [u8]> {
        let range = md.group_zero_based_char_range(group)?;
        let bs = char_to_byte_pos(source, range.start().get());
        let be = char_to_byte_pos(source, range.end().get());
        if be <= source.len() && bs <= be {
            Some(&source[bs..be])
        } else {
            None
        }
    }

    let mut out: Vec<u8> = Vec::with_capacity(template.len());
    let bytes = template.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        if bytes[i] == b'\\' && i + 1 < len {
            let (next, next_len) =
                next_char_at(template, i + 1).expect("byte index must be char boundary");
            match next {
                '&' => {
                    // Whole match
                    if let Some(text) = extract_group(source, md, 0) {
                        out.extend_from_slice(text);
                    }
                    i += 1 + next_len;
                }
                '1'..='9' => {
                    // GNU search.c:2549 — explicit `c >= '1' && c <= '9'`.
                    // `\0` intentionally falls through to the error arm.
                    let group = (next as u8 - b'0') as usize;
                    if let Some(text) = extract_group(source, md, group) {
                        out.extend_from_slice(text);
                    }
                    i += 1 + next_len;
                }
                '\\' => {
                    // GNU search.c:2581-2582, 2708-2709.
                    out.push(b'\\');
                    i += 1 + next_len;
                }
                '?' => {
                    // GNU search.c:2583 `else if (c != '?')`.
                    // `\?` is passed through literally in the
                    // string path; we honor that for both paths.
                    out.push(b'\\');
                    out.push(b'?');
                    i += 1 + next_len;
                }
                _ => {
                    // GNU search.c:2584, 2713 — any other backslash
                    // sequence (`\0`, `\n`, `\X`, …) signals an
                    // `error ("Invalid use of `\\' in replacement
                    // text")`.
                    return Err(INVALID_BACKSLASH_MSG.to_string());
                }
            }
        } else {
            // Template bytes are UTF-8 (valid Emacs-bytes); copy verbatim.
            out.push(bytes[i]);
            i += 1;
        }
    }

    Ok(out)
}

#[cfg_attr(feature = "test-support", visibility::make(pub))]
#[allow(dead_code)] // grandfathered when dead_code lint was enabled; delete or wire up
fn apply_match_case(replacement: &str, matched: &str) -> String {
    apply_replace_match_case(replacement, matched)
}

/// Byte-faithful case preservation for the replace core (issue #131).
///
/// `replacement` and `matched` are Emacs-bytes; `source_multibyte` mirrors the
/// searched text's `STRING_MULTIBYTE` flag so eight-bit raw bytes and
/// Private-Use-Area glyphs are analyzed/cased through the LispString case
/// primitives instead of the legacy PUA-sentinel storage form.
fn apply_match_case_with_syntax(
    replacement: Vec<u8>,
    matched: &[u8],
    source_multibyte: bool,
    syntax_table: Option<&crate::emacs_core::syntax::SyntaxTable>,
    case_symbols_as_words: bool,
) -> Vec<u8> {
    use crate::emacs_core::casefiddle::{
        apply_replace_match_case_lisp, apply_replace_match_case_lisp_with,
    };
    use crate::emacs_core::syntax::SyntaxClass;
    use neovm_value::heap_types::LispString;

    let make_lisp = |bytes: Vec<u8>| {
        if source_multibyte {
            LispString::from_emacs_bytes(bytes)
        } else {
            LispString::from_unibyte(bytes)
        }
    };
    let replacement_lisp = make_lisp(replacement);
    let matched_lisp = make_lisp(matched.to_vec());

    let result = match syntax_table {
        None => apply_replace_match_case_lisp(&replacement_lisp, &matched_lisp),
        Some(table) => {
            apply_replace_match_case_lisp_with(&replacement_lisp, &matched_lisp, move |ch| {
                let class = table.char_syntax(ch);
                class == SyntaxClass::Word
                    || (case_symbols_as_words && class == SyntaxClass::Symbol)
            })
        }
    };
    result.as_bytes().to_vec()
}

/// Debug-only publish/read counters sizing the lazy-match-data redesign:
/// how many group endpoints are byte->char converted at publish vs how many
/// are ever read back. Read by the ignored probe test
/// `match_publish_read_stats_probe`; absent from optimized builds.
#[cfg(debug_assertions)]
#[doc(hidden)]
pub mod match_stats {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) static PUBLISHES: AtomicUsize = AtomicUsize::new(0);
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) static PUBLISHED_GROUP0: AtomicUsize = AtomicUsize::new(0);
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) static PUBLISHED_SUB: AtomicUsize = AtomicUsize::new(0);
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) static READ_GROUP0: AtomicUsize = AtomicUsize::new(0);
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) static READ_SUB: AtomicUsize = AtomicUsize::new(0);
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) static FULL_EXPORTS: AtomicUsize = AtomicUsize::new(0);

    pub(crate) fn count_publish(groups: &[Option<super::EmacsByteRange>]) {
        PUBLISHES.fetch_add(1, Ordering::Relaxed);
        let live = groups.iter().filter(|g| g.is_some()).count();
        if !groups.is_empty() && groups[0].is_some() {
            PUBLISHED_GROUP0.fetch_add(1, Ordering::Relaxed);
            PUBLISHED_SUB.fetch_add(live - 1, Ordering::Relaxed);
        } else {
            PUBLISHED_SUB.fetch_add(live, Ordering::Relaxed);
        }
    }

    pub(crate) fn count_group_read(index: usize) {
        if index == 0 {
            READ_GROUP0.fetch_add(1, Ordering::Relaxed);
        } else {
            READ_SUB.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[doc(hidden)]
    pub fn count_full_export() {
        FULL_EXPORTS.fetch_add(1, Ordering::Relaxed);
    }

    /// Distinct converted-group demand: bump once per (match-data, group)
    /// pair whose Some value a reader actually saw. Under lazy conversion
    /// exactly these groups would still convert.
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) static FIRST_SOME_G0: AtomicUsize = AtomicUsize::new(0);
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) static FIRST_SOME_SUB: AtomicUsize = AtomicUsize::new(0);

    pub(crate) fn count_first_some_read(mask: &std::cell::Cell<u64>, index: usize) {
        if index >= 64 {
            return;
        }
        let bits = mask.get();
        let bit = 1u64 << index;
        if bits & bit == 0 {
            mask.set(bits | bit);
            if index == 0 {
                FIRST_SOME_G0.fetch_add(1, Ordering::Relaxed);
            } else {
                FIRST_SOME_SUB.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Zero every debug-only match-data counter (a counter reset; cross-crate
    /// callers use the `test_support::authority` fence).
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn reset() {
        for counter in [
            &PUBLISHES,
            &PUBLISHED_GROUP0,
            &PUBLISHED_SUB,
            &READ_GROUP0,
            &READ_SUB,
            &FULL_EXPORTS,
            &FIRST_SOME_G0,
            &FIRST_SOME_SUB,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn buffer_search_translation_table_with_symbols(
    buf: &Buffer,
    case_fold: bool,
    mode: SymbolMode,
) -> Option<neovm_value::value::Value> {
    if !case_fold {
        return None;
    }
    crate::emacs_core::casetab::buffer_case_canon_table_with_symbols(buf, mode)
}

/// Debug-only carrier TLS fingerprint for this module's classified records.
#[cfg(debug_assertions)]
#[doc(hidden)]
pub fn carrier_tls_fingerprint(h: &mut u64) {
    neovm_value::tls_fingerprint::mix(
        h,
        LISP_REGEX_PATTERN_CACHE.with(|slot| slot.borrow().len() as u64),
    );
    neovm_value::tls_fingerprint::mix(
        h,
        LITERAL_TRT_CACHE.with(|slot| slot.borrow().is_some() as u64),
    );
    neovm_value::tls_fingerprint::mix(
        h,
        SEARCH_PATTERN_CACHE.with(|slot| slot.borrow().len() as u64),
    );
}

#[doc(hidden)]
impl<'a> PropertizeFrontier<'a> {
    #[doc(hidden)]
    pub fn new(byte: EmacsBytePos, crossed: &'a std::cell::Cell<Option<EmacsBytePos>>) -> Self {
        Self { byte, crossed }
    }
}

#[cfg(test)]
#[path = "tests/regex_test.rs"]
mod tests;

/// VIS read row (lead #1052): reference getter for the compiled pattern.
#[cfg(any(test, feature = "test-support"))]
impl LispRegexPatternCacheEntry {
    #[cfg_attr(feature = "test-support", visibility::make(pub))]
    pub(crate) fn compiled(&self) -> &Rc<CompiledPattern> {
        &self.compiled
    }
}
