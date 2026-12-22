//! `clear_string_intervals` matches GNU `set_text_properties` for a whole string.
//!
//! An interval-free string returns false and does not fire display watches. A
//! string that has an interval tree returns true, fires its display watch, and
//! drops the tree (`src/textprop.c`, emacs-31.1).

use super::*;
use crate::heap_types::LispString;
use crate::tagged::header::WATCH_DISPLAY;
use crate::tagged::mutate::{clear_string_intervals, with_string_text_props_mut};

fn has_intervals(value: TaggedValue) -> bool {
    let ptr = value.as_string_ptr().expect("string");
    // SAFETY: the fixture string is live on this heap and uniquely owned.
    unsafe { (*ptr).header.has_props() }
}

fn arm_display_watch(value: TaggedValue) -> DisplayWatchSnapshot {
    let ptr = value.as_string_ptr().expect("string");
    unsafe { (*ptr).header.arm_watch_bits(WATCH_DISPLAY) };
    DisplayWatchSnapshot::capture().expect("installed heap")
}

#[test]
fn interval_free_clear_returns_false_and_does_not_bump_watch() {
    let mut heap = TaggedHeap::new();
    set_tagged_heap(&mut heap);
    let value = heap.alloc_string(LispString::from_unibyte(b"abc".to_vec()));
    assert!(!has_intervals(value));
    let snap = arm_display_watch(value);

    assert!(
        !clear_string_intervals(value),
        "an interval-free string clear is GNU nil"
    );

    assert!(
        snap.unchanged(),
        "a no-op clear must not bump DisplayWatchSnapshot"
    );
    assert!(!has_intervals(value));
}

#[test]
fn clearing_an_interval_tree_bumps_watch_and_drops_it() {
    let mut heap = TaggedHeap::new();
    set_tagged_heap(&mut heap);
    let value = heap.alloc_string(LispString::from_unibyte(b"prop".to_vec()));
    with_string_text_props_mut(value, |_| {}).expect("install an interval tree");
    assert!(has_intervals(value));
    let snap = arm_display_watch(value);

    assert!(clear_string_intervals(value));

    assert!(
        !snap.unchanged(),
        "dropping an interval tree must bump DisplayWatchSnapshot"
    );
    assert!(!has_intervals(value));
}

fn fresh_string(bytes: &[u8]) -> TaggedValue {
    let heap: &'static mut TaggedHeap = Box::leak(Box::new(TaggedHeap::new()));
    set_tagged_heap(heap);
    heap.alloc_string(LispString::from_unibyte(bytes.to_vec()))
}

fn char_len(value: TaggedValue) -> usize {
    value.as_lisp_string().expect("string").schars()
}

fn whole_range(value: TaggedValue) -> crate::value::positions::CharRange {
    crate::value::positions::CharRange::from_usize(0, char_len(value))
}

fn put_face(value: TaggedValue, face: TaggedValue) {
    let len = char_len(value);
    crate::value::mutate_string_text_properties(value, |table| {
        table.put_property_for_object_char_len(
            whole_range(value),
            crate::value::positions::CharLen::new(len),
            TaggedValue::symbol("face"),
            face,
        );
    })
    .expect("string");
}

#[test]
fn noop_put_of_an_equal_value_does_not_bump_watch() {
    let value = fresh_string(b"abcd");
    let bold = TaggedValue::symbol("bold");
    put_face(value, bold);
    let snap = arm_display_watch(value);

    put_face(value, bold);

    assert!(
        snap.unchanged(),
        "putting the property the string already has must not bump watch"
    );
}

#[test]
fn remove_of_an_absent_property_does_not_bump_watch() {
    let value = fresh_string(b"abcd");
    put_face(value, TaggedValue::symbol("bold"));
    let snap = arm_display_watch(value);
    let names = [TaggedValue::symbol("absent-prop")];

    let removed = crate::value::mutate_string_text_properties(value, |table| {
        table.remove_properties_in_char_range(whole_range(value), &names)
    })
    .expect("string");

    assert!(!removed, "the name is not on the string");
    assert!(
        snap.unchanged(),
        "a remove that removes nothing must not bump watch"
    );
}

#[test]
fn emptying_a_string_interval_tree_bumps_watch_and_clears_flag() {
    let value = fresh_string(b"abcd");
    put_face(value, TaggedValue::symbol("bold"));
    assert!(has_intervals(value));
    let snap = arm_display_watch(value);

    crate::value::mutate_string_text_properties(value, |table| {
        *table = crate::value::text_props::TextPropertyTable::new();
    })
    .expect("string");

    assert!(
        !snap.unchanged(),
        "emptying the tree must bump DisplayWatchSnapshot"
    );
    assert!(!has_intervals(value));
}

#[test]
fn writing_an_equal_text_property_table_does_not_bump_watch() {
    let value = fresh_string(b"abcd");
    put_face(value, TaggedValue::symbol("bold"));
    let table = crate::value::get_string_text_properties_table_for_value(value)
        .expect("the face property is installed");
    let snap = arm_display_watch(value);

    crate::value::set_string_text_properties_table_for_value(value, table);

    assert!(
        snap.unchanged(),
        "writing an equal interval table must not bump watch"
    );
    assert!(has_intervals(value));
}

#[test]
fn write_back_of_an_equal_plist_spine_installs_the_new_conses() {
    let value = fresh_string(b"abcd");
    put_face(value, TaggedValue::symbol("bold"));
    let before = crate::value::get_string_text_properties_table_for_value(value)
        .expect("table")
        .interval_plist_at_char_pos(crate::value::positions::CharPos0::ZERO)
        .expect("plist");
    let copied = crate::value::get_string_text_properties_table_for_value(value)
        .expect("table")
        .copy_interval_plist_spines();

    crate::value::set_string_text_properties_table_for_value(value, copied);

    let after = crate::value::get_string_text_properties_table_for_value(value)
        .expect("table")
        .interval_plist_at_char_pos(crate::value::positions::CharPos0::ZERO)
        .expect("plist");
    assert!(
        !crate::value::eq_value(&before, &after),
        "an equal plist spine must replace the previous cons"
    );
}

#[test]
fn changed_put_of_a_different_value_bumps_watch() {
    let value = fresh_string(b"abcd");
    put_face(value, TaggedValue::symbol("bold"));
    let snap = arm_display_watch(value);

    put_face(value, TaggedValue::symbol("italic"));

    assert!(
        !snap.unchanged(),
        "changing a property value must bump DisplayWatchSnapshot"
    );
}

#[test]
fn changed_remove_of_a_present_property_bumps_watch() {
    let value = fresh_string(b"abcd");
    put_face(value, TaggedValue::symbol("bold"));
    let snap = arm_display_watch(value);
    let names = [TaggedValue::symbol("face")];

    let removed = crate::value::mutate_string_text_properties(value, |table| {
        table.remove_properties_in_char_range(whole_range(value), &names)
    })
    .expect("string");

    assert!(removed, "face was on the string");
    assert!(
        !snap.unchanged(),
        "removing a present property must bump DisplayWatchSnapshot"
    );
}

#[test]
fn set_of_a_non_nil_plist_bumps_watch() {
    let value = fresh_string(b"abcd");
    let snap = arm_display_watch(value);
    let len = char_len(value);

    crate::value::mutate_string_text_properties(value, |table| {
        table.set_properties_for_object_char_len(
            whole_range(value),
            crate::value::positions::CharLen::new(len),
            vec![(TaggedValue::symbol("face"), TaggedValue::symbol("bold"))],
        );
    })
    .expect("string");

    assert!(
        !snap.unchanged(),
        "set-text-properties of a non-nil plist must bump DisplayWatchSnapshot"
    );
}

#[test]
fn add_of_a_new_property_name_bumps_watch() {
    let value = fresh_string(b"abcd");
    put_face(value, TaggedValue::symbol("bold"));
    let snap = arm_display_watch(value);
    let len = char_len(value);
    let properties = [(TaggedValue::symbol("display"), TaggedValue::symbol("raise"))];

    let changed = crate::value::mutate_string_text_properties(value, |table| {
        table.apply_property_plist_for_object_char_len(
            whole_range(value),
            crate::value::positions::CharLen::new(len),
            &properties,
            crate::value::text_props::PropertyPlistApplication::AddProperties,
        )
    })
    .expect("string");

    assert!(changed, "a new name is added");
    assert!(
        !snap.unchanged(),
        "adding a new property name must bump DisplayWatchSnapshot"
    );
}
