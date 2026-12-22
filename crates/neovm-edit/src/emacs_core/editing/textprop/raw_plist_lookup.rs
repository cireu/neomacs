//! Exact raw plist lookup with one closed-traversal observation selection.

use neovm_value::value::{Value, eq_value};

struct ConsParts {
    car: Value,
    cdr: Value,
}

// Private policy types keep the unobserved entry behind the selector below.
trait ReadPolicy {
    fn parts(cell: Value) -> Option<ConsParts>;
    fn car(cell: Value) -> Value;
    fn cdr(cell: Value) -> Value;
}

struct Unobserved;

impl ReadPolicy for Unobserved {
    #[inline(always)]
    fn parts(cell: Value) -> Option<ConsParts> {
        if !cell.is_cons() {
            return None;
        }
        Some(ConsParts {
            car: cell.cons_car_unobserved(),
            cdr: cell.cons_cdr_unobserved(),
        })
    }

    #[inline(always)]
    fn car(cell: Value) -> Value {
        cell.cons_car_unobserved()
    }

    #[inline(always)]
    fn cdr(cell: Value) -> Value {
        cell.cons_cdr_unobserved()
    }
}

#[inline]
#[doc(hidden)]
pub fn get(plist: Value, prop: Value) -> Option<Value> {
    // Empty/default-absent plists retain their old return before any selector.
    if !plist.is_cons() {
        return None;
    }
    lookup::<Unobserved>(plist, prop)
}

#[inline]
fn lookup<P: ReadPolicy>(plist: Value, prop: Value) -> Option<Value> {
    let mut tail = plist;
    loop {
        let ConsParts { car, cdr } = P::parts(tail)?;
        if !cdr.is_cons() {
            return None;
        }
        if eq_value(&car, &prop) {
            return Some(P::car(cdr));
        }
        tail = P::cdr(cdr);
    }
}
