//! Counted homes: the count form is fixed when a home is made, kept by a
//! copy of its root, and refused to a home made otherwise.

use std::sync::Arc;

use crate::diagram::{Arithmetic, RationalWeights, TddBuildError, Weights};
use crate::vtree::{Home, VarId, Vtree};
use crate::{Engine, Tdd};

thread_local! {
    /// [`force_counted`]'s setting on this thread.
    static FORCED_COUNTED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Make `Vtree::counted` answer `on` for every vtree on this thread, so a
/// test runs one diagram with the coefficients and without them; the test
/// harness gives each test a thread of its own.
pub(crate) fn force_counted(on: bool) {
    FORCED_COUNTED.with(|forced| forced.set(Some(on)));
}

thread_local! {
    static FORCED_ABSORBS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Turn absorption on counted homes on or off on this thread.
pub(crate) fn force_absorbs(on: bool) {
    FORCED_ABSORBS.with(|forced| forced.set(Some(on)));
}

/// [`force_absorbs`]'s setting on this thread, if any.
pub(crate) fn forced_absorbs() -> Option<bool> {
    FORCED_ABSORBS.with(std::cell::Cell::get)
}

/// [`force_counted`]'s setting on this thread, if any.
pub(crate) fn forced_counted() -> Option<bool> {
    FORCED_COUNTED.with(std::cell::Cell::get)
}

fn weights() -> Weights {
    Weights::new(RationalWeights::unit(4), Arithmetic::ExactRational)
}

#[test]
fn a_home_is_counted_when_made_so() {
    let home = Home::counted(Vtree::balanced(4)).unwrap();
    assert!(home.is_counted() && home.counted());
    assert!(Arc::ptr_eq(&Home::counted(Arc::clone(&home)).unwrap(), &home));
    assert!(Arc::ptr_eq(&Home::new(Arc::clone(&home)), &home));
    assert!(Vtree::projection(&home, [VarId(1), VarId(3)]).unwrap().counted());
    let copy = Vtree::clone(&home);
    assert!(copy.counted() && Home::new(copy).is_counted(), "a copy of the root keeps the form");
    assert!(matches!(Home::weighted(Arc::clone(&home), weights()), Err(TddBuildError::IncompatibleWeights)));
    assert!(matches!(Vtree::clone(&home).with_weights(weights()), Err(TddBuildError::IncompatibleWeights)));

    let weighted = Home::weighted(Vtree::balanced(4), weights()).unwrap();
    assert!(!weighted.is_counted());
    assert!(matches!(Home::counted(Arc::clone(&weighted)), Err(TddBuildError::IncompatibleCounting)));
    assert!(matches!(Home::counted(Vtree::balanced(4).with_weights(weights()).unwrap()), Err(TddBuildError::IncompatibleCounting)));
    if cfg!(tididi_counted) {
        return;
    }
    let plain = Home::new(Vtree::balanced(4));
    assert!(!plain.is_counted());
    assert!(matches!(Home::counted(Arc::clone(&plain)), Err(TddBuildError::IncompatibleCounting)));
    let own = Vtree::projection(&plain, [VarId(2)]).unwrap();
    assert!(matches!(Home::counted(own), Err(TddBuildError::IncompatibleCounting)));
}

// Padded form: the padded sum-out. On a home the summed-out leaves are
// regions, which `restructure_to` refuses.
/// `(x ∧ y) ∧ (z1 ↔ z2)` on a counted root, `z1` and `z2` summed out: the
/// root stores its repeated pair once, moved onto a counted home it keeps
/// the coefficients, and moved onto a plain home it stores both copies
/// again.
#[test]
fn a_counted_diagram_moved_to_a_plain_home_stores_its_copies() {
    let mut root = Vtree::balanced(4);
    root.index = crate::vtree::RootIndex::new(None, None, true);
    let home = Home::unchecked(&Arc::new(root));
    let eng = Engine::new();
    let iff = eng.and(eng.clause(&home, [-2, 4]).unwrap(), eng.clause(&home, [2, -4]).unwrap()).unwrap();
    let mut f = eng.and(Tdd::cube(&home, [1, 3]).unwrap(), iff).unwrap();
    eng.marginalize(&mut f, |v| v.0 == 2 || v.0 == 4).unwrap();
    eng.reduce_plain(&mut f, crate::reduce::ReductionPlan::default()).unwrap();
    assert!(f.has_pair_counts());
    assert_eq!((f.pair_count(), f.pair_copies()), (f.pair_copies() - 1, f.pair_count() + 1));
    let count = f.model_count().unwrap();

    let order = [VarId(3), VarId(4), VarId(1), VarId(2)];
    let mut kept = f.clone();
    kept.restructure_to(&Home::counted(Vtree::balanced_over(&order).unwrap()).unwrap(), usize::MAX).unwrap();
    assert!(kept.has_pair_counts(), "a counted home keeps the coefficients");
    if cfg!(tididi_counted) {
        return;
    }
    f.restructure_to(&Home::new(Vtree::balanced_over(&order).unwrap()), usize::MAX).unwrap();
    assert!(!f.has_pair_counts());
    assert_eq!(f.model_count().unwrap(), count);
    crate::test_helpers::check::check_all_fast(&f, "moved");
}
