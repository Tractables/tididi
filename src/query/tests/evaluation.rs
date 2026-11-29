use crate::vtree::Home;
use std::sync::atomic::{AtomicUsize, Ordering};
use super::*;
use std::cell::Cell;
use std::rc::Rc;
use crate::diagram::{EvalAlgebra, LeafLabel, RationalWeights, LEAF_WIDTH};
use crate::limits::{LimitConfig, StopCallback, StopDecision};
use crate::OperationError;
use crate::test_helpers::assert_canonical;

// Padded form: its levels are named by the full vtree's nodes.
/// A clause with a free variable, built before any resource limit is armed.
fn fixture() -> Tdd {
    let f = Tdd::clause(&crate::vtree::Home::unchecked(&Arc::new(Vtree::balanced(8))), [1, 3, -5]).unwrap();
    assert_canonical(&f);
    f
}

/// Sweep `cut` across `0..128`, stopping at the `cut`-th callback invocation,
/// and assert that every stopped call returns `OperationError::Stopped` while
/// an unstopped retry returns `expected`.
fn assert_stops_across_cuts<V: PartialEq + std::fmt::Debug>(
    eng: &Engine,
    expected: V,
    eval: impl Fn() -> Result<V, OperationError>,
) {
    let mut completed = false;
    for cut in 0..128 {
        let calls = Arc::new(AtomicUsize::new(0));
        let callback_calls = calls.clone();
        let result = {
            let _limit = eng.limits().scope(LimitConfig::none().with_stop_callback(Some(
                StopCallback::new(move |_, _| {
                    let call = callback_calls.fetch_add(1, Ordering::Relaxed);
                    if call == cut { StopDecision::Stop } else { StopDecision::Continue }
                }),
            )));
            eval()
        };
        assert_eq!(eval().unwrap(), expected);
        match result {
            Ok(value) => {
                assert_eq!(value, expected);
                assert!(cut > 2);
                completed = true;
                break;
            }
            Err(error) => assert_eq!(error, OperationError::Stopped),
        }
    }
    assert!(completed);
}

#[test]
fn algebra_evaluation_recovers_from_every_buffer_refusal() {
    let eng = Engine::new();
    let f = fixture();
    let algebra = RationalWeights::unit(8);
    let expected = crate::test_helpers::rat(224, 1);
    {
        let _limit = eng.limits().scope(LimitConfig::none().with_memory_budget_bytes(Some(0)));
        assert_eq!(eng.evaluate(&f, &algebra), Err(OperationError::OverBudget));
    }
    let mut completed = false;
    for reserve in 0..128 {
        eng.refuse_nth_reserve(reserve);
        let result = eng.evaluate(&f, &algebra);
        eng.limits().grant_every_reserve();
        assert_eq!(eng.evaluate(&f, &algebra).unwrap(), expected);
        match result {
            Ok(value) => { assert_eq!(value, expected); completed = true; break; }
            Err(error) => assert_eq!(error, OperationError::OverBudget),
        }
    }
    assert!(completed, "the sweep must reach the first successful reserve count");
    assert_canonical(&f);
}

#[test]
fn algebra_evaluation_stops_at_entry_during_work_and_before_return() {
    let eng = Engine::new();
    eng.limits().pin_reduce_poll_stride(Some(1));
    let f = fixture();
    let algebra = RationalWeights::unit(8);
    assert_stops_across_cuts(&eng, crate::test_helpers::rat(224, 1), || {
        eng.evaluate(&f, &algebra)
    });
    // A short walk must flush its final work even below the default stride.
    eng.limits().pin_reduce_poll_stride(None);
    for f in [Tdd::one(&Home::new(Vtree::leaf(VarId(1)))), Tdd::zero(&Home::new(Vtree::balanced(3)))] {
        assert_canonical(&f);
        let calls = Arc::new(AtomicUsize::new(0));
        let _limit = eng.limits().scope(LimitConfig::none().with_stop_callback(Some(
            StopCallback::new(move |_, _| {
                let call = calls.fetch_add(1, Ordering::Relaxed);
                if call == 1 { StopDecision::Stop } else { StopDecision::Continue }
            }))));
        assert_eq!(eng.evaluate(&f, &algebra), Err(OperationError::Stopped));
    }
}

/// The closing stop test charges no work of its own: evaluating the false
/// diagram walks nothing, so the work clock does not move.
#[test]
fn the_closing_stop_test_charges_no_work() {
    let eng = Engine::new();
    let f = Tdd::zero(&Home::new(Vtree::balanced(3)));
    assert_canonical(&f);
    let mark = eng.limits().mark();
    eng.evaluate(&f, &RationalWeights::unit(3)).unwrap();
    assert_eq!(eng.limits().work_since(mark), 0);
}

/// Records live algebra values and the charged column-buffer high-water mark.
#[derive(Default)]
struct Usage {
    live: Cell<usize>,
    peak_values: Cell<usize>,
    peak_bytes: Cell<u64>,
}

struct Value {
    truth: bool,
    usage: Rc<Usage>,
}

impl Value {
    /// Create one tracked value.
    fn new(truth: bool, usage: &Rc<Usage>) -> Self {
        let live = usage.live.get() + 1;
        usage.live.set(live);
        usage.peak_values.set(usage.peak_values.get().max(live));
        Self { truth, usage: usage.clone() }
    }
}

impl Clone for Value {
    fn clone(&self) -> Self { Self::new(self.truth, &self.usage) }
}

impl Drop for Value {
    fn drop(&mut self) { self.usage.live.set(self.usage.live.get() - 1); }
}

struct TrackedBoolean<'a> {
    eng: &'a Engine,
    usage: Rc<Usage>,
}

impl EvalAlgebra for TrackedBoolean<'_> {
    type Value = Value;
    fn zero(&self) -> Value {
        self.usage.peak_bytes.set(self.usage.peak_bytes.get().max(self.eng.limits().meters().in_flight_bytes));
        Value::new(false, &self.usage)
    }
    fn one(&self) -> Value { Value::new(true, &self.usage) }
    fn leaf(&self, _: VarId, label: LeafLabel) -> Value {
        Value::new(label != LeafLabel::Zero, &self.usage)
    }
    fn add_assign(&self, a: &mut Value, b: &Value) { a.truth |= b.truth; }
    fn mul(&self, a: &Value, b: &Value) -> Value { Value::new(a.truth && b.truth, &self.usage) }
}

// Padded form: the peak is compared with a column per level of the full vtree.
#[test]
fn algebra_columns_use_less_memory_than_allocating_every_level() {
    for tree in [Vtree::balanced(128), Vtree::linear(128)] {
        let eng = Engine::new();
        let f = Tdd::one(&crate::vtree::Home::unchecked(&Arc::new(tree)));
        assert_canonical(&f);
        let usage = Rc::new(Usage::default());
        let algebra = TrackedBoolean { eng: &eng, usage: usage.clone() };
        let value = eng.evaluate(&f, &algebra).unwrap();
        assert!(value.truth);
        drop(value);
        assert_eq!(usage.live.get(), 0);
        let eager_slots: usize = f.vtree().bottomup().map(|t| f.reference_slot_count(t)).sum();
        let eager_bytes = (f.vtree().num_nodes() * std::mem::size_of::<Vec<Value>>()
            + eager_slots * std::mem::size_of::<Value>()) as u64;
        assert!(usage.peak_values.get() < eager_slots);
        assert!(usage.peak_bytes.get() < eager_bytes);
        eprintln!("{} levels: peak {} values / {} eager slots; {} charged bytes / {} eager bytes",
            f.vtree().num_nodes(), usage.peak_values.get(), eager_slots, usage.peak_bytes.get(), eager_bytes);
        // Reusing freed budget must allow the same pass under its measured peak.
        let _limit = eng.limits().scope(LimitConfig::none().with_memory_budget_bytes(Some(usage.peak_bytes.get())));
        assert!(eng.evaluate(&f, &algebra).unwrap().truth);
        assert_eq!(usage.live.get(), 0);
    }
}

#[test]
fn custom_algebra_panics_propagate_and_leave_the_engine_usable() {
    struct Panics;
    impl EvalAlgebra for Panics {
        type Value = usize;
        fn zero(&self) -> usize { 0 }
        fn one(&self) -> usize { 1 }
        fn leaf(&self, _: VarId, _: LeafLabel) -> usize { panic!("caller algebra failed") }
        fn add_assign(&self, a: &mut usize, b: &usize) { *a += b; }
        fn mul(&self, a: &usize, b: &usize) -> usize { a * b }
    }
    let eng = Engine::new();
    let f = fixture();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eng.evaluate(&f, &Panics))).unwrap_err();
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"caller algebra failed"));
    assert_eq!(eng.evaluate(&f, &RationalWeights::unit(8)).unwrap(), crate::test_helpers::rat(224, 1));
}

#[test]
fn an_overriding_sum_of_products_is_used_and_agrees_with_the_default() {
    // Weighted model counts, a weight of its own per variable, so that a
    // product taken with the wrong partner shows. The override sums the
    // left values of the pairs that name one right child, by the value's
    // address, and multiplies each sum once.
    struct Regrouped { pairs: Cell<usize>, products: Cell<usize> }
    impl EvalAlgebra for Regrouped {
        type Value = u128;
        fn zero(&self) -> u128 { 0 }
        fn one(&self) -> u128 { 1 }
        fn leaf(&self, var: VarId, label: LeafLabel) -> u128 { column_weight(var, label) }
        fn add_assign(&self, a: &mut u128, b: &u128) { *a += b; }
        fn mul(&self, a: &u128, b: &u128) -> u128 { a * b }
        fn sum_of_products<'v>(&self, pairs: impl ExactSizeIterator<Item = (&'v u128, &'v u128)>) -> u128 {
            self.pairs.set(self.pairs.get() + pairs.len());
            let mut by_right: Vec<(&u128, u128)> = Vec::new();
            for (a, b) in pairs {
                match by_right.iter_mut().find(|(right, _)| std::ptr::eq(*right, b)) {
                    Some((_, sum)) => *sum += a,
                    None => by_right.push((b, *a)),
                }
            }
            self.products.set(self.products.get() + by_right.len());
            by_right.iter().map(|&(b, sum)| sum * b).sum()
        }
    }
    let eng = Engine::new();
    let mut rng = crate::vtree::rng::Lcg::new(29);
    let vars: Vec<VarId> = (1..=12).map(VarId).collect();
    for tree in [Vtree::balanced(14), Vtree::linear(14), Vtree::random(14, 3)] {
        let vtree = crate::vtree::Home::new(tree);
        for round in 0..6u64 {
            // Few values of the last variables, so that right children repeat.
            let rows: Vec<u64> = (0..200 + 150 * round)
                .map(|_| (rng.next_u64() & 0x3ff) | (rng.next_u64() % 3) << 10)
                .collect();
            let f = eng.from_models(&vtree, &vars, &rows).unwrap();
            assert_canonical(&f);
            let regrouped = Regrouped { pairs: Cell::new(0), products: Cell::new(0) };
            let value = eng.evaluate(&f, &regrouped).unwrap();
            assert!(regrouped.pairs.get() > 0, "the fold sums its products through sum_of_products");
            assert_eq!(value, eng.evaluate(&f, &PlainCounts).unwrap(), "round {round}");
        }
    }
}

#[test]
fn an_overriding_mul_add_is_used_and_agrees_with_the_default() {
    // Model counts with a leaf `One` worth two: the fold's sum of products.
    struct Counts { fused: Cell<usize> }
    impl EvalAlgebra for Counts {
        type Value = u128;
        fn zero(&self) -> u128 { 0 }
        fn one(&self) -> u128 { 1 }
        fn leaf(&self, _: VarId, label: LeafLabel) -> u128 {
            match label { LeafLabel::Zero => 0, LeafLabel::One => 2, _ => 1 }
        }
        fn add_assign(&self, a: &mut u128, b: &u128) { *a += b; }
        fn mul(&self, a: &u128, b: &u128) -> u128 { a * b }
        fn mul_add(&self, acc: &mut u128, a: &u128, b: &u128) {
            self.fused.set(self.fused.get() + 1);
            *acc += a * b;
        }
    }
    struct Plain;
    impl EvalAlgebra for Plain {
        type Value = u128;
        fn zero(&self) -> u128 { 0 }
        fn one(&self) -> u128 { 1 }
        fn leaf(&self, _: VarId, label: LeafLabel) -> u128 {
            match label { LeafLabel::Zero => 0, LeafLabel::One => 2, _ => 1 }
        }
        fn add_assign(&self, a: &mut u128, b: &u128) { *a += b; }
        fn mul(&self, a: &u128, b: &u128) -> u128 { a * b }
    }
    let eng = Engine::new();
    for tree in [Vtree::balanced(8), Vtree::linear(8)] {
        let vtree = crate::vtree::Home::new(tree);
        let f = Tdd::clause(&vtree, [1, 3, -5]).unwrap() & Tdd::clause(&vtree, [-2, 6]).unwrap();
        assert_canonical(&f);
        let fused = Counts { fused: Cell::new(0) };
        let value = eng.evaluate(&f, &fused).unwrap();
        assert!(fused.fused.get() > 0, "the fold accumulates through mul_add");
        assert_eq!(value, eng.evaluate(&f, &Plain).unwrap());
        assert_eq!(crate::test_helpers::rat(value as i64, 1), eng.evaluate(&f, &RationalWeights::unit(8)).unwrap());
    }
}

/// Weighted model counts with a weight of its own per variable, in columns of
/// two representations: an array for three slots (every leaf's) and a flat
/// buffer for any other width.
struct ColumnCounts {
    leaves: Cell<usize>,
    folds: Cell<usize>,
}

#[derive(Default)]
enum CountColumn {
    #[default]
    Empty,
    Leaf([u128; LEAF_WIDTH]),
    Flat(Vec<u128>),
}

fn column_weight(var: VarId, label: LeafLabel) -> u128 {
    match label {
        LeafLabel::Zero => 0,
        LeafLabel::Neg => 1,
        LeafLabel::Pos => 2 + var.0 as u128,
        LeafLabel::One => 3 + var.0 as u128,
    }
}

impl CountColumn {
    fn at(&self, slot: usize) -> u128 {
        match self {
            CountColumn::Leaf(v) => v[slot],
            CountColumn::Flat(v) => v[slot],
            CountColumn::Empty => panic!("a column read before it was written"),
        }
    }
}

impl crate::diagram::ColumnAlgebra for ColumnCounts {
    type Column = CountColumn;
    type Value = u128;
    fn zero(&self) -> u128 { 0 }
    fn column(&self, _: VtreeIdx, width: usize) -> CountColumn {
        match width == LEAF_WIDTH {
            true => CountColumn::Leaf([u128::MAX; LEAF_WIDTH]),
            false => CountColumn::Flat(vec![u128::MAX; width]),
        }
    }
    fn leaf(&self, _: VtreeIdx, var: VarId, label: LeafLabel, col: &mut CountColumn) {
        self.leaves.set(self.leaves.get() + 1);
        match col {
            CountColumn::Leaf(v) => v[label as usize] = column_weight(var, label),
            CountColumn::Flat(v) => v[label as usize] = column_weight(var, label),
            CountColumn::Empty => panic!("an unallocated leaf column"),
        }
    }
    fn fold(
        &self,
        _: VtreeIdx,
        slot: usize,
        pairs: crate::diagram::SlotPairs<'_>,
        left: &CountColumn,
        right: &CountColumn,
        out: &mut CountColumn,
    ) {
        self.folds.set(self.folds.get() + 1);
        let v: u128 = pairs.map(|(l, r)| left.at(l) * right.at(r)).sum();
        match out {
            CountColumn::Leaf(o) => o[slot] = v,
            CountColumn::Flat(o) => o[slot] = v,
            CountColumn::Empty => panic!("an unallocated column"),
        }
    }
    fn read(&self, _: VtreeIdx, col: CountColumn, slot: usize) -> u128 { col.at(slot) }
}

struct PlainCounts;
impl EvalAlgebra for PlainCounts {
    type Value = u128;
    fn zero(&self) -> u128 { 0 }
    fn one(&self) -> u128 { 1 }
    fn leaf(&self, var: VarId, label: LeafLabel) -> u128 { column_weight(var, label) }
    fn add_assign(&self, a: &mut u128, b: &u128) { *a += b; }
    fn mul(&self, a: &u128, b: &u128) -> u128 { a * b }
}

// Padded form: it values every variable of the vtree, which a projection does not hold.
#[test]
fn column_evaluation_agrees_with_evaluate_and_folds_every_node() {
    let eng = Engine::new();
    let mut rng = crate::vtree::rng::Lcg::new(31);
    let vars: Vec<VarId> = (1..=12).map(VarId).collect();
    for tree in [Vtree::balanced(14), Vtree::linear(14), Vtree::random(14, 5)] {
        let vtree = Arc::new(tree);
        for round in 0..5u64 {
            let rows: Vec<u64> = (0..100 + 200 * round)
                .map(|_| (rng.next_u64() & 0x3ff) | (rng.next_u64() % 3) << 10)
                .collect();
            let f = eng.from_models(&crate::vtree::Home::unchecked(&vtree), &vars, &rows).unwrap();
            assert_canonical(&f);
            let counts = ColumnCounts { leaves: Cell::new(0), folds: Cell::new(0) };
            assert_eq!(f.evaluate_columns(&counts).unwrap(), eng.evaluate(&f, &PlainCounts).unwrap(), "round {round}");
            assert_eq!(counts.leaves.get(), LEAF_WIDTH * vtree.num_leaves() as usize);
            let internal: usize = (0..vtree.num_nodes())
                .filter(|&t| !vtree.node(VtreeIdx(t as u32)).is_leaf())
                .map(|t| f.levels().unwrap()[t].slot_count())
                .sum();
            assert_eq!(counts.folds.get(), internal, "every internal node is folded once");
        }
        // The constants, and a literal whose output is a leaf level.
        for f in [Tdd::zero(&crate::vtree::Home::unchecked(&vtree)), Tdd::one(&crate::vtree::Home::unchecked(&vtree)), crate::literal(&crate::vtree::Home::unchecked(&vtree), -3).unwrap(), crate::literal(&crate::vtree::Home::unchecked(&vtree), 7).unwrap()] {
            assert_canonical(&f);
            let counts = ColumnCounts { leaves: Cell::new(0), folds: Cell::new(0) };
            assert_eq!(eng.evaluate_columns(&f, &counts).unwrap(), eng.evaluate(&f, &PlainCounts).unwrap());
        }
    }
}

// Padded form: the padded sum-out.
#[test]
fn column_evaluation_stops_refuses_and_rejects_marginal_levels() {
    let eng = Engine::new();
    eng.limits().pin_reduce_poll_stride(Some(1));
    let f = fixture();
    let counts = || ColumnCounts { leaves: Cell::new(0), folds: Cell::new(0) };
    let expected = eng.evaluate(&f, &PlainCounts).unwrap();
    assert_stops_across_cuts(&eng, expected, || eng.evaluate_columns(&f, &counts()));
    eng.limits().pin_reduce_poll_stride(None);
    {
        let _limit = eng.limits().scope(LimitConfig::none().with_memory_budget_bytes(Some(0)));
        assert_eq!(eng.evaluate_columns(&f, &counts()), Err(OperationError::OverBudget));
    }
    assert_eq!(eng.evaluate_columns(&f, &counts()).unwrap(), expected);
    let tree = Arc::new(Vtree::balanced(4));
    let mut marginal = Tdd::clause(&crate::vtree::Home::unchecked(&tree), [1, 2]).unwrap();
    assert_canonical(&marginal);
    crate::test_helpers::marginalize_under(&eng, &mut marginal, &[tree.root()]).unwrap();
    assert!(matches!(eng.evaluate_columns(&marginal, &counts()), Err(OperationError::MarginalLevel(_))));
    assert_canonical(&f);
}

/// Whether `slot` of level `t` holds the assignment `x` to the variables
/// under `t` (bit `v - 1` of `x` is variable `v`): a leaf by its label, a
/// node by any of its pairs.
fn holds(f: &Tdd, t: VtreeIdx, slot: u32, x: u64) -> bool {
    let vtree = f.vtree();
    if vtree.node(t).is_leaf() {
        let value = x >> (vtree.leaf_var(t).0 - 1) & 1 == 1;
        return match LeafLabel::from_idx(slot as usize) {
            LeafLabel::Zero => false,
            LeafLabel::Neg => !value,
            LeafLabel::Pos => value,
            LeafLabel::One => true,
        };
    }
    let (l, r) = vtree.children(t);
    f.stored_level(t).pairs_iter_of_idx(slot as usize).any(|p| holds(f, l, p.left.raw(), x) && holds(f, r, p.right.raw(), x))
}

/// The variables under `t`.
fn under(vtree: &Vtree, t: VtreeIdx) -> Vec<VarId> {
    match vtree.node(t).is_leaf() {
        true => vec![vtree.leaf_var(t)],
        false => {
            let (l, r) = vtree.children(t);
            let mut vars = under(vtree, l);
            vars.extend(under(vtree, r));
            vars
        }
    }
}

#[test]
fn evaluating_at_a_level_values_each_node_over_its_subtree() {
    let eng = Engine::new();
    let mut rng = crate::vtree::rng::Lcg::new(7);
    let vars: Vec<VarId> = (1..=9).map(VarId).collect();
    for tree in [Vtree::balanced(9), Vtree::linear(9), Vtree::random(9, 3), Vtree::random(9, 11)] {
        let vtree = crate::vtree::Home::new(tree);
        for round in 0..4u64 {
            let rows: Vec<u64> = (0..20 + 40 * round).map(|_| rng.next_u64() & 0x1ff).collect();
            let f = eng.from_models(&vtree, &vars, &rows).unwrap();
            assert_canonical(&f);
            for t in (0..vtree.num_nodes()).map(|t| VtreeIdx(t as u32)) {
                let values = f.evaluate_at(t, &PlainCounts).unwrap();
                assert_eq!(values.len(), f.reference_slot_count(t));
                // Each slot against the sum over the subtree's assignments
                // it holds.
                let below = under(&vtree, t);
                for (slot, &value) in values.iter().enumerate() {
                    let mut expected = 0u128;
                    for bits in 0..1u64 << below.len() {
                        let x = below.iter().enumerate().fold(0u64, |x, (i, v)| x | (bits >> i & 1) << (v.0 - 1));
                        if holds(&f, t, slot as u32, x) {
                            expected += below.iter().map(|&v| PlainCounts.leaf(v, if x >> (v.0 - 1) & 1 == 1 { LeafLabel::Pos } else { LeafLabel::Neg })).product::<u128>();
                        }
                    }
                    assert_eq!(value, expected, "round {round}, level {}, slot {slot}", t.idx());
                }
                // The columns agree slot for slot.
                let counts = ColumnCounts { leaves: Cell::new(0), folds: Cell::new(0) };
                let column = eng.evaluate_columns_at(&f, t, &counts).unwrap();
                for (slot, &value) in values.iter().enumerate() {
                    assert_eq!(column.at(slot), value, "round {round}, level {}, slot {slot}", t.idx());
                }
                assert_eq!(counts.leaves.get(), LEAF_WIDTH * below.len(), "only the subtree's leaves are seeded");
            }
            // The root's children, combined by the output's pairs, are the
            // whole evaluation.
            if !f.is_zero() {
                let (l, r) = vtree.children(vtree.root());
                let (lefts, rights) = (f.evaluate_at(l, &PlainCounts).unwrap(), f.evaluate_at(r, &PlainCounts).unwrap());
                let output = f.stored_level(vtree.root()).pairs_iter_of_idx(f.output().local.idx());
                let total: u128 = output.map(|p| lefts[p.left.raw() as usize] * rights[p.right.raw() as usize]).sum();
                assert_eq!(total, eng.evaluate(&f, &PlainCounts).unwrap(), "round {round}");
            }
        }
    }
}

// Padded form: the padded sum-out.
#[test]
fn evaluating_at_a_level_refuses_a_foreign_level_and_marginal_structure() {
    let eng = Engine::new();
    let tree = Arc::new(Vtree::balanced(4));
    let f = Tdd::clause(&crate::vtree::Home::unchecked(&tree), [1, 2]).unwrap();
    assert_canonical(&f);
    let outside = VtreeIdx(tree.num_nodes() as u32);
    assert_eq!(f.evaluate_at(outside, &PlainCounts), Err(OperationError::LevelNotInVtree(outside)));
    let counts = ColumnCounts { leaves: Cell::new(0), folds: Cell::new(0) };
    assert!(matches!(f.evaluate_columns_at(outside, &counts), Err(OperationError::LevelNotInVtree(_))));
    // The constant false: its internal levels have no slot.
    let zero = Tdd::zero(&crate::vtree::Home::unchecked(&tree));
    assert!(zero.evaluate_at(tree.root(), &PlainCounts).unwrap().is_empty());
    let mut marginal = f.clone();
    crate::test_helpers::marginalize_under(&eng, &mut marginal, &[tree.root()]).unwrap();
    assert!(matches!(eng.evaluate_at(&marginal, tree.root(), &PlainCounts), Err(OperationError::MarginalLevel(_))));
    assert!(matches!(eng.evaluate_columns_at(&marginal, tree.root(), &counts), Err(OperationError::MarginalLevel(_))));
}
