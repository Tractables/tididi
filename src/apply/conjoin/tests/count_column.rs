//! Conjunctions of summed diagrams with the count column on and off.

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use num_bigint::BigUint;
use crate::diagram::{ChildDecoder, EncodedChildRef, Tdd, ValueRef, ZERO};
use crate::reduce::ReductionPlan;
use crate::test_helpers::{compile_clauses_on, on_one, summing, vtree_shapes, Lcg};
use crate::vtree::VtreeIdx;
use crate::Engine;

/// A child reference by what it denotes.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
enum Side {
    Zero,
    Leaf(u32),
    Value(BigUint),
    Node(u64),
}

/// A hash of the diagram under the output, each node a sorted multiset of
/// pairs with coefficients written as copies: equal for two diagrams that
/// differ only in node order and in how they hold repeated pairs.
#[derive(Default)]
struct Shape {
    memo: HashMap<(VtreeIdx, u32), u64>,
}

impl Shape {
    fn side(&mut self, f: &Tdd, child: VtreeIdx, raw: EncodedChildRef) -> Side {
        if raw == ZERO.into() {
            return Side::Zero;
        }
        let level = &f.levels[child.idx()];
        if level.is_marginal() {
            return Side::Value(match ChildDecoder::marginal().value(raw) {
                ValueRef::Inline(count) => BigUint::from(count),
                ValueRef::Slot(slot) => BigUint::from(level.marginal_counts().expect("a count level")[slot as usize]),
            });
        }
        if f.vtree.node(child).is_leaf() {
            return Side::Leaf(raw.raw());
        }
        Side::Node(self.node(f, child, ChildDecoder::structural().node(raw).0))
    }

    fn node(&mut self, f: &Tdd, t: VtreeIdx, i: u32) -> u64 {
        if let Some(&id) = self.memo.get(&(t, i)) {
            return id;
        }
        let (left, right) = f.vtree.children(t);
        let pairs: Vec<_> = f.levels[t.idx()].counted_pairs_of_idx(i as usize).collect();
        let mut content = Vec::new();
        for (p, c) in pairs {
            let side = (self.side(f, left, p.left), self.side(f, right, p.right));
            content.extend(std::iter::repeat_n(side, c as usize));
        }
        content.sort();
        let mut h = std::hash::DefaultHasher::new();
        (t, content).hash(&mut h);
        let id = h.finish();
        self.memo.insert((t, i), id);
        id
    }

    fn of(f: &Tdd) -> Option<u64> {
        let t = f.output.vtree;
        if f.is_zero() || f.vtree.node(t).is_leaf() || f.levels[t.idx()].is_marginal() {
            return None;
        }
        Some(Shape::default().node(f, t, f.output.local.0))
    }
}

thread_local! {
    static FOLDED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    static MULTIPLIED: [std::cell::Cell<usize>; 9] = const { [const { std::cell::Cell::new(0) }; 9] };
}

/// Count a step of `multiply_level`: 0 an operand side read without a
/// table, 1 one of a whole level indexed, 2 one that may repeat a pair
/// indexed, 3 a level next to a vtree leaf, 4 a node rewritten; a product
/// node of 5 two cold operand nodes, 6 one hot and one cold, 7 two hot;
/// 8 an f level read at the f pairs a walk of its nodes named.
pub(in crate::apply::conjoin) fn note_multiplied(kind: usize) {
    MULTIPLIED.with(|m| m[kind].set(m[kind].get() + 1));
}

thread_local! {
    static DENSE: [std::cell::Cell<usize>; 8] = const { [const { std::cell::Cell::new(0) }; 8] };
}

/// Count a level with an operand's coefficients built on a dense route, by
/// its kernel: 0 by pairs, 1 by words, 2 one-pair rows, 3 complete lookups,
/// 4 grid lookups; 5 one whose coefficients the build wrote; rows of one
/// written through a cursor, 6 on two one-pair columns, 7 on lone columns.
pub(in crate::apply::conjoin) fn note_dense_counted(kind: usize) {
    DENSE.with(|m| m[kind].set(m[kind].get() + 1));
}

thread_local! {
    static WIDE_STEPS: [std::cell::Cell<usize>; 3] = const { [const { std::cell::Cell::new(0) }; 3] };
}

/// Count a step that reads wide words: 0 an operand level indexed with its
/// lane, 1 a product node made with the lane, 2 a wide f coefficient the
/// cell sink wrote.
pub(in crate::apply::conjoin) fn note_wide(kind: usize) {
    WIDE_STEPS.with(|m| m[kind].set(m[kind].get() + 1));
}

/// Count a level whose coefficients went into a summed child's values.
pub(in crate::apply::conjoin) fn note_folded() {
    FOLDED.with(|n| n.set(n.get() + 1));
}

thread_local! {
    static SUMMED: [std::cell::Cell<usize>; 3] = const { [const { std::cell::Cell::new(0) }; 3] };
}

thread_local! {
    static COLLECTED: [std::cell::Cell<usize>; 2] = const { [const { std::cell::Cell::new(0) }; 2] };
}

/// Count a level built with f's coefficients next to a vtree leaf whose
/// equal pairs were collected after the build: 0 any, 1 one left with a
/// wide word.
pub(in crate::apply::conjoin) fn note_collected(kind: usize) {
    COLLECTED.with(|m| m[kind].set(m[kind].get() + 1));
}

/// Count a step of a sparse-marginal level built with f's coefficients: 0
/// the level, 1 a node of one pair above 1 made there, 2 a level with a
/// wide word.
pub(in crate::apply::conjoin) fn note_summed(kind: usize) {
    SUMMED.with(|m| m[kind].set(m[kind].get() + 1));
}

thread_local! {
    static TARGETS: [std::cell::Cell<usize>; 7] = const { [const { std::cell::Cell::new(0) }; 7] };
}

/// Count a step at a summed level whose operand level has coefficients:
/// 0 one folded by rows, 1 one whose coefficients were written as copies
/// at its build, 2 one folded by words, 3 one with a marginal child
/// folded, 4 a cell summed exactly, 5 a coefficient past 2^31 folded,
/// 6 one written as copies in g's level.
pub(in crate::apply::conjoin) fn note_target(kind: usize) {
    TARGETS.with(|m| m[kind].set(m[kind].get() + 1));
}

fn targets_noted() -> [usize; 7] {
    TARGETS.with(|m| std::array::from_fn(|k| m[k].get()))
}

thread_local! {
    static COPIED: std::cell::RefCell<Vec<VtreeIdx>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Count a summed level whose coefficients the sweep writes as copies.
pub(in crate::apply::conjoin) fn note_copied(t: VtreeIdx) {
    COPIED.with(|c| c.borrow_mut().push(t));
}

/// The levels written as copies since the last call.
fn copied_levels() -> Vec<VtreeIdx> {
    COPIED.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

thread_local! {
    static SPINE_COUNTED: [std::cell::Cell<usize>; 5] = const { [const { std::cell::Cell::new(0) }; 5] };
}

/// Count a level of a summing sweep's spine paths that meets coefficients:
/// 0 a spine level folded on its wanted cells with f's, 1 a spine level
/// with g's written as copies, 2 a level with coefficients over a child
/// folded on its wanted cells; a summed child marked complete read for its
/// operand nodes, 3 through its grid or product list, 4 by arithmetic.
pub(in crate::apply::conjoin) fn note_spine_counted(kind: usize) {
    SPINE_COUNTED.with(|m| m[kind].set(m[kind].get() + 1));
}

/// What a run of [`spine_products`] reached.
#[derive(Debug, Default)]
struct SpineNoted {
    conjunctions: usize,
    /// Conjunctions of an operand absorption wrote a pass into.
    absorbed: usize,
    targets: [usize; 7],
    spine: [usize; 5],
    wanted_folds: u64,
    folded: usize,
    /// Conjunctions refused for a wide coefficient written as copies, and
    /// of them those where only f had wide coefficients.
    refused: usize,
    refused_on_f: usize,
    /// Conjunctions whose spine wrote as copies a level prepared by
    /// [`Scaling::OverValues`], and the conjunctions with such a level.
    over_values: usize,
    prepared: usize,
}

/// How [`spine_products`] scales the coefficients at the summed levels
/// where an operand has a column, each scaled level multiplying the count.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Scaling {
    /// By 1 and by 2, f's column where both have one.
    Small,
    /// By 1 and by 2^31 + 11, f's columns only.
    Wide,
    /// By 1 and by 2^31 + 11, every column of either operand.
    WideBoth,
    /// Each summed level over a marginal child with counts, g's first:
    /// its coefficients times 2^29 folded into the child's values, then a
    /// column of 2 on the level, so that a fold of the 2 into the child
    /// would write a value past an inline reference.
    OverValues,
}

impl Scaling {
    fn factors(self) -> &'static [u128] {
        match self {
            Scaling::Small => &[1, 2],
            Scaling::Wide | Scaling::WideBoth => &[1, (1 << 31) + 11],
            Scaling::OverValues => &[1],
        }
    }
}

/// Summing conjunctions of owned operands of `n` variables, summed at
/// random before on a counted home, coefficients at summed levels scaled
/// as `scaling` says, counted with every spine forced and folded on its
/// wanted cells and counted without: both counts, and the diagram's count
/// where the spine's, are the brute-force count times the scaling. A
/// refusal for a wide coefficient comes only where one is written as
/// copies, and leaves borrowed operands as they were.
fn spine_products(seed: u64, n_vars: std::ops::Range<u32>, rounds: usize, scaling: Scaling) -> SpineNoted {
    use crate::limits::OperationError;
    use crate::reduce::tests::count_column::{scale_level_counts, scale_pair_counts_at};
    use crate::test_helpers::{brute_force_count, same_storage};
    let mut rng = Lcg::new(seed);
    let eng = engine(true);
    let lim = eng.limits();
    let spine_noted = || -> [usize; 5] { SPINE_COUNTED.with(|m| std::array::from_fn(|k| m[k].get())) };
    let (targets_before, spine_before) = (targets_noted(), spine_noted());
    let (folds_before, folded_before) = (super::wanted_sets()[2], FOLDED.with(std::cell::Cell::get));
    let (mut conjunctions, mut absorbed, mut refused, mut over_values) = (0, 0, 0, 0);
    let (mut refused_on_f, mut prepared_any) = (0, 0);
    for round in 0..rounds {
        let n = n_vars.start + rng.below(u64::from(n_vars.end - n_vars.start)) as u32;
        let mut own = (Vec::new(), Vec::new(), Vec::new());
        for v in 1..=n {
            match rng.below(3) {
                0 => own.0.push(v),
                1 => own.1.push(v),
                _ => own.2.push(v),
            }
        }
        if own.0.is_empty() || own.1.is_empty() {
            continue;
        }
        let f_vars: Vec<u32> = own.0.iter().chain(&own.2).copied().collect();
        let g_vars: Vec<u32> = own.1.iter().chain(&own.2).copied().collect();
        let f_sum: Vec<u32> = own.0.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let g_sum: Vec<u32> = own.1.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let fc = clauses(&mut rng, &f_vars, f_vars.len());
        let gc = clauses(&mut rng, &g_vars, g_vars.len());
        let both: Vec<Vec<i32>> = fc.iter().chain(&gc).cloned().collect();
        let truth = BigUint::from(brute_force_count(n, &both));
        for (name, vtree) in vtree_shapes(n) {
            let summed = |c: &[Vec<i32>], sum: &[u32]| {
                let mut f = compile_clauses_on(&eng, &vtree, c);
                eng.marginalize(&mut f, |v| sum.contains(&v.0)).unwrap();
                eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                f
            };
            let written = crate::reduce::contract::tests::absorb::written();
            let (f, g) = on_one(&eng, summed(&fc, &f_sum), summed(&gc, &g_sum));
            let fired = crate::reduce::contract::tests::absorb::written() > written;
            if !f.has_pair_counts() && !g.has_pair_counts() {
                continue;
            }
            let vtree = std::sync::Arc::clone(f.vtree());
            let root = vtree.root();
            let internal: Vec<VtreeIdx> = vtree.internal_bottomup_slice().to_vec();
            let below_root: Vec<VtreeIdx> = internal.iter().copied().filter(|&v| v != root).collect();
            let some: Vec<VtreeIdx> = internal.iter().copied().filter(|_| rng.below(4) != 0).collect();
            for targets in [&below_root, &internal, &some] {
                let column = |o: &Tdd, t: VtreeIdx| o.stored_level(t).pair_counts_column().is_some();
                let at: Vec<VtreeIdx> = targets.iter().copied().filter(|&t| column(&f, t) || column(&g, t)).collect();
                for &k in scaling.factors() {
                    let (mut h, mut j) = (f.clone(), g.clone());
                    let mut times = BigUint::from(1u32);
                    let mut prepared = Vec::new();
                    // A closed diagram keeps no column over a summed child
                    // ([`counted::fold_marginal_parents`]): one is put there.
                    for &t in targets.iter().filter(|_| scaling == Scaling::OverValues) {
                        if let Some(o) = [&mut j, &mut h].into_iter().find(|o| o.value_child(t).is_some()) {
                            scale_level_counts(o, lim, &BigUint::from(1u32 << 29), t).unwrap();
                            o.expand_level_counts(lim, t).unwrap();
                            scale_level_counts(o, lim, &BigUint::from(2u32), t).unwrap();
                            times *= 1u64 << 30;
                            prepared.push(t);
                        }
                    }
                    for &t in &at {
                        let (in_f, in_g) = (column(&h, t), column(&j, t));
                        let scaled: Vec<&mut Tdd> = match scaling {
                            Scaling::Small => vec![if in_f { &mut h } else { &mut j }],
                            Scaling::Wide if in_f => vec![&mut h],
                            Scaling::Wide => vec![],
                            Scaling::WideBoth => [(in_f, &mut h), (in_g, &mut j)].into_iter().filter(|o| o.0).map(|o| o.1).collect(),
                            Scaling::OverValues => vec![],
                        };
                        for o in scaled {
                            scale_pair_counts_at(o, lim, k, |s| s == t).unwrap();
                            times *= k;
                        }
                    }
                    let s = summing(&vtree, targets);
                    // As in `fold_summed_products`: a scaled operand can leave
                    // a pair-fusion group unfused, which a debug check rejects.
                    let counts = || -> Result<(BigUint, [BigUint; 2], Vec<VtreeIdx>), OperationError> {
                        let plain = eng.and_model_count(h.clone(), j.clone(), &s)?;
                        copied_levels();
                        let spined = super::wanted_on(|| {
                            super::spine_on(|| -> Result<_, OperationError> {
                                let a = eng.and_model_count(h.clone(), j.clone(), &s)?;
                                let p = eng.and_marginalizing_where(h.clone(), j.clone(), &s)?;
                                Ok([a, eng.model_count(&p)?])
                            })
                        })?;
                        Ok((plain, spined, copied_levels()))
                    };
                    let fusion = |e: &Box<dyn std::any::Any + Send>| {
                        e.downcast_ref::<String>().is_some_and(|m| m.contains("pair-fusion saturation"))
                    };
                    let (plain, spined, copied) = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(counts)) {
                        Ok(Ok(got)) => got,
                        Ok(Err(OperationError::WideCoefficient)) if k >= 1 << 31 => {
                            // The sweep writes a level's coefficients as copies
                            // where its route does not fold them, f's too.
                            let copied = !copied_levels().is_empty();
                            assert!(scaling == Scaling::WideBoth || copied || conjunction_expands(&h, &j), "round {round} {name}: a wide coefficient refused unwritten");
                            refused_on_f += usize::from(scaling == Scaling::Wide);
                            let (h0, j0) = (h.clone(), j.clone());
                            let borrowed = super::wanted_on(|| super::spine_on(|| eng.and_marginalizing_where(&h, &j, &s)));
                            assert!(same_storage(&h, &h0) && same_storage(&j, &j0), "round {round} {name}: an operand changed");
                            match borrowed {
                                Ok(p) => assert_eq!(p.model_count().unwrap(), &truth * &times, "round {round} {name}: borrowed"),
                                Err(e) => assert_eq!(e, OperationError::WideCoefficient, "round {round} {name}: borrowed"),
                            }
                            refused += 1;
                            continue;
                        }
                        Ok(Err(e)) => panic!("round {round} {name} factor {k}: {e:?}"),
                        Err(e) if fusion(&e) => continue,
                        Err(e) => std::panic::resume_unwind(e),
                    };
                    conjunctions += 1;
                    absorbed += usize::from(fired);
                    over_values += usize::from(copied.iter().any(|t| prepared.contains(t)));
                    prepared_any += usize::from(!prepared.is_empty());
                    let want = &truth * &times;
                    assert!(spined.iter().all(|c| *c == plain), "round {round} {name} factor {k}: spine {spined:?}, plain {plain}");
                    assert_eq!(plain, want, "round {round} {name} factor {k}");
                }
            }
        }
    }
    let (targets, spine) = (targets_noted(), spine_noted());
    SpineNoted {
        conjunctions,
        absorbed,
        targets: std::array::from_fn(|k| targets[k] - targets_before[k]),
        spine: std::array::from_fn(|k| spine[k] - spine_before[k]),
        wanted_folds: super::wanted_sets()[2] - folds_before,
        folded: FOLDED.with(std::cell::Cell::get) - folded_before,
        refused,
        refused_on_f,
        over_values,
        prepared: prepared_any,
    }
}

/// A spine level where only f's level has coefficients folds them on its
/// wanted cells, by rows.
#[test]
fn a_spine_folds_f_coefficients_on_its_wanted_cells() {
    let noted = spine_products(0x5917_e001, 6..13, 40, Scaling::Small);
    eprintln!("{noted:?}");
    assert!(noted.conjunctions > 0 && noted.wanted_folds > 0, "{noted:?}");
    assert!(noted.spine[0] > 0 && noted.targets[0] > 0, "no spine level folded f's coefficients: {noted:?}");
}

/// A spine level where g's level has coefficients writes them as copies
/// before its build, and its wanted sets, read before, still hold.
#[test]
fn a_spine_writes_g_coefficients_as_copies() {
    let noted = spine_products(0x5917_e003, 6..13, 40, Scaling::Small);
    eprintln!("{noted:?}");
    assert!(noted.spine[1] > 0 && noted.targets[6] > 0, "no spine level wrote g's coefficients: {noted:?}");
}

/// A spine level where an operand's column stands over a marginal child
/// with counts, each coefficient times the child's value past an inline
/// reference: the sweep writes the coefficients as copies, which leave the
/// pairs the level's wanted sets were read from, and counts alike.
#[test]
fn a_spine_level_over_a_value_child_writes_copies() {
    let noted = spine_products(0x5917_e007, 6..13, 60, Scaling::OverValues);
    eprintln!("{noted:?}");
    assert!(noted.prepared > 0 && noted.over_values > 0, "no spine wrote copies over a prepared child: {noted:?}");
    assert!(noted.spine[1] > 0 && noted.targets[6] > 0, "{noted:?}");
}

/// A coefficient of 2^31 or more on f at a spine level folds on the
/// wanted cells; with wide columns on both operands a conjunction that
/// must write one as copies refuses it and leaves its operands as given.
#[test]
fn wide_coefficients_on_a_spine() {
    let noted = spine_products(0x5917_e001, 6..13, 40, Scaling::Wide);
    eprintln!("f wide: {noted:?}");
    assert!(noted.targets[5] > 0 && noted.wanted_folds > 0 && noted.spine[0] > 0, "{noted:?}");
    assert_eq!(noted.refused, noted.refused_on_f);
    let noted = spine_products(0x5917_e009, 6..13, 40, Scaling::WideBoth);
    eprintln!("both wide: {noted:?}");
    assert!(noted.refused > 0 && noted.conjunctions > 0, "{noted:?}");
}

/// Operands reduced under a gate that absorbs on small diagrams: summing
/// conjunctions of operands absorption wrote into count alike with the
/// spine and its wanted folds forced and without, and as brute force.
#[test]
fn spines_read_absorbed_operands() {
    use crate::reduce::contract::tests::absorb as absorb_tests;
    absorb_tests::absorb_loosely();
    let noted = spine_products(0x5917_e006, 8..14, 60, Scaling::Small);
    eprintln!("{noted:?}");
    assert!(noted.absorbed > 0, "no conjunction of an absorbed operand: {noted:?}");
    assert!(noted.wanted_folds > 0, "{noted:?}");
    assert!(noted.spine[0] > 0 && noted.spine[1] > 0, "a spine path not reached: {noted:?}");
}

/// A level with coefficients over a summed child folded on its wanted
/// cells folds them into the child's values, which name only cells the
/// child holds.
#[test]
fn a_level_over_a_child_folded_on_its_wanted_cells_folds_coefficients() {
    let noted = spine_products(0x5917_e002, 6..13, 40, Scaling::Small);
    eprintln!("{noted:?}");
    assert!(noted.spine[2] > 0 && noted.folded > 0, "no level folded over a wanted fold: {noted:?}");
}

/// A level with coefficients over a summed child marked complete reads the
/// child's operand nodes in cell order, by rows, by words and on the
/// sparse route.
#[test]
fn a_level_over_a_complete_summed_child_reads_its_cells() {
    use crate::apply::conjoin::sparse::tests::ForcedThresholds;
    use crate::apply::conjoin::sparse::SparseThresholds;
    const SPARSE: SparseThresholds = SparseThresholds { min_grid: 1, sparsity_factor: 1, ..SparseThresholds::PRODUCTION };
    let mut complete = [0; 2];
    for mode in 0..3 {
        let _sparse = (mode == 2).then(|| ForcedThresholds::install(SPARSE));
        let noted = super::word_cells_set(mode == 1, || spine_products(0x5917_e004 + mode, 6..11, 20, Scaling::Small));
        eprintln!("mode {mode}: {noted:?}");
        complete[0] += noted.spine[3];
        complete[1] += noted.spine[4];
    }
    assert!(complete[0] + complete[1] > 0, "no complete summed child was read: {complete:?}");
}

fn engine(column: bool) -> Engine {
    crate::vtree::tests::counted_home::force_counted(column);
    Engine::new()
}

/// Clauses over `vars`, of two or three literals each.
fn clauses(rng: &mut Lcg, vars: &[u32], k: usize) -> Vec<Vec<i32>> {
    (0..k)
        .map(|_| {
            let width = 2 + rng.below(2) as usize;
            (0..width)
                .map(|_| {
                    let v = vars[rng.below(vars.len() as u64) as usize] as i32;
                    if rng.below(2) == 0 { v } else { -v }
                })
                .collect()
        })
        .collect()
}

/// `f` over its own variables and the shared ones, `g` over its own and the
/// shared ones, each with some of its own summed out; conjoined with the
/// column on and off, borrowed and owned, on the routes the thresholds
/// choose, on the sparse route where it can be taken and with the cells read
/// by words where they can be. The counts agree, before and after a
/// reduction, and the switch-on product, counts written as copies, is the
/// switch-off product.
#[test]
fn sparse_route_multiplies_coefficients() {
    use crate::apply::conjoin::sparse::tests::ForcedThresholds;
    use crate::apply::conjoin::sparse::SparseThresholds;
    const SPARSE: SparseThresholds = SparseThresholds { min_grid: 1, sparsity_factor: 1, ..SparseThresholds::PRODUCTION };
    for mode in 0..3 {
        let _sparse = (mode == 1).then(|| ForcedThresholds::install(SPARSE));
        match mode {
            2 => super::word_cells_set(true, conjoin_summed_operands),
            _ => conjoin_summed_operands(),
        }
    }
    let steps = MULTIPLIED.with(|m| m.each_ref().map(std::cell::Cell::get));
    let dense = DENSE.with(|m| m.each_ref().map(std::cell::Cell::get));
    eprintln!("coefficients: steps {steps:?}, dense kernels {dense:?}");
    assert!(steps.iter().all(|&n| n > 0), "a step of the multiplication never ran: {steps:?}");
    assert!(dense[..6].iter().chain(&dense[7..]).all(|&n| n > 0), "a dense kernel never built a counted level: {dense:?}");
}

/// A dense random function over 10 variables, some summed out, against two
/// models over the others, every level on a dense route, with the column on and off: the
/// counts and products agree, and rows of coefficient 1 on levels of two
/// one-pair columns go through the loop of their own.
#[test]
fn two_one_pair_columns_write_coefficients() {
    use crate::limits::{LimitConfig, SparseRoute};
    use crate::vtree::VarId;
    let mut rng = Lcg::new(0x0202_c0de);
    let vars: Vec<VarId> = (1..=10).map(VarId).collect();
    let before = DENSE.with(|m| m[6].get());
    for (round, (name, vtree)) in (0..8).flat_map(|r| vtree_shapes(10).into_iter().map(move |v| (r, v))) {
        let name = format!("round {round} {name}");
        let models: Vec<u64> = (0..1u64 << 10).filter(|_| rng.below(2) == 0).collect();
        let sum: Vec<u32> = (1..=10).filter(|_| rng.below(3) == 0).collect();
        let g_vars: Vec<VarId> = vars.iter().copied().filter(|v| !sum.contains(&v.0)).collect();
        let two = [rng.below(1 << g_vars.len()), rng.below(1 << g_vars.len())];
        let mut out = Vec::new();
        for column in [false, true] {
            let eng = engine(column);
            let _dense = eng.limits().scope(LimitConfig::none().with_sparse_route(SparseRoute { sparsity: 64, min_grid: usize::MAX }));
            let mut f = Tdd::from_models(&vtree, &vars, &models).unwrap();
            eng.marginalize(&mut f, |v| sum.contains(&v.0)).unwrap();
            eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
            if column {
                crate::reduce::tests::count_column::collect_every_count_level(&eng, &mut f);
            }
            let g = Tdd::from_models(&vtree, &g_vars, &two).unwrap();
            let h = eng.and(&f, &g).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            out.push((h.model_count().unwrap(), Shape::of(&h)));
        }
        assert_eq!(out[0].0, out[1].0, "{name}: model counts of the product");
        assert!(out[0].1 == out[1].1, "{name}: the products differ as multisets");
    }
    let rows = DENSE.with(|m| m[6].get()) - before;
    assert!(rows > 0, "no counted level of two one-pair columns wrote rows through its loop");
}

fn conjoin_summed_operands() {
    let mut rng = Lcg::new(0x5eed_c0de);
    let (mut counted, mut multiplied) = (0, 0);
    for round in 0..40 {
        let n = 6 + rng.below(7) as u32;
        let mut own = (Vec::new(), Vec::new(), Vec::new());
        for v in 1..=n {
            match rng.below(3) {
                0 => own.0.push(v),
                1 => own.1.push(v),
                _ => own.2.push(v),
            }
        }
        if own.0.is_empty() || own.1.is_empty() {
            continue;
        }
        let f_vars: Vec<u32> = own.0.iter().chain(&own.2).copied().collect();
        let g_vars: Vec<u32> = own.1.iter().chain(&own.2).copied().collect();
        let f_sum: Vec<u32> = own.0.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let g_sum: Vec<u32> = own.1.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let fc = clauses(&mut rng, &f_vars, f_vars.len());
        let gc = clauses(&mut rng, &g_vars, g_vars.len());
        for (name, vtree) in vtree_shapes(n) {
            let mut out: BTreeMap<bool, Vec<(BigUint, BigUint, Option<_>)>> = BTreeMap::new();
            for column in [false, true] {
                let eng = engine(column);
                let summed = |c: &[Vec<i32>], sum: &[u32]| {
                    let mut f = compile_clauses_on(&eng, &vtree, c);
                    eng.marginalize(&mut f, |v| sum.contains(&v.0)).unwrap();
                    eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                    if column {
                        crate::reduce::tests::count_column::collect_every_count_level(&eng, &mut f);
                    }
                    f
                };
                let (f, g) = (summed(&fc, &f_sum), summed(&gc, &g_sum));
                if column && (f.has_pair_counts() || g.has_pair_counts()) {
                    counted += 1;
                }
                // f with its coefficients written as copies: a level
                // without a record of no repeated pair, indexed whole.
                let copies = Tdd::uncounted(eng.limits(), std::borrow::Cow::Borrowed(&f)).unwrap().into_owned();
                for (owned, f) in [(false, &f), (true, &f), (false, &copies)] {
                    let mut h = match owned {
                        true => eng.and(f.clone(), g.clone()),
                        false => eng.and(f, &g),
                    }
                    .unwrap_or_else(|e| panic!("round {round} {name}: {e:?}"));
                    if column && h.has_pair_counts() {
                        multiplied += 1;
                    }
                    let count = h.model_count().unwrap();
                    let shape = Shape::of(&h);
                    eng.reduce_plain(&mut h, ReductionPlan::default()).unwrap();
                    out.entry(column).or_default().push((count, h.model_count().unwrap(), shape));
                }
            }
            let (off, on) = (&out[&false], &out[&true]);
            for (a, b) in off.iter().zip(on) {
                assert_eq!(a.0, b.0, "round {round} {name}: model counts of the product");
                assert_eq!(a.1, b.1, "round {round} {name}: model counts after the reduction");
                assert!(a.2 == b.2, "round {round} {name}: the products differ as multisets");
            }
        }
    }
    eprintln!("coefficients: {counted} operand pairs, {multiplied} products");
    assert!(counted > 0 && multiplied > 0, "{counted} operand pairs with coefficients, {multiplied} products");
}

/// Operands as in [`sparse_route_multiplies_coefficients`], every count-level
/// coefficient multiplied by `k`, conjoined on the same three routings:
/// scaling multiplies the product's count by a power of `k` read off
/// `k = 2`, and factors past 2^31 and 2^64, whose coefficients the wide
/// lane holds, must give exactly that count, before and after a reduction.
/// The dense kernels, the cell sink and each step of the multiplication
/// run with wide words.
#[test]
fn wide_coefficients_through_every_route() {
    use crate::apply::conjoin::sparse::tests::ForcedThresholds;
    use crate::apply::conjoin::sparse::SparseThresholds;
    const SPARSE: SparseThresholds = SparseThresholds { min_grid: 1, sparsity_factor: 1, ..SparseThresholds::PRODUCTION };
    let mut wide = ([0; 9], [0; 6], 0, 0, 0);
    for mode in 0..3 {
        let _sparse = (mode == 1).then(|| ForcedThresholds::install(SPARSE));
        match mode {
            2 => super::word_cells_set(true, || wide_products(&mut wide)),
            _ => wide_products(&mut wide),
        }
    }
    let lane = WIDE_STEPS.with(|m| m.each_ref().map(std::cell::Cell::get));
    let (steps, dense, products, skipped, refused) = wide;
    eprintln!("wide coefficients: {products} products, {refused} refused, {skipped} operand pairs skipped, steps {steps:?}, dense kernels {dense:?}, lane {lane:?}");
    assert!([1, 2, 3, 6, 7, 8].iter().all(|&k| steps[k] > 0), "a step of the multiplication never ran with wide words: {steps:?}");
    assert!(dense.iter().all(|&n| n > 0), "a dense kernel never built a level with wide words: {dense:?}");
    assert!(lane.iter().all(|&n| n > 0), "a lane path never ran: {lane:?}");
}

/// Whether `f ∧ g` writes as copies some coefficient of either operand
/// ([`counted::expand_unread`]), and so refuses a wide one as over budget.
/// It is asked of the operands as conjoined: scaling gives a column to a
/// count level whose coefficients were all 1, and such a level can be
/// unread, as where the other operand sums out a vtree leaf child of it.
pub(crate) fn conjunction_expands(f: &Tdd, g: &Tdd) -> bool {
    use crate::apply::conjoin::counted;
    use crate::apply::conjoin::setup::VtreeMask;
    let unread = |f: &Tdd, g: &Tdd| {
        f.vtree().internal_bottomup_slice().iter().any(|&t| f.stored_level(t).pair_counts_column().is_some() && counted::unread_at(f, g, VtreeMask::new(None), t).is_some())
    };
    unread(f, g) || unread(g, f)
}

/// One routing of [`wide_coefficients_through_every_route`]; adds to `wide`
/// the multiplication steps and dense kernels counted while a factor past
/// 2^31 was conjoined, the number of such products, of operand pairs
/// skipped and of products refused: a conjunction refuses wide coefficients
/// it does not read ([`conjunction_expands`]), and so does a reduction past
/// 2^64.
fn wide_products(wide: &mut ([usize; 9], [usize; 6], usize, usize, usize)) {
    use crate::limits::OperationError;
    use crate::reduce::tests::count_column::scale_pair_counts;
    let mut rng = Lcg::new(0x5eed_317e);
    let eng = engine(true);
    let counters = || (MULTIPLIED.with(|m| m.each_ref().map(std::cell::Cell::get)), DENSE.with(|m| m.each_ref().map(std::cell::Cell::get)));
    for round in 0..40 {
        let n = 6 + rng.below(7) as u32;
        let mut own = (Vec::new(), Vec::new(), Vec::new());
        for v in 1..=n {
            match rng.below(3) {
                0 => own.0.push(v),
                1 => own.1.push(v),
                _ => own.2.push(v),
            }
        }
        if own.0.is_empty() || own.1.is_empty() {
            continue;
        }
        let f_vars: Vec<u32> = own.0.iter().chain(&own.2).copied().collect();
        let g_vars: Vec<u32> = own.1.iter().chain(&own.2).copied().collect();
        let f_sum: Vec<u32> = own.0.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let g_sum: Vec<u32> = own.1.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let fc = clauses(&mut rng, &f_vars, f_vars.len());
        let gc = clauses(&mut rng, &g_vars, g_vars.len());
        for (name, vtree) in vtree_shapes(n) {
            let summed = |c: &[Vec<i32>], sum: &[u32]| {
                let mut f = compile_clauses_on(&eng, &vtree, c);
                eng.marginalize(&mut f, |v| sum.contains(&v.0)).unwrap();
                eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                f
            };
            let (f, g) = (summed(&fc, &f_sum), summed(&gc, &g_sum));
            if !f.has_pair_counts() && !g.has_pair_counts() {
                continue;
            }
            // The product's count and its count after a reduction, `None`
            // where refused for a wide coefficient.
            let product = |k: u128| -> (Option<BigUint>, Option<BigUint>) {
                let (mut h, mut j) = (f.clone(), g.clone());
                for o in [&mut h, &mut j] {
                    scale_pair_counts(o, eng.limits(), k).unwrap();
                    // Scaling drops the record of no repeated pair, without
                    // which no level is indexed as whole; every other round
                    // restores it, so both kinds of level are indexed.
                    if round % 2 == 0 {
                        assert_eq!(o.collect_unrecorded_pair_counts(&eng).unwrap(), 0, "round {round} {name}: scaling repeated a pair");
                    }
                }
                let mut p = match eng.and(&h, &j) {
                    Ok(p) => p,
                    Err(OperationError::WideCoefficient) if k >= 1 << 31 && conjunction_expands(&h, &j) => return (None, None),
                    Err(e) => panic!("round {round} {name}, factor {k}: {e:?}"),
                };
                let count = p.model_count().unwrap();
                match eng.reduce_plain(&mut p, ReductionPlan::default()) {
                    Ok(()) => (Some(count), Some(p.model_count().unwrap())),
                    Err(OperationError::OverBudget) if k > u128::from(u64::MAX) => (Some(count), None),
                    Err(e) => panic!("round {round} {name}, factor {k}: reduction {e:?}"),
                }
            };
            // As in the reduction's model test: a product of scaled operands
            // can leave a pair-fusion group unfused, which a debug check
            // rejects with or without wide words; such operands are skipped.
            let Ok((one, two)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (product(1), product(2)))) else {
                wide.3 += 1;
                continue;
            };
            let [one, two] = [one, two].map(|(a, b)| (a.expect("refused at a small factor"), b.expect("refused at a small factor")));
            let mut powers = Vec::new();
            for (a, b) in [(&one.0, &two.0), (&one.1, &two.1)] {
                if *a == BigUint::ZERO {
                    assert_eq!(*b, BigUint::ZERO, "round {round} {name}");
                    powers.push(0);
                    continue;
                }
                let r = b / a;
                assert!(&r * a == *b && r.count_ones() == 1, "round {round} {name}: scaling by 2 gave {b} from {a}");
                powers.push(r.trailing_zeros().unwrap() as u32);
            }
            for k in [(1u128 << 31) + 11, (1 << 64) + 13] {
                let before = counters();
                let got = product(k);
                let after = counters();
                (0..9).for_each(|i| wide.0[i] += after.0[i] - before.0[i]);
                (0..6).for_each(|i| wide.1[i] += after.1[i] - before.1[i]);
                wide.2 += 1;
                wide.4 += usize::from(got.0.is_none()) + usize::from(got.1.is_none());
                let k = BigUint::from(k);
                if let Some(got) = got.0 {
                    assert_eq!(got, &one.0 * k.pow(powers[0]), "round {round} {name}, factor {k}: the product's count");
                }
                if let Some(got) = got.1 {
                    assert_eq!(got, &one.1 * k.pow(powers[1]), "round {round} {name}, factor {k}: the count after the reduction");
                }
            }
        }
    }
}

/// The summing conjunctions of the operands of
/// [`sparse_route_multiplies_coefficients`]: `and_marginalizing_where` on
/// the variables of random levels and on random variables and
/// `and_model_count`, borrowed and owned, with the column on and off. Every
/// count is the model count of both clause sets, by brute force.
#[test]
fn summing_conjunctions_read_coefficients() {
    use crate::test_helpers::brute_force_count;
    let mut rng = Lcg::new(0x5eed_5a4d);
    let (mut counted, mut read) = (0, 0);
    for round in 0..40 {
        let n = 6 + rng.below(7) as u32;
        let mut own = (Vec::new(), Vec::new(), Vec::new());
        for v in 1..=n {
            match rng.below(3) {
                0 => own.0.push(v),
                1 => own.1.push(v),
                _ => own.2.push(v),
            }
        }
        if own.0.is_empty() || own.1.is_empty() {
            continue;
        }
        let f_vars: Vec<u32> = own.0.iter().chain(&own.2).copied().collect();
        let g_vars: Vec<u32> = own.1.iter().chain(&own.2).copied().collect();
        let f_sum: Vec<u32> = own.0.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let g_sum: Vec<u32> = own.1.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let fc = clauses(&mut rng, &f_vars, f_vars.len());
        let gc = clauses(&mut rng, &g_vars, g_vars.len());
        let both: Vec<Vec<i32>> = fc.iter().chain(&gc).cloned().collect();
        let truth = BigUint::from(brute_force_count(n, &both));
        let where_sum: Vec<u32> = (1..=n).filter(|_| rng.below(2) == 0).collect();
        for (name, vtree) in vtree_shapes(n) {
            let internal: Vec<VtreeIdx> = vtree.internal_bottomup_slice().to_vec();
            let targets: Vec<VtreeIdx> = internal.iter().copied().filter(|_| rng.below(3) == 0).collect();
            let mut out: BTreeMap<bool, Vec<BigUint>> = BTreeMap::new();
            for column in [false, true] {
                let eng = engine(column);
                let summed = |c: &[Vec<i32>], sum: &[u32]| {
                    let mut f = compile_clauses_on(&eng, &vtree, c);
                    eng.marginalize(&mut f, |v| sum.contains(&v.0)).unwrap();
                    eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                    f
                };
                let (f, g) = (summed(&fc, &f_sum), summed(&gc, &g_sum));
                if column && (f.has_pair_counts() || g.has_pair_counts()) {
                    counted += 1;
                }
                let counts = out.entry(column).or_default();
                for owned in [false, true] {
                    let ctx = |what: &str| format!("round {round} {name} {what} owned {owned} column {column}");
                    let h = match owned {
                        true => eng.and_marginalizing_where(f.clone(), g.clone(), summing(&vtree, &targets)),
                        false => eng.and_marginalizing_where(&f, &g, summing(&vtree, &targets)),
                    }
                    .unwrap_or_else(|e| panic!("{}: {e:?}", ctx("and_marginalizing_where on levels")));
                    if column && h.has_pair_counts() {
                        read += 1;
                    }
                    counts.push(eng.model_count(&h).unwrap());
                    let h = match owned {
                        true => eng.and_marginalizing_where(f.clone(), g.clone(), |v| where_sum.contains(&v.0)),
                        false => eng.and_marginalizing_where(&f, &g, |v| where_sum.contains(&v.0)),
                    }
                    .unwrap_or_else(|e| panic!("{}: {e:?}", ctx("and_marginalizing_where")));
                    if column && h.has_pair_counts() {
                        read += 1;
                    }
                    counts.push(eng.model_count(&h).unwrap());
                }
                counts.push(eng.and_model_count(f.clone(), g.clone(), summing(&vtree, &targets)).unwrap());
                counts.push(eng.and_model_count(f, g, |_| false).unwrap());
            }
            for (column, counts) in &out {
                for (i, c) in counts.iter().enumerate() {
                    assert_eq!(c, &truth, "round {round} {name}: count {i} with the column {column}");
                }
            }
        }
    }
    let folded = FOLDED.with(std::cell::Cell::get);
    eprintln!("coefficients: {counted} operand pairs, {read} summed products, {folded} levels folded into values");
    assert!(counted > 0 && read > 0 && folded > 0, "{counted} operand pairs with coefficients, {read} summed products with some, {folded} levels folded");
}

/// Two projections of a random home, each over its own variables and the
/// shared ones, with some of its own summed out in two steps, so that each
/// has regions: `and` and `and_marginalizing_where`, borrowed and owned,
/// give the same counts with the column on and off, `and` the same diagram
/// with coefficients written as copies; with the operands' coefficients
/// times 37, the counts of their expansions.
#[test]
fn conjunctions_of_projections_with_regions_read_coefficients() {
    use crate::reduce::tests::count_column::scale_pair_counts;
    use crate::vtree::{Home, VarId, Vtree};
    let mut rng = Lcg::new(0x5eed_9e61);
    let (mut counted, mut read, mut regions) = (0, 0, 0);
    for round in 0..60u64 {
        let n = 6 + rng.below(6) as u32;
        let home = Home::new(Vtree::random(n, round));
        let mut own = (Vec::new(), Vec::new(), Vec::new());
        for v in 1..=n {
            match rng.below(3) {
                0 => own.0.push(v),
                1 => own.1.push(v),
                _ => own.2.push(v),
            }
        }
        if own.0.len() < 2 || own.1.len() < 2 {
            continue;
        }
        let f_vars: Vec<u32> = own.0.iter().chain(&own.2).copied().collect();
        let g_vars: Vec<u32> = own.1.iter().chain(&own.2).copied().collect();
        let steps = |rng: &mut Lcg, vars: &[u32]| -> [Vec<u32>; 2] {
            let first: Vec<u32> = vars.iter().copied().filter(|_| rng.below(3) == 0).collect();
            let second = vars.iter().copied().filter(|v| !first.contains(v) && rng.below(2) == 0).collect();
            [first, second]
        };
        let (f_steps, g_steps) = (steps(&mut rng, &own.0), steps(&mut rng, &own.1));
        let fc = clauses(&mut rng, &f_vars, f_vars.len());
        let gc = clauses(&mut rng, &g_vars, g_vars.len());
        let where_sum: Vec<u32> = (1..=n).filter(|_| rng.below(2) == 0).collect();
        let fp = Home::new(Vtree::projection(&home, f_vars.iter().map(|&v| VarId(v))).unwrap());
        let gp = Home::new(Vtree::projection(&home, g_vars.iter().map(|&v| VarId(v))).unwrap());
        let mut out: BTreeMap<bool, Vec<(BigUint, Option<u64>)>> = BTreeMap::new();
        for column in [false, true] {
            let eng = engine(column);
            let summed = |vtree, c: &[Vec<i32>], steps: &[Vec<u32>; 2]| {
                let mut f = compile_clauses_on(&eng, vtree, c);
                for step in steps {
                    eng.marginalize(&mut f, |v| step.contains(&v.0)).unwrap();
                    eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                }
                f
            };
            let (f, g) = (summed(&fp, &fc, &f_steps), summed(&gp, &gc, &g_steps));
            regions += usize::from(f.vtree().has_regions() && g.vtree().has_regions());
            if column && (f.has_pair_counts() || g.has_pair_counts()) {
                counted += 1;
            }
            let ctx = |what: &str, owned: bool| format!("round {round} {what} owned {owned} column {column}");
            let results = out.entry(column).or_default();
            for owned in [false, true] {
                let h = match owned {
                    true => eng.and(f.clone(), g.clone()),
                    false => eng.and(&f, &g),
                }
                .unwrap_or_else(|e| panic!("{}: {e:?}", ctx("and", owned)));
                read += usize::from(column && h.has_pair_counts());
                results.push((eng.model_count(&h).unwrap(), Shape::of(&h)));
                let h = match owned {
                    true => eng.and_marginalizing_where(f.clone(), g.clone(), |v| where_sum.contains(&v.0)),
                    false => eng.and_marginalizing_where(&f, &g, |v| where_sum.contains(&v.0)),
                }
                .unwrap_or_else(|e| panic!("{}: {e:?}", ctx("and_marginalizing_where", owned)));
                read += usize::from(column && h.has_pair_counts());
                results.push((eng.model_count(&h).unwrap(), None));
            }
            if column {
                let scaled = |d: &Tdd| {
                    let mut d = d.clone();
                    scale_pair_counts(&mut d, eng.limits(), 37u32).unwrap();
                    let mut plain = d.clone();
                    plain.expand_pair_counts(eng.limits()).unwrap();
                    (d, plain)
                };
                let ((f37, f_plain), (g37, g_plain)) = (scaled(&f), scaled(&g));
                let and = |f: &Tdd, g: &Tdd| eng.model_count(&eng.and(f, g).unwrap()).unwrap();
                assert_eq!(and(&f37, &g37), and(&f_plain, &g_plain), "round {round}: and, coefficients times 37");
                let and_where = |f: &Tdd, g: &Tdd| {
                    eng.model_count(&eng.and_marginalizing_where(f, g, |v| where_sum.contains(&v.0)).unwrap()).unwrap()
                };
                assert_eq!(and_where(&f37, &g37), and_where(&f_plain, &g_plain), "round {round}: and_marginalizing_where, coefficients times 37");
            }
        }
        assert_eq!(out[&false], out[&true], "round {round}: counts and shapes, column off then on");
    }
    eprintln!("coefficients on projections: {counted} operand pairs, {read} products, {regions} pairs with regions");
    assert!(counted > 10 && read > 10 && regions > 20, "{counted} operand pairs with coefficients, {read} products with some, {regions} pairs with regions");
}

/// Summing conjunctions of the operands of
/// [`summing_conjunctions_read_coefficients`] with f's coefficients scaled,
/// on the three routings of [`sparse_route_multiplies_coefficients`] and on
/// the sparse routes with a sparsity factor that no subtree reaches, so
/// that levels over a summed child take f's coefficients as they are built.
/// At factor 1 the sparse routes leave nearly every target of these
/// operands, on their projections' union, to the pass after the sweep
/// (`collapse_target_subtrees`); the last routing is the one that builds
/// such levels by the sparse-marginal route. Times 3 the count is that of f's expansion, and past 2^31 and 2^64 it is
/// the count times a power of the factor read off a factor of 2. Nodes of
/// one pair above 1 and wide words are made on such levels.
#[test]
fn summed_children_take_coefficients_as_built() {
    use crate::apply::conjoin::sparse::tests::ForcedThresholds;
    use crate::apply::conjoin::sparse::SparseThresholds;
    const SPARSE: SparseThresholds = SparseThresholds { min_grid: 1, sparsity_factor: 1, ..SparseThresholds::PRODUCTION };
    const SPARSE_UNFOLDED: SparseThresholds = SparseThresholds { min_grid: 1, sparsity_factor: 1 << 40, ..SparseThresholds::PRODUCTION };
    let mut done = (0, 0, 0);
    for mode in 0..4 {
        let _sparse = match mode {
            1 => Some(ForcedThresholds::install(SPARSE)),
            3 => Some(ForcedThresholds::install(SPARSE_UNFOLDED)),
            _ => None,
        };
        match mode {
            2 => super::word_cells_set(true, || scaled_summing_conjunctions(&mut done)),
            _ => scaled_summing_conjunctions(&mut done),
        }
    }
    let summed = SUMMED.with(|m| m.each_ref().map(std::cell::Cell::get));
    eprintln!("summed children: {} wide products, {} refused, {} skipped, steps {summed:?}", done.0, done.1, done.2);
    assert!(summed.iter().all(|&n| n > 0), "a step of the counted sparse-marginal build never ran: {summed:?}");
    assert!(done.1 < done.0, "every wide product refused: {done:?}");
}

/// One routing of [`summed_children_take_coefficients_as_built`]; adds to
/// `done` the number of products with a factor past 2^31, of those
/// refused, as a conjunction that writes a level's coefficients as copies
/// refuses a wide one, and of operands skipped.
fn scaled_summing_conjunctions(done: &mut (usize, usize, usize)) {
    use crate::limits::OperationError;
    use crate::reduce::tests::count_column::scale_pair_counts;
    let mut rng = Lcg::new(0x5eed_5c3d);
    let eng = engine(true);
    for round in 0..40 {
        let n = 6 + rng.below(7) as u32;
        let mut own = (Vec::new(), Vec::new(), Vec::new());
        for v in 1..=n {
            match rng.below(3) {
                0 => own.0.push(v),
                1 => own.1.push(v),
                _ => own.2.push(v),
            }
        }
        if own.0.is_empty() || own.1.is_empty() {
            continue;
        }
        let f_vars: Vec<u32> = own.0.iter().chain(&own.2).copied().collect();
        let g_vars: Vec<u32> = own.1.iter().chain(&own.2).copied().collect();
        let f_sum: Vec<u32> = own.0.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let g_sum: Vec<u32> = own.1.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let fc = clauses(&mut rng, &f_vars, f_vars.len());
        let gc = clauses(&mut rng, &g_vars, g_vars.len());
        for (name, vtree) in vtree_shapes(n) {
            let summed = |c: &[Vec<i32>], sum: &[u32]| {
                let mut f = compile_clauses_on(&eng, &vtree, c);
                eng.marginalize(&mut f, |v| sum.contains(&v.0)).unwrap();
                eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                f
            };
            let (f, g) = on_one(&eng, summed(&fc, &f_sum), summed(&gc, &g_sum));
            let vtree = std::sync::Arc::clone(f.vtree());
            if !f.has_pair_counts() {
                continue;
            }
            let internal: Vec<VtreeIdx> = vtree.internal_bottomup_slice().to_vec();
            let targets: Vec<VtreeIdx> = internal.iter().copied().filter(|_| rng.below(3) == 0).collect();
            let scaled = |k: u128| {
                let mut h = f.clone();
                // A declined level keeps its repeated pairs, which scaling
                // would carry into a column.
                crate::reduce::tests::count_column::collect_every_count_level(&eng, &mut h);
                scale_pair_counts(&mut h, eng.limits(), k).unwrap();
                assert_eq!(h.collect_unrecorded_pair_counts(&eng).unwrap(), 0, "round {round} {name}: scaling repeated a pair");
                h
            };
            let count = |f: &Tdd| eng.and_marginalizing_where(f, &g, summing(&vtree, &targets)).map(|h| eng.model_count(&h).unwrap());
            let ctx = |k: u128| format!("round {round} {name}, factor {k}");
            let one = count(&f).unwrap_or_else(|e| panic!("{}: {e:?}", ctx(1)));
            // As in `wide_products`: a product of scaled operands can leave a
            // pair-fusion group unfused, which a debug check rejects; such
            // operands are skipped.
            let Ok(two) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let three = scaled(3);
                let mut plain = three.clone();
                plain.expand_pair_counts(eng.limits()).unwrap();
                assert_eq!(count(&three).unwrap(), count(&plain).unwrap(), "{}: against f's expansion", ctx(3));
                count(&scaled(2)).unwrap_or_else(|e| panic!("{}: {e:?}", ctx(2)))
            })) else {
                done.2 += 1;
                continue;
            };
            let power = match one == BigUint::ZERO {
                true => 0,
                false => {
                    let r = &two / &one;
                    assert!(&r * &one == two && r.count_ones() == 1, "{}: {two} from {one}", ctx(2));
                    r.trailing_zeros().unwrap() as u32
                }
            };
            for k in [(1u128 << 31) + 11, (1 << 64) + 13] {
                done.0 += 1;
                let Ok(got) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| count(&scaled(k)))) else {
                    done.2 += 1;
                    continue;
                };
                match got {
                    Ok(got) => assert_eq!(got, &one * BigUint::from(k).pow(power), "{}", ctx(k)),
                    Err(OperationError::WideCoefficient) => done.1 += 1,
                    Err(e) => panic!("{}: {e:?}", ctx(k)),
                }
            }
        }
    }
}

/// Write each pair `(S, One)` of level `t` of `f`, whose child on `side` is
/// a vtree leaf, as `(S, Pos)` and `(S, One)`, both with its coefficient;
/// returns whether a pair was written.
fn split_one_pairs(eng: &Engine, f: &mut Tdd, t: VtreeIdx, side: crate::diagram::ChildSide) -> bool {
    use crate::diagram::{ChildPair, CountColumn, TddLevel, ONE_LEAF_IDX, POS_LEAF_IDX};
    let old = &f.levels[t.idx()];
    let one: EncodedChildRef = ONE_LEAF_IDX.into();
    let hit = (0..old.nodes().len()).any(|i| old.counted_pairs_of_idx(i).any(|(p, _)| side.pick(p.left, p.right) == one));
    if !hit {
        return false;
    }
    let lim = eng.limits();
    let fresh = TddLevel::build_counted(lim, old, old.nodes().len(), |i, buf, column| {
        for (p, c) in old.counted_pairs_of_idx(i) {
            let c = column.import(lim, c, old.pair_counts_column().unwrap_or(CountColumn::none()))?;
            if side.pick(p.left, p.right) == one {
                buf.push((side.pick(ChildPair::new(POS_LEAF_IDX, p.right), ChildPair::new(p.left, POS_LEAF_IDX)), c));
            }
            buf.push((p, c));
        }
        Ok(())
    })
    .unwrap();
    f.rewrite_level(t, |level| *level = fresh);
    true
}

/// Operands as in [`sparse_route_multiplies_coefficients`] whose levels next
/// to a vtree leaf hold `(S, Pos)` beside each `(S, One)`, in f where it can
/// have coefficients and in g where it has none, so that two candidates of a
/// product node give one pair: with f's coefficients times 1, 3 and past
/// 2^31, the product's count and shape are those of f's expansion, or the
/// count a power of the factor read off a factor of 2. Equal pairs are
/// collected after builds that wrote f's coefficients, and sums past 2^31
/// go to the wide lane.
#[test]
fn leaf_levels_collect_pairs_built_with_coefficients() {
    use crate::diagram::ChildSide;
    use crate::reduce::tests::count_column::scale_pair_counts;
    let mut rng = Lcg::new(0x1eaf_c0de);
    let eng = engine(true);
    let before = COLLECTED.with(|m| (m[0].get(), m[1].get()));
    let (mut built, mut skipped) = (0, 0);
    for round in 0..60 {
        let n = 6 + rng.below(7) as u32;
        let mut own = (Vec::new(), Vec::new(), Vec::new());
        for v in 1..=n {
            match rng.below(3) {
                0 => own.0.push(v),
                1 => own.1.push(v),
                _ => own.2.push(v),
            }
        }
        if own.0.is_empty() || own.1.is_empty() {
            continue;
        }
        let f_vars: Vec<u32> = own.0.iter().chain(&own.2).copied().collect();
        let g_vars: Vec<u32> = own.1.iter().chain(&own.2).copied().collect();
        let f_sum: Vec<u32> = own.0.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let g_sum: Vec<u32> = own.1.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let fc = clauses(&mut rng, &f_vars, f_vars.len());
        let gc = clauses(&mut rng, &g_vars, g_vars.len());
        for (name, vtree) in vtree_shapes(n) {
            let summed = |c: &[Vec<i32>], sum: &[u32]| {
                let mut f = compile_clauses_on(&eng, &vtree, c);
                eng.marginalize(&mut f, |v| sum.contains(&v.0)).unwrap();
                eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                f
            };
            let (mut f, mut g) = on_one(&eng, summed(&fc, &f_sum), summed(&gc, &g_sum));
            let vtree = std::sync::Arc::clone(f.vtree());
            let mut split = false;
            let count_levels = f.count_levels(eng.limits()).unwrap();
            for &t in vtree.internal_bottomup_slice() {
                let (l, r) = vtree.children(t);
                let side = match (vtree.node(l).is_leaf(), vtree.node(r).is_leaf()) {
                    (true, false) if !vtree.node(l).is_region() => ChildSide::Left,
                    (false, true) if !vtree.node(r).is_region() => ChildSide::Right,
                    _ => continue,
                };
                let counted = |d: &Tdd| d.levels[t.idx()].pair_counts_column().is_some();
                if f.levels[t.idx()].is_marginal() || g.levels[t.idx()].is_marginal() || !count_levels.contains(&t) || counted(&g) {
                    continue;
                }
                // A `(S, Pos)` that g holds already meets f's split pairs.
                let pos: EncodedChildRef = crate::diagram::POS_LEAF_IDX.into();
                let g_pos = (0..g.levels[t.idx()].nodes().len()).any(|i| g.levels[t.idx()].counted_pairs_of_idx(i).any(|(p, _)| side.pick(p.left, p.right) == pos));
                if split_one_pairs(&eng, &mut f, t, side) && (split_one_pairs(&eng, &mut g, t, side) || g_pos) {
                    split = true;
                }
            }
            if !split {
                continue;
            }
            let ctx = |k: u128| format!("round {round} {name}, factor {k}");
            let product = |k: u128| -> Option<(Result<Tdd, crate::limits::OperationError>, Option<Tdd>, bool)> {
                let (mut h, mut j) = (f.clone(), g.clone());
                scale_pair_counts(&mut h, eng.limits(), k).unwrap();
                for o in [&mut h, &mut j] {
                    if o.collect_unrecorded_pair_counts(&eng).unwrap() != 0 {
                        return None;
                    }
                }
                // f written with copies is refused where it leaves a summed
                // level a parent's pairs cannot name; such operands are skipped.
                let plain = match k < 1 << 31 {
                    true => Some(eng.and(&*Tdd::uncounted(eng.limits(), std::borrow::Cow::Borrowed(&h)).unwrap(), &j).ok()?),
                    false => None,
                };
                Some((eng.and(&h, &j), plain, conjunction_expands(&h, &j)))
            };
            // As in `wide_products`: such operands can leave a pair-fusion
            // group unfused, which a debug check rejects; they are skipped.
            let Ok(Some(small)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                [1, 2, 3].into_iter().map(product).collect::<Option<Vec<_>>>()
            })) else {
                skipped += 1;
                continue;
            };
            let mut counts = Vec::new();
            for (k, (got, plain, _)) in [1, 2, 3].into_iter().zip(small) {
                let got = got.unwrap_or_else(|e| panic!("{}: {e:?}", ctx(k)));
                let plain = plain.expect("a small factor expands");
                assert_eq!(got.model_count().unwrap(), plain.model_count().unwrap(), "{}: the product's count", ctx(k));
                assert!(Shape::of(&got) == Shape::of(&plain), "{}: the products differ as multisets", ctx(k));
                counts.push(got.model_count().unwrap());
            }
            built += 1;
            let power = match counts[0] == BigUint::ZERO {
                true => 0,
                false => (&counts[1] / &counts[0]).trailing_zeros().unwrap() as u32,
            };
            let k = (1u128 << 31) + 11;
            let Ok(Some((got, _, expands))) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| product(k))) else {
                skipped += 1;
                continue;
            };
            match got {
                Ok(got) => assert_eq!(got.model_count().unwrap(), &counts[0] * BigUint::from(k).pow(power), "{}", ctx(k)),
                Err(crate::limits::OperationError::WideCoefficient) if expands => {}
                Err(e) => panic!("{}: {e:?}", ctx(k)),
            }
        }
    }
    let after = COLLECTED.with(|m| (m[0].get(), m[1].get()));
    eprintln!("leaf levels: {built} operand pairs, {skipped} skipped, {} levels collected, {} with wide sums", after.0 - before.0, after.1 - before.1);
    assert!(built > 0 && after.0 > before.0 && after.1 > before.1, "{built} operand pairs; collected {before:?} to {after:?}");
}

/// Summing conjunctions of owned operands, every count-level coefficient
/// at a summed level multiplied by a factor, by rows, by words and with the sparse route
/// taken wherever it can be: a summed level whose f level has
/// coefficients folds them into its values, and one that cannot (another
/// route, g's level with them) writes them as copies at its build. At
/// factor 1 every count is the brute-force count; at 2 a power of 2 of it,
/// which names the power a factor past 2^31, 2^64 or 2^126 must give.
#[test]
fn summed_levels_fold_coefficients() {
    use crate::apply::conjoin::sparse::tests::ForcedThresholds;
    use crate::apply::conjoin::sparse::SparseThresholds;
    const SPARSE: SparseThresholds = SparseThresholds { min_grid: 1, sparsity_factor: 1, ..SparseThresholds::PRODUCTION };
    let before = targets_noted();
    let mut runs = (0, 0);
    for mode in 0..3 {
        let _sparse = (mode == 2).then(|| ForcedThresholds::install(SPARSE));
        super::word_cells_set(mode == 1, || fold_summed_products(mode, &mut runs));
    }
    let after = targets_noted();
    let noted: [usize; 7] = std::array::from_fn(|k| after[k] - before[k]);
    eprintln!("summed levels with coefficients: {} conjunctions, {} refused wide, steps {noted:?}", runs.0, runs.1);
    assert!(noted.iter().all(|&n| n > 0), "a step never ran: {noted:?}");
}

fn fold_summed_products(mode: u64, runs: &mut (usize, usize)) {
    use crate::limits::OperationError;
    use crate::reduce::tests::count_column::scale_pair_counts_at;
    use crate::test_helpers::brute_force_count;
    let mut rng = Lcg::new(0x5eed_f01d + mode);
    let eng = engine(true);
    for round in 0..30 {
        let n = 6 + rng.below(7) as u32;
        let mut own = (Vec::new(), Vec::new(), Vec::new());
        for v in 1..=n {
            match rng.below(3) {
                0 => own.0.push(v),
                1 => own.1.push(v),
                _ => own.2.push(v),
            }
        }
        if own.0.is_empty() || own.1.is_empty() {
            continue;
        }
        let f_vars: Vec<u32> = own.0.iter().chain(&own.2).copied().collect();
        let g_vars: Vec<u32> = own.1.iter().chain(&own.2).copied().collect();
        let f_sum: Vec<u32> = own.0.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let g_sum: Vec<u32> = own.1.iter().copied().filter(|_| rng.below(2) == 0).collect();
        let fc = clauses(&mut rng, &f_vars, f_vars.len());
        let gc = clauses(&mut rng, &g_vars, g_vars.len());
        let both: Vec<Vec<i32>> = fc.iter().chain(&gc).cloned().collect();
        let truth = BigUint::from(brute_force_count(n, &both));
        for (name, vtree) in vtree_shapes(n) {
            let summed = |c: &[Vec<i32>], sum: &[u32]| {
                let mut f = compile_clauses_on(&eng, &vtree, c);
                eng.marginalize(&mut f, |v| sum.contains(&v.0)).unwrap();
                eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                f
            };
            let (f, g) = on_one(&eng, summed(&fc, &f_sum), summed(&gc, &g_sum));
            let vtree = std::sync::Arc::clone(f.vtree());
            let internal: Vec<VtreeIdx> = vtree.internal_bottomup_slice().to_vec();
            let targets: Vec<VtreeIdx> = internal.iter().copied().filter(|_| rng.below(2) == 0).collect();
            if !f.has_pair_counts() && !g.has_pair_counts() {
                continue;
            }
            // Both counts with the coefficients at summed level `at` of one
            // operand, f's where it has some, multiplied by `k`, `None`
            // where a level written as copies refused a wide one.
            let counts = |k: u128, at: VtreeIdx| -> Option<[BigUint; 2]> {
                let (mut h, mut j) = (f.clone(), g.clone());
                let o = if f.stored_level(at).pair_counts_column().is_some() { &mut h } else { &mut j };
                scale_pair_counts_at(o, eng.limits(), k, |t| t == at).unwrap();
                let refused = |e: &OperationError| k >= 1 << 31 && *e == OperationError::WideCoefficient;
                let a = match eng.and_model_count(h.clone(), j.clone(), summing(&vtree, &targets)) {
                    Ok(a) => a,
                    Err(e) if refused(&e) => return None,
                    Err(e) => panic!("round {round} {name} factor {k}: and_model_count {e:?}"),
                };
                let b = match eng.and_marginalizing_where(h, j, summing(&vtree, &targets)) {
                    Ok(p) => eng.model_count(&p).unwrap(),
                    Err(e) if refused(&e) => return None,
                    Err(e) => panic!("round {round} {name} factor {k}: and_marginalizing_where {e:?}"),
                };
                Some([a, b])
            };
            // As in `wide_products`: scaled operands can leave a pair-fusion
            // group unfused, which a debug check rejects; they are skipped.
            let fusion = |e: &Box<dyn std::any::Any + Send>| e.downcast_ref::<String>().is_some_and(|m| m.contains("pair-fusion saturation"));
            let caught = |k: u128, at: VtreeIdx| match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| counts(k, at))) {
                Ok(got) => Some(got),
                Err(e) if fusion(&e) => None,
                Err(e) => std::panic::resume_unwind(e),
            };
            let Some(one) = caught(1, internal[0]) else { continue };
            let one = one.expect("factor 1 refused");
            runs.0 += 1;
            assert!(one.iter().all(|c| *c == truth), "round {round} {name}: {one:?} against {truth}");
            if truth == BigUint::ZERO {
                continue;
            }
            for &at in &targets {
                if f.stored_level(at).pair_counts_column().is_none() && g.stored_level(at).pair_counts_column().is_none() {
                    continue;
                }
                let Some(two) = caught(2, at) else { continue };
                let two = two.expect("factor 2 refused");
                assert!(two[0] == two[1], "round {round} {name}: factor 2 at {at:?} gave {two:?}");
                let r = &two[0] / &truth;
                assert!(&r * &truth == two[0] && r.count_ones() == 1, "round {round} {name}: factor 2 at {at:?} gave {two:?} from {truth}");
                let power = r.trailing_zeros().unwrap() as u32;
                for k in [(1u128 << 31) + 11, (1 << 64) + 13, (1 << 126) + 5] {
                    let Some(got) = caught(k, at) else { continue };
                    let Some(got) = got else {
                        runs.1 += 1;
                        continue;
                    };
                    runs.0 += 1;
                    let want = &truth * BigUint::from(k).pow(power);
                    assert!(got.iter().all(|c| *c == want), "round {round} {name} factor {k} at {at:?}: {got:?} against {want}");
                }
            }
        }
    }
}
