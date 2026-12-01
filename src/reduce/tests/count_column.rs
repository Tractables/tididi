//! The count column: repeated node-node pairs above a summed-out level
//! collected into one pair with a coefficient.

use super::*;
use crate::apply::conjoin::tests::count_column::conjunction_expands;
use crate::diagram::{ChildPair, CountColumn, PairCount, Tdd, TddLevel};
use crate::value::CountRead;
use crate::limits::{Limits, OperationError};
use crate::vtree::Home;

/// `(x ∧ y) ∧ (z1 ↔ z2)` with `z1` and `z2` summed out: after the content
/// merge the root holds one pair twice, or once with coefficient 2.
fn example(eng: &Engine, vtree: &Home, x: i32, z1: i32, y: i32, z2: i32) -> Tdd {
    let cube = Tdd::cube(vtree, [x, y]).unwrap();
    let a = eng.clause(vtree, [-z1, z2]).unwrap();
    let b = eng.clause(vtree, [z1, -z2]).unwrap();
    let iff = eng.and(a, b).unwrap();
    let mut f = eng.and(cube, iff).unwrap();
    let (z1, z2) = (z1 as u32, z2 as u32);
    eng.marginalize(&mut f, |v| v.0 == z1 || v.0 == z2).unwrap();
    f
}

fn root_pairs(f: &Tdd) -> Vec<(ChildPair, PairCount)> {
    f.levels[f.output.vtree.idx()].counted_pairs_of_idx(f.output.local.idx()).collect()
}

fn engine(column: bool) -> Engine {
    crate::vtree::tests::counted_home::force_counted(column);
    Engine::new()
}

#[test]
fn example_collects_the_root() {
    let vtree = Home::new(Vtree::balanced(4));
    for contract_first in [false, true] {
        let mut counts = Vec::new();
        for column in [false, true] {
            let eng = engine(column);
            let mut f = example(&eng, &vtree, 1, 2, 3, 4);
            if contract_first {
                eng.reduce_plain(&mut f, ReductionPlan::Contract).unwrap();
            }
            eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
            let root = root_pairs(&f);
            if column {
                assert_eq!(root.len(), 1, "{root:?}");
                assert_eq!(root[0].1, 2);
            } else {
                assert_eq!(root.len(), 2, "{root:?}");
                assert_eq!(root[0], root[1]);
            }
            counts.push(f.model_count().unwrap());
        }
        assert_eq!(counts[0], counts[1]);
        assert_eq!(counts[0], 2u32.into());
    }
}

#[test]
fn product_multiplies_coefficients() {
    let vtree = Home::new(Vtree::balanced(8));
    let mut counts = Vec::new();
    for column in [false, true] {
        let eng = engine(column);
        let mut f = example(&eng, &vtree, 1, 2, 5, 6);
        eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
        let mut g = example(&eng, &vtree, 3, 4, 7, 8);
        eng.reduce_plain(&mut g, ReductionPlan::default()).unwrap();
        let mut h = eng.and(f, g).unwrap();
        eng.reduce_plain(&mut h, ReductionPlan::default()).unwrap();
        let root = root_pairs(&h);
        if column {
            assert_eq!(root.len(), 1, "{root:?}");
            assert_eq!(root[0].1, 4);
        } else {
            assert_eq!(root.len(), 4, "{root:?}");
        }
        counts.push(h.model_count().unwrap());
    }
    assert_eq!(counts[0], counts[1]);
    assert_eq!(counts[0], 4u32.into());
}

#[test]
fn expansion_restores_copies() {
    let vtree = Home::new(Vtree::balanced(4));
    let eng = engine(true);
    let mut f = example(&eng, &vtree, 1, 2, 3, 4);
    eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
    assert!(f.has_pair_counts());
    f.expand_pair_counts(eng.limits()).unwrap();
    assert!(!f.has_pair_counts());
    let root = root_pairs(&f);
    assert_eq!(root.len(), 2, "{root:?}");
    assert!(root.iter().all(|&(_, c)| c == 1));
}

/// Write each pair `(S, One)` of a count level whose leaf child is named
/// `One` throughout as `(S, Pos)` and `(S, Neg)` with its coefficient, the
/// form leaf contraction undoes, and return how many levels were written.
fn split_one_leaves(eng: &Engine, f: &mut Tdd) -> usize {
    use crate::diagram::{ChildSide, TddLevel, NEG_LEAF_IDX, ONE_LEAF_IDX, POS_LEAF_IDX};
    let vtree = Arc::clone(&f.vtree);
    let mut split = 0;
    for t in f.count_levels(eng.limits()).unwrap() {
        let (l, r) = vtree.children(t);
        for (leaf, side) in [(l, ChildSide::Left), (r, ChildSide::Right)] {
            let old = &f.levels[t.idx()];
            let one = ONE_LEAF_IDX.into();
            let all_one = (0..old.nodes().len())
                .all(|i| old.counted_pairs_of_idx(i).all(|(p, _)| side.pick(p.left, p.right) == one));
            if !vtree.node(leaf).is_leaf() || vtree.node(leaf).is_region() || old.nodes().is_empty() || !all_one {
                continue;
            }
            let fresh = TddLevel::build_counted(eng.limits(), old, old.nodes().len(), |i, buf, column| {
                for (p, c) in old.counted_pairs_of_idx(i) {
                    let c = column.import(eng.limits(), c, old.pair_counts_column().unwrap_or(CountColumn::none()))?;
                    for label in [POS_LEAF_IDX, NEG_LEAF_IDX] {
                        let q = side.pick(ChildPair::new(label, p.right), ChildPair::new(p.left, label));
                        buf.push((q, c));
                    }
                }
                Ok(())
            })
            .unwrap();
            f.rewrite_level(t, |level| *level = fresh);
            split += 1;
        }
    }
    split
}

/// The factor the model test multiplies coefficients by.
pub(crate) const SCALE: PairCount = 37;

thread_local! {
    /// The count levels this thread has written as copies.
    static EXPANDED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Count a count level written as copies on this thread.
pub(crate) fn note_expanded() {
    EXPANDED.with(|n| n.set(n.get() + 1));
}

/// The count levels this thread has written as copies so far.
pub(crate) fn expanded_levels() -> u64 {
    EXPANDED.with(std::cell::Cell::get)
}

/// `pass`, checked to expand no count level.
fn unexpanded<T>(what: &str, pass: impl FnOnce() -> T) -> T {
    let before = expanded_levels();
    let out = pass();
    let after = expanded_levels();
    assert_eq!(after, before, "{what}: a count level was written as copies");
    out
}

/// Multiply every coefficient at every count level of `f` by `k`. On a
/// vtree that is not counted, which holds no coefficients, each pair is
/// written as its copies instead.
pub(crate) fn scale_pair_counts(f: &mut Tdd, lim: &Limits, k: impl Into<u128>) -> Result<(), OperationError> {
    scale_pair_counts_at(f, lim, k, |_| true)
}

/// [`scale_pair_counts`] at the count levels `at` names.
pub(crate) fn scale_pair_counts_at(f: &mut Tdd, lim: &Limits, k: impl Into<u128>, at: impl Fn(crate::vtree::VtreeIdx) -> bool) -> Result<(), OperationError> {
    let k = num_bigint::BigUint::from(k.into());
    for t in f.count_levels(lim)?.into_iter().filter(|&t| at(t)) {
        scale_level_counts(f, lim, &k, t)?;
        if !f.vtree().counted() {
            f.expand_level_counts(lim, t)?;
        }
    }
    if !f.vtree().counted() {
        f.close_marked_levels();
    }
    Ok(())
}

/// Multiply every coefficient of stored level `t` of `f` by `k`, giving it a
/// column where it has none, count level or not.
pub(crate) fn scale_level_counts(f: &mut Tdd, lim: &Limits, k: &num_bigint::BigUint, t: crate::vtree::VtreeIdx) -> Result<(), OperationError> {
    let old = f.stored_level(t);
    let fresh = TddLevel::build_counted(lim, old, old.nodes().len(), |i, buf, column| {
        for (p, c) in old.counted_pairs_of_idx(i) {
            let c = column.word(lim, crate::diagram::count_of(old.coef(c).to_biguint() * k))?;
            lim.try_push(buf, (p, c))?;
        }
        Ok(())
    })?;
    f.rewrite_level(t, |level| *level = fresh);
    Ok(())
}

/// Every count level of `f` is collected, or declined
/// ([`TddLevel::collect_dense_pair_counts`]).
fn assert_collected(eng: &Engine, f: &Tdd, what: &str) {
    for t in f.count_levels(eng.limits()).unwrap() {
        let k = f.stored_level(t).clone().collect_dense_pair_counts(eng.limits()).unwrap();
        assert!(matches!(k, None | Some(0)), "{what}: {k:?} nodes hold a repeated pair on count level {}", t.0);
    }
}

/// Collect every count level of `f`, none declined, recording each: the
/// column wherever a count level repeats a pair.
pub(crate) fn collect_every_count_level(eng: &Engine, f: &mut Tdd) {
    for t in f.count_levels(eng.limits()).unwrap() {
        if f.levels[t.idx()].collect_pair_counts(eng.limits()).unwrap() > 0 {
            f.levels.mark_changed(t);
        }
        f.dirty.forget_fused(t.0);
        f.dirty.set_fused(eng, t.0);
    }
}

thread_local! {
    /// The count levels this thread's reductions scanned for repeated pairs.
    static SCANNED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Count a count level scanned for repeated pairs on this thread.
pub(crate) fn note_scanned() {
    SCANNED.with(|n| n.set(n.get() + 1));
}

/// A count level declined is recorded so: the next collection does not
/// scan it, and one after a push to it scans it and declines it again.
#[test]
fn a_declined_level_is_not_scanned_again() {
    use crate::test_helpers::{CnfShape, Lcg, compile_clauses_on, rand_cnf};
    let eng = engine(true);
    let scanned = || SCANNED.with(std::cell::Cell::get);
    let mut found = 0;
    for seed in 0..200u64 {
        let mut rng = Lcg::new(seed ^ 0xdec1_14ed);
        let n = 8 + rng.below(5) as u32;
        let vtree = Home::new(Vtree::random(n, seed));
        let clauses = rand_cnf(&mut rng, n, CnfShape { clauses: 2 + n as usize, width: 3 });
        let sum: Vec<bool> = (0..n).map(|_| rng.below(3) == 0).collect();
        let mut f = compile_clauses_on(&eng, &vtree, &clauses);
        eng.marginalize(&mut f, |v| sum[v.0 as usize - 1]).unwrap();
        eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
        let declined: Vec<_> = f.count_levels(eng.limits()).unwrap().into_iter().filter(|t| f.dirty.is_declined(t.0)).collect();
        let Some(&t) = declined.first() else { continue };
        found += 1;
        assert_eq!(f.stored_level(t).clone().collect_dense_pair_counts(eng.limits()).unwrap(), None, "seed {seed}");
        let before = scanned();
        assert_eq!(f.collect_unrecorded_pair_counts(&eng).unwrap(), 0, "seed {seed}");
        assert_eq!(scanned(), before, "seed {seed}: a recorded level was scanned again");
        f.invalidate(t);
        assert!(!f.dirty.is_declined(t.0), "seed {seed}: a push kept the record");
        assert_eq!(f.collect_unrecorded_pair_counts(&eng).unwrap(), 0, "seed {seed}");
        assert_eq!(scanned(), before + 1, "seed {seed}: the pushed level was not scanned");
        assert!(f.dirty.is_declined(t.0), "seed {seed}");
    }
    assert!(found > 0, "no count level was declined");
}

/// Random formulas summed out in two steps, each followed by every plan,
/// then conjoined with cubes, and with every coefficient multiplied by
/// [`SCALE`] (copies without the column) before a third step: the
/// counts with the column and without it agree with each other and with
/// enumeration, and with the column no count level holds a repeated pair
/// and no reduction or sum-out writes a count level as copies. Odd seeds run
/// in the padded form, where a summed-out leaf is not a region and leaf
/// contraction meets the split levels.
// Padded form: the padded sum-out.
#[test]
fn random_summed_diagrams_keep_their_counts() {
    use crate::test_helpers::{Lcg, brute_force_count, compile_clauses_on};
    use crate::test_helpers::{CnfShape, rand_cnf};
    let plans = |i: u64| match i % 3 {
        0 => ReductionPlan::Contract,
        1 => ReductionPlan::Prune,
        _ => ReductionPlan::default(),
    };
    let mut largest = 1;
    let mut split_levels = 0;
    for seed in 0..400u64 {
        let mut rng = Lcg::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x00C0_FFEE);
        let n = 5 + rng.below(7) as u32;
        let vtree = match seed % 2 {
            0 => Home::new(Vtree::random(n, seed)),
            _ => Home::unchecked(&Arc::new(Vtree::random(n, seed))),
        };
        let clauses = rand_cnf(&mut rng, n, CnfShape { clauses: 3 + n as usize, width: 3 });
        let first: Vec<bool> = (0..n).map(|_| rng.below(3) == 0).collect();
        let second: Vec<bool> = (0..n).map(|v| !first[v as usize] && rng.below(3) == 0).collect();
        let third: Vec<bool> = (0..n).map(|v| !first[v as usize] && !second[v as usize] && rng.below(2) == 0).collect();
        let plan_a = rng.below(3);
        let cubes: Vec<Vec<i32>> = (0..3)
            .map(|_| {
                let mut cube = Vec::new();
                for v in 1..=n as i32 {
                    if !first[v as usize - 1] && !second[v as usize - 1] && rng.coin() {
                        cube.push(if rng.coin() { v } else { -v });
                    }
                }
                cube
            })
            .collect();
        let mut seen: Vec<Vec<num_bigint::BigUint>> = Vec::new();
        for column in [false, true] {
            let eng = engine(column);
            let mut counts = Vec::new();
            let mut f = compile_clauses_on(&eng, &vtree, &clauses);
            eng.marginalize(&mut f, |v| first[v.0 as usize - 1]).unwrap();
            eng.reduce_plain(&mut f, plans(plan_a)).unwrap();
            eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
            counts.push(eng.model_count(&f).unwrap());
            let at = format!("seed {seed}");
            unexpanded(&at, || {
                eng.marginalize(&mut f, |v| second[v.0 as usize - 1]).unwrap();
                eng.reduce_plain(&mut f, plans(plan_a + 1)).unwrap();
                eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
            });
            if column {
                assert_collected(&eng, &f, &format!("seed {seed}"));
            }
            counts.push(eng.model_count(&f).unwrap());
            for cube in &cubes {
                let mut g = eng.and(f.clone(), Tdd::cube(&vtree, cube.iter().copied()).unwrap()).unwrap();
                unexpanded(&at, || eng.reduce_plain(&mut g, ReductionPlan::default()).unwrap());
                if column {
                    assert_collected(&eng, &g, &format!("seed {seed}, cube {cube:?}"));
                }
                counts.push(eng.model_count(&g).unwrap());
            }
            let mut h = f;
            scale_pair_counts(&mut h, eng.limits(), SCALE).unwrap();
            let split = split_one_leaves(&eng, &mut h);
            if column {
                split_levels += split;
            } else {
                h.expand_pair_counts(eng.limits()).unwrap();
            }
            unexpanded(&at, || eng.reduce_plain(&mut h, ReductionPlan::default()).unwrap());
            counts.push(eng.model_count(&h).unwrap());
            if column {
                let value = |c: CountRead<'_>| match c {
                    CountRead::Fast(c) => c,
                    CountRead::Big(_) => u128::MAX,
                };
                largest = largest.max(h.levels.iter().flat_map(|l| l.counted_slots().map(|(_, _, c)| value(c))).max().unwrap_or(1));
            }
            unexpanded(&at, || {
                eng.marginalize(&mut h, |v| third[v.0 as usize - 1]).unwrap();
                eng.reduce_plain(&mut h, plans(plan_a + 2)).unwrap();
            });
            counts.push(eng.model_count(&h).unwrap());
            seen.push(counts);
        }
        let total = brute_force_count(n, &clauses);
        assert_eq!(seen[0][0], total.into(), "seed {seed}");
        for (i, cube) in cubes.iter().enumerate() {
            let mut with = clauses.clone();
            with.extend(cube.iter().map(|&l| vec![l]));
            assert_eq!(seen[0][2 + i], brute_force_count(n, &with).into(), "seed {seed}, cube {cube:?}");
        }
        assert_eq!(seen[0], seen[1], "seed {seed}: the column changed a count");
    }
    assert!(split_levels > 0, "no level was split for leaf contraction");
    assert!(largest >= u128::from(SCALE), "the scaling left no coefficient above {largest}");
}

/// `f.pair_copies()` and each level's are the pair counts of `f` with
/// every coefficient written as copies, on a first read and on a kept one.
fn assert_copies(eng: &Engine, f: &Tdd, what: &str) {
    let mut expanded = f.clone();
    expanded.expand_pair_counts(eng.limits()).unwrap();
    for _ in 0..2 {
        assert_eq!(f.pair_copies(), expanded.pair_count(), "{what}");
    }
    for (level, copies) in f.levels.iter().zip(expanded.levels.iter()) {
        if !level.is_marginal() {
            assert_eq!(level.pair_copies(), copies.live_pairs(), "{what}");
        }
    }
}

/// Random formulas summed out, reduced and scaled: the pair copies equal
/// the pair count of the expansion, and the pair count the same steps
/// leave without the column.
#[test]
fn pair_copies_are_the_expansions_pairs() {
    use crate::test_helpers::{Lcg, compile_clauses_on};
    use crate::test_helpers::{CnfShape, rand_cnf};
    let mut counted = 0;
    for seed in 0..120u64 {
        let mut rng = Lcg::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5EED_C0DE);
        let n = 5 + rng.below(7) as u32;
        let vtree = Home::new(Vtree::random(n, seed));
        let clauses = rand_cnf(&mut rng, n, CnfShape { clauses: 3 + n as usize, width: 3 });
        let summed: Vec<bool> = (0..n).map(|_| rng.below(2) == 0).collect();
        let mut plain = Vec::new();
        for column in [false, true] {
            let eng = engine(column);
            let mut f = compile_clauses_on(&eng, &vtree, &clauses);
            eng.marginalize(&mut f, |v| summed[v.0 as usize - 1]).unwrap();
            eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
            let at = format!("seed {seed}, column {column}");
            assert_copies(&eng, &f, &at);
            plain.push(f.pair_copies());
            if column {
                counted += usize::from(f.has_pair_counts());
                assert_eq!(plain[0], plain[1], "{at}: the column changed the pair copies");
            }
            scale_pair_counts(&mut f, eng.limits(), SCALE).unwrap();
            assert_copies(&eng, &f, &format!("{at}, scaled"));
            eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
            assert_copies(&eng, &f, &format!("{at}, scaled and reduced"));
        }
    }
    assert!(counted > 0, "no diagram held a coefficient");
}

/// Trim's test for a pair held twice finds on each counted level what it
/// finds on the level's expansion, with the coefficients as built and
/// multiplied by [`SCALE`].
#[test]
fn trim_reads_a_coefficient_as_a_repeated_pair() {
    use crate::test_helpers::{CnfShape, Lcg, compile_clauses_on, rand_cnf};
    let eng = engine(true);
    let (mut levels, mut found) = (0, 0);
    for seed in 0..120u64 {
        let mut rng = Lcg::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x7121_0c0f);
        let n = 5 + rng.below(7) as u32;
        let vtree = Home::new(Vtree::random(n, seed));
        let clauses = rand_cnf(&mut rng, n, CnfShape { clauses: 3 + n as usize, width: 3 });
        let summed: Vec<bool> = (0..n).map(|_| rng.below(2) == 0).collect();
        let mut f = compile_clauses_on(&eng, &vtree, &clauses);
        eng.marginalize(&mut f, |v| summed[v.0 as usize - 1]).unwrap();
        eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
        for scale in [1u32, SCALE] {
            scale_pair_counts(&mut f, eng.limits(), scale).unwrap();
            let mut plain = f.clone();
            plain.expand_pair_counts(eng.limits()).unwrap();
            for (t, _, _) in Arc::clone(f.vtree()).internal_bottomup() {
                if f.levels[t.idx()].pair_counts_column().is_none() {
                    continue;
                }
                let repeats = |g: &Tdd| crate::reduce::trim::repeats_a_pair(&eng, &g.levels[t.idx()], &mut eng.limits().gate()).unwrap();
                let held = repeats(&f);
                assert_eq!(held, repeats(&plain), "seed {seed}, scale {scale}, level {}", t.0);
                levels += 1;
                found += usize::from(held);
            }
        }
    }
    assert!(levels > 20 && found > 0, "{levels} counted levels, {found} repeating");
}

/// Random formulas summed out in two steps, each followed by reductions
/// under every plan: with the column every level ends each reduction with
/// the nodes and the pair copies it has without, and the counts agree.
#[test]
fn reductions_agree_across_the_column() {
    use crate::test_helpers::{Lcg, compile_clauses_on};
    use crate::test_helpers::{CnfShape, rand_cnf};
    let plans = |i: usize| match i % 3 {
        0 => ReductionPlan::Contract,
        1 => ReductionPlan::Prune,
        _ => ReductionPlan::default(),
    };
    let mut counted = 0;
    for seed in 0..200u64 {
        let mut rng = Lcg::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x7A1A_5EED);
        let n = 6 + rng.below(8) as u32;
        let vtree = Home::new(Vtree::random(n, seed));
        let clauses = rand_cnf(&mut rng, n, CnfShape { clauses: 3 + n as usize, width: 3 });
        let first: Vec<bool> = (0..n).map(|_| rng.below(3) == 0).collect();
        let second: Vec<bool> = (0..n).map(|v| !first[v as usize] && rng.below(2) == 0).collect();
        let plan = rng.below(3) as usize;
        let mut seen = Vec::new();
        // Absorption makes the form depend on the order of operations: the
        // shapes are compared without it, the counts with it too.
        for (column, absorbs) in [(false, false), (true, false), (true, true)] {
            let eng = engine(column);
            crate::vtree::tests::counted_home::force_absorbs(absorbs);
            let mut shapes = Vec::new();
            let mut shape = |f: &Tdd| {
                let levels: Vec<(usize, usize)> =
                    f.levels.iter().map(|l| (l.nodes().len(), if l.is_marginal() { 0 } else { l.pair_copies() })).collect();
                shapes.push((levels, eng.model_count(f).unwrap()));
            };
            let mut f = compile_clauses_on(&eng, &vtree, &clauses);
            for (k, summed) in [&first, &second].into_iter().enumerate() {
                eng.marginalize(&mut f, |v| summed[v.0 as usize - 1]).unwrap();
                eng.reduce_plain(&mut f, plans(plan + k)).unwrap();
                shape(&f);
                eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                shape(&f);
            }
            counted += usize::from(column && f.has_pair_counts());
            seen.push(shapes);
        }
        assert_eq!(seen[0], seen[1], "seed {seed}: the column changed a reduction");
        let counts = |k: usize| seen[k].iter().map(|(_, count)| count.clone()).collect::<Vec<_>>();
        assert_eq!(counts(0), counts(2), "seed {seed}: absorption changed a count");
    }
    assert!(counted > 0, "no diagram held a coefficient");
}

/// Coefficients multiplied by `k` at every count level of `f` and `g`,
/// which share no variable, then reduced, conjoined with a cube and with
/// each other, and summed out further: the model count after each step.
/// A sum-out may refuse a coefficient of 2^29 or more as over budget, where
/// it sums out a vtree leaf under a count level; its steps are then `None`.
/// So are the product's where it writes coefficients as copies
/// ([`conjunction_expands`]) and `k` is 2^30 or more: it refuses a wide
/// one, and below 2^31 it writes about 2^30 copies of a pair.
fn scaled_steps(eng: &Engine, (f, g): (&Tdd, &Tdd), k: u128, cube: &Tdd, third: &[bool], plan: u64, product: bool) -> Vec<Option<num_bigint::BigUint>> {
    let plan = || match plan {
        0 => ReductionPlan::Contract,
        1 => ReductionPlan::Prune,
        _ => ReductionPlan::default(),
    };
    let (mut h, mut j) = (f.clone(), g.clone());
    scale_pair_counts(&mut h, eng.limits(), k).unwrap();
    scale_pair_counts(&mut j, eng.limits(), k).unwrap();
    let count = |f: &Tdd| Some(eng.model_count(f).unwrap());
    let mut counts = vec![count(&h)];
    eng.reduce_plain(&mut h, ReductionPlan::default()).unwrap();
    counts.push(count(&h));
    let mut c = eng.and(h.clone(), cube.clone()).unwrap();
    eng.reduce_plain(&mut c, ReductionPlan::default()).unwrap();
    counts.push(count(&c));
    let p = match product {
        false => Some(h.clone()),
        true if k >= 1 << 30 && conjunction_expands(&h, &j) => None,
        true => Some(eng.and(h.clone(), j).unwrap()),
    };
    let p = p.map(|mut p| {
        eng.reduce_plain(&mut p, plan()).unwrap();
        p
    });
    counts.push(p.as_ref().and_then(count));
    for (d, reduce) in [(Some(h), plan()), (p, ReductionPlan::default())] {
        let Some(mut d) = d else {
            counts.push(None);
            continue;
        };
        match eng.marginalize(&mut d, |v| third[v.0 as usize - 1]) {
            Err(OperationError::OverBudget) if k >= 1 << 29 => counts.push(None),
            done => {
                done.unwrap();
                eng.reduce_plain(&mut d, reduce).unwrap();
                counts.push(count(&d));
            }
        }
    }
    counts
}

/// Scaling every count-level coefficient by `k` scales each count by a
/// power of `k` that depends on the diagram, not on `k`. Read off from
/// `k = 2`, it predicts the counts for factors whose coefficients, sums and
/// products pass 2^31 and 2^64 and are held in the wide lane; those runs
/// must give exactly the predicted counts.
#[test]
fn wide_coefficients_count_as_their_values() {
    use crate::test_helpers::{CnfShape, Lcg, compile_clauses_on, rand_cnf};
    use num_bigint::BigUint;
    let eng = engine(true);
    let (mut wide_levels, mut refused, mut summed_wide, mut products) = (0, 0, 0, 0);
    for seed in 0..160u64 {
        let mut rng = Lcg::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0057_1DE0);
        let n = 6 + rng.below(6) as u32;
        let vtree = Home::new(Vtree::random(n, seed));
        // f on the variables under the root's left child, g on those under
        // its right, so that no summed-out level of one is constrained by
        // the other.
        let vars_under = |t: VtreeIdx| -> Vec<i32> {
            let mut out = Vec::new();
            let mut stack = vec![t];
            while let Some(u) = stack.pop() {
                if vtree.node(u).is_leaf() {
                    out.push(vtree.leaf_var(u).0 as i32);
                } else {
                    let (l, r) = vtree.children(u);
                    stack.extend([l, r]);
                }
            }
            out
        };
        let (left, right) = vtree.children(vtree.root());
        let half = |rng: &mut Lcg, vars: Vec<i32>| -> Vec<Vec<i32>> {
            let m = vars.len() as u32;
            let cnf = rand_cnf(rng, m, CnfShape { clauses: 1 + m as usize, width: 3.min(m as usize) });
            cnf.into_iter().map(|c| c.into_iter().map(|l| l.signum() * vars[l.unsigned_abs() as usize - 1]).collect()).collect()
        };
        let (fc, gc) = (half(&mut rng, vars_under(left)), half(&mut rng, vars_under(right)));
        let in_f = vars_under(left);
        let first: Vec<bool> = (0..n).map(|_| rng.below(3) == 0).collect();
        let third: Vec<bool> = (0..n).map(|v| !first[v as usize] && rng.below(3) == 0).collect();
        let mut cube = Vec::new();
        for v in 1..=n as i32 {
            if !first[v as usize - 1] && in_f.contains(&v) && rng.below(3) == 0 {
                cube.push(if rng.coin() { v } else { -v });
            }
        }
        let cube = Tdd::cube(&vtree, cube).unwrap();
        let plan = rng.below(3);
        let summed = |clauses: &[Vec<i32>], vars: &[i32]| {
            let mut f = compile_clauses_on(&eng, &vtree, clauses);
            eng.marginalize(&mut f, |v| first[v.0 as usize - 1] && vars.contains(&(v.0 as i32))).unwrap();
            eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
            f
        };
        let (f, g) = (summed(&fc, &in_f), summed(&gc, &vars_under(right)));
        if f.count_levels(eng.limits()).unwrap().is_empty() {
            continue;
        }
        // The product of two scaled operands can leave a pair-fusion group
        // unfused, which a debug check rejects with or without wide words;
        // such a seed runs without it.
        let steps = |k: u128, product: bool| scaled_steps(&engine(true), (&f, &g), k, &cube, &third, plan, product);
        let product = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (steps(1, true), steps(2, true)))).is_ok();
        products += usize::from(product);
        let (one, two) = (steps(1, product), steps(2, product));
        let (one, two): (Vec<BigUint>, Vec<BigUint>) = (one.into_iter().flatten().collect(), two.into_iter().flatten().collect());
        assert_eq!(one.len(), 6, "seed {seed}");
        let powers: Vec<Option<u32>> = one
            .iter()
            .zip(&two)
            .map(|(a, b)| {
                if *a == BigUint::ZERO {
                    assert_eq!(*b, BigUint::ZERO, "seed {seed}");
                    return None;
                }
                let r = b / a;
                assert_eq!(&r * a, *b, "seed {seed}: scaling by 2 gave {b}, not a multiple of {a}");
                assert_eq!(r.count_ones(), 1, "seed {seed}: scaling by 2 gave {b} from {a}");
                Some(r.trailing_zeros().unwrap() as u32)
            })
            .collect();
        for k in [(1u128 << 16) + 1, (1 << 30) + 3, (1 << 31) + 11, (1 << 64) + 13] {
            let got = steps(k, product);
            for (i, (got, (base, power))) in got.iter().zip(one.iter().zip(&powers)).enumerate() {
                let Some(got) = got else {
                    refused += 1;
                    continue;
                };
                let want = power.map_or(BigUint::ZERO, |e| base * BigUint::from(k).pow(e));
                assert_eq!(*got, want, "seed {seed}, factor {k}, step {i}");
                summed_wide += usize::from(i >= 4 && k > u128::from(u32::MAX));
            }
        }
        let mut h = f.clone();
        scale_pair_counts(&mut h, eng.limits(), (1u128 << 31) + 11).unwrap();
        wide_levels += h.levels.iter().filter(|l| l.pair_counts_column().is_some_and(CountColumn::has_wide)).count();
    }
    assert!(wide_levels > 0, "no coefficient reached the wide lane");
    assert!(summed_wide > 0, "no sum-out answered with coefficients past 2^32; {refused} refused");
    assert!(products > 0, "no seed conjoined two scaled operands");
    eprintln!("wide levels {wide_levels}, products {products}, sum-outs refused {refused}, answered {summed_wide}");
}
