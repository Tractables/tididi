//! A spine folded on its wanted cells gives the count and the value the
//! whole fold gives: exact domains equal, floats to rounding.

use super::*;
use crate::diagram::{Arithmetic, LiteralWeights, RationalWeights, WeightValue, Weights};
use crate::test_helpers::{bare_roots, rat, vtree_shapes, Lcg};
use crate::vtree::{VarId, Vtree, VtreeIdx};
use crate::Engine;

fn marginalize(f: &Tdd, g: &Tdd, targets: &[VtreeIdx]) -> Tdd {
    let eng = Engine::new();
    crate::test_helpers::and_marginalizing_under(&eng, f.clone(), g.clone(), targets).unwrap()
}

fn signed(v: &WeightValue) -> f64 {
    match v {
        WeightValue::Log(s) => f64::from(s.sign) * s.ln_abs.exp(),
        WeightValue::Scaled(s) => s.to_f64(),
        _ => panic!("expected a bounded-precision value"),
    }
}

fn check(f: &Tdd, g: &Tdd, targets: &[VtreeIdx], arithmetic: Option<Arithmetic>, what: &str) {
    let oracle = marginalize(f, g, targets);
    let out = wanted_on(|| spine_on(|| marginalize(f, g, targets)));
    assert_eq!(out.model_count(), oracle.model_count(), "{what}: another count");
    let (a, b) = (out.weighted_value().unwrap(), oracle.weighted_value().unwrap());
    match arithmetic {
        Some(Arithmetic::SignedLog | Arithmetic::ScaledFloat) => {
            let (a, b) = (signed(a.as_ref().unwrap()), signed(b.as_ref().unwrap()));
            assert!((a - b).abs() <= 1e-12 * b.abs(), "{what}: {a} against {b}");
        }
        _ => assert_eq!(format!("{a:?}"), format!("{b:?}"), "{what}: another value"),
    }
}

/// Sparse random functions over 10 and 12 variables on every vtree shape,
/// whose nodes under the root conflict often, so that the wanted sets are
/// proper subsets: unweighted, exact and in two float arithmetics, summing
/// out every level under the root, every level or a random set.
#[test]
fn a_spine_folded_on_its_wanted_cells_counts_what_the_whole_fold_counts() {
    let mut rng = Lcg::new(0x3a7e_d011);
    let [_, proper_before, folded_before] = wanted_sets();
    for (n, one_ins) in [(10u32, &[3, 7][..]), (12, &[4, 9])] {
        let vars: Vec<VarId> = (1..=n).map(VarId).collect();
        for (name, vtree) in bare_roots(vtree_shapes(n)) {
            for &one_in in one_ins {
                let mut operand = || {
                    let models: Vec<u64> = (0..1u64 << n).filter(|_| rng.below(one_in) == 0).collect();
                    Tdd::from_models(&crate::vtree::Home::unchecked(&vtree), &vars, &models).unwrap()
                };
                let (f, g) = (operand(), operand());
                let what = format!("{name}, {n} variables, 1 in {one_in}");
                let internal: Vec<VtreeIdx> = vtree.bottomup().filter(|&v| !vtree.node(v).is_leaf()).collect();
                let root = vtree.root();
                let below_root: Vec<VtreeIdx> = internal.iter().copied().filter(|&v| v != root).collect();
                let some: Vec<VtreeIdx> = internal.iter().copied().filter(|_| rng.below(4) != 0).collect();
                let values: Vec<_> = (0..vtree.num_vars())
                    .map(|_| LiteralWeights {
                        negative: rat(1 + rng.below(7) as i64, 8),
                        positive: rat(1 + rng.below(5) as i64, 6),
                    })
                    .collect();
                let weighted = |arithmetic| {
                    let weights = Weights::new(RationalWeights::from_literals(&values), arithmetic);
                    let on = Arc::new(Vtree::clone(&vtree).with_weights(weights).unwrap());
                    let place = |t: &Tdd| Tdd::from_levels_unchecked(Arc::clone(&on), t.levels.to_vec(), t.output);
                    (place(&f), place(&g))
                };
                for (targets_name, targets) in
                    [("every level under the root", &below_root), ("every internal level", &internal), ("some levels", &some)]
                {
                    check(&f, &g, targets, None, &format!("{what}, summing out {targets_name}"));
                    for arithmetic in [Arithmetic::ExactRational, Arithmetic::SignedLog, Arithmetic::ScaledFloat] {
                        let (wf, wg) = weighted(arithmetic);
                        let what = format!("{what}, weighted {arithmetic:?}, summing out {targets_name}");
                        check(&wf, &wg, targets, Some(arithmetic), &what);
                    }
                }
            }
        }
    }
    let [_, proper, folded] = wanted_sets();
    assert!(proper > proper_before, "no wanted set was a proper subset");
    assert!(folded > folded_before, "no level was folded on its wanted cells");
}

/// Functions of a few classes of the assignments to each half of the
/// variables, whose nodes under the root hold tens of pairs with few left
/// children, each node's pairs in a random order: summed in floats, their
/// cells give the exact value to rounding. The two functions are over the
/// same variables or alternate ones, whose levels are complete and summed
/// in one grid row.
#[test]
fn grouped_float_cells_of_shuffled_pairs_sum_to_the_exact_value() {
    let mut rng = Lcg::new(0x9120_77c5);
    for (n, split) in [(14u32, false), (24, true)] {
        let vtree = Arc::new(Vtree::balanced(n));
        let values: Vec<_> = (0..n)
            .map(|_| LiteralWeights {
                negative: rat(1 + rng.below(7) as i64, 8),
                positive: rat(1 + rng.below(5) as i64, 6),
            })
            .collect();
        let mut operand = |first: u32| {
            let vars: Vec<VarId> = (first..=n).step_by(if split { 2 } else { 1 }).map(VarId).collect();
            let half = vars.len() / 2;
            let mut class = || (0..1 << half).map(|_| rng.below(3)).collect::<Vec<u64>>();
            let (low, high) = (class(), class());
            let models: Vec<u64> = (0..1u64 << vars.len())
                .filter(|m| (low[(m & ((1 << half) - 1)) as usize] + high[(m >> half) as usize]).is_multiple_of(3))
                .collect();
            let t = Tdd::from_models(&crate::vtree::Home::unchecked(&vtree), &vars, &models).unwrap();
            let mut longest = 0;
            let mut levels = t.levels.to_vec();
            for v in vtree.bottomup().filter(|&v| !vtree.node(v).is_leaf()) {
                let mut level = TddLevel::new();
                for node in 0..levels[v.idx()].node_count() {
                    let mut pairs: Vec<_> = levels[v.idx()].pairs_iter_of_idx(node).collect();
                    for k in (1..pairs.len()).rev() {
                        pairs.swap(k, rng.below(k as u64 + 1) as usize);
                    }
                    longest = longest.max(pairs.len());
                    level.push_internal_node(&pairs);
                }
                levels[v.idx()] = level;
            }
            assert!(longest >= 16, "the longest node holds {longest} pairs");
            (levels, t.output)
        };
        let (f, g) = (operand(1), operand(if split { 2 } else { 1 }));
        let targets: Vec<VtreeIdx> = vtree.bottomup().filter(|&v| !vtree.node(v).is_leaf()).collect();
        let one_row = super::one_row_census();
        let value = |arithmetic| {
            let weights = Weights::new(RationalWeights::from_literals(&values), arithmetic);
            let on = Arc::new(Vtree::clone(&vtree).with_weights(weights).unwrap());
            let place = |(levels, output): &(Vec<TddLevel>, _)| Tdd::from_levels_unchecked(Arc::clone(&on), levels.clone(), *output);
            marginalize(&place(&f), &place(&g), &targets).weighted_value().unwrap().unwrap()
        };
        let WeightValue::Exact(exact) = value(Arithmetic::ExactRational) else {
            panic!("expected an exact value")
        };
        let exact = num_traits::ToPrimitive::to_f64(&exact).unwrap();
        for arithmetic in [Arithmetic::ScaledFloat, Arithmetic::SignedLog] {
            let sum = signed(&value(arithmetic));
            assert!((sum - exact).abs() <= 1e-12 * exact, "{n} variables, {arithmetic:?}: {sum} against {exact}");
        }
        assert!(!split || super::one_row_census() > one_row, "no level was summed in one grid row");
    }
}

/// The bits of the value of `f` and `g` with `targets` summed out, on the
/// forced spine folded on its wanted cells, each streamed float level
/// summed the way `rows` says.
fn wanted_bits(f: &Tdd, g: &Tdd, targets: &[VtreeIdx], rows: FloatRows) -> String {
    FLOAT_ROWS.with(|m| m.set(rows));
    let out = wanted_on(|| spine_on(|| marginalize(f, g, targets)));
    FLOAT_ROWS.with(|m| m.set(FloatRows::Sum));
    format!("{:?}", out.weighted_value().unwrap())
}

/// Runs of one-pair cells flushed together, among them runs with a cell
/// its checked sum cannot hold refolded before a held one and runs inside
/// which the gate comes due, give the value the
/// cells give one at a time, bit for bit, and charge the work they charge:
/// sparse random functions against functions of a few models, in scaled
/// floats, with weights near one and weights hundreds of binades apart,
/// on whole spines and on their wanted cells.
#[test]
fn flushed_runs_sum_and_charge_what_their_cells_do() {
    let mut rng = Lcg::new(0xf1a5_0001);
    let before = FLUSH_RUNS.with(std::cell::Cell::get);
    let binade = |k: i32| {
        let p = num_rational::BigRational::from_integer(num_bigint::BigInt::from(1) << k.unsigned_abs());
        if k < 0 { p.recip() } else { p }
    };
    for (n, one_in) in [(10u32, (3, 200)), (12, (4, 600)), (12, (2, 40))] {
        let vars: Vec<VarId> = (1..=n).map(VarId).collect();
        for (name, vtree) in bare_roots(vtree_shapes(n)) {
            for apart in [false, true] {
                let values: Vec<_> = (0..n)
                    .map(|v| if apart {
                        LiteralWeights {
                            negative: binade(500 * ((v % 3) as i32 - 1)),
                            positive: binade(-450 * (v % 2) as i32) * rat(3, 1 + i64::from(v)),
                        }
                    } else {
                        LiteralWeights {
                            negative: rat(1 + rng.below(7) as i64, 8),
                            positive: rat(1 + rng.below(5) as i64, 6),
                        }
                    })
                    .collect();
                let weights = Weights::new(RationalWeights::from_literals(&values), Arithmetic::ScaledFloat);
                let on = Arc::new(Vtree::clone(&vtree).with_weights(weights).unwrap());
                let mut operand = |one_in| {
                    let models: Vec<u64> = (0..1u64 << n).filter(|_| rng.below(one_in) == 0).collect();
                    let t = Tdd::from_models(&crate::vtree::Home::unchecked(&vtree), &vars, &models).unwrap();
                    Tdd::from_levels_unchecked(Arc::clone(&on), t.levels.to_vec(), t.output)
                };
                let (f, g) = (operand(one_in.0), operand(one_in.1));
                let root = vtree.root();
                let below_root: Vec<VtreeIdx> =
                    vtree.bottomup().filter(|&v| !vtree.node(v).is_leaf() && v != root).collect();
                for wanted in [false, true] {
                    let run = |rows| {
                        FLOAT_ROWS.with(|m| m.set(rows));
                        let eng = Engine::new();
                        let mark = eng.limits().mark();
                        let and = || crate::test_helpers::and_marginalizing_under(&eng, f.clone(), g.clone(), &below_root);
                        let out = with_dense_poll_stride(7, || if wanted { wanted_on(|| spine_on(and)) } else { and() });
                        FLOAT_ROWS.with(|m| m.set(FloatRows::Sum));
                        (format!("{:?}", out.unwrap().weighted_value().unwrap()), eng.limits().work_since(mark))
                    };
                    let want = run(FloatRows::Cells);
                    for rows in [FloatRows::Sum, FloatRows::Eager] {
                        let what = format!("{name}, {n} variables, 1 in {one_in:?}, apart {apart}, wanted {wanted}, {rows:?}");
                        assert_eq!(run(rows), want, "{what}");
                    }
                }
            }
        }
    }
    let after = FLUSH_RUNS.with(std::cell::Cell::get);
    let [refolds, polls]: [u64; 2] = std::array::from_fn(|k| after[k] - before[k]);
    assert!(polls > 0, "no run had the gate come due inside it");
    // Forced, every spine level folds on its wanted cells, and none of
    // these refolds one between two held cells.
    assert!(refolds > 0 || wanted_forced(), "no run refolded a cell before a held one");
}

/// Wanted rows summed a row at a time, rows of one f pair and rows
/// against one-pair columns, give the value their cells give one at a
/// time, bit for bit: sparse random functions whose nodes under the root
/// conflict, in scaled floats. A `g` of a few models has levels whose
/// every node holds one pair.
#[test]
fn wanted_rows_sum_what_their_cells_sum_bit_for_bit() {
    let mut rng = Lcg::new(0x3a7e_d012);
    let [one_before, more_before] = WANTED_ROWS.with(std::cell::Cell::get);
    let [ones_before, others_before] = CUT_ROWS.with(std::cell::Cell::get);
    for (n, one_in) in [(10u32, (3, 3)), (10, (7, 7)), (10, (3, 200)), (12, (4, 4)), (12, (4, 600))] {
        let vars: Vec<VarId> = (1..=n).map(VarId).collect();
        for (name, vtree) in bare_roots(vtree_shapes(n)) {
            let values: Vec<_> = (0..vtree.num_vars())
                .map(|_| LiteralWeights {
                    negative: rat(1 + rng.below(7) as i64, 8),
                    positive: rat(1 + rng.below(5) as i64, 6),
                })
                .collect();
            let weights = Weights::new(RationalWeights::from_literals(&values), Arithmetic::ScaledFloat);
            let on = Arc::new(Vtree::clone(&vtree).with_weights(weights).unwrap());
            let mut operand = |one_in| {
                let models: Vec<u64> = (0..1u64 << n).filter(|_| rng.below(one_in) == 0).collect();
                let t = Tdd::from_models(&crate::vtree::Home::unchecked(&vtree), &vars, &models).unwrap();
                Tdd::from_levels_unchecked(Arc::clone(&on), t.levels.to_vec(), t.output)
            };
            let (f, g) = (operand(one_in.0), operand(one_in.1));
            let root = vtree.root();
            let below_root: Vec<VtreeIdx> =
                vtree.bottomup().filter(|&v| !vtree.node(v).is_leaf() && v != root).collect();
            let want = wanted_bits(&f, &g, &below_root, FloatRows::Cells);
            for rows in [FloatRows::Sum, FloatRows::Eager] {
                let got = wanted_bits(&f, &g, &below_root, rows);
                assert_eq!(got, want, "{name}, {n} variables, 1 in {one_in:?}, {rows:?}");
            }
        }
    }
    let [one, more] = WANTED_ROWS.with(std::cell::Cell::get);
    assert!(one > one_before, "no wanted row of one f pair was summed a row at a time");
    assert!(more > more_before, "no wanted row was summed against one-pair columns");
    let [ones, others] = CUT_ROWS.with(std::cell::Cell::get);
    assert!(ones > ones_before, "no wanted row was read through its class's cuts against one-pair columns");
    assert!(others > others_before, "no wanted row was read through its class's cuts against other columns");
}
