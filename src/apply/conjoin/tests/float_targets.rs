//! Conjunctions that sum out nested targets under the scaled-float
//! arithmetic, whose apply keeps a summed-out level's column until the
//! level's parent has read it.

use std::sync::Arc;

use num_rational::BigRational;

use crate::{Engine, Tdd};
use crate::diagram::{Arithmetic, LiteralWeights, RationalWeights, ScaledFloat, Weights};
use super::{FloatRows, BLOCKS, FLOAT_ROWS, LANE_BLOCKS, ROW_READS};
use crate::isa::tests::BASE_ISA;
use crate::test_helpers::{assert_canonical, rand_cnf, rat, vtree_shapes, CnfShape, Lcg};
use crate::vtree::{Vtree, VtreeIdx, VtreeNode};

/// Random literal weights, positive or, with `signed`, of either sign.
fn draw_weights(rng: &mut Lcg, num_vars: u32, signed: bool) -> RationalWeights {
    let mut draw = || {
        let w = rat(1 + rng.below(9) as i64, 1 + rng.below(9) as i64);
        if signed && rng.below(4) == 0 { -w } else { w }
    };
    RationalWeights::from_literals(
        &(0..num_vars).map(|_| LiteralWeights { negative: draw(), positive: draw() }).collect::<Vec<_>>(),
    )
}

/// Every internal vtree node not yet marginal in `acc` whose variables no
/// clause in `rest` mentions: what a walk that sums each finished subtree out
/// as it goes asks of one conjunction.
fn finished(tree: &Vtree, acc: &Tdd, rest: &[Vec<i32>]) -> Vec<VtreeIdx> {
    let live: std::collections::HashSet<u32> = rest.iter().flatten().map(|l| l.unsigned_abs()).collect();
    tree.bottomup()
        .filter(|&t| !tree.node(t).is_leaf() && !acc.stored_level(t).is_marginal())
        .filter(|&t| tree.subtree(t).all(|x| match *tree.node(x) {
            VtreeNode::Leaf { var, .. } => !live.contains(&var.0),
            _ => true,
        }))
        .collect()
}

/// `tree` with the weights `store`.
fn weighted(tree: &Vtree, store: &Weights) -> Arc<Vtree> {
    Arc::new(tree.clone().with_weights(store.clone()).unwrap())
}

// Padded form: the padded sum-out.
/// The weighted value of `clauses` over `tree` weighted by `store`:
/// conjoined one clause at a time, each conjunction summing out every
/// subtree the clauses after it do not touch, nested targets included.
/// Every intermediate result is checked against the weights and, minimized,
/// for canonicity.
fn walk(eng: &Engine, tree: &Vtree, clauses: &[Vec<i32>], store: &Weights) -> Tdd {
    let tree = &weighted(tree, store);
    let mut acc = eng.one(&crate::vtree::Home::unchecked(tree));
    for (k, clause) in clauses.iter().enumerate() {
        let g = eng.clause(&crate::vtree::Home::unchecked(tree), clause.iter().copied()).unwrap();
        let targets = finished(tree, &acc, &clauses[k + 1..]);
        acc = crate::test_helpers::and_marginalizing_under(eng, acc, g, &targets).unwrap();
        if acc.is_zero() {
            return acc;
        }
        for &t in &targets {
            assert!(acc.stored_level(t).is_marginal(), "target {t:?} after clause {k}, {:?}", store.arithmetic());
        }
        acc.weights().unwrap().check_levels(&acc.vtree, &acc.levels[..]).unwrap();
        let mut minimized = acc.clone();
        minimized.minimize().unwrap();
        assert_canonical(&minimized);
    }
    let rest = finished(tree, &acc, &[]);
    crate::test_helpers::marginalize_under(eng, &mut acc, &rest).unwrap();
    acc
}

fn value(eng: &Engine, d: &Tdd) -> crate::diagram::WeightValue {
    eng.weighted_value(d).unwrap().expect("a weighted diagram has a value")
}

// Padded form: the padded sum-out.
fn build_clauses(eng: &Engine, tree: &Arc<Vtree>, clauses: &[Vec<i32>]) -> Tdd {
    let mut d = eng.one(&crate::vtree::Home::unchecked(tree));
    for clause in clauses {
        let c = eng.clause(&crate::vtree::Home::unchecked(tree), clause.iter().copied()).unwrap();
        d = eng.and(d, c).unwrap();
    }
    d
}

fn assert_scaled_matches_exact(
    eng: &Engine,
    tree: &Arc<Vtree>,
    clauses: &[Vec<i32>],
    weights: RationalWeights,
    tolerance: f64,
    zero_tol: f64,
    label: &str,
) {
    let exact = walk(eng, tree, clauses, &Weights::new(weights.clone(), Arithmetic::ExactRational));
    let scaled = walk(eng, tree, clauses, &Weights::new(weights, Arithmetic::ScaledFloat));
    let exact: BigRational = value(eng, &exact).into_rational();
    let got = *value(eng, &scaled).as_scaled().expect("a scaled value");
    let want = ScaledFloat::from_rational(&exact);
    let context = format!("{label}: {got:?} against {want:?}");
    if want.is_zero() {
        assert!(got.to_f64().abs() <= zero_tol, "{context}");
        return;
    }
    let ratio = got.mantissa() / want.mantissa() * f64::powi(2.0, (got.exponent() - want.exponent()) as i32);
    assert!((ratio - 1.0).abs() < tolerance, "{context}");
}

/// The scaled-float walk agrees with the exact one to within the rounding
/// of its operations, on formulas whose subtrees finish at every depth.
#[test]
fn nested_targets_match_the_exact_value() {
    let eng = Engine::new();
    let mut rng = Lcg::new(0x5ca1ed);
    for num_vars in [4u32, 7, 10] {
        for (shape, tree) in vtree_shapes(num_vars) {
            for round in 0..4 {
                let clauses = rand_cnf(&mut rng, num_vars, CnfShape { clauses: num_vars as usize + 2, width: 3 });
                let weights = draw_weights(&mut rng, num_vars, round % 2 == 1);
                let tolerance = if round % 2 == 1 { 1e-9 } else { 1e-13 };
                assert_scaled_matches_exact(
                    &eng,
                    &tree,
                    &clauses,
                    weights,
                    tolerance,
                    1e-9,
                    &format!("{shape}, {num_vars} vars, round {round}"),
                );
            }
        }
    }
}

/// `2^k` as an exact rational.
fn power_of_two(k: i32) -> BigRational {
    let p = BigRational::from_integer(num_bigint::BigInt::from(1) << k.unsigned_abs());
    if k < 0 { p.recip() } else { p }
}

/// Weights hundreds of binades apart spread one level's values beyond an
/// `f64`'s range of any one scale: the columns widen and the walk still
/// agrees with the exact one.
#[test]
fn values_beyond_one_scale_match_the_exact_value() {
    let eng = Engine::new();
    let mut rng = Lcg::new(0xb1de);
    let widened = crate::value::float_col::tests::widenings();
    for num_vars in [6u32, 9] {
        for (shape, tree) in vtree_shapes(num_vars) {
            let clauses = rand_cnf(&mut rng, num_vars, CnfShape { clauses: num_vars as usize + 2, width: 3 });
            let weights = RationalWeights::from_literals(
                &(0..num_vars)
                    .map(|v| LiteralWeights {
                        negative: power_of_two(700 * ((v % 3) as i32 - 1)),
                        positive: power_of_two(-650 * (v % 2) as i32) * rat(3, 1 + v as i64),
                    })
                    .collect::<Vec<_>>(),
            );
            assert_scaled_matches_exact(&eng, &tree, &clauses, weights, 1e-13, 0.0, &format!("{shape}, {num_vars} vars"));
        }
    }
    assert!(crate::value::float_col::tests::widenings() > widened, "no column widened");
}

/// The value `walk` gives with this thread's streamed float levels summed
/// the way `rows` says, as its mantissa's bits and its exponent.
fn walk_bits(eng: &Engine, tree: &Arc<Vtree>, clauses: &[Vec<i32>], store: &Weights, rows: FloatRows) -> (u64, i64) {
    FLOAT_ROWS.with(|m| m.set(rows));
    let d = walk(eng, tree, clauses, store);
    FLOAT_ROWS.with(|m| m.set(FloatRows::Sum));
    let v = *value(eng, &d).as_scaled().expect("a scaled value");
    (v.mantissa().to_bits(), v.exponent())
}

/// A streamed level summed a row at a time, its child rows read as floats
/// or kept, gives the value the cell-at-a-time sums give, bit for bit,
/// compiled with `avx2` where the processor has it and without: positive
/// weights, signed ones (which fold the scaled way), and weights hundreds
/// of binades apart (which check products).
#[test]
fn row_sums_match_the_cell_sums_bit_for_bit() {
    let eng = Engine::new();
    let mut rng = Lcg::new(0x5e1d);
    for num_vars in [5u32, 8, 11] {
        for (shape, tree) in vtree_shapes(num_vars) {
            for round in 0..3 {
                let clauses = rand_cnf(&mut rng, num_vars, CnfShape { clauses: num_vars as usize + 2, width: 3 });
                let weights = if round < 2 {
                    draw_weights(&mut rng, num_vars, round == 1)
                } else {
                    RationalWeights::from_literals(
                        &(0..num_vars)
                            .map(|v| LiteralWeights {
                                negative: power_of_two(500 * ((v % 3) as i32 - 1)),
                                positive: power_of_two(-450 * (v % 2) as i32) * rat(3, 1 + v as i64),
                            })
                            .collect::<Vec<_>>(),
                    )
                };
                let store = Weights::new(weights, Arithmetic::ScaledFloat);
                let want = walk_bits(&eng, &tree, &clauses, &store, FloatRows::Cells);
                for rows in [FloatRows::Sum, FloatRows::Eager] {
                    for base in [false, true] {
                        BASE_ISA.with(|b| b.set(base));
                        let got = walk_bits(&eng, &tree, &clauses, &store, rows);
                        BASE_ISA.with(|b| b.set(false));
                        assert_eq!(got, want, "{shape}, {num_vars} vars, round {round}, {rows:?}, base instructions {base}");
                    }
                }
            }
        }
    }
    assert!(BLOCKS.with(std::cell::Cell::get) > 0, "the walks added no block of f pairs");
    assert!(LANE_BLOCKS.with(std::cell::Cell::get) > 0, "the walks summed no block of rows");
    let [runs, cells] = ROW_READS.with(std::cell::Cell::get);
    assert!(runs > 0 && cells > 0, "child rows read as runs {runs}, a cell at a time {cells}");
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::isa::Avx2::detect().is_some() {
        let short = super::AVX2_SHORT_BLOCKS.with(std::cell::Cell::get);
        let gathered = super::GATHERED_READS.with(std::cell::Cell::get);
        assert!(short > 0 && gathered > 0, "blocks of two or three pairs with avx2 {short}, gathered reads {gathered}");
    }
}

/// [`row_sums_match_the_cell_sums_bit_for_bit`] on two small formulas over
/// five variables, whose rows are summed in blocks laid side by side. Small
/// enough for Miri.
#[test]
fn small_row_sums_match_the_cell_sums_bit_for_bit() {
    let eng = Engine::new();
    let blocks = LANE_BLOCKS.with(std::cell::Cell::get);
    for (seed, shape) in [(0x4_5b1d, 4), (0x1_5b1d, 1)] {
        let mut rng = Lcg::new(seed);
        let (name, tree) = vtree_shapes(5).swap_remove(shape);
        let clauses = rand_cnf(&mut rng, 5, CnfShape { clauses: 7, width: 3 });
        let store = Weights::new(draw_weights(&mut rng, 5, false), Arithmetic::ScaledFloat);
        let want = walk_bits(&eng, &tree, &clauses, &store, FloatRows::Cells);
        for rows in [FloatRows::Sum, FloatRows::Eager] {
            assert_eq!(walk_bits(&eng, &tree, &clauses, &store, rows), want, "{name}, {rows:?}");
        }
    }
    assert!(LANE_BLOCKS.with(std::cell::Cell::get) > blocks, "the walks summed no block of rows");
}

/// A conjunction refused at any reserve, the conversion of its kept columns
/// at the end of the sweep included, leaves the engine able to repeat it.
#[test]
fn every_refused_reserve_leaves_the_walk_repeatable() {
    let eng = Engine::new();
    let num_vars = 8;
    let mut rng = Lcg::new(17);
    let clauses = rand_cnf(&mut rng, num_vars, CnfShape { clauses: 12, width: 3 });
    let store = Weights::new(draw_weights(&mut rng, num_vars, false), Arithmetic::ScaledFloat);
    let tree = weighted(&Vtree::balanced(num_vars), &store);
    let half = clauses.len() / 2;
    let f = build_clauses(&eng, &tree, &clauses[..half]);
    let g = build_clauses(&eng, &tree, &clauses[half..]);
    let targets: Vec<VtreeIdx> = tree.bottomup().filter(|&t| !tree.node(t).is_leaf()).collect();
    let expected = value(&eng, &crate::test_helpers::and_marginalizing_under(&eng, f.clone(), g.clone(), &targets).unwrap());
    let mut refusals = 0;
    for n in 0.. {
        eng.refuse_nth_reserve(n);
        let outcome = crate::test_helpers::and_marginalizing_under(&eng, f.clone(), g.clone(), &targets);
        let fired = !eng.limits().refusal_pending();
        eng.limits().grant_every_reserve();
        match outcome {
            Ok(out) => assert_eq!(value(&eng, &out).as_scaled(), expected.as_scaled(), "granted at {n}"),
            Err(_) => {
                refusals += 1;
                let again = crate::test_helpers::and_marginalizing_under(&eng, f.clone(), g.clone(), &targets).unwrap();
                assert_eq!(value(&eng, &again).as_scaled(), expected.as_scaled(), "repeated after a refusal at {n}");
            }
        }
        if !fired {
            break;
        }
        assert!(n < 10_000, "never past the last reserve");
    }
    assert!(refusals > 3, "only {refusals} refusal points");
}

/// The scaled-float and signed-log arithmetics agree on a conjunction that
/// sums out every level, nested ones included, of every vtree shape.
#[test]
fn full_sum_out_agrees_with_the_signed_log_domain() {
    let eng = Engine::new();
    let mut rng = Lcg::new(99);
    let num_vars = 9;
    for (shape, tree) in vtree_shapes(num_vars) {
        let clauses = rand_cnf(&mut rng, num_vars, CnfShape { clauses: 14, width: 3 });
        let weights = draw_weights(&mut rng, num_vars, false);
        let mut values = Vec::new();
        for arithmetic in [Arithmetic::SignedLog, Arithmetic::ScaledFloat] {
            let tree = weighted(&tree, &Weights::new(weights.clone(), arithmetic));
            let (a, b) = clauses.split_at(clauses.len() / 2);
            let targets: Vec<VtreeIdx> = tree.bottomup().filter(|&t| !tree.node(t).is_leaf()).collect();
            let out = crate::test_helpers::and_marginalizing_under(&eng, 
                build_clauses(&eng, &tree, a),
                build_clauses(&eng, &tree, b),
                &targets,
            ).unwrap();
            let v = value(&eng, &out);
            values.push(match (v.as_log(), v.as_scaled()) {
                (Some(l), _) => (l.log10_abs(), l.sign >= 0),
                (_, Some(s)) => (s.log10_abs(), s.mantissa() >= 0.0),
                _ => unreachable!(),
            });
        }
        assert_eq!(values[0].1, values[1].1, "{shape}: sign");
        assert!(values[0].0 == values[1].0 || (values[0].0 - values[1].0).abs() < 1e-12, "{shape}: {values:?}");
    }
}
