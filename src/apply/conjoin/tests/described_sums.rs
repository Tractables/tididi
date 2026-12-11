//! Summed levels taken off the description of their pairs checked against
//! the row loop's cells: the same values bit for bit, the same diagram,
//! the same work, and the same stops. The operands are the affine
//! functions of the implicit route's tests, over disjoint classes of
//! variables, so that their products' levels are complete and described;
//! conditioned and contradictory ones leave child grids with dead cells,
//! which the row loop sums.

use super::implicit::{affine_function, shuffled_function};
use super::*;
use super::{DESCRIBED_SUMS, FLOAT_ROWS, FloatRows, STORED_SUMS};
use crate::diagram::{Arithmetic, LiteralWeights, RationalWeights, Weights};
use crate::limits::{LimitConfig, StopAt, StopRules};
use crate::test_helpers::{Lcg, rat, with_floor};
use crate::vtree::{VarId, Vtree, VtreeIdx};
use num_rational::BigRational;

/// Literal weights for `num_vars` variables: random positive ones, or,
/// with `wide`, weights hundreds of binades apart, whose columns the
/// sums read scaled.
fn weights(rng: &mut Lcg, num_vars: u32, wide: bool) -> RationalWeights {
    let power = |k: i32| {
        let p = BigRational::from_integer(num_bigint::BigInt::from(1) << k.unsigned_abs());
        if k < 0 { p.recip() } else { p }
    };
    RationalWeights::from_literals(
        &(0..num_vars)
            .map(|v| match wide {
                false => LiteralWeights {
                    negative: rat(1 + rng.below(9) as i64, 1 + rng.below(9) as i64),
                    positive: rat(1 + rng.below(9) as i64, 1 + rng.below(9) as i64),
                },
                true => LiteralWeights {
                    negative: power(600 * ((v % 3) as i32 - 1)),
                    positive: power(-550 * (v % 2) as i32) * rat(3, 1 + v as i64),
                },
            })
            .collect::<Vec<_>>(),
    )
}

/// The internal vtree nodes of height at most `h`, bottom up: every
/// subtree of that height, summed out.
fn targets_up_to(vtree: &Vtree, h: usize) -> Vec<VtreeIdx> {
    let mut height = vec![0usize; vtree.num_nodes()];
    let mut out = Vec::new();
    for t in vtree.bottomup() {
        if vtree.node(t).is_leaf() {
            continue;
        }
        let (l, r) = vtree.children(t);
        height[t.idx()] = 1 + height[l.idx()].max(height[r.idx()]);
        if height[t.idx()] <= h {
            out.push(t);
        }
    }
    out
}

/// `parts` conjoined as `p0 ∧ p1`, or `(p0 ∧ p1) ∧ (p2 ∧ p3)` for four,
/// the last conjunction summing out `targets`, on a fresh engine under
/// `rules`, with the streamed float levels summed as `rows` says: the
/// result and the work it took.
fn sum(
    parts: &[Tdd],
    targets: &[VtreeIdx],
    rows: FloatRows,
    rules: StopRules,
) -> (Result<Tdd, OperationError>, u64) {
    sum_under(parts, targets, rows, LimitConfig::none().with_stop_rules(rules))
}

/// [`sum`] under `config`.
fn sum_under(
    parts: &[Tdd],
    targets: &[VtreeIdx],
    rows: FloatRows,
    config: LimitConfig,
) -> (Result<Tdd, OperationError>, u64) {
    let eng = Engine::new();
    FLOAT_ROWS.with(|m| m.set(rows));
    let out = {
        let _scope = eng.limits().scope(config);
        match parts {
            [a, b] => crate::test_helpers::and_marginalizing_under(&eng, a, b, targets),
            [a, b, c, d] => eng
                .and(a, b)
                .and_then(|l| Ok((l, eng.and(c, d)?)))
                .and_then(|(l, r)| crate::test_helpers::and_marginalizing_under(&eng, l, r, targets)),
            _ => unreachable!("two or four parts"),
        }
    };
    FLOAT_ROWS.with(|m| m.set(FloatRows::Sum));
    (out, eng.limits().work_units())
}

/// The bits of a weight value, as the scaled-float arithmetic holds it.
fn bits(v: &crate::diagram::WeightValue) -> (u64, i64) {
    let s = v.as_scaled().expect("a scaled value");
    (s.mantissa().to_bits(), s.exponent())
}

/// Require `out` to be `oracle`: the same root, the same nodes and pairs
/// on every structural level, and the same slots and values, bit for bit,
/// on every summed one.
fn same_sums(out: &Tdd, oracle: &Tdd) {
    assert_eq!(out.output, oracle.output, "another root");
    assert!(out.weights().is_some() && oracle.weights().is_some());
    let (mut a_buf, mut b_buf) = (Vec::new(), Vec::new());
    for (t, (a, b)) in out.levels.iter().zip(&oracle.levels).enumerate() {
        assert_eq!(a.is_marginal(), b.is_marginal(), "level {t}");
        assert_eq!(
            a.slot_count(),
            b.slot_count(),
            "level {t} holds other slots"
        );
        let values = |l: &crate::diagram::TddLevel| l.weight_values().map(|vs| vs.iter().map(bits).collect::<Vec<_>>());
        assert_eq!(values(a), values(b), "level {t} holds other values");
        if !a.is_marginal() {
            for i in 0..a.nodes().len() {
                assert_eq!(
                    a.pairs_read(i, &mut a_buf),
                    b.pairs_read(i, &mut b_buf),
                    "level {t}, node {i}"
                );
            }
        }
    }
}

/// Sum out `targets` of `parts`' conjunction both ways and require the same
/// result and the same work; then, under a stop at each work bound up to
/// what it took, the same stop at the same work.
fn same_both_ways(parts: &[Tdd], targets: &[VtreeIdx]) {
    let none = StopRules {
        unconditional: None,
        after_pairs: None,
    };
    let (oracle, oracle_work) = sum(parts, targets, FloatRows::Cells, none);
    let (out, work) = sum(parts, targets, FloatRows::Sum, none);
    same_sums(&out.unwrap(), &oracle.unwrap());
    assert_eq!(
        work, oracle_work,
        "the sums off the description did other work"
    );
    let mut bound = 1u64;
    while bound <= oracle_work + 1 {
        let rules = StopRules {
            unconditional: Some(StopAt::WorkUnits(bound)),
            after_pairs: None,
        };
        let (oracle, oracle_work) = sum(parts, targets, FloatRows::Cells, rules);
        let (stopped, work) = sum(parts, targets, FloatRows::Sum, rules);
        assert_eq!(
            stopped.is_ok(),
            oracle.is_ok(),
            "a stop at {bound} units fell differently"
        );
        assert_eq!(
            work, oracle_work,
            "a stop at {bound} units fell at other work"
        );
        if let (Ok(a), Ok(b)) = (&stopped, &oracle) {
            same_sums(a, b);
        }
        bound = bound * 2 + 1;
    }
}

// Padded form: the padded sum-out.
/// The affine functions of `m` classes on a balanced vtree of `n`
/// variables, weighted, each conditioned on the variables `given` names.
fn parts(
    n: u32,
    m: u32,
    wide: bool,
    given: &[(u32, bool)],
    rng: &mut Lcg,
) -> (Arc<Vtree>, Vec<Tdd>) {
    let weights = Weights::new(weights(rng, n, wide), Arithmetic::ScaledFloat);
    let vtree = Arc::new(Vtree::balanced(n).with_weights(weights).unwrap());
    crate::vtree::Home::unchecked(&vtree);
    let eng = Engine::new();
    let parts = (0..m)
        .map(|j| {
            let mut f = affine_function(&eng, &crate::vtree::Home::unchecked(&vtree), m, j, rng);
            for &(v, value) in given {
                f = eng.condition_var(f, VarId(v), value).unwrap();
            }
            f
        })
        .collect();
    (vtree, parts)
}

/// Every height of subtree summed out of the product of two tables or of
/// two products of two, up to the whole product, whose root is one cell.
fn sums_at_every_height(n: u32, m: u32, wide: bool, given: usize, seed: u64) {
    let mut rng = Lcg::new(seed);
    let given: Vec<(u32, bool)> = (0..given)
        .map(|_| (1 + rng.below(u64::from(n)) as u32, rng.below(2) == 1))
        .collect();
    let (vtree, parts) = parts(n, m, wide, &given, &mut rng);
    let depth = n.ilog2() as usize + 1;
    for h in 1..=depth {
        same_both_ways(&parts, &targets_up_to(&vtree, h));
    }
}

fn assert_described_sums_advance(msg: &str, f: impl FnOnce()) {
    let before = DESCRIBED_SUMS.with(std::cell::Cell::get);
    f();
    assert!(DESCRIBED_SUMS.with(std::cell::Cell::get) > before, "{msg}");
}

/// An `f` operand whose tables are written in a random order, which leaves
/// its levels stored, against a `g` of another class whose levels are
/// described: the summed levels over them are summed off `f`'s pairs and
/// `g`'s description, as the row loop sums them. The operands are taken in
/// both orders.
#[test]
fn stored_levels_against_described_ones_match_the_cells() {
    let run = |n: u32, seed: u64| {
        let mut rng = Lcg::new(seed);
        let weights = Weights::new(weights(&mut rng, n, false), Arithmetic::ScaledFloat);
        let vtree = Arc::new(Vtree::balanced(n).with_weights(weights).unwrap());
        let home = crate::vtree::Home::unchecked(&vtree);
        let eng = Engine::new();
        let f = shuffled_function(&eng, &home, 2, 0, &mut rng);
        let g = affine_function(&eng, &home, 2, 1, &mut rng);
        let depth = n.ilog2() as usize + 1;
        for h in 1..=depth {
            same_both_ways(&[f.clone(), g.clone()], &targets_up_to(&vtree, h));
            same_both_ways(&[g.clone(), f.clone()], &targets_up_to(&vtree, h));
        }
    };
    let before = STORED_SUMS.with(std::cell::Cell::get);
    run(128, 0x5d_0042);
    with_floor(2, || run(16, 0x5d_0043));
    assert!(
        STORED_SUMS.with(std::cell::Cell::get) > before,
        "no level was summed off a stored f level"
    );
}

/// Complete levels, their child grids every cell's slot in cell order: the
/// products of two tables and of two products of two, at the floor and
/// below it, where small levels are described too and the root's one cell
/// is summed off its description.
#[test]
fn complete_levels_match_the_cells() {
    assert_described_sums_advance("no level was summed off its description", || {
        sums_at_every_height(16, 2, false, 0, 0x5d_0001);
        sums_at_every_height(32, 2, false, 0, 0x5d_0002);
        sums_at_every_height(32, 4, false, 0, 0x5d_0003);
    });
    assert_described_sums_advance("no small level was summed off its description", || {
        with_floor(2, || {
            sums_at_every_height(8, 2, false, 0, 0x5d_0004);
            sums_at_every_height(16, 4, false, 0, 0x5d_0005);
        });
    });
}

/// A child grid is marked complete exactly where it holds every cell's
/// index (`Products::debug_assert_order`, at every level that reads its
/// child grids): structural and summed children in cell order, and
/// children with dead cells, from conditioned operands and a contradiction.
#[cfg(debug_assertions)]
#[test]
fn completeness_matches_the_child_grids() {
    let before = super::ORDER_CHECKS.with(std::cell::Cell::get);
    sums_at_every_height(16, 2, false, 0, 0x5d_0031);
    sums_at_every_height(16, 4, false, 0, 0x5d_0032);
    with_floor(2, || sums_at_every_height(16, 2, false, 1, 0x5d_0033));
    let mut rng = Lcg::new(0x5d_0034);
    let (_, parts) = parts(16, 2, false, &[], &mut rng);
    let eng = Engine::new();
    let no = eng.negate(&parts[0]).unwrap();
    eng.and(&parts[0], &parts[1]).unwrap();
    eng.and(&parts[0], &no).unwrap();
    let after = super::ORDER_CHECKS.with(std::cell::Cell::get);
    for (k, what) in ["complete structural", "complete summed", "incomplete"].iter().enumerate() {
        assert!(after[k] > before[k], "no {what} child grid was checked");
    }
}

/// Weights hundreds of binades apart: columns the plain products do not
/// cover are summed by the row loop, the others off their descriptions.
#[test]
fn wide_weights_match_the_cells() {
    sums_at_every_height(16, 2, true, 0, 0x5d_0011);
    sums_at_every_height(32, 4, true, 0, 0x5d_0012);
}

/// Conditioned operands, whose products the condition renumbers, and a
/// contradiction, every cell of whose product is empty: child grids with
/// dead cells, or levels no longer described, are summed by the row loop.
#[test]
fn conditioned_and_empty_products_match_the_cells() {
    with_floor(2, || {
        sums_at_every_height(16, 2, false, 1, 0x5d_0021);
        sums_at_every_height(32, 4, false, 2, 0x5d_0022);
    });
    let mut rng = Lcg::new(0x5d_0023);
    let (vtree, mut parts) = parts(16, 2, false, &[], &mut rng);
    let eng = Engine::new();
    parts[1] = eng.negate(&parts[0]).unwrap();
    for h in 1..=5 {
        same_both_ways(&parts, &targets_up_to(&vtree, h));
    }
}

// Padded form: the padded sum-out.
/// The two operands of [`carried_marginal_children_match_the_cells`] on a
/// balanced vtree of `n` variables, under uniform weights, whose summed
/// values repeat: the product of three affine functions with the subtrees
/// of height at most 3 below the left child of every node of height 4
/// summed out, minimized, and a fourth affine function with those
/// subtrees' variables quantified away. Returns the vtree, the operands
/// and the nodes of height 4.
fn carried_operands(n: u32, seed: u64) -> (Arc<Vtree>, Tdd, Tdd, Vec<VtreeIdx>) {
    let mut rng = Lcg::new(seed);
    let half = LiteralWeights {
        negative: rat(1, 2),
        positive: rat(1, 2),
    };
    let uniform = RationalWeights::from_literals(&vec![half; n as usize]);
    let weights = Weights::new(uniform, Arithmetic::ScaledFloat);
    let vtree = Arc::new(Vtree::balanced(n).with_weights(weights).unwrap());
    crate::vtree::Home::unchecked(&vtree);
    let eng = Engine::new();
    let factors: Vec<Tdd> = (0..4)
        .map(|j| affine_function(&eng, &crate::vtree::Home::unchecked(&vtree), 4, j, &mut rng))
        .collect();
    let f02 = eng.and(&factors[0], &factors[2]).unwrap();
    let f1 = factors[1].clone();
    let h3 = targets_up_to(&vtree, 3);
    let h4: Vec<VtreeIdx> = targets_up_to(&vtree, 4)
        .into_iter()
        .filter(|t| !h3.contains(t))
        .collect();
    let (mut low, mut low_vars) = (Vec::new(), Vec::new());
    for &p in &h4 {
        let l = vtree.children(p).0;
        let (ll, lr) = vtree.children(l);
        let (lll, llr) = vtree.children(ll);
        let (lrl, lrr) = vtree.children(lr);
        for u in [lll, llr, lrl, lrr] {
            let (a, b) = vtree.children(u);
            low_vars.extend([vtree.leaf_var(a), vtree.leaf_var(b)]);
        }
        low.extend([lll, llr, lrl, lrr, ll, lr, l]);
    }
    let third = eng.exists_vars(factors[3].clone(), &low_vars).unwrap();
    let mut partial = crate::test_helpers::and_marginalizing_under(&eng, &f02, &f1, &low).unwrap();
    partial.minimize().unwrap();
    (vtree, partial, third, h4)
}

/// Marginalization in two steps: a first conjunction sums out low subtrees
/// and is minimized, which keeps its multi-pair levels over the summed
/// children described although equal weights repeat their values; a second
/// conjunction sums out higher levels over those children, carried or
/// summed in it, off their descriptions, as the row loop sums them. The
/// conjunction of the two operands with nothing summed holds the value the
/// stored levels give.
#[test]
fn carried_marginal_children_match_the_cells() {
    let run = |n: u32, seed: u64| {
        let (vtree, partial, third, h4) = carried_operands(n, seed);
        crate::test_helpers::assert_marginal_canonical(&partial);
        for &p in &h4 {
            assert!(
                partial.levels[p.idx()].implicit().is_some(),
                "minimizing a summed child stored its parent at level {}",
                p.idx()
            );
        }
        let value = |a: &Tdd, b: &Tdd| {
            let eng = Engine::new();
            let mut both = eng.and(a, b).unwrap();
            crate::test_helpers::assert_canonical(&both);
            let value = eng.weighted_value(&both).unwrap().unwrap();
            eng.minimize(&mut both).unwrap();
            crate::test_helpers::assert_marginal_canonical(&both);
            value.as_scaled().expect("a scaled value").to_f64()
        };
        let described = value(&partial, &third);
        let stored = crate::test_helpers::stored_levels(|| {
            let (_, partial, third, _) = carried_operands(n, seed);
            value(&partial, &third)
        });
        assert!(
            (described - stored).abs() <= 1e-12 * stored.abs(),
            "described {described} against stored {stored}"
        );
        let depth = n.ilog2() as usize + 1;
        for h in 4..=depth {
            let high = targets_up_to(&vtree, h);
            same_both_ways(&[partial.clone(), third.clone()], &high);
            same_both_ways(&[third.clone(), partial.clone()], &high);
        }
    };
    assert_described_sums_advance(
        "no level over carried summed children was summed off its description",
        || {
            run(32, 0x5d_0030);
            with_floor(2, || run(32, 0x5d_0031));
        },
    );
}

/// The internal nodes of the subtrees under the left child of every node
/// of height `k`, the left child included.
fn left_subtrees(vtree: &Vtree, k: usize) -> Vec<VtreeIdx> {
    let lower = targets_up_to(vtree, k - 1);
    let mut out = Vec::new();
    for p in targets_up_to(vtree, k).into_iter().filter(|t| !lower.contains(t)) {
        let l = vtree.children(p).0;
        out.extend(lower.iter().copied().filter(|&t| t == l || vtree.subtree(l).any(|u| u == t)));
    }
    out
}

/// Two products of two affine functions of four classes on a balanced
/// vtree of `n` variables, with the subtree under the left child of every
/// node of height 4 summed out: the levels of height 4 have one summed
/// child, and the sparse-marginal route is chosen for them on every level
/// big enough for a sparse route, which the marginal-child route takes.
fn one_summed_child(n: u32, seed: u64) -> (Tdd, Tdd, Vec<VtreeIdx>) {
    let mut rng = Lcg::new(seed);
    let (vtree, qs) = parts(n, 4, false, &[], &mut rng);
    let eng = Engine::new();
    let a = eng.and(&qs[0], &qs[1]).unwrap();
    let b = eng.and(&qs[2], &qs[3]).unwrap();
    (a, b, left_subtrees(&vtree, 4))
}

/// A level the marginal-child route takes from the sparse-marginal route
/// meters the pairs it holds, as that route does: the least pair floor the
/// conjunction finishes under is the one it has with the sparse-marginal
/// route kept.
#[test]
fn levels_taken_from_the_sparse_marginal_route_meter_as_that_route() {
    use crate::limits::SparseRoute;
    let (a, b, targets) = one_summed_child(32, 0x5d_0030);
    let run = |floor: Option<u64>| {
        let eng = Engine::new();
        let rules = StopRules {
            unconditional: None,
            after_pairs: floor.map(|f| (f, StopAt::WorkUnits(0))),
        };
        let _scope = eng.limits().scope(
            LimitConfig::none()
                .with_sparse_route(SparseRoute { sparsity: 1, min_grid: 0 })
                .with_stop_rules(rules),
        );
        crate::test_helpers::and_marginalizing_under(&eng, &a, &b, &targets).ok().map(|out| {
            let value = eng.weighted_value(&out).unwrap().unwrap();
            value.as_scaled().expect("a scaled value").to_f64()
        })
    };
    let (_, taken) = routes_taken(|| run(None));
    let (_, kept) = grid_lookups(|| routes_taken(|| run(None)));
    assert!(
        taken.iter().zip(&kept).any(|((_, on), (_, off))| {
            *on == Route::MarginalChild && *off == Route::SparseMarg
        }),
        "no level was taken from the sparse-marginal route"
    );
    let least = || {
        let (mut lo, mut hi) = (1u64, 1 << 40);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if run(Some(mid)).is_some() { hi = mid } else { lo = mid + 1 }
        }
        lo
    };
    let floor = least();
    assert_eq!(floor, grid_lookups(least), "the sparse-marginal route kept");
}

/// The summed conjunctions of the described-sum tables, on the row loop
/// and off the description, the grid arena bumping, give what they give
/// where every complete level
/// keeps its grid and is read from it, with the same work; and some level
/// dropped its grid, and some row loop wrote none.
#[test]
fn ungridded_complete_levels_sum_as_kept_grids() {
    let bumping = || LimitConfig::none().with_sparse_route(crate::limits::SparseRoute::new(64, 0));
    let (before, one_row) = (super::ungridded_census(), super::one_row_census());
    for (n, m, seed) in [(8, 2, 0x9e1), (8, 4, 0x9e2), (16, 2, 0x9e3)] {
        let mut rng = Lcg::new(seed);
        let (vtree, parts) = parts(n, m, false, &[], &mut rng);
        let depth = n.ilog2() as usize + 1;
        for h in 1..=depth {
            let targets = targets_up_to(&vtree, h);
            for rows in [FloatRows::Cells, FloatRows::Sum] {
                let (oracle, oracle_work) = super::complete_grids(|| sum_under(&parts, &targets, rows, bumping()));
                let (out, work) = sum_under(&parts, &targets, rows, bumping());
                same_sums(&out.unwrap(), &oracle.unwrap());
                assert_eq!(work, oracle_work, "{n} variables, height {h}: other work");
            }
        }
    }
    assert!(super::ungridded_census() > before, "no complete level dropped its grid");
    assert!(super::one_row_census() > one_row, "no summed level was built in one grid row");
}

/// The same tables summed as model counts and as exact weighted counts,
/// the grid arena bumping, give what they give where every complete level
/// keeps its grid and is read from it, with the same work; and some summed
/// level was built in one grid row.
#[test]
fn one_row_levels_count_as_kept_grids() {
    let bumping = || LimitConfig::none().with_sparse_route(crate::limits::SparseRoute::new(64, 0));
    let before = super::one_row_census();
    for (n, m, seed) in [(8, 2, 0x9e4), (8, 4, 0x9e5), (16, 2, 0x9e6)] {
        for weighted in [false, true] {
            let mut rng = Lcg::new(seed);
            let mut vtree = Vtree::balanced(n);
            if weighted {
                let weights = Weights::new(weights(&mut rng, n, false), Arithmetic::ExactRational);
                vtree = vtree.with_weights(weights).unwrap();
            }
            let vtree = Arc::new(vtree);
            let home = crate::vtree::Home::unchecked(&vtree);
            let eng = Engine::new();
            let parts: Vec<Tdd> = (0..m).map(|j| affine_function(&eng, &home, m, j, &mut rng)).collect();
            for h in 1..=n.ilog2() as usize + 1 {
                let targets = targets_up_to(&vtree, h);
                let (oracle, oracle_work) = super::complete_grids(|| sum_under(&parts, &targets, FloatRows::Sum, bumping()));
                let (out, work) = sum_under(&parts, &targets, FloatRows::Sum, bumping());
                let (out, oracle) = (out.unwrap(), oracle.unwrap());
                let what = format!("{n} variables, {m} parts, weighted {weighted}, height {h}");
                assert!(out.same_levels(&oracle), "{what}: other levels");
                for (t, (a, b)) in out.levels.iter().zip(&oracle.levels).enumerate() {
                    assert_eq!(a.slot_count(), b.slot_count(), "{what}, level {t}");
                    assert_eq!(a.marginal_counts(), b.marginal_counts(), "{what}, level {t}");
                    assert_eq!(format!("{:?}", a.weight_values()), format!("{:?}", b.weight_values()), "{what}, level {t}");
                }
                assert_eq!(work, oracle_work, "{what}: other work");
            }
        }
    }
    assert!(super::one_row_census() > before, "no summed level was built in one grid row");
}
