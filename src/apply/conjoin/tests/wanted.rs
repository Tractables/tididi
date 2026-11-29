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
