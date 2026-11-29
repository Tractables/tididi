//! A summing sweep built in its spine's order builds what the cone's order
//! builds: the same levels, counts and value, the same work, and the same
//! refusal under an output-node cap.

use super::*;
use crate::Engine;
use crate::limits::LimitConfig;
use crate::test_helpers::{bare_roots, rat, vtree_shapes, Lcg};
use crate::vtree::{VarId, Vtree, VtreeIdx};

/// Conjoin `f` and `g` on a fresh engine under `cap`, summing out
/// `targets`, and the work it took.
fn marginalize(f: &Tdd, g: &Tdd, targets: &[VtreeIdx], cap: Option<u64>) -> (Result<Tdd, OperationError>, u64) {
    let eng = Engine::new();
    let _cap = eng.limits().scope(LimitConfig::none().with_output_node_cap(cap));
    let mark = eng.limits().mark();
    let out = crate::test_helpers::and_marginalizing_under(&eng, f.clone(), g.clone(), targets);
    (out, eng.limits().work_since(mark))
}

fn check(f: &Tdd, g: &Tdd, targets: &[VtreeIdx], what: &str) {
    let (oracle, work) = marginalize(f, g, targets, None);
    let oracle = oracle.unwrap();
    let (out, out_work) = spine_on(|| marginalize(f, g, targets, None));
    let out = out.unwrap();
    assert_eq!(format!("{:?}", out.levels), format!("{:?}", oracle.levels), "{what}: other levels");
    assert_eq!(out.model_count(), oracle.model_count(), "{what}: another count");
    assert_eq!(
        format!("{:?}", out.weighted_value().unwrap()),
        format!("{:?}", oracle.weighted_value().unwrap()),
        "{what}: another value"
    );
    assert_eq!(out_work, work, "{what}: other work");
    let nodes: u64 = oracle.levels.iter().map(|l| l.slot_count() as u64).sum();
    for cap in [nodes / 2, nodes.saturating_sub(1)] {
        let (oracle, _) = marginalize(f, g, targets, Some(cap));
        let (out, _) = spine_on(|| marginalize(f, g, targets, Some(cap)));
        assert_eq!(
            out.map(|t| format!("{:?}", t.levels)),
            oracle.map(|t| format!("{:?}", t.levels)),
            "{what}: another outcome under a cap of {cap} nodes"
        );
    }
}

/// Dense random functions over 10 and 12 variables on every vtree shape,
/// unweighted and weighted, summing out every internal level but the root,
/// every internal level, or a random set.
#[test]
fn a_sweep_in_its_spines_order_builds_what_the_cones_order_builds() {
    use crate::diagram::{Arithmetic, LiteralWeights, RationalWeights, Weights};
    let mut rng = Lcg::new(0x5b1e_7a03);
    let [before, _] = spines();
    let mut cases = 0usize;
    for (n, one_ins) in [(10u32, &[2, 3][..]), (12, &[2, 5])] {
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
                let some: Vec<VtreeIdx> = internal.iter().copied().filter(|_| rng.coin()).collect();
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
                    check(&f, &g, targets, &format!("{what}, summing out {targets_name}"));
                    for arithmetic in [Arithmetic::ExactRational, Arithmetic::SignedLog] {
                        let (wf, wg) = weighted(arithmetic);
                        check(&wf, &wg, targets, &format!("{what}, weighted {arithmetic:?}, summing out {targets_name}"));
                    }
                    cases += 3;
                }
            }
        }
    }
    let [after, _] = spines();
    assert!(after - before > cases as u64 / 4, "expected spines on most sweeps, got {} over {cases} cases", after - before);
}
