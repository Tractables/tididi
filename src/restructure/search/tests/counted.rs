//! Rotations of diagrams whose count levels hold coefficients
//! (forced on with `vtree::tests::counted_home::force_counted`): a probe writes only the two levels it
//! rebuilds as copies, and a declined probe puts their coefficients back.

use std::sync::Arc;

use crate::diagram::{ChildPair, PairCount, Tdd};
use crate::reduce::ReductionPlan;
use crate::reduce::tests::count_column::{SCALE, expanded_levels, scale_pair_counts};
use crate::restructure::search::{MinimizePairs, RotationMove, RotationSearchConfig};
use crate::test_helpers::{CnfShape, Lcg, brute_force_count, compile_clauses_on, rand_cnf};
use crate::vtree::{Home, RotationKind, Vtree, VtreeIdx};
use crate::Engine;

fn engine(column: bool) -> Engine {
    crate::vtree::tests::counted_home::force_counted(column);
    Engine::new()
}

/// Every structural level's pairs with their coefficients, node by node.
fn counted_pairs(f: &Tdd) -> Vec<Vec<Vec<(ChildPair, PairCount)>>> {
    f.levels
        .iter()
        .map(|l| match l.is_marginal() {
            true => Vec::new(),
            false => (0..l.nodes().len()).map(|i| l.counted_pairs_of_idx(i).collect()).collect(),
        })
        .collect()
}

// Padded form: the padded sum-out.
/// Random formulas with some variables summed out and every coefficient
/// multiplied by [`SCALE`] (copies without the column), then rotated at
/// every pivot both ways, each probe declined and then kept or declined at
/// random, then searched by [`Engine::rotation_search`] and clustered by
/// [`Engine::rotate_marginal_cluster`]: the counts with the column and
/// without it agree with each other and with enumeration; a declined probe
/// leaves every level as it was, coefficients included; a probe writes at
/// most its two levels as copies.
#[test]
fn rotations_of_counted_diagrams_keep_their_counts() {
    let mut counted_probes = 0;
    for seed in 0..40u64 {
        let mut rng = Lcg::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0BAD_5EED);
        let n = 6 + rng.below(6) as u32;
        let vtree = Home::unchecked(&Arc::new(Vtree::random(n, seed)));
        let clauses = rand_cnf(&mut rng, n, CnfShape { clauses: 3 + n as usize, width: 3 });
        let summed: Vec<bool> = (0..n).map(|_| rng.below(3) == 0).collect();
        let pivots: Vec<VtreeIdx> = (0..vtree.num_nodes() as u32).map(VtreeIdx).filter(|&v| !vtree.node(v).is_leaf()).collect();
        let keeps: Vec<bool> = (0..2 * pivots.len()).map(|_| rng.coin()).collect();
        let mut seen = Vec::new();
        for column in [false, true] {
            let eng = engine(column);
            let mut f = compile_clauses_on(&eng, &vtree, &clauses);
            eng.marginalize(&mut f, |v| summed[v.0 as usize - 1]).unwrap();
            eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
            assert_eq!(eng.model_count(&f).unwrap(), brute_force_count(n, &clauses).into(), "seed {seed}");
            scale_pair_counts(&mut f, eng.limits(), SCALE).unwrap();
            if !column {
                f.expand_pair_counts(eng.limits()).unwrap();
            }
            let mut counts = vec![eng.model_count(&f).unwrap()];
            let moves = pivots.iter().flat_map(|&pivot| [RotationKind::Left, RotationKind::Right].map(|kind| RotationMove { pivot, kind }));
            for (mv, &keep) in moves.zip(&keeps) {
                let at = format!("seed {seed}, column {column}, {mv:?}");
                let before = counted_pairs(&f);
                counted_probes += usize::from(column && f.has_pair_counts());
                let expanded = expanded_levels();
                assert!(!f.rotate_if(&[mv], usize::MAX, |_| false).unwrap(), "{at}");
                assert!(expanded_levels() - expanded <= 2, "{at}: a probe wrote more than its two levels as copies");
                assert!(counted_pairs(&f) == before, "{at}: a declined probe changed a level");
                f.rotate_if(&[mv], usize::MAX, |_| keep).unwrap();
                counts.push(eng.model_count(&f).unwrap());
            }
            let config = RotationSearchConfig { max_sweeps: Some(2), ..RotationSearchConfig::default() };
            eng.rotation_search(&mut f, &mut MinimizePairs, &config).unwrap();
            counts.push(eng.model_count(&f).unwrap());
            let (root, mut tried) = (f.vtree().root(), Vec::new());
            eng.rotate_marginal_cluster(&mut f, root, 8, &mut tried).unwrap();
            counts.push(eng.model_count(&f).unwrap());
            seen.push(counts);
        }
        assert!(seen[0].iter().all(|c| *c == seen[0][0]), "seed {seed}: a rotation changed the count: {:?}", seen[0]);
        assert_eq!(seen[0], seen[1], "seed {seed}: the column changed a count");
    }
    assert!(counted_probes > 0, "no probe met a level with coefficients");
}

/// A level's nodes, each as its sorted pairs read by the public reader, a
/// pair of coefficient `k` written `k` times; the nodes sorted.
fn public_pairs(level: &crate::diagram::TddLevel) -> Vec<Vec<ChildPair>> {
    let mut nodes: Vec<Vec<ChildPair>> = (0..level.nodes().len())
        .map(|i| {
            let mut pairs: Vec<ChildPair> =
                level.node_pairs(i).flat_map(|(p, k)| std::iter::repeat_n(p, k.to_u128().unwrap() as usize)).collect();
            pairs.sort_unstable();
            pairs
        })
        .collect();
    nodes.sort_unstable();
    nodes
}

/// A `rotate_if` closure reads the levels its probe shows through the public
/// pair reader: on a diagram whose count levels hold coefficients, before
/// and after every move, they read as on the diagram's expansion.
#[test]
fn a_probe_shows_a_counted_diagram_as_its_expansion() {
    let mut repeated = 0;
    for seed in 0..40u64 {
        let mut rng = Lcg::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0BAD_5EED);
        let n = 6 + rng.below(6) as u32;
        // A rotation refuses a diagram with regions, so the summed levels
        // stay padded on a plain root.
        let vtree = Home::unchecked(&Arc::new(Vtree::random(n, seed)));
        let clauses = rand_cnf(&mut rng, n, CnfShape { clauses: 3 + n as usize, width: 3 });
        let summed: Vec<bool> = (0..n).map(|_| rng.below(3) == 0).collect();
        let pivots: Vec<VtreeIdx> = (0..vtree.num_nodes() as u32).map(VtreeIdx).filter(|&v| !vtree.node(v).is_leaf()).collect();
        let eng = engine(true);
        let mut f = compile_clauses_on(&eng, &vtree, &clauses);
        eng.marginalize(&mut f, |v| summed[v.0 as usize - 1]).unwrap();
        eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
        scale_pair_counts(&mut f, eng.limits(), SCALE).unwrap();
        let mut plain = f.clone();
        plain.expand_pair_counts(eng.limits()).unwrap();
        for &pivot in &pivots {
            for kind in [RotationKind::Left, RotationKind::Right] {
                let mv = RotationMove { pivot, kind };
                let read = |t: &mut Tdd| {
                    let mut seen = Vec::new();
                    t.rotate_if(&[mv], usize::MAX, |probe| {
                        for &level in probe.changed() {
                            seen.push((public_pairs(probe.before(level).unwrap()), public_pairs(probe.after(level).unwrap())));
                        }
                        false
                    })
                    .unwrap();
                    seen
                };
                let shown = read(&mut f);
                assert_eq!(shown, read(&mut plain), "seed {seed}, {mv:?}");
                repeated += usize::from(shown.iter().any(|(before, _)| before.iter().any(|node| node.windows(2).any(|w| w[0] == w[1]))));
            }
        }
    }
    assert!(repeated > 20, "{repeated} probes showed a repeated pair");
}
