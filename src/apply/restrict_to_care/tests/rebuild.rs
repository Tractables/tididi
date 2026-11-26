use crate::vtree::Home;

use super::*;
use crate::apply::restrict_to_care::pairs::PairMarks;
use crate::diagram::{NEG_LEAF_IDX, POS_LEAF_IDX, TddNodeId};
use crate::limits::{LimitConfig, StopAt, StopRules};
use crate::test_helpers::{assert_canonical, assert_same_shape};
use crate::vtree::Vtree;

/// Keep every node and pair of a fixture.
fn all_live(eng: &Engine, f: &Tdd) -> Marking {
    mark_pairs_where(eng, f, |_, _, _| true)
}

fn mark_pairs_where(
    eng: &Engine,
    f: &Tdd,
    mut keep_pair: impl FnMut(VtreeIdx, usize, crate::diagram::ChildPair) -> bool,
) -> Marking {
    let mut pair_alive = PairMarks::new(eng, f).unwrap();
    for (t, _, _) in f.vtree.internal_bottomup() {
        let level = &f.levels[t.idx()];
        if level.is_marginal() {
            continue;
        }
        for j in 0..level.nodes().len() {
            let count = level.pair_count_at(j);
            for (k, p) in level.pairs_iter_of_idx(j).enumerate() {
                if keep_pair(t, j, p) {
                    pair_alive
                        .mark_many(eng, t, NodeIdx(j as u32), count, [k as u32])
                        .unwrap();
                }
            }
        }
    }
    let rows = |x: bool| f.levels.iter().map(|l| vec![x; l.nodes().len()]).collect();
    Marking {
        alive: rows(true),
        keep: rows(false),
        pair_alive,
    }
}

/// Keep every node and every pair except the output node's pairs.
fn all_live_but_the_output_pairs(eng: &Engine, f: &Tdd) -> Marking {
    mark_pairs_where(eng, f, |v, j, _| {
        (v, j) != (f.output.vtree, f.output.local.idx())
    })
}

#[test]
fn marks_that_kill_nothing_leave_the_operand_as_it_is() {
    let tree = Home::new(Vtree::linear(8192));
    let f = Tdd::one(&tree);
    assert_canonical(&f);
    let result = all_live(&Engine::new(), &f).rebuild(&Engine::new(), f.clone()).unwrap();
    assert_same_shape(&result, &f, "nothing dead");
    assert_canonical(&result);
    assert_eq!(
        result.model_count().unwrap(),
        num_bigint::BigUint::from(1u32) << 8192
    );
}

/// Killing the node for `x1 ∧ x2` under `(x1 ∧ x2) ∨ (x3 ∧ x4)` drops the root
/// pair naming it, in place, so the rest of the diagram keeps its indices.
#[test]
fn a_dead_node_takes_the_pairs_naming_it_and_nothing_else() {
    let tree = Home::new(Vtree::balanced(4));
    let eng = Engine::new();
    let f = eng
        .or(
            Tdd::cube(&tree, [1, 2]).unwrap(),
            Tdd::cube(&tree, [3, 4]).unwrap(),
        )
        .unwrap();
    assert_canonical(&f);
    let (left, _) = tree.children(tree.root());
    let both_positive = f.levels[left.idx()]
        .pairs_iter_of_idx(0)
        .all(|p| p.left == POS_LEAF_IDX.into() && p.right == POS_LEAF_IDX.into());
    let target = if both_positive { 0 } else { 1 };
    let mut marks = all_live(&Engine::new(), &f);
    marks.alive[left.idx()][target] = false;

    let g = marks.rebuild(&eng, f.clone()).unwrap();
    assert_eq!(g.output(), f.output(), "the output node keeps its index");
    assert_eq!(g.model_count().unwrap(), 3u32.into());
    assert!(g.pair_count() < f.pair_count());
    let mut expected = eng
        .and(f, eng.negate(Tdd::cube(&tree, [1, 2]).unwrap()).unwrap())
        .unwrap();
    expected.minimize().unwrap();
    let mut g = g;
    g.minimize().unwrap();
    assert_same_shape(&g, &expected, "x3 ∧ x4 ∧ ¬(x1 ∧ x2)");
}

#[test]
fn masking_out_every_pair_of_the_output_empties_the_diagram() {
    let tree = Home::new(Vtree::balanced(4));
    let f = Tdd::cube(&tree, [1, 2, 3, 4]).unwrap();
    let eng = Engine::new();
    let marks = all_live_but_the_output_pairs(&eng, &f);
    let g = marks.rebuild(&eng, f).unwrap();
    // Not trimmed: a restriction whose output dies is answered by the walk,
    // so no rebuild of it is returned.
    assert!(g.is_zero());
}

#[test]
fn the_rebuild_polls_once_per_pair_it_reads() {
    let tree = Home::new(Vtree::linear(8));
    let f = Tdd::cube(&tree, 1..=8).unwrap();
    let eng = Engine::new();
    let marks = all_live(&eng, &f);
    eng.limits().pin_reduce_poll_stride(Some(1));
    let _scope = eng
        .limits()
        .scope(LimitConfig::none().with_stop_rules(StopRules {
            unconditional: Some(StopAt::WorkUnits(3)),
            ..StopRules::default()
        }));
    assert_eq!(
        marks.rebuild(&eng, f).err(),
        Some(OperationError::Stopped)
    );
    assert_eq!(eng.limits().meters().work_units, 3);
}

#[test]
fn the_rebuild_recovers_after_each_refused_reservation() {
    let tree = Home::new(Vtree::balanced(4));
    let f = Tdd::clause(&tree, [1, -2, 3]).unwrap();
    assert_canonical(&f);
    let mut reached_success = false;
    for nth in 0..256 {
        let eng = Engine::new();
        eng.refuse_nth_reserve(nth);
        // Masking out every pair of the output empties the diagram.
        let marks = all_live_but_the_output_pairs(&Engine::new(), &f);
        match marks.rebuild(&eng, f.clone()) {
            Ok(result) => {
                assert!(result.is_zero());
                reached_success = true;
                break;
            }
            Err(error) => assert_eq!(error, OperationError::OverBudget),
        }
        eng.limits().grant_every_reserve();
        let result = all_live(&Engine::new(), &f).rebuild(&eng, f.clone()).unwrap();
        assert_canonical(&result);
        assert_eq!(result.model_count().unwrap(), f.model_count().unwrap());
    }
    assert!(reached_success, "the sweep must cover every reservation");
}

/// The node filter and the restriction's rebuild from marks keep the same
/// function once both are minimized, on structural operands and on
/// operands with a summed-out subtree.
#[test]
fn the_node_filter_agrees_with_the_rebuild_from_marks() {
    use crate::apply::FilterOutcome;
    use crate::test_helpers::{
        CnfShape, Lcg, assert_same_shape, compile_clauses_on, rand_cnf, vtree_shapes,
    };
    let mut rng = Lcg::new(0xdf5);
    let mut compared = 0;
    for round in 0..16u32 {
        let n = 4 + round % 5;
        for (_, vtree) in vtree_shapes(n) {
            let eng = Engine::new();
            let f = compile_clauses_on(
                &eng,
                &vtree,
                &rand_cnf(
                    &mut rng,
                    n,
                    CnfShape {
                        clauses: 2 * n as usize,
                        width: 3,
                    },
                ),
            );
            let mut summed = f.clone();
            let inner: Vec<_> = vtree
                .internal_bottomup()
                .map(|(t, _, _)| t)
                .filter(|&t| t != vtree.root())
                .collect();
            if let Some(&t) = inner.get(round as usize % inner.len().max(1)) {
                eng.marginalize(&mut summed, crate::test_helpers::summing(&vtree, &[t])).unwrap();
                eng.minimize(&mut summed).unwrap();
            }
            // The marks are laid on the rebuild's input, which reads no coefficients.
            let summed = crate::test_helpers::check::uncounted(&summed).into_owned();
            for f in [f, summed] {
                if f.is_zero() {
                    continue;
                }
                let root = f.output();
                let keep = |id: TddNodeId| {
                    id == root
                        || !(u64::from(id.vtree.0) * 31 + u64::from(id.local.0) + u64::from(round))
                            .is_multiple_of(5)
                };
                let sweep = match crate::apply::with_plan::filter_nodes_with(&eng, &f, keep, ReductionPlan::default())
                    .unwrap()
                {
                    FilterOutcome::Unchanged => f.clone(),
                    FilterOutcome::Filtered { tdd, .. }
                    | FilterOutcome::Unsatisfiable { tdd, .. } => tdd,
                };
                let mut marks = all_live(&eng, &f);
                for (i, level) in f.levels.iter().enumerate() {
                    if level.is_marginal() {
                        continue;
                    }
                    for (j, _) in level.nodes().iter().enumerate() {
                        if !keep(TddNodeId {
                            vtree: VtreeIdx(i as u32),
                            local: NodeIdx(j as u32),
                        }) {
                            marks.alive[i][j] = false;
                        }
                    }
                }
                let mut rebuilt = marks.rebuild(&eng, f.clone()).unwrap();
                eng.minimize(&mut rebuilt).unwrap();
                if sweep.is_zero() {
                    assert!(rebuilt.is_zero());
                    continue;
                }
                assert_same_shape(&sweep, &rebuilt, "the node filter against the rebuild from marks");
                assert_eq!(sweep.model_count().unwrap(), rebuilt.model_count().unwrap());
                let counts = |g: &Tdd| -> Vec<Option<Vec<u128>>> {
                    g.levels
                        .iter()
                        .map(|level| {
                            level.marginal_counts().map(|c| {
                                let mut c = c.to_vec();
                                c.sort_unstable();
                                c
                            })
                        })
                        .collect()
                };
                assert_eq!(counts(&sweep), counts(&rebuilt));
                compared += 1;
            }
        }
    }
    assert!(compared >= 60, "too few operands compared: {compared}");
}

/// Marks that kill the `(¬x2, ·)` pairs of an implicit x-decision level:
/// what is left of each node, its two `(x2, ·)` pairs, is built stored, the
/// prune that follows drops the nodes below that only the dropped pairs
/// named, and its close describes what is left again. The pairs are those
/// the same marks leave of the level's stored copy.
#[test]
fn marks_on_an_implicit_level_build_what_is_left() {
    use crate::test_helpers::{sorted_pairs, with_stored_copy, x_decision_diagram};
    let eng = Engine::new();
    let (implicit, v, w) = x_decision_diagram(32);
    assert!(
        implicit.levels[v.idx()].implicit().is_some(),
        "the fixture's level is implicit"
    );
    let stored = with_stored_copy(&implicit, v);
    // Every pair alive but those of `v` naming ¬x2, read off each
    // diagram's own level.
    let marks =
        |f: &Tdd| mark_pairs_where(&eng, f, |t, _, p| t != v || p.left != NEG_LEAF_IDX.into());
    let g = marks(&implicit).rebuild(&eng, implicit.clone()).unwrap();
    let h = marks(&stored).rebuild(&eng, stored.clone()).unwrap();
    assert_eq!(sorted_pairs(&g), sorted_pairs(&h));
    assert_eq!(
        g.levels[w.idx()].nodes().len(),
        64,
        "the prune drops what only dead pairs named"
    );
    let level = &g.levels[v.idx()];
    assert_eq!(level.pair_count_at(0), 2);
    assert!(level.implicit().is_some(), "the rest is affine and closed");
}
