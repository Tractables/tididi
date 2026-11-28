//! Filtering diagrams with marginal levels.
//!
//! A structural level whose side toward a marginal child already holds
//! inline counts records that in its inlined-side marker, and the filter
//! copies the marker. These tests follow a filtered diagram through
//! reduction, further marginalization and conjunction, with the marker
//! carried and with it cleared as a public builder leaves it, and compare
//! every step with a direct evaluation of the operand in which the rejected
//! nodes read as false.

use std::collections::HashMap;

use num_bigint::BigUint;

use super::builder_sweep::{image, shape};
use super::*;
use crate::diagram::{ChildPair, EncodedChildRef, TddLevel};
use crate::query::PinSemantics;

/// Check `g` against `f` with the rejected nodes false, the variables `g`
/// no longer has free summed out, and `literal`, when given, conjoined.
fn check(g: &Tdd, f: &Tdd, rejected: &dyn Fn(TddNodeId) -> bool, literal: Option<i32>, what: &str) {
    let (in_f, in_g) = (free_vars(f), free_vars(g));
    let vars: Vec<usize> = (0..in_f.len()).filter(|&v| in_f[v]).collect();
    let mut expected: HashMap<Vec<bool>, BigUint> = HashMap::new();
    for bits in 0u32..1 << vars.len() {
        let mut assignment = vec![false; in_f.len()];
        for (k, &v) in vars.iter().enumerate() { assignment[v] = bits >> k & 1 == 1; }
        let holds = literal.is_none_or(|l| assignment[l.unsigned_abs() as usize - 1] == (l > 0));
        let key: Vec<bool> = (0..in_f.len()).map(|v| in_g[v] && assignment[v]).collect();
        let entry = expected.entry(key).or_default();
        if holds { *entry += node_value(f, f.output(), rejected, &assignment); }
    }
    for (key, want) in expected {
        let pins: Vec<Option<bool>> = (0..in_g.len()).map(|v| in_g[v].then_some(key[v])).collect();
        let got = if g.is_zero() { BigUint::ZERO } else { pinned_counts(g, &pins, PinSemantics::Evidence) };
        assert_eq!(got, want, "{what}: value at {pins:?}");
    }
}

/// `f` with every pair slot no node owns blanked: the diagram, without what
/// a node's rewrites left in the arena range it abandoned. Two ways of
/// reaching one diagram may pass through different intermediate lists, and
/// the abandoned slots keep whatever the last of them wrote there.
fn live(f: &Tdd) -> Tdd {
    let mut g = f.clone();
    for level in g.levels.iter_mut() {
        // An implicit arena holds no slot apart from its nodes' pairs.
        if level.pairs.implicit().is_some() {
            continue;
        }
        let mut owned = vec![false; level.pairs.len()];
        for n in 0..level.nodes().len() {
            if level.node(n).kind().pairs_in_arena() {
                for i in level.pair_range_at(n) { owned[i] = true; }
            }
        }
        let blank = ChildPair::new(EncodedChildRef::from_raw(0), EncodedChildRef::from_raw(0));
        let (pairs, mut counts) = match level.pairs.counts() {
            Some(_) => {
                let (pairs, counts) = level.pairs.stored_counted_mut();
                (pairs, Some(counts))
            }
            None => (level.pairs.stored_mut(), None),
        };
        for (i, pair) in pairs.iter_mut().enumerate() {
            if !owned[i] {
                *pair = blank;
                if let Some(counts) = counts.as_mut() {
                    counts.set(&crate::limits::Limits::new(), i, 1).unwrap();
                }
            }
        }
    }
    g
}

/// The subtree to sum out after `summed`: its parent below the output, or
/// failing that its internal sibling.
fn next_target(vtree: &Vtree, summed: VtreeIdx) -> Option<VtreeIdx> {
    let parent = vtree.node(summed).parent()?;
    if parent != vtree.root() { return Some(parent); }
    let (left, right) = vtree.children(parent);
    let sibling = if left == summed { right } else { left };
    (!vtree.node(sibling).is_leaf()).then_some(sibling)
}

// Padded form: its operands are padded sum-outs.
/// Conjoin `g` with a literal over one of its free variables, chosen by
/// `k`, and minimize; `None` when no variable is free.
fn conjoin_free_literal(eng: &Engine, g: &Tdd, k: usize) -> Option<(Tdd, i32)> {
    let free = free_vars(g);
    let vars: Vec<usize> = (0..free.len()).filter(|&v| free[v]).collect();
    let v = *vars.get(k % vars.len().max(1))? as i32 + 1;
    let literal = if k.is_multiple_of(2) { v } else { -v };
    let mut h = eng.and(g.clone(), eng.literal(&crate::vtree::Home::unchecked(g.vtree()), literal).unwrap()).unwrap();
    eng.minimize(&mut h).unwrap();
    Some((h, literal))
}

/// On implicit levels and on stored ones alike ([`same_as_stored`]),
/// without absorption, which makes the form depend on the order of
/// operations.
#[test]
fn marginal_levels_are_copied_and_the_marker_carried() {
    crate::vtree::tests::counted_home::force_absorbs(false);
    same_as_stored(copied_and_carried);
}

/// The same steps with absorption on counted homes: every diagram is right.
#[test]
fn marginal_levels_are_copied_with_absorption() {
    crate::vtree::tests::counted_home::force_absorbs(true);
    copied_and_carried();
}

/// The cases of [`marginal_levels_are_copied_and_the_marker_carried`]: the
/// diagram after every step, carried and cleared.
fn copied_and_carried() -> Vec<Tdd> {
    let mut out = Vec::new();
    // Operands on which the two differ after each step: the reduction, a
    // conjunction, summing out more, and a conjunction after that.
    let mut shapes_differ = [0usize; 4];
    let mut markers_differ = [0usize; 4];
    let mut compared = 0;
    for (k, (f, summed)) in marginal_diagrams(0x3a7c, 200, 8..12).into_iter().enumerate() {
        let keep = sparing_output(&f, k as u64, 10);
        let rejected = |id: TddNodeId| !keep(id);
        let eng = Engine::new();
        let FilterOutcome::Filtered { tdd: carried, .. } = eng.filter_nodes(&f, &keep).unwrap() else { continue };
        assert!(f.levels.iter().any(TddLevel::any_value_ref_side));
        compared += 1;
        // Every marginal level is copied whole, and every structural level
        // keeps the operand's markers.
        for (level, source) in carried.levels.iter().zip(f.levels.iter()) {
            if source.is_marginal() {
                assert_eq!(format!("{level:?}"), format!("{source:?}"));
            } else {
                assert_eq!(level.value_ref_sides, source.value_ref_sides);
            }
        }
        check(&carried, &f, &rejected, None, "filtered");
        // The same diagram as a public builder would leave it.
        let mut cleared = carried.clone();
        for level in cleared.levels.iter_mut() { level.value_ref_sides = 0; }
        let mut steps: Vec<Vec<Option<Tdd>>> = Vec::new();
        for (name, mut g) in [("carried", carried), ("cleared", cleared)] {
            eng.minimize(&mut g).unwrap();
            check(&g, &f, &rejected, None, name);
            let conjoined = conjoin_free_literal(&eng, &g, k).map(|(h, literal)| {
                check(&h, &f, &rejected, Some(literal), name);
                h
            });
            let summed_more = next_target(f.vtree(), summed).map(|next| {
                let mut h = g.clone();
                crate::test_helpers::marginalize_under(&eng, &mut h, &[next]).unwrap();
                eng.minimize(&mut h).unwrap();
                check(&h, &f, &rejected, None, name);
                h
            });
            let conjoined_after = summed_more.as_ref().and_then(|h| conjoin_free_literal(&eng, h, k)).map(|(h, literal)| {
                check(&h, &f, &rejected, Some(literal), name);
                h
            });
            steps.push(vec![Some(g), conjoined, summed_more, conjoined_after]);
        }
        for step in 0..4 {
            let (Some(a), Some(b)) = (&steps[0][step], &steps[1][step]) else { continue };
            let (a, b) = (live(a), live(b));
            if shape(&a) != shape(&b) { shapes_differ[step] += 1; }
            if image(&a) != image(&b) { markers_differ[step] += 1; }
        }
        out.extend(steps.into_iter().flatten().flatten());
    }
    assert!(compared >= 40, "too few operands compared: {compared}");
    // Both are right at every step, and they are the same diagram at every
    // step, compared on the slots their nodes own. The reduction keeps the carried markers and leaves the cleared
    // ones clear; the next conjunction sets them again. A marginalization
    // sets only those of the parents of the levels it made marginal.
    if crate::vtree::tests::counted_home::forced_absorbs() == Some(false) {
        assert_eq!(shapes_differ, [0; 4]);
        assert_eq!([markers_differ[0], markers_differ[1], markers_differ[3]], [compared, 0, 0]);
    }
    out
}
