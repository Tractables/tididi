//! Absorption: the plan on contexts written by hand, and diagrams reduced
//! with it against the same diagrams reduced without.

use super::{AbsorbScratch, GATE, Gate, plan, read_node, start_read};
use crate::diagram::{ChildPair, NodeIdx};
use crate::Engine;
use crate::diagram::Tdd;
use crate::limits::Limits;
use crate::reduce::ReductionPlan;
use crate::test_helpers::{Lcg, assert_same_shape, compile_clauses_on, vtree_shapes};

thread_local! {
    static WRITTEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SPARSE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static FORCED_GATE: std::cell::Cell<Option<Gate>> = const { std::cell::Cell::new(None) };
}

/// Count a pass of absorbs written.
pub(super) fn note_written() {
    WRITTEN.with(|n| n.set(n.get() + 1));
}

/// Count a side left unsearched for its parent level's density.
pub(super) fn note_sparse() {
    SPARSE.with(|n| n.set(n.get() + 1));
}

/// The gate [`force_gate`] set on this thread, if any.
pub(super) fn forced_gate() -> Option<Gate> {
    FORCED_GATE.with(std::cell::Cell::get)
}

fn force_gate(gate: Gate) {
    FORCED_GATE.with(|g| g.set(Some(gate)));
}

/// A gate that searches every side and writes nearly every pass, so that
/// small diagrams absorb.
const LOOSE: Gate = Gate { min_density: 0, yield_per_mille: 5, copy_weight_pct: 133 };

/// Plans a pass over child nodes given by their contexts, each its (parent
/// node, sibling) entries and its pair count: the parent nodes hold the
/// pairs those contexts name, the child on the left.
fn planned(nodes: &[(&[(u32, u32)], u8)]) -> AbsorbScratch {
    let lim = Limits::new();
    let mut parents: Vec<Vec<ChildPair>> = vec![Vec::new(); 16];
    for (k, (ctx, _)) in nodes.iter().enumerate() {
        for &(parent, sibling) in *ctx {
            parents[parent as usize].push(ChildPair::new(NodeIdx(k as u32), NodeIdx(sibling)));
        }
    }
    let mut s = AbsorbScratch::default();
    start_read(&lim, &mut s, nodes.len(), 16, 64).unwrap();
    for (i, pairs) in parents.iter().enumerate() {
        if !pairs.is_empty() {
            read_node::<true>(&lim, &mut s, i, pairs, None).unwrap();
        }
    }
    plan(&lim, &mut s, false, 0, |k| usize::from(nodes[k].1)).unwrap();
    s
}

const A: [(u32, u32); 4] = [(0, 1), (0, 2), (1, 1), (1, 2)];
const B: [(u32, u32); 4] = [(2, 1), (2, 2), (3, 1), (3, 2)];

#[test]
fn a_subset_context_absorbs() {
    let u: Vec<_> = A.iter().copied().chain([(4, 9)]).collect();
    let s = planned(&[(&A, 3), (&u, 2)]);
    assert_eq!(s.plan, [(0, 1)]);
    assert_eq!(s.drops.len(), 4);
    assert_eq!(s.live[1], 1);
}

#[test]
fn two_nodes_absorb_one_at_disjoint_entries() {
    let u: Vec<_> = A.iter().chain(&B).copied().chain([(4, 9)]).collect();
    let s = planned(&[(&A, 1), (&B, 1), (&u, 4)]);
    assert_eq!(s.plan, [(0, 2), (1, 2)]);
    assert_eq!(s.drops.len(), 8);
    assert_eq!(s.live[2], 1);
}

#[test]
fn an_entry_is_taken_once() {
    // v and w share (0, 1); u holds both contexts, so the second to try
    // finds that entry of u taken.
    let w = [(0, 1), (5, 1), (5, 2), (6, 1)];
    let u: Vec<_> = A.iter().copied().chain([(5, 1), (5, 2), (6, 1), (7, 7)]).collect();
    let s = planned(&[(&A, 1), (&w, 1), (&u, 3)]);
    assert_eq!(s.plan, [(0, 2)]);
    assert_eq!(s.live[2], 4);
}

#[test]
fn the_gates_hold() {
    let u: Vec<_> = A.iter().copied().chain([(4, 9)]).collect();
    // u too large for v's context.
    assert!(planned(&[(&A, 1), (&u, 5)]).plan.is_empty());
    // v's context too small.
    assert!(planned(&[(&A[..3], 1), (&u, 1)]).plan.is_empty());
    // Not a subset.
    let other: Vec<_> = A[..3].iter().copied().chain([(4, 8), (4, 9)]).collect();
    assert!(planned(&[(&A, 1), (&other, 1)]).plan.is_empty());
    // u names one parent node beside one sibling twice.
    let twice: Vec<_> = A.iter().copied().chain([(1, 2)]).collect();
    assert!(planned(&[(&A, 1), (&twice, 1)]).plan.is_empty());
}

/// A side is searched from 24 parent pairs a child node; a pass is written
/// where the pairs it drops, less twice those it may copy, are a fifth of
/// the parent pairs it read.
#[test]
fn the_gate_wants_dense_parents_and_a_fifth_dropped() {
    assert!(GATE.searches(240, 10));
    assert!(!GATE.searches(239, 10));
    assert!(GATE.searches(0, 0));
    // Read 1000: 200 net drops pay, 199 do not.
    assert!(GATE.pays(200, 0, 1000));
    assert!(!GATE.pays(199, 0, 1000));
    assert!(GATE.pays(300, 50, 1000));
    assert!(!GATE.pays(300, 51, 1000));
}

/// Random contexts: every absorbed node is no absorber before it is
/// absorbed, every dropped pair is dropped once, and each absorb drops as
/// many pairs as its absorbing node's context holds.
#[test]
fn random_plans_are_consistent() {
    let mut rng = Lcg::new(0x00ab_504b);
    for _ in 0..300 {
        let nodes = 3 + rng.below(10) as usize;
        let keys: Vec<(u32, u32)> = (0..12).map(|i| (i / 3, i % 3)).collect();
        let ctxs: Vec<Vec<(u32, u32)>> = (0..nodes)
            .map(|_| {
                let mut c: Vec<_> = keys.iter().copied().filter(|_| rng.below(3) > 0).collect();
                c.sort_unstable();
                c
            })
            .collect();
        let sizes: Vec<u8> = (0..nodes).map(|_| 1 + rng.below(6) as u8).collect();
        let input: Vec<(&[(u32, u32)], u8)> = ctxs.iter().zip(&sizes).map(|(c, &p)| (&c[..], p)).collect();
        let s = planned(&input);
        let mut drops = s.drops.clone();
        drops.sort_unstable();
        drops.dedup();
        assert_eq!(drops.len(), s.drops.len(), "a pair dropped twice");
        // The contexts as the plan leaves them, absorb by absorb.
        let mut live = ctxs.clone();
        let mut taken = 0;
        for (i, &(v, u)) in s.plan.iter().enumerate() {
            assert!(!s.plan[..i].iter().any(|&(a, _)| a == u), "an absorber absorbed");
            let (v, u) = (v as usize, u as usize);
            assert!(live[v].len() >= 4 && live[v].len() < live[u].len());
            assert!(live[v].iter().all(|k| live[u].contains(k)), "not a subset");
            assert!(sizes[u] as usize <= 16.min(live[v].len()));
            taken += live[v].len();
            let lv = live[v].clone();
            live[u].retain(|k| !lv.contains(k));
        }
        assert_eq!(taken, s.drops.len());
    }
}

fn clauses(rng: &mut Lcg, vars: &[u32], k: usize) -> Vec<Vec<i32>> {
    (0..k)
        .map(|_| {
            (0..2 + rng.below(2))
                .map(|_| {
                    let v = vars[rng.below(vars.len() as u64) as usize] as i32;
                    if rng.below(2) == 0 { v } else { -v }
                })
                .collect()
        })
        .collect()
}

/// Every count level recorded as holding no repeated pair holds none.
fn assert_records_hold(f: &Tdd, what: &str) {
    for t in f.count_levels(&Limits::new()).unwrap() {
        if f.dirty.is_fused(t.0) {
            let repeats = f.levels[t.idx()].clone().collect_pair_counts(&Limits::new()).unwrap();
            assert_eq!(repeats, 0, "{what}: count level {} recorded and repeats a pair", t.0);
        }
    }
}

/// Products of summed diagrams on small vtrees, reduced on a counted home
/// with and without absorption, the reduced pair each round in `seen`.
fn absorb_rounds(seen: &mut dyn FnMut(usize, &str, [&Tdd; 2])) {
    let mut rng = Lcg::new(0xab50_4b0d);
    for round in 0..40 {
        let n = 8 + rng.below(6) as u32;
        let mut own: [Vec<u32>; 3] = Default::default();
        for v in 1..=n {
            own[rng.below(3) as usize].push(v);
        }
        if own[0].is_empty() || own[1].is_empty() {
            continue;
        }
        let f_vars: Vec<u32> = own[0].iter().chain(&own[2]).copied().collect();
        let g_vars: Vec<u32> = own[1].iter().chain(&own[2]).copied().collect();
        let f_sum: Vec<u32> = own[0].iter().copied().filter(|_| rng.below(3) > 0).collect();
        let g_sum: Vec<u32> = own[1].iter().copied().filter(|_| rng.below(3) > 0).collect();
        let fc = clauses(&mut rng, &f_vars, f_vars.len());
        let gc = clauses(&mut rng, &g_vars, g_vars.len());
        for (name, vtree) in vtree_shapes(n) {
            let mut reduced = Vec::new();
            for absorbs in [false, true] {
                crate::vtree::tests::counted_home::force_counted(true);
                crate::vtree::tests::counted_home::force_absorbs(absorbs);
                let eng = Engine::new();
                let summed = |c: &[Vec<i32>], sum: &[u32]| {
                    let mut f = compile_clauses_on(&eng, &vtree, c);
                    eng.marginalize(&mut f, |v| sum.contains(&v.0)).unwrap();
                    eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                    f
                };
                let (f, g) = (summed(&fc, &f_sum), summed(&gc, &g_sum));
                let mut h = eng.and(&f, &g).unwrap_or_else(|e| panic!("round {round} {name}: {e:?}"));
                eng.reduce_plain(&mut h, ReductionPlan::default()).unwrap();
                reduced.push(h);
            }
            seen(round, name, [&reduced[0], &reduced[1]]);
        }
    }
}

/// With a gate loose enough to absorb on small diagrams: equal model
/// counts, the records hold, and absorbs fire.
#[test]
fn absorbing_keeps_the_model_count() {
    force_gate(LOOSE);
    let before = WRITTEN.with(std::cell::Cell::get);
    absorb_rounds(&mut |round, name, [off, on]| {
        assert_records_hold(on, &format!("round {round} {name}"));
        assert_eq!(off.model_count().unwrap(), on.model_count().unwrap(), "round {round} {name}: model counts");
    });
    let written = WRITTEN.with(std::cell::Cell::get) - before;
    eprintln!("{written} passes of absorbs written");
    assert!(written > 0, "no absorb fired");
}

/// The same diagrams under the library's gate: their parent levels are too
/// sparse to search, so they reduce as without absorption.
#[test]
fn the_gate_leaves_small_diagrams_alone() {
    let (written, sparse) = (WRITTEN.with(std::cell::Cell::get), SPARSE.with(std::cell::Cell::get));
    absorb_rounds(&mut |round, name, [off, on]| assert_same_shape(off, on, &format!("round {round} {name}")));
    assert_eq!(WRITTEN.with(std::cell::Cell::get), written, "a pass written");
    assert!(SPARSE.with(std::cell::Cell::get) > sparse, "no side refused");
}
