//! Twin merges at count levels recorded as holding no repeated pair.

use crate::Engine;
use crate::diagram::Tdd;
use crate::limits::Limits;
use crate::reduce::ReductionPlan;
use crate::test_helpers::{Lcg, compile_clauses_on, vtree_shapes};

thread_local! {
    static KEPT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count a counted twin merge that kept its level's record.
pub(in crate::reduce::contract::merge) fn note_kept() {
    KEPT.with(|n| n.set(n.get() + 1));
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

/// Products of summed diagrams, reduced with the count column on: a
/// recorded count level that has a twin merge keeps its record, every
/// record holds, and the model counts are those of the column off.
#[test]
fn a_twin_merge_keeps_a_count_levels_record() {
    let mut rng = Lcg::new(0xc011_ec7e);
    let before = KEPT.with(std::cell::Cell::get);
    for round in 0..30 {
        // f and g each sum out some of their own variables; they share
        // the third group.
        let n = 6 + rng.below(6) as u32;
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
            let mut counts = Vec::new();
            for column in [false, true] {
                crate::vtree::tests::counted_home::force_counted(column);
                let eng = Engine::new();
                let summed = |c: &[Vec<i32>], sum: &[u32]| {
                    let mut f = compile_clauses_on(&eng, &vtree, c);
                    eng.marginalize(&mut f, |v| sum.contains(&v.0)).unwrap();
                    eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
                    if column {
                        crate::reduce::tests::count_column::collect_every_count_level(&eng, &mut f);
                    }
                    f
                };
                let (f, g) = (summed(&fc, &f_sum), summed(&gc, &g_sum));
                let mut h = eng.and(&f, &g).unwrap_or_else(|e| panic!("round {round} {name}: {e:?}"));
                eng.reduce_plain(&mut h, ReductionPlan::default()).unwrap();
                if column {
                    assert_records_hold(&h, &format!("round {round} {name}"));
                }
                counts.push(h.model_count().unwrap());
            }
            assert_eq!(counts[0], counts[1], "round {round} {name}: model counts");
        }
    }
    let kept = KEPT.with(std::cell::Cell::get) - before;
    eprintln!("{kept} twin merges kept their record");
    assert!(kept > 0, "no twin merge kept a record");
}
