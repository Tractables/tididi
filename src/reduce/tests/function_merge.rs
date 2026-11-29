use crate::diagram::{Arithmetic, LiteralWeights, RationalWeights, Weights};
use crate::limits::{LimitConfig, OperationError};
use crate::vtree::rng::Lcg;
use crate::vtree::{Home, VarId, Vtree};
use crate::{Engine, Tdd};

fn case(eng: &Engine, home: &Home, n: u32, rng: &mut Lcg) -> Tdd {
    let mut f = Tdd::one(home);
    for _ in 0..1 + rng.below(u64::from(n) * 2) {
        let lits: Vec<i32> = (0..1 + rng.below(3))
            .map(|_| {
                let v = 1 + rng.below(u64::from(n)) as i32;
                if rng.coin() { v } else { -v }
            })
            .collect();
        let c = eng.clause(home, lits).unwrap();
        f = eng.and(&f, &c).unwrap();
    }
    f
}

/// Random sums on counted homes, the pass forced on every subtree with
/// at most 8 live variables and under its size rule, with table levels
/// off and on under their own rule: the same model count and the same
/// count at every pinned assignment as with it off, the structural
/// invariants after each reduction without tables, and the roots'
/// functions distinct after each pass that merged (checked in the pass).
#[test]
fn merged_diagrams_count_as_unmerged_ones() {
    super::check::CHECKED.with(|c| c.set(0));
    let (mut merged_any, mut merged_with_tables) = (0, 0);
    for seed in 0..400u64 {
        for (force, tables) in [(true, false), (false, false), (true, true), (false, true)] {
            let eng = Engine::new();
            let mut rng = Lcg::new(seed ^ 0x51ab_7e01);
            let n = 4 + rng.below(11) as u32;
            let home = Home::counted(Vtree::random(n, seed)).unwrap();
            let f = case(&eng, &home, n, &mut rng);
            let summed: Vec<VarId> = (1..=n).filter(|_| rng.below(3) != 0).map(VarId).collect();
            let summable = |v: VarId| summed.contains(&v);
            let mut plain = f.clone();
            eng.marginalize(&mut plain, summable).unwrap();
            let mut keyed = f.clone();
            {
                let _force = force.then(super::force_function_merge);
                let regions = tables.then(|| crate::limits::TableRegions::new(8).with_cut(4, 1));
                let _knob = eng.limits().scope(LimitConfig::none().with_function_merge(true).with_table_regions(regions));
                eng.marginalize(&mut keyed, summable).unwrap();
                eng.reduce(&mut keyed, crate::reduce::ReductionPlan::default()).unwrap();
                if keyed.has_tables() {
                    crate::diagram::tdd::tables::check_tables(&keyed).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
                } else {
                    crate::test_helpers::check::check_canonicity(&keyed, 3).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
                }
                let mut rng = Lcg::new(seed);
                for _ in 0..4 {
                    let mut cube = Tdd::one(&home);
                    for v in (1..=n).filter(|&v| !summed.contains(&VarId(v))) {
                        let lit = if rng.coin() { v as i32 } else { -(v as i32) };
                        cube = eng.and(&cube, eng.clause(&home, [lit]).unwrap()).unwrap();
                    }
                    let mut x = eng.and(&keyed, &cube).unwrap();
                    eng.reduce(&mut x, crate::reduce::ReductionPlan::default()).unwrap();
                    if !x.has_tables() {
                        crate::test_helpers::check::check_canonicity(&x, 3).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
                    }
                    let y = eng.and(&plain, &cube).unwrap();
                    assert_eq!(x.model_count().unwrap(), y.model_count().unwrap(), "seed {seed}: pinned count");
                }
            }
            assert_eq!(keyed.model_count().unwrap(), plain.model_count().unwrap(), "seed {seed}: model count");
            let s = eng.limits().function_merge_stats();
            merged_any += usize::from(s.nodes > s.classes);
            merged_with_tables += usize::from(s.nodes > s.classes && eng.limits().table_stats().roots > 0);
        }
    }
    let checked = super::check::CHECKED.with(std::cell::Cell::get);
    assert!(merged_any > 40, "only {merged_any} cases merged a node");
    assert!(merged_with_tables > 5, "only {merged_with_tables} cases merged a node beside a table");
    assert!(checked > 40, "only {checked} roots checked");
}

/// Sums over 100 to 180 variables on random vtrees, of long clauses and
/// short ones over the variables left live, with the merge forced, the
/// merge and tables forced, and tables forced: the model count and the
/// count at pinned assignments of the plain sum, counts past 2^100 with
/// merges in most cases and tables in about half.
#[test]
fn wide_merged_and_tabled_sums_count_as_plain_ones() {
    let (mut merged, mut tabled, mut cases) = (0u64, 0u64, 0u64);
    for seed in 0..40u64 {
        for (fm, tb) in [(true, false), (true, true), (false, true)] {
            let eng = Engine::new();
            let mut rng = Lcg::new(seed ^ 0x000a_0d17);
            let n = 100 + rng.below(80) as u32;
            let home = Home::counted(Vtree::random(n, seed)).unwrap();
            let live: Vec<u32> = (0..6 + rng.below(3)).map(|_| 1 + rng.below(u64::from(n)) as u32).collect();
            let lit = |rng: &mut Lcg, v: u32| if rng.coin() { v as i32 } else { -(v as i32) };
            let mut f = Tdd::one(&home);
            for _ in 0..3 + rng.below(4) {
                let k = n / 8 + rng.below(u64::from(n / 8)) as u32;
                let lits: Vec<i32> = (0..k).map(|_| { let v = 1 + rng.below(u64::from(n)) as u32; lit(&mut rng, v) }).collect();
                f = eng.and(&f, eng.clause(&home, lits).unwrap()).unwrap();
            }
            for _ in 0..4 + rng.below(6) {
                let a = live[rng.below(live.len() as u64) as usize];
                let b = 1 + rng.below(u64::from(n)) as u32;
                let lits = if a == b { vec![lit(&mut rng, a)] } else { vec![lit(&mut rng, a), lit(&mut rng, b)] };
                f = eng.and(&f, eng.clause(&home, lits).unwrap()).unwrap();
            }
            let summable = |v: VarId| !live.contains(&v.0);
            let mut plain = f.clone();
            eng.marginalize(&mut plain, summable).unwrap();
            let mut keyed = f.clone();
            let _fm = fm.then(super::force_function_merge);
            let _ft = tb.then(crate::diagram::tdd::tables::force_tables);
            let regions = tb.then(|| crate::limits::TableRegions::new(8).with_cut(4, 1));
            let _knob = eng.limits().scope(LimitConfig::none().with_function_merge(fm).with_table_regions(regions));
            eng.marginalize(&mut keyed, summable).unwrap();
            eng.reduce(&mut keyed, crate::reduce::ReductionPlan::default()).unwrap();
            assert_eq!(keyed.model_count().unwrap(), plain.model_count().unwrap(), "seed {seed} {fm} {tb}: model count");
            for _ in 0..8 {
                let mut cube = Tdd::one(&home);
                for &v in &live {
                    cube = eng.and(&cube, eng.clause(&home, [lit(&mut rng, v)]).unwrap()).unwrap();
                }
                let x = eng.and(&keyed, &cube).unwrap().model_count().unwrap();
                let y = eng.and(&plain, &cube).unwrap().model_count().unwrap();
                assert_eq!(x, y, "seed {seed} {fm} {tb}: pinned count");
            }
            let s = eng.limits().function_merge_stats();
            merged += u64::from(fm && s.nodes > s.classes);
            tabled += u64::from(tb && eng.limits().table_stats().roots > 0);
            cases += 1;
        }
    }
    eprintln!("{cases} cases: {merged} merged, {tabled} tabled");
    // Two of the three arms merge and two make tables.
    let arm = cases * 2 / 3;
    assert!(merged * 2 > arm && tabled * 3 > arm, "{merged} merged, {tabled} tabled of {arm} each");
}

/// A refused reservation while keying or merging a root skips that root:
/// the pass goes through with every node reachable and the same count,
/// whichever reservation is refused. A refused prune after a merge fails
/// the pass with the merged-away nodes recorded as unreachable.
#[test]
fn refused_merge_work_is_skipped() {
    let mut skipped = 0;
    for seed in 0..60u64 {
        let eng = Engine::new();
        let mut rng = Lcg::new(seed ^ 0x51ab_7e01);
        let n = 4 + rng.below(11) as u32;
        let home = Home::counted(Vtree::random(n, seed)).unwrap();
        let mut s = case(&eng, &home, n, &mut rng);
        let summed: Vec<VarId> = (1..=n).filter(|_| rng.below(3) != 0).map(VarId).collect();
        eng.marginalize(&mut s, |v| summed.contains(&v)).unwrap();
        eng.reduce(&mut s, crate::reduce::ReductionPlan::default()).unwrap();
        let want = s.model_count().unwrap();
        let _force = super::force_function_merge();
        for k in 0u32.. {
            let mut x = s.clone();
            eng.refuse_nth_reserve(k);
            let got = super::merge_functions(&eng, &mut x);
            let pending = eng.limits().refusal_pending();
            eng.limits().grant_every_reserve();
            match got {
                Ok(_) => {
                    #[cfg(debug_assertions)]
                    if !x.is_zero() && !x.is_one() {
                        crate::reduce::prune::debug_assert_all_reached(&x);
                    }
                }
                // Only the prune after a merge fails the pass.
                Err(OperationError::OverBudget) => assert!(x.dirty.loose().is_none(), "seed {seed}, reserve {k}"),
                Err(e) => panic!("seed {seed}, reserve {k}: {e:?}"),
            }
            assert_eq!(x.model_count().unwrap(), want, "seed {seed}, reserve {k}");
            if pending {
                break;
            }
        }
        skipped += eng.limits().function_merge_stats().refused_roots;
    }
    assert!(skipped > 20, "only {skipped} roots skipped");
}

/// The knob is refused, by name, on a weighted diagram with a summed-out
/// level, and on an unweighted one off a counted home.
#[test]
fn the_merge_is_refused_off_unweighted_counted_homes() {
    let eng = Engine::new();
    let values: Vec<LiteralWeights<_>> = (0..6).map(|i| LiteralWeights { negative: num_rational::BigRational::from_integer((i + 1).into()), positive: num_rational::BigRational::from_integer((i + 2).into()) }).collect();
    let weights = Weights::new(RationalWeights::from_literals(&values), Arithmetic::ExactRational);
    let mut homes = vec![Home::weighted(Vtree::balanced(6), weights).unwrap()];
    if !cfg!(tididi_counted) {
        homes.push(Home::new(Vtree::balanced(6)));
    }
    for home in homes {
        let f = eng.and(eng.clause(&home, [1, -2, 3]).unwrap(), eng.clause(&home, [4, 5, -6]).unwrap()).unwrap();
        let _knob = eng.limits().scope(LimitConfig::none().with_function_merge(true));
        let mut g = f.clone();
        let e = eng.marginalize(&mut g, |v| v.0 <= 3).and_then(|()| eng.reduce(&mut g, crate::reduce::ReductionPlan::default())).unwrap_err();
        assert_eq!(e, OperationError::FunctionMergeUnsupported);
        assert!(e.to_string().contains("with_function_merge"));
    }
}
