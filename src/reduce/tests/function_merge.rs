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
/// count at every pinned assignment as with it off, canonical after each
/// reduction without tables, and the roots' functions distinct after
/// each pass that merged (checked in the pass).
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
                let regions = tables.then(|| crate::limits::TableRegions::new(8, 10).with_cut(4, 1));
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
