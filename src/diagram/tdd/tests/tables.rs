use crate::limits::{LimitConfig, TableRegions};
use crate::vtree::rng::Lcg;
use crate::vtree::{Home, VarId, Vtree};
use crate::{Engine, Tdd};

fn case(eng: &Engine, seed: u64) -> (Home, Tdd, Vec<VarId>, u32) {
    let mut rng = Lcg::new(seed ^ 0x51ab_7e01);
    let n = 4 + rng.below(11) as u32;
    let home = Home::counted(Vtree::random(n, seed)).unwrap();
    let mut f = Tdd::one(&home);
    for _ in 0..1 + rng.below(u64::from(n) * 2) {
        let lits: Vec<i32> = (0..1 + rng.below(3))
            .map(|_| {
                let v = 1 + rng.below(u64::from(n)) as i32;
                if rng.coin() { v } else { -v }
            })
            .collect();
        let c = eng.clause(&home, lits).unwrap();
        f = eng.and(&f, &c).unwrap();
    }
    let summed: Vec<VarId> = (1..=n).filter(|_| rng.below(3) != 0).map(VarId).collect();
    (home, f, summed, n)
}

/// Forced tables over random sums on counted homes: the same counts,
/// the invariants, and after expansion the same count at every pinned
/// assignment.
#[test]
fn forced_tables_match_the_table_free_run() {
    let mut with_tables = 0;
    for seed in 0..400 {
        let eng = Engine::new();
        let (home, f, summed, n) = case(&eng, seed);
        let summable = |v: VarId| summed.contains(&v);
        let mut plain = f.clone();
        eng.marginalize(&mut plain, summable).unwrap();
        let mut tabled = f.clone();
        {
            let _force = super::force_tables();
            let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8, 10))));
            eng.marginalize(&mut tabled, summable).unwrap();
            eng.reduce(&mut tabled, crate::reduce::ReductionPlan::default()).unwrap();
        }
        super::check_tables(&tabled).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert_eq!(tabled.model_count().unwrap(), plain.model_count().unwrap(), "seed {seed}: model count");
        if !tabled.has_tables() {
            continue;
        }
        with_tables += 1;
        let expanded = eng.expand_tables(tabled.clone()).unwrap();
        assert!(!expanded.has_tables());
        assert_eq!(expanded.model_count().unwrap(), plain.model_count().unwrap(), "seed {seed}: expanded count");
        let mut rng = Lcg::new(seed);
        for _ in 0..4 {
            let mut cube = Tdd::one(&home);
            for v in (1..=n).filter(|&v| !summed.contains(&VarId(v))) {
                let lit = if rng.coin() { v as i32 } else { -(v as i32) };
                cube = eng.and(&cube, eng.clause(&home, [lit]).unwrap()).unwrap();
            }
            let x = eng.and(&expanded, &cube).unwrap().model_count().unwrap();
            let y = eng.and(&plain, &cube).unwrap().model_count().unwrap();
            assert_eq!(x, y, "seed {seed}: pinned count");
        }
    }
    assert!(with_tables > 20, "only {with_tables} cases made a table");
}
