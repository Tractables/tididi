//! Conjunctions of operands with table levels: summing ones with the spine
//! and its wanted folds forced, and restoring ones of operands on two
//! projections.

use std::borrow::Cow;

use num_bigint::BigUint;

use crate::diagram::tdd::tables::{expanded_for_placement, force_tables};
use crate::limits::{LimitConfig, TableRegions};
use crate::test_helpers::{brute_force_count, same_storage as same, Lcg};
use crate::vtree::{Home, VarId, Vtree};
use crate::{Engine, Tdd};

/// The conjunction of `clauses` on `home`.
fn build(eng: &Engine, home: &Home, clauses: &[Vec<i32>]) -> Tdd {
    let mut f = Tdd::one(home);
    for c in clauses {
        f = eng.and(&f, eng.clause(home, c.clone()).unwrap()).unwrap();
    }
    f
}

/// `f` with the variables `summed` names summed out and every subtree the
/// cap allows tabulated.
fn tabulated(eng: &Engine, mut f: Tdd, summed: &[u32]) -> Tdd {
    let _force = force_tables();
    eng.marginalize(&mut f, |v| summed.contains(&v.0)).unwrap();
    eng.reduce(&mut f, crate::reduce::ReductionPlan::default()).unwrap();
    f
}

/// The conjunction of `clauses` on `home`, tabulated after summing out
/// `summed`.
fn tabled(eng: &Engine, home: &Home, clauses: &[Vec<i32>], summed: &[u32]) -> Tdd {
    tabulated(eng, build(eng, home, clauses), summed)
}

fn tables_on() -> LimitConfig {
    LimitConfig::none().with_table_regions(Some(TableRegions::new(8)))
}

fn clauses(rng: &mut Lcg, vars: &[u32]) -> Vec<Vec<i32>> {
    (0..vars.len())
        .map(|_| {
            (0..2 + rng.below(2))
                .map(|_| {
                    let v = vars[rng.below(vars.len() as u64) as usize] as i32;
                    if rng.coin() { v } else { -v }
                })
                .collect()
        })
        .collect()
}

/// Random variables of `1..=n` split into those of f alone, of g alone and
/// shared, each operand's own summed at random: f's and g's variables and
/// summed ones.
#[expect(clippy::type_complexity, reason = "four lists of one test case")]
fn split(rng: &mut Lcg, n: u32) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)> {
    let mut own = (Vec::new(), Vec::new(), Vec::new());
    for v in 1..=n {
        match rng.below(3) {
            0 => own.0.push(v),
            1 => own.1.push(v),
            _ => own.2.push(v),
        }
    }
    if own.0.len() < 2 || own.1.is_empty() {
        return None;
    }
    let f_vars = own.0.iter().chain(&own.2).copied().collect();
    let g_vars = own.1.iter().chain(&own.2).copied().collect();
    let f_sum = own.0.iter().copied().filter(|_| rng.below(4) != 0).collect();
    let g_sum = own.1.iter().copied().filter(|_| rng.below(3) == 0).collect();
    Some((f_vars, g_vars, f_sum, g_sum))
}

/// Summing conjunctions with the spine and its wanted folds forced, on a
/// balanced vtree: f over the left half, all but one or two of it summed
/// and tabulated, and some of the right, g over the right, the right half summed in the conjunction,
/// so that f's table stands where g is the identity and the spine goes
/// down the right. No spine level under the root is a table level, lies
/// above one or in one, and the count is that of the expanded operands and
/// of brute force.
#[test]
fn a_spine_stays_off_table_levels() {
    let mut rng = Lcg::new(0x7ab1_e5e1);
    let (mut conjunctions, mut spines, mut tabled_spines) = (0, 0, 0);
    for round in 0..120u64 {
        let eng = Engine::new();
        let _tables = eng.limits().scope(tables_on());
        let n = 8 + 2 * rng.below(3) as u32;
        let home = Home::counted(Vtree::balanced(n)).unwrap();
        let (left, right): (Vec<u32>, Vec<u32>) = (1..=n).partition(|&v| v <= n / 2);
        let f_vars: Vec<u32> = left.iter().copied().chain(right.iter().copied().filter(|_| rng.coin())).collect();
        let live = 1 + rng.below(2) as usize;
        let (g_vars, f_sum, g_sum) = (right.clone(), left[live..].to_vec(), Vec::new());
        let (fc, gc) = (clauses(&mut rng, &f_vars), clauses(&mut rng, &g_vars));
        let (f, g) = crate::test_helpers::on_one(&eng, build(&eng, &home, &fc), build(&eng, &home, &gc));
        let f = tabulated(&eng, f, &f_sum);
        if !f.has_tables() {
            continue;
        }
        let g = tabulated(&eng, g, &g_sum);
        let both: Vec<Vec<i32>> = fc.iter().chain(&gc).cloned().collect();
        let truth = BigUint::from(brute_force_count(n, &both));
        let sum: Vec<u32> = (1..=n).filter(|v| f_sum.contains(v) || g_sum.contains(v) || right.contains(v)).collect();
        let s = |v: VarId| sum.contains(&v.0);
        let [fx, gx] = [&f, &g].map(|t| eng.expand_tables(t.clone()).unwrap());
        let expanded = eng.and_marginalizing_where(&fx, &gx, s).unwrap().model_count().unwrap();
        assert_eq!(expanded, truth, "round {round}: the expanded operands");
        for (a, b) in [(&f, &g), (&g, &f)] {
            let (got, logged) = super::spines_logged(|| {
                super::wanted_on(|| {
                    super::spine_on(|| {
                        let p = eng.and_marginalizing_where(a, b, s).unwrap();
                        [p.model_count().unwrap(), eng.and_model_count(a.clone(), b.clone(), s).unwrap()]
                    })
                })
            });
            assert!(got.iter().all(|c| *c == truth), "round {round}: {got:?}, expected {truth}");
            for spine in &logged {
                assert!(spine.crossing.is_empty(), "round {round}: spine levels at, above or in a table: {spine:?}");
                tabled_spines += usize::from(spine.tables > 0 && spine.levels > 1);
            }
            spines += logged.len();
            conjunctions += 1;
        }
    }
    eprintln!("{conjunctions} conjunctions, {spines} spines, {tabled_spines} beside a table");
    assert!(tabled_spines > 0, "no spine of a sweep with a table operand: {conjunctions} conjunctions, {spines} spines");
}

/// `and_restoring` of two borrowed table operands on projections of one
/// counted home, where the placement onto their union keeps one operand's
/// table and expands the other's, which spans a leaf the other operand
/// holds: the count of the expanded operands, and refused at each reserve
/// in turn, both operands handed back as given.
#[test]
fn restoring_conjunctions_keep_and_split_tables() {
    let mut rng = Lcg::new(0x7ab1_e5e2);
    let (mut cases, mut refusals) = (0, 0);
    for round in 0..400u64 {
        if cases == 6 {
            break;
        }
        let eng = Engine::new();
        let _tables = eng.limits().scope(tables_on());
        let n = 8 + rng.below(7) as u32;
        let home = Home::counted(Vtree::random(n, round)).unwrap();
        let Some((f_vars, g_vars, f_sum, g_sum)) = split(&mut rng, n) else { continue };
        let g_sum: Vec<u32> = g_vars.iter().copied().filter(|v| !f_vars.contains(v) && (g_sum.contains(v) || rng.coin())).collect();
        let (fc, gc) = (clauses(&mut rng, &f_vars), clauses(&mut rng, &g_vars));
        let (f, g) = (tabled(&eng, &home, &fc, &f_sum), tabled(&eng, &home, &gc, &g_sum));
        if !f.has_tables() || !g.has_tables() || std::sync::Arc::ptr_eq(f.vtree(), g.vtree()) {
            continue;
        }
        let union: Vec<VarId> = (1..=n).filter(|v| f_vars.contains(v) || g_vars.contains(v)).map(VarId).collect();
        let into = Vtree::projection(&home, union).unwrap();
        let split_by = |t: &Tdd| matches!(expanded_for_placement(&eng, Cow::Borrowed(t), &into), Ok(Cow::Owned(_)));
        if split_by(&f) == split_by(&g) {
            continue;
        }
        cases += 1;
        let [fx, gx] = [&f, &g].map(|t| eng.expand_tables(t.clone()).unwrap());
        let want = eng.and(&fx, &gx).unwrap().model_count().unwrap();
        let both: Vec<Vec<i32>> = fc.iter().chain(&gc).cloned().collect();
        assert_eq!(want, BigUint::from(brute_force_count(n, &both)), "round {round}: the expanded operands");
        let (f0, g0) = (f.clone(), g.clone());
        for (a, b) in [(&f, &g), (&g, &f)] {
            for k in 0u32.. {
                eng.refuse_nth_reserve(k);
                let outcome = eng.and_restoring(a, b);
                let pending = eng.limits().refusal_pending();
                eng.limits().grant_every_reserve();
                match outcome {
                    Ok(out) => {
                        assert_eq!(out.model_count().unwrap(), want, "round {round}, granted at {k}");
                        if pending {
                            break;
                        }
                    }
                    Err(refused) => {
                        assert!(same(&refused.f, a) && same(&refused.g, b), "round {round}, refused at {k}: an operand changed");
                        refusals += 1;
                    }
                }
                assert!(k < 10_000, "never granted");
            }
        }
        assert!(same(&f, &f0) && same(&g, &g0), "round {round}: an operand changed");
    }
    eprintln!("{cases} cases, {refusals} refusals");
    assert!(cases > 0 && refusals > 0, "{cases} cases, {refusals} refusals");
}
