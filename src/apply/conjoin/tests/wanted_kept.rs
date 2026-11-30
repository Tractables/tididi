//! Chains of pass and cross levels built on their wanted cells: random CNFs
//! on overlapping projections of random homes, conjoined plain and summing,
//! unweighted and weighted, give what the same conjunctions give with every
//! chain built whole, and meter the pairs they build.

use std::sync::Arc;

use super::{kept_off, wanted_kept, wanted_on};
use crate::diagram::{Arithmetic, LiteralWeights, RationalWeights, WeightValue, Weights};
use crate::test_helpers::rat;
use crate::vtree::rng::Lcg;
use crate::vtree::{Home, VarId, Vtree};
use crate::{Engine, Tdd};

fn clauses(vars: &[u32], count: usize, rng: &mut Lcg) -> Vec<Vec<i32>> {
    (0..count)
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

fn cnf(eng: &Engine, vtree: &Arc<Vtree>, clauses: &[Vec<i32>]) -> Tdd {
    let mut f = Tdd::one(&Home::new(Arc::clone(vtree)));
    for clause in clauses {
        f = eng.and_clause(f, clause).unwrap();
    }
    eng.minimize(&mut f).unwrap();
    f
}

/// `f` reading `1..=b` and `g` reading `1..=a` with `b+1..=n`, CNFs that
/// both hold clauses over the shared `1..=a`, on projections of `home`.
fn operands(eng: &Engine, home: &Home, (a, b, n): (u32, u32, u32), rng: &mut Lcg) -> (Tdd, Tdd) {
    let shared: Vec<u32> = (1..=a).collect();
    let fv: Vec<u32> = (1..=b).collect();
    let own: Vec<u32> = (b + 1..=n).collect();
    let gv: Vec<u32> = shared.iter().chain(&own).copied().collect();
    let base = clauses(&shared, shared.len() * 2 / 3, rng);
    let fc: Vec<_> = base.iter().cloned().chain(clauses(&fv, fv.len() / 2, rng)).collect();
    let gc: Vec<_> = base.iter().cloned().chain(clauses(&gv, gv.len() / 2, rng)).collect();
    let fp = Vtree::projection(home, fv.iter().map(|&v| VarId(v))).unwrap();
    let gp = Vtree::projection(home, gv.iter().map(|&v| VarId(v))).unwrap();
    (cnf(eng, &fp, &fc), cnf(eng, &gp, &gc))
}

fn signed(v: &WeightValue) -> f64 {
    match v {
        WeightValue::Log(s) => f64::from(s.sign) * s.ln_abs.exp(),
        WeightValue::Scaled(s) => s.to_f64(),
        _ => panic!("expected a bounded-precision value"),
    }
}

/// The count and value of `out`, compared with `whole`'s: exact domains
/// bitwise, floats to 1e-12 relative.
fn assert_same_answer(eng: &Engine, (out, whole): (&Tdd, &Tdd), summed: bool, arithmetic: Option<Arithmetic>, at: &str) {
    if !summed {
        assert!(eng.equivalent(out, whole).unwrap(), "{at}: another function");
    }
    if arithmetic.is_none() {
        assert_eq!(out.model_count().unwrap(), whole.model_count().unwrap(), "{at}: another count");
        return;
    }
    let (a, b) = (out.weighted_value().unwrap(), whole.weighted_value().unwrap());
    match arithmetic {
        Some(Arithmetic::SignedLog | Arithmetic::ScaledFloat) => {
            let (a, b) = (signed(a.as_ref().unwrap()), signed(b.as_ref().unwrap()));
            assert!((a - b).abs() <= 1e-12 * b.abs(), "{at}: {a} against {b}");
        }
        _ => assert_eq!(format!("{a:?}"), format!("{b:?}"), "{at}: another value"),
    }
}

/// A conjunction on a fresh engine, with the pairs it left in flight.
fn metered(run: impl Fn(&Engine) -> Tdd) -> (Tdd, u64) {
    let eng = Engine::new();
    let out = run(&eng);
    (out, eng.limits().meters().pairs_in_flight)
}

/// Every case: plain and summing out every variable, weighted or
/// not, against the conjunction with every chain whole. A chain level built
/// on its wanted cells builds fewer pairs than whole, and the meter, which
/// reads those levels' pairs off the route alone, holds no more than whole.
fn check(home: &Home, arithmetic: Option<Arithmetic>, (a, b, n): (u32, u32, u32), rng: &mut Lcg, at: &str) {
    let eng = Engine::new();
    let (f, g) = operands(&eng, home, (a, b, n), rng);
    for (x, y) in [(&f, &g), (&g, &f)] {
        for sum in [false, true] {
            let run = |eng: &Engine| match sum {
                false => eng.and_restoring(x, y).map_err(|r| r.error).unwrap(),
                true => eng.and_marginalizing_where(x, y, |_| true).unwrap(),
            };
            let (whole, whole_pairs) = kept_off(|| metered(run));
            let before = wanted_kept();
            let (out, pairs) = wanted_on(|| metered(run));
            let at = format!("{at}, summing {sum}");
            assert_same_answer(&eng, (&out, &whole), sum, arithmetic, &at);
            let kept = std::array::from_fn::<u64, 4, _>(|k| wanted_kept()[k] - before[k]);
            assert!(kept[0] == 0 || kept[1] < kept[2], "{at}: {kept:?}");
            assert!(pairs <= whole_pairs, "{at}: {pairs} pairs in flight against {whole_pairs} whole");
        }
    }
}

fn homes(seed: u64, n: u32) -> Vec<(Option<Arithmetic>, Home)> {
    let mut rng = Lcg::new(seed ^ 0x6b1d);
    let vtree = Vtree::random(n, seed);
    let values: Vec<_> = (0..n)
        .map(|_| LiteralWeights { negative: rat(1 + rng.below(7) as i64, 8), positive: rat(1 + rng.below(5) as i64, 6) })
        .collect();
    let mut homes = vec![(None, Home::new(Arc::new(vtree.clone())))];
    for arithmetic in [Arithmetic::ExactRational, Arithmetic::SignedLog, Arithmetic::ScaledFloat] {
        let weights = Weights::new(RationalWeights::from_literals(&values), arithmetic);
        homes.push((Some(arithmetic), Home::new(Arc::new(vtree.clone().with_weights(weights).unwrap()))));
    }
    homes
}

/// The differential, with cross and pass levels built on proper sets.
#[test]
fn a_chain_built_on_its_wanted_cells_conjoins_as_one_built_whole() {
    let n = 24u32;
    let before = wanted_kept();
    for seed in 0..24u64 {
        for (arithmetic, home) in homes(seed, n) {
            let mut rng = Lcg::new(seed ^ 0x51ed_270b);
            for (a, b) in [(8u32, 16u32), (12, 18), (6, 12)] {
                check(&home, arithmetic, (a, b, n), &mut rng, &format!("seed {seed} {arithmetic:?} split {a}/{b}"));
            }
        }
    }
    let [levels, wanted, cells, cross] = std::array::from_fn(|k| wanted_kept()[k] - before[k]);
    assert!(levels - cross > 20, "{levels} levels built on their wanted cells, {cross} of them cross levels");
    assert!(cross > 20, "{cross} cross levels built on their wanted cells");
    assert!(wanted < cells, "{wanted} wanted cells of {cells}");
}
