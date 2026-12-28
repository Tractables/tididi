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

/// Forced tables over random sums on counted homes, the function merge
/// forced too on odd seeds: the same counts, the invariants, and after
/// expansion the same count at every pinned assignment and the fusion
/// records of the levels outside the tables.
#[test]
fn forced_tables_match_the_table_free_run() {
    let mut with_tables = 0;
    let mut kept_records = 0;
    for seed in 0..400 {
        let eng = Engine::new();
        let (home, f, summed, n) = case(&eng, seed);
        let summable = |v: VarId| summed.contains(&v);
        let mut plain = f.clone();
        eng.marginalize(&mut plain, summable).unwrap();
        let mut tabled = f.clone();
        {
            let _force = super::force_tables();
            let merge = seed % 2 == 1;
            let _merge = merge.then(crate::reduce::force_function_merge);
            let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))).with_function_merge(merge));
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
        let roots = tabled.table_roots();
        for t in tabled.vtree.bottomup() {
            if roots.iter().all(|&r| r != t && !super::is_under(&tabled.vtree, t, r)) {
                assert_eq!(expanded.dirty.is_fused(t.0), tabled.dirty.is_fused(t.0), "seed {seed}: record of level {}", t.0);
                kept_records += usize::from(tabled.dirty.is_fused(t.0));
            }
        }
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
    assert!(kept_records > 0, "no fusion record outside a table");
}

/// One step of a chain: the conjunction of `f` with clause `c` by `op`,
/// summing what `summable` names.
fn step(eng: &Engine, f: &Tdd, c: &Tdd, op: u64, summable: &dyn Fn(VarId) -> bool) -> Tdd {
    match op {
        0 | 1 => eng.and_marginalizing_where(f, c, summable).unwrap(),
        2 => eng.and_marginalizing_where(c, f, summable).unwrap(),
        3 => {
            let mut out = eng.and(f, c).unwrap();
            eng.marginalize(&mut out, summable).unwrap();
            out
        }
        _ => eng.and(c, f).unwrap(),
    }
}

/// Forced tables, with the function merge forced too on odd seeds,
/// through random chains of summing conjunctions, conjunctions, sum-outs,
/// reductions and trims: after every step the same
/// count as the table-free run, and at the end the same count at
/// pinned assignments of the live variables.
#[test]
fn forced_table_chains_match_the_table_free_run() {
    let mut kept = 0;
    let (mut carried, mut folded, mut routed) = (0, 0, 0);
    for seed in 0..300 {
        let eng = Engine::new();
        let mut rng = Lcg::new(seed ^ 0x7ab1_e5c4);
        let n = 4 + rng.below(11) as u32;
        let home = Home::counted(Vtree::random(n, seed)).unwrap();
        let clauses: Vec<Vec<i32>> = (0..2 + rng.below(u64::from(n) * 2))
            .map(|_| {
                (0..1 + rng.below(3))
                    .map(|_| {
                        let v = 1 + rng.below(u64::from(n)) as i32;
                        if rng.coin() { v } else { -v }
                    })
                    .collect()
            })
            .collect();
        let chosen: Vec<bool> = (0..=n).map(|_| rng.below(3) != 0).collect();
        let mut last = vec![0usize; n as usize + 1];
        for (k, c) in clauses.iter().enumerate() {
            for &l in c {
                last[l.unsigned_abs() as usize] = k;
            }
        }
        let mut plain = Tdd::one(&home);
        let mut tabled = Tdd::one(&home);
        for (k, lits) in clauses.iter().enumerate() {
            let c = eng.clause(&home, lits.clone()).unwrap();
            let summable = |v: VarId| chosen[v.0 as usize] && last[v.0 as usize] <= k;
            let op = rng.below(6);
            plain = step(&eng, &plain, &c, op, &summable);
            {
                let _force = super::force_tables();
                let merge = seed % 2 == 1;
                let _merge = merge.then(crate::reduce::force_function_merge);
                let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))).with_function_merge(merge));
                tabled = step(&eng, &tabled, &c, op, &summable);
                eng.reduce(&mut tabled, crate::reduce::ReductionPlan::default()).unwrap();
                if rng.coin() {
                    eng.trim(&mut tabled, &home).unwrap();
                }
            }
            super::check_tables(&tabled).unwrap_or_else(|e| panic!("seed {seed} step {k}: {e}"));
            assert_eq!(tabled.model_count().unwrap(), plain.model_count().unwrap(), "seed {seed} step {k}: model count");
            assert_eq!(eng.is_sat(&tabled).unwrap(), eng.is_sat(&plain).unwrap(), "seed {seed} step {k}: satisfiable");
        }
        kept += usize::from(tabled.has_tables());
        let s = eng.limits().table_stats();
        (carried, folded, routed) = (carried + s.carried, folded + s.folded + s.folded_inside, routed + s.routed);
        let summed = |v: u32| chosen[v as usize];
        let mut rng = Lcg::new(seed);
        for _ in 0..4 {
            let mut cube = Tdd::one(&home);
            for v in (1..=n).filter(|&v| !summed(v)) {
                let lit = if rng.coin() { v as i32 } else { -(v as i32) };
                cube = eng.and(&cube, eng.clause(&home, [lit]).unwrap()).unwrap();
            }
            let x = eng.and(&tabled, &cube).unwrap().model_count().unwrap();
            let y = eng.and(&plain, &cube).unwrap().model_count().unwrap();
            assert_eq!(x, y, "seed {seed}: pinned count");
        }
    }
    eprintln!("chains: {kept} kept, {carried} carried, {folded} folded, {routed} routed");
    assert!(kept > 10, "only {kept} chains ended with a table");
    assert!(carried > 100 && folded > 5, "{carried} carried, {folded} folded");
}

/// Run `pass` on copies of `f` with its first reserve refused, then its
/// second, and on, until one is granted with the refusal pending. Every
/// attempt must succeed with the invariants (unnamed slots allowed: `f`
/// is not reduced) and the count of `f`.
/// Answers the attempts that changed less than the unrefused run did.
fn sweep_table_pass(eng: &Engine, f: &Tdd, pass: &dyn Fn(&mut Tdd) -> Result<(), crate::OperationError>) -> u32 {
    let want = f.model_count().unwrap();
    let mut full = f.clone();
    pass(&mut full).unwrap();
    let mut skipped = 0;
    for n in 0u32.. {
        let mut s = f.clone();
        eng.refuse_nth_reserve(n);
        let got = pass(&mut s);
        let pending = eng.limits().refusal_pending();
        eng.limits().grant_every_reserve();
        got.unwrap_or_else(|e| panic!("reserve {n}: {e:?}"));
        super::check_tables_with(&s, false).unwrap_or_else(|e| panic!("reserve {n}: {e}"));
        assert_eq!(s.model_count().unwrap(), want, "reserve {n}: model count");
        if pending {
            break;
        }
        skipped += u32::from(s.table_words() != full.table_words());
    }
    skipped
}

/// A refused reservation in tabulation or in the slot prune skips that
/// table: the pass goes through with the same count, a skipped prune
/// leaving its slots for the next reduction.
#[test]
fn refused_table_work_is_skipped() {
    let knob = TableRegions::new(8);
    let (mut tabulated, mut pruned) = (0, 0);
    for seed in 0..80 {
        let eng = Engine::new();
        let (home, f, summed, n) = case(&eng, seed);
        let _force = super::force_tables();
        let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(knob)));
        let mut s = f.clone();
        eng.marginalize(&mut s, |v| summed.contains(&v)).unwrap();
        if !super::tables_allowed(&s) {
            continue;
        }
        tabulated += sweep_table_pass(&eng, &s, &|t| super::tabulate(&eng, t, knob, &[]).map(|_| ()));
        eng.reduce(&mut s, crate::reduce::ReductionPlan::default()).unwrap();
        if !s.has_tables() {
            continue;
        }
        let Some(v) = (1..=n).find(|&v| !summed.contains(&VarId(v))) else { continue };
        let lit = eng.clause(&home, [v as i32]).unwrap();
        let g = eng.and(&s, &lit).unwrap();
        pruned += sweep_table_pass(&eng, &g, &|t| super::prune_table_slots(eng.limits(), t));
    }
    assert!(tabulated > 10 && pruned > 0, "{tabulated} tabulations and {pruned} prunes skipped");
}

/// The clause over `n` variables on a linear counted home with variables
/// 4 to `n` summed: without tables, and with them forced (a table over
/// two live leaves).
fn clause_table(eng: &Engine, n: u32) -> (Home, Tdd, Tdd) {
    let home = Home::counted(Vtree::linear(n)).unwrap();
    let f = eng.clause(&home, (1..=n as i32).collect::<Vec<i32>>()).unwrap();
    let mut plain = f.clone();
    eng.marginalize(&mut plain, |v| v.0 >= 4).unwrap();
    let mut t = f;
    {
        let _force = super::force_tables();
        let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))));
        eng.marginalize(&mut t, |v| v.0 >= 4).unwrap();
        eng.reduce(&mut t, crate::reduce::ReductionPlan::default()).unwrap();
    }
    assert!(t.has_tables());
    (home, plain, t)
}

/// `and_model_count` with a table operand counts the conjunction, the
/// other operand touching the table or not, in both orders.
#[test]
fn and_model_count_reads_tables() {
    let eng = Engine::new();
    let (home, plain, t) = clause_table(&eng, 34);
    let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))));
    for (lit, sum) in [(3, 0), (1, 0), (-3, 2), (2, 2), (1, 1)] {
        let c = eng.clause(&home, [lit]).unwrap();
        let s = |v: VarId| v.0 == sum;
        let want = eng.and(&plain, &c).map(|mut p| {
            eng.marginalize(&mut p, s).unwrap();
            p.model_count().unwrap()
        });
        let want = want.unwrap();
        assert_eq!(eng.and_model_count(t.clone(), c.clone(), s).unwrap(), want, "{lit} summing {sum}");
        assert_eq!(eng.and_model_count(c, t.clone(), s).unwrap(), want, "{lit} summing {sum}, swapped");
    }
}

/// `and_clause` on a table diagram counts as on the table-free one and
/// keeps a table the clause does not read.
#[test]
fn and_clause_keeps_unread_tables() {
    let eng = Engine::new();
    let (_, plain, t) = clause_table(&eng, 34);
    let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))));
    for (lits, kept) in [(vec![1], true), (vec![-1], true), (vec![-2, 3], false), (vec![1, -3], false)] {
        let want = eng.and_clause(plain.clone(), &lits).unwrap().model_count().unwrap();
        let got = eng.and_clause(t.clone(), &lits).unwrap();
        assert_eq!(got.model_count().unwrap(), want, "{lits:?}");
        if kept {
            assert!(got.has_tables(), "{lits:?}: the table is expanded");
        }
    }
}

/// `and_clause` and `and` with a clause on a diagram whose table was
/// expanded and not made again, holding sums as coefficients over a
/// summed child: the counts of the table-free diagram, with each
/// coefficient folded into a value rather than written as copies, so the
/// answer stays a few pairs where a word is 2^19 and where it is past
/// 2^31.
#[test]
fn a_clause_on_expanded_words_folds_the_coefficients() {
    let eng = Engine::new();
    for n in [22, 38] {
        let (home, plain, t) = clause_table(&eng, n);
        let x3 = eng.clause(&home, [3]).unwrap();
        let mut touched = [eng.and(&t, &x3).unwrap(), eng.expand_tables(t.clone()).unwrap()];
        for u in &mut touched {
            eng.reduce(u, crate::reduce::ReductionPlan::default()).unwrap();
            assert!(!u.has_tables() && u.has_pair_counts(), "{n}: a column and no table");
        }
        let [anded, expanded] = touched;
        let anded_plain = eng.and(&plain, &x3).unwrap();
        for (u, p) in [(&anded, &anded_plain), (&expanded, &plain)] {
            for lits in [vec![-1, 2], vec![1], vec![-3]] {
                let want = eng.and_clause(p.clone(), &lits).unwrap().model_count().unwrap();
                let c = eng.clause(&home, &lits[..]).unwrap();
                let before = crate::reduce::tests::count_column::expanded_levels();
                let got = [eng.and_clause(u.clone(), &lits).unwrap(), eng.and(u, &c).unwrap()];
                assert_eq!(crate::reduce::tests::count_column::expanded_levels(), before, "{n}: {lits:?}: copies written");
                for g in got {
                    assert_eq!(g.model_count().unwrap(), want, "{n}: {lits:?}");
                    assert!(g.pair_count() <= 2 * n as usize, "{n}: {lits:?}: {} pairs", g.pair_count());
                }
            }
        }
    }
}

/// A fold of coefficients into a summed child refused at any
/// reservation leaves the diagram counting as before, its column in
/// place.
#[test]
fn a_refused_fold_keeps_the_diagram() {
    let eng = Engine::new();
    let (home, _, t) = clause_table(&eng, 38);
    let x3 = eng.clause(&home, [3]).unwrap();
    let mut u = eng.and(&t, &x3).unwrap();
    eng.reduce(&mut u, crate::reduce::ReductionPlan::default()).unwrap();
    let want = u.model_count().unwrap();
    let mut refused = 0;
    for n in 0u32.. {
        let mut s = u.clone();
        eng.refuse_nth_reserve(n);
        let got = s.expand_pair_counts(eng.limits());
        let pending = eng.limits().refusal_pending();
        eng.limits().grant_every_reserve();
        if got.is_err() {
            refused += 1;
            assert!(s.has_pair_counts(), "reserve {n}: the column is gone");
        }
        assert_eq!(s.model_count().unwrap(), want, "reserve {n}: model count");
        if pending {
            break;
        }
    }
    assert!(refused > 0);
}

/// The readers that keep a column per level refuse a table diagram
/// instead of reading a table level's nodes.
#[test]
fn column_readers_refuse_tables() {
    use crate::query::{PinSemantics, Retention};
    let eng = Engine::new();
    let (_, _, t) = clause_table(&eng, 34);
    let table = |e: crate::OperationError| matches!(e, crate::OperationError::TableLevel(_));
    assert!(eng.counter_with(&t, Retention::Frontier, PinSemantics::Evidence).is_err_and(table));
    assert!(eng.node_counts_u128(&t).is_err_and(table));
    let mut s = t.clone();
    assert!(eng.attach_level_counts(&mut s).is_err_and(table));
    assert_eq!(s.model_count().unwrap(), t.model_count().unwrap());
}

/// `restrict_to_care` reads a table diagram as its expansion. Twelve
/// variables keep every word below the copies an expansion can write.
#[test]
fn restrict_to_care_reads_tables() {
    use crate::apply::RestrictionOutcome;
    let eng = Engine::new();
    let (home, plain, t) = clause_table(&eng, 12);
    let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))));
    for lits in [[1, 2], [-1, -3], [3, 3]] {
        let care = eng.clause(&home, lits).unwrap();
        let want = eng.and(&plain, &care).unwrap().model_count().unwrap();
        let got = match eng.restrict_to_care(t.clone(), &care) {
            Ok(RestrictionOutcome::Unchanged(g) | RestrictionOutcome::Shrunk(g)) => eng.and(&g, &care).unwrap().model_count().unwrap(),
            Ok(RestrictionOutcome::Unsatisfiable(_)) => 0u32.into(),
            Err(e) => panic!("{lits:?}: {e:?}"),
        };
        assert_eq!(got, want, "care {lits:?}");
    }
}

/// A sum-out refused while it expands or folds a table leaves a diagram
/// that holds the invariants and counts as before: summing out keeps a
/// counted diagram's model count.
#[test]
fn refused_expansion_or_fold_keeps_the_diagram() {
    let eng = Engine::new();
    let (_, _, t) = clause_table(&eng, 12);
    let want = t.model_count().unwrap();
    let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))));
    let mut refused = 0;
    for sum in [&|v: VarId| v.0 == 2, &|v: VarId| v.0 == 3, &|v: VarId| v.0 == 2 || v.0 == 3] as [&dyn Fn(VarId) -> bool; 3] {
        for n in 0u32.. {
            let mut s = t.clone();
            eng.refuse_nth_reserve(n);
            let got = eng.marginalize(&mut s, sum);
            let pending = eng.limits().refusal_pending();
            eng.limits().grant_every_reserve();
            refused += u32::from(got.is_err());
            super::check_tables_with(&s, false).unwrap_or_else(|e| panic!("reserve {n}: {e}"));
            assert_eq!(s.model_count().unwrap(), want, "reserve {n}: model count");
            if pending {
                break;
            }
        }
    }
    assert!(refused > 0);
}

/// An entry that needs every level's nodes refuses a table diagram
/// naming a table root.
#[test]
fn structure_entries_name_a_table() {
    let eng = Engine::new();
    let (_, _, t) = clause_table(&eng, 12);
    let root = t.table_roots()[0];
    assert_eq!(eng.negate(&t).unwrap_err(), crate::OperationError::TableLevel(root));
    assert_eq!(eng.or(t.clone(), t).unwrap_err(), crate::OperationError::TableLevel(root));
}

/// The public level readers refuse a table level, which holds no nodes,
/// and read every other level as stored; after expansion every level
/// reads.
#[test]
fn level_readers_refuse_a_table_level() {
    let eng = Engine::new();
    let (_, _, t) = clause_table(&eng, 12);
    let root = t.table_roots()[0];
    assert_eq!(t.levels().unwrap_err(), crate::OperationError::TableLevel(root));
    let mut tables = 0;
    for u in t.vtree().bottomup() {
        let stored = t.stored_level(u);
        match stored.is_table() {
            true => {
                tables += 1;
                assert_eq!(t.level(u).unwrap_err(), crate::OperationError::TableLevel(u));
                assert_eq!(t.level_view(u).unwrap_err(), crate::OperationError::TableLevel(u));
            }
            false => {
                assert!(std::ptr::eq(t.level(u).unwrap(), stored));
                assert!(std::ptr::eq(t.level_view(u).unwrap().level(), stored));
            }
        }
    }
    assert!(tables > 0);
    let plain = eng.expand_tables(t.clone()).unwrap();
    assert_eq!(plain.levels().unwrap().len(), plain.vtree().num_nodes());
    assert!(plain.vtree().bottomup().all(|u| plain.level(u).is_ok()));
}

/// A table over a node whose leaves are all summed, made by a
/// conjunction that puts two summed leaves under a new node; the table
/// is expanded for an operand with a leaf under it that the diagram
/// lacks, which leaves that node an internal summed level, and the
/// diagram is placed onto the wider projection. The conjunction and the
/// summing conjunction count as without tables, in both orders.
#[test]
fn an_expanded_operand_is_placed() {
    let eng = Engine::new();
    let home = Home::counted(Vtree::linear(5)).unwrap();
    let summed_side = |lits: &[i32], v: u32| {
        let mut f = eng.clause(&home, lits.to_vec()).unwrap();
        eng.marginalize(&mut f, |u| u.0 == v).unwrap();
        f
    };
    let (f, g) = (summed_side(&[1, 2, 4], 4), summed_side(&[-1, -2, 5], 5));
    let plain = eng.and(&f, &g).unwrap();
    let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))));
    let mut t = eng.and(&f, &g).unwrap();
    {
        let _force = super::force_tables();
        eng.reduce(&mut t, crate::reduce::ReductionPlan::default()).unwrap();
    }
    let a = super::live_counts(&t);
    let roots = t.table_roots();
    assert!(
        roots.iter().any(|&r| t.vtree.bottomup().any(|u| !t.vtree.node(u).is_leaf() && a[u.idx()] == 0 && super::is_under(&t.vtree, u, r))),
        "no table over a node with only summed leaves"
    );
    for lits in [vec![3], vec![-3, 1], vec![3, -2]] {
        let c = eng.clause(&home, lits.clone()).unwrap();
        let s = |v: VarId| v.0 == 3;
        let want = eng.and(&plain, &c).unwrap();
        let mut want_summed = want.clone();
        eng.marginalize(&mut want_summed, s).unwrap();
        for (x, y) in [(&t, &c), (&c, &t)] {
            let got = eng.and(x, y).unwrap_or_else(|e| panic!("{lits:?}: {e}"));
            assert_eq!(got.model_count().unwrap(), want.model_count().unwrap(), "{lits:?}");
            let got = eng.and_marginalizing_where(x, y, s).unwrap_or_else(|e| panic!("{lits:?} summed: {e}"));
            assert_eq!(got.model_count().unwrap(), want_summed.model_count().unwrap(), "{lits:?} summed");
        }
    }
}

/// The cut's factors: gain 1 allows every root gain 4 does.
#[test]
fn a_looser_gain_keeps_the_tables() {
    let (mut strict, mut loose) = (0, 0);
    for seed in 0..40 {
        let eng = Engine::new();
        let (_, f, summed, _) = case(&eng, seed);
        let mut s = f.clone();
        eng.marginalize(&mut s, |v| summed.contains(&v)).unwrap();
        if !super::tables_allowed(&s) || !s.has_marginal_level() {
            continue;
        }
        let a = super::live_counts(&s);
        let four = super::choose_roots(&s, TableRegions::new(8).with_cut(4, 4), &a, &[]);
        let one = super::choose_roots(&s, TableRegions::DEFAULT, &a, &[]);
        let covered = |t: crate::vtree::VtreeIdx| one.iter().any(|&u| u == t || super::is_under(&s.vtree, t, u));
        assert!(four.iter().all(|&t| covered(t)), "seed {seed}");
        strict += four.len();
        loose += one.len();
    }
    assert!(loose >= strict, "{loose} roots at gain 1, {strict} at gain 4");
}

/// A keyed root of a small diagram keeps every table root off itself,
/// its subtree and its ancestors; the other roots stay.
#[test]
fn keyed_roots_stay_pairs() {
    let mut kept = 0;
    for seed in 0..40 {
        let eng = Engine::new();
        let (_, f, summed, _) = case(&eng, seed);
        let mut s = f.clone();
        eng.marginalize(&mut s, |v| summed.contains(&v)).unwrap();
        if !super::tables_allowed(&s) || !s.has_marginal_level() {
            continue;
        }
        let a = super::live_counts(&s);
        let knob = TableRegions::DEFAULT;
        let all = super::choose_roots(&s, knob, &a, &[]);
        let Some(&k) = all.first() else { continue };
        assert!(s.pair_count() as u64 <= crate::reduce::FUNCTION_MERGE_MAX_PAIRS);
        let rest = super::choose_roots(&s, knob, &a, &[k]);
        let near = |t: crate::vtree::VtreeIdx| t == k || super::is_under(&s.vtree, t, k) || super::is_under(&s.vtree, k, t);
        assert!(rest.iter().all(|&t| !near(t)), "seed {seed}");
        assert_eq!(rest, all.iter().copied().filter(|&t| t != k).collect::<Vec<_>>(), "seed {seed}");
        kept += 1;
    }
    assert!(kept > 5, "{kept} cases");
}

/// The counters: slots after interning at most the nodes before it; an
/// operand expansion counted once; a conjunction with a table operand
/// counted.
#[test]
fn table_counters_add_up() {
    let eng = Engine::new();
    let (home, _, t) = clause_table(&eng, 12);
    let s0 = eng.limits().table_stats();
    assert!(s0.root_slots > 0 && s0.root_slots <= s0.root_nodes);
    let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))));
    let lit = eng.clause(&home, [2]).unwrap();
    eng.and(&t, &lit).unwrap();
    let s = eng.limits().table_stats();
    assert_eq!(s.expanded_for_operand - s0.expanded_for_operand, 1);
    assert_eq!(s.table_conjunctions - s0.table_conjunctions, 1);
    assert!(s.reexpanded_pairs <= s.tabulated_pairs);
}

/// A table root, the vtree root's child joining balanced subtrees over
/// two live and 68 summed variables, whose entries pass 2^64, tabled
/// (its words take the wide lane) or keyed by the function merge: the
/// count and the count at every assignment of the four live variables
/// are the table-free run's.
#[test]
fn a_root_past_two_to_the_64_counts_as_the_plain_sum() {
    let n = 72u32;
    let over = |r: std::ops::RangeInclusive<u32>| Vtree::balanced_over(&r.map(VarId).collect::<Vec<_>>()).unwrap();
    let inner = Vtree::join(&over(3..=4), &over(5..=n)).unwrap();
    let home = Home::counted(Vtree::join(&over(1..=2), &inner).unwrap()).unwrap();
    let eng = Engine::new();
    let mut f = eng.clause(&home, (1..=n as i32).collect::<Vec<_>>()).unwrap();
    for c in [vec![1, 2], vec![-1, 3, 9], vec![2, -3, 4], vec![-2, -4, 40], vec![-5, 6], vec![7, -8, 4], vec![-60, 61, -3]] {
        f = eng.and(&f, eng.clause(&home, c).unwrap()).unwrap();
    }
    let tail = |v: VarId| v.0 > 4;
    let mut plain = f.clone();
    eng.marginalize(&mut plain, tail).unwrap();
    for merge in [false, true] {
        let mut tabled = f.clone();
        let keyed = eng.limits().function_merge_stats().roots;
        {
            let _force = super::force_tables();
            let _merge = merge.then(crate::reduce::force_function_merge);
            let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))).with_function_merge(merge));
            eng.marginalize(&mut tabled, tail).unwrap();
            eng.reduce(&mut tabled, crate::reduce::ReductionPlan::default()).unwrap();
        }
        super::check_tables(&tabled).unwrap();
        if merge {
            assert!(eng.limits().function_merge_stats().roots > keyed, "the merge keyed the root");
        } else {
            let wide = tabled.table_roots().iter().any(|&t| tabled.levels[t.idx()].table().is_some_and(|tab| tab.wide.is_some()));
            assert!(wide, "a table root with wide words");
        }
        assert_eq!(tabled.model_count().unwrap(), plain.model_count().unwrap(), "merge {merge}");
        let expanded = eng.expand_tables(tabled).unwrap();
        for y in 0..16i32 {
            let mut cube = Tdd::one(&home);
            for v in 1..=4i32 {
                cube = eng.and(&cube, eng.clause(&home, [if y >> (v - 1) & 1 == 1 { v } else { -v }]).unwrap()).unwrap();
            }
            let x = eng.and(&expanded, &cube).unwrap().model_count().unwrap();
            assert_eq!(x, eng.and(&plain, &cube).unwrap().model_count().unwrap(), "merge {merge}, assignment {y}");
        }
    }
}

/// A tabulation whose `u64` pass first passes 2^64 at a structural level
/// and then meets a table root with wide words: the `u128` pass starts at
/// the first of them, and the count and the count at every assignment of
/// the live variables are the table-free run's.
#[test]
fn a_wide_table_root_after_a_wide_level_resumes_at_the_first() {
    let over = |r: std::ops::RangeInclusive<u32>| Vtree::balanced_over(&r.map(VarId).collect::<Vec<_>>()).unwrap();
    let left = Vtree::join(&over(2..=3), &over(4..=73)).unwrap();
    let right = Vtree::join(&over(74..=75), &over(76..=143)).unwrap();
    let home = Home::counted(Vtree::join(&over(1..=1), &Vtree::join(&left, &right).unwrap()).unwrap()).unwrap();
    let eng = Engine::new();
    let mut f = eng.clause(&home, (1..=143).collect::<Vec<_>>()).unwrap();
    for c in [vec![-1, 2], vec![-2, 3, 9], vec![3, -74, 80], vec![-1, 75, -100], vec![-3, -75, 40]] {
        f = eng.and(&f, eng.clause(&home, c).unwrap()).unwrap();
    }
    let first = |v: VarId| v.0 > 75;
    let second = |v: VarId| (4..=73).contains(&v.0);
    let c = eng.clause(&home, [2, -3, 4]).unwrap();
    let mut plain = f.clone();
    eng.marginalize(&mut plain, first).unwrap();
    let plain = eng.and_marginalizing_where(&plain, &c, second).unwrap();
    let mut tabled = f;
    {
        let _force = super::force_tables();
        let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))));
        eng.marginalize(&mut tabled, first).unwrap();
        eng.reduce(&mut tabled, crate::reduce::ReductionPlan::default()).unwrap();
        assert!(tabled.table_roots().iter().any(|&t| tabled.levels[t.idx()].table().is_some_and(|tab| tab.wide.is_some())));
        tabled = eng.and_marginalizing_where(&tabled, &c, second).unwrap();
        eng.reduce(&mut tabled, crate::reduce::ReductionPlan::default()).unwrap();
    }
    super::check_tables(&tabled).unwrap();
    assert_eq!(tabled.model_count().unwrap(), plain.model_count().unwrap());
    let expanded = eng.expand_tables(tabled).unwrap();
    let live = [1i32, 2, 3, 74, 75];
    for y in 0..1 << live.len() {
        let mut cube = Tdd::one(&home);
        for (k, &v) in live.iter().enumerate() {
            cube = eng.and(&cube, eng.clause(&home, [if y >> k & 1 == 1 { v } else { -v }]).unwrap()).unwrap();
        }
        let x = eng.and(&expanded, &cube).unwrap().model_count().unwrap();
        assert_eq!(x, eng.and(&plain, &cube).unwrap().model_count().unwrap(), "assignment {y}");
    }
}

/// An expanded table whose words reach 2^31 and more, as the narrower
/// operand of a conjunction that sums its root: the counts of the
/// table-free run, in both operand orders.
#[test]
fn wide_expanded_words_fold_when_summed() {
    let eng = Engine::new();
    let n = 38u32;
    let home = Home::counted(Vtree::linear(n)).unwrap();
    let all: Vec<i32> = (1..=n as i32).collect();
    let f = eng.clause(&home, all).unwrap();
    let tail = |v: VarId| v.0 > 3;
    let mut plain = f.clone();
    eng.marginalize(&mut plain, tail).unwrap();
    let mut tabled = f;
    {
        let _force = super::force_tables();
        let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))));
        eng.marginalize(&mut tabled, tail).unwrap();
        eng.reduce(&mut tabled, crate::reduce::ReductionPlan::default()).unwrap();
    }
    assert!(tabled.has_tables());
    let expanded = eng.expand_tables(tabled).unwrap();
    let mut wider = Tdd::one(&home);
    for c in [[1, 2], [-1, 3], [2, -3], [-2, 3]] {
        wider = eng.and(&wider, eng.clause(&home, c).unwrap()).unwrap();
    }
    let everything = |_: VarId| true;
    for (a, b) in [(&wider, &expanded), (&expanded, &wider)] {
        let x = eng.and_marginalizing_where(a, b, everything).unwrap().model_count().unwrap();
        let y = eng.and_marginalizing_where(&wider, &plain, everything).unwrap().model_count().unwrap();
        assert_eq!(x, y);
    }
}

/// The internal summed-out levels of `f` outside its tables. On a projection
/// there is none: each is a region.
fn open_levels(f: &Tdd) -> usize {
    let roots = f.table_roots();
    f.vtree.internal_bottomup_slice().iter()
        .filter(|&&t| f.levels[t.idx()].is_marginal() && !roots.iter().any(|&r| super::is_under(&f.vtree, t, r)))
        .count()
}

/// The conjunction of the positive literals of the variables of `1..=n` that
/// are not in `summed`.
fn cube_of_kept(eng: &Engine, home: &Home, summed: &[VarId], n: u32) -> Tdd {
    eng.cube(home, (1..=n).filter(|&v| !summed.contains(&VarId(v))).map(|v| v as i32)).unwrap()
}

/// A table keeps an own node whose leaves are all summed out. Expanded, the
/// node is a level of one node and not a summed-out level that is no region,
/// so the diagram is reduced, conjoined and summed out like any other.
#[test]
fn an_expanded_diagram_has_every_summed_level_at_a_region() {
    let (mut tabled, mut over_summed) = (0, 0);
    for seed in 0..1500 {
        let eng = Engine::new();
        let (home, f, summed, n) = case(&eng, seed);
        let want = f.model_count().unwrap();
        let mut g = f;
        {
            let merge = seed % 2 == 1;
            let _force = super::force_tables();
            let _merge = merge.then(crate::reduce::force_function_merge);
            let _knob = eng.limits().scope(LimitConfig::none().with_table_regions(Some(TableRegions::new(8))).with_function_merge(merge));
            eng.marginalize(&mut g, |v| summed.contains(&v)).unwrap();
            eng.reduce(&mut g, crate::reduce::ReductionPlan::default()).unwrap();
        }
        if !g.has_tables() {
            continue;
        }
        tabled += 1;
        let live = super::live_counts(&g);
        over_summed += u32::from(g.vtree.internal_bottomup_slice().iter().any(|&u| g.levels[u.idx()].is_table() && live[u.idx()] == 0));
        let cube = cube_of_kept(&eng, &home, &summed, n);
        let cut = eng.and(&g, &cube).unwrap().model_count().unwrap();
        let x = eng.expand_tables(g).unwrap();
        assert_eq!(open_levels(&x), 0, "seed {seed}");
        assert_eq!(x.model_count().unwrap(), want, "seed {seed}");
        assert_eq!(eng.and(&x, &cube).unwrap().model_count().unwrap(), cut, "seed {seed}");
        let mut reduced = x.clone();
        eng.reduce(&mut reduced, crate::reduce::ReductionPlan::default()).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert_eq!(reduced.model_count().unwrap(), want, "seed {seed}");
        let mut all = x;
        eng.marginalize(&mut all, |_| true).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert_eq!(all.model_count().unwrap(), want, "seed {seed}");
    }
    assert!(tabled > 200 && over_summed > 0, "{tabled} with tables, {over_summed} with a node over summed leaves");
}

/// A sum-out refused at any reserve, or stopped at any poll, keeps the count
/// and leaves every summed-out level at a region: the diagram is reduced and
/// conjoined, and the same sum-out again finishes it.
#[test]
fn a_refused_sum_out_is_finished_by_a_retry() {
    use crate::limits::{StopCallback, StopDecision};
    let (mut refused, mut stopped, mut begun, mut tabled) = (0, 0, 0, 0);
    for seed in 0..60 {
        for tables in [false, true] {
            for stop in [false, true] {
                let eng = Engine::new();
                eng.limits().pin_reduce_poll_stride(Some(1));
                let (home, f, summed, n) = case(&eng, seed);
                let want = f.model_count().unwrap();
                let cube = cube_of_kept(&eng, &home, &summed, n);
                let cut = eng.and(&f, &cube).unwrap().model_count().unwrap();
                let _force = tables.then(super::force_tables);
                let knob = LimitConfig::none().with_table_regions(tables.then(|| TableRegions::new(8)));
                let _knob = eng.limits().scope(knob.clone());
                let mut f = f;
                if tables {
                    // Half of the sum-out first, for the refused one to meet
                    // the tables its reduction makes.
                    let half = &summed[..summed.len() / 2];
                    eng.marginalize(&mut f, |v| half.contains(&v)).unwrap();
                    eng.reduce(&mut f, crate::reduce::ReductionPlan::default()).unwrap();
                    tabled += u32::from(f.has_tables());
                }
                for at in 0u32.. {
                    let mut g = f.clone();
                    let got = if stop {
                        let polls = std::sync::atomic::AtomicU32::new(0);
                        let decide = move |_: &_, _| match polls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= at {
                            true => StopDecision::Stop,
                            false => StopDecision::Continue,
                        };
                        let _stop = eng.limits().scope(knob.clone().with_stop_callback(Some(StopCallback::new(decide))));
                        eng.marginalize(&mut g, |v| summed.contains(&v))
                    } else {
                        eng.refuse_nth_reserve(at);
                        eng.marginalize(&mut g, |v| summed.contains(&v))
                    };
                    let last = if stop { got.is_ok() } else { eng.limits().refusal_pending() };
                    eng.limits().grant_every_reserve();
                    let what = format!("seed {seed}, tables {tables}, stop {stop}, at {at}: {got:?}");
                    assert_eq!(open_levels(&g), 0, "{what}");
                    assert_eq!(g.model_count().unwrap(), want, "{what}");
                    if got.is_err() {
                        *if stop { &mut stopped } else { &mut refused } += 1;
                        begun += u32::from(g.has_marginal_level());
                        assert_eq!(eng.and(&g, &cube).unwrap().model_count().unwrap(), cut, "{what}");
                        let mut reduced = g.clone();
                        eng.reduce(&mut reduced, crate::reduce::ReductionPlan::default()).unwrap_or_else(|e| panic!("{what}, reduced: {e}"));
                        assert_eq!(reduced.model_count().unwrap(), want, "{what}, reduced");
                        eng.marginalize(&mut g, |v| summed.contains(&v)).unwrap_or_else(|e| panic!("{what}, again: {e}"));
                        assert_eq!(g.model_count().unwrap(), want, "{what}, again");
                        assert!(!g.vtree.bottomup().any(|t| g.vtree.node(t).is_var_leaf() && summed.contains(&g.vtree.leaf_var(t))), "{what}: not finished");
                    }
                    if last {
                        break;
                    }
                }
            }
        }
    }
    assert!(refused > 100 && stopped > 100 && begun > 50 && tabled > 20, "{refused} refused, {stopped} stopped, {begun} of them begun, {tabled} with tables");
}
