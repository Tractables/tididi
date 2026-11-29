//! Levels that read a complete child side by arithmetic, checked against
//! the grid reads they replace: the same diagram, the same work, and the
//! output-pair meter where the grid route has it; and sparse levels that
//! join a complete child by arithmetic, checked against the scatter over its
//! listed cells.

use crate::vtree::Home;
use super::*;
use crate::Engine;
use crate::limits::{LimitConfig, SparseRoute, StopAt, StopRules};
use crate::test_helpers::check::check_no_false_nodes_in_levels;
use crate::test_helpers::{assert_canonical, assert_same_shape, rand_conj_over, same_as_stored, Lcg};
use crate::vtree::Vtree;

/// A random function of `vars`, minimized, on `vtree`.
fn function_of(vtree: &crate::vtree::Home, vars: &[u32], rng: &mut Lcg) -> Tdd {
    let mut f = rand_conj_over(vtree, vars, 10, 3, false, rng);
    f.minimize().unwrap();
    f
}

/// Conjoin `f` and `g` on a fresh engine, reading every child side from the
/// grid when `grid` holds, under a stop at `floor` output pairs when given:
/// the result and the work units it took.
fn conjoin(f: &Tdd, g: &Tdd, grid: bool, floor: Option<u64>) -> (Result<Tdd, OperationError>, u64) {
    let eng = Engine::new();
    let run = || {
        let rules = StopRules { unconditional: None, after_pairs: floor.map(|p| (p, StopAt::WorkUnits(0))) };
        let _scope = eng.limits().scope(LimitConfig::none().with_stop_rules(rules));
        eng.and(f.clone(), g.clone())
    };
    let out = if grid { grid_lookups(run) } else { run() };
    (out, eng.limits().work_units())
}

/// Require `run(false, floor)` to match the oracle `run(true, floor)` in both
/// diagram and work units at `floor = None` and across a geometric sweep of
/// output-pair stop floors up to `4 * total_pairs`.
fn assert_agrees_across_pair_floors(
    run: impl Fn(bool, Option<u64>) -> (Result<Tdd, OperationError>, u64),
    what: &str,
) -> Tdd {
    let (oracle, oracle_work) = run(true, None);
    let (out, work) = run(false, None);
    let (oracle, out) = (oracle.unwrap(), out.unwrap());
    assert_canonical(&out);
    assert!(is_self_conjunction(&out, &oracle), "{what}: built another diagram");
    assert_eq!(work, oracle_work, "{what}: did other work");
    let total: usize = out.levels.iter().map(|l| l.pairs.len()).sum();
    let mut floor = 1u64;
    while floor <= 4 * total as u64 {
        let (oracle, oracle_work) = run(true, Some(floor));
        let (stopped, work) = run(false, Some(floor));
        assert_eq!(stopped.is_ok(), oracle.is_ok(), "{what}: a stop at {floor} pairs fell differently");
        assert_eq!(work, oracle_work, "{what}: a stop at {floor} pairs fell at other work");
        floor = floor * 3 / 2 + 1;
    }
    out
}

/// Conjoin `f` and `g` both ways and require the same diagram and the same
/// work; then, under a stop at each output-pair floor up to the result's
/// size, the same stop at the same work. Returns the conjunction.
fn same_both_ways(f: &Tdd, g: &Tdd) -> Tdd {
    assert_agrees_across_pair_floors(|grid, floor| conjoin(f, g, grid, floor), "the arithmetic lookups")
}

/// `f` over the odd variables and `g` over the even ones of a balanced
/// vtree: every product of two of their nodes is satisfiable, so every level
/// over two internal children reads both by arithmetic.
#[test]
fn disjoint_supports_read_both_sides_by_arithmetic() {
    let vtree = Home::new(Vtree::balanced(16));
    let odd: Vec<u32> = (1..=16).filter(|v| v % 2 == 1).collect();
    let even: Vec<u32> = (1..=16).filter(|v| v % 2 == 0).collect();
    let mut rng = Lcg::new(0x5eed_a901);
    let before = complete_census();
    for _ in 0..6 {
        let f = function_of(&vtree, &odd, &mut rng);
        let g = function_of(&vtree, &even, &mut rng);
        same_both_ways(&f, &g);
    }
    let census = complete_census();
    assert!(census[0] > before[0], "no level read both sides by arithmetic");
}

/// `x_a ↔ x_b` for each pair of `pairs`: on a balanced vtree with every `a`
/// left of the root and every `b` right of it, the root holds one pair for
/// each assignment of the `a`s.
fn equalities(vtree: &crate::vtree::Home, pairs: &[(i32, i32)]) -> Tdd {
    let eng = Engine::new();
    let mut f = Tdd::one(vtree);
    for &(a, b) in pairs {
        f = eng.and(f, Tdd::clause(vtree, [-a, b]).unwrap()).unwrap();
        f = eng.and(f, Tdd::clause(vtree, [a, -b]).unwrap()).unwrap();
    }
    f
}

/// The live pairs at the root of `t`'s vtree.
fn root_pairs(t: &Tdd) -> usize {
    t.stored_level(t.vtree().root()).live_pairs()
}

/// Two roots of 128 pairs each, over disjoint supports, make a root of
/// 16,384 pairs, past the cap on a level's seeded arena: the arithmetic
/// route's arena, reserved whole, charges the meter on the schedule the
/// grid route's arena grows by.
#[test]
fn an_arena_past_the_seed_cap_charges_on_the_schedule() {
    let vtree = Home::new(Vtree::balanced(64));
    let f = equalities(&vtree, &[(1, 33), (3, 35), (5, 37), (7, 39), (9, 41), (11, 43), (13, 45)]);
    let g = equalities(&vtree, &[(2, 34), (4, 36), (6, 38), (8, 40), (10, 42), (12, 44), (14, 46)]);
    assert_eq!((root_pairs(&f), root_pairs(&g)), (128, 128));
    let before = complete_census();
    let fg = same_both_ways(&f, &g);
    assert_eq!(root_pairs(&fg), 128 * 128);
    let census = complete_census();
    assert!(census[3] > before[3], "no reserved arena outgrew its seed, so the meter's schedule went unchecked");
}

/// A level with one complete side past the cap on a level's seeded arena:
/// its arena, reserved for every pair the level would write if none died,
/// never grows, and charges the meter on the schedule the grid route's
/// arena grows by. `x13 ↔ x45` in `f` and `x16 ↔ x45` in `g` leave half of
/// the root's sub products unsatisfiable, so the root reads its right side
/// from the grid and its left by arithmetic.
#[test]
fn a_level_with_one_complete_side_past_the_seed_cap_never_grows() {
    let vtree = Home::new(Vtree::balanced(64));
    let f = equalities(&vtree, &[(1, 33), (3, 35), (5, 37), (7, 39), (9, 41), (11, 43), (13, 45)]);
    let g = equalities(&vtree, &[(2, 34), (4, 36), (6, 38), (8, 40), (10, 42), (12, 44), (14, 46), (16, 45)]);
    assert_eq!((root_pairs(&f), root_pairs(&g)), (128, 256));
    let before = complete_census();
    let fg = same_both_ways(&f, &g);
    assert_eq!(root_pairs(&fg), 128 * 128);
    let census = complete_census();
    assert!(census[1] > before[1], "no level read its left side alone by arithmetic");
    assert!(census[3] > before[3], "no reserved arena outgrew its seed, so the meter's schedule went unchecked");
    let grown = pairs_grown();
    conjoin(&f, &g, true, None).0.unwrap();
    assert!(pairs_grown() > grown, "the grid route's arena did not outgrow its seed");
    let grown = pairs_grown();
    conjoin(&f, &g, false, None).0.unwrap();
    assert_eq!(pairs_grown(), grown, "a level's arena outgrew its reservation");
}

/// A level of one-pair nodes holds its pairs inline, none in its arena: a
/// product with it is seeded at its pairs all the same, and no level of a
/// conjunction under the seed's cap grows its arena. `g` over the leftmost
/// quarter is one node of one pair on every level outside it.
#[test]
fn a_level_of_one_pair_nodes_seeds_its_products_arena() {
    let vtree = Home::new(Vtree::balanced(16));
    let all: Vec<u32> = (1..=16).collect();
    let mut rng = Lcg::new(0x5eed_a905);
    let before = pairs_grown();
    for _ in 0..6 {
        let f = function_of(&vtree, &all, &mut rng);
        let g = function_of(&vtree, &[1, 2, 3, 4], &mut rng);
        same_both_ways(&f, &g);
        same_both_ways(&g, &f);
    }
    assert_eq!(pairs_grown(), before, "a level's arena outgrew its seed");
}

/// Shared variables under one child leave products unsatisfiable there: that
/// child has dead cells and is read from the grid, its sibling by
/// arithmetic, on the left at one level and on the right at another. On
/// implicit levels and on stored ones alike ([`same_as_stored`]).
#[test]
fn shared_variables_leave_one_side_on_the_grid() {
    let vtree = Home::new(Vtree::balanced(16));
    // `f` also reads 2 and 4, under the leftmost quarter, and `g` 13 and 15,
    // under the rightmost.
    let fv: Vec<u32> = (1..=16).filter(|v| v % 2 == 1 || *v == 2 || *v == 4).collect();
    let gv: Vec<u32> = (1..=16).filter(|v| v % 2 == 0 || *v == 13 || *v == 15).collect();
    let before = complete_census();
    same_as_stored(|| {
        let mut rng = Lcg::new(0x5eed_a902);
        let mut out = Vec::new();
        for _ in 0..8 {
            let f = function_of(&vtree, &fv, &mut rng);
            let g = function_of(&vtree, &gv, &mut rng);
            let fg = same_both_ways(&f, &g);
            out.extend([f, g, fg]);
        }
        out
    });
    let census = complete_census();
    assert!(census[1] > before[1], "no level read only its left side by arithmetic");
    assert!(census[2] > before[2], "no level read only its right side by arithmetic");
    assert!(census[4] > before[4], "no level of one complete side read one g pair a column");
}

/// `g` over the leftmost quarter of the variables is one node of one pair
/// on every level outside it, and a level of two complete sides there reads
/// that pair as its one column's, both ways round. The relabelling route,
/// which takes such a level first wherever it may, is closed here.
#[test]
fn a_lone_g_pair_is_read_as_its_column() {
    let vtree = Home::new(Vtree::balanced(16));
    let all: Vec<u32> = (1..=16).collect();
    let mut rng = Lcg::new(0x5eed_a904);
    let before = complete_census();
    no_relabel(|| {
        for _ in 0..6 {
            let f = function_of(&vtree, &all, &mut rng);
            let g = function_of(&vtree, &[1, 2, 3, 4], &mut rng);
            same_both_ways(&f, &g);
            same_both_ways(&g, &f);
        }
    });
    let census = complete_census();
    assert!(census[4] > before[4], "no level read a lone g pair as its column");
}

/// Conjoin `f` and `g` on a fresh engine, every cell reading its column
/// when `columns` holds, reading every child side from the grid when `grid`
/// does, under a stop at `floor` output pairs when given: the result and the
/// work units it took.
fn conjoin_by_columns(f: &Tdd, g: &Tdd, columns: bool, grid: bool, floor: Option<u64>) -> (Result<Tdd, OperationError>, u64) {
    match columns {
        true => column_reads(|| conjoin(f, g, grid, floor)),
        false => conjoin(f, g, grid, floor),
    }
}

/// A level whose every column holds one g pair reads each cell against that
/// pair without reading the column, and writes a row whose cells fit the
/// arenas in one loop: the same diagram and the same work as the cells that
/// read their column, under a stop at each output-pair floor up to the
/// result's size, on the grid route and with a complete side.
#[test]
fn one_pair_columns_read_as_their_columns() {
    let fv: Vec<u32> = (1..=16).filter(|v| v % 2 == 1 || *v == 2 || *v == 4).collect();
    let gv: Vec<u32> = (1..=16).filter(|v| v % 2 == 0 || *v == 13 || *v == 15).collect();
    let few: Vec<u32> = vec![1, 2, 3, 4, 9, 10];
    for (shape, vtree) in [("balanced", Home::new(Vtree::balanced(16))), ("random", Home::new(Vtree::random(16, 0x5eed_a907)))] {
        let mut rng = Lcg::new(0x5eed_a906);
        let before = complete_census();
        for round in 0..8 {
            let (fvars, gvars) = match round % 2 {
                0 => (&fv, &gv),
                _ => (&fv, &few),
            };
            let f = function_of(&vtree, fvars, &mut rng);
            let g = function_of(&vtree, gvars, &mut rng);
            for grid in [false, true] {
                assert_agrees_across_pair_floors(
                    |columns, floor| conjoin_by_columns(&f, &g, columns, grid, floor),
                    &format!("{shape}: reading one pair a column"),
                );
            }
        }
        let census = complete_census();
        assert!(census[4] > before[4], "{shape}: no level read one g pair a column");
        assert!(census[5] > before[5], "{shape}: no row of one pair a column was written whole");
    }
}

/// A level whose every column holds one g pair gives its table of those
/// pairs back to the in-flight byte meter: after the conjunction the meter
/// reads the same as with every cell reading its column.
#[test]
fn one_pair_columns_give_back_their_table() {
    let fv: Vec<u32> = (1..=16).filter(|v| v % 2 == 1 || *v == 2 || *v == 4).collect();
    let gv: Vec<u32> = (1..=16).filter(|v| v % 2 == 0 || *v == 13 || *v == 15).collect();
    let meter = |f: &Tdd, g: &Tdd| {
        let eng = Engine::new();
        eng.and(f.clone(), g.clone()).unwrap();
        eng.limits().meters().in_flight_bytes
    };
    // A draw whose support is all of `vars`: one that minimizes onto fewer
    // leaves pads the rest when placed, and no level then reads one g pair
    // a column.
    let drawn = |home: &Home, vars: &[u32], rng: &mut Lcg| loop {
        let f = function_of(home, vars, rng);
        if f.vtree().num_leaves() as usize == vars.len() {
            return f;
        }
    };
    for (shape, vtree) in [("balanced", Home::new(Vtree::balanced(16))), ("random", Home::new(Vtree::random(16, 0x5eed_a907)))] {
        let mut rng = Lcg::new(0x5eed_a908);
        let before = complete_census();
        for round in 0..4 {
            let f = drawn(&vtree, &fv, &mut rng);
            let g = drawn(&vtree, &gv, &mut rng);
            let (f, g) = crate::test_helpers::on_one(&crate::Engine::new(), f, g);
            let lone = meter(&f, &g);
            let read = column_reads(|| meter(&f, &g));
            assert_eq!(lone, read, "{shape}, round {round}: the meter after the conjunction moved with the column reads");
        }
        assert!(complete_census()[4] > before[4], "{shape}: no level read one g pair a column");
    }
}

/// The grid route stands in for the arithmetic one only in tests: the
/// census counts no level while it is forced.
#[test]
fn the_oracle_reads_every_side_from_the_grid() {
    let vtree = Home::new(Vtree::balanced(8));
    let mut rng = Lcg::new(0x5eed_a903);
    let f = function_of(&vtree, &[1, 3, 5, 7], &mut rng);
    let g = function_of(&vtree, &[2, 4, 6, 8], &mut rng);
    let before = complete_census();
    conjoin(&f, &g, true, None).0.unwrap();
    assert_eq!(complete_census(), before);
}

/// Bits of the shared block `c`, of the blocks `m` and `t` that each operand
/// pairs with it, and of `x`, which only the first reads.
const CROSS_BITS: [u32; 4] = [5, 4, 4, 2];

/// The four blocks `c`, `m`, `t`, `x`, in that variable order.
fn cross_blocks() -> [Vec<crate::vtree::VarId>; 4] {
    let mut first = 1;
    CROSS_BITS.map(|bits| {
        let block = (first..first + bits).map(crate::vtree::VarId).collect();
        first += bits;
        block
    })
}

fn cross_block_subtrees(balanced: bool) -> [Vtree; 4] {
    cross_blocks().map(|vars| match balanced {
        true => Vtree::balanced_over(&vars).unwrap(),
        false => Vtree::linear_from_order(&vars).unwrap(),
    })
}

/// Vtrees on which `m` and `t` are the two sides of one level, its parent
/// joining them with `c`, `((c (m t)) x)`, with the cross on either side
/// and with `x` above or beside it, on balanced and linear blocks.
fn cross_vtrees() -> Vec<(String, crate::vtree::Home)> {
    let mut out = Vec::new();
    for (blocks_name, balanced) in [("balanced", true), ("linear", false)] {
        let [c, m, t, x] = cross_block_subtrees(balanced);
        let join = |l: &Vtree, r: &Vtree| Vtree::join(l, r).unwrap();
        for (name, vtree) in [
            ("((c (m t)) x)", join(&join(&c, &join(&m, &t)), &x)),
            ("(((t m) c) x)", join(&join(&join(&t, &m), &c), &x)),
            ("(x (c (m t)))", join(&x, &join(&c, &join(&m, &t)))),
            ("(c ((m t) x))", join(&c, &join(&join(&m, &t), &x))),
        ] {
            out.push((format!("{name}, {blocks_name} blocks"), crate::vtree::Home::new(vtree)));
        }
    }
    out
}

/// `f(c, m, x)` and `g(c, t)` as sets of models: up to three per value of
/// `c` each, some values of `c` in neither, so most cells of the level
/// `(m t)` are named by no product of its parent.
fn cross_operands(vtree: &crate::vtree::Home, rng: &mut Lcg) -> (Tdd, Tdd) {
    let [c, m, t, x] = cross_blocks();
    let [cb, mb, tb, xb] = CROSS_BITS;
    let (mut f_rows, mut g_rows) = (Vec::new(), Vec::new());
    for key in 0..1u64 << cb {
        for _ in 0..rng.below(4) {
            f_rows.push(key | rng.below(1 << mb) << cb | rng.below(1 << xb) << (cb + mb));
        }
        for _ in 0..rng.below(4) {
            g_rows.push(key | rng.below(1 << tb) << cb);
        }
    }
    let f_vars: Vec<_> = c.iter().chain(&m).chain(&x).copied().collect();
    let g_vars: Vec<_> = c.iter().chain(&t).copied().collect();
    (Tdd::from_models(vtree, &f_vars, &f_rows).unwrap(), Tdd::from_models(vtree, &g_vars, &g_rows).unwrap())
}

/// A cross under a shared block: `f` is constant-true over `t` and `g`
/// over `m`, so every cell of the level `(m t)` is a node and the level is
/// complete; its parent joins on `c` by the sparse route and reads it by
/// arithmetic, through the probe or the scatter's leaf arm, where it used to
/// list every cell of its grid first. The same diagram as the listed
/// scatter's, either way round, with the probe free, closed and forced,
/// under the default gate and the gate at its floor; the same count; and
/// canonical once minimized.
#[test]
fn a_sparse_parent_reads_a_complete_child_by_arithmetic() {
    // A chain built on its wanted cells skips the routes this counts.
    kept_off(complete_child_read_by_arithmetic);
}

fn complete_child_read_by_arithmetic() {
    let floor = SparseRoute { sparsity: 1, min_grid: 0 };
    let mut rng = Lcg::new(0x5eed_a905);
    let before = complete_side_census();
    for (shape, vtree) in cross_vtrees() {
        for case in 0..3 {
            let (f, g) = cross_operands(&vtree, &mut rng);
            for route in [None, Some(floor)] {
                for (a, b) in [(&f, &g), (&g, &f)] {
                    let what = format!("{shape}, case {case}, route {route:?}");
                    let eng = Engine::new();
                    let _scope = route.map(|r| eng.limits().scope(LimitConfig::none().with_sparse_route(r)));
                    let conjoin = || eng.and(a.clone(), b.clone()).unwrap();
                    let oracle = list_complete_sides(conjoin);
                    let count = eng.model_count(&oracle).unwrap();
                    for (arm, out) in [("free", conjoin()), ("no probe", no_probe(conjoin)), ("probe", always_probe(conjoin))] {
                        let what = format!("{what}, {arm}");
                        check_no_false_nodes_in_levels(&out).unwrap_or_else(|e| panic!("{what}: {e}"));
                        assert_same_shape(&out, &oracle, &what);
                        assert_eq!(eng.model_count(&out).unwrap(), count, "{what}: count");
                        let mut out = out;
                        eng.minimize(&mut out).unwrap();
                        assert_canonical(&out);
                    }
                }
            }
        }
    }
    let census = complete_side_census();
    assert!(census[0] > before[0], "no level read its left child by arithmetic");
    assert!(census[1] > before[1], "no level read its right child by arithmetic");
}

/// Vtrees whose root joins the cross `(m t)` with `(c x)`, either way round,
/// on balanced and linear blocks: each operand is one node at the root, so
/// the root is the one product a sum takes.
fn root_cross_vtrees() -> Vec<(String, crate::vtree::Home)> {
    let mut out = Vec::new();
    for (blocks_name, balanced) in [("balanced", true), ("linear", false)] {
        let [c, m, t, x] = cross_block_subtrees(balanced);
        let join = |l: &Vtree, r: &Vtree| Vtree::join(l, r).unwrap();
        for (name, vtree) in [
            ("((m t) (c x))", join(&join(&m, &t), &join(&c, &x))),
            ("((x c) (t m))", join(&join(&x, &c), &join(&t, &m))),
        ] {
            out.push((format!("{name}, {blocks_name} blocks"), crate::vtree::Home::new(vtree)));
        }
    }
    out
}

/// The cross as a child of the root. Summing either child, the count is the
/// listed conjunction's with the complete child read by arithmetic and
/// listed, each canonical once minimized; and the count that never builds
/// the root is the listed one too.
#[test]
fn summing_a_child_of_a_cross_root_keeps_the_count() {
    let floor = SparseRoute { sparsity: 1, min_grid: 0 };
    let mut rng = Lcg::new(0x5eed_a906);
    for (shape, vtree) in root_cross_vtrees() {
        let (left, right) = vtree.children(vtree.root());
        for case in 0..3 {
            let (f, g) = cross_operands(&vtree, &mut rng);
            for route in [None, Some(floor)] {
                for (a, b) in [(&f, &g), (&g, &f)] {
                    let what = format!("{shape}, case {case}, route {route:?}");
                    let eng = Engine::new();
                    let _scope = route.map(|r| eng.limits().scope(LimitConfig::none().with_sparse_route(r)));
                    let oracle = list_complete_sides(|| eng.and(a.clone(), b.clone()).unwrap());
                    let count = eng.model_count(&oracle).unwrap();
                    assert_eq!(eng.and_model_count(a.clone(), b.clone(), |_| false).unwrap(), count, "{what}: count");
                    for target in [left, right] {
                        let what = format!("{what}, summing {target:?}");
                        let sum = || crate::test_helpers::and_marginalizing_under(&eng, a.clone(), b.clone(), &[target]).unwrap();
                        for (path, out) in [("arithmetic", sum()), ("listed", list_complete_sides(sum))] {
                            let what = format!("{what}, {path}");
                            assert_eq!(eng.model_count(&out).unwrap(), count, "{what}: count");
                            let mut out = out;
                            eng.minimize(&mut out).unwrap();
                            assert_canonical(&out);
                            assert_eq!(eng.model_count(&out).unwrap(), count, "{what}: minimized count");
                        }
                    }
                }
            }
        }
    }
}

/// [`one_pair_columns_give_back_their_table`] with each operand on the
/// projection of a home on its variables, placed on their union.
#[test]
fn one_pair_columns_give_back_their_table_on_a_home() {
    use std::borrow::Cow;
    let fv: Vec<u32> = (1..=16).filter(|v| v % 2 == 1 || *v == 2 || *v == 4).collect();
    let gv: Vec<u32> = (1..=16).filter(|v| v % 2 == 0 || *v == 13 || *v == 15).collect();
    let meter = |f: &Tdd, g: &Tdd| {
        let eng = Engine::new();
        eng.and(f.clone(), g.clone()).unwrap();
        eng.limits().meters().in_flight_bytes
    };
    // A draw whose support is all of `vars`: one that minimizes onto fewer
    // leaves pads the rest when placed, and no level then reads one g
    // pair a column.
    let on_projection = |home: &crate::vtree::Home, vars: &[u32], rng: &mut Lcg| {
        loop {
            let f = function_of(home, vars, rng);
            if f.vtree().num_leaves() as usize == vars.len() {
                return f;
            }
        }
    };
    for (shape, vtree) in [("balanced", Vtree::balanced(16)), ("random", Vtree::random(16, 0x5eed_a907))] {
        let home = crate::vtree::Home::new(vtree);
        let mut rng = Lcg::new(0x5eed_a908);
        let before = complete_census();
        for round in 0..4 {
            let f = on_projection(&home, &fv, &mut rng);
            let g = on_projection(&home, &gv, &mut rng);
            let [f, g] = crate::apply::extend::on_one(&Engine::new(), [Cow::Owned(f), Cow::Owned(g)]).unwrap().map(Cow::into_owned);
            let lone = meter(&f, &g);
            let read = column_reads(|| meter(&f, &g));
            assert_eq!(lone, read, "{shape}, round {round}: the meter after the conjunction moved with the column reads");
        }
        assert!(complete_census()[4] > before[4], "{shape}: no level read one g pair a column");
    }
}
