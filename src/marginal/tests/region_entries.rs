//! Every public entry point of one diagram on a diagram with regions, against
//! the same diagram on the home with the same nodes summed out by
//! `marginalize_levels`: equal answers, or a refusal on the projection.
//!
//! The reference exists where each region stands for one home node whose
//! leaves the diagram all had, so the cases are built that way.

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use num_bigint::BigUint;

use super::region::{on_root_copy, operand, reweighted, under, weights};
use crate::cnf::{ClauseSink, CnfScheme};
use crate::diagram::{Arithmetic, ChildPair, ColumnAlgebra, LeafLabel, SlotPairs, Weights};
use crate::query::PinSemantics;
use crate::restructure::search::{MinimizePairs, MultistartConfig, PoolSearchConfig, RotationMove, RotationSearchConfig};
use crate::test_helpers::exact_weight;
use crate::value::Retention;
use crate::vtree::rng::Lcg;
use crate::vtree::{Home, RotationKind, VarId, Vtree, VtreeIdx};
use crate::{Engine, Literal, OperationError, Tdd};

/// Model counts, a column of big integers per level.
struct Counts;

impl ColumnAlgebra for Counts {
    type Column = Vec<BigUint>;
    type Value = BigUint;
    fn zero(&self) -> BigUint {
        BigUint::ZERO
    }
    fn column(&self, _: VtreeIdx, width: usize) -> Vec<BigUint> {
        vec![BigUint::ZERO; width]
    }
    fn leaf(&self, _: VtreeIdx, _: VarId, label: LeafLabel, col: &mut Vec<BigUint>) {
        col[label as usize] = if label == LeafLabel::One { 2u32 } else { 1 }.into();
    }
    fn fold(&self, _: VtreeIdx, slot: usize, pairs: SlotPairs<'_>, left: &Vec<BigUint>, right: &Vec<BigUint>, out: &mut Vec<BigUint>) {
        out[slot] = pairs.map(|(l, r)| &left[l] * &right[r]).sum();
    }
    fn read(&self, _: VtreeIdx, col: Vec<BigUint>, slot: usize) -> BigUint {
        col[slot].clone()
    }
}

struct Sink {
    last: i32,
}

impl ClauseSink for Sink {
    fn fresh_var(&mut self) -> i32 {
        self.last += 1;
        self.last
    }
    fn leaf_literal(&mut self, var: VarId) -> i32 {
        var.0 as i32
    }
    fn clause(&mut self, _: &[i32]) {}
}

#[derive(Default)]
struct Tally {
    same: usize,
    both_refused: BTreeMap<String, usize>,
    refused: BTreeMap<String, usize>,
    differs: Vec<String>,
    panics: Vec<String>,
}

#[derive(Default)]
struct Audit {
    tallies: BTreeMap<String, Tally>,
    case: String,
}

static PANIC_AT: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    let text = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string())).unwrap_or_default();
    format!("{text} at {}", PANIC_AT.lock().unwrap())
}

/// Run `body` with a panic hook that records where each panic on this
/// thread happened, for [`panic_text`], instead of printing it; a panic on
/// another thread (a test running beside this one) goes to the hook found
/// installed. The hook is removed on return whether `body` panicked or not,
/// so later tests print their panics; a panic that escapes `body` comes back
/// as its text.
fn hushed(body: impl FnOnce()) -> Result<(), String> {
    let others = std::panic::take_hook();
    let audit = std::thread::current().id();
    std::panic::set_hook(Box::new(move |info| {
        if std::thread::current().id() != audit {
            return others(info);
        }
        let at = info.location().map(ToString::to_string).unwrap_or_default();
        if std::env::var_os("REGION_ENTRIES_TRACE").is_some() {
            eprintln!("panic at {at}: {info}");
        }
        *PANIC_AT.lock().unwrap() = at;
    }));
    let run = catch_unwind(AssertUnwindSafe(body));
    let _ = std::panic::take_hook();
    run.map_err(|e| panic_text(&*e))
}

impl Audit {
    /// Equal results under `same`, or both refused, agree; a refusal on the
    /// projection alone is tallied by its error.
    fn check<T, E: Debug>(
        &mut self,
        name: &str,
        on_projection: impl FnOnce() -> Result<T, E>,
        on_home: impl FnOnce() -> Result<T, E>,
        same: impl FnOnce(&T, &T) -> bool,
    ) {
        let case = self.case.clone();
        let tally = self.tallies.entry(name.to_owned()).or_default();
        let got = match catch_unwind(AssertUnwindSafe(on_projection)) {
            Ok(got) => got,
            Err(e) => return tally.panics.push(format!("{case}: {}", panic_text(&*e))),
        };
        let expected = match catch_unwind(AssertUnwindSafe(on_home)) {
            Ok(expected) => expected,
            Err(e) => return tally.panics.push(format!("{case}: on the home: {}", panic_text(&*e))),
        };
        match (got, expected) {
            (Ok(g), Ok(f)) => match catch_unwind(AssertUnwindSafe(|| same(&g, &f))) {
                Ok(true) => tally.same += 1,
                Ok(false) => tally.differs.push(case),
                Err(e) => tally.panics.push(format!("{case}: comparing: {}", panic_text(&*e))),
            },
            (Err(e), Ok(_)) => *tally.refused.entry(format!("{e:?}").split('(').next().unwrap_or("").to_string()).or_default() += 1,
            (Ok(_), Err(e)) => tally.differs.push(format!("{case}: only the home refused: {e:?}")),
            (Err(e), Err(_)) => {
                tally.same += 1;
                *tally.both_refused.entry(format!("{e:?}").split('(').next().unwrap_or("").to_string()).or_default() += 1;
            }
        }
    }

    /// A call with nothing to compare: it answers or refuses, and does not panic.
    fn runs<T, E: Debug>(&mut self, name: &str, call: impl FnOnce() -> Result<T, E>) {
        self.check(name, || call().map(drop), || Ok::<(), E>(()), |_, _| true);
    }

    fn report(&self) -> String {
        let mut out = String::new();
        for (name, t) in &self.tallies {
            out += &format!("{name}: {} same", t.same);
            for (e, n) in &t.both_refused {
                out += &format!(" ({n} both refused, here {e})");
            }
            for (e, n) in &t.refused {
                out += &format!(", {n} refused {e}");
            }
            if !t.differs.is_empty() {
                out += &format!(", {} DIFFER (first {})", t.differs.len(), t.differs[0]);
            }
            let mut panics: BTreeMap<&str, (usize, &str)> = BTreeMap::new();
            for p in &t.panics {
                let (case, what) = p.split_once(": ").unwrap_or(("", p));
                panics.entry(what).or_insert((0, case)).0 += 1;
            }
            for (what, (k, case)) in panics {
                out += &format!(", {k} PANIC {what} (first {case})");
            }
            out += "\n";
        }
        out
    }
}

/// The model count and, with weights, the exact weighted value.
pub(super) fn value(t: &Tdd) -> Result<(BigUint, Option<String>), OperationError> {
    let weighted = match t.weights() {
        Some(_) => t.weighted_value()?.map(|v| format!("{:?}", exact_weight(&v))),
        None => None,
    };
    Ok((t.model_count()?, weighted))
}

fn same_value(x: &Tdd, y: &Tdd) -> bool {
    format!("{:?}", value(x)) == format!("{:?}", value(y))
}

fn sorted<T: Ord + Clone>(v: &[T]) -> Vec<T> {
    let mut v = v.to_vec();
    v.sort();
    v
}

/// One or two home nodes, none under another, each an internal node all of
/// whose leaves `g` has.
fn targets(home: &Home, g: &Tdd, rng: &mut Lcg) -> Vec<VtreeIdx> {
    let h = home;
    let full: Vec<VtreeIdx> = h
        .bottomup()
        .filter(|&t| !h.node(t).is_leaf() && h.subtree(t).filter(|&u| h.node(u).is_leaf()).all(|u| g.vtree().leaf_of(h.leaf_var(u)).is_some()))
        .collect();
    let mut chosen: Vec<VtreeIdx> = Vec::new();
    for _ in 0..1 + rng.below(2) {
        if full.is_empty() {
            break;
        }
        let t = full[rng.below(full.len() as u64) as usize];
        if chosen.iter().all(|&c| !h.in_subtree(c, t) && !h.in_subtree(t, c)) {
            chosen.push(t);
        }
    }
    chosen
}

/// A diagram with regions and its smooth form on the home, for `seed`.
pub(crate) fn region_case(eng: &Engine, seed: u64, max_leaves: u32) -> Option<(Home, u32, Tdd, Tdd)> {
    region_case_and_source(eng, seed, max_leaves).map(|(home, n, f, g, _, _)| (home, n, f, g))
}

/// [`region_case`], with the diagram it was summed from and the home nodes
/// summed.
pub(crate) fn region_case_and_source(eng: &Engine, seed: u64, max_leaves: u32) -> Option<(Home, u32, Tdd, Tdd, Tdd, Vec<VtreeIdx>)> {
    let mut rng = Lcg::new(seed ^ 0x7e61_0a4d);
    let n = 2 + rng.below(u64::from(max_leaves) - 1) as u32;
    let mut home = Home::new(Vtree::random(n, seed));
    let used: Vec<VarId> = (1..=n).filter(|_| rng.below(4) != 0).map(VarId).collect();
    let mut g = operand(eng, &home, &used, &mut rng);
    if g.vtree().num_nodes() == 0 {
        return None;
    }
    if rng.below(3) == 0 {
        let weighted = Home::weighted(Vtree::random(n, seed), Weights::new(weights(n, &mut rng), Arithmetic::ExactRational)).unwrap();
        g = reweighted(&g, &home, &weighted);
        home = weighted;
    }
    let mut f = on_root_copy(&g, &home);
    let hs = targets(&home, &g, &mut rng);
    if hs.is_empty() {
        return None;
    }
    let source = g.clone();
    eng.marginalize(&mut g, under(&home, &hs)).unwrap();
    crate::test_helpers::marginalize_under(eng, &mut f, &hs).unwrap();
    g.vtree().has_regions().then_some((home, n, f, g, source, hs))
}

#[allow(clippy::too_many_lines)]
fn audit_case(a: &mut Audit, eng: &Engine, home: &Home, f: &Tdd, g: &Tdd, n: u32, rng: &mut Lcg) {
    let var = |rng: &mut Lcg| VarId(1 + rng.below(u64::from(n)) as u32);
    let vars = |rng: &mut Lcg| -> Vec<VarId> { (1..=n).filter(|_| rng.coin()).map(VarId).collect() };
    let lit = |v: VarId, b: bool| Literal { var: v, sign: b };

    a.check("model_count", || g.model_count(), || f.model_count(), PartialEq::eq);
    a.check("weighted_value", || value(g), || value(f), PartialEq::eq);
    a.check("is_sat", || g.is_sat(), || f.is_sat(), PartialEq::eq);
    a.check("is_zero", || Ok::<_, ()>(g.is_zero()), || Ok(f.is_zero()), PartialEq::eq);
    a.check("support", || g.support(), || f.support(), |x, y| sorted(x) == sorted(y));
    let key = |l: &Vec<Literal>| sorted(&l.iter().map(|l| (l.var, l.sign)).collect::<Vec<_>>());
    a.check("implied_literals", || g.implied_literals(), || f.implied_literals(), |x, y| key(x) == key(y));
    a.runs("satisfying_assignment", || g.satisfying_assignment());
    let pv = vars(rng);
    a.check("projected_model_count", || g.projected_model_count(&pv), || f.projected_model_count(&pv), PartialEq::eq);
    a.check("evaluate_columns", || g.evaluate_columns(&Counts), || f.evaluate_columns(&Counts), PartialEq::eq);
    let at = VtreeIdx(rng.below(g.vtree().num_nodes() as u64) as u32);
    a.runs("evaluate_columns_at", || g.evaluate_columns_at(at, &Counts));
    a.runs("level_view", || Ok::<_, ()>(g.stored_level_view(at).level().nodes().len()));
    a.runs("reference_slot_count", || Ok::<_, ()>(g.reference_slot_count(at)));
    a.runs("project_to_subtree", || eng.project_to_subtree(g, at).map(|t| t.node_count()));
    a.runs("at_least_distinct", || eng.at_least_distinct(g, at, 2).map(|t| t.node_count()));
    a.runs("node_counts_u128", || g.node_counts_u128());
    a.runs("reachable_nodes", || Ok::<_, ()>(g.reachable_nodes().len()));
    a.runs("level_sizes_to_dot", || Ok::<_, ()>(g.level_sizes_to_dot().len()));
    a.runs("tdd_to_dot", || crate::io::tdd_to_dot(g).map(|s| s.len()));
    a.runs("sizes", || Ok::<_, ()>((g.max_width(), g.node_count(), g.pair_count(), g.pair_count_at_most(3), g.retired_marginal_slots())));
    a.runs("encode_cnf", || g.encode_cnf(CnfScheme::Equivalence, n as i32 + 1, &mut Sink { last: n as i32 + 1 }).map(|_| ()));
    let columns: Vec<Vec<VarId>> = (1..=n).map(|v| vec![VarId(v)]).collect();
    let cols: Vec<&[VarId]> = columns.iter().map(Vec::as_slice).collect();
    a.runs("model_columns", || g.model_columns(&cols).map(|mut m| m.to_columns().len()));
    let descending = vec![false; cols.len()];
    a.runs("ordered_models", || g.ordered_models(&cols, &descending, 1, 5));
    a.runs("ordered_keys", || g.ordered_keys(&cols, &descending, 5));
    for convention in [PinSemantics::Cofactor, PinSemantics::Evidence] {
        let pins: Vec<(VarId, Option<bool>)> = (0..rng.below(3)).map(|_| (var(rng), Some(rng.coin()))).collect();
        let count = |t: &Tdd| -> Result<_, OperationError> {
            let mut c = t.counter_with(Retention::All, convention)?;
            let before = c.model_count()?;
            c.set_pins(&pins)?;
            let pinned = c.model_count()?;
            c.clear_pins();
            Ok((before, pinned, c.model_count()?))
        };
        a.check("counter", || count(g), || count(f), PartialEq::eq);
    }

    let held: Vec<VarId> = (1..=n).map(VarId).filter(|&v| g.vtree().leaf_of(v).is_some() || g.vtree().region_of(v).is_some()).collect();
    let pick = |rng: &mut Lcg| held[rng.below(held.len() as u64) as usize];
    let (x, b) = (pick(rng), rng.coin());
    let some: Vec<VarId> = held.iter().copied().filter(|_| rng.coin()).collect();
    let mutate = |t: &Tdd, op: &dyn Fn(&mut Tdd) -> Result<(), OperationError>| {
        let mut t = t.clone();
        op(&mut t).map(|()| t)
    };
    a.check("negate", || g.clone().negate(), || f.clone().negate(), same_value);
    a.check("condition_var", || g.clone().condition_var(x, b), || f.clone().condition_var(x, b), same_value);
    a.check("condition_vars", || g.clone().condition_vars(&some, b), || f.clone().condition_vars(&some, b), same_value);
    a.check("exists_var", || g.clone().exists_var(x), || f.clone().exists_var(x), same_value);
    a.check("exists_vars", || g.clone().exists_vars(&some), || f.clone().exists_vars(&some), same_value);
    a.check("forall_vars", || g.clone().forall_vars(&some), || f.clone().forall_vars(&some), same_value);
    let clause = [lit(x, b), lit(var(rng), rng.coin())];
    a.check("and_clause", || g.clone().and_clause(clause), || f.clone().and_clause(clause), same_value);
    a.check("or_cube", || g.clone().or_cube(clause), || f.clone().or_cube(clause), same_value);
    a.check("and_cube", || eng.and_cube(g.clone(), clause), || eng.and_cube(f.clone(), clause), same_value);
    a.check("renumber_top_down", || g.renumber_top_down(), || f.renumber_top_down(), same_value);
    a.check("minimize", || mutate(g, &|t| t.minimize()), || mutate(f, &|t| t.minimize()), same_value);
    a.check("trim", || mutate(g, &|t| t.trim(home).map(drop)), || Ok(f.clone()), same_value);
    a.check("reduce", || mutate(g, &|t| t.reduce(crate::reduce::ReductionPlan::default())), || mutate(f, &|t| t.reduce(crate::reduce::ReductionPlan::default())), same_value);
    a.runs("unnamed_nodes", || eng.unnamed_nodes(&mut g.clone()));
    a.check("attach_level_counts", || mutate(g, &|t| t.attach_level_counts()), || mutate(f, &|t| t.attach_level_counts()), same_value);
    a.check("marginalize all", || mutate(g, &|t| t.marginalize(|_| true)), || mutate(f, &|t| t.marginalize(crate::test_helpers::summing(t.vtree(), &[t.vtree().root()]))), same_value);
    let model: Vec<Literal> = (1..=n).map(|v| lit(VarId(v), rng.coin())).collect();
    a.runs("insert_model", || mutate(g, &|t| t.insert_model(&model)));
    a.runs("remove_model", || mutate(g, &|t| t.remove_model(&model)));
    a.runs("maintain", || mutate(g, &|t| t.maintain().and_then(|mut m| m.insert_model(&model))));
    a.runs("filter_nodes", || g.filter_nodes(|_| true).map(drop));
    a.check(
        "rotation_search",
        || mutate(g, &|t| t.rotation_search(&mut MinimizePairs, &RotationSearchConfig::default()).map(drop)),
        || mutate(f, &|t| t.rotation_search(&mut MinimizePairs, &RotationSearchConfig::default()).map(drop)),
        same_value,
    );
    a.check(
        "rotation_multistart",
        || mutate(g, &|t| eng.rotation_multistart(t, &mut MinimizePairs, &MultistartConfig::default()).map(drop)),
        || mutate(f, &|t| eng.rotation_multistart(t, &mut MinimizePairs, &MultistartConfig::default()).map(drop)),
        same_value,
    );
    a.check(
        "pool_search",
        || mutate(g, &|t| eng.pool_search(&mut [t], &PoolSearchConfig::default()).map(drop)),
        || mutate(f, &|t| eng.pool_search(&mut [t], &PoolSearchConfig::default()).map(drop)),
        same_value,
    );
    let internal: Vec<VtreeIdx> = g.vtree().internal_bottomup().map(|(t, _, _)| t).collect();
    if let Some(&pivot) = internal.get(rng.below(internal.len().max(1) as u64) as usize) {
        let kind = if rng.coin() { RotationKind::Left } else { RotationKind::Right };
        a.runs("rotate_if", || mutate(g, &|t| t.rotate_if(&[RotationMove { pivot, kind }], usize::MAX, |_| true).map(drop)));
    }
    for t in g.vtree().bottomup() {
        a.check("rotate_marginal_cluster", || mutate(g, &|u| eng.rotate_marginal_cluster(u, t, 8, &mut Vec::new()).map(drop)), || Ok(f.clone()), same_value);
    }
    let rename: Vec<(VarId, VarId)> = match (some.first(), vars(rng).first()) {
        (Some(&p), Some(&q)) if p != q => vec![(p, q), (q, p)],
        _ => Vec::new(),
    };
    a.runs("rename_vars", || g.clone().rename_vars(&rename));
    let literal_x = crate::literal(&crate::vtree::Home::new(std::sync::Arc::clone(g.vtree())), i32::try_from(x.0).unwrap());
    a.runs("substitute", || literal_x.clone().and_then(|l| g.clone().substitute(&[(var(&mut Lcg::new(x.0.into())), &l)])));

    a.check("transport", || eng.transport(g, home, |v| v, 0).map(|(t, _)| t).map_err(|r| r.error), || Ok(f.clone()), same_value);
    a.runs("restructure_to", || g.clone().restructure_to(&crate::vtree::Home::new(Vtree::random(n, rng.below(1000))), usize::MAX));
    a.runs("Vtree::to_text", || Vtree::from_text(&g.vtree().to_text()));
    a.runs("Vtree::join", || Vtree::join(g.vtree(), &Vtree::leaf(VarId(n + 1))));
    a.runs("Vtree::graft", || Vtree::graft(&[Vtree::clone(g.vtree())], &[VarId(n + 1)]));
    a.runs("Vtree::project_to_vars", || g.vtree().project_to_vars(Some, n).ok_or(()));
    let mut text = Vec::new();
    a.runs("write_tdd", || crate::io::write_tdd(&mut text, g));
    a.runs("write_tdd_binary", || crate::io::write_tdd_binary(&mut Vec::new(), g));
}

#[test]
fn every_entry_point_on_a_diagram_with_regions_answers_as_the_smooth_form_or_refuses() {
    let eng = Engine::new();
    let mut audit = Audit::default();
    let mut cases = 0;
    let run = hushed(|| {
        for seed in 0..1000u64 {
            let Some((home, n, f, g)) = region_case(&eng, seed, 10) else { continue };
            cases += 1;
            let mut rng = Lcg::new(seed);
            audit.case = format!("seed {seed}, {n} variables, {} regions", g.vtree().regions().count());
            audit_case(&mut audit, &eng, &home, &f, &g, n, &mut rng);
        }
    });
    if let Err(e) = run {
        panic!("{}: {e}", audit.case);
    }
    let report = audit.report();
    eprintln!("{cases} cases\n{report}");
    assert!(cases > 300, "{cases} cases");
    assert!(!report.contains("DIFFER") && !report.contains("PANIC"), "{report}");
}

/// A trimmed diagram on the projection of `home` on some of the variables
/// that no region of `g` holds, or `None` when it would have none.
fn beside(eng: &Engine, home: &Home, g: &Tdd, n: u32, rng: &mut Lcg) -> Option<Tdd> {
    let free: Vec<VarId> = (1..=n).map(VarId).filter(|&v| g.vtree().region_of(v).is_none()).collect();
    let vars: Vec<VarId> = free.iter().copied().filter(|_| rng.below(3) != 0).collect();
    (!vars.is_empty()).then(|| operand(eng, home, &vars, rng))
}

/// Every entry that brings two or three operands to one vtree, with `g`
/// summed out and `b` lacking its regions, in both orders, against `f` and
/// `b` on `f`'s vtree.
#[allow(clippy::too_many_lines)]
fn binary_audit_case(a: &mut Audit, eng: &Engine, f: &Tdd, g: &Tdd, b: &Tdd) {
    let bf = crate::test_helpers::embedded(b, f.vtree(), |v| v).unwrap().0;
    // A placed operand passes the checks its operand passed, but for the
    // trimmed form: placement names `One` beside the other operand's region.
    let placed_checks = |t: &Tdd, name: &str| {
        use crate::test_helpers::check::{check_implicit_levels, check_no_false_nodes, validate_vtree_structure};
        for (checker, r) in [("vtree structure", validate_vtree_structure(t)), ("no false nodes", check_no_false_nodes(t)), ("implicit levels", check_implicit_levels(t))] {
            if let Err(e) = r {
                panic!("{name}: {checker}: {e}");
            }
        }
    };
    let fast = |t: &Tdd| catch_unwind(AssertUnwindSafe(|| placed_checks(t, "operand"))).is_ok();
    if let Ok([pg, pb]) = crate::apply::extend::on_one(eng, [std::borrow::Cow::Borrowed(g), std::borrow::Cow::Borrowed(b)]) {
        for (name, operand, placed) in [("placed summed", g, pg), ("placed beside", b, pb)] {
            if b.vtree().num_nodes() != 0 && fast(operand) {
                a.runs(name, || {
                    placed_checks(&placed, name);
                    Ok::<_, ()>(())
                });
            }
        }
    }
    let check_form = |t: &Tdd| super::region::check_form(t, "result");
    for first in [true, false] {
        let pair = |x: &Tdd, y: &Tdd| if first { (x.clone(), y.clone()) } else { (y.clone(), x.clone()) };
        let (p, q) = pair(g, b);
        let (hp, hq) = pair(f, &bf);
        let v = p.vtree().leaf_bottomup().find(|&(t, _)| !p.stored_level(t).is_marginal()).map(|(_, v)| v);
        let formed = |r: Result<Tdd, OperationError>, checked: bool| if checked { r.inspect(check_form) } else { r };
        macro_rules! both {
            ($label:expr, $call:expr, $cmp:expr) => {{
                let label: &'static str = if first { concat!($label, " (summed first)") } else { concat!($label, " (summed second)") };
                let call = $call;
                let (p, q, hp, hq) = (p.clone(), q.clone(), hp.clone(), hq.clone());
                a.check(label, || call(p, q, true), || call(hp, hq, false), $cmp);
            }};
        }
        both!("and", |x: Tdd, y: Tdd, c: bool| formed(eng.and(&x, &y), c), same_value);
        both!("and_marginalizing_where", |x: Tdd, y: Tdd, c: bool| formed(eng.and_marginalizing_where(&x, &y, |_| false), c), same_value);
        both!("and_model_count", |x: Tdd, y: Tdd, _: bool| eng.and_model_count(x, y, |_| false), PartialEq::eq);
        both!("and_in_place", |x: Tdd, y: Tdd, c: bool| formed(eng.and_in_place(x, &y), c), same_value);
        both!("and_exists", |x: Tdd, y: Tdd, c: bool| formed(eng.and_exists(x, y, &[]), c), same_value);
        both!("add", |x: Tdd, y: Tdd, c: bool| formed(eng.add(x, y), c), same_value);
        both!("or", |x: Tdd, y: Tdd, c: bool| formed(eng.or(x, y), c), same_value);
        both!("xor", |x: Tdd, y: Tdd, c: bool| formed(eng.xor(x, y), c), same_value);
        both!("and_not", |x: Tdd, y: Tdd, c: bool| formed(eng.and_not(x, y), c), same_value);
        both!("ite then", |x: Tdd, y: Tdd, c: bool| { let k = y.clone(); formed(eng.ite(k, x, y), c) }, same_value);
        both!("ite condition", |x: Tdd, y: Tdd, c: bool| { let e = y.clone(); formed(eng.ite(x, y, e), c) }, same_value);
        both!("equivalent", |x: Tdd, y: Tdd, _: bool| eng.equivalent(&x, &y), PartialEq::eq);
        both!("implies", |x: Tdd, y: Tdd, _: bool| eng.implies(&x, &y), PartialEq::eq);
        both!("or_many", |x: Tdd, y: Tdd, c: bool| formed(eng.or_many(vec![x, y]), c), same_value);
        both!("nor_many", |x: Tdd, y: Tdd, c: bool| formed(eng.nor_many(vec![x, y]), c), same_value);
        both!("restrict_to_care", |x: Tdd, y: Tdd, c: bool| formed(eng.restrict_to_care(x, &y).map(crate::apply::restrict_to_care::RestrictionOutcome::into_tdd), c).and_then(|r| eng.and(r, &y)), same_value);
        both!(
            "substitute",
            |x: Tdd, y: Tdd, c: bool| {
                match v {
                    Some(v) => formed(eng.substitute(x, &[(v, &y)]), c),
                    None => Ok(x),
                }
            },
            same_value
        );
    }
}

#[test]
fn every_binary_entry_beside_a_region_answers_as_the_smooth_form_or_refuses() {
    let eng = Engine::new();
    let mut audit = Audit::default();
    let mut cases = 0;
    let run = hushed(|| {
        for seed in 0..600u64 {
            let Some((home, n, f, g)) = region_case(&eng, seed, 10) else { continue };
            let mut rng = Lcg::new(seed ^ 0xb1de);
            let Some(b) = beside(&eng, &home, &g, n, &mut rng) else { continue };
            cases += 1;
            audit.case = format!("seed {seed}, {n} variables, {} regions", g.vtree().regions().count());
            binary_audit_case(&mut audit, &eng, &f, &g, &b);
        }
    });
    if let Err(e) = run {
        panic!("{}: {e}", audit.case);
    }
    let report = audit.report();
    eprintln!("{cases} cases\n{report}");
    assert!(cases > 150, "{cases} cases");
    assert!(!report.contains("DIFFER") && !report.contains("PANIC"), "{report}");
}

/// `and_exists` refuses a summed operand before placing it, naming the
/// operand's own level, as the other entries that refuse one do.
#[test]
fn and_exists_beside_a_region_refuses_before_placing() {
    let eng = Engine::new();
    let mut cases = 0;
    for seed in 0..100u64 {
        let Some((home, n, _, g)) = region_case(&eng, seed, 10) else { continue };
        let Some(b) = beside(&eng, &home, &g, n, &mut Lcg::new(seed ^ 0xb1de)) else { continue };
        cases += 1;
        let own = g.require_structure().unwrap_err();
        assert_eq!(eng.and_exists(g.clone(), b.clone(), &[]).unwrap_err(), own, "seed {seed}");
        assert_eq!(eng.and_exists(b, g, &[]).unwrap_err(), own, "seed {seed}");
    }
    assert!(cases > 20, "{cases} cases");
}

/// The trim of a result sent the levels it dropped to the leaf at each
/// chain's end, the region included, and left them owed a pass that reads
/// their children: the next conjunction panicked.
#[test]
fn a_trimmed_result_owes_no_pass_at_a_leaf() {
    let eng = Engine::new();
    let seed = 470;
    let (home, n, _, g) = region_case(&eng, seed, 10).unwrap();
    let b = beside(&eng, &home, &g, n, &mut Lcg::new(seed ^ 0xb1de)).unwrap();
    let r = eng.restrict_to_care(g.clone(), &b).unwrap().into_tdd();
    assert!(same_value(&eng.and(r, &b).unwrap(), &eng.and(&g, &b).unwrap()));
}

/// Random formulas on a counted home of `seed` and on a projection of it
/// onto every variable, summed out in two steps, each step followed by a
/// reduction; those that keep a coefficient.
fn counted_cases(eng: &Engine, seed: u64) -> (Home, u32, Vec<(&'static str, Tdd)>) {
    let (home, n, cases) = summed_cases(eng, seed, true);
    (home, n, cases.into_iter().filter(|(_, f)| f.has_pair_counts()).collect())
}

/// [`counted_cases`] on a counted home or a plain one, all of them.
fn summed_cases(eng: &Engine, seed: u64, counted: bool) -> (Home, u32, Vec<(&'static str, Tdd)>) {
    let (home, n, cases) = summed_formulas(eng, seed, counted, 1);
    (home, n, cases.into_iter().map(|(on, mut fs)| (on, fs.remove(0))).collect())
}

/// Two formulas on projections of a counted home of `seed` whose leaf sets
/// are neither equal nor nested, each summed out in two steps on variables
/// only it has, each step followed by a reduction; `None` where the sets
/// nest or neither keeps a coefficient.
fn union_formulas(eng: &Engine, seed: u64) -> Option<[Tdd; 2]> {
    use crate::reduce::ReductionPlan;
    use crate::test_helpers::{compile_clauses_on, rand_cnf, CnfShape};
    let mut rng = Lcg::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0011_7e55);
    let n = 6 + rng.below(5) as u32;
    let home = Home::counted(Vtree::random(n, seed)).unwrap();
    // 0: the first formula's alone, 1: the second's alone, 2: both.
    let side: Vec<u64> = (0..n).map(|_| rng.below(3)).collect();
    if !side.contains(&0) || !side.contains(&1) {
        return None;
    }
    let out = [0, 1].map(|own| {
        let vars: Vec<u32> = (1..=n).filter(|&v| side[v as usize - 1] != 1 - own).collect();
        let on = Home::new(Vtree::projection(&home, vars.iter().map(|&v| VarId(v))).unwrap());
        let shape = CnfShape { clauses: 2 + vars.len(), width: 3 };
        let clauses: Vec<Vec<i32>> = rand_cnf(&mut rng, vars.len() as u32, shape)
            .into_iter()
            .map(|c| c.into_iter().map(|l| l.signum() * vars[l.unsigned_abs() as usize - 1] as i32).collect())
            .collect();
        let mut f = compile_clauses_on(eng, &on, &clauses);
        let first: Vec<bool> = (0..n).map(|v| side[v as usize] == own && rng.coin()).collect();
        for step in [first.clone(), first.iter().enumerate().map(|(v, &s)| !s && side[v] == own).collect()] {
            eng.marginalize(&mut f, |v| step[v.0 as usize - 1]).unwrap();
            eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
        }
        f
    });
    out.iter().any(Tdd::has_pair_counts).then_some(out)
}

/// [`summed_cases`] for `formulas` random formulas, each summed out in the
/// same two steps; the first is the formula of [`summed_cases`].
fn summed_formulas(eng: &Engine, seed: u64, counted: bool, formulas: usize) -> (Home, u32, Vec<(&'static str, Vec<Tdd>)>) {
    use crate::reduce::ReductionPlan;
    use crate::test_helpers::{compile_clauses_on, rand_cnf, CnfShape};
    let mut rng = Lcg::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0c0f_fee5);
    let n = 5 + rng.below(6) as u32;
    let home = match counted {
        true => Home::counted(Vtree::random(n, seed)).unwrap(),
        false => Home::new(Vtree::random(n, seed)),
    };
    let clauses = rand_cnf(&mut rng, n, CnfShape { clauses: 3 + n as usize, width: 3 });
    let first: Vec<bool> = (0..n).map(|_| rng.below(3) == 0).collect();
    let second: Vec<bool> = (0..n).map(|v| !first[v as usize] && rng.below(3) == 0).collect();
    let mut formulas = vec![clauses; formulas];
    for clauses in &mut formulas[1..] {
        *clauses = rand_cnf(&mut rng, n, CnfShape { clauses: 3 + n as usize, width: 3 });
    }
    let projection = Home::new(Vtree::projection(&home, (1..=n).map(VarId)).unwrap());
    let mut cases = Vec::new();
    for (on, vtree) in [("home", &home), ("projection", &projection)] {
        let summed = formulas.iter().map(|clauses| {
            let mut f = compile_clauses_on(eng, vtree, clauses);
            for step in [&first, &second] {
                eng.marginalize(&mut f, |v| step[v.0 as usize - 1]).unwrap();
                eng.reduce_plain(&mut f, ReductionPlan::default()).unwrap();
            }
            f
        });
        cases.push((on, summed.collect()));
    }
    (home, n, cases)
}

/// The diagrams of [`summed_cases`] on a counted home and on a plain one,
/// conjoined with one diagram beside their regions by a fresh engine, by a
/// context's engine and by the operator: the same counts on both homes, as
/// the form is the home's and not the engine's.
#[test]
fn a_conjunction_on_a_counted_home_reads_coefficients_through_any_engine() {
    let mut counted = 0;
    for seed in 0..300u64 {
        let [(on_counted, n, cs), (on_plain, _, ps)] = [true, false].map(|c| summed_cases(&Engine::new(), seed, c));
        for ((on, c), (_, p)) in cs.iter().zip(&ps) {
            let mut rng = Lcg::new(seed ^ 0xb1de);
            let Some(cb) = beside(&Engine::new(), &on_counted, c, n, &mut rng) else { continue };
            let mut rng = Lcg::new(seed ^ 0xb1de);
            let pb = beside(&Engine::new(), &on_plain, p, n, &mut rng).expect("the same draw");
            counted += usize::from(c.has_pair_counts());
            let expected = Engine::new().and(p, &pb).unwrap().model_count().unwrap();
            let context = Arc::new(crate::Context::new());
            let ways = [
                ("a fresh engine", Engine::new().and(c, &cb)),
                ("a context", context.run(|eng| eng.and(c, &cb))),
                ("the operator", Ok(c.clone() & cb.clone())),
            ];
            for (way, got) in ways {
                let got = got.unwrap_or_else(|e| panic!("seed {seed} on the {on} through {way}: {e:?}"));
                assert_eq!(got.model_count().unwrap(), expected, "seed {seed} on the {on} through {way}");
                crate::test_helpers::check::check_all_fast(&got, way);
            }
        }
    }
    assert!(counted > 80, "{counted} counted operands");
}

/// [`Engine::and_indexed`] against [`Engine::and`], and
/// [`Engine::sum_indexed`] against itself on the expansion, with a diagram
/// of [`counted_cases`] on either side, its coefficients as built, times 37
/// and, against `and` alone, times 2^70.
#[test]
fn indexed_entries_on_a_counted_diagram_answer_as_its_expansion() {
    let eng = Engine::new();
    let mut audit = Audit::default();
    let mut cases = 0;
    let at = |t: &Tdd| *t.vtree().internal_bottomup_slice().first().unwrap_or(&t.vtree().root());
    for seed in 0..400u64 {
        let (home, n, diagrams) = counted_cases(&eng, seed);
        for (on, d) in diagrams {
            let mut rng = Lcg::new(seed ^ 0x1d3e);
            let Some(b) = beside(&eng, &home, &d, n, &mut rng) else { continue };
            for scale in [1u128, 37, 1 << 70] {
                let mut counted = d.clone();
                crate::reduce::tests::count_column::scale_pair_counts(&mut counted, eng.limits(), scale).unwrap();
                audit.case = format!("seed {seed} on the {on}, coefficients times {scale}");
                cases += 1;
                let index = |t: &Tdd| crate::diagram::PairIndex::new(t);
                audit.check("and_indexed, counted first", || eng.and_indexed(&counted, &b, &index(&b)?), || eng.and(&counted, &b), same_value);
                audit.check("and_indexed, counted second", || eng.and_indexed(&b, &counted, &index(&counted)?), || eng.and(&b, &counted), same_value);
                if scale > 37 {
                    continue;
                }
                let mut plain = counted.clone();
                plain.expand_pair_counts(eng.limits()).unwrap();
                audit.check("sum_indexed, counted first", || eng.sum_indexed(&counted, &b, &index(&b)?, at(&b), &Counts), || eng.sum_indexed(&plain, &b, &index(&b)?, at(&b), &Counts), PartialEq::eq);
                audit.check("sum_indexed, counted second", || eng.sum_indexed(&b, &counted, &index(&counted)?, at(&counted), &Counts), || eng.sum_indexed(&b, &plain, &index(&plain)?, at(&plain), &Counts), PartialEq::eq);
            }
        }
    }
    let report = audit.report();
    eprintln!("{cases} cases\n{report}");
    assert!(cases > 300, "{cases} cases");
    assert!(!report.contains("DIFFER") && !report.contains("PANIC"), "{report}");
}

/// The diagrams of [`counted_cases`], each with its coefficients as built
/// and multiplied by 37: every entry point answers on the counted diagram
/// as on its expansion.
#[test]
fn every_entry_point_on_a_counted_diagram_answers_as_its_expansion() {
    let eng = Engine::new();
    let mut built = Vec::new();
    for seed in 0..400u64 {
        let (home, n, diagrams) = counted_cases(&eng, seed);
        for (on, d) in diagrams {
            for scale in [1u32, 37] {
                let mut counted = d.clone();
                crate::reduce::tests::count_column::scale_pair_counts(&mut counted, eng.limits(), scale).unwrap();
                let mut plain = counted.clone();
                plain.expand_pair_counts(eng.limits()).unwrap();
                built.push((seed, home.clone(), n, on, scale, plain, counted));
            }
        }
    }
    let mut cases = BTreeMap::new();
    let mut audit = Audit::default();
    let run = hushed(|| {
        for (seed, home, n, on, scale, plain, counted) in &built {
            *cases.entry(*on).or_insert(0) += 1;
            let mut rng = Lcg::new(seed ^ u64::from(*scale));
            audit.case = format!("seed {seed} on the {on}, coefficients times {scale}");
            audit_case(&mut audit, &eng, home, plain, counted, *n, &mut rng);
        }
    });
    if let Err(e) = run {
        panic!("{}: {e}", audit.case);
    }
    let report = audit.report();
    eprintln!("{cases:?} cases\n{report}");
    assert!(cases.values().all(|&k| k > 40) && cases.len() == 2, "{cases:?} cases");
    // Its smooth arm sums out levels, which a diagram on a home refuses.
    let wrong = report.lines().filter(|l| !l.starts_with("marginalize all:") && (l.contains("DIFFER") || l.contains("PANIC")));
    assert_eq!(wrong.count(), 0, "{report}");
}

/// The model count, and the count at each of four assignments to `t`'s
/// support: the function `t` stands for, read on assignments. The counter
/// refuses table levels, so they are expanded first.
fn answers(t: &Tdd) -> Result<Vec<BigUint>, OperationError> {
    let t = &Engine::new().expand_tables(t.clone())?;
    let support = sorted(&t.support()?);
    let mut rng = Lcg::new(support.len() as u64);
    let mut out = vec![t.model_count()?];
    let mut counter = t.counter_with(Retention::All, PinSemantics::Cofactor)?;
    for _ in 0..4 {
        let pins: Vec<(VarId, Option<bool>)> = support.iter().map(|&v| (v, Some(rng.coin()))).collect();
        counter.set_pins(&pins)?;
        out.push(counter.model_count()?);
    }
    Ok(out)
}

fn same_answers(x: &Tdd, y: &Tdd) -> bool {
    format!("{:?}", answers(x)) == format!("{:?}", answers(y))
}

/// Every public entry taking two diagrams or a list of them, on `x` and `y`
/// against `px` and `py`, in both orders; `kind` says which are counted.
#[allow(clippy::too_many_lines)]
fn counted_binary_case(a: &mut Audit, eng: &Engine, kind: &str, [x, y]: [&Tdd; 2], [px, py]: [&Tdd; 2]) {
    use crate::apply::RestrictionOutcome;
    use crate::restructure::search::PoolMove;
    use crate::Quantification;
    for (order, [x, y, px, py]) in [("in order", [x, y, px, py]), ("swapped", [y, x, py, px])] {
        macro_rules! both {
            ($name:expr, |$f:ident, $g:ident| $call:expr, $same:expr) => {{
                let call = |$f: Tdd, $g: Tdd| $call;
                let name = format!("{} ({kind}, {order})", $name);
                a.check(&name, || call(x.clone(), y.clone()), || call(px.clone(), py.clone()), $same);
            }};
        }
        let pair = |r: &(Tdd, Tdd), s: &(Tdd, Tdd)| same_answers(&r.0, &s.0) && same_answers(&r.1, &s.1);
        both!("and", |f, g| eng.and(&f, &g), same_answers);
        both!("and, owned", |f, g| eng.and(f, g), same_answers);
        both!("and, through the context", |f, g| crate::and(&f, &g), same_answers);
        both!("& operator", |f, g| eng.and(&f, &g).map(|_| f & g), same_answers);
        both!("and_in_place", |f, g| eng.and_in_place(f, &g), same_answers);
        both!("and_in_place_loose", |f, g| eng.and_in_place_loose(f, &g), same_answers);
        both!("and_restoring", |f, g| eng.and_restoring(f, g).map_err(|r| r.error), same_answers);
        both!("and_marginalizing_where, nothing", |f, g| eng.and_marginalizing_where(f, g, |_| false), same_answers);
        both!("and_marginalizing_where, even", |f, g| eng.and_marginalizing_where(f, g, |v| v.0 % 2 == 0), same_answers);
        both!("and_model_count", |f, g| eng.and_model_count(f, g, |_| false), PartialEq::eq);
        both!("and_model_count, every variable", |f, g| eng.and_model_count(f, g, |_| true), PartialEq::eq);
        both!("and_exists", |f, g| eng.and_exists(f, g, &[VarId(1)]), same_answers);
        both!("and_exists_with, product", |f, g| eng.and_exists_with(f, g, &[VarId(1)], Quantification::Product), same_answers);
        both!("or", |f, g| eng.or(f, g), same_answers);
        both!("| operator", |f, g| eng.or(f.clone(), g.clone()).map(|_| f | g), same_answers);
        both!("xor", |f, g| eng.xor(f, g), same_answers);
        both!("and_not", |f, g| eng.and_not(f, g), same_answers);
        both!("add", |f, g| eng.add(f, g), same_answers);
        both!("ite, then", |f, g| eng.ite(g.clone(), f, g), same_answers);
        both!("ite, condition", |f, g| eng.ite(f, g.clone(), g), same_answers);
        both!("or_many", |f, g| eng.or_many(vec![f, g]), same_answers);
        both!("nor_many", |f, g| eng.nor_many(vec![f, g]), same_answers);
        both!("equivalent", |f, g| eng.equivalent(&f, &g), PartialEq::eq);
        both!("implies", |f, g| eng.implies(&f, &g), PartialEq::eq);
        both!("restrict_to_care", |f, g| eng.restrict_to_care(f, &g).map(RestrictionOutcome::into_tdd).and_then(|r| eng.and(r, &g)), same_answers);
        both!(
            "substitute",
            |f, g| match Arc::clone(f.vtree()).leaf_bottomup().map(|(_, v)| v).next() {
                Some(v) => eng.substitute(f, &[(v, &g)]),
                None => Ok(f),
            },
            same_answers
        );
        both!("pool_search", |f, g| { let (mut f, mut g) = (f, g); eng.pool_search(&mut [&mut f, &mut g], &PoolSearchConfig::default()).map(|_| (f, g)) }, pair);
        for turn in [RotationKind::Left, RotationKind::Right] {
            both!(
                format!("rotate_pool_if {turn:?}"),
                |f, g| {
                    let mv = PoolMove { rotation: RotationMove { pivot: f.vtree().root(), kind: turn }, crossed: false };
                    let (mut f, mut g) = (f, g);
                    eng.rotate_pool_if(&mut [&mut f, &mut g], mv, usize::MAX, |_| true).map(|_| (f, g))
                },
                pair
            );
        }
    }
}

/// Two formulas summed out alike ([`summed_formulas`]) on a counted home and
/// on a projection of it, each with its coefficients as built and times 37,
/// a diagram beside their regions, and two formulas over a union of leaf
/// sets ([`union_formulas`]): every entry taking two diagrams or a list
/// answers with one or both operands counted as on their expansions, and a
/// counted diagram is equivalent to its expansion.
///
/// Over a union, `and_restoring` places both summed operands and conjoins
/// the placed copies owned. Its route that moves an owned operand's levels
/// takes only operands with no summed level, which hold no coefficient.
#[test]
fn every_binary_entry_on_counted_diagrams_answers_as_on_their_expansions() {
    let eng = Engine::new();
    let mut audit = Audit::default();
    let mut cases: BTreeMap<&str, usize> = BTreeMap::new();
    let run = hushed(|| {
        for seed in 0..300u64 {
            let (home, n, drawn) = summed_formulas(&eng, seed, true, 2);
            for (on, ds) in drawn {
                if !ds.iter().any(Tdd::has_pair_counts) {
                    continue;
                }
                let k = usize::from(!ds[0].has_pair_counts());
                let b = beside(&eng, &home, &ds[k], n, &mut Lcg::new(seed ^ 0x2b1d));
                for scale in [1u32, 37] {
                    let counted: Vec<Tdd> = ds
                        .iter()
                        .map(|d| {
                            let mut c = d.clone();
                            crate::reduce::tests::count_column::scale_pair_counts(&mut c, eng.limits(), scale).unwrap();
                            c
                        })
                        .collect();
                    let plain: Vec<Tdd> = counted
                        .iter()
                        .map(|c| {
                            let mut p = c.clone();
                            p.expand_pair_counts(eng.limits()).unwrap();
                            p
                        })
                        .collect();
                    *cases.entry(on).or_default() += 1;
                    audit.case = format!("seed {seed} on the {on}, coefficients times {scale}");
                    let (c, p) = (&counted, &plain);
                    counted_binary_case(&mut audit, &eng, "both counted", [&c[0], &c[1]], [&p[0], &p[1]]);
                    counted_binary_case(&mut audit, &eng, "one counted", [&c[k], &p[1 - k]], [&p[k], &p[1 - k]]);
                    if let Some(b) = &b {
                        counted_binary_case(&mut audit, &eng, "beside", [&c[k], b], [&p[k], b]);
                    }
                    for (c, p) in c.iter().zip(p).filter(|(c, _)| c.has_pair_counts()) {
                        audit.check("equivalent to its expansion", || eng.equivalent(c, p), || eng.equivalent(p, p), PartialEq::eq);
                        audit.check("implies its expansion", || eng.implies(c, p), || eng.implies(p, p), PartialEq::eq);
                        audit.check("implied by its expansion", || eng.implies(p, c), || eng.implies(p, p), PartialEq::eq);
                    }
                }
            }
            let Some(ds) = union_formulas(&eng, seed) else { continue };
            for scale in [1u32, 37] {
                let counted = ds.clone().map(|mut c| {
                    crate::reduce::tests::count_column::scale_pair_counts(&mut c, eng.limits(), scale).unwrap();
                    c
                });
                let plain = counted.clone().map(|mut p| {
                    p.expand_pair_counts(eng.limits()).unwrap();
                    p
                });
                *cases.entry("union").or_default() += 1;
                audit.case = format!("seed {seed} over a union of leaf sets, coefficients times {scale}");
                counted_binary_case(&mut audit, &eng, "union", [&counted[0], &counted[1]], [&plain[0], &plain[1]]);
            }
        }
    });
    if let Err(e) = run {
        panic!("{}: {e}", audit.case);
    }
    let report = audit.report();
    eprintln!("{cases:?} cases\n{report}");
    assert!(cases.values().all(|&k| k > 40) && cases.len() == 3, "{cases:?} cases");
    assert!(!report.contains("DIFFER") && !report.contains("PANIC"), "{report}");
}

/// The model count of node `side` of level `t` of `f`, folded by a caller
/// through the public level readers: a node's pairs with their coefficients
/// ([`TddLevel::node_pairs`](crate::diagram::TddLevel::node_pairs)), a
/// marginal level's counts, a leaf's labels.
fn count_through_readers(f: &Tdd, t: VtreeIdx, side: crate::diagram::EncodedChildRef, memo: &mut BTreeMap<(u32, u32), BigUint>) -> BigUint {
    use crate::diagram::{ChildRef, ValueRef, ONE_LEAF_IDX, ZERO};
    if side == ZERO.into() {
        return BigUint::ZERO;
    }
    let level = f.stored_level(t);
    let slot = match level.child_decoder().child(side) {
        ChildRef::Value(ValueRef::Inline(n)) => return n.into(),
        ChildRef::Value(ValueRef::Slot(i)) | ChildRef::Node(crate::diagram::NodeIdx(i)) => i,
    };
    if level.is_marginal() {
        return match level.marginal_counts_big().and_then(|b| b.get(slot as usize)) {
            Some(big) => big.clone(),
            None => level.marginal_counts().unwrap()[slot as usize].into(),
        };
    }
    if f.vtree().node(t).is_leaf() {
        return if slot == ONE_LEAF_IDX.0 { 2u32 } else { 1 }.into();
    }
    if let Some(c) = memo.get(&(t.0, slot)) {
        return c.clone();
    }
    let (l, r) = f.vtree().children(t);
    let mut sum = BigUint::ZERO;
    for (pair, k) in level.node_pairs(slot as usize) {
        sum += k.to_biguint() * count_through_readers(f, l, pair.left, memo) * count_through_readers(f, r, pair.right, memo);
    }
    memo.insert((t.0, slot), sum.clone());
    sum
}

/// The diagrams of [`counted_cases`], coefficients as built and times 37,
/// read through every public level reader against their expansions: the
/// three ways to a level give the same level; node by node, the pairs
/// with their coefficients, written as copies, are the expansion's pairs,
/// and `pairs_vec` is that list; `pair_count_at` counts stored pairs and
/// the coefficients sum to `pair_copies`; a caller's count folded over
/// `node_pairs` is that over the expansion and divides its model count by
/// a power of two. `replace_level` refuses a
/// level with coefficients on a vtree that is not counted and copies it on
/// the counted home.
#[test]
fn every_level_reader_on_a_counted_diagram_reads_as_its_expansion() {
    use crate::diagram::{TddBuildError, TddLevel};
    let eng = Engine::new();
    let (mut cases, mut repeated, mut refused) = (0, 0, 0);
    for seed in 0..200u64 {
        let (_, n, diagrams) = counted_cases(&eng, seed);
        for (on, d) in diagrams {
            for scale in [1u32, 37] {
                let what = format!("seed {seed} on the {on}, coefficients times {scale}");
                let mut counted = d.clone();
                crate::reduce::tests::count_column::scale_pair_counts(&mut counted, eng.limits(), scale).unwrap();
                let mut plain = counted.clone();
                plain.expand_pair_counts(eng.limits()).unwrap();
                cases += 1;
                for t in counted.vtree().bottomup() {
                    let level = counted.level(t).unwrap();
                    assert!(std::ptr::eq(level, &counted.levels().unwrap()[t.idx()]) && std::ptr::eq(level, counted.level_view(t).unwrap().level()), "{what}");
                    let expansion: &TddLevel = plain.level(t).unwrap();
                    if level.is_marginal() || counted.vtree().node(t).is_leaf() {
                        continue;
                    }
                    assert_eq!(level.nodes().len(), expansion.nodes().len(), "{what}: level {t:?}");
                    let mut copies = 0u128;
                    for i in 0..level.nodes().len() {
                        let read: Vec<(ChildPair, u128)> = level.node_pairs(i).map(|(p, k)| (p, k.to_u128().unwrap())).collect();
                        assert_eq!(level.pair_count_at(i), read.len(), "{what}: level {t:?} node {i}");
                        let mut written: Vec<ChildPair> = read.iter().flat_map(|&(p, k)| std::iter::repeat_n(p, k as usize)).collect();
                        written.sort_unstable();
                        let mut expanded: Vec<ChildPair> = expansion.node_pairs(i).map(|(p, k)| { assert_eq!(k.to_u128(), Some(1)); p }).collect();
                        expanded.sort_unstable();
                        assert_eq!(written, expanded, "{what}: level {t:?} node {i}");
                        assert_eq!(sorted(&level.pairs_vec(i)), expanded, "{what}: level {t:?} node {i}");
                        repeated += usize::from(read.iter().any(|&(_, k)| k > 1));
                        copies += read.iter().map(|&(_, k)| k).sum::<u128>();
                    }
                    assert_eq!(copies, level.pair_copies() as u128, "{what}: level {t:?}");
                }
                if !counted.is_zero() {
                    let out = counted.output();
                    let side = crate::diagram::EncodedChildRef::from_raw(out.local.0);
                    let read = count_through_readers(&counted, out.vtree, side, &mut BTreeMap::new());
                    assert_eq!(read, count_through_readers(&plain, out.vtree, side, &mut BTreeMap::new()), "{what}");
                    // The model count also counts the home's variables the
                    // diagram's vtree leaves out, each free.
                    let whole = plain.model_count().unwrap();
                    assert!(read != BigUint::ZERO && (&whole % &read) == BigUint::ZERO && (&whole / &read).count_ones() == 1, "{what}: {read} of {whole}");
                }
                for vtree in [Arc::clone(&Home::new(Vtree::random(n, seed))), Arc::clone(counted.vtree())] {
                    if vtree.num_nodes() != counted.vtree().num_nodes() {
                        continue;
                    }
                    let mut builder = Tdd::builder(&eng, &vtree).unwrap();
                    for t in counted.vtree().bottomup() {
                        let copied = builder.replace_level(&eng, t, counted.level_view(t).unwrap());
                        match (counted.level(t).unwrap().pair_counts_column().is_some(), vtree.counted()) {
                            (true, false) => {
                                refused += 1;
                                assert!(matches!(copied, Err(OperationError::InvalidDiagram(TddBuildError::CountedLevelOffHome { level })) if level == t), "{what}: {copied:?}");
                            }
                            _ => copied.unwrap(),
                        }
                    }
                }
            }
        }
    }
    // With `--cfg tididi_counted` every unweighted vtree is counted, so none refuses.
    let refusals = refused > 20 || (cfg!(tididi_counted) && refused == 0);
    assert!(cases > 100 && repeated > 100 && refusals, "{cases} cases, {repeated} nodes with a coefficient, {refused} refusals");
}
