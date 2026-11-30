//! The function merge ([`LimitConfig::with_function_merge`]): at the topmost
//! small count subtrees of an unweighted diagram on a counted home, compute
//! every node's vector of counts over the live variable leaves under the
//! subtree's root, and point the root's parent at one node per vector.
//!
//! Two nodes of a level `t` with equal vectors denote the same function of
//! the live variables under `t`, summed over the summed-out levels there,
//! and that function is all a parent, a later conjunction or a later sum
//! reads of a node. Which of the two pair lists survives is arbitrary: the
//! lowest index. The vectors are those the tabulation of table levels
//! computes.
//!
//! [`LimitConfig::with_function_merge`]: crate::limits::LimitConfig::with_function_merge

use crate::diagram::tdd::tables::{distinct_rows, kind, live_counts, subtree_levels, Kind, Refusal};
use crate::diagram::Tdd;
use crate::execution::Engine;
use crate::limits::OperationError;
use crate::vtree::VtreeIdx;

/// The most live variables under a root: a vector holds `2^a` entries.
const MAX_LIVE: u32 = 8;

/// The widest level's vectors a keying may hold, as a multiple of the pairs
/// at and under the root.
const SCRATCH_FACTOR: u64 = 4;

/// The most pairs at and under a root. Keying a larger subtree cost more
/// than its merges saved on every model-counting benchmark measured, from
/// 0.17 to 0.57 of a run.
pub(crate) const MAX_PAIRS: u64 = 1 << 20;

/// Root vectors of at most this many words are keyed even when they
/// outnumber the subtree's pairs: measured, 2^12 to 2^16 all gained on
/// model counting, 2^14 the most.
const FLOOR_WORDS: u64 = 1 << 14;

#[cfg(any(test, feature = "testing"))]
thread_local! {
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Key every subtree with at most [`MAX_LIVE`] live variables, whatever its
/// size, on this thread until the guard drops.
#[cfg(any(test, feature = "testing"))]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn force_function_merge() -> impl Drop {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
    Guard(FORCED.with(|f| f.replace(true)))
}

fn forced() -> bool {
    #[cfg(any(test, feature = "testing"))]
    {
        FORCED.with(std::cell::Cell::get)
    }
    #[cfg(not(any(test, feature = "testing")))]
    {
        false
    }
}

/// The roots: bottom-up from level headers, the topmost structural level,
/// not the vtree root nor the output's, with a summed-out level under it,
/// 1 to [`MAX_LIVE`] live variables, at least two nodes, at most
/// [`MAX_PAIRS`] pairs at and under it, root vectors fewer words than those
/// pairs or at most [`FLOOR_WORDS`], no level's vectors above
/// [`SCRATCH_FACTOR`] times them, and no
/// table level at or under it: a table's nodes are read as words, not pairs.
fn choose_roots(tdd: &Tdd, a: &[u32]) -> Vec<VtreeIdx> {
    let vtree = &tdd.vtree;
    let n = vtree.num_nodes();
    let force = forced();
    let mut size = vec![0u64; n];
    let mut scratch = vec![0u64; n];
    let mut summed = vec![false; n];
    let mut ok = vec![false; n];
    let mut table = vec![false; n];
    for t in vtree.bottomup() {
        let i = t.idx();
        match kind(tdd, t) {
            Kind::Live => {}
            Kind::Summed => summed[i] = true,
            Kind::Root | Kind::Under => table[i] = true,
            Kind::Structural => {
                let level = &tdd.levels[i];
                let (l, r) = vtree.children(t);
                let (l, r) = (l.idx(), r.idx());
                let stay = level.live_pairs() as u64 + size[l] + size[r];
                let tab = (level.slot_count() as u64) << a[i].min(63);
                let below = scratch[l].max(scratch[r]);
                summed[i] = summed[l] || summed[r];
                table[i] = table[l] || table[r];
                ok[i] = !table[i]
                    && (1..=MAX_LIVE).contains(&a[i])
                    && summed[i]
                    && level.slot_count() >= 2
                    && (force || (stay <= MAX_PAIRS && below <= stay.saturating_mul(SCRATCH_FACTOR) && (tab < stay || tab <= FLOOR_WORDS)));
                size[i] = stay;
                scratch[i] = below.max(tab);
            }
        }
    }
    let mut roots = Vec::new();
    let root = vtree.root();
    let mut stack = vec![root];
    while let Some(t) = stack.pop() {
        if t != root && t != tdd.output.vtree && ok[t.idx()] {
            roots.push(t);
            continue;
        }
        if kind(tdd, t) != Kind::Structural {
            continue;
        }
        let (l, r) = vtree.children(t);
        stack.push(l);
        stack.push(r);
    }
    roots
}

/// Replace each node's class, numbered in order of first appearance, by
/// the lowest node of the class.
fn to_representatives(rows: &mut [u32]) {
    let mut first: Vec<u32> = Vec::new();
    for (i, row) in rows.iter_mut().enumerate() {
        let k = *row as usize;
        if k == first.len() {
            first.push(i as u32);
        }
        *row = first[k];
    }
}

/// The function merge of a full reduction, after the prune: key the roots
/// [`choose_roots`] picks, merge each root's nodes with equal vectors, and
/// prune what the merges orphaned. Returns the roots keyed.
pub(super) fn merge_functions(eng: &Engine, tdd: &mut Tdd) -> Result<Vec<VtreeIdx>, OperationError> {
    if tdd.weight_table().is_some() || !tdd.vtree.counted() {
        return Err(OperationError::FunctionMergeUnsupported);
    }
    if !tdd.has_marginal_level() || tdd.is_zero() || tdd.is_one() {
        return Ok(Vec::new());
    }
    let lim = eng.limits();
    let start = lim.merge_clock();
    let mut keyed: Vec<VtreeIdx> = Vec::new();
    let a = live_counts(tdd);
    let roots = choose_roots(tdd, &a);
    let mut merged: Vec<VtreeIdx> = Vec::new();
    let mut failed = None;
    for &t in &roots {
        let order = subtree_levels(tdd, t);
        let pairs: u64 = order.iter().map(|u| tdd.levels[u.idx()].live_pairs() as u64).sum();
        // The merge is optional work: a refused reservation skips the root,
        // and any other error still prunes what earlier roots merged.
        let mut rows = match distinct_rows(tdd, lim, &order, t, &a) {
            Ok(Ok(rows)) => rows,
            Ok(Err(Refusal::Overflow)) => {
                lim.record_function_merge(|s| {
                    s.overflow_roots += 1;
                    s.overflow_pairs += pairs;
                });
                continue;
            }
            Ok(Err(Refusal::Zero)) => {
                lim.record_function_merge(|s| {
                    s.zero_roots += 1;
                    s.zero_pairs += pairs;
                });
                continue;
            }
            Err(OperationError::OverBudget) => {
                lim.record_function_merge(|s| s.refused_roots += 1);
                continue;
            }
            Err(e) => {
                failed = Some(e);
                break;
            }
        };
        keyed.push(t);
        let n = rows.len() as u64;
        let count = rows.iter().max().map_or(0, |&k| u64::from(k) + 1);
        lim.record_function_merge(|s| {
            s.roots += 1;
            s.keyed_pairs += pairs;
            s.nodes += n;
            s.classes += count;
        });
        if count < n {
            to_representatives(&mut rows);
            match tdd.merge_level_nodes(lim, t, &rows) {
                Ok(_) => {
                    tdd.levels.forget_pair_total();
                    merged.push(t);
                }
                Err(OperationError::OverBudget) => lim.record_function_merge(|s| s.refused_roots += 1),
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
    }
    if !merged.is_empty()
        && let Err(e) = super::prune::prune_under(eng, tdd, &merged)
    {
        // The merged-away nodes stay as nodes no parent names.
        tdd.dirty.set_loose(None);
        return Err(e);
    }
    #[cfg(test)]
    if !merged.is_empty() {
        check::distinct_at(tdd, &merged);
    }
    if let Some(e) = failed {
        return Err(e);
    }
    let end = lim.merge_clock();
    lim.record_function_merge(|s| {
        s.passes += u64::from(!roots.is_empty());
        if let (Some(start), Some(end)) = (start, end) {
            s.ticks += end.saturating_sub(start);
        }
    });
    Ok(keyed)
}

/// The checker of the tests: the functions at the merge roots, recomputed
/// by enumeration, pairwise distinct after the pass.
#[cfg(test)]
#[path = "tests/function_merge_check.rs"]
pub(crate) mod check;

#[cfg(test)]
#[path = "tests/function_merge.rs"]
mod tests;
