//! Content-twin merge (a twin-contraction mechanism).
//!
//! Two nodes at the same level can be raw-identical (same pair multisets) yet
//! sit in different parent contexts, so the context-based
//! `sweep::contract_all_twins` — which groups by the multiset of
//! `(parent_node, sibling)` contexts — cannot see them.
//! `merge_content_equal_nodes` detects them by pair-multiset content, through
//! the same grouping over a node's own pairs instead of its contexts, and
//! rewrites parent/output refs onto the canonical node.
//!
//! The prune, merge, contract fixpoint that drives the merge is
//! `reduce::driver::Reduction::content_twins`.

use crate::Engine;

use crate::diagram::Tdd;
use crate::limits::{Limits, OperationError};
use crate::vtree::VtreeIdx;

use super::fingerprint::{group_twins_by_entries, ContentEntries, TwinEntries};
use super::scratch::ContractScratch;

/// The levels this merge canonicalizes, children before parents; the checker
/// `test_helpers::check::marginal::check_twin_canonicality` walks the same set.
///
/// Empty on a diagram with no marginal level (the `# Soundness` block on
/// `merge_content_equal_nodes`). Otherwise every internal vtree node whose own
/// level and whose parent's level are explicit: a marginal level has counts,
/// not pair structure, and a level under a marginal ancestor is unreferenced.
pub(crate) fn content_twin_scan_levels(tdd: &Tdd) -> Vec<VtreeIdx> {
    if !tdd.has_marginal_level() {
        return Vec::new();
    }
    tdd.vtree
        .internal_bottomup_slice()
        .iter()
        .copied()
        .filter(|&v| {
            !tdd.levels[v.idx()].has_no_pairs()
                && tdd
                    .vtree
                    .node(v)
                    .parent()
                    .is_none_or(|p| !tdd.levels[p.idx()].has_no_pairs())
        })
        .collect()
}

/// The share of a diagram's pairs, as `1 / SAMPLE_SHARE`, that the sample
/// of [`merge_content_equal_nodes`] covers at least.
const SAMPLE_SHARE: usize = 32;

/// Content-based twin merge over every explicit level of a marginalized
/// diagram, returning how many duplicate nodes were redirected onto their
/// canonical twin, and the sample's yield with `min_yield`. A count of 0
/// means invariant 9 holds everywhere the filter reached.
///
/// Two nodes at one level with equal pair multisets are found by the twin
/// grouping over each node's own pairs, and the parent's references and the
/// output reference are rewritten onto the lowest index. The duplicates are
/// left in place as unreferenced nodes; the caller must follow with a prune.
/// The parent level is marked dirty for the next contract pass. Levels are
/// scanned children before parents, so a merge at `L` that makes two nodes of
/// `parent(L)` content-equal is caught later in the same pass.
///
/// # Soundness
///
/// The pass stands down on a diagram with no marginal level. Content equality
/// is function equality there, which invariant 1 forbids between two nodes of
/// one level, and the duplicate pair a redirect leaves at a parent is legal
/// only in a marginalized diagram: a pair list is a multiset feeding a sum,
/// so `c(x)·c(B₁) + c(x)·c(B₂)` with `B₁`, `B₂` content-identical is
/// `2·c(x)·c(B₁)`, two assignment families sharing a value. A content twin in
/// Boolean mode is an upstream determinism violation, not work for this pass.
///
/// `filter`: with `Some(set)`, a level `L` is scanned only when `L` or its
/// marginal child is in `set` (the slot prune reports value merges under the
/// marginal level's index while the twins they mint appear at the parent).
/// With `None`, every explicit level is scanned. A filtered-out level can only
/// be left with unmerged twins, which costs size, not correctness. The set is
/// taken by value because the pass adds to it as it goes.
///
/// `min_yield`: the pass samples the bottom levels that hold a
/// `SAMPLE_SHARE`-th of the diagram's pairs, merging as it goes, and stops
/// there unless the duplicates' pairs make up `min_yield` of the pairs those
/// levels held. The yield returned is the sample's, or the whole pass's
/// where the levels hold fewer pairs than the diagram counts.
pub(crate) fn merge_content_equal_nodes(
    eng: &Engine,
    tdd: &mut Tdd,
    filter: Option<rustc_hash::FxHashSet<u32>>,
    min_yield: Option<f64>,
) -> Result<(usize, Option<f64>), OperationError> {
    // Two copies, so the unsampled scan's level loop carries no sample state.
    match min_yield {
        None => merge_levels::<false>(eng, tdd, filter, 0.0),
        Some(min_yield) => merge_levels::<true>(eng, tdd, filter, min_yield),
    }
}

fn merge_levels<const SAMPLED: bool>(
    eng: &Engine,
    tdd: &mut Tdd,
    filter: Option<rustc_hash::FxHashSet<u32>>,
    min_yield: f64,
) -> Result<(usize, Option<f64>), OperationError> {
    // Marginalized diagrams only (`# Soundness` above).
    if !tdd.has_marginal_level() {
        return Ok((0, None));
    }

    let lim = eng.limits();
    let mut dups_merged = 0usize;

    // Children-before-parents order, collected upfront to avoid borrow issues
    // during the mut walk. `internal_bottomup_slice` is the bottom-up topological
    // order, so a level's parent is always visited strictly later in this pass —
    // which is what lets a single pass chase the merge cascade upward.
    let order = content_twin_scan_levels(tdd);

    // The worklist filter, grown in-pass. A merge at level L rewrites
    // parent(L)'s refs, so parent(L) must be scanned even if last round's
    // worklist did not name it; it is later in `order`, so inserting it here
    // takes effect within this same pass.
    let mut live = filter;

    // The contraction scratch: grouping by content is the contraction's
    // grouping with a node's own pairs as its entries, and no contraction
    // sweep runs while this pass does.
    let mut scratch = eng.scratch.reduce.contract.checkout(eng);
    let mut gate = lim.gate();

    // The pairs the sample's levels held and their duplicates' pairs, until
    // the sample is complete.
    let total = if SAMPLED { tdd.pair_count() } else { 0 };
    let mut sample = SAMPLED.then_some((0usize, 0usize));
    let mut measured = None;

    for level_v in order {
        if SAMPLED
            && let Some((seen, duplicate)) = sample
            && seen.saturating_mul(SAMPLE_SHARE) >= total
        {
            let found = duplicate as f64 / seen.max(1) as f64;
            measured = Some(found);
            sample = None;
            if found < min_yield {
                return Ok((dups_merged, measured));
            }
        }
        let level_idx = level_v.idx();

        // Worklist filter: skip this level if neither it nor a marginal child
        // was touched in the previous round (or earlier in this pass).
        if let Some(set) = live.as_ref() {
            let (cl, cr) = tdd.vtree.children(level_v);
            let touched = set.contains(&level_v.0)
                || (tdd.levels[cl.idx()].is_marginal() && set.contains(&cl.0))
                || (tdd.levels[cr.idx()].is_marginal() && set.contains(&cr.0));
            if !touched {
                continue;
            }
        }

        let level = &tdd.levels[level_idx];
        let width = level.slot_count();
        if width <= 1 {
            continue;
        }
        let entries = ContentEntries(level, tdd.levels.known_live_pairs(level_idx));
        gate.poll(entries.len() as u64)?;
        if SAMPLED && let Some((seen, _)) = sample.as_mut() {
            *seen += entries.len();
        }
        if !group_twins_by_entries(eng, &entries, width, &mut scratch)? {
            continue;
        }
        dups_merged += remap_groups_onto_first(lim, &mut scratch, width)?;
        if SAMPLED && let Some((_, duplicate)) = sample.as_mut() {
            let target = &scratch.remap.content_target[..width];
            *duplicate += (0..width).filter(|&i| target[i] as usize != i).map(|i| level.pair_count_at(i)).sum::<usize>();
        }
        redirect_parent_refs(lim, tdd, level_v, &scratch.remap.content_target[..width], &mut live)?;
    }

    if SAMPLED && let Some((seen, duplicate)) = sample {
        measured = Some(duplicate as f64 / seen.max(1) as f64);
    }
    Ok((dups_merged, measured))
}

/// Fill `scratch.remap.content_target[..width]` with each node's canonical
/// index: itself, or the lowest index of its group. Returns how many nodes
/// map onto another.
fn remap_groups_onto_first(
    lim: &Limits,
    scratch: &mut ContractScratch,
    width: usize,
) -> Result<usize, OperationError> {
    let ContractScratch { remap, group_starts, flat_groups, .. } = scratch;
    let target = &mut remap.content_target;
    lim.try_resize(target, width, 0u32)?;
    for (i, slot) in target.iter_mut().enumerate().take(width) {
        *slot = i as u32;
    }
    let mut dups = 0usize;
    for g in 0..group_starts.len() {
        let start = group_starts[g] as usize;
        let end = group_starts.get(g + 1).map_or(flat_groups.len(), |&e| e as usize);
        let first = flat_groups[start];
        for &member in &flat_groups[start + 1..end] {
            target[member as usize] = first;
        }
        dups += end - start - 1;
    }
    Ok(dups)
}

/// Point the output ref and the parent's refs at each duplicate's canonical
/// node, then mark the parent for the follow-up contract and content scans.
/// The parent keeps its pairs, so a count of them known before is left for
/// the close.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when `lim` refuses the move of an
/// implicit parent; the duplicates are then still referenced, which costs
/// size, not correctness.
fn redirect_parent_refs(
    lim: &Limits,
    tdd: &mut Tdd,
    level_v: VtreeIdx,
    remap: &[u32],
    live: &mut Option<rustc_hash::FxHashSet<u32>>,
) -> Result<(), OperationError> {
    let pairs = tdd.vtree.node(level_v).parent().and_then(|p| tdd.levels.known_live_pairs(p.idx()));
    let Some(parent) = tdd.merge_level_nodes(lim, level_v, remap)? else { return Ok(()) };
    let level = &mut tdd.levels[parent.idx()];
    if let Some(pairs) = pairs.filter(|_| level.implicit().is_none()) {
        level.leave_live_pairs(pairs);
    }
    // In-pass cascade: the rewrite may have made two of the parent's nodes
    // content-equal. The parent is later in `order`, so admitting it to the
    // live worklist means the current pass catches the new twins.
    if let Some(set) = live.as_mut() {
        set.insert(parent.0);
    }
    Ok(())
}
