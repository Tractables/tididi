//! Twin-group contraction: merging nodes that share a parent context.

use crate::Engine;
use crate::diagram::ChildSide;
use crate::vtree::VtreeIdx;

use crate::diagram::{EncodedNode, NodeIdx, Tdd};
use crate::limits::OperationError;

use super::bits;
use super::scratch::{ContractScratch, MergeBuffers, MergeRemap};

mod data;
mod plan;
mod rewrite;

use data::{InOrder, in_order_pairs, rebuild_counted, rebuild_in_order, rebuild_level, reserve_rebuilt};
pub(in crate::reduce::contract) use plan::{GroupAction, GroupPlan, SeenPair};
use plan::{MergePolicy, compute_has_marginal_below_into, plan_groups};
use rewrite::rewrite_parent;
pub(in crate::reduce::contract) use rewrite::{DISCARDED, DROPPED, survivor};

/// Merge all twin groups at level t1, then compact.
///
/// Twins are nodes with identical parent contexts (same (parent, sibling)
/// reference set). Since they always co-occur, their Boolean functions can
/// be disjoined (ORed) into a single node without changing the diagram's overall
/// function. Contraction merges nodes with identical *context* (looking up),
/// as opposed to deduplication which would merge nodes with identical *data*
/// (looking down).
///
/// ## Steps
///
/// 1. **Plan**: decide each group's action, mark its absorbed members and
///    size the rebuilt level's arena from its pair count and the groups.
///
/// 2. **Rebuild**: one pass over the level's survivors in node order unions
///    each group's pairs into its kept node, drops the merged-away nodes,
///    leaves the level's arena with no garbage, and numbers the survivors.
///
/// 3. **Rewrite the parent**: drop the pairs that reference merged-away twins
///    and remap the rest through that map, then sweep the parent's arena
///    once its garbage dominates (`TddLevel::compact_pairs_if_stale`).
///
/// The nodes in `scratch.unnamed`, which no pair of the parent names, are
/// dropped with their pairs in the same rebuild.
///
/// Returns the number of members merged away and nodes dropped; 0 means
/// the level is unchanged.
pub(super) fn contract_twins(
    eng: &Engine,
    tdd: &mut Tdd,
    t1: VtreeIdx,
    parent: VtreeIdx,
    t1_side: ChildSide,
    scratch: &mut ContractScratch,
) -> Result<usize, OperationError> {
    let lim = eng.limits();
    // t1 is never a marginal level here: `contract_child` returns early on one
    // (marginal-side redexes go to pair fusion), so only explicit-side refs are
    // rewritten below.
    let width = tdd.levels[t1.idx()].slot_count();

    // Step 1: plan each group's merge into its first ("kept") node.
    //
    // `remap.absorbed` marks the members merged away; every other node
    // survives. `final_remap` takes each node to its survivor's new index.
    // Both are grown fallibly and before any mutation, so a grow that trips
    // the budget surfaces before the diagram changes. Where the search
    // marked the members as it listed them, both hold its marks. Such a
    // level is rebuilt in node order where its marks allow, reading only
    // each group's lowest member of the lists; any other reads the members'
    // words, in the groups' order, and the members are listed first.
    let in_order = scratch
        .marked
        .and_then(|marks| in_order_pairs(&tdd.levels[t1.idx()], marks, &scratch.unnamed));
    if in_order.is_none() {
        super::fingerprint::list_members(lim, scratch)?;
    } else {
        lim.try_resize(&mut scratch.rooms, scratch.group_starts.len(), 0u32)?;
    }
    let marked = scratch.marked.take().is_some();
    let diagram_marginal = super::sweep::diagram_marginal(tdd, scratch);
    let ContractScratch {
        remap,
        merge: bufs,
        group_starts,
        flat_groups,
        has_marginal_below,
        has_marginal_below_valid,
        unnamed,
        listing,
        twin_class,
        classes,
        member_groups,
        rooms,
        ..
    } = scratch;
    if !marked {
        lim.try_resize(&mut remap.final_remap, width, NodeIdx(0))?;
        bits::cleared(lim, &mut remap.absorbed, width)?;
    }
    debug_assert!(
        !marked || !diagram_marginal,
        "a search marks the members only where every group merges whole"
    );
    let mut policy = MergePolicy::decide(tdd, t1, parent, diagram_marginal);
    bufs.clear();

    // A plain level of a diagram with a marginal level reads the marginal
    // map, a pass over every level of the diagram, filled once per scratch
    // checkout: where a child side of `t1` has marginalization below it,
    // the plan concatenates every member without the overlap filter. A
    // diagram without a marginal level never fills it; its twin supports
    // are disjoint, and the plan concatenates every member anyway.
    if policy.plain_level && diagram_marginal {
        if !*has_marginal_below_valid {
            compute_has_marginal_below_into(lim, tdd, has_marginal_below)?;
            *has_marginal_below_valid = true;
        }
        policy.t1_scalable = MergePolicy::scalable(tdd, t1, has_marginal_below);
    }
    // The rebuild reads the members' stored pairs, so an implicit t1 is
    // built stored first. It is built before the plan, which reads every
    // member's pairs by index, twice where the overlap filter runs: a stored
    // node's pairs are read off its words, an implicit level's generated
    // from its description one node at a time.
    if !group_starts.is_empty() || !unnamed.is_empty() {
        tdd.levels[t1.idx()].store_if_implicit(lim)?;
        tdd.levels.mark_changed(t1);
    }
    plan_groups(lim, tdd, t1, &policy, group_starts, flat_groups, bufs)?;
    let merged_members = if marked {
        debug_assert!(!policy.t1_scalable, "a search marks only in a diagram without a marginal level");
        flat_groups.len() - group_starts.len()
    } else {
        mark_group_members(remap, bufs)
    };
    for &u in unnamed.iter() {
        debug_assert!(
            !bits::has(&remap.absorbed, u),
            "an unnamed node is in no group"
        );
        bits::insert(&mut remap.absorbed, u);
        remap.final_remap[u as usize] = NodeIdx(DISCARDED);
    }
    if merged_members + unnamed.len() == 0 {
        // Nothing merged: level untouched, no compaction or parent rewrite
        // needed. Returning 0 lets `contract_child` report no-progress.
        return Ok(0);
    }
    // Everything the merge allocates is had before it changes anything: the
    // rebuilt level's arenas, and the room an implicit parent is stored in.
    if in_order.is_none() {
        gather_words(bufs, tdd.levels[t1.idx()].nodes.stored());
    }
    let arenas = reserve_rebuilt(lim, &tdd.levels[t1.idx()], remap, bufs, unnamed, in_order)?;
    let mut t1_pairs = arenas.live;
    let parent_room = match tdd.levels[parent.idx()].pairs.implicit() {
        Some(_) => Some(tdd.levels[parent.idx()].store_room(lim)?),
        None => None,
    };
    // The parent's pair lists are remapped and deduplicated below; t1's nodes
    // were merged, so its pair lists and the identity of its nodes changed.
    // The parent's fusion record stands unless a group redirects
    // ([`redirects`]).
    // A level that only lost nodes no pair names keeps its fusion record.
    //
    // Without a marginal level the loose levels stay known
    // ([`Dirty::loose`](crate::diagram::Dirty::loose)): no node its parent
    // level named before the merge is left unnamed by it. A survivor takes
    // its members' pairs, so their children stay named; a parent pair
    // dropped for naming a member has its sibling named beside the
    // survivor, twins having equal contexts; and the parent keeps its
    // nodes. Only the children of the dropped unnamed nodes can lose their
    // last name, and are listed loose after the rebuild.
    let mut loose = match diagram_marginal {
        true => None,
        false => tdd.dirty.take_loose(),
    };
    // What `t1` holds changes, and the parent's pairs.
    if let Some(loose) = loose.as_mut() {
        for t in [t1, parent] {
            if loose.contains(t.0) {
                loose.insert(t.0);
            }
        }
    }
    // Under a marginal child the record is pair fusion's, which a union of
    // members can undo; elsewhere it says no node repeats a pair, which the
    // counted rebuild keeps (below).
    let collected = tdd.dirty.is_fused(t1.0) && {
        let (left, right) = tdd.vtree.children(t1);
        !tdd.levels[left.idx()].is_marginal() && !tdd.levels[right.idx()].is_marginal()
    };
    if merged_members == 0 {
        tdd.invalidate_shrunk(t1);
    } else {
        tdd.invalidate(t1);
    }
    if redirects(&bufs.group_plans) {
        tdd.invalidate(parent);
    } else {
        tdd.invalidate_shrunk(parent);
    }
    tdd.dirty.restore_loose(loose);
    tdd.levels.mark_changed(parent);

    // A repeated pair is legal where a level of the diagram is marginal;
    // elsewhere debug builds check the unions for one.
    let check_disjoint = cfg!(debug_assertions)
        && !diagram_marginal
        && !tdd.levels[t1.idx()].any_value_ref_side();
    match in_order {
        Some(_) => {
            let groups = InOrder {
                class: twin_class,
                classes,
                group_starts,
                flat_groups,
                member_groups,
                rooms,
                unnamed: !unnamed.is_empty(),
            };
            rebuild_in_order(
                &mut tdd.levels[t1.idx()],
                arenas,
                remap,
                groups,
                check_disjoint,
            );
        }
        None if tdd.levels[t1.idx()].pair_counts_column().is_some() => {
            t1_pairs = rebuild_counted(lim, &mut tdd.levels[t1.idx()], arenas, remap, bufs)?;
            // Each union is collected and every other survivor copied, and
            // the merge renames no reference of t1 into its children.
            if collected {
                tdd.dirty.keep_fused(t1.0);
                #[cfg(test)]
                tests::counted::note_kept();
                debug_assert_eq!(
                    tdd.levels[t1.idx()].clone().collect_pair_counts(&crate::limits::Limits::new()).ok(),
                    Some(0),
                    "count level {} kept its record through a twin merge and repeats a pair",
                    t1.0
                );
            }
        }
        None => rebuild_level(
            &mut tdd.levels[t1.idx()],
            arenas,
            remap,
            bufs,
            check_disjoint,
        ),
    }
    // Without a marginal level a rebuilt level, and a parent the rewrite
    // leaves in node order, stay so for the rest of the sweep
    // (`Listing::ordered`), and a later rewrite of either reads no order.
    let known = !diagram_marginal && listing.ordered(parent.idx());
    let (ordered, parent_pairs) = rewrite_parent(lim, tdd, parent, t1_side, remap, parent_room, known)?;
    if !diagram_marginal {
        listing.set_ordered(t1.idx());
        if ordered {
            listing.set_ordered(parent.idx());
        }
    }
    // Reclaim the parent's shrunk pair lists; legal only now that the rewrite
    // is done and no pair-arena offset is held across the call (the caller
    // obligation on `compact_pairs_if_stale`).
    tdd.levels[parent.idx()].compact_pairs_if_stale();
    if !unnamed.is_empty() {
        let (left, right) = tdd.vtree.children(t1);
        for c in [left, right] {
            if !tdd.vtree.node(c).is_leaf() {
                tdd.dirty.add_loose(c.0);
            }
        }
    }
    if tdd.output.vtree == t1 {
        tdd.output.local = survivor(&remap.final_remap, tdd.output.local.idx());
    }
    // The merge's two levels are left their live pairs: t1's counted as
    // its arenas were reserved, or as collected on a counted level, the
    // parent's as it was rewritten.
    tdd.levels[t1.idx()].leave_live_pairs(t1_pairs);
    tdd.levels[parent.idx()].leave_live_pairs(parent_pairs);
    Ok(merged_members + unnamed.len())
}

/// Whether a planned group redirects content-equal members onto its
/// survivor. The parent rewrite keeps the members' pairs, which then repeat
/// the survivor's, so a parent node can hold a pair fusion group it did not
/// hold before. Every other merge drops each pair that names a member, and
/// the pair naming the survivor with the same sibling in its place is
/// already there, twins having equal contexts: a parent node gains no
/// repeated reference, and the parent's fusion record stands.
fn redirects(plans: &[GroupPlan]) -> bool {
    plans.iter().any(|p| p.action == GroupAction::DupRedirect)
}

/// After [`contract_twins`] merged something, whether a group redirected
/// content-equal members onto its survivor ([`redirects`]).
pub(in crate::reduce::contract) fn merged_redirects(scratch: &ContractScratch) -> bool {
    redirects(&scratch.merge.group_plans)
}

/// After [`contract_twins`] merged something, whether every member of every
/// group in `scratch` merged into its survivor by concatenation. Where one
/// did not, the level can still have twins: the overlap filter held it
/// back, to merge in a later round, or it was redirected onto its survivor
/// as a content-equal duplicate, which multiplies the survivor's contexts.
pub(in crate::reduce::contract) fn merged_whole(scratch: &ContractScratch) -> bool {
    let plans = &scratch.merge.group_plans;
    plans.len() == scratch.group_starts.len()
        && scratch.merge.sel.len() == scratch.flat_groups.len()
        && plans.iter().all(|p| p.action == GroupAction::Concat)
}

/// Mark each planned group's absorbed members. A member's `final_remap` entry holds its
/// survivor's old index, with [`DROPPED`] set unless the member is a
/// content-equal redirect, whose entry [`rebuild_level`] sets to the
/// survivor's new number. Returns the number of members merged away — 0
/// means the level is unchanged. Touches only the scratch: the rebuild
/// unions the pairs.
///
fn mark_group_members(
    remap: &mut MergeRemap,
    bufs: &MergeBuffers,
) -> usize {
    // 0 ⇒ every group was overlap-filtered and the level is unchanged; reporting
    // progress then would spin the caller's fixpoint loop.
    let mut merged_members = 0usize;
    let MergeBuffers { sel, group_plans, .. } = bufs;
    for p in group_plans {
        let members = &sel[p.start as usize..p.end as usize];
        let keep = members[0];
        // A content-equal redirect keeps the members' parent pairs, remapped
        // onto the survivor; every other member's are dropped.
        let dropped = if p.action == GroupAction::DupRedirect {
            0
        } else {
            DROPPED
        };
        for &idx in &members[1..] {
            bits::insert(&mut remap.absorbed, idx);
            remap.final_remap[idx as usize] = NodeIdx(keep | dropped);
        }
        merged_members += members.len() - 1;
    }
    merged_members
}

/// Copy each selected member's word out of `nodes`, the level's, into
/// `bufs.words` beside `sel`: the members are scattered over the level, and
/// the reservation and [`rebuild_level`] then read their words in order.
fn gather_words(bufs: &mut MergeBuffers, nodes: &[EncodedNode]) {
    let MergeBuffers { sel, words, .. } = bufs;
    words.clear();
    words.extend(sel.iter().map(|&m| nodes[m as usize]));
}

#[cfg(test)]
mod tests;
