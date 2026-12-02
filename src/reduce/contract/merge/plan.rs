//! Deciding what each twin group does.

use crate::vtree::VtreeIdx;

use crate::limits::{Limits, OperationError};
use crate::diagram::Tdd;

use super::super::scratch::MergeBuffers;

/// What the merge does with one twin group, decided by `plan_groups`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::reduce::contract) enum GroupAction {
    /// Concatenate the selected members' pair lists into the survivor.
    Concat,
    /// Redirect content-equal members onto the survivor without touching its
    /// pair list — the parent rewrite keeps their pairs and pair fusion sums the
    /// multiplicity. The members' pairs are dropped.
    DupRedirect,
}

/// One decided twin group: its action plus the `start..end` range of the flat
/// selected-member buffer holding the members it acts on, survivor first.
pub(in crate::reduce::contract) struct GroupPlan {
    pub(in crate::reduce::contract) action: GroupAction,
    pub(in crate::reduce::contract) start: u32,
    pub(in crate::reduce::contract) end: u32,
}

/// The per-level rules this contraction runs under, decided once before any
/// group acts.
pub(super) struct MergePolicy {
    pub(super) plain_level: bool,
    pub(super) parent_marginal: bool,
    pub(super) t1_scalable: bool,
    /// No level of the diagram is marginal. Determinism (invariant 1) then
    /// makes twin supports pairwise disjoint, the overlap filter could drop
    /// no member, and the plan concatenates every member without it.
    pub(super) disjoint_supports: bool,
}

impl MergePolicy {
    /// Read the level and parent flags that decide which merges are legal
    /// here. `t1_scalable` starts false; the caller sets it from
    /// [`scalable`](Self::scalable) at a plain level of a diagram with a
    /// marginal level.
    pub(super) fn decide(tdd: &Tdd, t1: VtreeIdx, parent: VtreeIdx, diagram_marginal: bool) -> Self {
        // At a plain (no inlined side) level, twin members whose supports
        // overlap (share a pair) are not concat-merged: the union would hold
        // duplicate pairs, which carry a multiplicity only at marginal-flagged
        // levels and break determinism (invariant 1) elsewhere. The greedy
        // filter in `plan_groups` accepts pairwise-disjoint members, one
        // hash-set pass over the group's pairs.
        let plain_level = !tdd.levels[t1.idx()].any_value_ref_side();
        // Content-equal twins at a plain level merge under a marginal-flagged
        // parent: the survivor's pair list already is the shared function, and
        // the member's parent pairs are remapped onto the survivor, where the
        // resulting duplicates are legal multiset entries that pair fusion
        // sums. Under a plain parent the multiplicity has nowhere to live, so
        // they stay apart.
        let parent_marginal = tdd.levels[parent.idx()].any_value_ref_side();
        Self { plain_level, parent_marginal, t1_scalable: false, disjoint_supports: !diagram_marginal }
    }

    /// Whether a child side of the plain level `t1` has marginalization
    /// below it. Overlapping twins there concat-merge unconditionally: a
    /// repeated `(L, R)` pair in the survivor is a multiset term, and the
    /// count recurrences, which sum over a node's pairs, count it k times.
    pub(super) fn scalable(tdd: &Tdd, t1: VtreeIdx, has_marginal_below: &[bool]) -> bool {
        let (t1_l, t1_r) = tdd.vtree.children(t1);
        has_marginal_below.get(t1_l.idx()).copied().unwrap_or(false)
            || has_marginal_below.get(t1_r.idx()).copied().unwrap_or(false)
    }
}

/// `has_marginal_below[v]`: v's vtree subtree (including v itself) contains a
/// marginal level. Stable across one minimize pass: marginalization converts
/// levels between compile phases, never during contraction. Fills `below` in
/// place (buffer reused across contract runs via ContractScratch), charging
/// its growth to `lim`.
///
/// O(vtree nodes), so the caller fills it lazily: on the first merge of a
/// checkout at a plain level of a diagram with a marginal level, never where
/// twin supports are disjoint. See `ContractScratch::has_marginal_below_valid`.
pub(super) fn compute_has_marginal_below_into(
    lim: &Limits,
    tdd: &Tdd,
    below: &mut Vec<bool>,
) -> Result<(), OperationError> {
    let n = tdd.vtree.num_nodes();
    below.clear();
    lim.try_resize(below, n, false)?;
    for i in 0..n.min(tdd.levels.len()) {
        if tdd.levels[i].is_marginal() {
            let mut v = Some(VtreeIdx(i as u32));
            while let Some(x) = v {
                if below[x.idx()] {
                    break; // ancestors above already marked by an earlier walk
                }
                below[x.idx()] = true;
                v = tdd.vtree.node(x).parent();
            }
        }
    }
    Ok(())
}

/// Pass A: decide every group's action before any of them commits, so the
/// rebuilt level's arena can be reserved at its exact size (the overlap
/// filter drops members; a duplicate-redirect group drops its members'
/// pairs). Deciding first is equivalent to deciding on commit: a node belongs
/// to at most one twin group. `sel` holds each acting group's members
/// contiguously and ascending, survivor first, and the plans are left sorted
/// by survivor, the order the rebuild meets them in.
///
/// The planner buffers are reserved up front, sized by the widest group and
/// its pair mass, so a refused reservation returns before any group is
/// planned and the loop itself pushes without checking.
pub(super) fn plan_groups(
    lim: &Limits,
    tdd: &Tdd,
    t1: VtreeIdx,
    policy: &MergePolicy,
    group_starts: &[u32],
    flat_groups: &[u32],
    bufs: &mut MergeBuffers,
) -> Result<(), OperationError> {
    let MergeBuffers {
        filtered, duplicate_members, keep_pairs_sorted, member_pairs, seen_pairs, seen_stamp, sel, group_plans, words, ..
    } = bufs;
    let plain_level = policy.plain_level;
    // Without a marginal level no pair can repeat, and every group takes
    // the concat-all plan below; the filter's set of pairs was most of a
    // Boolean diagram's contraction. `rebuild_level` checks the
    // disjointness in debug builds.
    let t1_scalable = policy.t1_scalable || policy.disjoint_supports;
    let parent_marginal = policy.parent_marginal;
    let level = &tdd.levels[t1.idx()];
    let group_bounds = |g: usize| {
        let start = group_starts[g] as usize;
        let end = if g + 1 < group_starts.len() { group_starts[g + 1] as usize } else { flat_groups.len() };
        (start, end)
    };
    lim.reserve_exact(sel, flat_groups.len())?;
    lim.reserve_exact(words, flat_groups.len())?;
    lim.reserve_exact(group_plans, group_starts.len())?;
    if !plain_level || t1_scalable {
        // Every group concatenates whole, as the searches list it, and `sel`
        // is `flat_groups`: at a marginal-flagged level duplicate pairs are
        // legal multiset entries, and so they are on the scalable plain path
        // (`MergePolicy::scalable`).
        sel.extend_from_slice(flat_groups);
        group_plans.extend((0..group_starts.len()).map(|g| {
            let (start, end) = group_bounds(g);
            GroupPlan { action: GroupAction::Concat, start: start as u32, end: end as u32 }
        }));
    } else {
        // The overlap filter below holds one group's members and pairs at a
        // time: `filtered` and `duplicate_members` up to the widest group,
        // `keep_pairs_sorted` and `member_pairs` up to the longest pair list,
        // `seen_pairs` up to the largest group's pair mass.
        let mass_of = |group: &[u32]| group.iter().map(|&idx| level.pair_count_at(idx as usize)).sum::<usize>();
        let (mut max_members, mut max_pairs, mut max_mass) = (0usize, 0usize, 0usize);
        for g in 0..group_starts.len() {
            let (start, end) = group_bounds(g);
            let group = &flat_groups[start..end];
            max_members = max_members.max(group.len());
            max_pairs = group.iter().fold(max_pairs, |m, &idx| m.max(level.pair_count_at(idx as usize)));
            max_mass = max_mass.max(mass_of(group));
        }
        lim.reserve_exact(filtered, max_members)?;
        lim.reserve_exact(duplicate_members, max_members)?;
        lim.reserve_exact(keep_pairs_sorted, max_pairs)?;
        lim.reserve_exact(member_pairs, max_pairs)?;
        lim.try_resize(seen_pairs, seen_table_size(max_mass), SeenPair::default())?;
        // The per-group buffers are cleared before each group below.
        for g in 0..group_starts.len() {
            let (start, end) = group_bounds(g);
            let group = &flat_groups[start..end];
            let keep = group[0];
            filtered.clear();
            duplicate_members.clear();
            keep_pairs_sorted.clear();
            let mut seen = start_group(seen_pairs, seen_stamp, mass_of(group));
            filtered.push(keep);
            for p in level.pairs_iter_of_idx(keep as usize) {
                seen.file((p.left.0, p.right.0));
                keep_pairs_sorted.push((p.left.0, p.right.0));
            }
            keep_pairs_sorted.sort_unstable();
            for &idx in &group[1..] {
                let mut overlap = false;
                member_pairs.clear();
                for p in level.pairs_iter_of_idx(idx as usize) {
                    let lr = (p.left.0, p.right.0);
                    overlap |= seen.has(lr);
                    member_pairs.push(lr);
                }
                if !overlap {
                    for &lr in member_pairs.iter() {
                        seen.file(lr);
                    }
                    filtered.push(idx);
                } else if parent_marginal {
                    member_pairs.sort_unstable();
                    if member_pairs == keep_pairs_sorted {
                        duplicate_members.push(idx);
                    }
                }
            }
            // Dups are redirected only when no two members have disjoint
            // supports; a mixed group concatenates first, and the duplicate member
            // is then no longer content-equal to the grown survivor, so it
            // stays a separate node.
            let take_dups = !duplicate_members.is_empty() && filtered.len() < 2;
            let sel_start = sel.len();
            let action = if take_dups {
                // Redirect the content-equal members onto the survivor without
                // touching its pair list; the parent rewrite keeps the members'
                // pairs and pair fusion sums the multiplicity. Appends nothing to
                // the arena, so this group is charged nothing below.
                sel.push(keep);
                sel.extend_from_slice(duplicate_members);
                GroupAction::DupRedirect
            } else if filtered.len() >= 2 {
                // Disjoint-support concat merge. Content-equal members (if any)
                // are skipped this round: the survivor's function grows, so a
                // duplicate redirect against the grown survivor would no longer carry
                // the right value. They are re-examined on the next fixpoint
                // iteration (and stay unmerged if no longer content-equal —
                // sound, non-canonical residue).
                sel.extend_from_slice(filtered); // filtered[0] == keep
                GroupAction::Concat
            } else {
                // Nothing in this group can act this round.
                continue;
            };
            group_plans.push(GroupPlan { action, start: sel_start as u32, end: sel.len() as u32 });
        }
    }
    // The searches list groups by lowest member already; the sort is a check.
    if !group_plans.is_sorted_by_key(|p| sel[p.start as usize]) {
        group_plans.sort_unstable_by_key(|p| sel[p.start as usize]);
    }
    Ok(())
}

/// A cell of the overlap filter's table: a pair, packed, and the stamp of
/// the group that filed it. Stamp 0 is a cell never written.
#[derive(Clone, Copy, Default)]
pub(in crate::reduce::contract) struct SeenPair {
    pair: u64,
    stamp: u32,
}

/// The cells the overlap filter probes for a group of `mass` pairs: a power
/// of two at most half full.
pub(super) fn seen_table_size(mass: usize) -> usize {
    (2 * mass).next_power_of_two().max(8)
}

/// One group's view of the overlap filter's table: its first
/// [`seen_table_size`] cells, where a cell holds a pair of this group only
/// if it carries this group's stamp.
pub(super) struct Seen<'a> {
    cells: &'a mut [SeenPair],
    stamp: u32,
    shift: u32,
}

/// Start the overlap filter of a group of `mass` pairs on `cells`, which
/// are at least [`seen_table_size`]`(mass)` long. A fresh stamp per group
/// empties the table without writing it: clearing it cost every group the
/// cells of the largest one. On u32 wrap the stamps are zeroed and it
/// restarts at 1.
pub(super) fn start_group<'a>(cells: &'a mut [SeenPair], stamp: &mut u32, mass: usize) -> Seen<'a> {
    *stamp = match stamp.checked_add(1) {
        Some(s) => s,
        None => {
            cells.fill(SeenPair::default());
            1
        }
    };
    let size = seen_table_size(mass);
    Seen { cells: &mut cells[..size], stamp: *stamp, shift: u64::BITS - size.trailing_zeros() }
}

impl Seen<'_> {
    /// The cell holding `pair` under this group's stamp, or else the free
    /// cell its probe ends at.
    #[inline]
    fn probe(&self, pair: u64) -> usize {
        let mask = self.cells.len() - 1;
        let mut h = (pair.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize;
        loop {
            let cell = self.cells[h];
            if cell.stamp != self.stamp || cell.pair == pair {
                return h;
            }
            h = (h + 1) & mask;
        }
    }

    #[inline]
    pub(super) fn has(&self, (l, r): (u32, u32)) -> bool {
        let pair = (u64::from(l) << 32) | u64::from(r);
        let cell = self.cells[self.probe(pair)];
        cell.stamp == self.stamp
    }

    #[inline]
    pub(super) fn file(&mut self, (l, r): (u32, u32)) {
        let pair = (u64::from(l) << 32) | u64::from(r);
        let h = self.probe(pair);
        self.cells[h] = SeenPair { pair, stamp: self.stamp };
    }
}
