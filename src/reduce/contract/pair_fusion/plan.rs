//! Group pairs into fusion plans and assign their resulting value references.

use crate::Engine;
use rustc_hash::FxHashMap;

use crate::diagram::{ChildPair, Tdd, ValueRef};
use crate::limits::{Limits, OperationError, Transient};
use crate::vtree::VtreeIdx;

use crate::diagram::ChildSide;
use crate::value::slots::SlotValues;

use super::super::scratch::{GroupCell, PFusionScratch, EMPTY_CELL};
use super::{Boundary, PlanEntry};

/// Phase 1: scan the parent nodes `nodes` yields, ascending, and collect
/// per-(node, `x_idx`) groups with > 1 distinct marginal-side index into
/// `out`, computing `c_new` for each. The scan stops after the first node
/// at which `out` holds `chunk_plans` plans or more, so a node's plans are
/// never split between two calls; returns whether `nodes` ran out.
///
/// `out` is in ascending `node_idx` order (Phase 3's cursor walk relies on
/// this).
///
/// The value domain `D` sums each group; the grouping walk is shared by both
/// instantiations, and the domain can never vary per node or per pair.
pub(super) fn collect_fusion_plans<D: SlotValues>(
    eng: &Engine,
    tdd: &Tdd,
    boundary: Boundary,
    nodes: &mut impl Iterator<Item = usize>,
    chunk_plans: usize,
    out: &mut Vec<PlanEntry<D::Value>>,
    scratch: &mut PFusionScratch,
) -> Result<bool, OperationError> {
    let Boundary { v, parent, side } = boundary;
    let plevel = &tdd.levels[parent.idx()];
    // A level can hold billions of pairs, so the sweep tests for a stop once
    // per stride of the nodes and pairs it reads, not once per sweep. This
    // phase only reads, so a stop leaves the diagram as it was.
    let lim = eng.limits();
    let stride = lim.reduce_poll_stride();
    let mut read = 0u64;

    // The grouping key is the raw explicit-side ref (opposite the marginal
    // `side`). Usually it is a dense index into the explicit child level — a
    // node index or, if that side is itself a marginal level referenced only
    // through slots, a slot index. On a both-marginal parent the explicit side
    // can also carry inline marginal refs, whose bit-30 tag puts the raw value
    // near 2^30. The table in `scratch` hashes the key rather than indexing by
    // it, so both kinds are ordinary keys and the table is sized by the node's
    // pair count.
    // An implicit level's node's pairs are generated into `buf`.
    let mut buf = Vec::new();
    for n in &mut *nodes {
        let pairs = plevel.pair_count_at(n);
        read += 1 + pairs as u64;
        if read >= stride {
            read = 0;
            lim.check_stop()?;
        }
        // A group needs two pairs sharing one explicit-side ref, so a node
        // with fewer than two pairs, the common case, has nothing to group.
        if pairs < 2 {
            continue;
        }
        let node = plevel.pairs_read(n, &mut buf);
        if node.len() <= FEW_PAIRS && !repeats_ref(node, side) {
            continue;
        }
        plan_node::<D>(lim, tdd, (v, side), (n, node), out, scratch)?;
        if out.len() >= chunk_plans {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Append node `n`'s plans to `out`, one per explicit-side ref its pairs
/// `node` name more than once, in the order of their first occurrences.
pub(super) fn plan_node<D: SlotValues>(
    lim: &Limits,
    tdd: &Tdd,
    (v, side): (VtreeIdx, ChildSide),
    (n, node): (usize, &[ChildPair]),
    out: &mut Vec<PlanEntry<D::Value>>,
    scratch: &mut PFusionScratch,
) -> Result<(), OperationError> {
    // A node whose pairs ascend by explicit ref holds each group as one run.
    // Two pairs that do not ascend name two refs: nothing to group. A wide
    // node that does not ascend is sorted into runs, which bounds the table's
    // memory ([`SORT_MIN`]).
    if ascends(node, side) {
        group_by_runs::<D>(lim, tdd, (v, side), (n, node), out, &mut scratch.run)
    } else if node.len() >= sort_min() {
        group_by_sorting::<D>(lim, tdd, (v, side), (n, node), out, scratch)
    } else if node.len() > 2 {
        group_by_scatter::<D>(lim, tdd, (v, side), (n, node), out, scratch)
    } else {
        Ok(())
    }
}

/// Whether `node`'s pairs ascend by explicit-side ref.
#[inline(always)]
pub(super) fn ascends(node: &[ChildPair], side: ChildSide) -> bool {
    node.windows(2).all(|w| explicit_ref(w[0], side) <= explicit_ref(w[1], side))
}

/// The explicit-side ref of `pair`: the side opposite the marginal `side`.
#[inline(always)]
pub(super) fn explicit_ref(pair: ChildPair, side: ChildSide) -> u32 {
    side.pick(pair.right.0, pair.left.0)
}

/// The most pairs of a node first tested for a repeated explicit-side ref
/// by comparing every two ([`repeats_ref`]). Most nodes of a boundary
/// parent repeat none, and for so few pairs the test costs less than the
/// ascent test and the grouping it saves.
pub(super) const FEW_PAIRS: usize = 8;

#[inline(always)]
pub(super) fn repeats_ref(node: &[ChildPair], side: ChildSide) -> bool {
    (1..node.len()).any(|i| {
        let x = explicit_ref(node[i], side);
        node[..i].iter().any(|&p| explicit_ref(p, side) == x)
    })
}

/// The fewest pairs a node sorts into runs rather than hashes. The sort
/// bounds memory: a narrower node's table, two to four cells of 8 bytes per
/// pair and kept for the whole sweep, is at most 16 MiB (2^21 cells), where a
/// node of 10^8 pairs would grow it to 2 GiB.
const SORT_MIN: usize = 1 << 20;

// A test pins the threshold on its thread, so a node of thousands of pairs
// takes the sort route.
#[cfg(test)]
use super::tests::pinned_sort_min;

#[cfg(not(test))]
#[inline(always)]
fn pinned_sort_min() -> Option<usize> {
    None
}

/// The fewest pairs a node sorts: [`SORT_MIN`], or what a test pinned.
pub(super) fn sort_min() -> usize {
    pinned_sort_min().unwrap_or(SORT_MIN)
}

/// The marginal-side ref of `pair`: the side `side` names.
#[inline(always)]
pub(super) fn marginal_ref(pair: ChildPair, side: ChildSide) -> u32 {
    side.pick(pair.left.0, pair.right.0)
}

/// Sum the marginal-side refs yielded by `refs` (using `run` as scratch) and
/// build a [`PlanEntry`] for `(n, x_idx)`.
#[inline]
fn plan_from_run<D: SlotValues>(
    lim: &Limits,
    tdd: &Tdd,
    v: VtreeIdx,
    n: usize,
    x_idx: u32,
    refs: impl ExactSizeIterator<Item = u32>,
    run: &mut Vec<u32>,
) -> Result<PlanEntry<D::Value>, OperationError> {
    run.clear();
    lim.reserve(run, refs.len())?;
    run.extend(refs);
    Ok(PlanEntry {
        node_idx: n,
        x_idx,
        value: D::sum_refs(tdd, v, run),
        new_ref: u32::MAX,
    })
}

/// [`group_by_scatter`] for a wide node whose pairs do not ascend: the
/// positions of its pairs are sorted stably by explicit-side ref, a least
/// significant digit radix sort, so each group is a run of positions in
/// occurrence order. A group's plan carries the position of its first pair,
/// and the plans are put in that order, which is the order the table emits
/// them in. Every pass reads and writes in sequence, where the table misses
/// the cache on nearly every pair of a wide node.
pub(super) fn group_by_sorting<D: SlotValues>(
    lim: &Limits,
    tdd: &Tdd,
    (v, side): (VtreeIdx, ChildSide),
    (n, node): (usize, &[ChildPair]),
    out: &mut Vec<PlanEntry<D::Value>>,
    sc: &mut PFusionScratch,
) -> Result<(), OperationError> {
    const DIGIT: u32 = 11;
    const PASSES: usize = (u32::BITS as usize).div_ceil(DIGIT as usize);
    let count = node.len();
    // A node's pairs are counted in `u32` by the level encoding.
    let keyed = &mut sc.keyed;
    keyed.clear();
    lim.reserve(keyed, count)?;
    // Every pass's digit histogram, and the widest key, in the one read that
    // lists the keys: a histogram does not depend on the order the pass
    // finds the keys in, so it is the count each pass would take itself.
    let mut hist = [[0u32; 1 << DIGIT]; PASSES];
    let mut widest = 0u32;
    keyed.extend(node.iter().enumerate().map(|(at, &pair)| {
        let x = explicit_ref(pair, side);
        widest = widest.max(x);
        for (pass, counts) in hist.iter_mut().enumerate() {
            counts[((x >> (pass as u32 * DIGIT)) as usize) & ((1 << DIGIT) - 1)] += 1;
        }
        (x, at as u32)
    }));
    let other = &mut sc.keyed_other;
    other.clear();
    lim.try_resize(other, count, (0u32, 0u32))?;
    let bits = u32::BITS - widest.leading_zeros();
    let mut shift = 0;
    let mut pass = 0;
    while shift < bits {
        let counts = &mut hist[pass];
        // A digit every pair shares leaves the order as it is.
        if !counts.iter().any(|&c| c as usize == count) {
            let mut sum = 0u32;
            for c in counts.iter_mut() {
                let here = *c;
                *c = sum;
                sum += here;
            }
            for &item in keyed.iter() {
                let d = ((item.0 >> shift) as usize) & ((1 << DIGIT) - 1);
                other[counts[d] as usize] = item;
                counts[d] += 1;
            }
            std::mem::swap(keyed, other);
        }
        // Each pass only reads the diagram, so a stop between passes leaves
        // it as it was.
        lim.check_stop()?;
        shift += DIGIT;
        pass += 1;
    }
    let mut found: Vec<(u32, PlanEntry<D::Value>)> = Vec::new();
    let run = &mut sc.run;
    let mut at = 0;
    while at < count {
        let x_idx = keyed[at].0;
        let end = at + keyed[at..].iter().take_while(|&&(x, _)| x == x_idx).count();
        if end - at > 1 {
            let refs = keyed[at..end]
                .iter()
                .map(|&(_, pos)| marginal_ref(node[pos as usize], side));
            let plan = plan_from_run::<D>(lim, tdd, v, n, x_idx, refs, run)?;
            lim.try_push(&mut found, (keyed[at].1, plan))?;
        }
        at = end;
    }
    // First positions are distinct, so the order is total.
    found.sort_unstable_by_key(|&(first, _)| first);
    lim.reserve(out, found.len())?;
    out.extend(found.into_iter().map(|(_, plan)| plan));
    Ok(())
}

/// [`group_by_scatter`] for a node whose pairs ascend by explicit-side ref:
/// each group is a run of them, and the runs come in the order of their first
/// occurrences, which is the order the table emits its groups in. No table is
/// touched, so a wide node costs one read of its pairs.
pub(super) fn group_by_runs<D: SlotValues>(
    lim: &Limits,
    tdd: &Tdd,
    (v, side): (VtreeIdx, ChildSide),
    (n, node): (usize, &[ChildPair]),
    out: &mut Vec<PlanEntry<D::Value>>,
    run: &mut Vec<u32>,
) -> Result<(), OperationError> {
    let mut at = 0;
    while at < node.len() {
        let x_idx = explicit_ref(node[at], side);
        let end = at
            + node[at..]
                .iter()
                .take_while(|&&p| explicit_ref(p, side) == x_idx)
                .count();
        if end - at > 1 {
            let refs = node[at..end].iter().map(|&p| marginal_ref(p, side));
            let plan = plan_from_run::<D>(lim, tdd, v, n, x_idx, refs, run)?;
            lim.try_push(out, plan)?;
        }
        at = end;
    }
    Ok(())
}

/// Group one parent node's pairs by their explicit-side ref through the
/// table in `sc`, and emit a plan for every group holding
/// more than one marginal-side ref. A first pass counts each group and notes
/// each pair's ([`assign_groups`]); a node that repeats no ref stops there. A
/// second lays the groups of two or more out one after another in
/// `sc.grouped`.
///
/// A plan's value sums the group's whole occurrence multiset of marginal-side
/// refs (no dedup): with value-keyed slot sharing a node's pair list may
/// legitimately contain `(x, M)` more than once, each occurrence carrying one
/// earlier plan's `c(M)` contribution. Distinct marginal nodes are disjoint
/// Z-sets, so their values add — `c(L)·v1 + c(L)·v2 + … = c(L)·(v1+v2+…)`,
/// the fusion invariant, in whichever domain `D` is.
pub(super) fn group_by_scatter<D: SlotValues>(
    lim: &Limits,
    tdd: &Tdd,
    (v, side): (VtreeIdx, ChildSide),
    (n, node): (usize, &[ChildPair]),
    out: &mut Vec<PlanEntry<D::Value>>,
    sc: &mut PFusionScratch,
) -> Result<(), OperationError> {
    let Some(groups) = assign_groups(lim, node, side, sc)? else {
        return Ok(());
    };
    let cells = &sc.cells;
    let touched = &sc.touched[..groups];
    let group_ends = &mut sc.group_ends[..groups];
    let pair_slots = &sc.pair_slots[..node.len()];
    // Lay the groups of two or more out in slot order: a slot's entry
    // becomes its group's write cursor, and after the second pass its end.
    let mut total = 0u32;
    for entry in group_ends.iter_mut() {
        let count = *entry;
        *entry = if count > 1 {
            total += count;
            total - count
        } else {
            u32::MAX
        };
    }
    lim.try_resize(&mut sc.grouped, total as usize, 0)?;
    for (&p, &slot) in node.iter().zip(pair_slots.iter()) {
        let at = &mut group_ends[slot as usize];
        if *at != u32::MAX {
            sc.grouped[*at as usize] = marginal_ref(p, side);
            *at += 1;
        }
    }
    // Emit in first-occurrence (touched) order. slot i ↔ the cell touched[i],
    // which holds its x; each group starts where the one before it in slot
    // order ended.
    let mut begin = 0usize;
    for (&h, &end) in touched.iter().zip(group_ends.iter()) {
        if end == u32::MAX {
            // A single pair at this x cannot fuse.
            continue;
        }
        let end = end as usize;
        let x_idx = cells[h as usize].key;
        lim.try_push(
            out,
            PlanEntry {
                node_idx: n,
                x_idx,
                value: D::sum_refs(tdd, v, &sc.grouped[begin..end]),
                new_ref: u32::MAX,
            },
        )?;
        begin = end;
    }
    Ok(())
}

/// The first pass of [`group_by_scatter`]: each of `node`'s pairs gets the
/// slot of its explicit-side ref in `sc.pair_slots`, slots numbered in
/// first-occurrence order; slot `i`'s pair count is `sc.group_ends[i]` and
/// its cell in `sc.cells` is `sc.touched[i]`. Returns the number of slots, or
/// `None` when no ref repeats.
pub(super) fn assign_groups(
    lim: &Limits,
    node: &[ChildPair],
    side: ChildSide,
    sc: &mut PFusionScratch,
) -> Result<Option<usize>, OperationError> {
    let pairs = node.len();
    // At least two cells per pair, so the window is never more than half full
    // and a probe always ends at a cell no group of the node holds. Grown
    // fallibly — an OOM here becomes OverBudget, not a process abort.
    let want = (2 * pairs).next_power_of_two();
    if sc.cells.len() < want {
        lim.try_resize(&mut sc.cells, want, EMPTY_CELL)?;
    }
    // The per-pair and per-group buffers hold at least the widest node's
    // pair count and are written by index, a node's entries over the last
    // node's: a slice's base and length stay in registers through the loop,
    // where a push reloads its vector's length after every store to the
    // table, which might alias it.
    for buf in [&mut sc.touched, &mut sc.group_ends, &mut sc.pair_slots] {
        if buf.len() < pairs {
            lim.try_resize(buf, pairs, 0)?;
        }
    }
    let mask = want - 1;
    let hash_shift = 32 - want.trailing_zeros();
    // The node probes only the first `want` cells, a window of its own size:
    // a narrow node after a wide one stays in cache.
    let cells = &mut sc.cells[..want];
    let touched = &mut sc.touched[..pairs];
    let group_ends = &mut sc.group_ends[..pairs];
    let pair_slots = &mut sc.pair_slots[..pairs];
    // First pass: each pair's slot, and each slot's pair count.
    let mut groups = 0usize;
    let mut repeated = false;
    for (&p, pair_slot) in node.iter().zip(pair_slots.iter_mut()) {
        let x_idx = explicit_ref(p, side);
        // Fibonacci hashing into the table, then linear probing.
        let mut h = (x_idx.wrapping_mul(0x9E37_79B1) >> hash_shift) as usize;
        let slot = loop {
            let cell = cells[h];
            // A cell holds a group of this node only if the slot it names
            // was opened at this cell: no cell is emptied between nodes, and
            // those of earlier nodes read as empty.
            let s = cell.slot as usize;
            if s >= groups || touched[s] != h as u32 {
                // First occurrence of this x for this node: open a group.
                let slot = groups;
                cells[h] = GroupCell {
                    key: x_idx,
                    slot: slot as u32,
                };
                touched[slot] = h as u32;
                group_ends[slot] = 1;
                groups += 1;
                break slot;
            }
            if cell.key == x_idx {
                let slot = cell.slot as usize;
                group_ends[slot] += 1;
                repeated = true;
                break slot;
            }
            h = (h + 1) & mask;
        };
        *pair_slot = slot as u32;
    }
    // Most nodes name each explicit ref once: nothing to fuse.
    Ok(repeated.then_some(groups))
}

/// Phase 2 over one boundary: encode each plan's fused value as a
/// marginal-side ref and fill `plan.new_ref`, a chunk of plans at a time.
///
/// Slot identity is value-keyed: a plan whose value matches another plan of
/// the boundary, in its chunk or an earlier one, or, where the domain seeds
/// the map, an existing slot, shares that slot rather than minting one.
/// Sound because pair lists are multisets: each shared-slot pair occurrence
/// carries one plan's contribution. The map is seeded when the first plan
/// needs a slot; until then nothing was pushed, so the store it reads is the
/// one the boundary started with.
///
/// Never a pinned leaf: the caller resolves that boundary by lookup instead.
pub(super) struct FusionSlots<'a, D: SlotValues> {
    /// Charged as it grows and handed back when the boundary is done.
    by_value: Transient<'a, FxHashMap<D::Key, u32>>,
    seeded: bool,
}

impl<'a, D: SlotValues> FusionSlots<'a, D> {
    pub(super) fn new(lim: &'a Limits) -> Self {
        FusionSlots {
            by_value: Transient::new(lim, FxHashMap::default()),
            seeded: false,
        }
    }

    /// Fill `new_ref` for each of `plans`. Returns `true` if at least one
    /// plan emitted an inline ref (the parent level's marginal-side inline
    /// marker must then be raised in Phase 3).
    pub(super) fn allocate(
        &mut self,
        eng: &Engine,
        tdd: &mut Tdd,
        v: VtreeIdx,
        plans: &mut [PlanEntry<D::Value>],
    ) -> Result<bool, OperationError> {
        let lim = eng.limits();
        let mut any_inline = false;
        let mut reserved = false;
        let count = plans.len();
        for plan in plans.iter_mut() {
            if let Some(raw) = D::inline_ref(&plan.value) {
                plan.new_ref = raw;
                any_inline = true;
                continue;
            }
            // One entry per plan of the chunk beyond whatever is there.
            if !reserved {
                if !self.seeded {
                    D::seed(lim, tdd, v, &mut self.by_value)?;
                    self.seeded = true;
                }
                lim.reserve_map(&mut self.by_value, count)?;
                reserved = true;
            }
            let key = D::key(&plan.value);
            if let Some(&existing) = self.by_value.get(&key) {
                plan.new_ref = ValueRef::slot_raw(existing);
                continue;
            }
            let s = D::push_slot(eng, tdd, v, plan.value.clone())?;
            self.by_value.insert(key, s);
            plan.new_ref = ValueRef::slot_raw(s);
        }
        Ok(any_inline)
    }
}
