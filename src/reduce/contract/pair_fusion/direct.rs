//! Pair fusion at an unweighted boundary, one parent node at a time: its groups are found, summed in `u128` and the node
//! rewritten at once, with no plan table and no membership map. A sum past
//! the inline counts takes a slot as the plan path gives it; a node with a
//! big count or a sum past `u128` takes the plan path. The level and store
//! left are the ones the plan path leaves.

use crate::Engine;
use crate::diagram::{ChildDecoder, ChildPair, ChildSide, EncodedChildRef, Tdd, TddLevel, ValueRef};
use crate::limits::{Limits, OperationError, Transient};
use crate::value::{Count, CountRead, CountRef, IntFold};

use super::super::scratch::PFusionScratch;
use super::plan::{
    ascends, assign_groups, explicit_ref, marginal_ref, plan_node, repeats_ref, sort_min, FusionSlots, FEW_PAIRS,
};
use super::rewrite::{ParentRewrite, BITMAP_MIN_PLANS};
use super::{Boundary, PlanEntry};

/// What one parent node's groups sum to.
enum Sums {
    /// No explicit-side ref repeats.
    None,
    /// The fused pairs are in `PFusionScratch::fused`; those whose sum is
    /// not an inline count hold [`PENDING`] for a slot, in the order of their
    /// plans in the caller's list.
    Fused { any_inline: bool },
    /// A count is big or a sum leaves `u128`.
    Plans,
}

/// The marginal-side ref of a fused pair whose slot is not chosen yet: bit
/// 31 set, so no inline count or slot reads as it.
const PENDING: u32 = u32::MAX;

/// Fuse the parent nodes `nodes`, ascending, at `boundary`, whose marginal
/// child holds counts. An implicit parent is stored at its first group, and
/// its pairs lie in the arena in the order it generates them. Adds the groups fused to
/// `fused`. A stop is tested between nodes, once per stride of the pairs
/// read.
pub(super) fn fuse_boundary_direct(
    eng: &Engine,
    tdd: &mut Tdd,
    boundary: Boundary,
    nodes: impl Iterator<Item = usize>,
    sc: &mut PFusionScratch,
    fused: &mut usize,
) -> Result<(), OperationError> {
    let lim = eng.limits();
    let mut rewrite = ParentRewrite::new(lim, BITMAP_MIN_PLANS);
    let walked = walk(eng, tdd, boundary, nodes, sc, &mut rewrite, fused);
    // Every node rewritten before a stop leaves a valid level, so the sweep
    // runs on every exit.
    rewrite.finish(tdd, boundary.parent);
    walked
}

fn walk(
    eng: &Engine,
    tdd: &mut Tdd,
    Boundary { v, parent, side }: Boundary,
    nodes: impl Iterator<Item = usize>,
    sc: &mut PFusionScratch,
    rewrite: &mut ParentRewrite<'_>,
    fused: &mut usize,
) -> Result<(), OperationError> {
    let lim = eng.limits();
    let stride = lim.reduce_poll_stride();
    let mut read = 0u64;
    let mut slots = FusionSlots::<IntFold>::new(lim);
    let mut plans: Transient<'_, Vec<PlanEntry<Count>>> = Transient::new(lim, Vec::new());
    let mut buf = Vec::new();
    for n in nodes {
        let plevel = &tdd.levels[parent.idx()];
        let pairs = plevel.pair_count_at(n);
        read += 1 + pairs as u64;
        if read >= stride {
            read = 0;
            lim.check_stop()?;
        }
        if pairs < 2 {
            continue;
        }
        let node = plevel.pairs_read(n, &mut buf);
        if node.len() <= FEW_PAIRS && !repeats_ref(node, side) {
            continue;
        }
        let counts = tdd.levels[v.idx()].count_column().expect("pair fusion: the marginal level has no count store");
        let ascending = ascends(node, side);
        plans.clear();
        let sums = if ascending {
            sum_runs(lim, counts, (n, node), side, &mut sc.fused, &mut plans)?
        } else if node.len() >= sort_min() {
            sum_by_ref(lim, counts, (n, node), side, sc, &mut plans)?
        } else if node.len() > 2 {
            sum_groups(lim, counts, (n, node), side, sc, &mut plans)?
        } else {
            Sums::None
        };
        match sums {
            Sums::None => {}
            Sums::Plans => {
                plans.clear();
                plan_node::<IntFold>(lim, tdd, (v, side), (n, node), &mut plans, sc)?;
                let any_inline = slots.allocate(eng, tdd, v, &mut plans)?;
                *fused += plans.len();
                rewrite.apply(eng, tdd, parent, side, any_inline, &plans)?;
            }
            Sums::Fused { any_inline } => {
                if !plans.is_empty() {
                    slots.allocate(eng, tdd, v, &mut plans)?;
                    let mut slotted = plans.iter();
                    for pair in sc.fused.iter_mut().filter(|&&mut p| marginal_ref(p, side) == PENDING) {
                        let plan = slotted.next().expect("a plan for each pending pair");
                        *pair = fused_pair(side, plan.x_idx, plan.new_ref);
                    }
                }
                let level = rewrite.open(eng, tdd, parent)?;
                if any_inline {
                    level.set_has_value_refs(side, true);
                }
                *fused += sc.fused.len();
                let dead = rewrite_node(level, n, side, ascending, sc);
                level.note_dead_pairs(dead);
            }
        }
    }
    Ok(())
}

/// The sum of the counts `refs` name, or `None` when one is big or the sum
/// leaves `u128`: then the plan path's exact fold (`IntFold::fold`) gives
/// it, and otherwise the same value.
#[inline(always)]
fn fast_sum(counts: CountRef<'_>, refs: impl Iterator<Item = u32>) -> Option<u128> {
    let mut total = 0u128;
    for raw in refs {
        let CountRead::Fast(c) = counts.read(ChildDecoder::marginal(), EncodedChildRef::from_raw(raw)) else {
            return None;
        };
        total = total.checked_add(c)?;
    }
    Some(total)
}

/// Append to `fused` the pair of `x` and the inline ref of `total`, or, when
/// `total` is not an inline count, a [`PENDING`] pair and its plan to
/// `plans`. Returns whether the ref is inline.
#[inline(always)]
fn push_fused(
    lim: &Limits,
    (n, x, side): (usize, u32, ChildSide),
    total: u128,
    fused: &mut Vec<ChildPair>,
    plans: &mut Vec<PlanEntry<Count>>,
) -> Result<bool, OperationError> {
    let raw = ValueRef::inline_raw(total);
    fused.push(fused_pair(side, x, raw.unwrap_or(PENDING)));
    if raw.is_none() {
        let plan = PlanEntry { node_idx: n, x_idx: x, value: Count::from_u128(total), new_ref: u32::MAX };
        lim.try_push(plans, plan)?;
    }
    Ok(raw.is_some())
}

/// The fused pair of explicit-side ref `x` and marginal-side ref `raw`.
#[inline(always)]
fn fused_pair(side: ChildSide, x: u32, raw: u32) -> ChildPair {
    let (left, right) = side.pick((raw, x), (x, raw));
    ChildPair::new(EncodedChildRef::from_raw(left), EncodedChildRef::from_raw(right))
}

/// [`Sums`] of a node whose pairs ascend by explicit-side ref, so that each
/// group is a run.
fn sum_runs(
    lim: &Limits,
    counts: CountRef<'_>,
    (n, node): (usize, &[ChildPair]),
    side: ChildSide,
    fused: &mut Vec<ChildPair>,
    plans: &mut Vec<PlanEntry<Count>>,
) -> Result<Sums, OperationError> {
    fused.clear();
    lim.reserve(fused, node.len() / 2)?;
    let mut any_inline = false;
    let mut at = 0;
    while at < node.len() {
        let x = explicit_ref(node[at], side);
        let end = at + node[at..].iter().take_while(|&&p| explicit_ref(p, side) == x).count();
        if end - at > 1 {
            let Some(total) = fast_sum(counts, node[at..end].iter().map(|&p| marginal_ref(p, side))) else {
                return Ok(Sums::Plans);
            };
            any_inline |= push_fused(lim, (n, x, side), total, fused, plans)?;
        }
        at = end;
    }
    Ok(match fused.is_empty() {
        true => Sums::None,
        false => Sums::Fused { any_inline },
    })
}

/// The most explicit-side refs per pair a wide node may span to be grouped
/// by direct index ([`sum_by_ref`]) rather than sorted, so that the index,
/// like the hash table, grows with the node's pairs and not with the refs of
/// the level it points into.
const BY_REF_SPAN: u64 = 2;

/// One more than `node`'s widest explicit-side ref, when that is at most
/// [`BY_REF_SPAN`] per pair.
fn by_ref_span(node: &[ChildPair], side: ChildSide) -> Option<usize> {
    let widest = node.iter().map(|&p| explicit_ref(p, side)).max().unwrap_or(0);
    let span = u64::from(widest) + 1;
    (span <= BY_REF_SPAN * node.len() as u64).then_some(span as usize)
}

/// [`Sums`] of a wide node whose pairs do not ascend: [`Sums::Plans`] unless
/// its explicit-side refs all lie below [`by_ref_span`]. Then each pair finds
/// its slot by direct index into `sc.by_ref`, slots numbered in
/// first-occurrence order as [`assign_groups`] numbers them, and its count is
/// summed in the same pass, a group of one included; `sc.pair_slots` and
/// `sc.group_ends` are left as `assign_groups` leaves them.
#[inline(never)]
fn sum_by_ref(
    lim: &Limits,
    counts: CountRef<'_>,
    (n, node): (usize, &[ChildPair]),
    side: ChildSide,
    sc: &mut PFusionScratch,
    plans: &mut Vec<PlanEntry<Count>>,
) -> Result<Sums, OperationError> {
    let Some(span) = by_ref_span(node, side) else {
        return Ok(Sums::Plans);
    };
    let pairs = node.len();
    let most = span.min(pairs);
    if sc.by_ref.len() < span {
        lim.try_resize(&mut sc.by_ref, span, u32::MAX)?;
    }
    for buf in [&mut sc.touched, &mut sc.group_ends] {
        if buf.len() < most {
            lim.try_resize(buf, most, 0)?;
        }
    }
    if sc.pair_slots.len() < pairs {
        lim.try_resize(&mut sc.pair_slots, pairs, 0)?;
    }
    if sc.sums.len() < most {
        lim.try_resize(&mut sc.sums, most, 0)?;
    }
    let by_ref = &mut sc.by_ref[..span];
    let (touched, sizes, sums) = (&mut sc.touched[..most], &mut sc.group_ends[..most], &mut sc.sums[..most]);
    let mut groups = 0usize;
    let mut fast = true;
    for (&p, pair_slot) in node.iter().zip(&mut sc.pair_slots[..pairs]) {
        let x = explicit_ref(p, side);
        let at = &mut by_ref[x as usize];
        if *at == u32::MAX {
            *at = groups as u32;
            touched[groups] = x;
            sizes[groups] = 0;
            sums[groups] = 0;
            groups += 1;
        }
        let slot = *at as usize;
        sizes[slot] += 1;
        *pair_slot = slot as u32;
        let raw = marginal_ref(p, side);
        let total = match counts.read(ChildDecoder::marginal(), EncodedChildRef::from_raw(raw)) {
            CountRead::Fast(c) => sums[slot].checked_add(c),
            _ => None,
        };
        match total {
            Some(total) => sums[slot] = total,
            None => fast = false,
        }
    }
    // The index is empty between nodes.
    for &x in &touched[..groups] {
        by_ref[x as usize] = u32::MAX;
    }
    if !fast {
        return Ok(Sums::Plans);
    }
    if groups == pairs {
        return Ok(Sums::None);
    }
    sc.fused.clear();
    lim.reserve(&mut sc.fused, pairs / 2)?;
    let mut any_inline = false;
    for slot in 0..groups {
        if sizes[slot] > 1 {
            any_inline |= push_fused(lim, (n, touched[slot], side), sums[slot], &mut sc.fused, plans)?;
        }
    }
    Ok(Sums::Fused { any_inline })
}

/// [`Sums`] of a node whose pairs do not ascend, grouped through the table
/// ([`assign_groups`]); the fused pairs come in slot order, which is the
/// order of first occurrence.
fn sum_groups(
    lim: &Limits,
    counts: CountRef<'_>,
    (n, node): (usize, &[ChildPair]),
    side: ChildSide,
    sc: &mut PFusionScratch,
    plans: &mut Vec<PlanEntry<Count>>,
) -> Result<Sums, OperationError> {
    let Some(groups) = assign_groups(lim, node, side, sc)? else {
        return Ok(Sums::None);
    };
    if sc.sums.len() < groups {
        lim.try_resize(&mut sc.sums, groups, 0)?;
    }
    let sums = &mut sc.sums[..groups];
    sums.fill(0);
    let sizes = &sc.group_ends[..groups];
    for (&p, &slot) in node.iter().zip(&sc.pair_slots[..node.len()]) {
        let slot = slot as usize;
        if sizes[slot] > 1 {
            let raw = marginal_ref(p, side);
            let CountRead::Fast(c) = counts.read(ChildDecoder::marginal(), EncodedChildRef::from_raw(raw)) else {
                return Ok(Sums::Plans);
            };
            let Some(total) = sums[slot].checked_add(c) else {
                return Ok(Sums::Plans);
            };
            sums[slot] = total;
        }
    }
    sc.fused.clear();
    lim.reserve(&mut sc.fused, node.len() / 2)?;
    let mut any_inline = false;
    for slot in 0..groups {
        if sizes[slot] > 1 {
            let x = sc.cells[sc.touched[slot] as usize].key;
            any_inline |= push_fused(lim, (n, x, side), sums[slot], &mut sc.fused, plans)?;
        }
    }
    Ok(Sums::Fused { any_inline })
}

/// Rewrite node `n` in place: its pairs outside every group, in order, then
/// `sc.fused`. Its groups are runs where `ascending`, otherwise the slots of
/// `sc.pair_slots` holding more than one pair. Returns the arena slots the
/// shrink abandons.
fn rewrite_node(level: &mut TddLevel, n: usize, side: ChildSide, ascending: bool, sc: &PFusionScratch) -> usize {
    debug_assert!(level.node(n).kind().pairs_in_arena(), "pair fusion: node {n} has groups but no arena range");
    let range = level.pair_range_at(n);
    let (start, old_len) = (range.start, range.len());
    let pairs = &mut level.pairs.stored_mut()[range];
    // The write cursor trails the read cursor, so a kept pair only moves down
    // onto a pair already read.
    let mut write = 0;
    if ascending {
        let mut at = 0;
        while at < old_len {
            let x = explicit_ref(pairs[at], side);
            let mut end = at + 1;
            while end < old_len && explicit_ref(pairs[end], side) == x {
                end += 1;
            }
            if end - at == 1 {
                pairs[write] = pairs[at];
                write += 1;
            }
            at = end;
        }
    } else {
        let sizes = &sc.group_ends;
        for at in 0..old_len {
            if sizes[sc.pair_slots[at] as usize] == 1 {
                pairs[write] = pairs[at];
                write += 1;
            }
        }
    }
    // Each group dropped two pairs or more and adds one, so the fused pairs
    // fit in the node's own range.
    pairs[write..write + sc.fused.len()].copy_from_slice(&sc.fused);
    level.reencode_shrunk(n, start, old_len, write + sc.fused.len())
}
