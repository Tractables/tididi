//! Twin contraction at leaf-adjacent levels: rewrite
//! `(Pos_x, S) + (Neg_x, S) → (One_x, S)`.
//!
//! The same operation as `contract_twins` (merge nodes that share parent
//! context), specialized for leaves: leaf labels (Pos/Neg/One) are implicit
//! indices in parent pair lists rather than stored nodes, so the generic path
//! over a level's `nodes` cannot reach them. `contract_leaf_twins` walks the
//! parent pair lists directly and rewrites the co-occurrence to `(One_x, S)`.
//!
//! The rewrite is all-or-nothing per leaf: the labels referenced at a leaf
//! must be a subset of `{Pos, Neg}` or of `{One}`, never both
//! (`test_helpers::check::check_determinism`), so a leaf's parent level is
//! rewritten only when every pair list there admits it (every `(Pos, S)` has
//! its `(Neg, S)` partner in the same list, and vice versa).

use crate::diagram::Pass;
use crate::Engine;
use crate::diagram::ChildSide;
use crate::diagram::{EncodedChildRef, ChildPair, NodeKind, Tdd, TddLevel, ONE_LEAF_IDX, POS_LEAF_IDX, NEG_LEAF_IDX};
use crate::limits::{Limits, OperationError, Transient};
use crate::vtree::{Vtree, VtreeIdx, VtreeNode};

/// Rewrite `(Pos_x, S) + (Neg_x, S)` pairs to `(One_x, S)` wherever feasible —
/// the leaf-specialized form of twin contraction.
///
/// For each internal vtree node `v` whose left or right child is a leaf, check
/// whether every parent pair list on that side admits the rewrite. If yes, do
/// it. Otherwise leave `v`'s level unchanged on that side.
///
/// Returns true if any rewrite happened.
///
/// With `record`, a level that admits the rewrite is left as it is and its
/// leaf is pushed there instead: each of its nodes holds `(Pos, S)` exactly
/// when it holds `(Neg, S)`, for the caller to drop the leaf.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when the partner lists a level is classified
/// with cannot be reserved, or `record` cannot grow; the levels already
/// rewritten or recorded stay so and the rest stay queued for the next call.
pub(crate) fn contract_leaf_twins(eng: &Engine, tdd: &mut Tdd, mut record: Option<&mut Vec<VtreeIdx>>) -> Result<bool, OperationError> {
    let vtree = tdd.vtree.clone();
    let n = vtree.num_nodes();
    // Every site that mutates a pair list pushes its level here, so the
    // per-call cost is O(|dirty|) instead of O(num_vtree_nodes).
    let mut dirty = tdd.dirty.take(Pass::LeafContract);
    if dirty.is_empty() {
        return Ok(false);
    }
    // The list may name a level more than once ([`Dirty::dedup_above`]).
    dirty.sort_unstable();
    dirty.dedup();
    // Hints only: a level is refused off its hinted node where that node
    // refuses, whatever level the hint was taken at, and is classified in
    // full otherwise. Without room for them there are none.
    let mut refused = eng.scratch.reduce.leaf_refused.checkout_preserving(eng);
    if refused.len() < 2 * n && eng.limits().try_resize(&mut refused, 2 * n, NO_HINT).is_err() {
        refused.clear();
    }
    let mut changed = false;
    for (k, &vi_raw) in dirty.iter().enumerate() {
        if vi_raw as usize >= n { continue; }
        match contract_leaf_sides(eng, tdd, &vtree, VtreeIdx(vi_raw), &mut refused, record.as_deref_mut()) {
            Ok(fired) => changed |= fired,
            Err(e) => {
                tdd.dirty.requeue(Pass::LeafContract, dirty[k..].iter().copied());
                return Err(e);
            }
        }
    }
    Ok(changed)
}

/// An entry of the refusal hints that names no node.
const NO_HINT: u32 = u32::MAX;

/// Contract each variable leaf child of `vi`, left side then right. A
/// region is skipped: its side names value slots, and slots 1 and 2 would
/// read as the labels `Pos` and `Neg`. A duplicate dirty entry is
/// reprocessed; re-classifying an already-contracted level finds no literal
/// pair and does nothing. `refused` holds the hints
/// [`try_contract_leaf_twins`] reads and writes.
fn contract_leaf_sides(
    eng: &Engine,
    tdd: &mut Tdd,
    vtree: &Vtree,
    vi: VtreeIdx,
    refused: &mut [u32],
    mut record: Option<&mut Vec<VtreeIdx>>,
) -> Result<bool, OperationError> {
    let (left, right) = match *vtree.node(vi) {
        VtreeNode::Internal { left, right, .. } => (left, right),
        VtreeNode::Leaf { .. } => return Ok(false),
    };
    let mut changed = false;
    for (leaf, side) in [(left, ChildSide::Left), (right, ChildSide::Right)] {
        if vtree.node(leaf).is_leaf() && !vtree.node(leaf).is_region() && try_contract_leaf_twins(eng, tdd, vi, side, refused)? {
            match record.as_deref_mut() {
                Some(record) => {
                    debug_assert!(!tdd.levels[leaf.idx()].is_marginal() && !tdd.levels[vi.idx()].is_marginal());
                    eng.limits().try_push(record, leaf)?;
                }
                None => {
                    rewrite_level(eng.limits(), tdd, vi, side)?;
                    changed = true;
                }
            }
        }
    }
    Ok(changed)
}

/// Whether every node of `parent_vi`'s level admits the rewrite on `side`
/// and one holds a literal there. `side = ChildSide::Left` means the leaf is
/// the left child.
///
/// One node that refuses the rewrite refuses it for the level, so a stored
/// level is first tested at the node that refused the last classification
/// on the same vtree node and side, its entry in `refused` (any diagram's
/// level there, so a hint only): a level a conjunction rebuilt or a merge
/// changed mostly refuses where it refused before. A level refused is
/// noted there with its first refusing node.
fn try_contract_leaf_twins(
    eng: &Engine,
    tdd: &Tdd,
    parent_vi: VtreeIdx,
    side: ChildSide,
    refused: &mut [u32],
) -> Result<bool, OperationError> {
    let level = &tdd.levels[parent_vi.idx()];
    if level.slot_count() == 0 { return Ok(false); }
    if level.pair_counts_column().is_some() {
        return try_contract_counted(eng.limits(), level, side);
    }
    // A stored level's nodes are read as slices of its arena.
    let Some(stored) = level.stored() else {
        return try_contract_described(eng, tdd, parent_vi, side);
    };
    let hint = refused.get_mut(2 * parent_vi.idx() + side as usize);
    if let Some(&at) = hint.as_deref()
        && let Some(node) = stored.nodes().get(at as usize)
        && matches!(classify_narrow(stored.of(node), side), Some(Class::NotContractible))
    {
        return Ok(false);
    }

    // One pass in node order, stopping at the first node that refuses the
    // rewrite: most levels that refuse it refuse it near the start. A node
    // of up to [`SMALL_PAIRS`] pairs is classified on the stack
    // ([`classify_narrow`]), a wider one in two lists reused across the
    // level's nodes so the sort buffers are allocated once per level, not
    // per node, and charged only while the level is classified.
    let lim = eng.limits();
    let mut pos: Transient<'_, Vec<EncodedChildRef>> = Transient::new(lim, Vec::new());
    let mut neg: Transient<'_, Vec<EncodedChildRef>> = Transient::new(lim, Vec::new());
    let mut any_literal = false;
    for (i, node) in stored.nodes().iter().enumerate() {
        let pairs = stored.of(node);
        let class = match classify_narrow(pairs, side) {
            Some(class) => class,
            None => classify(lim, pairs.iter().copied(), side, &mut pos, &mut neg)?,
        };
        match class {
            Class::AllContractible { has_literal } => any_literal |= has_literal,
            Class::NotContractible => {
                if let Some(hint) = hint {
                    *hint = i as u32;
                }
                return Ok(false);
            }
        }
    }
    Ok(any_literal)
}

/// [`try_contract_leaf_twins`] on a level held as the description of its
/// pairs. A node's pairs are its first pair shifted by the offsets every
/// node shares, so whether a node admits the rewrite, and whether it holds a
/// literal, depends only on its first pair's label on `side`: one node of
/// each label is classified, off the description, about the side's distinct
/// labels times a node's pairs, not the level's pairs. A level that admits
/// the rewrite is built stored for it ([`rewrite_level`]).
fn try_contract_described(eng: &Engine, tdd: &Tdd, parent_vi: VtreeIdx, side: ChildSide) -> Result<bool, OperationError> {
    let d = tdd.levels[parent_vi.idx()].implicit().expect("an implicit level");
    let mut labels: rustc_hash::FxHashMap<i64, usize> = rustc_hash::FxHashMap::default();
    d.each_side_first(side, |label, node| {
        labels.entry(label).or_insert(node);
    });
    let lim = eng.limits();
    let mut pos: Transient<'_, Vec<EncodedChildRef>> = Transient::new(lim, Vec::new());
    let mut neg: Transient<'_, Vec<EncodedChildRef>> = Transient::new(lim, Vec::new());
    let mut any_literal = false;
    for &node in labels.values() {
        match classify(lim, d.places(node), side, &mut pos, &mut neg)? {
            Class::AllContractible { has_literal } => any_literal |= has_literal,
            Class::NotContractible => return Ok(false),
        }
    }
    Ok(any_literal)
}

enum Class {
    /// Pair list is OK to rewrite on this side. `has_literal` = at least one
    /// Pos/Neg pair exists (so this is mode-literal in part); if false, the
    /// pair list is purely One on this side and the rewrite is a no-op here.
    AllContractible { has_literal: bool },
    /// At least one Pos has no matching Neg (or vice versa) within this pair
    /// list. Contracting would change the function; bail.
    NotContractible,
}

/// Split a pair into `(leaf_label, partner_ref)` when the leaf is on `side`.
#[inline(always)]
fn split_leaf_side(p: ChildPair, side: ChildSide) -> (EncodedChildRef, EncodedChildRef) {
    side.pick((p.left, p.right), (p.right, p.left))
}

/// Sort `pos` and `neg` partner slices and return the resulting [`Class`].
#[inline]
fn finish_classify(pos: &mut [EncodedChildRef], neg: &mut [EncodedChildRef], has_one: bool) -> Class {
    let has_literal = !pos.is_empty() || !neg.is_empty();
    // Mode-mixed lists and partner lists of different lengths are not contractible.
    if (has_literal && has_one) || pos.len() != neg.len() {
        return Class::NotContractible;
    }
    pos.sort_unstable();
    neg.sort_unstable();
    if pos == neg { Class::AllContractible { has_literal } } else { Class::NotContractible }
}

/// [`classify`] of a stored node's pair list of at most [`SMALL_PAIRS`]
/// pairs, collecting nothing in memory, or `None` for a wider one. A node of
/// one pair admits the rewrite only where its label on `side` is `One`: a
/// lone literal has no opposite-polarity partner.
#[inline(always)]
fn classify_narrow(pairs: &[ChildPair], side: ChildSide) -> Option<Class> {
    Some(match *pairs {
        [pair] => {
            let (label, _) = split_leaf_side(pair, side);
            if label == ONE_LEAF_IDX.into() {
                Class::AllContractible { has_literal: false }
            } else {
                Class::NotContractible
            }
        }
        [p, q] => classify_two(p, q, side),
        ref pairs if pairs.len() <= SMALL_PAIRS => classify_small(pairs, side),
        _ => return None,
    })
}

/// [`classify`] of a pair list of two pairs, read off their labels with
/// nothing collected: both `One`, or `Pos` and `Neg` with one partner.
#[inline]
fn classify_two(p: ChildPair, q: ChildPair, side: ChildSide) -> Class {
    let ((a, x), (b, y)) = (split_leaf_side(p, side), split_leaf_side(q, side));
    let (one, pos, neg): (EncodedChildRef, EncodedChildRef, EncodedChildRef) =
        (ONE_LEAF_IDX.into(), POS_LEAF_IDX.into(), NEG_LEAF_IDX.into());
    if a == one && b == one {
        Class::AllContractible { has_literal: false }
    } else if x == y && (a == pos && b == neg || a == neg && b == pos) {
        Class::AllContractible { has_literal: true }
    } else {
        Class::NotContractible
    }
}

/// The widest node [`classify_small`] classifies on the stack.
const SMALL_PAIRS: usize = 8;

/// [`classify`] of a pair list of at most [`SMALL_PAIRS`] pairs, its
/// partners collected and sorted on the stack.
#[inline]
fn classify_small(pairs: &[ChildPair], side: ChildSide) -> Class {
    let (one, pos_label, neg_label): (EncodedChildRef, EncodedChildRef, EncodedChildRef) =
        (ONE_LEAF_IDX.into(), POS_LEAF_IDX.into(), NEG_LEAF_IDX.into());
    let (mut pos, mut neg) = ([one; SMALL_PAIRS], [one; SMALL_PAIRS]);
    let (mut np, mut nn, mut has_one) = (0usize, 0usize, false);
    for &p in pairs {
        let (label, partner) = split_leaf_side(p, side);
        if label == pos_label {
            pos[np] = partner;
            np += 1;
        } else if label == neg_label {
            neg[nn] = partner;
            nn += 1;
        } else if label == one {
            has_one = true;
        } else {
            return Class::NotContractible;
        }
    }
    finish_classify(&mut pos[..np], &mut neg[..nn], has_one)
}

/// `pos` and `neg` are the caller's buffers for the partners of the `Pos` and
/// `Neg` pairs; they are cleared here and grown against `lim`.
fn classify(
    lim: &Limits,
    pairs: impl Iterator<Item = ChildPair>,
    side: ChildSide,
    pos: &mut Vec<EncodedChildRef>,
    neg: &mut Vec<EncodedChildRef>,
) -> Result<Class, OperationError> {
    pos.clear();
    neg.clear();
    let mut has_one = false;
    for p in pairs {
        let (label, partner) = split_leaf_side(p, side);
        if label == POS_LEAF_IDX.into() { lim.try_push(pos, partner)?; }
        else if label == NEG_LEAF_IDX.into() { lim.try_push(neg, partner)?; }
        else if label == ONE_LEAF_IDX.into() { has_one = true; }
        else { return Ok(Class::NotContractible); }
    }
    Ok(finish_classify(pos, neg, has_one))
}

/// [`try_contract_leaf_twins`] on a level with a count column: a node's
/// `Pos` and `Neg` partners are compared as multisets, each partner with the
/// sum of its pairs' coefficients.
#[cold]
#[inline(never)]
fn try_contract_counted(lim: &Limits, level: &TddLevel, side: ChildSide) -> Result<bool, OperationError> {
    let mut pos: Transient<'_, Vec<(EncodedChildRef, u64)>> = Transient::new(lim, Vec::new());
    let mut neg: Transient<'_, Vec<(EncodedChildRef, u64)>> = Transient::new(lim, Vec::new());
    let mut any_literal = false;
    for i in 0..level.nodes().len() {
        pos.clear();
        neg.clear();
        let mut has_one = false;
        for (p, c) in level.counted_pairs_of_idx(i) {
            let (label, partner) = split_leaf_side(p, side);
            // A coefficient past `u64` leaves the level as it is.
            let Some(c) = level.coef_u64(c) else { return Ok(false) };
            if label == POS_LEAF_IDX.into() {
                lim.try_push(&mut pos, (partner, c))?;
            } else if label == NEG_LEAF_IDX.into() {
                lim.try_push(&mut neg, (partner, c))?;
            } else if label == ONE_LEAF_IDX.into() {
                has_one = true;
            } else {
                return Ok(false);
            }
        }
        let has_literal = !pos.is_empty() || !neg.is_empty();
        if has_literal && has_one {
            return Ok(false);
        }
        let mut past = false;
        for list in [&mut *pos, &mut *neg] {
            list.sort_unstable_by_key(|&(r, _)| r);
            list.dedup_by(|later, kept| {
                let same = later.0 == kept.0;
                if same {
                    kept.1 = kept.1.checked_add(later.1).unwrap_or_else(|| {
                        past = true;
                        0
                    });
                }
                same
            });
        }
        if past || *pos != *neg {
            return Ok(false);
        }
        any_literal |= has_literal;
    }
    Ok(any_literal)
}

/// Whether `parent`'s level holds a node and every node names its leaf on
/// `side` by a literal only, holding `(Pos, S)` exactly as often as
/// `(Neg, S)`: a side the rewrite below would name true. An empty level, such
/// as one outside the subtree of an output below the root, has no such side,
/// as [`try_contract_leaf_twins`] contracts nothing there.
#[cfg(debug_assertions)]
pub(crate) fn is_full_twin_side(tdd: &Tdd, parent: VtreeIdx, side: ChildSide) -> bool {
    let level = &tdd.levels[parent.idx()];
    let (pos_label, neg_label): (EncodedChildRef, EncodedChildRef) = (POS_LEAF_IDX.into(), NEG_LEAF_IDX.into());
    level.slot_count() > 0 && (0..level.slot_count()).all(|i| {
        let (mut pos, mut neg) = (Vec::new(), Vec::new());
        for p in level.pairs_iter_of_idx(i) {
            match split_leaf_side(p, side) {
                (label, partner) if label == pos_label => pos.push(partner),
                (label, partner) if label == neg_label => neg.push(partner),
                _ => return false,
            }
        }
        pos.sort_unstable();
        neg.sort_unstable();
        !pos.is_empty() && pos == neg
    })
}

/// Panic if a diagram on a home has a full twin side at a leaf
/// ([`is_full_twin_side`]), as no certified one may.
#[cfg(debug_assertions)]
pub(crate) fn assert_no_full_twin_side(tdd: &Tdd) {
    let vtree = &tdd.vtree;
    if !vtree.on_home() || tdd.is_zero() || tdd.is_one() {
        return;
    }
    for t in vtree.bottomup() {
        let VtreeNode::Internal { left, right, .. } = *vtree.node(t) else { continue };
        if tdd.levels[t.idx()].is_marginal() {
            continue;
        }
        for (leaf, side) in [(left, ChildSide::Left), (right, ChildSide::Right)] {
            if vtree.node(leaf).is_leaf() && !tdd.levels[leaf.idx()].is_marginal() {
                assert!(!is_full_twin_side(tdd, t, side), "a certified diagram has a full twin side at leaf {} of level {}", leaf.0, t.0);
            }
        }
    }
}

/// Apply the `(Pos_x, S) + (Neg_x, S) → (One_x, S)` rewrite to every pair list
/// at `parent_vi`'s level, in place.
///
/// Precondition: every internal node at the level is `Class::AllContractible`
/// on `side` (its labels there are all `One`, or literals whose `(Pos, S)` and
/// `(Neg, S)` multisets are equal).
///
/// # Soundness
///
/// Each node is rewritten with a write cursor trailing a read cursor inside
/// the node's own arena range. A `(Pos, S)` pair becomes `(One, S)`, its
/// `(Neg, S)` partner is dropped and a `One` pair is copied, so the write
/// index advances at most once per read and never overtakes it; ranges at a
/// level are pairwise disjoint (`compact_pairs_if_stale` verifies this before
/// sliding), so a cursor never reaches another node's pairs. Node indices are
/// unchanged, and nothing is allocated but the room an implicit level is
/// stored in, through `lim`, before the rewrite starts.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when that room is refused; the level is
/// then as it was.
fn rewrite_level(lim: &Limits, tdd: &mut Tdd, parent_vi: VtreeIdx, side: ChildSide) -> Result<(), OperationError> {
    if tdd.levels[parent_vi.idx()].pair_counts_column().is_some() {
        return rewrite_counted_level(lim, tdd, parent_vi, side);
    }
    // A contracted level leaves the description: an implicit one that
    // admits the rewrite is built stored where its pairs lie, and the close
    // at the end of the operation describes what is affine again.
    tdd.levels[parent_vi.idx()].store_if_implicit(lim)?;
    let pairs = tdd.rewrite_level(parent_vi, |level| {
        // The level's live pairs, the pairs its nodes hold once rewritten.
        let mut pairs = 0usize;
        for i in 0..level.nodes().len() {
            if let NodeKind::Inline(p) = level.node(i).kind() {
                pairs += 1;
                // A single-pair node is labelled `One` on `side` (the first
                // pass of `try_contract_leaf_twins` refused the level on a
                // lone literal), and `One` pairs are copied verbatim.
                debug_assert!(
                    {
                        let (label, _) = split_leaf_side(p, side);
                        label != POS_LEAF_IDX.into() && label != NEG_LEAF_IDX.into()
                    },
                    "leaf rewrite: a contractible level cannot hold a single-pair literal node"
                );
                continue;
            }
            let range = level.pair_range_at(i);
            let (start, old_len) = (range.start, range.len());
            let mut w = start;
            let arena = level.pairs.stored_mut();
            for r in start..start + old_len {
                let p = arena[r];
                let (label, _) = split_leaf_side(p, side);
                if label == NEG_LEAF_IDX.into() {
                    // Dropped: its matching Pos contributes the (One, partner)
                    // pair. No re-sort and no dedup: pair lists are unordered,
                    // `classify` rejected the mode-mixed lists that could mint a
                    // new duplicate, and duplicates already present (legal in a
                    // marginalized diagram) must be carried through one-for-one.
                    continue;
                }
                let np = if label == POS_LEAF_IDX.into() {
                    side.pick(ChildPair::new(ONE_LEAF_IDX, p.right), ChildPair::new(p.left, ONE_LEAF_IDX))
                } else {
                    p
                };
                debug_assert!(w <= r, "leaf rewrite: write cursor overtook the read cursor");
                arena[w] = np;
                w += 1;
            }
            let new_len = w - start;
            pairs += new_len;
            debug_assert!(
                new_len == old_len || new_len * 2 == old_len,
                "leaf rewrite: `classify` admits a pure-One list (unchanged) or a matched \
                 literal list (halved), got {new_len} of {old_len}"
            );
            if new_len == old_len {
                // Pure-`One` node (or the empty-multi placeholder): every store above
                // was an identity copy, and the node word already says `new_len`.
                continue;
            }
            // Shrink the node onto the prefix the cursor wrote. The abandoned tail
            // slots are unreferenced arena, tallied into `dead_pairs` for the
            // sweep below; that counter only decides when a sweep runs.
            let dead = level.reencode_shrunk(i, start, old_len, new_len);
            level.note_dead_pairs(dead);
        }

        // `value_ref_sides` still describes the level: every marginal-side ref was
        // copied through verbatim. The dropped slots stay in the arena until the
        // level's compaction threshold; no pair-arena offset is held across it.
        level.compact_pairs_if_stale();
        pairs
    });
    tdd.levels[parent_vi.idx()].leave_live_pairs(pairs);
    Ok(())
}

/// [`rewrite_level`] of a level with a count column, into a level of its
/// own: each `(Pos, S)` becomes `(One, S)` with its coefficient, and each
/// `(Neg, S)` is dropped. Repeated pairs stay repeated.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when an allocation is refused; the
/// level is then as it was.
#[cold]
#[inline(never)]
fn rewrite_counted_level(lim: &Limits, tdd: &mut Tdd, parent_vi: VtreeIdx, side: ChildSide) -> Result<(), OperationError> {
    let old = &tdd.levels[parent_vi.idx()];
    let fresh = TddLevel::build_counted(lim, old, old.nodes().len(), |i, buf, column| {
        for (p, c) in old.counted_pairs_of_idx(i) {
            let c = column.import(lim, c, old.pair_counts_column().expect("a counted level has a column"))?;
            let (label, _) = split_leaf_side(p, side);
            if label == NEG_LEAF_IDX.into() {
                continue;
            }
            let p = if label == POS_LEAF_IDX.into() {
                side.pick(ChildPair::new(ONE_LEAF_IDX, p.right), ChildPair::new(p.left, ONE_LEAF_IDX))
            } else {
                p
            };
            lim.try_push(buf, (p, c))?;
        }
        Ok(())
    })?;
    tdd.rewrite_level(parent_vi, |level| *level = fresh);
    Ok(())
}
