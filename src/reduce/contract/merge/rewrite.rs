//! Rewriting the parent level's refs onto the surviving twins.

use crate::diagram::ChildSide;
use crate::vtree::VtreeIdx;

use crate::diagram::{ChildPair, CountColumn, NodeIdx, NodeKind, PairCount, RunMut, SlideRun, StoreRoom, Tdd, TddLevel};
use crate::limits::{Limits, OperationError};

use super::super::scratch::MergeRemap;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::isa::Avx2;
use crate::isa::avx2_fn;

/// Set in a merged-away node's `final_remap` entry, above its survivor's
/// index before the merge, where the parent rewrite drops the pairs naming
/// it: every member but a content-equal one redirected onto its survivor.
/// The parent rewrite reads one entry per pair and needs only the bit;
/// readers that want the survivor's new index read it off the survivor's
/// entry ([`survivor`]). A stored side never has bit 31 set, so no node
/// index reaches it.
pub(in crate::reduce::contract) const DROPPED: u32 = 1 << 31;

/// The `final_remap` entry of a node the merge drops with its pairs, no
/// pair naming it: it has no survivor.
pub(in crate::reduce::contract) const DISCARDED: u32 = u32::MAX;

/// The new index of the survivor of node `old` after the merge: its own
/// entry, or, for a member whose pairs were dropped, its survivor's.
#[inline]
pub(in crate::reduce::contract) fn survivor(final_remap: &[NodeIdx], old: usize) -> NodeIdx {
    let to = final_remap[old].0;
    debug_assert_ne!(to, DISCARDED, "a node the merge drops as unnamed has no survivor");
    if to & DROPPED == 0 { NodeIdx(to) } else { final_remap[(to & !DROPPED) as usize] }
}

/// Filter out parent pairs referencing non-canonical twins and apply the
/// gap-closing remap.
///
/// Twins have identical parent contexts, so every pair referencing a
/// non-canonical twin has a duplicate referencing the canonical one; dropping
/// the non-canonical pairs is an O(n) filter keyed on which twin a pair
/// references, whatever order the pairs are in. t1 is never marginal here (see
/// `contract_twins`), so the t1-side refs are plain node indices that
/// `final_remap` indexes directly.
///
/// Without a count column every allocation it could need was reserved
/// before the pass mutated anything (`room`, the stored arena of an
/// implicit parent). With one, the kept pairs' coefficients move with them,
/// and a node left one pair of coefficient above 1 keeps it in the arena.
///
/// `ordered` says the parent is known to hold its ranges in node order,
/// which is then not read again. Returns whether the parent is left so,
/// and its live pairs, counted as they are written: the merge leaves them
/// for the close.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when a chunk of the count column or
/// the range table's growth is refused; the diagram must then be
/// discarded.
pub(super) fn rewrite_parent(
    lim: &Limits,
    tdd: &mut Tdd,
    parent: VtreeIdx,
    t1_side: ChildSide,
    remap: &MergeRemap,
    room: Option<StoreRoom>,
    ordered: bool,
) -> Result<(bool, usize), OperationError> {
    // Arena garbage from the whole rewrite, accumulated and noted in one charge
    // below: the only reader (`compact_pairs_if_stale`) runs after the loop, so a
    // per-iteration saturating add buys nothing.
    let mut dead_acc = 0usize;
    let parent_level = &mut tdd.levels[parent.idx()];
    if parent_level.implicit().is_some() {
        parent_level.store_moved(room.expect("an implicit parent's room is reserved"), |_| true, |l| l, |r| r);
    }
    // Where the arena holds the ranges in node order, each node's kept pairs
    // move down to a write cursor as they are rewritten, which leaves the
    // arena with no dead pairs and the parent no sweep to run; otherwise
    // each node shrinks in place and its tail is left dead. The side is a
    // constant of each slide's loop.
    debug_assert!(!ordered || parent_level.ranges_in_node_order(), "a parent known in node order is so");
    if ordered || parent_level.ranges_in_node_order() {
        let live = match t1_side {
            ChildSide::Left => slide_remapped::<true>(lim, parent_level, &remap.final_remap)?,
            ChildSide::Right => slide_remapped::<false>(lim, parent_level, &remap.final_remap)?,
        };
        return Ok((true, live));
    }
    if parent_level.pair_counts_column().is_some() {
        let live = match t1_side {
            ChildSide::Left => rewrite_counted_in_place::<true>(lim, parent_level, &remap.final_remap)?,
            ChildSide::Right => rewrite_counted_in_place::<false>(lim, parent_level, &remap.final_remap)?,
        };
        return Ok((false, live));
    }
    let mut live = 0usize;
    for node_idx in 0..parent_level.nodes().len() {
        let kind = parent_level.node(node_idx).kind();
        let Some(range) = parent_level.arena_range(kind) else {
            remap_inline_node(parent_level, node_idx, t1_side, &remap.final_remap);
            live += 1;
            continue;
        };
        let new_len = keep_canonical_pairs(parent_level, node_idx, t1_side, remap);
        live += new_len;
        if new_len < range.len() {
            dead_acc += parent_level.reencode_shrunk(node_idx, range.start, range.len(), new_len);
        }
    }
    parent_level.note_dead_pairs(dead_acc);
    Ok((false, live))
}

/// Nodes of fewer pairs are rewritten one pair at a time even where
/// [`remap_avx2`] runs. Thresholds of 8 and 16 cost more instructions than
/// 4 on every instance measured.
#[cfg(all(target_arch = "x86_64", not(miri)))]
const AVX2_PAIRS: usize = 4;

/// [`rewrite_parent`]'s slide of a parent whose ranges are in node order.
#[inline(always)]
fn slide_remapped<const LEFT: bool>(lim: &Limits, level: &mut TddLevel, final_remap: &[NodeIdx]) -> Result<usize, OperationError> {
    let one = |pair| {
        let (pair, kept) = canonical_pair::<LEFT>(pair, final_remap);
        debug_assert!(kept, "an inline node's pair is never dropped");
        pair
    };
    assert!(!final_remap.is_empty(), "a merged level has nodes");
    let simd = simd();
    let mut buf = Vec::new();
    level.slide_pairs(lim, one, |seg, from, cursor, counts| match counts {
        None => Ok(remap_from::<LEFT>(simd, seg, from, final_remap)),
        Some(column) => slide_counted::<LEFT>(lim, simd, seg, from, cursor, column, &mut buf, final_remap),
    })
}

/// Point an inline node's single pair at the survivor of its T1-side twin
/// class. By the twin invariant that pair always references a canonical node,
/// so it is never dropped — only remapped, and the node stays inline.
fn remap_inline_node(
    level: &mut TddLevel,
    node_idx: usize,
    t1_side: ChildSide,
    final_remap: &[NodeIdx],
) {
    let node = &mut level.nodes.stored_mut()[node_idx];
    let tv_old = if t1_side == ChildSide::Left { node.a } else { node.b };
    let tv_new = survivor(final_remap, tv_old as usize).0;
    if t1_side == ChildSide::Left {
        node.a = tv_new;
    } else {
        node.b = tv_new;
    }
}

/// Compact a multi-pair node in place, keeping the pairs whose T1-side ref
/// survives the merge and remapping each onto its survivor. Returns how many
/// pairs are left; the node's recorded length is not touched.
///
/// A duplicate redirected content-equal twin is kept, not dropped: remapping it onto
/// the survivor mints a duplicate `(survivor, marginal)` pair whose count pair
/// fusion sums. That is also how a fusion redex is minted here — two pairs at
/// one node sharing an explicit-side ref with distinct marginal-side refs.
fn keep_canonical_pairs(
    level: &mut TddLevel,
    node_idx: usize,
    t1_side: ChildSide,
    remap: &MergeRemap,
) -> usize {
    let pairs = level.pairs_mut(node_idx);
    let mut write = 0;
    for read in 0..pairs.len() {
        let (pair, kept) = canonical_pair_on(pairs[read], t1_side, &remap.final_remap);
        pairs[write] = pair;
        write += usize::from(kept);
    }
    write
}

/// A parent pair after the merge, remapped onto its T1-side ref's survivor,
/// and whether it is kept: where that ref survives the merge or was
/// redirected as a content-equal duplicate. A pair not kept duplicates one
/// naming the survivor. The callers write every pair at their write cursor
/// and advance it by the flag, with no branch on it: which pairs are kept
/// follows no pattern a branch predictor learns. `LEFT` says whether T1 is
/// the left child.
#[inline(always)]
fn canonical_pair<const LEFT: bool>(mut pair: ChildPair, final_remap: &[NodeIdx]) -> (ChildPair, bool) {
    let f = if LEFT { &mut pair.left } else { &mut pair.right };
    let to = final_remap[f.0 as usize].0;
    debug_assert_ne!(to, DISCARDED, "a pair names a node the merge drops as unnamed");
    *f = NodeIdx(to & !DROPPED).into();
    (pair, to & DROPPED == 0)
}

/// Rewrite `seg[read..]` through [`canonical_pair`], writing the kept pairs
/// in order from `seg[kept]`, and return the kept count; `kept` is at most
/// `read`.
#[inline(always)]
pub(super) fn remap_pairs<const LEFT: bool>(seg: &mut [ChildPair], read: usize, mut kept: usize, final_remap: &[NodeIdx]) -> usize {
    debug_assert!(kept <= read);
    for r in read..seg.len() {
        let (pair, k) = canonical_pair::<LEFT>(seg[r], final_remap);
        // Safety: `kept` grows by at most one a pair read, so it stays at
        // most `r`.
        unsafe { *seg.get_unchecked_mut(kept) = pair };
        kept += usize::from(k);
    }
    kept
}

/// For each of the 16 masks of dropped pairs among four, the 32-bit lanes
/// that move the kept pairs, in order, to the front of a vector.
#[cfg(all(target_arch = "x86_64", not(miri)))]
const KEEP_LANES: [[i32; 8]; 16] = {
    let mut lanes = [[0i32; 8]; 16];
    let mut mask = 0;
    while mask < 16 {
        let (mut pair, mut to) = (0, 0);
        while pair < 4 {
            if (mask >> pair) & 1 == 0 {
                lanes[mask][2 * to] = 2 * pair;
                lanes[mask][2 * to + 1] = 2 * pair + 1;
                to += 1;
            }
            pair += 1;
        }
        mask += 1;
    }
    lanes
};

avx2_fn! {
    /// [`remap_pairs`] from `seg[from]` with the kept count at zero, four
    /// pairs at a time: their T1-side refs gathered from `final_remap`,
    /// the kept ones moved to the front of the vector and the vector
    /// stored at the write cursor, which is at most the read cursor, so
    /// the store overwrites no pair not yet read. The last pairs are left
    /// to `remap_pairs`.
    ///
    /// A ref past `final_remap`, which no valid diagram holds, is clamped
    /// to its last entry rather than read past it, so `final_remap` must
    /// not be empty. The lanes of dropped pairs keep their flag; the store
    /// puts them past the kept ones, where the next write or the slide's
    /// truncation covers them.
    #[inline(never)]
    pub(super) fn remap_avx2<const LEFT: bool>(
        _: Avx2,
        seg: &mut [ChildPair],
        from: usize,
        final_remap: &[NodeIdx],
    ) -> usize {
        use core::arch::x86_64::*;
        let n = seg.len();
        let base = seg.as_mut_ptr();
        let remap = final_remap.as_ptr().cast::<i32>();
        let low = _mm256_set1_epi64x(0xFFFF_FFFF);
        let top = _mm256_set1_epi64x(final_remap.len() as i64 - 1);
        let (mut read, mut kept) = (from, 0usize);
        while read + 4 <= n {
            debug_assert!(
                seg[read..read + 4]
                    .iter()
                    .all(|p| ((if LEFT { p.left.0 } else { p.right.0 }) as usize) < final_remap.len()),
                "a parent pair names a node of the merged level"
            );
            // Safety: `read + 4 <= n`, and `ChildPair` is two `u32`s
            // (`repr(C)`), left first.
            let v = unsafe { _mm256_loadu_si256(base.add(read).cast()) };
            let refs = if LEFT { _mm256_and_si256(v, low) } else { _mm256_srli_epi64::<32>(v) };
            // The high half of each 64-bit lane is zero in both operands.
            let refs = _mm256_min_epu32(refs, top);
            // Safety: every ref is clamped below `final_remap.len()`.
            let to = unsafe { _mm256_i64gather_epi32::<4>(remap, refs) };
            let dropped = _mm_movemask_ps(_mm_castsi128_ps(to)) as usize;
            let to = _mm256_cvtepu32_epi64(to);
            let pairs = if LEFT {
                _mm256_or_si256(_mm256_andnot_si256(low, v), to)
            } else {
                _mm256_or_si256(_mm256_and_si256(v, low), _mm256_slli_epi64::<32>(to))
            };
            // Safety: `dropped` is four bits, and `KEEP_LANES[dropped]` is
            // eight `i32`s.
            let lanes = unsafe { _mm256_loadu_si256(KEEP_LANES.get_unchecked(dropped).as_ptr().cast()) };
            // Safety: `kept <= read`, so the four pairs stored lie within
            // `seg[..read + 4]`.
            unsafe {
                _mm256_storeu_si256(
                    base.add(kept).cast(),
                    _mm256_permutevar8x32_epi32(pairs, lanes),
                );
            }
            kept += 4 - dropped.count_ones() as usize;
            read += 4;
        }
        remap_pairs::<LEFT>(seg, read, kept, final_remap)
    }
}

/// [`canonical_pair`] with T1's side read at run time.
#[inline]
fn canonical_pair_on(pair: ChildPair, t1_side: ChildSide, final_remap: &[NodeIdx]) -> (ChildPair, bool) {
    match t1_side {
        ChildSide::Left => canonical_pair::<true>(pair, final_remap),
        ChildSide::Right => canonical_pair::<false>(pair, final_remap),
    }
}

/// [`rewrite_parent`] on a parent with a count column whose ranges are not
/// in node order: each node's kept pairs move down within its range with
/// their coefficients, and the nodes left fewer pairs are shrunk once every
/// node is rewritten.
fn rewrite_counted_in_place<const LEFT: bool>(
    lim: &Limits,
    level: &mut TddLevel,
    final_remap: &[NodeIdx],
) -> Result<usize, OperationError> {
    assert!(!final_remap.is_empty(), "a merged level has nodes");
    let simd = simd();
    let mut buf = Vec::new();
    let mut shrunk: Vec<(usize, usize)> = Vec::new();
    let mut live = 0usize;
    let (pairs, counts) = level.pairs.stored_counted_mut();
    let ranges = &level.ranges;
    for (i, node) in level.nodes.stored_mut().iter_mut().enumerate() {
        let range = match node.kind() {
            NodeKind::Inline(_) => {
                let tv = if LEFT { &mut node.a } else { &mut node.b };
                *tv = survivor(final_remap, *tv as usize).0;
                live += 1;
                continue;
            }
            NodeKind::Multi { start, len } => start as usize..(start + len) as usize,
            NodeKind::MultiRanged(r) => {
                let e = &ranges[r as usize];
                e.start as usize..(e.start + e.len) as usize
            }
        };
        let seg = &mut pairs[range.clone()];
        let kept = match counts.run_mut(range.clone()) {
            RunMut::Ones => remap_from::<LEFT>(simd, seg, 0, final_remap),
            RunMut::Counts(cs) => {
                let at = cs.as_mut_ptr();
                // Safety: `cs` holds the coefficients of `seg`, slot for slot.
                unsafe { remap_counted_from::<LEFT>(simd, seg, 0, at, at, final_remap) }
            }
            RunMut::Straddles => remap_counted_buffered::<LEFT>(lim, simd, seg, 0, range.start, counts, &mut buf, final_remap)?,
        };
        live += kept;
        if kept < range.len() {
            lim.try_push(&mut shrunk, (i, kept))?;
        }
    }
    for (i, kept) in shrunk {
        let range = level.arena_range(level.node(i).kind()).expect("a shrunk node is in the arena");
        level.shrink_counted_node(lim, i, range, kept)?;
    }
    level.pairs.drop_trivial_counts();
    Ok(live)
}

/// The vector unit the rewrite runs on, where there is one.
#[cfg(all(target_arch = "x86_64", not(miri)))]
type Simd = Option<Avx2>;
#[cfg(not(all(target_arch = "x86_64", not(miri))))]
type Simd = Option<std::convert::Infallible>;

fn simd() -> Simd {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    return Avx2::detect();
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    None
}

/// [`remap_pairs`] of `seg[from..]` with the kept count at zero, on the
/// vector unit where there is one and the pairs are enough.
#[inline(always)]
fn remap_from<const LEFT: bool>(simd: Simd, seg: &mut [ChildPair], from: usize, final_remap: &[NodeIdx]) -> usize {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if let Some(avx2) = simd
        && seg.len() - from >= AVX2_PAIRS
    {
        // Safety: an `Avx2` exists only where the processor has the
        // features `remap_avx2` enables; the callers' `final_remap` is not
        // empty.
        return unsafe { remap_avx2::<LEFT>(avx2, seg, from, final_remap) };
    }
    let _ = simd;
    remap_pairs::<LEFT>(seg, from, 0, final_remap)
}

/// [`remap_from`] on a level with a count column, the pairs read from the
/// arena slot `cursor + from` and written from `cursor`, their
/// coefficients moved with them.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn slide_counted<const LEFT: bool>(
    lim: &Limits,
    simd: Simd,
    seg: &mut [ChildPair],
    from: usize,
    cursor: usize,
    column: &mut CountColumn,
    buf: &mut Vec<PairCount>,
    final_remap: &[NodeIdx],
) -> Result<usize, OperationError> {
    Ok(match column.slide_run(lim, cursor + from, cursor, seg.len() - from)? {
        SlideRun::Ones => remap_from::<LEFT>(simd, seg, from, final_remap),
        SlideRun::FillOnes(dst) => {
            let kept = remap_from::<LEFT>(simd, seg, from, final_remap);
            dst[..kept].fill(1);
            kept
        }
        SlideRun::Same(cs) => {
            let at = cs.as_mut_ptr();
            // Safety: `cs` holds the coefficients of `seg`, slot for slot.
            unsafe { remap_counted_from::<LEFT>(simd, seg, from, at, at, final_remap) }
        }
        // Safety: `src` holds the coefficients of `seg[from..]` and `dst`
        // as many slots, in another chunk.
        SlideRun::Apart(src, dst) => unsafe {
            remap_counted_from::<LEFT>(simd, seg, from, src.as_ptr().wrapping_sub(from), dst.as_mut_ptr(), final_remap)
        },
        SlideRun::Straddles => remap_counted_buffered::<LEFT>(lim, simd, seg, from, cursor, column, buf, final_remap)?,
    })
}

/// [`slide_counted`] for pairs whose coefficients are read or written
/// across a chunk's end: they are gathered into `buf`, rewritten there
/// with the pairs, and the kept ones written back from `cursor`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn remap_counted_buffered<const LEFT: bool>(
    lim: &Limits,
    simd: Simd,
    seg: &mut [ChildPair],
    from: usize,
    cursor: usize,
    column: &mut CountColumn,
    buf: &mut Vec<PairCount>,
    final_remap: &[NodeIdx],
) -> Result<usize, OperationError> {
    let start = cursor + from;
    buf.clear();
    lim.reserve(buf, seg.len() - from)?;
    let _: Result<(), std::convert::Infallible> = column.try_for_each_run(start..cursor + seg.len(), |_, cs| {
        buf.extend_from_slice(cs);
        Ok(())
    });
    let at = buf.as_mut_ptr();
    // Safety: `buf` holds the coefficients of `seg[from..]`; the `k`-th
    // kept one is written over that of pair `from + k`, already read.
    let kept = unsafe { remap_counted_from::<LEFT>(simd, seg, from, at.cast_const().wrapping_sub(from), at, final_remap) };
    column.set_run(lim, cursor, &buf[..kept])?;
    Ok(kept)
}

/// [`remap_from`] with the coefficients moving with the pairs: pair `r`'s
/// read at `read.wrapping_add(r)`, the `k`-th kept one's written at
/// `write.add(k)`.
///
/// # Safety
///
/// `read.wrapping_add(r)` is readable for every `r` in `from..seg.len()`,
/// `write.add(k)` writable for every `k` below `seg.len() - from`, and a
/// write at `write.add(k)` changes no `read.wrapping_add(r)` with
/// `r > from + k`.
#[inline(always)]
unsafe fn remap_counted_from<const LEFT: bool>(
    simd: Simd,
    seg: &mut [ChildPair],
    from: usize,
    read: *const PairCount,
    write: *mut PairCount,
    final_remap: &[NodeIdx],
) -> usize {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if let Some(avx2) = simd
        && seg.len() - from >= AVX2_PAIRS
    {
        // Safety: as in `remap_from`, and the caller's.
        return unsafe { remap_counted_avx2::<LEFT>(avx2, seg, from, read, write, final_remap) };
    }
    let _ = simd;
    // Safety: the caller's.
    unsafe { remap_counted::<LEFT>(seg, from, from, 0, read, write, final_remap) }
}

/// [`remap_pairs`] from `seg[r0]` and the kept count `kept`, with the
/// coefficients as [`remap_counted_from`] moves them.
///
/// # Safety
///
/// As [`remap_counted_from`]'s, with `kept` at most `r0 - from`.
#[inline(always)]
unsafe fn remap_counted<const LEFT: bool>(
    seg: &mut [ChildPair],
    from: usize,
    r0: usize,
    mut kept: usize,
    read: *const PairCount,
    write: *mut PairCount,
    final_remap: &[NodeIdx],
) -> usize {
    debug_assert!(kept + from <= r0);
    for r in r0..seg.len() {
        let (pair, k) = canonical_pair::<LEFT>(seg[r], final_remap);
        seg[kept] = pair;
        // Safety: the caller's; `kept` stays at most `r - from`.
        unsafe { *write.add(kept) = *read.wrapping_add(r) };
        kept += usize::from(k);
    }
    kept
}

// The vector rewrite moves coefficient words as 32-bit lanes.
#[cfg(all(target_arch = "x86_64", not(miri)))]
const _: () = assert!(std::mem::size_of::<PairCount>() == 4);

/// For each of the 16 masks of dropped pairs among four, the lanes that
/// move the kept pairs' coefficients, in order, to the front of a vector.
#[cfg(all(target_arch = "x86_64", not(miri)))]
const KEEP_COUNTS: [[i32; 4]; 16] = {
    let mut lanes = [[0i32; 4]; 16];
    let mut mask = 0;
    while mask < 16 {
        let mut k = 0;
        while k < 4 {
            lanes[mask][k] = KEEP_LANES[mask][2 * k] / 2;
            k += 1;
        }
        mask += 1;
    }
    lanes
};

avx2_fn! {
    /// [`remap_avx2`] with the coefficients moved by the same mask, as
    /// [`remap_counted_from`] moves them. `final_remap` must not be empty,
    /// and the caller upholds `remap_counted_from`'s contract.
    #[inline(never)]
    fn remap_counted_avx2<const LEFT: bool>(
        _: Avx2,
        seg: &mut [ChildPair],
        from: usize,
        read: *const PairCount,
        write: *mut PairCount,
        final_remap: &[NodeIdx],
    ) -> usize {
        use core::arch::x86_64::*;
        let n = seg.len();
        let base = seg.as_mut_ptr();
        let remap = final_remap.as_ptr().cast::<i32>();
        let low = _mm256_set1_epi64x(0xFFFF_FFFF);
        let top = _mm256_set1_epi64x(final_remap.len() as i64 - 1);
        let (mut r, mut kept) = (from, 0usize);
        while r + 4 <= n {
            // Safety: `r + 4 <= n`, and `ChildPair` is two `u32`s
            // (`repr(C)`), left first; the caller's for the coefficients.
            let v = unsafe { _mm256_loadu_si256(base.add(r).cast()) };
            let c = unsafe { _mm_loadu_si128(read.wrapping_add(r).cast()) };
            let refs = if LEFT { _mm256_and_si256(v, low) } else { _mm256_srli_epi64::<32>(v) };
            let refs = _mm256_min_epu32(refs, top);
            // Safety: every ref is clamped below `final_remap.len()`.
            let to = unsafe { _mm256_i64gather_epi32::<4>(remap, refs) };
            let dropped = _mm_movemask_ps(_mm_castsi128_ps(to)) as usize;
            let to = _mm256_cvtepu32_epi64(to);
            let pairs = if LEFT {
                _mm256_or_si256(_mm256_andnot_si256(low, v), to)
            } else {
                _mm256_or_si256(_mm256_and_si256(v, low), _mm256_slli_epi64::<32>(to))
            };
            // Safety: `dropped` is four bits; the lane tables hold 16 rows.
            let (lanes, count_lanes) = unsafe {
                (
                    _mm256_loadu_si256(KEEP_LANES.get_unchecked(dropped).as_ptr().cast()),
                    _mm_loadu_si128(KEEP_COUNTS.get_unchecked(dropped).as_ptr().cast()),
                )
            };
            // Safety: `kept <= r - from`, so the four pairs stored lie within
            // `seg[..r + 4]` and the four coefficients below
            // `write.add(n - from)`, changing none not yet read.
            unsafe {
                _mm256_storeu_si256(base.add(kept).cast(), _mm256_permutevar8x32_epi32(pairs, lanes));
                _mm_storeu_si128(
                    write.add(kept).cast(),
                    _mm_castps_si128(_mm_permutevar_ps(_mm_castsi128_ps(c), count_lanes)),
                );
            }
            kept += 4 - dropped.count_ones() as usize;
            r += 4;
        }
        // Safety: the caller's; `kept <= r - from`.
        unsafe { remap_counted::<LEFT>(seg, from, r, kept, read, write, final_remap) }
    }
}

#[cfg(all(test, target_arch = "x86_64", not(miri)))]
mod tests {
    use super::*;

    /// The vector rewrite of a counted node keeps the pairs and moves the
    /// coefficients as the scalar one does, read and written in one run of
    /// slots or in two.
    #[test]
    fn counted_vector_remap_matches_the_scalar_one() {
        let Some(avx2) = Avx2::detect() else { return };
        let mut rng = crate::test_helpers::Lcg::new(0x5EED);
        for _ in 0..2000 {
            let width = 1 + rng.below(12) as u32;
            let final_remap: Vec<NodeIdx> = (0..width)
                .map(|_| NodeIdx(rng.below(u64::from(width)) as u32 | if rng.below(3) == 0 { DROPPED } else { 0 }))
                .collect();
            let n = rng.below(24) as usize;
            let from = rng.below(n as u64 + 1) as usize;
            let pairs: Vec<ChildPair> = (0..n)
                .map(|_| ChildPair::new(NodeIdx(rng.below(u64::from(width)) as u32), NodeIdx(rng.below(u64::from(width)) as u32)))
                .collect();
            let counts: Vec<PairCount> = (0..n).map(|_| 1 + rng.below(5) as u32).collect();
            for (left, apart) in [(true, false), (false, false), (true, true), (false, true)] {
                let run = |vector: bool| {
                    let (mut seg, mut cs, mut dst) = (pairs.clone(), counts.clone(), vec![0; n - from]);
                    let at = cs.as_mut_ptr();
                    let (read, write) = if apart { (at.cast_const(), dst.as_mut_ptr()) } else { (at.cast_const(), at) };
                    // Safety: `avx2` was detected and `final_remap` is not
                    // empty; `read` covers `seg`'s coefficients, `write`
                    // `n - from` slots, at or below the reads where the two
                    // share `cs`.
                    let kept = unsafe {
                        match (vector, left) {
                            (true, true) => remap_counted_avx2::<true>(avx2, &mut seg, from, read, write, &final_remap),
                            (true, false) => remap_counted_avx2::<false>(avx2, &mut seg, from, read, write, &final_remap),
                            (false, true) => remap_counted::<true>(&mut seg, from, from, 0, read, write, &final_remap),
                            (false, false) => remap_counted::<false>(&mut seg, from, from, 0, read, write, &final_remap),
                        }
                    };
                    let written = if apart { dst[..kept].to_vec() } else { cs[..kept].to_vec() };
                    (seg[..kept].to_vec(), written)
                };
                assert_eq!(run(true), run(false));
            }
        }
    }
}
