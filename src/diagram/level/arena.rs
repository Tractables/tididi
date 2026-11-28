//! The pair arena: node encoding, in-place resizing, compaction, and node pushes.

use crate::Engine;
use crate::diagram::primitives::{PairRange, ChildPair, NodeIdx, EncodedNode, NodeKind, MULTI_BIT};
use crate::limits::{Charged, Limits, OperationError};
use super::TddLevel;

/// Where a node push takes its arena growth from: the engine's budget for a
/// node built inside an operation, the allocator alone otherwise.
pub(crate) trait ArenaGrowth {
    /// Make room for `additional` more elements in `v`.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when the growth is refused.
    fn grow<T>(&self, v: &mut Vec<T>, additional: usize) -> Result<(), OperationError>;
    fn charge(&self, bytes: u64) -> Result<(), OperationError>;

    /// Make room for exactly `additional` more elements in `v`, room the
    /// meters already count ([`Limits::reserve_counted_exact`]): the arenas
    /// a level held as the description of its pairs is stored in.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when the allocator refuses it.
    fn counted_room<T>(&self, v: &mut Vec<T>, additional: usize) -> Result<(), OperationError>;

    /// The most nodes a level may hold, [`NodeIdx::MAX_LIVE`]: a push
    /// past it is refused with [`OperationError::IndexOverflow`].
    #[inline(always)]
    fn width_cap(&self) -> usize {
        NodeIdx::MAX_LIVE
    }
}

impl ArenaGrowth for Limits {
    fn charge(&self, bytes: u64) -> Result<(), OperationError> { self.charge_bytes(bytes) }
    #[inline]
    fn grow<T>(&self, v: &mut Vec<T>, additional: usize) -> Result<(), OperationError> {
        self.reserve(v, additional)
    }

    #[inline]
    fn counted_room<T>(&self, v: &mut Vec<T>, additional: usize) -> Result<(), OperationError> {
        self.reserve_counted_exact(v, additional)
    }

    #[inline(always)]
    fn width_cap(&self) -> usize {
        self.level_width_cap()
    }
}

/// Room in a level's node arena `nodes` for `additional` more nodes, grown
/// by `lim` as [`Limits::reserve`] grows it. Where the nodes would pass
/// [`Limits::level_width_cap`], [`OperationError::IndexOverflow`]: the
/// indices of the nodes past it would not fit a [`NodeIdx`]. For the
/// writers that store nodes into the arena themselves; the pushes below
/// make the same test.
#[inline(always)]
pub(crate) fn reserve_node_room(
    lim: &Limits, nodes: &mut Vec<EncodedNode>, additional: usize,
) -> Result<(), OperationError> {
    // One test for both: the room is the capacity, within the cap.
    if nodes.len() + additional > nodes.capacity().min(lim.level_width_cap()) {
        return node_room_past(lim, nodes, additional);
    }
    Ok(())
}

/// The arm of the node pushes and [`reserve_node_room`] that refuses a node
/// past the width cap `growth` sets or grows the arena.
#[cold]
#[inline(never)]
fn node_room_past<G: ArenaGrowth>(
    growth: &G, nodes: &mut Vec<EncodedNode>, additional: usize,
) -> Result<(), OperationError> {
    if nodes.len() + additional > growth.width_cap() {
        return Err(OperationError::IndexOverflow);
    }
    growth.grow(nodes, additional)
}

/// The allocator alone, for storage built outside an operation. A refused
/// allocation is reported like a budget refusal.
pub(crate) struct Untracked;

impl ArenaGrowth for Untracked {
    fn charge(&self, _bytes: u64) -> Result<(), OperationError> { Ok(()) }
    #[inline]
    fn grow<T>(&self, v: &mut Vec<T>, additional: usize) -> Result<(), OperationError> {
        v.try_reserve(additional).map_err(|_| OperationError::OverBudget)
    }

    #[inline]
    fn counted_room<T>(&self, v: &mut Vec<T>, additional: usize) -> Result<(), OperationError> {
        v.try_reserve_exact(additional).map_err(|_| OperationError::OverBudget)
    }
}

impl TddLevel {
    /// Build a multi-pair node data from `(pair_start, pair_len)`, promoting to the
    /// ranged encoding when either value doesn't fit in 31 bits and allocates an
    /// `ranges` entry as needed.
    /// `pair_len == 1` is [`EncodedNode::inline`]'s; `pair_len == 0` is
    /// allowed, for an empty placeholder node.
    ///
    /// # Panics
    ///
    /// Panics if `pair_len == 1` (that value aliases the `multi_ranged`
    /// encoding), or if the allocator refuses the `ranges` entry — use
    /// [`try_encode_multi`](Self::try_encode_multi) where a refusal is an
    /// answer.
    #[inline]
    pub(crate) fn encode_multi(&mut self, pair_start: usize, pair_len: usize) -> EncodedNode {
        self.try_encode_multi(&Untracked, pair_start, pair_len).expect("out of memory encoding a node")
    }

    /// [`encode_multi`](Self::encode_multi) refusing instead of aborting; only
    /// the ranged branch allocates, through `growth`.
    ///
    /// # Errors
    ///
    /// The `ranges` growth was refused.
    #[inline]
    fn try_encode_multi<G: ArenaGrowth>(
        &mut self, growth: &G, pair_start: usize, pair_len: usize,
    ) -> Result<EncodedNode, OperationError> {
        assert!(pair_len != 1, "encode_multi: pair_len=1 aliases multi_ranged encoding; use EncodedNode::inline");
        let fits_u31 = pair_start < (1usize << 31) && pair_len < (1usize << 31);
        if fits_u31 {
            Ok(EncodedNode::multi_pair(pair_start as u32, pair_len as u32))
        } else {
            let range_idx = self.ranges.len();
            debug_assert!(range_idx < (1usize << 31), "too many ranged nodes in a single level");
            if self.ranges.len() == self.ranges.capacity() {
                self.ranges.grow(growth, 1)?;
            }
            self.ranges.push(PairRange { start: pair_start as u64, len: pair_len as u64 });
            Ok(EncodedNode::multi_ranged(range_idx as u32))
        }
    }

    /// Update `pair_len` for a multi-pair node (used after in-place dedup shrinks
    /// the pair count). Caller must ensure `new_len` >= 2; use inline conversion
    /// for 1-pair results. Correctly handles ranged nodes by updating the side table.
    ///
    /// # Panics
    ///
    /// Panics if `new_len < 2` (`new_len == 1` aliases the `multi_ranged`
    /// encoding; convert to the inline form instead).
    #[inline]
    pub(crate) fn set_pair_len(&mut self, node_idx: usize, new_len: u32) {
        assert!(new_len >= 2, "set_pair_len: new_len=1 aliases multi_ranged; convert to inline");
        debug_assert!(new_len & MULTI_BIT == 0);
        match self.node(node_idx).kind() {
            // Shrinking stays ranged even if new_len now fits in u31 — the
            // ranges slot is already allocated, and callers don't rely on form.
            NodeKind::MultiRanged(idx) => self.ranges[idx as usize].len = new_len as u64,
            NodeKind::Multi { .. } => self.nodes.stored_mut()[node_idx].b = new_len,
            NodeKind::Inline(_) => panic!("set_pair_len on an inline node"),
        }
    }

    /// Re-encode a multi-pair node at `node_idx` after an in-place rewrite has
    /// compacted its arena range `[start, start+old_len)` down to `new_len`
    /// live survivors sitting at the prefix `[start, start+new_len)`: shrink
    /// in place (`new_len >= 2`), inline the sole survivor (`new_len == 1`),
    /// or leave the empty placeholder (`new_len == 0`), which computes false
    /// and only conditioning produces, for its falsity sweep to remove. The
    /// epilogue of every pass that compacts a node's own range in place; it
    /// allocates nothing. A node in the ranged encoding keeps its
    /// `ranges` entry, which the inline and empty forms leave unused.
    ///
    /// Precondition (debug-asserted): `new_len < old_len`.
    ///
    /// Returns the number of pair-arena slots this abandons, the caller's
    /// `dead_pairs` contribution.
    #[inline]
    pub(crate) fn reencode_shrunk(
        &mut self, node_idx: usize,
        start: usize,
        old_len: usize,
        new_len: usize,
    ) -> usize {
        debug_assert!(new_len < old_len, "reencode_shrunk: not a shrink");
        match new_len {
            0 => {
                self.nodes.stored_mut()[node_idx] = self.encode_multi(0, 0);
                old_len
            }
            1 => {
                let stored = self.pairs.stored().expect("an in-place rewrite works on stored pairs");
                self.nodes.stored_mut()[node_idx] = EncodedNode::inline(stored[start]);
                old_len // an inline node owns no arena slot
            }
            _ => {
                self.set_pair_len(node_idx, new_len as u32);
                old_len - new_len
            }
        }
    }

    /// Rewrite every pair of a stored level whose ranges are in node order
    /// ([`ranges_in_node_order`](Self::ranges_in_node_order)) through `f`,
    /// in one pass in node order. `f(seg, from, cursor, counts)` rewrites
    /// the pairs `seg[from..]` of one node, writes the kept ones in order
    /// from `seg[0]`, the arena slot `cursor`, and returns how many it kept;
    /// `seg[..from]` is free. On a level with a count column `f` is given it
    /// and moves the kept pairs' coefficients with them. Each node's kept
    /// pairs move down to a write cursor, which never overtakes a range not
    /// yet read, and the node is re-encoded as the moved range (two pairs
    /// or more, or one of coefficient above 1), its sole kept pair inline,
    /// or the empty placeholder, as
    /// [`reencode_shrunk`](Self::reencode_shrunk) and
    /// [`shrink_counted_node`](Self::shrink_counted_node) leave them. An
    /// inline node's pair is rewritten in its word by `one`, and must be
    /// kept. The arena is left with the kept pairs only and no dead pairs; a
    /// node in the ranged encoding keeps its `ranges` entry. Returns the
    /// level's live pairs: the moved pairs, and one for each node inline
    /// before or after, counted in the arms that leave a node inline.
    ///
    /// # Errors
    ///
    /// What `f` returns, or `Err(OperationError::OverBudget)` when the
    /// range table's growth for a lone counted pair is refused; the level
    /// is then left mid-rewrite and must be discarded. Without a count
    /// column it allocates nothing.
    #[inline]
    pub(crate) fn slide_pairs(
        &mut self,
        lim: &Limits,
        one: impl FnMut(ChildPair) -> ChildPair,
        f: impl FnMut(&mut [ChildPair], usize, usize, Option<&mut super::pair_counts::CountColumn>) -> Result<usize, OperationError>,
    ) -> Result<usize, OperationError> {
        match self.pairs.counts().is_some() {
            false => self.slide_pairs_with::<false>(lim, one, f),
            true => self.slide_pairs_with::<true>(lim, one, f),
        }
    }

    /// [`slide_pairs`](Self::slide_pairs) on a level with a count column
    /// (`COUNTED`) or without: the plain slide is compiled apart, so it
    /// tests no coefficient per node.
    #[inline(always)]
    fn slide_pairs_with<const COUNTED: bool>(
        &mut self,
        lim: &Limits,
        mut one: impl FnMut(ChildPair) -> ChildPair,
        mut f: impl FnMut(&mut [ChildPair], usize, usize, Option<&mut super::pair_counts::CountColumn>) -> Result<usize, OperationError>,
    ) -> Result<usize, OperationError> {
        debug_assert!(self.ranges_in_node_order(), "a slide reads the ranges in node order");
        let TddLevel { nodes, pairs, ranges, dead_pairs, .. } = self;
        let (pairs, counts) = pairs.stored_with_counts_mut();
        let mut counts = if COUNTED { counts } else { None };
        let nodes = nodes.stored_mut();
        let (mut cursor, mut inline) = (0usize, 0usize);
        for node in nodes.iter_mut() {
            let (start, len, ranged) = match node.kind() {
                NodeKind::Inline(pair) => {
                    *node = EncodedNode::inline(one(pair));
                    inline += 1;
                    continue;
                }
                NodeKind::Multi { start, len } => (start as usize, len as usize, None),
                NodeKind::MultiRanged(idx) => {
                    let e = &ranges[idx as usize];
                    (e.start as usize, e.len as usize, Some(idx as usize))
                }
            };
            debug_assert!(cursor <= start, "the write cursor stays behind the reads");
            let kept_here = f(&mut pairs[cursor..start + len], start - cursor, cursor, counts.as_deref_mut())?;
            debug_assert!(kept_here <= len, "a node keeps at most its pairs");
            let write = cursor + kept_here;
            let lone = kept_here == 1 && counts.as_deref().is_some_and(|c| c.get(cursor) > 1);
            *node = match kept_here {
                0 => EncodedNode::multi_pair(0, 0),
                1 if !lone => {
                    // A node left one pair holds it inline, past the cursor.
                    inline += 1;
                    EncodedNode::inline(pairs[cursor])
                }
                kept => {
                    let at = std::mem::replace(&mut cursor, write);
                    match ranged {
                        Some(idx) => {
                            ranges[idx] = PairRange { start: at as u64, len: kept as u64 };
                            *node
                        }
                        // At most the old start, which fit the packed form.
                        None if !lone => EncodedNode::multi_pair(at as u32, kept as u32),
                        None => {
                            ranges.grow(lim, 1)?;
                            let r = ranges.len();
                            ranges.push(PairRange { start: at as u64, len: 1 });
                            EncodedNode::multi_ranged(r as u32)
                        }
                    }
                }
            };
        }
        pairs.truncate(cursor);
        if let Some(c) = counts {
            c.reset_from(cursor);
        }
        *dead_pairs = 0;
        if COUNTED {
            self.pairs.drop_trivial_counts();
        }
        Ok(cursor + inline)
    }

    /// Whether every nonempty pair range of the level starts at or past the
    /// end of the one before it in node order. A pass that rewrites the
    /// nodes in order can then move each node's kept pairs down to a write
    /// cursor, which never overtakes a range not yet read, and leave the
    /// arena with no dead pairs ([`slide_pairs`](Self::slide_pairs)).
    pub(crate) fn ranges_in_node_order(&self) -> bool {
        let mut end = 0usize;
        for node in self.nodes() {
            if let Some(range) = self.arena_range(node.kind())
                && !range.is_empty()
            {
                if range.start < end {
                    return false;
                }
                end = range.end;
            }
        }
        true
    }

    /// Rewrite a multi-pair node's arena start, handling both encodings.
    /// Companion of [`set_pair_len`](Self::set_pair_len); the passes that move
    /// pairs down the arena need it, and only ever to *lower* a start.
    ///
    /// A normal-multi node keeps its packed form: the new start is ≤ the old one,
    /// which already fit 31 bits, so the encoding cannot overflow. A ranged
    /// node stays ranged (its `ranges` slot is already allocated).
    #[inline]
    fn set_multi_start(&mut self, node_idx: usize, new_start: usize) {
        match self.node(node_idx).kind() {
            NodeKind::MultiRanged(idx) => self.ranges[idx as usize].start = new_start as u64,
            NodeKind::Multi { .. } => {
                debug_assert!(new_start < (1usize << 31), "set_multi_start: start overflows the packed encoding");
                self.nodes.stored_mut()[node_idx].a = (new_start as u32) | MULTI_BIT;
            }
            other => panic!("set_multi_start on {other:?}"),
        }
    }

    /// Record `n` pair slots that just became unreachable garbage in this
    /// level's arena. See the [`dead_pairs`](Self::dead_pairs) field doc — the
    /// count is a trigger heuristic, so saturating at `u32::MAX` (or truncating
    /// an absurd `n`) can only move the sweep earlier or later, never corrupt it.
    #[inline]
    pub(crate) fn note_dead_pairs(&mut self, n: usize) {
        self.dead_pairs = self
            .dead_pairs
            .saturating_add(u32::try_from(n).unwrap_or(u32::MAX));
    }

    /// Pair-arena slots owned by the node at `idx` — the one definition of a
    /// node's dead range: its pair count when the node is multi-encoded, 0 for
    /// an inline node (it owns no arena slot).
    #[inline]
    pub(crate) fn arena_pairs_at(&self, idx: usize) -> usize {
        if self.node(idx).kind().pairs_in_arena() { self.pair_range_at(idx).len() } else { 0 }
    }

    /// Pairs-arena compaction trigger. A sweep runs only when the dead-slot
    /// count exceeds this floor and over half the arena is dead; the latter
    /// makes the sweep O(1) per dead slot, since a sweep zeroes `dead_pairs`.
    pub(crate) const PAIRS_COMPACT_MIN_DEAD: usize = 4096; // × 8 B/pair = 32 KiB

    /// Sweep unreferenced slots out of the `pairs` arena in place, if the
    /// garbage has grown past [`Self::PAIRS_COMPACT_MIN_DEAD`].
    /// Returns whether the sweep ran.
    ///
    /// Three phases: index the live ranges, verify they are disjoint, slide
    /// them down. Every node's pairs read the same afterwards.
    ///
    /// Callers must hold no pair-arena offset across the call; a range's
    /// start lives only in the owning node's word or its `ranges` entry,
    /// both rewritten here.
    pub(crate) fn compact_pairs_if_stale(&mut self) -> bool {
        let dead = self.dead_pairs as usize;
        if dead <= Self::PAIRS_COMPACT_MIN_DEAD
            || dead * 2 <= self.pairs.len()
            // The survivor index packs each range start into the high 32 bits
            // of its sort key, so starts must fit `u32`. An arena past 4 G pairs
            // (32 GiB in one level) is not a size the sweep needs to handle:
            // skip it rather than pack a truncated start.
            || self.pairs.len() > u32::MAX as usize
        {
            return false;
        }
        // Nodes a description implies hold the leading ranges, in order: the
        // live pairs are the described ones, and the sweep leaves them where
        // they are.
        if let Some(d) = self.implied_by() {
            let live = d.arena_len();
            self.pairs.truncate(live);
            self.dead_pairs = 0;
            self.shrink_arrays();
            return true;
        }

        let order = self.index_live_ranges();
        let ok = self.live_ranges_are_disjoint(&order);
        debug_assert!(ok, "compact_pairs_if_stale: overlapping live pair ranges");
        if ok {
            self.slide_ranges_down(&order);
        }
        // Free the index before `shrink_arrays` reallocates the arena.
        drop(order);
        // Zero on both exits: a level that failed the disjointness check must
        // re-accumulate before trying again.
        self.dead_pairs = 0;
        if ok {
            self.shrink_arrays();
        }
        ok
    }

    /// Compaction phase 1: a start-sorted index of the arena's live ranges,
    /// each entry `(start << 32) | node_idx`.
    ///
    /// Node order is not start order (a merged union sits at the tail), and
    /// sliding in node order would move a range onto one not yet copied out.
    /// Packing start and node index into one `u64` makes the sort a plain
    /// integer sort.
    fn index_live_ranges(&mut self) -> Vec<u64> {
        let mut order: Vec<u64> = Vec::new();
        debug_assert!(
            self.nodes().len() <= u32::MAX as usize,
            "index_live_ranges: node index must fit the packed key's low half"
        );
        for i in 0..self.nodes().len() {
            // Only a multi-pair node owns an arena slot; an inline node owns
            // none.
            let node = self.node(i);
            if !node.kind().pairs_in_arena() {
                continue;
            }
            let range = self.multi_range(&node);
            if range.is_empty() {
                // An empty range owns nothing, but `&pairs[s..s]` still panics
                // once `s` is past the truncated length — park it at 0.
                self.set_multi_start(i, 0);
            } else {
                order.push(((range.start as u64) << 32) | (i as u64));
            }
        }
        order.sort_unstable();
        order
    }

    /// Compaction phase 2: whether the indexed ranges are pairwise disjoint.
    ///
    /// Disjointness is what makes the slide safe: each source range then starts
    /// at or after the write cursor, so a downward `copy_within` never clobbers
    /// a range still to be copied.
    fn live_ranges_are_disjoint(&self, order: &[u64]) -> bool {
        let mut prev_end = 0usize;
        for &key in order {
            let start = (key >> 32) as usize;
            if start < prev_end {
                return false;
            }
            prev_end = start + self.pair_range_at(key as u32 as usize).len();
        }
        true
    }

    /// Compaction phase 3: slide every indexed range down onto the write cursor
    /// and repoint its owner, then truncate the arena to what survived.
    ///
    /// Surviving ranges keep their pair content and its relative order
    /// byte-for-byte, so every reader observes exactly what it did before.
    fn slide_ranges_down(&mut self, order: &[u64]) {
        match self.pairs.counts().is_some() {
            false => self.slide_ranges_down_with::<false>(order),
            true => self.slide_ranges_down_with::<true>(order),
        }
    }

    /// [`slide_ranges_down`](Self::slide_ranges_down) with the coefficients
    /// moved along (`COUNTED`) or on a level without them.
    #[inline(always)]
    fn slide_ranges_down_with<const COUNTED: bool>(&mut self, order: &[u64]) {
        let mut write = 0usize;
        for &key in order {
            let node_idx = key as u32 as usize;
            let start = (key >> 32) as usize;
            let len = self.pair_range_at(node_idx).len();
            // An implicit level's nodes hold the leading ranges in order, so
            // only a stored arena has ranges to slide, and nodes to repoint.
            if start > write {
                if COUNTED {
                    let (pairs, counts) = self.pairs.stored_counted_mut();
                    pairs.copy_within(start..start + len, write);
                    counts.copy_within(start..start + len, write).expect("out of memory moving pair coefficients");
                } else {
                    self.pairs.stored_mut().copy_within(start..start + len, write);
                }
                self.set_multi_start(node_idx, write);
            }
            write += len;
        }
        self.pairs.truncate(write);
    }

    /// Append a node with the given pairs and return its index, taking
    /// whatever arena growth it needs from the allocator. For storage built
    /// outside an operation: the constructors, the file reader and tests.
    /// `input_pairs` must be non-empty.
    ///
    /// # Panics
    ///
    /// Panics if the allocator refuses a buffer — use
    /// [`push_node`](Self::push_node) where a refusal is an answer.
    #[inline]
    pub(crate) fn push_internal_node(&mut self, input_pairs: &[ChildPair]) -> NodeIdx {
        self.push_node(&Untracked, input_pairs).expect("out of memory pushing a node")
    }

    /// A level holding node `idx` of `from` alone, as node 0, for a level
    /// whose children are structural.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when `lim` refuses a buffer.
    pub(crate) fn lone_node(lim: &Limits, from: &TddLevel, idx: NodeIdx) -> Result<TddLevel, OperationError> {
        debug_assert!(!from.is_marginal() && !from.any_value_ref_side());
        let mut pairs = Vec::new();
        let node = from.pairs_iter_of_idx(idx.idx());
        lim.reserve_exact(&mut pairs, node.len())?;
        pairs.extend(node);
        let mut level = TddLevel::new();
        level.push_node(lim, &pairs)?;
        Ok(level)
    }

    /// Ensure `self.nodes` has capacity for one more node and return its
    /// index, refused with [`OperationError::IndexOverflow`] where the level
    /// already holds [`ArenaGrowth::width_cap`] nodes.
    #[inline]
    fn ensure_node_slot<G: ArenaGrowth>(&mut self, growth: &G) -> Result<NodeIdx, OperationError> {
        let nodes = self.nodes.stored_mut();
        let len = nodes.len();
        if len >= nodes.capacity().min(growth.width_cap()) {
            node_room_past(growth, nodes, 1)?;
        }
        Ok(NodeIdx(len as u32))
    }

    /// Append a node with these pairs and return its index, taking the arena
    /// growth it needs from `growth`: the engine's [`Limits`] inside an
    /// operation, [`Untracked`] outside one. A single pair is stored inline;
    /// a longer list goes to the pair arena. A refused growth leaves the
    /// level's contents as they were.
    ///
    /// An implicit level that gains a node is no longer the description's:
    /// it is built stored, the described pairs where they lie
    /// ([`store_moved`](Self::store_moved)), then the new node's.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when a buffer's growth is refused,
    /// and `Err(OperationError::IndexOverflow)` when the level already holds
    /// as many nodes as `growth` allows ([`ArenaGrowth::width_cap`]).
    pub(crate) fn push_node<G: ArenaGrowth>(
        &mut self, growth: &G, pairs: &[ChildPair],
    ) -> Result<NodeIdx, OperationError> {
        self.store_if_implicit(growth)?;
        let idx = self.ensure_node_slot(growth)?;
        let node = if let [pair] = pairs {
            EncodedNode::inline(*pair)
        } else {
            let arena = self.pairs.stored_mut();
            let start = arena.len();
            if arena.capacity() - start < pairs.len() {
                growth.grow(arena, pairs.len())?;
            }
            arena.extend_from_slice(pairs);
            match self.try_encode_multi(growth, start, pairs.len()) {
                Ok(node) => node,
                Err(refused) => {
                    self.pairs.truncate(start);
                    return Err(refused);
                }
            }
        };
        self.nodes.stored_mut().push(node);
        Ok(idx)
    }

    /// Append a node of the one pair `pair` held in the arena, with a range
    /// of length 1: the form of a lone pair whose coefficient is above 1,
    /// as an inline pair has no slot to hold one. Returns the node and the
    /// pair's slot. On a level without a count column.
    pub(crate) fn push_lone_ranged(&mut self, lim: &Limits, pair: ChildPair) -> Result<(NodeIdx, usize), OperationError> {
        self.store_if_implicit(lim)?;
        let idx = self.ensure_node_slot(lim)?;
        if self.ranges.len() == self.ranges.capacity() {
            self.ranges.grow(lim, 1)?;
        }
        let arena = self.pairs.stored_mut();
        let start = arena.len();
        if arena.capacity() == start {
            lim.grow(arena, 1)?;
        }
        arena.push(pair);
        let r = self.ranges.len();
        self.ranges.push(crate::diagram::primitives::PairRange { start: start as u64, len: 1 });
        self.nodes.stored_mut().push(EncodedNode::multi_ranged(r as u32));
        Ok((idx, start))
    }

    /// [`push_node`](Self::push_node) of one single-pair node per pair, in
    /// order, with one reservation for as many nodes as `pairs` says it
    /// holds. Returns the first node's index; the others follow it.
    ///
    /// # Errors
    ///
    /// As [`push_node`](Self::push_node).
    pub(crate) fn push_singles(
        &mut self, lim: &Limits, pairs: impl Iterator<Item = ChildPair>,
    ) -> Result<NodeIdx, OperationError> {
        self.store_if_implicit(lim)?;
        let nodes = self.nodes.stored_mut();
        let first = NodeIdx(nodes.len() as u32);
        debug_assert_eq!(Some(pairs.size_hint().0), pairs.size_hint().1, "the pairs say how many they are");
        reserve_node_room(lim, nodes, pairs.size_hint().0)?;
        nodes.extend(pairs.map(EncodedNode::inline));
        Ok(first)
    }

    /// Give the node at `idx` the non-empty pair list `pairs` in place of its
    /// own, appended at the arena's tail; its old range is noted dead.
    ///
    /// The caller owes the representation invariants, as for
    /// [`push_pair_onto_node`](Self::push_pair_onto_node).
    ///
    /// # Errors
    ///
    /// As [`push_node`](Self::push_node); the node is then as it was.
    pub(crate) fn replace_node_pairs<G: ArenaGrowth>(
        &mut self, growth: &G, idx: usize, pairs: &[ChildPair],
    ) -> Result<(), OperationError> {
        debug_assert!(!pairs.is_empty(), "a node has a pair");
        self.store_if_implicit(growth)?;
        let dead = self.arena_pairs_at(idx);
        let node = if let [pair] = pairs {
            EncodedNode::inline(*pair)
        } else {
            let arena = self.pairs.stored_mut();
            let start = arena.len();
            if arena.capacity() - start < pairs.len() {
                growth.grow(arena, pairs.len())?;
            }
            arena.extend_from_slice(pairs);
            match self.try_encode_multi(growth, start, pairs.len()) {
                Ok(node) => node,
                Err(refused) => {
                    self.pairs.truncate(start);
                    return Err(refused);
                }
            }
        };
        self.nodes.stored_mut()[idx] = node;
        self.note_dead_pairs(dead);
        Ok(())
    }

    /// Give stored node `idx` the pairs `pairs` with their coefficients,
    /// words of this level's column, appended at the arena's tail; its old
    /// range is noted dead. A lone pair of coefficient 1 goes inline, one
    /// above it takes the ranged form of length 1.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when the arena, the column or the
    /// range table cannot grow; the node is then as it was.
    pub(crate) fn append_counted_node(
        &mut self,
        lim: &Limits,
        idx: usize,
        pairs: &[(ChildPair, crate::diagram::PairCount)],
    ) -> Result<(), OperationError> {
        debug_assert!(!pairs.is_empty(), "a node has a pair");
        let dead = self.arena_pairs_at(idx);
        if let [(pair, 1)] = pairs {
            self.nodes.stored_mut()[idx] = EncodedNode::inline(*pair);
            self.note_dead_pairs(dead);
            return Ok(());
        }
        let counted = pairs.iter().any(|&(_, c)| c > 1);
        let start = self.pairs.len();
        let written = (|| {
            let arena = match counted || self.pairs.counts().is_some() {
                true => self.pairs.stored_counted_mut().0,
                false => self.pairs.stored_mut(),
            };
            if arena.capacity() - start < pairs.len() {
                lim.grow(arena, pairs.len())?;
            }
            arena.extend(pairs.iter().map(|&(p, _)| p));
            if counted {
                let (_, counts) = self.pairs.stored_counted_mut();
                for (j, &(_, c)) in pairs.iter().enumerate() {
                    if c > 1 {
                        counts.set(lim, start + j, c)?;
                    }
                }
            }
            match pairs.len() {
                1 => self.ranged_one(lim, start),
                n => self.try_encode_multi(lim, start, n),
            }
        })();
        match written {
            Ok(node) => {
                self.nodes.stored_mut()[idx] = node;
                self.note_dead_pairs(dead);
                Ok(())
            }
            Err(refused) => {
                self.pairs.truncate(start);
                Err(refused)
            }
        }
    }

    /// Drop the pairs of stored node `idx` at the positions `drop`, ascending
    /// and within the node, keeping the rest in order with their
    /// coefficients. At least one pair stays.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when a chunk of the column or the
    /// range table cannot grow; the node must then be discarded with its
    /// diagram.
    pub(crate) fn drop_node_pairs_at(&mut self, lim: &Limits, idx: usize, drop: &[u32]) -> Result<(), OperationError> {
        let range = self.arena_range(self.node(idx).kind()).expect("a node that loses a pair holds two or more");
        let len = range.len();
        debug_assert!(drop.len() < len && drop.is_sorted(), "node {idx}: dropping {drop:?} of {len} pairs");
        let mut kept = 0;
        let mut d = 0;
        let (arena, mut counts) = self.pairs.stored_with_counts_mut();
        for r in 0..len {
            if drop.get(d) == Some(&(r as u32)) {
                d += 1;
                continue;
            }
            if kept != r {
                arena[range.start + kept] = arena[range.start + r];
                if let Some(counts) = counts.as_deref_mut() {
                    let c = counts.get(range.start + r);
                    counts.set(lim, range.start + kept, c)?;
                }
            }
            kept += 1;
        }
        self.shrink_counted_node(lim, idx, range, kept)
    }

    /// Add one pair to the node at `idx`, in place.
    ///
    /// The node's pairs stay contiguous: a range already at the arena's tail
    /// simply grows, and any other range is copied to the tail and the slots
    /// it leaves behind are noted dead, the same move twin contraction makes
    /// when it concatenates two pair lists. An inline node's own pair moves to
    /// the arena with the new one.
    ///
    /// The caller owes the representation invariants: `pair` must be disjoint
    /// from the node's own pairs and owned by no other node of the level.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` if the arena growth is refused.
    pub(crate) fn push_pair_onto_node(
        &mut self, eng: &Engine, idx: usize, pair: ChildPair,
    ) -> Result<(), OperationError> {
        // A node that gains a pair leaves the description: an implicit level
        // is built stored where its pairs lie first.
        let lim = eng.limits();
        self.store_if_implicit(lim)?;
        let node = self.node(idx).kind();
        let (old_len, old_range, inline) = match node {
            NodeKind::Inline(existing) => (1, None, Some(existing)),
            NodeKind::Multi { .. } | NodeKind::MultiRanged(_) => {
                let range = self.pair_range_at(idx);
                (range.len(), Some(range), None)
            }
        };
        let len = old_len.checked_add(1).ok_or(OperationError::IndexOverflow)?;
        let arena_len = self.pairs.stored_mut().len();
        let at_tail = old_range.as_ref().is_some_and(|r| r.end == arena_len);
        let start = if at_tail { old_range.as_ref().unwrap().start } else { arena_len };
        let ranged = start >= (1usize << 31) || len >= (1usize << 31);
        let reused = match node { NodeKind::MultiRanged(i) => Some(i as usize), _ => None };
        // Reserve and charge everything before changing any live node or pair.
        lim.reserve(self.pairs.stored_mut(), if at_tail { 1 } else { len })?;
        if ranged && reused.is_none() { self.ranges.grow(lim, 1)?; }
        if !at_tail {
            if let Some(existing) = inline {
                self.pairs.stored_mut().push(existing);
            } else {
                self.pairs.stored_mut().extend_from_within(old_range.unwrap());
                self.note_dead_pairs(old_len);
            }
        }
        self.pairs.stored_mut().push(pair);
        self.nodes.stored_mut()[idx] = if let Some(i) = reused {
            self.ranges[i] = PairRange { start: start as u64, len: len as u64 };
            EncodedNode::multi_ranged(i as u32)
        } else if ranged {
            let i = self.ranges.len();
            self.ranges.push(PairRange { start: start as u64, len: len as u64 });
            EncodedNode::multi_ranged(i as u32)
        } else {
            EncodedNode::multi_pair(start as u32, len as u32)
        };
        Ok(())
    }

    /// Drop one pair from the node at `idx`, in place, and report whether the
    /// node still has pairs.
    ///
    /// Returns `false` when `pair` was the node's only one, leaving the
    /// node untouched: a node with no pairs computes false, which invariant 2
    /// forbids, so emptying one is the caller's decision to make.
    ///
    /// # Panics
    ///
    /// Panics if the node does not hold `pair`; a caller reaches this through
    /// the level's own pair list.
    ///
    /// An implicit level of two pairs a node or more is stored first
    /// ([`store_if_implicit`](Self::store_if_implicit)), its room taken from
    /// `lim`; one of one pair a node is left as it is.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when the room of an implicit level
    /// is refused; the level is then as it was.
    pub(crate) fn remove_pair_from_node(&mut self, lim: &Limits, idx: usize, pair: ChildPair) -> Result<bool, OperationError> {
        if let Some(d) = self.pairs.implicit() {
            if d.pairs_per_node() == 1 {
                assert!(self.pairs_iter_of_idx(idx).any(|p| p == pair), "remove_pair_from_node: node {idx} does not hold {pair:?}");
                return Ok(false);
            }
            self.store_if_implicit(lim)?;
        }
        let stored = self.stored().expect("a pair is removed from a stored level");
        let at = stored.of_idx(idx).iter().position(|p| *p == pair)
            .unwrap_or_else(|| panic!("remove_pair_from_node: node {idx} does not hold {pair:?}"));
        let len = stored.of_idx(idx).len();
        if len == 1 { return Ok(false); }
        let range = self.pair_range_at(idx);
        self.pairs.stored_mut().copy_within(range.start + at + 1..range.end, range.start + at);
        let dead = self.reencode_shrunk(idx, range.start, len, len - 1);
        self.note_dead_pairs(dead);
        Ok(true)
    }

    /// Size the arenas for `nodes` more nodes and `pairs` more pairs, charging
    /// the growth to `lim`.
    pub(crate) fn reserve_on(
        &mut self,
        lim: &crate::limits::Limits,
        nodes: usize,
        pairs: usize,
    ) -> Result<(), OperationError> {
        lim.reserve_exact(self.nodes.stored_mut(), nodes)?;
        lim.reserve_exact(self.pairs.stored_mut(), pairs)
    }

    /// The allocated bytes of the three structural arenas: on an implicit
    /// level, those its arenas would have.
    pub(crate) fn arena_capacity_bytes(&self) -> u64 {
        let nodes = (self.node_capacity() as u64).saturating_mul(std::mem::size_of::<EncodedNode>() as u64);
        nodes + self.pairs.charged_bytes() + self.ranges.charged_bytes()
    }

    /// Push a multi-pair node (fallible). Pairs are assumed already in `self.pairs`.
    ///
    /// The new node's index is `self.nodes().len()` before the call; it is not
    /// returned, since the caller records it before the push can fail.
    ///
    /// The store with spare capacity and operands under 31 bits is inlined;
    /// growth and the ranged encoding are out of line in
    /// `push_multi_by_range_slow`, which keeps the per-node path's frame small.
    /// `width_cap` is the most nodes the level may hold,
    /// [`Limits::level_width_cap`] inside an operation.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::IndexOverflow)` where the level already holds
    /// `width_cap` nodes, and `Err(OperationError::OverBudget)` where the
    /// allocator refuses the growth.
    ///
    /// # Panics
    ///
    /// `pair_len == 1` aliases the `multi_ranged` encoding. The cold arm
    /// `assert!`s it; the fast path only `debug_assert!`s, so a violating
    /// caller corrupts silently in release.
    pub(crate) fn try_push_multi_by_range(
        &mut self,
        width_cap: usize,
        pair_start: usize,
        pair_len: usize,
    ) -> Result<(), OperationError> {
        debug_assert!(
            pair_len >= 2,
            "try_push_multi_by_range: pair_len=1 aliases multi_ranged encoding"
        );
        let nodes = self.nodes.stored_mut();
        if nodes.len() < nodes.capacity().min(width_cap)
            && pair_start < (1usize << 31)
            && pair_len < (1usize << 31)
        {
            // Spare capacity: `Vec::push` cannot reallocate, so there is nothing
            // to reserve or refuse; both operands fit, so the encoding is the
            // pure normal-multi word.
            nodes.push(EncodedNode::multi_pair(pair_start as u32, pair_len as u32));
            return Ok(());
        }
        self.push_multi_by_range_slow(width_cap, pair_start, pair_len)
    }

    /// Growth, width and ranged-encoding arm of `try_push_multi_by_range`,
    /// reached only when `nodes` is full or at `width_cap`, or when
    /// `pair_start`/`pair_len` overflow 31 bits.
    #[cold]
    #[inline(never)]
    fn push_multi_by_range_slow(
        &mut self,
        width_cap: usize,
        pair_start: usize,
        pair_len: usize,
    ) -> Result<(), OperationError> {
        if self.nodes.stored().len() >= width_cap {
            return Err(OperationError::IndexOverflow);
        }
        let data = self.try_encode_multi(&Untracked, pair_start, pair_len)?;
        Untracked.grow(self.nodes.stored_mut(), 1)?;
        self.nodes.stored_mut().push(data);
        Ok(())
    }
}

impl Charged for TddLevel {
    /// The structural arenas: the meter charged their growth, so their
    /// capacity is what a dropped level hands back.
    #[inline]
    fn charged_bytes(&self) -> u64 {
        self.arena_capacity_bytes()
    }
}
