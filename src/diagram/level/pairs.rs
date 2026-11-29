//! Reading a level: pair views, decoding, remapping, per-node pair counts, and
//! the canonical sort a rewritten pair list is put back in.

use crate::diagram::{ChildSide, EncodedChildRef};

use crate::diagram::marginal_ref::ChildDecoder;
use crate::diagram::PairsIter;
use crate::diagram::primitives::{ChildPair, EncodedNode, NodeKind};
use super::implicit::{LevelPairs, NodeChunks, NodeCursor};
use super::{Coefficient, CountColumn, ImplicitLevel, LevelState, PairCount, TddLevel};

/// A level's pairs as the level holds them: stored in its arena, or, on an
/// implicit level, as their description. Code that reads pairs one node at a
/// time takes [`TddLevel::pairs_iter_of_idx`], which generates an implicit
/// level's; code that wants slices or arithmetic says which it has here.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Pairs<'a> {
    /// The pairs are stored.
    Stored(StoredPairs<'a>),
    /// The level is implicit: its pairs are those of this description.
    Implicit(&'a ImplicitLevel),
}

/// Where a node of an implicit level begins: the description, and the
/// slots of the node's first pair. The readers kept out of line return
/// this, and the node's [`PairsIter`] is made from it where the pairs are
/// read ([`described_iter`]): no call writes the iterator, so it can stay
/// in registers there, on stored levels too.
type NodeStart<'a> = (&'a ImplicitLevel, (u32, u32));

/// The pairs of the node that begins at `start`.
#[inline(always)]
fn described_iter((d, (l, r)): NodeStart<'_>) -> PairsIter<'_> {
    PairsIter::described(d.places_from((i64::from(l), i64::from(r))))
}

/// `pair` with each side decoded to the bare coordinate structural use
/// wants ([`ChildDecoder::coord`]).
#[inline(always)]
pub(crate) fn decoded(pair: ChildPair, left: ChildDecoder, right: ChildDecoder) -> ChildPair {
    ChildPair::new(EncodedChildRef::from_raw(left.coord(pair.left)), EncodedChildRef::from_raw(right.coord(pair.right)))
}

/// The one pair an inline node holds, as a slice of the node itself.
#[inline(always)]
pub(crate) fn inline_pair(node: &EncodedNode) -> &[ChildPair] {
    // Safety: EncodedNode is #[repr(C)] {a: u32, b: u32}.
    //         ChildPair is #[repr(C)] {left: EncodedChildRef(u32), right: EncodedChildRef(u32)}.
    //         For inline nodes, a == left.0 and b == right.0 by construction.
    //         Both types have identical {u32, u32} layout, so the cast is valid.
    unsafe { std::slice::from_ref(&*(node as *const EncodedNode as *const ChildPair)) }
}

/// The nodes of a level with their pairs, in index order, as
/// [`TddLevel::internal_inputs_range`] reads them: a stored level's off its
/// node arena, as slices of its pairs, in a read that inlines where it is
/// called; an implicit level's off its description, out of line, each
/// node's first pair stepped on from the one before it.
struct Inputs<'a> {
    level: &'a TddLevel,
    /// The stored nodes still to come; empty on a level whose nodes are
    /// implied.
    stored: std::slice::Iter<'a, EncodedNode>,
    /// The index of the next stored node.
    at: usize,
    /// The implied nodes still to come; empty on a level that stores its
    /// nodes.
    implied: std::ops::Range<usize>,
    /// The first pairs of an implicit level's nodes, made by the first read
    /// ([`TddLevel::described_cursor`]).
    cursor: Option<Box<NodeCursor<'a>>>,
}

impl<'a> Inputs<'a> {
    /// The pairs of implied node `i`, out of line.
    #[inline(never)]
    fn implied(&mut self, i: usize) -> PairsIter<'a> {
        let level = self.level;
        let cursor = self.cursor.get_or_insert_with(|| level.described_cursor());
        described_iter(level.implied_next(cursor, i))
    }
}

impl<'a> Iterator for Inputs<'a> {
    type Item = (usize, PairsIter<'a>);

    /// Inlined where the level is read, as a stored node's read is.
    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        match self.stored.next() {
            Some(node) => {
                let i = self.at;
                self.at += 1;
                let (level, cursor) = (self.level, &mut self.cursor);
                // A stored node of an implicit level, past 2^31 pairs, names
                // its range of the pairs the description generates.
                let pairs = level.read_node(node, |at| {
                    let cursor = cursor.get_or_insert_with(|| level.described_cursor());
                    described_iter(level.described_next(cursor, at))
                });
                Some((i, pairs))
            }
            None => {
                let i = self.implied.next()?;
                Some((i, self.implied(i)))
            }
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.stored.len() + self.implied.len();
        (n, Some(n))
    }
}

impl ExactSizeIterator for Inputs<'_> {}

/// The pairs of a level that stores them: a node's pairs are a slice of the
/// arena, or the node itself for a single pair.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StoredPairs<'a> {
    level: &'a TddLevel,
    arena: &'a [ChildPair],
}

/// A level's pairs as one slice per node, every coefficient 1
/// ([`TddLevel::pair_slices`]).
#[derive(Clone, Copy, Debug)]
pub struct PairSlices<'a>(StoredPairs<'a>);

impl<'a> PairSlices<'a> {
    /// The number of nodes, [`TddLevel::nodes`]`().len()`.
    #[inline]
    pub fn len(self) -> usize {
        self.0.nodes().len()
    }

    /// Whether the level has no node.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// The pairs of node `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx` is not below [`len`](Self::len).
    #[inline]
    pub fn node(self, idx: usize) -> &'a [ChildPair] {
        self.0.of_idx(idx)
    }

    /// Each node's pairs, in node order.
    #[inline]
    pub fn iter(self) -> impl ExactSizeIterator<Item = &'a [ChildPair]> + Clone + 'a {
        let stored = self.0;
        stored.nodes().iter().map(move |node| stored.of(node))
    }
}

impl<'a> StoredPairs<'a> {
    /// The pairs of `node`, which must describe a node of this level.
    ///
    /// The slice borrows both the level and `node`, because an inline pair
    /// lives in the node.
    #[inline]
    pub(crate) fn of<'n>(self, node: &'n EncodedNode) -> &'n [ChildPair]
    where
        'a: 'n,
    {
        match node.kind() {
            NodeKind::Inline(_) => inline_pair(node),
            NodeKind::Multi { .. } | NodeKind::MultiRanged(_) => &self.arena[self.level.multi_range(node)],
        }
    }

    /// How many pairs the arena holds: every pair of a node of two or more,
    /// and any a node gave up since the level was last compacted.
    #[inline]
    pub(crate) fn arena_len(self) -> usize {
        self.arena.len()
    }

    /// The pairs of node `idx`.
    ///
    /// # Panics
    ///
    /// Panics if `idx` is not below `nodes().len()`.
    #[inline]
    pub(crate) fn of_idx(self, idx: usize) -> &'a [ChildPair] {
        self.of(&self.nodes()[idx])
    }

    /// The arena pairs of the nodes, node after node, where node `i` holds
    /// the `k` pairs from node 0's first plus `i * k`. Node words are
    /// compared in runs with no branch inside a run, so that a level read
    /// whole for a fit takes its nodes' pairs without decoding each node.
    pub(crate) fn in_node_order(self, k: usize) -> Option<&'a [ChildPair]> {
        const RUN: usize = 256;
        let nodes = self.nodes();
        let NodeKind::Multi { start, .. } = nodes.first()?.kind() else {
            return None;
        };
        let end = (start as usize).checked_add(nodes.len().checked_mul(k)?)?;
        // Below 2^31, every start a node gets is one a node word holds.
        if end > 1 << 31 {
            return None;
        }
        let pairs = self.arena.get(start as usize..end)?;
        let k = k as u32;
        let mut at = start;
        let ordered = nodes.chunks(RUN).all(|run| {
            run.iter().fold(true, |same, n| {
                let hit = *n == EncodedNode::multi_pair(at, k);
                at += k;
                same & hit
            })
        });
        ordered.then_some(pairs)
    }

    /// Call `f` on every pair of the level once, in no node's order, and
    /// return `true`, if the nodes' ranges cover the whole arena; otherwise
    /// return `false` with `f` called on the nodes' own pairs only.
    ///
    /// `f` takes, node by node, the pair a node holds in its words, or
    /// `none` for a node whose pairs are in the arena, with no branch on a
    /// node's kind ([`EncodedNode::inline_or`]); then the arena, read whole,
    /// when the arena pairs the nodes name add up to its length. No two
    /// nodes' ranges overlap, so they then cover every arena pair, and no
    /// pair a node gave up is left in it.
    #[inline(always)]
    pub(crate) fn for_each_pair_whole(self, none: ChildPair, mut f: impl FnMut(ChildPair)) -> bool {
        let mut named = 0u64;
        for node in self.nodes() {
            let (pair, held) = node.inline_or(none);
            f(pair);
            named += u64::from(held);
        }
        if !self.level.ranges.is_empty() {
            for node in self.nodes() {
                if let NodeKind::MultiRanged(e) = node.kind() {
                    named = named - 1 + self.level.ranges[e as usize].len;
                }
            }
        }
        if named != self.arena.len() as u64 {
            return false;
        }
        for &pair in self.arena {
            f(pair);
        }
        true
    }

    /// Whether the level has a count column.
    pub(crate) fn counted(self) -> bool {
        self.level.pairs.counts().is_some()
    }

    /// The pairs a level's nodes hold in its arena, and any a node gave up.
    #[inline]
    pub(crate) fn arena(self) -> &'a [ChildPair] {
        self.arena
    }

    /// The level's nodes, in index order: a level that stores its pairs
    /// stores its nodes, and a reader of its pairs as slices reads them
    /// here.
    #[inline]
    pub(crate) fn nodes(self) -> &'a [EncodedNode] {
        self.level.nodes.stored()
    }
}

impl TddLevel {
    /// Fail fast, in a debug build, in a reader that drops the pairs'
    /// coefficients, on a level that has some.
    #[inline(always)]
    #[track_caller]
    pub(crate) fn assert_uncounted(&self) {
        debug_assert!(
            self.pairs.counts().is_none() || super::pair_counts::structural_reads(),
            "a pair reader without coefficients on a level with a count column"
        );
    }

    /// The coefficients of the level's arena slots, where any is not 1.
    #[inline]
    pub(crate) fn pair_counts_column(&self) -> Option<&CountColumn> {
        self.pairs.counts()
    }

    /// The pairs of node `idx` with their coefficients: 1 on a level
    /// without a count column and for a node's inline pair.
    #[inline]
    pub(crate) fn counted_pairs_of_idx(&self, idx: usize) -> impl Iterator<Item = (ChildPair, PairCount)> + Clone + '_ {
        debug_assert!(!self.is_marginal(), "counted_pairs_of_idx({idx}) called on marginal level");
        let (pairs, start) = match self.nodes.stored().get(idx) {
            Some(node) => {
                let start = self.arena_range(node.kind()).map(|r| r.start);
                (self.read_node_counted(node, |start| described_iter(self.described_pairs(start))), start)
            }
            None => (described_iter(self.implied_start(idx)), None),
        };
        let counts = self.pairs.counts().zip(start);
        pairs.enumerate().map(move |(i, p)| (p, counts.map_or(1, |(c, s)| c.get(s + i))))
    }

    /// The pairs of node `idx`, each with its coefficient: how many copies
    /// of the pair the node denotes. A level of a counted home
    /// ([`Home::counted`](crate::vtree::Home::counted)) stores a pair that
    /// repeats `k` times once with coefficient `k`; every other coefficient
    /// is 1. Not valid on a marginal level, which holds no nodes.
    ///
    /// # Panics
    ///
    /// Panics if `idx` is not below [`nodes`](Self::nodes)`().len()`.
    ///
    /// ```
    /// use tididi::vtree::Home;
    /// use tididi::{Tdd, Vtree};
    ///
    /// let vtree = Home::new(Vtree::balanced(2));
    /// let f = Tdd::clause(&vtree, [1, 2])?;
    /// let out = f.output();
    /// let root = f.level(out.vtree)?;
    /// let copies: u128 = root.node_pairs(out.local.idx()).map(|(_, k)| k.to_u128().unwrap()).sum();
    /// assert_eq!(copies, root.pair_copies() as u128); // the root level holds only the output
    /// # Ok::<(), tididi::OperationError>(())
    /// ```
    #[track_caller]
    pub fn node_pairs(&self, idx: usize) -> impl Iterator<Item = (ChildPair, Coefficient<'_>)> + Clone + '_ {
        let column = self.pairs.counts().unwrap_or(CountColumn::none());
        self.counted_pairs_of_idx(idx).map(move |(pair, w)| (pair, Coefficient(column.value(w))))
    }

    /// The level's pairs as one slice per node, when the level stores its
    /// pairs and has no count column, so that every coefficient
    /// [`node_pairs`](Self::node_pairs) would give is 1. `None` on an
    /// implicit level, whose pairs are generated from its description, and
    /// on a level with a count column (a level of a counted home); read
    /// those with [`node_pairs`](Self::node_pairs).
    ///
    /// ```
    /// use tididi::vtree::Home;
    /// use tididi::{Tdd, Vtree};
    ///
    /// let vtree = Home::new(Vtree::balanced(2));
    /// let f = Tdd::clause(&vtree, [1, 2])?;
    /// let out = f.output();
    /// let root = f.level(out.vtree)?;
    /// let slices = root.pair_slices().expect("a stored level of a plain home");
    /// let pairs: Vec<_> = root.node_pairs(out.local.idx()).map(|(p, _)| p).collect();
    /// assert_eq!(slices.node(out.local.idx()), &pairs[..]);
    /// # Ok::<(), tididi::OperationError>(())
    /// ```
    #[inline]
    pub fn pair_slices(&self) -> Option<PairSlices<'_>> {
        if self.pairs.counts().is_some() {
            return None;
        }
        self.stored_counted().map(PairSlices)
    }

    /// The level's pairs, stored or described. Not valid on a marginal
    /// level, whose arena is empty and reads as stored.
    #[inline]
    pub(crate) fn pair_view(&self) -> Pairs<'_> {
        self.assert_uncounted();
        self.pair_view_counted()
    }

    /// [`pair_view`](Self::pair_view) for a reader that reads the
    /// coefficients beside it ([`pair_counts`](Self::pair_counts_column)).
    #[inline]
    pub(crate) fn pair_view_counted(&self) -> Pairs<'_> {
        match self.pairs.stored() {
            Some(arena) => Pairs::Stored(StoredPairs { level: self, arena }),
            None => Pairs::Implicit(self.pairs.implicit().expect("an arena is stored or described")),
        }
    }

    /// The level's pairs when it stores them; `None` on an implicit level.
    #[inline]
    pub(crate) fn stored(&self) -> Option<StoredPairs<'_>> {
        self.assert_uncounted();
        self.stored_counted()
    }

    /// [`stored`](Self::stored) for a reader that reads the coefficients
    /// beside it.
    #[inline]
    pub(crate) fn stored_counted(&self) -> Option<StoredPairs<'_>> {
        match self.pair_view_counted() {
            Pairs::Stored(s) => Some(s),
            Pairs::Implicit(_) => None,
        }
    }

    /// Every node as `(local index, pairs)`.
    /// The index is the node's slot in `nodes`, so it is valid for arrays
    /// sized by `slot_count()`. Empty on a marginal level.
    pub(crate) fn internal_inputs_iter(&self) -> impl Iterator<Item = (usize, PairsIter<'_>)> + '_ {
        self.internal_inputs_range(0..self.nodes().len())
    }

    /// Calls `f(i, pair)` with every pair of every node `i`, in node order:
    /// a stored level's pairs read as slices of its arena, an implicit
    /// level's generated from its description a chunk of nodes at a time,
    /// out of line ([`NodeChunks`]); `f` is called in a loop here either way.
    #[inline]
    pub(crate) fn for_each_node_pair(&self, f: impl FnMut(usize, ChildPair)) {
        self.assert_uncounted();
        self.for_each_node_pair_ignoring_counts(f);
    }

    /// [`for_each_node_pair`](Self::for_each_node_pair) for a reader that
    /// asks which nodes the pairs name, not how often: a pair with a
    /// coefficient is read once.
    #[inline]
    pub(crate) fn for_each_node_pair_ignoring_counts(&self, mut f: impl FnMut(usize, ChildPair)) {
        let _: Result<(), std::convert::Infallible> = self.try_for_each_node_ignoring_counts(0..self.nodes().len(), |i, pairs| {
            for &pair in pairs {
                f(i, pair);
            }
            Ok(())
        });
    }

    /// The values the level's pairs name on each side, left then right, as
    /// bits: value `k` at bit `k` and every value from 7 up at bit 7, so
    /// exact on a side whose child is a structural leaf
    /// ([`LeafLabel`](crate::diagram::LeafLabel)); and the pairs
    /// read. Not valid on a marginal level.
    pub(crate) fn leaf_label_bits(&self) -> ([u8; 2], u64) {
        let (mut bits, mut read) = ([0u8; 2], 0u64);
        self.for_each_node_pair(|_, p| {
            read += 1;
            bits[0] |= 1 << p.left.0.min(7);
            bits[1] |= 1 << p.right.0.min(7);
        });
        (bits, read)
    }

    /// Calls `f(i, pairs)` with every node `i` of `range` and its pairs, in
    /// node order, up to the first `Err`, which it returns: a stored level's
    /// pairs as slices of its arena; an implicit level's generated a chunk
    /// of nodes at a time, out of line ([`NodeChunks`]); `f` is called in a
    /// loop here either way. What a pass over the nodes reads where it takes
    /// each node's pairs as a slice, with no call a node. Not valid on a
    /// marginal level.
    ///
    /// # Panics
    ///
    /// Panics if `range` ends past the level's nodes.
    #[inline]
    pub(crate) fn try_for_each_node<E>(
        &self,
        range: std::ops::Range<usize>,
        f: impl FnMut(usize, &[ChildPair]) -> Result<(), E>,
    ) -> Result<(), E> {
        self.assert_uncounted();
        self.try_for_each_node_ignoring_counts(range, f)
    }

    /// [`try_for_each_node`](Self::try_for_each_node) for a reader that
    /// asks which nodes the pairs name, not how often.
    #[inline]
    pub(crate) fn try_for_each_node_ignoring_counts<E>(
        &self,
        range: std::ops::Range<usize>,
        mut f: impl FnMut(usize, &[ChildPair]) -> Result<(), E>,
    ) -> Result<(), E> {
        match self.stored_counted() {
            Some(stored) => {
                let start = range.start;
                for (j, node) in stored.nodes()[range].iter().enumerate() {
                    f(start + j, stored.of(node))?;
                }
                Ok(())
            }
            None => {
                let d = self.described();
                let k = d.pairs_per_node();
                let (mut chunks, mut buf) = (NodeChunks::new(d, range), Vec::new());
                while let Some(start) = chunks.fill(&mut buf) {
                    for (j, pairs) in buf.chunks_exact(k).enumerate() {
                        f(start + j, pairs)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Every pair of the level with the index of the node holding it, in
    /// node order: a stored level's read off its arenas as slices, an
    /// implicit level's generated from its description ([`LevelPairs`]),
    /// folded a chunk of nodes at a time. Read it by folding (`for_each`,
    /// `fold`, `sum`, an adapter over them): a `for` loop steps the chain of
    /// the two a pair at a time, out of line.
    #[inline]
    pub(crate) fn pairs_with_parent(&self) -> impl Iterator<Item = (u32, ChildPair)> + Clone + '_ {
        let nodes = self.stored().map_or(&[][..], |stored| stored.nodes());
        let stored = nodes.iter().enumerate()
            .flat_map(move |(i, node)| self.pairs_iter_of(node).map(move |pair| (i as u32, pair)));
        let described = self.pairs.implicit().map_or_else(LevelPairs::empty, LevelPairs::new);
        stored.chain(described)
    }

    /// Iterate structural nodes in a valid slot range, retaining their level indices.
    /// On an implicit level each node's first pair is stepped on from the
    /// one before it ([`NodeCursor`]), which the first read makes, boxed
    /// ([`described_cursor`](Self::described_cursor)).
    #[inline]
    pub(crate) fn internal_inputs_range(&self, range: std::ops::Range<usize>) -> impl Iterator<Item = (usize, PairsIter<'_>)> + '_ {
        let (at, stored) = (range.start, self.nodes.stored());
        // A level stores its nodes, or its description implies every one.
        let (stored, implied) = if stored.is_empty() {
            assert!(range.end <= self.node_count(), "nodes {range:?} of a level of {} nodes", self.node_count());
            ([].iter(), range)
        } else {
            (stored[range].iter(), 0..0)
        };
        Inputs { level: self, stored, at, implied, cursor: None }
    }

    /// The pairs of node `i`: a slice of a stored level's arena, or of `buf`,
    /// which an implicit level's are generated into. Not valid on a marginal
    /// level.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not below [`nodes`](Self::nodes)`().len()`.
    #[inline(always)]
    #[track_caller]
    pub(crate) fn pairs_read<'a>(&'a self, i: usize, buf: &'a mut Vec<ChildPair>) -> &'a [ChildPair] {
        match self.nodes.stored().get(i).and_then(|node| self.stored_of(node)) {
            Some(pairs) => pairs,
            None => self.described_read(i, buf),
        }
    }

    /// [`pairs_read`](Self::pairs_read) with the room an implicit level's
    /// pairs take in `buf` reserved through `lim`, so that a buffer the
    /// limits refuse comes back as their error instead of growing past them.
    /// A stored node's pairs are read in place and reserve nothing.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not below [`nodes`](Self::nodes)`().len()`.
    #[inline(always)]
    #[track_caller]
    pub(crate) fn try_pairs_read<'a>(
        &'a self,
        lim: &crate::limits::Limits,
        i: usize,
        buf: &'a mut Vec<ChildPair>,
    ) -> Result<&'a [ChildPair], crate::limits::OperationError> {
        match self.nodes.stored().get(i).and_then(|node| self.stored_of(node)) {
            Some(pairs) => Ok(pairs),
            None => {
                buf.clear();
                lim.reserve_exact(buf, self.described_for(i).pairs_per_node())?;
                Ok(self.described_read(i, buf))
            }
        }
    }

    /// [`pairs_read`](Self::pairs_read) for nodes read in increasing
    /// order, as a pass over the level reads them: an implicit level's
    /// pairs generated into `buf`, each node's first pair stepped on by
    /// `cursor` ([`described_read_next`](Self::described_read_next)).
    #[inline(always)]
    pub(crate) fn pairs_read_next<'a, 'b>(
        &'a self,
        cursor: &mut Option<Box<NodeCursor<'a>>>,
        i: usize,
        buf: &'b mut Vec<ChildPair>,
    ) -> &'b [ChildPair]
    where
        'a: 'b,
    {
        match self.nodes.stored().get(i).and_then(|node| self.stored_of(node)) {
            Some(pairs) => pairs,
            None => self.described_read_next(cursor, i, buf),
        }
    }

    /// [`pairs_read`](Self::pairs_read) on an implicit level, out of line
    /// so that the stored levels' read inlines where it is called.
    #[inline(never)]
    #[track_caller]
    fn described_read<'a>(&'a self, i: usize, buf: &'a mut Vec<ChildPair>) -> &'a [ChildPair] {
        let d = self.described_for(i);
        assert!(i < d.nodes(), "node {i} of a level of {} nodes", d.nodes());
        buf.clear();
        d.places(i).write_into(buf);
        buf
    }

    /// The pairs of `node`, a node of this level: its inline pair, a slice
    /// of the stored arena, or, on an implicit level, what `described`
    /// generates from the arena position the node's pairs start at. The
    /// stored cases are the reads of a plain arena; an implicit level's
    /// nodes fail the arena's bounds check ([`PairArena::slots`]).
    ///
    /// [`PairArena::slots`]: super::PairArena::slots
    #[inline(always)]
    fn read_node<'a>(&'a self, node: &'a EncodedNode, described: impl FnOnce(usize) -> PairsIter<'a>) -> PairsIter<'a> {
        self.assert_uncounted();
        self.read_node_counted(node, described)
    }

    /// [`read_node`](Self::read_node) for a reader that takes each pair's
    /// coefficient as well.
    #[inline(always)]
    fn read_node_counted<'a>(&'a self, node: &'a EncodedNode, described: impl FnOnce(usize) -> PairsIter<'a>) -> PairsIter<'a> {
        match node.kind() {
            NodeKind::Inline(_) => PairsIter::slice(inline_pair(node)),
            NodeKind::Multi { .. } | NodeKind::MultiRanged(_) => {
                let range = self.multi_range(node);
                match self.pairs.slots(range.clone()) {
                    Some(pairs) => PairsIter::slice(pairs),
                    None => described(range.start),
                }
            }
        }
    }

    /// The pairs of `node` as a slice: its inline pair or a slice of the
    /// stored arena; `None` on an implicit level, whose nodes fail the
    /// arena's bounds check.
    #[inline(always)]
    pub(crate) fn stored_of<'a>(&'a self, node: &'a EncodedNode) -> Option<&'a [ChildPair]> {
        self.assert_uncounted();
        match node.kind() {
            NodeKind::Inline(_) => Some(inline_pair(node)),
            NodeKind::Multi { .. } | NodeKind::MultiRanged(_) => self.pairs.slots(self.multi_range(node)),
        }
    }

    /// The pair-arena range a node of this `kind` owns, decoded from either
    /// the packed or the ranged (side-table) encoding; `None` for an inline
    /// node, whose pair is in the node itself.
    #[inline]
    pub(crate) fn arena_range(&self, kind: NodeKind) -> Option<std::ops::Range<usize>> {
        let (start, len) = match kind {
            NodeKind::Inline(_) => return None,
            NodeKind::Multi { start, len } => (start as usize, len as usize),
            NodeKind::MultiRanged(idx) => {
                let e = &self.ranges[idx as usize];
                (e.start as usize, e.len as usize)
            }
        };
        Some(start..start + len)
    }

    /// A multi-pair node's pair-arena range.
    ///
    /// # Panics
    ///
    /// Panics on an inline node, whose pair is not in the arena.
    #[inline]
    pub(crate) fn multi_range(&self, node: &EncodedNode) -> std::ops::Range<usize> {
        self.arena_range(node.kind()).expect("multi_range on an inline node")
    }

    /// The pairs of node `idx`, stored or generated from the level's
    /// description; not valid on a marginal level.
    #[inline]
    pub(crate) fn pairs_iter_of_idx(&self, idx: usize) -> PairsIter<'_> {
        debug_assert!(!self.is_marginal(), "pairs_iter_of_idx({idx}) called on marginal level");
        match self.nodes.stored().get(idx) {
            Some(node) => self.pairs_iter_of(node),
            None => described_iter(self.implied_start(idx)),
        }
    }

    /// [`pairs_iter_of_idx`](Self::pairs_iter_of_idx) for nodes read in
    /// increasing order, any skipped: an implicit level's node's first pair
    /// stepped on by `cursor`, which the first read makes, from the last
    /// node read ([`NodeCursor`]), rather than read off the digits.
    #[inline]
    pub(crate) fn pairs_iter_next<'a>(&'a self, cursor: &mut Option<Box<NodeCursor<'a>>>, idx: usize) -> PairsIter<'a> {
        match self.nodes.stored().get(idx) {
            Some(node) => self.read_node(node, |at| {
                let cursor = cursor.get_or_insert_with(|| self.described_cursor());
                described_iter(self.described_next(cursor, at))
            }),
            None => self.implied_iter_next(cursor, idx),
        }
    }

    /// [`pairs_iter_next`](Self::pairs_iter_next) of an implied node, out
    /// of line, so that the stored levels' read inlines where it is called.
    #[inline(never)]
    #[track_caller]
    fn implied_iter_next<'a>(&'a self, cursor: &mut Option<Box<NodeCursor<'a>>>, idx: usize) -> PairsIter<'a> {
        let Some(d) = self.implied_by().filter(|d| idx < d.nodes()) else {
            panic!("node {idx} of a level of {} nodes", self.node_count());
        };
        let cursor = cursor.get_or_insert_with(|| self.described_cursor());
        described_iter((d, {
            let (l, r) = cursor.first_of(idx);
            (l as u32, r as u32)
        }))
    }

    /// The pairs of node `idx` as the diagram denotes them, collected: a pair
    /// of coefficient `k` `k` times. For tests and checkers, which compare
    /// and index them.
    ///
    /// # Panics
    ///
    /// Panics on a coefficient past `usize`.
    #[cfg(any(test, debug_assertions, feature = "testing"))]
    #[doc(hidden)]
    pub fn pairs_vec(&self, idx: usize) -> Vec<ChildPair> {
        let mut out = Vec::new();
        for (pair, k) in self.node_pairs(idx) {
            let k = k.to_u128().and_then(|k| usize::try_from(k).ok()).expect("a coefficient past usize");
            out.extend(std::iter::repeat_n(pair, k));
        }
        out
    }

    /// Node `idx`'s pairs decoded to the bare coordinates structural use
    /// wants ([`ChildDecoder::coord`]): a stored level's own slice when
    /// neither child is marginal, else the pairs decoded or generated into
    /// `scratch`. The stored read inlines where it is called; the decode is
    /// out of line.
    #[inline]
    pub(crate) fn pairs_view_decoded<'a>(
        &'a self,
        idx: usize,
        scratch: &'a mut Vec<ChildPair>,
        left: ChildDecoder,
        right: ChildDecoder,
    ) -> &'a [ChildPair] {
        if !left.is_marginal() && !right.is_marginal() {
            return self.pairs_read(idx, scratch);
        }
        self.pairs_decoded(idx, scratch, left, right)
    }

    /// [`pairs_view_decoded`](Self::pairs_view_decoded) with a marginal
    /// child: the pairs decoded into `scratch`.
    #[inline(never)]
    fn pairs_decoded<'a>(
        &'a self,
        idx: usize,
        scratch: &'a mut Vec<ChildPair>,
        left: ChildDecoder,
        right: ChildDecoder,
    ) -> &'a [ChildPair] {
        scratch.clear();
        self.decode_pairs_into(idx, scratch, left, right);
        scratch.as_slice()
    }

    /// Append `idx`'s pairs, marginal-decoded, onto `out` (no clear). The
    /// caller pre-reserves `out` when the total is known.
    #[inline]
    pub(crate) fn decode_pairs_into(
        &self,
        idx: usize,
        out: &mut Vec<ChildPair>,
        left: ChildDecoder,
        right: ChildDecoder,
    ) {
        self.pairs_iter_of_idx(idx).for_each(|p| out.push(decoded(p, left, right)));
    }

    /// The pairs of `node`, a node of this level, as an iterator: stored, or
    /// generated from the level's description.
    #[inline]
    pub(crate) fn pairs_iter_of<'a>(&'a self, node: &'a EncodedNode) -> PairsIter<'a> {
        self.read_node(node, |start| described_iter(self.described_pairs(start)))
    }

    /// This implicit level's description.
    fn described(&self) -> &ImplicitLevel {
        self.pairs.implicit().expect("an arena is stored or described")
    }

    /// [`described`](Self::described), reached for node `i`: a stored
    /// level falls through to it only for a node past its end.
    #[track_caller]
    fn described_for(&self, i: usize) -> &ImplicitLevel {
        match self.pairs.implicit() {
            Some(d) => d,
            None => panic!("node {i} of a level of {} nodes", self.node_count()),
        }
    }

    /// Where the pairs of the node of this implicit level whose pairs the
    /// arena it stands for holds from `start` begin ([`described_iter`]).
    /// Kept out of line, so that the stored levels' read inlines where it
    /// is called.
    #[inline(never)]
    fn described_pairs(&self, start: usize) -> NodeStart<'_> {
        let d = self.described();
        let (l, r) = d.node_first(start / d.pairs_per_node());
        (d, (l as u32, r as u32))
    }

    /// [`described_pairs`](Self::described_pairs) for nodes read in
    /// increasing order, their first pairs stepped on by `cursor`.
    #[inline(never)]
    fn described_next<'a>(&'a self, cursor: &mut NodeCursor<'a>, start: usize) -> NodeStart<'a> {
        let d = self.described();
        let (l, r) = cursor.first_of(start / d.pairs_per_node());
        (d, (l as u32, r as u32))
    }

    /// Where the pairs of node `i` begin, on a level whose nodes its
    /// description implies ([`described_iter`]). Out of line, as
    /// [`described_pairs`](Self::described_pairs) is.
    ///
    /// # Panics
    ///
    /// Panics unless the level implies its nodes and `i` is one of them.
    #[inline(never)]
    #[track_caller]
    fn implied_start(&self, i: usize) -> NodeStart<'_> {
        let Some(d) = self.implied_by().filter(|d| i < d.nodes()) else {
            panic!("node {i} of a level of {} nodes", self.node_count());
        };
        let (l, r) = d.node_first(i);
        (d, (l as u32, r as u32))
    }

    /// [`implied_start`](Self::implied_start) for nodes read in increasing
    /// order, their first pairs stepped on by `cursor`; `i` is one of the
    /// level's nodes. Inlined: [`Inputs`] reads implied nodes out of line
    /// already.
    #[inline]
    fn implied_next<'a>(&'a self, cursor: &mut NodeCursor<'a>, i: usize) -> NodeStart<'a> {
        let (l, r) = cursor.first_of(i);
        (self.described(), (l as u32, r as u32))
    }

    /// The pairs of node `i` of an implicit level, for nodes read in
    /// increasing order: generated into `buf` from the node's first pair,
    /// stepped on by `cursor`, which the first read makes
    /// ([`described_cursor`](Self::described_cursor)). Out of line, so that
    /// a loop over a stored level's slices stays small.
    #[inline(never)]
    pub(crate) fn described_read_next<'a, 'b>(
        &'a self,
        cursor: &mut Option<Box<NodeCursor<'a>>>,
        i: usize,
        buf: &'b mut Vec<ChildPair>,
    ) -> &'b [ChildPair] {
        let cursor = cursor.get_or_insert_with(|| self.described_cursor());
        let first = cursor.first_of(i);
        buf.clear();
        self.described().places_from(first).write_into(buf);
        buf
    }

    /// A [`NodeCursor`] on this implicit level, at node 0. Boxed: a reader
    /// is passed its address, and an iterator that held it in place would
    /// stay in memory where it is read, on stored levels too.
    #[inline(never)]
    fn described_cursor(&self) -> Box<NodeCursor<'_>> {
        Box::new(self.described().cursor())
    }

    /// A stored multi-pair node's pairs, to change in place.
    ///
    /// # Panics
    ///
    /// Panics on an inline node or an implicit level.
    #[inline]
    #[track_caller]
    pub(crate) fn pairs_mut(&mut self, idx: usize) -> &mut [ChildPair] {
        debug_assert!(self.node(idx).kind().pairs_in_arena(), "pairs_mut called on inline node");
        let range = self.multi_range(&self.node(idx));
        &mut self.pairs.stored_mut()[range]
    }

    /// [`multi_range`](Self::multi_range) of the node at `idx`.
    #[inline]
    pub(crate) fn pair_range_at(&self, idx: usize) -> std::ops::Range<usize> {
        self.multi_range(&self.node(idx))
    }

    /// Number of pairs the node at `idx` stores: a pair stored once with a
    /// coefficient counts once ([`node_pairs`](Self::node_pairs)).
    ///
    /// # Panics
    ///
    /// Panics if `idx` is not below `nodes().len()`.
    ///
    /// Read off the node's words without decoding it: a multi-pair node
    /// never holds one pair, so a count of one is an inline node's, or the
    /// sentinel of a ranged node's, whose count is in the side table.
    #[inline]
    pub fn pair_count_at(&self, idx: usize) -> usize {
        match self.nodes.stored().get(idx) {
            Some(node) => self.held_pairs(node),
            None => self.implied_pair_count(idx),
        }
    }

    /// [`pair_count_at`](Self::pair_count_at) of a node its level's
    /// description implies: the description's count, without the node's
    /// word. Out of line, so that a stored level's read inlines where it is
    /// called.
    #[inline(never)]
    #[track_caller]
    fn implied_pair_count(&self, idx: usize) -> usize {
        match self.implied_by() {
            Some(d) if idx < d.nodes() => d.pairs_per_node(),
            _ => panic!("node {idx} of a level of {} nodes", self.node_count()),
        }
    }

    /// The number of pairs of `node`, a node of this level, read off its
    /// words as [`pair_count_at`](Self::pair_count_at) reads them.
    #[inline]
    fn held_pairs(&self, node: &EncodedNode) -> usize {
        match node.held_count() {
            1 => match node.kind() {
                NodeKind::MultiRanged(e) => self.ranges[e as usize].len as usize,
                _ => 1,
            },
            k => k as usize,
        }
    }

    /// A node of this stored level holding other than `k` pairs, when one
    /// does: the node the last close found ([`uneven`](Self::uneven)) when
    /// it still does, else the first.
    ///
    /// On a level without a side table every node's words hold its count
    /// ([`EncodedNode::held_count`]). The first few nodes are read one at a
    /// time, where many levels of another count differ already, and the
    /// rest compared a run at a time without a branch, which vectorizes;
    /// the run that holds another count is then read node by node.
    pub(crate) fn uneven_node(&self, k: usize) -> Option<usize> {
        /// Nodes read one at a time before the runs.
        const HEAD: usize = 16;
        /// Nodes compared at a time.
        const RUN: usize = 64;
        let nodes = self.nodes.stored();
        let hint = self.uneven as usize;
        if nodes.get(hint).is_some_and(|n| self.held_pairs(n) != k) {
            return Some(hint);
        }
        let rest = nodes.get(1..).unwrap_or_default();
        match u32::try_from(k) {
            Ok(k) if self.ranges.is_empty() => {
                let head = rest.len().min(HEAD);
                if let Some(i) = rest[..head].iter().position(|n| n.held_count() != k) {
                    return Some(i + 1);
                }
                let run = rest[head..].chunks(RUN).position(|run| run.iter().fold(false, |differ, n| differ | (n.held_count() != k)))?;
                let at = head + run * RUN;
                rest[at..].iter().position(|n| n.held_count() != k).map(|i| at + i + 1)
            }
            _ => rest.iter().position(|n| self.held_pairs(n) != k).map(|i| i + 1),
        }
    }

    /// The pair count of every node in index order. Empty on a marginal
    /// level, which holds no nodes.
    #[inline]
    pub(crate) fn pair_counts(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.nodes().len()).map(|i| self.pair_count_at(i))
    }

    /// The pairs of this level's nodes, the nodes with pairs, and the nodes
    /// with one pair; nothing on a marginal level, which holds no nodes.
    ///
    /// Each node's count is read off its words without a branch
    /// ([`EncodedNode::held_count`]), and a ranged node's, read there as
    /// one pair, is put right from the side table after the pass, on a
    /// level that has one: the pass itself does not look for them. The counts fit `u64`: fewer than `2^32` nodes of
    /// fewer than `2^32` pairs each. Inlined, so that a caller that reads
    /// only the pairs counts nothing else.
    #[inline(always)]
    pub(crate) fn pair_census(&self) -> (u64, u64, u64) {
        debug_assert!(self.implied_by().is_none(), "the census of a level whose nodes are implied");
        let (mut pairs, mut live, mut single) = (0u64, 0u64, 0u64);
        for node in self.nodes.stored() {
            let k = node.held_count();
            pairs += u64::from(k);
            live += u64::from(k != 0);
            single += u64::from(k == 1);
        }
        if !self.ranges.is_empty() {
            for node in self.nodes.stored() {
                if let NodeKind::MultiRanged(e) = node.kind() {
                    let k = self.ranges[e as usize].len;
                    pairs = pairs - 1 + k;
                    live = live - 1 + u64::from(k != 0);
                    single = single - 1 + u64::from(k == 1);
                }
            }
        }
        (pairs, live, single)
    }

    /// The pairs held by this level's live nodes: an implicit level's off
    /// its description, every node of which holds its `k` pairs, a stored
    /// one's off its nodes ([`pair_census`](Self::pair_census)).
    #[inline]
    pub(crate) fn live_pairs(&self) -> usize {
        match self.implicit() {
            Some(d) => d.pairs(),
            None => self.pair_census().0 as usize,
        }
    }

    /// At least the pairs the level's nodes hold, in constant time: a stored
    /// level's arena and one pair a node, which may hold its pair in its
    /// words; an implicit level's off its description.
    #[inline]
    pub(crate) fn pairs_bound(&self) -> usize {
        match self.implicit() {
            Some(d) => d.pairs(),
            None => self.pairs.stored_vec_len() + self.nodes().len(),
        }
    }

    /// [`live_pairs`](Self::live_pairs) on a level of a closed diagram: a
    /// structural level's off the count kept once read
    /// ([`HeldPairs`](super::HeldPairs)), read and kept here otherwise.
    #[inline]
    pub(crate) fn live_pairs_closed(&self) -> usize {
        let LevelState::Structural(held) = &self.state else {
            return self.live_pairs();
        };
        match held.get() {
            Some(n) => n as usize,
            None => self.read_held_pairs(held),
        }
    }

    /// The count [`live_pairs_closed`](Self::live_pairs_closed) keeps, out
    /// of line.
    #[inline(never)]
    fn read_held_pairs(&self, held: &super::HeldPairs) -> usize {
        let n = self.live_pairs();
        held.set(n as u64);
        n
    }

    /// The live pairs kept on this level of closed levels
    /// ([`HeldPairs`](super::HeldPairs)), if any.
    #[inline]
    pub(crate) fn kept_pairs(&self) -> Option<usize> {
        match &self.state {
            LevelState::Structural(held) => held.get().map(|n| n as usize),
            _ => None,
        }
    }

    /// The live pairs of this level, where an operation knows them without
    /// a census: off a description, a count left for the close
    /// ([`leave_live_pairs`](Self::leave_live_pairs)), or one kept
    /// ([`HeldPairs`](super::HeldPairs)) where the levels were closed when
    /// the operation began (`closed_before`) and its every edit since
    /// marked the level it changed, which forgot what that level kept.
    #[inline]
    pub(crate) fn known_live_pairs(&self, closed_before: bool) -> Option<usize> {
        if let Some(d) = self.implicit() {
            return Some(d.pairs());
        }
        match &self.state {
            LevelState::Structural(held) => held.left().or_else(|| held.get().filter(|_| closed_before)).map(|n| n as usize),
            _ => None,
        }
    }

    /// Leave `n`, the level's live pairs, for the close that ends the
    /// operation to keep ([`HeldPairs`](super::HeldPairs)), at the level's
    /// last change before that close. A debug build counts them again.
    #[inline]
    pub(crate) fn leave_live_pairs(&mut self, n: usize) {
        debug_assert_eq!(n, self.live_pairs(), "a level left a count other than its live pairs");
        if let LevelState::Structural(held) = &mut self.state {
            held.leave(n as u64);
        }
    }

    /// [`leave_live_pairs`](Self::leave_live_pairs) on a level just written
    /// whole, whose arena holds the pairs of its nodes of two or more and
    /// nothing else, and whose `inline` nodes of one pair hold it in their
    /// words: its live pairs are the arena's and one a node of one.
    #[inline]
    pub(crate) fn leave_written_pairs(&mut self, inline: usize) {
        self.leave_live_pairs(self.pairs.len() + inline);
    }

    /// Forget the live pairs kept or left on this level: an edit changed it.
    #[inline]
    pub(crate) fn forget_held_pairs(&mut self) {
        if let LevelState::Structural(held) = &mut self.state {
            *held = super::HeldPairs::unknown();
        }
    }

    /// What a close does with the live pairs kept on this level: keeps a
    /// count left for it ([`leave_live_pairs`](Self::leave_live_pairs)),
    /// forgets any other.
    #[inline]
    pub(crate) fn close_held_pairs(&mut self) {
        debug_assert!(
            !matches!(&self.state, LevelState::Structural(held) if held.left().is_some_and(|n| n as usize != self.live_pairs())),
            "a level closed keeping a count other than its live pairs"
        );
        if let LevelState::Structural(held) = &mut self.state {
            held.close();
        }
    }

    /// Forget a count left on this level for a close that will not come.
    #[inline]
    pub(crate) fn forget_left_pairs(&mut self) {
        if let LevelState::Structural(held) = &mut self.state {
            held.drop_left();
        }
    }

    /// [`close_held_pairs`](Self::close_held_pairs) on a level whose every
    /// change since the levels were last closed marked it changed, which
    /// forgot what it kept: keeps a count left for it, and one kept since
    /// before.
    #[inline]
    pub(crate) fn settle_held_pairs(&mut self) {
        if let LevelState::Structural(held) = &mut self.state {
            held.settle();
        }
    }

    /// Exchange the two sides of every pair: the level of the same functions
    /// over this vtree node with its two children swapped. An implicit
    /// level's description has its sides exchanged.
    ///
    /// A level's nodes are classes of assignments to the node's variables,
    /// and a node's pairs are the (left class, right class) products it
    /// holds, so the classes do not depend on which child is called left and
    /// the swapped level is canonical when this one is. Node indices do not
    /// move, and each pair keeps its coefficient. Dead arena slots are
    /// swapped too; nothing reads them.
    pub(crate) fn swap_sides(&mut self) {
        for node in self.nodes.stored_mut() {
            if matches!(node.kind(), NodeKind::Inline(_)) {
                std::mem::swap(&mut node.a, &mut node.b);
            }
        }
        if self.pairs.implicit().is_some() {
            self.pairs.swap_described_sides();
        } else {
            for pair in self.pairs.slots_mut().iter_mut() {
                std::mem::swap(&mut pair.left, &mut pair.right);
            }
        }
        let left = self.has_value_refs(ChildSide::Left);
        self.set_has_value_refs(ChildSide::Left, self.has_value_refs(ChildSide::Right));
        self.set_has_value_refs(ChildSide::Right, left);
    }
}

/// Sorting network for 3..=8 elements: a fixed sequence of conditional swaps
/// (`cswap!(a, b)` = "if `s[a] > s[b]`, swap them") on any indexable,
/// swappable container.
macro_rules! sorting_network {
    ($s:expr, $n:expr) => {{
        macro_rules! cswap {
            ($a:expr, $b:expr) => { if $s[$a] > $s[$b] { $s.swap($a, $b); } };
        }
        match $n {
            3 => { cswap!(0,1); cswap!(1,2); cswap!(0,1); }
            4 => { cswap!(0,1); cswap!(2,3); cswap!(0,2); cswap!(1,3); cswap!(1,2); }
            5 => {
                cswap!(0,1); cswap!(3,4); cswap!(2,4); cswap!(2,3);
                cswap!(0,3); cswap!(0,2); cswap!(1,4); cswap!(1,3); cswap!(1,2);
            }
            6 => {
                cswap!(0,1); cswap!(2,3); cswap!(4,5);
                cswap!(0,2); cswap!(1,3); cswap!(0,4); cswap!(1,5);
                cswap!(1,2); cswap!(3,5); cswap!(2,4); cswap!(3,4); cswap!(1,2);
            }
            7 => {
                // Green's construction (Knuth, The Art of Computer Programming,
                // volume 3; 16 comparators).
                cswap!(0,4); cswap!(1,5); cswap!(2,6);
                cswap!(0,2); cswap!(1,3); cswap!(4,6);
                cswap!(2,4); cswap!(3,5);
                cswap!(0,1); cswap!(2,3); cswap!(4,5);
                cswap!(1,4); cswap!(3,6);
                cswap!(1,2); cswap!(3,4); cswap!(5,6);
            }
            8 => {
                cswap!(0,1); cswap!(2,3); cswap!(4,5); cswap!(6,7);
                cswap!(0,2); cswap!(1,3); cswap!(4,6); cswap!(5,7);
                cswap!(1,2); cswap!(5,6);
                cswap!(0,4); cswap!(3,7); cswap!(1,5); cswap!(2,6);
                cswap!(1,4); cswap!(3,6); cswap!(2,4); cswap!(3,5); cswap!(3,4);
            }
            _ => unreachable!("sorting_network called with n={}, expected 3..=8", $n),
        }
    }};
}

/// Sort a slice of input pairs in-place into ascending `(left, right)` order.
///
/// Sorting networks for ≤8 pairs, insertion sort for ≤24, and `sort_unstable`
/// for larger, after a check for an already sorted slice. Pair lists carry no
/// sorted invariant; this is for a rewrite that canonicalizes a list before
/// pushing the node.
#[inline]
pub(crate) fn sort_pairs(pairs: &mut [ChildPair]) {
    let n = pairs.len();
    if n < 2 { return; }
    if n == 2 {
        if pairs[0] > pairs[1] { pairs.swap(0, 1); }
        return;
    }
    // Already sorted is the common case.
    let mut sorted = true;
    for i in 1..n {
        if pairs[i - 1] > pairs[i] { sorted = false; break; }
    }
    if sorted { return; }
    match n {
        3..=8 => { sorting_network!(pairs, n); }
        9..=24 => {
            // Insertion sort: O(n²) with a low constant at this length.
            for i in 1..n {
                let key = pairs[i];
                let mut j = i;
                while j > 0 && pairs[j - 1] > key {
                    pairs[j] = pairs[j - 1];
                    j -= 1;
                }
                pairs[j] = key;
            }
        }
        _ => {
            // Sort via explicit u64 key `(left << 32) | right` instead of the
            // derived field-by-field Ord. The derive expands to a branchy
            // `left.cmp(&right) else right.cmp(...)`; the u64 form is a single
            // unsigned compare and lets the branchless partition in
            // `sort_unstable` kick in.
            pairs.sort_unstable_by_key(|p| p.key());
        }
    }
}

#[cfg(test)]
#[path = "tests/pairs/mod.rs"]
mod tests;
