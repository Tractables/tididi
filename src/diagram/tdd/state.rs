//! Owned level storage, established canonical form and pending reduction work.
//!
//! Three passes each drain their own worklist: twin contraction, leaf-twin
//! contraction, and the content-twin scan. They run at different times, so
//! each needs its own cursor, but they are told about the same events — a
//! level whose references changed is a candidate for all three.
//!
//! A level absent from a pass's worklist is asserted to be at that pass's
//! fixpoint (invariant 18, `docs/invariants.md`). Everything that changes a diagram therefore has to say so through
//! [`Tdd::invalidate`], and a pass that is cut short has to hand back what it
//! did not reach.

use crate::vtree::VtreeIdx;

use super::Tdd;

use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use super::{TddLevel, TddNodeId};
use crate::value::CountVec;

/// A lazily computed property of immutable level storage.
#[derive(Debug)]
struct CachedSize(AtomicUsize);

impl Default for CachedSize {
    fn default() -> Self { Self(AtomicUsize::new(usize::MAX)) }
}

impl Clone for CachedSize {
    fn clone(&self) -> Self { Self(AtomicUsize::new(self.0.load(Relaxed))) }
}

impl CachedSize {
    fn read(&self, compute: impl FnOnce() -> usize) -> usize {
        let held = self.0.load(Relaxed);
        if held != usize::MAX { return held; }
        let value = compute();
        self.0.store(value, Relaxed);
        value
    }

    fn forget(&mut self) { *self.0.get_mut() = usize::MAX; }

    fn keep(&mut self, value: usize) { *self.0.get_mut() = value; }

    fn known(&self) -> Option<usize> {
        let held = self.0.load(Relaxed);
        (held != usize::MAX).then_some(held)
    }
}

/// Each count level's [`copies_beyond_pairs`](TddLevel::copies_beyond_pairs),
/// kept as a level keeps its live pairs: entry `t` holds the live pairs
/// level `t` kept when it was read, and is trusted while the level keeps
/// that count. Forgotten wherever a kept count may be, and for a level an
/// edit marks, so a kept count from a later read never meets an old entry.
/// Not on the level, which [`TddLevel`]'s size bound keeps out.
#[derive(Default)]
struct KeptCopies(std::sync::OnceLock<Box<[(AtomicU64, AtomicU64)]>>);

impl Clone for KeptCopies {
    fn clone(&self) -> Self { Self::default() }
}

impl KeptCopies {
    fn forget_all(&mut self) { self.0.take(); }

    fn forget(&mut self, t: usize) {
        if let Some((key, _)) = self.0.get_mut().and_then(|table| table.get_mut(t)) {
            *key.get_mut() = u64::MAX;
        }
    }

    fn beyond_pairs(&self, levels: &[TddLevel], t: usize) -> usize {
        let level = &levels[t];
        let Some(kept) = level.kept_pairs() else { return level.copies_beyond_pairs() };
        let table = self.0.get_or_init(|| (0..levels.len()).map(|_| (AtomicU64::new(u64::MAX), AtomicU64::new(0))).collect());
        let Some((key, beyond)) = table.get(t) else { return level.copies_beyond_pairs() };
        if key.load(Acquire) == kept as u64 {
            let n = beyond.load(Relaxed) as usize;
            debug_assert_eq!(n, level.copies_beyond_pairs(), "level {t}: kept copies other than its own");
            return n;
        }
        let n = level.copies_beyond_pairs();
        beyond.store(n as u64, Relaxed);
        key.store(kept as u64, Release);
        n
    }
}

#[derive(Clone, Debug, Default)]
struct Summary {
    nodes: CachedSize,
    width: CachedSize,
    pairs: CachedSize,
    copies: CachedSize,
    marginal: CachedSize,
}

impl Summary {
    fn forget(&mut self) {
        self.forget_shape();
        self.pairs.forget();
    }

    fn forget_shape(&mut self) {
        self.nodes.forget();
        self.width.forget();
        self.copies.forget();
        self.marginal.forget();
    }
}

/// Any mutable access forgets the guarantee, including raw level indexing.
/// The output is recorded separately because changing it need not touch levels.
///
/// The same holds for the closed form of the levels: `closed` says every
/// level is closed ([`TddLevel::close`]), as the end of an operation leaves
/// them, and any mutable access clears it. A close keeps the live pairs an
/// operation left on a level it closes and forgets any other kept there,
/// so that what a level keeps while the levels are closed holds of its
/// pairs. `changed` lists the levels the edits since then say they changed
/// ([`mark_changed`](Self::mark_changed)), so that a reduction that began on
/// closed levels closes only those, and `counts_hold` says such edits began
/// on closed levels ([`hold_counts`](Self::hold_counts)).
///
/// The pair total is kept across edits that mark what they change: while
/// the levels are not closed, `summary.pairs` holds the live pairs of the
/// levels not marked since the last close, as they were then, and
/// [`close_marked`](Self::close_marked) adds the marked ones back.
///
/// The level counts ([`LevelCounts`]) are kept on the same terms: they
/// describe the levels as they were when counted, so any mutable access, and
/// [`forget`](Self::forget), drops them. A close changes how a level holds
/// its pairs, not its nodes, and keeps them.
#[derive(Clone, Default)]
pub(crate) struct LevelStorage {
    levels: Vec<TddLevel>,
    canonical_output: Option<TddNodeId>,
    closed: bool,
    changed: Vec<VtreeIdx>,
    counts_hold: bool,
    summary: Summary,
    kept_copies: KeptCopies,
    /// Boxed: most diagrams keep none, and every move of a diagram moves
    /// this storage.
    counts: Option<Box<LevelCounts>>,
}

impl std::fmt::Debug for LevelStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LevelStorage")
            .field("levels", &self.levels)
            .field("canonical_output", &self.canonical_output)
            .field("closed", &self.closed)
            .field("changed", &self.changed)
            .field("counts", &self.counts)
            .finish()
    }
}

impl LevelStorage {
    pub(crate) fn first_marginal(&self) -> Option<VtreeIdx> {
        let i = self.summary.marginal.read(|| {
            self.levels.iter().position(TddLevel::is_marginal).unwrap_or(self.levels.len())
        });
        (i < self.levels.len()).then_some(VtreeIdx(i as u32))
    }

    /// Record that no level is marginal, which the caller knows from how it
    /// built them, so [`first_marginal`](Self::first_marginal) reads no level.
    pub(crate) fn know_no_marginal(&mut self) {
        debug_assert!(!self.levels.iter().any(TddLevel::is_marginal));
        *self.summary.marginal.0.get_mut() = self.levels.len();
    }

    /// [`first_marginal`](Self::first_marginal) where a read since the last
    /// mutable access computed it, without the scan of every level.
    pub(crate) fn known_first_marginal(&self) -> Option<Option<VtreeIdx>> {
        self.summary.marginal.known().map(|i| (i < self.levels.len()).then_some(VtreeIdx(i as u32)))
    }

    /// Record [`first_marginal`](Self::first_marginal) as `first`, for a
    /// caller that read it before mutable accesses that change no level's
    /// kind.
    pub(crate) fn keep_first_marginal(&mut self, first: Option<VtreeIdx>) {
        debug_assert_eq!(
            first.map(VtreeIdx::idx),
            self.levels.iter().position(TddLevel::is_marginal),
        );
        self.summary.marginal.keep(first.map_or(self.levels.len(), VtreeIdx::idx));
    }

    pub(crate) fn node_count(&self) -> usize {
        self.summary.nodes.read(|| self.levels.iter().map(TddLevel::slot_count).sum())
    }

    pub(crate) fn max_width(&self) -> usize {
        self.summary.width.read(|| self.levels.iter().map(TddLevel::slot_count).max().unwrap_or(0))
    }

    pub(crate) fn pair_count(&self) -> usize {
        if !self.closed {
            return self.levels.iter().map(|level| level.known_live_pairs(self.counts_hold).unwrap_or_else(|| level.live_pairs())).sum();
        }
        let walk = || self.levels.iter().map(TddLevel::live_pairs_closed).sum();
        let total = self.summary.pairs.read(walk);
        // Not `walk`: keeping the levels' counts here only in a debug build
        // would let it keep the total through edits that a release build
        // forgets it at.
        debug_assert_eq!(total, self.levels.iter().map(TddLevel::live_pairs).sum::<usize>(), "a kept pair total differs from the levels'");
        total
    }

    /// The levels' [`pair_copies`](TddLevel::pair_copies), kept while
    /// they are closed.
    pub(crate) fn pair_copies(&self) -> usize {
        if self.closed {
            let level = |t: usize| {
                let pairs = self.levels[t].live_pairs_closed();
                match self.levels[t].pair_counts_column() {
                    None => pairs,
                    Some(_) => pairs + self.kept_copies.beyond_pairs(&self.levels, t),
                }
            };
            return self.summary.copies.read(|| (0..self.levels.len()).map(level).sum());
        }
        let level = |t: usize| match self.levels[t].pair_counts_column() {
            None => self.known_live_pairs(t).unwrap_or_else(|| self.levels[t].live_pairs()),
            Some(_) => self.levels[t].pair_copies(),
        };
        (0..self.levels.len()).map(level).sum()
    }

    /// Keep the pair total of closed levels: `beside`, the live pairs of
    /// every level not in `levels`, plus those of `levels`, which hold no
    /// index twice.
    pub(crate) fn know_pairs_beside(&mut self, beside: usize, levels: &[VtreeIdx]) {
        debug_assert!(self.closed, "a pair total is kept on closed levels");
        let total = beside + levels.iter().map(|t| self.levels[t.idx()].live_pairs_closed()).sum::<usize>();
        *self.summary.pairs.0.get_mut() = total;
    }

    /// The live pairs of level `t`, as [`pair_count`](Self::pair_count)
    /// counts them: kept on the level once read while the levels are closed,
    /// and on an open level read off what is known of it
    /// ([`known_live_pairs`](Self::known_live_pairs)) before its nodes. A
    /// debug build counts them again.
    #[inline]
    pub(crate) fn live_pairs_at(&self, t: usize) -> usize {
        let level = &self.levels[t];
        let n = match self.closed {
            true => level.live_pairs_closed(),
            false => self.known_live_pairs(t).unwrap_or_else(|| level.live_pairs()),
        };
        debug_assert_eq!(n, level.live_pairs(), "level {t}: a known count other than its live pairs");
        n
    }

    /// Level `t`'s live pairs where they are known without a census
    /// ([`TddLevel::known_live_pairs`]), a count kept at the last close
    /// included while [`hold_counts`](Self::hold_counts) says it holds.
    #[inline]
    pub(crate) fn known_live_pairs(&self, t: usize) -> Option<usize> {
        self.levels[t].known_live_pairs(self.counts_hold)
    }

    pub(crate) fn is_canonical(&self, output: TddNodeId) -> bool {
        self.canonical_output == Some(output)
    }

    pub(crate) fn certify(&mut self, output: TddNodeId) {
        self.canonical_output = Some(output);
    }

    /// Drop the canonical certificate and the level counts, for a change
    /// made without a mutable access to the levels (a vtree rotated in place).
    pub(crate) fn forget(&mut self) {
        self.canonical_output = None;
        self.counts = None;
    }

    /// A mutable access: neither the certification nor the closed form is
    /// known to hold any more.
    fn touch(&mut self) {
        self.summary.forget_shape();
        self.forget();
        self.closed = false;
    }

    /// Whether every level is closed, and nothing has had mutable access to
    /// the levels since.
    pub(crate) fn is_closed(&self) -> bool { self.closed }

    /// Record whether the levels were closed when edits began that each mark
    /// the level they change ([`mark_changed`](Self::mark_changed)): if so,
    /// the count a level kept at that close holds until an edit marks it,
    /// and the close that ends the edits ([`close_marked`](Self::close_marked))
    /// closes the marked levels alone. Every close forgets it.
    pub(crate) fn hold_counts(&mut self, closed_before: bool) { self.counts_hold = closed_before; }

    /// Whether the counts kept at the last close hold ([`hold_counts`](Self::hold_counts)).
    pub(crate) fn counts_hold(&self) -> bool { self.counts_hold }

    /// Forget the pair total kept across marked edits, for edits that
    /// change some level's pairs without marking it, as a level made
    /// marginal or cleared.
    pub(crate) fn forget_pair_total(&mut self) { self.summary.pairs.forget(); }

    /// Record that an edit changed level `t`'s nodes or pairs, forgetting
    /// the live pairs the level keeps or was left
    /// ([`TddLevel::forget_held_pairs`]).
    ///
    /// Takes the level's live pairs out of the pair total kept across the
    /// edits, which then needs them kept on the level
    /// ([`TddLevel::kept_pairs`]) unless it was marked before.
    pub(crate) fn mark_changed(&mut self, t: VtreeIdx) {
        let total = self.summary.pairs.0.get_mut();
        if *total != usize::MAX {
            *total = match self.levels[t.idx()].kept_pairs() {
                Some(n) => total.checked_sub(n).unwrap_or(usize::MAX),
                None if self.changed.len() <= MARKS_SEARCHED && self.changed.contains(&t) => *total,
                None => usize::MAX,
            };
        }
        self.changed.push(t);
        self.levels[t.idx()].forget_held_pairs();
        self.kept_copies.forget(t.idx());
    }

    /// Forget the live pairs left on the levels for a close that will not
    /// come ([`TddLevel::forget_left_pairs`]), as when an operation that
    /// left them is refused before its close, and forget that the kept counts
    /// hold ([`hold_counts`](Self::hold_counts)). What is known of the levels'
    /// closed form stands: no level changes.
    pub(crate) fn forget_left_pairs(&mut self) {
        self.counts_hold = false;
        for level in &mut self.levels {
            level.forget_left_pairs();
        }
    }

    /// Swap level `t`'s stored nodes and pair arena with `level`'s, without
    /// the mutable access [`DerefMut`] records: for a conjunction that lends
    /// them to its output, and that consumes this storage or swaps them back
    /// before it is read again.
    pub(crate) fn swap_arenas(&mut self, t: usize, level: &mut TddLevel) {
        self.kept_copies.forget(t);
        let own = &mut self.levels[t];
        std::mem::swap(&mut own.nodes, &mut level.nodes);
        std::mem::swap(&mut own.pairs, &mut level.pairs);
    }

    /// Record that every level is closed again: the levels are back as they
    /// were when [`is_closed`](Self::is_closed) last held, as a rollback puts
    /// them back or a renumbering moves them.
    pub(crate) fn reinstate_closed(&mut self) {
        self.summary.forget();
        self.kept_copies.forget_all();
        self.now_closed();
    }

    /// Every level closed, so none marked changed and no count held.
    fn now_closed(&mut self) {
        self.closed = true;
        self.changed.clear();
        self.counts_hold = false;
    }

    /// Take what `from` knows of its levels' closed form and sizes, for a
    /// copy of them.
    pub(crate) fn copy_closed_from(&mut self, from: &LevelStorage) {
        self.summary.clone_from(&from.summary);
        self.kept_copies.forget_all();
        self.closed = from.closed;
        self.changed.clone_from(&from.changed);
    }

    /// Close every level ([`TddLevel::close`]). A close changes how a level
    /// holds its pairs, not the diagram, so a canonical diagram stays
    /// certified.
    pub(crate) fn close(&mut self) {
        self.summary.forget();
        self.kept_copies.forget_all();
        for level in &mut self.levels {
            level.close();
            level.close_held_pairs();
        }
        self.now_closed();
    }

    /// [`close`](Self::close) the levels in `changed` only, every other level
    /// being closed already.
    pub(crate) fn close_changed(&mut self, changed: &[VtreeIdx]) {
        self.summary.forget();
        for &t in changed {
            self.kept_copies.forget(t.idx());
            self.levels[t.idx()].close();
            self.levels[t.idx()].close_held_pairs();
        }
        self.now_closed();
    }

    /// [`close_changed`](Self::close_changed) the levels the edits marked
    /// changed, every other level being closed already, where the kept counts
    /// hold ([`hold_counts`](Self::hold_counts)); every level when the edits
    /// marked as many as there are levels, and [`close`](Self::close) where
    /// the counts do not hold. Every edit marked the level it changed,
    /// forgetting the live pairs the level kept, so the close keeps both a
    /// count kept and one left ([`TddLevel::settle_held_pairs`]).
    pub(crate) fn close_marked(&mut self) {
        if !self.counts_hold {
            return self.close();
        }
        let beside = *self.summary.pairs.0.get_mut();
        self.summary.forget();
        let Self { levels, changed, kept_copies, .. } = self;
        let all = changed.len() >= levels.len();
        if all {
            kept_copies.forget_all();
            for level in levels.iter_mut() {
                level.close();
                level.settle_held_pairs();
            }
        } else {
            for &t in changed.iter() {
                levels[t.idx()].close();
                levels[t.idx()].settle_held_pairs();
            }
        }
        self.closed = true;
        if beside != usize::MAX && !all {
            let mut changed = std::mem::take(&mut self.changed);
            changed.sort_unstable();
            changed.dedup();
            self.know_pairs_beside(beside, &changed);
            self.changed = changed;
        }
        self.now_closed();
    }

    pub(crate) fn into_vec(self) -> Vec<TddLevel> { self.levels }

    /// What is known of the levels besides the levels themselves, for a
    /// caller that moves levels out and back through mutable accesses,
    /// which forget it, and puts every one back as it was
    /// ([`reinstate_known`](Self::reinstate_known)).
    pub(crate) fn known(&self) -> Known {
        Known {
            canonical_output: self.canonical_output,
            closed: self.closed,
            changed: self.changed.clone(),
            counts: self.counts.clone(),
        }
    }

    /// Take back what [`known`](Self::known) read, the levels being exactly
    /// as they were then.
    pub(crate) fn reinstate_known(&mut self, known: Known) {
        self.summary.forget();
        self.kept_copies.forget_all();
        let Known { canonical_output, closed, changed, counts } = known;
        (self.canonical_output, self.closed, self.changed, self.counts) = (canonical_output, closed, changed, counts);
    }

    /// The model counts of the levels as they are, when kept.
    pub(crate) fn counts(&self) -> Option<&LevelCounts> { self.counts.as_deref() }

    /// Keep `counts`, which must be the model counts of these levels as
    /// they are: every column a kept one's level's node counts, in node order.
    pub(crate) fn keep_counts(&mut self, counts: LevelCounts) { self.counts = Some(Box::new(counts)); }
}

/// The marks [`LevelStorage::mark_changed`] searches for a level marked
/// before; past them a repeated mark forgets the pair total.
const MARKS_SEARCHED: usize = 32;

impl From<Vec<TddLevel>> for LevelStorage {
    fn from(levels: Vec<TddLevel>) -> Self { Self { levels, ..Self::default() } }
}

impl Deref for LevelStorage {
    type Target = Vec<TddLevel>;
    fn deref(&self) -> &Self::Target { &self.levels }
}

impl DerefMut for LevelStorage {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.touch();
        &mut self.levels
    }
}

impl<'a> IntoIterator for &'a LevelStorage {
    type Item = &'a TddLevel;
    type IntoIter = std::slice::Iter<'a, TddLevel>;
    fn into_iter(self) -> Self::IntoIter { self.levels.iter() }
}

impl<'a> IntoIterator for &'a mut LevelStorage {
    type Item = &'a mut TddLevel;
    type IntoIter = std::slice::IterMut<'a, TddLevel>;
    fn into_iter(self) -> Self::IntoIter {
        self.touch();
        self.levels.iter_mut()
    }
}


/// What [`LevelStorage::known`] reads: the canonical certificate, the
/// closed form with the levels changed since, and the level counts.
pub(crate) struct Known {
    canonical_output: Option<TddNodeId>,
    closed: bool,
    changed: Vec<VtreeIdx>,
    counts: Option<Box<LevelCounts>>,
}

/// The model counts of a diagram's internal structural levels: column `t`,
/// where kept, holds at slot `i` the model count of node `i` of level `t`
/// over the variables under `t`.
///
/// Metadata beside the levels, computed by one fold
/// ([`Tdd::attach_level_counts`](crate::Tdd::attach_level_counts)),
/// so that a count can read a level's column instead of folding the subtree
/// under it again. Columns are shared, so the copies of a diagram hold one
/// column each.
#[derive(Clone, Default)]
pub(crate) struct LevelCounts {
    columns: Vec<Option<Arc<CountVec>>>,
}

impl std::fmt::Debug for LevelCounts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kept = self.columns.iter().filter(|c| c.is_some()).count();
        f.debug_struct("LevelCounts").field("levels", &self.columns.len()).field("kept", &kept).finish()
    }
}

impl LevelCounts {
    /// No column kept, over a vtree of `num_nodes` nodes.
    pub(crate) fn none(eng: &crate::Engine, num_nodes: usize) -> Result<Self, crate::OperationError> {
        let mut columns = Vec::new();
        eng.limits().try_resize(&mut columns, num_nodes, None)?;
        Ok(Self { columns })
    }

    /// The columns given, one per vtree node.
    pub(crate) fn from_columns(columns: Vec<Option<Arc<CountVec>>>) -> Self {
        Self { columns }
    }

    /// Level `t`'s column, when kept.
    pub(crate) fn column(&self, t: VtreeIdx) -> Option<&Arc<CountVec>> {
        self.columns.get(t.idx()).and_then(Option::as_ref)
    }

    /// Keep `column` as level `t`'s.
    pub(crate) fn set(&mut self, t: VtreeIdx, column: Arc<CountVec>) {
        self.columns[t.idx()] = Some(column);
    }

    /// Whether any column is kept.
    pub(crate) fn any(&self) -> bool {
        self.columns.iter().any(Option::is_some)
    }
}

/// The reduction pass a worklist belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Pass {
    /// Inner-node twin contraction (`contract_all_twins`).
    Contract,
    /// Leaf-side twin contraction (`contract_leaf_twins`).
    LeafContract,
    /// The content-twin fixpoint (`Reduction::content_twins`). Read only
    /// inside that pass, which clears it on entry so a round starts from a
    /// known set rather than from whatever ran before.
    ContentTwin,
}

impl Pass {
    /// Every pass, for the writes that tell all three about one event.
    const ALL: [Pass; 3] = [Pass::Contract, Pass::LeafContract, Pass::ContentTwin];
}

/// The passes an assembly seeds: the content-twin fixpoint drives its own
/// rounds from inside itself and takes nothing from an assembly.
const SEEDED: [Pass; 2] = [Pass::Contract, Pass::LeafContract];

/// The room `pass`'s list is given for an assembly that rebuilt `rebuilt`
/// levels and the reduction after it: a seed of each rebuilt level on a
/// seeded pass's list, and on every list the prune's invalidation of each,
/// which is all it adds when it compacts rebuilt levels only. A list with
/// that room takes the seeds and the prune's pushes without growing.
fn room(pass: Pass, rebuilt: usize) -> usize {
    if SEEDED.contains(&pass) { rebuilt.saturating_mul(2) } else { rebuilt }
}

/// One worklist per reduction pass: the vtree levels that pass still has to
/// revisit. Not serialized, and never part of the function the diagram
/// denotes.
///
/// A list may hold duplicates and stale entries; every consumer filters at
/// drain time. What it may not do is *omit* a level whose references changed,
/// which is the invariant [`Tdd::invalidate`] exists to keep.
#[derive(Clone, Debug, Default)]
pub(crate) struct Dirty {
    /// Indexed by `Pass`; see [`Dirty::list`].
    lists: [Vec<u32>; 3],
    /// The levels that may hold a node no node of their parent level names,
    /// reachable or not; every other level's nodes are each named by some
    /// node of its parent level (invariant 17). `None` when that is not known, which is
    /// what every diagram starts as and what any edit makes it, unless the
    /// edit hands the levels back ([`take_loose`](Self::take_loose)). A
    /// prune leaves none, and it walks only as much as these levels need.
    loose: Option<Box<LooseLevels>>,
    /// Two bits for each level, for what held of it when no push has named
    /// it since: [`FUSED`], a pair fusion ran to the end there, so no node
    /// holds two pairs that pair fusion would fuse; [`DECLINED`], the
    /// reduction declined to start the level's count column
    /// ([`Tdd::collect_unrecorded_pair_counts`]). Unknown, as every diagram
    /// starts, is no bit set. A boxed slice, not a `Vec`: `Tdd` holds this
    /// struct and is moved by value on every operation, and a capacity word
    /// would grow each move.
    records: Box<[u64]>,
}

/// The loose levels ([`Dirty::loose`]), a bit a level, with what each holds
/// where counted ([`Engine::unnamed_nodes`](crate::Engine::unnamed_nodes)).
/// A count holds while neither the level's nodes nor its parent level's
/// pairs change: an edit that changes either lists the level again, which
/// forgets it.
#[derive(Clone, Default)]
pub(crate) struct LooseLevels {
    /// A bit for each level listed; a level past the end is not.
    bits: Vec<u64>,
    /// The levels listed.
    len: usize,
    /// Per level, what it holds where counted; a level past the end is not.
    unnamed: Vec<Option<crate::reduce::Unnamed>>,
}

/// The levels with their counts, whatever room the bits hold.
impl std::fmt::Debug for LooseLevels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.entries()).finish()
    }
}

impl LooseLevels {
    /// `levels`, uncounted.
    pub(crate) fn of(levels: impl IntoIterator<Item = u32>) -> Self {
        let mut out = Self::default();
        for t in levels {
            out.insert(t);
        }
        out
    }

    /// No level, with room for the levels of a vtree of `nodes` nodes.
    pub(crate) fn over(nodes: usize) -> Self {
        Self { bits: vec![0; nodes.div_ceil(64)], ..Self::default() }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The levels, ascending.
    pub(crate) fn levels(&self) -> impl Iterator<Item = u32> + '_ {
        self.bits.iter().enumerate().flat_map(|(w, &word)| {
            let mut bits = word;
            std::iter::from_fn(move || {
                (bits != 0).then(|| {
                    let t = w as u32 * 64 + bits.trailing_zeros();
                    bits &= bits - 1;
                    t
                })
            })
        })
    }

    /// The levels as a list, ascending, under the operation's allocation
    /// budget.
    pub(crate) fn to_vec_on(&self, lim: &crate::limits::Limits) -> Result<Vec<u32>, crate::OperationError> {
        let mut out = Vec::new();
        lim.reserve_exact(&mut out, self.len)?;
        out.extend(self.levels());
        Ok(out)
    }

    /// Each level with what it holds where counted.
    pub(crate) fn entries(&self) -> impl Iterator<Item = (u32, Option<crate::reduce::Unnamed>)> + '_ {
        self.levels().map(|t| (t, self.unnamed.get(t as usize).copied().flatten()))
    }

    /// Whether every level is counted.
    pub(crate) fn all_counted(&self) -> bool {
        self.entries().all(|(_, unnamed)| unnamed.is_some())
    }

    #[inline]
    pub(crate) fn contains(&self, level: u32) -> bool {
        self.bits.get(level as usize / 64).is_some_and(|&word| word >> (level % 64) & 1 == 1)
    }

    /// What `level` holds, if listed and counted.
    #[inline]
    pub(crate) fn unnamed(&self, level: u32) -> Option<crate::reduce::Unnamed> {
        self.unnamed.get(level as usize).copied().flatten()
    }

    /// List `level`, uncounted.
    #[inline]
    pub(crate) fn insert(&mut self, level: u32) {
        let w = level as usize / 64;
        if w >= self.bits.len() {
            self.bits.resize(w + 1, 0);
        }
        let bit = 1 << (level % 64);
        self.len += usize::from(self.bits[w] & bit == 0);
        self.bits[w] |= bit;
        if let Some(held) = self.unnamed.get_mut(level as usize) {
            *held = None;
        }
    }

    /// List `level` with what it holds, `None` for not counted.
    pub(crate) fn insert_counted(&mut self, level: u32, unnamed: Option<crate::reduce::Unnamed>) {
        self.insert(level);
        if unnamed.is_some() {
            if self.unnamed.len() <= level as usize {
                self.unnamed.resize(level as usize + 1, None);
            }
            self.unnamed[level as usize] = unnamed;
        }
    }

    /// List no level.
    pub(crate) fn clear(&mut self) {
        self.bits.fill(0);
        self.len = 0;
        self.unnamed.clear();
    }

    pub(crate) fn remove(&mut self, level: u32) {
        if self.contains(level) {
            self.bits[level as usize / 64] &= !(1 << (level % 64));
            self.len -= 1;
            if let Some(held) = self.unnamed.get_mut(level as usize) {
                *held = None;
            }
        }
    }

    /// Forget every count.
    pub(crate) fn forget_counts(&mut self) {
        self.unnamed.clear();
    }

    /// Whether a level may be counted.
    #[inline]
    pub(crate) fn has_counts(&self) -> bool {
        !self.unnamed.is_empty()
    }

    /// Forget what `level` holds, keeping it listed if it is.
    #[inline]
    pub(crate) fn forget_count(&mut self, level: u32) {
        if let Some(held) = self.unnamed.get_mut(level as usize) {
            *held = None;
        }
    }

    /// A copy under the operation's allocation budget.
    fn clone_on(&self, lim: &crate::limits::Limits) -> Result<Self, crate::OperationError> {
        Ok(Self { bits: lim.try_to_vec(&self.bits)?, len: self.len, unnamed: lim.try_to_vec(&self.unnamed)? })
    }
}

impl Dirty {
    /// One pass's list.
    #[inline]
    fn list(&mut self, pass: Pass) -> &mut Vec<u32> {
        &mut self.lists[pass as usize]
    }

    /// Tell every pass that `level` needs revisiting, charged to `eng` when
    /// there is one.
    #[inline]
    fn push_all(
        &mut self,
        level: u32,
        eng: Option<&crate::Engine>,
    ) -> Result<(), crate::OperationError> {
        self.forget_loose();
        self.forget_fused(level);
        for pass in Pass::ALL {
            match eng {
                Some(eng) => eng.limits().try_push(self.list(pass), level)?,
                None => self.list(pass).push(level),
            }
        }
        Ok(())
    }

    /// Take `pass`'s list, leaving it empty. The caller owns what it took: a
    /// sweep cut short hands back what it did not reach with
    /// [`restore`](Self::restore) or [`requeue`](Self::requeue).
    #[inline]
    pub(crate) fn take(&mut self, pass: Pass) -> Vec<u32> {
        std::mem::take(self.list(pass))
    }

    /// Put a whole taken list back, for a sweep that failed before it consumed
    /// any of it.
    #[inline]
    pub(crate) fn restore(&mut self, pass: Pass, list: Vec<u32>) {
        *self.list(pass) = list;
    }

    /// Add levels to `pass`'s list.
    ///
    /// Not an invalidation: for a sweep unwound mid-flight these levels were
    /// already owed a check and this hands the obligation back, and for the
    /// content-twin fixpoint's own seeding a pass it just ran reported what it
    /// changed. Either way no new obligation is created, which is why this
    /// does not go through [`Tdd::invalidate`].
    #[inline]
    pub(crate) fn requeue(&mut self, pass: Pass, levels: impl IntoIterator<Item = u32>) {
        self.list(pass).extend(levels);
    }

    /// Room on the inner pass's list for [`leaf_owes_inner`](Self::leaf_owes_inner).
    pub(crate) fn reserve_leaf_owes_inner(&mut self, eng: &crate::Engine) -> Result<(), crate::OperationError> {
        match self.lists[Pass::LeafContract as usize].len() {
            0 => Ok(()),
            leaf => eng.limits().reserve_exact(self.list(Pass::Contract), leaf),
        }
    }

    /// Owe the inner pass at every level `at` picks of those the leaf pass
    /// is owed at.
    pub(crate) fn leaf_owes_inner(&mut self, at: impl Fn(u32) -> bool) {
        let [inner, leaf, _] = &mut self.lists;
        inner.extend(leaf.iter().copied().filter(|&t| at(t)));
    }

    /// Room in every list for `n` more levels, for a rewrite about to
    /// invalidate up to `n` levels one at a time, which then grows each list
    /// once at most. Untracked, as [`Tdd::invalidate`]'s pushes are.
    #[inline]
    pub(crate) fn reserve_all(&mut self, n: usize) {
        for list in &mut self.lists {
            list.reserve(n);
        }
    }

    /// Empty `pass`'s list. The content-twin fixpoint drives its own rounds
    /// through its list, so it starts each round from a known set rather than
    /// from whatever ran before it.
    #[inline]
    pub(crate) fn clear(&mut self, pass: Pass) {
        self.list(pass).clear();
    }

    /// Empty every pass's list, for a diagram certified at its reduction
    /// fixpoint.
    #[inline]
    pub(crate) fn clear_lists(&mut self) {
        for pass in Pass::ALL {
            self.clear(pass);
        }
    }

    /// True when no pass has work left: a whole-diagram
    /// [`minimize`](Tdd::minimize) ended, and nothing was edited since.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.lists.iter().all(Vec::is_empty)
    }

    /// Put `carried` — the lists a probe took before it ran — back underneath
    /// whatever the probe itself recorded, keeping both.
    ///
    /// The accept path of a rotation trial needs this rather than a clear. The
    /// lists are maintained incrementally and never rebuilt, so a level
    /// dropped here keeps its stale contexts until something re-dirties it,
    /// and the invariant that an absent level is at its fixpoint stops
    /// holding.
    #[inline]
    pub(crate) fn merge_under(&mut self, mut carried: Dirty) {
        for pass in Pass::ALL {
            carried.list(pass).append(self.list(pass));
        }
        carried.loose = match (carried.loose.take(), self.loose.take()) {
            (Some(mut under), Some(over)) => {
                for t in over.levels() {
                    under.insert(t);
                }
                // The levels below and above were edited apart.
                under.forget_counts();
                Some(under)
            }
            _ => None,
        };
        // The levels below and above were edited apart; neither side's
        // fusions are known to hold of the levels the two leave together.
        carried.records.fill(0);
        *self = carried;
    }

    /// [`merge_under`](Self::merge_under) for `carried` taken from this
    /// diagram before an edit that rebuilt `rebuilt` and pushed every other
    /// level whose pairs it changed: `carried`'s fusion records stand at the
    /// levels the edit neither rebuilt nor pushed, beside the edit's own.
    pub(crate) fn merge_under_kept(&mut self, mut carried: Dirty, rebuilt: &[VtreeIdx]) {
        let mut fused = carried.take_fused();
        for t in self.lists.iter().flatten().copied().chain(rebuilt.iter().map(|t| t.0)) {
            Self::clear_records(&mut fused, t);
        }
        let own = std::mem::take(&mut self.records);
        self.merge_under(carried);
        self.restore_fused(fused, &[]);
        self.restore_fused(own, &[]);
    }

    /// `under`'s lists with `over`'s after them, each allocated once, with
    /// the [`room`] an assembly that rebuilt `rebuilt` levels and the
    /// reduction after it take: the lists a copy of `over` holds once a copy
    /// of `under` is merged under it with [`merge_under`](Self::merge_under).
    /// The loose levels are left unknown, as seeding an assembly leaves them.
    pub(crate) fn stacked(under: &Dirty, over: &Dirty, rebuilt: usize) -> Dirty {
        let mut out = Dirty::default();
        for pass in Pass::ALL {
            let (under, over) = (&under.lists[pass as usize], &over.lists[pass as usize]);
            let list = out.list(pass);
            list.reserve_exact(under.len() + over.len() + room(pass, rebuilt));
            list.extend_from_slice(under);
            list.extend_from_slice(over);
        }
        out
    }

    /// [`stacked`](Self::stacked) reusing the lists of an `over` the caller
    /// gives up, `under`'s appended: a list denotes a set, so its order is
    /// immaterial.
    pub(crate) fn stacked_onto(mut over: Dirty, under: &Dirty, rebuilt: usize) -> Dirty {
        let mut out = Dirty::default();
        for pass in Pass::ALL {
            let mut list = std::mem::take(over.list(pass));
            let under = &under.lists[pass as usize];
            list.reserve(under.len() + room(pass, rebuilt));
            list.extend_from_slice(under);
            *out.list(pass) = list;
        }
        out
    }

    /// Copy pending work under the operation's allocation budget.
    pub(crate) fn clone_on(&self, eng: &crate::Engine) -> Result<Self, crate::OperationError> {
        fn copy_slice<T: Copy>(
            eng: &crate::Engine,
            to: &mut Vec<T>,
            from: &[T],
        ) -> Result<(), crate::OperationError> {
            eng.limits().reserve_exact(to, from.len())?;
            to.extend_from_slice(from);
            Ok(())
        }
        let mut out = Self::default();
        for pass in Pass::ALL {
            copy_slice(eng, out.list(pass), &self.lists[pass as usize])?;
        }
        if let Some(from) = &self.loose {
            out.loose = Some(Box::new(from.clone_on(eng.limits())?));
        }
        let mut records = Vec::new();
        copy_slice(eng, &mut records, &self.records)?;
        out.records = records.into_boxed_slice();
        Ok(out)
    }

    /// The lists and records [`remap_keeping`](Self::remap_keeping) leaves,
    /// in new lists of their exact length, the inner pass's with room for
    /// [`leaf_owes_inner`](Self::leaf_owes_inner) where `owing`; the loose
    /// levels unknown.
    pub(crate) fn remapped_on(
        &self,
        eng: &crate::Engine,
        map: &[VtreeIdx],
        owing: bool,
        keeps: impl Fn(usize) -> bool,
    ) -> Result<Self, crate::OperationError> {
        let mut out = Self { records: remap_records(&self.records, map, keeps).into_boxed_slice(), ..Self::default() };
        let owed = if owing { self.lists[Pass::LeafContract as usize].len() } else { 0 };
        for pass in Pass::ALL {
            let from = &self.lists[pass as usize];
            let room = if pass == Pass::Contract { owed } else { 0 };
            if from.len() + room > 0 {
                let to = out.list(pass);
                eng.limits().reserve_exact(to, from.len() + room)?;
                to.extend(from.iter().map(|&t| map[t as usize].0));
            }
        }
        Ok(out)
    }

    /// Rename every entry through `map`, old level index to new, for levels
    /// moved to other indices of another vtree.
    pub(crate) fn remap(&mut self, map: &[VtreeIdx]) {
        self.remap_keeping(map, |_| false);
    }

    /// [`remap`](Self::remap), moving the fusion record of each level
    /// `keeps` names to its new index; every other record is dropped.
    pub(crate) fn remap_keeping(&mut self, map: &[VtreeIdx], keeps: impl Fn(usize) -> bool) {
        for list in self.lists.iter_mut() {
            for entry in list.iter_mut() {
                *entry = map[*entry as usize].0;
            }
        }
        if let Some(loose) = self.loose.take() {
            self.loose = Some(Box::new(LooseLevels::of(loose.levels().map(|t| map[t as usize].0))));
        }
        self.records = remap_records(&self.records, map, keeps).into_boxed_slice();
    }

    /// Drop the leaves from the pass lists, where a remap that sends a
    /// dropped level to the leaf at its chain's end put them: a pass reads an
    /// internal level's children.
    pub(crate) fn drop_leaves(&mut self, vtree: &crate::vtree::Vtree) {
        for list in &mut self.lists {
            list.retain(|&t| !vtree.node(crate::vtree::VtreeIdx(t)).is_leaf());
        }
    }

    /// Bound every list: entries are level indices, so a list longer than `n`
    /// holds duplicates, and a chain of applies or in-place edits that never
    /// drains one would otherwise grow it without bound. Dedup keeps the set
    /// the list denotes. It fires above `2n` and leaves at most `n`, so at
    /// most once per `n` pushes; fired above `n`, a list that already named
    /// nearly every level was sorted again on nearly every push, as the
    /// levels a run of clause conjunctions rebuilds between two reductions.
    pub(crate) fn dedup_above(&mut self, n: usize) {
        for list in self.lists.iter_mut() {
            if list.len() > 2 * n {
                list.sort_unstable();
                list.dedup();
            }
        }
    }

    /// The levels that may hold a node their parent level does not name,
    /// with what each holds where counted, if known.
    #[inline]
    pub(crate) fn loose(&self) -> Option<&LooseLevels> {
        self.loose.as_deref()
    }

    /// The loose levels to count, if known.
    #[inline]
    pub(crate) fn loose_levels_mut(&mut self) -> Option<&mut LooseLevels> {
        self.loose.as_deref_mut()
    }

    /// Whether `level` may hold a node its parent level does not name: listed
    /// loose, or the loose levels are not known.
    #[inline]
    pub(crate) fn may_be_loose(&self, level: u32) -> bool {
        self.loose.as_ref().is_none_or(|loose| loose.contains(level))
    }

    /// Record which levels may hold a node their parent level does not name:
    /// `None` for not known, and no level once nothing is unreachable. A level
    /// listed twice is listed once.
    #[inline]
    pub(crate) fn set_loose(&mut self, levels: Option<Vec<u32>>) {
        let Some(levels) = levels else {
            self.loose = None;
            return;
        };
        let mut loose = self.loose.take().unwrap_or_default();
        loose.clear();
        for t in levels {
            loose.insert(t);
        }
        self.loose = Some(loose);
    }

    /// [`set_loose`](Self::set_loose) for loose levels kept as
    /// [`take_loose`](Self::take_loose) took them, their counts included.
    #[inline]
    pub(crate) fn restore_loose(&mut self, loose: Option<Box<LooseLevels>>) {
        self.loose = loose;
    }

    fn forget_loose(&mut self) {
        self.loose = None;
    }

    /// Take the loose levels, leaving them unknown: for an edit that knows
    /// the levels it leaves loose, which puts them back with
    /// [`restore_loose`](Self::restore_loose) or
    /// [`set_loose`](Self::set_loose) after its invalidations.
    #[inline]
    pub(crate) fn take_loose(&mut self) -> Option<Box<LooseLevels>> {
        self.loose.take()
    }

    /// List `level` loose where the loose levels are known, its count
    /// forgotten: an edit dropped nodes of its parent level, whose pairs may
    /// have named the only reference to one of its nodes.
    pub(crate) fn add_loose(&mut self, level: u32) {
        if let Some(loose) = &mut self.loose {
            loose.insert(level);
        }
    }

    /// Take `level` off the loose levels: its parent level names every node
    /// of it.
    pub(crate) fn unlist_loose(&mut self, level: u32) {
        if let Some(loose) = &mut self.loose {
            loose.remove(level);
        }
    }

    /// Whether a pair fusion at `level` ran to the end and no push has named
    /// `level` since.
    #[inline]
    pub(crate) fn is_fused(&self, level: u32) -> bool {
        self.has(level, FUSED)
    }

    /// Whether the reduction declined to start `level`'s count column and no
    /// push has named `level` since.
    #[inline]
    pub(crate) fn is_declined(&self, level: u32) -> bool {
        self.has(level, DECLINED)
    }

    #[inline]
    fn has(&self, level: u32, bit: u64) -> bool {
        let (word, mask) = record_at(level, bit);
        self.records.get(word).is_some_and(|w| w & mask != 0)
    }

    /// The records, taken: for an assembly to hand back to the levels it
    /// carries as they were ([`restore_fused`](Self::restore_fused)).
    pub(crate) fn take_fused(&mut self) -> Box<[u64]> {
        std::mem::take(&mut self.records)
    }

    /// Add the records `fused` taken from the diagram this one was assembled
    /// from ([`take_fused`](Self::take_fused)) but at `rebuilt`: every other
    /// level is that diagram's as it left it.
    pub(crate) fn restore_fused(&mut self, mut fused: Box<[u64]>, rebuilt: &[VtreeIdx]) {
        for t in rebuilt {
            Self::clear_records(&mut fused, t.0);
        }
        if self.records.len() > fused.len() {
            std::mem::swap(&mut self.records, &mut fused);
        }
        for (word, own) in fused.iter_mut().zip(&self.records) {
            *word |= own;
        }
        self.records = fused;
    }

    /// Record that a pair fusion at `level` ran to the end, leaving no node
    /// there two pairs to fuse. Recorded only where the room for its bit is
    /// granted: what is not recorded is fused again, never wrongly skipped.
    pub(crate) fn set_fused(&mut self, eng: &crate::Engine, level: u32) {
        self.set(eng, level, FUSED);
    }

    /// Record that the reduction declined to start `level`'s count column,
    /// where the room for its bit is granted.
    pub(crate) fn set_declined(&mut self, eng: &crate::Engine, level: u32) {
        self.set(eng, level, DECLINED);
    }

    fn set(&mut self, eng: &crate::Engine, level: u32, bit: u64) {
        let (word, mask) = record_at(level, bit);
        if word >= self.records.len() {
            let mut grown = std::mem::take(&mut self.records).into_vec();
            let granted = eng.limits().try_resize(&mut grown, word + 1, 0).is_ok();
            self.records = grown.into_boxed_slice();
            if !granted {
                return;
            }
        }
        self.records[word] |= mask;
    }

    /// Set `level`'s fusion record again, after a push that dropped it, for
    /// an edit that keeps it: the bit's word is there already.
    #[inline]
    pub(crate) fn keep_fused(&mut self, level: u32) {
        let (word, mask) = record_at(level, FUSED);
        self.records[word] |= mask;
    }

    #[inline]
    fn clear_records(records: &mut [u64], level: u32) {
        let (word, mask) = record_at(level, FUSED | DECLINED);
        if let Some(w) = records.get_mut(word) {
            *w &= !mask;
        }
    }

    /// Drop `level`'s records, for an edit of its pair lists that pushes
    /// no level, as a rotation's inner level.
    #[inline]
    pub(crate) fn forget_fused(&mut self, level: u32) {
        Self::clear_records(&mut self.records, level);
    }

    /// The worklists an assembled diagram starts with: these lists, carried
    /// over from the diagram it was rebuilt from, plus the levels the
    /// assembly `rebuilt` for the contraction passes, deduplicated once they
    /// outgrow the vtree.
    ///
    /// `eng` charges the seeding to a budget and polls for cancellation as it
    /// goes; `None` is the untracked assembly, which grows through `Vec` and
    /// cannot fail.
    pub(crate) fn seeded(
        mut self,
        vtree: &crate::vtree::Vtree,
        rebuilt: impl Iterator<Item = VtreeIdx>,
        eng: Option<&crate::Engine>,
    ) -> Result<Self, crate::OperationError> {
        // Which levels an assembly left loose is its own to say (`set_loose`),
        // except on a vtree with no level below the root.
        self.loose = (vtree.num_nodes() <= 1).then(Box::default);
        self.records.fill(0);
        self.seed_rebuilt(rebuilt, eng)?;
        self.dedup_above(vtree.num_nodes());
        Ok(self)
    }

    /// Push each of `rebuilt` onto the contraction passes' lists.
    fn seed_rebuilt(
        &mut self,
        rebuilt: impl Iterator<Item = VtreeIdx>,
        eng: Option<&crate::Engine>,
    ) -> Result<(), crate::OperationError> {
        let Some(eng) = eng else {
            // Exactly: the doubled room the tracked path takes costs the
            // allocations after an untracked finish more than it saves.
            for pass in SEEDED {
                self.list(pass).reserve_exact(rebuilt.size_hint().0);
            }
            for t in rebuilt {
                for pass in SEEDED {
                    self.list(pass).push(t.0);
                }
            }
            return Ok(());
        };
        let lim = eng.limits();
        let mut gate = lim.gate();
        // Room for the reduction after the assembly too, so that its prune's
        // invalidations do not grow the lists again.
        let minimum = rebuilt.size_hint().0;
        for pass in SEEDED {
            let list = self.list(pass);
            let want = room(pass, minimum);
            if want > list.capacity() - list.len() {
                lim.reserve(list, want)?;
            }
        }
        for t in rebuilt {
            gate.poll(1)?;
            for pass in SEEDED {
                lim.try_push(self.list(pass), t.0)?;
            }
        }
        gate.flush()
    }
}

/// A level's record ([`Dirty::records`]) that a pair fusion ran to the end.
const FUSED: u64 = 1;
/// A level's record that the reduction declined its count column.
const DECLINED: u64 = 2;

/// The word of [`Dirty::records`] that holds `level`'s records, and `bits`
/// of them as a mask in it.
#[inline]
fn record_at(level: u32, bits: u64) -> (usize, u64) {
    let at = 2 * level as usize;
    (at / 64, bits << (at % 64))
}

/// The records of `records` at the levels `keeps` names, each moved to its
/// level's index under `map`.
fn remap_records(records: &[u64], map: &[VtreeIdx], keeps: impl Fn(usize) -> bool) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    for (w, &word) in records.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let at = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let t = at / 2;
            if t < map.len() && keeps(t) {
                let (to, mask) = record_at(map[t].0, 1 << (at % 2));
                if to >= out.len() {
                    out.resize(to + 1, 0);
                }
                out[to] |= mask;
            }
        }
    }
    out
}

impl Tdd {
    /// Take everything this diagram still owes the reduction passes, leaving
    /// it owing nothing. For an operation that rebuilds a diagram from this
    /// one and must carry the obligation into the result.
    #[inline]
    pub(crate) fn take_worklists(&mut self) -> Dirty {
        std::mem::take(&mut self.dirty)
    }

    /// Record that `level`'s pair lists changed — its references, their
    /// lengths or their order, or the marginal values behind them.
    ///
    /// Every in-place rewrite calls this for each level it touched, the way an
    /// apply seeds the levels it rebuilt. A rewrite that stays silent about a
    /// level it changed leaves the diagram non-canonical.
    ///
    /// Re-recording a level already on a worklist is fine: `contract_all_twins`
    /// holds each pending parent once, and leaf contraction re-checks anyway.
    #[inline]
    pub(crate) fn invalidate(&mut self, level: VtreeIdx) {
        self.invalidate_with(level, None).expect("an untracked push cannot be refused");
    }

    /// [`invalidate`](Self::invalidate) for a level whose nodes gained no
    /// pair and no repeated reference: it lost nodes or pairs, and a node's
    /// references into a child are renamed one to one, as a prune leaves it,
    /// or a twin merge at a child that drops each pair naming a merged
    /// member. Its children's contexts changed, but its fusion record
    /// ([`Dirty::is_fused`]) stands.
    #[inline]
    pub(crate) fn invalidate_shrunk(&mut self, level: VtreeIdx) {
        let fused = self.dirty.is_fused(level.0);
        self.invalidate(level);
        if fused {
            self.dirty.keep_fused(level.0);
        }
    }

    /// [`invalidate`](Self::invalidate) under the engine's limits; the caller
    /// discards the diagram if a worklist push fails.
    pub(crate) fn try_invalidate(&mut self, eng: &crate::Engine, level: VtreeIdx) -> Result<(), crate::OperationError> {
        self.invalidate_with(level, Some(eng))
    }

    /// Map a change to its reduction obligations, charged to `eng` when there
    /// is one.
    ///
    /// The lists are deduplicated once they hold more entries than the vtree
    /// has levels, so a run of edits with no reduction in between keeps them
    /// bounded.
    #[inline]
    fn invalidate_with(&mut self, level: VtreeIdx, eng: Option<&crate::Engine>) -> Result<(), crate::OperationError> {
        self.dirty.push_all(level.0, eng)?;
        self.dirty.dedup_above(self.vtree.num_nodes());
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests/worklists.rs"]
mod tests;
