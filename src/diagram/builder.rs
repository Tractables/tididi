//! Assemble a diagram level by level with [`TddBuilder`].

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHasher};

use crate::Engine;
use crate::limits::{Limits, OperationError};
use crate::vtree::{Vtree, VtreeIdx, VtreeNode, REGION_VAR};

use super::build_error::TddBuildError;
use super::level::{StoredPairs, TddLevel};
use super::pool::{return_levels, try_take_levels};
use super::primitives::{ChildPair, EncodedChildRef, NodeIdx, TddNodeId};
use super::tdd::Tdd;
use super::weights::Weights;
use super::{ChildDecoder, ChildRef, ValueRef, LEAF_WIDTH, ONE_LEAF_IDX};

/// Hash-cons tables for one level.
///
/// Single-pair nodes, the majority, are keyed by a packed `u64` rather than
/// by the pair list. Nodes with more pairs are keyed by a hash of the list,
/// and a hit is checked against the level, which holds the lists.
#[derive(Default)]
struct InternTable {
    /// Single-pair nodes, keyed by `(left, right)` packed into a `u64`.
    single: FxHashMap<u64, NodeIdx>,
    /// Nodes with two or more pairs: the first under each hash of a list.
    multi: FxHashMap<u64, NodeIdx>,
    /// The other nodes whose lists share a hash with an earlier node's.
    collided: FxHashMap<u64, Vec<NodeIdx>>,
}

/// The hash a pair list of two or more pairs is kept under.
fn list_hash(pairs: &[ChildPair]) -> u64 {
    let mut h = FxHasher::default();
    pairs.hash(&mut h);
    h.finish()
}

impl InternTable {
    /// The first node of `level` indexed under this pair list.
    fn get(&self, level: &TddLevel, pairs: &[ChildPair]) -> Option<NodeIdx> {
        if let [pair] = pairs {
            return self.single.get(&pair.key()).copied();
        }
        let hash = list_hash(pairs);
        let first = *self.multi.get(&hash)?;
        let holds = |n: NodeIdx| level.pairs_iter_of_idx(n.idx()).eq(pairs.iter().copied());
        if holds(first) {
            return Some(first);
        }
        self.collided.get(&hash)?.iter().copied().find(|&n| holds(n))
    }

    /// Index node `index` of `level`, whose pairs are `pairs`, without
    /// replacing an earlier occurrence of its pair list, charging the
    /// table's growth to `lim`.
    fn insert_on(
        &mut self,
        lim: &Limits,
        level: &TddLevel,
        pairs: &[ChildPair],
        index: NodeIdx,
    ) -> Result<(), OperationError> {
        if let [pair] = pairs {
            lim.reserve_map(&mut self.single, 1)?;
            self.single.entry(pair.key()).or_insert(index);
            return Ok(());
        }
        let hash = list_hash(pairs);
        let holds = |n: NodeIdx| level.pairs_iter_of_idx(n.idx()).eq(pairs.iter().copied());
        match self.multi.get(&hash) {
            None => {
                lim.reserve_map(&mut self.multi, 1)?;
                self.multi.insert(hash, index);
            }
            Some(&first) if first == index || holds(first) => {}
            Some(_) => {
                let others = self.collided.get(&hash).map_or(&[][..], Vec::as_slice);
                if !others.iter().any(|&n| n == index || holds(n)) {
                    lim.reserve_map(&mut self.collided, 1)?;
                    self.collided.entry(hash).or_default().push(index);
                }
            }
        }
        Ok(())
    }
}

/// A borrowed level together with the store interpreting its weighted values.
#[derive(Clone, Copy, Debug)]
pub struct LevelView<'a> {
    level: &'a TddLevel,
    weights: Option<&'a Weights>,
}

impl<'a> LevelView<'a> {
    /// Borrow a structural or count-marginal level; weighted levels need [`Tdd::level_view`].
    pub fn unweighted(level: &'a TddLevel) -> Option<Self> {
        (!level.is_weight_marginal()).then_some(Self { level, weights: None })
    }

    /// The level's structural data or count column. Its pairs read through
    /// [`TddLevel::node_pairs`], with their coefficients.
    pub fn level(self) -> &'a TddLevel { self.level }
}

/// A diagram under construction: one level per vtree node, filled bottom-up.
///
/// Start with [`Tdd::builder`], add nodes, then call [`finish`](Self::finish)
/// with the output node. The result shares the vtree supplied to the builder,
/// except on a home, where [`finish`](Self::finish) moves it to the
/// projection on the leaves it uses.
///
/// Level buffers come from the engine's recycling pool. On success they belong
/// to the returned diagram; [`abandon`](Self::abandon) returns them to the pool,
/// while dropping the builder frees them.
///
/// Every method that grows the diagram takes the engine and charges the growth
/// to its limits, so a build under a byte budget is refused with
/// [`OperationError::OverBudget`] at the step that would exceed it. A refusal
/// is not a rollback: the level keeps what it already holds, and a builder that
/// cannot go on hands its buffers back with [`abandon`](Self::abandon).
///
/// [`finish`](Self::finish) checks references, storage, marginal columns, and
/// that a level names each leaf child in one form (as `One`, or as `Pos` and
/// `Neg`), and that no pair occurs twice in a level with no marginal level
/// under it. With no marginal level these checks decide determinism (item 1
/// of the [invariants](crate::guide::invariants)), so a circuit whose nodes
/// overlap is refused. Above a marginal level they do not: the caller must
/// ensure that nodes at a structural level represent disjoint functions.
/// Counting relies on this; minimization cannot turn an overlapping circuit
/// into a TDD.
///
/// ```
/// use tididi::vtree::Home;
/// use tididi::{Engine, Tdd};
/// use tididi::diagram::{ChildPair, NEG_LEAF_IDX, POS_LEAF_IDX, TddNodeId};
/// use tididi::vtree::Vtree;
///
/// // x1 ∧ ¬x2 over a two-leaf vtree: one root node with one pair.
/// let eng = Engine::new();
/// let vtree = Home::new(Vtree::balanced(2));
/// let root = vtree.root();
/// let mut builder = Tdd::builder(&eng, &vtree)?;
/// let node = builder.push(&eng, root, &[ChildPair::new(POS_LEAF_IDX, NEG_LEAF_IDX)])?;
/// let f = builder.finish(TddNodeId { vtree: root, local: node })?;
/// # tididi::test_helpers::assert_canonical(&f);
/// assert_eq!(f.model_count()?, 1u32.into());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct TddBuilder {
    vtree: Arc<Vtree>,
    levels: Vec<TddLevel>,
    /// Per-level hash-cons tables, allocated on the first intern call.
    interned: Vec<Option<InternTable>>,
}

impl std::fmt::Debug for TddBuilder {
    /// The vtree the diagram is being assembled over and how much of it is
    /// filled, rather than the pairs themselves.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TddBuilder")
            .field("vtree_nodes", &self.vtree.num_nodes())
            .field("levels_filled", &self.levels.iter().filter(|l| l.slot_count() > 0).count())
            .field("weights", &self.vtree.weights().is_some())
            .finish()
    }
}

impl Tdd {
    /// Borrow a level together with any weighted values needed to copy it.
    ///
    /// # Errors
    ///
    /// [`OperationError::TableLevel`] for a table level, as
    /// [`level`](Self::level) refuses it.
    pub fn level_view(&self, t: VtreeIdx) -> Result<LevelView<'_>, OperationError> {
        Ok(LevelView { level: self.level(t)?, weights: self.weights() })
    }

    pub(crate) fn stored_level_view(&self, t: VtreeIdx) -> LevelView<'_> {
        LevelView { level: self.stored_level(t), weights: self.weights() }
    }

    /// Start a diagram over `vtree`, a home's root or a projection of one,
    /// with one empty level per vtree node.
    ///
    /// See [`TddBuilder`].
    ///
    /// # Errors
    ///
    /// [`OperationError::NotOnHome`] for any other vtree;
    /// [`OperationError::OverBudget`] if the level buffers are refused.
    pub fn builder(eng: &Engine, vtree: &Arc<Vtree>) -> Result<TddBuilder, OperationError> {
        if !vtree.on_home() && !crate::vtree::admitted_by_test(vtree) {
            return Err(OperationError::NotOnHome);
        }
        TddBuilder::empty(eng, vtree)
    }
}

impl TddBuilder {
    /// [`Tdd::builder`] without the home check, for an operation's output,
    /// whose vtree comes from its operands' homes.
    pub(crate) fn empty(eng: &Engine, vtree: &Arc<Vtree>) -> Result<Self, OperationError> {
        Ok(Self::from_levels(Arc::clone(vtree), try_take_levels(eng, vtree.num_nodes())?))
    }

    /// Shared storage initialization for public and operation-local construction.
    pub(crate) fn from_levels(vtree: Arc<Vtree>, levels: Vec<TddLevel>) -> Self {
        Self { vtree, levels, interned: Vec::new() }
    }

    pub(super) fn levels_mut(&mut self) -> &mut Vec<TddLevel> {
        &mut self.levels
    }

    pub(crate) fn check(&self, output: TddNodeId) -> Result<(), TddBuildError> {
        check_levels(&self.vtree, &self.levels, output, self.table())
    }

    fn table(&self) -> Option<&Weights> {
        self.vtree.weights()
    }

    /// The level of vtree node `t` as built so far.
    pub fn level(&self, t: VtreeIdx) -> &TddLevel {
        &self.levels[t.idx()]
    }

    #[inline]
    fn check_push_width(&self, eng: &Engine, t: VtreeIdx) -> Result<(), OperationError> {
        if self.levels[t.idx()].slot_count() >= eng.limits().level_width_cap() {
            return Err(OperationError::IndexOverflow);
        }
        Ok(())
    }

    #[inline]
    fn update_intern_cache(
        &mut self,
        eng: &Engine,
        t: VtreeIdx,
        cached: Option<InternTable>,
        pairs: &[ChildPair],
        index: NodeIdx,
    ) -> Result<(), OperationError> {
        if let Some(mut table) = cached {
            table.insert_on(eng.limits(), &self.levels[t.idx()], pairs, index)?;
            self.interned[t.idx()] = Some(table);
        }
        Ok(())
    }

    /// Append a node with these pairs to level `t`, and return its index.
    ///
    /// Build bottom-up: both sides of a pair name a child node that already
    /// exists, which a debug assertion checks here against the child level as
    /// it stands. The node arena, the pair arena and the level's index all
    /// grow through the engine's limits. If updating the index is refused after
    /// the node is stored, [`intern`](Self::intern) can recover that node on retry.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] when a reservation is refused, and
    /// [`OperationError::IndexOverflow`] when the level already holds every
    /// node a [`NodeIdx`] can address, which no budget answers.
    pub fn push(
        &mut self,
        eng: &Engine,
        t: VtreeIdx,
        pairs: &[ChildPair],
    ) -> Result<NodeIdx, OperationError> {
        if cfg!(debug_assertions) {
            debug_assert_pairs(&self.vtree, &self.levels, t, pairs);
        }
        self.check_push_width(eng, t)?;
        // Keep the cache only if both the append and its index update succeed.
        // Either can refuse after changing storage; the next intern then rebuilds.
        let cached = self.interned.get_mut(t.idx()).and_then(Option::take);
        let index = self.levels[t.idx()].push_node(eng.limits(), pairs)?;
        self.update_intern_cache(eng, t, cached, pairs, index)?;
        Ok(index)
    }

    /// [`push`](Self::push) of one single-pair node per pair to level `t`, in
    /// order, with one reservation. Returns the first node's index; the
    /// others follow it.
    ///
    /// # Errors
    ///
    /// As [`push`](Self::push).
    pub(crate) fn push_singles(
        &mut self,
        eng: &Engine,
        t: VtreeIdx,
        pairs: impl Iterator<Item = ChildPair>,
    ) -> Result<NodeIdx, OperationError> {
        #[cfg(debug_assertions)]
        let pairs = {
            let pairs: Vec<ChildPair> = pairs.collect();
            debug_assert_pairs(&self.vtree, &self.levels, t, &pairs);
            pairs.into_iter()
        };
        if let Some(cached) = self.interned.get_mut(t.idx()) {
            *cached = None;
        }
        self.levels[t.idx()].push_singles(eng.limits(), pairs)
    }

    /// Size level `t`'s arenas for `nodes` more nodes and `pairs` more pairs,
    /// charging the growth to the engine.
    ///
    /// A build that knows a level's width up front reserves once instead of
    /// paying for the doubling steps, and meets a budget's refusal at the
    /// reservation rather than partway through the level.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] if either reservation is refused.
    pub fn reserve(
        &mut self,
        eng: &Engine,
        t: VtreeIdx,
        nodes: usize,
        pairs: usize,
    ) -> Result<(), OperationError> {
        self.levels[t.idx()].reserve_on(eng.limits(), nodes, pairs)
    }

    /// Return the first node with these pairs, indexing prior pushes lazily
    /// and appending through [`push`](Self::push) if absent.
    ///
    /// The level's index is built on the first call for that level and costs
    /// one entry per node already there, which is charged here.
    ///
    /// # Errors
    ///
    /// As [`push`](Self::push).
    pub fn intern(
        &mut self,
        eng: &Engine,
        t: VtreeIdx,
        pairs: &[ChildPair],
    ) -> Result<NodeIdx, OperationError> {
        self.index_level(eng.limits(), t)?;
        match self.interned[t.idx()].as_ref().and_then(|table| table.get(&self.levels[t.idx()], pairs)) {
            Some(index) => Ok(index),
            None => self.push(eng, t, pairs),
        }
    }

    /// Index level `t`'s existing nodes, once per level, charging the table to
    /// `lim`. [`replace_level`](Self::replace_level) discards the index it
    /// invalidates.
    fn index_level(&mut self, lim: &Limits, t: VtreeIdx) -> Result<(), OperationError> {
        if self.interned.is_empty() {
            lim.reserve_exact(&mut self.interned, self.levels.len())?;
            self.interned.resize_with(self.levels.len(), || None);
        }
        if self.interned[t.idx()].is_some() {
            return Ok(());
        }
        let mut table = InternTable::default();
        let level = &self.levels[t.idx()];
        let (mut buf, mut cursor) = (Vec::new(), None);
        for i in 0..level.nodes().len() {
            table.insert_on(lim, level, level.pairs_read_next(&mut cursor, i, &mut buf), NodeIdx(i as u32))?;
        }
        self.interned[t.idx()] = Some(table);
        Ok(())
    }

    /// Replace level `t` and its weighted column together, discarding its
    /// intern table. The copy is charged to the engine.
    ///
    /// Build bottom-up so that the copied references have matching child levels.
    ///
    /// # Errors
    ///
    /// [`OperationError::InvalidDiagram`] for a weight column the vtree's
    /// weights do not interpret, a count column in a weighted build, or pair
    /// coefficients ([`TddLevel::node_pairs`]) on a vtree that is not a
    /// counted home's, and [`OperationError::OverBudget`] if the copy is
    /// refused.
    pub fn replace_level(
        &mut self,
        eng: &Engine,
        t: VtreeIdx,
        from: LevelView<'_>,
    ) -> Result<(), OperationError> {
        let lim = eng.limits();
        if from.level.is_marginal() && !from.level.is_weight_marginal() && self.table().is_some() {
            return Err(TddBuildError::CountLevelWithWeights { level: t }.into());
        }
        if from.level.pairs.counts().is_some() && !self.vtree.counted() {
            return Err(TddBuildError::CountedLevelOffHome { level: t }.into());
        }
        if from.level.is_weight_marginal() {
            let source = from.weights.ok_or(TddBuildError::WeightedLevelWithoutStore { level: t })?;
            if !self.table().is_some_and(|ws| ws.compatible(source)) {
                return Err(TddBuildError::IncompatibleWeights.into());
            }
            if from.level.weight_values().unwrap_or(&[]).len() != from.level.slot_count() {
                return Err(TddBuildError::InvalidWeightColumn { level: t, reason: "does not match the level's slot count" }.into());
            }
        }
        from.level.try_clone_over(lim, 0, 0, &mut self.levels[t.idx()])?;
        if let Some(table) = self.interned.get_mut(t.idx()) { *table = None; }
        Ok(())
    }

    /// [`replace_level`](Self::replace_level) by a move, for a structural,
    /// unweighted level with no coefficients.
    pub(crate) fn put_level(&mut self, t: VtreeIdx, level: TddLevel) {
        debug_assert!(!level.is_marginal() && level.pairs.counts().is_none(), "a moved level is structural and uncounted");
        self.levels[t.idx()] = level;
        if let Some(table) = self.interned.get_mut(t.idx()) { *table = None; }
    }

    /// Seat the diagram on `output` and hand it back.
    ///
    /// The result is well-formed but not necessarily canonical: it may hold
    /// unreachable nodes and uncontracted twins.
    /// [`minimize`](crate::Tdd::minimize) makes a valid TDD canonical.
    ///
    /// Storage validity is checked in every build profile, and so is the
    /// part of determinism a level shows by itself: no pair occurs twice in a
    /// level with no marginal level under it. With no marginal level that is
    /// all of determinism; above a marginal level it remains the caller's
    /// responsibility, as described on [`TddBuilder`].
    ///
    /// On a vtree on a home (its root or a projection), the diagram is then
    /// [trimmed](crate::Tdd::trim): it is returned on the projection of the
    /// home on the leaves its pairs do not name `One`, and false is the
    /// constant on the empty projection. An internal marginal level that is
    /// not under another becomes a region. A diagram whose trim would have
    /// to rebuild a marginal variable leaf is returned on the builder's
    /// vtree.
    ///
    /// The diagram is not certified
    /// ([`Tdd::is_canonical`](crate::Tdd::is_canonical));
    /// [`Tdd::minimize`](crate::Tdd::minimize) certifies it.
    ///
    /// # Errors
    ///
    /// The first invariant violated — [`TddBuildError::BadOutput`] when
    /// `output` is neither a live root node nor the false sentinel (nor, on a
    /// vtree with no node, the true one); [`TddBuildError::MixedLeafForm`]
    /// when a level names a leaf child both as `One` and as a literal;
    /// [`TddBuildError::RepeatedPair`] when a level with no marginal level
    /// under it holds a pair twice; other
    /// variants identify invalid references, marginal columns or leaf storage.
    /// [`TddBuildError::OverBudget`] when the trim on a home is refused an
    /// allocation.
    ///
    /// ```
    /// use tididi::vtree::Home;
    /// use tididi::{Engine, Tdd};
    /// use tididi::diagram::{ChildPair, NodeIdx, POS_LEAF_IDX, NEG_LEAF_IDX, TddNodeId};
    /// use tididi::vtree::Vtree;
    ///
    /// let eng = Engine::new();
    /// let vtree = Home::new(Vtree::balanced(2));
    /// let root = vtree.root();
    ///
    /// let mut b = Tdd::builder(&eng, &vtree)?;
    /// let node = b.push(&eng, root, &[ChildPair::new(POS_LEAF_IDX, NEG_LEAF_IDX)])?;
    /// assert!(b.finish(TddNodeId { vtree: root, local: node }).is_ok());
    ///
    /// // An output naming a node the root level does not hold is refused.
    /// let mut b = Tdd::builder(&eng, &vtree)?;
    /// b.push(&eng, root, &[ChildPair::new(POS_LEAF_IDX, NEG_LEAF_IDX)])?;
    /// match b.finish(TddNodeId { vtree: root, local: NodeIdx(7) }) {
    ///     Ok(_) => unreachable!("node 7 was never pushed"),
    ///     Err(e) => assert!(!e.to_string().is_empty()),
    /// }
    /// # Ok::<(), tididi::OperationError>(())
    /// ```
    pub fn finish(self, output: TddNodeId) -> Result<Tdd, TddBuildError> {
        check_storage::<true>(&self.vtree, &self.levels, output, self.table())?;
        let dirty = self.seed_worklists(Default::default(), None, None).expect("untracked worklists cannot be refused");
        let mut tdd = self.seat(output, dirty, None);
        if tdd.vtree.on_home() {
            trim_on_home(&mut tdd)?;
        }
        Ok(tdd)
    }

    /// The checks [`finish`](Self::finish) runs, the repeated-pair check
    /// included.
    pub(crate) fn check_pairs(&self, output: TddNodeId) -> Result<(), TddBuildError> {
        check_storage::<true>(&self.vtree, &self.levels, output, self.table())
    }

    /// [`finish`](Self::finish) without the repeated-pair check, for a
    /// reader that trusts its levels or a construction that cannot repeat
    /// a pair its input does not.
    pub(crate) fn finish_trusting_pairs(self, output: TddNodeId) -> Result<Tdd, TddBuildError> {
        self.check(output)?;
        let dirty = self.seed_worklists(Default::default(), None, None).expect("untracked worklists cannot be refused");
        Ok(self.seat(output, dirty, None))
    }

    /// [`finish_trusting_pairs`](Self::finish_trusting_pairs) for levels
    /// whose caller has established what [`check_levels`] checks, as the
    /// binary reader does while it reads them.
    // Out of line: inlined into the binary reader, its one caller, it pulled
    // the decode functions in with it, and a query reading its diagrams from
    // binary files cost about 1.5% more.
    #[inline(never)]
    pub(crate) fn finish_validated(self, output: TddNodeId) -> Tdd {
        debug_assert!(
            self.check(output).is_ok(),
            "the caller of a validated finish left a violation the checked one refuses",
        );
        let dirty = self.seed_worklists(Default::default(), None, None).expect("untracked worklists cannot be refused");
        self.seat(output, dirty, None)
    }

    /// Finish without the storage validation performed by [`finish`](Self::finish).
    ///
    /// Use this only when construction has already established every invariant
    /// checked by `finish`. The result need not be canonical; it may contain
    /// unreachable nodes and uncontracted twins.
    ///
    /// # Safety
    ///
    /// Every level and child reference must satisfy the storage invariants of
    /// [`TddBuilder`]: references name live nodes or valid marginal values in
    /// the appropriate child levels, marginal regions are downward-closed,
    /// weighted columns match their store, and `output` names a live root node
    /// or the false sentinel. The diagram must also be deterministic.
    /// Invalid references can cause out-of-bounds reads in later operations.
    ///
    /// This seat does not trim. On a vtree on a home the caller names no leaf
    /// `One`, or accepts a diagram that names one, which no reduction then
    /// moves to the projection on the leaves it uses.
    ///
    /// # Panics
    ///
    /// Debug builds check storage validity and panic if it fails.
    pub unsafe fn finish_unchecked(self, output: TddNodeId) -> Tdd {
        debug_assert!(
            check_levels(&self.vtree, &self.levels, output, self.table()).is_ok(),
            "an unchecked seat was handed a diagram the checked one would refuse",
        );
        let dirty = self.seed_worklists(Default::default(), None, None).expect("untracked worklists cannot be refused");
        self.seat(output, dirty, None)
    }

    /// Prepare reduction work before transferring ownership of the arenas:
    /// `carried`, plus `rebuilt` for the contraction passes, or every
    /// internal level when `rebuilt` is `None`.
    pub(super) fn seed_worklists(
        &self, carried: super::Dirty, rebuilt: Option<&[VtreeIdx]>, eng: Option<&Engine>,
    ) -> Result<super::Dirty, OperationError> {
        match rebuilt {
            Some(rebuilt) => carried.seeded(&self.vtree, rebuilt.iter().copied(), eng),
            None => carried.seeded(&self.vtree, self.vtree.internal_bottomup().map(|(t, _, _)| t), eng),
        }
    }

    /// Transfer storage and its prepared worklists without copying the vtree
    /// handle, every level closed (`TddLevel::close`), or the levels in
    /// `changed` when the operation names those it built or changed: a
    /// diagram is seated in the canonical form of implicit levels. Inlined,
    /// so that the diagram is built where its caller returns it.
    #[inline(always)]
    pub(super) fn seat(self, output: TddNodeId, dirty: super::Dirty, changed: Option<&[VtreeIdx]>) -> Tdd {
        let mut tdd = Tdd { vtree: self.vtree, levels: self.levels.into(), output, dirty };
        match changed {
            Some(changed) => tdd.close_changed_levels(changed),
            None => tdd.close_levels(),
        }
        tdd
    }

    /// Give up on the diagram, returning its levels to the engine's pool.
    pub fn abandon(mut self, eng: &Engine) {
        return_levels(eng, std::mem::take(&mut self.levels));
    }

}

/// The checks of [`TddBuilder::finish`] on a diagram without weights,
/// seated without the repeated-pair check.
// The weights are `None` here, not read from the diagram: a second call of
// `Weights::check_levels` takes it out of line in `finish_trusting_pairs`,
// whose storage loop then costs a query that reads its diagrams from binary
// files 0.4 to 0.8% more.
#[cold]
#[inline(never)]
pub(crate) fn check_seated_pairs(tdd: &Tdd) -> Result<(), TddBuildError> {
    debug_assert!(tdd.weights().is_none(), "a diagram read from a file has no weights");
    check_storage::<true>(&tdd.vtree, &tdd.levels, tdd.output, None)
}

/// [`check_seated_pairs`] on a diagram seated on a weighted home.
#[cold]
#[inline(never)]
pub(crate) fn check_seated_weighted(tdd: &Tdd) -> Result<(), TddBuildError> {
    check_storage::<true>(&tdd.vtree, &tdd.levels, tdd.output, tdd.weights())
}

/// The checks of [`TddBuilder::finish`], the repeated-pair check and the
/// diagram's weights included, on any diagram.
#[cfg(any(test, debug_assertions, feature = "testing"))]
pub(crate) fn check_stored(tdd: &Tdd) -> Result<(), TddBuildError> {
    check_storage::<true>(&tdd.vtree, &tdd.levels, tdd.output, tdd.weights())
}

/// [`Tdd::trim`] of a diagram just seated on a home; an internal summed-out
/// level not under another becomes a region. A drop that would rebuild a
/// summed variable leaf leaves the diagram as it was seated.
#[cold]
#[inline(never)]
pub(crate) fn trim_on_home(tdd: &mut Tdd) -> Result<(), TddBuildError> {
    let home = tdd.vtree.home().expect("a vtree on a home");
    let context = Arc::clone(tdd.vtree.context());
    let summed = tdd.has_marginal_level();
    let trimmed = context.run(|eng| match summed {
        true => eng.limits().enter().and_then(|_op| crate::reduce::trim_summed(eng, tdd, &home)),
        false => eng.trim(tdd, &home),
    });
    match trimmed {
        Ok(_) | Err(OperationError::MarginalLevel(_)) => Ok(()),
        Err(e) => {
            debug_assert_eq!(e, OperationError::OverBudget, "a trim without limits is refused only an allocation");
            Err(TddBuildError::OverBudget)
        }
    }
}

/// The index bound a pair side pointing at level `t` is checked against: the
/// implicit leaf nodes, the value slots of a marginal level, or the nodes
/// stored so far. A variable's summed leaf with no column still has its
/// labels: its parents hold their counts inline, and at the root the output is
/// a label. A region with none has no slot to name.
fn bound(vtree: &Vtree, levels: &[TddLevel], t: VtreeIdx) -> usize {
    let lvl = &levels[t.idx()];
    if lvl.is_marginal() && !(vtree.node(t).is_var_leaf() && lvl.slot_count() == 0) {
        lvl.slot_count()
    } else if vtree.node(t).is_leaf() {
        LEAF_WIDTH
    } else {
        lvl.nodes().len()
    }
}

/// Whether a pair side, read through its child level's decoder, names an
/// entry below `bound`. An inline marginal value names no entry and is
/// always in range.
fn side_in_range(view: ChildDecoder, side: EncodedChildRef, bound: usize) -> bool {
    match view.child(side) {
        ChildRef::Value(ValueRef::Inline(_)) => true,
        r => r.index().unwrap() < bound,
    }
}

/// Panic if a pair pushed at level `t` names a child that does not exist, or
/// sets the reserved bit.
fn debug_assert_pairs(vtree: &Vtree, levels: &[TddLevel], t: VtreeIdx, pairs: &[ChildPair]) {
    let (left, right) = vtree.children(t);
    let (lv, rv) = (levels[left.idx()].child_decoder(), levels[right.idx()].child_decoder());
    let (lb, rb) = (bound(vtree, levels, left), bound(vtree, levels, right));
    for pair in pairs {
        for (side, view, b) in [(pair.left, lv, lb), (pair.right, rv, rb)] {
            debug_assert!(
                !side.is_reserved(),
                "pair side {side:?} pushed at level {t:?} has the reserved bit set",
            );
            debug_assert!(
                side_in_range(view, side, b),
                "pair side {side:?} pushed at level {t:?} is past its child level's {b} entries",
            );
        }
    }
}

/// Check the storage invariants (`docs/invariants.md`, items 13, 14, 2 and
/// 5, and the stores of a summed-out level): one level per vtree
/// node, empty leaf levels, no empty node, every pair
/// side naming a live slot in its child level (decoded through `ChildDecoder::child`
/// when the child is marginal, and never with bit 31 set), every overflowed
/// marginal count backed by an exact value, marginality downward-closed, a
/// store behind every weight-marginal level, one form per structural leaf
/// child of a level, and `output` a node of the root level or `ZERO`.
///
/// # Errors
///
/// The first violation found.
#[inline]
pub(crate) fn check_levels(
    vtree: &Arc<Vtree>,
    levels: &[TddLevel],
    output: TddNodeId,
    weights: Option<&Weights>,
) -> Result<(), TddBuildError> {
    check_storage::<false>(vtree, levels, output, weights)
}

/// [`check_levels`], and with `PAIRS` also no pair twice in a structural level
/// with no marginal level under it, found in the same pass over the pairs.
/// Given the children's determinism, distinct pairs are disjoint, so this is
/// determinism over the level's stored nodes. Above a marginal level a
/// repeated pair is a multiplicity the content-twin merge leaves, and legal.
// Inlined, as is `check_structural_level`: out of line, the storage loop
// costs a query that reads its diagrams from binary files about 1% more.
#[inline(always)]
fn check_storage<const PAIRS: bool>(
    vtree: &Arc<Vtree>,
    levels: &[TddLevel],
    output: TddNodeId,
    weights: Option<&Weights>,
) -> Result<(), TddBuildError> {
    let n = vtree.num_nodes();
    if levels.len() != n {
        return Err(TddBuildError::LevelCountMismatch {
            expected: n,
            found: levels.len(),
        });
    }
    if let Some(ws) = weights {
        ws.check_levels(vtree, levels)?;
    }
    if vtree.num_nodes().div_ceil(2) != vtree.num_leaves() as usize {
        check_region_levels(vtree, levels)?;
    }
    let mut scan = PairScan::default();
    for t in vtree.bottomup() {
        let lvl = &levels[t.idx()];
        if weights.is_none() && lvl.is_weight_marginal() {
            return Err(TddBuildError::WeightedLevelWithoutStore { level: t });
        }
        match *vtree.node(t) {
            // `check_region_levels` reads a region's level.
            VtreeNode::Leaf { var: REGION_VAR, .. } => {}
            VtreeNode::Leaf { .. } => check_leaf_level(lvl, t)?,
            VtreeNode::Internal { .. } if lvl.is_marginal() => check_marginal_level(vtree, levels, t)?,
            VtreeNode::Internal { left, right, .. } => {
                check_structural_level::<PAIRS>(vtree, levels, t, left, right, &mut scan)?;
            }
        }
    }
    check_output(vtree, levels, output)
}

/// Every pair of a structural level names each structural leaf child in one
/// form: as `One`, or as `Pos` or `Neg`. The pass of
/// [`check_structural_level`] over two structural children reads this itself;
/// this is the separate pass for a level with a marginal child.
fn check_leaf_form(
    vtree: &Vtree, levels: &[TddLevel], t: VtreeIdx, left: VtreeIdx, right: VtreeIdx,
) -> Result<(), TddBuildError> {
    let labelled = |c: VtreeIdx| vtree.node(c).is_leaf() && !levels[c.idx()].is_marginal();
    let (l, r) = (labelled(left), labelled(right));
    if !l && !r {
        return Ok(());
    }
    let form = |side: EncodedChildRef| 1u8 << u8::from(side.raw() == ONE_LEAF_IDX.0);
    let (mut lf, mut rf) = (0u8, 0u8);
    levels[t.idx()].for_each_node_pair(|_, pair| {
        lf |= form(pair.left);
        rf |= form(pair.right);
    });
    mixed_leaf_form(vtree, t, [(left, if l { lf } else { 0 }), (right, if r { rf } else { 0 })])
}

/// A structural leaf level stores nothing. A count-marginal one carries the
/// pinned label column `[2, 1, 1]` or nothing at all (its parents then hold
/// the counts inline); a weight-marginal column is checked by the store.
fn check_leaf_level(lvl: &TddLevel, leaf: VtreeIdx) -> Result<(), TddBuildError> {
    let stores_structure = !lvl.nodes().is_empty() || !lvl.pairs.is_empty();
    if stores_structure || (!lvl.is_marginal() && lvl.slot_count() != 0) {
        return Err(TddBuildError::NonEmptyLeafLevel(leaf));
    }
    if let Some(counts) = lvl.marginal_counts()
        && !counts.is_empty()
        && counts != super::leaf_column::LEAF_COUNTS
    {
        return Err(TddBuildError::NonEmptyLeafLevel(leaf));
    }
    Ok(())
}

/// A region stands for variables summed out, so its level holds values.
#[cold]
#[inline(never)]
fn check_region_levels(vtree: &Vtree, levels: &[TddLevel]) -> Result<(), TddBuildError> {
    match vtree.bottomup().find(|&t| vtree.node(t).is_region() && !levels[t.idx()].is_marginal()) {
        Some(level) => Err(TddBuildError::StructuralRegion { level }),
        None => Ok(()),
    }
}

/// A marginal level's children are leaves or marginal themselves, and every
/// overflowed count has its exact value behind it.
fn check_marginal_level(vtree: &Vtree, levels: &[TddLevel], t: VtreeIdx) -> Result<(), TddBuildError> {
    let lvl = &levels[t.idx()];
    if let Some(child) = super::level::non_marginal_child(levels, vtree, t) {
        return Err(TddBuildError::MarginalNotDownwardClosed { level: t, child });
    }
    if let Some(counts) = lvl.marginal_counts() {
        for (slot, &c) in counts.iter().enumerate() {
            let backed = lvl.marginal_counts_big().and_then(|b| b.get(slot));
            if c == crate::value::COUNT_OVERFLOW && backed.is_none() {
                return Err(TddBuildError::OverflowWithoutValue { level: t, slot });
            }
        }
    }
    Ok(())
}

/// Every node of a structural level has a pair, and every pair side names
/// an entry of its child level without the reserved bit; with `PAIRS`, no
/// pair occurs twice when `scan` says the level is checked for that.
#[inline(always)]
fn check_structural_level<const PAIRS: bool>(
    vtree: &Vtree, levels: &[TddLevel], t: VtreeIdx, left: VtreeIdx, right: VtreeIdx, scan: &mut PairScan,
) -> Result<(), TddBuildError> {
    let lvl = &levels[t.idx()];
    let (lm, rm) = (levels[left.idx()].child_decoder(), levels[right.idx()].child_decoder());
    let (lb, rb) = (bound(vtree, levels, left), bound(vtree, levels, right));
    let scanned = PAIRS && scan.enter(levels.len(), t, [left, right], lm.is_marginal() || rm.is_marginal());
    // Over structural children a side is a node index, and one below
    // `MAX_LIVE` has bit 31 clear, so one comparison a side checks both
    // rules. The loop below names the first violation where this pass finds
    // one; a scanned level always takes this pass, as its children are
    // structural, and the loop always finds one, as no level holds more than
    // `MAX_LIVE` nodes.
    if !lm.is_marginal() && !rm.is_marginal() {
        let (lb, rb) = (lb.min(NodeIdx::MAX_LIVE), rb.min(NodeIdx::MAX_LIVE));
        let fits = |pair: &ChildPair| (pair.left.raw() as usize) < lb && (pair.right.raw() as usize) < rb;
        let leafy = vtree.node(left).is_leaf() || vtree.node(right).is_leaf();
        // Gathering leaf forms in the same pass costs about as much as the
        // pass, so a level over two internal children, which has none, skips it.
        if !scanned && !leafy {
            let fit = match lvl.stored() {
                Some(stored) => stored_pairs_below(stored, lb, rb),
                None => every_pair(lvl, fits),
            };
            if fit {
                return Ok(());
            }
        } else if !scanned {
            // Bit k of a side's mask: some pair names entry k (mod 32) there,
            // which `fits` keeps below `LEAF_WIDTH` on a leaf.
            let (mut lmask, mut rmask) = (0u32, 0u32);
            let all_fit = every_pair(lvl, |pair| {
                lmask |= 1u32.wrapping_shl(pair.left.raw());
                rmask |= 1u32.wrapping_shl(pair.right.raw());
                fits(pair)
            });
            if all_fit {
                let one = 1u32 << ONE_LEAF_IDX.0;
                let form = |m: u32| u8::from(m & !one != 0) | u8::from(m & one != 0) << 1;
                return mixed_leaf_form(vtree, t, [(left, form(lmask)), (right, form(rmask))]);
            }
        } else if lb <= 8 && rb <= 8 {
            // Every pair a bit of one word, `8 * left + right`: no buffer for
            // the narrow levels most finishes consist of. The stride is a
            // constant so that the index is one address computation. The
            // loop only learns whether some pair repeats; carrying the pair
            // through it spills registers and more than doubles its cost.
            let (mut grid, mut repeated) = (0u64, 0u64);
            let all_fit = every_pair(lvl, |pair| {
                fits(pair) && {
                    let at = 8 * pair.left.raw() + pair.right.raw();
                    repeated |= grid >> at;
                    grid |= 1 << at;
                    true
                }
            });
            if all_fit {
                if repeated & 1 != 0 {
                    return scan.name_repeat(lvl, t, lb, rb);
                }
                return if leafy { mixed_leaf_form(vtree, t, grid_forms(grid, left, right)) } else { Ok(()) };
            }
        } else if let Some(checked) = scan.check_wide(lvl, t, lb, rb) {
            return checked.and_then(|()| check_leaf_form(vtree, levels, t, left, right));
        }
    }
    for (i, node) in lvl.nodes().iter().enumerate() {
        let node_idx = NodeIdx(i as u32);
        let pairs = lvl.pairs_iter_of(&node);
        if pairs.len() == 0 {
            return Err(TddBuildError::EmptyNode { level: t, node: node_idx });
        }
        for pair in pairs {
            for (side, view, b, child) in [(pair.left, lm, lb, left), (pair.right, rm, rb, right)] {
                if side.is_reserved() {
                    return Err(TddBuildError::ReservedBitSet { level: t, node: node_idx, pair });
                }
                if !side_in_range(view, side, b) {
                    return Err(TddBuildError::ChildIndexOutOfRange { level: t, node: node_idx, pair, child });
                }
            }
        }
    }
    debug_assert!(!scanned, "a scanned level failed the fast pass with no violation");
    check_leaf_form(vtree, levels, t, left, right)
}

/// Whether every node of `stored` has a pair and every pair's sides are
/// below `lb` and `rb`.
// Out of line and apart from the implicit levels' loop so that both bounds
// stay in registers: in a larger function the loop reloads one from the
// stack on every pair.
#[inline(never)]
fn stored_pairs_below(stored: StoredPairs<'_>, lb: usize, rb: usize) -> bool {
    every_stored_pair(stored, |pair| (pair.left.raw() as usize) < lb && (pair.right.raw() as usize) < rb)
}

/// Whether every node of `lvl` has a pair and `f` holds on every pair. A
/// stored level's nodes are read as slices of its arena, in a loop apart from
/// an implicit level's generated pairs.
#[inline(always)]
fn every_pair(lvl: &TddLevel, mut f: impl FnMut(&ChildPair) -> bool) -> bool {
    match lvl.stored() {
        Some(stored) => every_stored_pair(stored, &mut f),
        None => lvl.internal_inputs_iter().all(|(_, mut pairs)| pairs.len() != 0 && pairs.all(|pair| f(&pair))),
    }
}

#[inline(always)]
fn every_stored_pair(stored: StoredPairs<'_>, mut f: impl FnMut(&ChildPair) -> bool) -> bool {
    stored.nodes().iter().all(|node| {
        let pairs = stored.of(node);
        !pairs.is_empty() && pairs.iter().all(&mut f)
    })
}

/// `Err` naming the first of `sides`, a child and the leaf forms its pairs
/// used (bit 0 a literal, bit 1 `One`), that is a leaf named both ways.
fn mixed_leaf_form(vtree: &Vtree, t: VtreeIdx, sides: [(VtreeIdx, u8); 2]) -> Result<(), TddBuildError> {
    match sides.into_iter().find(|&(c, forms)| forms == 3 && vtree.node(c).is_leaf()) {
        Some((leaf, _)) => Err(TddBuildError::MixedLeafForm { level: t, leaf }),
        None => Ok(()),
    }
}

/// The leaf forms (as [`mixed_leaf_form`] reads them) of the two sides of a
/// level whose pairs set the bits `8 * left + right` of `grid`.
fn grid_forms(grid: u64, left: VtreeIdx, right: VtreeIdx) -> [(VtreeIdx, u8); 2] {
    let row = 0xffu64 << (8 * ONE_LEAF_IDX.0);
    let column = 0x0101_0101_0101_0101u64 << ONE_LEAF_IDX.0;
    let form = |one: u64| u8::from(grid & !one != 0) | u8::from(grid & one != 0) << 1;
    [(left, form(row)), (right, form(column))]
}

/// Buffers for finding a repeated pair, reused across levels: the level's
/// rights bucketed by left side (a counting sort), then each bucket's rights
/// marked in an array over the right child level, stamped with the left side.
#[derive(Default)]
struct PairScan {
    /// Empty until a level with a marginal level under it is met: the levels
    /// before it in bottom-up order have none.
    marginal_below: Vec<bool>,
    grid: Vec<u64>,
    end: Vec<usize>,
    rights: Vec<u32>,
    seen: Vec<u32>,
}

/// Up to this many possible pairs, a level is checked with a bit per pair:
/// 8 KiB, cleared per level for less than the counting sort's passes over
/// both child levels.
const GRID_BITS: usize = 1 << 16;

impl PairScan {
    /// Record whether a marginal level lies under `t`, given whether one of
    /// its `children` is marginal, and say whether `t` is checked: it is when
    /// none does.
    fn enter(&mut self, level_count: usize, t: VtreeIdx, children: [VtreeIdx; 2], child_marginal: bool) -> bool {
        let below = child_marginal || children.iter().any(|c| self.marginal_below.get(c.idx()) == Some(&true));
        if below {
            if self.marginal_below.is_empty() {
                self.marginal_below.resize(level_count, false);
            }
            self.marginal_below[t.idx()] = true;
        }
        !below
    }

    fn start(&mut self, left_width: usize) {
        self.end.clear();
        self.end.resize(left_width + 1, 0);
    }

    #[inline(always)]
    fn count(&mut self, pair: &ChildPair) -> bool {
        self.end[pair.left.raw() as usize + 1] += 1;
        true
    }

    /// The repeated-pair check of a scanned level wider than one word, with
    /// sides below `lb` and `rb`; `None` when some side is past its bound.
    /// Out of line, so that the narrow levels' loop keeps its registers.
    #[inline(never)]
    fn check_wide(&mut self, lvl: &TddLevel, t: VtreeIdx, lb: usize, rb: usize) -> Option<Result<(), TddBuildError>> {
        let fits = |pair: &ChildPair| (pair.left.raw() as usize) < lb && (pair.right.raw() as usize) < rb;
        if lb * rb <= GRID_BITS {
            let grid = &mut self.grid;
            grid.clear();
            grid.resize((lb * rb).div_ceil(64), 0);
            let mut repeated = 0u64;
            let all_fit = every_pair(lvl, |pair| {
                fits(pair) && {
                    let at = pair.left.raw() as usize * rb + pair.right.raw() as usize;
                    let (word, bit) = (&mut grid[at / 64], 1u64 << (at % 64));
                    repeated |= *word & bit;
                    *word |= bit;
                    true
                }
            });
            all_fit.then(|| if repeated == 0 { Ok(()) } else { self.name_repeat(lvl, t, lb, rb) })
        } else {
            self.start(lb);
            every_pair(lvl, |pair| fits(pair) && self.count(pair)).then(|| self.find_repeat(lvl, t, lb, rb))
        }
    }

    /// The repeated pair of a level the bit grid found to hold one, with
    /// sides below `left_width` and `right_width`.
    #[cold]
    #[inline(never)]
    fn name_repeat(&mut self, lvl: &TddLevel, t: VtreeIdx, left_width: usize, right_width: usize) -> Result<(), TddBuildError> {
        self.start(left_width);
        lvl.for_each_node_pair(|_, pair| {
            self.count(&pair);
        });
        let found = self.find_repeat(lvl, t, left_width, right_width);
        debug_assert!(found.is_err(), "the bit grid saw a repeat the counting sort does not");
        found
    }

    /// After every pair of `lvl` was counted, with sides below `left_width`
    /// and `right_width`.
    fn find_repeat(&mut self, lvl: &TddLevel, t: VtreeIdx, left_width: usize, right_width: usize) -> Result<(), TddBuildError> {
        let end = &mut self.end;
        for l in 1..=left_width {
            end[l] += end[l - 1];
        }
        self.rights.resize(end[left_width], 0);
        lvl.for_each_node_pair(|_, p| {
            let at = &mut end[p.left.raw() as usize];
            self.rights[*at] = p.right.raw();
            *at += 1;
        });
        self.seen.clear();
        self.seen.resize(right_width, u32::MAX);
        let mut from = 0;
        for (l, &to) in end[..left_width].iter().enumerate() {
            for &r in &self.rights[from..to] {
                if self.seen[r as usize] == l as u32 {
                    let pair = ChildPair::new(EncodedChildRef(l as u32), EncodedChildRef(r));
                    return Err(TddBuildError::RepeatedPair { level: t, pair });
                }
                self.seen[r as usize] = l as u32;
            }
            from = to;
        }
        Ok(())
    }
}

/// The output is a node of the root level, or `ZERO`; on a vtree with no
/// node, `ZERO` or `TRUE`.
fn check_output(vtree: &Vtree, levels: &[TddLevel], output: TddNodeId) -> Result<(), TddBuildError> {
    use super::primitives::{TRUE, ZERO};
    let root = vtree.root();
    let in_range = match vtree.num_nodes() {
        0 => output.local == TRUE,
        _ => output.local.idx() < bound(vtree, levels, root),
    };
    if output.vtree != root || (output.local != ZERO && !in_range) {
        return Err(TddBuildError::BadOutput(output));
    }
    Ok(())
}
