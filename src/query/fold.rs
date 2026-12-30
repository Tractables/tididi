//! The bottom-up fold behind model counting, satisfiability and semiring
//! evaluation.
//!
//! These queries ask different questions of the same walk: seed the leaves,
//! fold each internal node's pairs into a value, read the marginal levels'
//! stored values instead of folding them, and release a column once its single
//! parent has consumed it. Only the arithmetic differs, so the per-level fold is
//! written once here, driven by [`walk_bottom_up`], and each query supplies its
//! own [`LevelFold`]. `Tdd::weighted_value` is the exception: it folds the
//! attached weights through the value domains in `value` (`ValueDomain`), the
//! fold marginalization writes its levels with.

use crate::value::{walk_bottom_up, Retention};
use crate::diagram::{ChildPair, PairsIter, ChildDecoder, Tdd, TddLevel, LEAF_WIDTH};
#[cfg(any(test, feature = "testing"))]
use crate::diagram::{EncodedChildRef, ChildRef, ValueRef};
use crate::Engine;
use crate::limits::PollGate;
use crate::limits::OperationError;
use crate::vtree::{VarId, VtreeIdx, VtreeNode};

/// A child level as a pair fold reads it: its column, and how to decode a
/// reference into it.
pub(crate) struct Side<'a, C> {
    pub(crate) col: &'a C,
    pub(crate) view: ChildDecoder,
}

impl<C> Clone for Side<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<C> Copy for Side<'_, C> {}

/// One level's column of query values, by its slot count.
pub(crate) trait Column: Default {
    /// Slots the column holds.
    fn width(&self) -> usize;
}

impl<T> Column for Vec<T> {
    fn width(&self) -> usize {
        self.len()
    }
}

/// What one query computes per node, and what column it keeps.
pub(crate) trait LevelFold {
    /// Count work by node slots in bounded batches instead of by pair visits.
    const NODE_WORK: bool = false;

    /// The value of one node.
    type Value;
    /// One level's worth of values.
    type Col: Column;

    /// A fresh `width`-slot column, returning a reservation refusal.
    fn alloc(&self, eng: &Engine, width: usize) -> Result<Self::Col, OperationError>;

    /// Store node `i`'s value.
    fn set(&self, eng: &Engine, col: &mut Self::Col, i: usize, v: Self::Value) -> Result<(), OperationError>;

    /// Drop a completed child's column, releasing any charge owned by this pass.
    fn release(&self, _eng: &Engine, col: &mut Self::Col) {
        *col = Self::Col::default();
    }

    /// Store the [`LEAF_WIDTH`] slots of vtree leaf `leaf`, for variable
    /// `var`, slot `i` holding `LeafLabel::from_idx(i)`'s value.
    fn seed_leaf(&self, eng: &Engine, col: &mut Self::Col, leaf: VtreeIdx, var: VarId) -> Result<(), OperationError>;

    /// Fill `col` from a marginal level's stored values rather than folding it.
    /// A marginal level has no pairs to fold, so its stored column already is
    /// the answer for its whole subtree.
    fn marginal_column(&self, eng: &Engine, tdd: &Tdd, t: VtreeIdx, col: &mut Self::Col) -> Result<(), OperationError>;

    /// Fill a prepared internal column when this query has a private read plan.
    fn prepared_level(
        &self, _eng: &Engine, _tdd: &Tdd, _cols: &mut [Self::Col],
        _t: VtreeIdx, _gate: &mut PollGate,
    ) -> Result<bool, OperationError> { Ok(false) }

    /// Fill the whole column of internal level `level`, charging `gate` a unit
    /// a node, where this fold has a pass for the values its children hold;
    /// returns whether it did. The default has none.
    fn fill_level(
        &self,
        _eng: &Engine,
        _level: &TddLevel,
        _left: Side<'_, Self::Col>,
        _right: Side<'_, Self::Col>,
        _col: &mut Self::Col,
        _gate: &mut PollGate,
    ) -> Result<bool, OperationError> { Ok(false) }

    /// Fill the slots `range` of internal level `level`'s column in one pass,
    /// where this fold has one faster than a [`fold_node`](Self::fold_node)
    /// per node; returns the first slot it did not fill, which
    /// [`fold_level`] then folds by `fold_node` before asking again. The
    /// default fills none.
    fn fill_nodes(
        &self,
        _level: &TddLevel,
        _left: Side<'_, Self::Col>,
        _right: Side<'_, Self::Col>,
        _col: &mut Self::Col,
        range: std::ops::Range<usize>,
    ) -> usize {
        range.start
    }

    /// Fold node `i` of an internal level: `Σ over pairs (left × right)`.
    fn fold_node(
        &self,
        pairs: PairsIter<'_>,
        left: Side<'_, Self::Col>,
        right: Side<'_, Self::Col>,
    ) -> Self::Value;
}

/// The generic `Σ over pairs (left × right)`, for a fold whose arithmetic is
/// one pass of ordinary semiring operations. A fold that needs the pair list
/// twice — the u128 count that re-reads it exactly on overflow — writes its own
/// [`LevelFold::fold_node`] instead of implementing this. Only the test
/// oracles fold this way, so it is compiled with them.
#[cfg(any(test, feature = "testing"))]
pub(crate) trait PairAlgebra: LevelFold {
    /// The additive identity.
    fn zero(&self) -> Self::Value;
    /// Node `i`'s value, read back out of a child's column.
    fn read(&self, col: &Self::Col, i: usize) -> Self::Value;
    /// The value a marginal reference carries inline, in its own bits.
    fn inline(&self, count: u32) -> Self::Value;
    /// Accumulate: the semiring `+`.
    fn add_assign(&self, acc: &mut Self::Value, v: &Self::Value);
    /// The semiring `×`.
    fn mul(&self, a: &Self::Value, b: &Self::Value) -> Self::Value;

    /// The pair loop itself. `fold_node` delegates here.
    fn sum_over_pairs(
        &self,
        pairs: PairsIter<'_>,
        left: Side<'_, Self::Col>,
        right: Side<'_, Self::Col>,
    ) -> Self::Value {
        let mut acc = self.zero();
        for pair in pairs {
            let l = self.child_value(left, pair.left);
            let r = self.child_value(right, pair.right);
            let product = self.mul(&l, &r);
            self.add_assign(&mut acc, &product);
        }
        acc
    }

    /// One side of one pair: a stored value, or one carried inline.
    fn child_value(&self, side: Side<'_, Self::Col>, r: EncodedChildRef) -> Self::Value {
        match side.view.child(r) {
            ChildRef::Value(ValueRef::Inline(c)) => self.inline(c),
            ChildRef::Node(crate::diagram::NodeIdx(i))
            | ChildRef::Value(ValueRef::Slot(i)) => self.read(side.col, i as usize),
        }
    }
}

/// Compute one level's column: seed it if it is a leaf, copy it if it is
/// marginal, fold it otherwise.
///
/// The column is allocated at the level's reference slot count unless it
/// already has that width, so a column kept from an earlier pass is reused
/// and overwritten. The children's columns must already be complete — the
/// walk order is the caller's to keep. Integer folds charge node slots in
/// bounded batches; other algebras charge pair visits at node boundaries.
pub(crate) fn fold_level<F: LevelFold, const PREPARED: bool>(
    f: &F,
    eng: &Engine,
    tdd: &Tdd,
    cols: &mut [F::Col],
    t: VtreeIdx,
    gate: &mut PollGate,
) -> Result<(), OperationError> {
    let ti = t.idx();
    gate.poll(1)?;
    let children = match *tdd.vtree.node(t) {
        VtreeNode::Leaf { var, .. } if var != crate::vtree::REGION_VAR => {
            fit(f, eng, &mut cols[ti], LEAF_WIDTH)?;
            return f.seed_leaf(eng, &mut cols[ti], t, var);
        }
        VtreeNode::Leaf { .. } => None,
        VtreeNode::Internal { left, right, .. } => Some((left.idx(), right.idx())),
    };
    let level = &tdd.levels[ti];
    let width = level.slot_count();
    fit(f, eng, &mut cols[ti], width)?;
    if level.is_marginal() {
        return f.marginal_column(eng, tdd, t, &mut cols[ti]);
    }
    if PREPARED && f.prepared_level(eng, tdd, cols, t, gate)? { return Ok(()); }
    let (l, r) = children.expect("a region's level is marginal");
    let (left_view, right_view) = (tdd.levels[l].child_decoder(), tdd.levels[r].child_decoder());
    let [col, l, r] = cols.get_disjoint_mut([ti, l, r]).expect("a vtree node is neither of its children");
    let left = Side { col: &*l, view: left_view };
    let right = Side { col: &*r, view: right_view };
    // A structural level has a slot a node.
    let n = width;
    if level.pair_counts_column().is_some() {
        if F::NODE_WORK {
            gate.poll(n as u64)?;
        }
        return fold_counted_nodes(eng, level, |i, pairs| fold_one(f, eng, (left, right), (&mut *col, &mut *gate), i, pairs));
    }
    if f.fill_level(eng, level, left, right, col, gate)? { return Ok(()); }
    let batch = if F::NODE_WORK { eng.limits().reduce_poll_stride().clamp(1, 256) as usize } else { n };
    let mut start = 0;
    while start < n {
        let end = n.min(start + batch);
        if F::NODE_WORK {
            gate.poll((end - start) as u64)?;
        }
        let mut next = start;
        while next < end {
            let filled = f.fill_nodes(level, left, right, col, next..end);
            if filled == end { break; }
            // One node by `fold_node`: where the pass stopped, or every node
            // when it takes none; an implicit level's nodes generated a chunk
            // at a time, not one call a node.
            let to = if filled == next { end } else { filled + 1 };
            level.try_for_each_node(filled..to, |i, pairs| fold_one(f, eng, (left, right), (&mut *col, &mut *gate), i, pairs))?;
            next = to;
        }
        start = end;
    }
    Ok(())
}

/// [`fold_level`]'s fold of node `i`, whose pairs are `pairs`. One function
/// for the plain loop and [`fold_counted_nodes`], so that `fold_node` has one
/// caller and is inlined into it.
fn fold_one<F: LevelFold>(
    f: &F,
    eng: &Engine,
    (left, right): (Side<'_, F::Col>, Side<'_, F::Col>),
    (col, gate): (&mut F::Col, &mut PollGate),
    i: usize,
    pairs: &[ChildPair],
) -> Result<(), OperationError> {
    if !F::NODE_WORK {
        gate.poll(pairs.len() as u64 + 1)?;
    }
    let v = f.fold_node(PairsIter::slice(pairs), left, right);
    f.set(eng, col, i, v)
}

/// [`fold_level`]'s nodes on a level with a count column, each pair repeated
/// as often as its coefficient says: no fold multiplies by a coefficient.
#[cold]
#[inline(never)]
fn fold_counted_nodes(
    eng: &Engine,
    level: &TddLevel,
    mut node: impl FnMut(usize, &[ChildPair]) -> Result<(), OperationError>,
) -> Result<(), OperationError> {
    let mut buf = Vec::new();
    for i in 0..level.slot_count() {
        buf.clear();
        for (p, c) in level.counted_pairs_of_idx(i) {
            let c = crate::diagram::CountColumn::copies(c)?;
            eng.limits().reserve(&mut buf, c)?;
            buf.extend(std::iter::repeat_n(p, c));
        }
        node(i, &buf)?;
    }
    Ok(())
}

#[inline(always)]
fn fit<F: LevelFold>(f: &F, eng: &Engine, col: &mut F::Col, width: usize) -> Result<(), OperationError> {
    if col.width() != width {
        *col = f.alloc(eng, width)?;
    }
    Ok(())
}

/// The whole walk: every level of the diagram, children before parents.
///
/// Under [`Retention::Frontier`] a child's column is released as soon as
/// its parent's is complete; the output level is exempt, being the one column
/// read afterwards. See [`walk_bottom_up`] for the order and the frontier.
///
/// Columns are allocated as [`fold_level`] says. `gate` is the caller's
/// stop-axis gate: the walk is cut at amortized node boundaries and the caller
/// gets the error.
///
/// # Errors
///
/// Propagates allocation refusals and the armed stop at amortized node boundaries.
pub(crate) fn fold_bottom_up<F: LevelFold, const PREPARED: bool>(
    f: &F,
    eng: &Engine,
    tdd: &Tdd,
    cols: &mut [F::Col],
    retain: Retention,
    gate: &mut PollGate,
) -> Result<(), OperationError> {
    fold_subtree::<F, PREPARED>(f, eng, tdd, (tdd.vtree.root(), tdd.output.vtree), cols, retain, gate)
}

/// [`fold_bottom_up`] from the levels `held` marks, whose columns `cols`
/// holds already: neither such a level nor any level under it is folded.
/// A level past the end of `held` is not held.
///
/// # Errors
///
/// As [`fold_bottom_up`].
pub(crate) fn fold_bottom_up_from<F: LevelFold>(
    f: &F,
    eng: &Engine,
    tdd: &Tdd,
    cols: &mut [F::Col],
    held: &[bool],
    retain: Retention,
    gate: &mut PollGate,
) -> Result<(), OperationError> {
    fold_held::<F, false>(f, eng, tdd, (tdd.vtree.root(), tdd.output.vtree), cols, (held, retain), gate)
}

/// [`fold_bottom_up`] over the levels under `root` alone, `keep` the level
/// exempt from the frontier's release.
///
/// # Errors
///
/// As [`fold_bottom_up`].
pub(crate) fn fold_subtree<F: LevelFold, const PREPARED: bool>(
    f: &F,
    eng: &Engine,
    tdd: &Tdd,
    (root, keep): (VtreeIdx, VtreeIdx),
    cols: &mut [F::Col],
    retain: Retention,
    gate: &mut PollGate,
) -> Result<(), OperationError> {
    fold_held::<F, PREPARED>(f, eng, tdd, (root, keep), cols, (&[], retain), gate)
}

/// [`fold_subtree`] from the levels `held` marks, as
/// [`fold_bottom_up_from`] reads them.
pub(crate) fn fold_held<F: LevelFold, const PREPARED: bool>(
    f: &F,
    eng: &Engine,
    tdd: &Tdd,
    (root, keep): (VtreeIdx, VtreeIdx),
    cols: &mut [F::Col],
    (held, retain): (&[bool], Retention),
    gate: &mut PollGate,
) -> Result<(), OperationError> {
    walk_bottom_up(
        &tdd.vtree,
        root,
        cols,
        |_, i| held.get(i).copied().unwrap_or(false),
        |cols, t| fold_level::<_, PREPARED>(f, eng, tdd, cols, t, gate),
        |cols, i| f.release(eng, &mut cols[i]),
        retain.frontier(keep),
    )
}
