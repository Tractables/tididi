//! Installing marginal columns and settling the levels that refer to them.

use crate::Engine;
use crate::diagram::{ChildDecoder, ChildSide, EncodedChildRef, Tdd, TddLevel, Weights, WeightValue, assert_can_make_marginal};
use crate::limits::{Limits, OperationError};
use crate::value::{Count, CountRead, CountVec, FloatCol, FloatFold, IntFold, WeightFold, ValueDomain};
use crate::vtree::{Vtree, VtreeIdx};

/// A vtree index that is known to be an internal node.
///
/// Only an internal level has a column to marginalize: a leaf's values are the three
/// constants of its variable, which every reader resolves by label. Both
/// install paths, [`install_finished`] and [`install_streamed`], take this
/// token, and minting it is the one place that distinction is checked, so no
/// generic marginalization path can reach a leaf's column — the weighted leaf
/// pin (a shared, label-ordered 3-slot cache) depends on nothing ever
/// installing, deduping or compacting it.
#[derive(Copy, Clone, Debug)]
pub(crate) struct InternalLevel(VtreeIdx);

impl InternalLevel {
    /// `None` at a vtree leaf.
    #[inline]
    pub(crate) fn new(vtree: &Vtree, t: VtreeIdx) -> Option<Self> {
        (!vtree.node(t).is_leaf()).then_some(InternalLevel(t))
    }

    #[inline]
    pub(crate) fn vtree_idx(self) -> VtreeIdx {
        self.0
    }
}

/// Storage transitions required by a marginalization pass.
pub(crate) trait MarginalDomain: ValueDomain {
    /// Commit a finished column into level `t` mid-apply, turning the level
    /// marginal. The caller has already checked the marginalization
    /// precondition (`diagram::assert_can_make_marginal`).
    ///
    /// The in-flight twin of [`Self::install`]: same column, but the diagram
    /// around it is still being built, so nothing is deduped and no parent
    /// reference is rewritten.
    ///
    /// Returns the column when the domain leaves it with the apply rather
    /// than in the level's store: the apply then keeps it for `t`'s parent
    /// to read, drops it once the parent is marginal, and stores what is
    /// left when its sweep ends.
    fn commit_in_flight(
        levels: &mut [TddLevel],
        t: InternalLevel,
        col: Self::Col,
        store: &Self::Store,
    ) -> Option<Self::Col>;

    /// Append to `col` the value of its slot `s` taken `c` times, and return
    /// the new slot; `None`, with nothing appended, in a domain whose
    /// diagrams hold no coefficients when they are summed out.
    fn push_multiple(_eng: &Engine, _col: &mut Self::Col, _s: usize, _c: CountRead<'_>) -> Result<Option<usize>, OperationError> {
        Ok(None)
    }

    /// Ready a finished column for [`Self::install`] on a finished diagram,
    /// and say how the slot numbering changed.
    ///
    /// `Some(remap)` means the domain minted canonical slots — `remap[old]` is
    /// where a node's value ended up, and the parent's references into the
    /// level must be rewritten through it. `None` means every node kept its
    /// own slot and a bare reference is already correct.
    fn dedup(col: &mut Self::Col) -> Option<Vec<u32>>;

    /// Install `col`, as [`Self::dedup`] left it, as `t`'s marginal store on a
    /// finished diagram.
    fn install(
        level: &mut TddLevel,
        t: InternalLevel,
        col: Self::Col,
        store: &Self::Store,
    );

    /// Sum out a single-variable vtree leaf target into its parent's
    /// references. The lookup-only leaf path: it reads the variable's three
    /// constants and writes references, and never mints a column slot.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when `lim` refuses the move of an
    /// implicit parent's references; the leaf and its parent are then as
    /// they were.
    fn sum_out_leaf(
        lim: &Limits,
        tdd: &mut Tdd,
        leaf: VtreeIdx,
        vtree: &Vtree,
        store: &Self::Store,
    ) -> Result<(), OperationError>;

    /// Whatever the domain owes the diagram once a cascade pass is over.
    /// `made_marginal` lists the levels the pass made marginal, in the order
    /// it installed them.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when `lim` refuses the move of an
    /// implicit level's references.
    fn end_sweep(lim: &Limits, tdd: &mut Tdd, made_marginal: &[VtreeIdx]) -> Result<(), OperationError>;

}

impl MarginalDomain for IntFold {
    #[inline]
    fn commit_in_flight(
        levels: &mut [TddLevel],
        t: InternalLevel,
        col: CountVec,
        _store: &(),
    ) -> Option<CountVec> {
        let (counts, big) = col.into_parts();
        let i = t.vtree_idx().idx();
        crate::diagram::MarginalStorage::new(&mut levels[i]).install_counts(counts, big);
        None
    }

    /// Counts are deduped before they are installed, so the level satisfies invariant 10 — no
    /// two slots share a value — from birth rather than by a later canon pass.
    /// That is what mints new slot numbers, and why this domain returns a
    /// remap.
    fn dedup(col: &mut CountVec) -> Option<Vec<u32>> {
        Some(col.dedup())
    }

    fn push_multiple(eng: &Engine, col: &mut CountVec, s: usize, c: CountRead<'_>) -> Result<Option<usize>, OperationError> {
        let v = match (col.get(s), &c) {
            (CountRead::Fast(v), &CountRead::Fast(c)) => v.checked_mul(c).map(Count::from_u128),
            _ => None,
        };
        let v = v.unwrap_or_else(|| crate::diagram::count_of(col.get(s).to_biguint() * c.to_biguint()));
        col.push(eng, v)?;
        Ok(Some(col.len() - 1))
    }

    fn install(
        level: &mut TddLevel,
        _t: InternalLevel,
        col: CountVec,
        _store: &(),
    ) {
        let (counts, big) = col.into_parts();
        crate::diagram::MarginalStorage::new(level).install_counts(counts, big);
    }

    fn sum_out_leaf(
        lim: &Limits,
        tdd: &mut Tdd,
        leaf: VtreeIdx,
        vtree: &crate::vtree::Vtree,
        _store: &(),
    ) -> Result<(), OperationError> {
        crate::marginal::marginalize_leaf_inline(lim, tdd, leaf, vtree)
    }

    /// Inline the small counts behind the references into the levels this
    /// pass made marginal, once, at the pass's chokepoint.
    ///
    /// This path does not run the conjunction sweep, so the end-of-apply
    /// inlining never runs on it, and canon's no-duplicate early return
    /// leaves untouched boundary references raw.
    fn end_sweep(lim: &Limits, tdd: &mut Tdd, made_marginal: &[VtreeIdx]) -> Result<(), OperationError> {
        crate::diagram::inline_small_marginal_refs(lim, tdd, Some(made_marginal))
    }
}
impl MarginalDomain for WeightFold {
    #[inline]
    fn commit_in_flight(
        levels: &mut [TddLevel],
        t: InternalLevel,
        col: Vec<WeightValue>,
        _store: &Weights,
    ) -> Option<Vec<WeightValue>> {
        // No parent contract-dirty marking: the shared level-state machine
        // establishes invariant 10 at slot-prune, which runs in weighted mode too via
        // `prune_value_slots`; only the integer
        // count-preservation localizer around it is gated off.
        let i = t.vtree_idx().idx();
        crate::diagram::MarginalStorage::new(&mut levels[i]).install_weights(col);
        None
    }

    /// The weighted store is full width and its references stay bare slots
    /// (slot index == node index), so nothing is minted and the parent's
    /// references need no rewrite.
    fn dedup(_col: &mut Vec<WeightValue>) -> Option<Vec<u32>> {
        None
    }

    fn install(
        level: &mut TddLevel,
        _t: InternalLevel,
        col: Vec<WeightValue>,
        _store: &Weights,
    ) {
        // The column is full width, one slot per node, which is the slot count
        // the level records.
        crate::diagram::MarginalStorage::new(level).install_weights(col);
    }

    fn sum_out_leaf(
        lim: &Limits,
        tdd: &mut Tdd,
        leaf: VtreeIdx,
        vtree: &crate::vtree::Vtree,
        store: &Weights,
    ) -> Result<(), OperationError> {
        crate::marginal::marginalize_leaf_weighted(lim, tdd, leaf, vtree, store)
    }

    /// Nothing: weighted marginal-side references are bare slots end to end.
    fn end_sweep(_lim: &Limits, _tdd: &mut Tdd, _made_marginal: &[VtreeIdx]) -> Result<(), OperationError> {
        Ok(())
    }
}
/// The streamed domain of the scaled-float arithmetic: its in-flight columns
/// stay with the apply, and a finished diagram's go to the store as
/// [`WeightValue::Scaled`] values, as the weighted domain's do.
impl MarginalDomain for FloatFold {
    /// The level becomes marginal at the column's width with no store
    /// column, and the column goes back to the apply: a parent summed out
    /// in the same sweep reads it there, so it never takes a
    /// [`WeightValue`] per slot.
    #[inline]
    fn commit_in_flight(
        levels: &mut [TddLevel],
        t: InternalLevel,
        col: FloatCol,
        _store: &Weights,
    ) -> Option<FloatCol> {
        let i = t.vtree_idx().idx();
        crate::diagram::MarginalStorage::new(&mut levels[i]).hold_weights(col.len() as u32);
        Some(col)
    }

    fn dedup(_col: &mut FloatCol) -> Option<Vec<u32>> {
        None
    }

    fn install(
        level: &mut TddLevel,
        t: InternalLevel,
        col: FloatCol,
        store: &Weights,
    ) {
        let values = col.iter().map(WeightValue::scaled).collect();
        WeightFold::install(level, t, values, store);
    }

    fn sum_out_leaf(
        lim: &Limits,
        tdd: &mut Tdd,
        leaf: VtreeIdx,
        vtree: &crate::vtree::Vtree,
        store: &Weights,
    ) -> Result<(), OperationError> {
        WeightFold::sum_out_leaf(lim, tdd, leaf, vtree, store)
    }

    fn end_sweep(lim: &Limits, tdd: &mut Tdd, made_marginal: &[VtreeIdx]) -> Result<(), OperationError> {
        WeightFold::end_sweep(lim, tdd, made_marginal)
    }
}

/// Install `col` as `t`'s marginal store and settle the diagram around it:
/// rewrite the parent's references if the domain minted new slots, move a
/// counted parent's coefficients into the values its pairs name
/// ([`scale_counted_parent`]), mark the parent for re-contraction, and free
/// the children `t` now subsumes.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when `lim` refuses the move of an
/// implicit parent's references or the scaled values. Both are planned
/// before anything is installed, so `t` is then still structural and its
/// parent as it was.
pub(crate) fn install_finished<K: MarginalDomain>(
    eng: &Engine,
    tdd: &mut Tdd,
    vtree: &Vtree,
    level: InternalLevel,
    mut col: K::Col,
    store: &K::Store,
) -> Result<(), OperationError> {
    let t = level.vtree_idx();
    assert_can_make_marginal(&tdd.levels, vtree, t);

    let scaled = scale_counted_parent::<K>(eng, tdd, vtree, t, &mut col)?;
    let remap = K::dedup(&mut col);
    tdd.install_marginal_level(eng.limits(), t, remap.as_deref(), |storage| K::install(storage, level, col, store))?;
    if let Some((parent, side, mut scaled)) = scaled {
        for (_, at) in &mut scaled {
            *at = match &remap {
                Some(remap) => ChildDecoder::marginal().remap(EncodedChildRef::from_raw(*at), remap).0,
                None => *at,
            };
        }
        tdd.levels[parent.idx()].settle_counted_side(side, &scaled);
        tdd.levels.mark_changed(parent);
    }

    // `t` now subsumes its children — free their dead stores (O(1)).
    free_subsumed_marginal_children(&mut tdd.levels, vtree, t);
    Ok(())
}

/// Where `t`'s parent has a count column, append to `col`, for each pair
/// of coefficient `c` above 1, the value of the node of `t` it names taken
/// `c` times, and return the parent, the side `t` is on and each such
/// pair's arena slot with the slot appended for it: a sum-out writes the
/// coefficients into the values it leaves the parent naming.
#[allow(clippy::type_complexity)]
fn scale_counted_parent<K: MarginalDomain>(
    eng: &Engine,
    tdd: &Tdd,
    vtree: &Vtree,
    t: VtreeIdx,
    col: &mut K::Col,
) -> Result<Option<(VtreeIdx, ChildSide, Vec<(usize, u32)>)>, OperationError> {
    let Some(parent) = vtree.node(t).parent() else { return Ok(None) };
    let level = &tdd.levels[parent.idx()];
    if level.pair_counts_column().is_none() {
        return Ok(None);
    }
    let side = ChildSide::of(vtree, parent, t);
    let mut scaled = Vec::new();
    for (slot, pair, c) in level.counted_slots() {
        let s = side.pick(pair.left, pair.right);
        debug_assert!(!s.is_reserved(), "a stored pair names a node");
        let at = K::push_multiple(eng, col, s.0 as usize, c)?
            .expect("a domain whose diagrams hold coefficients scales its values");
        eng.limits().try_push(&mut scaled, (slot, at as u32))?;
    }
    Ok(Some((parent, side, scaled)))
}

/// Install a streamed column without renumbering slots, then release its
/// children, with any column of theirs the apply kept in `computed`.
#[inline]
pub(crate) fn install_streamed<K: MarginalDomain>(
    levels: &mut [TddLevel],
    vtree: &Vtree,
    level: InternalLevel,
    col: K::Col,
    computed: &mut [Option<K::Col>],
    store: &K::Store,
) {
    let t = level.vtree_idx();
    assert_can_make_marginal(levels, vtree, t);
    computed[t.idx()] = K::commit_in_flight(levels, level, col, store);
    free_subsumed_marginal_children(levels, vtree, t);
    let (l, r) = vtree.children(t);
    computed[l.idx()] = None;
    computed[r.idx()] = None;
}

/// Where a [`cascade`] installs the columns it takes: a finished diagram, or
/// an apply's output levels while they are still being built.
pub(crate) trait InstallTarget {
    /// The levels, read for the marginality test on the way down.
    fn levels(&self) -> &[TddLevel];

    /// Install `col` as level `t`'s marginal store. `computed` is the
    /// cascade's column table, for a target that keeps a column there.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when `lim` refuses what a finished
    /// diagram's install reserves; `t` is then still structural.
    fn install<K: MarginalDomain>(
        &mut self,
        lim: &Limits,
        vtree: &Vtree,
        t: InternalLevel,
        col: K::Col,
        computed: &mut [Option<K::Col>],
        store: &K::Store,
    ) -> Result<(), OperationError>;
}

/// A finished diagram as a cascade's target, with the levels the cascade
/// made marginal, in install order.
pub(crate) struct Finished<'a> {
    pub(crate) eng: &'a Engine,
    pub(crate) tdd: &'a mut Tdd,
    pub(crate) made_marginal: &'a mut Vec<VtreeIdx>,
}

/// Installs through [`install_finished`], which dedups the column and
/// rewrites the parent's references.
impl InstallTarget for Finished<'_> {
    fn levels(&self) -> &[TddLevel] {
        &self.tdd.levels
    }

    fn install<K: MarginalDomain>(
        &mut self,
        _lim: &Limits,
        vtree: &Vtree,
        t: InternalLevel,
        col: K::Col,
        _computed: &mut [Option<K::Col>],
        store: &K::Store,
    ) -> Result<(), OperationError> {
        install_finished::<K>(self.eng, self.tdd, vtree, t, col, store)?;
        self.made_marginal.push(t.vtree_idx());
        Ok(())
    }
}

/// Installs through [`install_streamed`]: the parent is still being built, so
/// no reference is rewritten and nothing is refused.
impl InstallTarget for [TddLevel] {
    fn levels(&self) -> &[TddLevel] {
        self
    }

    fn install<K: MarginalDomain>(
        &mut self,
        _lim: &Limits,
        vtree: &Vtree,
        t: InternalLevel,
        col: K::Col,
        computed: &mut [Option<K::Col>],
        store: &K::Store,
    ) -> Result<(), OperationError> {
        install_streamed::<K>(self, vtree, t, col, computed, store);
        Ok(())
    }
}

/// Marginalize `t` and every still-structural internal level below it from
/// the columns an ensure walk left in `computed`, children before parents, so
/// both children of a level are marginal or leaves by the time it is
/// installed.
///
/// A level with no column in `computed` is left structural: the walk that
/// filled `computed` did not visit it.
///
/// The walk is a left-to-right postorder over the structural internal levels
/// under `t`, which follows parent links back up as [`walk_bottom_up`] does,
/// so that its stack does not grow with the depth of the vtree: a chain of
/// structural levels as long as the vtree is deep is cascaded through where a
/// target's descendants were carried into a conjunction unbuilt.
///
/// # Errors
///
/// The first refusal of an install ([`InstallTarget::install`]). The levels
/// installed before it stay installed, children before parents, as a cascade
/// from them would have left them; the level refused and those above it are
/// still structural.
///
/// [`walk_bottom_up`]: crate::value::walk_bottom_up
pub(crate) fn cascade<K: MarginalDomain, S: InstallTarget + ?Sized>(
    lim: &Limits,
    target: &mut S,
    vtree: &Vtree,
    t: VtreeIdx,
    computed: &mut [Option<K::Col>],
    store: &K::Store,
) -> Result<(), OperationError> {
    // A level is walked where it is internal and still structural; each is
    // asked when the walk reaches it, after its left sibling's subtree is
    // installed, as a recursion would ask it.
    let walked = |target: &S, u: VtreeIdx| {
        !vtree.node(u).is_leaf() && !target.levels()[u.idx()].is_marginal()
    };
    if !walked(target, t) {
        return Ok(());
    }
    let mut u = t;
    'down: loop {
        // Down to the first level whose children are both left alone.
        loop {
            let (left, right) = vtree.children(u);
            if walked(target, left) {
                u = left;
            } else if walked(target, right) {
                u = right;
            } else {
                break;
            }
        }
        // Install it, and climb while each level climbed to has its subtrees
        // done: from a left child, its sibling's subtree comes first.
        loop {
            if let Some(col) = computed[u.idx()].take() {
                let level = InternalLevel::new(vtree, u).expect("a walked level is internal");
                target.install::<K>(lim, vtree, level, col, computed, store)?;
            }
            if u == t {
                return Ok(());
            }
            let parent = vtree.node(u).parent().expect("a level under `t` has a parent");
            let (left, right) = vtree.children(parent);
            if u == left && walked(target, right) {
                u = right;
                continue 'down;
            }
            u = parent;
        }
    }
}

/// Free the per-node store of `parent`'s marginal children; call it at the
/// moment `parent` becomes marginal.
///
/// A marginal parent carries no pair lists, so nothing reads its children's
/// stores again. The integer store is emptied and the weighted column
/// cleared; either way the child's `slot_count()` then reports 0 while it stays
/// marginal. A weight-marginal leaf's column is left alone (invariant 11).
pub(crate) fn free_subsumed_marginal_children(
    levels: &mut [TddLevel],
    vtree: &Vtree,
    parent: VtreeIdx,
) {
    if vtree.node(parent).is_leaf() {
        return;
    }
    let (l, r) = vtree.children(parent);
    for c in [l.idx(), r.idx()] {
        crate::diagram::MarginalStorage::new(&mut levels[c])
            .clear(vtree.node(VtreeIdx(c as u32)).is_var_leaf());
    }
}

