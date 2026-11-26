//! A diagram on a wider vtree, read where it is.
//!
//! The wider vtree `U` holds the diagram's vtree up to pass-through nodes,
//! which have the diagram's variables under one child only, and free nodes,
//! which have none ([`Plan`]). The view gives each node of `U` the level the
//! diagram has there once placed: its own level at the image of one of its
//! nodes, a level built in the view, or the empty level a free node leaves.
//! The diagram itself is not changed. A placement
//! ([`crate::restructure::embed::place`]) is a view whose levels the result
//! takes; a conjunction onto `U` reads its plain operands through views and
//! moves or copies a level only when the result takes it
//! ([`super::held::Held::carry`]).
//!
//! A pass-through chain over a leaf that its reader names as `Pos` or `Neg`
//! holds the literals the reader names as its nodes, `Pos` first, so the own
//! level that reads the chain is renumbered: the view holds a copy of it, renumbered, in
//! place of the diagram's. So does an image whose inline counts a
//! pass-through over a region takes as nodes.

use std::sync::Arc;

use crate::Engine;
use crate::diagram::{
    return_levels,
    finish_sides_remap, plan_sides_remap, ChildPair, ChildSide, Dirty, EncodedChildRef, LooseLevels, NodeIdx, Sides, Tdd, TddLevel,
    TddNodeId, ValueRef,
};
use crate::limits::{Limits, OperationError};
use crate::restructure::embed::{image_above, literal_chain, moved_loose, Chain, Plan};
use crate::restructure::placement::{named_labels, push_free_level, PassThrough};
use crate::vtree::{Vtree, VtreeIdx};

/// Where the view finds the operand's level at a node of `U`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Slot {
    /// The operand's own level of this index.
    Own(u32),
    /// The view's level of this index.
    Built(u32),
    /// No variable of the operand is under the node.
    Free,
}

/// What a view is built in and gives back ([`View::build_in`]): its slot
/// table and its levels.
pub(crate) type ViewTables = (Vec<Slot>, Vec<TddLevel>);

/// The arena capacity the levels a view built keep for the next view.
const KEPT_ARENA_BYTES: u64 = 1 << 20;

/// The operand's levels as the conjunction on `U` reads them; see the
/// module documentation.
pub(crate) struct View {
    vtree: Arc<Vtree>,
    at: Vec<Slot>,
    /// The levels the view built, at the index their slot names: the node's
    /// own index where `by_node`, the result's level array of a placement;
    /// else the first `used`, then empty levels kept for reuse.
    built: Vec<TddLevel>,
    by_node: bool,
    used: usize,
    empty: TddLevel,
    output: TddNodeId,
    dirty: Dirty,
    /// The tops of the chains over a leaf read as literals, sorted.
    tops: Vec<VtreeIdx>,
    /// The levels [`View::pass_through`] built.
    reached: Vec<VtreeIdx>,
}
impl View {
    /// The view of `tdd`, a diagram that is not constant, on `into`, as
    /// `plan` embeds it. `tdd` is structural, or summed out at leaves of a
    /// projection only. Where `plan` mirrors an image, the view's level
    /// there is `tdd`'s own with the source node's sides, which
    /// [`View::level`] does not exchange, or a copy of it with the image's.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] when a buffer, a built level or the
    /// copy of the worklists is refused, and
    /// [`OperationError::MarginalLevel`] where a pass-through would carry a
    /// summed variable.
    pub(crate) fn build(eng: &Engine, tdd: &Tdd, into: &Arc<Vtree>, plan: &Plan) -> Result<View, OperationError> {
        Self::build_in(eng, tdd, into, plan, (Vec::new(), Vec::new())).map_err(|(error, _)| error)
    }

    /// [`View::build`] in `at`, a table every entry of which is
    /// [`Slot::Free`], grown to `into` where shorter, and of which only the
    /// entries of the nodes `plan` gives the operand's variables are written,
    /// building its levels in those of `built`, every one empty;
    /// [`View::release_kept`] clears both. Refused, both come back cleared.
    pub(crate) fn build_in(
        eng: &Engine,
        tdd: &Tdd,
        into: &Arc<Vtree>,
        plan: &Plan,
        (at, built): ViewTables,
    ) -> Result<View, (OperationError, ViewTables)> {
        Self::build_as(eng, tdd, into, plan, at, built, false)
    }

    /// [`View::build_in`] for a placement, which moves the worklists itself
    /// ([`reserve_moved`], [`moved_dirty`]): the view's are left empty. The
    /// view builds its levels in place in `levels`, the result's level array,
    /// of `into`'s length; refused, the array goes back to the pool.
    pub(crate) fn placing(
        eng: &Engine,
        tdd: &Tdd,
        into: &Arc<Vtree>,
        plan: &Plan,
        at: Vec<Slot>,
        levels: Vec<TddLevel>,
    ) -> Result<View, (OperationError, Vec<Slot>)> {
        debug_assert_eq!(levels.len(), into.num_nodes());
        Self::build_as(eng, tdd, into, plan, at, levels, true).map_err(|(error, (at, _))| (error, at))
    }

    fn build_as(
        eng: &Engine,
        tdd: &Tdd,
        into: &Arc<Vtree>,
        plan: &Plan,
        mut at: Vec<Slot>,
        built: Vec<TddLevel>,
        by_node: bool,
    ) -> Result<View, (OperationError, ViewTables)> {
        if at.len() < into.num_nodes()
            && let Err(error) = eng.limits().try_resize(&mut at, into.num_nodes(), Slot::Free)
        {
            if by_node {
                return_levels(eng, built);
                return Err((error, (at, Vec::new())));
            }
            return Err((error, (at, built)));
        }
        let mut view = View {
            vtree: Arc::clone(into),
            at,
            built,
            by_node,
            used: 0,
            empty: TddLevel::new(),
            output: TddNodeId { vtree: into.root(), local: tdd.output.local },
            dirty: Dirty::default(),
            tops: Vec::new(),
            reached: Vec::new(),
        };
        match view.fill(eng, tdd, into, plan, !by_node) {
            Ok(()) => Ok(view),
            Err(error) if view.by_node => {
                return_levels(eng, std::mem::take(&mut view.built));
                Err((error, view.release(plan)))
            }
            Err(error) => Err((error, view.release_kept(plan))),
        }
    }

    /// The view of `tdd` on `into` for a sweep that builds the levels at its
    /// pass-throughs itself: `at` holds the slot of each node `plan` gives
    /// the operand's variables, a pass-through's naming the level of the
    /// node its chain carries, and `passes` marks the pass-throughs
    /// ([`Held::passes`](super::held::Held::passes)). No level is built.
    /// Refused, `at` comes back cleared.
    pub(crate) fn passing(
        eng: &Engine,
        tdd: &Tdd,
        into: &Arc<Vtree>,
        plan: &Plan,
        at: Vec<Slot>,
        passes: &[bool],
    ) -> Result<View, (OperationError, Vec<Slot>)> {
        let mut view = View {
            vtree: Arc::clone(into),
            at,
            built: Vec::new(),
            by_node: false,
            used: 0,
            empty: TddLevel::new(),
            output: TddNodeId { vtree: into.root(), local: tdd.output.local },
            dirty: Dirty::default(),
            tops: Vec::new(),
            reached: Vec::new(),
        };
        if passes[into.root().idx()] {
            view.output.local = crate::diagram::NodeIdx(0);
        }
        // The tops of the chains over a leaf read as literals, whose readers
        // owe the inner pass where they owe the leaf pass (`moved_dirty`).
        let mut tops = Vec::new();
        let one = 1 << crate::diagram::ONE_LEAF_IDX.0;
        for &t in plan.cone_nodes() {
            if passes[t.idx()]
                && into.node(t).parent().is_none_or(|p| !passes[p.idx()])
                && view.literals(tdd, t.idx()).is_some_and(|rows| rows & one == 0)
                && let Err(error) = eng.limits().try_push(&mut tops, t)
            {
                return Err((error, view.release(plan).0));
            }
        }
        tops.sort_unstable();
        match copied_dirty(eng, &tdd.dirty, tdd.vtree(), into, plan, &tops) {
            Ok(mut dirty) => {
                // A pass over a leaf has a node for each of the leaf's labels,
                // of which its reader may name some only.
                let all: u8 = (1 << crate::diagram::LEAF_WIDTH) - 1;
                for &t in plan.cone_nodes() {
                    if passes[t.idx()] && view.literals(tdd, t.idx()).is_some_and(|rows| rows != all) {
                        dirty.add_loose(t.0);
                    }
                }
                view.dirty = dirty;
                Ok(view)
            }
            Err(error) => Err((error, view.release(plan).0)),
        }
    }

    /// The width of the operand at `t`, a node it passes through: one above
    /// its top, where it is read as its output only, a leaf's labels where
    /// `t` passes over a leaf.
    #[inline(always)]
    pub(crate) fn pass_width(&self, tdd: &Tdd, t: usize) -> usize {
        match self.at[t] {
            Slot::Own(s) => match s as usize {
                s if s == tdd.vtree().root().idx() => 1,
                s if s < tdd.vtree().num_leaf_nodes() => crate::diagram::LEAF_WIDTH,
                s => tdd.levels[s].slot_count(),
            },
            _ => self.level(tdd, t).slot_count(),
        }
    }

    /// The operand's output, where `t` passes to the operand's top: `t`
    /// reads the output as its one node.
    #[inline]
    pub(crate) fn top_output(&self, tdd: &Tdd, t: usize) -> Option<u32> {
        let top = tdd.vtree().root().idx() as u32;
        matches!(self.at[t], Slot::Own(s) if s == top).then_some(tdd.output.local.0)
    }

    /// Where `t`, a node the operand passes through, passes over a leaf
    /// below the operand's top, the labels of the leaf that reach a node,
    /// one bit each: those the level that reads the leaf names, the One
    /// label alone or the literals it names.
    pub(crate) fn literals(&self, tdd: &Tdd, t: usize) -> Option<u8> {
        let source = tdd.vtree();
        let Slot::Own(x) = self.at[t] else { return None };
        let x = VtreeIdx(x);
        if x.idx() >= source.num_leaf_nodes() || x == source.root() {
            return None;
        }
        let reader = source.node(x).parent().expect("a leaf below the top has a parent");
        let side = if source.children(reader).0 == x { ChildSide::Left } else { ChildSide::Right };
        Some(match named_labels(&tdd.levels[reader.idx()], side) {
            0 => 1 << crate::diagram::POS_LEAF_IDX.0 | 1 << crate::diagram::NEG_LEAF_IDX.0,
            labels => labels,
        })
    }

    /// Whether the operand has no variable under `t`.
    #[inline]
    pub(crate) fn is_free(&self, t: usize) -> bool {
        matches!(self.at[t], Slot::Free)
    }

    /// Where the view finds each level, the levels it built, the output and
    /// the sorted tops of the chains over a leaf read as literals.
    pub(crate) fn into_parts(self) -> (Vec<Slot>, Vec<TddLevel>, TddNodeId, Vec<VtreeIdx>) {
        (self.at, self.built, self.output, self.tops)
    }

    /// [`View::release`] with every level empty again, for the next view.
    pub(crate) fn release_kept(mut self, plan: &Plan) -> ViewTables {
        let mut room = KEPT_ARENA_BYTES;
        for level in &mut self.built[..self.used] {
            crate::diagram::reset_level(level, &mut room);
        }
        self.release(plan)
    }

    /// The tables of [`View::build_in`], every entry free; the levels as the
    /// view left them.
    pub(crate) fn release(mut self, plan: &Plan) -> ViewTables {
        for &d in &plan.embedding.levels {
            self.at[d.idx()] = Slot::Free;
        }
        for &t in plan.cone_nodes().iter().chain(&self.reached) {
            self.at[t.idx()] = Slot::Free;
        }
        if plan.cone_nodes().is_empty() {
            self.at.clear();
        }
        (self.at, self.built)
    }

    fn fill(&mut self, eng: &Engine, tdd: &Tdd, into: &Arc<Vtree>, plan: &Plan, worklists: bool) -> Result<(), OperationError> {
        let lim = eng.limits();
        let view = self;
        for (s, &d) in plan.embedding.levels.iter().enumerate() {
            view.at[d.idx()] = Slot::Own(s as u32);
        }
        if !view.by_node
            && let Some(more) = (2 * plan.pass_throughs).checked_sub(view.built.len())
        {
            // A pass-through, and at most one renumbered copy for each.
            lim.reserve_exact(&mut view.built, more)?;
        }
        let mut literal_tops = Vec::new();
        let mut gate = lim.gate();
        for &t in plan.pass_throughs(into) {
            gate.poll(1)?;
            let (left, _) = into.children(t);
            let free_side = if plan.is_free(left) { ChildSide::Left } else { ChildSide::Right };
            let through = PassThrough::new(into, t, free_side, |c| view.level(tdd, c.idx()).slot_count());
            let carries = into.node(through.carries);
            if carries.is_region() {
                view.pass_over_region(lim, tdd, plan, t, &through)?;
                continue;
            }
            let chain = match carries.is_leaf() {
                false => None,
                true if view.level(tdd, through.carries.idx()).is_marginal() => {
                    return Err(marginal_leaf(plan, through.carries));
                }
                true => {
                    let named = |p: VtreeIdx, side: ChildSide| named_labels(view.level(tdd, p.idx()), view.oriented(plan, p, side));
                    let chain = literal_chain(into, (|p| plan.covered_by(p).is_some(), |p| plan.is_free(p)), named, tdd.output.local, t);
                    match chain {
                        Chain::Literals(top, labels) => lim.try_push(&mut literal_tops, (top, labels))?,
                        Chain::Output(_) => view.output.local = NodeIdx(0),
                        Chain::One => {}
                    }
                    Some(chain)
                }
            };
            through.fill(lim, view.slot_mut(lim, t)?, chain.as_ref().map(Chain::labels))?;
        }
        gate.flush()?;
        view.renumber(lim, tdd, plan, &literal_tops)?;
        let literal_tops = chain_tops(lim, &literal_tops)?;
        match worklists {
            true => view.dirty = copied_dirty(eng, &tdd.dirty, tdd.vtree(), into, plan, &literal_tops)?,
            false => view.tops = literal_tops,
        }
        Ok(())
    }

    /// Build the pass-through at `t`, a node the plan left free on the
    /// chain from the operand's top toward the root ([`Plan::cone`]), over
    /// its child on that chain, which the view gives a level already.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] when the level or a table cannot grow.
    #[cold]
    #[inline(never)]
    pub(crate) fn pass_through(&mut self, lim: &Limits, tdd: &Tdd, t: VtreeIdx) -> Result<(), OperationError> {
        let (left, _) = self.vtree.children(t);
        let free_side = match self.at[left.idx()] {
            Slot::Free => ChildSide::Left,
            _ => ChildSide::Right,
        };
        let through = PassThrough::new(&self.vtree, t, free_side, |c| self.level(tdd, c.idx()).slot_count());
        debug_assert!(!through.carries_leaf, "a cone plan builds the chain's level over a leaf");
        lim.try_push(&mut self.reached, t)?;
        let level = self.slot_mut(lim, t)?;
        if through.width > 0 {
            through.build(lim, level)?;
        }
        level.close();
        level.close_held_pairs();
        Ok(())
    }

    /// The levels [`View::pass_through`] built, bottom-up.
    pub(crate) fn reached(&self) -> &[VtreeIdx] {
        &self.reached
    }

    /// The side of the level the view gives at `t` that reads `t`'s child
    /// on `side`: the other one where `t` mirrors its source node and the
    /// view reads the operand's own level, whose sides are the source's.
    #[inline]
    fn oriented(&self, plan: &Plan, t: VtreeIdx, side: ChildSide) -> ChildSide {
        match self.at[t.idx()] {
            Slot::Own(_) if plan.is_mirrored(t) => side.pick(ChildSide::Right, ChildSide::Left),
            _ => side,
        }
    }

    /// The view's level at `t`, where it builds it: the one it built there
    /// before, if any, else an empty level, the result's in a placement.
    #[inline(always)]
    fn slot_mut(&mut self, lim: &Limits, t: VtreeIdx) -> Result<&mut TddLevel, OperationError> {
        let b = match self.at[t.idx()] {
            Slot::Built(b) => b as usize,
            _ if self.by_node => t.idx(),
            _ => {
                if self.used == self.built.len() {
                    lim.try_push(&mut self.built, TddLevel::new())?;
                }
                self.used += 1;
                self.used - 1
            }
        };
        self.at[t.idx()] = Slot::Built(b as u32);
        Ok(&mut self.built[b])
    }

    /// The view's level at the image `t`, with `t`'s sides, for the view to
    /// change: the one it built there, else a copy of the operand's.
    fn reader_mut(&mut self, lim: &Limits, tdd: &Tdd, plan: &Plan, t: VtreeIdx) -> Result<&mut TddLevel, OperationError> {
        let own = match self.at[t.idx()] {
            Slot::Own(s) => Some(s as usize),
            _ => None,
        };
        let level = self.slot_mut(lim, t)?;
        if let Some(s) = own {
            tdd.levels[s].try_clone_over(lim, 0, 0, level)?;
            if plan.is_mirrored(t) {
                level.swap_sides();
            }
        }
        Ok(level)
    }

    /// Build the pass-through at `t` over the region `through` carries: a
    /// node per slot of the region at the same index. Where the region holds
    /// counts and an image reads it through the chain, one more node per
    /// distinct inline value that image holds on that side, which the
    /// image's copy in the view names instead.
    #[cold]
    #[inline(never)]
    fn pass_over_region(&mut self, lim: &Limits, tdd: &Tdd, plan: &Plan, t: VtreeIdx, through: &PassThrough) -> Result<(), OperationError> {
        let region = self.level(tdd, through.carries.idx());
        let counts = region.is_marginal() && !region.is_weight_marginal();
        let reader = image_above(&self.vtree, plan, t).filter(|_| counts);
        let decoder = crate::diagram::ChildDecoder::marginal();
        let inline_value = |r: EncodedChildRef| !r.is_reserved() && matches!(decoder.value(r), ValueRef::Inline(_));
        let mut inline = Vec::new();
        let mut value_refs = None;
        if let Some((parent, side)) = reader {
            let read = self.level(tdd, parent.idx());
            let read_side = self.oriented(plan, parent, side);
            value_refs = Some(read.has_value_refs(read_side));
            read.try_for_each_node_ignoring_counts(0..read.nodes().len(), |_, pairs| -> Result<(), OperationError> {
                for pair in pairs {
                    let r = read_side.pick(pair.left, pair.right);
                    if inline_value(r) {
                        lim.try_push(&mut inline, r)?;
                    }
                }
                Ok(())
            })?;
        }
        inline.sort_unstable_by_key(|r| r.0);
        inline.dedup();
        let free_side = through.free_side;
        let level = self.slot_mut(lim, t)?;
        for (left, right) in through.pairs() {
            level.push_node(lim, &[ChildPair::new(left, right)])?;
        }
        for &value in &inline {
            let (left, right) = free_side.pick((through.one, NodeIdx(value.0)), (NodeIdx(value.0), through.one));
            level.push_node(lim, &[ChildPair::new(left, right)])?;
        }
        if let Some(value_refs) = value_refs {
            level.set_has_value_refs(free_side.pick(ChildSide::Right, ChildSide::Left), value_refs);
        }
        level.close();
        level.close_held_pairs();
        let (Some((parent, side)), false) = (reader, inline.is_empty()) else { return Ok(()) };
        let copy = self.reader_mut(lim, tdd, plan, parent)?;
        let width = through.width as u32;
        crate::diagram::for_each_side_ref_mut(lim, copy, side, |r| {
            if inline_value(EncodedChildRef(*r)) {
                let at = inline.binary_search_by_key(r, |v| v.0).expect("an inline value of the reader was collected");
                *r = width + at as u32;
            }
        })?;
        copy.set_has_value_refs(side, false);
        copy.close();
        copy.close_held_pairs();
        Ok(())
    }

    /// Point the readers of the chain tops `tops`, each with the literals
    /// its chain holds, at the chains' nodes ([`Chain::remap`]): each
    /// reader a renumbered copy of its own level.
    fn renumber(&mut self, lim: &Limits, tdd: &Tdd, plan: &Plan, tops: &[(VtreeIdx, u8)]) -> Result<(), OperationError> {
        if tops.is_empty() {
            return Ok(());
        }
        let vtree = Arc::clone(&self.vtree);
        for (parent, moving) in chain_readers(lim, &vtree, tops)? {
            let (left, right) = vtree.children(parent);
            let decoders = Sides {
                left: self.level(tdd, left.idx()).child_decoder(),
                right: self.level(tdd, right.idx()).child_decoder(),
            };
            read_chain_nodes(lim, self.reader_mut(lim, tdd, plan, parent)?, moving, decoders)?;
        }
        Ok(())
    }

    /// The vtree the view is on.
    #[inline]
    pub(crate) fn vtree(&self) -> &Arc<Vtree> {
        &self.vtree
    }

    /// The operand's output on the view's vtree.
    #[inline]
    pub(crate) fn output(&self) -> TddNodeId {
        self.output
    }

    /// The operand's worklists on the view's vtree.
    #[inline]
    pub(crate) fn dirty(&self) -> &Dirty {
        &self.dirty
    }

    /// The widest level the view built.
    pub(crate) fn built_width(&self) -> usize {
        debug_assert!(!self.by_node, "a placement's view is not conjoined");
        self.built[..self.used].iter().map(TddLevel::slot_count).max().unwrap_or(0)
    }

    /// The level of `tdd`, the operand, at node `t` of the view's vtree.
    #[inline(always)]
    pub(crate) fn level<'a>(&'a self, tdd: &'a Tdd, t: usize) -> &'a TddLevel {
        match self.at[t] {
            Slot::Own(s) => &tdd.levels[s as usize],
            Slot::Built(b) => &self.built[b as usize],
            Slot::Free => &self.empty,
        }
    }

    /// The level at `t` where the view holds it, `Err` with the operand's
    /// own index where the operand does, `Ok(None)` where `t` is free.
    #[inline]
    pub(crate) fn held_mut(&mut self, t: usize) -> Result<Option<&mut TddLevel>, usize> {
        match self.at[t] {
            Slot::Own(s) => Err(s as usize),
            Slot::Built(b) => Ok(Some(&mut self.built[b as usize])),
            Slot::Free => Ok(None),
        }
    }

    /// Put the level at the free node `t` into `out`, which is empty.
    #[inline]
    pub(crate) fn build_free(&self, t: usize, out: &mut TddLevel) {
        push_free_level(out, &self.vtree, VtreeIdx(t as u32));
    }
}

/// The tops of `tops`, chain tops with the literals each chain holds,
/// sorted.
pub(crate) fn chain_tops(lim: &Limits, tops: &[(VtreeIdx, u8)]) -> Result<Vec<VtreeIdx>, OperationError> {
    let mut out = Vec::new();
    lim.reserve_exact(&mut out, tops.len())?;
    out.extend(tops.iter().map(|&(top, _)| top));
    out.sort_unstable();
    Ok(out)
}

/// The levels of `vtree` that read the chain tops `tops`, each once, with
/// the literals the chain it reads on each side holds, none on a side that
/// reads no chain.
pub(crate) fn chain_readers(lim: &Limits, vtree: &Vtree, tops: &[(VtreeIdx, u8)]) -> Result<Vec<(VtreeIdx, Sides<u8>)>, OperationError> {
    let mut parents: Vec<(VtreeIdx, Sides<u8>)> = Vec::new();
    lim.reserve_exact(&mut parents, tops.len())?;
    for &(top, labels) in tops {
        let parent = vtree.node(top).parent().expect("a chain that reaches the root reads no level");
        let sides = match vtree.children(parent).0 == top {
            true => Sides { left: labels, right: 0 },
            false => Sides { left: 0, right: labels },
        };
        parents.push((parent, sides));
    }
    parents.sort_unstable_by_key(|&(parent, _)| parent.0);
    parents.dedup_by(|later, kept| {
        let same = later.0 == kept.0;
        if same {
            kept.1 = Sides { left: kept.1.left | later.1.left, right: kept.1.right | later.1.right };
        }
        same
    });
    Ok(parents)
}

/// Point the references of `level` on its sides that read a chain over a
/// leaf, `moving` giving the literals each such chain holds, at the chain's
/// nodes ([`Chain::remap`]); `decoders` are its children's levels'.
pub(crate) fn read_chain_nodes(
    lim: &Limits,
    level: &mut TddLevel,
    moving: Sides<u8>,
    decoders: Sides<crate::diagram::ChildDecoder>,
) -> Result<(), OperationError> {
    let side = |left: bool| Sides { left, right: !left };
    let passes: &[(Sides<bool>, u8)] = match (moving.left, moving.right) {
        (0, labels) => &[(side(false), labels)],
        (labels, 0) => &[(side(true), labels)],
        (left, right) if left == right => &[(Sides { left: true, right: true }, left)],
        (left, right) => &[(side(true), left), (side(false), right)],
    };
    for &(sides, labels) in passes {
        let remap = Chain::remap(labels);
        let planned = plan_sides_remap(lim, level, sides, decoders, &remap)?;
        finish_sides_remap(level, planned, sides, decoders, &remap);
    }
    level.forget_held_pairs();
    level.close();
    level.settle_held_pairs();
    Ok(())
}

/// The refusal of a pass-through over the leaf `carried` that holds a summed
/// variable, whose values live in its parent's references, which a new
/// parent between them does not take.
#[cold]
fn marginal_leaf(plan: &Plan, carried: VtreeIdx) -> OperationError {
    OperationError::MarginalLevel(plan.covered_by(carried).unwrap_or(carried))
}

/// Ready `carried`, the worklists of a diagram on `source`, for
/// [`moved_dirty`]: room for the inner pass's share of the leaf pass's, and
/// the room for the listed loose levels, returned, where some are listed.
pub(crate) fn reserve_moved(eng: &Engine, carried: &mut Dirty, source: &Vtree) -> Result<Vec<u32>, OperationError> {
    carried.reserve_leaf_owes_inner(eng)?;
    listed_room(eng, carried.loose(), source)
}

fn listed_room(eng: &Engine, loose: Option<&LooseLevels>, source: &Vtree) -> Result<Vec<u32>, OperationError> {
    let mut listed = Vec::new();
    if loose.is_some_and(|loose| !loose.is_empty()) {
        // `moved_loose` lists at most the two children of each image of an
        // internal level.
        eng.limits().reserve_exact(&mut listed, 2 * source.internal_bottomup_slice().len())?;
    }
    Ok(listed)
}

/// `carried`, readied by [`reserve_moved`] with the room `listed`, moved
/// from `source` onto `into` as [`crate::restructure::embed::place`] moves
/// worklists; `placed` is the image of each source node and the images
/// that are mirrored, `tops` the sorted tops of the chains over a leaf read
/// as literals, whose readers owe the inner pass where they owe the leaf
/// pass.
pub(crate) fn moved_dirty(
    mut carried: Dirty,
    listed: Vec<u32>,
    (source, into): (&Vtree, &Vtree),
    placed: (&[VtreeIdx], impl Fn(VtreeIdx) -> bool),
    tops: &[VtreeIdx],
) -> Dirty {
    let loose = carried.take_loose();
    carried.remap_keeping(placed.0, keeps_fused(source, into, placed.0));
    finish_moved(&mut carried, loose.as_deref(), listed, (source, into), placed, tops);
    carried
}

/// [`moved_dirty`] of a copy of `from`, renamed as it is copied.
pub(crate) fn copied_dirty(
    eng: &Engine,
    from: &Dirty,
    source: &Vtree,
    into: &Vtree,
    plan: &Plan,
    tops: &[VtreeIdx],
) -> Result<Dirty, OperationError> {
    let map = &plan.embedding.levels;
    let mut carried = from.remapped_on(eng, map, !tops.is_empty(), keeps_fused(source, into, map))?;
    let listed = listed_room(eng, from.loose(), source)?;
    finish_moved(&mut carried, from.loose(), listed, (source, into), (&plan.embedding.levels, |t| plan.is_mirrored(t)), tops);
    Ok(carried)
}

/// Whether the fusion record (`Dirty::is_fused`) of the internal level `s` of
/// `source` holds of its image under `map`: where the image's children are
/// the images of `s`'s, the image is `s`'s level, its sides perhaps swapped,
/// with the same refs. A pass-through under the image reads the refs into
/// it through a chain.
pub(crate) fn keeps_fused<'a>(source: &'a Vtree, into: &'a Vtree, map: &'a [VtreeIdx]) -> impl Fn(usize) -> bool + 'a {
    move |s| {
        let s = VtreeIdx(s as u32);
        let (left, right) = source.children(s);
        let (a, b) = into.children(map[s.idx()]);
        (a, b) == (map[left.idx()], map[right.idx()]) || (a, b) == (map[right.idx()], map[left.idx()])
    }
}

/// The steps of [`moved_dirty`] after the lists are renamed.
fn finish_moved(
    carried: &mut Dirty,
    loose: Option<&LooseLevels>,
    mut listed: Vec<u32>,
    (source, into): (&Vtree, &Vtree),
    placed: (&[VtreeIdx], impl Fn(VtreeIdx) -> bool),
    tops: &[VtreeIdx],
) {
    if !tops.is_empty() {
        carried.leaf_owes_inner(|t| {
            let (left, right) = into.children(VtreeIdx(t));
            tops.binary_search(&left).is_ok() || tops.binary_search(&right).is_ok()
        });
    }
    carried.dedup_above(into.num_nodes());
    if let Some(loose) = loose {
        moved_loose(source, into, placed, loose, &mut listed);
        carried.set_loose(Some(listed));
    }
}
