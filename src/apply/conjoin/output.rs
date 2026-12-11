//! Writing a finished level of the output diagram.

use crate::apply::conjoin::held::Held;
use super::*;

/// Drop the arenas of a level's operand children before the level's own
/// reserve fires, so the allocator can reuse their slabs: an owned
/// operand's; a borrowed one is the caller's.
///
/// Sound because the sweep reads finished children only through the width
/// snapshots taken at setup, never through their arenas; the drop keeps
/// `marginal_counts`, so `is_marginal()` stays accurate.
pub(super) fn drop_dead_children(f: &mut Held<'_>, g: &mut Held<'_>, shape: LevelShape) {
    let (li, ri) = (shape.left.idx(), shape.right.idx());
    f.each_level_mut([li, ri], drop_dead_operand_level);
    g.each_level_mut([li, ri], drop_dead_operand_level);
}

/// Drop the `nodes`, `pairs` and `ranges` arenas of one operand level.
#[inline]
fn drop_dead_operand_level(level: &mut crate::diagram::TddLevel) {
    // Arenas that together fit one `Vec` minimum allocation return no slab the
    // output reserve could use; exact capacities, so the test never misfires.
    let bytes = level.node_capacity() * std::mem::size_of::<EncodedNode>()
        + level.pairs.capacity() * std::mem::size_of::<ChildPair>()
        + level.ranges.capacity() * std::mem::size_of::<crate::diagram::PairRange>();
    // `dead_pairs` counts garbage in `pairs`, so it is zeroed only where
    // `pairs` is emptied.
    if bytes <= 64 { return; }
    level.nodes = Default::default();
    level.pairs = Default::default();
    level.ranges = Default::default();
    // No arena left to sweep, so no garbage to remember.
    level.dead_pairs = 0;
}

/// Mark a level's pass-through inline-emit flags.
///
/// If this level was built via pass-through, its marginal-side pair fields hold
/// inline counts carried verbatim from the carrier operand (already emitted),
/// not fresh slots. Mark them so the end-of-apply tagger's emit arm skips
/// re-emitting (which would misread an inline count as a slot index →
/// miscount). A level that became marginal during its build had its markers
/// reset by `become_marginal` and has no structural pairs to describe, so it
/// is left alone.
///
/// Shared by the general per-level tail (`finalize_level`) and the sparse
/// one-marginal-child route, which returns before that tail runs.
pub(super) fn mark_passthrough_inlined(level: &mut TddLevel, passthrough: Sides<bool>) {
    if level.is_marginal() { return; }
    if passthrough.left { level.set_has_value_refs(ChildSide::Left, true); }
    if passthrough.right { level.set_has_value_refs(ChildSide::Right, true); }
}

/// The fewest pairs in its arena for which a sweep closes a level as it
/// finishes it ([`finalize_level`]); smaller levels are closed at the seat.
/// A close reads every node, and the fit of a level whose nodes hold one pair
/// each, kept in the node words with an empty arena, costs more per byte it
/// frees than the stored level costs to keep until the seat; a sweep stopped
/// before its seat never reads it again.
pub(super) const CLOSE_IN_SWEEP_PAIRS: usize = 1 << 20;

/// Per-level tail after the cell-build route dispatch: stream commit,
/// `live_counts` update, grid tagging, `shrink_arrays`, the output-pair meter,
/// the pass-through inline-emit flags, and, where `close` holds, the close of
/// the level ([`TddLevel::close`]).
///
/// A complete level keeps no grid while the arena bumps: its readers take
/// its cells by arithmetic or write them again in cell order. `written`
/// says the build wrote the grid; a build that did not writes only
/// complete levels.
///
/// `close` holds for a level of the plain dense routes in a sweep with no
/// filter and no memory bound. After its build such a level is read only
/// through its parent's grid and, at the seat, as a whole, so it can hold
/// the description of its pairs from here on. It is closed when its arena
/// holds [`CLOSE_IN_SWEEP_PAIRS`] pairs or more: the sweep then keeps stored
/// only the levels that fit no description, the small ones and the level it
/// is building. The node count and the arena's length and capacity read as
/// before, and the close charges nothing.
#[expect(clippy::too_many_arguments)]
pub(super) fn finalize_level(
    eng: &Engine,
    stream_state: Option<StreamLevelState>,
    shape: LevelShape,
    output_grid_base: GridBase,
    passthrough: Sides<bool>,
    (close, written): (bool, bool),
    run: &mut ApplyRun,
    sweep: &mut Sweep<'_>,
) {
    let (t, t_idx) = (shape.t, shape.t.idx());
    let ApplyRun { levels, products, stream_cache, .. } = run;
    // Commit streaming-marginal emit: convert the level to `marginal_counts`,
    // before the `levels[t_idx]` reborrows below.
    if let Some(st) = stream_state {
        commit_stream_state(eng, st, t, sweep.vtree, levels, stream_cache, sweep.ws);
    }

    // Record live count for parent density checks (only when sparse mode possible).
    // Use `slot_count()` so streaming-marginal levels (nodes.len() == 0 after
    // `become_marginal`) report their actual alive-cell count.
    if products.arena.is_bump() {
        products.record_live(t_idx, levels[t_idx].slot_count());
    }
    // Dense emit wrote `node_idx` in row-major order keyed by `nodes.len()` at
    // each emission, so live cells are strictly monotone.
    match written {
        true => products.arena.set_dense(t_idx, output_grid_base),
        false => products.arena.set_sparse(t_idx),
    }
    // And so a level with a node in every cell is complete; a summed
    // level's slots are numbered as the nodes would be.
    let (f_width, g_width) = (shape.f.here, shape.g.here);
    products.note_built(t_idx, f_width, g_width, levels[t_idx].slot_count());
    debug_assert!(written || products.is_complete(t_idx), "level {t_idx} has neither a grid nor every cell");
    if products.is_complete(t_idx) && products.arena.is_bump() && !complete_grids_kept() {
        products.arena.free(output_grid_base, f_width * g_width);
        products.arena.set_sparse(t_idx);
        note_ungridded();
    }

    levels[t_idx].shrink_arrays();

    mark_passthrough_inlined(&mut levels[t_idx], passthrough);

    if close {
        close_in_sweep(levels, products, shape);
    }
}

/// Close level `shape.t` into the description of its pairs where its arena
/// holds [`CLOSE_IN_SWEEP_PAIRS`] pairs or more and they fit one.
pub(super) fn close_in_sweep(levels: &mut [TddLevel], products: &super::products::Products, shape: LevelShape) {
    let level = &mut levels[shape.t.idx()];
    if level.pairs.stored_vec_len() < close_in_sweep_pairs() {
        return;
    }
    let stored = level.pairs.implicit().is_none();
    level.close();
    if stored && level.pairs.implicit().is_some() {
        let complete = |c: VtreeIdx| products.is_complete(c.idx());
        note_closed_in_sweep(!(complete(shape.left) && complete(shape.right)));
    }
}

/// The conjunction's output local index, or `None` when the product is false.
///
/// Three cases by how the root level was processed:
/// - Dense grid: O(1) lookup in the slab.
/// - Ungridded with a product list: scan the list for the (left_out, right_out) entry.
/// - Ungridded identity: pass through the non-identity operand's output.
///
/// `None` when the grid says so (a `NO_PRODUCT` cell, or no product-list
/// entry) and also when the root level holds no slot at all, where the grid
/// branch reads a cell no producer wrote; the width test below rejects the
/// index in that case, so a `Some` always names an existing slot.
pub(super) fn compute_apply_output(
    f: &Held<'_>,
    g: &Held<'_>,
    run: &ApplyRun,
    vtree: &crate::vtree::Vtree,
) -> Option<NodeIdx> {
    if run.stopped {
        return Some(f.output().local);
    }
    let out_ti = f.output().vtree.idx();
    let out_local = run.products.lookup(out_ti, f.output().local.0, g.output().local.0,
        run.g_widths[out_ti], run.g_identity[out_ti], run.f_identity[out_ti])?;
    // Mirror the later passes' indexing exactly: effective width is
    // `LEAF_WIDTH` for a leaf root and the level's own width otherwise — the
    // same quantity `prune`/`minimize` index their remap arena by.
    let eff_width = if vtree.node(crate::vtree::VtreeIdx(out_ti as u32)).is_leaf() {
        crate::diagram::LEAF_WIDTH
    } else {
        run.levels[out_ti].slot_count()
    };
    if out_local != ZERO && (out_local.0 as usize) >= eff_width {
        return None;
    }
    Some(out_local)
}
