//! One level of the bottom-up conjunction, built on the route the driver's
//! `build_level` chose: the sparse level ([`run_sparse_level`]), the dense,
//! marginal-child and streaming levels ([`build_level_dense`]), and the root
//! a count folds instead of building ([`count_sparse_root`]).

use crate::apply::conjoin::held::Held;
use super::Sweep;
use crate::Engine;
use crate::apply::conjoin::cell::{GROUPED_MIN_PAIRS, Grouping, with_summed_lookups};
use crate::apply::conjoin::grid_arena::grid_cells;
use crate::apply::conjoin::price::{built_pairs, census, emit_pair_bound, price_sparse_level};
use crate::apply::conjoin::*;
use crate::diagram::ChildSide;

/// One level's build decision: its shape, the route chosen for it, and the
/// marginal plan the route was chosen on.
#[derive(Clone, Copy)]
pub(super) struct LevelBuild<'w> {
    pub(super) shape: LevelShape,
    pub(super) route: Route,
    pub(super) plan: MarginalPlan,
    /// A spine level folded on its wanted cells only.
    pub(super) wanted: Option<&'w super::wanted::Wanted>,
    pub(super) counting: Counting,
}

/// How a level gets the operands' pair coefficients.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Counting {
    /// No operand level has any.
    Off,
    /// The driver puts them on after the build ([`super::super::counted::multiply_level`]).
    After,
    /// They are f's, and the build writes them where its kernel can
    /// ([`run_counted_rows`], the sparse-marginal rows); where it cannot,
    /// as [`Counting::After`].
    Emit,
    /// The level is summed out on the stream route, only f's level has
    /// them, and each cell's value takes them ([`run_level_rows_stream_count`]).
    /// A spine level folded on its wanted cells hands each of those cells,
    /// with its row, to the same sink, and its wanted sets, which read which
    /// pairs a node has and not how many times, are those of the expansion.
    Fold,
}

/// Run the sparse scatter pipeline for a level [`Route::Sparse`] was chosen
/// for: build the joined children's product lists, scatter-filter-dedup over
/// the live products, and record the result.
///
/// A pass-through side in `plan` is carried rather than joined, so it needs
/// no product list, and the level's fields on that side are marked inline
/// for the end-of-apply tagger, as [`Route::SparseMarg`] marks them. A
/// complete child is joined by arithmetic ([`complete_side`]), and needs no
/// product list either.
pub(super) fn run_sparse_level(
    eng: &Engine,
    run: &mut ApplyRun,
    f: &mut Held<'_>,
    g: &Held<'_>,
    shape: LevelShape,
    plan: &MarginalPlan,
    counted: bool,
) -> Result<(), OperationError> {
    let LevelShape {
        t,
        left,
        right,
        g: gw,
        ..
    } = shape;
    let (ti, li, ri) = (t.idx(), left.idx(), right.idx());
    let passthrough = Passthrough::of(plan.sides);
    let carried = |side| passthrough.is_some_and(|p| p.side == side);
    let complete = complete_side(run, f.vtree(), shape, passthrough);
    let unlisted = |side| carried(side) || complete.is_some_and(|c| c.side == side);
    // Ensure the joined children have product lists for the scatter pipeline.
    if !unlisted(ChildSide::Left) {
        run.ensure_product_list_for_child(eng, li)?;
    }
    if !unlisted(ChildSide::Right) {
        run.ensure_product_list_for_child(eng, ri)?;
    }

    // Priced with its children's lists in hand, before the scatter claims
    // anything: a level that cannot fit is refused here, named.
    let priced = price_sparse_level(
        eng.limits(),
        run,
        (f, g),
        shape,
        (passthrough, complete),
    )?;

    use crate::apply::conjoin::counted;
    // Where f's coefficients are read at the f pair the walk names for each
    // product pair ([`counted::FPairs`]).
    let counts = counted.then(|| {
        let leaf = counted::leaf_side(f.vtree(), shape);
        (leaf, counted::whole_at(eng.limits(), run, (f, g), ti))
    });
    let placed = counts.is_some_and(|(leaf, whole)| counted::placed_at(f, ti, whole.0, leaf));
    let mut f_pairs = match counts {
        Some(_) => std::mem::take(&mut run.lists.f_pairs),
        None => counted::FPairs::default(),
    };

    let identity = Sides {
        left: Operands {
            f: run.f_identity[li],
            g: run.g_identity[li],
        },
        right: Operands {
            f: run.f_identity[ri],
            g: run.g_identity[ri],
        },
    };
    let (lists, cells) = run.products.lists_with_cells(
        li,
        ri,
        ti,
        Sides {
            left: gw.left,
            right: gw.right,
        },
        identity,
    );
    let marginal = run.entry_marginality.any() || run.built_marginal;
    let (made, held) = apply_sparse_level(
        eng,
        shape,
        (f, g),
        (run.levels, marginal),
        (lists, cells),
        (run.thresholds, placed.then_some(&mut f_pairs)),
        (passthrough, complete),
    )?;
    if let Some((leaf, whole)) = counts {
        let f_level = (made != Made::F).then(|| f.level(ti));
        let at = f_pairs.placed.then_some(&f_pairs.at[..]);
        counted::multiply_level(eng.limits(), run, (f_level, g.level(ti)), whole, (shape, leaf), at)?;
        f_pairs.at.clear();
        f_pairs.placed = false;
        run.lists.f_pairs = f_pairs;
    }
    if held {
        run.lists.outer_held.push(ti);
    }
    // A sweep that gives its operands back when refused gives f the nodes
    // and arena the level took from it.
    if made == Made::F && run.restoring {
        run.lists.lent.push(ti);
    }
    if made != Made::Written {
        run.lists.as_operand.push((ti, 1));
        crate::apply::conjoin::note_as_operand(ti, true);
    }
    debug_assert!(
        // Equal products collected into one pair, and counts folded into
        // values, leave fewer pairs than the price.
        priced.is_none_or(|p| p.admits(built_pairs(&run.levels[ti])) || (f.vtree().counted() && built_pairs(&run.levels[ti]) <= p.count)),
        "level {ti} holds {} pairs where its count found {priced:?}",
        built_pairs(&run.levels[ti]),
    );
    run.products.finish_sparse(&mut run.levels[ti], ti);
    mark_passthrough_inlined(
        &mut run.levels[ti],
        Sides {
            left: carried(ChildSide::Left),
            right: carried(ChildSide::Right),
        },
    );
    Ok(())
}

/// The child a sparse level joins by arithmetic rather than through its
/// product list ([`Complete`]): an internal child that is complete and has no
/// list yet, whose list would name every cell of its grid where the level
/// meets only the cells its operands' pairs name. None beside a pass-through side
/// or a leaf child, which take the leaf arm's inner side themselves; or where
/// an operand is constant-true over the child, whose list is no wider than
/// the other operand's level there. Of two such children, the one with the
/// wider grid is read by arithmetic and the other listed.
pub(super) fn complete_side(
    run: &ApplyRun,
    vtree: &crate::vtree::Vtree,
    shape: LevelShape,
    passthrough: Option<Passthrough>,
) -> Option<Complete> {
    let LevelShape {
        left,
        right,
        f: fw,
        g: gw,
        ..
    } = shape;
    if passthrough.is_some()
        || vtree.node(left).is_leaf()
        || vtree.node(right).is_leaf()
        || complete_sides_listed()
    {
        return None;
    }
    let open = |c: VtreeIdx| {
        let i = c.idx();
        run.products.is_complete(i)
            && !run.products.has_list(i)
            && !run.f_identity[i]
            && !run.g_identity[i]
    };
    let cells = |f_width: usize, g_width: usize| f_width as u128 * g_width as u128;
    let side = match (open(left), open(right)) {
        (true, true) if cells(fw.left, gw.left) >= cells(fw.right, gw.right) => ChildSide::Left,
        (true, false) => ChildSide::Left,
        (_, true) => ChildSide::Right,
        (false, false) => return None,
    };
    let g_width = match side {
        ChildSide::Left => gw.left,
        ChildSide::Right => gw.right,
    };
    note_complete_side(side);
    Some(Complete { side, g_width })
}

/// Whether [`count_sparse_root`] may take a level the sparse route was chosen
/// for: the sweep wants only the count, the level is the root both operands
/// output at, f and g have one node there, neither child is carried, and no
/// weight or target changes what the one product's count is.
pub(super) fn counts_root(
    sweep: &Sweep<'_>,
    f: &Held<'_>,
    g: &Held<'_>,
    shape: LevelShape,
    plan: &MarginalPlan,
) -> bool {
    let t = shape.t;
    sweep.count_root
        && t == sweep.vtree.root()
        && f.output().vtree == t
        && g.output().vtree == t
        && shape.f.here == 1
        && shape.g.here == 1
        && Passthrough::of(plan.sides).is_none()
        && sweep.ws.is_none()
        && !sweep.targets.contains(t.idx())
}

/// Count the root level instead of building it: the model count of the
/// conjunction, which is the fold of the one root product's pairs against
/// the count columns of the two children.
///
/// The children's columns are folded first, over the levels built so far,
/// as a model count of the finished diagram would fold them; the scatter
/// then folds each candidate in where [`run_sparse_level`] would store it.
pub(super) fn count_sparse_root(
    eng: &Engine,
    run: &mut ApplyRun,
    f: &Held<'_>,
    g: &Held<'_>,
    shape: LevelShape,
    sweep: &Sweep<'_>,
) -> Result<num_bigint::BigUint, OperationError> {
    let vtree = sweep.vtree;
    use crate::value::{IntFold, ValueDomain};
    let LevelShape { t, left, right, .. } = shape;
    let (ti, li, ri) = (t.idx(), left.idx(), right.idx());
    run.ensure_product_list_for_child(eng, li)?;
    run.ensure_product_list_for_child(eng, ri)?;

    let lim = eng.limits();
    let computed = fold_child_counts(eng, run, vtree, &[left, right])?;
    let levels: &[TddLevel] = run.levels;
    let mut fold = CandidateFold::new(
        lim,
        IntFold::child_view(li, vtree, &levels[li], &computed, &()),
        IntFold::child_view(ri, vtree, &levels[ri], &computed, &()),
    )?;
    let lists = run.products.lists(li, ri, ti);
    count_sparse_level(
        eng,
        shape,
        (f, g),
        levels,
        Sides {
            left: lists.left,
            right: lists.right,
        },
        None,
        &mut fold,
    )?;
    Ok(fold.finish())
}

/// Fold `roots`' integer count columns over `run.levels`, keeping the
/// frontier.
fn fold_child_counts(
    eng: &Engine,
    run: &ApplyRun,
    vtree: &crate::vtree::Vtree,
    roots: &[VtreeIdx],
) -> Result<Vec<Option<crate::value::CountVec>>, OperationError> {
    use crate::value::{CountVec, FoldInput, IntFold, Retention, ValueDomain};
    let lim = eng.limits();
    let mut computed: Vec<Option<CountVec>> = Vec::new();
    lim.reserve_exact(&mut computed, vtree.num_nodes())?;
    computed.resize_with(vtree.num_nodes(), || None);
    let levels: &[TddLevel] = run.levels;
    let marginal = |i: usize| levels[i].is_marginal();
    let input = FoldInput {
        vtree,
        levels,
        store: &(),
    };
    let mut gate = lim.gate();
    for &root in roots {
        IntFold::ensure(
            eng,
            root,
            input,
            &mut computed,
            &marginal,
            Retention::Frontier,
            |w| gate.poll(w),
        )?;
    }
    gate.flush()?;
    Ok(computed)
}

/// Give both children a dense grid, except a side the level reads by
/// arithmetic (`unread`), and bump-allocate this level's own, returning the
/// base the cell build writes into.
///
/// The sparse-marginal route allocates only a reused `g_width`-row scratch instead of
/// the dense `f_width * g_width` slab: the row driver processes one structural row at a
/// time into it and records the surviving cells in the output product list, so
/// the slab is never materialized and the grandparent densifies the level
/// lazily. That route's base is the scratch, not a slab base, which is why it
/// is returned rather than read back off the grid descriptor.
fn materialize_children_and_grid(
    eng: &Engine,
    run: &mut ApplyRun,
    shape: LevelShape,
    use_sparse_marginal: bool,
    unread: Sides<bool>,
) -> Result<GridBase, OperationError> {
    let LevelShape {
        t,
        left,
        right,
        f: fw,
        g: gw,
    } = shape;
    let (ti, li, ri) = (t.idx(), left.idx(), right.idx());
    // ── Dense path: ensure children have grids ───────────────────
    //
    // Only when the arena bumps: a child processed by the sparse pipeline has
    // no grid, so materialize one. On this path the child is known ungridded —
    // there is nothing to scan — so the identity fast path is the only way to
    // build its product list.
    if run.products.arena.is_bump() {
        if run.products.arena.is_sparse(li) && !unread.left {
            run.materialize_dense_child(eng, li)?;
        }
        if run.products.arena.is_sparse(ri) && !unread.right {
            run.materialize_dense_child(eng, ri)?;
        }
    }

    // Dense output owns an f-by-g slab. Sparse marginal output reuses one
    // g-width row, records live products separately, and remains ungridded
    // until its parent needs a dense view. Only a bump arena uses that route;
    // a preplanned arena already owns the full slab.
    let cells = if use_sparse_marginal {
        gw.here
    } else {
        grid_cells(fw.here, gw.here)?
    };
    let base = run.products.arena.claim(eng, ti, cells)?;
    if use_sparse_marginal {
        run.products.arena.set_sparse(ti);
    } else {
        run.products.arena.set_dense(ti, base);
    }
    Ok(base)
}

/// Pre-size the level's two arenas and arm its emit-growth policy.
///
/// Both reserves are sized from an exact upper bound and then capped at
/// [`LEVEL_RESERVE_CAP_BYTES`]: most levels are low-survival, so an uncapped
/// reserve would routinely grab orders of magnitude more than the level ends up
/// using and charge every byte of it. A level that outgrows the cap keeps
/// growing through the ordinary fallible push path, and `finalize_level`'s
/// `shrink_arrays` hands the unused tail back. Both are fallible: under a tight
/// budget even the capped reservation may not fit.
///
/// A streaming route folds counts and writes neither arena, so it reserves
/// nothing and arms no growth mode. Every level [`build_level_dense`] builds
/// calls it before it emits, so a previous level's near-cap decision cannot
/// leak into this one.
#[inline(always)]
pub(super) fn open_level_arenas(
    lim: &crate::limits::Limits,
    (f_t, g_t): (&TddLevel, &TddLevel),
    shape: LevelShape,
    level: &mut TddLevel,
    route: Route,
) -> Result<(), OperationError> {
    let emits_pairs = matches!(
        route,
        Route::MarginalChild | Route::PlainDense | Route::Dense | Route::SparseMarg
    );
    if !emits_pairs {
        debug_assert!(
            matches!(route, Route::Stream { .. }),
            "the sparse route opens no arena here"
        );
        lim.begin_level(None);
        return Ok(());
    }
    let (f_width, g_width) = (shape.f.here, shape.g.here);
    // One node per live cell, and compaction only removes dead ones, so
    // `f_width * g_width` is an exact bound.
    let nodes_reserve = f_width
        .saturating_mul(g_width)
        .min(LEVEL_RESERVE_NODES_CAP)
        .max(f_width.max(g_width));
    lim.reserve(level.nodes.stored_mut(), nodes_reserve)?;

    // The one per-level emit-pair bound ([`emit_pair_bound`]). A bound of
    // the arenas alone, `af·ag`, was zero against a level of one-pair
    // nodes, which seeded nothing and left the arena to double from empty.
    // Used twice — once to pick the growth mode, once to size the pairs
    // arena — computed once so the two can never disagree.
    let pair_bound = emit_pair_bound(f_t, g_t);
    lim.begin_level(Some(pair_bound));
    // Seed `level.pairs` at that bound instead of letting it double from
    // empty on every level; the emit's own `try_push_pair_into` choke
    // point, under the growth mode just armed, carries a level that
    // outgrows the cap.
    let cap = super::super::seed_pairs_forced().unwrap_or(LEVEL_RESERVE_PAIRS_CAP);
    let pairs_reserve = pair_bound.min(cap as u128) as usize;
    let pre_pairs_cap = level.pairs.capacity();
    lim.reserve(level.pairs.stored_mut(), pairs_reserve)?;
    // Output-pair meter: this bulk seed is real arena capacity the
    // emit walk will not charge again.
    lim.charge_output_pairs(level.pairs.capacity().saturating_sub(pre_pairs_cap));
    Ok(())
}

/// Build every cell of this level on the row loop its route names.
///
/// A streaming marginalization target folds each cell to a value instead of
/// materializing product nodes; [`Route::MarginalChild`] runs the shared cell
/// kernel with `MarginalLookup` sides; [`Route::Dense`] and
/// [`Route::PlainDense`] assume no marginal child and read both child grids
/// positionally. `relay` says a level of one-pair cells may be written as
/// a description ([`run_level_rows_single`]). `fold` is the lane of a
/// level that folds f's coefficients ([`Counting::Fold`]).
fn run_row_loop(
    eng: &Engine,
    (route, lookups, single_pair, relay): (Route, PlainLookups, bool, bool),
    words: Option<(&mut WordScratch, Sides<usize>)>,
    (rows, scratch): (RowLoop<'_>, RowScratch<'_>),
    level: &mut TddLevel,
    env: StreamEnv<'_>,
    (stream_state, fold): (&mut Option<StreamLevelState>, Option<&mut Vec<crate::diagram::PairCount>>),
) -> Result<(), OperationError> {
    let cell_ctx = rows.ctx;
    if let Some((words, f_rows)) = words {
        if let Route::Stream { marginal_children } = route {
            let state = stream_state
                .as_mut()
                .expect("Route::Stream implies an open stream column");
            return run_level_rows_stream_words(
                eng,
                rows,
                scratch,
                (words, f_rows, marginal_children),
                (state, fold),
                env,
            );
        }
        debug_assert!(
            matches!(route, Route::PlainDense | Route::Dense),
            "only the plain and streaming routes read cells by g-pair vectors"
        );
        return run_level_rows_words(eng, rows, scratch, words, (level, None), lookups, f_rows);
    }
    if lookups != PlainLookups::Grid {
        debug_assert!(
            matches!(route, Route::PlainDense | Route::Dense),
            "only the plain routes read a side by arithmetic"
        );
        return run_level_rows_complete(eng, rows, scratch, level, lookups);
    }

    macro_rules! stream_rows {
        ($l:expr, $r:expr) => {
            run_level_rows_stream_count(
                eng,
                rows,
                scratch,
                $l,
                $r,
                (
                    stream_state
                        .as_mut()
                        .expect("Route::Stream implies an open stream column"),
                    fold,
                ),
                env,
            )?
        };
    }
    macro_rules! plain_rows {
        ($dense:literal) => {
            run_level_rows_plain::<$dense>(eng, rows, scratch, level)?
        };
    }

    match route {
        // A streaming marginalization target collapses to Σ left × right per cell:
        // nothing downstream survives, so build each alive cell's scalar from
        // the surviving refs and never materialize a product node. Which side
        // carries counts is what picks the lookups: a marginal side is read
        // through `MarginalLookup`, which decodes a count payload or degrades
        // to a dense grid read; structural sides are read positionally.
        // A complete side is read by arithmetic.
        Route::Stream { marginal_children } => {
            with_summed_lookups!(cell_ctx.sides, marginal_children, |left, right| stream_rows!(left, right))
        }
        // A materializing level with at least one marginal child or
        // pass-through side. It runs the same per-cell kernel as the
        // structural routes, with `MarginalLookup` sides; isolating it here is
        // what lets those routes assume no child is marginal and no side is
        // carried through. Refs come out in the encoding the structural path
        // produces, so this level still relies on the end-of-apply tagger.
        // Both-marginal levels route here too — pure Σ left × right with no
        // structural product — and carrying them here keeps them off the
        // inline tagger that would corrupt them.
        Route::MarginalChild => run_level_rows_marginal(eng, rows, scratch, level)?,
        // The four level-invariant guards all hold, so the simplified emit
        // runs: no streaming, no dead-pair masks, no pass-through side. Where
        // every cell is one pair against one, its loop reads g's pairs once.
        Route::PlainDense if single_pair && !super::super::single_rows_forced_off() => {
            run_level_rows_single(eng, rows, scratch, level, relay)?
        }
        Route::PlainDense => plain_rows!(true),
        // Dead-pair masks only: the positional lookups carry nothing through.
        Route::Dense => {
            debug_assert!(
                !cell_ctx.sides.left.plan.is_passthrough()
                    && !cell_ctx.sides.right.plan.is_passthrough(),
                "a pass-through side takes the marginal-child build"
            );
            plain_rows!(false)
        }
        Route::Sparse | Route::SparseMarg => {
            unreachable!("the sparse routes build their level before the row loop")
        }
    }
    Ok(())
}

/// Build this level's dead-pair liveness masks, which need the children's
/// grids materialized and so cannot be computed with the rest of the marginal plan.
///
/// # Errors
///
/// Propagates a refused reservation for the mask buffers.
fn build_level_prefilter_masks(
    eng: &Engine,
    run: &mut ApplyRun,
    right_level: &TddLevel,
    shape: LevelShape,
    plan: &MarginalPlan,
    bases: Sides<Option<GridBase>>,
    (lookups, pairs): (PlainLookups, Option<&liveness::PairTable>),
) -> Result<(), OperationError> {
    let LevelShape { f: fw, g: gw, .. } = shape;
    build_side_masks::<false>(
        eng,
        (right_level, gw.here),
        ChildGrid {
            plan: plan.sides.left,
            f_width: fw.left,
            g_width: gw.left,
            base: bases.left.map(GridBase::idx),
        },
        (matches!(lookups, PlainLookups::CompleteLeft { .. }), pairs),
        run.products.arena.slab(),
        &mut run.prefilter_masks.left,
    )?;
    build_side_masks::<true>(
        eng,
        (right_level, gw.here),
        ChildGrid {
            plan: plan.sides.right,
            f_width: fw.right,
            g_width: gw.right,
            base: bases.right.map(GridBase::idx),
        },
        (matches!(lookups, PlainLookups::CompleteRight { .. }), pairs),
        run.products.arena.slab(),
        &mut run.prefilter_masks.right,
    )
}

/// The run buffers [`finish_sparse_marginal_level`] writes, borrowed field by
/// field: the output level is already split out of the same `ApplyRun`.
struct SparseMargScratch<'a> {
    f_pairs: &'a mut Vec<ChildPair>,
    g_pairs: &'a mut Vec<ChildPair>,
    products: &'a mut super::super::products::Products,
    /// The vectors of a level whose cells are read by them
    /// (`run_level_rows_marginal_sparse_words`), and f's child widths.
    words: Option<(&'a mut WordScratch, Sides<usize>)>,
}

/// Build a [`Route::SparseMarg`] level and close it out.
///
/// Runs the shared emit kernel, but writes into the reused `g_width`-row scratch —
/// every row is built at grid row 0, so a grid position is
/// `cell_ctx.output_grid_base + j` — and records each surviving cell in
/// the output product list instead of a dense slab. The scratch goes back
/// immediately: the level is tagged sparse, its product list is the
/// authoritative representation, and the grandparent densifies it lazily.
///
/// This route returns before `finalize_level`, so it does that tail's
/// inline-emit marking itself. Exactly one side is the marginal pass-through.
/// A level whose cells pay to be read by g-pair vectors is read by them.
///
/// # Errors
///
/// Propagates a refused reservation from the row driver.
fn finish_sparse_marginal_level(
    eng: &Engine,
    shape: LevelShape,
    rows: RowLoop<'_>,
    output_grid_base: GridBase,
    (level, lane): (&mut TddLevel, Option<&mut Vec<crate::diagram::PairCount>>),
    scratch: SparseMargScratch<'_>,
    passthrough: Sides<bool>,
) -> Result<(), OperationError> {
    let LevelShape { t, g: gw, .. } = shape;
    let SparseMargScratch {
        f_pairs,
        g_pairs,
        products,
        words,
    } = scratch;
    let (node_idx, product_list) = products.row_buffers(t.idx());
    let scratch = RowScratch {
        f_pairs,
        g_pairs,
        node_idx,
    };
    match words {
        Some((words, f_rows)) => run_level_rows_marginal_sparse_words(
            eng,
            rows,
            scratch,
            words,
            f_rows,
            (level, lane),
            product_list,
        )?,
        None => run_level_rows_marginal_sparse(eng, rows, scratch, (level, lane), product_list)?,
    }
    products.arena.free(output_grid_base, gw.here);
    products.finish_sparse(level, t.idx());
    // The rows were built in order, so the product list numbers the live
    // cells in cell order, as a dense emit would.
    products.note_built(t.idx(), shape.f.here, gw.here, level.slot_count());
    mark_passthrough_inlined(level, passthrough);
    Ok(())
}

/// Gather one level's per-cell context: grid geometry, pass-through carriers,
/// the dead-pair liveness masks, and the resolved g column table.
///
/// `right_cols` resolves every g column once for the level, so `process_cell`
/// indexes the table instead of re-deriving column j's slice on every row. On
/// identity-mask levels the descriptors are zero-copy borrows of g's own
/// storage; on marginal-mask levels they point into a decode arena the table owns
/// and budget-charges. `None` — marginal-encoded g, the budget refusing the
/// arena, or a level whose rows read its columns too few times again
/// ([`column_table_pays`]) — falls back to the per-cell derivation.
fn build_cell_ctx<'a>(
    shape: LevelShape,
    plan: &MarginalPlan,
    (output_grid_base, one_row): (usize, bool),
    (bases, summed_complete): (Sides<Option<GridBase>>, Sides<bool>),
    masks: Option<&'a crate::apply::conjoin::liveness::PrefilterMaskScratch>,
    right_cols: Option<&'a RightColumns>,
    wanted: Option<&'a [u64]>,
) -> CellCtx<'a> {
    // A level that built no masks hands the kernel empty ones, so a read of
    // a mask it did not build is out of bounds rather than stale.
    let side = |plan: SidePlan,
                (base, complete): (Option<GridBase>, bool),
                stride: usize,
                masks: Option<&'a liveness::PrefilterSideMasks>| ChildPlan {
        plan,
        base: base.map_or(NO_GRID, GridBase::idx),
        stride: stride as u32,
        live_cols: masks.map_or(&[], |m| &m.live_cols),
        reach: masks.map_or(&[], |m| &m.reach),
        reach_cols: masks.map_or(&[], |m| &m.reach_cols),
        row_cols: masks.map_or(&[], |m| &m.row_cols),
        rows: masks.is_some_and(|m| m.rows),
        complete,
    };
    CellCtx {
        output_grid_base,
        g_width: shape.g.here,
        one_row,
        masked: masks.is_some(),
        sides: Sides {
            left: side(
                plan.sides.left,
                (bases.left, summed_complete.left),
                shape.g.left,
                masks.map(|m| &m.left),
            ),
            right: side(
                plan.sides.right,
                (bases.right, summed_complete.right),
                shape.g.right,
                masks.map(|m| &m.right),
            ),
        },
        right_cols,
        wanted,
    }
}

/// The column reads past each column's first that a level's cells must make
/// before the column table ([`RightColumns`]) costs less than resolving a
/// column at every cell that reads it.
const COLUMN_TABLE_MIN_REREADS: usize = 32;

/// Whether a level builds its column table: where its rows read the columns
/// again often enough to pay for it, and wherever a cell could take the
/// grouped walk, which reads the table's runs. That walk needs a row and a
/// column of [`GROUPED_MIN_PAIRS`] pairs, which only an operand level of
/// that many pairs can hold, so a level without the table writes its pairs
/// in the order it would with one.
#[inline(always)]
fn column_table_pays(
    f_level: &TddLevel,
    g_level: &TddLevel,
    f_width: usize,
    g_width: usize,
    grouped: bool,
) -> bool {
    let groups = grouped
        && f_level.pairs.len() >= GROUPED_MIN_PAIRS
        && g_level.pairs.len() >= GROUPED_MIN_PAIRS;
    groups || f_width.saturating_sub(1).saturating_mul(g_width) >= COLUMN_TABLE_MIN_REREADS
}

/// How a level on `route` reads its child sides: by arithmetic on each
/// [complete](crate::apply::conjoin::products::Products::is_complete) side
/// of a plain route, from the grid otherwise. The pair capacity of a level
/// with a complete side is filled in once its arenas are open
/// ([`reserve_complete_level`]).
fn plain_lookups(route: Route, complete: Sides<bool>) -> PlainLookups {
    if grid_lookups_forced() || !matches!(route, Route::PlainDense | Route::Dense) {
        return PlainLookups::Grid;
    }
    match (complete.left, complete.right) {
        (true, true) => PlainLookups::Complete {
            charged: usize::MAX,
        },
        (true, false) => PlainLookups::CompleteLeft {
            charged: usize::MAX,
        },
        (false, true) => PlainLookups::CompleteRight {
            charged: usize::MAX,
        },
        (false, false) => PlainLookups::Grid,
    }
}

/// The child sides a level on `route` reads by arithmetic, none of whose
/// readers needs the child's grid: a complete side of a plain route that
/// its `lookups` read so, and on a summed route a complete side that is not
/// carried through ([`ChildPlan::complete`]).
fn arithmetic_sides(route: Route, lookups: PlainLookups, complete: Sides<bool>, passthrough: Sides<bool>) -> Sides<bool> {
    match route {
        Route::PlainDense | Route::Dense => Sides {
            left: matches!(lookups, PlainLookups::Complete { .. } | PlainLookups::CompleteLeft { .. }),
            right: matches!(lookups, PlainLookups::Complete { .. } | PlainLookups::CompleteRight { .. }),
        },
        Route::Stream { .. } if !grid_lookups_forced() && !complete_grids_kept() => Sides {
            left: complete.left && !passthrough.left,
            right: complete.right && !passthrough.right,
        },
        _ => Sides { left: false, right: false },
    }
}

/// The base a side read by arithmetic carries in place of its grid's: a
/// read through it is out of every slab.
const NO_GRID: usize = usize::MAX / 2;

/// `lookups` with the pair capacity the meters were charged for set to
/// `charged`, where it has one.
fn with_charged(lookups: PlainLookups, charged: usize) -> PlainLookups {
    match lookups {
        PlainLookups::Grid => PlainLookups::Grid,
        PlainLookups::CompleteLeft { .. } => PlainLookups::CompleteLeft { charged },
        PlainLookups::CompleteRight { .. } => PlainLookups::CompleteRight { charged },
        PlainLookups::Complete { .. } => PlainLookups::Complete { charged },
    }
}

/// Reserve the arenas of a level with a complete child side to what its
/// row loop writes where no candidate dies ([`complete_level_size`]), and
/// return the pair capacity the output-pair meter has been charged for (see
/// [`EmitSink`](crate::apply::conjoin::cell::EmitSink)).
///
/// With both sides complete that is exactly what the level writes. With one
/// side complete a pair dies only on the other side, and the count bounds
/// the level from above, within one to four times what it wrote on the
/// bit-blasted circuits: the arena never grows. Grown by doubling from the
/// seed of [`open_level_arenas`] instead, the large levels of an evidence
/// walk spent a fifth of its time in the copies and page faults of the
/// growth.
///
/// Under the bounded-growth mode the arena grows as it would on the grid
/// route, and `usize::MAX` says so. The reservations are charged to the
/// budget like any other and refuse with [`OperationError::OverBudget`].
/// Inlined at both of [`build_level_dense`]'s sites, as its count of each
/// operand level is.
#[inline(always)]
fn reserve_complete_level(
    lim: &crate::limits::Limits,
    f_level: &TddLevel,
    g_level: &TddLevel,
    level: &mut TddLevel,
    emit: bool,
) -> Result<usize, OperationError> {
    if lim.bounded_growth() {
        return Ok(usize::MAX);
    }
    let charged = level.pairs.capacity();
    let (nodes, pairs) = complete_level_size(f_level, g_level, emit)?;
    lim.reserve_exact(level.nodes.stored_mut(), nodes)?;
    lim.reserve_exact(level.pairs.stored_mut(), pairs)?;
    Ok(charged)
}

/// The nodes and the arena pairs of a level whose two child sides are
/// complete, as its row loop writes it.
///
/// No candidate dies on such a level, so every cell of a node of `f` with
/// pairs and a node of `g` with pairs is one node, holding the product of
/// their pair counts; a cell of two one-pair nodes stores its pair inline
/// and every other cell stores its pairs in the arena. Both counts take one
/// pass over the two operand levels' nodes, or none on an implicit one.
/// A count past `usize` refuses with [`OperationError::OverBudget`].
/// Where the build writes f's coefficients (`emit`), a cell of an f node
/// whose one pair is kept in the arena for its coefficient is kept there
/// too.
#[inline(always)]
fn complete_level_size(
    f_level: &TddLevel,
    g_level: &TddLevel,
    emit: bool,
) -> Result<(usize, usize), OperationError> {
    let (f_pairs, f_live, mut f_single) = census(f_level);
    if emit {
        f_single -= u128::from(f_level.ranged_ones());
    }
    let (g_pairs, g_live, g_single) = census(g_level);
    let fit = |n: u128| usize::try_from(n).map_err(|_| OperationError::OverBudget);
    Ok((
        fit(f_live * g_live)?,
        fit(f_pairs * g_pairs - f_single * g_single)?,
    ))
}

/// Whether each of the `width` nodes of `level` has a pair. A summed level
/// over two child sides read by arithmetic, neither carried through, of
/// operand levels where this holds kills no candidate and takes a slot in
/// every cell: it is complete before it is built.
fn every_node_paired(level: &TddLevel, width: usize) -> bool {
    census(level).1 == width as u128
}

/// Build one level on the dense product grid: route plan, child grids, cell
/// context, emit-growth mode, the row loop, and the per-level tail.
pub(super) fn build_level_dense(
    eng: &Engine,
    run: &mut ApplyRun,
    here: Operands<Here<'_>>,
    level: LevelBuild<'_>,
    sweep: &mut Sweep<'_>,
) -> Result<bool, OperationError> {
    let lim = eng.limits();
    let (f_t, g_t) = (here.f.t, here.g.t);
    let mut emitted = false;
    let LevelBuild { shape, route, plan, wanted, counting } = level;
    let counted = counting != Counting::Off;
    let LevelShape {
        t,
        left,
        right,
        f: fw,
        g: gw,
    } = shape;
    let (ti, li, ri) = (t.idx(), left.idx(), right.idx());
    let MarginalPlan {
        sides,
        both_multi_pair,
        one_sided_masks,
        single_pair,
    } = plan;
    let passthrough = Sides {
        left: sides.left.is_passthrough(),
        right: sides.right.is_passthrough(),
    };
    let use_sparse_marginal = route == Route::SparseMarg;
    let complete = Sides {
        left: run.products.is_complete(li),
        right: run.products.is_complete(ri),
    };
    let mut lookups = plain_lookups(route, complete);
    let arithmetic = arithmetic_sides(route, lookups, complete, passthrough);
    let summed_complete = match route {
        Route::Stream { .. } => arithmetic,
        _ => Sides { left: false, right: false },
    };
    let unread = match complete_grids_kept() {
        true => Sides { left: false, right: false },
        false => arithmetic,
    };
    let one_row = summed_complete.left
        && summed_complete.right
        && wanted.is_none()
        && run.products.arena.is_bump()
        && every_node_paired(f_t, fw.here)
        && every_node_paired(g_t, gw.here);
    let output_grid_base = materialize_children_and_grid(eng, run, shape, use_sparse_marginal, unread)?;

    // Child grid geometry: product `(a, b)` sits at `base + a * g_child_width + b`.
    let bases = Sides {
        left: run.products.arena.materialized(li),
        right: run.products.arena.materialized(ri),
    };
    debug_assert!(
        (bases.left.is_some() || unread.left) && (bases.right.is_some() || unread.right),
        "a child read from its grid has one"
    );

    #[cfg(debug_assertions)]
    {
        let summed = |c: usize| run.levels[c].is_marginal();
        run.products.debug_assert_order(li, (fw.left, gw.left), summed(li), false);
        run.products.debug_assert_order(ri, (fw.right, gw.right), summed(ri), false);
    }
    // Only the grid-reading dead-pair liveness masks are deferred this far: they need
    // the materialized child grids, and either flag implies a route that has them.
    // With both sides complete no mask can clear, and the row loop reads none; on a
    // grid of fewer than `MASK_MIN_CELLS` cells they cost more than they cull. With
    // one multi-pair operand they are built for the row loop over two grids only: a
    // level with a complete side keeps the loop it had.
    let masked = !matches!(lookups, PlainLookups::Complete { .. })
        && if both_multi_pair {
            fw.here.saturating_mul(gw.here) >= liveness::MASK_MIN_CELLS
        } else {
            one_sided_masks && route == Route::Dense && lookups == PlainLookups::Grid
        };
    // A masked level of the dense route whose g level has few pairs in
    // all is read by pairs (`run_level_rows_pairs`).
    let mut pair_slot = std::mem::MaybeUninit::uninit();
    let pair_table = if masked && route == Route::Dense && !super::super::pair_rows_forced_off() {
        liveness::fill_pair_columns(
            g_t,
            gw.here,
            (
                Sides {
                    left: gw.left,
                    right: gw.right,
                },
                Sides {
                    left: matches!(lookups, PlainLookups::CompleteLeft { .. }),
                    right: matches!(lookups, PlainLookups::CompleteRight { .. }),
                },
            ),
            Sides {
                left: sides.left.view,
                right: sides.right.view,
            },
            &mut pair_slot,
        )
    } else {
        None
    };
    let pairs = pair_table.is_some();
    let mut stream_state: Option<StreamLevelState> =
        build_stream_state(eng, shape, run.levels, run.stream_cache, sweep)?;

    let grouped = both_multi_pair && !passthrough.left && !passthrough.right;
    // A summed level of two affine operand levels over child sides that are
    // each complete or carried is summed off the description of its pairs,
    // where its child columns keep every product a float; the row loop sums
    // any other. The summing reads each word of the description as a slot of
    // its child column, and sums nothing where a word lies past the column
    // (`run_level_described_stream`): a column holds fewer than 2^30 values,
    // so a word it reads has bit 30 clear and is the slot the row loop reads
    // under either child view.
    #[cfg(debug_assertions)]
    if matches!(stream_state, Some(StreamLevelState::Float(_))) {
        super::debug_assert_sides_order(run, shape, sides);
    }
    if let Some(StreamLevelState::Float(values)) = &mut stream_state
        && wanted.is_none()
        && !crate::diagram::stored_levels_forced()
        && let Some((summed, work)) = super::compose::plan_sums(
            lim,
            f_t,
            g_t,
            shape,
            sides,
            complete,
            grouped,
        )
    {
        let [level, left_level, right_level] = run
            .levels
            .get_disjoint_mut([ti, li, ri])
            .expect("a vtree node and its two children are distinct level indices");
        open_level_arenas(lim, (f_t, g_t), shape, level, route)?;
        let env = StreamEnv {
            left_idx: li,
            right_idx: ri,
            vtree: sweep.vtree,
            cache: run.stream_cache,
            ws: sweep.ws,
        };
        let children = Sides {
            left: &*left_level,
            right: &*right_level,
        };
        let keep_grid = !run.products.arena.is_bump() || complete_grids_kept();
        let slab = run.products.arena.slab_vec();
        if let Some(written) = run_level_described_stream(
            eng,
            (&summed, f_t),
            children,
            (slab, output_grid_base.idx(), keep_grid),
            values,
            env,
        )? {
            lim.charge_work(work);
            lim.check_stop()?;
            finalize_level(
                eng,
                stream_state,
                shape,
                output_grid_base,
                passthrough,
                (false, written),
                run,
                sweep,
            );
            return Ok(false);
        }
    }

    if masked {
        if !both_multi_pair {
            super::super::note_one_sided_masks();
        }
        build_level_prefilter_masks(eng, run, g_t, shape, &plan, bases, (lookups, pair_table))?;
    }
    // A level of the plain routes whose child grids' live cells are blocks,
    // complete ones or not, and whose operand levels are affine takes the
    // implicit route; a masked level keeps its row loop, and a counted one
    // too: a description has no arena slot to hold a coefficient. Under
    // bounded-precision weights a level of the
    // marginal-child route takes it too, over child sides that are each
    // complete or carried: its marginal sides name slots of value columns,
    // which the end of the apply leaves as they are. Any other level reads
    // its operands' pairs, an implicit operand's generated from its
    // description.
    let plain = matches!(route, Route::PlainDense | Route::Dense);
    let composed = if use_sparse_marginal
        || stream_state.is_some()
        || crate::diagram::stored_levels_forced()
        || counted
    {
        None
    } else if plain && !masked && !grid_lookups_forced() {
        let slab = run.products.arena.slab();
        let block = |side: ChildSide| {
            let (complete, base, (f_width, g_width)) = match side {
                ChildSide::Left => (complete.left, bases.left, (fw.left, gw.left)),
                ChildSide::Right => (complete.right, bases.right, (fw.right, gw.right)),
            };
            match (complete, base) {
                (true, _) => Some(super::compose::Block::complete(f_width, g_width)),
                (false, _) if super::super::block_composed_forced_off() => None,
                (false, Some(base)) => super::compose::Block::read(&slab[base.idx()..][..f_width * g_width], g_width),
                (false, None) => unreachable!("a side that is not complete has its grid"),
            }
        };
        super::compose::plan(lim, f_t, g_t, shape, grouped, block)
    } else if route == Route::MarginalChild
        && !grid_lookups_forced()
        && sweep.ws.as_ref().is_some_and(|w| w.is_bounded())
    {
        #[cfg(debug_assertions)]
        super::debug_assert_sides_order(run, shape, sides);
        super::compose::plan_marginal(lim, f_t, g_t, shape, sides, complete, grouped)
    } else {
        None
    };
    // The arenas the implicit route opened before it found it would have to
    // stop inside the level, or grow the arena in bounded steps, which the
    // row loop does on the written pairs: the capacity the meter was charged
    // for. The planned route runs only with nothing bounding memory, so the
    // column table built after the arenas changes nothing either reads.
    // Both routes end in the one per-level tail below the block.
    let mut opened = None;
    'routes: {
        if let Some(product) = composed {
            let level = &mut run.levels[ti];
            open_level_arenas(lim, (f_t, g_t), shape, level, route)?;
            // The capacity the reservation of the level's arenas starts
            // from, which the meter is charged from. The description is
            // written without the reservation, which it would drop: its
            // capacities are charged as reserved and not allocated.
            let charged = if lim.bounded_growth() {
                usize::MAX
            } else {
                level.pairs.capacity()
            };
            if plain {
                note_lookups(with_charged(lookups, charged));
            }
            let (work, meter, doublings) =
                super::compose::charges((fw.here, gw.here), &product, charged);
            if charged != usize::MAX && lim.cannot_stop_within(work, meter as u64) {
                let size = complete_level_size(f_t, g_t, false)?;
                let cells = fw.here * gw.here;
                run.products
                    .arena
                    .fill_to(eng, output_grid_base.idx() + cells)?;
                let slab = &mut run.products.arena.slab_mut()
                    [output_grid_base.idx()..output_grid_base.idx() + cells];
                super::compose::write(
                    eng,
                    product,
                    &mut run.levels[ti],
                    size,
                    slab,
                    work,
                    (meter, doublings),
                )?;
                if plain && !(complete.left && complete.right) {
                    super::super::note_block_composed();
                }
                break 'routes;
            }
            // A level of the marginal-child route reads its sides from their
            // grids and grows its arenas as the row loop writes them.
            opened = Some(match lookups {
                PlainLookups::Grid => None,
                _ => Some(reserve_complete_level(lim, f_t, g_t, level, counting == Counting::Emit)?),
            });
        }

        // `t` and its two vtree children are three distinct tree nodes, so these
        // are three disjoint level slots: the streaming row loops read the child
        // columns in place while the output level is exclusively borrowed. The
        // split's borrow ends with the block, before the per-level tail retakes
        // `levels`.
        let [level, left_level, right_level] = run
            .levels
            .get_disjoint_mut([ti, li, ri])
            .expect("a vtree node and its two children are distinct level indices");
        let (left_level, right_level) = (&*left_level, &*right_level);

        // A level read by pairs reads its columns off its pair table.
        let grouping = match (grouped, &stream_state) {
            (false, _) => Grouping::Never,
            (true, Some(StreamLevelState::Float(_))) => Grouping::Summed(f_t, fw.here),
            (true, _) => Grouping::Stored,
        };
        let right_cols = (!pairs && column_table_pays(f_t, g_t, fw.here, gw.here, grouped))
            .then(|| {
                RightColumns::build(
                    eng,
                    g_t,
                    gw.here,
                    sides.left.view,
                    sides.right.view,
                    grouping,
                )
            })
            .flatten();
        let masks = masked.then_some(&*run.prefilter_masks);
        let cell_ctx = build_cell_ctx(
            shape,
            &plan,
            (output_grid_base.idx(), one_row),
            (bases, summed_complete),
            masks,
            right_cols.as_ref(),
            wanted.map(super::wanted::Wanted::bits),
        );

        match opened {
            Some(Some(charged)) => lookups = with_charged(lookups, charged),
            Some(None) => note_lookups(lookups),
            None => {
                open_level_arenas(lim, (f_t, g_t), shape, level, route)?;
                if lookups != PlainLookups::Grid {
                    lookups = with_charged(lookups, reserve_complete_level(lim, f_t, g_t, level, counting == Counting::Emit)?);
                }
                note_lookups(lookups);
            }
        }

        let rows = RowLoop {
            f_level: f_t,
            g_level: g_t,
            children: Sides {
                left: left_level,
                right: right_level,
            },
            ctx: &cell_ctx,
            f_width: fw.here,
        };
        let f_rows = Sides {
            left: fw.left,
            right: fw.right,
        };

        if use_sparse_marginal {
            // Read by g-pair vectors where they pay.
            let words = !(passthrough.left && passthrough.right)
                && super::super::word_cells_forced().unwrap_or_else(|| {
                    words_pay_marginal(
                        eng,
                        rows,
                        &mut *run.words,
                        true,
                        f_rows,
                        run.products.arena.slab(),
                    )
                });
            return finish_sparse_marginal_level(
                eng,
                shape,
                rows,
                output_grid_base,
                (level, (counting == Counting::Emit).then_some(&mut *run.coef_lane)),
                SparseMargScratch {
                    f_pairs: run.f_pairs_scratch,
                    g_pairs: run.g_pairs_scratch,
                    products: run.products,
                    words: words.then_some((&mut *run.words, f_rows)),
                },
                passthrough,
            )
            .map(|()| counting == Counting::Emit);
        }

        // A level of the plain or streaming routes reads its cells by g-pair
        // vectors (`run_level_rows_words`, `run_level_rows_stream_words`)
        // where `words_pay` says so, by a sample and two cost models; a
        // streaming level needs a side that can kill a candidate, one
        // neither carried through nor complete.
        let words = !pairs
            && wanted.is_none()
            && match route {
                Route::PlainDense => !single_pair && stream_state.is_none(),
                Route::Dense => stream_state.is_none(),
                Route::Stream { .. } => {
                    !((passthrough.left || summed_complete.left) && (passthrough.right || summed_complete.right))
                }
                _ => false,
            }
            && !matches!(lookups, PlainLookups::Complete { .. })
            && super::super::word_cells_forced().unwrap_or_else(|| {
                let slab = run.products.arena.slab();
                match route {
                    Route::Stream { marginal_children } => words_pay_marginal(
                        eng,
                        rows,
                        &mut *run.words,
                        marginal_children,
                        f_rows,
                        slab,
                    ),
                    _ => words_pay(eng, rows, &mut *run.words, lookups, f_rows, slab),
                }
            });
        // Nothing folds the level's nodes into counts.
        let relay = stream_state.is_none();
        let scratch = RowScratch {
            f_pairs: run.f_pairs_scratch,
            g_pairs: run.g_pairs_scratch,
            node_idx: run.products.arena.slab_vec(),
        };
        #[cfg(test)]
        if counted {
            super::super::tests::count_column::note_dense_counted(match () {
                _ if pair_table.is_some() => 0,
                _ if words => 1,
                _ if single_pair => 2,
                _ if matches!(lookups, PlainLookups::Complete { .. }) => 3,
                _ => 4,
            });
        }
        if counting == Counting::Emit && stream_state.is_none() {
            let lane = &mut *run.coef_lane;
            match words {
                true => run_level_rows_words(eng, rows, scratch, &mut *run.words, (level, Some(lane)), lookups, f_rows)?,
                false => run_counted_rows(eng, (route == Route::PlainDense, lookups), pair_table, (rows, scratch), (level, lane))?,
            }
            emitted = true;
            #[cfg(test)]
            super::super::tests::count_column::note_dense_counted(5);
        } else if let Some(table) = pair_table {
            debug_assert!(route == Route::Dense, "only a masked level is read by pairs");
            run_level_rows_pairs(eng, rows, scratch, table, level, lookups)?;
        } else {
            run_row_loop(
                eng,
                (route, lookups, single_pair, relay),
                words.then_some((&mut *run.words, f_rows)),
                (rows, scratch),
                level,
                StreamEnv {
                    left_idx: li,
                    right_idx: ri,
                    vtree: sweep.vtree,
                    cache: run.stream_cache,
                    ws: sweep.ws,
                },
                (&mut stream_state, (counting == Counting::Fold).then_some(&mut *run.coef_lane)),
            )?;
        }
    }

    // Per-level tail: stream commit, `live_counts`, grid tag, shrink,
    // pass-through flags, and the close of a level of the plain routes. See
    // `finalize_level`.
    // A counted level closes after its coefficients are put on.
    let close = plain && lim.memory_unbounded() && !counted;
    if one_row {
        note_one_row();
    }
    finalize_level(
        eng,
        stream_state,
        shape,
        output_grid_base,
        passthrough,
        (close, !one_row),
        run,
        sweep,
    );
    Ok(emitted)
}

#[cfg(test)]
#[path = "tests/level.rs"]
mod tests;
