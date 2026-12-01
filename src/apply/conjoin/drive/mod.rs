//! The bottom-up driver: one conjunction from entry to finished diagram.
//!
//! Leaf levels are filled first from the constant conjunction table
//! (`apply_leaf_levels`). Each internal level is then built one way, chosen
//! per level before any of its storage is touched:
//!
//! - identity fast path, when one operand is constant-true over the subtree:
//!   the other operand's level is moved into the output;
//! - relabelling, when one operand is one node with one pair: the other
//!   operand's pairs are carried through the children's products, and its
//!   level moved into the output when no product renumbers or dies
//!   (`relabel`);
//! - sparse, when the level's grid, the combinations of its operands' pairs,
//!   or a child grid the dense build would have to materialize, is over the
//!   sparse gate's `min_grid` and the live products are sparse in it:
//!   scatter, filter and dedup over live products only, in the engine-owned
//!   `sparse::SparseWorkspace`, or one `f` node at a time by lookups where
//!   those are priced linear in the level's pairs (`sparse::probe`). A
//!   level with exactly one marginal child that is not a target takes the
//!   sparse-marginal variant;
//! - streaming, when the level is a streaming marginalization target: each
//!   cell folds to a value and no product node is built;
//! - dense, otherwise: the full grid is walked and written to the grid arena,
//!   through `MarginalLookup` sides when a child is marginal.
//!
//! `route::route_level` makes the choice.
//!
//! A count ([`ConjoinMode::Count`]) changes what the root does when the
//! sparse route builds it as one product: it folds the root's pairs into the
//! count instead of storing them.
//!
//! A self-conjunction `f ∧ f` returns `f` from `conjoin_checked` before
//! the driver runs.

pub(super) mod compose;
mod level;
mod owed;
mod region;
mod spine;
pub(super) mod wanted;
use crate::apply::conjoin::held::Held;
use level::{
    Counting, LevelBuild, build_level_dense, count_sparse_root, counts_root, run_sparse_level,
};

use super::*;

use super::identity::init_leaf_identity_over;
use super::price::{built_pairs, price_dense_level, refuse_past_cap};
use crate::Engine;

/// What one sweep carries beside its [`ApplyRun`]: the vtree, the
/// marginalization schedule, and the weight store the marginal levels write to.
pub(super) struct Sweep<'a> {
    pub(super) vtree: &'a crate::vtree::Vtree,
    /// The levels summed out as they are built.
    pub(super) targets: VtreeMask<'a>,
    pub(super) ws: Option<&'a crate::diagram::Weights>,
    /// Whether the output is wanted only for its count: then a root level
    /// the sparse route builds as one product is counted instead, into
    /// `counted`, and left empty.
    pub(super) count_root: bool,
    pub(super) counted: Option<num_bigint::BigUint>,
}

/// Walk the vtree bottom-up, building one level at a time.
///
/// At each level the product `f[i] ∧ g[j]` is computed over all node pairs,
/// by dense grid iteration or by the sparse scatter pipeline.
///
/// Each level is routed once — the route decides which of the sparse, dense
/// and streaming builds runs — and the children's grid regions are handed back
/// to the arena as soon as the parent has read them.
///
/// # Errors
///
/// Propagates the first refusal: a budget or cap the level build hit, or the
/// armed stop, polled at the boundary of every level it builds.
fn sweep_levels(
    eng: &Engine,
    run: &mut ApplyRun,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    sweep: &mut Sweep<'_>,
) -> Result<(), OperationError> {
    let lim = eng.limits();
    let vtree = sweep.vtree;
    // Where this apply has got to, for a caller watching one long conjunction
    // from outside it. The level count is the only thing that costs a walk, so
    // it is taken inside the gate; past that it is one store per level and no
    // clock at all.
    let progress = lim.conjunction_progress_enabled();
    let cone = run.cone;
    let internal = vtree.internal_bottomup_slice();
    if progress {
        lim.conjunction_began(internal.len() as u32);
    }
    // The nodes of the levels built so far; the free levels were taken with
    // their regions before the sweep, and their nodes are counted as if they
    // were built in their places bottom-up.
    let mut output_nodes = 0u64;
    let spine = spine::choose(eng, run, f, g, sweep)?;
    let mut sets = wanted::Sets::default();
    let chains = spine::chains(eng, run, f, g, sweep, &spine)?;
    // Each chain level's chain and place in it, by position; a chain's sets
    // are found at its bottom's turn, the first of its levels built.
    let mut in_chain: Vec<(usize, usize, usize)> = Vec::new();
    let mut chain_sets: Vec<Vec<Option<wanted::Wanted>>> = Vec::new();
    if !chains.is_empty() {
        for (ci, chain) in chains.iter().enumerate() {
            lim.reserve(&mut in_chain, chain.levels.len())?;
            in_chain.extend(chain.levels.iter().enumerate().map(|(li, &k)| (k, ci, li)));
            lim.try_push(&mut chain_sets, Vec::new())?;
        }
        in_chain.sort_unstable();
    }
    let mut order = spine::Order::new(cone.built.len(), &spine);
    let mut next = order.next().map(|k| (k, cone.built[k]));
    // The free levels counted are those under the highest level built so
    // far, where the spine's order builds a level under one it built.
    let mut highest = 0;
    while let Some((k, t)) = next {
        highest = highest.max(k);
        let (left, right) = vtree.children(t);
        if progress {
            // The level's place among all internal levels, from 1.
            let place = internal.partition_point(|&s| vtree.topo_pos(s) < vtree.topo_pos(t)) + 1;
            lim.conjunction_reached(place as u32);
        }
        // The per-level-boundary cut check: the stop axis, then the output-node
        // cap, tracked across every route independently of sparse-grid density.
        // A free level has no work, so the check at the next level built
        // stands for the checks at the free levels before it.
        let before = output_nodes + cone.free_before(highest);
        lim.level_done(before)?;
        // The spine's wanted sets are found at the turn, once every side is
        // built.
        let place = spine.binary_search(&k).ok();
        if place == Some(0) {
            sets = wanted::find(eng, run, f, g, sweep, &spine)?;
        }
        #[cfg(debug_assertions)]
        if let Some(i) = place.filter(|&i| i > 0) {
            sets.assert_reads(lim, run, f, g, sweep, (t, cone.built[spine[i - 1]]), i);
        }
        let kept = match in_chain.binary_search_by_key(&k, |e| e.0) {
            Ok(x) => {
                let (_, ci, li) = in_chain[x];
                if li + 1 == chains[ci].levels.len() {
                    chain_sets[ci] = wanted::find_chain(eng, run, f, g, sweep, &chains[ci])?;
                }
                chain_sets[ci].get_mut(li).and_then(Option::take)
            }
            Err(_) => None,
        };
        if let Some(w) = &kept {
            let cells = run.f_widths[t.idx()] as u64 * run.g_widths[t.idx()] as u64;
            crate::apply::conjoin::note_wanted_kept(w.cells(), cells, f.passes(t.idx()) && g.passes(t.idx()));
        }
        let fold = place.and_then(|i| sets.at(i));
        let (on_wanted, pairs) = build_level(eng, run, f, g, sweep, (t, left, right), before, fold, kept.as_ref())?;
        if let Some(i) = place {
            sets.folded(i, on_wanted);
        }
        debug_assert!(
            pairs.is_none_or(|p| p == run.levels[t.idx()].live_pairs()),
            "level {} returned other than its live pairs",
            t.idx(),
        );
        lim.level_settled(pairs.unwrap_or_else(|| run.levels[t.idx()].live_pairs()) as u64);
        let nodes = run.levels[t.idx()].slot_count();
        if nodes == 0 && run.plain && sweep.counted.is_none() {
            run.dead = true;
            return Ok(());
        }
        output_nodes += nodes as u64;
        next = match order.next() {
            Some(k) => Some((k, cone.built[k])),
            None if cone.chain => reach_parent(eng, run, f, g, vtree, t)?.map(|t| (k + 1, t)),
            None => None,
        };
    }
    if progress {
        lim.conjunction_reached(internal.len() as u32);
    }
    super::streaming_marginal::store_kept_columns(
        eng,
        run.levels,
        run.stream_cache,
    )?;
    // The root has no following level boundary at which to check its output.
    lim.level_done(output_nodes + run.cone.free_nodes)
}

/// The parent of `c`, the last level an adopting conjunction built, `g`'s
/// top or a level of the chain above it, readied for the sweep, unless the
/// sweep stops at `c` ([`kept_above`]) or `c` is the root: `g`'s view builds
/// its pass-through there, and the parent and its child off the chain, a
/// leaf or the top of a region free in `g`, get what the setup gives the
/// levels it lists and their children (`survey_listed`,
/// `init_leaf_identity_over`, `apply_leaf_levels`, `region::take_regions`).
///
/// # Errors
///
/// [`OperationError::OverBudget`] when a level or table cannot grow.
fn reach_parent(
    eng: &Engine,
    run: &mut ApplyRun,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    vtree: &crate::vtree::Vtree,
    c: VtreeIdx,
) -> Result<Option<VtreeIdx>, OperationError> {
    let Some(t) = vtree.node(c).parent() else { return Ok(None) };
    if kept_above(run, c) {
        run.stopped = true;
        return Ok(None);
    }
    reach(eng, run, f, g, vtree, t, c)?;
    Ok(Some(t))
}

#[cold]
#[inline(never)]
fn reach(
    eng: &Engine,
    run: &mut ApplyRun,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    vtree: &crate::vtree::Vtree,
    t: VtreeIdx,
    c: VtreeIdx,
) -> Result<(), OperationError> {
    let lim = eng.limits();
    let (left, right) = vtree.children(t);
    let s = if left == c { right } else { left };
    let leaf = vtree.node(s).is_leaf();
    g.pass_through(lim, t)?;
    let (at, side) = (t.idx(), s.idx());
    run.f_widths[at] = f.level(at).slot_count();
    run.g_widths[at] = g.level(at).slot_count();
    (run.f_widths[side], run.g_widths[side]) = match leaf {
        true => (LEAF_WIDTH, LEAF_WIDTH),
        false => (f.level(side).slot_count(), 1),
    };
    for x in [at, side] {
        let cells = grid_arena::grid_cells(run.f_widths[x], run.g_widths[x])?;
        run.products.reach(eng, x, cells)?;
    }
    let (unscanned, leaves): (&[VtreeIdx], &[VtreeIdx]) = match leaf {
        true => (&[], &[s]),
        false => (&[s], &[]),
    };
    init_leaf_identity_over(eng, run.g_identity, g, &[t], unscanned, leaves)?;
    init_leaf_identity_over(eng, run.f_identity, f, &[t], unscanned, leaves)?;
    if leaf {
        super::leaf_seed::leaf_grid(eng, run.products, side)?;
    } else {
        // As `region::take_regions` takes a top for an adopting conjunction.
        run.g_identity[side] = true;
        super::identity::publish_identity_level(run.products, side, run.f_widths[side]);
        run.products.note_complete(side);
        f.carry(lim, side, &mut run.levels[side])?;
        lim.level_settled(run.levels[side].live_pairs() as u64);
    }
    if lim.output_node_cap().is_some() {
        run.cone.free_nodes = run.cone.free_nodes.saturating_sub(run.f_widths[at] as u64);
    }
    Ok(())
}

/// Every level a conjunction visited: those of `cone`, and each level of
/// `chain`, the levels it built above them ([`reach_parent`]), with its
/// child off the chain, the sibling of the level below.
fn visited<'a>(vtree: &'a crate::vtree::Vtree, cone: super::setup::Cone<'a>, chain: &'a [VtreeIdx]) -> impl Iterator<Item = usize> + 'a {
    let mut below = cone.built.last().copied();
    cone.nodes().chain(chain.iter().flat_map(move |&t| {
        let (left, right) = vtree.children(t);
        let side = if Some(left) == below { right } else { left };
        below = Some(t);
        [t.idx(), side.idx()]
    }))
}

/// Whether the parent of `v`, a level of the chain from `g`'s top to the
/// root, and every level above it are `f`'s as stored: `g` has one node at
/// `v` and the products there are `f`'s nodes in order, so no node of `f`
/// died at `v` and the levels above read the same nodes. The test reads
/// the child, never the level it decides on: at `g`'s top a node of `f` can
/// lose a pair and no node.
#[inline]
fn kept_above(run: &ApplyRun, v: VtreeIdx) -> bool {
    run.g_widths[v.idx()] == 1 && run.products.is_complete(v.idx())
}

/// Build the level at `t` from its children's, by the route it is given, and
/// release the children's grids.
///
/// `before` is the output nodes the cap check at the next level boundary
/// counts besides this level's: a level of known size that would fail that
/// check is refused before it is built ([`refuse_past_cap`]).
///
/// `fold` is a spine level's wanted cells; whether the level was folded on
/// them alone is returned, with the level's pairs where its route counted
/// them. `kept` is a chain level's proper wanted set, which the pass route
/// builds alone.
#[expect(clippy::too_many_arguments)]
fn build_level(
    eng: &Engine,
    run: &mut ApplyRun,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    sweep: &mut Sweep<'_>,
    (t, left, right): (VtreeIdx, VtreeIdx, VtreeIdx),
    before: u64,
    fold: Option<wanted::Fold<'_>>,
    kept: Option<&wanted::Wanted>,
) -> Result<(bool, Option<usize>), OperationError> {
    let vtree = sweep.vtree;
    let shape = run.shape(t, left, right);
    let (left_idx, right_idx) = (left.idx(), right.idx());
    // Before this level's output reserve fires, so the allocator can
    // reuse the children's slabs for it.
    if !run.restoring {
        drop_dead_children(f, g, shape);
    }

    // A counted level takes no relabel: the routes that build it put the
    // coefficients on.
    let mut counted = vtree.counted() && super::counted::counted_at(f, g, t.idx());
    if counted && sweep.targets.contains(t.idx()) && !summed_level_folds(run, f, g, sweep, shape) {
        #[cfg(test)]
        if fold.is_some() && g.level(t).pair_counts_column().is_some() {
            super::tests::count_column::note_spine_counted(1);
        }
        expand_summed_level(eng, f, g, t)?;
        counted = false;
    }
    let mut pairs = None;
    let passes = run.passing && (f.passes(t.idx()) || g.passes(t.idx()));
    assert!(passes || kept.is_none(), "chain level {} does not pass", t.idx());
    let taken = if passes {
        pairs = super::relabel::take_pass_level(eng, run, f, g, shape, vtree, kept)?;
        true
    } else {
        take_level_fast_path(eng, run, f, g, shape)? || (!counted && take_relabel_level(eng, run, f, g, shape, sweep)?)
    };
    debug_assert!(
        taken || !run.cone.free_at(t.idx()) || g.reached().last() == Some(&t),
        "a free level at {} takes the other operand's level",
        t.idx(),
    );

    // A level over a child that holds only its wanted cells must keep to its
    // own: only the stream route's row loop does.
    let keeps = fold.as_ref().is_some_and(|w| w.forced && !w.wanted.is_every());
    assert!(!(taken && keeps), "spine level {} over a wanted fold was taken whole", t.idx());
    let mut on_wanted = false;
    let mut child_marginal = false;
    let mut emitted = false;
    if !taken {
        // One decision per level, taken before any of the level's storage
        // is touched: the marginal plan and the two gates read only metadata.
        let here = Operands { f: f.here(shape), g: g.here(shape) };
        let marginal = run.level_marginal(here, shape, sweep.targets);
        child_marginal = marginal.left_now || marginal.right_now;
        let plan = plan_marginal_level(here, shape, run, &marginal);
        let mut route = route_level(
            &plan,
            &marginal,
            run.sparse_gate(shape, here.f.t, here.g.t),
        );
        if describes_marginal_child(eng, run, here, sweep, shape, (&plan, &marginal), route) {
            route = Route::MarginalChild;
        }
        // A level over a child summed here keeps its route, and its
        // coefficients go into that child's values below; so does a level
        // the plain dense routes were chosen for, its coefficients put on
        // after the build. The sparse-marginal route and the plain dense
        // ones write f's as they build where they can.
        let folds = counted && marginal.is_target;
        let summed_child = counted && child_marginal && !folds;
        let dense_counted = counted && !summed_child && !folds && matches!(route, Route::PlainDense | Route::Dense);
        #[cfg(test)]
        if dense_counted {
            crate::test_helpers::note_counted_dense();
        }
        let emits = dense_counted || summed_child && route == Route::SparseMarg;
        let counting = match () {
            _ if folds => Counting::Fold,
            _ if !summed_child && !dense_counted => Counting::Off,
            _ if emits && emits_coefficients(eng, run, (&*f, &*g), shape) => Counting::Emit,
            _ => Counting::After,
        };
        #[cfg(test)]
        if folds && child_marginal {
            super::tests::count_column::note_target(3);
        }
        if folds {
            cheap_assert!(matches!(route, Route::Stream { .. }), "level {} folds its coefficients off the stream route", t.idx());
        } else if counted {
            cheap_assert!(
                run.products.arena.is_bump()
                    && (marginal.left_any || marginal.right_any) == child_marginal
                    && !marginal.is_target,
                "level {} has pair coefficients and cannot take the sparse route",
                t.idx()
            );
            if !summed_child && !dense_counted {
                route = Route::Sparse;
            }
        }
        route.validate(here, shape, &marginal, run)?;
        note_route(t, route);
        let wanted = fold
            .as_ref()
            .filter(|w| matches!(route, Route::Stream { .. }) && wanted::on_wanted(w))
            .map(|w| w.wanted);
        assert!(matches!(route, Route::Stream { .. }) || !keeps, "spine level {} over a wanted fold takes {route:?}", t.idx());
        on_wanted = wanted.is_some();
        #[cfg(test)]
        if on_wanted && counting == Counting::Fold {
            super::tests::count_column::note_spine_counted(0);
        }
        #[cfg(test)]
        if summed_child && fold.as_ref().is_some_and(|w| w.forced) {
            super::tests::count_column::note_spine_counted(2);
        }

        match route {
            Route::Sparse if !counted && counts_root(sweep, f, g, shape, &plan) => {
                sweep.counted = Some(count_sparse_root(eng, run, f, g, shape, sweep)?);
            }
            Route::Sparse => {
                run_sparse_level(eng, run, f, g, shape, &plan, counted)?;
                run.products
                    .note_sparse_built(t.idx(), shape.f.here, shape.g.here);
            }
            // Claims no grid of its own: the parent that densifies its
            // product list prices that grid.
            Route::SparseMarg => {
                emitted = build_level_dense(eng, run, here, LevelBuild { shape, route, plan, wanted: None, counting }, sweep)?;
            }
            _ => {
                // Priced before its grid is claimed: a level that cannot fit
                // is refused here, named, rather than grown into the budget.
                let priced = price_dense_level(eng.limits(), run, here, shape, route)?;
                refuse_past_cap(eng.limits(), run, here, shape, route, before)?;
                #[cfg(debug_assertions)]
                let predicted = super::price::complete_level(run, here, shape, route)
                    .filter(|_| wanted.is_none())
                    .map(|level| (level, eng.limits().mark()));
                emitted = build_level_dense(eng, run, here, LevelBuild { shape, route, plan, wanted, counting }, sweep)?;
                #[cfg(debug_assertions)]
                if let Some((level, mark)) = predicted {
                    let built = run.levels[t.idx()].slot_count() as u128;
                    let work = u128::from(eng.limits().work_since(mark));
                    debug_assert!(
                        (level.nodes, level.work) == (built, work),
                        "level {} built {built} nodes for {work} units where {level:?} was read",
                        t.idx(),
                    );
                }
                debug_assert!(
                    priced.is_none_or(|p| p.admits(built_pairs(&run.levels[t.idx()]))),
                    "level {} holds {} pairs where its count found {priced:?}",
                    t.idx(),
                    built_pairs(&run.levels[t.idx()]),
                );
            }
        }
        if emitted {
            #[cfg(debug_assertions)]
            check_emitted_coefficients(eng, run, (&*f, &*g), shape)?;
            collect_emitted(eng, run, f.vtree(), shape)?;
        }
        if summed_child {
            fold_summed_child(eng, run, (&*f, &*g), shape, (route, emitted))?;
        } else if emitted {
            eng.limits().try_push(&mut run.lists.whole, t)?;
            if run.levels[t.idx()].pair_counts_column().is_none() && eng.limits().memory_unbounded() {
                close_in_sweep(run.levels, run.products, shape);
            }
        } else if dense_counted {
            multiply_built_level(eng, run, (&*f, &*g), shape)?;
            if run.levels[t.idx()].pair_counts_column().is_none() && eng.limits().memory_unbounded() {
                close_in_sweep(run.levels, run.products, shape);
            }
        }
    }

    let structural = !run.levels[t.idx()].is_marginal();
    run.built_marginal |= !structural;
    // A plain conjunction has no marginal level. A child is marginal for
    // good once its parent is built: a later cascade sums out the parent too.
    let marginal = |c: VtreeIdx| run.levels[c.idx()].is_marginal();
    if structural && (child_marginal || taken && !run.plain && (marginal(left) || marginal(right))) {
        run.lists.inline_at.push(t);
    }
    if run.plain && !taken {
        owed::note_operand_level(run, f, g, vtree, t);
    }
    // Release this level's children's grid regions for a later level to
    // reuse, before the next iteration's own reserve fires.
    run.reclaim_child_grids(left_idx, right_idx, f.output().vtree);
    Ok((on_wanted, pairs))
}

/// Take the operands' coefficients at level `shape.t`, whose child this
/// conjunction summed, into that child's values: from the column the
/// sparse route or the build (`emitted`) wrote, or from one written here
/// after any other route.
fn fold_summed_child(
    eng: &Engine,
    run: &mut ApplyRun,
    (f, g): (&Held<'_>, &Held<'_>),
    shape: LevelShape,
    (route, emitted): (Route, bool),
) -> Result<(), OperationError> {
    use crate::diagram::ChildSide;
    use super::counted;
    let t = shape.t.idx();
    if emitted {
        eng.limits().try_push(&mut run.lists.whole, shape.t)?;
    } else if route != Route::Sparse {
        multiply_built_level(eng, run, (f, g), shape)?;
    }
    let child = match run.levels[shape.left.idx()].is_marginal() {
        true => (shape.left.idx(), ChildSide::Left),
        false => (shape.right.idx(), ChildSide::Right),
    };
    counted::fold_into_values(eng, run.levels, t, child)
}

/// Whether summed level `shape.t`, at which an operand level has
/// coefficients, folds them into its values ([`Counting::Fold`]): only f's
/// level has them, the values are integers, and the level takes the stream
/// route, not a pass, an identity fast path or another route.
fn summed_level_folds(run: &ApplyRun, f: &Held<'_>, g: &Held<'_>, sweep: &Sweep<'_>, shape: LevelShape) -> bool {
    let t = shape.t.idx();
    if f.level(t).pair_counts_column().is_none()
        || g.level(t).pair_counts_column().is_some()
        || sweep.ws.is_some()
        || run.passing && (f.passes(t) || g.passes(t))
        || takes_identity(run, shape)
    {
        return false;
    }
    let here = Operands { f: f.here(shape), g: g.here(shape) };
    let marginal = run.level_marginal(here, shape, sweep.targets);
    let plan = plan_marginal_level(here, shape, run, &marginal);
    let route = route_level(&plan, &marginal, run.sparse_gate(shape, here.f.t, here.g.t));
    matches!(route, Route::Stream { .. })
}

/// Whether level `shape.t` may take an identity fast path
/// ([`take_level_fast_path`]): an operand of width 1 that is the identity
/// on both children, or one of width 0.
fn takes_identity(run: &ApplyRun, shape: LevelShape) -> bool {
    let (l, r) = (shape.left.idx(), shape.right.idx());
    let identity = |width: usize, of: &[bool]| width == 0 || width == 1 && of[l] && of[r];
    identity(shape.f.here, run.f_identity) || identity(shape.g.here, run.g_identity)
}

/// Write the coefficients of summed level `t` as copies in the operand
/// that has them, which [`super::counted::expand_unread`] left owned.
///
/// On a spine level this runs after [`wanted::find`] read the level: the
/// copies hold the same pairs, so its wanted sets stand, but it priced the
/// fold by the stored pairs and not by the copies. Copies and not the fold
/// into a summed child's values, which would change the pairs it read.
fn expand_summed_level(eng: &Engine, f: &mut Held<'_>, g: &mut Held<'_>, t: VtreeIdx) -> Result<(), OperationError> {
    #[cfg(test)]
    super::tests::count_column::note_target(1);
    #[cfg(test)]
    if g.level(t).pair_counts_column().is_some() {
        super::tests::count_column::note_target(6);
    }
    fn expand(eng: &Engine, op: &mut Held<'_>, t: VtreeIdx) -> Result<(), OperationError> {
        if op.level(t).pair_counts_column().is_none() {
            return Ok(());
        }
        debug_assert!(!op.is_viewed(), "a summed level with coefficients is read without a view");
        let tdd = op.owned().expect("an operand left with coefficients at a summed level is owned");
        #[cfg(test)]
        super::tests::count_column::note_copied(t);
        tdd.write_level_copies(eng.limits(), t)
    }
    expand(eng, f, t)?;
    expand(eng, g, t)
}

/// Whether level `shape.t`, of the plain dense routes with no child summed
/// here or of the sparse-marginal route over one, takes f's coefficients as
/// its pairs' ([`Counting::Emit`]): only f's level has a column and neither
/// operand level repeats a pair. A node then holds one pair per candidate,
/// each with its f pair's coefficient; by Lemma 3 no two candidates give
/// one pair unless a child is a vtree leaf, where [`collect_emitted`] sums
/// them.
fn emits_coefficients(eng: &Engine, run: &ApplyRun, (f, g): (&Held<'_>, &Held<'_>), shape: LevelShape) -> bool {
    use super::counted;
    let t = shape.t.idx();
    f.level(t).pair_counts_column().is_some()
        && g.level(t).pair_counts_column().is_none()
        && counted::whole_at(eng.limits(), run, (f, g), t) == (true, true)
}

/// Collect the equal pairs of level `shape.t`, built with f's coefficients,
/// where a child is a vtree leaf: two candidates of a node that reach one
/// label give equal pairs. Elsewhere no node repeats a pair, which debug
/// builds check.
fn collect_emitted(eng: &Engine, run: &mut ApplyRun, vtree: &crate::vtree::Vtree, shape: LevelShape) -> Result<(), OperationError> {
    let level = &mut run.levels[shape.t.idx()];
    if super::counted::leaf_side(vtree, shape).is_none() {
        #[cfg(debug_assertions)]
        {
            let mut copy = level.clone();
            debug_assert_eq!(copy.collect_pair_counts(&crate::limits::Limits::new()).ok(), Some(0), "level {} built with f's coefficients repeats a pair", shape.t.idx());
        }
        return Ok(());
    }
    let _collected = level.collect_pair_counts(eng.limits())?;
    #[cfg(test)]
    if _collected > 0 {
        super::tests::count_column::note_collected(0);
        if level.pair_counts_column().is_some_and(|c| c.has_wide()) {
            super::tests::count_column::note_collected(1);
        }
    }
    Ok(())
}

/// The coefficients the sink wrote on level `shape.t`, equal pairs
/// collected, are those the pass puts on the level built without them, on
/// levels of fewer than 4,096 pairs.
#[cfg(debug_assertions)]
fn check_emitted_coefficients(
    eng: &Engine,
    run: &mut ApplyRun,
    (f, g): (&Held<'_>, &Held<'_>),
    shape: LevelShape,
) -> Result<(), OperationError> {
    let t = shape.t.idx();
    if run.levels[t].pairs.len() >= 4096 {
        return Ok(());
    }
    // By node, as multisets: the pass sorts a node it collects, which the
    // collection after the build need not.
    let nodes = |level: &TddLevel| {
        let mut out = Vec::new();
        level.for_each_counted_node(|_, pairs, cs| {
            let mut node: Vec<_> = pairs.iter().copied().zip(cs.iter().copied()).collect();
            node.sort_unstable();
            out.push(node);
        });
        out
    };
    let mut plain = run.levels[t].clone();
    plain.pairs.drop_counts();
    let built = std::mem::replace(&mut run.levels[t], plain);
    let whole = run.lists.whole.len();
    multiply_built_level(eng, run, (f, g), shape)?;
    run.lists.whole.truncate(whole);
    let passed = std::mem::replace(&mut run.levels[t], built);
    let mut collected = run.levels[t].clone();
    collected.collect_pair_counts(&crate::limits::Limits::new())?;
    assert_eq!(nodes(&collected), nodes(&passed), "level {t}: the sink's coefficients against the pass's");
    Ok(())
}

/// Put the coefficients on level `shape.t`, built by a route other than the
/// sparse one from operand levels of which one has some.
fn multiply_built_level(
    eng: &Engine,
    run: &mut ApplyRun,
    (f, g): (&Held<'_>, &Held<'_>),
    shape: LevelShape,
) -> Result<(), OperationError> {
    use super::counted;
    let t = shape.t.idx();
    let leaf = counted::leaf_side(f.vtree(), shape);
    let whole = counted::whole_at(eng.limits(), run, (f, g), t);
    counted::multiply_level(eng.limits(), run, (Some(f.level(t)), g.level(t)), whole, (shape, leaf), None)
}

/// Whether a level the sparse routes were chosen for, with a marginal child
/// and not summed out, takes the marginal-child route instead, so that its
/// pairs are written as their description ([`compose::plan_marginal`]):
/// under bounded-precision weights, where the operand levels are affine and
/// each child side is complete or carried. Such a level is every cell of
/// its grid, which the sparse routes would find one product at a time.
fn describes_marginal_child(
    eng: &Engine,
    run: &ApplyRun,
    here: Operands<Here<'_>>,
    sweep: &Sweep<'_>,
    shape: LevelShape,
    (plan, marginal): (&MarginalPlan, &LevelMarg),
    route: Route,
) -> bool {
    let (li, ri) = (shape.left.idx(), shape.right.idx());
    if !matches!(route, Route::Sparse | Route::SparseMarg)
        || !(marginal.left_any || marginal.right_any)
        || marginal.is_target
        || !sweep.ws.as_ref().is_some_and(|w| w.is_bounded())
        || crate::diagram::stored_levels_forced()
        || grid_lookups_forced()
    {
        return false;
    }
    #[cfg(debug_assertions)]
    debug_assert_sides_order(run, shape, plan.sides);
    let complete = Sides {
        left: run.products.is_complete(li),
        right: run.products.is_complete(ri),
    };
    let grouped = plan.both_multi_pair
        && !plan.sides.left.is_passthrough()
        && !plan.sides.right.is_passthrough();
    compose::plan_marginal(
        eng.limits(),
        here.f.t,
        here.g.t,
        shape,
        plan.sides,
        complete,
        grouped,
    )
    .is_some()
}

/// Check that each child side of `shape` a description reads through its
/// grid, every side `sides` does not carry, is marked complete exactly
/// where its grid is in cell order.
#[cfg(debug_assertions)]
pub(super) fn debug_assert_sides_order(run: &ApplyRun, shape: LevelShape, sides: Sides<SidePlan>) {
    let check = |c: VtreeIdx, widths: (usize, usize), side: SidePlan| {
        if side.carrier.is_none() {
            run.products.debug_assert_order(c.idx(), widths, run.levels[c.idx()].is_marginal(), true);
        }
    };
    check(shape.left, (shape.f.left, shape.g.left), sides.left);
    check(shape.right, (shape.f.right, shape.g.right), sides.right);
}

/// How the sweep delivers its result and handles refused operands.
pub(crate) enum ConjoinMode<'a> {
    Build,
    Count,
    /// Build, and give the operands back intact on refusal. `free` names
    /// each operand's free levels ([`ApplyRun::cone`]), which only a plain
    /// conjunction may have.
    Restore { free: Operands<VtreeMask<'a>> },
    /// Build into an owned `f`'s level array, `g` read through a view whose
    /// plan [`Plan::cone`](crate::restructure::embed::Plan::cone) built:
    /// `cone` lists the internal levels with a leaf of `g` under them up to
    /// `g`'s top, children first, and `free` holds the others, the chain
    /// from `g`'s top to the root included, which the sweep reaches up a
    /// level at a time ([`Cone::chain`](super::setup::Cone)).
    Adopt { free: VtreeMask<'a>, cone: &'a [VtreeIdx] },
}

/// Conjoin a plain owned `f` and a plain `g` read through a view whose leaves
/// are among `f`'s ([`ConjoinMode::Adopt`]): only the levels of `cone` and
/// the leaves and tops beside them are read, and the result takes `f`'s
/// level array, with every level outside them as `f` had it.
pub(crate) fn apply_and_adopting(
    eng: &Engine,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    free: VtreeMask<'_>,
    cone: &[VtreeIdx],
) -> Result<Tdd, OperationError> {
    debug_assert!(f.owned().is_some() && g.is_viewed());
    apply_and_held(eng, f, g, VtreeMask::default(), ConjoinMode::Adopt { free, cone }).map(Conjoined::diagram)
}

/// Conjoin structural, unweighted operands, returning them intact on refusal,
/// with each operand's free levels ([`ApplyRun::cone`]) in `free`.
pub(crate) fn apply_and_restoring(
    eng: &Engine,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    free: Operands<VtreeMask<'_>>,
) -> Result<Tdd, OperationError> {
    debug_assert!(
        !f.tdd().has_marginal_level()
            && !g.tdd().has_marginal_level()
    );
    apply_and_held(
        eng,
        f,
        g,
        VtreeMask::default(),
        ConjoinMode::Restore { free },
    )
    .map(Conjoined::diagram)
}

/// Give a refused conjunction's operands back what it took: identity levels
/// to their owned operands, latest first, the nodes and arenas of the levels
/// `lists.lent` names to f, which lends only where it is owned, and the free
/// regions ([`region::give_back_regions`]).
fn give_back(
    levels: &mut [TddLevel],
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    lists: &super::setup::SweepLists,
    cone: super::setup::Cone<'_>,
) {
    for &(t, from_f) in lists.carried.iter().rev() {
        match from_f {
            true => f.uncarry(t, &mut levels[t]),
            false => g.uncarry(t, &mut levels[t]),
        }
    }
    for &t in &lists.lent {
        f.swap_arenas(t, &mut levels[t]);
    }
    region::give_back_regions(levels, cone, f, g);
}

/// What [`apply_and_core`] returns: the conjunction, or only its model count
/// when the root was counted instead of built.
pub(crate) enum Conjoined {
    Built(Tdd),
    Counted(num_bigint::BigUint),
}

impl Conjoined {
    pub(super) fn diagram(self) -> Tdd {
        match self {
            Self::Built(out) => out,
            Self::Counted(_) => unreachable!("only a count request returns a count"),
        }
    }
}

/// Build a conjunction, emitting the levels in `targets` as marginal values.
///
/// The sweep consumes operand levels as it proceeds. An error leaves both
/// operands partially drained; retrying requires copies taken before the call.
/// No swap to the narrower operand here: callers of this borrowed path keep
/// per-operand bookkeeping by side, and `conjoin_checked` swaps. The result's
/// marginal references are tagged before return. Allocation, cancellation and
/// output-cap failures return [`OperationError`].
///
/// Count mode may return the model count instead of building the root, when
/// it is one product on the sparse route with no weights.
/// Otherwise the diagram is built and the caller counts it.
pub(crate) fn apply_and_core(
    eng: &Engine,
    f: &mut Tdd,
    g: &mut Tdd,
    targets: VtreeMask<'_>,
    mode: ConjoinMode,
) -> Result<Conjoined, OperationError> {
    apply_and_held(eng, &mut Held::owning(f), &mut Held::owning(g), targets, mode)
}

/// [`apply_and_core`] of operands each owned or borrowed: a borrowed operand is read in place, weights and marginal levels
/// included, and an owned operand's levels are dropped as the sweep reads
/// them ([`apply_and_held`]).
pub(crate) fn apply_and_either(
    eng: &Engine,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    targets: VtreeMask<'_>,
) -> Result<Tdd, OperationError> {
    apply_and_held(eng, f, g, targets, ConjoinMode::Build).map(Conjoined::diagram)
}

/// [`apply_and_core`] of operands each owned or borrowed ([`Held`]). A
/// borrowed operand is on the operands' vtree as it is, with no free level:
/// the caller copies one that is not so first. Its weight store is copied
/// into the result's, which takes every marginal level it has; an owned
/// operand's is moved there.
fn apply_and_held(
    eng: &Engine,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    targets: VtreeMask<'_>,
    mode: ConjoinMode,
) -> Result<Conjoined, OperationError> {
    let (free, listed) = match mode {
        ConjoinMode::Restore { free } => (free, None),
        ConjoinMode::Adopt { free, cone } => (Operands { f: VtreeMask::default(), g: free }, Some(cone)),
        _ => (Operands::default(), None),
    };
    debug_assert!(
        [(&*f, free.f), (&*g, free.g)]
            .into_iter()
            .all(|(op, free)| !op.is_borrowed() || op.is_viewed() || free.is_empty()),
        "a borrowed operand on its own vtree has no free level",
    );
    let count_root = matches!(mode, ConjoinMode::Count);
    let restoring = matches!(mode, ConjoinMode::Restore { .. });
    let lim = eng.limits();
    lim.eager_reclaim();

    let _op = lim.begin_operation();

    let vtree = Arc::clone(f.vtree());
    // The sweep reads the vtree's weights when a level holds or comes to
    // hold values, and otherwise runs as an unweighted conjunction.
    let ws = vtree
        .weights()
        .filter(|_| !targets.is_empty() || f.tdd().has_marginal_level() || g.tdd().has_marginal_level());
    debug_assert!(
        ws.is_some()
            || !f
                .tdd()
                .levels
                .iter()
                .chain(g.tdd().levels.iter())
                .any(|l| l.is_weight_marginal()),
        "an operand has weight-marginal levels on a vtree without weights"
    );
    // Nothing but pairs changes hands: no weights, no summed-out level,
    // and, as the setup finds, no marginal level.
    let unmarked = ws.is_none() && targets.is_empty();
    // A built conjunction, restoring or not, that sums no level and
    // carries no weights takes the subtrees at which
    // both operands are constant true whole from `f`, as the identity fast
    // paths carry them: the setup finds them (`mark_constant_true`). Most levels of two
    // diagrams on a large vtree that each mention a few of its variables
    // are such levels.
    let find_free = unmarked
        && !f.is_viewed()
        && !g.is_viewed()
        && matches!(mode, ConjoinMode::Build | ConjoinMode::Restore { .. });

    // Early return for zero inputs: `x ∧ 0 = 0`.
    // Avoids allocating the output's levels and arenas for unsatisfiable operands.
    let num_nodes = vtree.num_nodes();
    lim.charge_work(num_nodes as u64);
    if f.tdd().is_zero() || g.tdd().is_zero() {
        lim.check_stop()?;
        let levels = diagram::try_take_levels(eng, num_nodes)?;
        return diagram::Assembly::from_levels(eng, vtree, levels)
            .finish(TddNodeId {
                vtree: f.output().vtree,
                local: ZERO,
            })
            .map(Conjoined::Built);
    }

    let mut scratch = eng.scratch.apply.workspace.checkout(eng);
    if vtree.counted() {
        super::counted::note_under_marginal(lim, &vtree, (&*f, &*g), &mut scratch.lists.under_marginal)?;
    }
    let found_free = find_free && free.f.is_empty() && free.g.is_empty() && {
        lim.try_resize(&mut scratch.constant, num_nodes, false)?;
        super::setup::mark_constant_true(
            &vtree,
            Operands {
                f: f.own_levels().expect("free levels are found only on unviewed operands"),
                g: g.own_levels().expect("free levels are found only on unviewed operands"),
            },
            &mut scratch.constant[..num_nodes],
        )
    };
    // A conjunction that consumes an owned `f` whose free regions it takes
    // adopts `f`'s level array as the result's: the regions stay where they
    // are, the sweep builds into the workspace's side array, and the finish
    // moves the levels the conjunction visited into `f`'s array. No level
    // outside them is taken from the pool, moved or given back.
    let adopted = (found_free || listed.is_some()) && !restoring && !f.is_borrowed();
    let levels = match adopted {
        true => {
            let mut side = std::mem::take(&mut scratch.side);
            if let Some(missing) = num_nodes.checked_sub(side.len()) {
                lim.reserve(&mut side, missing)?;
                side.resize_with(num_nodes, TddLevel::new);
            }
            side.truncate(num_nodes);
            side
        }
        false => diagram::try_take_levels(eng, num_nodes)?,
    };
    let mut assembly = diagram::Assembly::from_levels(eng, Arc::clone(&vtree), levels);
    let levels = assembly.levels_mut();
    let kind = crate::apply::conjoin::streaming_marginal::stream_kind(ws);
    let mut run = apply_and_setup(
        eng,
        &vtree,
        Operands { f: &*f, g: &*g },
        (targets, free, found_free, listed),
        kind,
        levels,
        &mut scratch,
    )?;
    run.restoring = restoring;
    run.adopted = adopted;
    let plain = unmarked && !run.entry_marginality.any();
    run.plain = plain;
    debug_assert!(
        free.f.is_empty() && free.g.is_empty() || plain,
        "only a plain conjunction reads free levels",
    );
    let cone = run.cone;

    // `g_identity[t]` is true when `g` computes constant-true over subtree
    // `t`, so `f`'s nodes pass through unchanged (`x ∧ 1 = x`) and the
    // construction can `mem::swap` them into the output instead of running
    // the per-node inner loop; `f_identity` is the symmetric case, where
    // `g`'s nodes are cloned across. A leaf is identity iff only the One label
    // is referenced by parent pairs; an internal node iff it is width-1 with
    // both children identity, which the sweep accretes as it goes up. The
    // predicate is incomplete; a miss only sends a small grid down the dense
    // path.
    //
    // The levels under a free level are read by no level the sweep builds.
    init_leaf_identity_over(eng, run.g_identity, g, cone.built, cone.tops, cone.leaves)?;
    init_leaf_identity_over(eng, run.f_identity, f, cone.built, cone.tops, cone.leaves)?;
    run.passing = f.passes_any() || g.passes_any();
    if run.passing {
        refute_passed_leaves(&vtree, Operands { f: &*f, g: &*g }, &mut run, cone.built);
    }
    if run.entry_marginality.any() {
        refuse_summed_leaf_reads(Operands { f: &*f, g: &*g }, Operands { f: run.f_identity, g: run.g_identity }, cone.leaves)?;
    }

    apply_leaf_levels(eng, &mut run)?;

    let canon_leaves = super::leaf_seed::seed_output_leaves(
        f,
        g,
        cone.leaves,
        run.levels,
        Operands {
            f: &run.f_identity[..],
            g: &run.g_identity[..],
        },
        ws,
    );
    // Taken here, after the setup and before the regions or the sweep move
    // or drop any operand level: an access that changed a level would have
    // dropped them.
    let closed = Operands {
        f: f.tdd().levels.is_closed(),
        g: g.tdd().levels.is_closed(),
    };
    if vtree.has_regions() {
        super::leaf_seed::carry_region_leaves(lim, &vtree, cone.leaves, run.levels, f, g)?;
    }
    let carried = region::take_regions(&vtree, lim, &mut run, f, g, closed)?;
    lim.level_settled(carried as u64);
    let mut sweep = Sweep {
        vtree: &vtree,
        targets,
        ws,
        count_root,
        counted: None,
    };
    if let Err(e) = sweep_levels(eng, &mut run, f, g, &mut sweep) {
        if run.restoring {
            give_back(run.levels, f, g, run.lists, cone);
        }
        return Err(e);
    }
    if run.dead {
        if run.restoring {
            give_back(run.levels, f, g, run.lists, run.cone);
        }
        return Ok(Conjoined::Built(dead_conjunction(eng, assembly, f.output().vtree)?));
    }
    // The levels the sweep built, short of the chain where it stopped.
    let cone = run.cone;
    if let Some(count) = sweep.counted {
        return Ok(Conjoined::Counted(count));
    }
    let fused = if sweep.ws.is_none() {
        owed::fused_built_levels(&vtree, &run, f, g, sweep.targets)
    } else {
        Vec::new()
    };

    // A refusal leaves the leaves rewritten before it onto slots of the same
    // values, which the operands read alike.
    if let Err(e) = crate::marginal::canonicalize_weighted_leaf_refs(
        lim,
        &canon_leaves,
        &vtree,
        run.levels,
        ws,
    ) {
        if run.restoring {
            give_back(run.levels, f, g, run.lists, cone);
        }
        return Err(e);
    }

    let out_local = compute_apply_output(f, g, &run, &vtree).unwrap_or(ZERO);
    let out_vtree = f.output().vtree;
    let output = TddNodeId {
        vtree: out_vtree,
        local: out_local,
    };

    // A plain conjunction changed no level an identity fast path carried,
    // and such a level brings its whole subtree along, since the other
    // operand is the identity under it. So the result owes contraction the
    // levels it built and whatever the operands owed; seeding every level
    // made the minimization after a join as long as the diagram. A level the
    // relabelling route moved is its carrier's, but some subtree under it is
    // a product, so it is owed as built.
    //
    // The result's loose levels (`owed::loose_levels`): a carried level
    // where its carrier has it loose, and a level under one the
    // conjunction built where the operands and the sibling's product
    // grid do not prove it tight. The other operand's entry at a carried
    // level is for a level the result did not take: an operand embedded
    // onto a wider scope has every level it gained loose, and a small
    // factor joined to a large diagram gained the large one's levels,
    // which made the prune after the join walk it. Listing every level
    // the conjunction built made that prune walk every one of them.
    let loose = if plain {
        // In level order, for the lookups of the loose levels and the
        // contraction's worklists.
        run.lists.as_operand.sort_unstable();
        run.lists.outer_held.sort_unstable();
        run.lists.pass_levels.sort_unstable_by_key(|e| e.0);
        // The operands' loose levels are carried unread, with their counts:
        // a prune reads the result's once, where reading them here would
        // read them again at each conjunction.
        let loose = match (f.dirty().loose(), g.dirty().loose()) {
            (Some(lf), Some(lg)) => Some(owed::loose_levels(&vtree, &run, g.reached(), Operands { f: lf, g: lg })),
            _ => None,
        };
        owed::split_built(&vtree, &mut run, g.reached());
        loose
    } else {
        run.lists.collect_built(cone.built, g.reached());
        run.lists.keep_seat_closes(closed);
        None
    };
    let lists = run.lists;
    // An adopting conjunction moves the levels it visited into `f`'s array,
    // which becomes the result's, and gives the side array back to the
    // workspace with what it then holds of `f` emptied.
    let mut taken_dirty = None;
    let side = match adopted {
        true => {
            let f = f.owned().expect("an adopting conjunction owns f");
            taken_dirty = Some(std::mem::take(&mut f.dirty));
            let mut own = std::mem::take(&mut f.levels).into_vec();
            let levels = assembly.levels_mut();
            for t in visited(&vtree, cone, g.reached()) {
                levels[t].swap_with(&mut own[t]);
            }
            std::mem::swap(levels, &mut own);
            for t in visited(&vtree, cone, g.reached()) {
                own[t] = TddLevel::new();
            }
            Some(own)
        }
        false => None,
    };
    let finished = if plain {
        let mut owed = match taken_dirty {
            Some(over) => crate::diagram::Dirty::stacked_onto(over, g.dirty(), lists.built.len()),
            None => crate::diagram::Dirty::stacked(g.dirty(), f.dirty(), lists.built.len()),
        };
        owed.requeue(
            crate::diagram::Pass::LeafContract,
            lists.twin_free.iter().map(|t| t.0),
        );
        // The levels it built are also all it changed, and so all the seat
        // closes: a carried level, and a free one, is as the operand's end
        // left it, as is a level the relabelling route moved from a closed
        // carrier.
        lists.keep_seat_closes(closed);
        assembly
            .finish_with_or_return(output, owed, &lists.owed_twins, Some(&lists.built[..]))
            .map(|mut out| {
                if !adopted {
                    out.levels.know_pairs_beside(carried, cone.built);
                }
                if let Some(loose) = loose {
                    out.dirty.restore_loose(Some(Box::new(loose)));
                    out.dirty.dedup_above(num_nodes);
                }
                #[cfg(debug_assertions)]
                crate::reduce::contract::debug_assert_no_twins_under(eng, &out, &lists.twin_free);
                out
            })
    } else {
        // Apply emits self-describing marginal refs — bit-30 set is an inline
        // count, bit-30 clear a bare slot; see `INLINE_VALUE_BIT` for why
        // that polarity — so a bit-30-clear ref here is never an already-inline
        // count. The refs are inlined before the seat, which closes the
        // levels as inlined, so that a refusal still finds the assembly to
        // give the operands their levels back from. A plain conjunction has
        // no marginal level, and so no ref to inline; leaving its levels
        // alone keeps them known closed.
        //
        // The seat closes what a plain one closes and the carried levels
        // the inlining or the leaf canonicalization rewrote.
        //
        // The subtrees both operands are constant true at are `f`'s levels
        // as `f`'s end left them, with no marginal level and no level above
        // them: no ref there points into a marginal level. The result owes
        // contraction what `f` owed there and the levels the conjunction
        // visited.
        for &leaf in &canon_leaves {
            if let Some(parent) = vtree.node(VtreeIdx(leaf as u32)).parent()
                && !lists.seat_closes(parent.idx(), closed)
            {
                lists.built.push(parent);
            }
        }
        let levels = assembly.levels_mut();
        let at = std::mem::take(&mut lists.inline_at);
        let rewrote = |t: VtreeIdx| {
            if !lists.seat_closes(t.idx(), closed) {
                lists.built.push(t);
            }
        };
        let inlined = crate::diagram::inline_small_marginal_refs_in(lim, &vtree, levels, &at, rewrote);
        lists.inline_at = at;
        #[cfg(debug_assertions)]
        if inlined.is_ok() {
            let levels = assembly.levels_mut();
            let marked = |t: VtreeIdx, c: VtreeIdx, side| !levels[c.idx()].is_marginal() || levels[t.idx()].has_value_refs(side);
            for &t in cone.built.iter().filter(|t| !levels[t.idx()].is_marginal()) {
                let (left, right) = vtree.children(t);
                use crate::diagram::ChildSide::{Left, Right};
                debug_assert!(marked(t, left, Left) && marked(t, right, Right), "level {} missed by the inlining", t.idx());
            }
        }
        match inlined {
            Ok(()) if cone.constant => {
                let owed = match taken_dirty {
                    Some(over) => crate::diagram::Dirty::stacked_onto(over, &Default::default(), cone.built.len()),
                    None => crate::diagram::Dirty::stacked(&Default::default(), f.dirty(), cone.built.len()),
                };
                assembly.finish_with_or_return(output, owed, cone.built, Some(&lists.built[..]))
            }
            Ok(()) => assembly.finish_changed_or_return(output, Some(&lists.built[..])),
            Err(e) => Err((e, assembly)),
        }
    };
    let mut out = match finished {
        Ok(out) => out,
        Err((e, mut assembly)) => {
            if restoring {
                // A level the relabelling route moved goes back keeping the
                // count its carrier kept, which is the count left on it.
                for &t in &lists.relabel_moved {
                    assembly.levels_mut()[t].settle_held_pairs();
                }
                give_back(assembly.levels_mut(), f, g, lists, cone);
            }
            return Err(e);
        }
    };
    // Recorded where the level's marginal child is still its only one.
    for &t in &fused {
        let (left, right) = vtree.children(t);
        let marginal = |c: VtreeIdx| out.levels[c.idx()].is_marginal();
        if !marginal(t) && marginal(left) != marginal(right) {
            out.dirty.set_fused(eng, t.0);
        }
    }
    // Where the level or a child is marginal the record is pair fusion's.
    for &t in &lists.whole {
        let (left, right) = vtree.children(t);
        if ![t, left, right].iter().any(|c| out.levels[c.idx()].is_marginal()) {
            out.dirty.set_fused(eng, t.0);
        }
    }
    #[cfg(debug_assertions)]
    {
        let recorded: Vec<VtreeIdx> = fused
            .iter()
            .copied()
            .filter(|t| out.dirty.is_fused(t.0))
            .collect();
        crate::test_helpers::check::marginal::debug_assert_pair_fusion_saturated(
            &out,
            Some(&recorded),
            "conjunction",
        );
    }
    if let Some(side) = side {
        scratch.side = side;
    }
    Ok(Conjoined::Built(out))
}

/// Refuse a leaf summed out in one operand that the other reads, as
/// [`Route::validate`](super::route::Route::validate) refuses an internal
/// level: the product there would read a summed value as a grid coordinate.
#[cold]
#[inline(never)]
fn refuse_summed_leaf_reads(ops: Operands<&Held<'_>>, identity: Operands<&[bool]>, leaves: &[VtreeIdx]) -> Result<(), OperationError> {
    for &x in leaves {
        let (f, g) = (ops.f.level(x.idx()).is_marginal(), ops.g.level(x.idx()).is_marginal());
        if (f && !g && !identity.g[x.idx()]) || (g && !f && !identity.f[x.idx()]) {
            return Err(OperationError::MarginalLevel(x));
        }
    }
    Ok(())
}

/// Clear each operand's identity flag at a leaf it passes to: the flag was
/// read off the level a pass-through's slot names, whose pairs are not the
/// pass-through's.
#[cold]
fn refute_passed_leaves(vtree: &Vtree, ops: Operands<&Held<'_>>, run: &mut ApplyRun, built: &[VtreeIdx]) {
    for &t in built {
        let (left, right) = vtree.children(t);
        for (op, identity) in [(ops.f, &mut *run.f_identity), (ops.g, &mut *run.g_identity)] {
            if op.passes(t.idx()) {
                for c in [left, right] {
                    if vtree.node(c).is_leaf() && !op.is_free(c.idx()) {
                        identity[c.idx()] = false;
                    }
                }
            }
        }
    }
}

/// The false conjunction a sweep that built an empty level returns at once,
/// in place of the levels it holds.
#[cold]
fn dead_conjunction(eng: &Engine, mut assembly: diagram::Assembly<'_>, root: VtreeIdx) -> Result<Tdd, OperationError> {
    let levels = assembly.levels_mut();
    let fresh = diagram::try_take_levels(eng, levels.len())?;
    diagram::return_levels(eng, std::mem::replace(levels, fresh));
    let mut out = assembly.finish(TddNodeId { vtree: root, local: ZERO })?;
    out.dirty.set_loose(Some(Vec::new()));
    Ok(out)
}

