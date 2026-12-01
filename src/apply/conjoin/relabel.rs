//! The relabelling route: a level where one operand is one node with one pair.
//!
//! Above the variables an operand depends on, each level of it holds the one
//! node its output reaches, with one pair: the path down to its support. Call
//! that operand the narrow one and the other the carrier. The product of the
//! carrier's node `i` with the narrow node `(l, r)` is node `i`'s own pairs
//! `(a, b)`, each side carried to its product `(a ∧ l, b ∧ r)` at the child
//! level, less the pairs one of whose products is false. No two pairs meet,
//! so the level is one pass over the carrier's pairs with two array reads
//! each, where the general routes join the two operands' pairs on their
//! children. Distinct carrier pairs stay distinct, since the products of the
//! distinct nodes of one child level are distinct nodes, so the level needs
//! no deduplication either.
//!
//! Where neither side renumbers anything — each child's products are the
//! carrier's nodes in order, as when the child is complete and the narrow
//! operand has one node there — no pair changes and none dies: the carrier's
//! level is the output as it stands and moves into it, as the identity fast
//! path moves one. A conjunction with an operand whose support sits under one
//! subtree then costs the levels of that subtree; every level above it is
//! moved, whatever its size.

use crate::apply::conjoin::held::Held;
use crate::diagram::{ChildSide, EncodedChildRef, ImplicitLevel};
use super::identity::publish_identity_level;
use super::drive::compose::PassedChild;
use super::drive::wanted::Wanted;
use super::products::{FNodeIdx, GNodeIdx, Grid, ProductEntry, ProductNodeIdx};
use super::*;

/// How one child side of a relabelled level maps the carrier's child
/// references.
enum SideMap<'a> {
    /// Each reference is its own product.
    Identity,
    /// A leaf child: the product of a carrier label with the narrow
    /// operand's label, from the leaf conjunction table.
    Leaf(u32),
    /// The product of each carrier node, `NO_PRODUCT` where false.
    Nodes(&'a [u32]),
}

impl<'a> SideMap<'a> {
    /// The map of a child side whose narrow-operand reference is `label`:
    /// the leaf table on a leaf, else `buf` when the product store filled it,
    /// else the identity.
    fn of(leaf: bool, label: u32, filled: bool, buf: &'a [u32]) -> SideMap<'a> {
        if leaf {
            SideMap::Leaf(label)
        } else if filled {
            SideMap::Nodes(buf)
        } else {
            SideMap::Identity
        }
    }

    #[inline(always)]
    fn get(&self, child: u32) -> u32 {
        match self {
            SideMap::Identity => child,
            SideMap::Leaf(label) => CONJOIN_GRID[child as usize][*label as usize],
            // Safety: a structural reference indexes its child level, whose
            // width the map was built over.
            SideMap::Nodes(map) => unsafe { *map.get_unchecked(child as usize) },
        }
    }

    fn is_identity(&self) -> bool {
        match self {
            SideMap::Identity => true,
            SideMap::Leaf(label) => *label == LeafLabel::One as u32,
            SideMap::Nodes(_) => false,
        }
    }
}

/// The one pair of `tdd`'s level `t` when the level has one node with one
/// pair, and nothing otherwise: nothing on a level of other than one slot
/// (`width`), on a marginal level, whose one slot is a value and no node,
/// on a level that holds no node, or on a level with coefficients, which
/// the relabelling route does not take.
pub(super) fn single_pair(tdd: &Held<'_>, t: usize, width: usize) -> Option<ChildPair> {
    if width != 1 {
        return None;
    }
    let level = &tdd.level(t);
    if level.is_marginal() || level.nodes().len() != 1 || level.pair_count_at(0) != 1 || level.pair_counts_column().is_some() {
        return None;
    }
    level.pairs_iter_of_idx(0).next()
}

/// Build the level at `shape.t` by relabelling when one operand is one node
/// with one pair there, and say whether it did.
///
/// Declines, leaving everything as it was, on any level the general routes
/// must see: a marginal level on either operand, a marginal child other
/// than one the output carries from the carrier, a target, a weighted
/// sweep, and a root the count mode counts instead of building. So in a sweep that
/// sums levels out (`and_marginalizing_where`) it takes the levels beside and
/// above the targets: each is structure whose children's products are one
/// node per live cell, as in a plain conjunction. And on an operand an
/// earlier sum left marginal levels in, it reads through each one the other
/// operand is constant-true over, whose counts the output keeps as they
/// are.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when the level's arenas or the product
/// store's growth is refused, and [`OperationError::Stopped`] when the stop
/// fires on the poll inside the pass.
pub(super) fn take_relabel_level(
    eng: &Engine,
    run: &mut ApplyRun,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    shape: LevelShape,
    sweep: &Sweep<'_>,
) -> Result<bool, OperationError> {
    let (t, left, right) = (shape.t, shape.left, shape.right);
    let ti = t.idx();
    // Neither operand one node here: no level is cheaper to turn away.
    if shape.f.here != 1 && shape.g.here != 1 {
        return Ok(false);
    }
    if relabel_forced_off()
        || sweep.ws.is_some()
        || sweep.targets.contains(ti)
        || (sweep.count_root && t == sweep.vtree.root())
        || f.level(ti).is_marginal()
        || g.level(ti).is_marginal()
    {
        return Ok(false);
    }
    // The one-pair test before the marginal state, which reads three levels.
    let (carrier_f, one) = match (
        single_pair(g, ti, shape.g.here),
        single_pair(f, ti, shape.f.here),
    ) {
        (Some(pair), _) => (true, pair),
        (None, Some(pair)) => (false, pair),
        (None, None) => return Ok(false),
    };
    let marginal = run.level_marginal(Operands { f: f.here(shape), g: g.here(shape) }, shape, sweep.targets);
    if marginal.is_target {
        return Ok(false);
    }
    // A marginal child is read through only where the output's level there
    // is the carrier's own, which an identity fast path moved because the
    // narrow operand is constant-true over it: each carrier reference to
    // it, a slot or an inline count, is then its own product, as the
    // general routes pass that side through.
    let carried = |c: VtreeIdx| run.lists.carried_from(c.idx(), carrier_f);
    if (marginal.left_any && !carried(left)) || (marginal.right_any && !carried(right)) {
        return Ok(false);
    }

    let vtree = sweep.vtree;
    let pools = &eng.scratch.apply;
    let (mut left_buf, mut right_buf) = (
        pools.relabel_left.checkout(eng),
        pools.relabel_right.checkout(eng),
    );
    let side_map = |c: VtreeIdx, label: u32, buf: &mut Vec<u32>| -> Result<bool, OperationError> {
        if vtree.node(c).is_leaf() {
            return Ok(false);
        }
        let ci = c.idx();
        let identity = Operands {
            f: run.f_identity[ci],
            g: run.g_identity[ci],
        };
        run.products.column(
            eng,
            ci,
            (run.f_widths[ci], run.g_widths[ci]),
            (carrier_f, label),
            identity,
            buf,
        )
    };
    let left_filled = side_map(left, one.left.raw(), &mut left_buf)?;
    let right_filled = side_map(right, one.right.raw(), &mut right_buf)?;
    let lm = SideMap::of(
        vtree.node(left).is_leaf(),
        one.left.raw(),
        left_filled,
        &left_buf,
    );
    let rm = SideMap::of(
        vtree.node(right).is_leaf(),
        one.right.raw(),
        right_filled,
        &right_buf,
    );
    let width = if carrier_f {
        shape.f.here
    } else {
        shape.g.here
    };

    if lm.is_identity() && rm.is_identity() {
        // Every pair is its own product: the carrier's level is the output.
        match carrier_f {
            true => f.carry(eng.limits(), ti, &mut run.levels[ti])?,
            false => g.carry(eng.limits(), ti, &mut run.levels[ti])?,
        }
        run.lists.carry(ti, carrier_f, true);
        publish_identity_level(run.products, ti, width);
        run.products.note_complete(ti);
        note_relabelled(true);
        return Ok(true);
    }

    let mut map = pools.relabel_map.checkout(eng);
    let carrier = if carrier_f {
        &f.level(ti)
    } else {
        &g.level(ti)
    };
    let pairs = relabel_level(eng, carrier, &mut run.levels[ti], width, &lm, &rm, &mut map)?;
    // A plain conjunction's seat closes the level as it stands.
    if run.plain {
        run.levels[ti].leave_live_pairs(pairs);
    }
    let nodes = run.levels[ti].nodes().len();
    run.products
        .publish_relabelled(eng, ti, carrier_f, &map, nodes)?;
    note_relabelled(false);
    Ok(true)
}

/// Write the carrier level's nodes into `level`, each pair carried through
/// the two side maps and dropped where either side's product is false, and
/// a node only where a pair survives; `map` receives each carrier node's
/// output node, `NO_PRODUCT` for one that died. Returns the level's live
/// pairs.
fn relabel_level(
    eng: &Engine,
    carrier: &TddLevel,
    level: &mut TddLevel,
    width: usize,
    lm: &SideMap<'_>,
    rm: &SideMap<'_>,
    map: &mut Vec<u32>,
) -> Result<usize, OperationError> {
    let lim = eng.limits();
    map.clear();
    lim.reserve(map, width)?;
    // The arena takes no more than the carrier's, plus the one pair of a
    // one-pair node, which waits there until the node is known to keep it
    // alone and stores it inline.
    let pre_pairs_cap = level.pairs.capacity();
    level.reserve_on(lim, width, carrier.pairs.len() + 1)?;
    lim.charge_output_pairs(level.pairs.capacity().saturating_sub(pre_pairs_cap));
    let mut gate = lim.gate_with(APPLY_POLL_STRIDE);
    let mut inline = 0usize;
    // An implicit carrier's pairs are generated a run of nodes at a time.
    carrier.try_for_each_node::<OperationError>(0..width, |_, pairs| {
        gate.poll(pairs.len() as u64)?;
        let out = level.pairs.stored_mut();
        let start = out.len();
        for pair in pairs {
            let l = lm.get(pair.left.raw());
            if l == NO_PRODUCT {
                continue;
            }
            let r = rm.get(pair.right.raw());
            if r == NO_PRODUCT {
                continue;
            }
            out.push(ChildPair::new(NodeIdx(l), NodeIdx(r)));
        }
        let survivors = out.len() - start;
        if survivors == 0 {
            map.push(NO_PRODUCT);
            return Ok(());
        }
        map.push(level.nodes.stored().len() as u32);
        if survivors == 1 {
            let pair = out.pop().expect("one survivor");
            level.nodes.stored_mut().push(EncodedNode::inline(pair));
            inline += 1;
        } else {
            level
                .try_push_multi_by_range(lim.level_width_cap(), start, survivors)?;
        }
        Ok(())
    })?;
    gate.flush()?;
    level.shrink_arrays();
    Ok(level.pairs.len() + inline)
}

/// Build the level at `shape.t`, where an operand passes through
/// ([`Held::passes`]): its node `i` there is the identity over its node `i`
/// at the child it passes to, and it has no variable under the other child.
/// Where the other operand has a level here, the product of the passing
/// node `i` with its node `j` is node `j`'s pairs, the passed side carried
/// to its product with `i` and the other side as it stands; where it also
/// passes, to the other child, it is the one pair of `i` and `j`. Cells are
/// emitted in order, `f`'s node major.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when the level's arenas or the product
/// store's growth is refused, and [`OperationError::Stopped`] when the stop
/// fires on the poll inside the pass.
#[inline(never)]
pub(super) fn take_pass_level(
    eng: &Engine,
    run: &mut ApplyRun,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    shape: LevelShape,
    vtree: &crate::vtree::Vtree,
    kept: Option<&Wanted>,
) -> Result<Option<usize>, OperationError> {
    let lim = eng.limits();
    let (t, left, right) = (shape.t, shape.left, shape.right);
    let ti = t.idx();
    // An operand passes a level only as a view onto another vtree, and an
    // operand on another vtree than its partner's had its coefficients
    // written as copies at the conjunction's entry.
    debug_assert!(
        f.level(ti).pair_counts_column().is_none() && g.level(ti).pair_counts_column().is_none(),
        "pass level {ti} has pair coefficients",
    );
    let (wf, wg) = (shape.f.here, shape.g.here);
    let pass_f = f.passes(ti);
    let passing = if pass_f { &*f } else { &*g };
    let passed_left = !passing.is_free(left.idx());
    let (cp, co) = if passed_left { (left, right) } else { (right, left) };
    let pinned = passing.pinned(ti, cp.idx());
    let literals = passing.literals(ti);
    if pass_f && g.passes(ti) {
        let pins = Operands { f: pinned, g: g.pinned(ti, co.idx()) };
        let rows = Operands { f: literals, g: g.literals(ti) };
        return cross_level(eng, run, ti, (wf, wg), passed_left, pins, rows, kept).map(Some);
    }
    if let Some(wanted) = kept {
        return kept_pass_level(eng, run, (f, g), shape, vtree, wanted).map(Some);
    }
    let (wp, wo) = if pass_f { (wf, wg) } else { (wg, wf) };
    let identity_p = if pass_f { &run.f_identity } else { &run.g_identity };
    if wp == 1 && identity_p[cp.idx()] && identity_p[co.idx()] {
        // The passing operand is constant true here.
        return match pass_f {
            true => super::identity::apply_identity_fast_path::<false>(eng, shape, g, run),
            false => super::identity::apply_identity_fast_path::<true>(eng, shape, f, run),
        }
        .map(|()| None);
    }
    let carrier_f = !pass_f;
    let fixed = |i: usize| pinned.unwrap_or(i as u32);
    let pools = &eng.scratch.apply;
    let cp_leaf = vtree.node(cp).is_leaf();
    let c = cp.idx();
    let widths = (run.f_widths[c], run.g_widths[c]);
    let grid = match cp_leaf {
        true => None,
        false => Some(run.products.grid(c, widths, Operands { f: run.f_identity[c], g: run.g_identity[c] })),
    };
    let narrow = if carrier_f { widths.1 } else { widths.0 };
    let unchanged = match grid {
        None => wp == 1 && fixed(0) == LeafLabel::One as u32,
        Some(grid) => matches!(grid, Grid::Cells) && narrow == 1,
    };
    if unchanged {
        // Every pair is its own product: the carrier's level is the output.
        match carrier_f {
            true => f.carry(lim, ti, &mut run.levels[ti])?,
            false => g.carry(lim, ti, &mut run.levels[ti])?,
        }
        run.lists.carry(ti, carrier_f, true);
        note_carried_as_operand(run, ti, carrier_f);
        publish_identity_level(run.products, ti, wo);
        run.products.note_complete(ti);
        return Ok(None);
    }
    let (lists, slab) = (matches!(grid, Some(Grid::Lists)), matches!(grid, Some(Grid::Slab(_))));
    let composed = match grid {
        Some(grid @ (Grid::Cells | Grid::Slab(_))) if pinned.is_none() && !pass_composed_forced_off() => {
            let carrier = if carrier_f { f.level(ti) } else { g.level(ti) };
            let side = if passed_left { ChildSide::Left } else { ChildSide::Right };
            let w = widths.1;
            let child = match grid {
                Grid::Cells if literals.is_none() => PassedChild::Complete { width: w },
                _ => PassedChild::Cells(|s: i64, i: i64| {
                    let (s, i) = (s as usize, i as usize);
                    if literals.is_some_and(|rows| rows >> i & 1 == 0) {
                        return NO_PRODUCT;
                    }
                    let at = if carrier_f { s * w + i } else { i * w + s };
                    match grid {
                        Grid::Slab(slab) => slab[at],
                        _ => at as u32,
                    }
                }),
            };
            super::drive::compose::plan_pass(lim, carrier, (wp, wo), (carrier_f, side), child)
        }
        _ => None,
    };
    let carrier_pairs = if carrier_f { f.level(ti) } else { g.level(ti) }.pairs.len();
    if let Some(composed) = composed
        && compose_pass(eng, run, shape, (carrier_f, carrier_pairs), composed)?
    {
        note_pass_composed(slab);
        return Ok(None);
    }
    if lists
        && pinned.is_none()
        && !pass_numbered_forced_off()
        && carry_numbered(eng, run, f, g, shape, carrier_f, passed_left)?
    {
        return Ok(None);
    }
    let grid = match cp_leaf {
        true => None,
        false => Some(run.products.grid(c, widths, Operands { f: run.f_identity[c], g: run.g_identity[c] })),
    };
    // The passed child's products with passing node `i` are its cells
    // `(k, fixed(i))` over the carrier's nodes `k` where the carrier is `f`,
    // else `(fixed(i), k)`, read off its grid in place; a sparse level's are
    // scattered into one row of the carrier's width per passing node.
    let (si, sk) = if carrier_f { (1, widths.1) } else { (widths.1, 1) };
    let stride = if carrier_f { widths.0 } else { widths.1 };
    // A sparse child's products are read by the carrier's node there
    // instead: offsets in `columns`, then each one's passing nodes and
    // products in `inverse`.
    let mut columns = pools.relabel_left.checkout(eng);
    let mut inverse = pools.relabel_right.checkout(eng);
    let (mut sparse, mut sorted) = (false, false);
    if let Some(Grid::Lists) = grid {
        if !pass_listed_forced_off()
            && let Some(rising) =
                run.products.invert_columns(eng, c, carrier_f, (pinned, wp), stride, (&mut columns, &mut inverse))?
        {
            (sparse, sorted) = (true, rising);
        }
        if !sparse {
            run.products.scatter_columns(eng, c, carrier_f, (pinned, wp), stride, &mut columns)?;
        }
    }
    let mut map = pools.relabel_map.checkout(eng);
    map.clear();
    let mut list = Vec::new();
    if !sparse {
        lim.reserve(&mut map, wf * wg)?;
    }
    let carrier = if carrier_f { f.level(ti) } else { g.level(ti) };
    let level = &mut run.levels[ti];
    let pre_pairs_cap = level.pairs.capacity();
    // The sparse cells write at most one pair per listed product of a
    // carrier pair's passed child, and a node only where one is written: the
    // dense bounds, every cell and every carrier pair per passing node, run to
    // gigabytes on wide levels whose lists are short.
    let (nodes, pairs) = match sparse {
        true => {
            let mut listed = 0;
            carrier.for_each_node_pair(|_, pair| {
                let y = if passed_left { pair.left.raw() } else { pair.right.raw() } as usize;
                listed += (columns[y + 1] - columns[y]) as usize;
            });
            (listed.min(wf * wg), listed + 1)
        }
        false => (wf * wg, wp * carrier.pairs.len() + 1),
    };
    level.reserve_on(lim, nodes, pairs)?;
    lim.charge_output_pairs(level.pairs.capacity().saturating_sub(pre_pairs_cap));
    let mut rows = PassRows {
        carrier,
        width: wo,
        passing: wp,
        f_major: pass_f,
        literals,
        gate: lim.gate_with(APPLY_POLL_STRIDE),
        width_cap: lim.level_width_cap(),
        inline: 0,
        dropped: false,
    };
    // Each read is built once per passing node and moves its offsets in: one
    // that borrowed them reloaded them after every pair the cell wrote.
    let base = move |i: usize| fixed(i) as usize * si;
    let cols: &[u32] = &columns;
    // Safety, for the reads below: a structural reference indexes its child
    // level, whose width the grid and the columns were built over.
    match (passed_left, grid) {
        (true, Some(Grid::Lists)) if sparse => rows.emit_listed::<true>(lim, level, &mut list, (&columns, &inverse), sorted)?,
        (false, Some(Grid::Lists)) if sparse => rows.emit_listed::<false>(lim, level, &mut list, (&columns, &inverse), sorted)?,
        (true, None) => rows.emit::<true, true, _>(level, &mut map, |i| { let x = fixed(i) as usize; move |k| CONJOIN_GRID[k as usize][x] })?,
        (false, None) => rows.emit::<false, true, _>(level, &mut map, |i| { let x = fixed(i) as usize; move |k| CONJOIN_GRID[k as usize][x] })?,
        (true, Some(Grid::Cells)) => rows.emit::<true, false, _>(level, &mut map, |i| { let b = base(i); move |k| (b + k as usize * sk) as u32 })?,
        (false, Some(Grid::Cells)) => rows.emit::<false, false, _>(level, &mut map, |i| { let b = base(i); move |k| (b + k as usize * sk) as u32 })?,
        (true, Some(Grid::Slab(slab))) => rows.emit::<true, true, _>(level, &mut map, |i| { let b = base(i); move |k| unsafe { *slab.get_unchecked(b + k as usize * sk) } })?,
        (false, Some(Grid::Slab(slab))) => rows.emit::<false, true, _>(level, &mut map, |i| { let b = base(i); move |k| unsafe { *slab.get_unchecked(b + k as usize * sk) } })?,
        (true, Some(Grid::Lists)) => rows.emit::<true, true, _>(level, &mut map, |i| { let row = &cols[i * stride..]; move |k| unsafe { *row.get_unchecked(k as usize) } })?,
        (false, Some(Grid::Lists)) => rows.emit::<false, true, _>(level, &mut map, |i| { let row = &cols[i * stride..]; move |k| unsafe { *row.get_unchecked(k as usize) } })?,
    }
    if !cp_leaf && !pass_levels_forced_off() {
        note_pass_level(rows.dropped);
        run.lists.pass_levels.push((ti, cp, rows.dropped));
    }
    let (mut gate, inline) = (rows.gate, rows.inline);
    gate.flush()?;
    level.shrink_arrays();
    let nodes = level.nodes().len();
    let pairs = level.pairs.len() + inline;
    if run.plain {
        level.leave_live_pairs(pairs);
    }
    match sparse {
        true => {
            note_pass_listed(carrier_f, list.len(), wf * wg);
            run.products.publish_listed(ti, (wf, wg), list, nodes)?;
        }
        false => run.products.publish_cells(eng, ti, wg, &map, nodes)?,
    }
    Ok(Some(pairs))
}

/// Each set bit of `bits`, rows of `words` words, as its row and column, in
/// order.
#[inline(always)]
fn for_each_cell<E>(bits: &[u64], words: usize, mut visit: impl FnMut(usize, usize) -> Result<(), E>) -> Result<(), E> {
    for (a, row) in bits.chunks_exact(words.max(1)).enumerate() {
        for (w, &word) in row.iter().enumerate() {
            let mut m = word;
            while m != 0 {
                visit(a, w * 64 + m.trailing_zeros() as usize)?;
                m &= m - 1;
            }
        }
    }
    Ok(())
}

/// [`take_pass_level`] on the cells of `wanted` alone, a node each where
/// its product is live, published as a product list; the level's pairs are
/// returned. The passed child holds every cell these read, or its absent
/// cells are dead. A listed child is read by the carrier's node there and a
/// search among its passing nodes, not as a grid.
///
/// # Errors
///
/// As [`take_pass_level`].
fn kept_pass_level(
    eng: &Engine,
    run: &mut ApplyRun,
    (f, g): (&Held<'_>, &Held<'_>),
    shape: LevelShape,
    vtree: &crate::vtree::Vtree,
    wanted: &Wanted,
) -> Result<usize, OperationError> {
    let lim = eng.limits();
    let (t, left) = (shape.t, shape.left);
    let ti = t.idx();
    let (wf, wg) = (shape.f.here, shape.g.here);
    let pass_f = f.passes(ti);
    let passing = if pass_f { f } else { g };
    let passed_left = !passing.is_free(left.idx());
    let cp = if passed_left { left } else { shape.right };
    let pinned = passing.pinned(ti, cp.idx());
    let (wp, wo) = if pass_f { (wf, wg) } else { (wg, wf) };
    let carrier_f = !pass_f;
    let fixed = |i: usize| pinned.unwrap_or(i as u32);
    let c = cp.idx();
    let widths = (run.f_widths[c], run.g_widths[c]);
    let grid = match vtree.node(cp).is_leaf() {
        true => None,
        false => Some(run.products.grid(c, widths, Operands { f: run.f_identity[c], g: run.g_identity[c] })),
    };
    let (si, sk) = if carrier_f { (1, widths.1) } else { (widths.1, 1) };
    let stride = if carrier_f { widths.0 } else { widths.1 };
    let pools = &eng.scratch.apply;
    let mut columns = pools.relabel_left.checkout(eng);
    let mut inverse = pools.relabel_right.checkout(eng);
    let mut sorted = None;
    if let Some(Grid::Lists) = grid {
        sorted = run.products.invert_columns(eng, c, carrier_f, (pinned, wp), stride, (&mut columns, &mut inverse))?;
        if sorted.is_none() {
            run.products.scatter_columns(eng, c, carrier_f, (pinned, wp), stride, &mut columns)?;
        }
    }
    let carrier = if carrier_f { f.level(ti) } else { g.level(ti) };
    let words = wg.div_ceil(64);
    let carrier_node = |a: usize, b: usize| if pass_f { b } else { a };
    let mut scratch = Vec::new();
    let mut pairs = 0usize;
    for_each_cell::<OperationError>(wanted.bits(), words, |a, b| {
        pairs += carrier.pairs_read(carrier_node(a, b), &mut scratch).len();
        Ok(())
    })?;
    let mut list = Vec::new();
    lim.reserve(&mut list, wanted.cells() as usize)?;
    let level = &mut run.levels[ti];
    let pre_pairs_cap = level.pairs.capacity();
    level.reserve_on(lim, wanted.cells() as usize, pairs + 1)?;
    lim.charge_output_pairs(level.pairs.capacity().saturating_sub(pre_pairs_cap));
    let mut rows = PassRows {
        carrier,
        width: wo,
        passing: wp,
        f_major: pass_f,
        literals: passing.literals(ti),
        gate: lim.gate_with(APPLY_POLL_STRIDE),
        width_cap: lim.level_width_cap(),
        inline: 0,
        dropped: false,
    };
    let base = move |i: usize| fixed(i) as usize * si;
    let cols: &[u32] = &columns;
    let (found, _) = inverse.as_chunks::<2>();
    let key = |i: usize| if pinned.is_some() { 0 } else { i as u32 };
    let search = move |y: u32, x: u32| {
        let row = &found[cols[y as usize] as usize..cols[y as usize + 1] as usize];
        let at = match sorted {
            Some(true) => row.binary_search_by_key(&x, |e| e[0]).ok(),
            _ => row.iter().position(|e| e[0] == x),
        };
        at.map_or(NO_PRODUCT, |k| row[k][1])
    };
    let cells = (wanted.bits(), words, pass_f);
    // Safety, for the reads below: a structural reference indexes its child
    // level, whose width the grid and the columns were built over.
    match (passed_left, grid) {
        (true, None) => rows.emit_kept::<true, _>(level, &mut list, cells, |i| { let x = fixed(i) as usize; move |k| CONJOIN_GRID[k as usize][x] })?,
        (false, None) => rows.emit_kept::<false, _>(level, &mut list, cells, |i| { let x = fixed(i) as usize; move |k| CONJOIN_GRID[k as usize][x] })?,
        (true, Some(Grid::Cells)) => rows.emit_kept::<true, _>(level, &mut list, cells, |i| { let b = base(i); move |k| (b + k as usize * sk) as u32 })?,
        (false, Some(Grid::Cells)) => rows.emit_kept::<false, _>(level, &mut list, cells, |i| { let b = base(i); move |k| (b + k as usize * sk) as u32 })?,
        (true, Some(Grid::Slab(slab))) => rows.emit_kept::<true, _>(level, &mut list, cells, |i| { let b = base(i); move |k| unsafe { *slab.get_unchecked(b + k as usize * sk) } })?,
        (false, Some(Grid::Slab(slab))) => rows.emit_kept::<false, _>(level, &mut list, cells, |i| { let b = base(i); move |k| unsafe { *slab.get_unchecked(b + k as usize * sk) } })?,
        (true, Some(Grid::Lists)) if sorted.is_some() => rows.emit_kept::<true, _>(level, &mut list, cells, |i| { let x = key(i); move |y| search(y, x) })?,
        (false, Some(Grid::Lists)) if sorted.is_some() => rows.emit_kept::<false, _>(level, &mut list, cells, |i| { let x = key(i); move |y| search(y, x) })?,
        (true, Some(Grid::Lists)) => rows.emit_kept::<true, _>(level, &mut list, cells, |i| { let row = &cols[i * stride..]; move |k| unsafe { *row.get_unchecked(k as usize) } })?,
        (false, Some(Grid::Lists)) => rows.emit_kept::<false, _>(level, &mut list, cells, |i| { let row = &cols[i * stride..]; move |k| unsafe { *row.get_unchecked(k as usize) } })?,
    }
    let (mut gate, inline) = (rows.gate, rows.inline);
    gate.flush()?;
    level.shrink_arrays();
    let nodes = level.nodes().len();
    let pairs = level.pairs.len() + inline;
    if run.plain {
        level.leave_live_pairs(pairs);
    }
    run.lists.kept.push(ti);
    run.products.publish_listed(ti, (wf, wg), list, nodes)?;
    Ok(pairs)
}

/// Record that the carrier's level `t` is the output's, pair for pair, with
/// the carrier's numbering on both children: a child the carrier has tight
/// is then tight in the output where it has the carrier's node count
/// ([`SweepLists::as_operand`](super::setup::SweepLists::as_operand)).
fn note_carried_as_operand(run: &mut ApplyRun, t: usize, carrier_f: bool) {
    if !pass_tight_forced_off() {
        run.lists.as_operand.push((t, if carrier_f { 1 } else { 2 }));
    }
}

/// [`take_pass_level`] where the passed child's products are the carrier's
/// nodes there in order, each with one passing node, and every pair of a
/// carrier node here meets the same passing node: each carrier node is then
/// one cell, its pairs unchanged, so the carrier's level is the output and
/// its products are again the carrier's nodes in order. Where the carrier is
/// `g`, the cells are in order only if the passing nodes rise with the
/// carrier's. False, with nothing built, where any of this fails.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when a table's growth or the carrier's copy
/// is refused, and [`OperationError::Stopped`] when the stop fires.
fn carry_numbered(
    eng: &Engine,
    run: &mut ApplyRun,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    shape: LevelShape,
    carrier_f: bool,
    passed_left: bool,
) -> Result<bool, OperationError> {
    let lim = eng.limits();
    let ti = shape.t.idx();
    let c = if passed_left { shape.left.idx() } else { shape.right.idx() };
    let (wf, wg) = (shape.f.here, shape.g.here);
    let (wp, wo) = if carrier_f { (wg, wf) } else { (wf, wg) };
    let stride = if carrier_f { run.f_widths[c] } else { run.g_widths[c] };
    let mut partner = eng.scratch.apply.relabel_map.checkout(eng);
    if !run.products.carrier_numbered(eng, c, carrier_f, (wp, stride), &mut partner)? {
        return Ok(false);
    }
    let mut list = Vec::new();
    lim.reserve(&mut list, wo)?;
    let mut gate = lim.gate_with(APPLY_POLL_STRIDE);
    let carrier = if carrier_f { f.level(ti) } else { g.level(ti) };
    let walked = match (passed_left, carrier_f) {
        (true, true) => numbered_cells::<true, true>(carrier, &partner, wo, &mut gate, &mut list),
        (true, false) => numbered_cells::<true, false>(carrier, &partner, wo, &mut gate, &mut list),
        (false, true) => numbered_cells::<false, true>(carrier, &partner, wo, &mut gate, &mut list),
        (false, false) => numbered_cells::<false, false>(carrier, &partner, wo, &mut gate, &mut list),
    };
    match walked {
        Ok(()) => {}
        Err(None) => {
            note_pass_numbered(false);
            return Ok(false);
        }
        Err(Some(error)) => return Err(error),
    }
    gate.flush()?;
    match carrier_f {
        true => f.carry(lim, ti, &mut run.levels[ti])?,
        false => g.carry(lim, ti, &mut run.levels[ti])?,
    }
    run.lists.carry(ti, carrier_f, true);
    note_carried_as_operand(run, ti, carrier_f);
    note_pass_numbered(true);
    run.products.publish_listed(ti, (wf, wg), list, wo)?;
    Ok(true)
}

/// [`carry_numbered`]'s walk: the cell of each of the carrier's first `wo`
/// nodes, the passing node `partner` gives its pairs' passed child on the
/// left where `LEFT`, into `list`, which has room; `Err(None)` where a
/// node's pairs meet two passing nodes, or, where the carrier is `g`, the
/// passing nodes fall.
fn numbered_cells<const LEFT: bool, const CARRIER_F: bool>(
    carrier: &TddLevel,
    partner: &[u32],
    wo: usize,
    gate: &mut crate::limits::PollGate<'_>,
    list: &mut Vec<ProductEntry>,
) -> Result<(), Option<OperationError>> {
    let mut last = 0;
    match carrier.stored() {
        Some(stored) => {
            for (j, node) in stored.nodes()[..wo].iter().enumerate() {
                numbered_cell::<LEFT, CARRIER_F>(j, stored.of(node), partner, &mut last, gate, list)?;
            }
            Ok(())
        }
        None => carrier.try_for_each_node(0..wo, |j, pairs| {
            numbered_cell::<LEFT, CARRIER_F>(j, pairs, partner, &mut last, gate, list)
        }),
    }
}

/// [`numbered_cells`] at carrier node `j`, after a node whose passing node
/// was `last`.
#[inline(always)]
fn numbered_cell<const LEFT: bool, const CARRIER_F: bool>(
    j: usize,
    pairs: &[ChildPair],
    partner: &[u32],
    last: &mut u32,
    gate: &mut crate::limits::PollGate<'_>,
    list: &mut Vec<ProductEntry>,
) -> Result<(), Option<OperationError>> {
    gate.poll(pairs.len() as u64).map_err(Some)?;
    let passed = |pair: &ChildPair| partner[passed_side::<LEFT>(pair).0 as usize];
    let i = passed(&pairs[0]);
    if pairs[1..].iter().any(|pair| passed(pair) != i) || (!CARRIER_F && i < *last) {
        return Err(None);
    }
    *last = i;
    let (fi, gi) = if CARRIER_F { (j as u32, i) } else { (i, j as u32) };
    list.push(ProductEntry { f_idx: FNodeIdx(fi), g_idx: GNodeIdx(gi), prod_idx: ProductNodeIdx(j as u32) });
    Ok(())
}

/// [`take_pass_level`] where the passed child's cells the carrier reads are
/// affine and the carrier's level is too: the level is the description
/// `product` ([`plan_pass`](super::drive::compose::plan_pass)), the cells of
/// the passing nodes `kept` names (count, first, step) live, written as the
/// implicit route writes a level, the work clock and the output-pair meter
/// charged what the emit would charge over a carrier of `carrier_pairs`
/// pairs. False, with nothing built, where the route does not apply.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when the cell map's growth or a charge is
/// refused, [`OperationError::IndexOverflow`] past the level width cap, and
/// [`OperationError::Stopped`] when the stop fires.
fn compose_pass(
    eng: &Engine,
    run: &mut ApplyRun,
    shape: LevelShape,
    (carrier_f, carrier_pairs): (bool, usize),
    (product, kept): (ImplicitLevel, super::drive::compose::Kept),
) -> Result<bool, OperationError> {
    use super::drive::compose;
    let lim = eng.limits();
    let ti = shape.t.idx();
    let (wf, wg) = (shape.f.here, shape.g.here);
    let (wp, wo) = if carrier_f { (wg, wf) } else { (wf, wg) };
    let level = &mut run.levels[ti];
    if lim.bounded_growth() {
        return Ok(false);
    }
    // The capacities and the meter are those of the emit's reservation, every
    // cell and every carrier pair per passing node, which the emit keeps
    // after writing the level unless `shrink_arrays` hands it back.
    let size = (wf * wg, wp * carrier_pairs + 1);
    let meter = size.1.saturating_sub(level.pairs.capacity());
    // The emit polls each cell's pairs, a dead cell's too: the work is the
    // carrier's pairs for every passing node.
    let (n, first, step) = kept;
    let work = (wp * (product.pairs() / n)) as u64;
    if !lim.cannot_stop_within(work, meter as u64) {
        return Ok(false);
    }
    let mut map = eng.scratch.apply.relabel_map.checkout(eng);
    map.clear();
    lim.try_resize(&mut map, wf * wg, NO_PRODUCT)?;
    let nodes = product.nodes();
    compose::write(eng, product, level, size, &mut map[..nodes], work, (meter, 0))?;
    level.shrink_arrays();
    // `write` numbered every cell in order: so they are where every passing
    // node keeps its cells.
    if n < wp {
        map.fill(NO_PRODUCT);
        let kept = (0..n).map(|m| (m, first + m * step));
        match carrier_f {
            true => {
                for (j, cells) in map.chunks_exact_mut(wp).enumerate() {
                    for (m, i) in kept.clone() {
                        cells[i] = (j * n + m) as u32;
                    }
                }
            }
            false => {
                for (m, i) in kept {
                    for (j, cell) in map[i * wo..(i + 1) * wo].iter_mut().enumerate() {
                        *cell = (m * wo + j) as u32;
                    }
                }
            }
        }
    }
    run.products.publish_cells(eng, ti, wg, &map, nodes)?;
    Ok(true)
}

/// The cells of [`take_pass_level`] on a level where one operand passes and
/// the other, the carrier, has `width` nodes: the passing operand's node `i`
/// with the carrier's node `j` is `j`'s pairs, the passed side carried to its
/// product with `i`.
struct PassRows<'a> {
    carrier: &'a TddLevel,
    width: usize,
    passing: usize,
    /// Whether the passing operand is `f`, whose node is the major index of
    /// the cells.
    f_major: bool,
    /// Where the passed child is a leaf, the labels that reach a node
    /// ([`Held::literals`]).
    literals: Option<u8>,
    gate: crate::limits::PollGate<'a>,
    width_cap: usize,
    inline: usize,
    /// Whether a carrier pair lost its product with some passing node. A
    /// label `literals` leaves out is no node, and loses nothing.
    dropped: bool,
}

impl PassRows<'_> {
    /// Emit every cell into `level` in cell order, `f`'s node major, and
    /// the output node of each cell, or `NO_PRODUCT`, into `map`; `passed(i)`
    /// maps the passed child's node `c` to its product with passing node `i`,
    /// which is `NO_PRODUCT` only where `DEAD`.
    #[inline(always)]
    fn emit<const LEFT: bool, const DEAD: bool, P: Fn(u32) -> u32>(
        &mut self,
        level: &mut TddLevel,
        map: &mut Vec<u32>,
        passed: impl Fn(usize) -> P,
    ) -> Result<(), OperationError> {
        let carrier = self.carrier;
        match self.f_major {
            true => {
                for i in 0..self.passing {
                    let row = passed(i);
                    carrier.try_for_each_node::<OperationError>(0..self.width, |_, pairs| {
                        self.gate.poll(pairs.len() as u64)?;
                        self.cell::<LEFT, DEAD>(level, map, pairs, i, &row)
                    })?;
                }
                Ok(())
            }
            false => carrier.try_for_each_node::<OperationError>(0..self.width, |_, pairs| {
                self.gate.poll((pairs.len() * self.passing) as u64)?;
                let ([pair], None) = (pairs, self.literals) else {
                    return (0..self.passing).try_for_each(|i| self.cell::<LEFT, DEAD>(level, map, pairs, i, passed(i)));
                };
                let c = if LEFT { pair.left.raw() } else { pair.right.raw() };
                let nodes = level.nodes.stored_mut();
                let before = nodes.len();
                let mut dead = false;
                map.extend((0..self.passing).map(|i| {
                    let product = passed(i)(c);
                    if DEAD && product == NO_PRODUCT {
                        dead = true;
                        return NO_PRODUCT;
                    }
                    nodes.push(EncodedNode::inline(match LEFT {
                        true => ChildPair::new(NodeIdx(product), pair.right),
                        false => ChildPair::new(pair.left, NodeIdx(product)),
                    }));
                    (nodes.len() - 1) as u32
                }));
                self.inline += nodes.len() - before;
                self.dropped |= dead;
                Ok(())
            }),
        }
    }

    /// [`PassRows::emit`] where the passed child's products are listed by
    /// the carrier's node there: those of carrier node `y` are
    /// `inverse[2 * k]`, the passing node, and `inverse[2 * k + 1]`, the
    /// product, for `k` from `offsets[y]` to `offsets[y + 1]`. Only the
    /// products of the carrier's pairs are visited, so a dead cell costs
    /// nothing. The live cells go to `list` in cell order. A listed child is
    /// internal: on a chain over a leaf it lists no product of a label the
    /// chain leaves out ([`Held::literals`]), so the cells of that label die
    /// here. Where `rising`, each node's products rise by passing node.
    fn emit_listed<const LEFT: bool>(
        &mut self,
        lim: &crate::limits::Limits,
        level: &mut TddLevel,
        list: &mut Vec<ProductEntry>,
        (offsets, inverse): (&[u32], &[u32]),
        rising: bool,
    ) -> Result<(), OperationError> {
        let (found, _) = inverse.as_chunks::<2>();
        let products = |y: u32| &found[offsets[y as usize] as usize..offsets[y as usize + 1] as usize];
        match self.f_major {
            true => self.emit_listed_by_passing::<LEFT>(lim, level, list, &products),
            false => self.emit_listed_by_carrier::<LEFT>(lim, level, list, &products, rising),
        }
    }

    /// [`PassRows::emit_listed`] where the carrier is `f`, whose node is
    /// the major index: a carrier node's pairs are carried to their products
    /// with every passing node at once and grouped by passing node, by a
    /// merge where its products rise by passing node and it has few pairs.
    fn emit_listed_by_carrier<'p, const LEFT: bool>(
        &mut self,
        lim: &crate::limits::Limits,
        level: &mut TddLevel,
        list: &mut Vec<ProductEntry>,
        products: &impl Fn(u32) -> &'p [[u32; 2]],
        rising: bool,
    ) -> Result<(), OperationError> {
        let carrier = self.carrier;
        // A product's pair keyed by its passing node, then by its place in
        // the carrier node, so that a sort groups the cells and keeps the
        // carrier's pair order in each.
        let mut cell: crate::limits::growth::Transient<'_, Vec<(u64, ChildPair)>> =
            crate::limits::growth::Transient::new(lim, Vec::new());
        let mut counted: crate::limits::growth::Transient<'_, Vec<(u64, ChildPair)>> =
            crate::limits::growth::Transient::new(lim, Vec::new());
        let mut starts: crate::limits::growth::Transient<'_, Vec<u32>> =
            crate::limits::growth::Transient::new(lim, Vec::new());
        carrier.try_for_each_node::<OperationError>(0..self.width, |x, pairs| {
            self.gate.poll(pairs.len() as u64)?;
            // A one-pair node's products sorted by passing node are its cells
            // in order. A child's list is not always in cell order.
            if let [pair] = pairs
                && (rising || products(passed_side::<LEFT>(pair).0).is_sorted_by_key(|found| found[0]))
            {
                let (y, other) = passed_side::<LEFT>(pair);
                let found = products(y);
                self.gate.poll(found.len() as u64)?;
                self.dropped |= found.len() < self.meets();
                room(lim, list, found.len())?;
                for found in found {
                    list.push(ProductEntry {
                        f_idx: FNodeIdx(x as u32),
                        g_idx: GNodeIdx(found[0]),
                        prod_idx: ProductNodeIdx(level.nodes.stored().len() as u32),
                    });
                    level.nodes.stored_mut().push(EncodedNode::inline(carried::<LEFT>(other, found[1])));
                }
                self.inline += found.len();
                return Ok(());
            }
            let (mut total, mut fewest) = (0, usize::MAX);
            for pair in pairs {
                let n = products(passed_side::<LEFT>(pair).0).len();
                total += n;
                fewest = fewest.min(n);
            }
            self.dropped |= fewest < self.meets();
            // A pair meets a product per passing node its child lists, any
            // number of them: the products, not the pairs, are the work.
            self.gate.poll(total as u64)?;
            if total == 0 {
                return Ok(());
            }
            if rising && pairs.len() <= MERGED_PAIRS {
                room(lim, list, total)?;
                return self.merge_cells::<LEFT>(level, list, x as u32, pairs, products);
            }
            cell.clear();
            room(lim, &mut *cell, total)?;
            for pair in pairs {
                let (y, other) = passed_side::<LEFT>(pair);
                for found in products(y) {
                    let seq = cell.len() as u64;
                    cell.push(((found[0] as u64) << 32 | seq, carried::<LEFT>(other, found[1])));
                }
            }
            // A node with at least half as many cells as there are passing
            // nodes, as a narrow carrier under a wide passing operand has,
            // is sorted by counting, in time linear in both.
            let cells: &[(u64, ChildPair)] = if total >= COUNTED_CELLS && self.passing <= 2 * total {
                self.gate.poll(self.passing as u64)?;
                count_by_passing(lim, &cell, self.passing, &mut starts, &mut counted)?;
                &counted
            } else {
                cell.sort_unstable_by_key(|&(key, _)| key);
                &cell
            };
            room(lim, list, cells.len())?;
            let mut k = 0;
            while k < cells.len() {
                let i = cells[k].0 >> 32;
                let end = k + cells[k..].iter().take_while(|&&(key, _)| key >> 32 == i).count();
                self.push_cell(level, list, (x as u32, i as u32), &cells[k..end])?;
                k = end;
            }
            Ok(())
        })
    }

    /// [`PassRows::emit_listed`] where the passing operand is `f`, whose
    /// node is the major index: the products of every carrier pair are
    /// gathered in carrier order and grouped by passing node, stably, so a
    /// group holds its cells in carrier node order and each cell's pairs in
    /// the carrier's order. Where the products are fewer than half the
    /// passing nodes they are sorted; otherwise counted into one bucket per
    /// passing node, which costs the passing nodes as well.
    fn emit_listed_by_passing<'p, const LEFT: bool>(
        &mut self,
        lim: &crate::limits::Limits,
        level: &mut TddLevel,
        list: &mut Vec<ProductEntry>,
        products: &impl Fn(u32) -> &'p [[u32; 2]],
    ) -> Result<(), OperationError> {
        use crate::limits::growth::Transient;
        let carrier = self.carrier;
        let (mut dropped, mut total, meets) = (false, 0, self.meets());
        carrier.for_each_node_pair(|_, pair| {
            let found = products(passed_side::<LEFT>(&pair).0).len();
            dropped |= found < meets;
            total += found;
        });
        self.dropped |= dropped;
        if total == 0 {
            return Ok(());
        }
        if 2 * total < self.passing {
            // Keyed by passing node, then by place in carrier order.
            let mut cells: Transient<'_, Vec<((u64, u32), ChildPair)>> = Transient::new(lim, Vec::new());
            lim.reserve(&mut *cells, total)?;
            carrier.try_for_each_node::<OperationError>(0..self.width, |j, pairs| {
                self.gate.poll(pairs.len() as u64)?;
                for pair in pairs {
                    let (y, other) = passed_side::<LEFT>(pair);
                    for found in products(y) {
                        let seq = cells.len() as u64;
                        cells.push((((found[0] as u64) << 32 | seq, j as u32), carried::<LEFT>(other, found[1])));
                    }
                }
                Ok(())
            })?;
            cells.sort_unstable_by_key(|&((key, _), _)| key);
            self.gate.poll(total as u64)?;
            lim.reserve(list, total)?;
            let mut k = 0;
            while k < cells.len() {
                let ((key, j), _) = cells[k];
                let i = key >> 32;
                let run = k + cells[k..].iter().take_while(|&&((key, x), _)| key >> 32 == i && x == j).count();
                self.push_cell(level, list, (i as u32, j), &cells[k..run])?;
                k = run;
            }
            return Ok(());
        }
        // Bucket `i` starts at `ends[i]`, which then runs to its end as the
        // bucket is written.
        let mut ends: Transient<'_, Vec<usize>> = Transient::new(lim, Vec::new());
        lim.try_resize(&mut *ends, self.passing + 1, 0)?;
        let ends: &mut [usize] = &mut ends;
        carrier.for_each_node_pair(|_, pair| {
            for found in products(passed_side::<LEFT>(&pair).0) {
                ends[found[0] as usize + 1] += 1;
            }
        });
        for i in 0..self.passing {
            ends[i + 1] += ends[i];
        }
        // Bucket entry `k` is the carrier node `owners[k]`'s pair `moved[k]`.
        let mut owners: Transient<'_, Vec<u32>> = Transient::new(lim, Vec::new());
        lim.try_resize(&mut *owners, total, 0)?;
        let mut moved: Transient<'_, Vec<ChildPair>> = Transient::new(lim, Vec::new());
        lim.try_resize(&mut *moved, total, ChildPair::new(NodeIdx(0), NodeIdx(0)))?;
        let (owners, moved): (&mut [u32], &mut [ChildPair]) = (&mut owners, &mut moved);
        let gate = &mut self.gate;
        carrier.try_for_each_node::<OperationError>(0..self.width, |j, pairs| {
            gate.poll(pairs.len() as u64)?;
            for pair in pairs {
                let (y, other) = passed_side::<LEFT>(pair);
                for found in products(y) {
                    let at = &mut ends[found[0] as usize];
                    owners[*at] = j as u32;
                    moved[*at] = carried::<LEFT>(other, found[1]);
                    *at += 1;
                }
            }
            Ok(())
        })?;
        lim.reserve(list, total)?;
        let width_cap = self.width_cap;
        let buckets = (&ends[..self.passing], &*owners, &*moved);
        let gate = &mut self.gate;
        let wrote = CellRoom::write_with(list, level, (total, total), width_cap, |room| emit_buckets(room, gate, buckets));
        self.inline += match wrote {
            Some(inline) => inline?,
            None => {
                let mut pushes = Pushes { level, list, width_cap, inline: 0 };
                emit_buckets(&mut pushes, gate, buckets)?;
                pushes.inline
            }
        };
        Ok(())
    }

    /// The cells of carrier node `x`, whose `pairs` are at most
    /// [`MERGED_PAIRS`] and whose products rise by passing node: each cell
    /// takes the head of every pair's products at the least passing node
    /// left, in pair order. `list` has room for every product.
    fn merge_cells<'p, const LEFT: bool>(
        &mut self,
        level: &mut TddLevel,
        list: &mut Vec<ProductEntry>,
        x: u32,
        pairs: &[ChildPair],
        products: &impl Fn(u32) -> &'p [[u32; 2]],
    ) -> Result<(), OperationError> {
        // A spent list keys `u32::MAX`.
        let mut lists: [&[[u32; 2]]; MERGED_PAIRS] = [&[]; MERGED_PAIRS];
        let mut others = [EncodedChildRef(0); MERGED_PAIRS];
        let mut keys = [u32::MAX; MERGED_PAIRS];
        let mut i = u32::MAX;
        for (h, pair) in pairs.iter().enumerate() {
            let (y, other) = passed_side::<LEFT>(pair);
            lists[h] = products(y);
            others[h] = other;
            keys[h] = lists[h].first().map_or(u32::MAX, |p| p[0]);
            i = i.min(keys[h]);
        }
        let m = pairs.len();
        while i != u32::MAX {
            list.push(ProductEntry {
                f_idx: FNodeIdx(x),
                g_idx: GNodeIdx(i),
                prod_idx: ProductNodeIdx(level.nodes.stored().len() as u32),
            });
            let out = level.pairs.stored_mut();
            let start = out.len();
            let mut next = u32::MAX;
            for h in 0..m {
                if keys[h] == i {
                    out.push(carried::<LEFT>(others[h], lists[h][0][1]));
                    lists[h] = &lists[h][1..];
                    keys[h] = lists[h].first().map_or(u32::MAX, |p| p[0]);
                }
                next = next.min(keys[h]);
            }
            let n = out.len() - start;
            if n == 1 {
                let pair = out.pop().expect("one pair");
                level.nodes.stored_mut().push(EncodedNode::inline(pair));
                self.inline += 1;
            } else {
                level.try_push_multi_by_range(self.width_cap, start, n)?;
            }
            i = next;
        }
        Ok(())
    }

    /// The cells `bits` names, rows of `words` words, `f`'s node major, into
    /// `level` in cell order and each live one's entry into `list`, which
    /// has room; `passed` as for [`PassRows::emit`], `DEAD`.
    #[inline(always)]
    fn emit_kept<const LEFT: bool, P: Fn(u32) -> u32>(
        &mut self,
        level: &mut TddLevel,
        list: &mut Vec<ProductEntry>,
        (bits, words, f_major): (&[u64], usize, bool),
        passed: impl Fn(usize) -> P,
    ) -> Result<(), OperationError> {
        let carrier = self.carrier;
        let mut scratch = Vec::new();
        let mut one = Vec::with_capacity(1);
        for_each_cell(bits, words, |a, b| {
            let (i, k) = if f_major { (a, b) } else { (b, a) };
            let pairs = carrier.pairs_read(k, &mut scratch);
            self.gate.poll(pairs.len() as u64)?;
            one.clear();
            self.cell::<LEFT, true>(level, &mut one, pairs, i, passed(i))?;
            if one[0] != NO_PRODUCT {
                list.push(ProductEntry { f_idx: FNodeIdx(a as u32), g_idx: GNodeIdx(b as u32), prod_idx: ProductNodeIdx(one[0]) });
            }
            Ok(())
        })
    }

    /// The passing nodes each carrier pair meets: those `literals` keeps.
    fn meets(&self) -> usize {
        match self.literals {
            Some(rows) => (0..self.passing).filter(|&i| rows >> i & 1 == 1).count(),
            None => self.passing,
        }
    }

    /// Write the cell `(f, g)`, whose pairs are those of `run` in order, as
    /// the next node of `level`, and its entry in `list`, which has room.
    #[inline(always)]
    fn push_cell<K>(
        &mut self,
        level: &mut TddLevel,
        list: &mut Vec<ProductEntry>,
        (f, g): (u32, u32),
        run: &[(K, ChildPair)],
    ) -> Result<(), OperationError> {
        list.push(ProductEntry {
            f_idx: FNodeIdx(f),
            g_idx: GNodeIdx(g),
            prod_idx: ProductNodeIdx(level.nodes.stored().len() as u32),
        });
        if let [(_, pair)] = run {
            level.nodes.stored_mut().push(EncodedNode::inline(*pair));
            self.inline += 1;
            return Ok(());
        }
        let out = level.pairs.stored_mut();
        let start = out.len();
        out.extend(run.iter().map(|(_, pair)| *pair));
        level.try_push_multi_by_range(self.width_cap, start, run.len())
    }

    /// The cell of passing node `i` with the carrier node of `pairs`.
    #[inline(always)]
    fn cell<const LEFT: bool, const DEAD: bool>(
        &mut self,
        level: &mut TddLevel,
        map: &mut Vec<u32>,
        pairs: &[ChildPair],
        i: usize,
        passed: impl Fn(u32) -> u32,
    ) -> Result<(), OperationError> {
        if self.literals.is_some_and(|rows| rows >> i & 1 == 0) {
            map.push(NO_PRODUCT);
            return Ok(());
        }
        if let [pair] = pairs {
            let product = passed(if LEFT { pair.left.raw() } else { pair.right.raw() });
            if DEAD && product == NO_PRODUCT {
                self.dropped = true;
                map.push(NO_PRODUCT);
            } else {
                map.push(level.nodes.stored().len() as u32);
                level.nodes.stored_mut().push(EncodedNode::inline(match LEFT {
                    true => ChildPair::new(NodeIdx(product), pair.right),
                    false => ChildPair::new(pair.left, NodeIdx(product)),
                }));
                self.inline += 1;
            }
            return Ok(());
        }
        let out = level.pairs.stored_mut();
        let start = out.len();
        if !DEAD {
            out.extend(pairs.iter().map(|pair| match LEFT {
                true => ChildPair::new(NodeIdx(passed(pair.left.raw())), pair.right),
                false => ChildPair::new(pair.left, NodeIdx(passed(pair.right.raw()))),
            }));
            map.push(level.nodes.stored().len() as u32);
            return level.try_push_multi_by_range(self.width_cap, start, pairs.len());
        }
        // The level's pairs were reserved for every cell, so the cell's fit;
        // they are written through a local count rather than `Vec::push`,
        // whose length and pointer the loop would reload at each pair.
        let room = &mut out.spare_capacity_mut()[..pairs.len()];
        let mut survivors = 0;
        for pair in pairs {
            let (c, other) = if LEFT { (pair.left.raw(), pair.right) } else { (pair.right.raw(), pair.left) };
            let product = passed(c);
            if product == NO_PRODUCT {
                continue;
            }
            // Safety: at most one pair is written per pair read.
            unsafe { room.get_unchecked_mut(survivors) }.write(match LEFT {
                true => ChildPair::new(NodeIdx(product), other),
                false => ChildPair::new(other, NodeIdx(product)),
            });
            survivors += 1;
        }
        // Safety: the first `survivors` pairs past `start` were written.
        unsafe { out.set_len(start + survivors) };
        self.dropped |= survivors < pairs.len();
        if survivors == 0 {
            map.push(NO_PRODUCT);
            return Ok(());
        }
        map.push(level.nodes.stored().len() as u32);
        if survivors == 1 {
            let pair = out.pop().expect("one survivor");
            level.nodes.stored_mut().push(EncodedNode::inline(pair));
            self.inline += 1;
            Ok(())
        } else {
            level.try_push_multi_by_range(self.width_cap, start, survivors)
        }
    }
}

/// [`PassRows::emit_listed_by_passing`]'s cells into `sink`: bucket `i`,
/// from the previous bucket's end to `ends[i]`, holds passing node `i`'s
/// pairs, `moved[k]` of carrier node `owners[k]`, in carrier order.
#[inline(always)]
fn emit_buckets<S: CellSink>(
    sink: &mut S,
    gate: &mut crate::limits::PollGate<'_>,
    (ends, owners, moved): (&[usize], &[u32], &[ChildPair]),
) -> Result<(), OperationError> {
    let mut start = 0;
    for (i, &end) in ends.iter().enumerate() {
        if end == start {
            continue;
        }
        gate.poll((end - start) as u64)?;
        let (js, cells) = (&owners[start..end], &moved[start..end]);
        let mut k = 0;
        while k < js.len() {
            let j = js[k];
            sink.entry(i as u32, j);
            let first = sink.pairs();
            let mut last = cells[k];
            sink.pair(last);
            k += 1;
            while k < js.len() && js[k] == j {
                last = cells[k];
                sink.pair(last);
                k += 1;
            }
            sink.close(first, last)?;
        }
        start = end;
    }
    Ok(())
}

/// Where the listed routes write cells in cell order: a cell is its
/// [`entry`](Self::entry), then its pairs, then [`close`](Self::close).
trait CellSink {
    /// The cell `(f, g)`'s product list entry, naming the node `close` makes.
    fn entry(&mut self, f: u32, g: u32);
    fn pair(&mut self, pair: ChildPair);
    /// The pairs written so far.
    fn pairs(&mut self) -> usize;
    /// Make the pairs written since `first`, the last of them `last`, one
    /// node: inline where there is one.
    ///
    /// # Errors
    ///
    /// [`OperationError::IndexOverflow`] where a node of several pairs
    /// would pass the level width cap, and [`OperationError::OverBudget`]
    /// where its encoding's growth is refused.
    fn close(&mut self, first: usize, last: ChildPair) -> Result<(), OperationError>;
}

/// A [`CellSink`] that pushes onto the level and the list.
struct Pushes<'l> {
    level: &'l mut TddLevel,
    list: &'l mut Vec<ProductEntry>,
    width_cap: usize,
    inline: usize,
}

impl CellSink for Pushes<'_> {
    #[inline(always)]
    fn entry(&mut self, f: u32, g: u32) {
        let prod = self.level.nodes.stored().len() as u32;
        self.list.push(ProductEntry { f_idx: FNodeIdx(f), g_idx: GNodeIdx(g), prod_idx: ProductNodeIdx(prod) });
    }

    #[inline(always)]
    fn pair(&mut self, pair: ChildPair) {
        self.level.pairs.stored_mut().push(pair);
    }

    #[inline(always)]
    fn pairs(&mut self) -> usize {
        self.level.pairs.stored_mut().len()
    }

    #[inline(always)]
    fn close(&mut self, first: usize, last: ChildPair) -> Result<(), OperationError> {
        let n = self.pairs() - first;
        if n == 1 {
            self.level.pairs.stored_mut().truncate(first);
            self.level.nodes.stored_mut().push(EncodedNode::inline(last));
            self.inline += 1;
            return Ok(());
        }
        self.level.try_push_multi_by_range(self.width_cap, first, n)
    }
}

/// A [`CellSink`] that writes into room the level and the list already
/// have, keeping the counts in registers rather than in the vectors.
struct CellRoom<'l> {
    list: &'l mut [std::mem::MaybeUninit<ProductEntry>],
    nodes: &'l mut [std::mem::MaybeUninit<EncodedNode>],
    pairs: &'l mut [std::mem::MaybeUninit<ChildPair>],
    /// The level's nodes and pairs before the first cell.
    base: (usize, usize),
    /// The entries, nodes and pairs written.
    written: (usize, usize, usize),
    width_cap: usize,
    inline: usize,
}

impl CellRoom<'_> {
    /// Run `write` on the room `list` and `level` have for `cells` cells of
    /// `pairs` pairs in all, then give the vectors the lengths it wrote; the
    /// inline nodes it wrote. `None`, with `write` not run, where the room
    /// is short or a pair index could need the ranged encoding. Where
    /// `write` fails, the vectors keep their lengths.
    fn write_with(
        list: &mut Vec<ProductEntry>,
        level: &mut TddLevel,
        (cells, pairs): (usize, usize),
        width_cap: usize,
        write: impl FnOnce(&mut CellRoom<'_>) -> Result<(), OperationError>,
    ) -> Option<Result<usize, OperationError>> {
        let nodes = level.nodes.stored_mut();
        let out = level.pairs.stored_mut();
        let base = (nodes.len(), out.len());
        let fits = list.capacity() - list.len() >= cells
            && nodes.capacity() - nodes.len() >= cells
            && out.capacity() - out.len() >= pairs
            && base.1 + pairs < 1 << 31;
        if !fits {
            return None;
        }
        let mut room = CellRoom {
            list: list.spare_capacity_mut(),
            nodes: nodes.spare_capacity_mut(),
            pairs: out.spare_capacity_mut(),
            base,
            written: (0, 0, 0),
            width_cap,
            inline: 0,
        };
        if let Err(error) = write(&mut room) {
            return Some(Err(error));
        }
        let ((l, n, p), inline) = (room.written, room.inline);
        // Safety: `entry`, `close` and `pair` wrote, in order, every slot of
        // the spare capacity below these counts (`close` takes back the slot
        // of a lone pair, which its inline node holds).
        unsafe {
            list.set_len(list.len() + l);
            level.nodes.stored_mut().set_len(base.0 + n);
            level.pairs.stored_mut().set_len(base.1 + p);
        }
        Some(Ok(inline))
    }
}

impl CellSink for CellRoom<'_> {
    #[inline(always)]
    fn entry(&mut self, f: u32, g: u32) {
        let prod = (self.base.0 + self.written.1) as u32;
        self.list[self.written.0].write(ProductEntry { f_idx: FNodeIdx(f), g_idx: GNodeIdx(g), prod_idx: ProductNodeIdx(prod) });
        self.written.0 += 1;
    }

    #[inline(always)]
    fn pair(&mut self, pair: ChildPair) {
        self.pairs[self.written.2].write(pair);
        self.written.2 += 1;
    }

    #[inline(always)]
    fn pairs(&mut self) -> usize {
        self.base.1 + self.written.2
    }

    #[inline(always)]
    fn close(&mut self, first: usize, last: ChildPair) -> Result<(), OperationError> {
        let n = self.pairs() - first;
        let node = match n {
            1 => {
                self.written.2 -= 1;
                self.inline += 1;
                EncodedNode::inline(last)
            }
            _ if self.base.0 + self.written.1 >= self.width_cap => return Err(OperationError::IndexOverflow),
            _ => EncodedNode::multi_pair(first as u32, n as u32),
        };
        self.nodes[self.written.1].write(node);
        self.written.1 += 1;
        Ok(())
    }
}

/// The most pairs of a carrier node whose cells [`PassRows::merge_cells`]
/// merges: each cell reads every pair's head.
const MERGED_PAIRS: usize = 8;

/// The fewest cells of a carrier node that [`count_by_passing`] sorts.
const COUNTED_CELLS: usize = 64;

/// `cells`, keyed by passing node in their high 32 bits, into `out` in key
/// order, ties in their order in `cells`: a counting sort over `passing`
/// buckets, whose starts `starts` holds, and leaves zeroed, between calls.
pub(super) fn count_by_passing(
    lim: &crate::limits::Limits,
    cells: &[(u64, ChildPair)],
    passing: usize,
    starts: &mut Vec<u32>,
    out: &mut Vec<(u64, ChildPair)>,
) -> Result<(), OperationError> {
    if starts.len() < passing + 1 {
        lim.try_resize(starts, passing + 1, 0)?;
    }
    for &(key, _) in cells {
        starts[(key >> 32) as usize + 1] += 1;
    }
    for i in 0..passing {
        starts[i + 1] += starts[i];
    }
    out.clear();
    lim.try_resize(out, cells.len(), (0, ChildPair::new(NodeIdx(0), NodeIdx(0))))?;
    for &cell in cells {
        let at = &mut starts[(cell.0 >> 32) as usize];
        out[*at as usize] = cell;
        *at += 1;
    }
    starts[..=passing].fill(0);
    Ok(())
}

/// [`Limits::reserve`](crate::limits::Limits::reserve) of room for `n`
/// more in `v`, past a test inline: a call per carrier node costs about a
/// product's worth of the route where the room is there.
#[inline(always)]
fn room<T>(lim: &crate::limits::Limits, v: &mut Vec<T>, n: usize) -> Result<(), OperationError> {
    match v.capacity() - v.len() < n {
        true => lim.reserve(v, n),
        false => Ok(()),
    }
}

/// A carrier pair's child on the passed side, and its other side.
#[inline(always)]
fn passed_side<const LEFT: bool>(pair: &ChildPair) -> (u32, EncodedChildRef) {
    if LEFT { (pair.left.raw(), pair.right) } else { (pair.right.raw(), pair.left) }
}

/// The carrier pair whose passed side became `product` and whose other side
/// is `other`.
#[inline(always)]
fn carried<const LEFT: bool>(other: EncodedChildRef, product: u32) -> ChildPair {
    match LEFT {
        true => ChildPair::new(NodeIdx(product), other),
        false => ChildPair::new(other, NodeIdx(product)),
    }
}

/// [`take_pass_level`] where both operands pass, `f` to the left child
/// where `f_left`: every cell is a node, the one pair of the two nodes,
/// an operand's output where `pins` names it, but those of a leaf's label
/// that `rows` leaves out ([`Held::literals`]).
#[expect(clippy::too_many_arguments)]
fn cross_level(
    eng: &Engine,
    run: &mut ApplyRun,
    ti: usize,
    (wf, wg): (usize, usize),
    f_left: bool,
    pins: Operands<Option<u32>>,
    rows: Operands<Option<u8>>,
    kept: Option<&Wanted>,
) -> Result<usize, OperationError> {
    let lim = eng.limits();
    let cells = wf * wg;
    let read = |rows: Option<u8>, i: u32| rows.is_none_or(|rows| rows >> i & 1 == 1);
    let level = &mut run.levels[ti];
    let node = |i: u32, j: u32| {
        let (a, b) = (pins.f.unwrap_or(i), pins.g.unwrap_or(j));
        let (l, r) = if f_left { (a, b) } else { (b, a) };
        EncodedNode::inline(ChildPair::new(NodeIdx(l), NodeIdx(r)))
    };
    if let Some(wanted) = kept {
        let n = wanted.cells() as usize;
        level.reserve_on(lim, n, 0)?;
        lim.gate().poll_each(n as u64)?;
        let mut list = Vec::new();
        lim.reserve(&mut list, n)?;
        let nodes = level.nodes.stored_mut();
        for_each_cell::<OperationError>(wanted.bits(), wg.div_ceil(64), |i, j| {
            let (i, j) = (i as u32, j as u32);
            if read(rows.f, i) && read(rows.g, j) {
                list.push(ProductEntry { f_idx: FNodeIdx(i), g_idx: GNodeIdx(j), prod_idx: ProductNodeIdx(nodes.len() as u32) });
                nodes.push(node(i, j));
            }
            Ok(())
        })?;
        level.shrink_arrays();
        let nodes = level.nodes().len();
        if run.plain {
            level.leave_live_pairs(nodes);
        }
        run.lists.kept.push(ti);
        run.products.publish_listed(ti, (wf, wg), list, nodes)?;
        return Ok(nodes);
    }
    level.reserve_on(lim, cells, 0)?;
    lim.gate().poll_each(cells as u64)?;
    if rows.f.is_none() && rows.g.is_none() {
        let nodes = level.nodes.stored_mut();
        for i in 0..wf as u32 {
            for j in 0..wg as u32 {
                let (a, b) = (pins.f.unwrap_or(i), pins.g.unwrap_or(j));
                let (l, r) = if f_left { (a, b) } else { (b, a) };
                nodes.push(EncodedNode::inline(ChildPair::new(NodeIdx(l), NodeIdx(r))));
            }
        }
    }
    let mut map = eng.scratch.apply.relabel_map.checkout(eng);
    map.clear();
    if rows.f.is_some() || rows.g.is_some() {
        lim.reserve(&mut map, cells)?;
        let nodes = level.nodes.stored_mut();
        for i in 0..wf as u32 {
            for j in 0..wg as u32 {
                if !read(rows.f, i) || !read(rows.g, j) {
                    map.push(NO_PRODUCT);
                    continue;
                }
                map.push(nodes.len() as u32);
                let (a, b) = (pins.f.unwrap_or(i), pins.g.unwrap_or(j));
                let (l, r) = if f_left { (a, b) } else { (b, a) };
                nodes.push(EncodedNode::inline(ChildPair::new(NodeIdx(l), NodeIdx(r))));
            }
        }
    }
    level.shrink_arrays();
    let nodes = level.nodes().len();
    if run.plain {
        level.leave_live_pairs(nodes);
    }
    if map.is_empty() {
        if let Some(base) = run.products.arena.materialized(ti) {
            for (k, cell) in run.products.arena.slab_mut()[base.idx()..base.idx() + cells].iter_mut().enumerate() {
                *cell = k as u32;
            }
        }
        run.products.record_live(ti, cells);
        run.products.note_complete(ti);
        return Ok(nodes);
    }
    run.products.publish_cells(eng, ti, wg, &map, nodes)?;
    Ok(nodes)
}
