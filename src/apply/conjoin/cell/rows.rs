//! The dense product build's row loop, its cell actions, and the
//! marginal, sparse-marginal and plain level entries that run it.

use super::super::liveness::ROW_LIVE;
use super::*;

/// Fold the per-row alive-column masks for one decoded f row.
///
/// left: pass-through ⇒ always alive (`MAX`); `!masked` ⇒ masks unused (`0`);
/// else the OR of the side's `live_cols` over the row's left refs. right mirrors
/// (`MAX` when pass-through OR `!masked`). Returns `None` when the row is
/// provably dead under the masks (every cell in it would be culled) — the caller
/// skips the whole row.
#[inline(always)]
pub(crate) fn row_alive_masks(ctx: &CellCtx<'_>, f_pairs: &[ChildPair]) -> Option<(u128, u128)> {
    let left_alive_mask: u128 = if ctx.sides.left.plan.is_passthrough() {
        u128::MAX // pass-through side: no grid; always alive
    } else if !ctx.masked {
        0u128
    } else {
        f_pairs.iter().fold(0u128, |acc, p1| {
            acc | ctx.sides.left.live_cols[p1.left.raw() as usize]
        })
    };
    if ctx.masked && left_alive_mask == 0 {
        return None;
    }

    let right_alive_mask: u128 = if ctx.sides.right.plan.is_passthrough() || !ctx.masked {
        u128::MAX
    } else {
        f_pairs.iter().fold(0u128, |acc, p1| {
            acc | ctx.sides.right.live_cols[p1.right.raw() as usize]
        })
    };
    if ctx.masked && right_alive_mask == 0 {
        return None;
    }

    Some((left_alive_mask, right_alive_mask))
}

// ============================= Row-loop driver =============================

/// The per-level references every build route reads, bundled and passed by
/// value.
///
/// Built once per level, after the output level and its two children have been
/// split apart, and threaded down the route chain unchanged.
#[derive(Clone, Copy)]
pub(crate) struct RowLoop<'a> {
    /// `f`'s level at this vtree node: one row per node.
    pub(crate) f_level: &'a TddLevel,
    /// `g`'s level at this vtree node: one column per node.
    pub(crate) g_level: &'a TddLevel,
    /// The output level's two children, read in place by the streaming fold.
    pub(crate) children: Sides<&'a TddLevel>,
    pub(crate) ctx: &'a CellCtx<'a>,
    /// Number of rows — `f`'s width at this vtree node.
    pub(crate) f_width: usize,
}

/// The three buffers the row loop writes through.
///
/// Kept apart from [`RowLoop`] so the shared half stays `Copy`: these are the
/// exclusive borrows, and a route that hands them on moves the bundle.
pub(crate) struct RowScratch<'a> {
    /// Decode buffer for the current row's `f` pairs.
    pub(crate) f_pairs: &'a mut Vec<ChildPair>,
    /// Decode buffer for the current cell's `g` pairs.
    pub(crate) g_pairs: &'a mut Vec<ChildPair>,
    /// The product-grid slab, which the row loop extends over the rows of a
    /// grid claimed past its end ([`GridArena::claim`]).
    ///
    /// [`GridArena::claim`]: super::super::grid_arena::GridArena::claim
    pub(crate) node_idx: &'a mut Vec<u32>,
}

/// Everything one cell of the row loop needs, bundled and passed by value.
///
/// A bundle rather than a dozen `cell` parameters, which every impl would
/// otherwise have to restate.
pub(super) struct CellArgs<'a, 'c, L, R> {
    /// Column index — the g node.
    pub(super) j: usize,
    /// The f row index itself — not necessarily the grid row: the sparse-marginal route
    /// builds every row at grid row 0 and needs this as the product entry's
    /// `f_idx`.
    pub(super) i: usize,
    /// Flat slab offset of the grid row this cell writes into —
    /// `ctx.output_grid_base + i * ctx.g_width` on a dense slab, `ctx.output_grid_base`
    /// otherwise, computed once per row by
    /// the driver for its `NO_PRODUCT` reset, so `grid_pos == row_base + j` and the reset
    /// and the kernel cannot drift.
    pub(super) row_base: usize,
    /// Decoded pairs of f row `i` (never empty — empty rows are skipped).
    pub(super) f_pairs: &'a [ChildPair],
    pub(super) ctx: &'a CellCtx<'c>,
    pub(super) g_level: &'a TddLevel,
    pub(super) g_pairs_scratch: &'a mut Vec<ChildPair>,
    pub(super) node_idx: &'a mut [u32],
    pub(super) left: &'a L,
    pub(super) right: &'a R,
    /// The level's one work-clock gate. Every cell charges the pairs it walks
    /// into it, and the row loop adds one unit per cell; it is flushed when the
    /// level ends. Per-cell gates cannot do this — a gate narrower than its
    /// stride charges nothing at all, which is what a one-sided cell always is.
    pub(super) gate: &'a mut crate::limits::PollGate<'c>,
}

/// Per-row / per-cell action of the shared row loop ([`run_level_rows`]).
///
/// All hooks are `#[inline(always)]` in impls, so each instantiation
/// monomorphizes to a loop specialized to its route.
pub(super) trait CellAction<L: ChildLookup, R: ChildLookup> {
    /// Whether this action owns a dense `f_width × g_width` slab, one grid
    /// row per f row. `false` for an action that writes every row into grid
    /// row 0 ([`Emit`] over a [`ListSink`], `rows_by_words` without `SLAB`),
    /// which must re-fill that row between rows.
    const DENSE_SLAB: bool;

    /// One cell of the row.
    fn cell(&mut self, eng: &Engine, a: CellArgs<'_, '_, L, R>) -> Result<(), OperationError>;

    /// Whether the row loop offers the action [`whole_row`](Self::whole_row).
    const WHOLE_ROWS: bool = false;

    /// The cells of a row whose every column holds one, in column order, as
    /// [`cell`](Self::cell) a column would write them, for an action with a
    /// loop of its own for them: how many columns it wrote, leaving the
    /// cells from there to [`cell`](Self::cell).
    #[inline(always)]
    fn whole_row(
        &mut self,
        _eng: &Engine,
        _row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        Ok(0)
    }

    /// The cells of a row of a level folded on its wanted cells, at the
    /// rising columns `cols`, as [`cell`](Self::cell) would write them,
    /// for an action with a loop of its own for them: whether it wrote
    /// them, leaving every one to [`cell`](Self::cell) if not.
    #[inline(always)]
    fn wanted_row(
        &mut self,
        _eng: &Engine,
        _row: WholeRow<'_, '_, L, R>,
        _cols: &[u32],
    ) -> Result<bool, OperationError> {
        Ok(false)
    }

    /// Whether the row loop offers the action [`whole_rows`](Self::whole_rows):
    /// a flag apart from [`whole_row`](Self::whole_row)'s, as [`Emit`] offered
    /// it compiles to a slower row loop (see the row loop's `f_pairs`).
    const ROW_RUNS: bool = false;

    /// The level's rows from the first, each written as
    /// [`whole_row`](Self::whole_row) would write it and charged to the gate
    /// as the row loop charges it, for an action that writes a run of them
    /// in one loop: the first row it did not write, the row loop going on
    /// from there. Offered with [`whole_row`](Self::whole_row).
    #[inline(always)]
    fn whole_rows(
        &mut self,
        _eng: &Engine,
        _rows: WholeRows<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        Ok(0)
    }
}

/// What [`CellAction::whole_rows`] reads of a level: [`WholeRow`] for every
/// f row, each row's pairs read with [`f_row`].
pub(super) struct WholeRows<'a, 'c, L, R> {
    pub(super) f_level: &'a TddLevel,
    pub(super) f_width: usize,
    pub(super) f_described: Option<usize>,
    pub(super) f_pairs_scratch: &'a mut Vec<ChildPair>,
    pub(super) views: (crate::diagram::ChildDecoder, crate::diagram::ChildDecoder),
    /// The row loop's `DENSE`: no row is skipped by its alive masks.
    pub(super) dense: bool,
    pub(super) ctx: &'a CellCtx<'c>,
    /// The slab; on a grid not open whole ([`OPEN_GRID_MAX_CELLS`]), the
    /// action opens each of its rows as the row loop would.
    pub(super) node_idx: &'a mut Vec<u32>,
    pub(super) whole_grid: bool,
    pub(super) left: &'a L,
    pub(super) right: &'a R,
    pub(super) gate: &'a mut crate::limits::PollGate<'c>,
}

/// Row `i`'s decoded f pairs: the `k` pairs a row of a described level
/// (`described`, [`described_rows`] into `scratch`), else the level's own.
#[inline(always)]
pub(super) fn f_row<'a>(
    f_level: &'a TddLevel,
    described: Option<usize>,
    scratch: &'a mut Vec<ChildPair>,
    i: usize,
    (left, right): (crate::diagram::ChildDecoder, crate::diagram::ChildDecoder),
) -> &'a [ChildPair] {
    match described {
        Some(k) => &scratch[i * k..(i + 1) * k],
        None => f_level.pairs_view_decoded(i, scratch, left, right),
    }
}

/// What [`CellAction::whole_row`] reads of a row: [`CellArgs`] without the
/// column and the f row's index.
pub(super) struct WholeRow<'a, 'c, L, R> {
    /// The f row, which `row_base` need not name ([`CellArgs::i`]).
    pub(super) i: usize,
    pub(super) row_base: usize,
    pub(super) f_pairs: &'a [ChildPair],
    pub(super) ctx: &'a CellCtx<'c>,
    pub(super) g_level: &'a TddLevel,
    pub(super) g_pairs_scratch: &'a mut Vec<ChildPair>,
    pub(super) node_idx: &'a mut [u32],
    pub(super) left: &'a L,
    pub(super) right: &'a R,
    pub(super) gate: &'a mut crate::limits::PollGate<'c>,
}

/// Word `w` of the g nodes whose reach meets `mask`, read off the reach
/// columns `columns` of `words` words a bit (`liveness::build_reach_columns`):
/// the union of that word of each of the mask's bits that some reach mask has.
#[inline(always)]
fn reach_word(mask: u128, columns: &[u64], words: usize, w: usize) -> u64 {
    let bits = columns.len() / words;
    let mut m = if bits >= 128 {
        mask
    } else {
        mask & ((1u128 << bits) - 1)
    };
    let mut live = 0;
    while m != 0 {
        let b = m.trailing_zeros() as usize;
        m &= m - 1;
        live |= columns[b * words + w];
    }
    live
}

/// The rows of an implicit level of `width` nodes, as a row loop reads
/// them, into `rows`: every pair the description generates for them, in
/// node order, `k` a node, decoded as the views `left` and `right` read
/// them; returns `k`. One pass over the description in place of a read a
/// row, into the loop's own decode buffer, which the rows of an implicit
/// level leave unused. `None` on a level that stores its pairs, whose rows
/// are slices of its arena, and where the budget refuses the buffer's
/// growth: each row is then generated as it is read.
#[inline(never)]
pub(super) fn described_rows(
    lim: &crate::limits::Limits,
    level: &TddLevel,
    width: usize,
    left: crate::diagram::ChildDecoder,
    right: crate::diagram::ChildDecoder,
    rows: &mut Vec<ChildPair>,
) -> Option<usize> {
    let d = level.implicit()?;
    let k = d.pairs_per_node();
    if width > d.nodes() {
        return None;
    }
    rows.clear();
    lim.reserve(rows, width.checked_mul(k)?).ok()?;
    d.pairs_of_first(width, rows);
    if left.is_marginal() || right.is_marginal() {
        for p in rows.iter_mut() {
            *p = crate::diagram::decoded(*p, left, right);
        }
    }
    Some(k)
}

/// Whether [`run_level_rows`] culls columns per row on side `k` of a
/// level: the reach masks exist only on a masked level, a pass-through
/// side has no grid to be dead in, and `DENSE` is the regime where the
/// masks are not folded. A level that culls on either side never offers
/// its action a [whole row](CellAction::whole_row).
#[inline(always)]
pub(super) fn culls<const DENSE: bool, K: ChildLookup>(ctx: &CellCtx<'_>, k: &K) -> bool {
    !DENSE && ctx.masked && !k.passthrough() && k.kills()
}

/// The one row/cell loop of the dense product build.
///
/// `const DENSE` skips the per-row alive-mask fold on levels where it provably
/// cannot skip anything: `rows.ctx.masked` false and neither side a pass-through, where
/// `row_alive_masks` always returns `(0, u128::MAX)`, or neither side able to
/// [kill](ChildLookup::kills) a candidate, where no mask can clear. Only the
/// plain routes reach those regimes; every other entry folds.
///
/// `rows.ctx.g_width` and `rows.ctx.output_grid_base` are read from `rows.ctx` rather than passed alongside it, so
/// the row reset and the kernel's `grid_pos` derive from the same values by
/// construction.
#[inline(always)]
pub(super) fn run_level_rows<const DENSE: bool, L, R, A>(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    left: &L,
    right: &R,
    action: &mut A,
) -> Result<(), OperationError>
where
    L: ChildLookup,
    R: ChildLookup,
    A: CellAction<L, R>,
{
    let RowLoop {
        f_level,
        g_level,
        ctx,
        f_width,
        ..
    } = rows;
    let RowScratch {
        f_pairs: f_pairs_scratch,
        g_pairs: g_pairs_scratch,
        node_idx: slab,
    } = scratch;
    let lim = eng.limits();
    // Amortized wall-deadline/cancel poll: one read per ~65k cell iterations
    // so an expired deadline cuts within a fraction of a level rather than
    // waiting for the next vtree-level boundary (20+ s on the widest levels).
    let mut poll = lim.gate_with(super::super::budget::dense_cell_poll_stride());
    let g_width = ctx.g_width;
    let cull_left = culls::<DENSE, _>(ctx, left);
    let cull_right = culls::<DENSE, _>(ctx, right);
    // Whether a row may read its live columns off the reach columns: every
    // culling side built them.
    let (left_cols, right_cols) = (ctx.sides.left.reach_cols, ctx.sides.right.reach_cols);
    let by_columns = (cull_left || cull_right)
        && (!cull_left || !left_cols.is_empty())
        && (!cull_right || !right_cols.is_empty());
    let words = g_width.div_ceil(64);
    let culls = usize::from(cull_left) + usize::from(cull_right);
    // Whether a row reads its live columns off the row columns: every
    // culling side built them, and a side that culls nothing is read whole.
    let (left_rows, right_rows) = (ctx.sides.left.row_cols, ctx.sides.right.row_cols);
    let by_rows = (cull_left || cull_right) && ctx.sides.left.rows && ctx.sides.right.rows;
    debug_assert!(!by_rows || g_width <= super::super::liveness::ROW_COLUMNS_MAX_WIDTH);
    // A side read whole: every g node, and a live cell in the row.
    let whole = if by_rows {
        ROW_LIVE | ((1u64 << g_width) - 1)
    } else {
        0
    };

    // An implicit f level's rows generated before the loop reads them; a
    // stored level's rows are slices of its arena.
    let (left_view, right_view) = (ctx.sides.left.plan.view, ctx.sides.right.plan.view);
    let f_described = described_rows(
        lim,
        f_level,
        f_width,
        left_view,
        right_view,
        f_pairs_scratch,
    );
    let stride = if A::DENSE_SLAB && !ctx.one_row { g_width } else { 0 };
    let whole_grid = stride != 0 && f_width.saturating_mul(g_width) <= OPEN_GRID_MAX_CELLS;
    if whole_grid {
        let base = ctx.output_grid_base;
        open_row(slab, base, base + f_width * g_width);
    }
    // A level folded on its wanted cells: each row's wanted columns, after
    // the culls, offered to the action as a wanted row.
    if let Some(wanted) = ctx.wanted {
        let mut cols = eng.scratch.apply.row_slots.checkout(eng);
        cols.clear();
        lim.reserve(&mut cols, g_width)?;
        for i in 0..f_width {
            let row_base = ctx.output_grid_base + i * stride;
            if !whole_grid && !extend_slab(slab, row_base, row_base + g_width) {
                mark_dead(&mut slab[row_base..row_base + g_width]);
            }
            let mask = &wanted[i * words..(i + 1) * words];
            if mask.iter().all(|&w| w == 0) {
                continue;
            }
            let f_pairs = f_row(f_level, f_described, f_pairs_scratch, i, (left_view, right_view));
            if f_pairs.is_empty() {
                continue;
            }
            let (left_alive_mask, right_alive_mask) = match cull_left || cull_right {
                true => match row_alive_masks(ctx, f_pairs) {
                    Some(masks) => masks,
                    None => continue,
                },
                false => (0, u128::MAX),
            };
            let mut walked = 0u64;
            cols.clear();
            for (w, &word) in mask.iter().enumerate() {
                let mut live = word;
                walked += u64::from(live.count_ones());
                while live != 0 {
                    let j = w * 64 + live.trailing_zeros() as usize;
                    live &= live - 1;
                    if (!cull_left || left_alive_mask & ctx.sides.left.reach[j] != 0)
                        && (!cull_right || right_alive_mask & ctx.sides.right.reach[j] != 0)
                    {
                        cols.push(j as u32);
                    }
                }
            }
            if !cols.is_empty() {
                let row = WholeRow {
                    i,
                    row_base,
                    f_pairs,
                    ctx,
                    g_level,
                    g_pairs_scratch: &mut *g_pairs_scratch,
                    node_idx: &mut slab[..],
                    left,
                    right,
                    gate: &mut poll,
                };
                if !action.wanted_row(eng, row, &cols)? {
                    for &j in cols.iter() {
                        action.cell(
                            eng,
                            CellArgs {
                                j: j as usize,
                                i,
                                row_base,
                                f_pairs,
                                ctx,
                                g_level,
                                left,
                                right,
                                g_pairs_scratch: &mut *g_pairs_scratch,
                                node_idx: &mut slab[..],
                                gate: &mut poll,
                            },
                        )?;
                    }
                }
            }
            poll.poll(walked)?;
        }
        return poll.flush();
    }
    let mut first_row = 0;
    if A::ROW_RUNS && stride != 0 && !by_rows && !cull_left && !cull_right {
        first_row = action.whole_rows(
            eng,
            WholeRows {
                f_level,
                f_width,
                f_described,
                f_pairs_scratch: &mut *f_pairs_scratch,
                views: (left_view, right_view),
                dense: DENSE,
                ctx,
                node_idx: &mut *slab,
                whole_grid,
                left,
                right,
                gate: &mut poll,
            },
        )?;
    }
    for i in first_row..f_width {
        let row_base = ctx.output_grid_base + i * stride;
        if !whole_grid && !extend_slab(slab, row_base, row_base + g_width) {
            mark_dead(&mut slab[row_base..row_base + g_width]);
        }
        let node_idx = &mut slab[..];

        // Not `f_row`: with it, or with `whole_rows` offered to `Emit`, the
        // row loop of `Emit` took 0.2% more of one program's instructions,
        // though neither changes what that loop runs.
        let f_pairs = match f_described {
            Some(k) => &f_pairs_scratch[i * k..(i + 1) * k],
            None => f_level.pairs_view_decoded(i, f_pairs_scratch, left_view, right_view),
        };
        // Empty pairs means dead (zero-containing) node — skip this row.
        if f_pairs.is_empty() {
            continue;
        }

        // The first column the cells below start at.
        let mut first = 0;
        if A::WHOLE_ROWS && !by_rows && !cull_left && !cull_right {
            // The row's every column is a cell, as the loop below would
            // find once the masks' fold kept the row.
            if !DENSE && row_alive_masks(ctx, f_pairs).is_none() {
                continue;
            }
            let row = WholeRow {
                i,
                row_base,
                f_pairs,
                ctx,
                g_level,
                g_pairs_scratch: &mut *g_pairs_scratch,
                node_idx: &mut *node_idx,
                left,
                right,
                gate: &mut poll,
            };
            first = action.whole_row(eng, row)?;
            if first == g_width {
                poll.poll(g_width as u64)?;
                continue;
            }
        }
        let mut cell = |j: usize| {
            action.cell(
                eng,
                CellArgs {
                    j,
                    i,
                    row_base,
                    f_pairs,
                    ctx,
                    g_level,
                    left,
                    right,
                    g_pairs_scratch: &mut *g_pairs_scratch,
                    node_idx: &mut *node_idx,
                    gate: &mut poll,
                },
            )
        };
        if by_rows {
            // The row's pairs' row columns folded on each culling side:
            // their intersection is the g nodes the reach scan below would find, and
            // a side without a live child row skips the row, as the alive
            // masks' fold would. An OR a pair a side, in place of the
            // masks' fold and a test a g node. A side that culls nothing
            // has a live cell in every child row, its child having columns.
            let l = if cull_left {
                f_pairs
                    .iter()
                    .fold(0, |l, p| l | left_rows[p.left.raw() as usize])
            } else {
                whole
            };
            let r = if cull_right {
                f_pairs
                    .iter()
                    .fold(0, |r, p| r | right_rows[p.right.raw() as usize])
            } else {
                whole
            };
            if l & r & ROW_LIVE == 0 {
                continue;
            }
            super::super::note_row_columns_row(!(cull_left && cull_right));
            let mut live = l & r & !ROW_LIVE;
            while live != 0 {
                let j = live.trailing_zeros() as usize;
                live &= live - 1;
                cell(j)?;
            }
            poll.poll(g_width as u64)?;
            continue;
        }
        let (left_alive_mask, right_alive_mask) = if DENSE {
            (0u128, u128::MAX)
        } else {
            match row_alive_masks(ctx, f_pairs) {
                Some(masks) => masks,
                // Row skip: if f[i]'s pairs all reference dead child rows,
                // no cell in this row can produce output.
                None => continue,
            }
        };
        if cull_left || cull_right {
            // The cell's own dead-cell test, taken before the cell is entered.
            // A column whose g node reaches no live child of this row cannot
            // produce anything, whatever arm the cell would have taken, so the
            // cheapest place to find that out is here — ahead of the column's
            // pair slice, the empty test and the arm dispatch. Both sides read
            // the row's mask, which is the union over the row's references, so
            // a clear intersection proves every cell of the column dead.
            //
            // A row whose masks have few bits reads its live columns off the
            // reach columns instead, a word a mask bit for 64 columns, where
            // the scan tests every column: about two thirds the instructions
            // a word as a column's test takes.
            let bits = if cull_left {
                left_alive_mask.count_ones()
            } else {
                0
            } + if cull_right {
                right_alive_mask.count_ones()
            } else {
                0
            };
            if by_columns && 2 * bits as usize * words < 3 * culls * g_width {
                super::super::note_reach_columns_row();
                for w in 0..words {
                    let n = (g_width - w * 64).min(64);
                    let mut live = u64::MAX >> (64 - n);
                    if cull_left {
                        live &= reach_word(left_alive_mask, left_cols, words, w);
                    }
                    if cull_right && live != 0 {
                        live &= reach_word(right_alive_mask, right_cols, words, w);
                    }
                    while live != 0 {
                        let j = w * 64 + live.trailing_zeros() as usize;
                        live &= live - 1;
                        cell(j)?;
                    }
                }
                poll.poll(g_width as u64)?;
                continue;
            }
            for j in 0..g_width {
                if (!cull_left || left_alive_mask & ctx.sides.left.reach[j] != 0)
                    && (!cull_right || right_alive_mask & ctx.sides.right.reach[j] != 0)
                {
                    cell(j)?;
                }
            }
        } else {
            for j in first..g_width {
                cell(j)?;
            }
        }
        poll.poll(g_width as u64)?;
    }
    // The level's residual: what the gate holds is under one stride by
    // construction, and on a level narrower than a stride it is everything.
    poll.flush()?;
    Ok(())
}

/// Materializing action: each surviving cell becomes a product node in the
/// dense `f_width × g_width` output slab, written through the sink
/// `S`, or in grid row 0 where `S` records the cells ([`ListSink`]). Both
/// dense routes are this action, and the streaming route's with a sink
/// that folds each cell into the level's value column.
pub(super) struct Emit<S> {
    pub(super) sink: S,
}

impl<L: ChildLookup, R: ChildLookup, S: PairSink> CellAction<L, R> for Emit<S> {
    const DENSE_SLAB: bool = S::SLAB;
    /// A sink of grid row 0 opens no row.
    const WHOLE_ROWS: bool = S::SLAB;

    #[inline(always)]
    fn whole_row(
        &mut self,
        _eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        if S::COEFS {
            self.sink.row(row.i);
        }
        emit_row(&mut self.sink, row)
    }

    #[inline(always)]
    fn cell(&mut self, eng: &Engine, a: CellArgs<'_, '_, L, R>) -> Result<(), OperationError> {
        self.sink.row(a.i);
        process_cell::<_, _, _>(
            (eng, a.ctx),
            (a.j, a.row_base),
            a.f_pairs,
            (a.g_level, a.g_pairs_scratch),
            a.node_idx,
            (a.left, a.right),
            (&mut self.sink, a.gate),
        )
    }
}

/// The `Route::MarginalChild` row loop: a level with at least one marginal
/// child. Iterates rows `0..rows.f_width` in forward order, running the emit
/// kernel for each cell.
///
/// Never streams: streaming marginal-child levels fold their cells as they
/// find them ([`run_level_rows_stream_count`],
/// [`run_level_rows_stream_words`]) — there is no materialize-then-convert
/// fallback for them.
pub(crate) fn run_level_rows_marginal(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    level: &mut TddLevel,
) -> Result<(), OperationError> {
    let left = MarginalLookup::new(&rows.ctx.sides.left);
    let right = MarginalLookup::new(&rows.ctx.sides.right);
    let mut inline = 0;
    run_level_rows::<false, _, _, _>(
        eng,
        rows,
        scratch,
        &left,
        &right,
        &mut Emit {
            sink: EmitSink {
                level,
                charged: usize::MAX,
                inline: &mut inline,
            },
        },
    )?;
    level.leave_written_pairs(inline);
    Ok(())
}

/// The `Route::SparseMarg` row loop: an *exactly-one*-marginal-child level
/// whose output is structural (never a marginalization target).
///
/// Same emit kernel as [`run_level_rows_marginal`], but instead of a dense
/// `rows.f_width*rows.ctx.g_width` slab it reuses one `rows.ctx.g_width`-wide row scratch
/// at `rows.ctx.output_grid_base` and records each surviving cell in
/// `product_list`. The marginal child is a pass-through carrier that kills no
/// pair, so the structural sibling alone decides which cells are alive and a
/// dense slab would be mostly `NO_PRODUCT`. The parent densifies the
/// `product_list` through `ensure_grid` when it needs the grid.
///
/// Every cell is built at grid row 0, so the kernel's
/// `grid_pos == rows.ctx.output_grid_base + j`, then read back from the scratch
/// and, if alive, pushed as
/// `ProductEntry { f_idx: row i, g_idx: col j, prod_idx: node }`.
///
/// Never streams: [`Route::SparseMarg`](crate::apply::conjoin::route::Route::SparseMarg)
/// is chosen only for a level that is not a marginalization target.
/// Given a `lane`, the pairs take f's coefficients ([`Counted`](super::coefs::Counted)).
pub(crate) fn run_level_rows_marginal_sparse(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    (level, lane): (&mut TddLevel, Option<&mut Vec<crate::diagram::PairCount>>),
    product_list: &mut Vec<ProductEntry>,
) -> Result<(), OperationError> {
    let left = MarginalLookup::new(&rows.ctx.sides.left);
    let right = MarginalLookup::new(&rows.ctx.sides.right);
    let mut inline = 0;
    let sink = ListSink {
        emit: EmitSink {
            level,
            charged: usize::MAX,
            inline: &mut inline,
        },
        product_list,
        base: rows.ctx.output_grid_base,
        row: 0,
    };
    let column = match lane {
        Some(lane) => {
            let lim = eng.limits();
            let mut action = Emit { sink: super::coefs::Counted::new(lim, sink, rows.f_level, lane)? };
            run_level_rows::<false, _, _, _>(eng, rows, scratch, &left, &right, &mut action)?;
            Some(action.sink.finish(lim)?.1)
        }
        None => {
            run_level_rows::<false, _, _, _>(eng, rows, scratch, &left, &right, &mut Emit { sink })?;
            None
        }
    };
    level.leave_written_pairs(inline);
    if let Some(column) = column {
        #[cfg(test)]
        super::super::tests::count_column::note_summed(0);
        #[cfg(test)]
        if column.has_wide() {
            super::super::tests::count_column::note_summed(2);
        }
        super::coefs::put_column(level, column);
    }
    Ok(())
}

/// The row loop of `Route::PlainDense` and `Route::Dense`: a level with no
/// marginal child. Iterates rows `0..rows.f_width` in forward order.
/// Runs the emit kernel with positional grid lookups on both sides (no
/// pass-through, no mask decode — the caller guarantees no marginal child).
///
/// `DENSE = true` asserts two level-invariant facts, `rows.ctx.masked ==
/// false` and no pass-through side, so the inner loop carries no branch on
/// them; `DENSE = false` keeps the masked row-skip checks.
///
/// Never streams: streaming levels fold their cells as they find them
/// ([`run_level_rows_stream_count`], [`run_level_rows_stream_words`]) —
/// there is no post-cell snapshot conversion.
#[inline(always)]
pub(crate) fn run_level_rows_plain<const DENSE: bool>(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    level: &mut TddLevel,
) -> Result<(), OperationError> {
    let left = DenseLookup::new(&rows.ctx.sides.left);
    let right = DenseLookup::new(&rows.ctx.sides.right);
    let mut inline = 0;
    let mut action = Emit {
        sink: EmitSink {
            level,
            charged: usize::MAX,
            inline: &mut inline,
        },
    };
    run_level_rows::<DENSE, _, _, _>(eng, rows, scratch, &left, &right, &mut action)?;
    level.leave_written_pairs(inline);
    Ok(())
}

/// The most f pairs a row [`emit_row`] writes holds.
const ROW_PAIRS: usize = 8;

/// [`Emit`] on a row of at most [`ROW_PAIRS`] f pairs: its cells in one
/// loop ([`ArenaRow`]), each f pair's child rows read once for the row, up
/// to the first cell of more than one pair on both sides, or the first that
/// does not fit the arena's room, which go through [`process_cell`]. A cell
/// of one pair on a side is walked against the other side's pairs as
/// [`cell_pairs`] walks it, and the gate counted down by the cell's pairs
/// and polled at the cell that brings it due, as that walk's one poll a
/// cell charges it.
///
/// Out of line, so that its loop's values get registers of their own: inlined
/// into the row loop, they shared them with that loop's and were reloaded
/// from the stack in every cell.
#[inline(never)]
fn emit_row<L: ChildLookup, R: ChildLookup, S: PairSink>(
    sink: &mut S,
    row: WholeRow<'_, '_, L, R>,
) -> Result<usize, OperationError> {
    let WholeRow {
        row_base,
        f_pairs,
        ctx,
        g_level,
        g_pairs_scratch,
        node_idx,
        left,
        right,
        gate,
        ..
    } = row;
    let (k, width) = (f_pairs.len(), ctx.g_width);
    if k > ROW_PAIRS {
        return Ok(0);
    }
    let Some(mut out) = sink.open_row(0, width, gate.limits().level_width_cap()) else {
        return Ok(0);
    };
    let child_rows = |p: &ChildPair| (left.row(p.left.0), right.row(p.right.0));
    let mut rows = [child_rows(&f_pairs[0]); ROW_PAIRS];
    for (t, p) in f_pairs.iter().enumerate().skip(1) {
        rows[t] = child_rows(p);
    }
    let rows = &rows[..k];
    let cells = (ctx, g_level, g_pairs_scratch, node_idx, row_base);
    if k == 1 {
        row_cells::<true, L, R, _>(&mut out, rows, cells, (left, right), gate)
    } else {
        row_cells::<false, L, R, _>(&mut out, rows, cells, (left, right), gate)
    }
}

/// [`emit_row`]'s cell loop over the child rows `rows` of its f pairs,
/// returning the first column it leaves to [`process_cell`]. `ONE` is
/// `rows.len() == 1` as a constant, so a row of one f pair, the common
/// case, runs a loop with every test on `k` folded away.
#[inline(always)]
fn row_cells<const ONE: bool, L: ChildLookup, R: ChildLookup, N: Lane>(
    out: &mut ArenaRow<'_, N>,
    rows: &[(L::Row, R::Row)],
    (ctx, g_level, g_pairs_scratch, node_idx, row_base): (
        &CellCtx<'_>,
        &TddLevel,
        &mut Vec<ChildPair>,
        &mut [u32],
        usize,
    ),
    (left, right): (&L, &R),
    gate: &mut crate::limits::PollGate<'_>,
) -> Result<usize, OperationError> {
    let rows = if ONE { &rows[..1] } else { rows };
    let (k, width) = (rows.len(), ctx.g_width);
    let table = ctx.right_cols.map(|cols| cols.first(width));
    let (mut due_at, mut due) = (gate.due_in(), gate.due_in());
    let mut j = 0;
    while j < width {
        let g_pairs = match table {
            Some(cols) => cols.get(j),
            None => column_pairs(ctx, g_level, j, g_pairs_scratch),
        };
        let m = g_pairs.len();
        if m == 0 {
            // A dead column's cell, as `process_cell` leaves it.
            node_idx[row_base + j] = NO_PRODUCT;
            j += 1;
            continue;
        }
        // A cell of one pair against one is a node held inline, which
        // takes no room in the pair arena.
        if (k > 1 && m > 1) || (k * m > 1 && !out.fits(k * m)) {
            break;
        }
        super::rows_stream::charge(gate, &mut due_at, &mut due, (k * m) as u64)?;
        if k * m == 1 {
            let ((l, r), q) = (rows[0], &g_pairs[0]);
            let lc = left.get_in_view(node_idx, l, q.left.0);
            if !left.kills() || lc != NO_PRODUCT {
                let rc = right.get_in_view(node_idx, r, q.right.0);
                if !right.kills() || rc != NO_PRODUCT {
                    // Safety: the row was opened for a node a column.
                    unsafe { out.single(node_idx, row_base + j, lc, rc) };
                }
            }
            j += 1;
            continue;
        }
        // Plain loops keep the open row's write position in the row loop's
        // registers; a closure run through `for_each` may be compiled out of
        // line, and the row then passed to it in memory.
        if m == 1 {
            let q = &g_pairs[0];
            for (t, &f_rows) in rows.iter().enumerate() {
                // Safety: the cell fits its `k * m` candidates.
                unsafe { push_candidate(out, (left, right), (node_idx, node_idx), (f_rows, t), q) };
            }
        } else {
            let (l, r) = rows[0];
            let ((ln, l), (rn, r)) = (left.view(node_idx, l), right.view(node_idx, r));
            let (ln, rn) = (crate::isa::defined_here(ln), crate::isa::defined_here(rn));
            for q in g_pairs {
                // Safety: as above.
                unsafe { push_candidate(out, (left, right), (ln, rn), ((l, r), 0), q) };
            }
        }
        // Safety: the row was opened for a node a column.
        unsafe { out.close(node_idx, row_base + j) };
        j += 1;
    }
    gate.add_short(due_at - due);
    Ok(j)
}

/// Store in `out`'s open cell the candidate of the child rows `(l, r)` of
/// the slabs `(ln, rn)`, those of f pair `t` of the row, against the g pair
/// `q`, unless a side has no product there.
///
/// # Safety
///
/// The open cell fits the candidate.
#[inline(always)]
unsafe fn push_candidate<L: ChildLookup, R: ChildLookup, N: Lane>(
    out: &mut ArenaRow<'_, N>,
    (left, right): (&L, &R),
    (ln, rn): (&[u32], &[u32]),
    ((l, r), t): ((L::Row, R::Row), usize),
    q: &ChildPair,
) {
    let lc = left.get_in_row(ln, l, q.left.0);
    if left.kills() && lc == NO_PRODUCT {
        return;
    }
    let rc = right.get_in_row(rn, r, q.right.0);
    if right.kills() && rc == NO_PRODUCT {
        return;
    }
    // Safety: as the caller's.
    unsafe { out.push(lc, rc, t) };
}
