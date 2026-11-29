//! The row loop of a masked level read by pairs.

use super::super::liveness::{PairTable, ROW_COLUMNS_MAX_WIDTH, ROW_LIVE};
use super::*;
use crate::diagram::{decoded, ChildDecoder, NodeKind, StoredPairs};
use crate::limits::{PollGate, Transient};

/// The f pairs a row's intersections are kept for on the stack; a longer row keeps
/// them in a buffer of the level's.
const FEW_PAIRS: usize = 16;

/// The most columns a level reads its rows' charges off a table of every
/// set of its columns, and the fewest table entries a row pays for.
const CHARGE_TABLE_COLUMNS: usize = 8;
const CHARGE_TABLE_ENTRIES_A_ROW: usize = 2;

/// The fewest rows a byte of a level's pairs pays for a table of the
/// columns each set of that byte's pairs reaches.
const REACH_TABLE_ROWS_A_BYTE: usize = 64;

/// The row loop of a masked level whose g level has at most
/// [`ROW_COLUMNS_MAX_WIDTH`] pairs in all, read by pairs: `table`
/// (`liveness::fill_pair_columns`).
///
/// Each side's row columns are then over g's pairs, numbered in column
/// order: bit `q` of child row `a`'s word is set iff the child grid's cell
/// at `a` and g pair `q`'s child on that side holds a product, and
/// [`ROW_LIVE`] iff the child row has a live cell. An f pair `(a, b)` and
/// g pair `q` make a live candidate iff the words of `a` on the left and
/// `b` on the right both have bit `q`: one intersection decides an f pair against
/// every pair of g's level, where the cell walks read both child grids for
/// each candidate, and a cell holds a product iff the union of its row's intersections
/// has a bit of its column. A complete side kills nothing, and is read as
/// a word of every pair.
///
/// The rows, cells and pairs are those of [`run_level_rows`] on the
/// level's masks: a row is skipped where a side's fold has no live child
/// row, the cells entered are the columns with a pair in each side's fold,
/// the work clock is charged a unit a candidate of an entered cell and the
/// row's width a row, in one poll a row unless the gate comes due inside
/// it, and then as the row loop polls them, and a cell's surviving candidates
/// are written in the order of its walk, f pair by f pair and each against
/// the column's pairs in order (no column of so few pairs is grouped), one
/// pair alone as the one-pair cell writes it. A row visits its live cells
/// alone, the columns of the g pairs its intersections have, all of them entered.
#[inline(always)]
pub(crate) fn run_level_rows_pairs(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    table: &PairTable,
    level: &mut TddLevel,
    lookups: PlainLookups,
) -> Result<(), OperationError> {
    let mut inline = 0;
    if lookups == PlainLookups::Grid {
        let cells = rows.f_width.saturating_mul(rows.ctx.g_width);
        let most = ahead_most(rows.f_level, rows.g_level, cells);
        let mut sink = ProjectedEmitSink::new(eng.limits(), most, rows.f_width, level, &mut inline);
        with_lookups!(lookups, rows.ctx.sides, [Grid], |l, r| {
            pair_rows(eng, rows, scratch, table, l, r, &mut sink)
        })?;
        sink.trim();
    } else {
        let mut sink = EmitSink {
            level,
            charged: lookups.charged(),
            inline: &mut inline,
        };
        // A level of two complete sides builds no masks.
        with_lookups!(lookups, rows.ctx.sides, [CompleteLeft, CompleteRight], |l, r| {
            pair_rows(eng, rows, scratch, table, l, r, &mut sink)
        })?;
    }
    level.leave_written_pairs(inline);
    Ok(())
}

/// [`run_level_rows_pairs`] on its lookups and sink.
pub(super) fn pair_rows<L, R, S>(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    table: &PairTable,
    left: &L,
    right: &R,
    sink: &mut S,
) -> Result<(), OperationError>
where
    L: ChildLookup,
    R: ChildLookup,
    S: PairSink,
{
    let RowLoop {
        f_level,
        ctx,
        f_width,
        ..
    } = rows;
    let RowScratch {
        f_pairs: f_scratch,
        node_idx: slab,
        ..
    } = scratch;
    let g_width = ctx.g_width;
    debug_assert!(g_width <= ROW_COLUMNS_MAX_WIDTH);
    debug_assert_eq!(table.cols().iter().map(|c| c.count_ones() as usize).sum::<usize>(), table.pairs().len());
    let one_pair = table.one;
    // A level of many-pair columns reads the columns of a word of pairs off
    // tables of each byte's where it has rows enough to pay for them, and
    // otherwise keeps its sets of columns as masks of their last pairs.
    let reach_tables = !one_pair
        && (f_width >= REACH_TABLE_ROWS_A_BYTE * table.pairs().len().div_ceil(8)
            || super::super::reach_tables_forced());
    let tops = !one_pair && !reach_tables;
    // The number of g pairs of a set of columns, which a row's charge
    // counts: off a table of every set where the level has few columns and
    // rows enough to pay for it, else column by column.
    let mut charges = std::mem::MaybeUninit::<[u8; 1 << CHARGE_TABLE_COLUMNS]>::uninit();
    let tabled = !tops
        && g_width <= CHARGE_TABLE_COLUMNS
        && (1 << g_width) <= f_width.saturating_mul(CHARGE_TABLE_ENTRIES_A_ROW);
    if tabled {
        let charges = charges.write([0; 1 << CHARGE_TABLE_COLUMNS]);
        for set in 1..1usize << g_width {
            charges[set] = charges[set & (set - 1)] + table.col_pairs()[set.trailing_zeros() as usize];
        }
    }
    super::super::note_pair_rows(!left.kills() || !right.kills(), one_pair);
    let rows = PairRows {
        f_level,
        ctx,
        f_width,
        table,
        charges: &charges,
        tabled,
    };
    // A level of two one-pair columns keeps them in registers and writes
    // each row's cells once.
    match (one_pair, g_width, tops) {
        (true, 2, _) => {
            pair_rows_of::<true, 2, false, _, _, _>(eng, rows, f_scratch, slab, left, right, sink)
        }
        (true, _, _) => {
            pair_rows_of::<true, 0, false, _, _, _>(eng, rows, f_scratch, slab, left, right, sink)
        }
        (false, _, true) => {
            pair_rows_of::<false, 0, true, _, _, _>(eng, rows, f_scratch, slab, left, right, sink)
        }
        (false, _, false) => {
            pair_rows_of::<false, 0, false, _, _, _>(eng, rows, f_scratch, slab, left, right, sink)
        }
    }
}

/// Poll `gate` for a row whose cells entered are the columns of the bits
/// of `entered`, of `col_pairs` pairs each or one each where `None`, then
/// its `width`, `units` in all, as the row loop polls them, where the gate
/// comes due inside the row ([`poll_row_in_cells`]). Takes and gives back
/// the gate by value, out of line, so that the row loop keeps its gate in
/// registers.
#[cold]
#[inline(never)]
fn poll_entered_due<'a>(
    mut gate: PollGate<'a>,
    ctx: &CellCtx<'_>,
    f_pairs: &[ChildPair],
    units: u64,
    width: usize,
    entered: u64,
    col_pairs: Option<&[u8]>,
) -> Result<PollGate<'a>, OperationError> {
    let mut s = entered;
    let cells = std::iter::from_fn(|| {
        let j = (s != 0).then(|| s.trailing_zeros() as usize)?;
        s &= s - 1;
        Some((j, col_pairs.map_or(1, |n| usize::from(n[j]))))
    });
    let ends = &mut RowRunEnds::default();
    poll_row_in_cells(&mut gate, ctx, f_pairs, units, width, cells, ends)?;
    Ok(gate)
}

/// The low `n` bits.
#[inline(always)]
fn low(n: usize) -> u64 {
    (1u64 << n) - 1
}

/// What the row loop of a level read by pairs reads.
#[derive(Clone, Copy)]
struct PairRows<'a> {
    f_level: &'a TddLevel,
    ctx: &'a CellCtx<'a>,
    f_width: usize,
    table: &'a PairTable,
    /// The number of pairs of each set of columns, written where `tabled`.
    /// A reference to the caller's frame rather than an `Option`, so that the
    /// inlined row loop reads it at a fixed frame offset.
    charges: &'a std::mem::MaybeUninit<[u8; 1 << CHARGE_TABLE_COLUMNS]>,
    tabled: bool,
}

/// The row loop of [`pair_rows`], `ONE` where every column holds one pair,
/// on a level of `W` columns, or of any number for `W = 0`.
///
/// With `TOPS`, a set of columns is the mask of their last pairs
/// ([`PairTable::tops`]), in place of a bit a column.
///
/// With `W` columns, all of one pair, a row's cells are found and then
/// written once, a node index or `NO_PRODUCT` each, in place of the reset
/// and the writes of its live cells.
fn pair_rows_of<const ONE: bool, const W: usize, const TOPS: bool, L, R, S>(
    eng: &Engine,
    rows: PairRows<'_>,
    f_scratch: &mut Vec<ChildPair>,
    slab: &mut Vec<u32>,
    left: &L,
    right: &R,
    sink: &mut S,
) -> Result<(), OperationError>
where
    L: ChildLookup,
    R: ChildLookup,
    S: PairSink,
{
    let PairRows {
        f_level,
        ctx,
        f_width,
        table,
        charges,
        tabled,
    } = rows;
    let (g_flat, cols, col_of, col_pairs) = (table.pairs(), table.cols(), table.col_of(), table.col_pairs());
    let lim = eng.limits();
    let g_width = ctx.g_width;
    debug_assert!(W == 0 || (ONE && W == g_width));
    debug_assert!(!(ONE && TOPS));
    // The column of a bit of a set of columns, and the set as a bit a
    // column.
    let col_at = |b: usize| if TOPS { usize::from(col_of[b]) } else { b };
    let columns = |mut s: u64| {
        if !TOPS {
            return s;
        }
        let mut out = 0u64;
        while s != 0 {
            out |= 1 << col_at(s.trailing_zeros() as usize);
            s &= s - 1;
        }
        out
    };
    let width = if W == 0 { g_width } else { W };
    let pairs_in = |s: u64| -> u64 {
        if W > 0 {
            return (0..W).map(|j| s >> j & 1).sum();
        }
        if tabled {
            debug_assert!(s < 1 << g_width);
            // Safety: a tabled level wrote `charges`.
            let charges = unsafe { charges.assume_init_ref() };
            return u64::from(charges[usize::from(s as u8)]);
        }
        if ONE {
            return u64::from(s.count_ones());
        }
        let (mut s, mut n) = (s, 0u64);
        while s != 0 {
            n += u64::from(col_pairs[col_at(s.trailing_zeros() as usize)]);
            s &= s - 1;
        }
        n
    };
    // The columns' pairs of a level of `W` one-pair columns.
    let g: [ChildPair; W] = std::array::from_fn(|j| g_flat[j]);
    let all = ROW_LIVE | low(g_flat.len());
    let (left_words, right_words) = (ctx.sides.left.row_cols, ctx.sides.right.row_cols);
    let word_left = |p: &ChildPair| {
        if left.kills() {
            left_words[p.left.raw() as usize]
        } else {
            all
        }
    };
    let word_right = |p: &ChildPair| {
        if right.kills() {
            right_words[p.right.raw() as usize]
        } else {
            all
        }
    };
    // On a level of many rows, the columns each set of pairs of each byte
    // of a word reaches: a word's columns are then a lookup a byte, where
    // the walk of its columns is a dependent load a column.
    let bytes = g_flat.len().div_ceil(8);
    let mut reach_of = [const { std::mem::MaybeUninit::<[u64; 256]>::uninit() }; 8];
    let reach_of: &[[u64; 256]] = if !ONE && !TOPS {
        super::super::note_reach_tables();
        for (k, table) in reach_of.iter_mut().enumerate().take(bytes) {
            let table = table.write([0; 256]);
            for b in 1..256usize {
                let q = 8 * k + b.trailing_zeros() as usize;
                let reach = if q < g_flat.len() {
                    1u64 << col_of[q]
                } else {
                    0
                };
                table[b] = table[b & (b - 1)] | reach;
            }
        }
        // Safety: the first `bytes` tables were written above.
        unsafe { std::slice::from_raw_parts(reach_of.as_ptr().cast::<[u64; 256]>(), bytes) }
    } else {
        &[]
    };
    // The columns with a pair among the bits of `s`.
    let reached = |s: u64| {
        if ONE {
            return s & !ROW_LIVE;
        }
        let mut s = s & !ROW_LIVE;
        if TOPS {
            // Within a column, adding its other pairs' bits to theirs in `s`
            // carries into its last pair iff one of them is set.
            let (tops, inner) = (table.tops, table.inner);
            return (((s & inner) + inner) | s) & tops;
        }
        reach_of.iter().fold(0, |out, table| {
            let byte = s as u8;
            s >>= 8;
            out | table[usize::from(byte)]
        })
    };
    let mut poll = lim.gate_with(super::super::budget::dense_cell_poll_stride());
    // The intersections of a row's f pairs: of `FEW_PAIRS` pairs or fewer on the
    // stack, of more in a buffer.
    let mut few_ands = [0u64; FEW_PAIRS];
    let mut many = Transient::new(lim, Vec::<u64>::new());
    let many: &mut Vec<u64> = &mut many;

    let (left_view, right_view) = (ctx.sides.left.plan.view, ctx.sides.right.plan.view);
    let f_described = described_rows(lim, f_level, f_width, left_view, right_view, f_scratch);
    // A level of two one-pair columns: f's rows where they are read in
    // place, and what [`two_column_rows`] reads.
    let two_rows = match f_described {
        Some(k @ 1..=2) if W == 2 && f_scratch.len() >= f_width * k => TwoRows::Described(k),
        None if W == 2 => {
            match f_level.stored() {
                Some(stored) if stored.nodes().len() >= f_width => TwoRows::Stored(stored),
                _ => TwoRows::Neither,
            }
        }
        _ => TwoRows::Neither,
    };
    // On a level that writes coefficients, its loop takes the rows whose
    // coefficients are all 1.
    let two = (W == 2 && !matches!(two_rows, TwoRows::Neither)).then(|| TwoColumns {
        left_words,
        right_words,
        g: [g_flat[0], g_flat[1]],
        all,
        output_grid_base: ctx.output_grid_base,
    });
    let whole_grid = W == 0 && f_width.saturating_mul(width) <= OPEN_GRID_MAX_CELLS;
    if whole_grid {
        let base = ctx.output_grid_base;
        open_row(slab, base, base + f_width * width);
    }
    let mut next = 0;
    'rows: while next < f_width {
        // A row is written straight into the arenas, open across rows, where
        // its live cells' every candidate fits their room: each cell holds
        // at most an f pair's candidates against each of g's pairs. A row
        // without room goes through the sink, which grows them.
        let mut out = sink.open_row(0, 0, eng.limits().level_width_cap());
        while next < f_width {
            // On a level of two one-pair columns whose described rows have
            // at most two f pairs each, the rows from here go in runs to a
            // loop of their own ([`two_column_rows`]), which returns at the
            // first row that does not fit the arenas' room or the gate. The
            // row's write position goes by value, so that `out` stays in
            // registers here.
            if let Some(two) = &two
                && let TwoRows::Described(k) = two_rows
                && let Some(o) = out.as_mut()
            {
                let rows = &f_scratch[..f_width * k];
                let (cursor, at) = (o.cursor(), (next, f_width, poll.due_in()));
                let (to, units, cursor) = match S::COEFS {
                    true => two_column_rows(
                        two,
                        |j| o.row_ones(j).then(|| described_two(rows, k, j)).flatten(),
                        (left, right),
                        slab,
                        cursor,
                        at,
                    ),
                    false => two_column_rows(two, |j| described_two(rows, k, j), (left, right), slab, cursor, at),
                };
                o.set_cursor(cursor);
                #[cfg(test)]
                if S::COEFS && to > at.0 {
                    crate::apply::conjoin::tests::count_column::note_dense_counted(6);
                }
                poll.add_short(units);
                next = to;
                if next == f_width {
                    break;
                }
            }
            let i = next;
            next += 1;
            let row_base = ctx.output_grid_base + i * width;
            if W == 0 && !whole_grid {
                open_row(slab, row_base, row_base + width);
            }
            let f_pairs = match f_described {
                Some(k) => &f_scratch[i * k..(i + 1) * k],
                None => f_level.pairs_view_decoded(i, f_scratch, left_view, right_view),
            };
            // A dead f node's row stays dead, as does a row with a side
            // without a live child row.
            if f_pairs.is_empty() {
                if W > 0 {
                    write_cells(slab, row_base, [NO_PRODUCT; W]);
                }
                continue;
            }
            // A stored row of at most two f pairs on two one-pair columns
            // starts a run of such rows written in a loop of their own, as
            // above.
            if let Some(two) = &two
                && let TwoRows::Stored(stored) = two_rows
                && f_pairs.len() <= 2
                && let Some(o) = out.as_mut()
            {
                let (nodes, arena) = (&stored.nodes()[..f_width], stored.arena());
                let (cursor, at) = (o.cursor(), (i, f_width, poll.due_in()));
                let views = (left_view.is_marginal() || right_view.is_marginal()).then_some((left_view, right_view));
                let (to, units, cursor) = match (S::COEFS, views.is_some()) {
                    (true, _) => two_column_rows(
                        two,
                        |j| o.row_ones(j).then(|| stored_two(nodes, arena, views, j)).flatten(),
                        (left, right),
                        slab,
                        cursor,
                        at,
                    ),
                    (false, true) => two_column_rows(
                        two,
                        |j| stored_two(nodes, arena, Some((left_view, right_view)), j),
                        (left, right),
                        slab,
                        cursor,
                        at,
                    ),
                    (false, false) => two_column_rows(two, |j| stored_two(nodes, arena, None, j), (left, right), slab, cursor, at),
                };
                o.set_cursor(cursor);
                #[cfg(test)]
                if S::COEFS && to > i {
                    crate::apply::conjoin::tests::count_column::note_dense_counted(6);
                }
                if to > i {
                    poll.add_short(units);
                    next = to;
                    continue;
                }
            }
            // Each side's fold, the g pairs some candidate of the row survives
            // against, and each f pair's intersection.
            let few = f_pairs.len() <= FEW_PAIRS && !super::super::ands_buffered_forced();
            if !few {
                many.clear();
                lim.try_resize(many, f_pairs.len(), 0)?;
            }
            let (mut l, mut r, mut live) = (0, 0, 0);
            let ands_out = if few {
                &mut few_ands[..f_pairs.len()]
            } else {
                &mut many[..]
            };
            for (p, out_and) in f_pairs.iter().zip(ands_out) {
                let (wl, wr) = (word_left(p), word_right(p));
                let and = wl & wr;
                (l, r, live) = (l | wl, r | wr, live | and);
                *out_and = and;
            }
            if l & r & ROW_LIVE == 0 {
                if W > 0 {
                    write_cells(slab, row_base, [NO_PRODUCT; W]);
                }
                continue;
            }
            // The cells the masks enter, charged with the row's width; the
            // live ones among them.
            let entered = reached(l) & reached(r);
            let n1 = f_pairs.len();
            debug_assert_eq!(
                pairs_in(entered),
                u64::from(
                    cols.iter()
                        .enumerate()
                        .filter(|&(j, _)| columns(entered) >> j & 1 != 0)
                        .fold(0, |a, (_, c)| a | c)
                        .count_ones()
                )
            );
            // In one add where the gate does not come due inside the row,
            // and otherwise as the row loop polls the cells it enters.
            let units = n1 as u64 * pairs_in(entered) + width as u64;
            if units < poll.due_in() {
                poll.add_short(units);
            } else {
                poll = poll_entered_due(
                    poll,
                    ctx,
                    f_pairs,
                    units,
                    width,
                    columns(entered),
                    (!ONE).then_some(col_pairs),
                )?;
            }
            let live = live & !ROW_LIVE;
            let ands = if few { &few_ands[..n1] } else { &many[..] };
            let mut cells = reached(live);
            debug_assert_eq!(cells & !entered, 0, "a live cell the masks do not enter");
            if let Some(o) = out
                .as_mut()
                .filter(|o| o.has_room(n1 * if ONE { width } else { g_flat.len() }, width))
                && o.enter(i)
            {
                if W > 0 {
                    let mut row = [NO_PRODUCT; W];
                    for (j, (cell, q)) in row.iter_mut().zip(&g).enumerate() {
                        if cells >> j & 1 == 0 {
                            continue;
                        }
                        for (p, &and) in f_pairs.iter().zip(ands) {
                            if and >> j & 1 != 0 {
                                // Safety: the arenas have room for a pair an
                                // f pair and a g pair.
                                unsafe {
                                    o.push(
                                        left.get(slab, p.left.0, q.left.0),
                                        right.get(slab, p.right.0, q.right.0),
                                        super::coefs::index_in(f_pairs, p),
                                    )
                                };
                            }
                        }
                        // Safety: the arenas have room for a node a column.
                        if let Some(node) = unsafe { o.close_node() } {
                            *cell = node;
                        }
                    }
                    write_cells(slab, row_base, row);
                    continue;
                }
                let node_idx = &mut slab[..];
                // A row of one f pair on one-pair columns has one candidate
                // a live cell.
                if ONE && n1 == 1 {
                    let p = &f_pairs[0];
                    let (lrow, rrow) = (left.row(p.left.0), right.row(p.right.0));
                    while cells != 0 {
                        let j = cells.trailing_zeros() as usize;
                        cells &= cells - 1;
                        let q = &g_flat[j];
                        let lc = left.get_in_row(node_idx, lrow, q.left.0);
                        let rc = right.get_in_row(node_idx, rrow, q.right.0);
                        // Safety: the arenas have room for a node a column.
                        unsafe { o.single(node_idx, row_base + j, lc, rc) };
                    }
                    continue;
                }
                while cells != 0 {
                    let j = col_at(cells.trailing_zeros() as usize);
                    cells &= cells - 1;
                    let col = if ONE { 1 << j } else { cols[j] };
                    let _: Result<(), std::convert::Infallible> =
                        try_for_each_cell_candidate::<ONE, _, _, _>(
                            (f_pairs, ands),
                            (g_flat, j, col),
                            node_idx,
                            (left, right),
                            |k, lc, rc| {
                                // Safety: the arenas have room for a pair an
                                // f pair and a g pair.
                                unsafe { o.push(lc, rc, k) };
                                Ok(())
                            },
                        );
                    // Safety: the arenas have room for a node a column.
                    unsafe { o.close(node_idx, row_base + j) };
                }
                continue;
            }
            drop(out);
            sink.enter_row(eng, i)?;
            if W > 0 {
                write_cells(slab, row_base, [NO_PRODUCT; W]);
            }
            let node_idx = &mut slab[..];
            while cells != 0 {
                let j = col_at(cells.trailing_zeros() as usize);
                cells &= cells - 1;
                let col = if ONE { 1 << j } else { cols[j] };
                let grid_pos = row_base + j;
                if n1 == 1 && (ONE || col & (col - 1) == 0) {
                    let (p, q) = (&f_pairs[0], &g_flat[col.trailing_zeros() as usize]);
                    let lc = left.get(node_idx, p.left.0, q.left.0);
                    let rc = right.get(node_idx, p.right.0, q.right.0);
                    if S::COEFS {
                        sink.f_pair(0);
                    }
                    sink.single(eng, node_idx, grid_pos, lc, rc)?;
                    continue;
                }
                // Every candidate of the cell an intersection keeps survives.
                let bound = if ONE {
                    n1
                } else {
                    n1 * usize::from(col_pairs[j])
                };
                if let Some(mut cell) = sink.open_cell(bound) {
                    let _: Result<(), std::convert::Infallible> =
                        try_for_each_cell_candidate::<ONE, _, _, _>(
                            (f_pairs, ands),
                            (g_flat, j, col),
                            node_idx,
                            (left, right),
                            |k, lc, rc| {
                                // Safety: the cell was opened for each f pair
                                // against each of the column's pairs.
                                unsafe { cell.push(lc, rc, k) };
                                Ok(())
                            },
                        );
                    cell.close(eng, node_idx, grid_pos)?;
                    continue;
                }
                let start = sink.begin();
                try_for_each_cell_candidate::<ONE, _, _, _>(
                    (f_pairs, ands),
                    (g_flat, j, col),
                    node_idx,
                    (left, right),
                    |k, lc, rc| {
                        if S::COEFS {
                            sink.f_pair(k);
                        }
                        sink.pair(eng, lc, rc)
                    },
                )?;
                sink.end(eng, node_idx, grid_pos, start)?;
            }
            continue 'rows;
        }
    }
    poll.flush()?;
    Ok(())
}

/// Call `emit(k, lc, rc)` for each live candidate of a cell at column `j`
/// with column mask `col` against `f_pairs` and their row masks `ands`, `k`
/// the index of the candidate's f pair.
#[inline(always)]
fn try_for_each_cell_candidate<const ONE: bool, L: ChildLookup, R: ChildLookup, E>(
    (f_pairs, ands): (&[ChildPair], &[u64]),
    (g_flat, j, col): (&[ChildPair], usize, u64),
    node_idx: &[u32],
    (left, right): (&L, &R),
    mut emit: impl FnMut(usize, u32, u32) -> Result<(), E>,
) -> Result<(), E> {
    let at = |p: &ChildPair| super::coefs::index_in(f_pairs, p);
    if ONE {
        // Read once here: read in the loop, the compiler reloads it after
        // each `emit`, whose writes go through raw pointers.
        let q = g_flat[j];
        for (p, &and) in f_pairs.iter().zip(ands) {
            if and & col != 0 {
                emit(
                    at(p),
                    left.get(node_idx, p.left.0, q.left.0),
                    right.get(node_idx, p.right.0, q.right.0),
                )?;
            }
        }
        return Ok(());
    }
    for (p, &and) in f_pairs.iter().zip(ands) {
        let mut m = and & col;
        if m == 0 {
            continue;
        }
        let (lrow, rrow) = (left.row(p.left.0), right.row(p.right.0));
        while m != 0 {
            let q = &g_flat[m.trailing_zeros() as usize];
            m &= m - 1;
            emit(
                at(p),
                left.get_in_row(node_idx, lrow, q.left.0),
                right.get_in_row(node_idx, rrow, q.right.0),
            )?;
        }
    }
    Ok(())
}

/// What the rows of a level of two one-pair columns read in
/// [`two_column_rows`].
struct TwoColumns<'a> {
    /// Each side's row columns, read where the side's lookups kill.
    left_words: &'a [u64],
    right_words: &'a [u64],
    /// The two columns' g pairs.
    g: [ChildPair; 2],
    /// The word of a side whose lookups kill nothing.
    all: u64,
    output_grid_base: usize,
}

/// Where [`two_column_rows`] reads f's rows: the scratch rows of `k` pairs
/// a described level was decoded into, the stored nodes, or neither.
#[derive(Clone, Copy)]
enum TwoRows<'a> {
    Described(usize),
    Stored(StoredPairs<'a>),
    Neither,
}

/// Row `i` of `rows`, rows of `k` pairs, one or two, as its first and last
/// pair and their count.
#[inline(always)]
fn described_two(rows: &[ChildPair], k: usize, i: usize) -> Option<(ChildPair, ChildPair, u64)> {
    debug_assert!((i + 1) * k <= rows.len());
    // Safety: the caller reads the rows below `rows.len() / k`.
    unsafe {
        Some((
            *rows.get_unchecked(i * k),
            *rows.get_unchecked(i * k + k - 1),
            k as u64,
        ))
    }
}

/// Node `i` of a stored level's `nodes`, whose pairs are in `arena`, as
/// [`described_two`] gives a row, its pairs decoded through `views` where
/// given, `None` for a node of more than two pairs.
#[inline(always)]
fn stored_two(
    nodes: &[EncodedNode],
    arena: &[ChildPair],
    views: Option<(ChildDecoder, ChildDecoder)>,
    i: usize,
) -> Option<(ChildPair, ChildPair, u64)> {
    debug_assert!(i < nodes.len());
    let d = |p| views.map_or(p, |(left, right)| decoded(p, left, right));
    // Safety: the caller reads the nodes below `nodes.len()`.
    match unsafe { nodes.get_unchecked(i) }.kind() {
        NodeKind::Inline(p) => Some((d(p), d(p), 1)),
        NodeKind::Multi { start, len: 2 } => match arena[start as usize..][..2] {
            [p, q] => Some((d(p), d(q), 2)),
            _ => None,
        },
        _ => None,
    }
}

/// The rows of a level of two one-pair columns from `next` on, `f_row(i)`
/// row `i`'s f pairs where there are at most two of them (on a level that
/// writes coefficients, two whose coefficients are 1, the cursor's slots'),
/// while its cells fit `out`'s room and its units fit under `due_in` with
/// those of the rows before it, written at `c`. Rows, cells, pairs, nodes and units are those
/// the row loop of [`pair_rows_of`] writes and charges. Returns the first
/// row left to that loop, the units of the rows written, which the caller
/// adds to its gate, and the write position past them.
///
/// The rows are taken in runs that fit the room and the gate at their most,
/// four pairs, two nodes and six units a row, so a row tests neither, and
/// their cells are written past the slab's length, which is set once.
#[inline(never)]
fn two_column_rows<L, R>(
    two: &TwoColumns<'_>,
    mut f_row: impl FnMut(usize) -> Option<(ChildPair, ChildPair, u64)>,
    (left, right): (&L, &R),
    slab: &mut Vec<u32>,
    mut c: RowCursor,
    (mut next, end, due_in): (usize, usize, u64),
) -> (usize, u64, RowCursor)
where
    L: ChildLookup,
    R: ChildLookup,
{
    let [q0, q1] = two.g;
    let word_left = |p: ChildPair| {
        if left.kills() {
            debug_assert!((p.left.raw() as usize) < two.left_words.len());
            // Safety: an f pair's left child is a row of the left child grid,
            // which has a row column each.
            unsafe { *two.left_words.get_unchecked(p.left.raw() as usize) }
        } else {
            two.all
        }
    };
    let word_right = |p: ChildPair| {
        if right.kills() {
            debug_assert!((p.right.raw() as usize) < two.right_words.len());
            // Safety: as on the left.
            unsafe { *two.right_words.get_unchecked(p.right.raw() as usize) }
        } else {
            two.all
        }
    };
    // The grid's rows from `next` on are written past the slab's length,
    // into the capacity its claim reserved, a gap before them filled dead
    // as `write_cells` fills one.
    let first = two.output_grid_base + 2 * next;
    if slab.len() < first {
        slab.resize(first, NO_PRODUCT);
    }
    assert!(
        slab.capacity() >= two.output_grid_base + 2 * end,
        "a grid's claim reserves its cells"
    );
    let filled = slab.len();
    let cells = slab.as_mut_ptr();
    let mut added = 0u64;
    'runs: loop {
        let rows = (c.pair_room() / 4)
            .min(c.node_room() / 2)
            .min(((due_in - added).saturating_sub(1) / 6) as usize);
        let stop = end.min(next + rows);
        if stop == next {
            break;
        }
        while next < stop {
            let Some((p0, p1, n)) = f_row(next) else {
                break 'runs;
            };
            // A row of one pair has no second intersection.
            let second = 0u64.wrapping_sub(n - 1);
            let (wl0, wr0) = (word_left(p0), word_right(p0));
            let (wl1, wr1) = (word_left(p1) & second, word_right(p1) & second);
            let both = (wl0 | wl1) & (wr0 | wr1);
            let mut row = [NO_PRODUCT; 2];
            if both & ROW_LIVE != 0 {
                // The row's f pairs against each column entered, and its
                // width.
                let entered = both & 3;
                added += n * ((entered & 1) + (entered >> 1)) + 2;
                if n == 2 {
                    super::super::note_pair_row_unrolled();
                }
                let (a0, a1) = (wl0 & wr0, wl1 & wr1);
                // Safety: the child grids are below the slab's length, and
                // no cell is written while this view is read.
                let grid = unsafe { std::slice::from_raw_parts(cells, filled) };
                for (j, (cell, q)) in row.iter_mut().zip([q0, q1]).enumerate() {
                    let (b0, b1) = (a0 >> j & 1 != 0, a1 >> j & 1 != 0);
                    let get = |p: ChildPair| {
                        (
                            left.get(grid, p.left.0, q.left.0),
                            right.get(grid, p.right.0, q.right.0),
                        )
                    };
                    // Safety: the run's rows fit the room, four pairs and two
                    // nodes a row.
                    unsafe {
                        if b0 && b1 {
                            let ((l0, r0), (l1, r1)) = (get(p0), get(p1));
                            *cell = c.pair_node(l0, r0, l1, r1);
                        } else if b0 || b1 {
                            let (l, r) = get(if b0 { p0 } else { p1 });
                            *cell = c.single_node(l, r);
                        }
                    }
                }
            }
            // Safety: the claim reserved the grid's cells to `end`.
            unsafe {
                cells
                    .add(two.output_grid_base + 2 * next)
                    .cast::<[u32; 2]>()
                    .write_unaligned(row)
            };
            next += 1;
        }
    }
    let written = two.output_grid_base + 2 * next;
    if slab.len() < written {
        // Safety: the cells below `written` past the length were written
        // above.
        unsafe { slab.set_len(written) };
    }
    (next, added, c)
}
