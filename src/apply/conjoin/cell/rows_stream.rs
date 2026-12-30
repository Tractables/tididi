//! The streaming collapse route: a level whose per-cell result is a count or a
//! weight rather than a set of emitted pairs.

use super::super::marginal_plan::Carrier;
use super::rows::{Emit, culls, run_level_rows};
use super::word_cells::WordScratch;
use super::*;
use crate::diagram::{EncodedChildRef, ImplicitLevel, PairCount, StoredPairs};
#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::isa::Avx2;
use crate::isa::avx2_fn;
use crate::limits::Transient;
use crate::value::{CheckedProducts, Factors, FloatCol, PlainProducts, StreamChild, plain_floats};
use std::mem::MaybeUninit;

// A test sums its streamed float levels a cell at a time, as the oracle
// for the row sums and for the sums off a description, or reads and keeps
// child rows and sums blocks of f pairs and of rows wherever it can, and
// counts the blocks and the levels summed off a description.
#[cfg(test)]
use crate::apply::conjoin::tests::{
    cells_only, eager, note_block, note_cut_row, note_described_sums, note_flush_run, note_lanes,
    note_row_read, note_wanted_row,
};

#[cfg(not(test))]
#[inline(always)]
fn cells_only() -> bool {
    false
}

#[cfg(not(test))]
#[inline(always)]
fn eager() -> bool {
    false
}

#[cfg(not(test))]
#[inline(always)]
fn note_block() {}

#[cfg(not(test))]
#[inline(always)]
fn note_lanes() {}

#[cfg(not(test))]
#[inline(always)]
fn note_wanted_row(_one: bool) {}

#[cfg(not(test))]
#[inline(always)]
fn note_cut_row(_ones: bool) {}

#[cfg(not(test))]
#[inline(always)]
fn note_described_sums(_stored: bool) {}

#[cfg(not(test))]
#[inline(always)]
fn note_row_read(_run: bool) {}

#[cfg(not(test))]
#[inline(always)]
fn note_flush_run(_refold: bool, _polled: bool) {}

#[cfg(all(test, target_arch = "x86_64", not(miri)))]
use crate::apply::conjoin::tests::{note_avx2_block, note_gathered_read};

#[cfg(all(not(test), target_arch = "x86_64", not(miri)))]
#[inline(always)]
fn note_avx2_block(_pairs: usize) {}

#[cfg(all(not(test), target_arch = "x86_64", not(miri)))]
#[inline(always)]
fn note_gathered_read() {}

#[cfg(all(test, target_arch = "x86_64", not(miri)))]
mod tests;

/// `$body` compiled twice, with the constant `$name` true where `$flag`
/// holds and false where it does not: a flag a row loop tests per pair is
/// a const parameter of a copy of the loop.
macro_rules! by_flag {
    ($flag:expr, |$name:ident| $body:expr) => {
        if $flag {
            const $name: bool = true;
            $body
        } else {
            const $name: bool = false;
            $body
        }
    };
}

/// Fold a streaming target's cells directly into an integer, weighted or
/// scaled-float column.
/// The child lookups handle both structural and marginal children. Child views
/// borrow their levels only during this call; `stream_state` owns the output
/// column so the caller can borrow the levels mutably again to commit it.
pub(crate) fn run_level_rows_stream_count<L: ChildLookup, R: ChildLookup>(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    left: &L,
    right: &R,
    (stream_state, fold): (&mut StreamLevelState, Option<&mut Vec<PairCount>>),
    env: StreamEnv<'_>,
) -> Result<(), OperationError> {
    match (stream_state, fold) {
        (StreamLevelState::Int(counts), Some(lane)) => {
            #[cfg(test)]
            super::super::tests::count_column::note_target(0);
            let mut st = attach_children::<IntFold>(env, rows.children, counts);
            let mut cell_pairs = eng.scratch.apply.cell_pairs.checkout(eng);
            let sink = CountedFold::new(eng.limits(), FoldSink::new(&mut st, &mut cell_pairs), rows.f_level, lane)?;
            run_level_rows::<false, _, _, _>(eng, rows, scratch, left, right, &mut Emit { sink })
        }
        (_, Some(_)) => unreachable!("only an integer level folds coefficients"),
        (StreamLevelState::Weighted(counts), None) => {
            stream_level::<WeightFold, L, R>(eng, rows, scratch, left, right, counts, env)
        }
        (StreamLevelState::Float(values), None) => {
            stream_float_level(eng, rows, scratch, left, right, values, env)
        }
        (StreamLevelState::Int(counts), None) => {
            stream_level::<IntFold, L, R>(eng, rows, scratch, left, right, counts, env)
        }
    }
}

/// [`stream_level`] on a scaled-float level, each cell summed in floats as
/// its pairs are found: [`PlainSink`] where the two child columns keep
/// every product a float, [`CheckedSum`] where they read as floats, and
/// [`FoldSink`] otherwise, compiled for the target and again with
/// [`avx2_fn`]'s features where the processor has them ([`Isa`]). A level
/// at least [`EACH_COLUMNS`] wide, without wanted cells, that
/// [culls](super::rows::culls) on neither side ([`RowSum::WORDS`]) runs a
/// copy of the code of its own.
fn stream_float_level<L: ChildLookup, R: ChildLookup>(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    left: &L,
    right: &R,
    values: &mut FloatCol,
    env: StreamEnv<'_>,
) -> Result<(), OperationError> {
    let words = rows.ctx.g_width >= EACH_COLUMNS
        && rows.ctx.wanted.is_none()
        && !culls::<false, _>(rows.ctx, left)
        && !culls::<false, _>(rows.ctx, right);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if let Some(avx2) = Avx2::detect() {
        let sides = (left, right);
        // Safety: an `Avx2` exists only where the processor has the
        // features `avx2_float_level` enables.
        return unsafe {
            if words {
                avx2_float_level::<true, _, _>(avx2, eng, rows, scratch, sides, values, env)
            } else {
                avx2_float_level::<false, _, _>(avx2, eng, rows, scratch, sides, values, env)
            }
        };
    }
    if words {
        float_level::<true, _, _, _>(Base, eng, rows, scratch, (left, right), values, env)
    } else {
        float_level::<false, _, _, _>(Base, eng, rows, scratch, (left, right), values, env)
    }
}

avx2_fn! {
    /// [`stream_float_level`] compiled with [`avx2_fn`]'s features.
    #[inline(never)]
    fn avx2_float_level<const WORDS: bool, L: ChildLookup, R: ChildLookup>(
        avx2: Avx2,
        eng: &Engine,
        rows: RowLoop<'_>,
        scratch: RowScratch<'_>,
        (left, right): (&L, &R),
        values: &mut FloatCol,
        env: StreamEnv<'_>,
    ) -> Result<(), OperationError> {
        float_level::<WORDS, _, _, _>(avx2, eng, rows, scratch, (left, right), values, env)
    }
}

/// Run [`sum_rows`] over `rows` with scratch checked out from `eng`.
#[inline(always)]
fn run_sum_rows<I: Isa, S: RowSum, L: ChildLookup, R: ChildLookup>(
    isa: I,
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    (left, right): (&L, &R),
    sum: S,
) -> Result<(), OperationError> {
    let pools = &eng.scratch.apply;
    let (mut ones, mut floats, mut flags, mut slots) = (
        pools.cell_pairs.checkout(eng),
        pools.sum_floats.checkout(eng),
        pools.sum_flags.checkout(eng),
        pools.row_slots.checkout(eng),
    );
    let (mut next, mut picked) = (pools.cell_pairs.checkout(eng), pools.cell_pairs.checkout(eng));
    let bufs = SumBuffers {
        ones: &mut ones,
        floats: &mut floats,
        flags: &mut flags,
        slots: &mut slots,
        next: &mut next,
        picked: &mut picked,
    };
    let mut action = sum_rows(
        isa,
        eng,
        rows,
        (left, right),
        sum,
        bufs,
        &mut *scratch.g_pairs,
    )?;
    run_level_rows::<false, _, _, _>(eng, rows, scratch, left, right, &mut action)
}

/// [`stream_float_level`] for `isa`, its sums a word of cells at a time
/// with `WORDS` ([`RowSum::WORDS`]).
#[inline(always)]
fn float_level<const WORDS: bool, I: Isa, L: ChildLookup, R: ChildLookup>(
    isa: I,
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    (left, right): (&L, &R),
    values: &mut FloatCol,
    env: StreamEnv<'_>,
) -> Result<(), OperationError> {
    let st = attach_children::<FloatFold>(env, rows.children, values);
    if let Some(products) = PlainProducts::of(&st.left, &st.right)
        && let Some(out) = st.counts.narrow_under(products.scale)
    {
        let sink: PlainSink<'_, WORDS> = PlainSink::new(eng, isa.leaves(), products, out);
        if cells_only() {
            return run_level_rows::<false, _, _, _>(
                eng,
                rows,
                scratch,
                left,
                right,
                &mut Emit { sink },
            );
        }
        return run_sum_rows(isa, eng, rows, scratch, (left, right), sink);
    }
    let mut st = st;
    let mut cell_pairs = eng.scratch.apply.cell_pairs.checkout(eng);
    let fold = FoldSink::new(&mut st, &mut cell_pairs);
    let (lchild, rchild) = (fold.left, fold.right);
    let pools = &eng.scratch.apply;
    let (mut lbuf, mut rbuf) = (
        pools.left_floats.checkout(eng),
        pools.right_floats.checkout(eng),
    );
    if !cells_only()
        && let Some(l) = plain_floats(eng, lchild, &mut lbuf)?
        && let Some(r) = plain_floats(eng, rchild, &mut rbuf)?
    {
        let products = CheckedProducts::new(l, lchild.view, r, rchild.view);
        let sum: CheckedSum<'_, '_, WORDS> = CheckedSum { products, fold };
        return run_sum_rows(isa, eng, rows, scratch, (left, right), sum);
    }
    let mut action = Emit { sink: fold };
    run_level_rows::<false, _, _, _>(eng, rows, scratch, left, right, &mut action)
}

/// The pairs of a summed level that [`run_level_described_stream`] sums:
/// the level's own description, or a stored `f` level's against `g`'s
/// description ([`StoredProduct`]).
pub(crate) enum Summed {
    Described(ImplicitLevel),
    Stored(StoredProduct),
}

/// The pairs of a summed level whose `f` operand level is stored and whose
/// `g` operand level is described: node `(i, j)`, at index
/// `i · g.nodes() + j`, holds every pair of `f`'s node `i` against every
/// pair of `g`'s node `j`, `f`'s pairs outer, slots `a · stride + c` for
/// slots `a` of `f` and `c` of `g`, as [`ImplicitLevel::product`] numbers
/// them.
pub(crate) struct StoredProduct {
    pub(crate) g: ImplicitLevel,
    pub(crate) stride: (i64, i64),
    /// The least and the greatest slot on each side.
    pub(crate) range: ((i64, i64), (i64, i64)),
    /// The most pairs a node holds.
    pub(crate) places: usize,
}

impl Summed {
    fn nodes(&self, f: &TddLevel) -> usize {
        match self {
            Summed::Described(product) => product.nodes(),
            Summed::Stored(plan) => f.nodes().len() * plan.g.nodes(),
        }
    }

    fn places(&self) -> usize {
        match self {
            Summed::Described(product) => product.pairs_per_node(),
            Summed::Stored(plan) => plan.places,
        }
    }

    fn slot_range(&self) -> ((i64, i64), (i64, i64)) {
        match self {
            Summed::Described(product) => product.slot_range(),
            Summed::Stored(plan) => plan.range,
        }
    }
}

/// Sum a streamed scaled-float level whose pairs are those `summed`
/// describes, `f` its `f` operand level, without the row loop: node `n` of
/// the description is the level's cell `n`, and its pairs are the row
/// loop's for that cell, in its order ([`ImplicitLevel::product`]). Both
/// child grids are complete, every cell holding the slot its index names,
/// so a pair's sides are its slots and no pair dies. Each cell is the sum
/// of its products in pair order, as [`PlainSink`] and [`CheckedSum`] sum
/// the row loop's cells ([`described_rows`], [`stored_rows`]), appended to
/// `values` with the next slot, written at `grid_base + n` of the slab
/// unless `keep_grid` is false and the level is complete, the slab
/// extended over the level's grid as the row loop extends it: the same
/// values, and the same grid. Returns whether it wrote the grid, and
/// `None`, having summed nothing, where the child columns do not read as
/// floats that keep every product a float ([`described_products`]) or do
/// not hold every slot a pair names, where the description does not count
/// its nodes in order, and where a test sums the level as the row loop
/// does.
pub(crate) fn run_level_described_stream(
    eng: &Engine,
    (summed, f): (&Summed, &TddLevel),
    children: Sides<&TddLevel>,
    (slab, grid_base, keep_grid): (&mut Vec<u32>, usize, bool),
    values: &mut FloatCol,
    env: StreamEnv<'_>,
) -> Result<Option<bool>, OperationError> {
    if cells_only() || eager() {
        return Ok(None);
    }
    if let Summed::Described(product) = summed
        && (product.pairs() == 0 || !product.counts_nodes())
    {
        return Ok(None);
    }
    let st = attach_children::<FloatFold>(env, children, values);
    let pools = &eng.scratch.apply;
    let (mut lbuf, mut rbuf) = (pools.left_floats.checkout(eng), pools.right_floats.checkout(eng));
    let Some((products, checked)) =
        described_products(eng, (&st.left, &st.right), (&mut *lbuf, &mut *rbuf), summed.places())?
    else {
        return Ok(None);
    };
    // A slot below 2^30 is the index of its float under either child view
    // (`ChildDecoder::index`), and a column holds fewer floats.
    let (lo, hi) = summed.slot_range();
    let (left, right) = products.floats();
    if lo.0 < 0 || lo.1 < 0 || hi.0 >= left.len() as i64 || hi.1 >= right.len() as i64 {
        return Ok(None);
    }
    let settle = checked && st.counts.unscaled();
    let Some(out) = st.counts.narrow_under(products.scale) else {
        return Ok(None);
    };
    let lim = eng.limits();
    let nodes = summed.nodes(f);
    lim.next_slot(out.len() + nodes - 1)?;
    lim.reserve(out, nodes)?;
    // Every cell takes a slot where a node has places, so the level is
    // complete and its grid is written only where complete levels keep
    // theirs.
    let written = keep_grid || summed.places() == 0;
    let grid: &mut [u32] = if written {
        extend_slab(slab, grid_base, grid_base + nodes);
        &mut slab[grid_base..grid_base + nodes]
    } else {
        &mut []
    };
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let avx2 = Avx2::detect();
    match summed {
        Summed::Described(product) => {
            let places = product.offsets(lim)?;
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if let Some(avx2) = avx2 {
                // Safety: an `Avx2` exists only where the processor has the
                // features `avx2_described_rows` enables.
                unsafe { avx2_described_rows(avx2, product, &places, &products, out, grid) };
            } else {
                described_rows(product, &places, &products, out, grid);
            }
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            described_rows(product, &places, &products, out, grid);
        }
        Summed::Stored(plan) => {
            let offsets = plan.g.offsets(lim)?;
            let mut places = Transient::new(lim, Vec::new());
            lim.reserve_exact(&mut places, plan.places)?;
            let stored = f.stored().expect("a stored product's f level is stored");
            let rows = StoredRows { f: stored, plan, offsets: &offsets };
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if let Some(avx2) = avx2 {
                // Safety: an `Avx2` exists only where the processor has the
                // features `avx2_stored_rows` enables.
                unsafe { avx2_stored_rows(avx2, rows, &mut places, &products, out, grid) };
            } else {
                stored_rows(rows, &mut places, &products, out, grid);
            }
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            stored_rows(rows, &mut places, &products, out, grid);
        }
    }
    // The row loop folds checked products into the column, which takes its
    // first value's scale; a level that reads the column under another
    // scale folds the cells whose products then leave the floats.
    if settle {
        st.counts.settle_scale();
    }
    note_described_sums(matches!(summed, Summed::Stored(_)));
    Ok(Some(written))
}

/// The products [`run_level_described_stream`] sums: two narrow child
/// columns' ([`PlainProducts::of`]), and otherwise the floats a stored, a
/// leaf or a wide column reads as under one scale ([`plain_floats`],
/// written into `bufs`), which the row loop sums as [`CheckedSum`] does;
/// where their offsets keep every product a normal float, that sum is the
/// float sum in pair order. The sums of `places` products of such floats
/// are centred ([`PlainProducts::of_floats`]): the row loop reads a narrow
/// column's floats as they are where it sums its products as [`CheckedSum`]
/// does, and a column whose floats lie far from one leaves those products
/// outside the normal floats, each cell then folded. With them whether the
/// row loop sums them as [`CheckedSum`] does. `None` where a column has a
/// negative value or the offsets do not fit.
fn described_products<'b>(
    eng: &Engine,
    (left, right): (&'b StreamChild<'_, FloatFold>, &'b StreamChild<'_, FloatFold>),
    (lbuf, rbuf): (&'b mut Vec<f64>, &'b mut Vec<f64>),
    places: usize,
) -> Result<Option<(PlainProducts<'b>, bool)>, OperationError> {
    if let Some(products) = PlainProducts::of(left, right) {
        return Ok(Some((products, false)));
    }
    let (Some(l), Some(r)) = (plain_floats(eng, left, lbuf)?, plain_floats(eng, right, rbuf)?) else {
        return Ok(None);
    };
    Ok(PlainProducts::of_floats(l, left.view, r, right.view, places).map(|p| (p, true)))
}

/// The cells of a row [`described_rows`] sums at once, each in its own
/// float.
const DESCRIBED_BLOCK: usize = 256;

avx2_fn! {
    /// [`described_rows`] compiled with [`avx2_fn`]'s features.
    #[inline(never)]
    fn avx2_described_rows(_avx2: Avx2, product: &ImplicitLevel, places: &[(i64, i64)], products: &PlainProducts<'_>, out: &mut Vec<f64>, grid: &mut [u32]) {
        described_rows(product, places, products, out, grid);
    }
}

/// Sum every cell of `product` for [`run_level_described_stream`], which
/// made room for them in `out`: cell `n` appended with the next slot,
/// written at `grid[n]`. A row of the description is summed a block of
/// cells at a time, the block's first product of every cell, then its
/// second, and so on, so that each cell takes its products in pair order
/// into a sum that starts at zero, as [`PlainSink`] sums a cell, and a
/// one-pair cell is its product. `places` are what the places of a node
/// add to its first pair's slots, every slot a pair names in its column.
/// The block is summed in `out`, its first products written into the room
/// past its floats and the others added: a sum of nonnegative floats that
/// starts at zero holds its first product as it is. A row of at most
/// [`SHORT_ROW`] cells is summed a cell at a time ([`short_row`]), each
/// cell's products in the same order: on so short a row a block costs more
/// to set up than its products.
#[inline(always)]
fn described_rows(
    product: &ImplicitLevel,
    places: &[(i64, i64)],
    products: &PlainProducts<'_>,
    out: &mut Vec<f64>,
    grid: &mut [u32],
) {
    if places.is_empty() {
        return;
    }
    let base = out.len() as u32;
    for (n, g) in grid.iter_mut().enumerate() {
        *g = base + n as u32;
    }
    place_rows(product, places, products, out);
}

/// The pairs [`stored_rows`] sums: `f`'s stored pairs against the
/// `offsets` of `plan`'s `g` description.
#[derive(Clone, Copy)]
struct StoredRows<'a> {
    f: StoredPairs<'a>,
    plan: &'a StoredProduct,
    offsets: &'a [(i64, i64)],
}

avx2_fn! {
    /// [`stored_rows`] compiled with [`avx2_fn`]'s features.
    #[inline(never)]
    fn avx2_stored_rows(_avx2: Avx2, rows: StoredRows<'_>, places: &mut Vec<(i64, i64)>, products: &PlainProducts<'_>, out: &mut Vec<f64>, grid: &mut [u32]) {
        stored_rows(rows, places, products, out, grid);
    }
}

/// Sum every cell of a [`StoredProduct`] as [`described_rows`] sums a
/// description's, into `out` and `grid` as it does: the cells of `f`'s
/// node `i` are a run of `g`'s rows, every one taking the places of node
/// `i`'s pairs, gathered into `places`, which has room for a node's.
#[inline(always)]
fn stored_rows(
    StoredRows { f, plan, offsets }: StoredRows<'_>,
    places: &mut Vec<(i64, i64)>,
    products: &PlainProducts<'_>,
    out: &mut Vec<f64>,
    grid: &mut [u32],
) {
    let base = out.len() as u32;
    for (n, g) in grid.iter_mut().enumerate() {
        *g = base + n as u32;
    }
    let (sl, sr) = plan.stride;
    for i in 0..f.nodes().len() {
        places.clear();
        for p in f.of_idx(i) {
            let at = (i64::from(p.left.0) * sl, i64::from(p.right.0) * sr);
            places.extend(offsets.iter().map(|&(l, r)| (at.0 + l, at.1 + r)));
        }
        place_rows(&plan.g, places, products, out);
    }
}

/// Sum the rows of `product` into `out`, cell `j` of a row taking the
/// slots `first + j · step` plus each of `places`, in that order.
#[inline(always)]
fn place_rows(product: &ImplicitLevel, places: &[(i64, i64)], products: &PlainProducts<'_>, out: &mut Vec<f64>) {
    let Some((&head, rest)) = places.split_first() else {
        return;
    };
    product.each_row(|first, step, len| {
        if len <= SHORT_ROW {
            short_row(first, step, len, (head, rest), products, out);
            return;
        }
        let mut j = 0;
        while j < len {
            let m = (len - j).min(DESCRIBED_BLOCK);
            let at = (first.0 + j as i64 * step.0, first.1 + j as i64 * step.1);
            let start = out.len();
            place_products(&mut out.spare_capacity_mut()[..m], products, (at.0 + head.0, at.1 + head.1), step);
            // Safety: the caller reserved room for every cell, and the
            // `m` floats past `start` are written.
            unsafe { out.set_len(start + m) };
            let acc = &mut out[start..];
            for &(pl, pr) in rest {
                place_products(acc, products, (at.0 + pl, at.1 + pr), step);
            }
            j += m;
        }
    });
}

/// The longest row [`described_rows`] sums a cell at a time
/// ([`short_row`]).
const SHORT_ROW: usize = 8;

/// Sum the `len` cells of a row of [`described_rows`] one after another,
/// each its products in place order, `places` split into the first and
/// the rest: cell `j`'s first pair names the slots `first + j · step`.
#[inline(always)]
fn short_row(
    first: (i64, i64),
    step: (i64, i64),
    len: usize,
    (head, rest): ((i64, i64), &[(i64, i64)]),
    products: &PlainProducts<'_>,
    out: &mut Vec<f64>,
) {
    let (left, right) = products.floats();
    let mut at = first;
    for _ in 0..len {
        // Safety: every slot a pair names lies in its column
        // (`slot_range`, checked by the caller).
        let pair = |(pl, pr): (i64, i64)| unsafe {
            products.times(*left.get_unchecked((at.0 + pl) as usize), *right.get_unchecked((at.1 + pr) as usize))
        };
        let mut sum = pair(head);
        for &p in rest {
            sum += pair(p);
        }
        out.push(sum);
        at = (at.0 + step.0, at.1 + step.1);
    }
}

/// A cell of a block of [`described_rows`]: room for its first product
/// ([`MaybeUninit`]), or its sum so far (`f64`).
trait PlaceSum {
    /// Take the product `v` into the cell.
    fn put(&mut self, v: f64);
}

impl PlaceSum for MaybeUninit<f64> {
    #[inline(always)]
    fn put(&mut self, v: f64) {
        self.write(v);
    }
}

impl PlaceSum for f64 {
    #[inline(always)]
    fn put(&mut self, v: f64) {
        *self += v;
    }
}

/// Write into the room `acc` or add into the sums `acc` ([`PlaceSum`]) the
/// products of one place of a block of [`described_rows`]: cell `k`'s pair
/// names the left slot `at.0 + k * step.0` and the right slot
/// `at.1 + k * step.1`, each in its column. A row along which one side's
/// slot stays and the other's moves by one reads the moving side as a run
/// of floats and multiplies it by the staying side's factor, each product
/// formed as [`PlainProducts::times`] forms it.
#[inline(always)]
fn place_products<A: PlaceSum>(acc: &mut [A], products: &PlainProducts<'_>, at: (i64, i64), step: (i64, i64)) {
    let (left, right) = products.floats();
    let m = acc.len();
    let put = |a: &mut A, v: f64| a.put(v);
    match step {
        (1, 0) => {
            let r = products.scaled_right(right[at.1 as usize]);
            let ls = &left[at.0 as usize..at.0 as usize + m];
            for (a, &l) in acc.iter_mut().zip(ls) {
                put(a, products.scaled_left(l) * r);
            }
        }
        (0, 1) => {
            let l = products.scaled_left(left[at.0 as usize]);
            let rs = &right[at.1 as usize..at.1 as usize + m];
            for (a, &r) in acc.iter_mut().zip(rs) {
                put(a, l * products.scaled_right(r));
            }
        }
        _ => {
            let (mut l, mut r) = at;
            for a in acc.iter_mut() {
                // Safety: every slot a pair names lies in its column
                // (`slot_range`, checked by the caller).
                let (x, y) = unsafe { (*left.get_unchecked(l as usize), *right.get_unchecked(r as usize)) };
                put(a, products.times(x, y));
                (l, r) = (l + step.0, r + step.1);
            }
        }
    }
}

/// Bind the child columns and collapse this level into its value column.
fn stream_level<F: ValueDomain, L: ChildLookup, R: ChildLookup>(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    left: &L,
    right: &R,
    counts: &mut F::Col,
    env: StreamEnv<'_>,
) -> Result<(), OperationError> {
    let mut st = attach_children::<F>(env, rows.children, counts);
    let mut cell_pairs = eng.scratch.apply.cell_pairs.checkout(eng);
    let mut action = Emit {
        sink: FoldSink::new(&mut st, &mut cell_pairs),
    };
    run_level_rows::<false, _, _, _>(eng, rows, scratch, left, right, &mut action)
}

/// [`run_level_rows_stream_count`] on a level whose cells are read by g-pair
/// vectors ([`super::word_cells::words_pay_marginal`]): the same column and
/// the same work; a count or weight cell's pairs folded in the order the row
/// loop folds them, a float cell's summed in another order. A side carried
/// through kills nothing.
pub(crate) fn run_level_rows_stream_words(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    (words, f_rows, marginal_children): (&mut WordScratch, Sides<usize>, bool),
    stream: (&mut StreamLevelState, Option<&mut Vec<PairCount>>),
    env: StreamEnv<'_>,
) -> Result<(), OperationError> {
    super::super::note_word_cells(super::super::WordNote::Stream);
    if marginal_children {
        super::super::note_word_cells(super::super::WordNote::StreamMarginal);
    }
    with_summed_lookups!(rows.ctx.sides, marginal_children, |left, right| {
        stream_words(eng, rows, scratch, (words, f_rows), (left, right), stream, env)
    })
}

/// [`run_level_rows_stream_words`] on one pair of lookups.
fn stream_words<L: ChildLookup, R: ChildLookup>(
    eng: &Engine,
    rows: RowLoop<'_>,
    scratch: RowScratch<'_>,
    (words, f_rows): (&mut WordScratch, Sides<usize>),
    (left, right): (&L, &R),
    (stream_state, fold): (&mut StreamLevelState, Option<&mut Vec<PairCount>>),
    env: StreamEnv<'_>,
) -> Result<(), OperationError> {
    let mut cell_pairs = eng.scratch.apply.cell_pairs.checkout(eng);
    if let Some(lane) = fold {
        #[cfg(test)]
        super::super::tests::count_column::note_target(2);
        let StreamLevelState::Int(counts) = stream_state else {
            unreachable!("only an integer level folds coefficients")
        };
        let mut st = attach_children::<IntFold>(env, rows.children, counts);
        let sink = CountedFold::new(eng.limits(), FoldSink::new(&mut st, &mut cell_pairs), rows.f_level, lane)?;
        return super::word_cells::rows_by_words::<true, _, _, _>(eng, (rows, scratch), (words, f_rows), (left, right), sink).map(drop);
    }
    match stream_state {
        StreamLevelState::Weighted(counts) => {
            let mut st = attach_children::<WeightFold>(env, rows.children, counts);
            stream_fold_words(
                eng,
                (rows, scratch),
                (words, f_rows),
                (left, right),
                &mut st,
                &mut cell_pairs,
            )
        }
        StreamLevelState::Float(values) => {
            let mut st = attach_children::<FloatFold>(env, rows.children, values);
            if let Some(products) = PlainProducts::of(&st.left, &st.right)
                && let Some(out) = st.counts.narrow_under(products.scale)
            {
                let sink: PlainSink<'_> = PlainSink::new(eng, Base.leaves(), products, out);
                return super::word_cells::rows_by_words::<true, _, _, _>(
                    eng,
                    (rows, scratch),
                    (words, f_rows),
                    (left, right),
                    sink,
                ).map(drop);
            }
            stream_fold_words(
                eng,
                (rows, scratch),
                (words, f_rows),
                (left, right),
                &mut st,
                &mut cell_pairs,
            )
        }
        StreamLevelState::Int(counts) => {
            let mut st = attach_children::<IntFold>(env, rows.children, counts);
            stream_fold_words(
                eng,
                (rows, scratch),
                (words, f_rows),
                (left, right),
                &mut st,
                &mut cell_pairs,
            )
        }
    }
}

/// [`stream_words`] through [`FoldSink`].
#[inline(always)]
fn stream_fold_words<F: ValueDomain, L: ChildLookup, R: ChildLookup>(
    eng: &Engine,
    (rows, scratch): (RowLoop<'_>, RowScratch<'_>),
    (words, f_rows): (&mut WordScratch, Sides<usize>),
    (left, right): (&L, &R),
    st: &mut StreamState<'_, F>,
    cell_pairs: &mut Vec<ChildPair>,
) -> Result<(), OperationError> {
    let sink = FoldSink::new(st, cell_pairs);
    super::word_cells::rows_by_words::<true, _, _, _>(
        eng,
        (rows, scratch),
        (words, f_rows),
        (left, right),
        sink,
    ).map(drop)
}

/// Collect surviving `(lc, rc)` pairs into a caller-owned scratch Vec — the
/// streaming collapse-at-source walk (`run_level_rows_stream_count`). Touches
/// neither `level` nor `node_idx[grid_pos]`; the caller folds the collected
/// refs ([`FoldSink::fold_cell`]). Pushes are budget-tracked
/// (`try_push`), matching the emit walk's `try_push_pair_into`: a wide
/// streaming cell's scratch growth charges the apply soft budget and degrades
/// to `Err(OverBudget)` instead of an allocator abort. The scratch is bounded
/// to one cell's pairs and reused across cells.
pub(crate) struct ScratchSink<'a> {
    pub(crate) out: &'a mut Vec<ChildPair>,
}

impl PairSink for ScratchSink<'_> {
    type Lane<'a> = NoLane where Self: 'a;

    #[inline(always)]
    fn single(
        &mut self,
        eng: &Engine,
        _node_idx: &mut [u32],
        _grid_pos: usize,
        lc: u32,
        rc: u32,
    ) -> Result<(), OperationError> {
        self.pair(eng, lc, rc)
    }

    #[inline(always)]
    fn begin(&mut self) -> usize {
        0
    }

    #[inline(always)]
    fn pair(&mut self, eng: &Engine, lc: u32, rc: u32) -> Result<(), OperationError> {
        let lim = eng.limits();
        lim.try_push(
            self.out,
            raw_pair(lc, rc),
        )
    }

    #[inline(always)]
    fn buf(&mut self) -> &mut Vec<ChildPair> {
        self.out
    }

    #[inline(always)]
    fn end(
        &mut self,
        _eng: &Engine,
        _node_idx: &mut [u32],
        _grid_pos: usize,
        _start: usize,
    ) -> Result<(), OperationError> {
        Ok(())
    }
}

/// Collapse at the source: each live cell's pairs gathered into a reused
/// scratch `Vec<ChildPair>` ([`ScratchSink`]) and folded into the column as
/// the cell ends, never touching the output level.
///
/// The children are borrowed apart from the column, so that a caller may
/// hold them while the sink writes the column ([`CheckedSum`]).
struct FoldSink<'a, 'data, F: ValueDomain> {
    left: &'a StreamChild<'data, F>,
    right: &'a StreamChild<'data, F>,
    counts: &'a mut F::Col,
    store: &'a F::Store,
    /// Reused across all cells: bounds the transient peak to one cell's pairs.
    cell: ScratchSink<'a>,
}

impl<'a, 'data, F: ValueDomain> FoldSink<'a, 'data, F> {
    fn new(st: &'a mut StreamState<'data, F>, cell: &'a mut Vec<ChildPair>) -> Self {
        FoldSink {
            left: &st.left,
            right: &st.right,
            counts: &mut *st.counts,
            store: st.store,
            cell: ScratchSink { out: cell },
        }
    }

    /// Fold the collected cell into the output column and record its slot in
    /// the grid, where the parent's pairs take it as a bare slot reference: a
    /// column past the slots a reference can name is refused.
    #[inline(always)]
    fn fold_cell(&mut self, eng: &Engine, node_idx: &mut [u32], grid_pos: usize) -> Result<(), OperationError> {
        let v = F::fold_cell(self.cell.out, self.left, self.right, self.store);
        self.put_cell(eng, node_idx, grid_pos, v)
    }

    /// Append the cell's value `v` to the column and record its slot.
    #[inline(always)]
    fn put_cell(&mut self, eng: &Engine, node_idx: &mut [u32], grid_pos: usize, v: F::Scalar) -> Result<(), OperationError> {
        let slot = eng.limits().next_slot(F::col_len(self.counts))?;
        F::push_col(eng, self.counts, v)?;
        node_idx[grid_pos] = slot;
        Ok(())
    }
}

impl<F: ValueDomain> PairSink for FoldSink<'_, '_, F> {
    type Lane<'a> = NoLane where Self: 'a;

    #[inline(always)]
    fn single(
        &mut self,
        eng: &Engine,
        node_idx: &mut [u32],
        grid_pos: usize,
        lc: u32,
        rc: u32,
    ) -> Result<(), OperationError> {
        self.cell.out.clear();
        self.cell.single(eng, node_idx, grid_pos, lc, rc)?;
        self.fold_cell(eng, node_idx, grid_pos)
    }

    #[inline(always)]
    fn begin(&mut self) -> usize {
        self.cell.out.clear();
        self.cell.begin()
    }

    #[inline(always)]
    fn pair(&mut self, eng: &Engine, lc: u32, rc: u32) -> Result<(), OperationError> {
        self.cell.pair(eng, lc, rc)
    }

    #[inline(always)]
    fn buf(&mut self) -> &mut Vec<ChildPair> {
        self.cell.buf()
    }

    /// An empty cell stays `NO_PRODUCT` (no slot), as the emit walk
    /// produces no node for zero pairs.
    #[inline(always)]
    fn end(
        &mut self,
        eng: &Engine,
        node_idx: &mut [u32],
        grid_pos: usize,
        _start: usize,
    ) -> Result<(), OperationError> {
        if self.cell.out.is_empty() {
            return Ok(());
        }
        self.fold_cell(eng, node_idx, grid_pos)
    }
}

/// [`FoldSink`] over an integer level summed out whose f operand level has
/// coefficients: a cell's value is the sum of c × left × right over its
/// pairs, c the coefficient of the f pair the pair came from. Each pair's
/// word sits in a lane beside the cell's scratch pairs, at the pair's
/// index there, written as a [`Counted`](super::coefs::Counted) sink
/// writes an arena's; the sink opens no row or cell, so every pair goes
/// through [`pair`](PairSink::pair) or [`push_kept`](super::kernel::push_kept).
/// The value is the one the fold of f's level with its coefficients written
/// as copies gives: the copies of a pair give the same candidates, c times.
struct CountedFold<'a, 'data, 'f> {
    fold: FoldSink<'a, 'data, IntFold>,
    lane: super::coefs::LaneState<'f>,
    c: PairCount,
}

impl<'a, 'data, 'f> CountedFold<'a, 'data, 'f> {
    fn new(lim: &crate::limits::Limits, mut fold: FoldSink<'a, 'data, IntFold>, f_level: &'f TddLevel, lane: &'f mut Vec<PairCount>) -> Result<Self, OperationError> {
        let buf = fold.buf();
        // A lane of one word at least: `lane_ptrs` points at its first.
        let at = (buf.len(), buf.capacity().max(1));
        Ok(CountedFold { fold, lane: super::coefs::LaneState::new(lim, f_level, lane, at)?, c: 1 })
    }

    #[inline(always)]
    fn ensure(&mut self, lim: &crate::limits::Limits, len: usize) -> Result<(), OperationError> {
        let cap = self.fold.buf().capacity();
        self.lane.ensure(lim, len, cap, cap)
    }

    #[inline(always)]
    fn fold_cell(&mut self, eng: &Engine, node_idx: &mut [u32], grid_pos: usize) -> Result<(), OperationError> {
        let pairs: &[ChildPair] = self.fold.cell.out;
        // Safety: the lane holds a word at each of the cell's pair indices.
        let words = unsafe { std::slice::from_raw_parts(self.lane.at(0), pairs.len()) };
        let (left, right) = (self.fold.left, self.fold.right);
        #[cfg(test)]
        if words.iter().any(|&w| w >= crate::diagram::WIDE) {
            super::super::tests::count_column::note_target(5);
        }
        let v = IntFold::fold_counted(
            pairs.iter().copied().zip(words.iter().copied()),
            self.lane.f_column(),
            |k| left.col.read(left.view, k),
            |k| right.col.read(right.view, k),
        );
        #[cfg(test)]
        if matches!(v, crate::value::Count::Big(_)) || words.iter().any(|&w| w >= crate::diagram::WIDE) {
            super::super::tests::count_column::note_target(4);
        }
        self.fold.put_cell(eng, node_idx, grid_pos, v)
    }
}

impl PairSink for CountedFold<'_, '_, '_> {
    type Lane<'b> = NoLane where Self: 'b;

    const COEFS: bool = true;

    #[inline(always)]
    fn f_pair(&mut self, j: usize) {
        self.c = self.lane.coef(j);
    }

    #[inline(always)]
    fn lane_fill(&mut self, from: usize, to: usize) {
        let c = self.c;
        // Safety: the slots up to `to` are within the buffer's capacity, and
        // so the lane's.
        unsafe { std::slice::from_raw_parts_mut(self.lane.at(from), to - from) }.fill(c);
    }

    #[inline(always)]
    fn lane_ptrs(&mut self) -> (*mut PairCount, *const PairCount) {
        (self.lane.at(0), self.lane.row_coefs())
    }

    #[inline(always)]
    fn single(&mut self, eng: &Engine, node_idx: &mut [u32], grid_pos: usize, lc: u32, rc: u32) -> Result<(), OperationError> {
        self.begin();
        self.pair(eng, lc, rc)?;
        self.fold_cell(eng, node_idx, grid_pos)
    }

    #[inline(always)]
    fn begin(&mut self) -> usize {
        self.fold.begin()
    }

    #[inline(always)]
    fn pair(&mut self, eng: &Engine, lc: u32, rc: u32) -> Result<(), OperationError> {
        let slot = self.fold.buf().len();
        self.fold.pair(eng, lc, rc)?;
        self.ensure(eng.limits(), slot)?;
        // Safety: `ensure` gave the lane the buffer's capacity.
        unsafe { *self.lane.at(slot) = self.c };
        Ok(())
    }

    #[inline(always)]
    fn buf(&mut self) -> &mut Vec<ChildPair> {
        self.fold.buf()
    }

    #[inline(always)]
    fn end(&mut self, eng: &Engine, node_idx: &mut [u32], grid_pos: usize, _start: usize) -> Result<(), OperationError> {
        if self.fold.cell.out.is_empty() {
            return Ok(());
        }
        self.fold_cell(eng, node_idx, grid_pos)
    }

    #[inline(always)]
    fn row(&mut self, i: usize) {
        self.lane.enter(i);
    }

    #[inline(always)]
    fn row_ones(&mut self, i: usize) -> bool {
        self.lane.enter(i);
        self.lane.run_ones()
    }

    #[inline(always)]
    fn enter_row(&mut self, eng: &Engine, i: usize) -> Result<(), OperationError> {
        self.lane.enter(i);
        let len = self.fold.buf().len();
        self.ensure(eng.limits(), len)
    }
}

/// The fold of a scaled-float level whose two child columns are plain
/// ([`PlainProducts`]): each pair's product added to its cell's sum as the
/// row loop finds the pair, in the order [`FoldSink`] would collect it, and
/// each cell's sum appended to the column as the float a column under the
/// products' scale holds for it. The values are those [`FoldSink`] folds,
/// bit for bit, with no pair list between the walk and the fold, except in
/// a grouped N×M cell ([`nxm_grouped`]), which sums the right floats of a
/// run before it multiplies them by the left one, and so may round
/// differently.
struct PlainSink<'a, const WORDS: bool = false> {
    leaves: Leaves,
    products: PlainProducts<'a>,
    /// The output column's floats, under `products.scale`.
    out: &'a mut Vec<f64>,
    /// The open cell's sum, and whether a pair reached it.
    sum: f64,
    live: bool,
    /// The buffer [`PairSink::buf`] names, never written: the sink has no
    /// room, so every pair comes through [`PairSink::pair`].
    none: Vec<ChildPair>,
    /// The open row ([`PairSink::row`]), and the f pairs of row
    /// `ordered_row` in [`order_by_left`]'s order.
    row: usize,
    ordered: Transient<'a, Vec<ChildPair>>,
    ordered_row: usize,
}

impl<'a, const WORDS: bool> PlainSink<'a, WORDS> {
    fn new(eng: &'a Engine, leaves: Leaves, products: PlainProducts<'a>, out: &'a mut Vec<f64>) -> Self {
        PlainSink {
            leaves,
            products,
            out,
            sum: 0.0,
            live: false,
            none: Vec::new(),
            row: 0,
            ordered: Transient::new(eng.limits(), Vec::new()),
            ordered_row: usize::MAX,
        }
    }

    /// Append the cell's value `v` and record its slot, as
    /// [`FoldSink::fold_cell`] does.
    #[inline(always)]
    fn push(
        &mut self,
        eng: &Engine,
        node_idx: &mut [u32],
        grid_pos: usize,
        v: f64,
    ) -> Result<(), OperationError> {
        let lim = eng.limits();
        let slot = lim.next_slot(self.out.len())?;
        lim.try_push(self.out, v)?;
        node_idx[grid_pos] = slot;
        Ok(())
    }
}

impl<const WORDS: bool> PairSink for PlainSink<'_, WORDS> {
    type Lane<'a> = NoLane where Self: 'a;

    /// A one-pair cell's sum is its product: adding a nonnegative float to
    /// zero gives it back.
    #[inline(always)]
    fn single(
        &mut self,
        eng: &Engine,
        node_idx: &mut [u32],
        grid_pos: usize,
        lc: u32,
        rc: u32,
    ) -> Result<(), OperationError> {
        let v = self.products.product(lc, rc);
        self.push(eng, node_idx, grid_pos, v)
    }

    #[inline(always)]
    fn row(&mut self, i: usize) {
        self.row = i;
    }

    #[inline(always)]
    fn begin(&mut self) -> usize {
        self.sum = 0.0;
        self.live = false;
        0
    }

    #[inline(always)]
    fn pair(&mut self, _eng: &Engine, lc: u32, rc: u32) -> Result<(), OperationError> {
        self.sum += self.products.product(lc, rc);
        self.live = true;
        Ok(())
    }

    #[inline(always)]
    fn buf(&mut self) -> &mut Vec<ChildPair> {
        &mut self.none
    }

    #[inline(always)]
    fn room(&mut self) -> usize {
        0
    }

    /// An empty cell stays `NO_PRODUCT`, as with [`FoldSink`].
    #[inline(always)]
    fn end(
        &mut self,
        eng: &Engine,
        node_idx: &mut [u32],
        grid_pos: usize,
        _start: usize,
    ) -> Result<(), OperationError> {
        if !self.live {
            return Ok(());
        }
        let v = self.sum;
        self.push(eng, node_idx, grid_pos, v)
    }

    /// [`cell_two_sided`]'s walk, its pairs in the same order but where it
    /// groups them, from [`GROUPED_SUM_PAIRS`] f pairs on,
    /// summed in a leaf function compiled apart from the row loop, which
    /// it calls once per block of the cell the gate does not come due
    /// inside; the gate is charged and polled between blocks as a poll per
    /// group or f pair would charge it. Where the products do not
    /// [sum runs](PlainProducts::sums_runs), a grouped cell takes the
    /// general leaf.
    #[inline(always)]
    fn two_sided<L: ChildLookup, R: ChildLookup>(
        &mut self,
        (eng, ctx): (&Engine, &CellCtx<'_>),
        (j, grid_pos): (usize, usize),
        (f_pairs, g_pairs): (&[ChildPair], &[ChildPair]),
        node_idx: &mut [u32],
        (left, right): (&L, &R),
        gate: &mut crate::limits::PollGate,
    ) -> Result<(), OperationError> {
        let mask = |side: &ChildPlan<'_>| if ctx.masked { side.reach.get(j).copied().unwrap_or(0) } else { 0 };
        let mut c = NxmCell {
            products: self.products,
            pairs: (f_pairs, g_pairs),
            node_idx: &*node_idx,
            sides: (*left, *right),
            masked: ctx.masked,
            lmask: (ctx.sides.left.live_cols, mask(&ctx.sides.left)),
            rmask: (ctx.sides.right.live_cols, mask(&ctx.sides.right)),
        };
        let (n1, n2) = (f_pairs.len(), g_pairs.len());
        let mut acc = (0.0, false);
        if n1 >= GROUPED_SUM_PAIRS
            && self.products.sums_runs()
            && let Some(g_runs) = ctx.right_cols.and_then(|cols| cols.runs(j))
        {
            debug_assert!(!left.passthrough() && !right.passthrough());
            if self.ordered_row != self.row {
                self.ordered.clear();
                eng.limits().reserve(&mut self.ordered, n1)?;
                self.ordered.extend_from_slice(f_pairs);
                order_by_left(&mut self.ordered);
                self.ordered_row = self.row;
            }
            debug_assert!(
                {
                    let mut want = f_pairs.to_vec();
                    order_by_left(&mut want);
                    want[..] == self.ordered[..]
                },
                "the ordered pairs are another row's than {}'s", self.row
            );
            c.pairs.0 = &self.ordered;
            let (mut at, mut paid) = (0, 0u64);
            while at < n1 {
                let limit = gate.due_in().saturating_sub(1).saturating_add(paid);
                let b = self.leaves.nxm_grouped(c, g_runs, (at, limit), acc);
                (at, acc) = (b.at, (b.sum, b.live));
                gate.add_short(b.taken - paid);
                paid = 0;
                if b.due != 0 {
                    gate.poll(b.due)?;
                    paid = b.due;
                }
            }
        } else {
            // `paid` counts the f pairs at the block's head that the poll
            // before it charged.
            let (mut start, mut paid) = (0, 0);
            loop {
                let due = gate.due_in();
                let end = if (((n1 - start - paid) * n2) as u64) < due {
                    n1
                } else {
                    start + paid + (due.saturating_sub(1) / n2 as u64) as usize
                };
                gate.add_short(((end - start - paid) * n2) as u64);
                if end > start {
                    acc = self.leaves.nxm_general(c, (start, end), acc);
                }
                if end == n1 {
                    break;
                }
                start = end;
                gate.poll(n2 as u64)?;
                paid = 1;
            }
        }
        if !acc.1 {
            return Ok(());
        }
        self.push(eng, node_idx, grid_pos, acc.0)
    }
}

/// What the N×M leaves read of a cell, passed by value so that a leaf
/// keeps it in registers.
#[derive(Clone, Copy)]
struct NxmCell<'c, L, R> {
    products: PlainProducts<'c>,
    pairs: (&'c [ChildPair], &'c [ChildPair]),
    node_idx: &'c [u32],
    sides: (L, R),
    masked: bool,
    /// Each side's live columns and its reach mask of the cell's column, 0
    /// where the level built no masks.
    lmask: (&'c [u128], u128),
    rmask: (&'c [u128], u128),
}

impl<'c, L: ChildLookup, R: ChildLookup> NxmCell<'c, L, R> {
    /// The cell read through its sides' [grid](ChildLookup::grid) lookups,
    /// for a cell neither of whose sides passes through.
    #[inline(always)]
    fn grid(self) -> NxmCell<'c, L::Grid, R::Grid> {
        let NxmCell { products, pairs, node_idx, sides: (left, right), masked, lmask, rmask } = self;
        let sides = (left.grid(), right.grid());
        NxmCell { products, pairs, node_idx, sides, masked, lmask, rmask }
    }
}

/// Where a block of a grouped N×M cell ([`nxm_grouped`]) stopped: the next
/// f pair, the candidates it walked, those of the group it stopped at (0
/// at the cell's end), and the cell's sum and whether a pair reached it.
struct NxmBlock {
    at: usize,
    taken: u64,
    due: u64,
    sum: f64,
    live: bool,
}

/// The grouped N×M walk of [`cell_two_sided`] from f pair `at`, group by
/// group, as long as the groups' candidates add up to at most `limit`,
/// the surviving right floats of each run of the column summed across the
/// group's rows and the sum's product with the run's left float added to
/// `acc`, where the products [sum runs](PlainProducts::sums_runs).
#[inline(always)]
fn nxm_grouped<L: ChildLookup, R: ChildLookup>(
    c: NxmCell<'_, L, R>,
    g_runs: &[u32],
    (at, limit): (usize, u64),
    acc: (f64, bool),
) -> NxmBlock {
    debug_assert!(!c.sides.0.passthrough() && !c.sides.1.passthrough() && c.products.sums_runs());
    let NxmCell { products, pairs: (f_pairs, g_pairs), node_idx, sides: (left, right), masked, lmask, rmask } = c.grid();
    let (n1, n2) = (f_pairs.len(), g_pairs.len());
    let (mut sum, mut live) = acc;
    let (mut p1_idx, mut taken, mut due) = (at, 0u64, 0u64);
    while p1_idx < n1 {
        let p1_left = f_pairs[p1_idx].left;
        let mut g1_end = p1_idx + 1;
        while g1_end < n1 && f_pairs[g1_end].left == p1_left {
            g1_end += 1;
        }
        let units = ((g1_end - p1_idx) * n2) as u64;
        if taken + units > limit {
            due = units;
            break;
        }
        taken += units;
        let g1 = &f_pairs[p1_idx..g1_end];
        p1_idx = g1_end;
        if masked && left.kills() && lmask.0[p1_left.raw() as usize] & lmask.1 == 0 {
            continue;
        }
        let cut = |p1: &ChildPair| masked && right.kills() && rmask.0[p1.right.raw() as usize] & rmask.1 == 0;
        let lrow = left.row(p1_left.0);
        if g1.len() <= GROUP_ROWS {
            // The f pairs that pass the right cull, and their right rows,
            // are the same for every run of the column: take them once.
            let mut rows = [right.row(g1[0].right.0); GROUP_ROWS];
            let mut nrows = 0;
            for p1 in g1.iter().filter(|p1| !cut(p1)) {
                rows[nrows] = right.row(p1.right.0);
                nrows += 1;
            }
            let rows = &rows[..nrows];
            if rows.is_empty() {
                continue;
            }
            let mut g2_start = 0;
            for &g2_end in g_runs {
                let g2 = &g_pairs[g2_start..g2_end as usize];
                g2_start = g2_end as usize;
                let lc = left.get_in_view(node_idx, lrow, g2[0].left.0);
                if left.kills() && lc == NO_PRODUCT {
                    continue;
                }
                let mut run = 0.0;
                for &rrow in rows {
                    sum_run(&products, (node_idx, right, rrow), g2, (&mut run, &mut live));
                }
                sum += products.run_left(lc) * run;
            }
            continue;
        }
        let mut g2_start = 0;
        for &g2_end in g_runs {
            let g2 = &g_pairs[g2_start..g2_end as usize];
            g2_start = g2_end as usize;
            let lc = left.get_in_view(node_idx, lrow, g2[0].left.0);
            if left.kills() && lc == NO_PRODUCT {
                continue;
            }
            let mut run = 0.0;
            for p1 in g1.iter().filter(|p1| !cut(p1)) {
                sum_run(&products, (node_idx, right, right.row(p1.right.0)), g2, (&mut run, &mut live));
            }
            sum += products.run_left(lc) * run;
        }
    }
    NxmBlock { at: p1_idx, taken, due, sum, live }
}

/// The longest group of f pairs sharing `.left` whose right rows
/// [`nxm_grouped`] takes once for all runs of the column; a longer group
/// takes them per run.
const GROUP_ROWS: usize = 8;

/// Add to `run` each live right float of row `rrow` at the columns of
/// `g2`, as the column holds it.
#[inline(always)]
fn sum_run<R: ChildLookup>(
    products: &PlainProducts<'_>,
    (node_idx, right, rrow): (&[u32], R, R::Row),
    g2: &[ChildPair],
    (run, live): (&mut f64, &mut bool),
) {
    for p2 in g2 {
        let rc = right.get_in_view(node_idx, rrow, p2.right.0);
        if right.kills() && rc == NO_PRODUCT {
            continue;
        }
        *run += products.right_float(rc);
        *live = true;
    }
}

/// The general N×M walk of [`cell_two_sided`] over the f pairs of `span`,
/// each surviving product added to `acc`.
#[inline(always)]
fn nxm_general<L: ChildLookup, R: ChildLookup>(
    c: NxmCell<'_, L, R>,
    span: (usize, usize),
    acc: (f64, bool),
) -> (f64, bool) {
    if !c.sides.0.passthrough() && !c.sides.1.passthrough() {
        return general_walk(c.grid(), span, acc);
    }
    general_walk(c, span, acc)
}

/// [`nxm_general`] through the lookups of `c`.
#[inline(always)]
fn general_walk<L: ChildLookup, R: ChildLookup>(
    c: NxmCell<'_, L, R>,
    (start, end): (usize, usize),
    acc: (f64, bool),
) -> (f64, bool) {
    let NxmCell { products, pairs: (f_pairs, g_pairs), node_idx, sides: (left, right), masked, lmask, rmask } = c;
    let (mut sum, mut live) = acc;
    for p1 in &f_pairs[start..end] {
        if masked && !left.passthrough() && left.kills() && lmask.0[p1.left.raw() as usize] & lmask.1 == 0 {
            continue;
        }
        if masked && !right.passthrough() && right.kills() && rmask.0[p1.right.raw() as usize] & rmask.1 == 0 {
            continue;
        }
        let (lrow, rrow) = (left.row(p1.left.0), right.row(p1.right.0));
        for p2 in g_pairs {
            let lc = left.get_in_view(node_idx, lrow, p2.left.0);
            if left.kills() && lc == NO_PRODUCT {
                continue;
            }
            let rc = right.get_in_view(node_idx, rrow, p2.right.0);
            if right.kills() && rc == NO_PRODUCT {
                continue;
            }
            sum += products.product(lc, rc);
            live = true;
        }
    }
    (sum, live)
}

/// What [`read_columns`] writes for a column without pairs: no pair side a
/// grid reads has bit 31 set.
const DEAD_COLUMN: u32 = u32::MAX;
const DEAD_PAIR: ChildPair = ChildPair {
    left: EncodedChildRef::from_raw(DEAD_COLUMN),
    right: EncodedChildRef::from_raw(DEAD_COLUMN),
};

/// Column `j`'s pairs: where `ONES`, its one pair off `ones`, the level's
/// columns as [`read_columns`] reads them, and none for a [`DEAD_COLUMN`];
/// else as [`column_pairs`] reads them.
#[inline(always)]
fn pairs_at<'a, const ONES: bool>(
    ones: &'a [ChildPair],
    ctx: &'a CellCtx<'_>,
    level: &'a TddLevel,
    j: usize,
    scratch: &'a mut Vec<ChildPair>,
) -> &'a [ChildPair] {
    if ONES {
        let q = &ones[j];
        return if q.left.0 == DEAD_COLUMN {
            &[]
        } else {
            std::slice::from_ref(q)
        };
    }
    column_pairs(ctx, level, j, scratch)
}

/// The level's columns as [`sum_row`] reads them: into `ones` each column's
/// one pair, [`DEAD_COLUMN`] on both sides for a column without pairs, where
/// no column has two pairs or more and the level has two columns or more
/// (empty otherwise); the pairs of all the columns; and one past the
/// greatest field of each side of a pair.
fn read_columns<'a>(
    eng: &Engine,
    rows: RowLoop<'_>,
    ones: &'a mut Vec<ChildPair>,
    scratch: &mut Vec<ChildPair>,
) -> Result<(&'a [ChildPair], usize, Sides<usize>), OperationError> {
    ones.clear();
    let width = rows.ctx.g_width;
    let mut one = width >= 2;
    if one {
        eng.limits().reserve(ones, width)?;
    }
    let (mut pairs, mut bound) = (0, Sides { left: 0, right: 0 });
    for j in 0..width {
        let g = column_pairs(rows.ctx, rows.g_level, j, scratch);
        pairs += g.len();
        for q in g {
            bound.left = bound.left.max(q.left.0 as usize + 1);
            bound.right = bound.right.max(q.right.0 as usize + 1);
        }
        if one {
            match g {
                [] => ones.push(DEAD_PAIR),
                &[q] => ones.push(q),
                _ => {
                    one = false;
                    ones.clear();
                }
            }
        }
    }
    Ok((&ones[..], pairs, bound))
}

/// A row reads its child rows as floats ([`ValueSide`]) where that reads at
/// most this many child cells for each pair it sums.
const VALUE_ROW_READS: usize = 2;

/// What [`ValueSide`] holds for a child row it has not read.
const NO_SLOT: u32 = u32::MAX;

/// The child columns a [`ValueSide`] read takes, in order, as the floats
/// `0..cols.len()` of its slot: those a wanted row class's columns name on
/// the side ([`Cuts`]), `class` naming the class; every column where
/// `cols` is empty.
#[derive(Clone, Copy)]
struct Cut<'u> {
    cols: &'u [u32],
    class: u32,
}

const WHOLE: Cut<'static> = Cut {
    cols: &[],
    class: NO_SLOT,
};

/// A child side's grid rows read as the floats [`sum_row`] multiplies, a
/// slot a row: one float for each column of the child's grid, and one
/// past them that a [`DEAD_COLUMN`] reads. A cell holding no node reads
/// -0.0, which adds nothing to a sum of nonnegative floats, and is marked
/// dead; no other float has its sign bit set, so the sign is the mark
/// ([`avx2_add_pairs`] reads it so), and every writer of `vals` keeps the
/// two together. Where the level's f pairs come back to child rows they have left
/// ([`value_rows`]), the rows read first keep a slot of their own for the
/// level, as many as it has room for; the last slots, one for each f pair
/// of a [`BLOCK`] or one, hold the other rows read last. A side that carries
/// the g pair's field through has no grid: one row, the value of each of
/// its fields, serves the whole level. A side whose rows are narrow against
/// the level's pairs also lays the rows of a block of [`LANES`] rows side by
/// side ([`lay`](Self::lay)).
struct ValueSide<'b> {
    /// The floats a row holds.
    n: usize,
    /// Whether every f pair reads the same row: the side carries the g
    /// pair's field.
    fixed: bool,
    /// The slots' floats and marks, `n + 1` a slot.
    vals: &'b mut [f64],
    dead: &'b mut [u8],
    /// Each slot's least nonzero float (infinite where none is or the
    /// read finds none, [`read`](Self::read)), its greatest, and one where
    /// a cell of it is dead.
    stats: &'b mut [f64],
    /// Each child row's kept slot, [`NO_SLOT`] where it has none, where
    /// the side keeps rows; empty where it keeps none.
    slot_of: &'b mut [u32],
    /// The floats of a whole row: past `n` where only [`Cut`]s read.
    row_n: usize,
    /// Whether a [`Cut`] reads the side: else every slot holds a whole row
    /// and `cut_of` is not read.
    cut: bool,
    /// Each slot's [`Cut`] class, [`NO_SLOT`] for a whole row, and room
    /// for a row's cells a cut reads.
    cut_of: &'b mut [u32],
    gathered: &'b mut [u32],
    /// The slots rows may keep, and those handed out.
    cap: u32,
    used: u32,
    /// The last slots (from `cap`): the rows they hold, [`NO_SLOT`] before
    /// the first, how many there are, those a row being summed reads, and
    /// the next to take.
    at: [u32; BLOCK],
    spares: usize,
    pinned: u8,
    next: usize,
    /// The rows of a block laid side by side, float `q` of lane `k` at
    /// `q * LANES + k`, and bit `k` of mark `q` set where that cell is
    /// dead; empty where the side lays none.
    lanes: &'b mut [f64],
    marks: &'b mut [u8],
}

/// The cells `cols` of child row `row` of `side` as [`ValueSide::read`]
/// reads a cut: the cells side by side in `gathered`, read as a whole
/// row's are, else off the row's `run` of its column's floats, or each off
/// its node in `cells` or the grid. Also whether one is dead, and the least
/// and greatest nonzero floats where `sum` is checked.
// Out of line so that the routes that read whole rows inline none of it.
#[inline(never)]
fn read_cut<const RIGHT: bool, C: ChildLookup, S: RowSum, I: Isa>(
    isa: I,
    (side, node_idx, row): (&C, &[u32], C::Row),
    cells: Option<&[u32]>,
    run: Option<(&[f64], f64)>,
    cols: &[u32],
    sum: &S,
    (vals, dead, gathered): (&mut [f64], &mut [u8], &mut [u32]),
) -> (u8, f64, f64) {
    if let (Some(c), None) = (cells, run) {
        for (g, &u) in gathered.iter_mut().zip(cols) {
            *g = c[u as usize];
        }
        if let Some(any) = isa.read_cells(gathered, sum.factors::<RIGHT>(), vals, dead) {
            let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
            if S::CHECKED {
                for &f in vals.iter() {
                    if f != 0.0 {
                        (lo, hi) = (lo.min(f), hi.max(f));
                    }
                }
            }
            return (any, lo, hi);
        }
    }
    let (mut any, mut lo, mut hi) = (0u8, f64::INFINITY, 0.0f64);
    if let Some((floats, by)) = run {
        for (v, &u) in vals.iter_mut().zip(cols) {
            *v = (floats[u as usize] * by).abs();
        }
        dead.fill(0);
    } else {
        for ((v, d), &u) in vals.iter_mut().zip(dead.iter_mut()).zip(cols) {
            let c = cells.map_or_else(|| side.get_in_view(node_idx, row, u), |c| c[u as usize]);
            let x = if side.kills() && c == NO_PRODUCT {
                None
            } else if RIGHT {
                sum.right_factor(c)
            } else {
                sum.left_factor(c)
            };
            *v = x.map_or(-0.0, f64::abs);
            *d = u8::from(x.is_none());
            any |= *d;
        }
    }
    if S::CHECKED {
        for &f in vals.iter() {
            if f != 0.0 {
                (lo, hi) = (lo.min(f), hi.max(f));
            }
        }
    }
    (any, lo, hi)
}

/// A child row as a [`ValueSide`] holds it: a float's sign bit is set
/// where its mark is.
#[derive(Clone, Copy)]
struct RowFloats<'r> {
    vals: &'r [f64],
    dead: &'r [u8],
    any_dead: bool,
    lo: f64,
    hi: f64,
}

impl<'b> ValueSide<'b> {
    fn new(
        (n, fixed, spares): (usize, bool, usize),
        (vals, dead): (&'b mut [f64], &'b mut [u8]),
        stats: &'b mut [f64],
        (slot_of, cut_of, gathered): (&'b mut [u32], &'b mut [u32], &'b mut [u32]),
        (lanes, marks): (&'b mut [f64], &'b mut [u8]),
    ) -> Self {
        let cap = (stats.len() / 3 - spares) as u32;
        ValueSide {
            n,
            fixed,
            vals,
            dead,
            stats,
            slot_of,
            row_n: n,
            cut: false,
            cut_of,
            gathered,
            cap,
            used: 0,
            at: [NO_SLOT; BLOCK],
            spares,
            pinned: 0,
            next: 0,
            lanes,
            marks,
        }
    }

    /// Whether the side lays rows side by side.
    #[inline(always)]
    fn lays(&self) -> bool {
        !self.marks.is_empty()
    }

    /// Lay the row slot `s` holds as lane `k`.
    #[inline(always)]
    fn lay(&mut self, s: usize, k: usize) {
        let w = self.n + 1;
        let (vals, dead) = (&self.vals[s * w..s * w + w], &self.dead[s * w..s * w + w]);
        let bit = 1u8 << k;
        for ((lane, mark), (&v, &d)) in self
            .lanes
            .as_chunks_mut::<LANES>()
            .0
            .iter_mut()
            .zip(self.marks.iter_mut())
            .zip(vals.iter().zip(dead))
        {
            lane[k] = v;
            *mark = (*mark & !bit) | (d << k);
        }
    }

    /// Read child rows `at`, the rows of a block's lanes, for
    /// [`lane_values`]: into one slot, returned, where the side keeps the
    /// same row for every lane, else each read and laid as its lane. Also
    /// each lane's least and greatest nonzero floats, read where `sum` is
    /// checked, and whether a cell of its row is dead.
    #[inline(always)]
    fn read_lanes<const RIGHT: bool, C: ChildLookup, S: RowSum, I: Isa>(
        &mut self,
        isa: I,
        side: &C,
        node_idx: &[u32],
        at: &[u32],
        lay: bool,
        sum: &S,
    ) -> (usize, [(f64, f64, bool); LANES]) {
        let mut found = [(f64::INFINITY, 0.0, false); LANES];
        let mut s = 0;
        for (k, &a) in at.iter().enumerate() {
            if k == 0 || lay {
                self.unpin();
                s = self.read::<RIGHT, _, _, _>(isa, side, node_idx, a, WHOLE, sum);
                let r = self.row(s);
                found[k] = (r.lo, r.hi, r.any_dead);
                if lay {
                    self.lay(s, k);
                }
            } else {
                found[k] = found[0];
            }
        }
        (s, found)
    }

    /// Whether row `at` has a kept slot or would get one.
    #[inline(always)]
    fn kept(&self, at: u32) -> bool {
        !self.slot_of.is_empty() && (self.used < self.cap || self.slot_of[at as usize] != NO_SLOT)
    }

    /// The last slot holding row `at` read for `cut`, if one does: the first
    /// holding `at`, as [`read`](Self::read) reads a row read for another
    /// class into the slot that held it.
    #[inline(always)]
    fn spare(&self, at: u32, cut: Cut<'_>) -> Option<usize> {
        let k = self.at[..self.spares].iter().position(|&x| x == at)?;
        (!self.cut || self.cut_of[self.cap as usize + k] == cut.class).then_some(k)
    }

    /// The cells a read of child row `at` reads, counted where it reads a
    /// row it may have to read again: none where the side holds the row or
    /// keeps it.
    #[inline(always)]
    fn cost(&self, at: u32) -> usize {
        let at = if self.fixed { 0 } else { at };
        if self.kept(at) || self.spare(at, WHOLE).is_some() {
            0
        } else {
            self.n
        }
    }

    /// Free the last slots for the next row's reads.
    #[inline(always)]
    fn unpin(&mut self) {
        self.pinned = 0;
    }

    /// The slot of child row `at` of `side` as `cut` reads it, read first
    /// where the side does not hold it so, each cell as `sum`'s factor on
    /// the `RIGHT` side reads its node. A cell the factor names no float for is marked dead:
    /// no pair reads it. Where `sum` is checked, also the row's least and
    /// greatest nonzero floats, which only a checked sum reads
    /// ([`rows_exact`]). A row read into a last slot holds it until
    /// [`unpin`](Self::unpin); at most `spares` rows are read between.
    // Out of line without optimisation, as `PlainSink::push_bits`.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn read<const RIGHT: bool, C: ChildLookup, S: RowSum, I: Isa>(
        &mut self,
        isa: I,
        side: &C,
        node_idx: &[u32],
        at: u32,
        cut: Cut<'_>,
        sum: &S,
    ) -> usize {
        let stats = S::CHECKED;
        let at = if self.fixed { 0 } else { at };
        let s = if self.kept(at) {
            let s = self.slot_of[at as usize];
            if s != NO_SLOT && (!self.cut || self.cut_of[s as usize] == cut.class) {
                return s as usize;
            }
            if s != NO_SLOT {
                s as usize
            } else {
                let s = self.used;
                self.used += 1;
                self.slot_of[at as usize] = s;
                s as usize
            }
        } else {
            if let Some(k) = self.spare(at, cut) {
                self.pinned |= 1 << k;
                return self.cap as usize + k;
            }
            let k = match self.at[..self.spares].iter().position(|&x| x == at) {
                Some(k) if self.pinned & (1 << k) == 0 => k,
                _ => {
                    let mut k = self.next;
                    while self.pinned & (1 << k) != 0 {
                        k = (k + 1) % self.spares;
                    }
                    self.next = (k + 1) % self.spares;
                    k
                }
            };
            self.pinned |= 1 << k;
            self.at[k] = at;
            self.cap as usize + k
        };
        if self.cut {
            self.cut_of[s] = cut.class;
        }
        let (n, w) = (self.n, self.n + 1);
        let (vals, dead) = (
            &mut self.vals[s * w..s * w + w],
            &mut self.dead[s * w..s * w + w],
        );
        let row = side.row(at);
        let (mut any, mut lo, mut hi) = (0u8, f64::INFINITY, 0.0f64);
        // A row whose cells name the values of a run of the column reads
        // the run in place of each cell: the same floats, none dead.
        let rn = self.row_n;
        let run = side.run(node_idx, row, rn).and_then(|first| {
            if RIGHT {
                sum.right_run(first, rn)
            } else {
                sum.left_run(first, rn)
            }
        });
        note_row_read(run.is_some());
        let cells = if run.is_none() { side.cells(node_idx, row, rn) } else { None };
        let factors = sum.factors::<RIGHT>();
        if !cut.cols.is_empty() {
            let m = cut.cols.len();
            let bufs = (&mut vals[..m], &mut dead[..m], &mut self.gathered[..m]);
            (any, lo, hi) = read_cut::<RIGHT, _, _, _>(isa, (side, node_idx, row), cells, run, cut.cols, sum, bufs);
        } else if let Some(read) = cells.and_then(|c| isa.read_cells(c, factors, &mut vals[..n], &mut dead[..n])) {
            any = read;
            if stats {
                for &f in &vals[..n] {
                    if f != 0.0 {
                        (lo, hi) = (lo.min(f), hi.max(f));
                    }
                }
            }
        } else if let Some((floats, by)) = run {
            // A plain column holds no float with its sign bit set
            // (`Offsets::neg`).
            debug_assert!(floats.iter().all(|f| f.is_sign_positive()), "a factor's sign bit set");
            for (v, &x) in vals[..n].iter_mut().zip(floats) {
                *v = (x * by).abs();
            }
            dead[..n].fill(0);
            if stats {
                for &f in &vals[..n] {
                    if f != 0.0 {
                        (lo, hi) = (lo.min(f), hi.max(f));
                    }
                }
            }
        } else {
            for (q, (v, d)) in vals[..n].iter_mut().zip(&mut dead[..n]).enumerate() {
                let c = side.get_in_view(node_idx, row, q as u32);
                let x = if side.kills() && c == NO_PRODUCT {
                    None
                } else if RIGHT {
                    sum.right_factor(c)
                } else {
                    sum.left_factor(c)
                };
                debug_assert!(x.is_none_or(f64::is_sign_positive), "a factor's sign bit set");
                let f = x.map_or(-0.0, f64::abs);
                *v = f;
                *d = u8::from(x.is_none());
                any |= *d;
                if stats && f != 0.0 {
                    (lo, hi) = (lo.min(f), hi.max(f));
                }
            }
        }
        (vals[n], dead[n]) = (-0.0, 1);
        self.stats[3 * s..3 * s + 3].copy_from_slice(&[lo, hi, f64::from(any)]);
        s
    }

    /// The row slot `s` holds.
    #[inline(always)]
    fn row(&self, s: usize) -> RowFloats<'_> {
        let w = self.n + 1;
        let st = &self.stats[3 * s..3 * s + 3];
        RowFloats {
            vals: &self.vals[s * w..s * w + w],
            dead: &self.dead[s * w..s * w + w],
            any_dead: st[2] != 0.0,
            lo: st[0],
            hi: st[1],
        }
    }
}

avx2_fn! {
    /// [`Isa::read_cells`] four cells at a time, gathering the floats of the
    /// live ones. `f.vals` holds at most `i32::MAX` floats, so a cell at or
    /// past its length, [`NO_PRODUCT`] among them, is dead whether the side
    /// kills or not.
    #[inline]
    fn avx2_read_cells(_: Avx2, cells: &[u32], f: Factors<'_>, vals: &mut [f64], dead: &mut [u8]) -> u8 {
        use core::arch::x86_64::*;
        let n = cells.len();
        assert!(vals.len() >= n && dead.len() >= n && f.vals.len() <= i32::MAX as usize);
        let flip = _mm_set1_epi32(i32::MIN);
        let len = _mm_set1_epi32((f.vals.len() as u32 ^ 0x8000_0000) as i32);
        let inline = _mm_set1_epi32(f.inline as i32);
        let by = _mm256_set1_pd(f.by);
        let neg0 = _mm256_set1_pd(-0.0);
        let mut any = 0u32;
        let mut q = 0;
        while q + 4 <= n {
            // Safety: `q + 4 <= n`.
            let c = unsafe { _mm_loadu_si128(cells.as_ptr().add(q).cast()) };
            let live = _mm_and_si128(
                _mm_cmpgt_epi32(len, _mm_xor_si128(c, flip)),
                _mm_cmpeq_epi32(_mm_and_si128(c, inline), _mm_setzero_si128()),
            );
            let mask = _mm256_castsi256_pd(_mm256_cvtepi32_epi64(live));
            // Safety: the gather reads only the live lanes, each below
            // `f.vals.len()`.
            let x = unsafe { _mm256_mask_i32gather_pd::<8>(neg0, f.vals.as_ptr(), c, mask) };
            let x = _mm256_blendv_pd(neg0, _mm256_andnot_pd(neg0, _mm256_mul_pd(x, by)), mask);
            let d = SPREAD[(!_mm256_movemask_pd(mask) & 15) as usize];
            // Safety: `q + 4 <= n <= vals.len(), dead.len()`.
            unsafe {
                _mm256_storeu_pd(vals.as_mut_ptr().add(q), x);
                dead.as_mut_ptr().add(q).cast::<u32>().write_unaligned(d);
            }
            any |= d;
            q += 4;
        }
        for ((&c, v), d) in cells[q..].iter().zip(&mut vals[q..n]).zip(&mut dead[q..n]) {
            let x = f.get(c);
            debug_assert!(x.is_none_or(f64::is_sign_positive), "a factor's sign bit set");
            *v = x.map_or(-0.0, f64::abs);
            *d = u8::from(x.is_none());
            any |= u32::from(*d);
        }
        u8::from(any != 0)
    }
}

/// Whether every product of a float of row `l` and a float of row `r` is
/// its float, as `S` tests a product: the least and the greatest are,
/// and a product's rounding keeps the order of the products. Rows of
/// nonnegative floats.
#[inline(always)]
fn rows_exact<S: RowSum>(l: RowFloats<'_>, r: RowFloats<'_>) -> bool {
    spans_exact::<S>((l.lo, l.hi), (r.lo, r.hi))
}

/// [`rows_exact`] for rows whose least and greatest nonzero floats are
/// `l` and `r`.
#[inline(always)]
fn spans_exact<S: RowSum>(l: (f64, f64), r: (f64, f64)) -> bool {
    !S::CHECKED
        || l.0 == f64::INFINITY
        || r.0 == f64::INFINITY
        || (S::times(l.0, r.0).1 && S::times(l.1, r.1).1)
}

/// A row sum's flag: a pair of the cell lives.
const LIVE: u8 = 1;
/// A row sum's flag: a product of the cell is not its float.
const INEXACT: u8 = 2;

/// [`sum_row`]'s child rows read as floats, a row's sums against one-pair
/// columns with their flags ([`LIVE`], [`INEXACT`]), and the sums of rows
/// a block of rows summed ahead of their turn.
struct ValueRows<'b> {
    left: ValueSide<'b>,
    right: ValueSide<'b>,
    sums: &'b mut [f64],
    flags: &'b mut [u8],
    ahead: Ahead<'b>,
    gather: Gather<'b>,
}

/// The f pairs of a row against one-pair columns [`ones_row_values`] adds
/// at a time, loading and storing each column's sum once for them.
const BLOCK: usize = 4;

/// The column pairs a level has where [`sum_row`] sums blocks of f pairs
/// or of rows.
const BLOCK_MIN_PAIRS: usize = 256;

/// The rows of one f pair [`sum_row`] sums at a time ([`block_rows`]),
/// walking each column's pairs once for all of them, and the fewest it
/// sums so.
const LANES: usize = 8;
const LANES_MIN: usize = 4;

/// The pairs a level's columns hold on average where [`sum_row`] sums
/// blocks of rows: fewer, and a cell's own work outweighs its pairs'.
/// [`WORD_LANE_COLUMN_PAIRS`] on a level of [`RowSum::WORDS`].
const LANE_COLUMN_PAIRS: usize = 8;
const WORD_LANE_COLUMN_PAIRS: usize = 4;

/// The share of the level's column pairs up to which a side's rows are
/// narrow enough to lay side by side ([`ValueSide::lay`]): its floats at
/// most the pairs over this.
const LANE_ROW_SHARE: usize = 6;

/// The bytes a level's blocks of rows may take: the sums held ahead,
/// each side's rows laid side by side, and a [`Gather`].
const LANE_MAX_BYTES: usize = 64 << 20;

/// The floats of a side's rows from which a level's blocks of rows read
/// that side's row gathered ([`Gather`]): about what a core's second-level
/// cache holds, past which reading a float of the row a pair is a miss.
const GATHER_MIN_FLOATS: usize = 1 << 15;

/// The row every row of a block reads on a side that does not lay its
/// rows, gathered in the order a block's walk of the level's column pairs
/// reads it: pair `w` of the walk reads float `w`, so a wide row is read
/// in order rather than at each pair's field. Gathered for the second
/// block in a row that reads the same row, and kept while blocks read it.
struct Gather<'b> {
    /// Each column pair's float and dead mark, empty on a level that
    /// gathers no row.
    vals: &'b mut [f64],
    dead: &'b mut [u8],
    /// The side gathered: the right one where true.
    right: bool,
    /// The row gathered, and the row the last block read on that side.
    held: Option<u32>,
    last: Option<u32>,
}

impl Gather<'_> {
    /// Row `at` of `row`'s floats on side `right` gathered, where the
    /// level gathers that side and the last block read the same row;
    /// `None` otherwise. The level's columns are walked as
    /// [`lane_values`] walks them.
    #[inline(always)]
    fn rows(
        &mut self,
        right: bool,
        at: u32,
        row: RowFloats<'_>,
        ctx: &CellCtx<'_>,
        level: &TddLevel,
        scratch: &mut Vec<ChildPair>,
    ) -> Option<Gathered<'_>> {
        if self.vals.is_empty() || self.right != right {
            return None;
        }
        if self.held != Some(at) {
            if self.last != Some(at) {
                self.last = Some(at);
                return None;
            }
            self.gather(right, row, ctx, level, scratch);
            self.held = Some(at);
        }
        Some(Gathered {
            vals: self.vals,
            dead: self.dead,
        })
    }

    /// Gather `row` on side `right` along the level's column pairs.
    #[inline(never)]
    fn gather(
        &mut self,
        right: bool,
        row: RowFloats<'_>,
        ctx: &CellCtx<'_>,
        level: &TddLevel,
        scratch: &mut Vec<ChildPair>,
    ) {
        let mut w = 0;
        for j in 0..ctx.g_width {
            for q in column_pairs(ctx, level, j, scratch) {
                let i = if right { q.right.0 } else { q.left.0 } as usize;
                (self.vals[w], self.dead[w]) = (row.vals[i], row.dead[i]);
                w += 1;
            }
        }
        debug_assert_eq!(
            w,
            self.vals.len(),
            "a gather holds a float for each column pair"
        );
    }
}

/// The cell sums and flags of the rows after the first of a block of
/// rows, a row's width each, empty on a level that sums no such blocks:
/// rows `rows`, of which the first `got` have been appended, `held` in all.
struct Ahead<'b> {
    sums: &'b mut [f64],
    flags: &'b mut [u8],
    rows: [(usize, ChildPair); LANES - 1],
    got: usize,
    held: usize,
}

impl Ahead<'_> {
    /// Where the sums of row `i` of f pair `p` are held, as the next held
    /// row; none held after it otherwise.
    #[inline(always)]
    fn take(&mut self, i: usize, p: ChildPair) -> Option<usize> {
        if self.got < self.held && self.rows[self.got] == (i, p) {
            self.got += 1;
            return Some(self.got - 1);
        }
        (self.got, self.held) = (0, 0);
        None
    }
}

/// How a level's f pairs read one child side's rows, in the order the row
/// loop reaches them: one past the greatest row, the reads of a side
/// holding one row (each change of row), and the rows read.
#[derive(Clone, Copy, Default)]
struct SideReads {
    rows: usize,
    changes: usize,
    distinct: usize,
}

/// The rows a level keeps may take this many bytes or its output grid's,
/// whichever is larger, within a quarter of the memory headroom.
const KEEP_MIN_BYTES: usize = 64 << 20;

/// The floats a row of a child side holds, where the side's pair fields
/// `bound` allows value rows: a grid side's columns, where every field
/// names one of them, and the fields of a side carrying the g pair's field,
/// where reading them reads at most [`VALUE_ROW_READS`] times the level's
/// `pairs`. Also whether every f pair reads the same row.
fn row_width(
    side: &ChildPlan<'_>,
    passthrough: bool,
    bound: usize,
    pairs: usize,
) -> Option<(usize, bool)> {
    let n = side.stride as usize;
    match side.plan.carrier {
        None if !passthrough && n > 0 && bound <= n => Some((n, false)),
        Some(Carrier::G) if passthrough && bound <= pairs.saturating_mul(VALUE_ROW_READS) => {
            Some((bound.max(1), true))
        }
        _ => None,
    }
}

/// The level's [`ValueRows`], where each child side's pair fields allow
/// them ([`row_width`]), with sums for `ones` columns and `pairs` column
/// pairs in all, and blocks of rows on a level of `lane_pairs` column pairs
/// a column. A side read from its grid keeps the rows it reads where
/// its f pairs read each of its rows twice or more on average, coming back
/// to it after leaving it: as many as fit [`KEEP_MIN_BYTES`] or the output
/// grid's bytes, the left side first.
fn value_rows<'b, L: ChildLookup, R: ChildLookup>(
    eng: &Engine,
    rows: RowLoop<'_>,
    (left, right): (&L, &R),
    (bound, ones, pairs, lane_pairs): (Sides<usize>, usize, usize, usize),
    (floats, flags, slots): (&'b mut Vec<f64>, &'b mut Vec<u8>, &'b mut Vec<u32>),
    scratch: &mut Vec<ChildPair>,
) -> Result<Option<(ValueRows<'b>, Option<Cuts>)>, OperationError> {
    let sides = &rows.ctx.sides;
    let (Some((lw, lfixed)), Some((rw, rfixed))) = (
        row_width(&sides.left, left.passthrough(), bound.left, pairs),
        row_width(&sides.right, right.passthrough(), bound.right, pairs),
    ) else {
        return Ok(None);
    };
    let cuts = match rows.ctx.wanted {
        Some(wanted) => Some(Cuts::of(eng, rows, wanted, (lw, rw), scratch)?),
        None => None,
    };
    // A slot holds the widest a side's reads are: where every class cuts
    // the side, the widest cut, and no row reads it whole.
    let (sl, sr) = cuts.as_ref().map_or((lw, rw), |c| c.widths((lw, rw)));
    let lim = eng.limits();
    let (reads, f_pairs) = side_reads(
        lim,
        rows,
        Sides {
            left: !lfixed,
            right: !rfixed,
        },
        slots,
        scratch,
    )?;
    let grid = rows
        .f_width
        .saturating_mul(rows.ctx.g_width)
        .saturating_mul(4);
    let mut room = KEEP_MIN_BYTES
        .max(grid)
        .min((lim.headroom() / 4) as usize);
    // The rows a side keeps, out of the room left: a kept row costs its
    // floats, marks and statistics, and the side a slot index a row.
    let mut keep = |r: SideReads, n: usize, fixed: bool| {
        let pays = !fixed
            && ((r.changes >= 2 * r.distinct
                && r.distinct * n
                    <= f_pairs
                        .saturating_mul(pairs)
                        .saturating_mul(VALUE_ROW_READS))
                || (eager() && r.changes > r.distinct));
        let kept = if pays && 4 * r.rows < room {
            r.distinct.min((room - 4 * r.rows) / (9 * n + 33))
        } else {
            0
        };
        if kept > 0 {
            room -= 4 * r.rows + kept * (9 * n + 33);
        }
        kept
    };
    let (kl, kr) = (keep(reads.left, sl, lfixed), keep(reads.right, sr, rfixed));
    // A level of wide enough rows sums a block of f pairs at a time, a
    // side holding a row for each. A level of rows of one f pair whose
    // columns hold enough pairs sums a block of rows at a time: a side
    // whose rows are narrow against the level's pairs lays the block's
    // rows side by side, the narrower side first, and the level holds the
    // sums of the block's rows after the first, all within
    // [`LANE_MAX_BYTES`].
    let width = rows.ctx.g_width;
    let spares = if pairs >= BLOCK_MIN_PAIRS || eager() {
        BLOCK
    } else {
        1
    };
    let ahead_bytes = 9 * (LANES - 1) * width;
    let blocks = spares == BLOCK
        && rows.f_width >= 2
        && width > 0
        && (pairs >= lane_pairs * width || eager())
        && ahead_bytes <= LANE_MAX_BYTES;
    let mut budget = if blocks {
        LANE_MAX_BYTES - ahead_bytes
    } else {
        0
    };
    let mut lays = |n: usize, fixed: bool| {
        let bytes = (n + 1) * (8 * LANES + 1);
        let on =
            !fixed && (n.saturating_mul(LANE_ROW_SHARE) <= pairs || eager()) && bytes <= budget;
        if on {
            budget -= bytes;
        }
        on
    };
    let (ll, rl) = if sl <= sr {
        let l = lays(sl, lfixed);
        (l, lays(sr, rfixed))
    } else {
        let r = lays(sr, rfixed);
        (lays(sl, lfixed), r)
    };
    // A side that does not lay its rows, where the other does, reads the
    // same row for every row of a block: a wide one is gathered.
    let shared = match (ll, rl) {
        (true, false) => Some((true, sr)),
        (false, true) => Some((false, sl)),
        _ => None,
    };
    let (gright, gw) = match shared {
        Some((right, n)) if (n >= GATHER_MIN_FLOATS || eager()) && 9 * pairs <= budget => {
            (right, pairs)
        }
        _ => (false, 0),
    };
    let aw = if ll || rl { (LANES - 1) * width } else { 0 };
    let (ml, mr) = (if ll { sl + 1 } else { 0 }, if rl { sr + 1 } else { 0 });
    let (ls, rs) = (kl + spares, kr + spares);
    let (wl, wr) = ((sl + 1) * ls, (sr + 1) * rs);
    let nf = wl + 3 * ls + wr + 3 * rs + ones + aw + LANES * (ml + mr) + gw;
    lim.try_resize(floats, nf, 0.0)?;
    let nd = wl + wr + ones + aw + ml + mr + gw;
    lim.try_resize(flags, nd, 0)?;
    let (nl, nr) = (
        if kl > 0 { reads.left.rows } else { 0 },
        if kr > 0 { reads.right.rows } else { 0 },
    );
    let ns = nl + nr + ls + rs + sl + sr;
    slots.clear();
    lim.try_resize(slots, ns, NO_SLOT)?;
    let (lv, rest) = floats.split_at_mut(wl);
    let (lst, rest) = rest.split_at_mut(3 * ls);
    let (rv, rest) = rest.split_at_mut(wr);
    let (rst, rest) = rest.split_at_mut(3 * rs);
    let (sums, rest) = rest.split_at_mut(ones);
    let (ahead_sums, rest) = rest.split_at_mut(aw);
    let (llanes, rest) = rest.split_at_mut(LANES * ml);
    let (rlanes, gvals) = rest.split_at_mut(LANES * mr);
    let (ld, rest) = flags.split_at_mut(wl);
    let (rd, rest) = rest.split_at_mut(wr);
    let (flags, rest) = rest.split_at_mut(ones);
    let (ahead_flags, rest) = rest.split_at_mut(aw);
    let (lmarks, rest) = rest.split_at_mut(ml);
    let (rmarks, gdead) = rest.split_at_mut(mr);
    let (lmap, rest) = slots.split_at_mut(nl);
    let (rmap, rest) = rest.split_at_mut(nr);
    let (lcut, rest) = rest.split_at_mut(ls);
    let (rcut, rest) = rest.split_at_mut(rs);
    let (lgot, rgot) = rest.split_at_mut(sl);
    let mut left = ValueSide::new((sl, lfixed, spares), (lv, ld), lst, (lmap, lcut, lgot), (llanes, lmarks));
    let mut right = ValueSide::new((sr, rfixed, spares), (rv, rd), rst, (rmap, rcut, rgot), (rlanes, rmarks));
    (left.row_n, right.row_n) = (lw, rw);
    (left.cut, right.cut) = (cuts.is_some(), cuts.is_some());
    let ahead = Ahead {
        sums: ahead_sums,
        flags: ahead_flags,
        rows: [(0, DEAD_PAIR); LANES - 1],
        got: 0,
        held: 0,
    };
    let gather = Gather {
        vals: gvals,
        dead: gdead,
        right: gright,
        held: None,
        last: None,
    };
    Ok(Some((
        ValueRows {
            left,
            right,
            sums,
            flags,
            ahead,
            gather,
        },
        cuts,
    )))
}

/// Each child side's [`SideReads`] over the level's f pairs, its rows
/// counted where it `may` keep them, and the f pairs. `slots` is scratch.
fn side_reads(
    lim: &crate::limits::Limits,
    rows: RowLoop<'_>,
    may: Sides<bool>,
    slots: &mut Vec<u32>,
    scratch: &mut Vec<ChildPair>,
) -> Result<(Sides<SideReads>, usize), OperationError> {
    let mut reads = Sides {
        left: SideReads::default(),
        right: SideReads::default(),
    };
    let (mut last, mut f_pairs) = ((NO_SLOT, NO_SLOT), 0);
    each_f_pair(rows, scratch, |p| {
        let (a, b) = (p.left.0, p.right.0);
        reads.left.changes += usize::from(a != last.0);
        reads.right.changes += usize::from(b != last.1);
        reads.left.rows = reads.left.rows.max(a as usize + 1);
        reads.right.rows = reads.right.rows.max(b as usize + 1);
        last = (a, b);
        f_pairs += 1;
    });
    // The rows read, counted where a side changes rows often enough to
    // keep them.
    let count = |r: &SideReads| r.changes >= 4 || (eager() && r.changes >= 2);
    let (cl, cr) = (
        may.left && count(&reads.left),
        may.right && count(&reads.right),
    );
    if cl || cr {
        let (nl, nr) = (
            if cl { reads.left.rows } else { 0 },
            if cr { reads.right.rows } else { 0 },
        );
        slots.clear();
        lim.try_resize(slots, nl + nr, 0)?;
        let (ml, mr) = slots.split_at_mut(nl);
        each_f_pair(rows, scratch, |p| {
            if cl {
                let m = &mut ml[p.left.0 as usize];
                reads.left.distinct += usize::from(*m == 0);
                *m = 1;
            }
            if cr {
                let m = &mut mr[p.right.0 as usize];
                reads.right.distinct += usize::from(*m == 0);
                *m = 1;
            }
        });
    }
    for (c, r) in [(cl, &mut reads.left), (cr, &mut reads.right)] {
        if !c {
            r.distinct = r.changes;
        }
    }
    Ok((reads, f_pairs))
}

/// `each` on the pairs of the level's f rows in order, as the rows'
/// [`pairs_view_decoded`](TddLevel::pairs_view_decoded) gives them, read
/// with one cursor along an implicit level, which a read by index finds
/// each node's first pair for afresh. Pairs are decoded only where a child
/// is marginal.
fn each_f_pair(rows: RowLoop<'_>, scratch: &mut Vec<ChildPair>, mut each: impl FnMut(ChildPair)) {
    let (lview, rview) = (
        rows.ctx.sides.left.plan.view,
        rows.ctx.sides.right.plan.view,
    );
    let mut cursor = None;
    if !lview.is_marginal() && !rview.is_marginal() {
        for i in 0..rows.f_width {
            rows.f_level
                .pairs_read_next(&mut cursor, i, scratch)
                .iter()
                .for_each(|&p| each(p));
        }
    } else {
        for i in 0..rows.f_width {
            for &p in rows.f_level.pairs_read_next(&mut cursor, i, scratch) {
                each(crate::diagram::decoded(p, lview, rview));
            }
        }
    }
}

/// How [`sum_row`] forms a cell's products and appends its sum, and the
/// sink the row loop's own cells go to.
trait RowSum {
    /// Whether a product's float can differ from the product, so that a
    /// cell holding such a product is summed through [`cells`](Self::cells)
    /// instead.
    const CHECKED: bool;
    /// Whether the level's rows are wide enough to take [`Isa::word_row`]
    /// and blocks of rows from [`WORD_LANE_COLUMN_PAIRS`] pairs a column.
    const WORDS: bool;
    /// The sink of the cells the row loop walks itself.
    type Cells: PairSink;
    fn cells(&mut self) -> &mut Self::Cells;
    /// The product of the values `lc` and `rc` name, and whether the float
    /// is that product.
    fn product(&self, lc: u32, rc: u32) -> (f64, bool);
    /// The left factor of [`product`](Self::product) for `lc`, `None`
    /// where `lc` names no value: `product(lc, rc)` is
    /// `times(left_factor(lc), right_factor(rc))`.
    fn left_factor(&self, lc: u32) -> Option<f64>;
    /// The right factor of [`product`](Self::product) for `rc`.
    fn right_factor(&self, rc: u32) -> Option<f64>;
    /// The floats the left values `first`, `first + 1`, ... name, `n` of
    /// them, and the float [`left_factor`](Self::left_factor) reads each
    /// times, where each names a value.
    fn left_run(&self, first: u32, n: usize) -> Option<(&[f64], f64)>;
    /// [`left_run`](Self::left_run) on the right side.
    fn right_run(&self, first: u32, n: usize) -> Option<(&[f64], f64)>;
    /// [`left_factor`](Self::left_factor) or, `RIGHT`, the right one, as
    /// data.
    fn factors<const RIGHT: bool>(&self) -> Factors<'_>;
    /// The product of two factors, and whether the float is that product.
    fn times(a: f64, b: f64) -> (f64, bool);
    /// Append the cells `x` of a run of up to [`HELD_COLUMNS`] columns
    /// `cols` whose bit `x` of `live` is set, each its sum `sums[x]` of
    /// products each its float, in column order, the slot of the cell at
    /// column `cols.col(x)` written at `row_base` plus that column: as many
    /// cells as bits set, checked against the slot limit and given room as
    /// appending them one at a time does.
    fn push_bits<'c, C: Columns<'c>>(
        &mut self,
        eng: &Engine,
        node_idx: &mut [u32],
        at: (usize, C),
        sums: &[f64],
        live: u64,
    ) -> Result<(), OperationError>;
}

/// The columns of a row whose float sums [`sum_row`] holds before it
/// appends them ([`RowSum::push_bits`]): a word of live bits.
const HELD_COLUMNS: usize = 64;

/// The row width from which a level's rows are [`RowSum::WORDS`].
const EACH_COLUMNS: usize = 8;

impl<'a, const W: bool> RowSum for PlainSink<'a, W> {
    const CHECKED: bool = false;
    const WORDS: bool = W;
    type Cells = PlainSink<'a, W>;

    #[inline(always)]
    fn cells(&mut self) -> &mut PlainSink<'a, W> {
        self
    }

    #[inline(always)]
    fn product(&self, lc: u32, rc: u32) -> (f64, bool) {
        (self.products.product(lc, rc), true)
    }

    #[inline(always)]
    fn left_factor(&self, lc: u32) -> Option<f64> {
        self.products.left_factor(lc)
    }

    #[inline(always)]
    fn right_factor(&self, rc: u32) -> Option<f64> {
        self.products.right_factor(rc)
    }

    #[inline(always)]
    fn left_run(&self, first: u32, n: usize) -> Option<(&[f64], f64)> {
        self.products.left_run(first, n)
    }

    #[inline(always)]
    fn right_run(&self, first: u32, n: usize) -> Option<(&[f64], f64)> {
        self.products.right_run(first, n)
    }

    #[inline(always)]
    fn factors<const RIGHT: bool>(&self) -> Factors<'_> {
        self.products.factors::<RIGHT>()
    }

    #[inline(always)]
    fn times(a: f64, b: f64) -> (f64, bool) {
        (a * b, true)
    }

    /// The run's cells checked against the slot limit and reserved for at
    /// once, then written in one pass. A cell appended alone, between two
    /// sums, reloads the column's length from memory and waits for its own
    /// sum first, so the cells of a row run one after another.
    // Out of line without optimisation: unoptimised code gives each inlined
    // copy's locals stack slots of their own, and the level loops inline
    // enough copies of this one to overflow a test thread's stack.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn push_bits<'c, C: Columns<'c>>(
        &mut self,
        eng: &Engine,
        node_idx: &mut [u32],
        (row_base, cols): (usize, C),
        sums: &[f64],
        mut live: u64,
    ) -> Result<(), OperationError> {
        let n = live.count_ones() as usize;
        if n == 0 {
            return Ok(());
        }
        let lim = eng.limits();
        let start = self.out.len();
        // A cell's slot is its position, so the last one bounds the others.
        let last = lim.next_slot(start + n - 1)?;
        // Checked here so the call is made only to grow the column.
        if self.out.capacity() - start < n {
            lim.reserve_as_pushed(self.out, n)?;
        }
        let cells = &mut self.out.spare_capacity_mut()[..n];
        let mut slot = last + 1 - n as u32;
        if live.wrapping_add(1) & live == 0 {
            for (cell, &v) in cells.iter_mut().zip(&sums[..n]) {
                cell.write(v);
            }
            if C::RUN {
                let at = row_base + cols.col(0);
                for (s, i) in node_idx[at..at + n].iter_mut().zip(slot..) {
                    *s = i;
                }
            } else {
                for x in 0..n {
                    node_idx[row_base + cols.col(x)] = slot + x as u32;
                }
            }
            // Safety: the `n` cells past the length were written above.
            unsafe { self.out.set_len(start + n) };
            return Ok(());
        }
        for cell in cells {
            let x = live.trailing_zeros() as usize;
            cell.write(sums[x]);
            node_idx[row_base + cols.col(x)] = slot;
            slot += 1;
            live &= live - 1;
        }
        // Safety: the `n` cells past the length were written above.
        unsafe { self.out.set_len(start + n) };
        Ok(())
    }
}

/// The sums of a scaled-float level whose child columns read as floats
/// under one scale each ([`plain_floats`]) but whose products a float may
/// not hold ([`CheckedProducts`]): a cell whose every product is its float
/// and whose sum stays finite is summed in floats, the value
/// [`FloatFold::fold`] gives it; any other cell is collected and folded as
/// [`FoldSink`] folds it, which is also how the row loop's own cells are
/// summed.
struct CheckedSum<'a, 'data, const WORDS: bool = false> {
    products: CheckedProducts<'a>,
    fold: FoldSink<'a, 'data, FloatFold>,
}

impl<'a, 'data, const W: bool> RowSum for CheckedSum<'a, 'data, W> {
    const CHECKED: bool = true;
    const WORDS: bool = W;
    type Cells = FoldSink<'a, 'data, FloatFold>;

    #[inline(always)]
    fn cells(&mut self) -> &mut FoldSink<'a, 'data, FloatFold> {
        &mut self.fold
    }

    #[inline(always)]
    fn product(&self, lc: u32, rc: u32) -> (f64, bool) {
        self.products.product(lc, rc)
    }

    #[inline(always)]
    fn left_factor(&self, lc: u32) -> Option<f64> {
        self.products.left_factor(lc)
    }

    #[inline(always)]
    fn right_factor(&self, rc: u32) -> Option<f64> {
        self.products.right_factor(rc)
    }

    #[inline(always)]
    fn left_run(&self, first: u32, n: usize) -> Option<(&[f64], f64)> {
        self.products.left_run(first, n)
    }

    #[inline(always)]
    fn right_run(&self, first: u32, n: usize) -> Option<(&[f64], f64)> {
        self.products.right_run(first, n)
    }

    #[inline(always)]
    fn factors<const RIGHT: bool>(&self) -> Factors<'_> {
        self.products.factors::<RIGHT>()
    }

    #[inline(always)]
    fn times(a: f64, b: f64) -> (f64, bool) {
        CheckedProducts::times(a, b)
    }

    /// The run's cells as [`FloatCol::push_offsets`] appends them.
    // Out of line without optimisation, as `PlainSink`'s.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn push_bits<'c, C: Columns<'c>>(
        &mut self,
        eng: &Engine,
        node_idx: &mut [u32],
        (row_base, cols): (usize, C),
        sums: &[f64],
        live: u64,
    ) -> Result<(), OperationError> {
        if live == 0 {
            return Ok(());
        }
        let scale = self.products.scale();
        if live & (live - 1) == 0 {
            let x = live.trailing_zeros() as usize;
            node_idx[row_base + cols.col(x)] = self.fold.counts.push_offset(eng, sums[x], scale)?;
            return Ok(());
        }
        let slot = |x: usize, s: u32| node_idx[row_base + cols.col(x)] = s;
        self.fold.counts.push_offsets(eng, (sums, live), scale, slot)
    }
}

/// The streaming action of a scaled-float level summed in floats: a row of
/// one f pair, and a row of f pairs against columns of one pair each,
/// summed in a loop of its own ([`sum_row`]); any other row a cell at a
/// time, as [`Emit`] sums it.
struct SumRows<'o, S, I> {
    isa: I,
    sum: S,
    /// Each column's one pair ([`read_columns`]), or empty.
    ones: &'o [ChildPair],
    /// The pairs of all the level's columns.
    pairs: usize,
    values: Option<ValueRows<'o>>,
    peek: Peek<'o>,
    /// The one pairs of a wanted row's columns.
    picked: &'o mut Vec<ChildPair>,
    cuts: Option<Cuts>,
}

/// The pooled buffers a [`SumRows`] holds: its one-pair columns, its
/// [`ValueRows`]' floats, marks and slots, and the f pairs of the rows
/// after a row.
struct SumBuffers<'o> {
    ones: &'o mut Vec<ChildPair>,
    floats: &'o mut Vec<f64>,
    flags: &'o mut Vec<u8>,
    slots: &'o mut Vec<u32>,
    next: &'o mut Vec<ChildPair>,
    picked: &'o mut Vec<ChildPair>,
}

/// The level's rows as [`sum_row`] reads those after a row: the f pairs
/// of a block's rows after its first, and the first row a block may
/// start at.
struct Peek<'o> {
    f_level: &'o TddLevel,
    f_width: usize,
    scratch: &'o mut Vec<ChildPair>,
    next: [ChildPair; LANES - 1],
    from: usize,
}

/// The sides of a block of rows that lay its rows side by side; a side
/// that does not reads the same row for all of them.
#[derive(Clone, Copy)]
enum Lay {
    Left,
    Right,
    Both,
}

impl Peek<'_> {
    /// The rows of a block starting at row `i` of f pair `p1`, at most
    /// [`LANES`] and at least [`LANES_MIN`], their f pairs after `p1` in
    /// `next`, and the sides that lay them: each row is one of one f pair
    /// the row loop hands to [`sum_row`], reading its child rows reads at
    /// most [`VALUE_ROW_READS`] cells a pair, and a side whose rows differ
    /// lays them.
    #[inline(never)]
    fn block(
        &mut self,
        ctx: &CellCtx<'_>,
        i: usize,
        p1: ChildPair,
        vr: &ValueRows<'_>,
        pairs: usize,
    ) -> Option<(usize, Lay)> {
        if i < self.from {
            return None;
        }
        let (lview, rview) = (ctx.sides.left.plan.view, ctx.sides.right.plan.view);
        let (lside, rside) = (&vr.left, &vr.right);
        let (mut lsame, mut rsame) = (true, true);
        let mut m = 1;
        while m < LANES && i + m < self.f_width {
            let f = self
                .f_level
                .pairs_view_decoded(i + m, self.scratch, lview, rview);
            let &[p] = f else {
                break;
            };
            if row_alive_masks(ctx, f).is_none()
                || (lside.cost(p.left.0) + rside.cost(p.right.0) > VALUE_ROW_READS * pairs
                    && !eager())
            {
                break;
            }
            let (l, r) = (
                lsame && (lside.fixed || p.left == p1.left),
                rsame && (rside.fixed || p.right == p1.right),
            );
            if (!l && !lside.lays()) || (!r && !rside.lays()) {
                break;
            }
            (lsame, rsame) = (l, r);
            self.next[m - 1] = p;
            m += 1;
        }
        let lay = match (lsame, rsame) {
            (true, false) => Some(Lay::Right),
            (false, true) => Some(Lay::Left),
            (false, false) => Some(Lay::Both),
            (true, true) => None,
        };
        match lay {
            Some(lay) if m >= LANES_MIN || (eager() && m >= 2) => Some((m, lay)),
            _ => {
                self.from = i + m;
                None
            }
        }
    }
}

/// The [`SumRows`] of a level summed by `sum` for `isa`.
fn sum_rows<'o, 'r: 'o, I: Isa, S: RowSum, L: ChildLookup, R: ChildLookup>(
    isa: I,
    eng: &Engine,
    rows: RowLoop<'r>,
    (left, right): (&L, &R),
    sum: S,
    bufs: SumBuffers<'o>,
    scratch: &mut Vec<ChildPair>,
) -> Result<SumRows<'o, S, I>, OperationError> {
    let SumBuffers {
        ones,
        floats,
        flags,
        slots,
        next,
        picked,
    } = bufs;
    let (ones, pairs, bound) = read_columns(eng, rows, ones, scratch)?;
    picked.clear();
    if rows.ctx.wanted.is_some() {
        eng.limits().reserve(picked, ones.len())?;
    }
    // A level summed a word of cells at a time takes blocks of rows from
    // `WORD_LANE_COLUMN_PAIRS` pairs a column, another from `LANE_COLUMN_PAIRS`.
    let lane_pairs = if S::WORDS {
        WORD_LANE_COLUMN_PAIRS
    } else {
        LANE_COLUMN_PAIRS
    };
    // A wanted row class may hold one-pair columns where the level does not.
    let sums = if rows.ctx.wanted.is_some() {
        rows.ctx.g_width
    } else {
        ones.len()
    };
    let (values, cuts) = match value_rows(
        eng,
        rows,
        (left, right),
        (bound, sums, pairs, lane_pairs),
        (floats, flags, slots),
        scratch,
    )? {
        Some((vr, cuts)) => (Some(vr), cuts),
        None => (None, None),
    };
    let peek = Peek {
        f_level: rows.f_level,
        f_width: rows.f_width,
        scratch: next,
        next: [DEAD_PAIR; LANES - 1],
        from: 0,
    };
    Ok(SumRows {
        isa,
        sum,
        ones,
        pairs,
        values,
        peek,
        picked,
        cuts,
    })
}

impl<L: ChildLookup, R: ChildLookup, S: RowSum, I: Isa> CellAction<L, R> for SumRows<'_, S, I> {
    const DENSE_SLAB: bool = true;
    const WHOLE_ROWS: bool = true;

    #[inline(always)]
    fn cell(&mut self, eng: &Engine, a: CellArgs<'_, '_, L, R>) -> Result<(), OperationError> {
        self.sum.cells().row(a.i);
        process_cell::<_, _, _>(
            (eng, a.ctx),
            (a.j, a.row_base),
            a.f_pairs,
            (a.g_level, a.g_pairs_scratch),
            a.node_idx,
            (a.left, a.right),
            (self.sum.cells(), a.gate),
        )
    }

    #[inline(always)]
    fn whole_row(
        &mut self,
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        let (sum, isa, values) = (&mut self.sum, self.isa, self.values.as_mut());
        let at = ((self.ones, self.pairs), values, &mut self.peek);
        if S::WORDS {
            return isa.word_row(sum, at, eng, row);
        }
        let every = Span(0, row.ctx.g_width);
        sum_row(isa, sum, at, eng, row, every)
    }

    #[inline(always)]
    fn wanted_row(
        &mut self,
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
        cols: &[u32],
    ) -> Result<bool, OperationError> {
        if let (Some(cuts), Some(vr)) = (&self.cuts, self.values.as_mut()) {
            let k = cuts.of[row.i] as usize;
            // A row a cull narrowed is not its class's columns.
            if let Some(c) = cuts.classes.get(k).filter(|c| c.width as usize == cols.len())
                && let Some((at, sides)) = cuts.class(k)
            {
                let (c, one) = (*c, row.f_pairs.len() == 1);
                let summed = cut_row(self.isa, &mut self.sum, (c, at, sides), vr, eng, row)? != 0;
                if summed {
                    note_wanted_row(one);
                    note_cut_row(c.ones);
                }
                return Ok(summed);
            }
            if vr.left.n < vr.left.row_n || vr.right.n < vr.right.row_n {
                return Ok(false);
            }
        }
        if !self.wanted_reads(row.f_pairs, cols.len()) {
            return Ok(false);
        }
        self.picked.clear();
        if row.f_pairs.len() > 1 && !self.ones.is_empty() {
            self.picked.extend(cols.iter().map(|&j| self.ones[j as usize]));
        }
        let cols = Picked {
            cols,
            ones: &self.picked[..],
        };
        let (sum, isa, values) = (&mut self.sum, self.isa, self.values.as_mut());
        let at = ((self.ones, self.pairs), values, &mut self.peek);
        let one = row.f_pairs.len() == 1;
        let summed = sum_row(isa, sum, at, eng, row, cols)? != 0;
        if summed {
            note_wanted_row(one);
        }
        Ok(summed)
    }
}

impl<S, I> SumRows<'_, S, I> {
    /// Whether a wanted row of f pairs `f_pairs` over `w` gathered columns
    /// is summed by row: one of one f pair, or one where at least half the
    /// f pairs' child rows read as floats at most [`VALUE_ROW_READS`] cells
    /// a column. The others would sum a pair at a time off the grids:
    /// measured on three networks, rows took 1.1 to 1.6 times the cells'
    /// instructions a product where no f pair read as floats, mostly 0.3
    /// to 0.7 where every one did, and 0.5 to 1 with one f pair.
    #[inline(always)]
    fn wanted_reads(&self, f_pairs: &[ChildPair], w: usize) -> bool {
        let vr = match &self.values {
            Some(vr) if f_pairs.len() > 1 && !eager() => vr,
            _ => return true,
        };
        let reads = f_pairs
            .iter()
            .filter(|p| vr.left.cost(p.left.0) + vr.right.cost(p.right.0) <= VALUE_ROW_READS * w)
            .count();
        2 * reads >= f_pairs.len()
    }
}

/// A level folded on its wanted cells, its rows by class, rows of equal
/// wanted columns being one class, and for each class its columns' pairs,
/// the child columns they name on each side as a [`Cut`] reads them, in
/// rising order, and the pairs renumbered into those. A side where a
/// class's pairs name every column of the child's rows is read whole, its
/// fields kept.
struct Cuts {
    /// Each f row's class, past the classes where it has no wanted cell.
    of: Vec<u32>,
    classes: Vec<ClassCut>,
    cols: Vec<u32>,
    /// Each class column's first pair in `pairs`, and one past a class's last.
    starts: Vec<u32>,
    pairs: Vec<ChildPair>,
    read: Vec<ChildPair>,
    left: Vec<u32>,
    right: Vec<u32>,
}

#[derive(Clone, Copy)]
struct ClassCut {
    /// The class's first column in `cols`, its first start in `starts`.
    col: u32,
    start: u32,
    width: u32,
    left: (u32, u32),
    right: (u32, u32),
    /// Whether every column holds at most one pair, `pairs` then holding
    /// one a column, [`DEAD_PAIR`] for none; and whether a column holds none.
    ones: bool,
    dead: bool,
}

impl Cuts {
    fn of(
        eng: &Engine,
        rows: RowLoop<'_>,
        wanted: &[u64],
        (nl, nr): (usize, usize),
        scratch: &mut Vec<ChildPair>,
    ) -> Result<Self, OperationError> {
        use super::super::drive::wanted::{Dedup, hash};
        let lim = eng.limits();
        let words = rows.ctx.g_width.div_ceil(64);
        let mut c = Cuts {
            of: Vec::new(),
            classes: Vec::new(),
            cols: Vec::new(),
            starts: Vec::new(),
            pairs: Vec::new(),
            read: Vec::new(),
            left: Vec::new(),
            right: Vec::new(),
        };
        lim.try_resize(&mut c.of, rows.f_width, u32::MAX)?;
        let (mut dedup, mut reps) = (Dedup::default(), Vec::new());
        let row = |i: usize| &wanted[i * words..(i + 1) * words];
        for i in 0..rows.f_width {
            let mask = row(i);
            if mask.iter().all(|&w| w == 0) {
                continue;
            }
            let k = dedup.find(lim, hash(mask), |k| row(reps[k] as usize) == mask)?;
            if k == reps.len() {
                lim.try_push(&mut reps, i as u32)?;
                c.add_class(lim, rows, mask, (nl, nr), scratch)?;
            }
            c.of[i] = k as u32;
        }
        Ok(c)
    }

    fn add_class(
        &mut self,
        lim: &crate::limits::Limits,
        rows: RowLoop<'_>,
        mask: &[u64],
        (nl, nr): (usize, usize),
        scratch: &mut Vec<ChildPair>,
    ) -> Result<(), OperationError> {
        let (mut ones, mut dead, mut width) = (true, false, 0usize);
        for j in mask_columns(mask) {
            let n = column_pairs(rows.ctx, rows.g_level, j, scratch).len();
            ones &= n <= 1;
            dead |= n == 0;
            width += 1;
        }
        let (col, start, first) = (self.cols.len(), self.starts.len(), self.pairs.len());
        lim.reserve(&mut self.cols, width)?;
        lim.reserve(&mut self.starts, width + 1)?;
        for j in mask_columns(mask) {
            self.cols.push(j as u32);
            self.starts.push(self.pairs.len() as u32);
            let g = column_pairs(rows.ctx, rows.g_level, j, scratch);
            let g = if ones && g.is_empty() { &[DEAD_PAIR][..] } else { g };
            lim.reserve(&mut self.pairs, g.len())?;
            self.pairs.extend_from_slice(g);
        }
        self.starts.push(self.pairs.len() as u32);
        let pairs = &self.pairs[first..];
        let side = |cut: &mut Vec<u32>, n: usize, field: fn(&ChildPair) -> u32| -> Result<(u32, u32), OperationError> {
            let at = cut.len();
            lim.reserve(cut, pairs.len())?;
            cut.extend(pairs.iter().map(field).filter(|&x| x != DEAD_COLUMN));
            cut[at..].sort_unstable();
            let mut m = at;
            for x in at..cut.len() {
                if x == at || cut[x] != cut[m - 1] {
                    cut[m] = cut[x];
                    m += 1;
                }
            }
            if m - at == n {
                m = at;
            }
            cut.truncate(m);
            Ok((at as u32, m as u32))
        };
        let left = side(&mut self.left, nl, |p| p.left.0)?;
        let right = side(&mut self.right, nr, |p| p.right.0)?;
        lim.reserve(&mut self.read, pairs.len())?;
        let (lcut, rcut) = (
            &self.left[left.0 as usize..left.1 as usize],
            &self.right[right.0 as usize..right.1 as usize],
        );
        let at = |cut: &[u32], x: u32| cut.binary_search(&x).map_or(x, |q| q as u32);
        self.read.extend(pairs.iter().map(|p| ChildPair {
            left: EncodedChildRef::from_raw(at(lcut, p.left.0)),
            right: EncodedChildRef::from_raw(at(rcut, p.right.0)),
        }));
        lim.try_push(
            &mut self.classes,
            ClassCut {
                col: col as u32,
                start: start as u32,
                width: width as u32,
                left,
                right,
                ones,
                dead,
            },
        )
    }

    /// The widest read of each side, of rows `n` wide: the widest cut
    /// where every class cuts it, else `n`.
    fn widths(&self, n: (usize, usize)) -> (usize, usize) {
        let widest = |n: usize, cut: fn(&ClassCut) -> (u32, u32)| {
            let mut w = 0;
            for c in &self.classes {
                let (a, b) = cut(c);
                if a == b {
                    return n;
                }
                w = w.max((b - a) as usize);
            }
            if self.classes.is_empty() { n } else { w }
        };
        (widest(n.0, |c| c.left), widest(n.1, |c| c.right))
    }

    /// Class `k`'s columns, and its cuts on each side, where one side
    /// has one.
    fn class<'a>(&'a self, k: usize) -> Option<(CutColumns<'a>, (Cut<'a>, Cut<'a>))> {
        let c = self.classes[k];
        let (col, start, w) = (c.col as usize, c.start as usize, c.width as usize);
        let cut = |cols: &'a [u32], (a, b): (u32, u32)| {
            if a == b {
                WHOLE
            } else {
                Cut {
                    cols: &cols[a as usize..b as usize],
                    class: k as u32,
                }
            }
        };
        let (left, right) = (cut(&self.left, c.left), cut(&self.right, c.right));
        if left.class == NO_SLOT && right.class == NO_SLOT {
            return None;
        }
        let cols = CutColumns {
            cols: &self.cols[col..col + w],
            starts: &self.starts[start..start + w + 1],
            pairs: &self.pairs,
            read: &self.read,
        };
        Some((cols, (left, right)))
    }
}

/// The columns whose bits `mask` sets, rising.
fn mask_columns(mask: &[u64]) -> impl Iterator<Item = usize> + '_ {
    mask.iter().enumerate().flat_map(|(w, &word)| {
        let mut live = word;
        std::iter::from_fn(move || {
            (live != 0).then(|| {
                let j = live.trailing_zeros() as usize;
                live &= live - 1;
                w * 64 + j
            })
        })
    })
}

/// [`sum_row`] on a wanted row of class `c` whose columns and cuts are
/// `cols` and `cuts`, its child rows read through the cuts: a row against
/// one-pair columns as [`ones_row_values`] sums it, a row of one f pair
/// against others as [`one_pair_row_values`]; none else (0).
// Out of line without optimisation, as `PlainSink::push_bits`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn cut_row<I: Isa, L: ChildLookup, R: ChildLookup, S: RowSum>(
    isa: I,
    sum: &mut S,
    (c, cols, (lcut, rcut)): (ClassCut, CutColumns<'_>, (Cut<'_>, Cut<'_>)),
    vr: &mut ValueRows<'_>,
    eng: &Engine,
    row: WholeRow<'_, '_, L, R>,
) -> Result<usize, OperationError> {
    if c.ones {
        let at = cols.starts[0] as usize..cols.starts[0] as usize + c.width as usize;
        let (ones, read) = (&cols.pairs[at.clone()], &cols.read[at]);
        let picked = Picked { cols: cols.cols, ones };
        return ones_row_values(isa, sum, (ones, picked, c.dead), (read, (lcut, rcut)), vr, eng, row);
    }
    let &[p1] = row.f_pairs else {
        return Ok(0);
    };
    vr.left.unpin();
    vr.right.unpin();
    let ls = vr.left.read::<false, _, _, _>(isa, row.left, row.node_idx, p1.left.0, lcut, sum);
    let rs = vr.right.read::<true, _, _, _>(isa, row.right, row.node_idx, p1.right.0, rcut, sum);
    let (l, r) = (vr.left.row(ls), vr.right.row(rs));
    let (track, check) = (l.any_dead || r.any_dead, !rows_exact::<S>(l, r));
    by_flag!(track, |TRACK| by_flag!(check, |CHECK| {
        one_pair_row_values::<TRACK, CHECK, false, _, _, _, _>(sum, &[], l, r, eng, row, cols)
    }))
}

/// What [`sum_row`] reads besides the row: the level's one-pair columns
/// and their count, its value rows, and the rows it peeks ahead at.
type RowAt<'a, 'v, 'p> = (
    (&'a [ChildPair], usize),
    Option<&'a mut ValueRows<'v>>,
    &'a mut Peek<'p>,
);

/// An instruction set the streamed float sums are compiled for; its
/// methods run [`block_rows`], [`ahead_row`] and [`sum_row`] compiled for
/// it, out of line.
trait Isa: Copy {
    /// [`sum_row`] on a level of [`RowSum::WORDS`]: out of line, so that a
    /// row's call costs little beside its word of cells and the cell loop
    /// around it is compiled apart from the row code.
    fn word_row<L: ChildLookup, R: ChildLookup, S: RowSum>(
        self,
        sum: &mut S,
        at: RowAt<'_, '_, '_>,
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError>;

    fn block_rows<L: ChildLookup, R: ChildLookup, S: RowSum>(
        self,
        sum: &mut S,
        i_p1: (usize, ChildPair),
        next_lay: (&[ChildPair], Lay),
        vr: &mut ValueRows<'_>,
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError>;

    fn ahead_row<L: ChildLookup, R: ChildLookup, S: RowSum>(
        self,
        sum: &mut S,
        sums: &[f64],
        flags: &[u8],
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError>;

    /// [`nxm_grouped`], out of line: the leaf [`PlainSink`] walks an N×M
    /// cell in.
    fn nxm_grouped<L: ChildLookup, R: ChildLookup>(
        self,
        c: NxmCell<'_, L, R>,
        g_runs: &[u32],
        at: (usize, u64),
        acc: (f64, bool),
    ) -> NxmBlock;

    /// [`nxm_general`], out of line.
    fn nxm_general<L: ChildLookup, R: ChildLookup>(
        self,
        c: NxmCell<'_, L, R>,
        span: (usize, usize),
        acc: (f64, bool),
    ) -> (f64, bool);

    /// This instruction set as the [`PlainSink`] leaves' value.
    fn leaves(self) -> Leaves;

    /// The factors `f` names for `cells` into `vals`, a dead cell's as -0.0
    /// and marked in `dead`, as [`ValueSide::read`] reads each cell, and
    /// whether any cell is dead, as 1 or 0; `None` where this instruction
    /// set reads them no faster than one at a time.
    fn read_cells(self, cells: &[u32], f: Factors<'_>, vals: &mut [f64], dead: &mut [u8]) -> Option<u8>;

    /// [`add_block`] of `N` f pairs, [`add_values`] of one, compiled for
    /// this instruction set: `track` where a cell of the rows is dead,
    /// `check` where a product of them may not be its float.
    fn add_pairs<const N: usize, S: RowSum>(
        self,
        track_check: (bool, bool),
        out: (&mut [f64], &mut [u8]),
        ones: &[ChildPair],
        rows: ([RowFloats<'_>; N], [RowFloats<'_>; N]),
    );
}

/// The instruction set [`PlainSink`]'s N×M leaves run in, held as a value:
/// with the [`Isa`] a type parameter of the sink, each function generic
/// over the sink is compiled once per instruction set, and the compiler
/// inlines differently into each copy's row loops (2% more instructions on
/// some streamed float levels).
#[derive(Clone, Copy)]
enum Leaves {
    Base,
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    Avx2(Avx2),
}

impl Leaves {
    #[inline(always)]
    fn nxm_grouped<L: ChildLookup, R: ChildLookup>(
        self,
        c: NxmCell<'_, L, R>,
        g_runs: &[u32],
        at: (usize, u64),
        acc: (f64, bool),
    ) -> NxmBlock {
        match self {
            Leaves::Base => Base.nxm_grouped(c, g_runs, at, acc),
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Leaves::Avx2(isa) => isa.nxm_grouped(c, g_runs, at, acc),
        }
    }

    #[inline(always)]
    fn nxm_general<L: ChildLookup, R: ChildLookup>(
        self,
        c: NxmCell<'_, L, R>,
        span: (usize, usize),
        acc: (f64, bool),
    ) -> (f64, bool) {
        match self {
            Leaves::Base => Base.nxm_general(c, span, acc),
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            Leaves::Avx2(isa) => isa.nxm_general(c, span, acc),
        }
    }
}

/// The target's own instruction set.
#[derive(Clone, Copy)]
struct Base;

impl Isa for Base {
    #[inline(never)]
    fn word_row<L: ChildLookup, R: ChildLookup, S: RowSum>(
        self,
        sum: &mut S,
        at: RowAt<'_, '_, '_>,
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        let every = Span(0, row.ctx.g_width);
        sum_row(self, sum, at, eng, row, every)
    }

    #[inline(never)]
    fn block_rows<L: ChildLookup, R: ChildLookup, S: RowSum>(
        self,
        sum: &mut S,
        (i, p1): (usize, ChildPair),
        (next, lay): (&[ChildPair], Lay),
        vr: &mut ValueRows<'_>,
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        block_rows(self, sum, (i, p1), (next, lay), vr, eng, row)
    }

    #[inline(never)]
    fn ahead_row<L: ChildLookup, R: ChildLookup, S: RowSum>(
        self,
        sum: &mut S,
        sums: &[f64],
        flags: &[u8],
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        ahead_row(sum, sums, flags, eng, row)
    }

    #[inline(never)]
    fn nxm_grouped<L: ChildLookup, R: ChildLookup>(
        self,
        c: NxmCell<'_, L, R>,
        g_runs: &[u32],
        at: (usize, u64),
        acc: (f64, bool),
    ) -> NxmBlock {
        nxm_grouped(c, g_runs, at, acc)
    }

    #[inline(never)]
    fn nxm_general<L: ChildLookup, R: ChildLookup>(
        self,
        c: NxmCell<'_, L, R>,
        span: (usize, usize),
        acc: (f64, bool),
    ) -> (f64, bool) {
        nxm_general(c, span, acc)
    }

    #[inline(always)]
    fn leaves(self) -> Leaves {
        Leaves::Base
    }

    #[inline(always)]
    fn read_cells(self, _: &[u32], _: Factors<'_>, _: &mut [f64], _: &mut [u8]) -> Option<u8> {
        None
    }

    #[inline(always)]
    fn add_pairs<const N: usize, S: RowSum>(
        self,
        (track, check): (bool, bool),
        (sums, flags): (&mut [f64], &mut [u8]),
        ones: &[ChildPair],
        (l, r): ([RowFloats<'_>; N], [RowFloats<'_>; N]),
    ) {
        by_flag!(track, |TRACK| by_flag!(check, |CHECK| {
            if N == 1 {
                add_values::<TRACK, CHECK, S>(sums, flags, ones, l[0], r[0])
            } else {
                add_block::<TRACK, CHECK, N, S>(sums, flags, ones, l, r)
            }
        }));
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
impl Isa for Avx2 {
    #[inline(always)]
    fn word_row<L: ChildLookup, R: ChildLookup, S: RowSum>(
        self,
        sum: &mut S,
        at: RowAt<'_, '_, '_>,
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        // Safety: an `Avx2` exists only where the processor has the
        // features `avx2_word_row` enables.
        unsafe { avx2_word_row(self, sum, at, eng, row) }
    }

    #[inline(always)]
    fn block_rows<L: ChildLookup, R: ChildLookup, S: RowSum>(
        self,
        sum: &mut S,
        (i, p1): (usize, ChildPair),
        (next, lay): (&[ChildPair], Lay),
        vr: &mut ValueRows<'_>,
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        // Safety: an `Avx2` exists only where the processor has the
        // features `avx2_block_rows` enables.
        unsafe { avx2_block_rows(self, sum, (i, p1), (next, lay), vr, eng, row) }
    }

    #[inline(always)]
    fn ahead_row<L: ChildLookup, R: ChildLookup, S: RowSum>(
        self,
        sum: &mut S,
        sums: &[f64],
        flags: &[u8],
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        // Safety: as above.
        unsafe { avx2_ahead_row(sum, sums, flags, eng, row) }
    }

    #[inline(always)]
    fn nxm_grouped<L: ChildLookup, R: ChildLookup>(
        self,
        c: NxmCell<'_, L, R>,
        g_runs: &[u32],
        at: (usize, u64),
        acc: (f64, bool),
    ) -> NxmBlock {
        // Safety: as above.
        unsafe { avx2_nxm_grouped(c, g_runs, at, acc) }
    }

    #[inline(always)]
    fn nxm_general<L: ChildLookup, R: ChildLookup>(
        self,
        c: NxmCell<'_, L, R>,
        span: (usize, usize),
        acc: (f64, bool),
    ) -> (f64, bool) {
        // Safety: as above.
        unsafe { avx2_nxm_general(c, span, acc) }
    }

    #[inline(always)]
    fn leaves(self) -> Leaves {
        Leaves::Avx2(self)
    }

    #[inline(always)]
    fn read_cells(self, cells: &[u32], f: Factors<'_>, vals: &mut [f64], dead: &mut [u8]) -> Option<u8> {
        (f.vals.len() <= i32::MAX as usize).then(|| {
            note_gathered_read();
            // Safety: an `Avx2` exists only where the processor has the
            // features `avx2_read_cells` enables.
            unsafe { avx2_read_cells(self, cells, f, vals, dead) }
        })
    }

    /// Whether a cell is dead is read off its float's sign, so `track` is
    /// not needed.
    #[inline(always)]
    fn add_pairs<const N: usize, S: RowSum>(
        self,
        (_, check): (bool, bool),
        (sums, flags): (&mut [f64], &mut [u8]),
        ones: &[ChildPair],
        (l, r): ([RowFloats<'_>; N], [RowFloats<'_>; N]),
    ) {
        note_avx2_block(N);
        // Safety: an `Avx2` exists only where the processor has the
        // features `avx2_add_pairs` enables.
        by_flag!(check, |CHECK| unsafe {
            avx2_add_pairs::<CHECK, N, S>(sums, flags, ones, l, r)
        });
    }
}

/// The bytes of a `u32` whose byte `k` is one where bit `k` of the index
/// is set.
#[cfg(all(target_arch = "x86_64", not(miri)))]
const SPREAD: [u32; 16] = {
    let mut t = [0u32; 16];
    let mut m = 0;
    while m < 16 {
        let mut k = 0;
        while k < 4 {
            if m & (1 << k) != 0 {
                t[m] |= 1 << (8 * k);
            }
            k += 1;
        }
        m += 1;
    }
    t
};

avx2_fn! {
    /// [`add_block`] of `N` f pairs four columns at a time, each column's
    /// products added in the pairs' order: the floats of four columns
    /// loaded from each pair's rows. A pair is live where neither float
    /// has its sign bit set ([`ValueSide`]).
    #[inline]
    fn avx2_add_pairs<const CHECK: bool, const N: usize, S: RowSum>(
        sums: &mut [f64],
        flags: &mut [u8],
        ones: &[ChildPair],
        l: [RowFloats<'_>; N],
        r: [RowFloats<'_>; N],
    ) {
        use core::arch::x86_64::*;
        let width = ones.len();
        assert!(sums.len() >= width && flags.len() >= width);
        let (sl, sr) = (l[0].vals.len() - 1, r[0].vals.len() - 1);
        assert!(sl <= i32::MAX as usize && sr <= i32::MAX as usize);
        debug_assert!(l.iter().all(|x| x.vals.len() == sl + 1) && r.iter().all(|x| x.vals.len() == sr + 1));
        let top = _mm256_setr_epi32(sl as i32, sr as i32, sl as i32, sr as i32, sl as i32, sr as i32, sl as i32, sr as i32);
        let apart = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        let (lv, rv) = (l.map(|x| x.vals.as_ptr()), r.map(|x| x.vals.as_ptr()));
        let every = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        let (least, inf, zero) = (
            _mm256_set1_pd(f64::MIN_POSITIVE),
            _mm256_set1_pd(f64::INFINITY),
            _mm256_setzero_pd(),
        );
        let mut x = 0;
        while x + 4 <= width {
            // Safety: `x + 4 <= width`, and `ChildPair` is two `u32`s
            // (`repr(C)`), left first.
            let q = unsafe { _mm256_loadu_si256(ones.as_ptr().add(x).cast()) };
            // Unsigned, so `DEAD_COLUMN` reads the rows' last floats.
            let q = _mm256_permutevar8x32_epi32(_mm256_min_epu32(q, top), apart);
            let mut at = [0u32; 8];
            // Safety: `at` holds eight `u32`s.
            unsafe { _mm256_storeu_si256(at.as_mut_ptr().cast(), q) };
            let [l0, l1, l2, l3, r0, r1, r2, r3] = at.map(|i| i as usize);
            // Safety: `x + 4 <= width <= sums.len()`.
            let mut acc = unsafe { _mm256_loadu_pd(sums.as_ptr().add(x)) };
            let (mut dead, mut ok) = (every, every);
            for k in 0..N {
                // Four loads, not a gather: with gathers this loop ran
                // slower, several times on Intel under the gather data
                // sampling mitigation and about twice on Zen 3.
                // Safety: each index is at most `sl` or `sr`; each row of a
                // side holds as many floats as the first.
                let (a, b) = unsafe {
                    let (p, s) = (lv[k], rv[k]);
                    (
                        _mm256_setr_pd(*p.add(l0), *p.add(l1), *p.add(l2), *p.add(l3)),
                        _mm256_setr_pd(*s.add(r0), *s.add(r1), *s.add(r2), *s.add(r3)),
                    )
                };
                let p = _mm256_mul_pd(a, b);
                acc = _mm256_add_pd(acc, p);
                dead = _mm256_and_pd(dead, _mm256_or_pd(a, b));
                if CHECK {
                    // `CheckedProducts::times` on four lanes: a change to
                    // either is made to both.
                    let normal = _mm256_and_pd(
                        _mm256_cmp_pd::<_CMP_GT_OQ>(p, least),
                        _mm256_cmp_pd::<_CMP_LT_OQ>(p, inf),
                    );
                    let factor_zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(_mm256_min_pd(a, b), zero);
                    ok = _mm256_and_pd(ok, _mm256_or_pd(normal, factor_zero));
                }
            }
            // Safety: as above.
            unsafe { _mm256_storeu_pd(sums.as_mut_ptr().add(x), acc) };
            let mut add = SPREAD[(!_mm256_movemask_pd(dead) & 15) as usize] * u32::from(LIVE);
            if CHECK {
                add |= SPREAD[(!_mm256_movemask_pd(ok) & 15) as usize] * u32::from(INEXACT);
            }
            // Safety: `x + 4 <= width <= flags.len()`.
            unsafe {
                let at = flags.as_mut_ptr().add(x).cast::<u32>();
                at.write_unaligned(at.read_unaligned() | add);
            }
            x += 4;
        }
        if x < width {
            let (sums, flags, ones) = (&mut sums[x..], &mut flags[x..], &ones[x..]);
            if N == 1 {
                add_values::<true, CHECK, S>(sums, flags, ones, l[0], r[0]);
            } else {
                add_block::<true, CHECK, N, S>(sums, flags, ones, l, r);
            }
        }
    }
}

avx2_fn! {
    /// [`sum_row`] compiled with [`avx2_fn`]'s features.
    #[inline(never)]
    fn avx2_word_row<L: ChildLookup, R: ChildLookup, S: RowSum>(
        isa: Avx2,
        sum: &mut S,
        at: RowAt<'_, '_, '_>,
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        let every = Span(0, row.ctx.g_width);
        sum_row(isa, sum, at, eng, row, every)
    }
}

avx2_fn! {
    /// [`block_rows`] compiled with [`avx2_fn`]'s features.
    #[inline(never)]
    fn avx2_block_rows<L: ChildLookup, R: ChildLookup, S: RowSum>(
        isa: Avx2,
        sum: &mut S,
        (i, p1): (usize, ChildPair),
        (next, lay): (&[ChildPair], Lay),
        vr: &mut ValueRows<'_>,
        eng: &Engine,
        row: WholeRow<'_, '_, L, R>,
    ) -> Result<usize, OperationError> {
        block_rows(isa, sum, (i, p1), (next, lay), vr, eng, row)
    }
}

avx2_fn! {
    /// [`ahead_row`] compiled with [`avx2_fn`]'s features.
    #[inline(never)]
    fn avx2_ahead_row<L: ChildLookup, R: ChildLookup, S: RowSum>(sum: &mut S, sums: &[f64], flags: &[u8], eng: &Engine, row: WholeRow<'_, '_, L, R>) -> Result<usize, OperationError> {
        ahead_row(sum, sums, flags, eng, row)
    }
}

avx2_fn! {
    /// [`nxm_grouped`] compiled with [`avx2_fn`]'s features.
    #[inline(never)]
    fn avx2_nxm_grouped<L: ChildLookup, R: ChildLookup>(
        c: NxmCell<'_, L, R>,
        g_runs: &[u32],
        (at, limit): (usize, u64),
        acc: (f64, bool),
    ) -> NxmBlock {
        nxm_grouped(c, g_runs, (at, limit), acc)
    }
}

avx2_fn! {
    /// [`nxm_general`] compiled with [`avx2_fn`]'s features.
    #[inline(never)]
    fn avx2_nxm_general<L: ChildLookup, R: ChildLookup>(
        c: NxmCell<'_, L, R>,
        span: (usize, usize),
        acc: (f64, bool),
    ) -> (f64, bool) {
        nxm_general(c, span, acc)
    }
}

/// The columns [`ones_row`] sums at a time.
const SUM_COLUMNS: usize = 128;

/// The columns of a row a loop of [`sum_row`] sums, the `x`th at column
/// [`col`](Self::col)`(x)`.
trait Columns<'c>: Copy {
    /// Whether the columns follow each other.
    const RUN: bool;
    fn len(self) -> usize;
    fn col(self, x: usize) -> usize;
    /// The columns from the `x`th.
    fn from(self, x: usize) -> Self;
    /// The one pair of each column, out of the level's `every`.
    fn ones(self, every: &'c [ChildPair]) -> &'c [ChildPair];
    /// The `x`th column's pairs, and the same renumbered into a class's
    /// [`Cut`]s, where the columns hold them.
    #[inline(always)]
    fn cut_pairs(self, _x: usize) -> Option<(&'c [ChildPair], &'c [ChildPair])> {
        None
    }
}

/// A wanted row class's columns ([`Cuts`]): column `x` is `cols[x]`, its
/// pairs `pairs[starts[x]..starts[x + 1]]` and the same in `read`
/// renumbered into the class's [`Cut`]s.
#[derive(Clone, Copy)]
struct CutColumns<'c> {
    cols: &'c [u32],
    starts: &'c [u32],
    pairs: &'c [ChildPair],
    read: &'c [ChildPair],
}

impl<'c> Columns<'c> for CutColumns<'c> {
    const RUN: bool = false;
    #[inline(always)]
    fn len(self) -> usize {
        self.cols.len()
    }
    #[inline(always)]
    fn col(self, x: usize) -> usize {
        self.cols[x] as usize
    }
    #[inline(always)]
    fn from(self, x: usize) -> Self {
        CutColumns {
            cols: &self.cols[x..],
            starts: &self.starts[x..],
            ..self
        }
    }
    #[inline(always)]
    fn ones(self, _: &'c [ChildPair]) -> &'c [ChildPair] {
        &[]
    }
    #[inline(always)]
    fn cut_pairs(self, x: usize) -> Option<(&'c [ChildPair], &'c [ChildPair])> {
        let at = self.starts[x] as usize..self.starts[x + 1] as usize;
        Some((&self.pairs[at.clone()], &self.read[at]))
    }
}

/// The columns `.0..` up to `.1`.
#[derive(Clone, Copy)]
struct Span(usize, usize);

impl<'c> Columns<'c> for Span {
    const RUN: bool = true;
    #[inline(always)]
    fn len(self) -> usize {
        self.1 - self.0
    }
    #[inline(always)]
    fn col(self, x: usize) -> usize {
        self.0 + x
    }
    #[inline(always)]
    fn from(self, x: usize) -> Self {
        Span(self.0 + x, self.1)
    }
    #[inline(always)]
    fn ones(self, every: &'c [ChildPair]) -> &'c [ChildPair] {
        &every[self.0..self.1]
    }
}

/// A wanted row's columns `cols` and, where the level has one-pair
/// columns and the row more than one f pair, their pairs `ones`.
#[derive(Clone, Copy)]
struct Picked<'c> {
    cols: &'c [u32],
    ones: &'c [ChildPair],
}

impl<'c> Columns<'c> for Picked<'c> {
    const RUN: bool = false;
    #[inline(always)]
    fn len(self) -> usize {
        self.cols.len()
    }
    #[inline(always)]
    fn col(self, x: usize) -> usize {
        self.cols[x] as usize
    }
    #[inline(always)]
    fn from(self, x: usize) -> Self {
        Picked {
            cols: &self.cols[x..],
            ones: &self.ones[x.min(self.ones.len())..],
        }
    }
    #[inline(always)]
    fn ones(self, _: &'c [ChildPair]) -> &'c [ChildPair] {
        self.ones
    }
}

/// Charge `units` to `gate` as one poll would, counting down `due` from
/// `due_at`, the gate's `due_in` when the count began.
#[inline(always)]
pub(super) fn charge(
    gate: &mut crate::limits::PollGate,
    due_at: &mut u64,
    due: &mut u64,
    units: u64,
) -> Result<(), OperationError> {
    if units >= *due {
        gate.add_short(*due_at - *due);
        gate.poll(units)?;
        (*due_at, *due) = (gate.due_in(), gate.due_in());
    } else {
        *due -= units;
    }
    Ok(())
}

/// Hold cell `x` of the run of columns `at` from `row_base`, its sum `acc`
/// at `sums[x]`, for [`RowSum::push_bits`] by setting its bit of `held`. A
/// cell whose checked sum overflowed or was inexact instead appends the
/// cells `held` holds and refolds its pairs through the cell sink after
/// them. The callers skip a cell no pair reached before holding its sum:
/// most cells of a sparse row are such cells.
#[inline(always)]
fn hold_cell<'c, L: ChildLookup, R: ChildLookup, S: RowSum, C: Columns<'c>>(
    sum: &mut S,
    eng: &Engine,
    (node_idx, (row_base, at), x): (&mut [u32], (usize, C), usize),
    (sums, held): (&[f64], &mut u64),
    (acc, exact): (f64, bool),
    (f_pairs, g): (&[ChildPair], &[ChildPair]),
    (left, right): (&L, &R),
) -> Result<(), OperationError> {
    if !S::CHECKED || (exact && acc < f64::INFINITY) {
        *held |= 1 << x;
        return Ok(());
    }
    sum.push_bits(eng, node_idx, (row_base, at), sums, std::mem::take(held))?;
    refold(sum, eng, (node_idx, row_base + at.col(x)), (f_pairs, g), (left, right))
}

/// How [`row_cells`] sums a cell. A trait and not a closure: a closure is
/// a function of its own that the compiler need not inline into the row
/// loop, and these methods are `#[inline(always)]`.
trait CellSum<S> {
    /// Column `j`'s cell, its pairs `g`: its sum, whether a pair of it is
    /// live and whether each product is its float.
    fn sum(&mut self, sum: &S, node_idx: &[u32], j: usize, g: &[ChildPair]) -> (f64, bool, bool);
}

/// The cells of `row` in column order: column `j`'s pairs `g` read as
/// [`pairs_at`] reads them, a column without pairs marked, each cell
/// charged its pairs, summed by `cell` ([`CellSum`]) and appended
/// [`HELD_COLUMNS`] at a time ([`hold_cell`]).
#[inline(always)]
fn row_cells<'c, const ONES: bool, L: ChildLookup, R: ChildLookup, S: RowSum, C: Columns<'c>>(
    sum: &mut S,
    eng: &Engine,
    ones: &[ChildPair],
    (row, cols): (WholeRow<'_, '_, L, R>, C),
    mut cell: impl CellSum<S>,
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
    let width = cols.len();
    let (mut due_at, mut due) = (gate.due_in(), gate.due_in());
    let mut held = [MaybeUninit::<f64>::uninit(); HELD_COLUMNS];
    for c0 in (0..width).step_by(HELD_COLUMNS) {
        let at = cols.from(c0);
        let mut held_live = 0u64;
        // Not zeroed whole: most rows of this loop are a few columns wide.
        let held = filled(&mut held[..(width - c0).min(HELD_COLUMNS)], 0.0);
        for x in 0..held.len() {
            let j = at.col(x);
            let (g, read) = match at.cut_pairs(x) {
                Some(cut) => cut,
                None => {
                    let g = pairs_at::<ONES>(ones, ctx, g_level, j, g_pairs_scratch);
                    (g, g)
                }
            };
            if g.is_empty() {
                node_idx[row_base + j] = NO_PRODUCT;
                continue;
            }
            charge(gate, &mut due_at, &mut due, g.len() as u64)?;
            let (acc, live, exact) = cell.sum(sum, node_idx, j, read);
            if !live {
                continue;
            }
            held[x] = acc;
            hold_cell(
                sum,
                eng,
                (node_idx, (row_base, at), x),
                (&*held, &mut held_live),
                (acc, exact),
                (f_pairs, g),
                (left, right),
            )?;
        }
        sum.push_bits(eng, node_idx, (row_base, at), held, held_live)?;
    }
    gate.add_short(due_at - due);
    Ok(width)
}

/// Charge `n` cells of `k` units each as [`charge`] would one at a time:
/// at once where the gate does not come due inside them.
#[inline(always)]
fn charge_cells(
    gate: &mut crate::limits::PollGate,
    (due_at, due): (&mut u64, &mut u64),
    k: u64,
    n: u64,
) -> Result<(), OperationError> {
    if k * n < *due {
        *due -= k * n;
        return Ok(());
    }
    for _ in 0..n {
        charge(gate, due_at, due, k)?;
    }
    Ok(())
}

/// The bits `x` of `flags`, at most [`HELD_COLUMNS`] of them, whose flag
/// has [`LIVE`], and those whose flag has [`INEXACT`].
#[inline(always)]
fn flag_bits(flags: &[u8]) -> (u64, u64) {
    // Bit 0 of each of eight bytes gathered into the top byte, in order.
    const GATHER: u64 = 0x0102_0408_1020_4080;
    const LOW: u64 = 0x0101_0101_0101_0101;
    let (mut live, mut inexact) = (0u64, 0u64);
    let (eights, rest) = flags.as_chunks::<8>();
    let mut at = 0;
    for &c in eights {
        let w = u64::from_le_bytes(c);
        live |= ((w & LOW).wrapping_mul(GATHER) >> 56) << at;
        inexact |= (((w >> 1) & LOW).wrapping_mul(GATHER) >> 56) << at;
        at += 8;
    }
    for (x, &f) in rest.iter().enumerate() {
        live |= u64::from(f & LIVE) << (at + x);
        inexact |= u64::from((f & INEXACT) >> 1) << (at + x);
    }
    (live, inexact)
}

/// The bits `x` of `sums`, at most [`HELD_COLUMNS`] of them, whose sum is
/// below infinity.
#[inline(always)]
fn finite_bits(sums: &[f64]) -> u64 {
    let mut m = 0u64;
    for (x, &v) in sums.iter().enumerate() {
        m |= u64::from(v < f64::INFINITY) << x;
    }
    m
}

/// The bits `x` of `block`, at most [`HELD_COLUMNS`] of them, whose
/// column is a [`DEAD_COLUMN`].
#[inline(always)]
fn dead_bits(block: &[ChildPair]) -> u64 {
    let mut m = 0u64;
    for (x, q) in block.iter().enumerate() {
        m |= u64::from(q.left.0 == DEAD_COLUMN) << x;
    }
    m
}

/// Append the cell sums `(sums, flags)` for the columns `cols` from
/// `row_base` against their one pairs `block`, [`HELD_COLUMNS`] at a time
/// and in column order, as [`hold_cell`] holds and refolds them. `any_dead`:
/// whether a column of `block` may be a [`DEAD_COLUMN`].
#[inline(always)]
fn flush_ones_block<'c, L: ChildLookup, R: ChildLookup, S: RowSum, C: Columns<'c>>(
    sum: &mut S,
    eng: &Engine,
    (node_idx, row_base, cols): (&mut [u32], usize, C),
    (f_pairs, block, any_dead): (&[ChildPair], &[ChildPair], bool),
    (sums, flags): (&[f64], &[u8]),
    (left, right): (&L, &R),
    (gate, due_at, due): (&mut crate::limits::PollGate<'_>, &mut u64, &mut u64),
) -> Result<(), OperationError> {
    let k = f_pairs.len() as u64;
    // An index loop: a row is often a few columns wide, where zipping
    // chunk iterators costs a division and a call per row.
    let mut c0 = 0;
    while c0 < block.len() {
        let end = block.len().min(c0 + HELD_COLUMNS);
        let (at, run) = (cols.from(c0), c0..end);
        let (block, sums, flags) = (&block[run.clone()], &sums[run.clone()], &flags[run]);
        c0 = end;
        let mut dead = if any_dead { dead_bits(block) } else { 0 };
        let n = (block.len() - dead.count_ones() as usize) as u64;
        let polled = k * n >= *due;
        charge_cells(gate, (&mut *due_at, &mut *due), k, n)?;
        let (live, inexact) = flag_bits(flags);
        let mut live = live & !dead;
        while dead != 0 {
            node_idx[row_base + at.col(dead.trailing_zeros() as usize)] = NO_PRODUCT;
            dead &= dead - 1;
        }
        let mut bad = if S::CHECKED {
            live & (inexact | !finite_bits(sums))
        } else {
            0
        };
        note_flush_run(bad != 0 && live >> bad.trailing_zeros() > 1, polled);
        while bad != 0 {
            let x = bad.trailing_zeros() as usize;
            let before = (1u64 << x) - 1;
            sum.push_bits(eng, node_idx, (row_base, at), sums, live & before)?;
            let q = std::slice::from_ref(&block[x]);
            refold(sum, eng, (node_idx, row_base + at.col(x)), (f_pairs, q), (left, right))?;
            live &= !(before | 1 << x);
            bad &= bad - 1;
        }
        sum.push_bits(eng, node_idx, (row_base, at), sums, live)?;
    }
    Ok(())
}

/// The cells of a row as [`process_cell`] sums them, each cell's products
/// added in the order it adds them, charged the units it charges and
/// appended in column order as it appends them, [`HELD_COLUMNS`] at a time
/// once they are summed ([`hold_cell`]). A row of one f pair is summed a cell
/// at a time, its sum held in a register, and a row of f pairs against one-pair
/// columns ([`read_columns`]) f pair after f pair. Where `values` holds the
/// level's [`ValueRows`] and reading an f pair's child rows reads at most
/// [`VALUE_ROW_READS`] cells a pair it sums, the pairs read their floats
/// off those rows, and a row of one f pair followed by such rows sums with
/// them up to [`LANES`] at a time ([`block_rows`]), on a level with room
/// for their sums. A cell a checked sum cannot hold goes through its cell
/// sink, its pairs in the same order. Any other row is left to the cells
/// (0 columns written). The row's columns are `cols`; a wanted row's
/// ([`Picked`]) sums no block of rows.
#[inline(always)]
fn sum_row<'c, I: Isa, L: ChildLookup, R: ChildLookup, S: RowSum, C: Columns<'c>>(
    isa: I,
    sum: &mut S,
    ((ones, pairs), values, peek): RowAt<'c, '_, '_>,
    eng: &Engine,
    row: WholeRow<'_, '_, L, R>,
    cols: C,
) -> Result<usize, OperationError> {
    // Each column has at most one pair where `ones` is not empty.
    let any_dead = pairs < row.ctx.g_width;
    // The pairs of the columns summed, a wanted row's in proportion.
    let pairs = if C::RUN {
        pairs
    } else {
        pairs * cols.len() / row.ctx.g_width
    };
    if row.f_pairs.len() == 1 {
        let p1 = row.f_pairs[0];
        if let Some(vr) = values {
            if C::RUN && !vr.ahead.sums.is_empty() {
                let (width, i) = (row.ctx.g_width, row.i);
                if let Some(k) = vr.ahead.take(i, p1) {
                    let at = k * width..(k + 1) * width;
                    return isa.ahead_row(
                        sum,
                        &vr.ahead.sums[at.clone()],
                        &vr.ahead.flags[at],
                        eng,
                        row,
                    );
                }
                if (vr.left.cost(p1.left.0) + vr.right.cost(p1.right.0) <= VALUE_ROW_READS * pairs
                    || eager())
                    && let Some((m, lay)) = peek.block(row.ctx, i, p1, vr, pairs)
                {
                    return isa.block_rows(sum, (i, p1), (&peek.next[..m - 1], lay), vr, eng, row);
                }
            }
            if vr.left.cost(p1.left.0) + vr.right.cost(p1.right.0) > VALUE_ROW_READS * pairs
                && !eager()
            {
                return one_pair_row(sum, eng, row, cols);
            }
            vr.left.unpin();
            vr.right.unpin();
            let ls = vr.left.read::<false, _, _, _>(isa, row.left, row.node_idx, p1.left.0, WHOLE, sum);
            let rs = vr.right.read::<true, _, _, _>(isa, row.right, row.node_idx, p1.right.0, WHOLE, sum);
            let (l, r) = (vr.left.row(ls), vr.right.row(rs));
            let (track, check) = (l.any_dead || r.any_dead, !rows_exact::<S>(l, r));
            return by_flag!(track, |TRACK| by_flag!(check, |CHECK| {
                by_flag!(!ones.is_empty(), |ONES| {
                    one_pair_row_values::<TRACK, CHECK, ONES, _, _, _, _>(sum, ones, l, r, eng, row, cols)
                })
            }));
        }
        return one_pair_row(sum, eng, row, cols);
    }
    if ones.is_empty() {
        return Ok(0);
    }
    let ones = cols.ones(ones);
    match values {
        Some(vr) => ones_row_values(isa, sum, (ones, cols, any_dead), (ones, (WHOLE, WHOLE)), vr, eng, row),
        None => ones_row(sum, (ones, cols, any_dead), eng, row),
    }
}

/// [`sum_row`] on a row of one f pair, its products read off the grids.
#[inline(always)]
fn one_pair_row<'c, L: ChildLookup, R: ChildLookup, S: RowSum, C: Columns<'c>>(
    sum: &mut S,
    eng: &Engine,
    row: WholeRow<'_, '_, L, R>,
    cols: C,
) -> Result<usize, OperationError> {
    let (left, right) = (row.left, row.right);
    let p1 = row.f_pairs[0];
    let (lrow, rrow) = (left.row(p1.left.0), right.row(p1.right.0));
    row_cells::<false, _, _, _, _>(sum, eng, &[], (row, cols), GridCell((left, right), (lrow, rrow)))
}

/// [`grid_sum`] as a [`CellSum`].
struct GridCell<'a, L: ChildLookup, R: ChildLookup>((&'a L, &'a R), (L::Row, R::Row));

impl<L: ChildLookup, R: ChildLookup, S: RowSum> CellSum<S> for GridCell<'_, L, R> {
    #[inline(always)]
    fn sum(&mut self, sum: &S, node_idx: &[u32], _: usize, g: &[ChildPair]) -> (f64, bool, bool) {
        grid_sum(sum, node_idx, self.0, self.1, g)
    }
}

/// The sum of a cell's pairs `g` of a row of one f pair whose child rows
/// are `lrow` and `rrow`, its products read off the grids, whether a pair
/// of them is live, and whether each product is its float.
#[inline(always)]
fn grid_sum<L: ChildLookup, R: ChildLookup, S: RowSum>(
    sum: &S,
    node_idx: &[u32],
    (left, right): (&L, &R),
    (lrow, rrow): (L::Row, R::Row),
    g: &[ChildPair],
) -> (f64, bool, bool) {
    let (mut acc, mut live, mut exact) = (0.0f64, false, true);
    for q in g {
        let lc = left.get_in_view(node_idx, lrow, q.left.0);
        if left.kills() && lc == NO_PRODUCT {
            continue;
        }
        let rc = right.get_in_view(node_idx, rrow, q.right.0);
        if right.kills() && rc == NO_PRODUCT {
            continue;
        }
        let (p, ok) = sum.product(lc, rc);
        acc += p;
        live = true;
        exact &= ok;
    }
    (acc, live, exact)
}

/// [`sum_row`] on a row of one f pair whose child rows are `l` and `r`;
/// `TRACK` where a cell of them is dead, `CHECK` where a product of them
/// may not be its float ([`rows_exact`]), and `ONES` where each column's
/// pairs are read off `ones` ([`pairs_at`]).
#[inline(always)]
fn one_pair_row_values<
    'c,
    const TRACK: bool,
    const CHECK: bool,
    const ONES: bool,
    L: ChildLookup,
    R: ChildLookup,
    S: RowSum,
    C: Columns<'c>,
>(
    sum: &mut S,
    ones: &[ChildPair],
    l: RowFloats<'_>,
    r: RowFloats<'_>,
    eng: &Engine,
    row: WholeRow<'_, '_, L, R>,
    cols: C,
) -> Result<usize, OperationError> {
    row_cells::<ONES, _, _, _, _>(sum, eng, ones, (row, cols), ValueCell::<TRACK, CHECK>(l, r))
}

/// [`value_sum`] as a [`CellSum`].
struct ValueCell<'r, const TRACK: bool, const CHECK: bool>(RowFloats<'r>, RowFloats<'r>);

impl<const TRACK: bool, const CHECK: bool, S: RowSum> CellSum<S> for ValueCell<'_, TRACK, CHECK> {
    #[inline(always)]
    fn sum(&mut self, _: &S, _: &[u32], _: usize, g: &[ChildPair]) -> (f64, bool, bool) {
        let (acc, flags) = value_sum::<TRACK, CHECK, S>(self.0, self.1, g);
        (acc, !TRACK || flags & LIVE != 0, flags & INEXACT == 0)
    }
}

/// The sum of a cell's pairs `g` of a row of one f pair whose child rows
/// are `l` and `r`, and its [`LIVE`] and [`INEXACT`] flags as
/// [`one_pair_row_values`] tracks and checks them.
#[inline(always)]
fn value_sum<const TRACK: bool, const CHECK: bool, S: RowSum>(
    l: RowFloats<'_>,
    r: RowFloats<'_>,
    g: &[ChildPair],
) -> (f64, u8) {
    // Some large levels hold two pairs in every column. A loop of two turns
    // costs more to enter than its pairs, and how much more changes with the
    // address the linker gives it.
    if let [p, q] = g {
        let ((a, fa), (b, fb)) = (value_pair::<TRACK, CHECK, S>(l, r, p), value_pair::<TRACK, CHECK, S>(l, r, q));
        return (a + b, fa | fb);
    }
    let (mut acc, mut flags) = (0.0f64, 0u8);
    for q in g {
        let (p, f) = value_pair::<TRACK, CHECK, S>(l, r, q);
        acc += p;
        flags |= f;
    }
    (acc, flags)
}

/// The product of pair `q` in [`value_sum`], and its flags.
#[inline(always)]
fn value_pair<const TRACK: bool, const CHECK: bool, S: RowSum>(
    l: RowFloats<'_>,
    r: RowFloats<'_>,
    q: &ChildPair,
) -> (f64, u8) {
    let (i, t) = (q.left.0 as usize, q.right.0 as usize);
    // Safety: every pair field is below its side's row width
    // (`row_width`), and a row holds a float and a mark for each.
    let (a, b) = unsafe { (*l.vals.get_unchecked(i), *r.vals.get_unchecked(t)) };
    let (p, ok) = S::times(a, b);
    let mut flags = 0;
    if TRACK {
        // Safety: as above.
        flags |= LIVE ^ unsafe { *l.dead.get_unchecked(i) | *r.dead.get_unchecked(t) };
    }
    if CHECK && !ok {
        flags |= INEXACT;
    }
    (p, flags)
}

/// [`sum_row`] on row `i` of f pair `p1` and the rows of f pairs `next`
/// after it, a block of at most [`LANES`]: their child rows read as
/// floats, those of a side `lay` names laid side by side, each column's
/// pairs walked once for the block, row `i`'s cells appended and the
/// others' sums held until the row loop reaches their rows.
#[inline(always)]
fn block_rows<I: Isa, L: ChildLookup, R: ChildLookup, S: RowSum>(
    isa: I,
    sum: &mut S,
    (i, p1): (usize, ChildPair),
    (next, lay): (&[ChildPair], Lay),
    vr: &mut ValueRows<'_>,
    eng: &Engine,
    row: WholeRow<'_, '_, L, R>,
) -> Result<usize, OperationError> {
    note_lanes();
    let ValueRows {
        left: lside,
        right: rside,
        ahead,
        gather,
        ..
    } = vr;
    let m = 1 + next.len();
    let (mut la, mut ra) = ([p1.left.0; LANES], [p1.right.0; LANES]);
    for (k, p) in next.iter().enumerate() {
        (la[k + 1], ra[k + 1]) = (p.left.0, p.right.0);
        ahead.rows[k] = (i + 1 + k, *p);
    }
    (ahead.got, ahead.held) = (0, m - 1);
    let (lays, rays) = match lay {
        Lay::Left => (true, false),
        Lay::Right => (false, true),
        Lay::Both => (true, true),
    };
    let (ls, lst) = lside.read_lanes::<false, _, _, _>(isa, row.left, row.node_idx, &la[..m], lays, sum);
    let (rs, rst) = rside.read_lanes::<true, _, _, _>(isa, row.right, row.node_idx, &ra[..m], rays, sum);
    let track = (0..m).any(|k| lst[k].2 || rst[k].2);
    let check = (0..m).any(|k| !spans_exact::<S>((lst[k].0, lst[k].1), (rst[k].0, rst[k].1)));
    let (sums, flags) = (&mut *ahead.sums, &mut *ahead.flags);
    let (lrow, rrow) = (lside.row(ls), rside.row(rs));
    let (lone, rone) = (
        Shared {
            vals: lrow.vals,
            dead: lrow.dead,
        },
        Shared {
            vals: rrow.vals,
            dead: rrow.dead,
        },
    );
    let (llaid, rlaid) = (
        Laid {
            vals: &*lside.lanes,
            marks: &*lside.marks,
        },
        Laid {
            vals: &*rside.lanes,
            marks: &*rside.marks,
        },
    );
    let out = (m, sums, flags);
    let (ctx, level) = (row.ctx, row.g_level);
    match lay {
        Lay::Left => match gather.rows(
            true,
            if rside.fixed { 0 } else { ra[0] },
            rrow,
            ctx,
            level,
            &mut *row.g_pairs_scratch,
        ) {
            Some(rg) => lanes_by((track, check), sum, (llaid, rg), out, eng, row),
            None => lanes_by((track, check), sum, (llaid, rone), out, eng, row),
        },
        Lay::Right => match gather.rows(
            false,
            if lside.fixed { 0 } else { la[0] },
            lrow,
            ctx,
            level,
            &mut *row.g_pairs_scratch,
        ) {
            Some(lg) => lanes_by((track, check), sum, (lg, rlaid), out, eng, row),
            None => lanes_by((track, check), sum, (lone, rlaid), out, eng, row),
        },
        Lay::Both => lanes_by((track, check), sum, (llaid, rlaid), out, eng, row),
    }
}

/// A side's floats for the [`LANES`] rows of a block, as [`lane_values`]
/// reads them.
trait Lanes: Copy {
    /// Cell `i`'s floats, one a lane, and its dead marks, bit `k` for
    /// lane `k`, read by pair `w` of the walk of the level's column pairs.
    /// Every pair field of the level is a cell.
    fn at(self, i: usize, w: usize) -> ([f64; LANES], u8);
}

/// One row every lane reads.
#[derive(Clone, Copy)]
struct Shared<'r> {
    vals: &'r [f64],
    dead: &'r [u8],
}

/// Rows laid side by side ([`ValueSide::lay`]).
#[derive(Clone, Copy)]
struct Laid<'r> {
    vals: &'r [f64],
    marks: &'r [u8],
}

impl Lanes for Shared<'_> {
    #[inline(always)]
    fn at(self, i: usize, _w: usize) -> ([f64; LANES], u8) {
        // Safety: every pair field is below its side's row width
        // (`row_width`), and a row holds a float and a mark for each.
        let (v, d) = unsafe { (*self.vals.get_unchecked(i), *self.dead.get_unchecked(i)) };
        ([v; LANES], 0u8.wrapping_sub(d))
    }
}

impl Lanes for Laid<'_> {
    #[inline(always)]
    fn at(self, i: usize, _w: usize) -> ([f64; LANES], u8) {
        // Safety: as for `Shared`; laid rows hold `LANES` floats and one
        // mark for each cell of a row.
        unsafe {
            (
                self.vals
                    .as_ptr()
                    .add(i * LANES)
                    .cast::<[f64; LANES]>()
                    .read(),
                *self.marks.get_unchecked(i),
            )
        }
    }
}

/// One row every lane reads, gathered ([`Gather`]).
#[derive(Clone, Copy)]
struct Gathered<'r> {
    vals: &'r [f64],
    dead: &'r [u8],
}

impl Lanes for Gathered<'_> {
    #[inline(always)]
    fn at(self, _i: usize, w: usize) -> ([f64; LANES], u8) {
        // Safety: the walk reads as many pairs as the gather holds floats
        // and marks, the level's column pairs.
        let (v, d) = unsafe { (*self.vals.get_unchecked(w), *self.dead.get_unchecked(w)) };
        ([v; LANES], 0u8.wrapping_sub(d))
    }
}

/// [`lane_values`] where a cell of the rows is dead (`track`) and where a
/// product of them may not be its float (`check`).
#[inline(always)]
fn lanes_by<A: Lanes, B: Lanes, L: ChildLookup, R: ChildLookup, S: RowSum>(
    (track, check): (bool, bool),
    sum: &mut S,
    (l, r): (A, B),
    out: (usize, &mut [f64], &mut [u8]),
    eng: &Engine,
    row: WholeRow<'_, '_, L, R>,
) -> Result<usize, OperationError> {
    by_flag!(track, |TRACK| by_flag!(check, |CHECK| {
        lane_values::<TRACK, CHECK, _, _, _, _, _>(sum, l, r, out, eng, row)
    }))
}

/// [`block_rows`]' sums: the block's `m` rows, the lanes of `l` and `r`,
/// summed column by column, each cell's products in the order
/// [`one_pair_row_values`] adds them; the first row's cells appended, the
/// others' sums and flags held in `sums` and `flags`, a row's width each.
/// `TRACK` where a cell of the rows is dead, and `CHECK` where a product
/// of them may not be its float.
#[inline(always)]
fn lane_values<
    const TRACK: bool,
    const CHECK: bool,
    A: Lanes,
    B: Lanes,
    L: ChildLookup,
    R: ChildLookup,
    S: RowSum,
>(
    sum: &mut S,
    l: A,
    r: B,
    (m, sums, flags): (usize, &mut [f64], &mut [u8]),
    eng: &Engine,
    row: WholeRow<'_, '_, L, R>,
) -> Result<usize, OperationError> {
    let cell = LaneCell::<TRACK, CHECK, A, B> {
        lanes: (l, r),
        w: 0,
        rows: (m, sums, flags),
        width: row.ctx.g_width,
    };
    let every = Span(0, row.ctx.g_width);
    row_cells::<false, _, _, _, _>(sum, eng, &[], (row, every), cell)
}

/// [`lane_sum`] as a [`CellSum`], `w` the pairs of the block summed so far.
struct LaneCell<'s, const TRACK: bool, const CHECK: bool, A, B> {
    lanes: (A, B),
    w: usize,
    rows: (usize, &'s mut [f64], &'s mut [u8]),
    width: usize,
}

impl<const TRACK: bool, const CHECK: bool, A: Lanes, B: Lanes, S: RowSum> CellSum<S>
    for LaneCell<'_, TRACK, CHECK, A, B>
{
    #[inline(always)]
    fn sum(&mut self, _: &S, _: &[u32], j: usize, g: &[ChildPair]) -> (f64, bool, bool) {
        let (m, sums, flags) = &mut self.rows;
        let rows = (*m, &mut **sums, &mut **flags);
        lane_sum::<TRACK, CHECK, _, _, S>(self.lanes, &mut self.w, g, rows, (self.width, j))
    }
}

/// The sums of column `j`'s pairs `g` in the `m` rows of [`lane_values`],
/// the `w`th pair onward of the block: the sums and flags of the rows
/// after the first held in `sums` and `flags`, the first's sum returned
/// with whether a pair of it is live and whether each product is its float.
#[inline(always)]
fn lane_sum<const TRACK: bool, const CHECK: bool, A: Lanes, B: Lanes, S: RowSum>(
    (l, r): (A, B),
    w: &mut usize,
    g: &[ChildPair],
    (m, sums, flags): (usize, &mut [f64], &mut [u8]),
    (width, j): (usize, usize),
) -> (f64, bool, bool) {
    let (mut acc, mut live, mut bad) = ([0.0f64; LANES], if TRACK { 0u8 } else { u8::MAX }, 0u8);
    for q in g {
        let (a, da) = l.at(q.left.0 as usize, *w);
        let (b, db) = r.at(q.right.0 as usize, *w);
        *w += 1;
        for k in 0..LANES {
            let (p, ok) = S::times(a[k], b[k]);
            acc[k] += p;
            if CHECK {
                bad |= u8::from(!ok) << k;
            }
        }
        if TRACK {
            live |= !(da | db);
        }
    }
    for k in 1..m {
        sums[(k - 1) * width + j] = acc[k];
        flags[(k - 1) * width + j] = (((live >> k) & 1) * LIVE) | (((bad >> k) & 1) * INEXACT);
    }
    (acc[0], live & 1 != 0, bad & 1 == 0)
}

/// [`sum_row`] on a row a block summed ahead ([`block_rows`]): its cells'
/// sums and flags `sums` and `flags` appended in column order, charged as
/// [`one_pair_row_values`] charges them.
#[inline(always)]
fn ahead_row<L: ChildLookup, R: ChildLookup, S: RowSum>(
    sum: &mut S,
    sums: &[f64],
    flags: &[u8],
    eng: &Engine,
    row: WholeRow<'_, '_, L, R>,
) -> Result<usize, OperationError> {
    let every = Span(0, row.ctx.g_width);
    row_cells::<false, _, _, _, _>(sum, eng, &[], (row, every), AheadCell(sums, flags))
}

/// A row's cell sums and flags summed ahead, as a [`CellSum`].
struct AheadCell<'s>(&'s [f64], &'s [u8]);

impl<S: RowSum> CellSum<S> for AheadCell<'_> {
    #[inline(always)]
    fn sum(&mut self, _: &S, _: &[u32], j: usize, _: &[ChildPair]) -> (f64, bool, bool) {
        (self.0[j], self.1[j] & LIVE != 0, self.1[j] & INEXACT == 0)
    }
}

/// [`sum_row`] on a row of f pairs against one-pair columns, its products
/// read off the grids, [`SUM_COLUMNS`] columns at a time.
#[inline(always)]
fn ones_row<'c, L: ChildLookup, R: ChildLookup, S: RowSum, C: Columns<'c>>(
    sum: &mut S,
    (ones, cols, any_dead): (&[ChildPair], C, bool),
    eng: &Engine,
    row: WholeRow<'_, '_, L, R>,
) -> Result<usize, OperationError> {
    let WholeRow {
        row_base,
        f_pairs,
        node_idx,
        left,
        right,
        gate,
        ..
    } = row;
    let width = cols.len();
    debug_assert_eq!(ones.len(), width);
    let (mut due_at, mut due) = (gate.due_in(), gate.due_in());
    // Not zeroed whole: a row is often a few columns wide, where clearing
    // both buffers took more instructions than summing the row.
    let mut sums = [MaybeUninit::<f64>::uninit(); SUM_COLUMNS];
    let mut flags = [MaybeUninit::<u8>::uninit(); SUM_COLUMNS];
    let mut j0 = 0;
    while j0 < width {
        let block = &ones[j0..width.min(j0 + SUM_COLUMNS)];
        let n = block.len();
        let (sums, flags) = (filled(&mut sums[..n], 0.0), filled(&mut flags[..n], 0));
        for p1 in f_pairs {
            add_grid(
                sum,
                (&mut *sums, &mut *flags),
                block,
                node_idx,
                (left, right),
                (p1.left.0, p1.right.0),
            );
        }
        flush_ones_block(
            sum,
            eng,
            (node_idx, row_base, cols.from(j0)),
            (f_pairs, block, any_dead),
            (&*sums, &*flags),
            (left, right),
            (gate, &mut due_at, &mut due),
        )?;
        j0 += n;
    }
    gate.add_short(due_at - due);
    Ok(width)
}

/// `cells`, each written `v`, as initialized.
#[inline(always)]
fn filled<T: Copy>(cells: &mut [MaybeUninit<T>], v: T) -> &mut [T] {
    for c in cells.iter_mut() {
        c.write(v);
    }
    // Safety: every element was written above, and `MaybeUninit<T>` has
    // the layout of `T`.
    unsafe { &mut *(cells as *mut [MaybeUninit<T>] as *mut [T]) }
}

/// [`sum_row`] on a row of f pairs against one-pair columns `ones`, the
/// row's sums in `vr`, each f pair's products read off its child rows where
/// reading them reads at most [`VALUE_ROW_READS`] cells a column, and
/// always where the rows are read through a class's `cuts`, `read` then
/// holding `ones` renumbered into them; up to a [`BLOCK`] of such f pairs
/// at a time on a level with a side's rows for them.
#[inline(always)]
fn ones_row_values<'c, I: Isa, L: ChildLookup, R: ChildLookup, S: RowSum, C: Columns<'c>>(
    isa: I,
    sum: &mut S,
    (ones, cols, any_dead): (&[ChildPair], C, bool),
    (read, cuts): (&[ChildPair], (Cut<'_>, Cut<'_>)),
    vr: &mut ValueRows<'_>,
    eng: &Engine,
    row: WholeRow<'_, '_, L, R>,
) -> Result<usize, OperationError> {
    let WholeRow {
        row_base,
        f_pairs,
        node_idx,
        left,
        right,
        gate,
        ..
    } = row;
    let width = cols.len();
    let k = f_pairs.len();
    debug_assert_eq!(ones.len(), width);
    let ValueRows {
        left: lside,
        right: rside,
        sums,
        flags,
        ..
    } = vr;
    let (sums, flags) = (&mut sums[..width], &mut flags[..width]);
    sums.fill(0.0);
    flags.fill(0);
    let cut = cuts.0.class != NO_SLOT || cuts.1.class != NO_SLOT;
    let reads = |lside: &ValueSide<'_>, rside: &ValueSide<'_>, p: &ChildPair| {
        cut || lside.cost(p.left.0) + rside.cost(p.right.0) <= VALUE_ROW_READS * width || eager()
    };
    let mut at = 0;
    while at < k {
        let m = (k - at).min(BLOCK);
        let block = f_pairs
            .get(at..at + m)
            .filter(|b| m > 1 && lside.spares == BLOCK && b.iter().all(|p| reads(lside, rside, p)));
        if let Some(block) = block {
            note_block();
            let sides = (&mut *lside, &mut *rside);
            let (rows, out) = ((left, right, &*node_idx), (&mut *sums, &mut *flags));
            let read = (read, cuts);
            match block.len() {
                BLOCK => add_read_block::<BLOCK, _, _, _, _>(isa, sum, sides, block, rows, out, read),
                3 => add_read_block::<3, _, _, _, _>(isa, sum, sides, block, rows, out, read),
                _ => add_read_block::<2, _, _, _, _>(isa, sum, sides, block, rows, out, read),
            }
            at += m;
            continue;
        }
        let p1 = &f_pairs[at];
        at += 1;
        let (a, b) = (p1.left.0, p1.right.0);
        if !reads(lside, rside, p1) {
            add_grid(sum, (sums, flags), ones, node_idx, (left, right), (a, b));
            continue;
        }
        lside.unpin();
        rside.unpin();
        let ls = lside.read::<false, _, _, _>(isa, left, node_idx, a, cuts.0, sum);
        let rs = rside.read::<true, _, _, _>(isa, right, node_idx, b, cuts.1, sum);
        let (l, r) = (lside.row(ls), rside.row(rs));
        let (track, check) = (l.any_dead || r.any_dead, !rows_exact::<S>(l, r));
        isa.add_pairs::<1, S>((track, check), (sums, flags), read, ([l], [r]));
    }
    let (mut due_at, mut due) = (gate.due_in(), gate.due_in());
    flush_ones_block(
        sum,
        eng,
        (node_idx, row_base, cols),
        (f_pairs, ones, any_dead),
        (sums, flags),
        (left, right),
        (gate, &mut due_at, &mut due),
    )?;
    gate.add_short(due_at - due);
    Ok(width)
}

/// The `N` f pairs `block` of [`ones_row_values`] added to the row's sums
/// `out` over the columns' pairs `read`, their child rows read through
/// `cuts` into the sides' last slots.
#[inline(always)]
fn add_read_block<const N: usize, I: Isa, L: ChildLookup, R: ChildLookup, S: RowSum>(
    isa: I,
    sum: &S,
    (lside, rside): (&mut ValueSide<'_>, &mut ValueSide<'_>),
    block: &[ChildPair],
    (left, right, node_idx): (&L, &R, &[u32]),
    out: (&mut [f64], &mut [u8]),
    (ones, cuts): (&[ChildPair], (Cut<'_>, Cut<'_>)),
) {
    lside.unpin();
    rside.unpin();
    let (mut ls, mut rs) = ([0usize; N], [0usize; N]);
    for (x, p) in block.iter().enumerate() {
        ls[x] = lside.read::<false, _, _, _>(isa, left, node_idx, p.left.0, cuts.0, sum);
        rs[x] = rside.read::<true, _, _, _>(isa, right, node_idx, p.right.0, cuts.1, sum);
    }
    let (l, r) = (ls.map(|s| lside.row(s)), rs.map(|s| rside.row(s)));
    let track = l.iter().chain(&r).any(|x| x.any_dead);
    let check = (0..N).any(|x| !rows_exact::<S>(l[x], r[x]));
    isa.add_pairs::<N, S>((track, check), out, ones, (l, r));
}

/// Add f pair `(a, b)`'s product to each one-pair column's sum, read off
/// the grids; a column without pairs is skipped.
#[inline(always)]
fn add_grid<L: ChildLookup, R: ChildLookup, S: RowSum>(
    sum: &S,
    (sums, flags): (&mut [f64], &mut [u8]),
    ones: &[ChildPair],
    node_idx: &[u32],
    (left, right): (&L, &R),
    (a, b): (u32, u32),
) {
    let (lrow, rrow) = (left.row(a), right.row(b));
    for ((s, f), q) in sums.iter_mut().zip(flags.iter_mut()).zip(ones) {
        if q.left.0 == DEAD_COLUMN {
            continue;
        }
        let lc = left.get_in_view(node_idx, lrow, q.left.0);
        if left.kills() && lc == NO_PRODUCT {
            continue;
        }
        let rc = right.get_in_view(node_idx, rrow, q.right.0);
        if right.kills() && rc == NO_PRODUCT {
            continue;
        }
        let (p, ok) = sum.product(lc, rc);
        *s += p;
        *f |= if S::CHECKED && !ok {
            LIVE | INEXACT
        } else {
            LIVE
        };
    }
}

/// Add an f pair's product to each one-pair column's sum, read off its
/// child rows `l` and `r`: a dead cell's zero adds nothing, and a column
/// without pairs reads the rows' last floats. `TRACK` where a cell of the
/// rows is dead, and `CHECK` where a product of them may not be its float.
/// Not [`add_block`] of one pair, which runs up to 0.8% more instructions
/// on float networks.
#[inline(always)]
fn add_values<const TRACK: bool, const CHECK: bool, S: RowSum>(
    sums: &mut [f64],
    flags: &mut [u8],
    ones: &[ChildPair],
    l: RowFloats<'_>,
    r: RowFloats<'_>,
) {
    let (sl, sr) = (l.vals.len() - 1, r.vals.len() - 1);
    for ((s, f), q) in sums.iter_mut().zip(flags.iter_mut()).zip(ones) {
        let (i, t) = ((q.left.0 as usize).min(sl), (q.right.0 as usize).min(sr));
        // Safety: `i <= sl` and `t <= sr`, and each row holds a float and a
        // mark for its child row's cells and one past them.
        let (a, b) = unsafe { (*l.vals.get_unchecked(i), *r.vals.get_unchecked(t)) };
        let (p, ok) = S::times(a, b);
        *s += p;
        let live = if TRACK {
            // Safety: as above.
            LIVE ^ unsafe { *l.dead.get_unchecked(i) | *r.dead.get_unchecked(t) }
        } else {
            LIVE
        };
        *f |= if CHECK && !ok { live | INEXACT } else { live };
    }
}

/// Add the products of `N` f pairs to each one-pair column's sum, read off
/// their child rows `l` and `r`: each column's sum loaded and stored once,
/// its products added in the pairs' order. A dead cell's zero adds nothing,
/// and a column without pairs reads the rows' last floats. `TRACK` where a
/// cell of the rows is dead, and `CHECK` where a product of them may not be
/// its float.
#[inline(always)]
fn add_block<const TRACK: bool, const CHECK: bool, const N: usize, S: RowSum>(
    sums: &mut [f64],
    flags: &mut [u8],
    ones: &[ChildPair],
    l: [RowFloats<'_>; N],
    r: [RowFloats<'_>; N],
) {
    let (sl, sr) = (l[0].vals.len() - 1, r[0].vals.len() - 1);
    debug_assert!(
        l.iter().all(|x| x.vals.len() == sl + 1 && x.dead.len() == sl + 1)
            && r.iter().all(|x| x.vals.len() == sr + 1 && x.dead.len() == sr + 1)
    );
    let (lv, rv) = (l.map(|x| x.vals), r.map(|x| x.vals));
    let (ld, rd) = (l.map(|x| x.dead), r.map(|x| x.dead));
    for ((s, f), q) in sums.iter_mut().zip(flags.iter_mut()).zip(ones) {
        let (i, t) = ((q.left.0 as usize).min(sl), (q.right.0 as usize).min(sr));
        let (mut acc, mut fl) = (*s, *f);
        for k in 0..N {
            // Safety: `i <= sl` and `t <= sr`; each row holds a float and a
            // mark for its child row's cells and one past them, and each row
            // of a side as many as the first.
            let (a, b) = unsafe { (*lv[k].get_unchecked(i), *rv[k].get_unchecked(t)) };
            let (p, ok) = S::times(a, b);
            acc += p;
            let live = if TRACK {
                // Safety: as above.
                LIVE ^ unsafe { *ld[k].get_unchecked(i) | *rd[k].get_unchecked(t) }
            } else {
                LIVE
            };
            fl |= if CHECK && !ok { live | INEXACT } else { live };
        }
        (*s, *f) = (acc, fl);
    }
}

/// Fold the cell at `pos`, the f pairs `f_pairs` against the column pairs
/// `g`, through `sum`'s cell sink, its pairs in the order the row loop
/// walks them: a cell whose float sum a checked sum cannot hold.
#[inline(never)]
fn refold<L: ChildLookup, R: ChildLookup, S: RowSum>(
    sum: &mut S,
    eng: &Engine,
    (node_idx, pos): (&mut [u32], usize),
    (f_pairs, g): (&[ChildPair], &[ChildPair]),
    (left, right): (&L, &R),
) -> Result<(), OperationError> {
    let cells = sum.cells();
    let start = cells.begin();
    for p1 in f_pairs {
        for q in g {
            let lc = left.get_viewed(node_idx, p1.left.0, q.left.0);
            if left.kills() && lc == NO_PRODUCT {
                continue;
            }
            let rc = right.get_viewed(node_idx, p1.right.0, q.right.0);
            if !right.kills() || rc != NO_PRODUCT {
                cells.pair(eng, lc, rc)?;
            }
        }
    }
    cells.end(eng, node_idx, pos, start)
}
