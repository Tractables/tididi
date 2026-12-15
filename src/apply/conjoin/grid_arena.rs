//! The flat product-grid arena: where each level's grid lives, and how space
//! for it is claimed and reclaimed.
//!
//! Every level's product grid is a slice of one flat `Vec<u32>`: cell `(i, j)`
//! of level `t` sits at `base(t) + i * g_width[t] + j` and holds the output index
//! for `f[i] ∧ g[j]`, or `NO_PRODUCT` where that product was zero. `u32` rather
//! than `u16` because widths pass 65 535.
//!
//! The arena has two shapes:
//!
//! * Pre-planned — no level can go sparse, so every level's base is computed
//!   up front and the slab is sized once. Nothing is ever reclaimed: the whole
//!   layout is live until the apply ends.
//! * Bumping — some level may take the sparse route and skip its grid, so
//!   space is claimed level by level and released again as soon as a level's
//!   single parent has consumed it. This caps the slab at the live frontier
//!   instead of the sum of every densified level.
//!
//! Correctness of the reclaim rests on the single-consumer invariant: each
//! vtree node's grid is read by exactly its one parent and is dead afterwards,
//! so a region is freed exactly once and never while still read. The root grid
//! is never freed (the root has no parent) and is the only grid the output
//! computation reads. Reused regions are always `NO_PRODUCT`-filled before use.
//!
//! A cell holds a meaningful value only where its producer wrote
//! one. The dense routes fill a level's whole grid, `NO_PRODUCT` included; the sparse
//! route writes only the cells its scatter produced and leaves the rest as
//! whatever the region's previous tenant left. So a read is sound only for a
//! level whose grid was materialized — which is what
//! [`GridArena::materialized`] returns and what every consumer goes through.

use crate::Engine;
use super::{OperationError, NO_PRODUCT};
use super::budget::try_resize_dead;
use std::mem::MaybeUninit;
use super::products::{ProductEntry, FNodeIdx, GNodeIdx, ProductNodeIdx};

/// Bytes per slab cell.
const CELL_BYTES: u64 = std::mem::size_of::<u32>() as u64;

/// The cells of an `f_width` by `g_width` grid, or `OverBudget` where the
/// count passes `usize`, which no slab holds. On a 32-bit target two widths
/// of 65 536 reach it, and the wrapped product claimed a grid too small for
/// the cells written into it.
pub(super) fn grid_cells(f_width: usize, g_width: usize) -> Result<usize, OperationError> {
    f_width.checked_mul(g_width).ok_or(OperationError::OverBudget)
}

/// Offset of a level's grid within the arena's flat slab.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct GridBase(usize);

impl GridBase {
    /// The offset as an index into the slab.
    pub(super) fn idx(self) -> usize { self.0 }
}

/// A stretch of the slab that is not currently any level's grid.
#[derive(Clone, Copy)]
struct Region {
    base: GridBase,
    len: usize,
}

/// The state of a layout that claims and releases space as the sweep proceeds.
#[derive(Default)]
struct Bump {
    /// The frontier: no cell past it has been claimed.
    end: usize,
    /// Released regions below the frontier, reused best-fit.
    free: Vec<Region>,
}

/// The flat product-grid slab and every level's claim on it.
#[derive(Default)]
pub(super) struct GridArena {
    cells: Vec<u32>,
    /// Each level's grid base, `None` while the level has no grid and its
    /// consumers must go through its product list.
    grids: Vec<Option<GridBase>>,
    /// The bump allocator's state; `None` on a pre-planned layout.
    bump: Option<Bump>,
    /// The end of a pre-planned layout.
    planned: usize,
}

impl GridArena {

    pub(super) fn reset(
        &mut self, eng: &Engine, sparse: bool, n: usize, f_widths: &[usize], g_widths: &[usize],
        cone: super::setup::Cone<'_>,
    ) -> Result<(), OperationError> {
        // A level outside `cone` is read by no other level, and its entry is
        // never read.
        if self.grids.len() < n {
            self.grids.resize(n, None);
        }
        let mut bump = self.bump.take().unwrap_or_default();
        bump.end = 0;
        bump.free.clear();
        if sparse {
            for i in cone.nodes() {
                self.grids[i] = None;
            }
            self.bump = Some(bump);
        } else {
            let mut cursor: usize = 0;
            for i in cone.nodes() {
                self.grids[i] = Some(GridBase(cursor));
                let cells = grid_cells(f_widths[i], g_widths[i])?;
                cursor = cursor.checked_add(cells).ok_or(OperationError::OverBudget)?;
            }
            try_resize_dead(eng, &mut self.cells, cursor)?;
            self.planned = cursor;
        }
        Ok(())
    }

    /// Ready level `t`, which [`reset`](Self::reset) did not, for `cells`
    /// cells: no grid while bumping, else a grid past the layout's end.
    pub(super) fn lay_out(&mut self, eng: &Engine, t: usize, cells: usize) -> Result<(), OperationError> {
        if self.bump.is_some() {
            self.grids[t] = None;
            return Ok(());
        }
        let end = self.planned.checked_add(cells).ok_or(OperationError::OverBudget)?;
        // Amortized: a forced walk lays out one small grid per level to the root.
        let more = end.saturating_sub(self.cells.len());
        eng.limits().reserve(&mut self.cells, more)?;
        try_resize_dead(eng, &mut self.cells, end)?;
        self.grids[t] = Some(GridBase(self.planned));
        self.planned = end;
        Ok(())
    }

    pub(super) fn buffers(&mut self, visit: &mut dyn FnMut(&mut dyn crate::execution::pool::Scratch)) {
        visit(&mut self.cells);
        visit(&mut self.grids);
        if let Some(bump) = &mut self.bump { visit(&mut bump.free); }
    }

    /// True when levels claim space as they are reached — the one behavioural
    /// difference the sweep still has to ask about, because a level's live
    /// count is only maintained (and only read) in that shape.
    pub(super) fn is_bump(&self) -> bool {
        self.bump.is_some()
    }

    /// The flat slab every grid is a slice of.
    pub(super) fn slab(&self) -> &[u32] {
        &self.cells
    }

    /// The flat slab, for a producer writing its level's cells.
    pub(super) fn slab_mut(&mut self) -> &mut [u32] {
        &mut self.cells
    }

    /// Level `t`'s grid base, or `None` if it has none — the one way to learn
    /// whether a level's cells may be read.
    pub(super) fn materialized(&self, t: usize) -> Option<GridBase> {
        self.grids[t]
    }

    /// True when level `t` has no grid, so consumers must go through its
    /// product list.
    pub(super) fn is_sparse(&self, t: usize) -> bool {
        self.grids[t].is_none()
    }

    /// Record that level `t`'s grid has been materialized by a producer.
    pub(super) fn set_dense(&mut self, t: usize, base: GridBase) {
        self.grids[t] = Some(base);
    }

    /// Record that level `t` has no grid.
    pub(super) fn set_sparse(&mut self, t: usize) {
        self.grids[t] = None;
    }

    /// Claim `cells` of slab for level `t`, `NO_PRODUCT`-filled where the
    /// frontier grew.
    pub(super) fn alloc(
        &mut self,
        eng: &Engine,
        t: usize,
        cells: usize,
    ) -> Result<GridBase, OperationError> {
        let base = self.claim(eng, t, cells)?;
        let end = self.bump.as_ref().map_or(0, |b| b.end);
        try_resize_dead(eng, &mut self.cells, end)?;
        Ok(base)
    }

    /// Claim `cells` of slab for level `t`, for a producer that writes its
    /// grid through the row loop ([`run_level_rows`]), and leave the cells
    /// past the slab's end unwritten: the row loop extends the slab over
    /// each row as it reaches it, which writes the row's cells once.
    ///
    /// The capacity is reserved here, so the extension never reallocates.
    /// A grid claimed whole and filled whole was written twice, once by the
    /// fill and once by its row, and an operation stopped inside a wide
    /// level paid for the whole grid, every page of it new, when its rows
    /// had reached a few: a level of 24579 by 24579 cells, 2.4 GB, cost the
    /// stopped operations that reached it most of their time.
    ///
    /// Pre-planned, that is a lookup: the base was decided at setup. Bumping,
    /// a freed region is reused when one fits (best-fit, to curb
    /// fragmentation) and the frontier grows only on a miss.
    ///
    /// [`run_level_rows`]: super::cell::rows::run_level_rows
    pub(super) fn claim(
        &mut self,
        eng: &Engine,
        t: usize,
        cells: usize,
    ) -> Result<GridBase, OperationError> {
        let Some(bump) = &mut self.bump else {
            return Ok(self.grids[t].expect("a pre-planned layout grids every level"));
        };
        // A grid claimed before is written out by the time the next level
        // claims, its level being built in between; this keeps every freed
        // region inside the slab whatever happens between two claims.
        try_resize_dead(eng, &mut self.cells, bump.end)?;
        if cells == 0 {
            // Zero-width grid: never read or freed meaningfully; hand
            // out the cursor without growing.
            return Ok(GridBase(bump.end));
        }
        // Best-fit: smallest free region that still fits. <500 regions,
        // so linear.
        let mut best: Option<usize> = None;
        for (i, r) in bump.free.iter().enumerate() {
            if r.len >= cells && best.is_none_or(|b| r.len < bump.free[b].len) {
                best = Some(i);
            }
        }
        if let Some(i) = best {
            let Region { base, len } = bump.free[i];
            if len == cells {
                bump.free.swap_remove(i);
            } else {
                bump.free[i] = Region { base: GridBase(base.0 + cells), len: len - cells };
            }
            return Ok(base);
        }
        let base = bump.end;
        bump.end = base.checked_add(cells).ok_or(OperationError::OverBudget)?;
        // The frontier grows a level at a time, so the slab doubles.
        // Reserved exactly, it was reallocated at every level that missed the
        // free list, and the allocator copied the whole slab each time: tens
        // of copies of a slab of hundreds of megabytes on a large network.
        // Doubling maps a block twice the slab's size while the old one is
        // still mapped, so it is taken only when that block fits in half the
        // memory headroom. Nearer the cap the slab grows exactly: a doubled
        // block there can be refused where the frontier itself fits, and its
        // spare capacity would hold address space the apply needs elsewhere.
        let cap = self.cells.capacity();
        if bump.end > cap {
            let lim = eng.limits();
            let doubled = cap.saturating_mul(2).max(bump.end);
            let fits = lim.headroom_short_of((doubled as u64).saturating_mul(CELL_BYTES).saturating_mul(2)).is_none();
            let target = if fits { doubled } else { bump.end };
            let additional = target - self.cells.len();
            lim.reserve_exact(&mut self.cells, additional)?;
        }
        Ok(GridBase(base))
    }

    /// Write out level grids claimed by [`claim`](Self::claim) up to `end`,
    /// for a producer that writes its grid other than through the row loop.
    pub(super) fn fill_to(&mut self, eng: &Engine, end: usize) -> Result<(), OperationError> {
        try_resize_dead(eng, &mut self.cells, end)
    }

    /// The slab itself, for the row loop, which extends it over a grid
    /// claimed by [`claim`](Self::claim) a row at a time.
    pub(super) fn slab_vec(&mut self) -> &mut Vec<u32> {
        &mut self.cells
    }

    /// Return a consumed region, coalescing with physically adjacent free
    /// regions to limit fragmentation, and moving the frontier back over a
    /// region that ends at it. A no-op on a pre-planned layout, which owns one
    /// contiguous block and must not be freed piecemeal.
    pub(super) fn free(&mut self, base: GridBase, cells: usize) {
        let Some(bump) = &mut self.bump else { return };
        if cells == 0 { return; }
        let free = &mut bump.free;
        let mut region = Region { base, len: cells };
        // Repeatedly absorb a neighbor on either side (at most a left and a right).
        let mut merged = true;
        while merged {
            merged = false;
            for i in 0..free.len() {
                let n = free[i];
                if n.base.0 + n.len == region.base.0 {
                    region = Region { base: n.base, len: region.len + n.len };
                } else if region.base.0 + region.len == n.base.0 {
                    region.len += n.len;
                } else {
                    continue;
                }
                free.swap_remove(i);
                merged = true;
                break;
            }
        }
        if region.base.0 + region.len == bump.end {
            bump.end = region.base.0;
        } else {
            free.push(region);
        }
    }

    /// Release child level `v`'s grid (if it has one) and mark it ungridded, so
    /// its region can be reused and no dangling base remains.
    pub(super) fn free_child(&mut self, v: usize, f_width: usize, g_width: usize) {
        if !self.is_bump() { return; }
        if let Some(base) = self.materialized(v) {
            // A materialized grid was claimed at this size, which fits.
            self.free(base, f_width * g_width);
            self.set_sparse(v);
        }
    }

    /// Ensure level `ti` has a grid: claim space, `NO_PRODUCT`-fill it, and populate it
    /// from `product_list` (which the caller has already built).
    pub(super) fn ensure_grid(
        &mut self,
        eng: &Engine,
        ti: usize, f_width: usize, g_width: usize,
        product_list: &[ProductEntry],
    ) -> Result<(), OperationError> {
        if !self.is_sparse(ti) { return Ok(()); }
        let cells = grid_cells(f_width, g_width)?;
        let base = self.alloc(eng, ti, cells)?.idx();
        self.set_dense(ti, GridBase(base));
        let slab = self.slab_mut();
        slab[base..base + cells].fill(NO_PRODUCT);
        for &ProductEntry { f_idx, g_idx, prod_idx } in product_list {
            slab[base + f_idx.idx() * g_width + g_idx.idx()] = prod_idx.0;
        }
        Ok(())
    }

    /// Append level `ti`'s live cells to `product_list`, scanning its grid.
    pub(super) fn scan_product_list(
        &self,
        eng: &Engine,
        ti: usize, f_width: usize, g_width: usize,
        product_list: &mut Vec<ProductEntry>,
    ) -> Result<(), OperationError> {
        let lim = eng.limits();
        let base = self.materialized(ti).expect("a product list is scanned from a materialized grid").idx();
        let slab = self.slab();
        for i in 0..f_width {
            for j in 0..g_width {
                let idx = slab[base + i * g_width + j];
                if idx != NO_PRODUCT {
                    lim.try_push(product_list, ProductEntry {
                        f_idx: FNodeIdx(i as u32),
                        g_idx: GNodeIdx(j as u32),
                        prod_idx: ProductNodeIdx(idx),
                    })?;
                }
            }
        }
        Ok(())
    }
}

/// A row loop with a grid row an f row opens a grid of at most this many
/// cells in one call ahead of its rows, and a larger one a row at a time,
/// so that the row being written stays in cache.
pub(super) const OPEN_GRID_MAX_CELLS: usize = 1 << 16;

/// Make `start..end` of `slab` a row of `NO_PRODUCT` cells, extending the
/// slab over it ([`extend_slab`]) or filling what an earlier grid left.
///
/// Out of line: inlined, the reset's code changed the code of the cell walk
/// that follows it in the streaming and pair-row loops, and with it one
/// network's instructions by 2% with no change in its work. The general
/// row loop resets its rows inline, where the call a row cost more.
#[inline(never)]
pub(super) fn open_row(slab: &mut Vec<u32>, start: usize, end: usize) {
    if !extend_slab(slab, start, end) {
        mark_dead(&mut slab[start..end]);
    }
}

/// Reset `cells` to `NO_PRODUCT`.
///
/// Most product grids and rows have a few cells, and a `fill` of a length
/// the compiler cannot see is a call to `memset`. Up to eight cells are
/// written here as two four-cell stores that overlap, or three single
/// stores below four cells; a longer run is a `fill`.
#[inline(always)]
pub(super) fn mark_dead(cells: &mut [u32]) {
    const DEAD: [u32; 4] = [NO_PRODUCT; 4];
    let n = cells.len();
    match n {
        0 => {}
        1..=3 => {
            cells[0] = NO_PRODUCT;
            cells[n / 2] = NO_PRODUCT;
            cells[n - 1] = NO_PRODUCT;
        }
        4..=8 => {
            cells[..4].copy_from_slice(&DEAD);
            cells[n - 4..].copy_from_slice(&DEAD);
        }
        _ => cells.fill(NO_PRODUCT),
    }
}

/// Extend `slab` to `end` cells, `NO_PRODUCT`-filled, and say whether all
/// of `start..end` was new: the cells of a grid claimed past the slab's end
/// are first written here, a row as the row loop reaches it, into capacity
/// the claim reserved. A range the slab already reached into holds whatever
/// an earlier grid left there.
#[inline(always)]
pub(super) fn extend_slab(slab: &mut Vec<u32>, start: usize, end: usize) -> bool {
    let len = slab.len();
    if len >= end {
        return false;
    }
    debug_assert!(slab.capacity() >= end, "a grid's claim reserves its cells");
    // A run of up to eight cells is written as `mark_dead` writes one, into
    // the spare capacity; a longer one is a `resize`.
    let n = end - len;
    if n <= 8 {
        const DEAD: [MaybeUninit<u32>; 4] = [MaybeUninit::new(NO_PRODUCT); 4];
        let cells = &mut slab.spare_capacity_mut()[..n];
        if n < 4 {
            (cells[0], cells[n / 2], cells[n - 1]) = (DEAD[0], DEAD[0], DEAD[0]);
        } else {
            cells[..4].copy_from_slice(&DEAD);
            cells[n - 4..].copy_from_slice(&DEAD);
        }
        // Safety: the `n` slots past the length were written above.
        unsafe { slab.set_len(end) };
    } else {
        fill_dead(slab, end);
    }
    len <= start
}

const _: () = assert!(NO_PRODUCT == u32::MAX, "`fill_dead` writes `NO_PRODUCT` as 0xFF bytes");

/// Extend `slab` to `end` cells, `NO_PRODUCT`-filled, within its capacity.
///
/// One `memset`: `Vec::resize` stores a cell an iteration, which cost a
/// compile whose conjunctions each grow the slab anew 0.4% of its
/// instructions.
#[inline]
pub(super) fn fill_dead(slab: &mut Vec<u32>, end: usize) {
    let len = slab.len();
    let new = &mut slab.spare_capacity_mut()[..end - len];
    // Safety: every byte of the `end - len` slots past the length is written
    // with 0xFF, which is `NO_PRODUCT` in each, so all of them are
    // initialized; the slice's bounds check holds them within capacity.
    unsafe {
        new.as_mut_ptr().write_bytes(0xFF, new.len());
        slab.set_len(end);
    }
}

/// Write `cells` at `start` of `slab`, extending it into the capacity a
/// grid's claim reserved where they reach past its end, any gap before them
/// `NO_PRODUCT`.
#[inline(always)]
pub(super) fn write_cells<const W: usize>(slab: &mut Vec<u32>, start: usize, cells: [u32; W]) {
    let end = start + W;
    let len = slab.len();
    if len >= end {
        slab[start..end].copy_from_slice(&cells);
        return;
    }
    debug_assert!(slab.capacity() >= end, "a grid's claim reserves its cells");
    if len < start {
        slab.resize(start, NO_PRODUCT);
    }
    let have = slab.len() - start;
    slab[start..].copy_from_slice(&cells[..have]);
    for (slot, &cell) in slab.spare_capacity_mut()[..W - have]
        .iter_mut()
        .zip(&cells[have..])
    {
        slot.write(cell);
    }
    // Safety: the slots up to `end` were written above.
    unsafe { slab.set_len(end) };
}

#[cfg(test)]
#[path = "tests/grid_arena.rs"]
mod tests;
