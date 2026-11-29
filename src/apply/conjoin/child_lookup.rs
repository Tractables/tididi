//! Representation-specialized child lookups for the conjunction inner loop.
//!
//! The dense emit path (`cell::process_cell`) resolves each child node by
//! a single point lookup into a flat per-level grid slab:
//! `node_idx[base + row * stride + col]`.
//!
//! This module abstracts that single lookup behind the [`ChildLookup`] trait so
//! the emit can be monomorphized per child representation:
//! - [`DenseLookup`] — the grid index. Holds no borrow (it takes the
//!   `node_idx` slab as a call argument), so it never aliases the
//!   `&mut node_idx` the emit writes its output into.
//! - [`MarginalLookup`] — the marginal-aware lookup of a level with a
//!   marginal child (below).
//! - [`CompleteLookup`] — a child level whose grid is complete: cell
//!   `(row, col)` holds node `row * stride + col`, so the lookup is
//!   arithmetic and never `NO_PRODUCT`.

/// Flat row offset `a * stride` of child node row `a` in a child grid whose rows
/// are `stride` columns wide.
///
/// Must be computed in `usize`: the child grid `node_idx` is allocated with
/// `usize` arithmetic (rows times columns), so a single child level can
/// legitimately exceed 2^32 cells. The operands `a` (`NodeIdx`, u32) and
/// `stride` (child column count, u32) would overflow a u32 multiply and silently
/// wrap — reading the wrong child node (→ wrong model count) or running off the
/// slab end (an out-of-bounds read). Widening each operand to `usize` before the multiply makes
/// the product exact on 64-bit targets at zero cost (`#[inline(always)]`).
#[inline(always)]
fn child_grid_mul(a: u32, stride: u32) -> usize {
    a as usize * stride as usize
}

/// Resolve a child node index at grid position `(row, col)`. `node_idx` is
/// the shared per-apply grid slab. Passing the slab per call rather than
/// holding a borrow keeps the dense impl free of an aliasing borrow against
/// the output writes into the same slab.
pub(super) trait ChildLookup: Copy {
    /// A child grid row resolved once. The pair walks hold `row` fixed across
    /// a run of columns — both child coordinates of a cell take their row from
    /// the same f pair — so resolving the row is hoisted out of the column
    /// loop and the per-column lookup is one add and one load.
    type Row: Copy;

    /// Resolve child row `row`, for the column loop to reuse.
    fn row(&self, row: u32) -> Self::Row;

    /// The child node at `col` of an already-resolved row.
    fn get_in_row(&self, node_idx: &[u32], row: Self::Row, col: u32) -> u32;

    /// `node_idx` and `row` rebased, where the lookup can, so the row starts
    /// the slab: [`get_in_row`](Self::get_in_row) on the pair then reads a
    /// column with one indexed load from a pointer a loop holds. The pair
    /// borrows the slab, so a walk takes it per cell, after the writes of
    /// the cell before.
    #[inline(always)]
    fn view<'a>(&self, node_idx: &'a [u32], row: Self::Row) -> (&'a [u32], Self::Row) {
        (node_idx, row)
    }

    /// [`get_in_row`](Self::get_in_row) through [`view`](Self::view): the
    /// same node, read as `(slab + row)[col]` instead of `slab[row + col]`.
    /// The two forms compile to different loops, and which is cheaper
    /// depends on the walk: the pair walk of `pair_rows` keeps
    /// `get_in_row`, the other walks read through the view.
    #[inline(always)]
    fn get_in_view(&self, node_idx: &[u32], row: Self::Row, col: u32) -> u32 {
        let (n, r) = self.view(node_idx, row);
        self.get_in_row(n, r, col)
    }

    /// [`get`](Self::get) read as [`get_in_view`](Self::get_in_view) reads.
    #[inline(always)]
    fn get_viewed(&self, node_idx: &[u32], row: u32, col: u32) -> u32 {
        self.get_in_view(node_idx, self.row(row), col)
    }

    /// This lookup for a side that is not a pass-through carrier: the same
    /// answers wherever [`passthrough`](Self::passthrough) is false, with
    /// no pass-through test.
    type Grid: ChildLookup;

    /// See [`Grid`](Self::Grid); only where `passthrough` is false.
    fn grid(self) -> Self::Grid;

    /// Resolve a child node at grid position `(row, col)` in one call, for a
    /// walk whose row changes per lookup.
    #[inline(always)]
    fn get(&self, node_idx: &[u32], row: u32, col: u32) -> u32 {
        self.get_in_row(node_idx, self.row(row), col)
    }

    /// True when this side is a marginal pass-through carrier: `get` returns
    /// the carried operand field verbatim (an inline model count or tagged
    /// big-count slot), never a grid read, and the side is unconditionally
    /// alive (a marginal cofactor never kills a pair). The cell kernel gates
    /// its reach/liveness-mask culls on `!passthrough()`; the plain lookups
    /// return a constant `false`, so those guards fold away and the plain
    /// instantiations keep branch-free inner loops.
    #[inline(always)]
    fn passthrough(&self) -> bool {
        false
    }

    /// False when no lookup on this side can answer `NO_PRODUCT`: every
    /// cell of the child's grid holds a node, so no candidate dies on this
    /// side and no dead-pair mask can cull a row or column for it. The cell
    /// kernel gates its `NO_PRODUCT` tests and its mask culls on this;
    /// [`CompleteLookup`] returns a constant `false`, so those tests fold
    /// away.
    #[inline(always)]
    fn kills(&self) -> bool {
        true
    }

    /// `first` where the `n` cells of `row` hold `first`, `first + 1`, ...,
    /// as a row of a level whose cells were numbered in cell order with
    /// none dead does; `None` where they do not, or where the lookup cannot
    /// tell without reading each cell as [`get_in_row`](Self::get_in_row)
    /// does.
    #[inline(always)]
    fn run(&self, _node_idx: &[u32], _row: Self::Row, _n: usize) -> Option<u32> {
        None
    }

    /// The cells `0..n` of row `row` as [`get_in_view`](Self::get_in_view)
    /// reads them, where they lie in order in `node_idx`.
    #[inline(always)]
    fn cells<'a>(&self, _node_idx: &'a [u32], _row: Self::Row, _n: usize) -> Option<&'a [u32]> {
        None
    }
}

/// `first` where `cells` hold `first`, `first + 1`, ...: one pass that does
/// not stop early, so that it compiles to vector compares.
#[inline(always)]
fn run_of(cells: &[u32]) -> Option<u32> {
    let &first = cells.first()?;
    let off = cells
        .iter()
        .enumerate()
        .fold(0, |acc, (q, &c)| acc | (c ^ first.wrapping_add(q as u32)));
    (off == 0).then_some(first)
}

/// A child level whose grid is complete ([`Products::is_complete`]): every
/// cell holds a node and the nodes are numbered in cell order from 0, so
/// cell `(row, col)` holds `row * stride + col` and the lookup reads no
/// grid.
///
/// The level has `rows * stride` nodes, each a [`NodeIdx`] below
/// `NodeIdx::MAX_LIVE`, so the arithmetic fits a `u32`.
///
/// [`Products::is_complete`]: super::products::Products::is_complete
/// [`NodeIdx`]: crate::diagram::NodeIdx
#[derive(Clone, Copy)]
pub(super) struct CompleteLookup {
    pub(super) stride: u32,
}

impl CompleteLookup {
    pub(super) fn new(p: &super::cell::ChildPlan<'_>) -> Self {
        Self { stride: p.stride }
    }
}

impl ChildLookup for CompleteLookup {
    /// The row's first node.
    type Row = u32;
    type Grid = Self;

    #[inline(always)]
    fn grid(self) -> Self {
        self
    }

    #[inline(always)]
    fn row(&self, row: u32) -> u32 {
        row * self.stride
    }

    #[inline(always)]
    fn get_in_row(&self, _node_idx: &[u32], row: u32, col: u32) -> u32 {
        row + col
    }

    #[inline(always)]
    fn kills(&self) -> bool {
        false
    }

    #[inline(always)]
    fn run(&self, _node_idx: &[u32], row: u32, _n: usize) -> Option<u32> {
        Some(row)
    }
}

/// Existing grid representation: flat `node_idx[base + row*stride + col]`.
#[derive(Clone, Copy)]
pub(super) struct DenseLookup {
    pub(super) base: usize,
    pub(super) stride: u32,
}

impl DenseLookup {
    pub(super) fn new(p: &super::cell::ChildPlan<'_>) -> Self {
        Self { base: p.base, stride: p.stride }
    }
}

impl ChildLookup for DenseLookup {
    /// The row's flat offset into the slab.
    type Row = usize;
    type Grid = Self;

    #[inline(always)]
    fn grid(self) -> Self {
        self
    }

    #[inline(always)]
    fn row(&self, row: u32) -> usize {
        self.base + child_grid_mul(row, self.stride)
    }

    #[inline(always)]
    fn get_in_row(&self, node_idx: &[u32], row: usize, col: u32) -> u32 {
        // Safety: callers only query positions within the child's
        // rows-by-columns slab. `child_grid_mul` widens before
        // the multiply so the index is exact on 64-bit targets.
        debug_assert!(row + (col as usize) < node_idx.len(), "a grid read is past the child's slab");
        unsafe { *node_idx.get_unchecked(row + col as usize) }
    }

    #[inline(always)]
    fn run(&self, node_idx: &[u32], row: usize, n: usize) -> Option<u32> {
        run_of(node_idx.get(row..row.checked_add(n)?)?)
    }

    #[inline(always)]
    fn cells<'a>(&self, node_idx: &'a [u32], row: usize, n: usize) -> Option<&'a [u32]> {
        node_idx.get(row..row.checked_add(n)?)
    }

    #[inline(always)]
    fn view<'a>(&self, node_idx: &'a [u32], row: usize) -> (&'a [u32], usize) {
        debug_assert!(row <= node_idx.len(), "a grid read is past the child's slab");
        // Safety: callers only resolve rows within the child's slab.
        (unsafe { node_idx.get_unchecked(row..) }, 0)
    }
}

/// Marginal-aware child lookup for the cell walks of a level with a marginal child.
///
/// Off pass-through this is exactly a [`DenseLookup`] grid read. On a
/// pass-through side the raw operand field (`row` = the f pair field, `col` =
/// the g pair field) is carried verbatim — it is an inline model count or a
/// tagged big-count slot, not a grid coordinate, so the grid is never
/// consulted (indexing with it would read far out of bounds; see
/// `plan_marginal_level`). `passthrough` is a per-level runtime flag, so the marginal
/// inner loops pay one branch per access.
#[derive(Clone, Copy)]
pub(super) struct MarginalLookup {
    base: usize,
    stride: u32,
    passthrough: bool,
    /// Carrier selector when `passthrough`: true ⇒ carry the f field (`row`).
    carry_f: bool,
}

impl MarginalLookup {
    /// The lookup for one child side of a level.
    pub(super) fn new(p: &super::cell::ChildPlan<'_>) -> Self {
        Self {
            base: p.base,
            stride: p.stride,
            passthrough: p.plan.carrier.is_some(),
            carry_f: matches!(p.plan.carrier, Some(super::marginal_plan::Carrier::F)),
        }
    }
}

impl ChildLookup for MarginalLookup {
    /// The row's flat slab offset off pass-through, and the carried f field
    /// itself on it — where the value is the answer rather than a coordinate.
    type Row = usize;
    type Grid = DenseLookup;

    #[inline(always)]
    fn grid(self) -> DenseLookup {
        debug_assert!(!self.passthrough, "a pass-through side read as a grid");
        DenseLookup { base: self.base, stride: self.stride }
    }

    #[inline(always)]
    fn row(&self, row: u32) -> usize {
        if self.passthrough {
            row as usize
        } else {
            self.base + child_grid_mul(row, self.stride)
        }
    }

    #[inline(always)]
    fn get_in_row(&self, node_idx: &[u32], row: usize, col: u32) -> u32 {
        if self.passthrough {
            // `row` round-tripped through `usize` from the u32 pair field.
            if self.carry_f { row as u32 } else { col }
        } else {
            // Safety: identical access to `DenseLookup::get_in_row` — off
            // pass-through the fields are structural coordinates within the
            // child's rows-by-columns slab. `child_grid_mul` widens before the
            // multiply so the index is exact on 64-bit targets.
            debug_assert!(row + (col as usize) < node_idx.len(), "a grid read is past the child's slab");
            unsafe { *node_idx.get_unchecked(row + col as usize) }
        }
    }

    #[inline(always)]
    fn passthrough(&self) -> bool {
        self.passthrough
    }

    /// Off pass-through as [`DenseLookup`]; on it, a side carrying the g
    /// field reads `col` itself, so every row is the run from 0.
    #[inline(always)]
    fn run(&self, node_idx: &[u32], row: usize, n: usize) -> Option<u32> {
        if !self.passthrough {
            self.grid().run(node_idx, row, n)
        } else if self.carry_f {
            None
        } else {
            Some(0)
        }
    }

    #[inline(always)]
    fn cells<'a>(&self, node_idx: &'a [u32], row: usize, n: usize) -> Option<&'a [u32]> {
        if self.passthrough { None } else { self.grid().cells(node_idx, row, n) }
    }
}

#[cfg(test)]
#[path = "tests/child_lookup/mod.rs"]
mod tests;
