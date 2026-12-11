//! Dense and sparse views of the conjunction's intermediate products.
//!
//! This owner keeps list validity, density counts, conversions and pooled
//! storage together. Kernels borrow the arenas they write; completion publishes
//! the corresponding representation before a parent reads it.

use crate::{Engine, OperationError};
use crate::diagram::TddLevel;
use crate::limits::growth::Charged;
use super::grid_arena::{GridArena, grid_cells};
use super::setup::Operands;
use super::sparse::CellLookup;
use crate::diagram::Sides;

/// Index of a node in `f.levels[t].nodes`. Distinct from `GNodeIdx` and
/// `ProductNodeIdx` so that construction-site swaps are caught at compile time.
#[repr(transparent)]
#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) struct FNodeIdx(pub(crate) u32);

impl FNodeIdx {
    pub(crate) fn idx(self) -> usize { self.0 as usize }
}

/// Index of a node in `g.levels[t].nodes`.
#[repr(transparent)]
#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) struct GNodeIdx(pub(crate) u32);

impl GNodeIdx {
    pub(crate) fn idx(self) -> usize { self.0 as usize }
}

/// Index of a node in the output `levels[t].nodes`.
#[repr(transparent)]
#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) struct ProductNodeIdx(pub(crate) u32);

/// A live product node: the conjunction `f[f_idx] ∧ g[g_idx]` produced
/// the output node at `prod_idx` in the output level.
#[derive(Clone, Copy)]
pub(crate) struct ProductEntry {
    pub(crate) f_idx: FNodeIdx,
    pub(crate) g_idx: GNodeIdx,
    pub(crate) prod_idx: ProductNodeIdx,
}

/// The three product lists one sparse level reads and writes.
pub(crate) struct ProductLists<'a> {
    pub(crate) left: &'a [ProductEntry],
    pub(crate) right: &'a [ProductEntry],
    pub(crate) out: &'a mut Vec<ProductEntry>,
}

/// Fill `pl` with the identity product mapping for a level where one operand
/// is constant-true, and say whether it did: `x ∧ 1 = x`, so the product list
/// maps each node of the other operand to itself. The constant-true operand's
/// One node is at index 0 on every level, leaf or internal
/// (`ONE_LEAF_IDX.0 == LeafLabel::One as u32 == 0`), so there is no
/// leaf/internal split. With neither operand constant-true `pl` is left
/// untouched for the caller to fill some other way.
fn fill_identity_product_list(
    eng: &Engine,
    f_width: usize,
    g_width: usize,
    right_id: bool,
    left_id: bool,
    pl: &mut Vec<ProductEntry>,
) -> Result<bool, OperationError> {
    let lim = eng.limits();
    const ID_IDX: u32 = 0;
    if right_id {
        lim.reserve(pl, f_width)?;
        for i in 0..f_width as u32 {
            pl.push(ProductEntry { f_idx: FNodeIdx(i), g_idx: GNodeIdx(ID_IDX), prod_idx: ProductNodeIdx(i) });
        }
        Ok(true)
    } else if left_id {
        lim.reserve(pl, g_width)?;
        for j in 0..g_width as u32 {
            pl.push(ProductEntry { f_idx: FNodeIdx(ID_IDX), g_idx: GNodeIdx(j), prod_idx: ProductNodeIdx(j) });
        }
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Fill `pl` with the products of a complete level that has no grid: every
/// cell `(i, j)` of its `f_width × g_width` is node `i * g_width + j`.
fn fill_complete_product_list(
    eng: &Engine,
    f_width: usize,
    g_width: usize,
    pl: &mut Vec<ProductEntry>,
) -> Result<(), OperationError> {
    eng.limits().reserve(pl, f_width * g_width)?;
    for i in 0..f_width as u32 {
        for j in 0..g_width as u32 {
            let prod = i * g_width as u32 + j;
            pl.push(ProductEntry { f_idx: FNodeIdx(i), g_idx: GNodeIdx(j), prod_idx: ProductNodeIdx(prod) });
        }
    }
    Ok(())
}

/// Whether `list` holds one entry per cell of `f_width × g_width`, numbered in
/// cell order from 0.
#[inline]
fn list_is_complete(list: &[ProductEntry], f_width: usize, g_width: usize) -> bool {
    f_width.checked_mul(g_width) == Some(list.len())
        && list.iter().enumerate().all(|(c, e)| {
            e.prod_idx.0 as usize == c && e.f_idx.idx() * g_width + e.g_idx.idx() == c
        })
}

#[inline]
fn split_lists(product_lists: &mut [Vec<ProductEntry>], left: usize, right: usize, out: usize) -> ProductLists<'_> {
    let [left, right, out] = product_lists.get_disjoint_mut([left, right, out])
        .expect("a level and its children are distinct");
    ProductLists { left, right, out }
}

/// Where a level's products are read: the cell `(i, j)` itself, at
/// `i * g_width + j`, on a complete level or one an operand is constant
/// true over; the level's grid; or its product list.
#[derive(Clone, Copy)]
pub(super) enum Grid<'a> {
    Cells,
    Slab(&'a [u32]),
    Lists,
}

#[derive(Default)]
pub(super) struct Products {
    pub(super) arena: GridArena,
    product_lists: Vec<Vec<ProductEntry>>,
    live_counts: Vec<usize>,
    has_pl: Vec<bool>,
    /// Which levels are complete; see [`Self::is_complete`].
    complete: Vec<bool>,
    /// The bytes the product lists hold, the lists of `touched` excepted:
    /// parking the workspace reads this, not every list, so it costs the
    /// levels an operation wrote whatever the most levels one ever had.
    list_bytes: u64,
    /// The lists handed out for writing since the count was last settled,
    /// each once, as `is_touched` marks them.
    touched: Vec<u32>,
    is_touched: Vec<bool>,
}

/// The product lists counted and released as one buffer, from the running
/// count [`Products::list_bytes`].
struct ListsBuffer<'a> {
    lists: &'a mut Vec<Vec<ProductEntry>>,
    bytes: &'a mut u64,
}

impl Charged for ListsBuffer<'_> {
    fn charged_bytes(&self) -> u64 {
        self.lists.charged_bytes().saturating_add(*self.bytes)
    }
}

impl crate::execution::pool::Scratch for ListsBuffer<'_> {
    fn release(&mut self) {
        *self.lists = Vec::new();
        *self.bytes = 0;
    }
}

impl Products {
    pub(super) fn buffers(&mut self, visit: &mut dyn FnMut(&mut dyn crate::execution::pool::Scratch)) {
        self.settle_list_bytes();
        self.arena.buffers(visit);
        visit(&mut ListsBuffer { lists: &mut self.product_lists, bytes: &mut self.list_bytes });
        visit(&mut self.live_counts);
        visit(&mut self.has_pl);
        visit(&mut self.complete);
        visit(&mut self.touched);
        visit(&mut self.is_touched);
    }

    /// Take list `t` out of the running count until it is settled, as it
    /// is about to be handed out for writing.
    #[inline]
    fn touch(&mut self, t: usize) {
        if !self.is_touched[t] {
            self.is_touched[t] = true;
            self.list_bytes -= self.product_lists[t].charged_bytes();
            self.touched.push(t as u32);
        }
    }

    #[inline]
    fn touch_three(&mut self, left: usize, right: usize, out: usize) {
        self.touch(left);
        self.touch(right);
        self.touch(out);
    }

    /// Count the touched lists again as they now are.
    fn settle_list_bytes(&mut self) {
        for t in self.touched.drain(..) {
            self.is_touched[t as usize] = false;
            self.list_bytes += self.product_lists[t as usize].charged_bytes();
        }
    }

    /// Clear the products of a conjunction over `n` levels at the levels of
    /// `cone`; a level under a free level is read by no other level, and its
    /// entries are left as they are and never read. The tables only grow,
    /// so a conjunction over few levels of a large vtree resets those alone.
    pub(super) fn reset(
        &mut self, eng: &Engine, sparse: bool, n: usize, f_widths: &[usize], g_widths: &[usize],
        cone: super::setup::Cone<'_>,
    ) -> Result<(), OperationError> {
        fn grow<T: Clone>(table: &mut Vec<T>, n: usize, value: T) {
            if table.len() < n {
                table.resize(n, value);
            }
        }
        if self.product_lists.len() < n {
            self.product_lists.resize_with(n, Vec::new);
        }
        grow(&mut self.has_pl, n, false);
        grow(&mut self.complete, n, false);
        grow(&mut self.live_counts, n, 0);
        grow(&mut self.is_touched, n, false);
        for i in cone.nodes() {
            self.clear_level(i);
        }
        self.arena.reset(eng, sparse, n, f_widths, g_widths, cone)
    }

    fn clear_level(&mut self, t: usize) {
        self.product_lists[t].clear();
        self.has_pl[t] = false;
        self.complete[t] = false;
        self.live_counts[t] = 0;
    }

    /// Clear the products at level `t`, which [`reset`](Self::reset) did
    /// not, and ready its grid of `cells` cells
    /// ([`GridArena::lay_out`](super::grid_arena::GridArena::lay_out)).
    pub(super) fn reach(&mut self, eng: &Engine, t: usize, cells: usize) -> Result<(), OperationError> {
        self.clear_level(t);
        self.arena.lay_out(eng, t, cells)
    }

    /// Whether level `t` is complete: every product `f[i] ∧ g[j]` of its
    /// `f_width × g_width` cells is a node, or a slot on a summed level,
    /// numbered in cell order from 0, so
    /// its grid, materialized or not, holds `i * g_width + j` at cell
    /// `(i, j)`. A parent reads a complete child by arithmetic
    /// ([`CompleteLookup`](super::child_lookup::CompleteLookup)) and no
    /// candidate dies on it.
    ///
    /// Set by the builds that know it at no cost: a dense emit that
    /// produced a node or a slot in every cell ([`Self::note_built`]), and an identity
    /// fast path, whose carried level is the identity mapping. False until
    /// then, and for every other level; a false reading only costs the grid
    /// lookup.
    pub(super) fn is_complete(&self, t: usize) -> bool {
        self.complete[t]
    }

    /// Record that a build emitted `nodes` nodes, in cell order from node 0,
    /// over the `f_width × g_width` cells of level `t`'s product: the level
    /// is complete when every cell produced one.
    pub(super) fn note_built(&mut self, t: usize, f_width: usize, g_width: usize, nodes: usize) {
        self.complete[t] = f_width.checked_mul(g_width) == Some(nodes);
        #[cfg(debug_assertions)]
        if self.complete[t] {
            self.debug_assert_complete(t, f_width, g_width);
        }
    }

    /// Check a level marked complete against its stored products: every cell
    /// of its grid, or every entry of its product list, names the node its
    /// cell order says.
    #[cfg(debug_assertions)]
    fn debug_assert_complete(&self, t: usize, f_width: usize, g_width: usize) {
        let cells = f_width * g_width;
        if let Some(base) = self.arena.materialized(t) {
            let grid = &self.arena.slab()[base.idx()..base.idx() + cells];
            debug_assert!(grid.iter().enumerate().all(|(c, &n)| n as usize == c), "level {t} is not complete");
        } else if self.has_pl[t] {
            debug_assert!(list_is_complete(&self.product_lists[t], f_width, g_width), "level {t} is not complete");
        }
    }

    /// Check level `t`'s completeness against its grid, where it has one:
    /// a complete level's every cell holds its index, and, with `exact`,
    /// a level whose every cell holds its index is complete.
    #[cfg(debug_assertions)]
    pub(super) fn debug_assert_order(&self, t: usize, (f_width, g_width): (usize, usize), summed: bool, exact: bool) {
        if let Some(base) = self.arena.materialized(t) {
            let grid = &self.arena.slab()[base.idx()..][..f_width * g_width];
            let in_order = grid.iter().enumerate().all(|(c, &n)| n as usize == c);
            debug_assert!(!self.complete[t] || in_order, "level {t} is marked complete and its grid is not in cell order");
            debug_assert!(!exact || self.complete[t] || !in_order, "level {t}'s grid is in cell order and it is not marked complete");
            #[cfg(test)]
            super::tests::note_order_check(in_order, summed);
            #[cfg(not(test))]
            let _ = summed;
        }
    }

    /// Record that level `t` is complete: an identity fast path carried it,
    /// so cell `i` names node `i`.
    pub(super) fn note_complete(&mut self, t: usize) {
        self.complete[t] = true;
    }

    /// Whether level `t` has its product list.
    pub(super) fn has_list(&self, t: usize) -> bool { self.has_pl[t] }

    pub(super) fn live(&self, level: usize) -> usize { self.live_counts[level] }
    pub(super) fn record_live(&mut self, level: usize, count: usize) { self.live_counts[level] = count; }

    pub(super) fn finish_sparse(&mut self, level: &mut TddLevel, t: usize) {
        self.live_counts[t] = level.nodes().len();
        self.has_pl[t] = true;
        level.shrink_arrays();
    }

    /// Level `t`'s product list, as the last build or
    /// [`Self::ensure_product_list_for_child`] left it.
    pub(super) fn list(&self, t: usize) -> &[ProductEntry] {
        &self.product_lists[t]
    }

    pub(super) fn lists(&mut self, left: usize, right: usize, out: usize) -> ProductLists<'_> {
        self.touch_three(left, right, out);
        split_lists(&mut self.product_lists, left, right, out)
    }

    /// [`Self::lists`], with each child's cells read one at a time where
    /// the child allows it ([`CellLookup`]): by arithmetic where an operand
    /// is constant-true over it or it is complete, from its grid, and
    /// otherwise only through its list.
    pub(super) fn lists_with_cells(
        &mut self,
        left: usize, right: usize, out: usize,
        g_widths: Sides<usize>,
        identity: Sides<Operands<bool>>,
    ) -> (ProductLists<'_>, Sides<CellLookup<'_>>) {
        self.touch_three(left, right, out);
        let cells = |c: usize, g_width: usize, id: Operands<bool>| {
            if id.g {
                CellLookup::GIdentity
            } else if id.f {
                CellLookup::FIdentity
            } else if self.complete[c] {
                CellLookup::Complete { g_width }
            } else if let Some(base) = self.arena.materialized(c) {
                let cells = &self.arena.slab()[base.idx()..];
                CellLookup::Grid { cells, g_width }
            } else {
                CellLookup::List
            }
        };
        let lookups = Sides {
            left: cells(left, g_widths.left, identity.left),
            right: cells(right, g_widths.right, identity.right),
        };
        (split_lists(&mut self.product_lists, left, right, out), lookups)
    }

    pub(super) fn row_buffers(&mut self, t: usize) -> (&mut Vec<u32>, &mut Vec<ProductEntry>) {
        self.touch(t);
        (self.arena.slab_vec(), &mut self.product_lists[t])
    }

    /// Resolve a completed product without exposing its representation to the caller.
    pub(super) fn lookup(&self, t: usize, f: u32, g: u32, g_width: usize, g_identity: bool, f_identity: bool) -> Option<super::NodeIdx> {
        let value = if let Some(base) = self.arena.materialized(t) {
            self.arena.slab()[base.idx() + f as usize * g_width + g as usize]
        } else if self.has_pl[t] {
            self.product_lists[t].iter().find(|entry| entry.f_idx.0 == f && entry.g_idx.0 == g)?.prod_idx.0
        } else if g_identity { f }
        else if f_identity { g }
        else if self.complete[t] { f * g_width as u32 + g }
        else { panic!("product level {t} has neither stored products nor an identity operand") };
        (value != super::NO_PRODUCT).then_some(super::NodeIdx(value))
    }

    /// Child level `c`'s products along one node of the narrow operand, as a
    /// map from the carrier's node index to the product's node, `NO_PRODUCT`
    /// where the product is false: with `carrier_f`, cell `(i, fixed)` for
    /// each node `i` of `f`; without, cell `(fixed, j)` for each node `j` of
    /// `g`.
    ///
    /// Returns `false` without touching `out` when the map is the identity,
    /// which is what a complete level, or one an operand is constant-true
    /// over, gives when the narrow operand has one node there; `out` is
    /// filled otherwise.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] when the map's growth is refused.
    #[inline(always)]
    pub(super) fn column(
        &self,
        eng: &Engine,
        c: usize,
        (f_width, g_width): (usize, usize),
        (carrier_f, fixed): (bool, u32),
        identity: Operands<bool>,
        out: &mut Vec<u32>,
    ) -> Result<bool, OperationError> {
        let (width, narrow) = if carrier_f { (f_width, g_width) } else { (g_width, f_width) };
        let cell = |k: usize| if carrier_f { (k, fixed as usize) } else { (fixed as usize, k) };
        let lim = eng.limits();
        out.clear();
        if self.complete[c] || identity.f || identity.g {
            // A complete level holds cell `(i, j)` at `i * g_width + j`, and so
            // does a level one operand is constant-true over: its one node is
            // at index 0 and the products are the other operand's nodes.
            if narrow == 1 { return Ok(false); }
            lim.reserve(out, width)?;
            out.extend((0..width).map(|k| { let (i, j) = cell(k); (i * g_width + j) as u32 }));
        } else if let Some(base) = self.arena.materialized(c) {
            let slab = &self.arena.slab()[base.idx()..base.idx() + f_width * g_width];
            lim.reserve(out, width)?;
            out.extend((0..width).map(|k| { let (i, j) = cell(k); slab[i * g_width + j] }));
        } else if self.has_pl[c] {
            lim.try_resize(out, width, super::NO_PRODUCT)?;
            for e in &self.product_lists[c] {
                let (k, other) = if carrier_f { (e.f_idx.idx(), e.g_idx.0) } else { (e.g_idx.idx(), e.f_idx.0) };
                if other == fixed { out[k] = e.prod_idx.0; }
            }
        } else {
            panic!("product level {c} has neither stored products nor an identity operand");
        }
        Ok(true)
    }

    /// How child level `c`'s products are read in place
    /// ([`Grid`]), on operands of `f_width` and `g_width` nodes there.
    pub(super) fn grid(&self, c: usize, (f_width, g_width): (usize, usize), identity: Operands<bool>) -> Grid<'_> {
        if self.complete[c] || identity.f || identity.g {
            Grid::Cells
        } else if let Some(base) = self.arena.materialized(c) {
            Grid::Slab(&self.arena.slab()[base.idx()..base.idx() + f_width * g_width])
        } else if self.has_pl[c] {
            Grid::Lists
        } else {
            panic!("product level {c} has neither stored products nor an identity operand");
        }
    }

    /// Child level `c`'s products listed by the carrier's node there, `f`'s
    /// where `carrier_f` and else `g`'s, the carrier of `width` nodes: those
    /// of node `x` are `entries[2 * k]`, the other operand's node or 0 for a
    /// `pinned` one, and `entries[2 * k + 1]`, the product, for `k` from
    /// `offsets[x]` to `offsets[x + 1]`, in list order; only those of the
    /// other operand's first `rows` nodes, or of the pinned one. Whether each
    /// node's entries rise by the other operand's node, as they do where the
    /// list is in cell order; `None`, with neither written, where over a
    /// quarter of those cells have a product: there reading each cell costs
    /// less than gathering products. Charges a unit per listed product and
    /// per carrier node, on success only: a refused inversion costs the
    /// scan of a dense route that charges every cell.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] when the tables' growth is refused.
    pub(super) fn invert_columns(
        &self,
        eng: &Engine,
        c: usize,
        carrier_f: bool,
        (pinned, rows): (Option<u32>, usize),
        width: usize,
        (offsets, entries): (&mut Vec<u32>, &mut Vec<u32>),
    ) -> Result<Option<bool>, OperationError> {
        let lim = eng.limits();
        let list = &self.product_lists[c];
        // A row is the other operand's node less `low`, kept below `rows`:
        // one test for a pinned node and for the first `rows`.
        let (low, kept) = match pinned {
            Some(p) => (p, 1),
            None => (0, rows),
        };
        offsets.clear();
        lim.try_resize(offsets, width + 1, 0)?;
        let sorted = match carrier_f {
            true => count_columns::<true>(list, (low, kept), offsets),
            false => count_columns::<false>(list, (low, kept), offsets),
        };
        for x in 0..width {
            offsets[x + 1] += offsets[x];
        }
        let cells = width * kept;
        if 4 * offsets[width] as usize > cells {
            return Ok(None);
        }
        lim.charge_work((list.len() + width) as u64);
        super::note_pass_table((list.len() + width) as u64);
        entries.clear();
        lim.try_resize(entries, 2 * offsets[width] as usize, 0)?;
        let (found, _) = entries.as_chunks_mut::<2>();
        match carrier_f {
            true => fill_columns::<true>(list, (low, kept), offsets, found),
            false => fill_columns::<false>(list, (low, kept), offsets, found),
        }
        offsets.copy_within(0..width, 1);
        offsets[0] = 0;
        Ok(Some(sorted || pinned.is_some()))
    }

    /// Whether child level `c`'s listed products are the carrier's `width`
    /// nodes there, `f`'s where `carrier_f` and else `g`'s, each the product
    /// of carrier node `x` with one node of the other operand among its
    /// first `rows`, numbered `x`: then `partner[x]` is that node.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] when `partner`'s growth is refused.
    pub(super) fn carrier_numbered(
        &self,
        eng: &Engine,
        c: usize,
        carrier_f: bool,
        (rows, width): (usize, usize),
        partner: &mut Vec<u32>,
    ) -> Result<bool, OperationError> {
        let list = &self.product_lists[c];
        if list.len() != width {
            return Ok(false);
        }
        partner.clear();
        eng.limits().try_resize(partner, width, super::NO_PRODUCT)?;
        let numbered = match carrier_f {
            true => partners::<true>(list, rows, partner),
            false => partners::<false>(list, rows, partner),
        };
        if numbered {
            eng.limits().charge_work(list.len() as u64);
        }
        Ok(numbered)
    }

    /// Child level `c`'s products along each of `rows` nodes of the narrow
    /// operand, one row of `width`, the carrier's nodes there, in `out`:
    /// with `carrier_f`, row `r` holds cell `(k, r)` at `k`, else `(r, k)`,
    /// and `NO_PRODUCT` where the product is false. A `pinned` node is read
    /// in place of row 0's, and there is one row.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] when the rows' growth is refused.
    pub(super) fn scatter_columns(
        &self,
        eng: &Engine,
        c: usize,
        carrier_f: bool,
        (pinned, rows): (Option<u32>, usize),
        width: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), OperationError> {
        out.clear();
        eng.limits().try_resize(out, rows * width, super::NO_PRODUCT)?;
        // The dense emit that reads these rows charges each of their cells.
        eng.limits().charge_work(self.product_lists[c].len() as u64);
        super::note_pass_table(self.product_lists[c].len() as u64);
        for e in &self.product_lists[c] {
            let (k, other) = if carrier_f { (e.f_idx.idx(), e.g_idx.0) } else { (e.g_idx.idx(), e.f_idx.0) };
            let row = match pinned {
                Some(p) if other == p => 0,
                Some(_) => continue,
                None => other as usize,
            };
            if row < rows {
                out[row * width + k] = e.prod_idx.0;
            }
        }
        Ok(())
    }

    /// Publish a level built by relabelling the carrier's nodes: `map` holds
    /// the output node of each carrier node, or `NO_PRODUCT` where the
    /// product is false, and the narrow operand has one node at the level.
    /// Writes the level's grid where it has one and its product list
    /// otherwise, and marks it complete when no product is false, since the
    /// nodes are then numbered in cell order.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] when the product list's growth is refused.
    pub(super) fn publish_relabelled(
        &mut self, eng: &Engine, t: usize, carrier_f: bool, map: &[u32], nodes: usize,
    ) -> Result<(), OperationError> {
        if let Some(base) = self.arena.materialized(t) {
            self.arena.slab_mut()[base.idx()..base.idx() + map.len()].copy_from_slice(map);
        } else {
            self.touch(t);
            let list = &mut self.product_lists[t];
            list.clear();
            eng.limits().reserve(list, nodes)?;
            for (k, &prod) in map.iter().enumerate() {
                if prod == super::NO_PRODUCT { continue; }
                let (i, j) = if carrier_f { (k as u32, 0) } else { (0, k as u32) };
                list.push(ProductEntry { f_idx: FNodeIdx(i), g_idx: GNodeIdx(j), prod_idx: ProductNodeIdx(prod) });
            }
            self.has_pl[t] = true;
        }
        self.live_counts[t] = nodes;
        self.complete[t] = nodes == map.len();
        Ok(())
    }

    /// Publish a level whose nodes were emitted in cell order: `map` holds
    /// the output node of each cell `(i, j)` at `i * g_width + j`, or
    /// `NO_PRODUCT` where the product is false.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] when the product list's growth is refused.
    pub(super) fn publish_cells(
        &mut self, eng: &Engine, t: usize, g_width: usize, map: &[u32], nodes: usize,
    ) -> Result<(), OperationError> {
        let complete = nodes == map.len();
        let materialized = match self.arena.materialized(t) {
            // A grid where over a quarter of the cells are live, as the dense
            // routes leave one: a list there costs more to build and to read.
            None if !complete && 4 * nodes > map.len() => {
                let base = self.arena.alloc(eng, t, map.len())?;
                self.arena.set_dense(t, base);
                Some(base)
            }
            base => base,
        };
        if let Some(base) = materialized {
            self.arena.slab_mut()[base.idx()..base.idx() + map.len()].copy_from_slice(map);
        } else if !complete {
            self.touch(t);
            let list = &mut self.product_lists[t];
            list.clear();
            eng.limits().reserve(list, nodes)?;
            for (i, row) in map.chunks_exact(g_width.max(1)).enumerate() {
                for (j, &prod) in row.iter().enumerate() {
                    if prod != super::NO_PRODUCT {
                        list.push(ProductEntry { f_idx: FNodeIdx(i as u32), g_idx: GNodeIdx(j as u32), prod_idx: ProductNodeIdx(prod) });
                    }
                }
            }
            self.has_pl[t] = true;
        }
        self.live_counts[t] = nodes;
        self.complete[t] = complete;
        Ok(())
    }

    /// Publish a level whose live cells `list` holds in cell order, `nodes`
    /// of them, on operands of `f_width` and `g_width` nodes there; `list`
    /// becomes the level's product list.
    pub(super) fn publish_listed(
        &mut self, t: usize, (f_width, g_width): (usize, usize), mut list: Vec<ProductEntry>, nodes: usize,
    ) -> Result<(), OperationError> {
        debug_assert_eq!(list.len(), nodes);
        self.touch(t);
        let complete = nodes == f_width * g_width;
        if let Some(base) = self.arena.materialized(t) {
            let grid = &mut self.arena.slab_mut()[base.idx()..base.idx() + f_width * g_width];
            grid.fill(super::NO_PRODUCT);
            for e in &list {
                grid[e.f_idx.idx() * g_width + e.g_idx.idx()] = e.prod_idx.0;
            }
            list.clear();
        } else if complete {
            list.clear();
        } else {
            self.has_pl[t] = true;
        }
        self.product_lists[t] = list;
        self.live_counts[t] = nodes;
        self.complete[t] = complete;
        Ok(())
    }

    /// Mark a level the sparse route built complete when it is: a node in
    /// every cell, numbered in cell order. The scatter emits the products of
    /// each `f` node together, in node order, so a level whose `g` operand
    /// has one node there is complete whenever no product died.
    pub(super) fn note_sparse_built(&mut self, t: usize, f_width: usize, g_width: usize) {
        self.complete[t] = self.has_pl[t] && list_is_complete(&self.product_lists[t], f_width, g_width);
    }

    pub(super) fn reclaim_child(&mut self, level: usize, f_width: usize, g_width: usize) {
        self.arena.free_child(level, f_width, g_width);
    }

    /// Build level `ci`'s product list if it is not built yet: from the
    /// identity mapping when an operand is constant-true, by scanning the
    /// level's grid when it has one, and in cell order when it has neither
    /// but is complete, as a level the relabelling route carried is. Used on
    /// both the sparse and dense paths of the level loop.
    pub(super) fn ensure_product_list_for_child(
        &mut self,
        eng: &Engine,
        ci: usize, f_width: usize, g_width: usize,
        g_identity: bool, f_identity: bool,
    ) -> Result<(), OperationError> {
        if self.has_pl[ci] { return Ok(()); }
        self.touch(ci);
        let list = &mut self.product_lists[ci];
        if !fill_identity_product_list(eng, f_width, g_width, g_identity, f_identity, list)? {
            if self.arena.materialized(ci).is_none() && self.complete[ci] {
                fill_complete_product_list(eng, f_width, g_width, list)?;
            } else {
                self.arena.scan_product_list(eng, ci, f_width, g_width, list)?;
            }
        }
        self.has_pl[ci] = true;
        Ok(())
    }

    /// Materialize one child on the dense-parent path: a complete child's
    /// grid is written in cell order; any other's from its product list,
    /// built first if it is not yet.
    ///
    /// This is the dense path, so the child is known to be ungridded — the
    /// identity mapping is the only other way to build its product list.
    pub(super) fn materialize_dense_child(
        &mut self,
        eng: &Engine,
        idx: usize,
        f_width: usize,
        g_width: usize,
        g_identity: bool, f_identity: bool,
    ) -> Result<(), OperationError> {
        cheap_assert!(self.has_pl[idx] || g_identity || f_identity || self.complete[idx],
            "an ungridded child on the dense path has an identity operand or is complete");
        if self.complete[idx] && !self.has_pl[idx] {
            let cells = grid_cells(f_width, g_width)?;
            let base = self.arena.claim(eng, idx, cells)?;
            self.arena.fill_to(eng, base.idx() + cells)?;
            self.arena.set_dense(idx, base);
            let grid = &mut self.arena.slab_mut()[base.idx()..base.idx() + cells];
            grid.iter_mut().enumerate().for_each(|(k, cell)| *cell = k as u32);
            return Ok(());
        }
        self.ensure_product_list_for_child(eng, idx, f_width, g_width, g_identity, f_identity)?;
        self.arena.ensure_grid(eng, idx, f_width, g_width, &self.product_lists[idx])
    }
}

/// An entry's carrier node and the other operand's, `f`'s first where
/// `CARRIER_F`.
#[inline(always)]
fn carrier_sides<const CARRIER_F: bool>(e: &ProductEntry) -> (usize, u32) {
    if CARRIER_F { (e.f_idx.idx(), e.g_idx.0) } else { (e.g_idx.idx(), e.f_idx.0) }
}

/// [`Products::invert_columns`]'s count: each carrier node's entries whose
/// other node less `low` is below `kept`, into `offsets[x + 1]`; whether
/// the list is in cell order.
fn count_columns<const CARRIER_F: bool>(list: &[ProductEntry], (low, kept): (u32, usize), offsets: &mut [u32]) -> bool {
    let (mut sorted, mut next) = (true, 0u64);
    for e in list {
        let cell = (e.f_idx.0 as u64) << 32 | e.g_idx.0 as u64;
        sorted &= cell >= next;
        next = cell + 1;
        let (x, other) = carrier_sides::<CARRIER_F>(e);
        offsets[x + 1] += ((other.wrapping_sub(low) as usize) < kept) as u32;
    }
    sorted
}

/// [`Products::invert_columns`]'s fill: each kept entry's row and product
/// at its carrier node's offset, which runs to the node's end.
fn fill_columns<const CARRIER_F: bool>(
    list: &[ProductEntry], (low, kept): (u32, usize), offsets: &mut [u32], found: &mut [[u32; 2]],
) {
    for e in list {
        let (x, other) = carrier_sides::<CARRIER_F>(e);
        let row = other.wrapping_sub(low);
        if (row as usize) < kept {
            let at = &mut offsets[x];
            found[*at as usize] = [row, e.prod_idx.0];
            *at += 1;
        }
    }
}

/// [`Products::carrier_numbered`]'s check, writing `partner` as it goes.
fn partners<const CARRIER_F: bool>(list: &[ProductEntry], rows: usize, partner: &mut [u32]) -> bool {
    for e in list {
        let (x, other) = carrier_sides::<CARRIER_F>(e);
        if e.prod_idx.0 as usize != x || other as usize >= rows || partner[x] != super::NO_PRODUCT {
            return false;
        }
        partner[x] = other;
    }
    true
}
