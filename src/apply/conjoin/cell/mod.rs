//! Shared cell kernels and row traversal for dense conjunction routes.
//!
//! [`ChildLookup`] reads each child representation; [`PairSink`] consumes the
//! resulting products. [`CellAction`] selects the row's emit or count behavior.
//! One [`PollGate`](crate::limits::PollGate) spans a level, charging visited
//! input pairs and output cells so wide cells remain cancellable.

use crate::diagram::{ChildPair, TddLevel, EncodedNode};
use crate::value::{FloatFold, IntFold, WeightFold};
use crate::Engine;

mod rows_stream;
pub(crate) use rows_stream::{StoredProduct, Summed, run_level_described_stream, run_level_rows_stream_count, run_level_rows_stream_words};
use super::{OperationError, NO_PRODUCT, doubled_pairs_capacity, finish_node, try_push_pair_into};
use super::streaming_marginal::{attach_children, StreamEnv, StreamLevelState, StreamState};
use crate::value::ValueDomain;
use super::child_lookup::{ChildLookup, CompleteLookup, DenseLookup, MarginalLookup};
use super::marginal_plan::SidePlan;
use crate::diagram::Sides;
use super::products::{ProductEntry, FNodeIdx, GNodeIdx, ProductNodeIdx};
use super::grid_arena::{OPEN_GRID_MAX_CELLS, extend_slab, mark_dead, open_row, write_cells};

/// Everything the cell walk needs about one child side of a level: how the
/// side is read ([`SidePlan`]), where its product grid lives, and its dead-pair
/// liveness masks.
#[derive(Clone, Copy)]
pub(super) struct ChildPlan<'a> {
    /// Carrier and decode for this side.
    pub(crate) plan: SidePlan,
    /// Flat base offset of this child's grid in `node_idx`.
    pub(crate) base: usize,
    /// g column count for this child's grid: the distance between the starts of
    /// two consecutive rows.
    pub(crate) stride: u32,
    /// Per-f-row live-column bitmasks (indexed by f child node idx).
    pub(crate) live_cols: &'a [u128],
    /// Per-j reach bitmasks for g's references to this child.
    pub(crate) reach: &'a [u128],
    /// The reach masks by bit (`liveness::build_reach_columns`); empty
    /// where the level built none.
    pub(crate) reach_cols: &'a [u64],
    /// Each child row's g nodes (`liveness::build_row_columns`); empty
    /// where the level built none.
    pub(crate) row_cols: &'a [u64],
    /// Whether the row loop reads this side through `row_cols`, or whole
    /// where its lookups kill nothing (`PrefilterSideMasks::rows`).
    pub(crate) rows: bool,
    /// Whether a summed route reads this side by arithmetic
    /// ([`with_summed_lookups`]): the child is complete and the side is not
    /// carried through. `base` then names no grid.
    pub(crate) complete: bool,
}

/// `body` with `l` and `r` the lookups of a summed route for `sides`:
/// [`CompleteLookup`] on a side marked [`complete`](ChildPlan::complete),
/// and on the other [`MarginalLookup`] where `marginal`, else
/// [`DenseLookup`].
macro_rules! with_summed_lookups {
    (@side $p:expr, true, $m:ident) => {
        &$crate::apply::conjoin::child_lookup::CompleteLookup::new(&$p)
    };
    (@side $p:expr, false, $m:ident) => {
        &$crate::apply::conjoin::child_lookup::$m::new(&$p)
    };
    (@arm $s:expr, $lc:tt, $rc:tt, $m:ident, |$l:ident, $r:ident| $body:expr) => {{
        let ($l, $r) = (
            with_summed_lookups!(@side $s.left, $lc, $m),
            with_summed_lookups!(@side $s.right, $rc, $m),
        );
        $body
    }};
    ($sides:expr, $marginal:expr, |$l:ident, $r:ident| $body:expr) => {{
        let s = &$sides;
        match (s.left.complete, s.right.complete, $marginal) {
            (true, true, _) => with_summed_lookups!(@arm s, true, true, DenseLookup, |$l, $r| $body),
            (true, false, true) => with_summed_lookups!(@arm s, true, false, MarginalLookup, |$l, $r| $body),
            (false, true, true) => with_summed_lookups!(@arm s, false, true, MarginalLookup, |$l, $r| $body),
            (false, false, true) => with_summed_lookups!(@arm s, false, false, MarginalLookup, |$l, $r| $body),
            (true, false, false) => with_summed_lookups!(@arm s, true, false, DenseLookup, |$l, $r| $body),
            (false, true, false) => with_summed_lookups!(@arm s, false, true, DenseLookup, |$l, $r| $body),
            (false, false, false) => with_summed_lookups!(@arm s, false, false, DenseLookup, |$l, $r| $body),
        }
    }};
}
pub(crate) use with_summed_lookups;

/// Per-level loop-invariant context passed to all cell/row processing functions.
pub(super) struct CellCtx<'a> {
    /// Flat base offset of the output level's grid in `node_idx`.
    pub(crate) output_grid_base: usize,
    /// Number of g nodes at this level (column count of the product grid).
    pub(crate) g_width: usize,
    /// Every row is built in grid row 0, which is all the level claims of
    /// the slab: a summed level known complete before it is built, whose
    /// grid no reader needs. Only [`run_level_rows`] reads it.
    pub(crate) one_row: bool,
    /// Whether the level built its dead-pair masks, each side's `live_cols`
    /// and `reach`: both operand levels multi-pair, a side read from a grid,
    /// and a grid of `liveness::MASK_MIN_CELLS` cells or more; or one
    /// multi-pair operand level on the row loop over two grids, where
    /// `MarginalPlan::one_sided_masks` admits the level. The row skip,
    /// the column culls and the N×M arm's per-pair culls read the masks only
    /// where it holds.
    pub(crate) masked: bool,
    /// The two child sides. The kernel reaches them as `.left` / `.right`
    /// only — never by a runtime `Side`, which would put a branch in the walk.
    pub(crate) sides: Sides<ChildPlan<'a>>,
    /// `None` on the levels that build no column table; [`column_pairs`]
    /// then resolves a column a cell.
    pub(crate) right_cols: Option<&'a RightColumns<'a>>,
    /// A level folded on its wanted cells only: a bit a cell, each row of
    /// `g_width.div_ceil(64)` words. The row loop offers no whole row.
    pub(crate) wanted: Option<&'a [u64]>,
}

mod columns;
pub(super) use columns::{RightColumns, ColumnSlice};
pub(super) use columns::{GROUPED_MIN_PAIRS, GROUPED_SUM_PAIRS, Grouping, order_by_left};
mod kernel;
pub(super) use kernel::*;
mod sink;
pub(super) use sink::*;
mod writer;
pub(super) use writer::*;
mod rows;
pub(super) use rows::*;
mod single_rows;
pub(super) use single_rows::*;
mod complete_rows;
pub(super) use complete_rows::*;
mod pair_rows;
pub(super) use pair_rows::run_level_rows_pairs;
mod coefs;
pub(super) use coefs::run_counted_rows;
mod word_cells;
pub(super) use word_cells::{run_level_rows_marginal_sparse_words, run_level_rows_words, words_pay, words_pay_marginal, WordScratch};

#[cfg(test)]
mod tests;
