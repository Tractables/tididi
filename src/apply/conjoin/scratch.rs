//! Workspaces retained between conjunctions.

use super::*;
use crate::limits::Limits;
use crate::execution::pool::{Buffers, Drain, Pool, Pools, PooledScratch, Scratch};

#[derive(Default)]
pub(crate) struct ApplyScratch {
    pub(crate) workspace: Pool<ApplyWorkspace>,
    pub(crate) f_identity: Pool<Vec<bool>>,
    pub(crate) g_identity: Pool<Vec<bool>>,
    pub(crate) subvars: Pool<Vec<u32>>,
    pub(crate) marginal_stack: Pool<Vec<crate::vtree::VtreeIdx>>,
    pub(crate) cell_pairs: Pool<Vec<ChildPair>>,
    pub(crate) right_cols: Pool<Vec<ColumnSlice>>,
    /// The side maps of a relabelled level and the map it writes.
    pub(crate) relabel_left: Pool<Vec<u32>>,
    pub(crate) relabel_right: Pool<Vec<u32>>,
    pub(crate) relabel_map: Pool<Vec<u32>>,
    /// A streamed level's child rows read as floats, and its row sums.
    pub(crate) sum_floats: Pool<Vec<f64>>,
    /// Their dead cells, and the row sums' flags.
    pub(crate) sum_flags: Pool<Vec<u8>>,
    /// A summed level's child columns as floats under one scale.
    pub(crate) left_floats: Pool<Vec<f64>>,
    pub(crate) right_floats: Pool<Vec<f64>>,
    /// The slots of the child rows a streamed level keeps as floats.
    pub(crate) row_slots: Pool<Vec<u32>>,
    /// The tables of a conjunction with one leaf set inside the other, by
    /// node of the larger vtree, every entry free between conjunctions:
    /// checked out preserving.
    pub(crate) cone_targets: Pool<Vec<crate::restructure::embed::Target>>,
    pub(crate) cone_slots: Pool<Vec<super::view::Slot>>,
    /// The smaller operand's leaves and their images.
    pub(crate) cone_leaves: Pool<Vec<(crate::vtree::VtreeIdx, crate::vtree::VtreeIdx)>>,
    /// The tables of a conjunction across leaf sets neither equal nor nested.
    pub(crate) union: Pool<super::union::UnionTables>,
}

impl Pools for ApplyScratch {
    fn pools(&self, visit: &mut dyn FnMut(&dyn Drain)) {
        visit(&self.workspace);
        visit(&self.f_identity);
        visit(&self.g_identity);
        visit(&self.subvars);
        visit(&self.marginal_stack);
        visit(&self.cell_pairs);
        visit(&self.right_cols);
        visit(&self.relabel_left);
        visit(&self.relabel_right);
        visit(&self.relabel_map);
        visit(&self.sum_floats);
        visit(&self.sum_flags);
        visit(&self.left_floats);
        visit(&self.right_floats);
        visit(&self.row_slots);
        visit(&self.cone_targets);
        visit(&self.cone_slots);
        visit(&self.cone_leaves);
        visit(&self.union);
    }
}

/// Own the buffers for an entire conjunction; the level sweep borrows them.
#[derive(Default)]
pub(crate) struct ApplyWorkspace {
    pub(super) f_widths: Vec<usize>,
    pub(super) g_widths: Vec<usize>,
    pub(super) f_identity: Vec<bool>,
    pub(super) g_identity: Vec<bool>,
    pub(super) f_pairs_scratch: Vec<ChildPair>,
    pub(super) g_pairs_scratch: Vec<ChildPair>,
    /// The coefficients a counted level's build writes, by arena slot.
    pub(super) coef_lane: Vec<crate::diagram::PairCount>,
    pub(super) products: products::Products,
    pub(super) stream_cache: StreamCache,
    pub(super) prefilter_masks: liveness::PrefilterMaskScratch,
    pub(super) words: WordScratch,
    pub(super) cone: super::setup::ConeLists,
    pub(super) lists: super::setup::SweepLists,
    /// Each operand's marginality at every level, where some level is
    /// marginal at entry (`EntryMarginality`).
    pub(super) entry_marginal: super::setup::Operands<Vec<bool>>,
    /// The levels at which both operands are constant true, where the setup
    /// looks for them (`mark_constant_true`).
    pub(super) constant: Vec<bool>,
    /// The levels a conjunction that adopts `f`'s level array builds into,
    /// every one empty between conjunctions (`drive::apply_and_held`).
    pub(super) side: Vec<crate::diagram::TddLevel>,
}

impl Buffers for ApplyWorkspace {
    fn buffers(&mut self, visit: &mut dyn FnMut(&mut dyn Scratch)) {
        visit(&mut self.f_widths);
        visit(&mut self.g_widths);
        visit(&mut self.f_identity);
        visit(&mut self.g_identity);
        visit(&mut self.f_pairs_scratch);
        visit(&mut self.g_pairs_scratch);
        visit(&mut self.coef_lane);
        self.products.buffers(visit);
        self.stream_cache.buffers(visit);
        self.prefilter_masks.buffers(visit);
        self.words.buffers(visit);
        self.cone.buffers(visit);
        self.lists.buffers(visit);
        visit(&mut self.entry_marginal.f);
        visit(&mut self.entry_marginal.g);
        visit(&mut self.constant);
        visit(&mut self.side);
    }
}

impl PooledScratch for ApplyWorkspace {
    fn prepare(&mut self) {
        self.f_pairs_scratch.clear();
        self.g_pairs_scratch.clear();
    }

    fn retain(&mut self, lim: &Limits) -> usize {
        self.lists.clear();
        self.stream_cache.discard_columns();
        self.release_oversized(lim)
    }
}
