//! Apply setup: the levels a conjunction visits, their width and
//! marginal-entry snapshot, the sparse and budget pre-scan, and the grid and
//! product-list allocation, bundled into `ApplyRun` by `apply_and_setup` for
//! the driver to sweep with.

use crate::apply::conjoin::held::{Held, Here, Levels};
use super::marginal_plan::EntryMarginality;
use super::price::{combinations_bound, over_floor};
use super::products::Products;
use super::route::{LevelMarg, SparseGate};
use super::scratch::ApplyWorkspace;
use super::sparse::{SparseThresholds, sparse_thresholds};
use super::{OperationError, liveness};
use crate::Engine;
use crate::diagram::*;
use crate::value::StreamCache;
use crate::restructure::embed::Plan;
use crate::vtree::{Vtree, VtreeIdx};

/// A set of vtree nodes handed to the sweep: the levels it sums out, or an
/// operand's free levels. A membership array, a placement's free levels, or
/// nothing.
#[derive(Clone, Copy, Default)]
pub(crate) struct VtreeMask<'a>(Members<'a>);

#[derive(Clone, Copy, Default)]
enum Members<'a> {
    #[default]
    Empty,
    Flags(&'a [bool]),
    Free(&'a Plan),
}

impl<'a> VtreeMask<'a> {
    /// The set `members` describes; `None` is the empty set.
    pub(crate) fn new(members: Option<&'a [bool]>) -> Self {
        VtreeMask(members.map_or(Members::Empty, Members::Flags))
    }

    /// The free levels of a diagram placed by `plan`.
    pub(crate) fn free_of(plan: &'a Plan) -> Self {
        VtreeMask(Members::Free(plan))
    }

    /// Whether the set was given at all — what the streaming scratch and its
    /// pooling are conditioned on.
    #[inline]
    pub(crate) fn is_empty(self) -> bool {
        matches!(self.0, Members::Empty)
    }

    /// Whether vtree node `t_idx` is in the set.
    #[inline]
    pub(crate) fn contains(self, t_idx: usize) -> bool {
        match self.0 {
            Members::Empty => false,
            Members::Flags(members) => members[t_idx],
            Members::Free(plan) => plan.is_free(VtreeIdx(t_idx as u32)),
        }
    }
}

/// The levels a conjunction visits: every level but those under a free
/// level ([`ApplyRun::cone`]), which the result takes whole with its region
/// and no other level reads. With no free level that is every level, read
/// off the vtree; otherwise the setup lists them in one pass over the
/// internal levels, which also counts the nodes of the free levels.
#[derive(Clone, Copy)]
pub(super) struct Cone<'a> {
    /// The internal levels no operand is free at, bottom-up: the levels the
    /// sweep builds or carries as identity levels.
    pub(super) built: &'a [VtreeIdx],
    /// For each level of `built`, the node count of the free levels before it
    /// bottom-up; empty when no level is free.
    free_before: &'a [u64],
    /// The free levels whose parent is not free, the tops of the regions.
    pub(super) tops: &'a [VtreeIdx],
    /// Every free internal level, its region's top included, bottom-up.
    pub(super) free: &'a [VtreeIdx],
    /// The leaves under no free level.
    pub(super) leaves: &'a [VtreeIdx],
    /// The node count of the free levels, as the result holds them.
    pub(super) free_nodes: u64,
    /// Whether both operands are constant true at every free level, as the
    /// conjunction found them ([`mark_constant_true`]) rather than as a
    /// placement left them: each top is then an identity level of both.
    pub(super) constant: bool,
    /// Each operand's free levels.
    masks: Operands<VtreeMask<'a>>,
    /// Whether `built` ends at `g`'s top, below the chain from there to the
    /// root, which the free levels hold and at each level of which `g` is
    /// its output passing through: the sweep goes on up the chain a level
    /// at a time, and stops at the first level whose products are `f`'s
    /// nodes in order (`drive::sweep_levels`).
    pub(super) chain: bool,
}

impl Cone<'_> {
    /// Whether either operand is free at `t`: the sweep does not build it.
    #[inline]
    pub(super) fn free_at(self, t: usize) -> bool {
        self.masks.f.contains(t) || self.masks.g.contains(t)
    }

    /// Whether `f` is free at `t`.
    #[inline]
    pub(super) fn free_in_f(self, t: usize) -> bool {
        self.masks.f.contains(t)
    }

    /// Whether `g` is free at `t`.
    #[inline]
    pub(super) fn free_in_g(self, t: usize) -> bool {
        self.masks.g.contains(t)
    }

    /// The node count of the free levels before the `k`-th level of `built`
    /// bottom-up.
    #[inline]
    pub(super) fn free_before(self, k: usize) -> u64 {
        self.free_before.get(k).copied().unwrap_or(0)
    }

    /// Every level the conjunction visits: the leaves, the built levels and
    /// the tops.
    pub(super) fn nodes(self) -> impl Iterator<Item = usize> {
        self.leaves
            .iter()
            .chain(self.built)
            .chain(self.tops)
            .map(|t| t.idx())
    }
}

/// The lists a [`Cone`] reads when some level is free, kept between
/// conjunctions in the [`ApplyWorkspace`].
#[derive(Default)]
pub(super) struct ConeLists {
    built: Vec<VtreeIdx>,
    free_before: Vec<u64>,
    tops: Vec<VtreeIdx>,
    free: Vec<VtreeIdx>,
    leaves: Vec<VtreeIdx>,
}

impl ConeLists {
    pub(super) fn buffers(
        &mut self,
        visit: &mut dyn FnMut(&mut dyn crate::execution::pool::Scratch),
    ) {
        visit(&mut self.built);
        visit(&mut self.free_before);
        visit(&mut self.tops);
        visit(&mut self.free);
        visit(&mut self.leaves);
    }
}

/// [`SweepLists::moved`]: the level was carried from `f`.
const MOVED_F: u8 = 1;
/// [`SweepLists::moved`]: the level was carried from `g`.
const MOVED_G: u8 = 2;
/// [`SweepLists::moved`]: the relabelling route moved the level.
const RELABELLED: u8 = 4;

/// The operand a [`SweepLists::moved`] entry says an identity fast path
/// moved the level from untouched: 1 for `f`, 2 for `g`, 0 otherwise.
#[inline]
fn identity_carrier(moved: u8) -> u8 {
    if moved & RELABELLED != 0 {
        0
    } else {
        moved
    }
}

/// [`SweepLists::seat_closes`] on a level's [`SweepLists::moved`] entry.
#[inline]
fn seat_closes(moved: u8, closed: Operands<bool>) -> bool {
    match moved {
        0 => true,
        _ if moved & RELABELLED == 0 => false,
        _ => !if moved & MOVED_F != 0 { closed.f } else { closed.g },
    }
}

/// What one sweep lists as it goes, kept between conjunctions in the
/// [`ApplyWorkspace`]: every list empty and `moved` all zero between
/// conjunctions, which [`clear`](Self::clear) restores by the levels
/// `carried` lists.
#[derive(Default)]
pub(super) struct SweepLists {
    /// The levels the identity fast paths and the relabelling route moved
    /// into the output, as `(level, from f)`, in the order they moved.
    pub(super) carried: Vec<(usize, bool)>,
    /// Those of `carried` the relabelling route moved: the level is its
    /// carrier's, but a subtree under it is not, so the output owes it as a
    /// level it built.
    pub(super) relabel_moved: Vec<usize>,
    /// For each level, how the sweep moved it: [`MOVED_F`] or [`MOVED_G`],
    /// with [`RELABELLED`] where the relabelling route moved it; zero for
    /// every level outside `carried`.
    moved: Vec<u8>,
    /// The levels whose nodes and arena a sparse walk took from f
    /// ([`Made::F`](super::Made::F)) on a sweep that gives its operands back
    /// when refused: f's level holds the output level's empty ones until
    /// then.
    pub(super) lent: Vec<usize>,
    /// The levels a plain conjunction built as an operand holds its level,
    /// node for node and pair for pair: those a sparse walk made f's
    /// ([`Made::F`](super::Made::F), [`Made::CopiedF`](super::Made::CopiedF)),
    /// and those found equal to an operand's once built, each with the
    /// operand, 1 for f and 2 for g. The nodes of their children have there
    /// the contexts the operand's nodes have, and are named where the
    /// operand's are.
    pub(super) as_operand: Vec<(usize, u8)>,
    /// The pass levels the cells of
    /// [`take_pass_level`](super::relabel::take_pass_level) wrote over an
    /// internal passed child, as `(level, passed child, dropped)`, `dropped`
    /// where a carrier pair lost its product with some passing node: which
    /// of their children are named where the operands' are and keep the
    /// operands' distinct contexts (`loose_levels`, `split_built`).
    pub(super) pass_levels: Vec<(usize, VtreeIdx, bool)>,
    /// The levels built on their wanted cells alone: a cell of a child that
    /// no wanted cell reads is named by no pair (`loose_levels`).
    pub(super) kept: Vec<usize>,
    /// The levels the sparse leaf arm joined under a vtree leaf where g's
    /// level held each live product of the other child for every label an
    /// f pair can have ([`apply_sparse_level`](super::sparse::apply_sparse_level)):
    /// each node of that child is named there wherever f's nodes of it are
    /// named in f, which the result's loose levels read (`loose_levels`).
    pub(super) outer_held: Vec<usize>,
    /// The levels a plain conjunction built, and of those the levels it owes
    /// the twin contraction and the levels it does not.
    pub(super) built: Vec<VtreeIdx>,
    pub(super) owed_twins: Vec<VtreeIdx>,
    pub(super) twin_free: Vec<VtreeIdx>,
    /// The stack of a walk down a region (`region::constant_true`).
    pub(super) stack: Vec<VtreeIdx>,
    /// The levels a conjunction that is not plain built structural over a
    /// marginal child, bottom-up: the inlining of marginal references visits
    /// only these.
    pub(super) inline_at: Vec<VtreeIdx>,
    /// For each level, which operands had a summed-out level under it when
    /// the conjunction began: bit 0 `f`, bit 1 `g`. Filled only where the
    /// count column is on and an operand has a summed-out level; empty, no
    /// operand level has one under it.
    pub(super) under_marginal: Vec<u8>,
    /// The levels the coefficient pass left with no node repeating a pair
    /// (`counted::multiply_level`).
    pub(super) whole: Vec<VtreeIdx>,
    /// A walk's f pair of each output pair, empty between levels
    /// (`counted::FPairs`).
    pub(super) f_pairs: super::counted::FPairs,
}

impl SweepLists {
    /// Record that the sweep moved level `t` from `f` (`from_f`) or `g`
    /// into the output, by the relabelling route when `relabelled`.
    #[inline]
    pub(super) fn carry(&mut self, t: usize, from_f: bool, relabelled: bool) {
        self.carried.push((t, from_f));
        let from = if from_f { MOVED_F } else { MOVED_G };
        if relabelled {
            self.relabel_moved.push(t);
            self.moved[t] = from | RELABELLED;
        } else {
            self.moved[t] = from;
        }
    }

    /// Whether the sweep moved level `t` from `f` (`from_f`) or `g`, by
    /// either route.
    #[inline]
    pub(super) fn carried_from(&self, t: usize, from_f: bool) -> bool {
        self.moved[t] & if from_f { MOVED_F } else { MOVED_G } != 0
    }

    /// The operand an identity fast path moved level `t` from untouched:
    /// 1 for `f`, 2 for `g`, 0 for a level the sweep built or the
    /// relabelling route moved.
    #[inline]
    pub(super) fn identity_carrier(&self, t: usize) -> u8 {
        identity_carrier(self.moved[t])
    }

    /// List in `built` the levels of `cone` and of `chain`, the levels of
    /// the chain above it the sweep built ([`Cone::chain`]), no identity fast
    /// path moved: the levels a plain conjunction built, the relabelled ones
    /// included.
    #[inline(always)]
    pub(super) fn collect_built(&mut self, cone: &[VtreeIdx], chain: &[VtreeIdx]) {
        let Self { moved, built, .. } = self;
        for levels in [cone, chain] {
            built.extend(levels.iter().copied().filter(|t| identity_carrier(moved[t.idx()]) == 0));
        }
    }

    /// Whether the seat closes level `t`, given whether `f` and `g` were
    /// closed when the sweep began: a level the sweep built, or one the
    /// relabelling route moved from a carrier that was not closed. A level
    /// either route moved untouched otherwise is as its carrier's last
    /// close left it.
    #[inline]
    pub(super) fn seat_closes(&self, t: usize, closed: Operands<bool>) -> bool {
        seat_closes(self.moved[t], closed)
    }

    /// Keep in `built` only the levels the seat closes
    /// ([`seat_closes`](Self::seat_closes)).
    pub(super) fn keep_seat_closes(&mut self, closed: Operands<bool>) {
        let Self { built, moved, .. } = self;
        built.retain(|t| seat_closes(moved[t.idx()], closed));
    }

    /// Empty every list and zero `moved` where `carried` set it, for the
    /// next conjunction.
    pub(super) fn clear(&mut self) {
        for &(t, _) in &self.carried {
            self.moved[t] = 0;
        }
        self.carried.clear();
        self.relabel_moved.clear();
        self.lent.clear();
        self.as_operand.clear();
        self.pass_levels.clear();
        self.kept.clear();
        self.outer_held.clear();
        self.built.clear();
        self.owed_twins.clear();
        self.twin_free.clear();
        self.stack.clear();
        self.inline_at.clear();
        self.under_marginal.clear();
        self.whole.clear();
    }

    /// Ready the lists for a conjunction over `num_nodes` levels.
    ///
    /// # Errors
    ///
    /// [`OperationError::OverBudget`] when `moved` cannot grow.
    fn begin(
        &mut self,
        lim: &crate::limits::Limits,
        num_nodes: usize,
    ) -> Result<(), OperationError> {
        debug_assert!(self.carried.is_empty() && self.moved.iter().all(|&m| m == 0));
        if self.moved.len() < num_nodes {
            lim.try_resize(&mut self.moved, num_nodes, 0)?;
        }
        Ok(())
    }

    pub(super) fn buffers(
        &mut self,
        visit: &mut dyn FnMut(&mut dyn crate::execution::pool::Scratch),
    ) {
        visit(&mut self.carried);
        visit(&mut self.relabel_moved);
        visit(&mut self.moved);
        visit(&mut self.lent);
        visit(&mut self.as_operand);
        visit(&mut self.pass_levels);
        visit(&mut self.kept);
        visit(&mut self.outer_held);
        visit(&mut self.built);
        visit(&mut self.owed_twins);
        visit(&mut self.twin_free);
        visit(&mut self.stack);
        visit(&mut self.inline_at);
        visit(&mut self.under_marginal);
        visit(&mut self.whole);
        self.f_pairs.visit(visit);
    }
}

/// Bundled result of `apply_and_setup` — the per-apply working state produced
/// before the bottom-up level sweep.
pub(super) struct ApplyRun<'a, 'r> {
    pub(super) levels: &'a mut [TddLevel],
    pub(super) f_widths: &'a mut Vec<usize>,
    pub(super) g_widths: &'a mut Vec<usize>,
    /// The sparse-route thresholds this apply decides by.
    pub(super) thresholds: SparseThresholds,
    /// Lazily computed child columns for the streaming-marginal path. See
    /// [`StreamCache`].
    pub(super) stream_cache: &'a mut StreamCache,
    pub(super) products: &'a mut Products,
    /// Which levels of each operand were marginal at apply entry. See
    /// [`EntryMarginality`].
    pub(super) entry_marginality: EntryMarginality<'r>,
    /// `g_identity[t]` — g computes constant-true over subtree `t`, so f's
    /// nodes pass through unchanged. Lazily accreted, so a false reading only
    /// costs a fallback to the dense grid.
    pub(super) g_identity: &'a mut Vec<bool>,
    /// The symmetric flag for f.
    pub(super) f_identity: &'a mut Vec<bool>,
    /// Decode buffers for one cell's pairs, one per operand.
    pub(super) f_pairs_scratch: &'a mut Vec<ChildPair>,
    pub(super) g_pairs_scratch: &'a mut Vec<ChildPair>,
    pub(super) coef_lane: &'a mut Vec<crate::diagram::PairCount>,
    /// The four dead-pair pre-filter masks, reused across internal levels.
    pub(super) prefilter_masks: &'a mut liveness::PrefilterMaskScratch,
    /// The g-pair vectors of the levels whose cells are read by them.
    pub(super) words: &'a mut super::WordScratch,
    /// What the sweep lists as it goes: the levels it carried, lent and
    /// built as an operand holds them, among others ([`SweepLists`]).
    pub(super) lists: &'r mut SweepLists,
    /// Whether the sweep must give its operands back when refused: it drops
    /// no operand level, and the levels it carried and lent go back to the
    /// operands.
    pub(super) restoring: bool,
    /// Whether the result takes `f`'s level array, which keeps `f`'s free
    /// regions in place: the sweep builds into a side array, which takes
    /// only each region's top from `f`, and the finish moves the levels it
    /// visited into `f`'s array (`drive::apply_and_held`).
    pub(super) adopted: bool,
    /// Whether the sweep stopped short of the root on the chain from `g`'s
    /// top ([`Cone::chain`]): every level above, and the output, are `f`'s
    /// as stored.
    pub(super) stopped: bool,
    /// Whether nothing but pairs changes hands: no weights, no summed-out
    /// or marginal level. Only such a conjunction
    /// reads [`SweepLists::as_operand`].
    pub(super) plain: bool,
    /// Whether a level the sweep has built or carried so far is marginal.
    /// With [`entry_marginality`](Self::entry_marginality) it says whether
    /// any level of the operands or of the output may be marginal, without
    /// a walk over the levels.
    pub(super) built_marginal: bool,
    /// Whether the sweep built a level with no node: the conjunction is
    /// false, and the sweep stopped there.
    pub(super) dead: bool,
    /// Whether an operand is read through a view that passes through some
    /// node.
    pub(super) passing: bool,
    /// Each operand's free levels: internal nodes no variable it was placed
    /// with is under, whose levels are left empty and read as the constant
    /// true level, one node true on both sides, they stand for. The result
    /// takes the other operand's level at each, a free level where both are
    /// free, before the sweep; the conjunction visits only the levels of the
    /// cone, which no free level is over.
    pub(super) cone: Cone<'r>,
}

/// One internal vtree level's identity: the node, its two children, and both
/// operands' widths at each of the three.
///
/// The widths come from the entry snapshot, not from the levels themselves —
/// an identity fast path steals an operand's level mid-sweep, which zeroes the
/// width the level would report.
#[derive(Clone, Copy)]
pub(super) struct LevelShape {
    pub(super) t: VtreeIdx,
    pub(super) left: VtreeIdx,
    pub(super) right: VtreeIdx,
    /// f's widths at the three nodes.
    pub(super) f: OperandWidths,
    /// g's, likewise.
    pub(super) g: OperandWidths,
}

/// One value per operand, named by the operand rather than by a child side.
#[derive(Clone, Copy, Default)]
pub(super) struct Operands<T> {
    pub(super) f: T,
    pub(super) g: T,
}

/// One operand's widths across a level and its two children.
///
/// The three names are the vtree axis — `here` is the level itself, `left` and
/// `right` its children — so which operand a width belongs to is said once, by
/// the field of [`LevelShape`] this sits in.
#[derive(Clone, Copy)]
pub(super) struct OperandWidths {
    pub(super) here: usize,
    pub(super) left: usize,
    pub(super) right: usize,
}

impl ApplyRun<'_, '_> {
    /// The shape of the level at `t`, read off the entry width snapshot.
    pub(super) fn shape(&self, t: VtreeIdx, left: VtreeIdx, right: VtreeIdx) -> LevelShape {
        let (t_idx, left_idx, right_idx) = (t.idx(), left.idx(), right.idx());
        LevelShape {
            t,
            left,
            right,
            f: OperandWidths {
                here: self.f_widths[t_idx],
                left: self.f_widths[left_idx],
                right: self.f_widths[right_idx],
            },
            g: OperandWidths {
                here: self.g_widths[t_idx],
                left: self.g_widths[left_idx],
                right: self.g_widths[right_idx],
            },
        }
    }

    /// This level's marginality, in the two senses [`route_level`](super::route::route_level) needs.
    pub(super) fn level_marginal(
        &self,
        here: Operands<Here<'_>>,
        shape: LevelShape,
        targets: VtreeMask<'_>,
    ) -> LevelMarg {
        let (t_idx, left_idx, right_idx) = (shape.t.idx(), shape.left.idx(), shape.right.idx());
        let (left_now, right_now) = (self.levels[left_idx].is_marginal(), self.levels[right_idx].is_marginal());
        LevelMarg {
            left_now,
            right_now,
            left_any: left_now || here.f.left.is_marginal() || here.g.left.is_marginal(),
            right_any: right_now || here.f.right.is_marginal() || here.g.right.is_marginal(),
            is_target: targets.contains(t_idx),
        }
    }

    /// Whether the sparse routes are open at this level, and whether the
    /// children's live products are sparse enough for the scatter walk.
    ///
    /// The widths are multiplied in `u64`, so that a 32-bit target routes a
    /// level as a 64-bit one does, and the density test is exact arithmetic
    /// on `u128`: the two maxima's product overflows `u64` on wide levels.
    ///
    /// The two routes also differ in what they do to the children first. A
    /// child the sparse pipeline built has a product list and no grid, and a
    /// dense route here fills that grid before its own, at the product of the
    /// operands' widths there; a child the dense pipeline built has a grid and
    /// no product list, and the sparse route scans every cell of it for one.
    /// `child_grid_wins` says whether the grids the dense route would fill
    /// outweigh the grids the sparse route would scan — and at least one of
    /// the former is over the size floor and sparse against its live products
    /// — so that the dense route's setup alone loses to the scatter walk,
    /// however small this level's own grid is.
    ///
    /// A level is big when its grid has more than `min_grid` cells or its
    /// operands' pairs more than `min_grid` combinations
    /// ([`combinations_bound`]): the dense route walks every combination of
    /// a cell's two nodes' pairs, so an operand's root, one node over a long
    /// pair list, can cost the dense walk billions of combinations in a grid
    /// of one cell.
    ///
    /// Each test runs only where `route_level` reads its answer, and is false
    /// elsewhere: the child grids' where the routes are available and this
    /// level is not big, and only past a child built sparse; the density
    /// test where the level is big. Most levels are small over dense children
    /// and run neither.
    #[inline(always)]
    pub(super) fn sparse_gate(
        &self,
        shape: LevelShape,
        f_level: &TddLevel,
        g_level: &TddLevel,
    ) -> SparseGate {
        let LevelShape {
            left, right, f, g, ..
        } = shape;
        let cells = |f_width: usize, g_width: usize| f_width as u64 * g_width as u64;
        let (max_left, max_right) = (cells(f.left, g.left), cells(f.right, g.right));
        let min_grid = self.thresholds.min_grid as u64;
        let live = |child: VtreeIdx| self.products.live(child.idx()) as u128;
        let factor = self.thresholds.sparsity_factor;
        let ungridded = |child: VtreeIdx| self.products.arena.is_sparse(child.idx());
        let child_grids = || {
            let wide_and_sparse = |child: VtreeIdx, max: u64| {
                ungridded(child) && max > min_grid && factor * live(child) < max as u128
            };
            if !(wide_and_sparse(left, max_left) || wide_and_sparse(right, max_right)) {
                return false;
            }
            let split = |child: VtreeIdx, max: u64| {
                if ungridded(child) {
                    (max as u128, 0)
                } else {
                    (0, max as u128)
                }
            };
            let ((fill_l, scan_l), (fill_r, scan_r)) =
                (split(left, max_left), split(right, max_right));
            fill_l + fill_r > scan_l + scan_r
        };
        let available = self.products.arena.is_bump();
        let big = over_floor(cells(f.here, g.here), f_level, g_level, min_grid);
        let child_grid_wins = available && !big && child_grids();
        let walked = available && (big || child_grid_wins);
        let pairs = |l: &TddLevel| (l.pairs.len() + l.node_count()) as u128;
        let rows_win = |sibling: VtreeIdx, max: u64| {
            walked && {
                let read = live(sibling) + pairs(f_level) + pairs(g_level);
                u128::from(cells(f.here, g.here)) + u128::from(max) < 2 * read
            }
        };
        SparseGate {
            available,
            density_wins: available
                && (big || child_grid_wins)
                && max_left > 0
                && max_right > 0
                && factor * live(left) * live(right) < max_left as u128 * max_right as u128,
            child_grid_wins,
            big,
            rows_win_left: rows_win(left, max_left),
            rows_win_right: rows_win(right, max_right),
        }
    }

    /// Release a built level's children's grids for a later level to reuse,
    /// except the output's: an operand's root can sit below levels the
    /// operand still holds pairs at, which the sweep builds as well, and the
    /// output is read off the root's grid once the sweep ends.
    pub(super) fn reclaim_child_grids(&mut self, left: usize, right: usize, output: VtreeIdx) {
        for child in [left, right] {
            if child != output.idx() {
                self.products
                    .reclaim_child(child, self.f_widths[child], self.g_widths[child]);
            }
        }
    }

    pub(super) fn ensure_product_list_for_child(
        &mut self,
        eng: &Engine,
        child: usize,
    ) -> Result<(), OperationError> {
        self.products.ensure_product_list_for_child(
            eng,
            child,
            self.f_widths[child],
            self.g_widths[child],
            self.g_identity[child],
            self.f_identity[child],
        )
    }

    pub(super) fn materialize_dense_child(
        &mut self,
        eng: &Engine,
        child: usize,
    ) -> Result<(), OperationError> {
        self.products.materialize_dense_child(
            eng,
            child,
            self.f_widths[child],
            self.g_widths[child],
            self.g_identity[child],
            self.f_identity[child],
        )
    }
}

/// What [`survey`] reads off the operands besides their widths.
struct Snapshot {
    /// The dense-route cell count `preflight_dense_budget` reads.
    total_cells: u64,
    /// Whether either operand has a marginal level at entry.
    any_entry_marginal: bool,
    /// Whether some internal level's grid is over the sparse gate's
    /// `min_grid`.
    might_use_sparse: bool,
}

/// Find the levels a conjunction visits ([`Cone`]), listing them in
/// `lists` when some level is free, and snapshot both operands' widths
/// there; note whether either operand carries a marginal level at entry,
/// and if one does, each operand's marginality at every level in
/// `marginal`; sum the dense-route cell count `preflight_dense_budget`
/// reads, and say whether any internal level's grid, or the combinations of
/// its operands' pairs, is over `min_grid`: all in one pass over the levels.
///
/// A free level has width 1 in its operand, so its cells are the nodes of
/// the level the result takes there: the other operand's, or one node where
/// both are free. Only an operand with no marginal level is given free
/// levels ([`apply_and_restoring`](super::drive::apply_and_restoring)), and a free
/// level is empty, so no leaf under a free level is read for marginality.
///
/// Must run before the sweep's identity swaps steal levels, which zeroes
/// `reference_slot_count` and clears `is_marginal`.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when a list cannot grow.
// Out of line, as is `survey_listed`: inlined, the code of its loop moved
// with unrelated edits to `apply_and_setup`.
#[inline(never)]
fn survey<'r, L: Levels + ?Sized, const PASSING: bool>(
    eng: &Engine,
    vtree: &'r Vtree,
    ops: Operands<&L>,
    masks: Operands<VtreeMask<'r>>,
    min_grid: usize,
    (widths, marginal): (Operands<&mut [usize]>, Operands<&mut [bool]>),
    lists: &'r mut ConeLists,
) -> Result<(Snapshot, Cone<'r>), OperationError> {
    let Operands { f, g } = ops;
    let Operands {
        f: f_widths,
        g: g_widths,
    } = widths;
    let Operands {
        f: f_marginal,
        g: g_marginal,
    } = marginal;
    let internal = vtree.internal_bottomup_slice();
    let leaf_cells = (LEAF_WIDTH * LEAF_WIDTH) as u64;
    // The cells are summed saturating, which no order of the terms changes.
    let mut total_cells = match leaf_cells <= min_grid as u64 {
        true => u64::from(vtree.num_leaves()).saturating_mul(leaf_cells),
        false => 0,
    };
    let mut might_use_sparse = false;
    let mut any_entry_marginal = false;
    let mut cells = |w1: usize, w2: usize, combinations: u128| {
        let cells = (w1 as u64).saturating_mul(w2 as u64);
        might_use_sparse |= cells > min_grid as u64 || combinations > min_grid as u128;
        if cells <= min_grid as u64 {
            total_cells = total_cells.saturating_add(cells);
        }
        cells
    };
    // A level no operand is free at, and a leaf, read off both operands.
    // The marginality of each level is kept from the first marginal one
    // on, the levels read before it being all clear.
    let mut level = |t: VtreeIdx, f_widths: &mut [usize], g_widths: &mut [usize]| {
        let (fl, gl) = (f.level_at(t.idx()), g.level_at(t.idx()));
        let (fm, gm) = (fl.is_marginal(), gl.is_marginal());
        if fm | gm && !any_entry_marginal {
            any_entry_marginal = true;
            f_marginal.fill(false);
            g_marginal.fill(false);
        }
        if any_entry_marginal {
            f_marginal[t.idx()] = fm;
            g_marginal[t.idx()] = gm;
        }
        let (w1, w2) = match vtree.node(t).is_leaf() {
            true => (LEAF_WIDTH, LEAF_WIDTH),
            false => (
                if PASSING { f.width_at(t.idx()) } else { fl.slot_count() },
                if PASSING { g.width_at(t.idx()) } else { gl.slot_count() },
            ),
        };
        f_widths[t.idx()] = w1;
        g_widths[t.idx()] = w2;
        (w1, w2)
    };
    // A region is a leaf `leaf_bottomup_slice` does not list: a vtree with
    // one lists its leaves as the children of its levels below.
    if masks.f.is_empty() && masks.g.is_empty() && !vtree.has_regions() {
        let leaves = vtree.leaf_bottomup_slice();
        for &t in leaves {
            level(t, f_widths, g_widths);
        }
        for &t in internal {
            let (w1, w2) = level(t, f_widths, g_widths);
            cells(
                w1,
                w2,
                combinations_bound(f.level_at(t.idx()), g.level_at(t.idx())),
            );
        }
        let cone = Cone {
            built: internal,
            free_before: &[],
            tops: &[],
            free: &[],
            leaves,
            free_nodes: 0,
            constant: false,
            masks,
            chain: false,
        };
        let snapshot = Snapshot {
            total_cells,
            any_entry_marginal,
            might_use_sparse,
        };
        return Ok((snapshot, cone));
    }
    let lim = eng.limits();
    let ConeLists {
        built,
        free_before,
        tops,
        free,
        leaves,
    } = lists;
    built.clear();
    free_before.clear();
    tops.clear();
    free.clear();
    leaves.clear();
    lim.reserve(built, internal.len())?;
    lim.reserve(free_before, internal.len())?;
    lim.reserve(tops, internal.len())?;
    lim.reserve(free, internal.len())?;
    lim.reserve(leaves, vtree.num_leaf_nodes())?;
    let free_at = |t: VtreeIdx| masks.f.contains(t.idx()) || masks.g.contains(t.idx());
    let mut free_nodes = 0u64;
    for &t in internal {
        let at = t.idx();
        let (free_f, free_g) = (masks.f.contains(at), masks.g.contains(at));
        if free_f || free_g {
            debug_assert!(
                !f.level_at(at).is_marginal() && !g.level_at(at).is_marginal(),
                "an operand with a free level has a marginal level at {at}",
            );
            let width = |l: &L| if PASSING { l.width_at(at) } else { l.level_at(at).slot_count() };
            let w1 = if free_f { 1 } else { width(f) };
            let w2 = if free_g { 1 } else { width(g) };
            f_widths[at] = w1;
            g_widths[at] = w2;
            free_nodes = free_nodes.saturating_add(cells(w1, w2, 0));
            free.push(t);
            continue;
        }
        let (w1, w2) = level(t, f_widths, g_widths);
        cells(w1, w2, combinations_bound(f.level_at(at), g.level_at(at)));
        built.push(t);
        free_before.push(free_nodes);
        let (left, right) = vtree.children(t);
        for child in [left, right] {
            if vtree.node(child).is_leaf() {
                level(child, f_widths, g_widths);
                leaves.push(child);
            } else if free_at(child) {
                tops.push(child);
            }
        }
    }
    // A free root is the top of its region, under no built level; a leaf
    // root is the one level.
    let root = vtree.root();
    if vtree.node(root).is_leaf() {
        level(root, f_widths, g_widths);
        leaves.push(root);
    } else if free_at(root) {
        tops.push(root);
    }
    let cone = Cone {
        built,
        free_before,
        tops,
        free,
        leaves,
        free_nodes,
        constant: false,
        masks,
        chain: false,
    };
    let snapshot = Snapshot {
        total_cells,
        any_entry_marginal,
        might_use_sparse,
    };
    Ok((snapshot, cone))
}

/// [`survey`] of plain operands of which `g` is free at every internal level
/// but those of `listed`, children first, and the chain above them
/// ([`Cone::chain`]): only the levels listed, their leaf
/// children and their free children, the tops, are read. The output-node
/// cap counts the levels outside them by `f`'s node count, read only where
/// a cap is set.
#[expect(clippy::too_many_arguments, reason = "the survey's inputs and outputs")]
#[inline(never)]
fn survey_listed<'r>(
    eng: &Engine,
    vtree: &'r Vtree,
    ops: Operands<&Held<'_>>,
    masks: Operands<VtreeMask<'r>>,
    listed: &'r [VtreeIdx],
    min_grid: usize,
    widths: Operands<&mut [usize]>,
    lists: &'r mut ConeLists,
) -> Result<(Snapshot, Cone<'r>), OperationError> {
    let Operands { f, g } = ops;
    let lim = eng.limits();
    let ConeLists { tops, leaves, .. } = lists;
    tops.clear();
    leaves.clear();
    lim.reserve(tops, listed.len() + 1)?;
    lim.reserve(leaves, 2 * listed.len() + 1)?;
    let leaf_cells = (LEAF_WIDTH * LEAF_WIDTH) as u64;
    let mut total_cells = 0u64;
    let mut might_use_sparse = false;
    let mut swept_nodes = 0u64;
    for &t in listed {
        let at = t.idx();
        let (w1, w2) = (f.level(at).slot_count(), g.level(at).slot_count());
        widths.f[at] = w1;
        widths.g[at] = w2;
        swept_nodes += w1 as u64;
        let cells = (w1 as u64).saturating_mul(w2 as u64);
        let combinations = combinations_bound(f.level(at), g.level(at));
        might_use_sparse |= cells > min_grid as u64 || combinations > min_grid as u128;
        if cells <= min_grid as u64 {
            total_cells = total_cells.saturating_add(cells);
        }
        let (left, right) = vtree.children(t);
        for child in [left, right] {
            if vtree.node(child).is_leaf() {
                widths.f[child.idx()] = LEAF_WIDTH;
                widths.g[child.idx()] = LEAF_WIDTH;
                if leaf_cells <= min_grid as u64 {
                    total_cells = total_cells.saturating_add(leaf_cells);
                }
                leaves.push(child);
            } else if masks.g.contains(child.idx()) {
                widths.f[child.idx()] = f.level(child).slot_count();
                widths.g[child.idx()] = 1;
                tops.push(child);
            }
        }
    }
    let free_nodes = match lim.output_node_cap() {
        Some(_) => (f.tdd().levels.node_count() as u64).saturating_sub(swept_nodes),
        None => 0,
    };
    let cone = Cone {
        built: listed,
        free_before: &[],
        tops,
        free: &[],
        leaves,
        free_nodes,
        constant: false,
        masks,
        chain: true,
    };
    Ok((Snapshot { total_cells, any_entry_marginal: false, might_use_sparse }, cone))
}

/// Mark in `out` each internal level at which both operands are constant
/// true in the shape the builders give a level with no variable of the
/// diagram under it: one node of one pair, whose side toward a leaf names
/// the One label of a structural leaf and whose side toward an internal
/// child names the one node of a level marked so. Whether any level was
/// marked. Such a level's subtree is the same in both operands, and in their
/// conjunction, so the conjunction takes it whole as a free region
/// ([`Cone`]) instead of carrying it level by level.
///
/// A level whose children are not both marked or leaves is decided without
/// reading it.
pub(super) fn mark_constant_true(vtree: &Vtree, ops: Operands<&[TddLevel]>, out: &mut [bool]) -> bool {
    let leaves = vtree.num_leaf_nodes();
    let mut any = false;
    for &t in vtree.internal_bottomup_slice() {
        let (left, right) = vtree.children(t);
        let (left_leaf, right_leaf) = (left.idx() < leaves, right.idx() < leaves);
        let true_node = |d: &[TddLevel]| {
            let level = &d[t.idx()];
            let leaf_one = |leaf: VtreeIdx, side: EncodedChildRef| {
                !d[leaf.idx()].is_marginal() && side == ONE_LEAF_IDX.into()
            };
            if level.is_marginal() || level.node_count() != 1 {
                return false;
            }
            let mut pairs = level.pairs_iter_of_idx(0);
            match (pairs.next(), pairs.next()) {
                (Some(pair), None) => {
                    (!left_leaf || leaf_one(left, pair.left))
                        && (!right_leaf || leaf_one(right, pair.right))
                }
                _ => false,
            }
        };
        let marked = (left_leaf || out[left.idx()])
            && (right_leaf || out[right.idx()])
            && true_node(ops.f)
            && true_node(ops.g);
        out[t.idx()] = marked;
        any |= marked;
    }
    any
}

/// Conservative per-cell byte factor for the apply's product grid:
/// pairs (8B) + nodes (8B) + scratch (4–8B) ≈ 24B.
const APPLY_BYTES_PER_CELL: u64 = 24;

/// Refuse before allocating anything if a lower bound on the cells this apply
/// materializes already exceeds the soft budget less what the operation has
/// charged so far.
///
/// `total_cells` counts the levels at or under the sparse gate's `min_grid`,
/// which take a dense route whatever their density. It is a lower bound: a
/// level above the gate goes dense too when its products are not sparse, and
/// a level under it goes sparse when a child grid wins. A sparse level's
/// cost, the surviving pairs, is charged per push at each growth site.
/// `APPLY_BYTES_PER_CELL` is the pair, node and scratch bytes one dense cell
/// costs.
///
/// Nothing is reserved here; every arena growth in the apply is fallible at
/// its own site.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when the prediction does not fit.
fn preflight_dense_budget(
    lim: &crate::limits::Limits,
    total_cells: u64,
) -> Result<(), OperationError> {
    if let Some(rem) = lim.budget_headroom()
        && total_cells.saturating_mul(APPLY_BYTES_PER_CELL) > rem
    {
        return Err(OperationError::OverBudget);
    }
    Ok(())
}

/// Build the [`ApplyRun`] for one conjunction: find the levels it visits
/// and snapshot the operands there, refuse if the dense cells alone exceed
/// the budget, and take every pooled buffer the sweep needs. Each operand's
/// free levels are in `free`.
///
/// # Errors
///
/// [`OperationError::OverBudget`] from the dense preflight or a buffer reservation.
pub(super) fn apply_and_setup<'a, 'r: 'a>(
    eng: &Engine,
    vtree: &'r Vtree,
    ops: Operands<&Held<'_>>,
    (targets, free, found_free, listed): (VtreeMask<'_>, Operands<VtreeMask<'r>>, bool, Option<&'r [VtreeIdx]>),
    kind: crate::value::StreamKind,
    levels: &'a mut [TddLevel],
    scratch: &'r mut ApplyWorkspace,
) -> Result<ApplyRun<'a, 'r>, OperationError> {
    let num_nodes = vtree.num_nodes();
    let lim = eng.limits();
    let thresholds = sparse_thresholds(lim);
    let min_grid = thresholds.min_grid;

    let ApplyWorkspace {
        f_widths,
        g_widths,
        f_identity,
        g_identity,
        f_pairs_scratch,
        g_pairs_scratch,
        coef_lane,
        products,
        stream_cache,
        prefilter_masks,
        words,
        cone,
        lists,
        entry_marginal: marginal,
        constant,
        side: _,
    } = scratch;
    if f_widths.len() < num_nodes {
        f_widths.resize(num_nodes, 0);
    }
    if g_widths.len() < num_nodes {
        g_widths.resize(num_nodes, 0);
    }
    lists.begin(lim, num_nodes)?;
    for flags in [&mut marginal.f, &mut marginal.g] {
        if flags.len() < num_nodes {
            lim.try_resize(flags, num_nodes, false)?;
        }
    }
    // The subtrees at which both operands are constant true, where the
    // caller found some (`mark_constant_true`), are free in `g`, and so
    // taken from `f`.
    let free = match found_free {
        true => {
            let constant: &'r [bool] = &constant[..num_nodes];
            Operands {
                f: VtreeMask::default(),
                g: VtreeMask::new(Some(constant)),
            }
        }
        false => free,
    };
    let out = (
        Operands {
            f: &mut f_widths[..],
            g: &mut g_widths[..],
        },
        Operands {
            f: &mut marginal.f[..num_nodes],
            g: &mut marginal.g[..num_nodes],
        },
    );
    let (
        Snapshot {
            total_cells,
            any_entry_marginal,
            might_use_sparse,
        },
        cone,
    ) = match (listed, ops.f.own_levels(), ops.g.own_levels()) {
        (Some(listed), ..) => survey_listed(eng, vtree, ops, free, listed, min_grid, out.0, cone)?,
        (None, Some(f), Some(g)) => survey::<_, false>(eng, vtree, Operands { f, g }, free, min_grid, out, cone)?,
        (None, ..) if ops.f.passes_any() || ops.g.passes_any() => survey::<_, true>(eng, vtree, ops, free, min_grid, out, cone)?,
        (None, ..) => survey::<_, false>(eng, vtree, ops, free, min_grid, out, cone)?,
    };
    let cone = Cone {
        constant: found_free,
        ..cone
    };
    let marginal: &'r Operands<Vec<bool>> = marginal;
    let entry_marginality = EntryMarginality(any_entry_marginal.then_some(Operands {
        f: &marginal.f[..num_nodes],
        g: &marginal.g[..num_nodes],
    }));

    preflight_dense_budget(lim, total_cells)?;

    // Streaming-marginal scratch: lazily computed child columns for
    // streaming-target levels whose children are still explicit.
    stream_cache.reset(num_nodes, (!targets.is_empty()).then_some(kind));
    // With no level over the threshold, all the sparse infrastructure — product
    // lists, live counts, bump allocator — is skipped outright. A level under
    // a free level is taken whole with its region, and no level reads its
    // products.
    // A level with coefficients takes the sparse route (`counted`).
    let counted = vtree.counted() && (ops.f.tdd().has_pair_counts() || ops.g.tdd().has_pair_counts());
    products.reset(eng, might_use_sparse || counted, num_nodes, f_widths, g_widths, cone)?;

    Ok(ApplyRun {
        levels,
        f_widths,
        g_widths,
        thresholds,
        stream_cache,
        products,
        entry_marginality,
        g_identity,
        f_identity,
        f_pairs_scratch,
        g_pairs_scratch,
        coef_lane,
        prefilter_masks,
        words,
        lists,
        restoring: false,
        adopted: false,
        stopped: false,
        plain: false,
        built_marginal: false,
        dead: false,
        passing: false,
        cone,
    })
}

#[cfg(test)]
#[path = "tests/setup.rs"]
mod tests;
