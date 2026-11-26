//! Mid-compile marginal-clustering rotation pass: re-group two already-marginal
//! levels under one parent so `marginalize_closure` can collapse a whole
//! structural level out of a diagram that is still being built. The module's
//! one entry point is `rotate_marginal_cluster`.

use crate::Engine;

use crate::vtree::{RotationKind, Vtree, VtreeIdx};
use crate::vtree::rotate::RotationInfo;
use crate::diagram::Tdd;
use crate::limits::OperationError;

use super::local::{MinimizePairs, RotationObjective};

use super::probe::*;

/// Local per-level cost cap for a clustering rotation: skip it when the two
/// affected levels together exceed this many input pairs. A clustering rotation
/// multiset-expands the lower level by up to `bound_mult`× before
/// `marginalize_closure` collapses it, so the restructure churn scales with the
/// pre-rotation level size. Above this threshold that work is large while the
/// closure only removes final-size pairs, so the churn buys no peak reduction.
/// This is a *local* gate on the rotated levels, not a whole-diagram cost, and the
/// number is a policy value chosen at the same scale as the minimize twin-scan
/// cap (`CONTENT_SCAN_MAX_NODES`). Below it, rotate freely; above it, skip and
/// mark the pair tried.
const CLUSTER_MAX_LEVEL_PAIRS: usize = 131_072;

/// The fewest pairs a clustering rotation must save, its closure's credit
/// less the growth of its two levels. A kept rotation reshapes the vtree
/// every later step of the compile conjoins over, and a gain of a few pairs
/// does not pay for that: on one model-counting run, 23 rotations that each
/// saved fewer than 100 pairs left a later step at 75M pairs where it held
/// 29M without them, and the run took a third more instructions. The value
/// is a policy choice: 256, 1,024 and 4,096 all remove that cost, and 4,096
/// also declines rotations of 1,184 and 3,072 pairs that pay on another run.
const CLUSTER_MIN_GAIN: i64 = 256;

/// Collect candidate `(pivot, kind)` rotations in `subtree(root)`, bottom-up,
/// that would cluster two marginal levels under one parent. Read-only — does not touch the vtree Arc, so the
/// common "nothing to cluster" case costs no clone.
///
/// A `Left` rotation at `v=(A, w)`, `w=(B, C)` produces a lower node `(A, B)`:
/// it clusters `A = v.left` and `B = v.right.left`.
/// A `Right` rotation at `v=(w, C)`, `w=(A, B)` produces `(B, C)`: it clusters
/// `B = v.left.right` and `C = v.right`.
fn collect_cluster_candidates(tdd: &Tdd, root: VtreeIdx) -> Vec<(VtreeIdx, RotationKind)> {
    let vtree = &*tdd.vtree;
    let mut out = Vec::new();
    let mut nodes: Vec<VtreeIdx> = vtree.subtree(root).filter(|&n| !vtree.node(n).is_leaf()).collect();
    nodes.sort_unstable_by_key(|&n| vtree.topo_pos(n));
    for v in nodes {
        if tdd.levels[v.idx()].is_marginal() {
            continue;
        }
        let (vl, vr) = vtree.children(v);
        // `Left`: needs v.right internal; clusters v.left and v.right.left.
        if !vtree.node(vr).is_leaf() {
            let (vrl, _) = vtree.children(vr);
            if tdd.levels[vl.idx()].is_marginal() && tdd.levels[vrl.idx()].is_marginal() {
                out.push((v, RotationKind::Left));
            }
        }
        // `Right`: needs v.left internal; clusters v.left.right and v.right.
        if !vtree.node(vl).is_leaf() {
            let (_, vlr) = vtree.children(vl);
            if tdd.levels[vlr.idx()].is_marginal() && tdd.levels[vr.idx()].is_marginal() {
                out.push((v, RotationKind::Right));
            }
        }
    }
    out
}

/// Pair-count of the levels `marginalize_closure` would collapse if `seed`
/// (the rotation's new lower node `w_idx`) became a structural level over two
/// marginal children. Mirrors `marginalize_closure`'s parent climb without
/// mutating: a level collapses iff it is
/// non-leaf, non-marginal, and both children are (or will become) marginal;
/// each collapse can complete a cluster one level up. The summed pairs are the
/// size the imminent closure will remove — the credit that makes a clustering
/// rotation worth accepting even when its local restructure grew.
fn predict_closure_savings(tdd: &Tdd, vtree: &Vtree, seed: VtreeIdx) -> usize {
    let mut savings = 0usize;
    // The climb only goes up, so the one level that will be marginal without
    // being so yet is the last one it collapsed.
    let mut prev_collapsed: Option<VtreeIdx> = None;
    let mut cur = Some(seed);
    while let Some(t) = cur {
        let node = vtree.node(t);
        if node.is_leaf() || tdd.levels[t.idx()].is_marginal() {
            // Already marginal or a leaf: no pairs here, but it can be one
            // half of a cluster one level up. Keep climbing.
            cur = node.parent();
            continue;
        }
        let (l, r) = vtree.children(t);
        let marginal = |c: VtreeIdx| tdd.levels[c.idx()].is_marginal() || prev_collapsed == Some(c);
        if marginal(l) && marginal(r) {
            savings += tdd.levels[t.idx()].pair_copies();
            prev_collapsed = Some(t);
            cur = node.parent();
        } else {
            break;
        }
    }
    savings
}

/// The clustering pass's [`ProbeRule`]: the shared probe protocol, plus the two
/// things this pass knows that a pair-count delta cannot see.
///
/// It only wants a rotation that leaves `w` over two marginal children, it
/// needs a looser rebuild bound than the general search (clustering
/// full-expands `w` as a multiset before the closure removes it, so the tight
/// bound would bail on exactly the rotations worth making), and the win it is
/// buying is the closure that follows, not the rotation itself.
struct ClusterRule {
    bound_mult: usize,
}

impl ProbeRule for ClusterRule {
    /// Only a rotation that leaves `w` over two marginal children can produce a
    /// collapse — and a pivot whose two levels are already vast costs a
    /// `bound_mult`× multiset churn while the closure only removes final-size
    /// pairs, which measures as cost with no peak win. The pass marks such a
    /// pivot tried, so it is never reconsidered (levels only grow mid-compile).
    fn admits(&mut self, tdd: &Tdd, info: &RotationInfo) -> bool {
        let (wl, wr) = tdd.vtree.children(info.w_idx);
        if !(tdd.levels[wl.idx()].is_marginal() && tdd.levels[wr.idx()].is_marginal()) {
            return false;
        }
        pivot_pairs(tdd, info) <= CLUSTER_MAX_LEVEL_PAIRS
    }

    /// Generous: clustering two marginal children full-expands `w` as a
    /// multiset (no Boolean dedup) before the collapse removes it, so the tight
    /// default bound would bail on the rotations this pass exists for. The
    /// multiple still rejects pathological blow-up.
    fn bound(&mut self, tdd: &Tdd, info: &RotationInfo, _default_bound: usize) -> usize {
        pivot_pairs(tdd, info).saturating_mul(self.bound_mult).max(64)
    }

    /// The pair growth of the two rebuilt levels — the default objective's
    /// measurement, unchanged — against the pairs `marginalize_closure` is
    /// about to remove: the growth must be repaid by the imminent closure with
    /// [`CLUSTER_MIN_GAIN`] pairs to spare.
    ///
    /// A rotation with nothing to close is not this pass's business even when
    /// it happens to shrink, so no closure means a credit that declines.
    fn keeps(&mut self, probe: &RotationProbe<'_>, info: &RotationInfo) -> bool {
        let tdd = probe.diagram();
        let credit = match predict_closure_savings(tdd, &tdd.vtree, info.w_idx) {
            0 => i64::MIN / 2,
            savings => savings as i64,
        };
        MinimizePairs.delta(probe) + CLUSTER_MIN_GAIN <= credit
    }
}

impl Engine {
    /// Rotate within `root` to bring already-marginal levels under a common
    /// parent, then sum out that parent when doing so reduces pair count.
    ///
    /// A rotation is kept only when the closure saves at least 256 pairs more
    /// than the rotation adds to its two levels: the vtree a smaller gain
    /// leaves has been measured to cost later steps more than it saved.
    ///
    /// Returns the number of accepted rotations. Each preserves the count.
    /// `bound_mult` limits a
    /// trial's intermediate pairs to that multiple of the two original
    /// levels' pair count, with a minimum allowance of 64 pairs.
    ///
    /// `tried` records attempted directions by vtree index: bit 0 is left and
    /// bit 1 is right. Start with an empty or zero-filled vector; this method
    /// grows it as needed. Reuse it across calls on the same evolving diagram
    /// to avoid retrying rejected candidates; clear it for a different diagram.
    /// Retained entries may skip opportunities after a rotation, without
    /// changing the count.
    ///
    /// On a vtree with a region the home does not rotate: no rotation is
    /// tried, and each node in `root`'s subtree with only regions under it
    /// is summed out into one region, whose extent is theirs together.
    ///
    /// The diagram may acquire a new vtree allocation. Subsequent operands must
    /// use [`Tdd::vtree`]. A diagram over the old allocation is not transformed
    /// by this call. With no candidate, the original allocation is retained.
    ///
    /// The diagram has a summed-out level, so it is not certified
    /// ([`Tdd::is_canonical`](crate::Tdd::is_canonical)) before or after.
    ///
    /// # Errors
    ///
    /// An invalid `root` returns [`OperationError::LevelNotInVtree`] before
    /// mutation. Allocation refusal or cancellation returns the corresponding
    /// [`OperationError`]; accepted rotations and attempt flags remain in place,
    /// and the diagram remains count-correct. A trial's own storage is charged
    /// to the byte budget and given back when the trial ends, as in
    /// [`Engine::rotation_search`]; the output cap does not apply.
    pub fn rotate_marginal_cluster(
        &self,
        tdd: &mut Tdd,
        root: VtreeIdx,
        bound_mult: usize,
        tried: &mut Vec<u8>,
    ) -> Result<usize, OperationError> {
        let eng = self;
        let lim = eng.limits();
        let _op = lim.enter()?;
        tdd.check_level_indices(&[root])?;
        if tdd.vtree.has_regions() {
            return close_regions(eng, tdd, root).map(|()| 0);
        }
        lim.try_resize(tried, tdd.vtree.num_nodes(), 0)?;
        // Read-only bail: no candidate ⇒ no vtree clone, no work.
        let mut cands = collect_cluster_candidates(tdd, root);
        if cands.is_empty() {
            return Ok(0);
        }
        // Detach to a uniquely-owned vtree so the per-rotation `Vtree::make_mut`s are
        // no-ops (the refcount-1 probe precondition). Sibling diagrams keep the old
        // shared Arc until the caller reseats them — sound
        // because rotations only change indices inside subtree(root).
        let mut search = super::SearchTree::new(eng, tdd)?;

        let mut scratch = eng.scratch.restructure.checkout(eng);
        let mut rule = ClusterRule { bound_mult };
        let mut accepted = 0usize;
        // The pass's one preemption point, amortized. A sweep re-scans and re-attempts
        // for as long as it makes progress, and one attempt restructures the pivot's
        // two levels as a multiset — tens of calls per leaf compile, none of
        // which returned to the caller's wall. Metered in pairs of the pivot level,
        // the size `rotate_marginal_cluster`'s churn is bounded by
        // `bound_mult × pivot_pairs`. With no stop axis installed it is an add
        // and three cell loads per candidate.
        let mut poll = lim.gate();
        // Each accept strictly shrinks size, so the fixpoint terminates. Re-scan
        // after each sweep: a closed cluster can expose a fresh one a level up.
        loop {
            let mut progress = false;
            for (v, kind) in cands {
                // Poll between attempts. A later closure refusal retains its
                // committed rotation and the attempt flags already recorded.
                poll.poll(search.tdd.levels[v.idx()].pair_copies() as u64 + 1)?;
                // Attempt-once per (pivot, kind). Marginality is monotonic within a
                // compile, so a rejected cluster stays a candidate and — without this
                // guard — would be re-considered (full O(size) restructure + revert)
                // on every later ancestor step that re-enters this subtree, for the
                // same guaranteed reject. One shot per pivot makes total attempts
                // linear in vtree nodes. Best-effort: a rotation relabels indices, so
                // a stale flag can occasionally mis-skip or re-clear a pivot; that
                // only narrows the optimization, never the counts (still exact).
                let bit = if matches!(kind, RotationKind::Left) { 0b01u8 } else { 0b10u8 };
                if tried[v.idx()] & bit != 0 {
                    continue;
                }
                // A prior accept this sweep may have collapsed this pivot already.
                if search.tdd.levels[v.idx()].is_marginal() {
                    continue;
                }
                tried[v.idx()] |= bit;
                let turn = RotationMove { pivot: v, kind };
                // The bound is the rule's own, so the default passed here is unread.
                if search.probe_moves(eng, &[turn], &mut rule, &mut scratch, usize::MAX)? {
                    // The vtree stays committed even if the follow-up closure fails.
                    crate::marginal::marginalize_closure(eng, search.tdd)?;
                    accepted += 1;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
            cands = collect_cluster_candidates(search.tdd, root);
            if cands.is_empty() {
                break;
            }
        }
        Ok(accepted)
    }
}

/// Sum out each node of `root`'s subtree under which every childless node is
/// a region, and none above it in the subtree is such a node.
#[cold]
fn close_regions(eng: &Engine, tdd: &mut Tdd, root: VtreeIdx) -> Result<(), OperationError> {
    let vtree = std::sync::Arc::clone(&tdd.vtree);
    let (fin, _) = crate::marginal::finished(eng, &vtree, |t| tdd.levels[t.idx()].is_marginal(), &|_| false)?;
    let top = |t: VtreeIdx| t == root || vtree.node(t).parent().is_some_and(|p| !fin[p.idx()]);
    let mut maximal: Vec<VtreeIdx> = vtree.subtree(root).filter(|&t| fin[t.idx()] && top(t)).collect();
    maximal.sort_unstable();
    if maximal.is_empty() {
        return Ok(());
    }
    crate::marginal::sum_out(eng, tdd, &maximal)
}

#[cfg(test)]
#[path = "tests/cluster/mod.rs"]
mod tests;
