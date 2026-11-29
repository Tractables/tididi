//! Identity/constant-true detection and the per-level identity fast paths for
//! the apply product construction.
//!
//! The leaf-identity precompute (`init_leaf_identity`), the identity-swap body
//! (`apply_identity_fast_path`), the per-level fast-path entry
//! (`take_level_fast_path`).

use super::OperationError;
use super::held::{Held, Levels};
use super::products::Products;
use super::setup::{ApplyRun, LevelShape};
use crate::Engine;
use crate::diagram::{self, *};
use crate::value::CountRead;
use crate::vtree::VtreeIdx;

/// Compute which leaf levels are "identity" (constant-true) for a diagram operand.
///
/// A leaf level is identity if only the One label (local index 0, `LeafLabel::One`)
/// is referenced by parent pairs — meaning the diagram computes constant-true there.
/// Identity levels can be skipped during product construction (x ∧ 1 = x).
///
/// Algorithm: assume all leaves are identity, then scan parent pairs bottom-up.
/// Any reference to Pos (0) or Neg (1) proves the leaf is not identity.
///
/// Marginal-level correction: `internal_inputs_iter()` returns nothing for marginal
/// levels (their pair structure was marginalized into per-node counts), so the
/// pair-scan can't refute identity through a marginal parent. A leaf under a
/// marginal subtree is identity in this operand only if the marginal subtree's
/// top level represents the constant-true function: width 1 with
/// `marginal_counts[0] == 2^subvars_t`. Any other shape constrains the
/// subtree, and every leaf below it is marked non-identity; a leaf flag left
/// true there would let `take_level_fast_path` drop the operand's content.
pub(crate) fn init_leaf_identity(
    eng: &Engine,
    buf: &mut Vec<bool>,
    tdd: &Tdd,
) -> Result<(), OperationError> {
    let vtree = &tdd.vtree;
    identity_over(
        eng,
        buf,
        vtree,
        &tdd.levels[..],
        vtree.internal_bottomup_slice(),
        &[],
        vtree.leaf_bottomup_slice(),
    )
}

/// [`init_leaf_identity`] over the levels a conjunction visits
/// ([`Cone`](super::setup::Cone)): the flags of `leaves` are set and then
/// refuted by the pairs of `scanned`, whose children they are, and the flags
/// of `scanned` and `unscanned` are cleared. Every other flag is left as it
/// was, unread.
pub(super) fn init_leaf_identity_over(
    eng: &Engine,
    buf: &mut Vec<bool>,
    tdd: &Held<'_>,
    scanned: &[VtreeIdx],
    unscanned: &[VtreeIdx],
    leaves: &[VtreeIdx],
) -> Result<(), OperationError> {
    match tdd.own_levels() {
        Some(levels) => identity_over(eng, buf, tdd.vtree(), levels, scanned, unscanned, leaves),
        None => identity_over(eng, buf, tdd.vtree(), tdd, scanned, unscanned, leaves),
    }
}

fn identity_over<L: Levels + ?Sized>(
    eng: &Engine,
    buf: &mut Vec<bool>,
    vtree: &crate::vtree::Vtree,
    tdd: &L,
    scanned: &[VtreeIdx],
    unscanned: &[VtreeIdx],
    leaves: &[VtreeIdx],
) -> Result<(), OperationError> {
    let lim = eng.limits();
    let num_nodes = vtree.num_nodes();
    lim.try_resize(buf, num_nodes, false)?;
    // Every leaf is assumed identity until proven otherwise; internal levels
    // are computed from children, not preset.
    for &t in leaves {
        buf[t.idx()] = true;
    }
    for &t in scanned.iter().chain(unscanned) {
        buf[t.idx()] = false;
    }
    // Nodes are stored leaves first.
    let leaves = vtree.num_leaf_nodes();
    // Scan parent pairs: any reference to Pos (0) or Neg (1) means not identity.
    let mut has_any_marginal = false;
    for &t in scanned {
        let (left, right) = vtree.children(t);
        if tdd.level_at(t.idx()).is_marginal() {
            has_any_marginal = true;
        }
        let left_leaf = left.idx() < leaves;
        let right_leaf = right.idx() < leaves;
        // The only writes this level can make are `buf[left] = false` and
        // `buf[right] = false` — monotone true→false. So once neither flag is
        // still true there is nothing left to prove: skip the level at entry,
        // and stop the node/pair scan the moment both have fallen. Every
        // suppressed iteration could only have re-assigned `false` to a flag
        // already false, so the resulting `buf` is value-identical.
        let mut want = [left_leaf && buf[left.idx()], right_leaf && buf[right.idx()]];
        if !want[0] && !want[1] {
            continue;
        }
        let level = &tdd.level_at(t.idx());
        // A table level reads every live leaf under it.
        if level.is_table() {
            buf[left.idx()] &= !left_leaf;
            buf[right.idx()] &= !right_leaf;
            continue;
        }
        // Marginal levels have no structural pairs to scan — they're handled by
        // the `has_any_marginal` block below using per-node counts (integer) or
        // the marginal-forest walk. For integer-marginal levels `nodes` is also
        // cleared so the loop below is a no-op; weight-marginal levels keep
        // `nodes` (for `slot_count()`) but clear `pairs`, so `pairs_read` would index an
        // empty `pairs`. Skip them explicitly. (Regular MC has no marginal
        // levels, so this guard is a no-op there.)
        if level.is_marginal() {
            continue;
        }
        // A stored level's nodes are read as slices of its arena; an
        // implicit level's are generated, out of line.
        let Some(stored) = level.stored() else {
            refute_generated(level, &mut want, buf, [left, right]);
            continue;
        };
        for node in stored.nodes() {
            if refute(stored.of(node), &mut want, buf, [left, right]) {
                break;
            }
        }
    }
    // Marginal-level case: for any marginal level whose value isn't
    // constant-true at t, every leaf descendant *that isn't itself sheltered
    // by a constant-true marginal child* Must be non-identity. The pair-scan
    // above couldn't see those references — the pairs no longer exist — so
    // we correct here using the surviving per-node counts.
    //
    // Walk each marginal forest top-down from its root (a marginal level
    // whose vtree parent is not marginal). At each node:
    //   - marginal & constant-true → prune (entire subtree is identity)
    //   - marginal & non-CT        → recurse into both children
    //   - leaf reached             → mark non-identity
    if has_any_marginal {
        let mut subvars = eng.scratch.apply.subvars.checkout(eng);
        lim.try_resize(&mut subvars, num_nodes, 0u32)?;
        for (t, _) in vtree.leaf_bottomup() {
            subvars[t.idx()] = 1;
        }
        for (t, left, right) in vtree.internal_bottomup() {
            subvars[t.idx()] = subvars[left.idx()] + subvars[right.idx()];
        }
        let mut stack = eng.scratch.apply.marginal_stack.checkout(eng);
        stack.clear();
        for (t, _, _) in vtree.internal_bottomup() {
            let level = &tdd.level_at(t.idx());
            if !level.is_marginal() {
                continue;
            }
            // Process only marginal-subtree roots (parent is non-marginal or
            // the level has no parent). Children of a marginal level reach
            // their leaves through the top-down recursion below.
            if let Some(p) = vtree.node(t).parent()
                && tdd.level_at(p.idx()).is_marginal()
            {
                continue;
            }
            // Root-prune: if the root itself is CT, the whole subtree is
            // identity; nothing to mark.
            if level_marginal_is_constant_true(level, subvars[t.idx()]) {
                continue;
            }
            stack.push(t);
            while let Some(node) = stack.pop() {
                match vtree.node(node) {
                    crate::vtree::VtreeNode::Leaf { .. } => buf[node.idx()] = false,
                    crate::vtree::VtreeNode::Internal { left, right, .. } => {
                        // Children of a marginal level are marginal by the
                        // invariant — but a child may itself be CT, in which
                        // case its leaf descendants stay identity.
                        for &child in [left, right] {
                            let child_lvl = &tdd.level_at(child.idx());
                            if !(child_lvl.is_marginal()
                                && level_marginal_is_constant_true(child_lvl, subvars[child.idx()]))
                            {
                                stack.push(child);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Clear the leaf-identity flag of the left or the right child that a pair
/// of `pairs` refutes, while `want` says the flag is still true. True once
/// neither flag is wanted.
#[inline(always)]
fn refute(
    pairs: &[ChildPair],
    want: &mut [bool; 2],
    buf: &mut [bool],
    children: [VtreeIdx; 2],
) -> bool {
    for pair in pairs {
        if want[0] && pair.left != ONE_LEAF_IDX.into() {
            buf[children[0].idx()] = false;
            want[0] = false;
        }
        if want[1] && pair.right != ONE_LEAF_IDX.into() {
            buf[children[1].idx()] = false;
            want[1] = false;
        }
        // Bitwise `|`: both operands are plain locals, so no branch.
        if !(want[0] | want[1]) {
            return true;
        }
    }
    false
}

/// [`refute`] over the pairs of an implicit level, read off its
/// description: a side's slots are all the one leaf exactly when the first
/// pair's is and no digit moves it, every digit having two places or more.
#[cold]
#[inline(never)]
fn refute_generated(
    level: &TddLevel,
    want: &mut [bool; 2],
    buf: &mut [bool],
    children: [VtreeIdx; 2],
) {
    let d = level.implicit().expect("a level stored or described");
    let one = i64::from(ONE_LEAF_IDX.0);
    let sides = [
        (d.first().0, d.digits().iter().all(|g| g.left == 0)),
        (d.first().1, d.digits().iter().all(|g| g.right == 0)),
    ];
    for (s, (first, still)) in sides.into_iter().enumerate() {
        if want[s] && d.pairs() > 0 && !(first == one && still) {
            buf[children[s].idx()] = false;
            want[s] = false;
        }
    }
}

/// True iff the marginal level represents the constant-true function over its
/// subtree variables: width 1 with model count exactly 2^subvars.
///
/// A count that fits `u128` is compared directly without allocating a
/// `BigUint`; only an exact big count, which `2^subvars` can equal only when
/// `subvars >= 128`, builds the target.
pub(super) fn level_marginal_is_constant_true(level: &TddLevel, subvars: u32) -> bool {
    debug_assert!(level.is_marginal());
    // Weighted marginal levels carry no integer counts, so this integer
    // constant-true fast-path can't apply.
    // Returning false just skips the optimization — always sound (the general
    // apply path handles the marginal child structurally).
    if level.is_weight_marginal() {
        return false;
    }
    let counts = level.count_column().expect("is_marginal");
    if counts.len() != 1 {
        return false;
    }
    match counts.get(0) {
        CountRead::Fast(c) => subvars < 128 && c == 1u128 << subvars,
        CountRead::Big(b) => *b == num_bigint::BigUint::from(1u32) << subvars as usize,
    }
}

/// Shared body of the two identity fast paths: carry the carrier's level
/// into the output ([`Held::carry`]) and propagate the identity flags. The
/// caller has already checked the guards (identity-operand width 1, identity
/// children, marginal checks).
///
/// `F_IS_CARRIER = true`: `g` is the identity operand, `f` the carrier;
/// `false`: the reverse.
pub(super) fn apply_identity_fast_path<const F_IS_CARRIER: bool>(
    eng: &Engine,
    shape: LevelShape,
    carrier: &mut Held<'_>,
    run: &mut ApplyRun,
) -> Result<(), OperationError> {
    let (t_idx, left_idx, right_idx) = (shape.t.idx(), shape.left.idx(), shape.right.idx());
    let k_carrier = if F_IS_CARRIER {
        shape.f.here
    } else {
        shape.g.here
    };
    let (carrier_identity, id_identity) = if F_IS_CARRIER {
        (&mut run.f_identity[..], &mut run.g_identity[..])
    } else {
        (&mut run.g_identity[..], &mut run.f_identity[..])
    };
    let levels = &mut run.levels[..];
    // Mark the identity operand's slot as identity at this level. The carrier
    // operand's slot is also identity-shaped if it has width 1 with identity
    // children — set it too so ancestors see both flags (neither should be
    // silently dropped by the early `continue`).
    id_identity[t_idx] = true;
    if k_carrier == 1 && carrier_identity[left_idx] && carrier_identity[right_idx] {
        carrier_identity[t_idx] = true;
    }

    carrier.carry(eng.limits(), t_idx, &mut levels[t_idx])?;
    run.lists.carry(t_idx, F_IS_CARRIER, false);

    // When a source-marginal child remains marginal in the output, re-resolve the
    // swapped-in carrier level's marginal refs into the output child
    // store-space. `?`: the re-resolve reserves the destination store growth it
    // needs before rewriting anything, so `OverBudget` here aborts the apply with
    // the swapped-in level untouched — never half-remapped.
    for (child_idx, side) in [(left_idx, ChildSide::Left), (right_idx, ChildSide::Right)] {
        if carrier.level(child_idx).is_marginal() && levels[child_idx].is_marginal() {
            diagram::resolve_swapped_marginal_side(
                eng,
                levels,
                t_idx,
                child_idx,
                carrier.level(child_idx),
                side,
            )?;
        }
    }

    publish_identity_level(run.products, t_idx, k_carrier);
    // The identity operand has one node here, so the product's cells are the
    // carrier's nodes in order: a structural carried level is complete.
    if !levels[t_idx].is_marginal() {
        run.products.note_complete(t_idx);
    }
    Ok(())
}

/// Record an identity-built level of `width` nodes in the product store: its
/// live count when the arena bumps, else its grid, whose cell `i` names node
/// `i`.
pub(super) fn publish_identity_level(products: &mut Products, t_idx: usize, width: usize) {
    if products.arena.is_bump() {
        products.record_live(t_idx, width);
        return;
    }
    let base = products
        .arena
        .materialized(t_idx)
        .expect("a pre-planned layout grids every level")
        .idx();
    let slab = products.arena.slab_mut();
    for idx in 0..width {
        slab[base + idx] = idx as u32;
    }
}

/// The fast path for a level both operands made marginal with zero width.
///
/// Such a level is an orphan: a consistent diagram cannot hold a pair
/// referencing an empty level, so nothing above reads this subtree and it is
/// vacuously the identity for the ancestors' own fast paths. Flagging it keeps
/// an already-marginal ancestor from falling through to the dense route, which
/// would read pairs out of an empty level.
fn try_zero_width_marginal(f: &Held<'_>, g: &Held<'_>, shape: LevelShape, run: &mut ApplyRun) -> bool {
    let LevelShape {
        t, f: fw, g: gw, ..
    } = shape;
    let t_idx = t.idx();
    // Both operands carry a zero-width marginal level at t: marginalizing a
    // level no node of the diagram reaches leaves an empty column. The product
    // is 0×0 = 0, so the output level is an orphan too, and neither identity
    // fast path fires (both need width 1). Without this guard the dense path
    // would read pairs out of the empty level.
    if fw.here == 0 && gw.here == 0 && f.level(t).is_marginal() && g.level(t).is_marginal() {
        run.f_identity[t_idx] = true;
        run.g_identity[t_idx] = true;
        publish_identity_level(run.products, t_idx, 0);
        return true;
    }
    false
}

/// Identity fast-path region for one vtree level.
///
/// Covers FP1 (`f` is carrier / `g` identity), FP2 (symmetric), the
/// zero-width orphan-marginal case, and the both-marginal-width-1 guard.
/// Any of these ends in a logical `continue` for the outer loop, which this
/// function signals by returning `true`; `false` means no fast path matched
/// and the level takes the dense or sparse route.
///
/// Every path publishes its level through `publish_identity_level`, and none
/// drops the children: the driver released them before trying the fast paths.
pub(super) fn take_level_fast_path(
    eng: &Engine,
    run: &mut ApplyRun,
    f: &mut Held<'_>,
    g: &mut Held<'_>,
    shape: LevelShape,
) -> Result<bool, OperationError> {
    let (t_idx, left_idx, right_idx) = (shape.t.idx(), shape.left.idx(), shape.right.idx());
    let (f_width, g_width) = (shape.f.here, shape.g.here);
    let (f_t, g_t) = (f.level(t_idx), g.level(t_idx));
    let cone = run.cone;
    let ApplyRun {
        levels,
        f_identity,
        g_identity,
        ..
    } = run;
    // Identity internal: g has width 1 and both children were identity,
    // so g's single node has one pair (0,0) referencing the identity nodes
    // at each child level. Product of f[i] with g[0] = f[i] unchanged.
    //
    // A *marginal* width-1 level is not a count-neutral identity — its
    // single slot carries a model-count multiplier (the marginal sub-vtree's
    // mass). Dropping it (carrying f) loses that mass. When g's level
    // here is marginal, defer to the symmetric fast-path below, which
    // *carries* g and preserves the mass. The schedule guarantees f is
    // identity at t whenever g is marginal at t, so fast-path-2 is
    // eligible.
    //
    // Exception (the projection cofactor path): when both operands are
    // marginal width-1 with identity children on both sides, they summed out
    // the same sub-function over the same scope, so the conjunction carries
    // that count once — f's level is kept and g's absorbed. Anything else
    // reaching the both-marginal state is unsound (a summed-out scope
    // re-constrained); the debug assertion below requires the two counts to
    // be equal.
    let both_marginal_w1 = f_width == 1
        && g_width == 1
        && f_t.is_marginal()
        && g_t.is_marginal()
        && f_identity[left_idx]
        && f_identity[right_idx]
        && g_identity[left_idx]
        && g_identity[right_idx];
    #[cfg(debug_assertions)]
    if both_marginal_w1 {
        let mass = |level: &TddLevel| level.count_column().map(|c| c.get(0).to_count());
        debug_assert_eq!(
            mass(f_t),
            mass(g_t),
            "both-marginal width-1 conjunction at t={t_idx}: unequal marginal \
             masses — absorbing one side would be unsound"
        );
    }
    if g_width == 1
        && g_identity[left_idx]
        && g_identity[right_idx]
        && (!g_t.is_marginal() || both_marginal_w1)
        && (f_t.is_marginal()
            || f_t.is_table()
            || !(levels[left_idx].is_marginal() || levels[right_idx].is_marginal()))
    {
        // FP1: f is the carrier, g is the identity operand. A free level
        // carried is built first: the level it stands for.
        if cone.free_in_f(t_idx) {
            f.build_free(shape.t);
        }
        apply_identity_fast_path::<true>(eng, shape, f, run)?;
        return Ok(true);
    }

    // Symmetric identity: f is constant-true at this subtree, copy g's nodes.
    // Mirror of the fast-path-1 guard — a marginal f carries count mass
    // that this path would drop (it carries g). Defer to fast-path-1 above
    // (which carries f) when f is marginal.
    if f_width == 1
        && f_identity[left_idx]
        && f_identity[right_idx]
        && !f_t.is_marginal()
        && (g_t.is_marginal()
            || g_t.is_table()
            || !(levels[left_idx].is_marginal() || levels[right_idx].is_marginal()))
    {
        // FP2: g is the carrier, f is the identity operand.
        if cone.free_in_g(t_idx) {
            g.build_free(shape.t);
        }
        apply_identity_fast_path::<false>(eng, shape, g, run)?;
        return Ok(true);
    }

    Ok(try_zero_width_marginal(f, g, shape, run))
}
