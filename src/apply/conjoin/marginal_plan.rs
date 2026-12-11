//! Classify marginal children and prepare their decoders and liveness masks.
//!
//! [`Sides<T>`] holds the symmetric plans for the two children. Liveness masks
//! are populated only after the selected route materializes its child grids.

use crate::apply::conjoin::held::Here;
use crate::diagram::{ChildDecoder, ChildSide, Sides, TddLevel};
use super::OperationError;
use crate::Engine;
use super::liveness::{bucket_shift, build_live_cols_bitmask, build_pair_row_columns, build_reach_columns, build_reach_masks, build_row_columns, one_sided_masks_pay, PairTable, PrefilterSideMasks, ROW_COLUMNS_MAX_WIDTH};
use super::setup::{ApplyRun, LevelShape, Operands};
use super::route::LevelMarg;

/// Which operand supplies a pass-through side's per-pair field.
///
/// See [`carrier`] for what a carrier is; the walk copies the named operand's
/// field verbatim (`F` ⇒ the f pair's field, `G` ⇒ the g pair's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Carrier {
    F,
    G,
}

/// How one child side of a level is read: pass-through carrier (if any) and
/// the decode the side's refs need.
#[derive(Clone, Copy, Debug)]
pub(super) struct SidePlan {
    /// `Some` ⇒ this side is a pass-through carrier and has no product grid.
    pub(crate) carrier: Option<Carrier>,
    /// Decode for this side's pair fields: `MARGINAL_VALUE_MASK` when the child is
    /// marginal, so a bit-30 inline tag is stripped and the remaining payload
    /// is read as a coordinate; an identity view otherwise. See
    /// `INLINE_VALUE_BIT` for the encoding.
    pub(crate) view: ChildDecoder,
}

impl SidePlan {
    /// True when this side carries an operand field through instead of
    /// gridding it.
    pub(super) fn is_passthrough(&self) -> bool {
        self.carrier.is_some()
    }
}

/// Which levels of each operand were marginal when the apply began.
///
/// An identity fast path can steal a marginal level out of an operand and into
/// the output mid-sweep, after which the operand's own level no longer reads as
/// marginal — but its pair fields are still marginal refs. The carrier test
/// needs to see that, so the two operands' marginality is snapshotted before
/// the sweep starts.
///
/// `None` means no operand level was marginal at entry, so no snapshot was
/// taken and every lookup is `false`. That is the dominant case — pure Boolean
/// and plain model counting — and it is why this is an `Option` rather than two
/// all-false vectors: the absence of a snapshot is itself the skip.
///
/// The setup's survey of the levels takes the snapshot as it reads them.
pub(super) struct EntryMarginality<'a>(pub(super) Option<Operands<&'a [bool]>>);

impl EntryMarginality<'_> {
    /// Whether either operand had a marginal level at entry.
    pub(super) fn any(&self) -> bool {
        self.0.is_some()
    }

    /// Whether either operand's level `idx` was marginal at entry.
    pub(super) fn either(&self, idx: usize) -> bool {
        self.0.as_ref().is_some_and(|operands| operands.f[idx] || operands.g[idx])
    }

    /// The one operand whose level `idx` was marginal at entry, if one was
    /// and the other was not.
    pub(super) fn only(&self, idx: usize) -> Option<Carrier> {
        let operands = self.0.as_ref()?;
        match (operands.f[idx], operands.g[idx]) {
            (true, false) => Some(Carrier::F),
            (false, true) => Some(Carrier::G),
            _ => None,
        }
    }

    /// Whether operand `carrier`'s level `idx` was marginal at entry.
    fn was_marginal(&self, carrier: Carrier, idx: usize) -> bool {
        let Some(operands) = &self.0 else { return false };
        let operand = match carrier { Carrier::F => &operands.f, Carrier::G => &operands.g };
        operand[idx]
    }
}

/// Per-level marginal classification plan produced by [`plan_marginal_level`].
#[derive(Clone, Copy)]
pub(super) struct MarginalPlan {
    /// How each child side is read.
    pub(crate) sides: Sides<SidePlan>,
    /// True when both operands have multi-pair nodes at this level, so the
    /// dead-pair pre-filter applies. Its masks are built where the level's
    /// grid is also large enough to pay for them
    /// (`liveness::MASK_MIN_CELLS`).
    pub(crate) both_multi_pair: bool,
    /// True when exactly one operand has multi-pair nodes at this level and
    /// its grid is one the masks pay on (`liveness::one_sided_masks_pay`):
    /// the pre-filter applies there too, on the row loop that reads both
    /// sides from their grids.
    pub(crate) one_sided_masks: bool,
    /// True when neither operand has a multi-pair node at this level: every
    /// cell of its grid is one pair against one.
    pub(crate) single_pair: bool,
}

/// Whether one child side is a pass-through carrier, and which operand carries it.
///
/// A side is a carrier when the level's refs into that child are marginal-encoded
/// and the opposite operand is the identity there, so the level's output can
/// carry the marginal child's refs across unchanged instead of re-deriving
/// them. Both operands are tested because either may be the identity, and
/// the entry snapshot lets the test see a child that was marginal at entry
/// but has since been stolen into the output by an identity swap.
fn carrier(
    here: Operands<Here<'_>>,
    child_idx: usize,
    side: ChildSide,
    run: &ApplyRun,
) -> Option<Carrier> {
    let ApplyRun { f_identity, g_identity, entry_marginality: entry, .. } = run;
    // The carrier's per-pair field is an inline count or a tagged slot, never a
    // grid coordinate, and is copied into the output pair verbatim. Two facts
    // make that sound, and each side is tested on its own:
    //   (1) the opposite operand is the identity at the child, so the product
    //       there is the carrier's content unchanged; and
    //   (2) the carrier's field is a marginal ref: its child is marginal now,
    //       or was at entry and has since been swapped into the output by the
    //       identity fast path (the swap moves the store, so the slots stay
    //       valid), or the level's `has_value_refs` marker says the side's
    //       fields were already inlined.
    // Testing (1) alone would carry a structural node index into slot space;
    // testing (2) alone would read a slot as a grid coordinate. The output
    // child's own marginality is not tested here: its snapshot predates the
    // mid-loop cascade, and reads stale-false in the cells where the child
    // marginalizes mid-loop.
    // (1) is one read and (2) up to three, so (1) is tested first.
    let marginal_ref = |op: Here<'_>, carrier: Carrier| {
        side.pick(op.left, op.right).is_marginal()
            || entry.was_marginal(carrier, child_idx)
            || op.t.has_value_refs(side)
    };
    if g_identity[child_idx] && marginal_ref(here.f, Carrier::F) {
        return Some(Carrier::F);
    }
    if f_identity[child_idx] && marginal_ref(here.g, Carrier::G) {
        return Some(Carrier::G);
    }
    None
}


/// Refuse the forbidden marginal×marginal operand product.
///
/// Conjoining two marginal nodes is undefined: |f ∧ g| is not a function of |f|
/// and |g|, so there is no correct way to combine them in the product grid. A
/// marginal child must always be conjoined against an identity on the other
/// operand, since a marginalized scope is never re-constrained, and the
/// identity is what makes the child a pass-through carrier. Both operands
/// carrying a marginal level at the same child with no carrier means the logic
/// deciding when to marginalize is broken — a scope was summed out while a later
/// conjunction still constrained it — so this panics rather than silently
/// computing a wrong count.
///
/// The check is a debug assertion and is compiled out of a release build.
fn debug_assert_no_marginal_products(
    here: Operands<Here<'_>>,
    shape: LevelShape,
    passthrough: Sides<bool>,
) {
    let t_idx = shape.t.idx();
    let (f, g) = (here.f, here.g);
    debug_assert!(
        !(f.left.is_marginal() && g.left.is_marginal()) || passthrough.left,
        "marginal×marginal product at left child {} (vtree {t_idx}): both operands carry \
         marginal counts and neither is the identity — a marginalized scope was re-constrained",
        shape.left.idx()
    );
    debug_assert!(
        !(f.right.is_marginal() && g.right.is_marginal()) || passthrough.right,
        "marginal×marginal product at right child {} (vtree {t_idx}): both operands carry \
         marginal counts and neither is the identity — a marginalized scope was re-constrained",
        shape.right.idx()
    );
}

/// Classify one level's two child sides: which are marginal, which are
/// pass-through carriers, how each side's refs decode, and whether the
/// dead-pair pre-filter applies.
///
/// This half reads no grid, so the caller can pick the route before
/// materializing any child grid. The liveness masks the `both_multi_pair` and
/// `one_sided_masks` flags enable are filled separately by
/// `build_level_prefilter_masks`, which does read the grids.
///
/// A child is marginal in `marginal`'s wider sense, in the output or in
/// either operand: an identity shortcut can move a marginal child from an
/// operand to the output, and the remaining parent references still use that
/// child's marginal encoding.
#[inline(always)]
pub(super) fn plan_marginal_level(
    here: Operands<Here<'_>>,
    shape: LevelShape,
    run: &ApplyRun,
    marginal: &LevelMarg,
) -> MarginalPlan {
    let (left_idx, right_idx) = (shape.left.idx(), shape.right.idx());
    let (left_marginal, right_marginal) = (marginal.left_any, marginal.right_any);
    let carriers = Sides { left: left_idx, right: right_idx }
        .map(|side, child_idx| carrier(here, child_idx, side, run));
    debug_assert_no_marginal_products(
        here, shape,
        Sides { left: carriers.left.is_some(), right: carriers.right.is_some() },
    );

    // Pass-through copies the encoded value verbatim. Stripping its inline
    // marker would turn an inline count into a slot reference.
    let child_decoder = |carrier: Option<Carrier>, marginal: bool| {
        if carrier.is_none() && marginal { ChildDecoder::marginal() } else { ChildDecoder::structural() }
    };
    let sides = Sides { left: (carriers.left, left_marginal), right: (carriers.right, right_marginal) }
        .map(|_, (carrier, marginal)| SidePlan { carrier, view: child_decoder(carrier, marginal) });
    // ── dead-pair pre-filter (per-level setup) ────────────────
    // Masks are bit-exact for child widths ≤ 128 and bucketed (shift > 0,
    // sound-with-false-positives) above — see liveness.rs.
    // g's level is scanned only where one of the two flags can hold.
    let one_sided_fits = one_sided_masks_pay(
        shape.f.here.saturating_mul(shape.g.here),
        Sides { left: shape.g.left, right: shape.g.right },
    );
    let f_multi = here.f.t.has_multi_pair();
    let g_multi = (f_multi || one_sided_fits) && here.g.t.has_multi_pair();
    let both_multi_pair = f_multi && g_multi;
    let single_pair = !f_multi && !if one_sided_fits { g_multi } else { here.g.t.has_multi_pair() };
    let one_sided_masks = one_sided_fits && f_multi != g_multi && !super::one_sided_masks_forced_off();
    // A pass-through side has no product grid to filter against, so it is
    // treated as alive throughout. The liveness masks, which read the child
    // grids, are built by `build_level_prefilter_masks` once the grids exist:
    // where `both_multi_pair` holds and the grid has `MASK_MIN_CELLS` cells,
    // and where `one_sided_masks` holds on the grid row loop.

    MarginalPlan { sides, both_multi_pair, one_sided_masks, single_pair }
}

/// One child side's materialized product grid, as the liveness masks read it.
#[derive(Clone, Copy)]
pub(super) struct ChildGrid {
    /// How the side is read.
    pub(super) plan: SidePlan,
    /// f's width at the child: the grid's row count.
    pub(super) f_width: usize,
    /// g's width at the child: the grid's column count.
    pub(super) g_width: usize,
    /// Flat base offset of the grid in `node_idx`; `None` for a complete
    /// child that has no grid.
    pub(super) base: Option<usize>,
}

/// [`build_live_cols_bitmask`] over the grid at `base`, and with no grid
/// the masks of a complete child, every row the mask of one all-live row.
fn live_cols(
    eng: &Engine,
    (f_width, g_width, base): (usize, usize, Option<usize>),
    node_idx: &[u32],
    out: &mut PrefilterSideMasks,
    shift: u32,
) -> Result<(), OperationError> {
    let Some(base) = base else {
        let mut row = Vec::new();
        eng.limits().try_resize(&mut row, g_width, 0u32)?;
        build_live_cols_bitmask(eng, 1, g_width, 0, &row, out, shift)?;
        let mask = out.live_cols.first().copied().unwrap_or(0);
        out.live_cols.clear();
        eng.limits().reserve_exact(&mut out.live_cols, f_width)?;
        out.live_cols.resize(f_width, mask);
        return Ok(());
    };
    build_live_cols_bitmask(eng, f_width, g_width, base, node_idx, out, shift)
}

/// One child side's dead-pair liveness masks.
///
/// This is the grid-reading half of the marginal plan: it fills the side's
/// liveness scratch (`live_cols`, `reach`) by scanning the materialized child
/// grid through `node_idx`. Call only on a level that builds its masks
/// ([`MarginalPlan::both_multi_pair`] or [`MarginalPlan::one_sided_masks`]) and after
/// the child grid exists. Masks are bit-exact for child widths ≤ 128 and
/// bucketed (shift > 0, sound-with-false-positives) above — see liveness.rs.
///
/// `RIGHT` names the side, so the per-pair field the reach masks read is
/// picked at compile time. A pass-through side is skipped entirely: the
/// marginal child has no product grid, and its field is a model count, not a
/// row/column index, so the builders below would index out of bounds.
///
/// On a level of at most [`ROW_COLUMNS_MAX_WIDTH`] g nodes the row loop
/// reads the sides through their row columns, and a `complete` side, read
/// by arithmetic and killing nothing, builds no masks at all: every row
/// reads it whole. One whose child has no columns keeps them, for the
/// row loop's fold to skip every row as before.
///
/// On a level read by pairs (`pairs`, [`super::liveness::fill_pair_columns`])
/// the reach masks are a pair's and the row columns are over g's pairs,
/// read off the child grid's cells without its live column masks where it
/// has at most 64 columns (`build_pair_row_columns`); a complete side
/// builds none.
pub(super) fn build_side_masks<const RIGHT: bool>(
    eng: &Engine,
    (right_level, g_width): (&TddLevel, usize),
    child: ChildGrid,
    (complete, pairs): (bool, Option<&PairTable>),
    node_idx: &[u32],
    out: &mut PrefilterSideMasks,
) -> Result<(), OperationError> {
    let ChildGrid { plan, f_width: f_child_width, g_width: g_child_width, base } = child;
    out.reach_cols.clear();
    out.row_cols.clear();
    out.rows = !(pairs.is_some()
        || g_width > ROW_COLUMNS_MAX_WIDTH
        || (complete && g_child_width == 0)
        || super::reach_columns_forced_off()
        || super::row_columns_forced_off());
    if plan.is_passthrough() {
        return Ok(());
    }
    if (out.rows || pairs.is_some()) && complete {
        out.live_cols.clear();
        out.reach.clear();
        return Ok(());
    }
    let shift = bucket_shift(g_child_width);
    let view = plan.view;
    let side = |p: &crate::diagram::ChildPair| view.coord(if RIGHT { p.right } else { p.left }) as usize;
    if let Some(table) = pairs {
        debug_assert_eq!(shift, 0, "a level read by pairs has bit-exact masks");
        // The table's pairs are decoded already.
        let child = |p: &crate::diagram::ChildPair| if RIGHT { p.right.raw() } else { p.left.raw() };
        if g_child_width <= 64 {
            let base = base.expect("a side read by pairs from no grid is complete and builds no masks");
            return build_pair_row_columns(
                eng,
                (f_child_width, g_child_width, base),
                node_idx,
                (table.pairs(), child),
                out,
            );
        }
        out.reach.clear();
        eng.limits().reserve_exact(&mut out.reach, table.pairs().len())?;
        out.reach.extend(table.pairs().iter().map(|p| 1u128 << child(p)));
        live_cols(eng, (f_child_width, g_child_width, base), node_idx, out, shift)?;
        return build_row_columns(eng, &out.live_cols, &out.reach, &mut out.row_cols);
    }
    live_cols(eng, (f_child_width, g_child_width, base), node_idx, out, shift)?;
    build_reach_masks(eng, right_level, g_width, &mut out.reach, side, shift)?;
    if out.rows {
        return build_row_columns(eng, &out.live_cols, &out.reach, &mut out.row_cols);
    }
    if super::reach_columns_forced_off() {
        return Ok(());
    }
    build_reach_columns(eng, &out.reach, &mut out.reach_cols)
}
