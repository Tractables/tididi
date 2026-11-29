//! The spine of a summing sweep, and the order it puts the sweep in.
//!
//! The spine is a path of summed levels down from the root: at each level
//! it steps to an eligible child, the one whose subtree holds
//! more grid cells where both are, and the other child is the level's side.
//! The sweep then builds every level off the spine in the cone's order, and
//! the spine bottom-up after them, so each side is complete before the
//! spine's lowest level is built. Every level is still folded whole.

use crate::apply::conjoin::held::Held;
use crate::apply::conjoin::*;
use super::Sweep;
use crate::Engine;

/// The fewest grid cells, over the cone's internal levels, of a sweep that
/// takes a spine.
pub(super) const MIN_CELLS: u64 = 1 << 20;

/// The spine's positions in `run.cone.built`, bottom-up; empty where the
/// sweep has none: it sums nothing, its grids hold under [`MIN_CELLS`]
/// cells (unless a test forces a spine), the cone is a chain, an operand's
/// output sits below the root, or no child of the root is eligible.
///
/// A level is eligible when it is a summed level of the cone, both
/// operands store pairs there, and neither has one node at every level of
/// its subtree.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when a list cannot grow.
pub(super) fn choose(
    eng: &Engine,
    run: &ApplyRun,
    f: &Held<'_>,
    g: &Held<'_>,
    sweep: &Sweep<'_>,
) -> Result<Vec<usize>, OperationError> {
    let (vtree, cone) = (sweep.vtree, run.cone);
    let root = vtree.root();
    if sweep.targets.is_empty()
        || cone.chain
        || f.output().vtree != root
        || g.output().vtree != root
        || cone.built.last() != Some(&root)
    {
        return Ok(Vec::new());
    }
    let stores = |op: &Held<'_>, at: usize| !op.passes(at) && !op.level(at).is_marginal();
    let summed = |c: VtreeIdx| {
        let at = c.idx();
        !vtree.node(c).is_leaf() && sweep.targets.contains(at) && !cone.free_at(at) && stores(f, at) && stores(g, at)
    };
    let (left, right) = vtree.children(root);
    if !summed(left) && !summed(right) {
        return Ok(Vec::new());
    }
    let lim = eng.limits();
    // Per level, the grid cells of its subtree, and whether `f` (bit 0) or
    // `g` (bit 1) has one node at every level of it: such an operand may be
    // the identity there, and the level then taken by a fast path.
    let mut below: Vec<(u64, u8)> = Vec::new();
    lim.try_resize(&mut below, vtree.num_nodes(), (0, 0))?;
    let under = |below: &[(u64, u8)], c: VtreeIdx| match vtree.node(c).is_leaf() || cone.free_at(c.idx()) {
        true => (0, 3),
        false => below[c.idx()],
    };
    for &t in cone.built {
        let (l, r) = vtree.children(t);
        let ((cl, il), (cr, ir)) = (under(&below, l), under(&below, r));
        let (fw, gw) = (run.f_widths[t.idx()], run.g_widths[t.idx()]);
        let one = u8::from(fw == 1) | u8::from(gw == 1) << 1;
        let cells = (fw as u64).saturating_mul(gw as u64);
        below[t.idx()] = (cells.saturating_add(cl).saturating_add(cr), one & il & ir);
    }
    if below[root.idx()].0 < MIN_CELLS && !crate::apply::conjoin::spine_forced() {
        return Ok(Vec::new());
    }
    let position = |c: VtreeIdx| {
        let k = cone.built.partition_point(|&s| vtree.topo_pos(s) < vtree.topo_pos(c));
        (cone.built.get(k) == Some(&c)).then_some(k)
    };
    let eligible = |c: VtreeIdx| -> Option<usize> {
        let at = c.idx();
        let k = position(c)?;
        (summed(c) && below[at].1 == 0).then_some(k)
    };
    if eligible(left).is_none() && eligible(right).is_none() {
        return Ok(Vec::new());
    }
    let mut spine = Vec::new();
    lim.try_push(&mut spine, cone.built.len() - 1)?;
    let mut t = root;
    loop {
        let (l, r) = vtree.children(t);
        let step = match (eligible(l), eligible(r)) {
            (Some(_), Some(kr)) if below[r.idx()].0 > below[l.idx()].0 => (r, kr),
            (Some(kl), Some(_)) => (l, kl),
            (Some(kl), None) => (l, kl),
            (None, Some(kr)) => (r, kr),
            (None, None) => break,
        };
        lim.try_push(&mut spine, step.1)?;
        t = step.0;
    }
    // Every side's grid is held from its build until its spine level's: a
    // spine whose sides hold more cells than the cone's largest grid is not
    // taken.
    let cells = |t: VtreeIdx| (run.f_widths[t.idx()] as u64).saturating_mul(run.g_widths[t.idx()] as u64);
    let largest = cone.built.iter().map(|&t| cells(t)).max().unwrap_or(0);
    let held = spine.windows(2).fold(0u64, |held, k| {
        let (t, c) = (cone.built[k[0]], cone.built[k[1]]);
        let (l, r) = vtree.children(t);
        let s = if c == l { r } else { l };
        held.saturating_add(under(&below, s).0.min(cells(s)))
    });
    if held > largest && !crate::apply::conjoin::spine_forced() {
        return Ok(Vec::new());
    }
    spine.reverse();
    crate::apply::conjoin::note_spine(spine.len());
    Ok(spine)
}

/// The positions of `built` in the order the sweep builds them: those off
/// the spine in their order, then the spine's, bottom-up.
pub(super) struct Order<'s> {
    len: usize,
    spine: &'s [usize],
    k: usize,
    skipped: usize,
    climbed: usize,
}

impl<'s> Order<'s> {
    pub(super) fn new(len: usize, spine: &'s [usize]) -> Self {
        Order { len, spine, k: 0, skipped: 0, climbed: 0 }
    }
}

impl Iterator for Order<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        while self.k < self.len {
            let k = self.k;
            self.k += 1;
            if self.spine.get(self.skipped) == Some(&k) {
                self.skipped += 1;
            } else {
                return Some(k);
            }
        }
        let k = *self.spine.get(self.climbed)?;
        self.climbed += 1;
        Some(k)
    }
}
