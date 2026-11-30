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
    let position = |c: VtreeIdx| position(vtree, cone.built, c);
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

/// The fewest grid cells of a chain the sweep passes wanted cells down.
pub(super) const CHAIN_MIN_CELLS: u64 = 4096;

/// A run of pass levels linked by their passed children, ending at a cross
/// level, or above a leaf or a level where both operands store pairs, under
/// a parent where both store pairs: its cells are built where the parent
/// reads them ([`super::wanted::find_chain`]).
pub(super) struct Chain {
    /// Its positions in `run.cone.built`, top-down.
    pub(super) levels: Vec<usize>,
    pub(super) parent: usize,
    /// The parent's other child, where it is built before the chain and its
    /// dead cells kill the products that read them.
    pub(super) sibling: Option<VtreeIdx>,
    /// Whether the chain is built just before its parent rather than in the
    /// cone's order: not under a spine level, which is built after every
    /// level off the spine.
    pub(super) deferred: bool,
    pub(super) cells: u64,
}

/// The positions of a level in `run.cone.built`, where it is built.
fn position(vtree: &crate::vtree::Vtree, built: &[VtreeIdx], c: VtreeIdx) -> Option<usize> {
    let k = built.partition_point(|&s| vtree.topo_pos(s) < vtree.topo_pos(c));
    (built.get(k) == Some(&c)).then_some(k)
}

/// The sweep's chains, by parent position; none where no operand passes.
/// A pass level where the passing operand has one node is in none: the
/// identity and carry routes of `take_pass_level` take it whole.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when a list cannot grow.
pub(super) fn chains(
    eng: &Engine,
    run: &ApplyRun,
    f: &Held<'_>,
    g: &Held<'_>,
    sweep: &Sweep<'_>,
    spine: &[usize],
) -> Result<Vec<Chain>, OperationError> {
    let mut chains = Vec::new();
    if !run.passing || crate::apply::conjoin::kept_forced_off() {
        return Ok(chains);
    }
    let (vtree, cone) = (sweep.vtree, run.cone);
    let lim = eng.limits();
    let cells = |t: VtreeIdx| (run.f_widths[t.idx()] as u64).saturating_mul(run.g_widths[t.idx()] as u64);
    // A chain level, and its passed child where one operand passes.
    let link = |c: VtreeIdx| -> Option<Option<VtreeIdx>> {
        let at = c.idx();
        if vtree.node(c).is_leaf() {
            return None;
        }
        position(vtree, cone.built, c)?;
        match (f.passes(at), g.passes(at)) {
            (true, true) => Some(None),
            (false, false) => None,
            (pass_f, _) => {
                let (passing, wp) = if pass_f { (f, run.f_widths[at]) } else { (g, run.g_widths[at]) };
                let (left, right) = vtree.children(c);
                (wp > 1).then_some(Some(if passing.is_free(left.idx()) { right } else { left }))
            }
        }
    };
    let stores = |op: &Held<'_>, at: usize| !op.passes(at) && !op.level(at).is_marginal();
    let forced = crate::apply::conjoin::wanted_forced();
    for (k, &t) in cone.built.iter().enumerate() {
        if vtree.node(t).is_leaf() || !stores(f, t.idx()) || !stores(g, t.idx()) {
            continue;
        }
        let first = chains.len();
        let (left, right) = vtree.children(t);
        for top in [left, right] {
            let Some(mut below) = link(top) else { continue };
            let mut levels = Vec::new();
            let mut u = top;
            let mut sum = 0u64;
            loop {
                lim.try_push(&mut levels, position(vtree, cone.built, u).expect("a chain level is built"))?;
                sum = sum.saturating_add(cells(u));
                match below.and_then(|c| Some((c, link(c)?))) {
                    Some((c, next)) => (u, below) = (c, next),
                    None => break,
                }
            }
            if sum < CHAIN_MIN_CELLS && !forced {
                continue;
            }
            let deferred = spine.binary_search(&k).is_err();
            let sibling = if top == left { right } else { left };
            let sibling = (deferred && !vtree.node(sibling).is_leaf()).then_some(sibling);
            lim.try_push(&mut chains, Chain { levels, parent: k, sibling, deferred, cells: sum })?;
        }
        // Two chains under one parent: the smaller first, marked without
        // kills, the other with its kills.
        if chains.len() == first + 2 {
            if chains[first + 1].cells < chains[first].cells {
                chains.swap(first, first + 1);
            }
            chains[first].sibling = None;
        }
    }
    Ok(chains)
}

/// The positions of `built` in the order the sweep builds them: those off
/// the spine in their order, each deferred chain bottom-up just before its
/// parent, then the spine's, bottom-up.
pub(super) struct Order<'s> {
    len: usize,
    spine: &'s [usize],
    k: usize,
    skipped: usize,
    climbed: usize,
    /// The whole order, where a chain is deferred.
    listed: Vec<usize>,
}

impl<'s> Order<'s> {
    pub(super) fn new(
        lim: &crate::limits::Limits,
        len: usize,
        spine: &'s [usize],
        chains: &[Chain],
    ) -> Result<Self, OperationError> {
        let mut listed = Vec::new();
        if chains.iter().any(|c| c.deferred) {
            let mut skip = Vec::new();
            lim.try_resize(&mut skip, len, false)?;
            for &k in spine.iter().chain(chains.iter().filter(|c| c.deferred).flat_map(|c| &c.levels)) {
                skip[k] = true;
            }
            lim.reserve(&mut listed, len)?;
            let mut at = 0;
            for (k, &skipped) in skip.iter().enumerate() {
                while let Some(chain) = chains.get(at).filter(|c| c.parent <= k) {
                    if chain.deferred && chain.parent == k {
                        listed.extend(chain.levels.iter().rev());
                    }
                    at += 1;
                }
                if !skipped {
                    listed.push(k);
                }
            }
            listed.extend_from_slice(spine);
            listed.reverse();
        }
        Ok(Order { len, spine, k: 0, skipped: 0, climbed: 0, listed })
    }
}

impl Iterator for Order<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        if !self.listed.is_empty() || self.k == usize::MAX {
            self.k = usize::MAX;
            return self.listed.pop();
        }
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
