//! The wanted cells of a summing sweep's spine: at each spine level, the
//! cells its parent's fold reads, found top-down before the spine is built.
//!
//! The root's wanted cells are all of its cells. A spine level's spine child
//! is wanted at the cell of a product of a wanted cell whose side cell is not
//! dead; its liveness is not known yet, so it counts as live. A level built
//! over children that hold only their wanted cells is exact on its own
//! wanted cells, which is all its parent reads; the levels are then folded
//! on their wanted cells only, where that pays.

use crate::apply::conjoin::held::Held;
use crate::apply::conjoin::*;
use super::Sweep;
use crate::Engine;

// A level's fold, whole or on its wanted cells, is priced at `C_PRODUCT` a
// product its side keeps live, plus a cost per row and per f pair of a row
// it reads, and on wanted cells also per cell. Fitted on 115 spine levels
// of nine networks, each folded whole and forced onto its wanted cells; a
// product folded whole cost 4 to 180, which no constant a product
// predicts, while rows and f pairs cost more on wanted cells.
const C_PRODUCT: f64 = 15.0;
const C_PAIR: f64 = 70.0;
const C_ROW: f64 = 900.0;
const C_WANTED_PAIR: f64 = 200.0;
const C_WANTED_ROW: f64 = 500.0;
const C_WANTED_CELL: f64 = 110.0;
/// Instructions a row or column of a level the pass reads, its own or its
/// child's: each decodes its pairs.
const C_LINE: f64 = 300.0;
/// Instructions a wanted cell of the child the pass marks: the count reads
/// it.
const C_CELL: f64 = 10.0;
/// The share of the spine's whole fold the pass may spend before its
/// savings are known.
const CAP: f64 = 1.0 / 16.0;
/// The live share from which a side is taken to kill nothing.
const KILLS_NOTHING: f64 = 0.99;
/// The share from which a proper set is taken to regrow to every cell
/// under a side that kills nothing: 1jer's 0.5 did, 1bxv's 0.111 kept
/// its share under seven such sides.
const REGROWS: f64 = 0.5;

/// One spine level's wanted cells: a bit a cell, row-major, each row
/// padded to whole words; no bits where every cell is wanted.
pub(crate) struct Wanted {
    bits: Vec<u64>,
    /// The products of the wanted cells.
    products: u64,
    /// The products of every cell.
    all: u64,
    /// Whether every cell is wanted.
    every: bool,
    cells: u64,
    /// The rows with a wanted cell, and their f pairs.
    rows: u64,
    pairs: u64,
    /// Whether its level's fold costs less on these cells than whole.
    pays: bool,
}

impl Wanted {
    /// The words of the cells of row `i`, `g_width.div_ceil(64)` of them.
    #[inline(always)]
    pub(crate) fn row(&self, i: usize, words: usize) -> &[u64] {
        &self.bits[i * words..(i + 1) * words]
    }

    pub(crate) fn is_every(&self) -> bool {
        self.every
    }

    pub(crate) fn bits(&self) -> &[u64] {
        &self.bits
    }

    /// The wanted cells of a proper set.
    pub(crate) fn cells(&self) -> u64 {
        self.cells
    }

    fn every(all: u64) -> Self {
        Wanted { bits: Vec::new(), products: all, all, every: true, cells: 0, rows: 0, pairs: 0, pays: false }
    }
}

/// The spine's wanted sets, by spine position, and what the sweep has
/// folded on them so far.
#[derive(Default)]
pub(super) struct Sets {
    by: Vec<Option<Wanted>>,
    /// Whether a spine level was folded on its wanted cells: every level
    /// above it on the spine then reads a child that holds only those.
    below: bool,
}

/// How spine level `t` is folded: its wanted cells, and whether the fold
/// must keep to them.
pub(super) struct Fold<'s> {
    pub(super) wanted: &'s Wanted,
    /// A spine level below was folded on its wanted cells, so the level's
    /// other cells read cells nothing computed: only a level whose cells
    /// are values, which nothing reads unless its parent wants them, may
    /// hold them.
    pub(super) forced: bool,
}

impl Sets {
    /// Spine position `i`'s set, if the pass reached it and not every cell
    /// is wanted.
    pub(super) fn at(&self, i: usize) -> Option<Fold<'_>> {
        let wanted = self.by.get(i)?.as_ref()?;
        (!wanted.every || self.below).then_some(Fold { wanted, forced: self.below })
    }

    /// Record how position `i` was folded. Its child's set is freed, and in
    /// release builds its own: debug builds keep it for
    /// [`Sets::assert_reads`] at the parent.
    pub(super) fn folded(&mut self, i: usize, on_wanted: bool) {
        self.below |= on_wanted;
        if on_wanted {
            crate::apply::conjoin::note_wanted_fold();
        }
        if let Some(w) = i.checked_sub(1).and_then(|c| self.by.get_mut(c)) {
            *w = None;
        }
        #[cfg(not(debug_assertions))]
        if let Some(w) = self.by.get_mut(i) {
            *w = None;
        }
    }

    /// Every child cell that a cell of position `i`'s set multiplies with a
    /// live side is in its child's set, position `i - 1`. Checked before
    /// position `i` is folded, on the sides its fold reads, by a walk of its
    /// own rather than [`mark`]'s.
    #[cfg(debug_assertions)]
    #[expect(clippy::too_many_arguments)]
    pub(super) fn assert_reads(
        &self,
        lim: &crate::limits::Limits,
        run: &ApplyRun,
        f: &Held<'_>,
        g: &Held<'_>,
        sweep: &Sweep<'_>,
        (t, c): (VtreeIdx, VtreeIdx),
        i: usize,
    ) {
        let Some(child) = i.checked_sub(1).and_then(|b| self.by.get(b)?.as_ref()) else {
            return;
        };
        let Some(wanted) = self.by.get(i).and_then(Option::as_ref) else {
            return;
        };
        if child.every {
            return;
        }
        let left = sweep.vtree.children(t).0 == c;
        let side = side_of(lim, run, f, g, sweep, t, c).expect("a side within the limits");
        let (fw, gw) = (run.f_widths[t.idx()], run.g_widths[t.idx()]);
        let (fw_c, gw_c) = (run.f_widths[c.idx()], run.g_widths[c.idx()]);
        let (words, words_c) = (gw.div_ceil(64), gw_c.div_ceil(64));
        let split = |p: &crate::diagram::ChildPair| match left {
            true => (p.left.raw() as usize, p.right.raw() as usize),
            false => (p.right.raw() as usize, p.left.raw() as usize),
        };
        let (mut fs, mut gs) = (Vec::new(), Vec::new());
        for a in 0..fw {
            for b in (0..gw).filter(|&b| wanted.every || wanted.row(a, words)[b / 64] >> (b % 64) & 1 == 1) {
                for (pc, ps) in f.level(t.idx()).pairs_read(a, &mut fs).iter().map(split) {
                    for (qc, qs) in g.level(t.idx()).pairs_read(b, &mut gs).iter().map(split) {
                        let live = side.as_ref().is_none_or(|s| s.is_live(ps, qs));
                        assert!(
                            !live || pc >= fw_c || qc >= gw_c || child.row(pc, words_c)[qc / 64] >> (qc % 64) & 1 == 1,
                            "spine level {} cell ({a}, {b}) reads cell ({pc}, {qc}) of level {} outside its wanted set",
                            t.idx(),
                            c.idx(),
                        );
                    }
                }
            }
        }
    }
}

/// Whether a level of the stream route is folded on its wanted cells: where
/// that costs less than its fold whole. Folded whole over a child that
/// holds only its wanted cells, the level's other cells hold sums of some
/// of their products, which nothing reads.
pub(super) fn on_wanted(fold: &Fold<'_>) -> bool {
    !fold.wanted.every && (crate::apply::conjoin::wanted_forced() || fold.wanted.pays)
}

/// One spine level as the price reads it.
struct Step {
    t: VtreeIdx,
    /// Its products.
    products: f64,
    /// The live share of its side, 1 where the side kills nothing.
    live: f64,
    /// Its rows and columns.
    lines: f64,
    cells: f64,
    rows: f64,
    /// Its f pairs.
    pairs: f64,
}

impl Step {
    fn whole(&self) -> f64 {
        C_PRODUCT * self.live * self.products + C_PAIR * self.pairs + C_ROW * self.rows
    }

    /// The fold on a predicted share `sigma` of its products and cells, every
    /// row keeping a wanted cell.
    fn predicted(&self, sigma: f64) -> f64 {
        sigma * (C_PRODUCT * self.live * self.products + C_WANTED_CELL * self.cells)
            + C_WANTED_PAIR * self.pairs
            + C_WANTED_ROW * self.rows
    }

    fn on(&self, w: &Wanted) -> f64 {
        C_PRODUCT * self.live * w.products as f64
            + C_WANTED_CELL * w.cells as f64
            + C_WANTED_PAIR * w.pairs as f64
            + C_WANTED_ROW * w.rows as f64
    }

    /// Wanted set `w` of this level, with whether its fold pays.
    fn settle(&self, mut w: Wanted) -> Wanted {
        w.pays = !w.every && self.on(&w) < self.whole();
        w
    }
}

/// The spine's wanted sets, top-down from the root while the price says the
/// pass pays: none where the sweep runs under an output-node cap, whose
/// count reads the levels' sizes as built.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when a set cannot be held, and the stop
/// the pass's work clock polls.
pub(super) fn find(
    eng: &Engine,
    run: &ApplyRun,
    f: &Held<'_>,
    g: &Held<'_>,
    sweep: &Sweep<'_>,
    spine: &[usize],
) -> Result<Sets, OperationError> {
    let lim = eng.limits();
    let mut sets = Sets::default();
    if spine.len() < 2 || lim.output_node_cap().is_some() {
        return Ok(sets);
    }
    let cone = run.cone;
    let forced = crate::apply::conjoin::wanted_forced();
    // A spine a test forces on a sweep of small grids is priced as none.
    let cells: u64 = spine.iter().map(|&k| {
        let t = cone.built[k].idx();
        (run.f_widths[t] as u64).saturating_mul(run.g_widths[t] as u64)
    }).sum();
    if cells < super::spine::MIN_CELLS && !forced {
        return Ok(sets);
    }
    let mut steps: Vec<Step> = Vec::new();
    lim.reserve(&mut steps, spine.len())?;
    for (i, &k) in spine.iter().enumerate() {
        let t = cone.built[k];
        debug_assert!(!f.level(t).is_table() && !g.level(t).is_table(), "spine level {} is a table level", t.idx());
        let pairs = f.level(t.idx()).live_pairs() as f64;
        let products = pairs * g.level(t.idx()).live_pairs() as f64;
        let live = match i.checked_sub(1) {
            Some(below) => side_live(run, f, g, sweep, t, cone.built[spine[below]]),
            None => 1.0,
        };
        let (fw, gw) = (run.f_widths[t.idx()], run.g_widths[t.idx()]);
        let (lines, cells) = ((fw + gw) as f64, fw as f64 * gw as f64);
        steps.push(Step { t, products, live, lines, cells, rows: fw as f64, pairs });
    }
    for _ in spine {
        lim.try_push(&mut sets.by, None)?;
    }
    let spent_cap = CAP * steps.iter().map(Step::whole).sum::<f64>();
    // The pass from level `u` into its child, whose predicted share is
    // `sigma`.
    let mark_cost = |u: usize, sigma: f64| C_LINE * (steps[u].lines + steps[u - 1].lines) + C_CELL * sigma * steps[u - 1].cells;
    let mut unrecovered = 0.0;
    let top = spine.len() - 1;
    let mut wanted = Wanted::every(steps[top].products as u64);
    for i in (1..=top).rev() {
        let step = &steps[i];
        let share = wanted.products as f64 / step.products.max(1.0);
        // Each level's wanted share is predicted as the share here times
        // the least live share of the sides between: kills at successive
        // sides are not taken to compound, as a set regrows where its cells
        // are reached through many products. A proper set of [`REGROWS`]
        // or more is taken to regrow to every cell under a side that kills
        // nothing, and the kills below count from there. The descent goes on while, down to
        // some level, the folds predicted to pay save twice the passes that
        // reach them.
        let pass = mark_cost(i, share * step.live);
        let (mut top_share, mut kill) = (share, 1.0f64);
        let (mut saved, mut spent, mut saving) = (0.0, pass, f64::MIN);
        for u in (0..i).rev() {
            let below = &steps[u];
            let live = steps[u + 1].live;
            if live >= KILLS_NOTHING && (REGROWS..1.0).contains(&(top_share * kill)) {
                (top_share, kill) = (1.0, 1.0);
            } else {
                kill = kill.min(live);
            }
            let sigma = top_share * kill;
            saved += (below.whole() - below.predicted(sigma)).max(0.0);
            saving = saving.max(saved - 2.0 * spent);
            if u > 0 {
                spent += mark_cost(u, sigma * below.live);
            }
        }
        if !forced && (saving <= 0.0 || unrecovered + pass > spent_cap) {
            sets.by[i] = Some(step.settle(wanted));
            break;
        }
        let c = steps[i - 1].t;
        let side = side_of(lim, run, f, g, sweep, step.t, c)?;
        let child = mark(eng, run, f, g, sweep, (step.t, c), &wanted, side.as_ref())?;
        unrecovered += pass;
        sets.by[i] = Some(step.settle(wanted));
        let below = &steps[i - 1];
        unrecovered -= (below.whole() - below.on(&child)).max(0.0);
        crate::apply::conjoin::note_wanted(i, child.products, child.all);
        wanted = child;
        if i == 1 {
            sets.by[0] = Some(steps[0].settle(wanted));
            break;
        }
    }
    Ok(sets)
}

/// Instructions a cell of a chain level costs built whole: the pass route,
/// the finish and the meter's census, read on bn_115's pass levels.
const C_KEPT_CELL: f64 = 30.0;
/// Instructions a word or a pair the mark reads to class a parent's rows.
const C_WORD: f64 = 2.0;
/// The largest share of a chain level's cells built on its set; the level
/// over it and those below it are built whole. Over it, the parent's
/// inversion of the level's product list falls back to scattering it into
/// the whole grid (`Products::invert_columns`), and the cells spared pay
/// for neither that nor the mark.
const KEPT_SHARE: f64 = 0.25;

/// The wanted cells of `chain`'s levels, top-down, `None` where a level is
/// built whole: the top's are the cells its parent reads beside a live cell
/// of the chain's sibling, and each level's below are those its wanted
/// cells read. Found where the top's are predicted to be at most
/// [`KEPT_SHARE`] of its cells, and the cells spared pay for the top's mark
/// or the chain built whole could carry the pairs in flight past the armed
/// pair floor; each level
/// from the first whose set holds over [`KEPT_SHARE`] of its cells down is
/// built whole.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when a set cannot be held, and the stop
/// the pass's work clock polls.
pub(super) fn find_chain(
    eng: &Engine,
    run: &ApplyRun,
    f: &Held<'_>,
    g: &Held<'_>,
    sweep: &Sweep<'_>,
    chain: &super::spine::Chain,
) -> Result<Vec<Option<Wanted>>, OperationError> {
    let lim = eng.limits();
    let built = run.cone.built;
    let mut sets = Vec::new();
    lim.reserve(&mut sets, chain.levels.len())?;
    sets.extend(chain.levels.iter().map(|_| None));
    let (t, top) = (built[chain.parent], built[chain.levels[0]]);
    let s = chain.sibling.and_then(|_| side_level(run, f, g, sweep, t, top));
    let forced = crate::apply::conjoin::wanted_forced();
    if !forced {
        let Some(s) = s else { return Ok(sets) };
        let (ti, xi) = (t.idx(), top.idx());
        let (fw, gw) = (run.f_widths[xi] as f64, run.g_widths[xi] as f64);
        let lines = (run.f_widths[ti] + run.g_widths[ti]) as f64 + fw + gw;
        let (pf, pg) = (f.level(ti).pairs_bound() as f64, g.level(ti).pairs_bound() as f64);
        // A top cell is wanted unless every parent product reading it has a
        // dead sibling cell; it is read about (pf / fw) * (pg / gw) times.
        let reads = (pf / fw.max(1.0)) * (pg / gw.max(1.0));
        let share = 1.0 - (1.0 - live_share(run, s)).powf(reads.max(1.0));
        // The mark ORs a child row into the top's per parent pair, and per
        // side row class walks the parent's g pairs and the row's words.
        let words = (gw / 64.0).ceil();
        let classes = pf.min(run.f_widths[s.idx()] as f64);
        let cost = C_LINE * lines + C_CELL * share * fw * gw + C_WORD * (pf * words + classes * (pg + words));
        let pays = C_KEPT_CELL * chain.cells as f64 * (1.0 - share) > 2.0 * cost;
        if share > KEPT_SHARE || !pays && !lim.pairs_reach_floor(whole_pairs(run, f, g, chain)) {
            return Ok(sets);
        }
    }
    let side = s.map(|s| Side::read(lim, run, s)).transpose()?;
    let mut wanted = mark(eng, run, f, g, sweep, (t, top), &Wanted::every(0), side.as_ref())?;
    drop(side);
    for i in 0..chain.levels.len() {
        let u = built[chain.levels[i]];
        let cells = run.f_widths[u.idx()] as f64 * run.g_widths[u.idx()] as f64;
        if wanted.every || !forced && wanted.cells as f64 > KEPT_SHARE * cells {
            break;
        }
        let next = match chain.levels.get(i + 1) {
            Some(&k) => Some(mark(eng, run, f, g, sweep, (u, built[k]), &wanted, None)?),
            None => None,
        };
        sets[i] = Some(wanted);
        match next {
            Some(n) => wanted = n,
            None => break,
        }
    }
    Ok(sets)
}

/// Whether a chain of `cells` under `t`, its top `top`, could pay for the
/// top's mark were none of its cells wanted.
pub(super) fn might_pay(run: &ApplyRun, (t, top): (VtreeIdx, VtreeIdx), cells: u64) -> bool {
    let (t, top) = (t.idx(), top.idx());
    let lines = run.f_widths[t] + run.g_widths[t] + run.f_widths[top] + run.g_widths[top];
    C_KEPT_CELL * cells as f64 > 2.0 * C_LINE * lines as f64
}

/// The pairs `chain`'s levels hold built whole.
fn whole_pairs(run: &ApplyRun, f: &Held<'_>, g: &Held<'_>, chain: &super::spine::Chain) -> u64 {
    chain.levels.iter().map(|&k| {
        let at = run.cone.built[k].idx();
        let (fw, gw) = (run.f_widths[at] as u64, run.g_widths[at] as u64);
        match (f.passes(at), g.passes(at)) {
            (true, false) => fw.saturating_mul(g.level(at).pairs_bound() as u64),
            (false, true) => gw.saturating_mul(f.level(at).pairs_bound() as u64),
            _ => fw.saturating_mul(gw),
        }
    }).fold(0, u64::saturating_add)
}

/// The live share of the side of spine level `t` beside its spine child
/// `c`: its slots over its cells, 1 where it kills nothing.
fn side_live(run: &ApplyRun, f: &Held<'_>, g: &Held<'_>, sweep: &Sweep<'_>, t: VtreeIdx, c: VtreeIdx) -> f64 {
    match side_level(run, f, g, sweep, t, c) {
        Some(s) => live_share(run, s),
        None => 1.0,
    }
}

fn live_share(run: &ApplyRun, s: VtreeIdx) -> f64 {
    let cells = run.f_widths[s.idx()] as f64 * run.g_widths[s.idx()] as f64;
    (run.levels[s.idx()].slot_count() as f64 / cells.max(1.0)).min(1.0)
}

/// Level `t`'s side beside child `c`, where it can kill a product: built
/// with a grid or a product list that is not complete, not carried through.
/// A cell a list leaves out is dead: a list built on wanted cells leaves out
/// only cells no product of `t` reads.
pub(super) struct Side<'r> {
    fw: usize,
    gw: usize,
    cells: SideCells<'r>,
}

enum SideCells<'r> {
    Grid(&'r [u32]),
    /// The live columns of each row, rising, at `starts[row]..starts[row + 1]`.
    Listed { starts: Vec<u32>, columns: Vec<u32> },
}

impl Side<'_> {
    fn read<'r>(lim: &crate::limits::Limits, run: &'r ApplyRun, s: VtreeIdx) -> Result<Side<'r>, OperationError> {
        let (fw, gw) = (run.f_widths[s.idx()], run.g_widths[s.idx()]);
        if let Some(base) = run.products.arena.materialized(s.idx()) {
            let grid = &run.products.arena.slab()[base.idx()..base.idx() + fw * gw];
            return Ok(Side { fw, gw, cells: SideCells::Grid(grid) });
        }
        let list = run.products.list(s.idx());
        let (mut starts, mut columns) = (Vec::new(), Vec::new());
        lim.try_resize(&mut starts, fw + 1, 0u32)?;
        lim.try_resize(&mut columns, list.len(), 0u32)?;
        for e in list {
            starts[e.f_idx.idx() + 1] += 1;
        }
        for a in 0..fw {
            starts[a + 1] += starts[a];
        }
        let mut at = starts.clone();
        for e in list {
            columns[at[e.f_idx.idx()] as usize] = e.g_idx.0;
            at[e.f_idx.idx()] += 1;
        }
        for a in 0..fw {
            let row = &mut columns[starts[a] as usize..starts[a + 1] as usize];
            if !row.is_sorted() {
                row.sort_unstable();
            }
        }
        Ok(Side { fw, gw, cells: SideCells::Listed { starts, columns } })
    }

    /// Whether side cell `(ps, qs)` is live: every cell past the grid is.
    #[cfg(debug_assertions)]
    fn is_live(&self, ps: usize, qs: usize) -> bool {
        if ps >= self.fw || qs >= self.gw {
            return true;
        }
        match &self.cells {
            SideCells::Grid(grid) => grid[ps * self.gw + qs] != NO_PRODUCT,
            SideCells::Listed { starts, columns } => {
                columns[starts[ps] as usize..starts[ps + 1] as usize].binary_search(&(qs as u32)).is_ok()
            }
        }
    }

    /// Row `ps`'s live cells, a bit each, into `live`, zero on entry; false
    /// where every cell of the row is live.
    fn row_live(&self, ps: usize, live: &mut [u64]) -> bool {
        match &self.cells {
            SideCells::Grid(grid) => {
                let row = &grid[ps * self.gw..(ps + 1) * self.gw];
                if !row.contains(&NO_PRODUCT) {
                    return false;
                }
                for (q, &n) in row.iter().enumerate() {
                    if n != NO_PRODUCT {
                        live[q / 64] |= 1 << (q % 64);
                    }
                }
                true
            }
            SideCells::Listed { starts, columns } => {
                let row = &columns[starts[ps] as usize..starts[ps + 1] as usize];
                if row.len() == self.gw {
                    return false;
                }
                for &q in row {
                    live[q as usize / 64] |= 1 << (q % 64);
                }
                true
            }
        }
    }
}

/// The side of level `t` beside child `c` that can kill a product, if any.
fn side_level(run: &ApplyRun, f: &Held<'_>, g: &Held<'_>, sweep: &Sweep<'_>, t: VtreeIdx, c: VtreeIdx) -> Option<VtreeIdx> {
    let vtree = sweep.vtree;
    let (l, r) = vtree.children(t);
    let s = if c == l { r } else { l };
    if run.products.is_complete(s.idx())
        || run.products.arena.materialized(s.idx()).is_none() && !run.products.has_list(s.idx())
    {
        return None;
    }
    let shape = run.shape(t, l, r);
    let here = Operands { f: f.here(shape), g: g.here(shape) };
    let marginal = run.level_marginal(here, shape, sweep.targets);
    let plan = plan_marginal_level(here, shape, run, &marginal);
    let carried = match c == l {
        true => plan.sides.right.is_passthrough(),
        false => plan.sides.left.is_passthrough(),
    };
    (!carried).then_some(s)
}

/// [`side_level`], read.
///
/// # Errors
///
/// [`OperationError::OverBudget`] when a listed side's index cannot be held.
fn side_of<'r>(
    lim: &crate::limits::Limits,
    run: &'r ApplyRun,
    f: &Held<'_>,
    g: &Held<'_>,
    sweep: &Sweep<'_>,
    t: VtreeIdx,
    c: VtreeIdx,
) -> Result<Option<Side<'r>>, OperationError> {
    side_level(run, f, g, sweep, t, c).map(|s| Side::read(lim, run, s)).transpose()
}

/// How a level's nodes of one operand are read for their pairs: stored, or,
/// where the operand passes, node `i` as its one pair, `fixed(i)` on the
/// passed side and nothing a side reads on the other.
#[derive(Clone, Copy)]
enum Reads<'a> {
    Stored(&'a TddLevel),
    Passing { pinned: Option<u32>, left: bool },
}

impl<'a> Reads<'a> {
    fn of(op: &'a Held<'_>, vtree: &crate::vtree::Vtree, t: VtreeIdx) -> Self {
        let at = t.idx();
        if !op.passes(at) {
            return Reads::Stored(op.level(at));
        }
        let (l, r) = vtree.children(t);
        let left = !op.is_free(l.idx());
        let passed = if left { l } else { r };
        Reads::Passing { pinned: op.pinned(at, passed.idx()), left }
    }

    #[inline(always)]
    fn pairs<'b>(self, i: usize, buf: &'b mut Vec<crate::diagram::ChildPair>) -> &'b [crate::diagram::ChildPair]
    where
        'a: 'b,
    {
        match self {
            Reads::Stored(level) => level.pairs_read(i, buf),
            Reads::Passing { pinned, left } => {
                let x = NodeIdx(pinned.unwrap_or(i as u32));
                buf.clear();
                buf.push(match left {
                    true => crate::diagram::ChildPair::new(x, NodeIdx(0)),
                    false => crate::diagram::ChildPair::new(NodeIdx(0), x),
                });
                buf
            }
        }
    }

    fn live_pairs(self, width: usize) -> u64 {
        match self {
            Reads::Stored(level) => level.live_pairs() as u64,
            Reads::Passing { .. } => width as u64,
        }
    }
}

/// Spine child `c`'s wanted cells under spine level `t`'s `wanted`.
///
/// The child columns that an f pair `(pc, ps)` of a wanted row marks depend
/// on the row only through its wanted columns, and on `ps` only through
/// which cells of side row `ps` are live. They are built once per row class
/// and side class ([`RowClasses`], [`SideClasses`]) and ORed into child row
/// `pc`.
#[expect(clippy::too_many_arguments)]
fn mark(
    eng: &Engine,
    run: &ApplyRun,
    f: &Held<'_>,
    g: &Held<'_>,
    sweep: &Sweep<'_>,
    (t, c): (VtreeIdx, VtreeIdx),
    wanted: &Wanted,
    side: Option<&Side<'_>>,
) -> Result<Wanted, OperationError> {
    let lim = eng.limits();
    let vtree = sweep.vtree;
    let left = vtree.children(t).0 == c;
    let (f_t, g_t) = (Reads::of(f, vtree, t), Reads::of(g, vtree, t));
    let (fw, gw) = (run.f_widths[t.idx()], run.g_widths[t.idx()]);
    let (fw_c, gw_c) = (run.f_widths[c.idx()], run.g_widths[c.idx()]);
    let (words, words_c) = (gw.div_ceil(64), gw_c.div_ceil(64));
    let mut bits = Vec::new();
    lim.try_resize(&mut bits, fw_c * words_c, 0u64)?;
    let mut scratch = Vec::new();
    // Each g pair as its side column and its spine child column, column by
    // column; a pair whose child column lies past the child's grid marks
    // nothing.
    let mut columns: Vec<(u32, u32)> = Vec::new();
    let mut starts: Vec<usize> = Vec::new();
    lim.reserve(&mut starts, gw + 1)?;
    starts.push(0);
    for b in 0..gw {
        let pairs = g_t.pairs(b, &mut scratch);
        lim.reserve(&mut columns, pairs.len())?;
        for q in pairs {
            let (qc, qs) = match left {
                true => (q.left.raw(), q.right.raw()),
                false => (q.right.raw(), q.left.raw()),
            };
            if (qc as usize) < gw_c {
                columns.push((qs, qc));
            }
        }
        starts.push(columns.len());
    }
    let rows = RowClasses::of(lim, wanted, fw, words)?;
    let mut sides = SideClasses::new(lim, side)?;
    let mut table = Table::new(lim, words_c)?;
    let mut poll = lim.gate_with(super::super::budget::dense_cell_poll_stride());
    let mut gathered: Vec<(u32, u32)> = Vec::new();
    for k in 0..rows.count() {
        let class_columns: &[(u32, u32)] = match rows.columns(k) {
            None => &columns,
            Some(mask) => {
                gathered.clear();
                for (w, &word) in mask.iter().enumerate() {
                    let mut m = word;
                    while m != 0 {
                        let b = w * 64 + m.trailing_zeros() as usize;
                        m &= m - 1;
                        let column = &columns[starts[b]..starts[b + 1]];
                        lim.reserve(&mut gathered, column.len())?;
                        gathered.extend_from_slice(column);
                    }
                }
                &gathered
            }
        };
        table.next_class();
        for &a in rows.rows(k) {
            let mut work = 0u64;
            for p in f_t.pairs(a as usize, &mut scratch) {
                let (pc, ps) = match left {
                    true => (p.left.raw() as usize, p.right.raw() as usize),
                    false => (p.right.raw() as usize, p.left.raw() as usize),
                };
                if pc < fw_c {
                    let s = sides.class(lim, ps)?;
                    let (first, marked) = table.get(lim, s, class_columns, &sides)?;
                    let row = &mut bits[pc * words_c + first..][..marked.len()];
                    for (x, &m) in row.iter_mut().zip(marked) {
                        *x |= m;
                    }
                    work += 1 + marked.len() as u64;
                }
            }
            poll.poll(work + std::mem::take(&mut table.built))?;
        }
    }
    poll.flush()?;
    #[cfg(debug_assertions)]
    assert!(
        bits == walk_marked(wanted, (f_t, fw, words), (fw_c, words_c), left, side, (&columns, &starts)),
        "spine level {} marks other cells of level {} than the walk of every product",
        t.idx(),
        c.idx(),
    );
    // The products of the cells marked, and of every cell.
    let (f_c, g_c) = (Reads::of(f, vtree, c), Reads::of(g, vtree, c));
    let mut g_len = Vec::new();
    lim.reserve(&mut g_len, gw_c)?;
    for b in 0..gw_c {
        g_len.push(g_c.pairs(b, &mut scratch).len() as u64);
    }
    let cells: u64 = bits.iter().map(|w| u64::from(w.count_ones())).sum();
    let (mut products, mut rows, mut pairs) = (0u64, 0u64, 0u64);
    for a in 0..fw_c {
        let row = &bits[a * words_c..(a + 1) * words_c];
        if row.iter().all(|&w| w == 0) {
            continue;
        }
        let fl = f_c.pairs(a, &mut scratch).len() as u64;
        rows += 1;
        pairs += fl;
        let mut sum = 0u64;
        for (w, &word) in row.iter().enumerate() {
            let mut m = word;
            while m != 0 {
                sum += g_len[w * 64 + m.trailing_zeros() as usize];
                m &= m - 1;
            }
        }
        products += fl * sum;
    }
    let all = f_c.live_pairs(fw_c) * g_c.live_pairs(gw_c);
    let every = cells == (fw_c * gw_c) as u64;
    if every {
        bits = Vec::new();
    }
    Ok(Wanted { bits, products, all, every, cells, rows, pairs, pays: false })
}

const NONE: u32 = u32::MAX;

pub(in crate::apply::conjoin) fn hash(words: &[u64]) -> u64 {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    for &w in words {
        h.write_u64(w);
    }
    h.finish()
}

/// Classes of equal content, numbered from 0 in the order found: `head`
/// holds the last class of each hash, `next` the class found before each of
/// the same hash.
#[derive(Default)]
pub(in crate::apply::conjoin) struct Dedup {
    head: rustc_hash::FxHashMap<u64, u32>,
    next: Vec<u32>,
}

impl Dedup {
    /// The class of hash `h` that `equal` accepts, or a new one.
    pub(in crate::apply::conjoin) fn find(&mut self, lim: &crate::limits::Limits, h: u64, equal: impl Fn(usize) -> bool) -> Result<usize, OperationError> {
        let mut at = self.head.get(&h).copied().unwrap_or(NONE);
        while at != NONE {
            if equal(at as usize) {
                return Ok(at as usize);
            }
            at = self.next[at as usize];
        }
        let new = self.next.len();
        lim.reserve_map(&mut self.head, 1)?;
        let before = self.head.insert(h, new as u32).unwrap_or(NONE);
        lim.try_push(&mut self.next, before)?;
        Ok(new)
    }

    fn len(&self) -> usize {
        self.next.len()
    }
}

/// A level's wanted rows by class, rows with equal wanted columns being one
/// class: one class of every row where every cell is wanted.
struct RowClasses<'w> {
    wanted: &'w Wanted,
    words: usize,
    /// The rows, class by class.
    rows: Vec<u32>,
    /// Where each class's rows end in `rows`.
    ends: Vec<usize>,
    /// A row of each class.
    reps: Vec<u32>,
}

impl<'w> RowClasses<'w> {
    fn of(lim: &crate::limits::Limits, wanted: &'w Wanted, fw: usize, words: usize) -> Result<Self, OperationError> {
        let mut rows = Vec::new();
        let (mut ends, mut reps) = (Vec::new(), Vec::new());
        if wanted.every {
            lim.reserve(&mut rows, fw)?;
            rows.extend(0..fw as u32);
            lim.try_push(&mut ends, fw)?;
            return Ok(Self { wanted, words, rows, ends, reps });
        }
        let mut class_of = Vec::new();
        lim.try_resize(&mut class_of, fw, NONE)?;
        let mut dedup = Dedup::default();
        for (a, class) in class_of.iter_mut().enumerate() {
            let row = wanted.row(a, words);
            if row.iter().all(|&w| w == 0) {
                continue;
            }
            let k = dedup.find(lim, hash(row), |k| wanted.row(reps[k] as usize, words) == row)?;
            if k == reps.len() {
                lim.try_push(&mut reps, a as u32)?;
            }
            *class = k as u32;
        }
        lim.try_resize(&mut ends, dedup.len(), 0)?;
        for &k in class_of.iter().filter(|&&k| k != NONE) {
            ends[k as usize] += 1;
        }
        let mut sum = 0;
        for e in &mut ends {
            sum += *e;
            *e = sum - *e;
        }
        lim.try_resize(&mut rows, sum, 0)?;
        for (a, &k) in class_of.iter().enumerate().filter(|&(_, &k)| k != NONE) {
            rows[ends[k as usize]] = a as u32;
            ends[k as usize] += 1;
        }
        Ok(Self { wanted, words, rows, ends, reps })
    }

    fn count(&self) -> usize {
        self.ends.len()
    }

    fn rows(&self, k: usize) -> &[u32] {
        let start = k.checked_sub(1).map_or(0, |j| self.ends[j]);
        &self.rows[start..self.ends[k]]
    }

    /// Class `k`'s wanted columns, none where every cell is wanted.
    fn columns(&self, k: usize) -> Option<&[u64]> {
        (!self.wanted.every).then(|| self.wanted.row(self.reps[k] as usize, self.words))
    }
}

/// The side's rows by class, rows whose live cells are the same being one
/// class. Class 0 is every cell live: also a row past the side's grid and
/// every row where there is no side.
struct SideClasses<'s> {
    side: Option<&'s Side<'s>>,
    /// Each side row's class, [`NONE`] until a pair names it.
    of: Vec<u32>,
    /// Class `k`'s live cells, a bit a cell, at `(k - 1) * words`.
    live: Vec<u64>,
    words: usize,
    dedup: Dedup,
}

impl<'s> SideClasses<'s> {
    fn new(lim: &crate::limits::Limits, side: Option<&'s Side<'s>>) -> Result<Self, OperationError> {
        let mut of = Vec::new();
        lim.try_resize(&mut of, side.map_or(0, |s| s.fw), NONE)?;
        let words = side.map_or(0, |s| s.gw.div_ceil(64));
        Ok(Self { side, of, live: Vec::new(), words, dedup: Dedup::default() })
    }

    #[inline(always)]
    fn class(&mut self, lim: &crate::limits::Limits, ps: usize) -> Result<u32, OperationError> {
        match self.of.get(ps) {
            Some(&k) if k != NONE => Ok(k),
            Some(_) => self.classify(lim, ps),
            None => Ok(0),
        }
    }

    #[inline(never)]
    fn classify(&mut self, lim: &crate::limits::Limits, ps: usize) -> Result<u32, OperationError> {
        let Some(s) = self.side else {
            return Ok(0);
        };
        let (start, words) = (self.live.len(), self.words);
        lim.try_resize(&mut self.live, start + words, 0)?;
        let k = match s.row_live(ps, &mut self.live[start..]) {
            true => {
                let live = &self.live;
                let k = self.dedup.find(lim, hash(&live[start..]), |k| live[k * words..(k + 1) * words] == live[start..])?;
                if k * words != start {
                    self.live.truncate(start);
                }
                k as u32 + 1
            }
            false => {
                self.live.truncate(start);
                0
            }
        };
        self.of[ps] = k;
        Ok(k)
    }

    fn is_live(&self, k: u32, qs: u32) -> bool {
        let Some(s) = self.side.filter(|_| k != 0) else {
            return true;
        };
        let qs = qs as usize;
        qs >= s.gw || self.live[(k as usize - 1) * self.words + qs / 64] >> (qs % 64) & 1 == 1
    }
}

/// The words [`Table::get`] keeps before it starts over.
const TABLE_WORDS: usize = 1 << 23;

/// For the current row class, by side class: the spine child columns of the
/// class's g pairs whose side cell is live, as the child row's words from
/// its first non-zero word to its last.
struct Table {
    /// Per side class: the stamp it was built under, where its words start
    /// in `words`, how many, and the child row word they start at.
    at: Vec<(u32, u32, u32, u32)>,
    words: Vec<u64>,
    scratch: Vec<u64>,
    stamp: u32,
    /// The g pairs and words read in building, since last taken.
    built: u64,
}

impl Table {
    fn new(lim: &crate::limits::Limits, words_c: usize) -> Result<Self, OperationError> {
        let mut scratch = Vec::new();
        lim.try_resize(&mut scratch, words_c, 0)?;
        Ok(Self { at: Vec::new(), words: Vec::new(), scratch, stamp: 0, built: 0 })
    }

    fn next_class(&mut self) {
        self.stamp += 1;
        self.words.clear();
    }

    /// Side class `s`'s child row word the words start at, and the words.
    #[inline(always)]
    fn get(
        &mut self,
        lim: &crate::limits::Limits,
        s: u32,
        columns: &[(u32, u32)],
        sides: &SideClasses<'_>,
    ) -> Result<(usize, &[u64]), OperationError> {
        match self.at.get(s as usize) {
            Some(&(stamp, at, len, first)) if stamp == self.stamp => {
                Ok((first as usize, &self.words[at as usize..(at + len) as usize]))
            }
            _ => self.build(lim, s, columns, sides),
        }
    }

    #[inline(never)]
    fn build(
        &mut self,
        lim: &crate::limits::Limits,
        s: u32,
        columns: &[(u32, u32)],
        sides: &SideClasses<'_>,
    ) -> Result<(usize, &[u64]), OperationError> {
        let i = s as usize;
        if i >= self.at.len() {
            lim.try_resize(&mut self.at, i + 1, (0, 0, 0, 0))?;
        }
        if self.words.len() > TABLE_WORDS {
            self.next_class();
        }
        for &(qs, qc) in columns {
            if sides.is_live(s, qs) {
                self.scratch[qc as usize / 64] |= 1 << (qc % 64);
            }
        }
        let first = self.scratch.iter().position(|&x| x != 0).unwrap_or(0);
        let end = self.scratch.iter().rposition(|&x| x != 0).map_or(first, |w| w + 1);
        let at = self.words.len();
        lim.reserve(&mut self.words, end - first)?;
        self.words.extend_from_slice(&self.scratch[first..end]);
        self.scratch[first..end].fill(0);
        self.built += (columns.len() + self.scratch.len()) as u64;
        self.at[i] = (self.stamp, at as u32, (end - first) as u32, first as u32);
        Ok((first, &self.words[at..]))
    }
}

/// The child cells a walk of every product of every wanted cell marks, the
/// sets [`mark`] builds by classes.
#[cfg(debug_assertions)]
fn walk_marked(
    wanted: &Wanted,
    (f_t, fw, words): (Reads<'_>, usize, usize),
    (fw_c, words_c): (usize, usize),
    left: bool,
    side: Option<&Side<'_>>,
    (columns, starts): (&[(u32, u32)], &[usize]),
) -> Vec<u64> {
    let mut bits = vec![0u64; fw_c * words_c];
    let mut scratch = Vec::new();
    let gw = starts.len() - 1;
    for a in 0..fw {
        for p in f_t.pairs(a, &mut scratch) {
            let (pc, ps) = match left {
                true => (p.left.raw() as usize, p.right.raw() as usize),
                false => (p.right.raw() as usize, p.left.raw() as usize),
            };
            if pc >= fw_c {
                continue;
            }
            for b in (0..gw).filter(|&b| wanted.every || wanted.row(a, words)[b / 64] >> (b % 64) & 1 == 1) {
                for &(qs, qc) in &columns[starts[b]..starts[b + 1]] {
                    if side.is_none_or(|s| s.is_live(ps, qs as usize)) {
                        bits[pc * words_c + qc as usize / 64] |= 1u64 << (qc % 64);
                    }
                }
            }
        }
    }
    bits
}
