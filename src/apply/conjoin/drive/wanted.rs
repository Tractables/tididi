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

/// Instructions a product of the described sum.
const C_DESC: f64 = 6.5;
/// Instructions a product of the row loop over a whole level.
const C_ROWS: f64 = 25.0;
/// Instructions a wanted product of the row loop over a level's wanted
/// cells: each wanted cell is a cell of its own, where a whole row sums a
/// word of cells at a time.
const C_WANT: f64 = 100.0;
/// Instructions a product the pass walks.
const C_PASS: f64 = 10.0;
/// Instructions a row or column of a level the pass reads, its own or its
/// child's: each decodes its pairs.
const C_LINE: f64 = 100.0;
/// The share of the spine's whole fold the pass may spend before its
/// savings are known.
const CAP: f64 = 1.0 / 16.0;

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

    /// Whether the level's fold pays on its wanted cells against `per` a
    /// product folded whole.
    fn pays(&self, per: f64) -> bool {
        !self.every && (self.products as f64) * C_WANT < (self.all as f64) * per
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
    pub(super) fn assert_reads(
        &self,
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
        let side = side_of(run, f, g, sweep, t, c);
        let slab = run.products.arena.slab();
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
                        let live = side.as_ref().is_none_or(|s| {
                            ps >= s.fw || qs >= s.gw || slab.get(s.base + ps * s.gw + qs).is_none_or(|&n| n != NO_PRODUCT)
                        });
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
/// its wanted products cost less than every product on the route it would
/// take whole, the described sum where both children are complete and both
/// operand levels described. Folded whole over a child that holds only its
/// wanted cells, the level's other cells hold sums of some of their
/// products, which nothing reads.
pub(super) fn on_wanted(fold: &Fold<'_>, described: bool) -> bool {
    !fold.wanted.every
        && (crate::apply::conjoin::wanted_forced() || fold.wanted.pays(if described { C_DESC } else { C_ROWS }))
}

/// The cost a product of level `u` folded whole: [`C_DESC`] where both
/// operand levels are described.
fn whole(f: &Held<'_>, g: &Held<'_>, u: VtreeIdx) -> f64 {
    match f.level(u.idx()).implicit().is_some() && g.level(u.idx()).implicit().is_some() {
        true => C_DESC,
        false => C_ROWS,
    }
}

/// One spine level as the price reads it.
struct Step {
    t: VtreeIdx,
    /// Its products.
    products: f64,
    /// A product's cost folded whole.
    whole: f64,
    /// The live share of its side, 1 where the side kills nothing.
    live: f64,
    /// Its rows and columns.
    lines: f64,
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
        let products = f.level(t.idx()).live_pairs() as f64 * g.level(t.idx()).live_pairs() as f64;
        let live = match i.checked_sub(1) {
            Some(below) => side_live(run, f, g, sweep, t, cone.built[spine[below]]),
            None => 1.0,
        };
        let lines = (run.f_widths[t.idx()] + run.g_widths[t.idx()]) as f64;
        steps.push(Step { t, products, whole: whole(f, g, t), live, lines });
    }
    for _ in spine {
        lim.try_push(&mut sets.by, None)?;
    }
    let spent_cap = CAP * steps.iter().map(|s| s.products * s.whole).sum::<f64>();
    let mut unrecovered = 0.0;
    let top = spine.len() - 1;
    let p = steps[top].products as u64;
    let mut wanted = Wanted { bits: Vec::new(), products: p, all: p, every: true };
    for i in (1..=top).rev() {
        let step = &steps[i];
        let share = wanted.products as f64 / step.products.max(1.0);
        // Each level's wanted share is predicted as the share here times
        // the least live share of the sides between: kills at successive
        // sides are not taken to compound, as a set regrows where its cells
        // are reached through many products. The descent goes on while,
        // down to some level, the folds predicted to pay save twice the
        // passes that reach them.
        let pass = C_PASS * wanted.products as f64 + C_LINE * (step.lines + steps[i - 1].lines);
        let (mut kill, mut saved, mut spent, mut saving) = (1.0f64, 0.0, pass, f64::MIN);
        for u in (0..i).rev() {
            kill = kill.min(steps[u + 1].live);
            let below = &steps[u];
            let sigma = share * kill;
            saved += (below.products * (below.whole - sigma * C_WANT)).max(0.0);
            saving = saving.max(saved - 2.0 * spent);
            if let Some(next) = u.checked_sub(1) {
                spent += C_PASS * sigma * below.products + C_LINE * (below.lines + steps[next].lines);
            }
        }
        if !forced && (saving <= 0.0 || unrecovered + pass > spent_cap) {
            sets.by[i] = Some(wanted);
            break;
        }
        let c = steps[i - 1].t;
        let child = mark(eng, run, f, g, sweep, (step.t, c), &wanted)?;
        unrecovered += pass;
        // A set grown back to every cell under a proper one: the kills above
        // no longer reach this far down.
        let spread = child.every && !wanted.every;
        sets.by[i] = Some(wanted);
        unrecovered -= (steps[i - 1].whole * steps[i - 1].products - C_WANT * child.products as f64).max(0.0);
        crate::apply::conjoin::note_wanted(i, child.products, child.all);
        wanted = child;
        if spread && !forced {
            sets.by[i - 1] = Some(wanted);
            break;
        }
        if i == 1 {
            sets.by[0] = Some(wanted);
            break;
        }
    }
    Ok(sets)
}

/// The live share of the side of spine level `t` beside its spine child
/// `c`: its slots over its cells, 1 where it kills nothing.
fn side_live(run: &ApplyRun, f: &Held<'_>, g: &Held<'_>, sweep: &Sweep<'_>, t: VtreeIdx, c: VtreeIdx) -> f64 {
    match side_of(run, f, g, sweep, t, c) {
        Some(side) => {
            let cells = (side.fw * side.gw) as f64;
            (run.levels[side.s.idx()].slot_count() as f64 / cells.max(1.0)).min(1.0)
        }
        None => 1.0,
    }
}

/// Spine level `t`'s side beside spine child `c`, where it can kill a
/// product: built with a grid that is not complete, not carried through.
struct Side {
    s: VtreeIdx,
    base: usize,
    fw: usize,
    gw: usize,
}

fn side_of(run: &ApplyRun, f: &Held<'_>, g: &Held<'_>, sweep: &Sweep<'_>, t: VtreeIdx, c: VtreeIdx) -> Option<Side> {
    let vtree = sweep.vtree;
    let (l, r) = vtree.children(t);
    let s = if c == l { r } else { l };
    let shape = run.shape(t, l, r);
    let here = Operands { f: f.here(shape), g: g.here(shape) };
    let marginal = run.level_marginal(here, shape, sweep.targets);
    let plan = plan_marginal_level(here, shape, run, &marginal);
    let carried = match c == l {
        true => plan.sides.right.is_passthrough(),
        false => plan.sides.left.is_passthrough(),
    };
    if carried || run.products.is_complete(s.idx()) {
        return None;
    }
    let base = run.products.arena.materialized(s.idx())?.idx();
    Some(Side { s, base, fw: run.f_widths[s.idx()], gw: run.g_widths[s.idx()] })
}

/// Spine child `c`'s wanted cells under spine level `t`'s `wanted`.
fn mark(
    eng: &Engine,
    run: &ApplyRun,
    f: &Held<'_>,
    g: &Held<'_>,
    sweep: &Sweep<'_>,
    (t, c): (VtreeIdx, VtreeIdx),
    wanted: &Wanted,
) -> Result<Wanted, OperationError> {
    let lim = eng.limits();
    let left = sweep.vtree.children(t).0 == c;
    let (f_t, g_t) = (f.level(t.idx()), g.level(t.idx()));
    let (fw, gw) = (run.f_widths[t.idx()], run.g_widths[t.idx()]);
    let (fw_c, gw_c) = (run.f_widths[c.idx()], run.g_widths[c.idx()]);
    let side = side_of(run, f, g, sweep, t, c);
    let slab = run.products.arena.slab();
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
        let pairs = g_t.pairs_read(b, &mut scratch);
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
    let mut poll = lim.gate_with(super::super::budget::dense_cell_poll_stride());
    // Per pair of the row: its spine child row's first word, and its side
    // row, none where every cell of it is live; a column past the side
    // row's end is live.
    let mut pairs: Vec<(usize, Option<&[u32]>)> = Vec::new();
    // The columns a parent with every cell wanted walks: those with a pair.
    let mut full: Vec<usize> = Vec::new();
    if wanted.every {
        lim.reserve(&mut full, gw)?;
        full.extend((0..gw).filter(|&b| starts[b + 1] > starts[b]));
    }
    for a in 0..fw {
        if !wanted.every && wanted.row(a, words).iter().all(|&w| w == 0) {
            continue;
        }
        pairs.clear();
        for p in f_t.pairs_read(a, &mut scratch) {
            let (pc, ps) = match left {
                true => (p.left.raw() as usize, p.right.raw() as usize),
                false => (p.right.raw() as usize, p.left.raw() as usize),
            };
            if pc < fw_c {
                let row = side.as_ref().and_then(|s| (ps < s.fw).then(|| slab.get(s.base + ps * s.gw..s.base + (ps + 1) * s.gw)).flatten());
                lim.try_push(&mut pairs, (pc * words_c, row))?;
            }
        }
        if pairs.is_empty() {
            continue;
        }
        let mut walked = 0u64;
        match wanted.every {
            true => {
                for &b in &full {
                    walked += walk(&mut bits, &pairs, &columns[starts[b]..starts[b + 1]]);
                }
            }
            false => {
                for (w, &word) in wanted.row(a, words).iter().enumerate() {
                    let mut m = word;
                    while m != 0 {
                        let b = w * 64 + m.trailing_zeros() as usize;
                        m &= m - 1;
                        walked += walk(&mut bits, &pairs, &columns[starts[b]..starts[b + 1]]);
                    }
                }
            }
        }
        poll.poll(walked * pairs.len() as u64)?;
    }
    poll.flush()?;
    // The products of the cells marked, and of every cell.
    let (f_c, g_c) = (f.level(c.idx()), g.level(c.idx()));
    let mut g_len = Vec::new();
    lim.reserve(&mut g_len, gw_c)?;
    for b in 0..gw_c {
        g_len.push(g_c.pairs_read(b, &mut scratch).len() as u64);
    }
    let cells: u64 = bits.iter().map(|w| u64::from(w.count_ones())).sum();
    let mut products = 0u64;
    for a in 0..fw_c {
        let row = &bits[a * words_c..(a + 1) * words_c];
        if row.iter().all(|&w| w == 0) {
            continue;
        }
        let fl = f_c.pairs_read(a, &mut scratch).len() as u64;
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
    let all = f_c.live_pairs() as u64 * g_c.live_pairs() as u64;
    let every = cells == (fw_c * gw_c) as u64;
    if every {
        bits = Vec::new();
    }
    Ok(Wanted { bits, products, all, every })
}

/// Marks the child cells of one wanted cell's products whose side cell is
/// live: `pairs` its row's f pairs, `column` its column's g pairs. Returns
/// the column's length.
#[inline(always)]
fn walk(bits: &mut [u64], pairs: &[(usize, Option<&[u32]>)], column: &[(u32, u32)]) -> u64 {
    for &(at, row) in pairs {
        match row {
            None => {
                for &(_, qc) in column {
                    bits[at + qc as usize / 64] |= 1u64 << (qc % 64);
                }
            }
            Some(cells) => {
                for &(qs, qc) in column {
                    if cells.get(qs as usize).is_none_or(|&n| n != NO_PRODUCT) {
                        bits[at + qc as usize / 64] |= 1u64 << (qc % 64);
                    }
                }
            }
        }
    }
    column.len() as u64
}
