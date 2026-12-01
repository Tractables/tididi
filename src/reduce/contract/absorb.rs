//! Absorption across a subset context at a count level.
//!
//! At a level whose nodes are sums of their pairs, write C(v) for the
//! context of child node v: the (parent node, sibling, coefficient) of each
//! parent pair naming it. Where C(v) is a strict subset of C(u), each parent
//! node holding v beside sibling s with coefficient c holds u there too, and
//! c·s·v + c·s·u = c·s·(v+u): v becomes v+u and u loses its pairs at the keys
//! of C(v). The parent loses |C(v)| pairs and v gains at most pairs(u).
//!
//! The rule runs after a parent's twin fixpoint, one pass a side, on every
//! diagram of a counted home without weights. An
//! absorb is taken where |C(v)| >= [`MIN_CONTEXT`] and pairs(u) <=
//! min([`MAX_ABSORBED_PAIRS`], |C(v)|): a large absorbed node is a copy a
//! later operand multiplies. A side is searched only where the parent level
//! holds [`MIN_DENSITY`] pairs or more a node of the child level: on a
//! sparser parent the absorbs are few and those taken make later diagrams
//! larger. Nor is a side searched whose parent level holds over
//! [`MAX_PARENT_PAIRS`] live pairs. A pass is written only where the parent pairs
//! it drops, less [`COPY_WEIGHT_PCT`] percent of the pairs it may copy, are
//! [`YIELD_PER_MILLE`] per mille or more of the parent pairs it read: each
//! pass written costs a twin fixpoint over the parent. A parent level of one
//! node has its own bars ([`LONE_MIN_DENSITY`], [`LONE_SHARE_PER_MILLE`],
//! [`LONE_MAX_COPY_PCT`] and its exception for light passes).
//! On a large parent
//! level the whole search follows a search over a sample of its groups
//! ([`Sample`]), and the side is refused where the sample drops too little
//! or its plan, scaled to the side, would not be written.
//! A (parent level, side) whose pass is not written, or that a sample
//! refused, is skipped 1, 3, 7, ... times after, up to `2^`[`MAX_BACKOFF`]`
//! - 1`.
//!
//! The search goes by groups, a group being the pairs of one parent node
//! beside one sibling: C(v) is a subset of C(u) exactly when u has a member
//! with v's coefficient in each group v is in. A node with a pair alone in
//! its group absorbs nothing, so the read stops once every child node has
//! one.

use crate::diagram::{ChildPair, CountColumn, PairCount, Tdd, TddLevel, collect_pairs};
use crate::limits::{Limits, OperationError};
use crate::vtree::VtreeIdx;

/// The fewest context entries of an absorbing node.
const MIN_CONTEXT: u32 = 4;
/// The most pairs of an absorbed node.
const MAX_ABSORBED_PAIRS: u32 = 16;
/// The doublings of the skips after passes not written: up to `2^6 - 1`
/// skips.
const MAX_BACKOFF: u8 = 6;
/// The fewest parent pairs a child node of a side searched.
const MIN_DENSITY: u64 = 24;
/// The most live pairs of a parent level searched. A search costs 300 to 450
/// instructions a parent pair read and a pass written about as much again a
/// pair dropped, whatever the yield: at 10^8 parent pairs a call takes tens
/// of seconds, and the passes written there saved less than that. The
/// largest parent level measured where a written pass paid held 2.7 million
/// pairs.
const MAX_PARENT_PAIRS: u64 = 1 << 22;
/// [`MIN_DENSITY`] where the parent level has one node.
const LONE_MIN_DENSITY: u64 = 10;
/// Where the parent level has one node, the least share of the diagram's
/// live pairs it holds for a pass to be written, per mille. A pass at a
/// small root leaves child nodes equal in content but not in context, which
/// the twin fixpoint, keyed on contexts, does not merge, and every later
/// operand multiplies them.
const LONE_SHARE_PER_MILLE: u64 = 10;
/// Where the parent level has one node, the most pairs a pass may copy, in
/// percent of the child level's live pairs. A root pass copying more leaves
/// child nodes many times the size of those it absorbed, and the diagrams
/// built on it carry them. The paying passes seen copy up to 2.42 times,
/// the losing ones from 2.57 times: the bar sits between. Those losing
/// passes copy a fifth or more of the pairs they drop; a light pass is not
/// held to the bar ([`LONE_LIGHT_COPY_PER_MILLE`]).
const LONE_MAX_COPY_PCT: u64 = 250;
/// Where the parent level has one node, a pass copying over
/// [`LONE_MAX_COPY_PCT`] is still written where it copies at most this share
/// of the parent pairs it drops, per mille, and at most
/// [`LONE_LIGHT_DIAGRAM_PER_MILLE`] of the diagram's live pairs. Root passes
/// that drop half the root for copies of a few percent of the drops pay
/// though they copy 3 to 10 times a child level of nodes of about one pair.
const LONE_LIGHT_COPY_PER_MILLE: u64 = 100;
/// The diagram share of [`LONE_LIGHT_COPY_PER_MILLE`]. A light root pass
/// seen copying 1.6 % of the diagram left fewer pairs in more nodes, and
/// the reductions after it cost more; those that paid copied under 0.9 %.
const LONE_LIGHT_DIAGRAM_PER_MILLE: u64 = 10;
/// The least yield of a pass written, per mille of the parent pairs read.
const YIELD_PER_MILLE: u64 = 200;
/// The weight of a pair an absorb may copy against a parent pair it drops,
/// in percent.
const COPY_WEIGHT_PCT: u64 = 200;
/// What a side must offer to be searched and a pass to be written.
#[derive(Clone, Copy, Debug)]
struct Gate {
    min_density: u64,
    max_parent_pairs: u64,
    lone_min_density: u64,
    lone_share_per_mille: u64,
    lone_max_copy_pct: u64,
    lone_light_copy_per_mille: u64,
    lone_light_diagram_per_mille: u64,
    yield_per_mille: u64,
    copy_weight_pct: u64,
}

const GATE: Gate = Gate {
    min_density: MIN_DENSITY,
    max_parent_pairs: MAX_PARENT_PAIRS,
    lone_min_density: LONE_MIN_DENSITY,
    lone_share_per_mille: LONE_SHARE_PER_MILLE,
    lone_max_copy_pct: LONE_MAX_COPY_PCT,
    lone_light_copy_per_mille: LONE_LIGHT_COPY_PER_MILLE,
    lone_light_diagram_per_mille: LONE_LIGHT_DIAGRAM_PER_MILLE,
    yield_per_mille: YIELD_PER_MILLE,
    copy_weight_pct: COPY_WEIGHT_PCT,
};

impl Gate {
    /// [`GATE`], or the gate a test set on this thread.
    fn current() -> Gate {
        #[cfg(test)]
        if let Some(gate) = tests::forced_gate() {
            return gate;
        }
        GATE
    }

    /// Whether a side whose parent level holds `parent_pairs` live pairs in
    /// `parent_nodes` nodes and whose child level holds `child_nodes` nodes
    /// is searched.
    fn searches(self, parent_pairs: u64, parent_nodes: usize, child_nodes: usize) -> bool {
        let density = if parent_nodes == 1 { self.lone_min_density } else { self.min_density };
        parent_pairs >= density * child_nodes as u64 && parent_pairs <= self.max_parent_pairs
    }

    /// Whether a parent level of one node holding `parent_pairs` live pairs
    /// in a diagram of `diagram_pairs` may have a pass written.
    fn lone_holds_share(self, parent_pairs: u64, diagram_pairs: u64) -> bool {
        parent_pairs * 1000 >= self.lone_share_per_mille * diagram_pairs
    }

    /// Whether a pass at a parent level of one node that may copy `copied`
    /// pairs into a child level of `child_pairs` live pairs is written.
    fn lone_copy_fits(self, copied: u64, child_pairs: u64) -> bool {
        copied * 100 <= self.lone_max_copy_pct.saturating_mul(child_pairs)
    }

    /// Whether a pass at a parent level of one node that may copy `copied`
    /// pairs and drops `dropped` copies at most its share of the drops, and
    /// at most its share of the diagram's `diagram_pairs` live pairs.
    fn lone_light(self, copied: u64, dropped: u64, diagram_pairs: u64) -> [bool; 2] {
        [
            copied * 1000 <= self.lone_light_copy_per_mille.saturating_mul(dropped),
            copied * 1000 <= self.lone_light_diagram_per_mille.saturating_mul(diagram_pairs),
        ]
    }

    /// Whether a pass that drops `dropped` parent pairs and may copy
    /// `copied` pairs, after reading `read` parent pairs, is written.
    fn pays(self, dropped: u64, copied: u64, read: u64) -> bool {
        let net = (dropped * 100).saturating_sub(copied * self.copy_weight_pct);
        net * 10 >= self.yield_per_mille * read
    }
}

/// The fewest context entries of an absorbing node in a sample.
const SAMPLE_MIN_CONTEXT: u32 = 2;

/// Where a side's whole search is preceded by a search over a sample of one
/// parent pair in `2^k`, and how much that sample must drop. The sample keeps
/// one parent node in `2^kn` and, in a node kept, the groups of one sibling
/// in `2^kg`, `kn + kg = k`, so each group is whole in it or absent. A subset
/// context on the level is one on any subset of its groups, so every absorb
/// of the whole plan whose absorbed node keeps two entries is in the sample,
/// and the sample drops at least the whole plan's share of the pairs it
/// reads. The side is refused also where the sample's plan, its drops and
/// pairs read scaled by `2^k` and its copies counted once, fails the write
/// test: that is an estimate, not a bound, as an absorb's copies do not
/// scale with its context and may fall either side of the whole plan's.
#[derive(Clone, Copy, Debug)]
struct Sample {
    /// The fewest live parent pairs of a side sampled.
    min_pairs: u64,
    /// The fewest parent pairs a child node a sample reads, and pairs in
    /// all, `2^min_read_log2`.
    pairs_per_child: u64,
    min_read_log2: u32,
    /// The fewest parent nodes a sample reads; the rest of `k` is a group
    /// sample.
    min_nodes: u64,
    min_shift: u32,
    max_shift: u32,
    /// Below this yield, per mille of the pairs the sample read and with
    /// copies not counted, the side is refused. Set above the write bar
    /// [`YIELD_PER_MILLE`]: the sample's yield bounds the plan's from above,
    /// yet at a bar of 150 the sides whose sample yielded 150 to 200 paid a
    /// whole search for a pass that was never written.
    refuse_per_mille: u64,
}

const SAMPLE: Sample = Sample {
    min_pairs: 1 << 16,
    pairs_per_child: 8,
    min_read_log2: 14,
    min_nodes: 64,
    min_shift: 2,
    max_shift: 4,
    refuse_per_mille: 250,
};

impl Sample {
    /// [`SAMPLE`], or the sample a test set on this thread.
    fn current() -> Sample {
        #[cfg(test)]
        if let Some(sample) = tests::forced_sample() {
            return sample;
        }
        SAMPLE
    }

    /// The `(kn, kg)` of a side's sample, `None` where the whole search runs
    /// alone.
    fn shift(self, parent_pairs: u64, parent_nodes: usize, child_nodes: usize) -> Option<(u32, u32)> {
        if parent_pairs < self.min_pairs {
            return None;
        }
        let per_child = parent_pairs / (self.pairs_per_child * child_nodes.max(1) as u64);
        let over = parent_pairs >> self.min_read_log2;
        if per_child == 0 || over == 0 {
            return None;
        }
        let k = self.max_shift.min(per_child.ilog2()).min(over.ilog2());
        if k < self.min_shift {
            return None;
        }
        let kn = k.min((parent_nodes as u64 / self.min_nodes).checked_ilog2().unwrap_or(0));
        Some((kn, k - kn))
    }

    /// Whether a sample that drops `dropped` parent pairs of the `read` it
    /// read refuses its side.
    fn refuses(self, dropped: u64, read: u64) -> bool {
        dropped * 1000 < self.refuse_per_mille * read
    }
}

/// Whether the hashed selection of a sample of one in `2^shift` keeps
/// parent node `i`.
fn sampled(i: usize, shift: u32) -> bool {
    shift == 0 || (i as u32).wrapping_mul(0x9E37_79B1) >> (32 - shift) == 0
}

/// Whether the hashed selection of a group sample of one in `2^shift` keeps
/// the groups of sibling `sg`. The multiplier differs from [`sampled`]'s, so
/// that the two selections are independent where node and sibling indices
/// coincide.
#[inline(always)]
fn sampled_sibling(sg: u32, shift: u32) -> bool {
    shift == 0 || sg.wrapping_mul(0x85EB_CA6B) >> (32 - shift) == 0
}

/// The plan's work a call, in member reads per parent pair read; a call
/// that spends it keeps the absorbs planned so far.
const WORK_BUDGET: u64 = 24;

const REPEATS: u8 = 2;
const ABSORBER: u8 = 4;
const TARGET: u8 = 8;
const ABSORBING: u8 = 16;
/// Absorbed in this pass, so some of its members are dead.
const DIED: u8 = 32;

/// In a child node's live count while the parent is read: one of its pairs
/// is alone in its group, so its context is in no other node's.
const LONE: u32 = 1 << 31;
const NONE: u32 = u32::MAX;

/// A parent pair of a parent node of two pairs or more.
#[derive(Clone, Copy, Default)]
struct Record {
    node: u32,
    group: u32,
    pos: u32,
    coef: PairCount,
}

/// A group of two pairs or more: `start..start + len` are its members, the
/// targets among its pairs, of which `live` are not yet absorbed.
#[derive(Clone, Copy, Default)]
struct Group {
    parent: u32,
    start: u32,
    len: u32,
    live: u32,
    /// The last absorbing node that met it, to find a context entry twice.
    seen: u32,
    indexed: bool,
}

/// The rule's buffers.
#[derive(Default)]
pub(crate) struct AbsorbScratch {
    /// Per child node: its pairs, set for targets only; its live context
    /// entries; its flags; where its entries
    /// start.
    small: Vec<u8>,
    live: Vec<u32>,
    flags: Vec<u8>,
    start: Vec<u32>,
    /// Per sibling (`extra` past the sibling level's slots): the parent node
    /// being read, plus one, high, and the group of the sibling there, low.
    sib: Vec<u64>,
    extra: rustc_hash::FxHashMap<u32, u64>,
    records: Vec<Record>,
    /// A parent node's coefficients where they cross a chunk of the column.
    run: Vec<PairCount>,
    /// Per group, its pairs and its parent node, while the parent is read.
    gsize: Vec<u32>,
    gparent: Vec<u32>,
    groups: Vec<Group>,
    /// Per group, its members (node, record), the node `NONE` once
    /// absorbed; per absorbing node, its entries (group, own member,
    /// record), the member `NONE` where it is not a target.
    members: Vec<(u32, u32)>,
    entries: Vec<(u32, u32, u32)>,
    order: Vec<(u32, u32)>,
    cursor: Vec<u32>,
    /// Per child node: a token of the absorbing node being planned, `tok`
    /// for a candidate, `tok + 1` for a node met with another coefficient.
    mark: Vec<u32>,
    candidates: Vec<u32>,
    /// Open addressing over the members of large groups, keyed by (group,
    /// node): a member's index plus one.
    table: Vec<u32>,
    nr: usize,
    ng: usize,
    /// The child nodes without a lone pair so far.
    open: usize,
    /// The parent pairs the last search read.
    read: u64,
    /// The pass's absorbs `(v, u)` and the parent pairs it drops, `(parent
    /// node, position)`.
    plan: Vec<(u32, u32)>,
    drops: Vec<(u32, u32)>,
    /// The new pairs of each absorbing node, written after all are read.
    pairs: Vec<(ChildPair, PairCount)>,
    written: Vec<(u32, u32, u32)>,
    collect: Vec<u32>,
    positions: Vec<u32>,
    /// Per vtree node: a summed-out level lies below its children.
    sums: Vec<bool>,
}

impl crate::execution::pool::Buffers for AbsorbScratch {
    fn buffers(&mut self, visit: &mut dyn FnMut(&mut dyn crate::execution::pool::Scratch)) {
        visit(&mut self.small);
        visit(&mut self.live);
        visit(&mut self.flags);
        visit(&mut self.start);
        visit(&mut self.sib);
        visit(&mut self.records);
        visit(&mut self.run);
        visit(&mut self.gsize);
        visit(&mut self.gparent);
        visit(&mut self.groups);
        visit(&mut self.members);
        visit(&mut self.entries);
        visit(&mut self.order);
        visit(&mut self.cursor);
        visit(&mut self.mark);
        visit(&mut self.table);
        visit(&mut self.pairs);
    }
}

/// Starts a sweep that absorbs: which vtree nodes are count levels
/// ([`Tdd::count_levels`]), and room in `backoff` for each (vtree node,
/// side).
pub(super) fn start_sweep(
    lim: &Limits,
    tdd: &Tdd,
    s: &mut AbsorbScratch,
    backoff: &mut Vec<[u8; 2]>,
) -> Result<(), OperationError> {
    let n = tdd.vtree.num_nodes();
    s.sums.clear();
    lim.try_resize(&mut s.sums, n, false)?;
    if backoff.len() < 2 * n {
        lim.try_resize(backoff, 2 * n, [0, 0])?;
    }
    for t in tdd.count_levels(lim)? {
        s.sums[t.idx()] = true;
    }
    Ok(())
}

/// Whether the rule may rewrite `child` under `parent`: both levels stored,
/// `child` a count level, no region among them, and `child` not the
/// output's level.
fn rewritable(tdd: &Tdd, s: &AbsorbScratch, parent: VtreeIdx, child: VtreeIdx) -> bool {
    let vt = &tdd.vtree;
    if !s.sums.get(child.idx()).copied().unwrap_or(false) || tdd.output.vtree == child {
        return false;
    }
    if tdd.levels[parent.idx()].implicit().is_some() || tdd.levels[child.idx()].implicit().is_some() {
        return false;
    }
    let (l, r) = vt.children(child);
    let (pl, pr) = vt.children(parent);
    ![parent, child, l, r, pl, pr].iter().any(|&c| vt.node(c).is_region())
}

/// One pass of absorbs at each side of `parent` that allows them, written
/// where it pays. Says which children changed.
pub(super) fn absorb_at(
    lim: &Limits,
    tdd: &mut Tdd,
    parent: VtreeIdx,
    s: &mut AbsorbScratch,
    backoff: &mut [[u8; 2]],
) -> Result<(bool, bool), OperationError> {
    if tdd.levels[parent.idx()].is_marginal() {
        return Ok((false, false));
    }
    let (left, right) = tdd.vtree.children(parent);
    let mut fired = [false; 2];
    let (gate, sample) = (Gate::current(), Sample::current());
    let mut parent_pairs = None;
    for (i, child) in [left, right].into_iter().enumerate() {
        if !rewritable(tdd, s, parent, child) {
            continue;
        }
        let pairs = *parent_pairs.get_or_insert_with(|| tdd.levels[parent.idx()].live_pairs() as u64);
        let parent_nodes = tdd.levels[parent.idx()].nodes().len();
        if !gate.searches(pairs, parent_nodes, tdd.levels[child.idx()].nodes().len()) {
            stats::add(stats::SPARSE, 1);
            #[cfg(test)]
            tests::note_sparse();
            continue;
        }
        let slot = 2 * parent.idx() + i;
        let b = &mut backoff[slot];
        if b[1] > 0 {
            b[1] -= 1;
            stats::add(stats::SKIPS, 1);
            continue;
        }
        let shift = sample.shift(pairs, parent_nodes, tdd.levels[child.idx()].nodes().len());
        let refused = match shift {
            None => false,
            Some((kn, kg)) => {
                let found =
                    stats::timed(stats::SEARCH_INS, || search_side(lim, tdd, parent, child, i == 0, (kn, kg), s))?;
                let (dropped, k) = (s.drops.len() as u64, kn + kg);
                let thin = !found || sample.refuses(dropped, s.read);
                let refused = thin || !gate.pays(dropped << k, planned_copies(s), s.read << k);
                stats::add(stats::SAMPLED, 1);
                stats::add(stats::REFUSED, u64::from(refused));
                #[cfg(test)]
                tests::note_sample(if !refused { 1 } else if thin { 0 } else { 3 });
                refused
            }
        };
        let found =
            !refused && stats::timed(stats::SEARCH_INS, || search_side(lim, tdd, parent, child, i == 0, (0, 0), s))?;
        if found && (cfg!(debug_assertions) || stats::check()) {
            check_plan(tdd, parent, i == 0, s);
        }
        // Last: the diagram's pairs are a walk over the levels.
        let copied = planned_copies(s);
        let taken = found
            && pays(gate, s, copied)
            && (parent_nodes != 1
                || lone_holds_share(gate, pairs, tdd.levels.pair_count() as u64)
                    && lone_copy_fits(gate, tdd, child, copied, s.drops.len() as u64));
        let b = &mut backoff[slot];
        if !taken {
            b[0] = (b[0] + 1).min(MAX_BACKOFF);
            b[1] = (1u8 << b[0]) - 1;
            continue;
        }
        *b = [0, 0];
        stats::timed(stats::WRITE_INS, || write_side(lim, tdd, parent, child, s))?;
        #[cfg(test)]
        if shift.is_some() {
            tests::note_sample(2);
        }
        fired[i] = true;
    }
    Ok((fired[0], fired[1]))
}

/// The pairs the planned absorbs may copy: each absorbed node's.
fn planned_copies(s: &AbsorbScratch) -> u64 {
    s.plan.iter().map(|&(_, u)| u64::from(s.small[u as usize])).sum()
}

/// [`Gate::lone_holds_share`], counted as a pass gated where it fails.
fn lone_holds_share(gate: Gate, parent_pairs: u64, diagram_pairs: u64) -> bool {
    let holds = gate.lone_holds_share(parent_pairs, diagram_pairs);
    if !holds {
        stats::add(stats::GATED, 1);
        #[cfg(test)]
        tests::note_thin();
    }
    holds
}

/// [`Gate::lone_copy_fits`], or [`Gate::lone_light`] where it fails,
/// counted as a pass gated where both fail.
fn lone_copy_fits(gate: Gate, tdd: &Tdd, child: VtreeIdx, copied: u64, dropped: u64) -> bool {
    if gate.lone_copy_fits(copied, tdd.levels[child.idx()].live_pairs() as u64) {
        return true;
    }
    let light = gate.lone_light(copied, dropped, tdd.levels.pair_count() as u64);
    stats::add(stats::LIGHT, u64::from(light == [true, true]));
    stats::add(stats::LIGHT_WIDE, u64::from(light == [true, false]));
    let fits = light == [true, true];
    if !fits {
        stats::add(stats::GATED, 1);
        #[cfg(test)]
        tests::note_wide();
    }
    fits
}

/// Whether the planned pass drops enough parent pairs for what it read and
/// the `copied` pairs it may copy.
fn pays(gate: Gate, s: &AbsorbScratch, copied: u64) -> bool {
    let pays = gate.pays(s.drops.len() as u64, copied, s.read);
    if !pays {
        stats::add(stats::GATED, 1);
    }
    pays
}

/// Reads the contexts of `child` under `parent`, from the sample
/// [`Sample::shift`] gave as `(kn, kg)` where it is not `(0, 0)`, and plans one pass of absorbs into `s.plan`
/// and `s.drops`. Says whether any was planned.
fn search_side(
    lim: &Limits,
    tdd: &Tdd,
    parent: VtreeIdx,
    child: VtreeIdx,
    left: bool,
    (kn, kg): (u32, u32),
    s: &mut AbsorbScratch,
) -> Result<bool, OperationError> {
    let shift = kn + kg;
    let cl = &tdd.levels[child.idx()];
    let pl = &tdd.levels[parent.idx()];
    let n = cl.nodes().len();
    s.plan.clear();
    s.drops.clear();
    stats::add(stats::CALLS, 1);
    let clock = stats::clock();
    if !(0..n).any(|k| cl.pair_count_at(k) as u32 <= MAX_ABSORBED_PAIRS) {
        return Ok(false);
    }
    let (l, r) = tdd.vtree.children(parent);
    let siblings = tdd.reference_slot_count(if left { r } else { l });
    start_read(lim, s, n, siblings, pl.arena_len() >> shift)?;
    let column = pl.pair_counts_column().filter(|c| !c.is_trivial());
    let read =
        if left { read_level::<true>(lim, s, pl, column, kn, kg) } else { read_level::<false>(lim, s, pl, column, kn, kg) };
    match read {
        Ok(()) => {}
        Err(Stop::Closed) => return Ok(false),
        Err(Stop::Failed(e)) => return Err(e),
    }
    plan(lim, s, column.is_some(), shift, clock, |k| cl.pair_count_at(k))
}

/// Clears the buffers of a read: `n` child nodes, siblings below `siblings`
/// in the dense table, room for `pairs` records.
fn start_read(lim: &Limits, s: &mut AbsorbScratch, n: usize, siblings: usize, pairs: usize) -> Result<(), OperationError> {
    s.live.clear();
    lim.try_resize(&mut s.live, n, 0)?;
    s.sib.clear();
    lim.try_resize(&mut s.sib, siblings, 0)?;
    s.extra.clear();
    lim.try_resize(&mut s.records, pairs, Record::default())?;
    lim.try_resize(&mut s.gsize, pairs, 0)?;
    lim.try_resize(&mut s.gparent, pairs, 0)?;
    (s.nr, s.ng, s.open, s.read) = (0, 0, n, 0);
    Ok(())
}

/// Why a read of the parent level ended early.
enum Stop {
    /// Every child node has a lone pair, so none absorbs.
    Closed,
    Failed(OperationError),
}

fn read_level<const LEFT: bool>(
    lim: &Limits,
    s: &mut AbsorbScratch,
    pl: &TddLevel,
    column: Option<&CountColumn>,
    kn: u32,
    kg: u32,
) -> Result<(), Stop> {
    let mut visit = |i, pairs: &[ChildPair], at: Option<usize>| {
        if kg == 0 {
            read_node::<LEFT, false>(lim, s, i, pairs, column.zip(at), 0)
        } else {
            read_node::<LEFT, true>(lim, s, i, pairs, column.zip(at), kg)
        }
        .map_err(Stop::Failed)?;
        if s.open == 0 { Err(Stop::Closed) } else { Ok(()) }
    };
    let read = if kn == 0 {
        pl.try_for_each_stored_node(visit)
    } else {
        (0..pl.nodes().len())
            .filter(|&i| sampled(i, kn))
            .filter_map(|i| pl.stored_counted_of(i).map(|(pairs, at)| (i, pairs, at)))
            .try_for_each(|(i, pairs, at)| visit(i, pairs, at))
    };
    stats::add(stats::SCANNED, s.read);
    read
}

/// Reads parent node `i`: its pairs' groups, records and the live counts of
/// the child nodes they name (the child on the left where `LEFT`), with
/// their coefficients from `coefs` (column, first slot) where given; only the
/// pairs whose sibling a group sample of one in `2^kg` keeps where `GROUPS`.
#[inline(always)]
fn read_node<const LEFT: bool, const GROUPS: bool>(
    lim: &Limits,
    s: &mut AbsorbScratch,
    i: usize,
    pairs: &[ChildPair],
    coefs: Option<(&CountColumn, usize)>,
    kg: u32,
) -> Result<(), OperationError> {
    let side = |p: &ChildPair| if LEFT { (p.left.0, p.right.0) } else { (p.right.0, p.left.0) };
    let kept = |p: &&ChildPair| !GROUPS || sampled_sibling(side(p).1, kg);
    let k = if GROUPS { pairs.iter().filter(kept).count() } else { pairs.len() };
    s.read += k as u64;
    if k < 2 {
        for p in pairs.iter().filter(kept) {
            let t = side(p).0 as usize;
            s.open -= usize::from(s.live[t] & LONE == 0);
            s.live[t] = (s.live[t] + 1) | LONE;
        }
        return Ok(());
    }
    let (nr, ng) = (s.nr, s.ng);
    if s.records.len() < nr + k {
        let to = (nr + k).max(2 * s.records.len());
        lim.try_resize(&mut s.records, to, Record::default())?;
    }
    if s.gsize.len() < ng + k {
        let to = (ng + k).max(2 * s.gsize.len());
        lim.try_resize(&mut s.gsize, to, 0)?;
        lim.try_resize(&mut s.gparent, to, 0)?;
    }
    let AbsorbScratch { live, sib, extra, records, gsize, gparent, run, open, .. } = s;
    let (live, sib): (&mut [u32], &mut [u64]) = (live, sib);
    let coefs = match coefs {
        Some((column, at)) => column.run_of(at, pairs.len(), run),
        None => &[][..],
    };
    let records = &mut records[nr..nr + k];
    // This node's groups are `ng..ng + m`, a sibling's cell holding its
    // group's offset there.
    let (gsize, gparent) = (&mut gsize[ng..ng + k], &mut gparent[ng..ng + k]);
    let stamp = (i as u64 + 1) << 32;
    let mut m = 0;
    for (r, (pos, p)) in records.iter_mut().zip(pairs.iter().enumerate().filter(|(_, p)| kept(p))) {
        let (t, sg) = side(p);
        let cell = match sib.get_mut(sg as usize) {
            Some(cell) => cell,
            None => extra.entry(sg).or_insert(0),
        };
        let g = if *cell & !0xFFFF_FFFF == stamp {
            let g = *cell as u32 as usize;
            gsize[g] += 1;
            g
        } else {
            *cell = stamp | m as u64;
            gsize[m] = 1;
            gparent[m] = i as u32;
            m += 1;
            m - 1
        };
        live[t as usize] += 1;
        let coef = coefs.get(pos).copied().unwrap_or(1);
        *r = Record { node: t, group: (ng + g) as u32, pos: pos as u32, coef };
    }
    for r in records.iter() {
        if gsize[r.group as usize - ng] < 2 {
            let l = &mut live[r.node as usize];
            *open -= usize::from(*l & LONE == 0);
            *l |= LONE;
        }
    }
    s.nr += k;
    s.ng += m;
    Ok(())
}

/// Plans one pass over the groups read: absorbing nodes in increasing number
/// of live entries; a node's candidates are the targets in its group of
/// fewest live members, and each of its other groups keeps those that hold
/// a member there with its coefficient.
/// `pairs(k)` is child node k's pair count, asked of the nodes with more than
/// the least context live entries. A read of one parent node in `2^shift`
/// plans with [`SAMPLE_MIN_CONTEXT`] and lets an absorbed node hold up to
/// `2^shift` pairs an entry of its absorber.
fn plan(
    lim: &Limits,
    s: &mut AbsorbScratch,
    coefs: bool,
    shift: u32,
    clock: u64,
    pairs: impl Fn(usize) -> usize,
) -> Result<bool, OperationError> {
    let n = s.live.len();
    let (nr, ng) = (s.nr, s.ng);
    s.flags.clear();
    lim.try_resize(&mut s.flags, n, 0)?;
    s.start.clear();
    lim.try_resize(&mut s.start, n + 1, 0)?;
    lim.try_resize(&mut s.small, n, u8::MAX)?;
    s.order.clear();
    lim.reserve(&mut s.order, n)?;
    let mut total = 0u32;
    let mut targets = false;
    let least = if shift == 0 { MIN_CONTEXT } else { SAMPLE_MIN_CONTEXT };
    for k in 0..n {
        s.start[k] = total;
        let lone = s.live[k] & LONE != 0;
        let l = s.live[k] & !LONE;
        s.live[k] = l;
        if l >= least && !lone {
            s.flags[k] |= ABSORBING;
            total += l;
            s.order.push((l, k as u32));
        }
        if l > least {
            let p = pairs(k);
            if p as u32 <= MAX_ABSORBED_PAIRS {
                s.small[k] = p as u8;
                s.flags[k] |= TARGET;
                targets = true;
            }
        }
    }
    s.start[n] = total;
    let clock = {
        let c = stats::clock();
        stats::add(stats::HEAD_INS, c.wrapping_sub(clock));
        c
    };
    if !targets || s.order.is_empty() {
        return Ok(false);
    }
    if s.groups.len() < ng {
        lim.try_resize(&mut s.groups, ng, Group::default())?;
    }
    let mut members = 0u32;
    for (g, (&size, &parent)) in s.groups[..ng].iter_mut().zip(s.gsize.iter().zip(&s.gparent)) {
        if size >= 2 {
            *g = Group { parent, start: members, ..Group::default() };
            members += size;
        }
    }
    s.members.clear();
    lim.try_resize(&mut s.members, members as usize, (NONE, 0))?;
    s.entries.clear();
    lim.try_resize(&mut s.entries, total as usize, (0, 0, 0))?;
    s.cursor.clear();
    lim.reserve(&mut s.cursor, n)?;
    s.cursor.extend_from_slice(&s.start[..n]);
    {
        let AbsorbScratch { records, gsize, groups, members, entries, cursor, flags, .. } = s;
        let (gsize, groups, members) = (gsize.as_slice(), groups.as_mut_slice(), members.as_mut_slice());
        let (entries, cursor, flags) = (entries.as_mut_slice(), cursor.as_mut_slice(), flags.as_slice());
        for (ri, r) in records[..nr].iter().enumerate() {
            if gsize[r.group as usize] < 2 {
                continue;
            }
            let g = &mut groups[r.group as usize];
            let t = r.node as usize;
            let f = flags[t];
            let mut own = NONE;
            if f & TARGET != 0 {
                own = g.start + g.len;
                members[own as usize] = (r.node, ri as u32);
                g.len += 1;
                g.live += 1;
            }
            if f & ABSORBING != 0 {
                let c = &mut cursor[t];
                entries[*c as usize] = (r.group, own, ri as u32);
                *c += 1;
            }
        }
    }
    stats::add(stats::PLACE_INS, stats::clock().wrapping_sub(clock));
    let clock = stats::clock();
    s.order.sort_unstable();
    s.mark.clear();
    lim.try_resize(&mut s.mark, n, 0)?;
    let budget = WORK_BUDGET.saturating_mul(s.read);
    let planned = plan_absorbs(lim, s, coefs, members, budget, least, shift);
    stats::add(stats::PLAN_INS, stats::clock().wrapping_sub(clock));
    planned?;
    Ok(!s.plan.is_empty())
}

/// The plan's loop over the absorbing nodes, until `budget` work is spent:
/// a member read is one, a table insert two and a table lookup four.
fn plan_absorbs(
    lim: &Limits,
    s: &mut AbsorbScratch,
    coefs: bool,
    members: u32,
    budget: u64,
    least: u32,
    shift: u32,
) -> Result<(), OperationError> {
    let AbsorbScratch {
        small, live, flags, start, records, groups, members: mem, entries, order, mark, candidates: cands, table, plan, drops, ..
    } = s;
    let (small, live, flags, start) = (small.as_slice(), live.as_mut_slice(), flags.as_mut_slice(), start.as_slice());
    let (records, groups, mem) = (records.as_slice(), groups.as_mut_slice(), mem.as_mut_slice());
    let (entries, mark) = (entries.as_slice(), mark.as_mut_slice());
    let coefs = Coefs { records, on: coefs };
    let coef = |r: u32| coefs.of(r);
    let (mut bits, mut tok, mut vtok) = (0u32, 0u32, 0u32);
    let mut work = 0u64;
    for &(_, v) in order.iter() {
        if work > budget {
            stats::add(stats::STOPS, 1);
            break;
        }
        let v = v as usize;
        let ents = &entries[start[v] as usize..start[v + 1] as usize];
        vtok += 1;
        let died = flags[v] & DIED != 0;
        let (lv, seed, best, repeats) =
            if died { scan_entries::<true>(ents, groups, mem, vtok) } else { scan_entries::<false>(ents, groups, mem, vtok) };
        work += ents.len() as u64;
        if repeats || flags[v] & REPEATS != 0 || lv < least || best <= u32::from(ents[seed].1 != NONE) {
            continue;
        }
        stats::add(stats::LOOKUPS, 1);
        let cap = MAX_ABSORBED_PAIRS.min(lv.saturating_mul(1 << shift));
        let e = ents[seed];
        let g = groups[e.0 as usize];
        let cv = coef(e.2);
        tok += 2;
        cands.clear();
        let run = g.start as usize..(g.start + g.len) as usize;
        work += run.len() as u64;
        let seeds = Seeds { v: v as u32, cap, lv, tok, cv };
        let twice = seed_candidates(lim, &mem[run], seeds, Nodes { flags, small, live, mark }, coefs, cands)?;
        if twice {
            cands.retain(|&u| {
                if flags[u as usize] & REPEATS != 0 {
                    mark[u as usize] = 0;
                    return false;
                }
                true
            });
        }
        stats::add(stats::TRIES, cands.len() as u64);
        for (j, e) in ents.iter().enumerate() {
            if cands.is_empty() {
                break;
            }
            if j == seed || died && dead(mem, e) {
                continue;
            }
            let gi = e.0 as usize;
            let g = groups[gi];
            let cv = coef(e.2);
            let run = g.start as usize..(g.start + g.len) as usize;
            if run.len() <= 4 * cands.len() + 8 {
                work += run.len() as u64;
                tok += 2;
                match mark_run(&mem[run], mark, flags, tok, cv, coefs) {
                    0 => cands.clear(),
                    held if held == cands.len() => {}
                    _ => cands.retain(|&u| mark[u as usize] == tok),
                }
                continue;
            }
            if bits == 0 {
                bits = (2 * members as usize).next_power_of_two().trailing_zeros().max(4);
                table.clear();
                lim.try_resize(table, 1 << bits, 0)?;
            }
            let mask = (1usize << bits) - 1;
            if !g.indexed {
                groups[gi].indexed = true;
                work += 2 * run.len() as u64;
                index_group(table, bits, gi, run.clone(), mem, flags);
            }
            work += 4 * cands.len() as u64;
            cands.retain(|&u| {
                if flags[u as usize] & REPEATS != 0 {
                    mark[u as usize] = 0;
                    return false;
                }
                let mut h = slot(gi, u, bits);
                loop {
                    let x = table[h] as usize;
                    if x == 0 {
                        mark[u as usize] = 0;
                        return false;
                    }
                    if run.contains(&(x - 1)) && mem[x - 1].0 == u {
                        if coef(mem[x - 1].1) == cv {
                            return true;
                        }
                        mark[u as usize] = 0;
                        return false;
                    }
                    h = (h + 1) & mask;
                }
            });
        }
        if cands.is_empty() {
            continue;
        }
        // Every candidate left holds each live entry of `v`: its pair there
        // is dropped, and its member dies.
        for e in ents {
            if died && dead(mem, e) {
                continue;
            }
            let gi = e.0 as usize;
            let g = groups[gi];
            let run = g.start as usize..(g.start + g.len) as usize;
            if run.len() <= 4 * cands.len() + 8 || !g.indexed {
                work += run.len() as u64;
                groups[gi].live -= drop_run(lim, &mut mem[run], mark, tok, g.parent, records, drops)?;
                continue;
            }
            let mask = (1usize << bits) - 1;
            work += 4 * cands.len() as u64;
            for &u in cands.iter() {
                let mut h = slot(gi, u, bits);
                loop {
                    let x = table[h] as usize - 1;
                    if run.contains(&x) && mem[x].0 == u {
                        lim.try_push(drops, (g.parent, records[mem[x].1 as usize].pos))?;
                        mem[x].0 = NONE;
                        groups[gi].live -= 1;
                        break;
                    }
                    h = (h + 1) & mask;
                }
            }
        }
        for &u in cands.iter() {
            lim.try_push(plan, (v as u32, u))?;
            live[u as usize] -= lv;
            flags[u as usize] |= DIED;
        }
        tok += 2;
        flags[v] |= ABSORBER;
    }
    stats::add(stats::VISITS, work);
    Ok(())
}

/// Where a member's coefficient is read: the records where the parent level
/// has a column, else 1.
#[derive(Clone, Copy)]
struct Coefs<'a> {
    records: &'a [Record],
    on: bool,
}

impl Coefs<'_> {
    #[inline(always)]
    fn of(self, record: u32) -> PairCount {
        if self.on { self.records[record as usize].coef } else { 1 }
    }
}

/// Whether entry `e`'s own member has died: the node was absorbed there.
#[inline(always)]
fn dead(mem: &[(u32, u32)], e: &(u32, u32, u32)) -> bool {
    e.1 != NONE && mem[e.1 as usize].0 == NONE
}

/// An absorbing node's live entries (all of them unless `DIED`): their
/// number, the one whose group has fewest live members and that number, and
/// whether two lie in one group, found by stamping each group with `vtok`.
#[inline(never)]
fn scan_entries<const DIED: bool>(
    ents: &[(u32, u32, u32)],
    groups: &mut [Group],
    mem: &[(u32, u32)],
    vtok: u32,
) -> (u32, usize, u32, bool) {
    let (mut lv, mut seed, mut best, mut repeats) = (0u32, usize::MAX, u32::MAX, false);
    for (j, e) in ents.iter().enumerate() {
        if DIED && dead(mem, e) {
            continue;
        }
        let g = &mut groups[e.0 as usize];
        repeats |= g.seen == vtok;
        g.seen = vtok;
        lv += 1;
        if g.live < best {
            best = g.live;
            seed = j;
        }
    }
    (lv, seed, best, repeats)
}

/// The absorbing node `v` with `lv` live entries, and its seed entry's
/// coefficient `cv`; `tok` marks a candidate, `tok + 1` a node met with
/// another coefficient.
#[derive(Clone, Copy)]
struct Seeds {
    v: u32,
    cap: u32,
    lv: u32,
    tok: u32,
    cv: PairCount,
}

/// The per child node arrays the seed reads and marks.
struct Nodes<'a> {
    flags: &'a mut [u8],
    small: &'a [u8],
    live: &'a [u32],
    mark: &'a mut [u32],
}

/// Pushes to `cands` the members of the seed's group that may be absorbed
/// into `v`, marking them. Says whether a node was met twice (it is flagged
/// and stays in `cands`).
#[inline(never)]
fn seed_candidates(
    lim: &Limits,
    run: &[(u32, u32)],
    sd: Seeds,
    n: Nodes<'_>,
    coefs: Coefs<'_>,
    cands: &mut Vec<u32>,
) -> Result<bool, OperationError> {
    let Nodes { flags, small, live, mark } = n;
    let tok = sd.tok;
    let mut twice = false;
    for &(u, r) in run {
        if u == NONE || u == sd.v {
            continue;
        }
        let ui = u as usize;
        if flags[ui] & (ABSORBER | REPEATS) != 0 || u32::from(small[ui]) > sd.cap || live[ui] <= sd.lv {
            continue;
        }
        if mark[ui] == tok || mark[ui] == tok + 1 {
            flags[ui] |= REPEATS;
            twice = true;
            continue;
        }
        if coefs.of(r) != sd.cv {
            mark[ui] = tok + 1;
            continue;
        }
        mark[ui] = tok;
        lim.try_push(cands, u)?;
    }
    Ok(twice)
}

/// Reads a group whole: a candidate (marked `tok - 2`) with a member of
/// coefficient `cv` here is marked `tok`, one with another `tok + 1`, and a
/// node met twice is flagged and unmarked. Says how many nodes end marked
/// `tok`.
#[inline(never)]
fn mark_run(run: &[(u32, u32)], mark: &mut [u32], flags: &mut [u8], tok: u32, cv: PairCount, coefs: Coefs<'_>) -> usize {
    let mut held = 0usize;
    for &(u, r) in run {
        if u == NONE {
            continue;
        }
        let ui = u as usize;
        let x = mark[ui];
        if x == tok - 2 {
            let holds = coefs.of(r) == cv;
            mark[ui] = if holds { tok } else { tok + 1 };
            held += usize::from(holds);
        } else if x == tok || x == tok + 1 {
            held -= usize::from(x == tok);
            flags[ui] |= REPEATS;
            mark[ui] = 0;
        }
    }
    held
}

/// The first table slot of node `u` in group `g`, in a table of `2^bits`.
#[inline(always)]
fn slot(g: usize, u: u32, bits: u32) -> usize {
    ((((g as u64) << 32) | u64::from(u)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits)) as usize
}

/// Inserts the live members of group `gi` (`run` in `mem`) into the table,
/// flagging a node that has two members there. A repeated member is not
/// inserted: each copy would lengthen the probe chain of the next, k members
/// of one node costing k^2/2 probes, and a flagged node is never looked up.
#[inline(never)]
fn index_group(table: &mut [u32], bits: u32, gi: usize, run: std::ops::Range<usize>, mem: &[(u32, u32)], flags: &mut [u8]) {
    let mask = (1usize << bits) - 1;
    'members: for idx in run.clone() {
        let u = mem[idx].0;
        if u == NONE {
            continue;
        }
        let mut h = slot(gi, u, bits);
        while table[h] != 0 {
            let x = table[h] as usize - 1;
            if run.contains(&x) && mem[x].0 == u {
                flags[u as usize] |= REPEATS;
                continue 'members;
            }
            h = (h + 1) & mask;
        }
        table[h] = idx as u32 + 1;
    }
}

/// Drops the pairs of the members of a group marked `tok`, read whole, and
/// kills those members. Says how many.
#[inline(never)]
fn drop_run(
    lim: &Limits,
    run: &mut [(u32, u32)],
    mark: &[u32],
    tok: u32,
    parent: u32,
    records: &[Record],
    drops: &mut Vec<(u32, u32)>,
) -> Result<u32, OperationError> {
    let mut n = 0;
    for m in run {
        if m.0 != NONE && mark[m.0 as usize] == tok {
            lim.try_push(drops, (parent, records[m.1 as usize].pos))?;
            m.0 = NONE;
            n += 1;
        }
    }
    Ok(n)
}

/// Replays the plan in `s` against the contexts read afresh from the parent
/// level, and panics on an absorb the rule does not allow or a parent pair
/// dropped other than once a key.
fn check_plan(tdd: &Tdd, parent: VtreeIdx, left: bool, s: &AbsorbScratch) {
    use std::collections::{HashMap, HashSet};
    let pl = &tdd.levels[parent.idx()];
    let column = pl.pair_counts_column();
    let mut context: HashMap<u32, Vec<(u32, u32, u32, u32)>> = HashMap::new();
    let mut at_key: HashMap<(u32, u32, u32), Vec<(u32, u32)>> = HashMap::new();
    for i in 0..pl.nodes().len() {
        let Some((pairs, at)) = pl.stored_counted_of(i) else { continue };
        for (pos, p) in pairs.iter().enumerate() {
            let (t, sg) = if left { (p.left.0, p.right.0) } else { (p.right.0, p.left.0) };
            let c = column.zip(at).map_or(1, |(c, a)| c.get(a + pos));
            context.entry(t).or_default().push((i as u32, sg, c, pos as u32));
            at_key.entry((t, i as u32, sg)).or_default().push((c, pos as u32));
        }
    }
    let mut live: HashMap<u32, usize> = context.iter().map(|(&t, c)| (t, c.len())).collect();
    let drops: HashSet<(u32, u32)> = s.drops.iter().copied().collect();
    let mut dead: HashSet<(u32, u32)> = HashSet::new();
    let mut absorbers: HashSet<u32> = HashSet::new();
    let fault = |what: &str, v: u32, u: u32| panic!("absorb ({v}, {u}) at parent {}: {what}", parent.idx());
    for (a, &(v, u)) in s.plan.iter().enumerate() {
        let first = a == 0 || s.plan[a - 1].0 != v;
        if first && absorbers.contains(&v) {
            fault("an absorbing node planned twice", v, u);
        }
        let cv: Vec<_> = context[&v].iter().filter(|e| !dead.contains(&(e.0, e.3))).copied().collect();
        if first {
            let keys: HashSet<(u32, u32)> = cv.iter().map(|e| (e.0, e.1)).collect();
            if keys.len() != cv.len() {
                fault("the absorbing node's context repeats a key", v, u);
            }
            if cv.len() < MIN_CONTEXT as usize {
                fault("the absorbing node's context is too small", v, u);
            }
        }
        if absorbers.contains(&u) || live[&u] <= cv.len() || u32::from(s.small[u as usize]) > MAX_ABSORBED_PAIRS.min(cv.len() as u32) {
            fault("the absorbed node fails a gate", v, u);
        }
        for e in &cv {
            let hits: Vec<(u32, u32)> = at_key
                .get(&(u, e.0, e.1))
                .map(|h| h.iter().filter(|x| !dead.contains(&(e.0, x.1))).copied().collect())
                .unwrap_or_default();
            if hits.len() != 1 || hits[0].0 != e.2 || !drops.contains(&(e.0, hits[0].1)) {
                fault("the absorbed node does not hold a key once, or its pair there is not dropped", v, u);
            }
            dead.insert((e.0, hits[0].1));
            *live.get_mut(&u).unwrap() -= 1;
        }
        absorbers.insert(v);
    }
    if dead.len() != drops.len() {
        panic!("absorbs at parent {}: {} pairs dropped, {} planned", parent.idx(), drops.len(), dead.len());
    }
}

/// Writes the pass `s` planned: each absorbing node's pairs become its own
/// and those of the nodes it absorbs, as they were, collected where the
/// level has a column; the parent loses the planned pairs.
fn write_side(
    lim: &Limits,
    tdd: &mut Tdd,
    parent: VtreeIdx,
    child: VtreeIdx,
    s: &mut AbsorbScratch,
) -> Result<(), OperationError> {
    s.plan.sort_unstable();
    s.pairs.clear();
    s.written.clear();
    let collected = tdd.levels[child.idx()].pair_counts_column().is_some();
    #[cfg(test)]
    tests::note_written();
    let mut child_delta = 0isize;
    {
        let cl = &mut tdd.levels[child.idx()];
        let mut a = 0;
        while a < s.plan.len() {
            let v = s.plan[a].0;
            let mut b = a;
            let from = s.pairs.len();
            lim.reserve(&mut s.pairs, cl.pair_count_at(v as usize))?;
            s.pairs.extend(cl.counted_pairs_of_idx(v as usize));
            let own = s.pairs.len() - from;
            while b < s.plan.len() && s.plan[b].0 == v {
                let u = s.plan[b].1 as usize;
                lim.reserve(&mut s.pairs, cl.pair_count_at(u))?;
                s.pairs.extend(cl.counted_pairs_of_idx(u));
                b += 1;
            }
            if collected {
                let mut list = s.pairs.split_off(from);
                let column = cl.pairs.stored_counted_mut().1;
                collect_pairs(lim, &mut list, &mut s.collect, column)?;
                s.pairs.extend_from_slice(&list);
            }
            child_delta += (s.pairs.len() - from) as isize - own as isize;
            lim.try_push(&mut s.written, (v, from as u32, s.pairs.len() as u32))?;
            stats::add(stats::ABSORBS, (b - a) as u64);
            stats::add(stats::COPIES, (s.pairs.len() - from - own) as u64);
            a = b;
        }
    }
    let child_live = tdd.levels[child.idx()].known_live_pairs(false);
    let parent_live = tdd.levels[parent.idx()].known_live_pairs(false);
    let fused = collected && tdd.dirty.is_fused(child.0);
    tdd.levels.mark_changed(child);
    tdd.levels.mark_changed(parent);
    tdd.invalidate(child);
    if fused {
        tdd.dirty.keep_fused(child.0);
    }
    tdd.invalidate_shrunk(parent);
    let cl = &mut tdd.levels[child.idx()];
    for &(v, a, b) in &s.written {
        cl.append_counted_node(lim, v as usize, &s.pairs[a as usize..b as usize])?;
    }
    cl.compact_pairs_if_stale();
    if let Some(n) = child_live {
        cl.leave_live_pairs((n as isize + child_delta) as usize);
    }
    s.drops.sort_unstable();
    stats::add(stats::DROPPED, s.drops.len() as u64);
    let pl = &mut tdd.levels[parent.idx()];
    let mut a = 0;
    while a < s.drops.len() {
        let p = s.drops[a].0;
        s.positions.clear();
        while a < s.drops.len() && s.drops[a].0 == p {
            s.positions.push(s.drops[a].1);
            a += 1;
        }
        pl.drop_node_pairs_at(lim, p as usize, &s.positions)?;
    }
    pl.compact_pairs_if_stale();
    if let Some(n) = parent_live {
        pl.leave_live_pairs(n - s.drops.len());
    }
    Ok(())
}

/// The rule's counters, printed a line a sweep with the `absorb-stats`
/// feature.
#[cfg(feature = "absorb-stats")]
pub(super) mod stats {
    use std::cell::RefCell;
    use std::sync::OnceLock;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const SCANNED: usize = 1;
    pub(crate) const ABSORBS: usize = 2;
    pub(crate) const DROPPED: usize = 3;
    pub(crate) const COPIES: usize = 4;
    pub(crate) const SKIPS: usize = 5;
    pub(crate) const SEARCH_INS: usize = 6;
    pub(crate) const WRITE_INS: usize = 7;
    pub(crate) const REFIX_INS: usize = 8;
    pub(crate) const TWIN_INS: usize = 9;
    pub(crate) const PLAN_INS: usize = 10;
    pub(crate) const LOOKUPS: usize = 11;
    pub(crate) const TRIES: usize = 12;
    pub(crate) const HEAD_INS: usize = 13;
    pub(crate) const PLACE_INS: usize = 14;
    pub(crate) const GATED: usize = 15;
    pub(crate) const STOPS: usize = 16;
    pub(crate) const VISITS: usize = 17;
    pub(crate) const SPARSE: usize = 18;
    pub(crate) const SAMPLED: usize = 19;
    pub(crate) const REFUSED: usize = 20;
    pub(crate) const LIGHT: usize = 21;
    pub(crate) const LIGHT_WIDE: usize = 22;
    const NAMES: [&str; 23] = [
        "calls", "scanned", "absorbs", "dropped", "copies", "skips", "search", "write", "refix", "twin", "plan", "lookups", "tries",
        "head", "place", "gated", "stops", "visits", "sparse", "sampled", "refused", "light", "lightwide",
    ];

    thread_local! {
        static SWEEP: RefCell<(u64, [u64; 23])> = const { RefCell::new((0, [0; 23])) };
        static FD: RefCell<Option<std::fs::File>> = RefCell::new(open());
    }







    /// `TIDIDI_ABSORB_CHECK` set: replay every plan, as debug builds do.
    pub(crate) fn check() -> bool {
        static C: OnceLock<bool> = OnceLock::new();
        *C.get_or_init(|| std::env::var_os("TIDIDI_ABSORB_CHECK").is_some())
    }

    fn log() -> bool {
        static L: OnceLock<bool> = OnceLock::new();
        *L.get_or_init(|| std::env::var_os("TIDIDI_ABSORB_LOG").is_some())
    }

    pub(crate) fn add(at: usize, n: u64) {
        SWEEP.with(|s| {
            let mut s = s.borrow_mut();
            s.1[at] += n;
        });
    }

    fn open() -> Option<std::fs::File> {
        use std::os::fd::FromRawFd;
        std::env::var_os("TIDIDI_ABSORB_ICOUNT")?;
        // perf_event_attr, version 0: type 0 (hardware), size 64, config 1
        // (instructions), flags exclude_kernel | exclude_hv.
        let mut attr = [0u64; 8];
        attr[0] = 64u64 << 32;
        attr[1] = 1;
        attr[5] = (1 << 5) | (1 << 6);
        let fd: i64;
        // Safety: perf_event_open(&attr, 0, -1, -1, 0) reads 64 bytes of `attr`.
        unsafe {
            core::arch::asm!(
                "syscall",
                inlateout("rax") 298i64 => fd,
                in("rdi") attr.as_ptr(),
                in("rsi") 0i64,
                in("rdx") -1i64,
                in("r10") -1i64,
                in("r8") 0i64,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        // Safety: a fresh descriptor this thread owns.
        (fd >= 0).then(|| unsafe { std::fs::File::from_raw_fd(fd as i32) })
    }

    fn now() -> u64 {
        use std::io::Read;
        FD.with(|f| {
            let mut b = [0u8; 8];
            match f.borrow_mut().as_mut() {
                Some(f) => {
                    let _ = f.read(&mut b);
                    u64::from_le_bytes(b)
                }
                None => 0,
            }
        })
    }

    pub(crate) fn clock() -> u64 {
        now()
    }

    pub(crate) fn timed<T>(at: usize, f: impl FnOnce() -> T) -> T {
        let t = now();
        let out = f();
        add(at, now().wrapping_sub(t));
        out
    }

    /// Ends a sweep: prints the run's counters so far.
    pub(crate) fn end_sweep() {
        if !log() {
            return;
        }
        SWEEP.with(|s| {
            let mut s = s.borrow_mut();
            s.0 += 1;
            let line: Vec<String> = NAMES.iter().zip(s.1).map(|(n, v)| format!("{n} {v}")).collect();
            eprintln!("absorb {} {}", s.0, line.join(" "));
        });
    }
}

#[cfg(not(feature = "absorb-stats"))]
pub(super) mod stats {
    pub(crate) const CALLS: usize = 0;
    pub(crate) const SCANNED: usize = 1;
    pub(crate) const ABSORBS: usize = 2;
    pub(crate) const DROPPED: usize = 3;
    pub(crate) const COPIES: usize = 4;
    pub(crate) const SKIPS: usize = 5;
    pub(crate) const SEARCH_INS: usize = 6;
    pub(crate) const WRITE_INS: usize = 7;
    pub(crate) const REFIX_INS: usize = 8;
    pub(crate) const TWIN_INS: usize = 9;
    pub(crate) const PLAN_INS: usize = 10;
    pub(crate) const LOOKUPS: usize = 11;
    pub(crate) const TRIES: usize = 12;
    pub(crate) const HEAD_INS: usize = 13;
    pub(crate) const PLACE_INS: usize = 14;
    pub(crate) const GATED: usize = 15;
    pub(crate) const STOPS: usize = 16;
    pub(crate) const VISITS: usize = 17;
    pub(crate) const SPARSE: usize = 18;
    pub(crate) const SAMPLED: usize = 19;
    pub(crate) const REFUSED: usize = 20;
    pub(crate) const LIGHT: usize = 21;
    pub(crate) const LIGHT_WIDE: usize = 22;

    #[inline(always)]
    pub(crate) fn clock() -> u64 {
        0
    }







    #[inline(always)]
    pub(crate) fn check() -> bool {
        false
    }

    #[inline(always)]
    pub(crate) fn add(_at: usize, _n: u64) {}

    #[inline(always)]
    pub(crate) fn timed<T>(_at: usize, f: impl FnOnce() -> T) -> T {
        f()
    }

    #[inline(always)]
    pub(crate) fn end_sweep() {}
}

#[cfg(test)]
mod tests;
