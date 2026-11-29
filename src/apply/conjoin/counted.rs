//! Pair coefficients through the conjunction (`TddLevel::pair_counts_column`).
//!
//! The product of the pairs (a, b; c) and (a', b'; c') is
//! (a ∧ a', b ∧ b'; c·c'). Below an internal level a product node is
//! identified by its operand pair, so an output pair names the operand pairs
//! it came from, and collected operands give a collected output. A level whose
//! operands have coefficients is built on the sparse route, which reads pairs
//! without them, and [`multiply_level`] then puts them on from the product
//! lists. Next to a vtree leaf the products are leaf labels, which several
//! operand pairs can share: such a pair takes the sum of their products, once.

use std::borrow::Cow;
use std::sync::Arc;
use crate::apply::CONJOIN_GRID;
use crate::diagram::{ChildPair, ChildSide, CountColumn, PairCount, Sides, Stop, Tdd, TddLevel};
use crate::limits::{Limits, OperationError};
use super::budget::NO_PRODUCT;
use super::held::Held;
use crate::vtree::VtreeIdx;
use super::setup::{ApplyRun, LevelShape, VtreeMask};
use crate::Engine;

/// Whether level `t` of either operand has coefficients.
pub(super) fn counted_at(f: &Held<'_>, g: &Held<'_>, t: usize) -> bool {
    f.level(t).pair_counts_column().is_some() || g.level(t).pair_counts_column().is_some()
}

/// Why a conjunction does not read a level's coefficients ([`unread_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unread {
    /// The operands are on different vtrees.
    TwoVtrees,
    /// The level is summed in this conjunction.
    Target,
    /// A child of the level is a vtree leaf summed in this conjunction.
    TargetLeafChild,
    /// The level or a child of it is summed out in an operand.
    MarginalChild,
    /// A child of the level is a region.
    RegionChild,
    /// An operand is weighted.
    Weighted,
}

/// Why the conjunction of `f` and `g` that sums `targets` does not read the
/// coefficients of level `t`, or `None` where it reads them: on one vtree,
/// unweighted, at a level that is not summed, over children that are
/// structural in both operands and not regions, with a summed child internal. A
/// level over a summed child takes the coefficients into the values that
/// child's slots hold ([`fold_into_values`]); any other takes the sparse
/// route. The reasons of the level itself come before those of the whole
/// operation, so a level is named for what refuses it on its own.
pub(crate) fn unread_at(f: &Tdd, g: &Tdd, targets: VtreeMask<'_>, t: VtreeIdx) -> Option<Unread> {
    let vtree = f.vtree();
    if !Arc::ptr_eq(vtree, g.vtree()) {
        return Some(Unread::TwoVtrees);
    }
    let (l, r) = vtree.children(t);
    let marginal = |tdd: &Tdd, c: VtreeIdx| tdd.levels.get(c.idx()).is_some_and(TddLevel::is_marginal);
    Some(if targets.contains(t.idx()) {
        Unread::Target
    } else if [l, r].iter().any(|&c| targets.contains(c.idx()) && vtree.node(c).is_leaf()) {
        Unread::TargetLeafChild
    } else if [t, l, r].iter().any(|&c| marginal(f, c) || marginal(g, c)) {
        Unread::MarginalChild
    } else if [l, r].iter().any(|&c| vtree.node(c).is_region()) {
        Unread::RegionChild
    } else if f.weight_table().is_some() || g.weight_table().is_some() {
        Unread::Weighted
    } else {
        return None;
    })
}

/// `f` with the coefficients that its conjunction with `g` summing
/// `targets` does not read ([`unread_at`]) written as copies, level by
/// level; a borrowed `f` is cloned only where it has such a level.
///
/// A summed level of an owned `f` keeps them where the operands are
/// unweighted and `g`'s level has none: the sweep folds them into the
/// level's values where it streams the level as the row operand, and
/// writes them as copies at the level's build where it does not, which
/// needs the operand owned. A borrowed `f` with a coefficient of 2^31 or
/// more there is cloned to keep it, as copies cannot write it.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when an allocation is refused.
pub(super) fn expand_unread<'a>(
    lim: &Limits,
    f: Cow<'a, Tdd>,
    g: &Tdd,
    targets: VtreeMask<'_>,
) -> Result<Cow<'a, Tdd>, OperationError> {
    let unweighted = f.weight_table().is_none() && g.weight_table().is_none();
    let vtree = Arc::clone(f.vtree());
    let internal = vtree.internal_bottomup_slice();
    let wide = unweighted
        && internal.iter().any(|&t| {
            targets.contains(t.idx())
                && f.levels[t.idx()].pair_counts_column().is_some_and(|c| c.has_wide())
                && g.levels[t.idx()].pair_counts_column().is_none()
        });
    let f = match f {
        Cow::Borrowed(b) if wide => Cow::Owned(b.clone()),
        f => f,
    };
    let owned = matches!(f, Cow::Owned(_));
    let unread = |f: &Tdd, t: VtreeIdx| {
        f.levels[t.idx()].pair_counts_column().is_some()
            && match unread_at(f, g, targets, t) {
                None => false,
                Some(Unread::Target) => !(owned && unweighted && g.levels[t.idx()].pair_counts_column().is_none()),
                Some(_) => true,
            }
    };
    if !internal.iter().any(|&t| unread(&f, t)) {
        return Ok(f);
    }
    let mut f = f.into_owned();
    for &t in internal {
        if unread(&f, t) {
            f.expand_level_counts(lim, t)?;
        }
    }
    f.close_marked_levels();
    Ok(Cow::Owned(f))
}

/// One operand level's pair coefficients by node and pair, for the nodes
/// that can give a product a coefficient above 1 or a repeated pair: those
/// that hold a pair of coefficient above 1 or repeat a pair, and next to a
/// vtree leaf every node. Such a node's pairs are read in place where they
/// ascend in key order; otherwise they are copied into a run of their own,
/// equal pairs merged with their coefficients summed and their number kept,
/// the run sorted by key or, for a long node, indexed by a hash table. Each
/// is searched, so a lookup touches only the node's own pairs. A pair of any other node has coefficient 1 and is
/// alone.
struct Coefs<'a> {
    level: &'a TddLevel,
    column: Option<&'a CountColumn>,
    /// Each node's run in `merged`, its end marked [`HASHED`] where it is
    /// hashed, or [`COLD`] or [`IN_PLACE`].
    runs: Vec<(u32, u32)>,
    merged: Vec<Merged>,
    /// The column whose wide lane the words of `merged` name; it holds no
    /// slots.
    lane: CountColumn,
    /// Open-addressed tables over the runs of nodes of at least
    /// [`HASHED_PAIRS`] pairs out of key order: per slot an index into the
    /// node's run, or `u32::MAX`.
    slots: Vec<u32>,
    /// Each hashed node, its first slot and its number of slots, in node
    /// order.
    hashed: Vec<(u32, u32, u32)>,
}

/// A node with this many pairs or more out of key order is looked up
/// through a hash table rather than sorted and searched: a node of
/// thousands of pairs costs a dozen probes per lookup.
const HASHED_PAIRS: usize = 256;

/// The bit of a run's end that marks it hashed.
const HASHED: u32 = 1 << 31;

#[inline]
fn slot_of(k: u64, mask: usize) -> usize {
    (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask
}

#[derive(Clone, Copy)]
struct Merged {
    key: u64,
    c: PairCount,
    count: u32,
}

const COLD: (u32, u32) = (u32::MAX, 0);
const IN_PLACE: (u32, u32) = (u32::MAX, 1);

/// One node's entry of [`Coefs`].
enum NodeCoefs<'a> {
    Cold,
    /// The node's stored pairs, ascending, and where its run starts in the
    /// level's column, for an arena node of a level with one.
    InPlace(&'a [ChildPair], Option<(usize, &'a CountColumn)>),
    /// The node's run and the column whose lane its words name.
    Merged(&'a [Merged], &'a CountColumn),
    /// The node's run, unsorted, its table and the column whose lane its
    /// words name.
    Hashed(&'a [Merged], &'a [u32], &'a CountColumn),
}

impl NodeCoefs<'_> {
    /// The summed coefficient, a word of [`lane`](Self::lane), and number of
    /// the node's pairs of key `k`: none where a hot node holds no such pair.
    #[inline]
    fn get(&self, k: u64) -> (PairCount, u32) {
        match *self {
            NodeCoefs::Cold => (1, 1),
            NodeCoefs::InPlace(pairs, at) => match pairs.binary_search_by_key(&k, |&p| key(p, None)) {
                Ok(j) => (at.map_or(1, |(start, column)| column.get(start + j)), 1),
                Err(_) => (0, 0),
            },
            NodeCoefs::Merged(run, _) => match run.binary_search_by_key(&k, |e| e.key) {
                Ok(j) => (run[j].c, run[j].count),
                Err(_) => (0, 0),
            },
            NodeCoefs::Hashed(run, slots, _) => {
                let mask = slots.len() - 1;
                let mut h = slot_of(k, mask);
                loop {
                    let Some(e) = run.get(slots[h] as usize) else { return (0, 0) };
                    if e.key == k {
                        return (e.c, e.count);
                    }
                    h = (h + 1) & mask;
                }
            }
        }
    }

    /// The column whose lane [`get`](Self::get)'s words name.
    #[inline]
    fn lane(&self) -> &CountColumn {
        match *self {
            NodeCoefs::Cold | NodeCoefs::InPlace(_, None) => CountColumn::none(),
            NodeCoefs::InPlace(_, Some((_, column))) | NodeCoefs::Merged(_, column) | NodeCoefs::Hashed(_, _, column) => column,
        }
    }
}

fn key(p: ChildPair, leaf: Option<ChildSide>) -> u64 {
    let (l, r) = (u64::from(p.left.raw()), u64::from(p.right.raw()));
    match leaf {
        Some(ChildSide::Left) => (r << 32) | l,
        _ => (l << 32) | r,
    }
}

impl<'a> Coefs<'a> {
    /// The coefficients of `level`, or `None` where each of its pairs has
    /// coefficient 1 and is alone in its node and it has no vtree leaf
    /// child, whose labels the product reads only through these runs.
    /// `whole` says that no node of the level repeats a pair; otherwise a
    /// node whose pairs ascend strictly is found to repeat none.
    fn of(lim: &Limits, level: &'a TddLevel, leaf: Option<ChildSide>, whole: bool) -> Result<Option<Self>, OperationError> {
        let column = level.pair_counts_column();
        #[cfg(test)]
        super::tests::count_column::note_multiplied(match (leaf, whole, column) {
            (None, true, None) => 0,
            (None, true, Some(_)) => 1,
            (None, false, _) => 2,
            (Some(_), ..) => 3,
        });
        if leaf.is_none() && whole && column.is_none() {
            return Ok(None);
        }
        if column.is_some_and(CountColumn::has_wide) {
            return Self::of_wide(lim, level, leaf, whole);
        }
        match Self::build::<false>(lim, level, leaf, whole) {
            Err(Stop::Wide) => Self::of_wide(lim, level, leaf, whole),
            built => built.map_err(Stop::into_err),
        }
    }

    #[cold]
    #[inline(never)]
    fn of_wide(lim: &Limits, level: &'a TddLevel, leaf: Option<ChildSide>, whole: bool) -> Result<Option<Self>, OperationError> {
        #[cfg(test)]
        super::tests::count_column::note_wide(0);
        Self::build::<true>(lim, level, leaf, whole).map_err(Stop::into_err)
    }

    /// [`of`](Self::of), the merged runs summed as [`CountColumn::sum_as`].
    #[inline(always)]
    fn build<const LANE: bool>(lim: &Limits, level: &'a TddLevel, leaf: Option<ChildSide>, whole: bool) -> Result<Option<Self>, Stop> {
        let column = level.pair_counts_column();
        let n = level.node_count();
        let mut coefs = Coefs {
            level,
            column,
            runs: Vec::new(),
            merged: Vec::new(),
            lane: CountColumn::default(),
            slots: Vec::new(),
            hashed: Vec::new(),
        };
        lim.try_resize(&mut coefs.runs, n, COLD)?;
        let mut any = false;
        for i in 0..n {
            let stored = level.stored_counted_of(i);
            let above = match (stored, column) {
                (Some((pairs, Some(start))), Some(column)) => column.above_one(start..start + pairs.len()),
                _ => 0,
            };
            if leaf.is_none() && whole && above == 0 {
                continue;
            }
            let ascends = leaf != Some(ChildSide::Left) && stored.is_some_and(|(pairs, _)| pairs.windows(2).all(|w| w[0] < w[1]));
            if ascends {
                if leaf.is_some() || above > 0 {
                    coefs.runs[i] = IN_PLACE;
                    any = true;
                }
                continue;
            }
            let (merged, lane, slots) = (&mut coefs.merged, &mut coefs.lane, &mut coefs.slots);
            let from = merged.len();
            lim.reserve(merged, level.pair_count_at(i))?;
            merged.extend(level.counted_pairs_of_idx(i).map(|(p, c)| Merged { key: key(p, leaf), c, count: 1 }));
            if LANE {
                import_words(lim, lane, merged[from..].iter_mut().map(|e| &mut e.c), column)?;
            }
            let len = merged.len() - from;
            let table = (len >= HASHED_PAIRS).then(|| (slots.len(), (2 * len).next_power_of_two()));
            let mut to = from;
            if let Some((start, size)) = table {
                lim.try_resize(slots, start + size, u32::MAX)?;
                let table = &mut slots[start..];
                for k in from..merged.len() {
                    let e = merged[k];
                    let mut h = slot_of(e.key, size - 1);
                    loop {
                        let s = table[h];
                        if s == u32::MAX {
                            table[h] = (to - from) as u32;
                            merged[to] = e;
                            to += 1;
                            break;
                        }
                        let x = &mut merged[from + s as usize];
                        if x.key == e.key {
                            x.c = lane.sum_as::<LANE>(lim, x.c, e.c)?;
                            x.count += 1;
                            break;
                        }
                        h = (h + 1) & (size - 1);
                    }
                }
            } else {
                merged[from..].sort_unstable_by_key(|e| e.key);
                for k in from..merged.len() {
                    let e = merged[k];
                    if to > from && merged[to - 1].key == e.key {
                        merged[to - 1].c = lane.sum_as::<LANE>(lim, merged[to - 1].c, e.c)?;
                        merged[to - 1].count += 1;
                    } else {
                        merged[to] = e;
                        to += 1;
                    }
                }
            }
            let hot = leaf.is_some() || above > 0 || to < merged.len();
            merged.truncate(if hot { to } else { from });
            match table {
                Some((start, size)) if hot => {
                    lim.try_push(&mut coefs.hashed, (i as u32, start as u32, size as u32))?;
                    coefs.runs[i] = (from as u32, to as u32 | HASHED);
                }
                Some((start, _)) => slots.truncate(start),
                None if hot => coefs.runs[i] = (from as u32, to as u32),
                None => {}
            }
            any |= hot;
        }
        Ok(any.then_some(coefs))
    }

    #[inline]
    fn is_hot(&self, node: u32) -> bool {
        self.runs[node as usize] != COLD
    }

    /// Whether a word read here may be wide.
    fn has_wide(&self) -> bool {
        self.lane.has_wide() || self.column.is_some_and(CountColumn::has_wide)
    }

    /// Node `node`'s coefficients.
    #[inline]
    fn node(&self, node: u32) -> NodeCoefs<'_> {
        match self.runs[node as usize] {
            COLD => NodeCoefs::Cold,
            IN_PLACE => {
                let Some((pairs, start)) = self.level.stored_counted_of(node as usize) else {
                    unreachable!("node {node} read in place is not stored")
                };
                NodeCoefs::InPlace(pairs, start.zip(self.column))
            }
            (from, to) if to & HASHED != 0 => {
                let j = self.hashed.binary_search_by_key(&node, |e| e.0).expect("a hashed node has a table");
                let (_, start, size) = self.hashed[j];
                NodeCoefs::Hashed(
                    &self.merged[from as usize..(to & !HASHED) as usize],
                    &self.slots[start as usize..(start + size) as usize],
                    &self.lane,
                )
            }
            (from, to) => NodeCoefs::Merged(&self.merged[from as usize..to as usize], &self.lane),
        }
    }
}

/// Make each of `words`, words of `src` (none: every word inline), a word
/// of `column`.
fn import_words<'w>(
    lim: &Limits,
    column: &mut CountColumn,
    words: impl Iterator<Item = &'w mut PairCount>,
    src: Option<&CountColumn>,
) -> Result<(), OperationError> {
    let Some(src) = src.filter(|c| c.has_wide()) else { return Ok(()) };
    for w in words {
        *w = column.import(lim, *w, src)?;
    }
    Ok(())
}

/// The place in its f node of each output pair's f pair, written by a walk
/// of f's nodes (`walk_nodes`) where [`placed_at`] holds: the output's
/// nodes in order, each node's pairs in order.
#[derive(Default)]
pub(crate) struct FPairs {
    pub(super) at: Vec<u32>,
    /// Whether a walk wrote `at` for the level: a level of one product is
    /// built by a join that does not walk f's nodes in order.
    pub(crate) placed: bool,
    moved: Vec<u32>,
    cursors: Vec<u32>,
}

impl FPairs {
    /// Put the places from `from` on, one f node's candidates in the order
    /// of its walk, in the order the emit gave their pairs: by product, the
    /// products numbered in the order their g parent first appears, and in
    /// candidate order within one. `owners` holds each candidate's g parent
    /// before the emit, `keyed` each one's product after it (`emit_walked`).
    #[inline(always)]
    pub(crate) fn order(
        &mut self,
        lim: &Limits,
        from: usize,
        (owners, keyed): (&[u32], bool),
        products: usize,
    ) -> Result<(), OperationError> {
        let n = owners.len();
        if products <= 1 || products == n {
            return Ok(());
        }
        let FPairs { at, moved, cursors, .. } = self;
        let at = &mut at[from..from + n];
        moved.clear();
        lim.reserve(moved, n)?;
        moved.extend_from_slice(at);
        let moved = &moved[..n];
        // The first candidate's product is the first, both before the emit
        // and after it.
        let first = owners[0];
        if products == 2 {
            let (mut a, mut b) = (0, owners.iter().filter(|&&o| o == first).count());
            for (&o, &j) in owners.iter().zip(moved) {
                let second = o != first;
                at[if second { b } else { a }] = j;
                a += usize::from(!second);
                b += usize::from(second);
            }
            return Ok(());
        }
        if !keyed {
            let mut to = 0;
            for (c, &p) in owners.iter().enumerate() {
                if owners[..c].contains(&p) {
                    continue;
                }
                for (&g, &j) in owners.iter().zip(moved) {
                    if g == p {
                        at[to] = j;
                        to += 1;
                    }
                }
            }
            return Ok(());
        }
        cursors.clear();
        lim.try_resize(cursors, products, 0)?;
        let cursors = &mut cursors[..products];
        for &k in owners {
            cursors[k as usize] += 1;
        }
        let mut start = 0;
        for c in cursors.iter_mut() {
            (*c, start) = (start, start + *c);
        }
        for (&k, &j) in owners.iter().zip(moved) {
            at[cursors[k as usize] as usize] = j;
            cursors[k as usize] += 1;
        }
        Ok(())
    }

    pub(super) fn visit(&mut self, visit: &mut dyn FnMut(&mut dyn crate::execution::pool::Scratch)) {
        visit(&mut self.at);
        visit(&mut self.moved);
        visit(&mut self.cursors);
    }
}

/// Whether a walk of f's nodes writes [`FPairs`] at level `t`: its f level
/// is whole, has a column, and the level has no vtree leaf child.
pub(super) fn placed_at(f: &Held<'_>, t: usize, whole_f: bool, leaf: Option<ChildSide>) -> bool {
    leaf.is_none() && whole_f && f.level(t).pair_counts_column().is_some()
}

/// The coefficients of a whole f level with a column and no vtree leaf
/// child, read at the f pair [`FPairs`] names for each product pair. A hot
/// node holds a pair of coefficient above 1.
struct Placed<'a> {
    level: &'a TddLevel,
    column: &'a CountColumn,
    hot: Vec<bool>,
    at: &'a [u32],
}

impl<'a> Placed<'a> {
    /// `None` where no node of `level` is hot.
    fn of(lim: &Limits, level: &'a TddLevel, column: &'a CountColumn, at: &'a [u32]) -> Result<Option<Self>, OperationError> {
        let mut hot = Vec::new();
        lim.try_resize(&mut hot, level.node_count(), false)?;
        let mut any = false;
        for (i, hot) in hot.iter_mut().enumerate() {
            if let Some((pairs, Some(start))) = level.stored_counted_of(i) {
                *hot = column.above_one(start..start + pairs.len()) > 0;
                any |= *hot;
            }
        }
        #[cfg(test)]
        super::tests::count_column::note_multiplied(8);
        Ok(any.then_some(Placed { level, column, hot, at }))
    }

    /// The coefficients of the `n` pairs of f node `fi` that `at[from..]`
    /// names, in order, onto `cs`.
    #[inline]
    fn read(&self, fi: u32, from: usize, n: usize, cs: &mut Vec<PairCount>) {
        let Some((_, Some(start))) = self.level.stored_counted_of(fi as usize) else {
            unreachable!("a hot f node {fi} holds no arena range")
        };
        self.column.extend_at(start, &self.at[from..from + n], cs);
    }

    /// Check, in a debug build, that `at[from..]` names for each of
    /// `pairs`, of f node `fi`, the f pair its operands say.
    #[cfg(debug_assertions)]
    fn check(&self, fi: u32, from: usize, pairs: &[ChildPair], inv: &Sides<Vec<(u32, u32)>>) {
        let fp = self.level.stored_counted_of(fi as usize).map_or(&[][..], |e| e.0);
        for (k, p) in pairs.iter().enumerate() {
            let ((a, _), (b, _)) = (inv.left[p.left.raw() as usize], inv.right[p.right.raw() as usize]);
            let j = self.at[from + k] as usize;
            debug_assert_eq!(fp.get(j).map(|&q| key(q, None)), Some((u64::from(a) << 32) | u64::from(b)), "pair {k} of a product of f node {fi}");
        }
    }
}

/// Note in `under` ([`SweepLists::under_marginal`](super::setup::SweepLists))
/// which operands have a summed-out level under each level, before the
/// sweep moves any operand level.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when an allocation is refused.
pub(super) fn note_under_marginal(
    lim: &Limits,
    vtree: &crate::vtree::Vtree,
    (f, g): (&Held<'_>, &Held<'_>),
    under: &mut Vec<u8>,
) -> Result<(), OperationError> {
    let has = (f.tdd().has_marginal_level(), g.tdd().has_marginal_level());
    if !has.0 && !has.1 {
        return Ok(());
    }
    lim.try_resize(under, vtree.num_nodes(), 0)?;
    let marginal = |c: VtreeIdx| u8::from(has.0 && f.level(c.idx()).is_marginal()) | u8::from(has.1 && g.level(c.idx()).is_marginal()) << 1;
    for &t in vtree.internal_bottomup_slice() {
        let (l, r) = vtree.children(t);
        under[t.idx()] = marginal(l) | under[l.idx()] | marginal(r) | under[r.idx()];
    }
    Ok(())
}

/// Whether the operands' levels `t` repeat no pair in a node: an operand
/// level with no summed-out level under it cannot, and one with a record
/// says so ([`Tdd::collect_unrecorded_pair_counts`]).
pub(super) fn whole_at(
    #[cfg_attr(not(debug_assertions), allow(unused_variables))] lim: &Limits,
    run: &ApplyRun<'_, '_>,
    (f, g): (&Held<'_>, &Held<'_>),
    t: usize,
) -> (bool, bool) {
    let under = run.lists.under_marginal.get(t).copied().unwrap_or(0);
    let whole = |h: &Held<'_>, bit: u8| {
        let whole = under & bit == 0 || h.dirty().is_fused(t as u32);
        #[cfg(debug_assertions)]
        if whole && h.level(t).pairs.stored().is_some() && !h.level(t).is_marginal() {
            let mut copy = h.level(t).clone();
            debug_assert_eq!(copy.collect_pair_counts(lim).ok(), Some(0), "level {t} taken as whole repeats a pair");
        }
        whole
    };
    (whole(f, 1), whole(g, 2))
}

/// The operand nodes `(f, g)` of each node of output level `c`, or of each
/// slot where `c` was summed, read from wherever the build left its products.
fn operands_of(
    lim: &Limits,
    run: &ApplyRun<'_, '_>,
    c: usize,
    (fw, gw): (usize, usize),
) -> Result<Vec<(u32, u32)>, OperationError> {
    let mut inv = Vec::new();
    lim.try_resize(&mut inv, run.levels[c].slot_count(), (u32::MAX, u32::MAX))?;
    #[cfg(test)]
    if run.levels[c].is_marginal() && run.products.is_complete(c) {
        let arithmetic = run.products.arena.materialized(c).is_none() && !run.products.has_list(c) && !run.g_identity[c] && !run.f_identity[c];
        super::tests::count_column::note_spine_counted(if arithmetic { 4 } else { 3 });
    }
    if let Some(base) = run.products.arena.materialized(c) {
        let cells = &run.products.arena.slab()[base.idx()..base.idx() + fw * gw];
        for (cell, &p) in cells.iter().enumerate() {
            if p != NO_PRODUCT {
                inv[p as usize] = ((cell / gw) as u32, (cell % gw) as u32);
            }
        }
    } else if run.products.has_list(c) {
        for e in run.products.list(c) {
            inv[e.prod_idx.0 as usize] = (e.f_idx.0, e.g_idx.0);
        }
    } else if run.g_identity[c] {
        inv.iter_mut().enumerate().for_each(|(p, e)| *e = (p as u32, 0));
    } else if run.f_identity[c] {
        inv.iter_mut().enumerate().for_each(|(p, e)| *e = (0, p as u32));
    } else if run.products.is_complete(c) {
        // A complete summed child is numbered in cell order only below
        // `fw * gw`: `fold_into_values` appends slots past them, so it must
        // run after this.
        debug_assert!(inv.len() <= fw * gw, "complete level {c} holds {} nodes past its {fw} x {gw} cells", inv.len());
        inv.iter_mut().enumerate().for_each(|(p, e)| *e = ((p / gw) as u32, (p % gw) as u32));
    } else {
        panic!("product level {c} has neither stored products nor an identity operand");
    }
    debug_assert!(inv.iter().all(|e| e.0 != u32::MAX), "a node of level {c} with no operands");
    Ok(inv)
}

/// The side of level `shape.t` whose child is a vtree leaf, if one is.
pub(super) fn leaf_side(vtree: &crate::vtree::Vtree, shape: LevelShape) -> Option<ChildSide> {
    match (vtree.node(shape.left).is_leaf(), vtree.node(shape.right).is_leaf()) {
        (true, false) => Some(ChildSide::Left),
        (false, true) => Some(ChildSide::Right),
        (false, false) => None,
        (true, true) => unreachable!("a level over two vtree leaves has no coefficients"),
    }
}

/// Put the coefficients on output level `t`, built from operand levels of
/// which one has some, by any route that leaves its products listed or in
/// its grid. `f_level` is `None` where the level holds f's own nodes and
/// arena ([`Made::F`](super::sparse::Made)); `whole` says of each operand
/// level that no node of it repeats a pair ([`whole_at`]); `f_pairs` is
/// what a walk of f's nodes wrote where [`placed_at`] holds. A side toward
/// a child summed in this conjunction holds a slot, which stands for the
/// cell of the child's grid it was made at. Only a product of a hot operand
/// node ([`Coefs`], [`Placed`]) can take a coefficient above 1 or repeat a
/// pair, so only those are read. The column is written a node's run at a
/// time; a node is rewritten only where a pair repeats or its lone inline
/// pair takes a coefficient above 1. The level is left with no repeated pair, and listed
/// for its record ([`SweepLists::whole`](super::setup::SweepLists)).
pub(super) fn multiply_level(
    lim: &Limits,
    run: &mut ApplyRun<'_, '_>,
    (f_level, g_level): (Option<&TddLevel>, &TddLevel),
    whole: (bool, bool),
    (shape, leaf): (LevelShape, Option<ChildSide>),
    f_pairs: Option<&[u32]>,
) -> Result<(), OperationError> {
    let (t, li, ri) = (shape.t.idx(), shape.left.idx(), shape.right.idx());
    let f_lvl = f_level.unwrap_or(&run.levels[t]);
    let (placed, fc) = match (f_pairs, f_lvl.pair_counts_column()) {
        (Some(at), Some(column)) => (Placed::of(lim, f_lvl, column, at)?, None),
        _ => (None, Coefs::of(lim, f_lvl, leaf, whole.0)?),
    };
    let gc = Coefs::of(lim, g_level, leaf, whole.1)?;
    let (fc, gc) = (fc.as_ref(), gc.as_ref());
    let placed_hot = |fi: u32| placed.as_ref().is_some_and(|p| p.hot[fi as usize]);
    let hot = |c: Option<&Coefs>, node: u32| c.is_some_and(|c| c.is_hot(node));
    let ops = match placed.is_some() || fc.is_some() || gc.is_some() {
        true => products_of(lim, run, shape)?,
        false => Vec::new(),
    };
    if !ops.iter().any(|&(fi, gi)| placed_hot(fi) || hot(fc, fi) || hot(gc, gi)) {
        run.levels[t].pairs.drop_counts();
        return lim.try_push(&mut run.lists.whole, shape.t);
    }
    let read_operands = fc.is_some() || gc.is_some() || cfg!(debug_assertions);
    let operands = Operands {
        t,
        leaf,
        inv: Sides {
            left: match leaf {
                Some(ChildSide::Left) => Vec::new(),
                _ if !read_operands => Vec::new(),
                _ => operands_of(lim, run, li, (shape.f.left, shape.g.left))?,
            },
            right: match leaf {
                Some(ChildSide::Right) => Vec::new(),
                _ if !read_operands => Vec::new(),
                _ => operands_of(lim, run, ri, (shape.f.right, shape.g.right))?,
            },
        },
    };
    let mut with_lane = placed.as_ref().is_some_and(|p| p.column.has_wide()) || [fc, gc].iter().any(|c| c.is_some_and(Coefs::has_wide));
    let level = &run.levels[t];
    // f's column, where the level holds f's arena, gives way to the products'.
    let mut column = CountColumn::default();
    let mut buf: Vec<(ChildPair, PairCount, u32)> = Vec::new();
    let mut cs: Vec<PairCount> = Vec::new();
    let mut implied: Vec<ChildPair> = Vec::new();
    let mut later: Vec<(ChildPair, PairCount)> = Vec::new();
    let mut nodes_later: Vec<(u32, u32)> = Vec::new();
    // Where node `i`'s pairs start in `f_pairs`.
    let mut from = 0;
    for (i, &(fi, gi)) in ops.iter().enumerate() {
        debug_assert!(fi != u32::MAX, "node {i} of level {t} is no listed product");
        let f_placed = placed.as_ref().filter(|_| placed_hot(fi));
        let (fc, gc) = (fc.filter(|c| c.is_hot(fi)), gc.filter(|c| c.is_hot(gi)));
        #[cfg(test)]
        super::tests::count_column::note_multiplied(
            5 + usize::from(fc.is_some() || f_placed.is_some()) + usize::from(gc.is_some()),
        );
        let at = from;
        if placed.is_some() {
            from += level.pair_count_at(i);
        }
        if f_placed.is_none() && fc.is_none() && gc.is_none() {
            continue;
        }
        let (fr, gr) = (fc.map_or(NodeCoefs::Cold, |c| c.node(fi)), gc.map_or(NodeCoefs::Cold, |c| c.node(gi)));
        let (pairs, start) = match level.stored_counted_of(i) {
            Some(read) => read,
            None => {
                implied.clear();
                lim.reserve(&mut implied, level.pair_count_at(i))?;
                implied.extend(level.counted_pairs_of_idx(i).map(|e| e.0));
                (&implied[..], None)
            }
        };
        buf.clear();
        lim.reserve(&mut buf, pairs.len())?;
        if let Some(f_placed) = f_placed {
            #[cfg(debug_assertions)]
            f_placed.check(fi, at, pairs, &operands.inv);
            cs.clear();
            lim.reserve(&mut cs, pairs.len())?;
            f_placed.read(fi, at, pairs.len(), &mut cs);
            if gc.is_none() {
                import_words(lim, &mut column, cs.iter_mut(), Some(f_placed.column))?;
                match start {
                    Some(start) => {
                        column.set_run(lim, start, &cs)?;
                        continue;
                    }
                    None => buf.extend(pairs.iter().zip(&cs).map(|(&p, &c)| (p, c, 1))),
                }
            }
        }
        if f_placed.is_none() || gc.is_some() {
            let f = match f_placed {
                Some(f_placed) => FRead::Placed(&cs, f_placed.column),
                None => FRead::Node(&fr),
            };
            if !with_lane {
                match node_products::<false>(lim, &mut column, &operands, (f, &gr), (i, pairs), &mut buf) {
                    Ok(()) => {}
                    Err(Stop::Wide) => with_lane = true,
                    Err(Stop::Err(e)) => return Err(e),
                }
            }
            if with_lane {
                buf.clear();
                node_products_wide(lim, &mut column, &operands, (f, &gr), (i, pairs), &mut buf)?;
            }
        }
        let repeats = buf.iter().any(|e| e.2 > 1);
        #[cfg(debug_assertions)]
        {
            let mut seen: Vec<(ChildPair, u32)> = buf.iter().map(|e| (e.0, e.2)).collect();
            seen.sort_unstable_by_key(|e| e.0);
            for run in seen.chunk_by(|a, b| a.0 == b.0) {
                debug_assert_eq!(run.len(), run[0].1 as usize, "pair {:?} of node {i} at level {t}", run[0].0);
            }
            // Lemma 3: whole operands, no leaf child, no repeated pair.
            debug_assert!(!(whole == (true, true) && leaf.is_none() && repeats), "a repeated pair at level {t} from whole operands");
        }
        match start {
            Some(start) if !repeats => {
                cs.clear();
                lim.reserve(&mut cs, buf.len())?;
                cs.extend(buf.iter().map(|e| e.1));
                column.set_run(lim, start, &cs)?;
            }
            _ if !repeats && buf.iter().all(|e| e.1 == 1) => {}
            _ => {
                if repeats {
                    buf.sort_unstable_by_key(|e| e.0);
                    buf.dedup_by_key(|e| e.0);
                }
                #[cfg(test)]
                super::tests::count_column::note_multiplied(4);
                let from = later.len() as u32;
                lim.reserve(&mut later, buf.len())?;
                later.extend(buf.iter().map(|e| (e.0, e.1)));
                lim.try_push(&mut nodes_later, (i as u32, from))?;
            }
        }
    }
    debug_assert!(placed.is_none() || f_pairs.is_some_and(|at| at.len() == from), "level {t}: f's pairs placed for another level");
    let level = &mut run.levels[t];
    level.pairs.drop_counts();
    // `later` may name the lane of a column with no chunk.
    if !column.is_trivial() || column.has_wide() {
        *level.pairs.stored_counted_mut().1 = column;
    }
    for (j, &(i, from)) in nodes_later.iter().enumerate() {
        let to = nodes_later.get(j + 1).map_or(later.len(), |e| e.1 as usize);
        level.rewrite_counted_node(lim, i as usize, &later[from as usize..to])?;
    }
    if !nodes_later.is_empty() {
        level.forget_held_pairs();
    }
    level.pairs.drop_trivial_counts();
    lim.try_push(&mut run.lists.whole, shape.t)
}

/// What [`node_products`] reads of output level `t` besides the operands'
/// coefficients: the operand nodes of each child node, on each side whose
/// child is no vtree leaf.
struct Operands {
    t: usize,
    leaf: Option<ChildSide>,
    inv: Sides<Vec<(u32, u32)>>,
}

/// Where [`node_products`] reads f's coefficients.
#[derive(Clone, Copy)]
enum FRead<'a, 'c> {
    /// One word of the column per pair, in pair order, each of one f pair
    /// ([`Placed`]).
    Placed(&'a [PairCount], &'a CountColumn),
    /// By key, from f's node.
    Node(&'a NodeCoefs<'c>),
}

/// The coefficient, a word of `column`, and the number of operand pairs of
/// each of `pairs`, node `i`'s, into `buf`.
#[inline(always)]
fn node_products<const LANE: bool>(
    lim: &Limits,
    column: &mut CountColumn,
    operands: &Operands,
    (f, gr): (FRead<'_, '_>, &NodeCoefs<'_>),
    (i, pairs): (usize, &[ChildPair]),
    buf: &mut Vec<(ChildPair, PairCount, u32)>,
) -> Result<(), Stop> {
    let fr = match f {
        FRead::Node(fr) if operands.leaf.is_some() => {
            return leaf_node_products::<LANE>(lim, column, operands, (fr, gr), (i, pairs), buf);
        }
        FRead::Node(fr) => fr,
        FRead::Placed(cs, lane) => {
            let inv = &operands.inv;
            for (&p, &cf) in pairs.iter().zip(cs) {
                let ((_, a2), (_, b2)) = (inv.left[p.left.raw() as usize], inv.right[p.right.raw() as usize]);
                let (cg, m) = gr.get((u64::from(a2) << 32) | u64::from(b2));
                buf.push((p, column.product_as::<LANE>(lim, (cf, lane), (cg, gr.lane()))?, m));
            }
            return Ok(());
        }
    };
    let Operands { t, inv, .. } = operands;
    for &p in pairs {
        let ((a, a2), (b, b2)) = (inv.left[p.left.raw() as usize], inv.right[p.right.raw() as usize]);
        let (cf, mf) = fr.get((u64::from(a) << 32) | u64::from(b));
        let (cg, mg) = gr.get((u64::from(a2) << 32) | u64::from(b2));
        let c = column.product_as::<LANE>(lim, (cf, fr.lane()), (cg, gr.lane()))?;
        debug_assert!(mf * mg > 0, "pair {p:?} of node {i} at level {t} comes from no operand pairs");
        buf.push((p, c, mf * mg));
    }
    Ok(())
}

/// [`node_products`] where a child is a vtree leaf: a pair's label is the
/// sum over the grid cells that give it.
#[inline(never)]
fn leaf_node_products<const LANE: bool>(
    lim: &Limits,
    column: &mut CountColumn,
    Operands { t, leaf, inv }: &Operands,
    (fr, gr): (&NodeCoefs<'_>, &NodeCoefs<'_>),
    (i, pairs): (usize, &[ChildPair]),
    buf: &mut Vec<(ChildPair, PairCount, u32)>,
) -> Result<(), Stop> {
    for &p in pairs {
        let (label, other) = match leaf {
            Some(ChildSide::Left) => (p.left.raw(), inv.right[p.right.raw() as usize]),
            _ => (p.right.raw(), inv.left[p.left.raw() as usize]),
        };
        let (mut c, mut m): (PairCount, u32) = (0, 0);
        for x in 0..CONJOIN_GRID.len() as u32 {
            for y in 0..CONJOIN_GRID.len() as u32 {
                if CONJOIN_GRID[x as usize][y as usize] != label {
                    continue;
                }
                let (cf, mf) = fr.get((u64::from(other.0) << 32) | u64::from(x));
                if mf == 0 {
                    continue;
                }
                let (cg, mg) = gr.get((u64::from(other.1) << 32) | u64::from(y));
                let prod = column.product_as::<LANE>(lim, (cf, fr.lane()), (cg, gr.lane()))?;
                c = column.sum_as::<LANE>(lim, c, prod)?;
                m += mf * mg;
            }
        }
        debug_assert!(m > 0, "pair {p:?} of node {i} at level {t} comes from no operand pairs");
        buf.push((p, c, m));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn node_products_wide(
    lim: &Limits,
    column: &mut CountColumn,
    operands: &Operands,
    read: (FRead<'_, '_>, &NodeCoefs<'_>),
    node: (usize, &[ChildPair]),
    buf: &mut Vec<(ChildPair, PairCount, u32)>,
) -> Result<(), OperationError> {
    #[cfg(test)]
    super::tests::count_column::note_wide(1);
    node_products::<true>(lim, column, operands, read, node, buf).map_err(Stop::into_err)
}

/// The operand nodes `(f, g)` of each node of output level `shape.t`.
fn products_of(lim: &Limits, run: &ApplyRun<'_, '_>, shape: LevelShape) -> Result<Vec<(u32, u32)>, OperationError> {
    let t = shape.t.idx();
    // The sparse route marks its list finished only after this pass.
    if run.products.arena.materialized(t).is_some() || run.products.has_list(t) {
        return operands_of(lim, run, t, (shape.f.here, shape.g.here));
    }
    let mut ops = Vec::new();
    lim.try_resize(&mut ops, run.levels[t].node_count(), (u32::MAX, u32::MAX))?;
    for e in run.products.list(t) {
        ops[e.prod_idx.0 as usize] = (e.f_idx.0, e.g_idx.0);
    }
    Ok(ops)
}

/// Take the coefficients of level `t`, whose child `c` on `side` is
/// marginal, into the values that side names: the pair (l, v; k) becomes
/// (l, k·v; 1), the value written inline where it fits and appended to
/// `c`'s store otherwise, and the level keeps no column.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when an allocation is refused; the
/// level is then left mid-rewrite and must be discarded.
pub(super) fn fold_into_values(
    eng: &Engine,
    levels: &mut [TddLevel],
    t: usize,
    (c, side): (usize, ChildSide),
) -> Result<(), OperationError> {
    use crate::diagram::{ChildDecoder, EncodedChildRef};
    use crate::value::slots::{push_count_slot, SlotValues};
    use crate::value::{Count, CountRead, IntFold};
    if levels[t].pair_counts_column().is_none() {
        return Ok(());
    }
    debug_assert!(levels[c].count_column().is_some(), "level {c} holds no counts");
    let (lo, hi) = levels.split_at_mut(t.max(c));
    let (level, child) = if t > c { (&mut hi[0], &mut lo[c]) } else { (&mut lo[t], &mut hi[0]) };
    level.fold_pair_counts(side, |r, k| {
        let values = child.count_column().expect("a marginal child of an unweighted conjunction holds counts");
        let v = match (values.read(ChildDecoder::marginal(), r), k) {
            (CountRead::Fast(v), CountRead::Fast(k)) => {
                v.checked_mul(k).map_or_else(|| Count::Big(num_bigint::BigUint::from(v) * k), Count::from_u128)
            }
            (v, k) => crate::diagram::count_of(v.to_biguint() * k.to_biguint()),
        };
        let raw = match IntFold::inline_ref(&v) {
            Some(raw) => raw,
            None => push_count_slot(eng, child, v)?,
        };
        Ok(EncodedChildRef::from_raw(raw))
    })?;
    #[cfg(test)]
    super::tests::count_column::note_folded();
    Ok(())
}

/// [`fold_into_values`] at every level of `tdd` over a marginal child, for
/// a summing conjunction whose pass after the sweep summed that child.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when an allocation is refused.
pub(super) fn fold_marginal_parents(eng: &Engine, tdd: &mut Tdd) -> Result<(), OperationError> {
    if tdd.weight_table().is_some() || !tdd.has_pair_counts() {
        return Ok(());
    }
    let vtree = Arc::clone(tdd.vtree());
    for &t in vtree.internal_bottomup_slice() {
        let level = &tdd.levels[t.idx()];
        if level.is_marginal() || level.pair_counts_column().is_none() {
            continue;
        }
        let (l, r) = vtree.children(t);
        let child = match (tdd.levels[l.idx()].is_marginal(), tdd.levels[r.idx()].is_marginal()) {
            (true, _) => (l.idx(), ChildSide::Left),
            (false, true) => (r.idx(), ChildSide::Right),
            (false, false) => continue,
        };
        fold_into_values(eng, &mut tdd.levels[..], t.idx(), child)?;
    }
    Ok(())
}
