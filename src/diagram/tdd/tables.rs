//! Table levels on a diagram: tabulation of a count subtree, its model
//! count, and its expansion back to pairs.
//!
//! A table root `t` stands at an internal own node of an unweighted diagram
//! on a counted home with `1 <= a` variable leaves (structural leaf levels)
//! and a summed-out level under it. Slot `i` holds `g_i` on `{0,1}^T`, the
//! sum over the extents under `t` of the function node `i` stood for, in the
//! layout of [`crate::diagram::level`]'s table module.

use crate::diagram::leaf_column::leaf_count;
use crate::diagram::marginal_ref::ValueRef;
use crate::diagram::level::{table_value, table_word, CountColumn, PairCount, TableLane, TableState, TABLE_WIDE, WIDE};
use crate::diagram::{ChildDecoder, ChildPair, EncodedChildRef, LeafLabel, NodeIdx, Tdd, TddLevel};
use crate::execution::Engine;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::isa::Avx2;
use crate::isa::avx2_fn;
use crate::limits::{Limits, OperationError, TableRegions};
use crate::value::{Count, CountRead, CountRef};
use crate::vtree::{Vtree, VtreeIdx, VtreeNode};

/// What one level contributes to a vector at its parent.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A variable leaf still live: one bit of the index.
    Live,
    /// A summed-out level (a region, a summed leaf or a value level): a
    /// scalar.
    Summed,
    /// A structural internal level.
    Structural,
    /// A table root.
    Root,
    /// An own node under a table root.
    Under,
}

pub(crate) fn kind(tdd: &Tdd, t: VtreeIdx) -> Kind {
    let level = &tdd.levels[t.idx()];
    if level.is_table() {
        // An own node under a table root has a table-state parent.
        let under = tdd.vtree.node(t).parent().is_some_and(|p| tdd.levels[p.idx()].is_table());
        return if under { Kind::Under } else { Kind::Root };
    }
    match tdd.vtree.node(t) {
        _ if level.is_marginal() => Kind::Summed,
        VtreeNode::Leaf { .. } if tdd.vtree.node(t).is_region() => Kind::Summed,
        VtreeNode::Leaf { .. } => Kind::Live,
        VtreeNode::Internal { .. } => Kind::Structural,
    }
}

/// The live variable leaves under each vtree node.
pub(crate) fn live_counts(tdd: &Tdd) -> Vec<u32> {
    let vtree = &tdd.vtree;
    let mut a = vec![0u32; vtree.num_nodes()];
    for t in vtree.bottomup() {
        a[t.idx()] = match vtree.node(t) {
            VtreeNode::Leaf { .. } => u32::from(kind(tdd, t) == Kind::Live),
            VtreeNode::Internal { left, right, .. } if !tdd.levels[t.idx()].is_marginal() => a[left.idx()] + a[right.idx()],
            VtreeNode::Internal { .. } => 0,
        };
    }
    a
}

/// Whether a diagram can hold tables: unweighted, on a counted home.
pub(crate) fn tables_allowed(tdd: &Tdd) -> bool {
    tdd.weight_table().is_none() && tdd.vtree.counted()
}

#[cfg(any(test, feature = "testing"))]
thread_local! {
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Convert every subtree the cap allows, whatever its size, and store each
/// tabulated level's equal rows once, on this thread until the guard
/// drops: the forced-table mode of the tests.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
#[cfg_attr(not(test), allow(dead_code))]
pub fn force_tables() -> impl Drop {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
    Guard(FORCED.with(|f| f.replace(true)))
}

fn forced() -> bool {
    #[cfg(any(test, feature = "testing"))]
    {
        FORCED.with(std::cell::Cell::get)
    }
    #[cfg(not(any(test, feature = "testing")))]
    {
        false
    }
}

/// The table roots the cut chooses (design 2.1): bottom-up from level
/// headers, the topmost own node that the cut's factors of `knob` allow,
/// with `keyed` as [`tabulate`] says.
fn choose_roots(tdd: &Tdd, knob: TableRegions, a: &[u32], keyed: &[VtreeIdx]) -> Vec<VtreeIdx> {
    let (cap, scratch_factor, gain) = (knob.cap, u64::from(knob.scratch), u64::from(knob.gain));
    let vtree = &tdd.vtree;
    let n = vtree.num_nodes();
    let force = forced();
    // size: words of a table root, else pairs plus the children's sizes.
    let mut size = vec![0u64; n];
    // The largest scratch vector a tabulation at the node would hold.
    let mut scratch = vec![0u64; n];
    let mut summed = vec![false; n];
    let mut ok = vec![false; n];
    let mut has_table = vec![false; n];
    let mut is_keyed = vec![false; n];
    for &t in keyed {
        is_keyed[t.idx()] = true;
    }
    // Whether a keyed root lies at or under the node within the merge's reach.
    let mut kept = vec![false; n];
    for t in vtree.bottomup() {
        let i = t.idx();
        let level = &tdd.levels[i];
        match kind(tdd, t) {
            Kind::Live => {}
            Kind::Summed => summed[i] = true,
            Kind::Root => {
                let tab = level.table().expect("a table root");
                size[i] = tab.words.len() as u64;
                has_table[i] = true;
                summed[i] = true;
            }
            Kind::Under => has_table[i] = true,
            Kind::Structural => {
                let (l, r) = vtree.children(t);
                let (l, r) = (l.idx(), r.idx());
                let stay = level.live_pairs() as u64 + size[l] + size[r];
                let tab = (level.slot_count() as u64) << a[i].min(63);
                let below = scratch[l].max(scratch[r]);
                summed[i] = summed[l] || summed[r];
                has_table[i] = has_table[l] || has_table[r];
                kept[i] = is_keyed[i] || ((kept[l] || kept[r]) && stay <= crate::reduce::FUNCTION_MERGE_MAX_PAIRS);
                ok[i] = !kept[i]
                    && (1..=cap).contains(&a[i])
                    && summed[i]
                    && level.slot_count() > 0
                    && (force || (below <= stay.saturating_mul(scratch_factor) && tab.saturating_mul(gain) < stay));
                size[i] = stay;
                scratch[i] = below.max(tab);
            }
        }
    }
    let mut roots = Vec::new();
    let root = vtree.root();
    // Top-down: a node is chosen when allowed and no ancestor was.
    let mut stack = vec![root];
    while let Some(t) = stack.pop() {
        if t != root && t != tdd.output.vtree && ok[t.idx()] {
            roots.push(t);
            continue;
        }
        if kind(tdd, t) != Kind::Structural || is_keyed[t.idx()] {
            continue;
        }
        let (l, r) = vtree.children(t);
        stack.push(l);
        stack.push(r);
    }
    roots
}

/// A summed child level as its parent's pairs read it: each side a count.
pub(crate) struct Scalars<'a> {
    col: Option<CountRef<'a>>,
    /// A summed variable leaf without stored counts: a slot is a leaf label.
    labels: bool,
}

impl<'a> Scalars<'a> {
    pub(crate) fn of(tdd: &'a Tdd, c: VtreeIdx) -> Self {
        let col = tdd.levels[c.idx()].count_column();
        Scalars { col, labels: tdd.vtree.node(c).is_var_leaf() && col.is_some_and(|col| col.len() == 0) }
    }

    /// The count `side` names, or `None` past `u128`.
    #[inline(always)]
    pub(crate) fn count(&self, side: EncodedChildRef) -> Option<u128> {
        if side.is_reserved() {
            return Some(0);
        }
        let col = self.col?;
        match ChildDecoder::marginal().value(side) {
            ValueRef::Inline(v) => Some(u128::from(v)),
            ValueRef::Slot(s) if self.labels => Some(leaf_count(LeafLabel::from_idx(s as usize))),
            ValueRef::Slot(s) => match col.get(s as usize) {
                CountRead::Fast(x) => Some(x),
                CountRead::Big(_) => None,
            },
        }
    }
}

/// The vectors of every structural level under and at `t`, bottom-up: the
/// table of `t` and the slot of each of its nodes. `None` where an entry
/// passes `u128` or a slot of `t` denotes zero.
fn tabulate_at(tdd: &Tdd, lim: &Limits, t: VtreeIdx, a: &[u32]) -> Result<Option<(TableState, Vec<u32>)>, OperationError> {
    let order = subtree_levels(tdd, t);
    let mut wide = None;
    let (words, nodes) = match tabulate_in::<u64>(tdd, lim, &order, t, a, None)? {
        Tabulation::Done(Tabled { vecs: mut v, nodes }) => {
            for x in v.iter_mut().filter(|x| **x >= TABLE_WIDE) {
                *x = table_word(lim, &mut wide, Count::from_u128(u128::from(*x)))?;
            }
            (v, nodes)
        }
        Tabulation::Refused(_) => return Ok(None),
        Tabulation::Wide(resume) => match tabulate_in::<u128>(tdd, lim, &order, t, a, resume)? {
            Tabulation::Done(Tabled { vecs: v, nodes }) => {
                let mut words: Vec<u64> = Vec::new();
                lim.reserve_exact(&mut words, v.len())?;
                for x in v {
                    words.push(word(lim, &mut wide, x)?);
                }
                (words, nodes)
            }
            Tabulation::Refused(_) | Tabulation::Wide(_) => return Ok(None),
        },
    };
    let n = (words.len() >> a[t.idx()]) as u32;
    let mut slots: Vec<u32> = Vec::new();
    lim.reserve_exact(&mut slots, nodes.len())?;
    slots.extend(nodes.iter().map(|node| node.row));
    Ok(Some((TableState { words, slots: n, wide, retired: 0 }, slots)))
}

/// The function merge's key of the structural levels `order` at and under
/// `t`, as [`subtree_levels`] lists them: per node of `t`, the index of its
/// vector among the distinct ones, numbered in order of first appearance.
pub(crate) fn distinct_rows(tdd: &Tdd, lim: &Limits, order: &[VtreeIdx], t: VtreeIdx, a: &[u32]) -> Result<Result<Vec<u32>, Refusal>, OperationError> {
    let nodes = match tabulate_in::<u64>(tdd, lim, order, t, a, None)? {
        Tabulation::Done(tab) => tab.nodes,
        Tabulation::Refused(why) => return Ok(Err(why)),
        Tabulation::Wide(resume) => match tabulate_in::<u128>(tdd, lim, order, t, a, resume)? {
            Tabulation::Done(tab) => tab.nodes,
            Tabulation::Refused(why) => return Ok(Err(why)),
            Tabulation::Wide(_) => return Ok(Err(Refusal::Overflow)),
        },
    };
    let mut rows: Vec<u32> = Vec::new();
    lim.reserve_exact(&mut rows, nodes.len())?;
    rows.extend(nodes.iter().map(|node| node.row));
    Ok(Ok(rows))
}

fn word(lim: &Limits, wide: &mut Option<TableLane>, x: u128) -> Result<u64, OperationError> {
    match u64::try_from(x) {
        Ok(w) if w < TABLE_WIDE => Ok(w),
        _ => table_word(lim, wide, Count::from_u128(x)),
    }
}

/// The structural levels at and under `t`, children before parents: each
/// subtree's left subtree, then its right subtree, then its root.
pub(crate) fn subtree_levels(tdd: &Tdd, t: VtreeIdx) -> Vec<VtreeIdx> {
    let mut order = Vec::new();
    let mut stack = vec![t];
    while let Some(u) = stack.pop() {
        if kind(tdd, u) != Kind::Structural {
            continue;
        }
        order.push(u);
        let (l, r) = tdd.vtree.children(u);
        stack.push(l);
        stack.push(r);
    }
    order.reverse();
    order
}

enum Tabulation<E> {
    Done(Tabled<E>),
    /// Some value needs more than the entry type: from `u64`, where a
    /// `u128` pass starts.
    Wide(Option<Resume<u128>>),
    Refused(Refusal),
}

/// Where a `u128` pass takes over from a `u64` one: at `order[at]`, the
/// first level a value of which passed `u64`, with the levels under it
/// already tabulated and not yet read, widened.
struct Resume<E> {
    at: usize,
    tabled: Vec<Option<Tabled<E>>>,
}

impl Resume<u128> {
    fn of<E: Entry>(lim: &Limits, at: usize, tabled: &[Option<Tabled<E>>]) -> Result<Option<Self>, OperationError> {
        if !E::NARROWER {
            return Ok(None);
        }
        let mut wide: Vec<Option<Tabled<u128>>> = Vec::new();
        lim.reserve_exact(&mut wide, tabled.len())?;
        for t in tabled {
            wide.push(match t {
                Some(t) => {
                    let mut vecs: Vec<u128> = Vec::new();
                    lim.reserve_exact(&mut vecs, t.vecs.len())?;
                    vecs.extend(t.vecs.iter().map(|&x| x.wide()));
                    let mut nodes: Vec<Node> = Vec::new();
                    lim.reserve_exact(&mut nodes, t.nodes.len())?;
                    nodes.extend_from_slice(&t.nodes);
                    Some(Tabled { vecs, nodes })
                }
                None => None,
            });
        }
        Ok(Some(Resume { at, tabled: wide }))
    }
}

/// Why a tabulation was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// An input past `u128` or an entry certainly past it.
    Overflow,
    /// A node of the root denotes zero.
    Zero,
}

/// Bounds on a node's vector, rounded: trusted past [`MARGIN`]. They say
/// which arithmetic a row needed, so a row computed in a narrower one is
/// computed again, and refuse a tabulation at the first row certainly past
/// `u128`, so a refusal does not pay for the rest.
#[derive(Clone, Copy)]
struct Bound {
    /// The sum of the entries.
    sum: f64,
    /// At least the largest entry.
    hi: f64,
}

impl Bound {
    fn exact(v: &[u128]) -> Bound {
        let sum = v.iter().map(|&x| to_f64(x)).sum();
        let hi = to_f64(v.iter().copied().max().unwrap_or(0));
        Bound { sum, hi }
    }
}

#[inline(always)]
fn to_f64(x: u128) -> f64 {
    match i64::try_from(x) {
        Ok(x) => x as f64,
        Err(_) => wide_to_f64(x),
    }
}

#[cold]
#[inline(never)]
fn wide_to_f64(x: u128) -> f64 {
    x as f64
}

/// The larger of two bounds, neither NaN.
#[inline(always)]
fn larger(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// The relative error a rounded bound is trusted past: each rounding errs
/// by at most `2^-53`, and a subtree under `2^31` pairs compounds fewer than
/// `2^32` of them along any chain of sums and products.
const MARGIN: f64 = 1.0 / (1u64 << 20) as f64;

pub(crate) fn leaf_vector(label: LeafLabel) -> [u128; 2] {
    match label {
        LeafLabel::One => [1, 1],
        LeafLabel::Pos => [0, 1],
        LeafLabel::Neg => [1, 0],
        LeafLabel::Zero => [0, 0],
    }
}

/// An entry of a vector under tabulation: `u64` first, `u128` where an
/// entry passes 64 bits.
trait Entry: Copy + Default + PartialEq {
    /// `2^bits`, past every entry.
    const END: f64;
    const ONE: Self;
    fn of(x: u128) -> Option<Self>;
    /// `slot + a * b`, or `None` on overflow.
    fn mul_add(slot: Self, a: Self, b: Self) -> Option<Self>;
    fn mul(a: Self, b: Self) -> Option<Self>;
    /// Arithmetic a row bound has shown cannot overflow.
    fn wmul(self, b: Self) -> Self;
    fn wadd(self, b: Self) -> Self;
    /// `self * b` for factors under `2^32`: one 32-bit multiply, which
    /// vectorizes where a 64-bit one does not.
    fn nmul(self, b: Self) -> Self;
    fn bits(self) -> u64;
    fn wide(self) -> u128;
    /// Narrower than `u128`, so a pass past it is taken over ([`Resume`]).
    const NARROWER: bool;
}

impl Entry for u64 {
    #[inline(always)]
    fn bits(self) -> u64 {
        self
    }
    const END: f64 = 18446744073709551616.0;
    const ONE: u64 = 1;
    const NARROWER: bool = true;
    fn wide(self) -> u128 {
        u128::from(self)
    }
    #[inline(always)]
    fn nmul(self, b: u64) -> u64 {
        u64::from(self as u32) * u64::from(b as u32)
    }
    fn of(x: u128) -> Option<u64> {
        u64::try_from(x).ok()
    }
    #[inline(always)]
    fn mul_add(slot: u64, a: u64, b: u64) -> Option<u64> {
        a.checked_mul(b).and_then(|p| slot.checked_add(p))
    }
    fn mul(a: u64, b: u64) -> Option<u64> {
        a.checked_mul(b)
    }
    #[inline(always)]
    fn wmul(self, b: u64) -> u64 {
        self.wrapping_mul(b)
    }
    #[inline(always)]
    fn wadd(self, b: u64) -> u64 {
        self.wrapping_add(b)
    }
}

impl Entry for u128 {
    #[inline(always)]
    fn bits(self) -> u64 {
        self as u64 ^ (self >> 64) as u64
    }
    const END: f64 = 340282366920938463463374607431768211456.0;
    const ONE: u128 = 1;
    const NARROWER: bool = false;
    fn wide(self) -> u128 {
        self
    }
    #[inline(always)]
    fn nmul(self, b: u128) -> u128 {
        self.wrapping_mul(b)
    }
    fn of(x: u128) -> Option<u128> {
        Some(x)
    }
    #[inline(always)]
    fn mul_add(slot: u128, a: u128, b: u128) -> Option<u128> {
        a.checked_mul(b).and_then(|p| slot.checked_add(p))
    }
    fn mul(a: u128, b: u128) -> Option<u128> {
        a.checked_mul(b)
    }
    #[inline(always)]
    fn wmul(self, b: u128) -> u128 {
        self.wrapping_mul(b)
    }
    #[inline(always)]
    fn wadd(self, b: u128) -> u128 {
        self.wrapping_add(b)
    }
}

/// What a pair's side names in its child level.
#[derive(Clone, Copy)]
enum Val<E> {
    /// A node of a level read as rows.
    Node(usize),
    /// A summed count.
    One(E),
    /// A summed count past the entry type.
    Past,
}

/// A child level as its parent's pairs read it.
trait Reader<E: Entry> {
    /// What `side` names and its bound; `None` past `u128`.
    fn read(&self, side: EncodedChildRef) -> Option<(Val<E>, Bound)>;
    /// The vector of node `n`.
    fn row(&self, n: usize) -> &[E];
    /// The entries of a value `read` names, and the number of distinct
    /// rows; for a summed level, one entry and no rows.
    fn width(&self) -> usize;
    fn rows(&self) -> usize;
}

/// A child level read as rows of `2^a` entries: a variable leaf's labels, a
/// structural level or a table root. A table slot holding a value past
/// `u128` has a NaN bound, which the reading row's sum carries to its
/// refusal.
struct Rows<'a, E> {
    a: u32,
    vecs: &'a [E],
    nodes: &'a [Node],
}

/// A node as its parents read it: its bound and its row, which equal nodes
/// share.
#[derive(Clone, Copy)]
struct Node {
    bound: Bound,
    row: u32,
}

/// A tabulated level: its distinct rows and its nodes.
#[derive(Default)]
struct Tabled<E> {
    vecs: Vec<E>,
    nodes: Vec<Node>,
}

impl<E: Entry> Tabled<E> {
    fn rows(&self, a: u32) -> Rows<'_, E> {
        Rows { a, vecs: &self.vecs, nodes: &self.nodes }
    }
}

impl<E: Entry> Reader<E> for Rows<'_, E> {
    #[inline(always)]
    fn read(&self, side: EncodedChildRef) -> Option<(Val<E>, Bound)> {
        let n = ChildDecoder::structural().node(side).idx();
        let node = self.nodes[n];
        Some((Val::Node(node.row as usize), node.bound))
    }

    #[inline(always)]
    fn row(&self, n: usize) -> &[E] {
        &self.vecs[n << self.a..(n + 1) << self.a]
    }

    #[inline(always)]
    fn width(&self) -> usize {
        1 << self.a
    }

    fn rows(&self) -> usize {
        self.vecs.len() >> self.a
    }
}

impl<E: Entry> Reader<E> for Scalars<'_> {
    #[inline(always)]
    fn read(&self, side: EncodedChildRef) -> Option<(Val<E>, Bound)> {
        let x = self.count(side)?;
        let f = to_f64(x);
        Some((E::of(x).map_or(Val::Past, Val::One), Bound { sum: f, hi: f }))
    }

    fn row(&self, _: usize) -> &[E] {
        unreachable!("a summed side is a count")
    }

    #[inline(always)]
    fn width(&self) -> usize {
        1
    }

    fn rows(&self) -> usize {
        0
    }
}

enum Read<'a, E> {
    Rows(Rows<'a, E>),
    Scalars(Scalars<'a>),
}

/// How a row's products are computed, cheapest first; a row's bound says
/// which it needs.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Mode {
    /// Unchecked, every factor under `2^32`.
    Narrow,
    /// Unchecked.
    Wide,
    Checked,
    /// No products: the pass goes on with the bounds alone.
    Off,
}

/// A row's bound as its pairs add up: the sum of its entries, at least its
/// largest entry, and its largest factor `c * hi`.
#[derive(Clone, Copy, Default)]
struct RowSum {
    sum: f64,
    hi: f64,
    factor: f64,
}

/// Scratch for a row's pairs where they are not one slice of the level.
#[derive(Default)]
struct Scratch {
    pairs: Vec<ChildPair>,
    counts: Vec<PairCount>,
    run: Vec<PairCount>,
}

#[cold]
#[inline(never)]
fn wide_coefficient(column: Option<&CountColumn>, w: PairCount) -> Option<u128> {
    match column.expect("a wide word is a column's").value(w) {
        CountRead::Fast(x) => Some(x),
        CountRead::Big(_) => None,
    }
}

/// A row's pairs: their bound, and their products added into `row` in
/// `mode`, which becomes `Off` where they stop (a value past `E`, or an
/// overflow under `Checked`). `None` past `u128`.
#[inline(always)]
fn row_pass<E: Entry, L: Reader<E>, R: Reader<E>>(
    pairs: &[ChildPair],
    counts: Option<&[PairCount]>,
    column: Option<&CountColumn>,
    (l, r): (&L, &R),
    counted: bool,
    row: &mut [E],
    mode: &mut Mode,
) -> Option<RowSum> {
    let mut s = RowSum::default();
    for (k, p) in pairs.iter().enumerate() {
        let w = if counted { counts.map_or(1, |cs| cs[k]) } else { 1 };
        let c = if w < WIDE { u128::from(w) } else { wide_coefficient(column, w)? };
        let (x, bx) = l.read(p.left)?;
        let (z, bz) = r.read(p.right)?;
        let cf = to_f64(c);
        s.sum += cf * bx.sum * bz.sum;
        s.hi += cf * bx.hi * bz.hi;
        s.factor = larger(s.factor, cf * larger(bx.hi, bz.hi));
        if *mode == Mode::Off {
            continue;
        }
        let (ox, oz);
        let xs: &[E] = match x {
            Val::Node(n) => l.row(n),
            Val::One(e) => {
                ox = e;
                std::slice::from_ref(&ox)
            }
            Val::Past => {
                *mode = Mode::Off;
                continue;
            }
        };
        let zs: &[E] = match z {
            Val::Node(n) => r.row(n),
            Val::One(e) => {
                oz = e;
                std::slice::from_ref(&oz)
            }
            Val::Past => {
                *mode = Mode::Off;
                continue;
            }
        };
        let Some(ce) = E::of(c) else {
            *mode = Mode::Off;
            continue;
        };
        match *mode {
            Mode::Narrow => outer::<E, true>(row, xs, zs, ce),
            Mode::Wide => outer::<E, false>(row, xs, zs, ce),
            Mode::Checked => {
                if !outer_checked(row, xs, zs, ce) {
                    *mode = Mode::Off;
                }
            }
            Mode::Off => {}
        }
    }
    Some(s)
}

/// [`tabulate_level`], compiled again with [`avx2_fn`]'s features where
/// the processor has them: the products' 32-bit multiplies then run four
/// to an instruction, not two.
#[allow(clippy::too_many_arguments)]
fn tabulate_level_isa<E: Entry, L: Reader<E>, R: Reader<E>, const GATHER: bool>(
    lim: &Limits,
    level: &TddLevel,
    sides: (&L, &R),
    shape: (u32, bool, bool),
    out: &mut Tabled<E>,
    products: &mut bool,
    scratch: &mut Scratch,
) -> Result<Option<Refusal>, OperationError> {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if let Some(avx2) = Avx2::detect() {
        // Safety: an `Avx2` exists only where the processor has the
        // features `avx2_tabulate_level` enables.
        return unsafe { avx2_tabulate_level::<E, L, R, GATHER>(avx2, lim, level, sides, shape, out, products, scratch) };
    }
    tabulate_level::<E, L, R, GATHER>(lim, level, sides, shape, out, products, scratch)
}

avx2_fn! {
    /// [`tabulate_level`] compiled with [`avx2_fn`]'s features.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn avx2_tabulate_level<E: Entry, L: Reader<E>, R: Reader<E>, const GATHER: bool>(
        _avx2: Avx2,
        lim: &Limits,
        level: &TddLevel,
        sides: (&L, &R),
        shape: (u32, bool, bool),
        out: &mut Tabled<E>,
        products: &mut bool,
        scratch: &mut Scratch,
    ) -> Result<Option<Refusal>, OperationError> {
        tabulate_level::<E, L, R, GATHER>(lim, level, sides, shape, out, products, scratch)
    }
}

/// A row's pairs gathered by their right side: per right row met, the sum
/// of `c * x` over its pairs, so the row costs one outer product a distinct
/// right side, not one a pair.
struct Groups<E> {
    /// Per row of the right child, its group in the row under way, or
    /// `u32::MAX`.
    of: Vec<u32>,
    /// Per group, its right row and a bound on its sum's entries.
    zs: Vec<(u32, f64)>,
    acc: Vec<E>,
    /// Pairs and groups so far on the level, which stops gathering where
    /// right sides seldom repeat.
    pairs: u64,
    groups: u64,
}

impl<E: Entry> Groups<E> {
    fn new(lim: &Limits, rows: usize) -> Result<Self, OperationError> {
        let mut of = Vec::new();
        lim.try_resize(&mut of, rows, u32::MAX)?;
        Ok(Groups { of, zs: Vec::new(), acc: Vec::new(), pairs: 0, groups: 0 })
    }

    /// Whether a row of `pairs` pairs is gathered: one of two or more, on
    /// a level where four pairs share a right side on average (judged
    /// after its first 512 pairs). Measured on model counting, gathering
    /// costs more than it saves where they share less.
    fn pays(&self, pairs: usize) -> bool {
        pairs >= 2 && (self.pairs < 512 || 4 * self.groups <= self.pairs)
    }
}

/// [`row_pass`] for a right side read as rows, gathered by right row
/// ([`Groups`]), in mode `Narrow` or `Wide`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn row_pass_grouped<E: Entry, L: Reader<E>, R: Reader<E>>(
    pairs: &[ChildPair],
    counts: Option<&[PairCount]>,
    column: Option<&CountColumn>,
    (l, r): (&L, &R),
    counted: bool,
    row: &mut [E],
    mode: &mut Mode,
    g: &mut Groups<E>,
) -> Option<RowSum> {
    let mut s = RowSum::default();
    let wl = l.width();
    for (k, p) in pairs.iter().enumerate() {
        let w = if counted { counts.map_or(1, |cs| cs[k]) } else { 1 };
        let c = if w < WIDE { u128::from(w) } else { wide_coefficient(column, w)? };
        let (x, bx) = l.read(p.left)?;
        let (z, bz) = r.read(p.right)?;
        let cf = to_f64(c);
        s.sum += cf * bx.sum * bz.sum;
        s.hi += cf * bx.hi * bz.hi;
        s.factor = larger(s.factor, cf * larger(bx.hi, bz.hi));
        if *mode == Mode::Off {
            continue;
        }
        let ox;
        let xs: &[E] = match x {
            Val::Node(n) => l.row(n),
            Val::One(e) => {
                ox = e;
                std::slice::from_ref(&ox)
            }
            Val::Past => {
                *mode = Mode::Off;
                continue;
            }
        };
        let Val::Node(zn) = z else { unreachable!("a right side read as rows") };
        let Some(ce) = E::of(c) else {
            *mode = Mode::Off;
            continue;
        };
        let mut gi = g.of[zn] as usize;
        if gi == u32::MAX as usize {
            gi = g.zs.len();
            g.of[zn] = gi as u32;
            g.zs.push((zn as u32, 0.0));
            g.acc.resize(g.acc.len() + wl, E::default());
        }
        g.zs[gi].1 += cf * bx.hi;
        let acc = &mut g.acc[gi * wl..(gi + 1) * wl];
        if *mode == Mode::Narrow { axpy::<E, true>(acc, xs, ce) } else { axpy::<E, false>(acc, xs, ce) }
    }
    g.pairs += pairs.len() as u64;
    g.groups += g.zs.len() as u64;
    for (gi, &(zn, hi)) in g.zs.iter().enumerate() {
        g.of[zn as usize] = u32::MAX;
        if *mode == Mode::Off {
            continue;
        }
        let (t, z) = (&g.acc[gi * wl..(gi + 1) * wl], r.row(zn as usize));
        // Narrow needs each sum under 2^32 as well; Wide wraps exactly.
        if *mode == Mode::Narrow && hi * (1.0 + MARGIN) < 4294967296.0 {
            outer::<E, true>(row, t, z, E::ONE);
        } else {
            outer::<E, false>(row, t, z, E::ONE);
        }
    }
    g.zs.clear();
    g.acc.clear();
    Some(s)
}


/// The rows of `level`, each in the arithmetic the row before needed: its
/// nodes into `out`, and while `products` their vectors, each distinct one
/// stored once at the root and at a level of [`SHARED_ROWS`] entries or
/// more (every level in the forced mode). A row whose bound needs more is
/// computed again. Returns the refusal, if any.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tabulate_level<E: Entry, L: Reader<E>, R: Reader<E>, const GATHER: bool>(
    lim: &Limits,
    level: &TddLevel,
    sides: (&L, &R),
    (au, root, trusted): (u32, bool, bool),
    out: &mut Tabled<E>,
    products: &mut bool,
    scratch: &mut Scratch,
) -> Result<Option<Refusal>, OperationError> {
    let mut set = RowSet::new(1 << au);
    let shared = root || level.slot_count() << au >= SHARED_ROWS || forced();
    // Room for every row, touched only as distinct rows fill it.
    if *products {
        lim.reserve_exact(&mut out.vecs, level.slot_count() << au)?;
    }
    let column = level.pair_counts_column();
    let stored = level.stored_counted();
    let nodes = stored.map_or(&[][..], |s| s.nodes());
    let spread = f64::from(au).exp2();
    let mut prev = Mode::Narrow;
    let mut groups = Groups::<E>::new(lim, if GATHER && *products { sides.1.rows() } else { 0 })?;
    let pass = |pairs: &[ChildPair], counts: Option<&[PairCount]>, row: &mut [E], mode: &mut Mode| {
        if column.is_some() { row_pass(pairs, counts, column, sides, true, row, mode) } else { row_pass(pairs, counts, column, sides, false, row, mode) }
    };
    let gathered = |pairs: &[ChildPair], counts: Option<&[PairCount]>, row: &mut [E], mode: &mut Mode, g: &mut Groups<E>| {
        if column.is_some() {
            row_pass_grouped(pairs, counts, column, sides, true, row, mode, g)
        } else {
            row_pass_grouped(pairs, counts, column, sides, false, row, mode, g)
        }
    };
    for i in 0..level.slot_count() {
        let (pairs, counts) = match (stored, nodes.get(i)) {
            (Some(s), Some(node)) => {
                let pairs = s.of(node);
                (pairs, column.zip(level.arena_range(node.kind())).map(|(c, at)| c.run_of(at.start, pairs.len(), &mut scratch.run)))
            }
            _ => {
                scratch.pairs.clear();
                scratch.counts.clear();
                for (p, w) in level.counted_pairs_of_idx(i) {
                    lim.try_push(&mut scratch.pairs, p)?;
                    lim.try_push(&mut scratch.counts, w)?;
                }
                (&scratch.pairs[..], Some(&scratch.counts[..]))
            }
        };
        let want = if *products { prev } else { Mode::Off };
        let at = (set.rows as usize) << au;
        if *products && out.vecs.len() < at + (1 << au) {
            out.vecs.resize(at + (1 << au), E::default());
        }
        let row = if *products { &mut out.vecs[at..at + (1 << au)] } else { &mut [] };
        let mut mode = want;
        let gather = GATHER && matches!(mode, Mode::Narrow | Mode::Wide) && groups.pays(pairs.len());
        let s = if gather { gathered(pairs, counts, row, &mut mode, &mut groups) } else { pass(pairs, counts, row, &mut mode) };
        let Some(s) = s else { return Ok(Some(Refusal::Overflow)) };
        if s.sum.is_nan() {
            return Ok(Some(Refusal::Overflow));
        }
        let hi = s.hi.min(s.sum);
        // At most the largest entry: the mean of the row's 2^au.
        let lo = s.sum / spread * (1.0 - MARGIN);
        if trusted && lo >= E::END {
            if lo >= u128::END {
                return Ok(Some(Refusal::Overflow));
            }
            mode = Mode::Off;
        }
        // Counts are integers, so a sum of products is 0 exactly when
        // every entry is.
        if root && s.sum == 0.0 {
            return Ok(Some(Refusal::Zero));
        }
        let need = if !trusted || larger(s.factor, hi) * (1.0 + MARGIN) >= E::END {
            Mode::Checked
        } else if s.factor * (1.0 + MARGIN) < 4294967296.0 {
            Mode::Narrow
        } else {
            Mode::Wide
        };
        if mode != Mode::Off && need > want {
            row.fill(E::default());
            mode = need;
            if GATHER && matches!(mode, Mode::Narrow | Mode::Wide) && groups.pays(pairs.len()) {
                gathered(pairs, counts, row, &mut mode, &mut groups);
            } else {
                pass(pairs, counts, row, &mut mode);
            }
        }
        let row = if mode == Mode::Off {
            *products = false;
            u32::MAX
        } else {
            prev = need;
            if shared {
                set.place(lim, &mut out.vecs)?
            } else {
                set.rows += 1;
                set.rows - 1
            }
        };
        out.nodes.push(Node { bound: Bound { sum: s.sum, hi }, row });
    }
    out.vecs.truncate((set.rows as usize) << au);
    out.vecs.shrink_to_fit();
    Ok(None)
}

/// Entries of a level's vectors from which its equal rows are stored once.
/// Below it, hashing the rows costs more than the memory is worth; the
/// bar is a choice, a quarter of the largest level seen (`2^28` entries).
const SHARED_ROWS: usize = 1 << 26;

/// The narrowest level whose rows gather their pairs by right side
/// ([`Groups`]) where the sides repeat; below it, measured on model
/// counting, the products are too few to pay for gathering.
const GATHER_AU: u32 = 6;

/// The distinct rows of a level as its pass writes them, row `k` at
/// `k * width` of the level's vector: an open-addressing table of cells
/// `tag << 32 | (k + 1)`, `tag` the row's hash, which also picks the cell.
struct RowSet {
    width: usize,
    rows: u32,
    cells: Vec<u64>,
}

impl RowSet {
    fn new(width: usize) -> Self {
        RowSet { width, rows: 0, cells: Vec::new() }
    }

    /// The row of the entries just written past the rows held: a new row
    /// where no equal row is held, else the equal row, the entries cleared.
    fn place<E: Entry>(&mut self, lim: &Limits, vecs: &mut [E]) -> Result<u32, OperationError> {
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        let w = self.width;
        let start = self.rows as usize * w;
        let row = &vecs[start..start + w];
        let (two, rest) = row.as_chunks::<2>();
        let pairs = two.iter().fold(0u64, |h, [a, b]| (h ^ a.bits() ^ b.bits().rotate_left(32)).wrapping_mul(K));
        let tag = rest.iter().fold(pairs, |h, &x| (h ^ x.bits()).wrapping_mul(K)) >> 32;
        if 2 * (self.rows as usize + 1) > self.cells.len() {
            self.grow(lim)?;
        }
        let mask = self.cells.len() - 1;
        let mut i = tag as usize & mask;
        loop {
            let c = self.cells[i];
            if c == 0 {
                self.cells[i] = tag << 32 | (u64::from(self.rows) + 1);
                self.rows += 1;
                return Ok(self.rows - 1);
            }
            if c >> 32 == tag {
                let s0 = (c as u32 - 1) as usize * w;
                let (held, new) = vecs[s0..].split_at_mut(start - s0);
                if held[..w].iter().zip(&new[..w]).all(|(x, y)| x == y) {
                    for x in &mut new[..w] {
                        *x = E::default();
                    }
                    return Ok(c as u32 - 1);
                }
            }
            i = (i + 1) & mask;
        }
    }

    #[cold]
    fn grow(&mut self, lim: &Limits) -> Result<(), OperationError> {
        let len = (2 * self.cells.len()).max(64);
        let mut cells: Vec<u64> = Vec::new();
        lim.try_resize(&mut cells, len, 0)?;
        for &c in self.cells.iter().filter(|&&c| c != 0) {
            let mut i = (c >> 32) as usize & (len - 1);
            while cells[i] != 0 {
                i = (i + 1) & (len - 1);
            }
            cells[i] = c;
        }
        self.cells = cells;
        Ok(())
    }
}

/// One pass over the pairs at and under `t`, the levels `order` as
/// [`subtree_levels`] lists them, bottom-up, each row's products
/// and bound together. Once a value needs more than `E`, the pass goes on
/// with the bounds alone and ends `Wide`, unless they refuse: an entry past
/// `u128` is often certain only near the root, and the bounds find it at a
/// fraction of a tabulation's cost. A pass that takes over from a narrower
/// one starts at `start`'s level, with the levels under it tabulated.
fn tabulate_in<E: Entry>(
    tdd: &Tdd,
    lim: &Limits,
    order: &[VtreeIdx],
    t: VtreeIdx,
    a: &[u32],
    start: Option<Resume<E>>,
) -> Result<Tabulation<E>, OperationError> {
    let mut products = true;
    let mut resume = None;
    let vtree = &tdd.vtree;
    let at = positions(tdd, lim, order)?;
    debug_assert_eq!(order.last(), Some(&t), "the root comes last");
    let (first, mut tabled) = match start {
        Some(r) => (r.at, r.tabled),
        None => {
            let mut tabled: Vec<Option<Tabled<E>>> = Vec::new();
            lim.reserve_exact(&mut tabled, order.len())?;
            tabled.resize_with(order.len(), || None);
            (0, tabled)
        }
    };
    let pairs: u64 = order.iter().map(|u| tdd.levels[u.idx()].live_pairs() as u64).sum();
    let trusted = pairs < 1 << 31;
    let leaves: [E; 6] = std::array::from_fn(|k| E::of(leaf_vector(LeafLabel::from_idx(k / 2))[k % 2]).expect("0 and 1 fit"));
    let leaf_nodes: [Node; 3] = std::array::from_fn(|i| Node { bound: Bound::exact(&leaf_vector(LeafLabel::from_idx(i))), row: i as u32 });
    let mut scratch = Scratch::default();
    for (i, &u) in order.iter().enumerate().skip(first) {
        let (l, r) = vtree.children(u);
        // A table root's rows, read by its parent alone.
        let mut tables: [Option<Tabled<E>>; 2] = [None, None];
        for (side, c) in [l, r].into_iter().enumerate() {
            if kind(tdd, c) == Kind::Root {
                let Some(tab) = read_table::<E>(tdd, lim, c, a[c.idx()])? else {
                    // Levels tabulated since products stopped hold no rows.
                    let resume = if products { Resume::of(lim, i, &tabled)? } else { resume };
                    return Ok(Tabulation::Wide(resume));
                };
                tables[side] = Some(tab);
            }
        }
        let au = a[u.idx()];
        let level = &tdd.levels[u.idx()];
        let mut out = Tabled::default();
        lim.reserve_exact(&mut out.nodes, level.slot_count())?;
        let reader = |side: usize, c: VtreeIdx| match kind(tdd, c) {
            Kind::Live => Read::Rows(Rows { a: 1, vecs: &leaves[..], nodes: &leaf_nodes[..] }),
            Kind::Summed => Read::Scalars(Scalars::of(tdd, c)),
            _ => {
                let tab = match &tables[side] {
                    Some(tab) => tab,
                    None => tabled[at[i][side] as usize].as_ref().expect("a child is tabulated first"),
                };
                Read::Rows(tab.rows(a[c.idx()]))
            }
        };
        let shape = (au, u == t, trusted);
        let (o, p, s) = (&mut out, &mut products, &mut scratch);
        let refused = match (reader(0, l), reader(1, r)) {
            (Read::Rows(x), Read::Rows(z)) if au >= GATHER_AU => tabulate_level_isa::<E, _, _, true>(lim, level, (&x, &z), shape, o, p, s)?,
            (Read::Rows(x), Read::Rows(z)) => tabulate_level_isa::<E, _, _, false>(lim, level, (&x, &z), shape, o, p, s)?,
            (Read::Rows(x), Read::Scalars(z)) => tabulate_level_isa::<E, _, _, false>(lim, level, (&x, &z), shape, o, p, s)?,
            (Read::Scalars(x), Read::Rows(z)) => tabulate_level_isa::<E, _, _, false>(lim, level, (&x, &z), shape, o, p, s)?,
            (Read::Scalars(x), Read::Scalars(z)) => tabulate_level_isa::<E, _, _, false>(lim, level, (&x, &z), shape, o, p, s)?,
        };
        if let Some(why) = refused {
            return Ok(Tabulation::Refused(why));
        }
        if !products && resume.is_none() {
            resume = Resume::of(lim, i, &tabled)?;
        }
        // The children's vectors are read by this level alone.
        for k in at[i] {
            if k != NO_LEVEL {
                tabled[k as usize] = None;
            }
        }
        tabled[i] = Some(out);
    }
    if !products {
        return Ok(Tabulation::Wide(resume));
    }
    Ok(Tabulation::Done(tabled.pop().flatten().expect("the root is tabulated")))
}

/// A child of a level of `order` that is not in it.
const NO_LEVEL: u32 = u32::MAX;

/// The positions in `order`, the structural levels under a root as
/// [`subtree_levels`] lists them, of each level's left and right child;
/// [`NO_LEVEL`] for a child of another kind. Sized by `order`, not by the
/// vtree: the function merge keys many small subtrees in every reduction.
fn positions(tdd: &Tdd, lim: &Limits, order: &[VtreeIdx]) -> Result<Vec<[u32; 2]>, OperationError> {
    let mut at: Vec<[u32; 2]> = Vec::new();
    lim.reserve_exact(&mut at, order.len())?;
    // Where each level's subtree starts: `order` lists a subtree's left
    // subtree, then its right subtree, then its root.
    let mut first: Vec<u32> = Vec::new();
    lim.reserve_exact(&mut first, order.len())?;
    for (i, &u) in order.iter().enumerate() {
        let (l, r) = tdd.vtree.children(u);
        let i = i as u32;
        let right = if kind(tdd, r) == Kind::Structural { i.wrapping_sub(1) } else { NO_LEVEL };
        let left = match kind(tdd, l) == Kind::Structural {
            false => NO_LEVEL,
            true if right == NO_LEVEL => i.wrapping_sub(1),
            true => first[right as usize].wrapping_sub(1),
        };
        assert!(left == NO_LEVEL || order.get(left as usize) == Some(&l), "left child of {} out of place", u.idx());
        assert!(right == NO_LEVEL || order.get(right as usize) == Some(&r), "right child of {} out of place", u.idx());
        first.push(match (left, right) {
            (NO_LEVEL, NO_LEVEL) => i,
            (NO_LEVEL, right) => first[right as usize],
            (left, _) => first[left as usize],
        });
        at.push([left, right]);
    }
    Ok(at)
}

/// The vectors and bounds of table root `c`'s slots; `None` where a value
/// fits `u128` but not the entry type. A slot holding a value past `u128`
/// gets a NaN bound, so reading it refuses.
fn read_table<E: Entry>(tdd: &Tdd, lim: &Limits, c: VtreeIdx, ac: u32) -> Result<Option<Tabled<E>>, OperationError> {
    let tab = tdd.levels[c.idx()].table().expect("a table root");
    let width = 1usize << ac;
    let mut v: Vec<E> = Vec::new();
    lim.reserve_exact(&mut v, tab.words.len())?;
    let mut nodes: Vec<Node> = Vec::new();
    lim.reserve_exact(&mut nodes, tab.slots as usize)?;
    let mut slot = vec![0u128; width];
    for words in tab.words.chunks_exact(width) {
        let mut big = false;
        for (x, &w) in slot.iter_mut().zip(words) {
            *x = match table_value(w, tab.wide.as_ref()) {
                Count::Fast(y) => y,
                Count::Big(_) => {
                    big = true;
                    0
                }
            };
            let Some(e) = E::of(*x) else { return Ok(None) };
            v.push(e);
        }
        let bound = if big { Bound { sum: f64::NAN, hi: f64::NAN } } else { Bound::exact(&slot) };
        nodes.push(Node { bound, row: nodes.len() as u32 });
    }
    Ok(Some(Tabled { vecs: v, nodes }))
}

/// `row += c * (l outer r)`, where the row's bound rules out overflow;
/// with `NARROW`, every factor is also under `2^32`.
#[inline(always)]
fn outer<E: Entry, const NARROW: bool>(row: &mut [E], l: &[E], r: &[E], c: E) {
    let mul = |a: E, b: E| if NARROW { a.nmul(b) } else { a.wmul(b) };
    match (l.len(), r.len()) {
        (_, 1) => axpy::<E, NARROW>(row, l, mul(c, r[0])),
        (1, _) => axpy::<E, NARROW>(row, r, mul(c, l[0])),
        (_, 2) => outer_n::<E, NARROW, 2>(row, l, r, c),
        (_, 4) => outer_n::<E, NARROW, 4>(row, l, r, c),
        (_, 8) => outer_n::<E, NARROW, 8>(row, l, r, c),
        (_, w) => {
            for (o, &x) in row.chunks_exact_mut(w).zip(l) {
                axpy::<E, NARROW>(o, r, mul(c, x));
            }
        }
    }
}

/// [`outer`] where `r` has `N` entries.
#[inline(always)]
fn outer_n<E: Entry, const NARROW: bool, const N: usize>(row: &mut [E], l: &[E], r: &[E], c: E) {
    let r: &[E; N] = r.try_into().expect("r has N entries");
    let (rows, _) = row.as_chunks_mut::<N>();
    for (o, &x) in rows.iter_mut().zip(l) {
        let s = if NARROW { c.nmul(x) } else { c.wmul(x) };
        if s != E::default() {
            axpy_n::<E, NARROW, N>(o, r, s);
        }
    }
}

#[inline(always)]
fn axpy<E: Entry, const NARROW: bool>(row: &mut [E], v: &[E], s: E) {
    if s == E::default() {
        return;
    }
    if s == E::ONE {
        for (o, &x) in row.iter_mut().zip(v) {
            *o = o.wadd(x);
        }
        return;
    }
    for (o, &x) in row.iter_mut().zip(v) {
        *o = o.wadd(if NARROW { s.nmul(x) } else { s.wmul(x) });
    }
}

#[inline(always)]
fn axpy_n<E: Entry, const NARROW: bool, const N: usize>(row: &mut [E; N], v: &[E; N], s: E) {
    for (o, &x) in row.iter_mut().zip(v) {
        *o = o.wadd(if NARROW { s.nmul(x) } else { s.wmul(x) });
    }
}

/// `row += c * (l outer r)` with every step checked; false on overflow.
fn outer_checked<E: Entry>(row: &mut [E], l: &[E], r: &[E], c: E) -> bool {
    for (o, &x) in row.chunks_exact_mut(r.len()).zip(l) {
        if x == E::default() {
            continue;
        }
        let Some(cx) = E::mul(c, x) else { return false };
        for (slot, &z) in o.iter_mut().zip(r) {
            let Some(v) = E::mul_add(*slot, cx, z) else { return false };
            *slot = v;
        }
    }
    true
}

pub(crate) fn is_under(vtree: &Vtree, mut u: VtreeIdx, t: VtreeIdx) -> bool {
    while let Some(p) = vtree.node(u).parent() {
        if p == t {
            return true;
        }
        u = p;
    }
    false
}

/// Clear the levels strictly under table root `t` to the table form: own
/// nodes take the table state with no slots, summed-out levels drop their
/// store, variable leaves stay.
fn clear_under(tdd: &mut Tdd, t: VtreeIdx) {
    let vtree = std::sync::Arc::clone(&tdd.vtree);
    let under: Vec<VtreeIdx> = vtree.bottomup().filter(|&u| is_under(&vtree, u, t)).collect();
    for u in under {
        let level = &mut tdd.levels[u.idx()];
        if level.is_marginal() {
            level.become_marginal(Vec::new(), None);
        } else if !vtree.node(u).is_leaf() {
            level.become_table(TableState::default());
        }
    }
}

impl Tdd {
    /// Whether any level holds a table.
    pub fn has_tables(&self) -> bool {
        self.levels.iter().any(crate::diagram::level::TddLevel::is_table)
    }

    /// The words the table levels store.
    pub fn table_words(&self) -> usize {
        self.levels.iter().filter_map(|l| l.table()).map(|t| t.words.len()).sum()
    }

    /// The table roots.
    pub(crate) fn table_roots(&self) -> Vec<VtreeIdx> {
        self.vtree.bottomup().filter(|&t| kind(self, t) == Kind::Root).collect()
    }
}

/// What one tabulation pass did.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Tabulated {
    pub(crate) roots: u64,
    pub(crate) pairs: u64,
    pub(crate) words: u64,
    /// Nodes at the roots before interning, and slots after it.
    pub(crate) nodes: u64,
    pub(crate) slots: u64,
    /// Of `pairs`, those [`Limits::in_expanded_range`] holds.
    pub(crate) reexpanded: u64,
}


/// The tabulation pass of the reduction driver: convert the subtrees the
/// cut chooses. A subtree whose entries pass `u128` or that holds a node
/// denoting zero is left as it is.
///
/// No table root is chosen at or under a root of `keyed`, nor above one
/// unless its subtree holds more than the function merge's most pairs:
/// measured on model counting, a merged subtree costs less kept as pairs
/// than as a table, and a region too large for the merge gains from one.
pub(crate) fn tabulate(eng: &Engine, tdd: &mut Tdd, knob: TableRegions, keyed: &[VtreeIdx]) -> Result<Tabulated, OperationError> {
    let mut done = Tabulated::default();
    if !tdd.has_marginal_level() || tdd.is_zero() || tdd.is_one() {
        return Ok(done);
    }
    let lim = eng.limits();
    let a = live_counts(tdd);
    for t in choose_roots(tdd, knob, &a, keyed) {
        // A table is optional: a refused reservation skips it, and every
        // fallible step comes before the root's first write.
        match tabulate_root(tdd, lim, t, &a, &mut done) {
            Err(OperationError::OverBudget) => continue,
            other => other?,
        }
    }
    Ok(done)
}

fn tabulate_root(tdd: &mut Tdd, lim: &Limits, t: VtreeIdx, a: &[u32], done: &mut Tabulated) -> Result<(), OperationError> {
    let Some((table, remap)) = tabulate_at(tdd, lim, t, a)? else { return Ok(()) };
    let width = 1usize << a[t.idx()];
    let n = remap.len();
    #[cfg(debug_assertions)]
    let before = tdd.model_count();
    let (replaced, reexpanded) = replaced_pairs(tdd, lim, t);
    tdd.levels.forget_pair_total();
    tdd.merge_level_nodes(lim, t, &remap)?;
    clear_under(tdd, t);
    done.roots += 1;
    done.pairs += replaced;
    done.reexpanded += reexpanded;
    done.words += table.words.len() as u64;
    done.nodes += n as u64;
    done.slots += (table.words.len() / width) as u64;
    tdd.levels[t.idx()].become_table(table);
    #[cfg(debug_assertions)]
    assert_eq!(before, tdd.model_count(), "tabulation at {} changed the count", t.idx());
    Ok(())
}

/// The pairs at structural levels at and under `t`, and of them those at
/// levels [`Limits::in_expanded_range`] holds.
fn replaced_pairs(tdd: &Tdd, lim: &Limits, t: VtreeIdx) -> (u64, u64) {
    let home = tdd.vtree.link_home();
    let (mut all, mut again) = (0, 0);
    for u in subtree_levels(tdd, t) {
        let pairs = tdd.levels[u.idx()].live_pairs() as u64;
        all += pairs;
        if let Some(home) = home
            && lim.in_expanded_range(home_address(home), &home.rank_range(tdd.vtree.home_node(u)))
        {
            again += pairs;
        }
    }
    (all, again)
}

/// Equal for every vtree on one home.
fn home_address(home: &crate::vtree::Home) -> usize {
    std::ptr::from_ref::<Vtree>(home) as usize
}

/// Drop the slots of each table root its parent no longer references,
/// compacting the words and renaming the parent's sides.
pub(crate) fn prune_table_slots(lim: &Limits, tdd: &mut Tdd) -> Result<(), OperationError> {
    for t in tdd.table_roots() {
        // Optional work: a refused reservation keeps the root's slots, and
        // the parent is renamed before any word moves.
        match prune_root_slots(lim, tdd, t) {
            Err(OperationError::OverBudget) => continue,
            other => other?,
        }
    }
    Ok(())
}

fn prune_root_slots(lim: &Limits, tdd: &mut Tdd, t: VtreeIdx) -> Result<(), OperationError> {
    // The output names a slot of its level that no parent pair does.
    if t == tdd.output.vtree {
        return Ok(());
    }
    let Some(p) = tdd.vtree.node(t).parent() else { return Ok(()) };
    let left = tdd.vtree.children(p).0 == t;
    let slots = tdd.levels[t.idx()].slot_count();
    let mut remap: Vec<u32> = Vec::new();
    lim.try_resize(&mut remap, slots, u32::MAX)?;
    let parent = &tdd.levels[p.idx()];
    for i in 0..parent.slot_count() {
        for (pair, _) in parent.counted_pairs_of_idx(i) {
            let side = if left { pair.left } else { pair.right };
            remap[side.0 as usize] = 0;
        }
    }
    if remap.iter().all(|&r| r == 0) {
        return Ok(());
    }
    let mut kept = 0u32;
    for r in &mut remap {
        if *r != u32::MAX {
            *r = kept;
            kept += 1;
        }
    }
    tdd.merge_level_nodes(lim, t, &remap)?;
    let width = 1usize << live_under(tdd, t);
    let tab = tdd.levels[t.idx()].table_mut().expect("a table root");
    for (s, &r) in remap.iter().enumerate() {
        if r != u32::MAX {
            tab.words.copy_within(s * width..(s + 1) * width, r as usize * width);
        }
    }
    tab.words.truncate(kept as usize * width);
    tab.retired = tab.retired.saturating_add(tab.slots - kept);
    tab.slots = kept;
    Ok(())
}

/// Per table root, the sum of each slot's words: its model count over the
/// leaves under the root.
pub(crate) fn slot_sums(tdd: &Tdd, t: VtreeIdx, a: u32) -> impl Iterator<Item = Count> + '_ {
    let tab = tdd.levels[t.idx()].table().expect("a table root");
    let width = 1usize << a;
    tab.words.chunks(width.max(1)).map(move |ws| {
        let mut fast: u128 = 0;
        let mut big: Option<num_bigint::BigUint> = None;
        for &w in ws {
            match table_value(w, tab.wide.as_ref()) {
                Count::Fast(x) => match fast.checked_add(x) {
                    Some(s) => fast = s,
                    None => *big.get_or_insert_with(Default::default) += x,
                },
                Count::Big(b) => *big.get_or_insert_with(Default::default) += b,
            }
        }
        match big {
            None => Count::from_u128(fast),
            Some(b) => crate::diagram::level::count_of(b + fast),
        }
    })
}

/// The live variable leaves under `t`.
pub(crate) fn live_under(tdd: &Tdd, t: VtreeIdx) -> u32 {
    live_counts(tdd)[t.idx()]
}

impl Engine {
    /// Expand every table level of `f` back to nodes and pairs: each own
    /// node under a table root gets the minterms of its variable leaves,
    /// each slot one pair per nonzero entry with the entry as its
    /// coefficient. The result is valid and not reduced.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when a reservation is refused; the
    /// diagram is then dropped.
    pub fn expand_tables(&self, mut f: Tdd) -> Result<Tdd, OperationError> {
        expand_tables_in(self.limits(), &mut f)?;
        Ok(f)
    }
}

/// [`Engine::expand_tables`] in place; returns the words it expanded.
pub(crate) fn expand_tables_in(lim: &Limits, tdd: &mut Tdd) -> Result<u64, OperationError> {
    let roots = tdd.table_roots();
    expand_roots(lim, tdd, &roots)
}

/// The table roots of `f` under which `g` has a leaf, a variable or a
/// region, in the home's rank order: the tables a conjunction with `g` reads.
pub(crate) fn touched_roots(f: &Tdd, g: &Tdd) -> Vec<VtreeIdx> {
    let mut roots = f.table_roots();
    if roots.is_empty() || g.vtree.num_nodes() == 0 {
        roots.clear();
        return roots;
    }
    let Some(home) = f.vtree.link_home() else { return roots };
    let gv = &g.vtree;
    let ranges: Vec<std::ops::Range<u32>> =
        gv.bottomup().filter(|&l| gv.node(l).is_leaf()).map(|l| home.rank_range(gv.home_node(l))).collect();
    roots.retain(|&t| {
        let r = home.rank_range(f.vtree.home_node(t));
        ranges.iter().any(|q| q.start < r.end && r.start < q.end)
    });
    roots
}

/// `f` with the tables a conjunction with `g` reads expanded, cloned only
/// where it has one, and the tables it leaves counted as carried.
pub(crate) fn expanded_against<'a>(
    eng: &Engine,
    f: std::borrow::Cow<'a, Tdd>,
    g: &Tdd,
) -> Result<std::borrow::Cow<'a, Tdd>, OperationError> {
    let lim = eng.limits();
    if !f.has_tables() {
        return Ok(f);
    }
    let roots = touched_roots(&f, g);
    let all = f.table_roots().len() as u64;
    lim.note_tables(|s| s.carried += all - roots.len() as u64);
    if roots.is_empty() {
        return Ok(f);
    }
    lim.note_tables(|s| s.expanded_for_operand += roots.len() as u64);
    expand_and_trim(eng, f, &roots, &g.vtree)
}

/// `f` with each table root expanded whose image on `into`, a projection of
/// `f`'s home holding its leaves, holds a leaf `f` lacks, so that a
/// placement onto `into` moves only tables whose subtree it keeps as is.
/// Refused, `f` comes back as it was given.
#[expect(clippy::result_large_err, reason = "the refusal hands back what it was given")]
pub(crate) fn expanded_for_placement<'a>(
    eng: &Engine,
    f: std::borrow::Cow<'a, Tdd>,
    into: &Vtree,
) -> Result<std::borrow::Cow<'a, Tdd>, (OperationError, std::borrow::Cow<'a, Tdd>)> {
    if !f.has_tables() {
        return Ok(f);
    }
    let mut roots = f.table_roots();
    if let Some(home) = f.vtree.link_home() {
        let starts: Vec<u32> =
            into.bottomup().filter(|&l| into.node(l).is_leaf()).map(|l| home.rank_range(into.home_node(l)).start).collect();
        let vtree = &f.vtree;
        roots.retain(|&t| {
            let r = home.rank_range(vtree.home_node(t));
            let own = vtree.bottomup().filter(|&u| vtree.node(u).is_leaf() && is_under(vtree, u, t)).count();
            starts.iter().filter(|&&s| r.contains(&s)).count() > own
        });
    }
    if roots.is_empty() {
        return Ok(f);
    }
    eng.limits().note_tables(|s| s.expanded_for_operand += roots.len() as u64);
    match expand_and_trim(eng, std::borrow::Cow::Borrowed(&*f), &roots, into).map(std::borrow::Cow::into_owned) {
        Ok(expanded) => Ok(std::borrow::Cow::Owned(expanded)),
        Err(e) => Err((e, f)),
    }
}

/// `f` with `roots` expanded, an own node left with only summed leaves under
/// it trimmed to a region when `f` is to be placed onto `other`.
fn expand_and_trim<'a>(
    eng: &Engine,
    f: std::borrow::Cow<'a, Tdd>,
    roots: &[VtreeIdx],
    other: &Vtree,
) -> Result<std::borrow::Cow<'a, Tdd>, OperationError> {
    let lim = eng.limits();
    let mut f = f.into_owned();
    expand_roots(lim, &mut f, roots)?;
    // An own node with only summed leaves under it comes back an internal
    // summed level, which a placement onto `other` refuses: it becomes a
    // region, as a sum-out leaves it.
    let vtree = std::sync::Arc::clone(&f.vtree);
    let summed_inside = |u: VtreeIdx| {
        !vtree.node(u).is_leaf() && f.levels[u.idx()].is_marginal() && roots.iter().any(|&t| is_under(&vtree, u, t))
    };
    if !std::ptr::eq(&*vtree, other)
        && let Some(home) = vtree.home()
        && vtree.bottomup().any(summed_inside)
    {
        crate::reduce::trim_summed(eng, &mut f, &home)?;
    }
    Ok(std::borrow::Cow::Owned(f))
}

/// Before a sum-out over `maximal` (as [`crate::marginal::sum_out`] takes
/// it): fold each table under a maximal node to a count column, expand each
/// table a maximal node lies strictly inside and sums a live leaf of, and
/// return `maximal` without the nodes inside a table that sum no live leaf.
pub(crate) fn sum_out_tables(eng: &Engine, tdd: &mut Tdd, maximal: &[VtreeIdx]) -> Result<Vec<VtreeIdx>, OperationError> {
    let lim = eng.limits();
    let mut kept = Vec::new();
    lim.reserve_exact(&mut kept, maximal.len())?;
    kept.extend_from_slice(maximal);
    let roots = tdd.table_roots();
    if roots.is_empty() {
        return Ok(kept);
    }
    let vtree = std::sync::Arc::clone(&tdd.vtree);
    let at_or_under = |u: VtreeIdx, t: VtreeIdx| u == t || is_under(&vtree, u, t);
    let mut expand = Vec::new();
    for t in roots {
        if maximal.iter().any(|&m| at_or_under(t, m)) {
            fold_to_counts(eng, tdd, t)?;
            lim.note_tables(|s| s.folded += 1);
            continue;
        }
        let inside: Vec<VtreeIdx> = maximal.iter().copied().filter(|&m| is_under(&vtree, m, t)).collect();
        if inside.is_empty() {
            continue;
        }
        let sums_live = inside.iter().any(|&m| {
            vtree.bottomup().any(|u| at_or_under(u, m) && kind(tdd, u) == Kind::Live)
        });
        if sums_live {
            expand.push(t);
        } else {
            kept.retain(|m| !inside.contains(m));
        }
    }
    if !expand.is_empty() {
        lim.note_tables(|s| s.expanded_for_sum += expand.len() as u64);
        expand_roots(lim, tdd, &expand)?;
    }
    Ok(kept)
}

/// Make table root `t` the count column of its slots' sums, every level
/// under it summed out with no store.
fn fold_to_counts(eng: &Engine, tdd: &mut Tdd, t: VtreeIdx) -> Result<(), OperationError> {
    let a = live_under(tdd, t);
    let mut col = crate::value::CountVec::try_with_width(eng, tdd.levels[t.idx()].slot_count())?;
    let sums: Vec<Count> = slot_sums(tdd, t, a).collect();
    for (i, v) in sums.into_iter().enumerate() {
        col.set(eng, i, v)?;
    }
    let vtree = std::sync::Arc::clone(&tdd.vtree);
    let under: Vec<VtreeIdx> = vtree.bottomup().filter(|&u| is_under(&vtree, u, t) && !vtree.node(u).is_leaf()).collect();
    // Kept so a refused install puts the levels under `t` back.
    let mut saved = Vec::new();
    eng.limits().reserve_exact(&mut saved, under.len())?;
    for &u in &under {
        let mut copy = crate::diagram::level::TddLevel::new();
        tdd.levels[u.idx()].try_clone_over(eng.limits(), 0, 0, &mut copy)?;
        saved.push((u, copy));
    }
    for &u in &under {
        tdd.levels[u.idx()].become_marginal(Vec::new(), None);
    }
    tdd.levels.forget_pair_total();
    let level = crate::marginal::transition::InternalLevel::new(&vtree, t).expect("a table root is internal");
    if let Err(e) = crate::marginal::transition::install_finished::<crate::value::IntFold>(eng, tdd, &vtree, level, col, &()) {
        for (u, level) in saved {
            tdd.levels[u.idx()] = level;
        }
        return Err(e);
    }
    crate::diagram::inline_small_marginal_refs(eng.limits(), tdd, Some(&[t]))
}

/// Expand the table roots `roots` of `tdd` in place; returns the words it
/// expanded.
pub(crate) fn expand_roots(lim: &Limits, tdd: &mut Tdd, roots: &[VtreeIdx]) -> Result<u64, OperationError> {
    if roots.is_empty() {
        return Ok(0);
    }
    let start = lim.table_clock();
    if let Some(home) = tdd.vtree.link_home() {
        lim.note_expanded_ranges(home_address(home), roots.iter().map(|&t| home.rank_range(tdd.vtree.home_node(t))));
    }
    let done = expand_roots_counted(lim, tdd, roots);
    lim.record_table_ticks(start, crate::limits::TableWork::Expansion);
    done
}

fn expand_roots_counted(lim: &Limits, tdd: &mut Tdd, roots: &[VtreeIdx]) -> Result<u64, OperationError> {
    let vtree = std::sync::Arc::clone(&tdd.vtree);
    let nroots = roots.len() as u64;
    let mut saved = Vec::new();
    match expand_each(lim, tdd, roots, &mut saved) {
        Ok(expanded) => {
            tdd.levels.forget_pair_total();
            // The levels outside the expanded subtrees keep their records: a
            // conjunction writes coefficients as it builds only over levels
            // recorded as repeating no pair.
            let rebuilt: Vec<VtreeIdx> = saved.iter().map(|&(u, _)| u).filter(|&u| !vtree.node(u).is_leaf()).collect();
            let mut dirty = std::mem::take(&mut tdd.dirty);
            let fused = dirty.take_fused();
            dirty = dirty.seeded(&vtree, rebuilt.iter().copied(), None)?;
            dirty.restore_fused(fused, &rebuilt);
            tdd.dirty = dirty;
            tdd.levels.forget();
            lim.record_expanded(nroots, expanded);
            Ok(expanded)
        }
        Err(e) => {
            for (u, level) in saved {
                tdd.levels[u.idx()] = level;
            }
            Err(e)
        }
    }
}

/// The body of [`expand_roots_counted`]: each level it rewrites is first
/// kept in `saved`, so a refusal puts the diagram back as it was.
fn expand_each(lim: &Limits, tdd: &mut Tdd, roots: &[VtreeIdx], saved: &mut Vec<(VtreeIdx, crate::diagram::level::TddLevel)>) -> Result<u64, OperationError> {
    let a = live_counts(tdd);
    let vtree = std::sync::Arc::clone(&tdd.vtree);
    let mut expanded = 0u64;
    let one = EncodedChildRef::from_raw(ValueRef::inline_raw(1).expect("1 is inline"));
    for &t in roots {
        expanded += tdd.levels[t.idx()].table().map_or(0, |tab| tab.words.len() as u64);
        let under: Vec<VtreeIdx> = vtree.bottomup().filter(|&u| is_under(&vtree, u, t)).collect();
        lim.reserve(saved, under.len() + 1)?;
        for &u in &under {
            let mut copy = crate::diagram::level::TddLevel::new();
            tdd.levels[u.idx()].try_clone_over(lim, 0, 0, &mut copy)?;
            saved.push((u, copy));
        }
        // Minterm side toward child `c` for assignment `y` of its leaves.
        let minterm = |tdd: &Tdd, c: VtreeIdx, y: usize| -> EncodedChildRef {
            if vtree.node(c).is_leaf() && !tdd.levels[c.idx()].is_marginal() && !vtree.node(c).is_region() {
                let label = if y == 1 { LeafLabel::Pos } else { LeafLabel::Neg };
                return EncodedChildRef::from(NodeIdx(label as u32));
            }
            if tdd.levels[c.idx()].is_marginal() {
                return one;
            }
            EncodedChildRef::from(NodeIdx(y as u32))
        };
        for &u in &under {
            if vtree.node(u).is_leaf() {
                continue;
            }
            let au = a[u.idx()];
            if au == 0 {
                tdd.levels[u.idx()].become_marginal(Vec::new(), None);
                continue;
            }
            let (l, r) = vtree.children(u);
            let ar = a[r.idx()];
            let mut level = std::mem::take(&mut tdd.levels[u.idx()]);
            level.clear();
            for y in 0..1usize << au {
                let p = ChildPair { left: minterm(tdd, l, y >> ar), right: minterm(tdd, r, y & ((1 << ar) - 1)) };
                level.push_node(lim, &[p])?;
            }
            for (side, c) in [(crate::diagram::marginal_ref::ChildSide::Left, l), (crate::diagram::marginal_ref::ChildSide::Right, r)] {
                level.set_has_value_refs(side, tdd.levels[c.idx()].is_marginal());
            }
            tdd.levels[u.idx()] = level;
        }
        // The root: one pair per nonzero entry.
        let (l, r) = vtree.children(t);
        let ar = a[r.idx()];
        saved.push((t, std::mem::take(&mut tdd.levels[t.idx()])));
        let tab = saved.last().and_then(|(_, root)| root.table()).expect("a table root");
        let width = 1usize << a[t.idx()];
        let mut level = crate::diagram::level::TddLevel::new();
        let (lm, rm) = (tdd.levels[l.idx()].is_marginal(), tdd.levels[r.idx()].is_marginal());
        let mut pairs: Vec<(ChildPair, Count)> = Vec::new();
        let mut owed: Vec<(usize, Count)> = Vec::new();
        for s in 0..tab.slots as usize {
            pairs.clear();
            for (y, &w) in tab.words[s * width..(s + 1) * width].iter().enumerate() {
                if w == 0 {
                    continue;
                }
                let mut c = table_value(w, tab.wide.as_ref());
                let mut left = minterm(tdd, l, y >> ar);
                let mut right = minterm(tdd, r, y & ((1 << ar) - 1));
                // A value child carries the count in its reference.
                for (m, c_idx, side) in [(lm, l, &mut left), (rm, r, &mut right)] {
                    if m && c != Count::Fast(1) {
                        *side = value_side(lim, tdd, c_idx, c)?;
                        c = Count::Fast(1);
                    }
                }
                pairs.push((ChildPair { left, right }, c));
            }
            pairs.sort_by_key(|(p, _)| *p);
            level.push_counted_node(lim, &pairs, &mut owed)?;
        }
        level.set_owed_counts(lim, owed)?;
        level.set_has_value_refs(crate::diagram::marginal_ref::ChildSide::Left, lm);
        level.set_has_value_refs(crate::diagram::marginal_ref::ChildSide::Right, rm);
        tdd.levels[t.idx()] = level;
    }
    Ok(expanded)
}

/// A side toward value level `c` reading `v`: inline where it fits, else a
/// new slot of its store.
fn value_side(lim: &Limits, tdd: &mut Tdd, c: VtreeIdx, v: Count) -> Result<EncodedChildRef, OperationError> {
    if let Count::Fast(x) = v
        && let Some(raw) = ValueRef::inline_raw(x)
    {
        return Ok(EncodedChildRef::from_raw(raw));
    }
    let (fast, big) = tdd.levels[c.idx()].marginal_store_mut().expect("a count level");
    let slot = fast.len() as u32;
    crate::diagram::level::push_count(lim, fast, big, v)?;
    Ok(EncodedChildRef::from(NodeIdx(slot)))
}

/// The table invariants TB1, TB2 and TB4 to TB6 (TB3 is the tests'
/// comparison with the table-free run).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_tables(tdd: &Tdd) -> Result<(), String> {
    check_tables_with(tdd, true)
}

/// [`check_tables`], with TB4's slots no parent pair names allowed when
/// `all_named` is false: the state an operation leaves before its
/// reduction, and a reduction whose slot prune was refused.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_tables_with(tdd: &Tdd, all_named: bool) -> Result<(), String> {
    let vtree = &tdd.vtree;
    let a = live_counts(tdd);
    for t in vtree.bottomup() {
        let level = &tdd.levels[t.idx()];
        match kind(tdd, t) {
            Kind::Root => {
                let tab = level.table().expect("a table root");
                let at = a[t.idx()];
                if !tables_allowed(tdd) {
                    return Err(format!("TB1: table root {} on a weighted or uncounted diagram", t.idx()));
                }
                if vtree.node(t).is_leaf() || !(1..=16).contains(&at) {
                    return Err(format!("TB1: table root {} is a leaf or has {at} live leaves", t.idx()));
                }
                if !vtree.bottomup().any(|u| is_under(vtree, u, t) && tdd.levels[u.idx()].is_marginal()) {
                    return Err(format!("TB1: no summed-out level under table root {}", t.idx()));
                }
                if tab.words.len() != (tab.slots as usize) << at {
                    return Err(format!("table root {}: {} words for {} slots of {at} leaves", t.idx(), tab.words.len(), tab.slots));
                }
                let width = 1usize << at;
                let mut seen = rustc_hash::FxHashSet::default();
                for (s, ws) in tab.words.chunks(width).enumerate() {
                    if ws.iter().all(|&w| w == 0) {
                        return Err(format!("TB4: slot {s} of table root {} is zero", t.idx()));
                    }
                    if !seen.insert(ws) {
                        return Err(format!("TB4: slot {s} of table root {} repeats a vector", t.idx()));
                    }
                    for &w in ws {
                        if w >= crate::diagram::level::TABLE_WIDE {
                            let lane = tab.wide.as_ref().ok_or_else(|| format!("TB6: wide word without a lane at {}", t.idx()))?;
                            if (w - crate::diagram::level::TABLE_WIDE) as usize >= lane.len() {
                                return Err(format!("TB6: wide word past the lane at {}", t.idx()));
                            }
                            if let CountRead::Fast(x) = lane.value(w)
                                && x < u128::from(crate::diagram::level::TABLE_WIDE)
                            {
                                return Err(format!("TB6: lane value {x} below 2^63 at {}", t.idx()));
                            }
                        }
                    }
                }
                let Some(p) = vtree.node(t).parent() else { continue };
                let parent = &tdd.levels[p.idx()];
                let left = vtree.children(p).0 == t;
                let mut reached = vec![false; tab.slots as usize];
                for i in 0..parent.slot_count() {
                    for (pair, _) in parent.counted_pairs_of_idx(i) {
                        let side = if left { pair.left } else { pair.right };
                        let s = side.0 as usize;
                        if s >= reached.len() {
                            return Err(format!("TB5: parent {} names slot {s} of {} at table root {}", p.idx(), reached.len(), t.idx()));
                        }
                        reached[s] = true;
                    }
                }
                if let Some(s) = reached.iter().position(|&r| !r).filter(|_| all_named) {
                    return Err(format!("TB4: slot {s} of table root {} is not referenced", t.idx()));
                }
            }
            Kind::Under => {
                let tab = level.table().expect("a table level");
                if tab.slots != 0 || !tab.words.is_empty() {
                    return Err(format!("TB2: own node {} under a table root holds slots", t.idx()));
                }
            }
            _ => {
                let under_table = vtree.node(t).parent().is_some_and(|p| tdd.levels[p.idx()].is_table());
                if under_table && level.is_marginal() && level.slot_count() != 0 {
                    return Err(format!("TB2: summed-out level {} under a table root holds a store", t.idx()));
                }
                if under_table && !level.is_marginal() && !vtree.node(t).is_var_leaf() {
                    return Err(format!("TB2: level {} under a table root is structural", t.idx()));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests/tables.rs"]
mod tests;
