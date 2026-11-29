//! The function merge ([`LimitConfig::with_function_merge`]): at the topmost
//! small count subtrees of an unweighted diagram on a counted home, compute
//! every node's vector of counts over the live variable leaves under the
//! subtree's root, and point the root's parent at one node per vector.
//!
//! Two nodes of a level `t` with equal vectors denote the same function of
//! the live variables under `t`, summed over the summed-out levels there,
//! and that function is all a parent, a later conjunction or a later sum
//! reads of a node. Which of the two pair lists survives is arbitrary: the
//! lowest index.
//!
//! [`LimitConfig::with_function_merge`]: crate::limits::LimitConfig::with_function_merge

use std::hash::Hasher;

use rustc_hash::FxHasher;

use crate::diagram::{ChildDecoder, EncodedChildRef, LeafLabel, Tdd};
use crate::execution::Engine;
use crate::limits::{Limits, OperationError};
use crate::value::CountRead;
use crate::vtree::{VtreeIdx, VtreeNode};

/// The most live variables under a root: a vector holds `2^a` entries.
const MAX_LIVE: u32 = 8;

/// The widest level's vectors a keying may hold, as a multiple of the pairs
/// at and under the root.
const SCRATCH_FACTOR: u64 = 4;

/// The most pairs at and under a root. Keying a larger subtree cost more
/// than its merges saved on every model-counting benchmark measured, from
/// 0.17 to 0.57 of a run.
pub(crate) const MAX_PAIRS: u64 = 1 << 20;

/// Root vectors of at most this many words are keyed even when they
/// outnumber the subtree's pairs: measured, 2^12 to 2^16 all gained on
/// model counting, 2^14 the most.
const FLOOR_WORDS: u64 = 1 << 14;

/// What one level contributes to a vector at its parent.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A variable leaf still live: one bit of the index.
    Live,
    /// A summed-out level (a region, a summed leaf or a value level): a
    /// scalar.
    Summed,
    /// A structural internal level.
    Structural,
}

fn kind(tdd: &Tdd, t: VtreeIdx) -> Kind {
    match tdd.vtree.node(t) {
        _ if tdd.levels[t.idx()].is_marginal() => Kind::Summed,
        node @ VtreeNode::Leaf { .. } if node.is_region() => Kind::Summed,
        VtreeNode::Leaf { .. } => Kind::Live,
        VtreeNode::Internal { .. } => Kind::Structural,
    }
}

/// The live variable leaves under each vtree node.
fn live_counts(tdd: &Tdd) -> Vec<u32> {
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

#[cfg(any(test, feature = "testing"))]
thread_local! {
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Key every subtree with at most [`MAX_LIVE`] live variables, whatever its
/// size, on this thread until the guard drops.
#[cfg(any(test, feature = "testing"))]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn force_function_merge() -> impl Drop {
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

/// The roots: bottom-up from level headers, the topmost structural level,
/// not the vtree root nor the output's, with a summed-out level under it,
/// 1 to [`MAX_LIVE`] live variables, at least two nodes, at most
/// [`MAX_PAIRS`] pairs at and under it, root vectors fewer words than those
/// pairs or at most [`FLOOR_WORDS`], no level's vectors above
/// [`SCRATCH_FACTOR`] times them, and no
/// table level at or under it: a table's nodes are read as words, not pairs.
fn choose_roots(tdd: &Tdd, a: &[u32]) -> Vec<VtreeIdx> {
    let vtree = &tdd.vtree;
    let n = vtree.num_nodes();
    let force = forced();
    let mut size = vec![0u64; n];
    let mut scratch = vec![0u64; n];
    let mut summed = vec![false; n];
    let mut ok = vec![false; n];
    let mut table = vec![false; n];
    for t in vtree.bottomup() {
        let i = t.idx();
        match kind(tdd, t) {
            Kind::Live => {}
            Kind::Summed => summed[i] = true,
            Kind::Structural => {
                let level = &tdd.levels[i];
                let (l, r) = vtree.children(t);
                let (l, r) = (l.idx(), r.idx());
                let stay = level.live_pairs() as u64 + size[l] + size[r];
                let tab = (level.slot_count() as u64) << a[i].min(63);
                let below = scratch[l].max(scratch[r]);
                summed[i] = summed[l] || summed[r];
                table[i] = level.is_table() || table[l] || table[r];
                ok[i] = !table[i]
                    && (1..=MAX_LIVE).contains(&a[i])
                    && summed[i]
                    && level.slot_count() >= 2
                    && (force || (stay <= MAX_PAIRS && below <= stay.saturating_mul(SCRATCH_FACTOR) && (tab < stay || tab <= FLOOR_WORDS)));
                size[i] = stay;
                scratch[i] = below.max(tab);
            }
        }
    }
    let mut roots = Vec::new();
    let root = vtree.root();
    let mut stack = vec![root];
    while let Some(t) = stack.pop() {
        if t != root && t != tdd.output.vtree && ok[t.idx()] {
            roots.push(t);
            continue;
        }
        if kind(tdd, t) != Kind::Structural {
            continue;
        }
        let (l, r) = vtree.children(t);
        stack.push(l);
        stack.push(r);
    }
    roots
}

/// A count read off a value side, or `None` past `u128`.
fn summed_count(tdd: &Tdd, c: VtreeIdx, side: EncodedChildRef) -> Option<u128> {
    crate::diagram::tdd::tables::Scalars::of(tdd, c).count(side)
}

/// The vectors of a root's nodes, slot-major, or why there are none.
enum Keyed {
    Narrow(Vec<u64>),
    Wide(Vec<u128>),
    /// An entry or an input past `u128`.
    Overflow,
    /// A node of the root denotes zero.
    Zero,
}

/// The vectors of every structural level at and under `t`, bottom-up, in
/// `u64` and again in `u128` where an entry needs it; the root's are
/// returned.
fn key_at(tdd: &Tdd, lim: &Limits, t: VtreeIdx, order: &[VtreeIdx], a: &[u32]) -> Result<Keyed, OperationError> {
    Ok(match tabulate_in::<u64>(tdd, lim, order, t, a)? {
        Tabulation::Done(v) => Keyed::Narrow(v),
        Tabulation::Overflow => Keyed::Overflow,
        Tabulation::Zero => Keyed::Zero,
        Tabulation::Wide => match tabulate_in::<u128>(tdd, lim, order, t, a)? {
            Tabulation::Done(v) => Keyed::Wide(v),
            Tabulation::Overflow | Tabulation::Wide => Keyed::Overflow,
            Tabulation::Zero => Keyed::Zero,
        },
    })
}

/// The structural levels at and under `t`, children before parents.
fn subtree_levels(tdd: &Tdd, t: VtreeIdx) -> Vec<VtreeIdx> {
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
    Done(Vec<E>),
    /// Some value needs more than the entry type.
    Wide,
    /// An input past `u128` or an entry certainly past it.
    Overflow,
    /// A node of the root denotes zero.
    Zero,
}

/// Bounds on a node's vector, rounded: trusted past [`MARGIN`]. They decide
/// a row's arithmetic before it runs and refuse a keying at the first row
/// certainly past `u128`, so a refusal does not pay for the rest.
#[derive(Clone, Copy)]
struct Bound {
    /// The sum of the entries.
    sum: f64,
    /// At least the largest entry.
    hi: f64,
    /// At most the largest entry.
    lo: f64,
}

impl Bound {
    fn exact(v: &[u128]) -> Bound {
        let sum = v.iter().map(|&x| to_f64(x)).sum();
        let hi = to_f64(v.iter().copied().max().unwrap_or(0));
        Bound { sum, hi, lo: hi }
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

fn leaf_vector(label: LeafLabel) -> [u128; 2] {
    match label {
        LeafLabel::One => [1, 1],
        LeafLabel::Pos => [0, 1],
        LeafLabel::Neg => [1, 0],
        LeafLabel::Zero => [0, 0],
    }
}

/// An entry of a vector under keying: `u64` first, `u128` where an entry
/// passes 64 bits.
trait Entry: Copy + Default + PartialEq {
    /// `2^bits`, past every entry.
    const END: f64;
    const ONE: Self;
    fn of(x: u128) -> Option<Self>;
    fn mul_add(slot: Self, a: Self, b: Self) -> Option<Self>;
    fn mul(a: Self, b: Self) -> Option<Self>;
    /// Wrapping arithmetic, where a row's bound rules out overflow.
    fn wmul(self, b: Self) -> Self;
    fn wadd(self, b: Self) -> Self;
    /// `wmul` where both factors are under `2^32`.
    fn nmul(self, b: Self) -> Self;
    fn hash(self, h: &mut FxHasher);
}

impl Entry for u64 {
    const END: f64 = 18446744073709551616.0;
    const ONE: u64 = 1;
    #[inline(always)]
    fn nmul(self, b: u64) -> u64 {
        (self as u32 as u64) * (b as u32 as u64)
    }
    fn of(x: u128) -> Option<u64> {
        u64::try_from(x).ok()
    }
    #[inline(always)]
    fn mul_add(slot: u64, a: u64, b: u64) -> Option<u64> {
        a.checked_mul(b)?.checked_add(slot)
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
    #[inline(always)]
    fn hash(self, h: &mut FxHasher) {
        h.write_u64(self);
    }
}

impl Entry for u128 {
    const END: f64 = 340282366920938463463374607431768211456.0;
    const ONE: u128 = 1;
    #[inline(always)]
    fn nmul(self, b: u128) -> u128 {
        self.wrapping_mul(b)
    }
    fn of(x: u128) -> Option<u128> {
        Some(x)
    }
    #[inline(always)]
    fn mul_add(slot: u128, a: u128, b: u128) -> Option<u128> {
        a.checked_mul(b)?.checked_add(slot)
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
    #[inline(always)]
    fn hash(self, h: &mut FxHasher) {
        h.write_u128(self);
    }
}

/// A side of a pair under keying: a leaf's vector, a summed count, or a
/// node of a structural level.
#[derive(Clone, Copy)]
enum Side<E> {
    Leaf(usize),
    Scalar(E),
    Node(usize),
}

/// The vectors of one child level while its parent is keyed.
struct Child<'a, E> {
    c: VtreeIdx,
    kind: Kind,
    a: u32,
    vecs: Option<&'a [E]>,
    bounds: Option<&'a [Bound]>,
}

impl<E: Entry> Child<'_, E> {
    /// The side `side` names, `None` past the entry type, and its bound;
    /// `None` past `u128`.
    #[inline(always)]
    fn side(&self, tdd: &Tdd, leaves: &[Bound; 3], side: EncodedChildRef) -> Option<(Option<Side<E>>, Bound)> {
        match self.kind {
            Kind::Live => {
                let i = ChildDecoder::structural().node(side).idx();
                Some((Some(Side::Leaf(i)), leaves[i]))
            }
            Kind::Summed => {
                let x = summed_count(tdd, self.c, side)?;
                let f = to_f64(x);
                Some((E::of(x).map(Side::Scalar), Bound { sum: f, hi: f, lo: f }))
            }
            Kind::Structural => {
                let n = ChildDecoder::structural().node(side).idx();
                let b = self.bounds.expect("a child's bounds come first")[n];
                Some((Some(Side::Node(n)), b))
            }
        }
    }

    #[inline(always)]
    fn vector<'s>(&'s self, leaves: &'s [[E; 2]; 3], side: &'s Side<E>) -> &'s [E] {
        match side {
            Side::Leaf(i) => &leaves[*i],
            Side::Scalar(x) => std::slice::from_ref(x),
            Side::Node(n) => &self.vecs.expect("a child's vectors come first")[n << self.a..(n + 1) << self.a],
        }
    }
}

/// One pass over the pairs at and under `t`, bottom-up: each row's bound
/// first, from its pairs' sides, then its outer products, unchecked where
/// the bound rules out overflow. Once a value needs more than `E`, the pass
/// goes on with the bounds alone and ends `Wide`, unless they refuse: an
/// entry past `u128` is often certain only near the root, and the bounds
/// find it at a fraction of a keying's cost.
fn tabulate_in<E: Entry>(tdd: &Tdd, lim: &Limits, order: &[VtreeIdx], t: VtreeIdx, a: &[u32]) -> Result<Tabulation<E>, OperationError> {
    let mut products = true;
    let vtree = &tdd.vtree;
    let n = vtree.num_nodes();
    let mut vecs: Vec<Option<Vec<E>>> = Vec::new();
    lim.reserve_exact(&mut vecs, n)?;
    vecs.resize_with(n, || None);
    let mut bounds: Vec<Option<Vec<Bound>>> = Vec::new();
    lim.reserve_exact(&mut bounds, n)?;
    bounds.resize_with(n, || None);
    let pairs: u64 = order.iter().map(|u| tdd.levels[u.idx()].live_pairs() as u64).sum();
    let trusted = pairs < 1 << 31;
    let zero = E::default();
    let leaves: [[E; 2]; 3] = std::array::from_fn(|i| leaf_vector(LeafLabel::from_idx(i)).map(|x| E::of(x).expect("0 and 1 fit")));
    let leaf_bounds: [Bound; 3] = std::array::from_fn(|i| Bound::exact(&leaf_vector(LeafLabel::from_idx(i))));
    let mut terms: Vec<(E, Side<E>, Side<E>)> = Vec::new();
    for &u in order {
        let (l, r) = vtree.children(u);
        let au = a[u.idx()];
        let level = &tdd.levels[u.idx()];
        let width = level.slot_count();
        let mut out: Vec<E> = Vec::new();
        if products {
            lim.try_resize(&mut out, width << au, zero)?;
        }
        let mut node_bounds: Vec<Bound> = Vec::new();
        lim.reserve_exact(&mut node_bounds, width)?;
        let column = level.pair_counts_column();
        let spread = f64::from(au).exp2();
        let child = |c: VtreeIdx| Child { c, kind: kind(tdd, c), a: a[c.idx()], vecs: vecs[c.idx()].as_deref(), bounds: bounds[c.idx()].as_deref() };
        let (cl, cr) = (child(l), child(r));
        for i in 0..width {
            let (mut sum, mut hi, mut factor, mut lo) = (0f64, 0f64, 0f64, 0f64);
            terms.clear();
            for (pair, w) in level.counted_pairs_of_idx(i) {
                let c = match column.map(|col| col.value(w)) {
                    None => 1u128,
                    Some(CountRead::Fast(x)) => x,
                    Some(CountRead::Big(_)) => return Ok(Tabulation::Overflow),
                };
                let (Some(x), Some(z)) = (cl.side(tdd, &leaf_bounds, pair.left), cr.side(tdd, &leaf_bounds, pair.right)) else {
                    return Ok(Tabulation::Overflow);
                };
                let ((sx, x), (sz, z)) = (x, z);
                let cf = to_f64(c);
                sum += cf * x.sum * z.sum;
                hi += cf * x.hi * z.hi;
                factor = larger(factor, cf * larger(x.hi, z.hi));
                lo = larger(lo, cf * x.lo * z.lo);
                if products {
                    match (E::of(c), sx, sz) {
                        (Some(ce), Some(sx), Some(sz)) => lim.try_push(&mut terms, (ce, sx, sz))?,
                        _ => products = false,
                    }
                }
            }
            let hi = hi.min(sum);
            let lo = larger(lo, sum / spread) * (1.0 - MARGIN);
            if trusted && lo >= E::END {
                if lo >= u128::END {
                    return Ok(Tabulation::Overflow);
                }
                products = false;
            }
            // Counts are integers, so a sum of products is 0 exactly when
            // every entry is.
            if u == t && sum == 0.0 {
                return Ok(Tabulation::Zero);
            }
            let row = if products { &mut out[i << au..(i + 1) << au] } else { &mut [] };
            let narrow = factor * (1.0 + MARGIN) < 4294967296.0;
            if trusted && larger(factor, hi) * (1.0 + MARGIN) < E::END {
                if narrow {
                    for (c, sx, sz) in &terms {
                        outer::<E, true>(row, cl.vector(&leaves, sx), cr.vector(&leaves, sz), *c);
                    }
                } else {
                    for (c, sx, sz) in &terms {
                        outer::<E, false>(row, cl.vector(&leaves, sx), cr.vector(&leaves, sz), *c);
                    }
                }
            } else {
                for (c, sx, sz) in &terms {
                    if !outer_checked(row, cl.vector(&leaves, sx), cr.vector(&leaves, sz), *c) {
                        products = false;
                        break;
                    }
                }
            }
            node_bounds.push(Bound { sum, hi, lo });
        }
        // The children's vectors are read by this level alone.
        for c in [l, r] {
            vecs[c.idx()] = None;
            bounds[c.idx()] = None;
        }
        vecs[u.idx()] = Some(out);
        bounds[u.idx()] = Some(node_bounds);
    }
    if !products {
        return Ok(Tabulation::Wide);
    }
    Ok(Tabulation::Done(vecs[t.idx()].take().expect("the root is keyed")))
}

/// `row += c * (l outer r)`, where the row's bound rules out overflow;
/// with `NARROW`, every factor is also under `2^32`.
#[inline(always)]
fn outer<E: Entry, const NARROW: bool>(row: &mut [E], l: &[E], r: &[E], c: E) {
    let mul = |a: E, b: E| if NARROW { a.nmul(b) } else { a.wmul(b) };
    match (l.len(), r.len()) {
        (_, 1) => axpy::<E, NARROW>(row, l, mul(c, r[0])),
        (1, _) => axpy::<E, NARROW>(row, r, mul(c, l[0])),
        (_, 2) => {
            let (r0, r1) = (r[0], r[1]);
            for (o, &x) in row.chunks_exact_mut(2).zip(l) {
                let s = mul(c, x);
                o[0] = o[0].wadd(mul(s, r0));
                o[1] = o[1].wadd(mul(s, r1));
            }
        }
        (_, w) => {
            for (o, &x) in row.chunks_exact_mut(w).zip(l) {
                axpy::<E, NARROW>(o, r, mul(c, x));
            }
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

/// Per node, the lowest node with an equal vector, and the number of
/// distinct vectors. The hash only buckets; vectors compare entry by entry.
fn classes<E: Entry>(lim: &Limits, v: &[E], width: usize) -> Result<(Vec<u32>, u64), OperationError> {
    let n = v.len() / width;
    let row = |i: usize| &v[i * width..(i + 1) * width];
    let mut heads: rustc_hash::FxHashMap<u64, u32> = Default::default();
    lim.reserve_map(&mut heads, n)?;
    // Per class representative, the next representative in its bucket.
    let mut next: Vec<u32> = Vec::new();
    lim.try_resize(&mut next, n, u32::MAX)?;
    let mut rep: Vec<u32> = Vec::new();
    lim.reserve_exact(&mut rep, n)?;
    let mut count = 0;
    for i in 0..n {
        let mut h = FxHasher::default();
        for &x in row(i) {
            x.hash(&mut h);
        }
        let h = h.finish();
        let mut at = heads.get(&h).copied();
        let found = loop {
            match at {
                Some(s) if row(s as usize) == row(i) => break Some(s),
                Some(s) => at = Some(next[s as usize]).filter(|&x| x != u32::MAX),
                None => break None,
            }
        };
        match found {
            Some(s) => rep.push(s),
            None => {
                next[i] = heads.insert(h, i as u32).unwrap_or(u32::MAX);
                rep.push(i as u32);
                count += 1;
            }
        }
    }
    Ok((rep, count))
}

/// The function merge of a full reduction, after the prune: key the roots
/// [`choose_roots`] picks, merge each root's nodes with equal vectors, and
/// prune what the merges orphaned. Returns the roots keyed.
pub(super) fn merge_functions(eng: &Engine, tdd: &mut Tdd) -> Result<Vec<VtreeIdx>, OperationError> {
    if tdd.weight_table().is_some() || !tdd.vtree.counted() {
        return Err(OperationError::FunctionMergeUnsupported);
    }
    if !tdd.has_marginal_level() || tdd.is_zero() || tdd.is_one() {
        return Ok(Vec::new());
    }
    let lim = eng.limits();
    let start = lim.merge_clock();
    let mut keyed: Vec<VtreeIdx> = Vec::new();
    let a = live_counts(tdd);
    let roots = choose_roots(tdd, &a);
    let mut merged: Vec<VtreeIdx> = Vec::new();
    let mut failed = None;
    for &t in &roots {
        let order = subtree_levels(tdd, t);
        let pairs: u64 = order.iter().map(|u| tdd.levels[u.idx()].live_pairs() as u64).sum();
        let width = 1usize << a[t.idx()];
        let keyed_classes = key_at(tdd, lim, t, &order, &a).and_then(|k| {
            Ok(match k {
                Keyed::Narrow(v) => Some(classes(lim, &v, width)?),
                Keyed::Wide(v) => Some(classes(lim, &v, width)?),
                Keyed::Overflow => {
                    lim.record_function_merge(|s| {
                        s.overflow_roots += 1;
                        s.overflow_pairs += pairs;
                    });
                    None
                }
                Keyed::Zero => {
                    lim.record_function_merge(|s| {
                        s.zero_roots += 1;
                        s.zero_pairs += pairs;
                    });
                    None
                }
            })
        });
        // The merge is optional work: a refused reservation skips the root,
        // and any other error still prunes what earlier roots merged.
        let (rep, count) = match keyed_classes {
            Ok(Some(rc)) => rc,
            Ok(None) => continue,
            Err(OperationError::OverBudget) => {
                lim.record_function_merge(|s| s.refused_roots += 1);
                continue;
            }
            Err(e) => {
                failed = Some(e);
                break;
            }
        };
        keyed.push(t);
        let n = rep.len() as u64;
        lim.record_function_merge(|s| {
            s.roots += 1;
            s.keyed_pairs += pairs;
            s.nodes += n;
            s.classes += count;
        });
        if count < n {
            match tdd.merge_level_nodes(lim, t, &rep) {
                Ok(_) => {
                    tdd.levels.forget_pair_total();
                    merged.push(t);
                }
                Err(OperationError::OverBudget) => lim.record_function_merge(|s| s.refused_roots += 1),
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
    }
    if !merged.is_empty()
        && let Err(e) = super::prune::prune_under(eng, tdd, &merged)
    {
        // The merged-away nodes stay as nodes no parent names.
        tdd.dirty.set_loose(None);
        return Err(e);
    }
    #[cfg(test)]
    if !merged.is_empty() {
        check::distinct_at(tdd, &merged);
    }
    if let Some(e) = failed {
        return Err(e);
    }
    let end = lim.merge_clock();
    lim.record_function_merge(|s| {
        s.passes += u64::from(!roots.is_empty());
        if let (Some(start), Some(end)) = (start, end) {
            s.ticks += end.saturating_sub(start);
        }
    });
    Ok(keyed)
}

/// The checker of the tests: the functions at the merge roots, recomputed
/// by enumeration, pairwise distinct after the pass.
#[cfg(test)]
#[path = "tests/function_merge_check.rs"]
pub(crate) mod check;

#[cfg(test)]
#[path = "tests/function_merge.rs"]
mod tests;
