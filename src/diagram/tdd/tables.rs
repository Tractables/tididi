//! Table levels on a diagram: tabulation of a count subtree, its model
//! count, and its expansion back to pairs.
//!
//! A table root `t` stands at an internal own node of an unweighted diagram
//! on a counted home with `1 <= a` variable leaves (structural leaf levels)
//! and a summed-out level under it. Slot `i` holds `g_i` on `{0,1}^T`, the
//! sum over the extents under `t` of the function node `i` stood for, in the
//! layout of [`crate::diagram::level`]'s table module.

use rustc_hash::FxHasher;
use std::hash::Hasher;

use crate::diagram::leaf_column::leaf_count;
use crate::diagram::marginal_ref::ValueRef;
use crate::diagram::level::{table_value, table_word, TableLane, TableState};
use crate::diagram::{ChildDecoder, ChildPair, EncodedChildRef, LeafLabel, NodeIdx, Tdd};
use crate::execution::Engine;
use crate::limits::{Limits, OperationError, TableRegions};
use crate::value::{Count, CountRead};
use crate::vtree::{Vtree, VtreeIdx, VtreeNode};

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
    /// A table root.
    Root,
    /// An own node under a table root.
    Under,
}

fn kind(tdd: &Tdd, t: VtreeIdx) -> Kind {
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

/// Whether a diagram can hold tables: unweighted, on a counted home.
pub(crate) fn tables_allowed(tdd: &Tdd) -> bool {
    tdd.weight_table().is_none() && tdd.vtree.counted()
}

#[cfg(any(test, feature = "testing"))]
thread_local! {
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Convert every subtree the cap allows, whatever its size, on this thread
/// until the guard drops: the forced-table mode of the tests.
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
/// headers, the topmost own node whose table would be smaller than the
/// pairs and words it replaces.
fn choose_roots(tdd: &Tdd, cap: u32, a: &[u32]) -> Vec<VtreeIdx> {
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
                ok[i] = (1..=cap).contains(&a[i])
                    && summed[i]
                    && level.slot_count() > 0
                    && (force || (below <= stay && tab < stay));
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
    if side.is_reserved() {
        return Some(0);
    }
    let level = &tdd.levels[c.idx()];
    let col = level.count_column()?;
    match ChildDecoder::marginal().value(side) {
        ValueRef::Inline(v) => Some(u128::from(v)),
        ValueRef::Slot(s) if tdd.vtree.node(c).is_var_leaf() => Some(leaf_count(LeafLabel::from_idx(s as usize))),
        ValueRef::Slot(s) => match col.get(s as usize) {
            CountRead::Fast(x) => Some(x),
            CountRead::Big(_) => None,
        },
    }
}

/// The vectors of every structural level under and at `t`, bottom-up; the
/// entry of `t` is returned. `None` where an entry passes `u128`.
fn tabulate_at(tdd: &Tdd, lim: &Limits, t: VtreeIdx, a: &[u32]) -> Result<Option<Vec<u128>>, OperationError> {
    let vtree = &tdd.vtree;
    let mut vecs: Vec<Option<Vec<u128>>> = Vec::new();
    lim.reserve_exact(&mut vecs, vtree.num_nodes())?;
    vecs.resize_with(vtree.num_nodes(), || None);
    let order: Vec<VtreeIdx> = vtree.bottomup().filter(|&u| u == t || is_under(vtree, u, t)).collect();
    let mut buf_l = Vec::new();
    let mut buf_r = Vec::new();
    for u in order {
        if kind(tdd, u) != Kind::Structural {
            continue;
        }
        let (l, r) = vtree.children(u);
        let (al, ar) = (a[l.idx()], a[r.idx()]);
        let au = a[u.idx()];
        let level = &tdd.levels[u.idx()];
        let width = level.slot_count();
        let mut out: Vec<u128> = Vec::new();
        lim.try_resize(&mut out, width << au, 0u128)?;
        let column = level.pair_counts_column();
        for i in 0..width {
            let base = i << au;
            for (pair, w) in level.counted_pairs_of_idx(i) {
                let c = match column.map(|col| col.value(w)) {
                    None => 1u128,
                    Some(CountRead::Fast(x)) => x,
                    Some(CountRead::Big(_)) => return Ok(None),
                };
                if !child_vector(tdd, &vecs, l, al, pair.left, &mut buf_l)
                    || !child_vector(tdd, &vecs, r, ar, pair.right, &mut buf_r)
                {
                    return Ok(None);
                }
                for (yl, &x) in buf_l.iter().enumerate() {
                    if x == 0 {
                        continue;
                    }
                    let Some(cx) = c.checked_mul(x) else { return Ok(None) };
                    for (yr, &z) in buf_r.iter().enumerate() {
                        if z == 0 {
                            continue;
                        }
                        let slot = &mut out[base | (yl << ar) | yr];
                        let Some(v) = cx.checked_mul(z).and_then(|p| slot.checked_add(p)) else { return Ok(None) };
                        *slot = v;
                    }
                }
            }
        }
        // The children's vectors are read by this level alone.
        vecs[l.idx()] = None;
        vecs[r.idx()] = None;
        vecs[u.idx()] = Some(out);
    }
    Ok(vecs[t.idx()].take())
}

fn is_under(vtree: &Vtree, mut u: VtreeIdx, t: VtreeIdx) -> bool {
    while let Some(p) = vtree.node(u).parent() {
        if p == t {
            return true;
        }
        u = p;
    }
    false
}

/// Fill `out` with the vector `side` names in child level `c`; false where
/// a value passes `u128`.
fn child_vector(tdd: &Tdd, vecs: &[Option<Vec<u128>>], c: VtreeIdx, ac: u32, side: EncodedChildRef, out: &mut Vec<u128>) -> bool {
    out.clear();
    match kind(tdd, c) {
        Kind::Live => {
            let v: [u128; 2] = match LeafLabel::from_idx(ChildDecoder::structural().node(side).idx()) {
                LeafLabel::One => [1, 1],
                LeafLabel::Pos => [0, 1],
                LeafLabel::Neg => [1, 0],
                LeafLabel::Zero => [0, 0],
            };
            out.extend_from_slice(&v);
        }
        Kind::Summed => match summed_count(tdd, c, side) {
            Some(x) => out.push(x),
            None => return false,
        },
        Kind::Structural => {
            let n = ChildDecoder::structural().node(side).idx();
            let v = vecs[c.idx()].as_ref().expect("a child's vectors come first");
            out.extend_from_slice(&v[n << ac..(n + 1) << ac]);
        }
        Kind::Root => {
            let tab = tdd.levels[c.idx()].table().expect("a table root");
            let n = ChildDecoder::structural().node(side).idx();
            for &w in &tab.words[n << ac..(n + 1) << ac] {
                match table_value(w, tab.wide.as_ref()) {
                    Count::Fast(x) => out.push(x),
                    Count::Big(_) => return false,
                }
            }
        }
        Kind::Under => unreachable!("an own node under a table root is read through its root"),
    }
    true
}

fn hash_words(words: &[u64]) -> u64 {
    let mut h = FxHasher::default();
    for &w in words {
        h.write_u64(w);
    }
    h.finish()
}

/// Interned vectors: `words` slot-major, a chained hash over them.
pub(crate) struct Interner {
    pub(crate) words: Vec<u64>,
    pub(crate) wide: Option<TableLane>,
    pub(crate) slots: u32,
    width: usize,
    heads: rustc_hash::FxHashMap<u64, u32>,
    next: Vec<u32>,
}

impl Interner {
    pub(crate) fn new(width: usize) -> Self {
        Interner { words: Vec::new(), wide: None, slots: 0, width, heads: Default::default(), next: Vec::new() }
    }

    /// The slot of `v`, its words appended where new; `None` for the zero
    /// vector.
    pub(crate) fn intern(&mut self, lim: &Limits, v: &[u128]) -> Result<Option<u32>, OperationError> {
        let start = self.words.len();
        lim.reserve(&mut self.words, v.len())?;
        let mut zero = true;
        for &x in v {
            zero &= x == 0;
            let w = table_word(lim, &mut self.wide, Count::from_u128(x))?;
            self.words.push(w);
        }
        if zero {
            self.words.truncate(start);
            return Ok(None);
        }
        Ok(Some(self.place(lim, start)?))
    }

    /// The slot of the words just appended at `start`, which are dropped
    /// again where an equal vector is held.
    pub(crate) fn place(&mut self, lim: &Limits, start: usize) -> Result<u32, OperationError> {
        let h = hash_words(&self.words[start..]);
        let mut at = self.heads.get(&h).copied();
        while let Some(s) = at {
            let s0 = s as usize * self.width;
            if self.words[s0..s0 + self.width] == self.words[start..] {
                self.words.truncate(start);
                return Ok(s);
            }
            at = Some(self.next[s as usize]).filter(|&n| n != u32::MAX);
        }
        let slot = self.slots;
        lim.try_push(&mut self.next, self.heads.get(&h).copied().unwrap_or(u32::MAX))?;
        lim.reserve_map(&mut self.heads, 1)?;
        self.heads.insert(h, slot);
        self.slots += 1;
        Ok(slot)
    }

    pub(crate) fn into_state(self) -> TableState {
        TableState { words: self.words, slots: self.slots, wide: self.wide, retired: 0 }
    }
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
    pub(crate) roots: usize,
    pub(crate) pairs: u64,
    pub(crate) words: u64,
}

/// The tabulation pass of the reduction driver: convert the subtrees the
/// cut chooses. A subtree whose entries pass `u128` or that holds a node
/// denoting zero is left as it is.
pub(crate) fn tabulate(eng: &Engine, tdd: &mut Tdd, knob: TableRegions) -> Result<Tabulated, OperationError> {
    let mut done = Tabulated::default();
    if !tdd.has_marginal_level() || tdd.is_zero() || tdd.is_one() {
        return Ok(done);
    }
    let lim = eng.limits();
    let a = live_counts(tdd);
    for t in choose_roots(tdd, knob.cap, &a) {
        let Some(v) = tabulate_at(tdd, lim, t, &a)? else { continue };
        let width = 1usize << a[t.idx()];
        let n = tdd.levels[t.idx()].slot_count();
        let mut interner = Interner::new(width);
        let mut remap: Vec<u32> = Vec::new();
        lim.reserve_exact(&mut remap, n)?;
        let mut zero = false;
        for i in 0..n {
            match interner.intern(lim, &v[i * width..(i + 1) * width])? {
                Some(s) => remap.push(s),
                None => {
                    zero = true;
                    break;
                }
            }
        }
        if zero {
            continue;
        }
        #[cfg(debug_assertions)]
        let before = tdd.model_count();
        let replaced = replaced_pairs(tdd, t);
        tdd.levels.forget_pair_total();
        tdd.merge_level_nodes(lim, t, &remap)?;
        clear_under(tdd, t);
        done.roots += 1;
        done.pairs += replaced;
        done.words += interner.words.len() as u64;
        tdd.levels[t.idx()].become_table(interner.into_state());
        #[cfg(debug_assertions)]
        assert_eq!(before, tdd.model_count(), "tabulation at {} changed the count", t.idx());
    }
    Ok(done)
}

/// The pairs at structural levels at and under `t`.
fn replaced_pairs(tdd: &Tdd, t: VtreeIdx) -> u64 {
    tdd.vtree
        .bottomup()
        .filter(|&u| (u == t || is_under(&tdd.vtree, u, t)) && kind(tdd, u) == Kind::Structural)
        .map(|u| tdd.levels[u.idx()].live_pairs() as u64)
        .sum()
}

/// Drop the slots of each table root its parent no longer references,
/// compacting the words and renaming the parent's sides.
pub(crate) fn prune_table_slots(lim: &Limits, tdd: &mut Tdd) -> Result<(), OperationError> {
    for t in tdd.table_roots() {
        let Some(p) = tdd.vtree.node(t).parent() else { continue };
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
            continue;
        }
        let a = live_under(tdd, t);
        let width = 1usize << a;
        let mut kept = 0u32;
        {
            let tab = tdd.levels[t.idx()].table_mut().expect("a table root");
            for (s, r) in remap.iter_mut().enumerate() {
                if *r == u32::MAX {
                    continue;
                }
                *r = kept;
                tab.words.copy_within(s * width..(s + 1) * width, kept as usize * width);
                kept += 1;
            }
            tab.words.truncate(kept as usize * width);
            tab.retired = tab.retired.saturating_add(tab.slots - kept);
            tab.slots = kept;
        }
        tdd.merge_level_nodes(lim, t, &remap)?;
    }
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

/// `f` with its tables expanded, cloned only where it has some: the entry
/// of an operation that reads no table.
pub(crate) fn expanded<'a>(lim: &Limits, f: std::borrow::Cow<'a, Tdd>) -> Result<std::borrow::Cow<'a, Tdd>, OperationError> {
    if !f.has_tables() {
        return Ok(f);
    }
    let mut f = f.into_owned();
    expand_tables_in(lim, &mut f)?;
    Ok(std::borrow::Cow::Owned(f))
}

/// [`Engine::expand_tables`] in place; returns the words it expanded.
pub(crate) fn expand_tables_in(lim: &Limits, tdd: &mut Tdd) -> Result<u64, OperationError> {
    let roots = tdd.table_roots();
    if roots.is_empty() {
        return Ok(0);
    }
    let a = live_counts(tdd);
    let vtree = std::sync::Arc::clone(&tdd.vtree);
    let mut expanded = 0u64;
    let nroots = roots.len() as u64;
    let one = EncodedChildRef::from_raw(ValueRef::inline_raw(1).expect("1 is inline"));
    for t in roots {
        expanded += tdd.levels[t.idx()].table().map_or(0, |tab| tab.words.len() as u64);
        let under: Vec<VtreeIdx> = vtree.bottomup().filter(|&u| is_under(&vtree, u, t)).collect();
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
        let tab = match std::mem::take(&mut tdd.levels[t.idx()]).state {
            crate::diagram::level::LevelState::Tables(b) => (*b).clone(),
            _ => unreachable!("a table root"),
        };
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
    tdd.levels.forget_pair_total();
    let internal = vtree.internal_bottomup_slice().iter().copied();
    tdd.dirty = crate::diagram::Dirty::default().seeded(&vtree, internal, None)?;
    tdd.levels.forget();
    lim.record_expanded(nroots, expanded);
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
                if let Some(s) = reached.iter().position(|&r| !r) {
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
