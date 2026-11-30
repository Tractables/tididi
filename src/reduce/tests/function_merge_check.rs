use crate::diagram::tdd::tables::{kind, leaf_vector, Kind, Scalars};
use crate::diagram::{ChildDecoder, LeafLabel, Tdd};
use crate::value::CountRead;
use crate::vtree::VtreeIdx;
use std::collections::HashMap;

thread_local! {
    /// Roots checked on this thread, for the tests to see the check ran.
    pub(crate) static CHECKED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn live_leaves(tdd: &Tdd, t: VtreeIdx, out: &mut Vec<VtreeIdx>) {
    match kind(tdd, t) {
        Kind::Live => out.push(t),
        Kind::Summed => {}
        Kind::Structural => {
            let (l, r) = tdd.vtree.children(t);
            live_leaves(tdd, l, out);
            live_leaves(tdd, r, out);
        }
        Kind::Root | Kind::Under => unreachable!("no table under a merge root"),
    }
}

fn value(tdd: &Tdd, u: VtreeIdx, node: usize, bit: &HashMap<VtreeIdx, bool>, memo: &mut HashMap<(VtreeIdx, usize), u128>) -> u128 {
    if let Some(&v) = memo.get(&(u, node)) {
        return v;
    }
    let level = &tdd.levels[u.idx()];
    let column = level.pair_counts_column();
    let (l, r) = tdd.vtree.children(u);
    let mut total = 0u128;
    for (pair, w) in level.counted_pairs_of_idx(node) {
        let c = match column.map(|col| col.value(w)) {
            None => 1,
            Some(CountRead::Fast(x)) => x,
            Some(CountRead::Big(_)) => panic!("a checked root has a big coefficient"),
        };
        let mut side = |c: VtreeIdx, s| match kind(tdd, c) {
            Kind::Live => leaf_vector(LeafLabel::from_idx(ChildDecoder::structural().node(s).idx()))[usize::from(bit[&c])],
            Kind::Summed => Scalars::of(tdd, c).count(s).expect("a checked root's counts fit"),
            Kind::Structural => value(tdd, c, ChildDecoder::structural().node(s).idx(), bit, memo),
            Kind::Root | Kind::Under => unreachable!("no table under a merge root"),
        };
        total += c * side(l, pair.left) * side(r, pair.right);
    }
    memo.insert((u, node), total);
    total
}

/// Panics if two nodes of a root with at most 4 live variables denote
/// the same function.
pub(crate) fn distinct_at(tdd: &Tdd, roots: &[VtreeIdx]) {
    for &t in roots {
        let mut leaves = Vec::new();
        live_leaves(tdd, t, &mut leaves);
        if leaves.len() > 4 {
            continue;
        }
        let n = tdd.levels[t.idx()].slot_count();
        let mut functions: Vec<Vec<u128>> = vec![Vec::new(); n];
        for x in 0..1usize << leaves.len() {
            let bit: HashMap<VtreeIdx, bool> = leaves.iter().enumerate().map(|(k, &leaf)| (leaf, x >> k & 1 == 1)).collect();
            let mut memo = HashMap::new();
            for (i, f) in functions.iter_mut().enumerate() {
                f.push(value(tdd, t, i, &bit, &mut memo));
            }
        }
        let mut seen = HashMap::new();
        for (i, f) in functions.into_iter().enumerate() {
            if let Some(j) = seen.insert(f, i) {
                panic!("nodes {j} and {i} of merge root {} denote the same function", t.idx());
            }
        }
        CHECKED.with(|c| c.set(c.get() + 1));
    }
}
