//! Counts past `u128` on most nodes of a diagram, against one `BigUint` a node.

use super::*;
use crate::diagram::{ChildPair, NodeIdx, TddNodeId, NEG_LEAF_IDX, POS_LEAF_IDX};

/// Whether the number of true variables is 0 modulo `m`: a node for each
/// residue the variables under a level reach.
fn residues(eng: &Engine, vtree: &Arc<Vtree>, m: usize) -> Tdd {
    let mut b = Tdd::builder(eng, vtree).unwrap();
    let mut widths = vec![2; vtree.num_nodes()];
    for (t, l, r) in vtree.internal_bottomup() {
        let (left, right) = (widths[l.idx()], widths[r.idx()]);
        widths[t.idx()] = m.min(left + right - 1);
        let child = |c: VtreeIdx, i: usize| match vtree.node(c).is_leaf() {
            true => [NEG_LEAF_IDX, POS_LEAF_IDX][i],
            false => NodeIdx(i as u32),
        };
        let nodes = if t == vtree.root() { 1 } else { widths[t.idx()] };
        for i in 0..nodes {
            let pairs: Vec<ChildPair> = (0..left)
                .flat_map(|x| (0..right).map(move |y| (x, y)))
                .filter(|(x, y)| (x + y) % m == i)
                .map(|(x, y)| ChildPair::new(child(l, x), child(r, y)))
                .collect();
            b.push(eng, t, &pairs).unwrap();
        }
    }
    b.finish(TddNodeId { vtree: vtree.root(), local: NodeIdx(0) }).unwrap()
}

/// The widths of the counts run from one limb to past the schoolbook product.
#[test]
fn counts_past_u128_equal_one_biguint_a_node() {
    let eng = Engine::new();
    for vars in [130, 330, 1000, 4000] {
        for vtree in [Vtree::balanced(vars), Vtree::linear(vars)] {
            for m in [3, 20] {
                let home = crate::vtree::Home::new(vtree.clone());
                let f = residues(&eng, &home, m);
                let expected = &node_counts(&f)[f.output().vtree.idx()][0];
                assert!(expected.bits() + 8 > u64::from(vars), "{vars} variables modulo {m}: {} bits", expected.bits());
                assert_eq!(&f.model_count().unwrap(), expected, "{vars} variables modulo {m}");
            }
        }
    }
}
