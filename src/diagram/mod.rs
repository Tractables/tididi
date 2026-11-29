//! Diagram storage and traversal.
//!
//! [`Tdd`] holds one [`TddLevel`] per vtree node. Each structural node is a
//! disjunction of [`ChildPair`] products; [`ChildDecoder`] interprets pair
//! references when a child level stores marginalized values.
//! [`TddBuilder`] assembles a diagram level by level, and [`EvalAlgebra`]
//! defines arithmetic for evaluating a structural diagram.
//!
//! # Traversing a diagram
//!
//! - A [`Tdd`] has one [`TddLevel`] per vtree node, at `levels[t.idx()]`
//!   ([`Tdd::level`]); `output` names the node at the vtree root that denotes
//!   the function, or the [`ZERO`] sentinel for the constant-false function
//!   ([`Tdd::is_zero`]).
//! - Visit children before parents with `vtree.internal_bottomup()`, which
//!   yields each internal vtree node with its two children; the child levels of
//!   `t` are the levels of `vtree.children(t)`.
//! - A **leaf level** stores nothing. Its three nodes are implicit, at local
//!   indices [`ONE_LEAF_IDX`] (⊤), [`POS_LEAF_IDX`] (the variable) and
//!   [`NEG_LEAF_IDX`] (its negation), which are the [`LeafLabel`] values in
//!   that order.
//!   [`Tdd::reference_slot_count`] reports [`LEAF_WIDTH`] there. A leaf level that
//!   has been summed out reports [`TddLevel::is_marginal`] like any other
//!   marginal level, and a parent's side into it decodes through its
//!   [`TddLevel::child_decoder`].
//! - A **structural level** stores its nodes in slots; read node `i`'s
//!   pairs, each with its coefficient, with [`TddLevel::node_pairs`]`(i)`.
//!   Each [`ChildPair`] indexes a node in the left child level and one in the
//!   right child level; the node denotes the disjoint union of its pairs'
//!   products.
//! - A **marginal level** has dropped its structure: it stores no nodes and
//!   [`TddLevel::marginal_counts`] holds one model count per node. In weighted
//!   mode (a weighted home, [`Home::weighted`](crate::vtree::Home::weighted)) the level is weight-marginal instead
//!   ([`TddLevel::is_weight_marginal`]): `marginal_counts` is `None` and the
//!   values are [`TddLevel::weight_values`]. A
//!   pair whose child level is marginal does not hold a plain index on that
//!   side; decode it with the child's [`TddLevel::child_decoder`], which yields
//!   either the count itself or an index into the child's values.
//!
//! What a reader may rely on is stated in the
//! [invariants](crate::guide::invariants) reference: for every diagram, child
//! references in range (item 13), disjoint nodes at a level (1), one form per
//! leaf child (14), no false node (2) and downward-closed marginality (5);
//! after [`minimize`](crate::Tdd::minimize), every node reachable and no
//! twins (4, 19, 20). A diagram built level by level ([`TddBuilder`]) with a
//! marginal level is deterministic only if its author kept it so, and
//! minimization does not repair a violation.
//!
//! # Inspect structural pairs
//!
//! To inspect the representation without decoding children, walk the vtree and
//! ask each level for its live nodes:
//!
//! ```
//! use tididi::vtree::Home;
//! use tididi::{Tdd, Vtree};
//!
//! let vtree = Home::new(Vtree::balanced(3));
//! let f = Tdd::clause(&vtree, [1, 2])?;
//! let mut total = 0;
//! for t in f.vtree().bottomup() {
//!     let level = f.level(t)?;
//!     for i in 0..level.nodes().len() {
//!         total += level.pair_count_at(i);
//!     }
//! }
//! assert_eq!(total, f.pair_count());
//! # Ok::<(), tididi::OperationError>(())
//! ```
//!
//! # Decode child values
//!
//! The following worked count handles structural and count-marginal levels;
//! weight-marginal values require the diagram's attached store instead. It has one
//! marginalized subtree, so the walk decodes all four kinds of pair side: a
//! node of a leaf level, a node of a structural level, a value carried inline
//! at the reference, and a value held in the child's slot table.
//!
//! ```
//! use std::sync::Arc;
//! use tididi::vtree::Home;
//! use num_bigint::BigUint;
//! use tididi::{and, or, OperationError, Tdd};
//! use tididi::diagram::{ChildRef, EncodedChildRef, ChildDecoder, ValueRef};
//! use tididi::vtree::{Vtree, VtreeIdx};
//!
//! /// Which kinds of pair side the walk decoded.
//! #[derive(Default)]
//! struct Seen { leaf: bool, node: bool, inline: bool, slot: bool }
//!
//! fn side(s: EncodedChildRef, view: ChildDecoder, child: &[BigUint], child_is_leaf: bool, seen: &mut Seen)
//!     -> BigUint
//! {
//!     match view.child(s) {
//!         ChildRef::Value(ValueRef::Inline(k)) => { seen.inline = true; BigUint::from(k) }
//!         ChildRef::Value(ValueRef::Slot(j)) => { seen.slot = true; child[j as usize].clone() }
//!         ChildRef::Node(n) => {
//!             if child_is_leaf { seen.leaf = true } else { seen.node = true }
//!             child[n.idx()].clone()
//!         }
//!     }
//! }
//!
//! fn count(t: &Tdd, seen: &mut Seen) -> Result<BigUint, OperationError> {
//!     if t.is_zero() { return Ok(BigUint::ZERO); }
//!     let vtree = t.vtree();
//!     let mut c: Vec<Vec<BigUint>> = (0..vtree.num_nodes())
//!         .map(|i| vec![BigUint::ZERO; t.reference_slot_count(VtreeIdx(i as u32))])
//!         .collect();
//!     for v in vtree.bottomup() {
//!         let lvl = t.level(v)?;
//!         if lvl.is_marginal() {
//!             // The level's structure was summed out, into a region (a leaf
//!             // of the vtree) or an internal level: read its values instead.
//!             let counts = lvl.marginal_counts().unwrap();
//!             for (i, &n) in counts.iter().enumerate() {
//!                 c[v.idx()][i] = if n != u128::MAX { n.into() } else {
//!                     lvl.marginal_counts_big().unwrap().get(i).unwrap().clone()
//!                 };
//!             }
//!             continue;
//!         }
//!         if vtree.node(v).is_leaf() {
//!             c[v.idx()] = vec![2u32.into(), 1u32.into(), 1u32.into()]; // One, Pos, Neg
//!             continue;
//!         }
//!         let (l, r) = vtree.children(v);
//!         let (lv, rv) = (t.level(l)?.child_decoder(), t.level(r)?.child_decoder());
//!         let (l_leaf, r_leaf) = (vtree.node(l).is_leaf(), vtree.node(r).is_leaf());
//!         for i in 0..lvl.nodes().len() {
//!             let mut total = BigUint::ZERO;
//!             for (p, k) in lvl.node_pairs(i) {
//!                 total += k.to_biguint()
//!                     * side(p.left, lv, &c[l.idx()], l_leaf, seen)
//!                     * side(p.right, rv, &c[r.idx()], r_leaf, seen);
//!             }
//!             c[v.idx()][i] = total;
//!         }
//!     }
//!     Ok(c[t.output().vtree.idx()][t.output().local.idx()].clone())
//! }
//!
//! // The left subtree of the home carries thirty-two variables, all read by
//! // `f`, so its node values straddle the width a reference can carry inline.
//! let vtree = Home::new(Vtree::balanced(64));
//! let f = or(Tdd::cube(&vtree, [1, 2, 3])?, Tdd::cube(&vtree, [4, 33, 34])?)?;
//! let mut f = and(f, Tdd::clause(&vtree, 5..=32)?)?;
//! f.minimize()?;
//! // `count` reads the leaves of `f`'s vtree, a projection of the home.
//! let expected = f.model_count()? >> (64 - f.vtree().num_leaves());
//!
//! // Sum out the root's left subtree.
//! f.marginalize(|v| v.0 <= 32)?;
//!
//! let mut seen = Seen::default();
//! assert_eq!(count(&f, &mut seen)?, expected);
//! assert!(seen.leaf && seen.node && seen.inline && seen.slot);
//! # Ok::<(), tididi::OperationError>(())
//! ```

mod literal;
mod primitives;
mod marginal_ref;
mod assembly;
pub(crate) use assembly::Assembly;

mod build_error;
mod leaf_column;
mod builder;
mod level;
mod pair_index;
mod pool;
mod semiring;
pub(crate) mod tdd;
mod weights;

// primitives
pub use literal::{Literal, LiteralInput};
pub use primitives::{
    ChildPair, EncodedChildRef, LeafLabel, NodeIdx, EncodedNode, TddNodeId,
    LEAF_WIDTH, ONE_LEAF_IDX, POS_LEAF_IDX, NEG_LEAF_IDX, TRUE, ZERO,
};
pub(crate) use primitives::{PairRange, PairsIter, NodeKind, slots_below};

// marginal
pub use marginal_ref::{ChildRef, ChildDecoder, ValueRef, ValueRefError};
pub(crate) use marginal_ref::{
    boundary_marginal_levels, boundary_marginal_levels_into,
    finish_refs_remap, for_each_side_ref_mut, plan_refs_remap, remap_refs_into, rewrite_stored_side, plan_sides_remap, finish_sides_remap, ChildSide, Sides,
    MARGINAL_INLINE_MAX,
    inline_small_marginal_refs, inline_small_marginal_refs_in,
    resolve_swapped_marginal_side,
};

// semiring
pub use semiring::{ColumnAlgebra, EvalAlgebra, LiteralWeights, RationalWeights, ScaledFloat, SignedLog, SlotPairs, WeightValue};
pub(crate) use semiring::{bounded_key, weight_key, InlineSlots, ScaledSum, WeightKey};
pub use weights::{Arithmetic, FreeWeight, Weights};

// level
pub use level::{described, redescribed, stored_moved, Coefficient, CountOverflow, Digit, ImplicitLevel, Nodes, NodesIter, PairSlices, TddLevel, FLOOR};
pub(crate) use level::{Pairs, StoredPairs};
pub(crate) use level::{assert_can_make_marginal, collect_pairs, count_of, fold_into_values, repeats_a_pair, CountColumn, decoded, PairCount, Stop, StructuralReads, WIDE, floor, inline_pair, reserve_node_room, sort_pairs, stored_levels_forced, ChildKept, NodeChunks, NodeCursor, PlannedMove, RangeTable, StoreRoom};
// The invariant checks read a level's state; they compile where `test_helpers` does.
#[cfg(any(test, debug_assertions, feature = "testing"))]
pub(crate) use level::LevelState;
pub(crate) use level::{RunMut, SlideRun};

// pool
pub(crate) use pool::{reset_level, return_levels, take_levels, try_take_levels};
pub(crate) use pool::LevelPool;

// tdd
pub use build_error::TddBuildError;
pub use builder::{LevelView, TddBuilder};
pub(crate) use builder::{check_seated_pairs, check_seated_weighted, trim_on_home};
#[cfg(any(test, debug_assertions, feature = "testing"))]
pub(crate) use builder::check_stored;
pub use pair_index::PairIndex;
pub use tdd::Tdd;
pub use crate::build::models::RowSelection;
pub(crate) use leaf_column::{
    find_leaf_slot_by_value, leaf_canon_map, leaf_column_vals, leaf_count, LEAF_COUNTS,
};
pub(crate) use tdd::{Dirty, Known, LevelCounts, LooseLevels, Pass};

#[cfg(test)]
mod tests;

mod marginal_values;
pub(crate) use marginal_values::{MarginalStorage, MarginalValues};
