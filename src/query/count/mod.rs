//! Model counting on compiled diagrams.
//!
//! Bottom-up hybrid u128/BigUint semiring evaluation: uses native u128
//! arithmetic for most nodes, falling back to `BigUint` only where overflow
//! occurs.

mod incremental;
mod prepared;
mod wide;

use crate::Engine;
use crate::limits::{OperationError, PollGate};
use super::cache::{CachedQuery, QueryCache};
use super::fold::fold_bottom_up_from;
use incremental::CountQuery;
pub use incremental::{Counter, ModelCounter, OwnedModelCounter, BoundCounter, BoundModelCounter, MAX_COUNT_TABLE_VARS};
pub use crate::value::Retention;

use num_bigint::BigUint;

use std::sync::Arc;

use crate::diagram::{LeafLabel, LevelCounts, Tdd};
use crate::value::CountVec;
use crate::vtree::{VarId, VtreeIdx, VtreeNode};

/// Whether pins count as evidence or as substitution over the unchanged vtree.
///
/// Evidence counts assignments consistent with the pins. A cofactor counts
/// the conditioned function over all variables of the vtree, including the
/// substituted variables, which are now free.
///
/// ```
/// use tididi::vtree::Home;
/// use tididi::{literal, and};
/// use tididi::query::{PinSemantics, Retention};
/// use tididi::vtree::{VarId, Vtree};
///
/// let vtree = Home::new(Vtree::balanced(2));
/// let f = and(literal(&vtree, 1)?, literal(&vtree, 2)?)?;
/// # tididi::test_helpers::assert_canonical(&f);
/// for (semantics, expected) in [(PinSemantics::Evidence, 1u32), (PinSemantics::Cofactor, 2)] {
///     let mut counter = f.counter_with(Retention::All, semantics)?;
///     counter.set_pin(VarId(1), Some(true))?;
///     assert_eq!(counter.model_count()?, expected.into());
/// }
/// let cofactor = f.condition_var(VarId(1), true)?;
/// # tididi::test_helpers::assert_canonical(&cofactor);
/// assert_eq!(cofactor.model_count()?, 2u32.into());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[non_exhaustive]
pub enum PinSemantics {
    /// Count the conditioned function over the unchanged vtree; each pinned
    /// variable contributes a factor of two on its agreeing branch.
    Cofactor,
    /// Count assignments consistent with the pins; each pinned variable
    /// contributes one on its agreeing branch.
    Evidence,
}

// ── The leaf seed ────────────────────────────────────────────────────────────

/// Count a leaf label under an optional pin and its chosen semantics.
///
/// An unpinned free variable contributes two assignments; a literal contributes
/// one. A disagreeing pin contributes zero, and an agreeing pin contributes one
/// for evidence or two for cofactoring over the unchanged variable universe.
pub(crate) fn leaf_seed(label: LeafLabel, pin: Option<bool>, convention: PinSemantics) -> u64 {
    let agreeing = match convention {
        PinSemantics::Cofactor => 2,
        PinSemantics::Evidence => 1,
    };
    let Some(v) = pin else {
        // Unpinned: the literal determines its variable, the constant does not.
        return match label {
            LeafLabel::Zero => 0,
            LeafLabel::One => 2,
            LeafLabel::Pos | LeafLabel::Neg => 1,
        };
    };
    match label {
        LeafLabel::Zero => 0,
        // Already free of the variable, so the pin only decides whether the
        // variable is still counted.
        LeafLabel::One => agreeing,
        LeafLabel::Pos => u64::from(v) * agreeing,
        LeafLabel::Neg => u64::from(!v) * agreeing,
    }
}

impl Engine {
    /// Run [`Tdd::projected_model_count`] under this batch's resource limits.
    ///
    /// Returns the query's errors, [`OperationError::Stopped`] on cancellation,
    /// or [`OperationError::OutputCap`] if quantification exceeds the node cap.
    /// Copying, quantification and counting share one operation scope; the input
    /// remains unchanged on success and error. Big-integer arithmetic allocations
    /// are outside the best-effort byte budget, as with [`Tdd::model_count`].
    pub fn projected_model_count(&self, tdd: &Tdd, vars: &[VarId]) -> Result<BigUint, OperationError> {
        let Some(home) = tdd.vtree.link_home() else {
            return self.projected_own_count(tdd, vars);
        };
        let _op = self.limits().enter()?;
        let mut gate = self.limits().gate();
        let (mut own, mut free) = (Vec::new(), Vec::new());
        for &var in vars {
            gate.poll(1)?;
            home.rank(var).ok_or(OperationError::VariableNotInVtree(var))?;
            let to = if tdd.vtree.leaf_of(var).is_some() { &mut own } else { &mut free };
            self.limits().try_push(to, var)?;
        }
        gate.flush()?;
        free.sort_unstable();
        free.dedup();
        let count = if tdd.vtree.num_nodes() == 0 {
            u32::from(tdd.is_one()).into()
        } else {
            self.projected_own_count(tdd, &own)?
        };
        Ok(count << free.len())
    }

    /// [`projected_model_count`](Self::projected_model_count) over the
    /// leaves of the diagram's own vtree, `vars` among them.
    fn projected_own_count(&self, tdd: &Tdd, vars: &[VarId]) -> Result<BigUint, OperationError> {
        let lim = self.limits();
        let _op = lim.enter()?;
        tdd.require_structure()?;
        let vtree = tdd.vtree();
        let mut gate = lim.gate();
        let mut selected = Vec::new();
        lim.try_resize(&mut selected, vtree.num_nodes(), false)?;
        for &var in vars {
            gate.poll(1)?;
            selected[vtree.leaf_of(var).ok_or(OperationError::VariableNotInVtree(var))?.idx()] = true;
        }
        gate.flush()?;
        let satisfiable = self.is_sat(tdd)?;
        if vars.is_empty() || !satisfiable {
            return Ok(u32::from(satisfiable).into());
        }

        let mut eliminated = Vec::new();
        for level in vtree.bottomup() {
            gate.poll(1)?;
            if let VtreeNode::Leaf { var, .. } = *vtree.node(level) && !selected[level.idx()] {
                lim.try_push(&mut eliminated, var)?;
            }
        }
        gate.flush()?;
        if eliminated.is_empty() { return self.own_model_count(tdd); }
        let copy = tdd.try_clone_on(self)?;
        let projected = self.exists_vars(copy, &eliminated)?;
        // On a home `projected` can lack a selected variable as well as the
        // eliminated ones.
        let (mut held_selected, mut held_eliminated) = (0, 0);
        for (_, var) in projected.vtree().leaf_bottomup() {
            match vtree.leaf_of(var).is_some_and(|leaf| selected[leaf.idx()]) {
                true => held_selected += 1,
                false => held_eliminated += 1,
            }
        }
        let wanted = selected.iter().filter(|&&s| s).count();
        Ok(self.own_model_count(&projected)? << (wanted - held_selected) >> held_eliminated)
    }

    /// Run [`Tdd::node_counts_u128`] under this engine's allocation and stop limits.
    ///
    /// Returns the query's errors or [`OperationError::Stopped`] on cancellation.
    pub fn node_counts_u128(&self, tdd: &Tdd) -> Result<Vec<Vec<u128>>, OperationError> {
        let lim = self.limits();
        let _op = lim.enter()?;
        let mut gate = lim.gate();
        // The fast half of each column holds the saturated counts.
        let columns = self.count_columns(tdd, &mut gate)?;
        let mut counts = Vec::new();
        lim.reserve_exact(&mut counts, columns.len())?;
        for column in columns {
            gate.poll(1)?;
            counts.push(column.into_parts().0);
        }
        gate.flush()?;
        Ok(counts)
    }

    /// Run [`Tdd::attach_level_counts`](crate::Tdd::attach_level_counts)
    /// using this batch's scratch and resource limits.
    ///
    /// # Errors
    ///
    /// As [`Tdd::attach_level_counts`](crate::Tdd::attach_level_counts):
    /// [`OperationError::IncompatibleWeights`] for weighted marginal levels,
    /// [`OperationError::TableLevel`] for a diagram with tables,
    /// [`OperationError::OverBudget`] when a column's allocation is refused,
    /// and [`OperationError::Stopped`] on cancellation. On error the diagram
    /// keeps whatever counts it kept before.
    pub fn attach_level_counts(&self, tdd: &mut Tdd) -> Result<(), OperationError> {
        let lim = self.limits();
        let _op = lim.enter()?;
        let vtree = Arc::clone(&tdd.vtree);
        let mut counts = LevelCounts::none(self, vtree.num_nodes())?;
        if !tdd.is_zero() {
            let mut gate = lim.gate();
            let columns = self.count_columns(tdd, &mut gate)?;
            gate.flush()?;
            for (i, column) in columns.into_iter().enumerate() {
                let t = VtreeIdx(i as u32);
                if !vtree.node(t).is_leaf() && !tdd.levels[i].is_marginal() {
                    counts.set(t, Arc::new(column));
                }
            }
        }
        tdd.levels.keep_counts(counts);
        Ok(())
    }

    /// The model count's fold with no pin storage, keeping every column.
    fn count_columns(&self, tdd: &Tdd, gate: &mut PollGate) -> Result<Vec<CountVec>, OperationError> {
        let mut cache = QueryCache::new(self, tdd, CountQuery::new(PinSemantics::Cofactor), 0, Retention::All)?;
        cache.refresh(self, tdd, gate)?;
        Ok(cache.into_columns())
    }

    /// [`model_count`](Self::model_count)'s fold started from the topmost
    /// levels `counts` keeps a column for, a copy of which stands in for the
    /// fold of each one's subtree; the output's level keeps none.
    fn model_count_from_kept(&self, tdd: &Tdd, counts: &LevelCounts) -> Result<BigUint, OperationError> {
        CountQuery::admit(tdd)?;
        let lim = self.limits();
        let vtree = &tdd.vtree;
        let n = vtree.num_nodes();
        let mut cols: Vec<CountVec> = Vec::new();
        lim.reserve_exact(&mut cols, n)?;
        cols.resize_with(n, CountVec::default);
        // Whether a level's column is in hand, and whether one above it is.
        let mut held = Vec::new();
        lim.try_resize(&mut held, n, false)?;
        let mut above = Vec::new();
        lim.try_resize(&mut above, n, false)?;
        for (t, left, right) in vtree.internal_bottomup().rev() {
            if !above[t.idx()]
                && let Some(column) = counts.column(t)
                && column.len() == tdd.reference_slot_count(t)
            {
                cols[t.idx()] = column.try_clone_on(self)?;
                held[t.idx()] = true;
            }
            let covered = above[t.idx()] || held[t.idx()];
            above[left.idx()] = covered;
            above[right.idx()] = covered;
        }
        let query = CountQuery::new(PinSemantics::Cofactor);
        let mut gate = lim.gate();
        fold_bottom_up_from(&query.fold(&[]), self, tdd, &mut cols, &held, Retention::Frontier, &mut gate)?;
        gate.finish()?;
        let out = tdd.output;
        Ok(query.output(&cols[out.vtree.idx()], out.local.idx()))
    }

    /// Run [`Tdd::model_count`](crate::Tdd::model_count) using this batch's scratch and resource limits.
    ///
    /// # Errors
    ///
    /// Returns the operation's errors or [`OperationError::Stopped`]
    /// on cancellation. Allocation refusals return
    /// [`OperationError::OverBudget`].
    ///
    /// Buffer growth is charged to the best-effort byte budget; allocations inside
    /// big-integer arithmetic are outside that budget. The input is unchanged.
    pub fn model_count(&self, tdd: &Tdd) -> Result<BigUint, OperationError> {
        let free = tdd.vtree.free_leaves();
        let own = self.own_model_count(tdd)?;
        Ok(if free == 0 { own } else { own << free })
    }

    /// The model count over the leaves of the diagram's own vtree.
    /// The model count of a diagram with a count column, by the value
    /// domain's fold, which reads the coefficients.
    fn counted_model_count(&self, tdd: &Tdd) -> Result<BigUint, OperationError> {
        use crate::value::{FoldInput, IntFold, Retention, ValueDomain};
        let n = tdd.vtree.num_nodes();
        let mut computed: Vec<Option<CountVec>> = Vec::new();
        self.limits().reserve_exact(&mut computed, n)?;
        computed.resize_with(n, || None);
        // A table root's column is its slots' word sums; the walk does not
        // descend under a column it has.
        for t in tdd.table_roots() {
            let a = crate::diagram::tdd::tables::live_under(tdd, t);
            let mut col = CountVec::try_with_width(self, tdd.levels[t.idx()].slot_count())?;
            for (i, v) in crate::diagram::tdd::tables::slot_sums(tdd, t, a).enumerate() {
                col.set(self, i, v)?;
            }
            computed[t.idx()] = Some(col);
        }
        let marginal = |i: usize| tdd.levels[i].is_marginal();
        let root = tdd.output.vtree;
        let input = FoldInput { vtree: &tdd.vtree, levels: &tdd.levels, store: &() };
        let mut gate = self.limits().gate();
        IntFold::ensure(self, root, input, &mut computed, &marginal, Retention::All, |units| gate.poll(units))?;
        gate.flush()?;
        let col = computed[root.idx()].as_ref().expect("the output's level is structural where a count column is");
        Ok(col.get(tdd.output.local.idx()).to_biguint())
    }

    fn own_model_count(&self, tdd: &Tdd) -> Result<BigUint, OperationError> {
        let _op = self.limits().enter()?;
        if tdd.is_zero() { return Ok(BigUint::ZERO); }
        if tdd.is_one() { return Ok(1u32.into()); }
        if let Some(counts) = tdd.levels.counts() {
            // Counts kept with the diagram hold the output's already, or
            // those of levels the fold can start from.
            if let Some(column) = counts.column(tdd.output.vtree) {
                self.limits().check_stop()?;
                return Ok(column.get(tdd.output.local.idx()).to_biguint());
            }
            if counts.any() {
                return self.model_count_from_kept(tdd, counts);
            }
        }
        if tdd.has_pair_counts() || tdd.has_tables() {
            return self.counted_model_count(tdd);
        }
        // The shared counter fold with no pin storage, releasing each child
        // column once its parent has read it.
        QueryCache::new(self, tdd, CountQuery::new(PinSemantics::Cofactor), 0, Retention::Frontier)?
            .read_own(self, tdd)
            .map(|own| own.expect("the constant true is counted above"))
    }
}
