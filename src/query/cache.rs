//! The cached columns and pin observations behind `Counter` and `Evaluation`:
//! observation validation, deferred ancestor refresh and the cached read.

use crate::{Tdd, Engine, OperationError};
use crate::vtree::{VarId, VtreeIdx};
use crate::limits::PollGate;
use crate::value::Retention;
use super::fold::{Column, LevelFold, fold_level, fold_bottom_up};

/// A leaf observation and membership in a pending refresh.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PinState {
    pub(crate) value: Option<bool>,
    pub(crate) dirty: bool,
}

#[derive(Debug)]
pub(crate) struct Observations {
    pub(crate) pins: Vec<PinState>,
    pub(crate) changed: Vec<VtreeIdx>,
    /// Pins on home variables a projection does not have, which change no
    /// column, only the factor a read applies.
    pub(crate) free: Vec<(VarId, bool)>,
    pub(crate) retention: Retention,
    pub(crate) evaluated: bool,
    /// The value over the home the cache kept at its last read stands for
    /// the current pins.
    pub(crate) home_current: bool,
}

impl Observations {
    pub(crate) fn new(eng: &Engine, pin_slots: usize, retention: Retention) -> Result<Self, OperationError> {
        let mut pins = Vec::new();
        eng.limits().try_resize(&mut pins, pin_slots, PinState::default())?;
        let mut changed = Vec::new();
        if pin_slots != 0 && retention == Retention::All { eng.limits().reserve_exact(&mut changed, pin_slots)?; }
        Ok(Self { pins, changed, free: Vec::new(), retention, evaluated: false, home_current: false })
    }

    pub(crate) fn set_pin(&mut self, tdd: &Tdd, var: VarId, val: Option<bool>) -> Result<(), OperationError> {
        let leaf = self.validate_pin(tdd, var)?;
        self.set_any_pin(leaf, var, val);
        Ok(())
    }

    pub(crate) fn observe<L: crate::LiteralInput>(&mut self, tdd: &Tdd, literals: impl AsRef<[L]>) -> Result<(), OperationError> {
        self.apply_pins(tdd, literals.as_ref().iter().map(|&input| {
            input.literal().map(|literal| (literal.var, Some(literal.sign)))
        }))
    }

    pub(crate) fn set_pins(&mut self, tdd: &Tdd, pins: &[(VarId, Option<bool>)]) -> Result<(), OperationError> {
        self.apply_pins(tdd, pins.iter().map(|&pin| Ok(pin)))
    }

    /// Validate every pin in order, then apply them in order, so an invalid
    /// one leaves every observation unchanged.
    fn apply_pins(
        &mut self, tdd: &Tdd,
        pins: impl Iterator<Item = Result<(VarId, Option<bool>), OperationError>> + Clone,
    ) -> Result<(), OperationError> {
        for pin in pins.clone() { self.validate_pin(tdd, pin?.0)?; }
        for pin in pins {
            let (var, val) = pin.expect("validated pin");
            self.set_any_pin(tdd.vtree.leaf_of(var), var, val);
        }
        Ok(())
    }

    pub(crate) fn clear_pins(&mut self) {
        for leaf in 0..self.pins.len() {
            if self.pins[leaf].value.is_some() { self.set_leaf_pin(VtreeIdx(leaf as u32), None); }
        }
        if !self.free.is_empty() {
            self.free.clear();
            self.home_current = false;
        }
    }

    /// The pin on `var`, a validated variable.
    pub(crate) fn pin_of(&self, leaf: Option<VtreeIdx>, var: VarId) -> Option<bool> {
        match leaf {
            Some(leaf) => self.pins[leaf.idx()].value,
            None => self.free.iter().find(|&&(v, _)| v == var).map(|&(_, value)| value),
        }
    }

    fn set_any_pin(&mut self, leaf: Option<VtreeIdx>, var: VarId, val: Option<bool>) {
        let Some(leaf) = leaf else {
            if self.pin_of(None, var) != val {
                self.free.retain(|&(v, _)| v != var);
                self.free.extend(val.map(|value| (var, value)));
                self.home_current = false;
            }
            return;
        };
        self.set_leaf_pin(leaf, val);
    }

    /// Resolve a variable to its structural leaf without changing counter
    /// state; `None` for a home variable a projection does not have.
    pub(crate) fn validate_pin(&self, tdd: &Tdd, var: VarId) -> Result<Option<VtreeIdx>, OperationError> {
        let Some(leaf) = tdd.vtree.leaf_of(var) else {
            return if tdd.vtree.home_has(var) { Ok(None) } else { Err(tdd.vtree.no_leaf_for(var)) };
        };
        // An implicit integer leaf can remain below a marginal parent.
        for level in std::iter::once(leaf).chain(tdd.vtree.node(leaf).parent()) {
            if tdd.levels[level.idx()].is_marginal() {
                return Err(OperationError::MarginalLevel(level));
            }
        }
        Ok(Some(leaf))
    }

    /// Update a validated leaf's pin and record its deferred refresh once.
    fn set_leaf_pin(&mut self, leaf: VtreeIdx, val: Option<bool>) {
        if self.pins[leaf.idx()].value != val {
            self.home_current = false;
        }
        if self.retention == Retention::Frontier {
            if self.pins[leaf.idx()].value != val {
                self.pins[leaf.idx()].value = val;
                self.evaluated = false;
            }
            return;
        }
        if !self.evaluated {
            self.clear_changed();
            self.pins[leaf.idx()].value = val;
            return;
        }
        if self.pins[leaf.idx()].value == val { return; }
        self.pins[leaf.idx()].value = val;
        if !self.pins[leaf.idx()].dirty {
            self.changed.push(leaf);
            self.pins[leaf.idx()].dirty = true;
        }
    }

    /// Append after the changed leaves each one's path up to the first level
    /// already dirty, the leaf first, marking each level dirty, and return
    /// where the paths start.
    ///
    /// A path stops below a level of an earlier path, whose ancestors are all
    /// dirty already, so no level has a dirty descendant on an earlier path:
    /// the paths taken last to first, each from its leaf up, put every level
    /// after its children.
    fn add_ancestors(&mut self, eng: &Engine, tdd: &Tdd, gate: &mut PollGate) -> Result<usize, OperationError> {
        eng.limits().try_resize(&mut self.pins, tdd.vtree.num_nodes(), PinState::default())?;
        let leaves = self.changed.len();
        for i in 0..leaves {
            let mut current = self.changed[i];
            eng.limits().try_push(&mut self.changed, current)?;
            while let Some(parent) = tdd.vtree.node(current).parent() {
                if self.pins[parent.idx()].dirty { break; }
                eng.limits().try_push(&mut self.changed, parent)?;
                self.pins[parent.idx()].dirty = true;
                gate.poll(1)?;
                current = parent;
            }
            gate.poll(1)?;
        }
        Ok(leaves)
    }

    pub(crate) fn invalidate(&mut self) {
        self.evaluated = false;
        self.home_current = false;
        self.clear_changed();
    }

    /// Clear pending traversal membership while retaining its allocated storage.
    pub(crate) fn clear_changed(&mut self) {
        for &level in &self.changed { self.pins[level.idx()].dirty = false; }
        self.changed.clear();
    }
}

/// What a retained query folds and returns: the per-node fold under the
/// current pins, the answer for the constant-false diagram, and the read of
/// the output node's value.
pub(crate) trait CachedQuery {
    /// One level's cached values.
    type Col: Column;
    /// The value a read returns.
    type Output: Clone;
    /// The fold that recomputes a column, borrowing the query and the pins.
    type Fold<'a>: LevelFold<Col = Self::Col> where Self: 'a;

    /// Refuse a diagram this query cannot read.
    fn admit(tdd: &Tdd) -> Result<(), OperationError>;
    /// Select the prepared reader once per refresh, outside the level walk.
    fn uses_prepared_reads(&self) -> bool { false }
    /// The fold under the current pins.
    fn fold<'a>(&'a self, pins: &'a [PinState]) -> Self::Fold<'a>;
    /// The answer for the constant-false diagram, which has no output column.
    fn false_value(&self) -> Self::Output;
    /// Read the output node's value from its level's column.
    fn output(&self, col: &Self::Col, i: usize) -> Self::Output;
    /// The value over the home of a diagram on a projection whose own value
    /// is `own`, `None` for the constant true on a vtree with no node, under
    /// `free`, the pins on home variables the projection does not have.
    fn over_home(&self, own: Option<Self::Output>, tdd: &Tdd, free: &[(VarId, bool)]) -> Self::Output;
}

/// The columns and observations a retained query keeps between reads.
///
/// Reads refresh only what the observations changed and return the output
/// node's value. A failed read invalidates the columns, so the next read
/// recomputes them.
pub(crate) struct QueryCache<Q: CachedQuery> {
    query: Q,
    cols: Vec<Q::Col>,
    /// The last read's value over the home, where the diagram's projection
    /// lacks a home variable: kept because recomputing it calls the query
    /// once per such variable.
    home: Option<Q::Output>,
    pub(super) observations: Observations,
}

impl<Q: CachedQuery> QueryCache<Q> {
    /// Admit `tdd`, reserve one empty column per vtree node and `pin_slots`
    /// pin slots. Columns are allocated on the first read.
    pub(super) fn new(eng: &Engine, tdd: &Tdd, query: Q, pin_slots: usize, retention: Retention) -> Result<Self, OperationError> {
        let lim = eng.limits();
        let _op = lim.enter()?;
        Q::admit(tdd)?;
        if tdd.has_tables() && let Some(&t) = tdd.table_roots().first() {
            return Err(OperationError::TableLevel(t));
        }
        let mut cols = Vec::new();
        lim.reserve_exact(&mut cols, tdd.vtree.num_nodes())?;
        cols.resize_with(tdd.vtree.num_nodes(), Q::Col::default);
        let observations = Observations::new(eng, pin_slots, retention)?;
        lim.check_stop()?;
        Ok(Self { query, cols, home: None, observations })
    }

    /// Refresh pending observations and return the output node's value under
    /// `eng`'s limits. Stops are checked even for a cached or constant answer.
    pub(super) fn read(&mut self, eng: &Engine, tdd: &Tdd) -> Result<Q::Output, OperationError> {
        if self.observations.home_current
            && let Some(home) = &self.home
        {
            let lim = eng.limits();
            let _op = lim.enter()?;
            lim.check_stop()?;
            return Ok(home.clone());
        }
        Ok(match self.read_own(eng, tdd)? {
            Some(own) if tdd.is_zero() || tdd.vtree.free_leaves() == 0 => own,
            own => {
                let home = self.query.over_home(own, tdd, &self.observations.free);
                self.home = Some(home.clone());
                self.observations.home_current = true;
                home
            }
        })
    }

    /// [`read`](Self::read) over the diagram's own vtree; `None` for the
    /// constant true on a vtree with no node.
    pub(super) fn read_own(&mut self, eng: &Engine, tdd: &Tdd) -> Result<Option<Q::Output>, OperationError> {
        let lim = eng.limits();
        let _op = lim.enter()?;
        let result = (|| {
            let mut gate = lim.gate();
            let value = if tdd.is_zero() {
                Some(self.query.false_value())
            } else if tdd.is_one() {
                None
            } else {
                self.refresh(eng, tdd, &mut gate)?;
                let out = tdd.output;
                Some(self.query.output(&self.cols[out.vtree.idx()], out.local.idx()))
            };
            gate.finish()?;
            Ok(value)
        })();
        if result.is_err() { self.observations.invalidate(); }
        result
    }

    /// Recompute the ancestors of changed pins, or every column after an
    /// invalidation, allocating only on a full pass.
    ///
    /// The cache is marked invalid before the fold runs user arithmetic, so an
    /// error or unwinding cannot leave partly refreshed columns as cached answers.
    pub(super) fn refresh(&mut self, eng: &Engine, tdd: &Tdd, gate: &mut PollGate) -> Result<(), OperationError> {
        if self.observations.evaluated && self.observations.changed.is_empty() || tdd.vtree.num_nodes() == 0 { return Ok(()); }
        if self.query.uses_prepared_reads() {
            self.refresh_with::<true>(eng, tdd, gate)
        } else {
            self.refresh_with::<false>(eng, tdd, gate)
        }
    }

    fn refresh_with<const PREPARED: bool>(&mut self, eng: &Engine, tdd: &Tdd, gate: &mut PollGate) -> Result<(), OperationError> {
        let observations = &mut self.observations;
        let incremental = observations.evaluated && observations.retention == Retention::All;
        observations.evaluated = false;
        if incremental {
            let paths = observations.add_ancestors(eng, tdd, gate)?;
            let fold = self.query.fold(&observations.pins);
            let levels = &observations.changed[paths..];
            let mut end = levels.len();
            while end > 0 {
                let start = levels[..end].iter().rposition(|&t| tdd.vtree.node(t).is_leaf()).expect("a path starts at its leaf");
                for &level in &levels[start..end] { fold_level::<_, PREPARED>(&fold, eng, tdd, &mut self.cols, level, gate)?; }
                end = start;
            }
        } else {
            let retention = observations.retention;
            let fold = self.query.fold(&observations.pins);
            // Overwriting a column keeps its cleared u64 certificate and
            // releasing it resets it. The walk releases every column it reads
            // but the output's, released here so that one stored overflow does
            // not keep the output's parent off the fast path for good.
            if retention == Retention::Frontier { fold.release(eng, &mut self.cols[tdd.output.vtree.idx()]); }
            fold_bottom_up::<_, PREPARED>(&fold, eng, tdd, &mut self.cols, retention, gate)?;
        }
        observations.clear_changed();
        observations.evaluated = true;
        Ok(())
    }

    pub(super) fn query(&self) -> &Q { &self.query }

    /// Swap in a new query, invalidating every cached column; observations stay.
    pub(super) fn replace_query(&mut self, query: Q) -> Q {
        self.observations.invalidate();
        std::mem::replace(&mut self.query, query)
    }

    /// The columns, as the last refresh left them.
    pub(super) fn into_columns(self) -> Vec<Q::Col> {
        self.cols
    }
}

/// Owned query state or a temporary engine binding of a persistent query.
pub(crate) enum BoundState<'a, T> { Owned(T), Borrowed(&'a mut T) }
impl<T> BoundState<'_, T> {
    pub(crate) fn get(&self) -> &T {
        match self { Self::Owned(value) => value, Self::Borrowed(value) => value }
    }

    pub(crate) fn get_mut(&mut self) -> &mut T {
        match self { Self::Owned(value) => value, Self::Borrowed(value) => value }
    }
}
