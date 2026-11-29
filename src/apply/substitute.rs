//! Simultaneous substitution through the Boolean apply kernels.

use super::compose::SharedCircuit;
use super::disjoin::disjoin_many_on;
use crate::diagram::{LeafLabel, Literal};
use crate::limits::PollGate;
use crate::vtree::{VarId, VtreeNode};
use crate::{Engine, OperationError, Tdd};

impl Engine {
    /// Run [`Tdd::substitute`](crate::Tdd::substitute) using this batch's scratch and resource limits.
    ///
    /// # Errors
    ///
    /// Returns the linked operation's errors; cancellation, allocation refusal and
    /// the output-node cap return [`OperationError::Stopped`],
    /// [`OperationError::OverBudget`] and [`OperationError::OutputCap`], respectively.
    pub fn substitute(
        &self,
        f: Tdd,
        replacements: &[(VarId, &Tdd)],
    ) -> Result<Tdd, OperationError> {
        let result = if replacements.iter().any(|&(_, diagram)| super::extend::needed([&f, diagram])) {
            self.substitute_across(f, replacements)?
        } else {
            self.substitute_with(f, replacements.iter().map(|&(var, diagram)| (var, Replacement::Diagram(diagram))))?
        };
        if replacements.is_empty() {
            return Ok(result);
        }
        super::extend::trimmed(self, result)
    }

    /// Run [`Tdd::rename_vars`](crate::Tdd::rename_vars) using this batch's scratch and resource limits.
    ///
    /// # Errors
    ///
    /// Returns the linked operation's errors; cancellation, allocation refusal and
    /// the output-node cap return [`OperationError::Stopped`],
    /// [`OperationError::OverBudget`] and [`OperationError::OutputCap`], respectively.
    pub fn rename_vars(&self, f: Tdd, renames: &[(VarId, VarId)]) -> Result<Tdd, OperationError> {
        self.substitute_with(
            f,
            renames
                .iter()
                .map(|&(source, target)| (source, Replacement::Literal(Literal::pos(target)))),
        )
    }

    /// Validate replacements into one leaf-indexed table and rebuild through the Boolean kernels.
    fn substitute_with<'a>(
        &self,
        mut f: Tdd,
        replacements: impl ExactSizeIterator<Item = (VarId, Replacement<'a>)>,
    ) -> Result<Tdd, OperationError> {
        let lim = self.limits();
        let _op = lim.enter()?;
        f.require_structure()?;
        if replacements.len() == 0 {
            return Ok(f);
        }
        let mut gate = lim.gate();
        let mut by_leaf = Vec::new();
        lim.try_resize(&mut by_leaf, f.vtree().num_nodes(), None)?;
        // By home rank, the variables named that have no leaf here: f does
        // not depend on them, and their entries are checked as a leaf's are.
        let mut off_leaf = Vec::new();
        for (var, replacement) in replacements {
            gate.poll(1)?;
            let seen = match f.vtree().leaf_of(var) {
                Some(leaf) => by_leaf[leaf.idx()].replace(replacement).is_some(),
                None => {
                    let home = f.vtree().link_home().filter(|_| f.vtree().home_has(var));
                    let Some((home, rank)) = home.and_then(|home| Some((home, home.rank(var)?))) else {
                        return Err(f.vtree().no_leaf_for(var));
                    };
                    if off_leaf.is_empty() {
                        lim.try_resize(&mut off_leaf, home.num_leaves() as usize, false)?;
                    }
                    std::mem::replace(&mut off_leaf[rank as usize], true)
                }
            };
            if seen {
                return Err(OperationError::DuplicateVariable(var));
            }
            match replacement {
                Replacement::Diagram(diagram) => {
                    super::check_vtree(&f, diagram)?;
                    diagram.require_structure()?;
                }
                Replacement::Literal(literal) => {
                    if f.vtree().leaf_of(literal.var).is_none() && !f.vtree().home_has(literal.var) {
                        return Err(OperationError::VariableNotInVtree(literal.var));
                    }
                }
            }
        }
        gate.flush()?;
        if f.is_zero() || f.is_one() {
            self.close(&mut f, &[])?;
            return Ok(f);
        }
        self.substitute_prepared(f, &by_leaf, gate)
    }

    /// [`Engine::substitute`] with diagrams on different projections of one
    /// home: `f` and every replacement placed on the projection holding all
    /// their variables.
    #[cold]
    fn substitute_across(&self, f: Tdd, replacements: &[(VarId, &Tdd)]) -> Result<Tdd, OperationError> {
        let _op = self.limits().enter()?;
        super::extend::refuse_other_homes(std::iter::once(&f).chain(replacements.iter().map(|&(_, diagram)| diagram)))?;
        for &(_, diagram) in replacements {
            diagram.require_structure()?;
        }
        let operands = std::iter::once(std::borrow::Cow::Owned(f))
            .chain(replacements.iter().map(|&(_, diagram)| std::borrow::Cow::Borrowed(diagram)))
            .collect();
        let mut operands = super::extend::on_one::<Vec<_>>(self, operands)?.into_iter();
        let f = operands.next().expect("f").into_owned();
        let placed: Vec<_> = operands.collect();
        self.substitute_with(
            f,
            replacements.iter().zip(&placed).map(|(&(var, _), diagram)| (var, Replacement::Diagram(diagram))),
        )
    }

    /// Rebuild from validated simultaneous replacements while retaining the operation's poll state.
    fn substitute_prepared(
        &self,
        mut f: Tdd,
        by_leaf: &[Option<Replacement<'_>>],
        mut gate: PollGate,
    ) -> Result<Tdd, OperationError> {
        let lim = self.limits();
        self.minimize_plain(&mut f)?;
        let vtree = f.vtree().clone();
        let mut uses = Vec::<Vec<usize>>::new();
        lim.try_resize(&mut uses, vtree.num_nodes(), Vec::new())?;
        for t in vtree.bottomup() {
            gate.poll(1)?;
            let width = if vtree.node(t).is_leaf() {
                3
            } else {
                f.stored_level(t).nodes().len()
            };
            lim.try_resize(&mut uses[t.idx()], width, 0)?;
            if let VtreeNode::Internal { left, right, .. } = *vtree.node(t) {
                for node in f.stored_level(t).nodes() {
                    for pair in f.stored_level(t).pairs_iter_of(&node) {
                        gate.poll(1)?;
                        uses[left.idx()][pair.left.raw() as usize] += 1;
                        uses[right.idx()][pair.right.raw() as usize] += 1;
                    }
                }
            }
        }
        uses[f.output().vtree.idx()][f.output().local.idx()] += 1;
        let mut columns = Vec::<Vec<SharedCircuit>>::new();
        lim.reserve_exact(&mut columns, vtree.num_nodes())?;
        columns.resize_with(vtree.num_nodes(), Vec::new);
        for t in vtree.bottomup() {
            gate.poll(1)?;
            match *vtree.node(t) {
                VtreeNode::Leaf { var: crate::vtree::REGION_VAR, .. } => crate::vtree::region_unsupported("substitute"),
                VtreeNode::Leaf { var, .. } => {
                    let replacement =
                        by_leaf[t.idx()].unwrap_or(Replacement::Literal(Literal::pos(var)));
                    lim.reserve_exact(&mut columns[t.idx()], 3)?;
                    // LeafLabel's stable slot order is One, Pos, Neg.
                    debug_assert_eq!(LeafLabel::Pos as usize, 1);
                    for (slot, &count) in uses[t.idx()].iter().enumerate() {
                        let value = if count == 0 {
                            SharedCircuit::default()
                        } else {
                            let value = if slot == 0 {
                                self.cube_on(&vtree, std::iter::empty::<Literal>())?
                            } else {
                                match replacement {
                                    Replacement::Diagram(diagram) => {
                                        let value = diagram.try_clone_on(self)?;
                                        if slot == 2 {
                                            self.negate(value)?
                                        } else {
                                            value
                                        }
                                    }
                                    Replacement::Literal(literal) => self.cube_on(
                                        &vtree,
                                        [if slot == 2 {
                                            literal.negated()
                                        } else {
                                            literal
                                        }],
                                    )?,
                                }
                            };
                            SharedCircuit::new(value, count)
                        };
                        columns[t.idx()].push(value);
                    }
                }
                VtreeNode::Internal { left, right, .. } => {
                    let level = f.stored_level(t);
                    lim.reserve_exact(&mut columns[t.idx()], level.nodes().len())?;
                    for (i, node) in level.nodes().iter().enumerate() {
                        // One balanced disjunction per node rather than a linear fold over its pairs.
                        let mut terms = Vec::new();
                        terms
                            .try_reserve(level.pair_count_at(i))
                            .map_err(|_| OperationError::OverBudget)?;
                        for pair in level.pairs_iter_of(&node) {
                            gate.poll(1)?;
                            let a = columns[left.idx()][pair.left.raw() as usize].take(self)?;
                            let b = columns[right.idx()][pair.right.raw() as usize].take(self)?;
                            terms.push(super::conjoin::conjoin_either(self, a.into(), b.into())?);
                        }
                        let result = disjoin_many_on(self, terms)?;
                        columns[t.idx()].push(SharedCircuit::new(result, uses[t.idx()][i]));
                    }
                    columns[left.idx()] = Vec::new();
                    columns[right.idx()] = Vec::new();
                }
            }
        }
        gate.flush()?;
        let mut result = columns[f.output().vtree.idx()][f.output().local.idx()].take(self)?;
        self.close(&mut result, &[])?;
        Ok(result)
    }
}

/// A borrowed function or a literal to materialize when its source leaf is visited.
#[derive(Clone, Copy)]
enum Replacement<'a> {
    Diagram(&'a Tdd),
    Literal(Literal),
}
