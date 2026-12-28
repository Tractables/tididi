# Changelog

## Unreleased

### Breaking changes

- `Tdd::expand_variables` and `Engine::expand_variables` take the diagram
  by value. Levels that reference no class leaf move into the result and
  each other level is released once rewritten, so the input and the result
  are no longer held whole at once. Migration: pass the diagram, or a clone
  of one still needed.

### Fixed

- A diagram from `Tdd::add` or `Engine::add` with variables summed out could
  come out of a trim holding two equal nodes: the variables summed out were
  dropped as free, and only they allowed the equal nodes above them. Its own
  count was right; `negate`, `exists_var`, `exists_vars` and `or` on it could
  then count wrongly. `minimize` was not affected; `Tdd::trim` and a
  reduction by `ReductionPlan::Prune`, `ReductionPlan::Contract` or
  `ContentTwinPolicy::Skip` were. Those variables now stay summed out until a
  reduction has merged the nodes.
- A sum-out refused for memory or stopped could leave a summed-out level
  that is no region: the next reduction, and the same sum-out again, then
  returned `OperationError::MarginalLevel`. The parts summed out before the
  refusal are now regions.
- `Engine::expand_tables` left such a level where every variable under a
  node of a table is summed out. It now writes the node.
- `Tdd::trim` and a reduction by `ReductionPlan::Contract` could lose or
  double models of a diagram with a node of the vtree over 30 or more
  variables summed out, where the diagram had been cut to assignments under
  which those variables are all free: the trim that drops them skipped one
  of their values as if it were a negative literal. `minimize` and the other
  reductions were not affected.
- `TddBuilder::finish` accepted a pair naming a value slot of a summed-out
  region that has none, as levels copied from two diagrams can hold, and then
  panicked. It now returns an error.
- `Engine::and_model_count` of a constant and a diagram of which only
  variables summed out are left, all under one node of the vtree over 30 or
  more, could return a wrong count or panic. `and` and
  `and_marginalizing_where` were not affected.
- `Engine::and_model_count` of two diagrams that have both summed out the
  variables under one node of the vtree panicked or returned 0. It now
  returns `OperationError::MarginalLevel`, as `and` does.
- `and_clause` and `or_cube` panicked on a diagram with the variables under a
  node of the vtree summed out where no literal names a variable of the home,
  as in the empty clause. The empty clause now gives false and the empty cube
  true, as on any diagram, and a variable the home lacks or an integer zero
  is an error.

## 0.3.0

Every diagram now lives on a home vtree and is stored on the projection of
that home on the variables it uses, with no level for a vtree node it only
passes through. Operations no longer minimize their results unless asked.
Counted homes store a pair that a sum-out repeats once, with a coefficient.
These change the 0.2 API; each breaking change below says what to write
instead.

### Breaking changes

Diagrams on a home:

- Constructors and readers take a `&Home` in place of an `&Arc<Vtree>`:
  `literal`, `Tdd::cube`, `Tdd::one`, `Tdd::zero`, `Tdd::clause`,
  `Tdd::from_models`, `Tdd::from_cubes`, `Tdd::from_columns`, the same
  methods on `Engine` (`Engine::literal` included), `load_tdd`, `read_tdd`,
  `load_tdd_binary` and `read_tdd_binary`. Each returns a diagram on the
  projection of the home on the variables it uses. Migration: build the home
  once with `Home::new(vtree)` and pass `&home` where the `Arc<Vtree>` went;
  every diagram that is combined with another must come from the same home.
  `Home` dereferences to its root `Arc<Vtree>`, and `Tdd::home` returns a
  diagram's home.
- A diagram's `vtree()` is its projection, not the home. A constant is on
  the home's empty projection: `Tdd::one`, `Tdd::zero`, `Engine::one`,
  `Engine::zero` and every operation that returns true or false.
  `exists_var`, `exists_vars`, `forall_vars`, `condition` and `and_exists`
  return a diagram on the projection of the variables the result still
  depends on, and `from_models`, `from_columns` and `from_cubes` leave out a
  variable every model leaves free. Migration: compare functions with
  `Tdd::equivalent`, not vtree identity; read variables through the home
  (`Tdd::home`) when a variable may be free.
- `Tdd::builder`, the `into` vtree of `Engine::tag_level` and the target of
  `Tdd::restructure_to` and `Engine::restructure_to` refuse a vtree that is
  neither a home's root nor a projection, with the new variant
  `OperationError::NotOnHome`. `Tdd::restructure_to` returns
  `TransportStats` in place of `RestructureStats`, which is removed.
- `TddBuilder::finish`, `read_tdd`, `load_tdd`, `read_tdd_binary` and
  `load_tdd_binary` return a diagram on the projection of the home on the
  leaves its pairs use, and false on the empty projection; a diagram with a
  marginal level keeps the builder's vtree. The readers take the supplied
  vtree as naming the home only and accept a file over any projection of
  it; another tree, or a vtree with a summed-out region, is
  `IoError::Format`. `finish` reports a refused allocation in that trim as
  the new `TddBuildError::OverBudget`, the readers as the new
  `IoError::OverBudget`; `TddBuilder::finish_unchecked` does not trim.
- `Engine::at_least_distinct` and `Engine::project_to_subtree` take `key` as
  `impl Into<DistinctKey>`: a `VtreeIdx` of the home as before, or the
  variables under the node, which name the same node on a home and on a
  projection of it; variables that are not exactly one node's leaves give
  `DistinctError::Key`. On a projection they count over every home variable
  under the key's sibling and return a diagram on the projection of the
  same home on the diagram's leaves under `key`.
- `Engine::tag_level` into a vtree on a home returns a diagram on the
  projection of that home on the tagged and code variables, and refuses a
  code that sets a bit past the code variables (`TagError::Tags`); such
  codes collided before.
- `FoldCodes::into` is a `Home` in place of an `Arc<Vtree>`:
  `Engine::prefix_fold` returns its result on the projection of that home
  on the key, the order and the code variables, which the home may extend.
- `Tdd::expand_variables` and `Engine::expand_variables` return a diagram
  on a new home: the class tree grafted over a tree of the constants and
  the free variables. A free variable is a leaf of the home and of no
  projection.
- On a home, `Maintenance` updates accept a variable of the home the
  diagram has no leaf for, and a rebuild or the removal of the last model
  can move the diagram to another projection of the home.

Moving diagrams between vtrees:

- The placements onto a caller's vtree are removed: `Tdd::embed`,
  `Tdd::embed_mirrored`, `Engine::embed`, `Engine::embed_mirrored`,
  `Engine::embed_moving`, `Engine::embed_moving_mirrored`,
  `Engine::embed_with`, `Engine::embed_over`, `Engine::embedding_plan`,
  `Engine::embedding_plan_mirrored`, `Engine::compose_embeddings`,
  `restructure::EmbeddingPlan`, `restructure::EmbedRefused`,
  `Engine::and_onto`, `Engine::and_onto_mirrored`, `apply::AndOntoRefused`,
  `Tdd::graft`, `Engine::graft`, `Tdd::graft_over` and
  `restructure::GraftError`. `EmbedError` loses the variants
  `SourceWeights`, `DestinationWeights` and `Unsummed`. Migration: `and`
  and the other binary operations join operands on different projections
  of one home directly; `Engine::transport` moves a diagram onto a home
  under a renaming of its variables. `Vtree::graft_over` stays.
- `Engine::project_over`, `Engine::project_to_vars` and
  `Tdd::project_to_vars` are removed. Migration: `Tdd::exists_vars`
  followed by `Tdd::minimize` leaves a diagram on the projection of its
  support. `Vtree::project_to_vars` stays.
- `RotationProbe::diagram` is removed: on a projection the probed diagram's
  vtree still carried the home link of the shape before the rotations, and
  a clone of it conjoined with a diagram on the same leaves gave a wrong
  function. `RotationProbe::before`, `after` and `live_pairs_delta` read the
  rebuilt levels.
- `Tdd::splice_subtree_unchecked` and `Tdd::reseat_vtree_unchecked` are
  removed.

Canonical form on request:

- No operation minimizes its result by default. Each one ends with its own
  kernel and the close it needs; its documentation says whether it sets,
  keeps or gives up the certificate, which the new `Tdd::is_canonical`
  reads. `forall_vars` returns a certified result. `Tdd::equivalent`,
  `Tdd::implies` and `Tdd::is_zero` are exact either way; `Tdd::is_one` is
  exact on a minimized diagram. Migration: a caller that wants a canonical
  result asks for it, in Rust with `Engine::minimize` on the result (or
  `Engine::reduce` with a plan for part of the work); in Python with the
  keyword `canonical=True` on every operation that returns a new circuit,
  readers included; in C with the new last field `canonical` of
  `TididiLimits`, which every call that returns a circuit reads and every
  other call rejects when set. `Circuit.minimize` and `tididi_minimize`
  stay.
- `TididiLimits` has a different layout from 0.2.0. Migration: initialize
  it with `tididi_limits_default`.
- Python `Circuit.update` and C `tididi_update` no longer minimize their
  result. Migration: pass `canonical=True` (C: `TididiLimits.canonical`)
  for the 0.2 behavior.
- `Engine::negate_with`, `Tdd::negate_with`,
  `Engine::and_exists_with_reduction` and `Engine::filter_nodes_with` are
  removed. Migration: call the operation, then `Engine::reduce` with the
  plan. `Engine::exists_vars_with` stays: it runs its plan before the
  close, which costs less than `exists_vars` followed by `Engine::reduce`.

Sums and weights named by variables:

- `Tdd::marginalize_levels`, `Engine::marginalize_levels` and
  `Engine::and_marginalizing` are removed. Migration: name the variables
  to sum out with the new `Tdd::marginalize`, `Engine::marginalize` and
  `Engine::and_marginalizing_where`, which take a variable predicate. `Engine::and_model_count` takes a
  variable predicate in place of level targets.
- `Engine::marginal_product_count` is removed: on projections of one home
  an operand records only the summed-out variables of its own projection,
  so the product could not tell which variables both operands had summed
  out. Migration: for `Σ_S (f · g)` use `Engine::and_marginalizing_where`
  with the variables `S`.
- `Tdd::set_weights`, `Tdd::take_weights` and `TddBuilder::set_weights`
  are removed, and `diagram::WeightStore` is renamed `diagram::Weights`.
  Migration: attach weights to the home with `Home::weighted(vtree,
  weights)`; every diagram on that home reads them.
- `EvalAlgebra` has a new required method `one`, the multiplicative
  identity and the value of the constant-true diagram, and a provided
  method `free` for a variable the diagram does not have (`ColumnAlgebra`
  has `free` too). Migration: an implementation adds
  `fn one(&self) -> Self::Value`.
- `exists_var`, `exists_vars`, `exists_vars_with` and the operations built
  on them refuse a diagram with any marginal level with
  `OperationError::MarginalLevel`. Before, a marginal level off the
  quantified variables' paths was accepted and the count could be wrong.

Other removals and changes:

- The stored-pair readers of `TddLevel` are crate-private:
  `pairs_iter_of_idx`, `pairs_iter_of`, `internal_inputs_iter`,
  `pairs_read`, `pair_view` and `stored`, with the types `Pairs`,
  `PairsIter` and `StoredPairs`. Migration: `TddLevel::node_pairs` reads a
  node's pairs, each with its `Coefficient`; `TddLevel::pairs_vec` returns
  each pair as many times as its coefficient; `TddLevel::pair_slices` gives
  slices of a level that stores no coefficients.
- `Tdd::levels` and `Tdd::level` return a `Result`: a table level (below)
  holds no nodes and gives `OperationError::TableLevel`. Migration: add `?`;
  `Engine::expand_tables` writes table levels back as pairs.
- `Engine::and_filter_products` is removed. Migration: conjoin, then
  restrict to the care constraint with `Engine::restrict_to_care`; the
  result agrees with the filtered product under that constraint, and
  `Engine::minimize` makes it canonical.
- `Engine::from_models_direct` is removed. Migration: `Engine::from_models`
  builds the same diagram.
- `Engine::restrict_to_care_bounded` is removed. Migration:
  `Engine::restrict_to_care` runs the same walk; the engine's limits bound
  its work.
- `Tdd::restrict_to_care` and `Engine::restrict_to_care` borrow `care` and
  no longer reduce it first. The walk's cost follows `care` as written, so
  reduce an unreduced care before the call.
- `Quantification::FusedSubtrees` is removed. Migration: `and_exists_with`
  takes `Quantification::Fused` (the default) or `Quantification::Product`.
  The discriminant of `Quantification::Product` changes from 2 to 1.

### Added

- Homes and projections: `vtree::Home` (`Home::new`, `Home::weighted`,
  `Home::counted`, `Home::weights`, `Home::rank`, `Home::rank_range`,
  `Home::node_over`), `Vtree::projection`, `Vtree::empty_projection`,
  `Vtree::sub_projection`, `Vtree::union`, `Vtree::home`, `Vtree::is_on`,
  `Vtree::home_node`, `Vtree::node_at_home`, `Vtree::own_at`,
  `Vtree::region_of`, `vtree::FreeVars` and `Vtree::renamed` (a root vtree
  of the same shape with each leaf's variable renamed).
  `Weights::with_free` with `FreeWeight` sets what `Tdd::weighted_value`
  multiplies in for a home variable the diagram does not have.
- `Tdd::trim` and `Engine::trim` move a diagram onto the projection of its
  home on the leaves its pairs name by a literal. `Tdd::is_one` and the
  sentinel `diagram::TRUE` give the constant true on the empty projection.
  `Tdd::embedded_pair_count` counts the pairs a diagram would hold with a
  level at every node of its home. `Engine::unnamed_nodes` lists the nodes
  no node of their parent level names, where the diagram keeps that
  record.
- `Engine::transport` moves a diagram onto the projection of a home on its
  renamed variables: level for level where the two trees have one shape up
  to mirrors, by rotations where they do not; `Engine::transport_projection`
  checks the vtrees alone, `TransportError` reports a refusal.
- Counted homes: `Home::counted` makes a home whose levels store a
  repeated pair once with a coefficient, as a sum-out in unweighted model
  counting leaves them; `Home::is_counted` reads it. The model count, the
  folds, evaluation and the conjunction read coefficients; other
  operations expand them at entry. `Tdd::pair_copies` and
  `TddLevel::pair_copies` count each pair as many times as its
  coefficient. `TddBuildError::IncompatibleCounting` refuses a counted
  home on a weighted vtree or one already a home, and
  `TddBuildError::CountedLevelOffHome` a level with coefficients given to
  `TddBuilder::replace_level` on a vtree that is not counted.
- Table levels: `LimitConfig::with_table_regions` takes a `TableRegions`
  (cap, scratch, gain; `TableRegions::DEFAULT` is the measured
  configuration), under which a reduction of a diagram with a summed-out
  level on a counted home stores a count subtree over few live variables
  as one vector of counts per node where that is smaller than its pairs.
  The model count, sum-out and the conjunction read tables; operations that
  read every level's nodes expand them or refuse with
  `OperationError::TableLevel`; `Engine::expand_tables` writes them back as
  pairs. `Tdd::has_tables`, `Tdd::table_words`, `Limits::table_stats` and
  `LimitConfig::with_table_clock` measure them.
  `OperationError::TablesUnsupported` refuses them off a counted home. Off
  by default.
- The function merge: `LimitConfig::with_function_merge` merges, in each
  full reduction of a diagram with a summed-out level on a counted home,
  the nodes of a small subtree's root with equal vectors of counts.
  `Limits::function_merge_stats` and `LimitConfig::with_merge_clock`
  measure it; `OperationError::FunctionMergeUnsupported` refuses it off a
  counted home. Off by default.
- `Tdd::is_canonical` reads the canonical certificate.
- Level readers: `TddLevel::node_pairs` with `Coefficient`
  (`to_u128`, `to_biguint`), `TddLevel::pair_slices` with `PairSlices`,
  `TddLevel::pair_copies`, `TddLevel::is_table` and
  `TddLevel::weight_values`.
- `ContentTwinPolicy::Sampled` samples the first content-twin round's
  yield on large diagrams; `ContentTwinSchedule::last_sample_yield` and
  `last_scanned` report it.
- New error variants: `OperationError::NotOnHome`, `TableLevel`,
  `TablesUnsupported`, `FunctionMergeUnsupported` and `WideCoefficient`;
  `TddBuildError::OverBudget`, `RepeatedPair`, `MixedLeafForm`,
  `StructuralRegion`, `IncompatibleCounting` and `CountedLevelOffHome`;
  `IoError::OverBudget`; `DistinctError::Key`; `EmbedError::UnsummedRegion`.

### Performance

Measured end to end in the applications built on the library, in
instruction counts (geometric means over each benchmark set), with equal
answers:

- Diagrams on projections, in tddlog's exact inference: 87 Bayesian
  networks ran in 0.740 of the instructions and 0.737 of the peak memory,
  and 143 compiled circuits in 0.829 of the instructions, of tddlog and the
  library as of 2026-11-16; tddlog's scheduler changes of the same period
  are included. The last library step alone, with tddlog fixed, took the
  circuits to 0.775 and the networks to 0.941.
- Counted homes with table levels and the function merge, in tididi-cnf's
  unweighted model counting: three successive steps ran in 0.953, 0.993
  and 0.970 of the instructions of the library before each, about 0.92
  together. Against the library of 2026-11-30, tididi-cnf on the counted
  form answered 799 of 984 model-counting competition instances in 120 s
  each, against 800, with 0.974 of the wall time on the 769 both answered
  and 0.826 of the total peak memory.
- Over the same steps, tididi-cnf's compilation (no counted home) stayed
  within 0.998 to 1.004 of the library before each step. tddlog builds no
  counted home; the last counted-form step cost it 0.2% to 0.7% by
  benchmark set.
- The twin merge and the function merge no longer clear or allocate
  scratch sized by the largest group or by the whole vtree for each small
  group or subtree they handle. In a tididi-cnf compilation of one large
  instance, folding a group of 550,333 clauses took 800 s instead of
  1,797 s, and a group of 1,100,354 clauses then took 0.897 of the
  instructions, with the same diagram. tididi-cnf's compilation over its
  benchmark sets ran about 2% faster; tddlog's instruction counts did not
  change.

### Fixed

- `Tdd::restructure_to` on a diagram on a home's root left it, when the
  move was refused, on a plain copy of that root part way between the two
  vtrees. It now moves such a diagram as a copy, so an error leaves the
  diagram as it was.
- `Vtree::same_tree` panicked on the empty projection. It now answers
  whether both vtrees are empty.
- `exists_var`, `exists_vars` and `exists_vars_with` (on `Tdd` and
  `Engine`) could answer wrong on a diagram with a marginal level away
  from the quantified leaves; they now return
  `OperationError::MarginalLevel` whenever any level is marginal.
- `TddBuilder::finish` and `read_tdd` accepted a level holding a pair twice,
  within one node or across two, and `negate` and the model count were then
  wrong on the diagram. They now return `TddBuildError::RepeatedPair`,
  unless a level under it is marginal, where a repeated pair is a legal
  multiplicity. The binary reader refuses a repeated pair in a file whose
  levels the trim changes; a file that names every leaf of its projection
  is read with its levels trusted.

## 0.2.0

Breaking changes:

- `and`, `Engine::and`, `Engine::and_restoring`, `Engine::and_onto`,
  `Engine::and_onto_mirrored`, `Engine::and_marginalizing`, `Engine::negate`
  and `Engine::negate_with` take each operand as `impl Into<Cow<'_, Tdd>>`.
  A `Tdd` is consumed as before; a `&Tdd` is read in place and left
  unchanged, so a caller that keeps a diagram no longer clones it first.
  `AndRefused` and `AndOntoRefused` gain a lifetime and hand each operand
  back as it was given, owned or borrowed.
- `PoolSearchConfig`, `PoolRestarts`, `PoolSearchStats`, `StopRules` and
  `SparseRoute` are `#[non_exhaustive]`. Build them from `Default` and their
  `with_*` setters, or `SparseRoute::new` for a constant.
  `StopRules::with_after_pairs` takes an `Option` and replaces
  `StopRules::after_pairs`.

Added:

- `Tdd::forall_vars` and `Engine::forall_vars` quantify variables
  universally; Python has `Circuit.forall` and C has `tididi_forall`.
- `Engine::project_over` removes from a diagram's vtree the variables its
  marginal levels have summed out, keeping its weighted value.
- `PoolSearchConfig::with_restarts` restarts a pool search from random moves
  at its local minimum (`PoolRestarts`, off by default); `PoolSearchStats`
  counts the restarts and those kept.
- `Arithmetic::ScaledFloat` holds weighted values as an `f64` mantissa with
  an exponent of its own: one `f64` operation per product or sum, without
  the signed log domain's `exp` and `ln_1p`.

Fixed:

- An allocation refused while moving an implicit level's references
  panicked; it now returns `OperationError::OverBudget`.
- A streamed sum-out level with 2^30 columns or more wrote references its
  parent misread; it now returns `OperationError::IndexOverflow`.
- On 32-bit targets such as wasm32, two size computations wrapped and an
  operation could index past a table; they now decide as on a 64-bit target.

Performance: conjunction, negation, minimization and summing out are faster,
and more of their allocations are charged to the operation's `Limits`. On
x86-64, summing out under `Arithmetic::ScaledFloat` uses AVX2 where the
processor has it.

## 0.1.1

Documentation and packaging: Python wheels on PyPI, prebuilt C packages on
the GitHub release, and shorter READMEs. The library code is unchanged from
0.1.0.

## 0.1.0

First release.
