//! Resource limits, cancellation and work measurements.
//!
//! Configure a batch with [`Context::with_limits`](crate::Context::with_limits),
//! or use [`Limits::scope`] to install a [`LimitConfig`] on an existing engine.
//! [`Limits::meters`] reports the work charged to that engine.
//!
//! The memory budget covers tracked reservations within one operation. It is
//! not a process-memory limit: untracked allocations can exceed it and may abort
//! on allocator failure. Nested operations share their parent's charges.
//! Output-node limits apply to the operations listed on
//! [`LimitConfig::with_output_node_cap`]. Cancellation takes effect at poll points.

mod error;
pub(crate) mod growth;
mod memory;
mod meters;
mod poll;
mod stop;

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::time::Instant;

pub use error::OperationError;
pub use memory::MemoryHooks;
pub use meters::{OperationMetrics, ConjunctionProgress, LevelRefusal};
pub use stop::{StopDecision, StopRules, StopAt};
use stop::Quiet;

pub(crate) use growth::PAIR_ELEM_BYTES;
pub(crate) use growth::{Charged, Transient};

pub(crate) use poll::{PollGate, TimeTests, TIME_TEST_PAIRS};


/// A cancellation callback receiving the current measurements and poll time.
/// See [`LimitConfig::stop_callback`] for invocation order.
#[derive(Clone)]
pub struct StopCallback(Arc<StopCallbackFn>);

type StopCallbackFn = dyn Fn(&OperationMetrics, Instant) -> StopDecision + Send + Sync;

impl StopCallback {
    /// Own a callback and its captured state, which must support transfer between threads.
    ///
    /// Share a cancellation flag with the caller:
    ///
    /// ```
    /// use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
    /// use tididi::limits::{StopCallback, StopDecision};
    ///
    /// let cancelled = Arc::new(AtomicBool::new(false));
    /// let flag = Arc::clone(&cancelled);
    /// let callback = StopCallback::new(move |_, _| {
    ///     if flag.load(Ordering::Relaxed) { StopDecision::Stop }
    ///     else { StopDecision::Continue }
    /// });
    /// cancelled.store(true, Ordering::Relaxed);
    /// let meters = tididi::Engine::new().limits().meters();
    /// assert_eq!(callback.decide(&meters, std::time::Instant::now()), StopDecision::Stop);
    /// ```
    pub fn new(decide: impl Fn(&OperationMetrics, Instant) -> StopDecision + Send + Sync + 'static) -> Self {
        Self(Arc::new(decide))
    }

    /// Ask the installed policy at the current meters and clock reading.
    pub fn decide(&self, meters: &OperationMetrics, now: Instant) -> StopDecision {
        (self.0)(meters, now)
    }
}

impl std::fmt::Debug for StopCallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StopCallback")
    }
}

/// When a conjunction level takes the sparse route instead of the dense grid.
///
/// A level whose grid holds more than `min_grid` cells, or whose operands'
/// pairs make more than `min_grid` combinations, takes the sparse route when
/// its live pairs, multiplied together and by `sparsity`, fall short of the
/// grid. Lower values send more levels down the sparse route. The route
/// changes the work, never the result. Build one with [`SparseRoute::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SparseRoute {
    /// How much sparser than its grid a level must be.
    pub sparsity: u32,
    /// Grid cells, or operand pair combinations, above which a level may
    /// take the sparse route.
    pub min_grid: usize,
}

impl SparseRoute {
    /// The route every engine starts with.
    pub const DEFAULT: SparseRoute = SparseRoute::new(64, 4096);

    /// The route with these two thresholds.
    ///
    /// ```
    /// use tididi::limits::{LimitConfig, SparseRoute};
    ///
    /// const EVERY_LEVEL: SparseRoute = SparseRoute::new(1, 0);
    /// let config = LimitConfig::none().with_sparse_route(EVERY_LEVEL);
    /// assert_eq!(config.sparse_route().min_grid, 0);
    /// ```
    #[must_use]
    pub const fn new(sparsity: u32, min_grid: usize) -> SparseRoute {
        SparseRoute { sparsity, min_grid }
    }
}

impl Default for SparseRoute {
    fn default() -> SparseRoute {
        SparseRoute::DEFAULT
    }
}

/// Table levels: a reduction stores a count subtree with at most `cap`
/// live variables as one vector of counts per node, where that is smaller
/// than its pairs; a conjunction keeps a table while its live variables
/// stay at most `keep`. Only on unweighted diagrams on a counted home
/// ([`Home::counted`](crate::vtree::Home::counted)); a reduction of any
/// other diagram with a summed-out level refuses it
/// ([`OperationError::TablesUnsupported`]). Changes the work and the
/// representation, never a count.
///
/// An engine starts without table levels. [`TableRegions::DEFAULT`] is the
/// configuration measured fastest on unweighted model counting, together
/// with the function merge ([`LimitConfig::with_function_merge`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TableRegions {
    /// The most live variables a subtree may have to become a table.
    pub cap: u32,
    /// The most live variables a table keeps through a conjunction.
    pub keep: u32,
    /// A subtree becomes a table only where the widest vectors a
    /// tabulation of it holds are at most `scratch` times the pairs and
    /// words it replaces.
    pub scratch: u32,
    /// A subtree becomes a table only where `gain` times its words are
    /// under the pairs and words it replaces.
    pub gain: u32,
}

impl TableRegions {
    /// Tables of at most 8 live variables, kept up to 10, with `scratch` 4
    /// and `gain` 1.
    pub const DEFAULT: TableRegions = TableRegions::new(8, 10);

    /// Tables of at most `cap` live variables, kept up to `keep`, with
    /// `scratch` 4 and `gain` 1.
    ///
    /// # Panics
    ///
    /// Panics if `cap` is 0 or above 16, or `keep` is below `cap` or above 16.
    #[must_use]
    pub const fn new(cap: u32, keep: u32) -> TableRegions {
        assert!(cap >= 1 && cap <= 16 && keep >= cap && keep <= 16, "table caps out of range");
        // Measured on a model-counting benchmark with the function merge on:
        // scratch 1 missed subtrees whose lower levels hold about as many
        // words as the subtree has pairs, and gain 1 beat gain 4 once the
        // merge keeps the small subtrees as pairs.
        TableRegions { cap, keep, scratch: 4, gain: 1 }
    }

    /// These table regions with the cut's factors `scratch` and `gain`.
    ///
    /// # Panics
    ///
    /// Panics if either is 0.
    #[must_use]
    pub const fn with_cut(self, scratch: u32, gain: u32) -> TableRegions {
        assert!(scratch >= 1 && gain >= 1, "table cut factors out of range");
        TableRegions { scratch, gain, ..self }
    }
}

/// What table levels cost and saved on an engine since it was made
/// ([`Limits::table_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TableStats {
    /// Subtrees made tables.
    pub roots: u64,
    /// Pairs those subtrees held.
    pub tabulated_pairs: u64,
    /// Words their tables stored.
    pub tabulated_words: u64,
    /// Tables expanded back to pairs.
    pub expansions: u64,
    /// Words those tables held.
    pub expanded_words: u64,
    /// Of `expansions`, tables a conjunction's other operand had a leaf
    /// under, where the table route did not run.
    pub expanded_for_operand: u64,
    /// Of `expansions`, tables a sum-out folded only part of.
    pub expanded_for_sum: u64,
    /// Tables a conjunction carried to its result unread.
    pub carried: u64,
    /// Tables a conjunction's table route built.
    pub routed: u64,
    /// Tables a sum-out folded to a count column.
    pub folded: u64,
    /// Tables a sum-out folded in part, staying tables.
    pub folded_inside: u64,
    /// Nodes at the roots of `roots`, before equal vectors were merged.
    pub root_nodes: u64,
    /// Slots of those roots after equal vectors were merged.
    pub root_slots: u64,
    /// Of `tabulated_pairs`, pairs at or under a table root that the last
    /// operation expanding a table expanded.
    pub reexpanded_pairs: u64,
    /// Of `expanded_for_operand`, tables where the table route's conditions
    /// held: the other operand has no region and no table under the node
    /// over its variables in the table, the table's and its variables number
    /// at most 16, and those the conjunction does not sum at most `keep`.
    pub route_held: u64,
    /// Words of the tables counted in `route_held`.
    pub route_held_words: u64,
    /// Words of the tables where the route's conditions failed on a region
    /// or a table of the other operand.
    pub route_region_words: u64,
    /// Words of the tables where they failed on more than 16 variables.
    pub route_wide_words: u64,
    /// Words of the tables where they failed on more than `keep` variables
    /// left unsummed.
    pub route_out_words: u64,
    /// Conjunctions with a table operand.
    pub table_conjunctions: u64,
    /// Ticks of the table clock ([`LimitConfig::with_table_clock`]) spent
    /// choosing, making and compacting tables.
    pub tabulation_ticks: u64,
    /// Ticks of the table clock spent expanding tables.
    pub expansion_ticks: u64,
    /// Ticks of the table clock spent in conjunctions with a table operand,
    /// their expansions and tabulations included.
    pub conjunction_ticks: u64,
}

/// Which work a span of the table clock is booked to
/// ([`Limits::record_table_ticks`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum TableWork {
    Tabulation,
    Expansion,
    Conjunction,
}

impl TableStats {
    const ZERO: TableStats = TableStats {
        roots: 0,
        tabulated_pairs: 0,
        tabulated_words: 0,
        expansions: 0,
        expanded_words: 0,
        expanded_for_operand: 0,
        expanded_for_sum: 0,
        carried: 0,
        routed: 0,
        folded: 0,
        folded_inside: 0,
        root_nodes: 0,
        root_slots: 0,
        reexpanded_pairs: 0,
        route_held: 0,
        route_held_words: 0,
        route_region_words: 0,
        route_wide_words: 0,
        route_out_words: 0,
        table_conjunctions: 0,
        tabulation_ticks: 0,
        expansion_ticks: 0,
        conjunction_ticks: 0,
    };
}

/// What the function merge ([`LimitConfig::with_function_merge`]) did on an
/// engine since it was made ([`Limits::function_merge_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FunctionMergeStats {
    /// Full reductions that keyed at least one subtree.
    pub passes: u64,
    /// Subtree roots keyed.
    pub roots: u64,
    /// Pairs at and under those roots.
    pub keyed_pairs: u64,
    /// Nodes at those roots.
    pub nodes: u64,
    /// Distinct count functions among those nodes.
    pub classes: u64,
    /// Roots left alone because an entry passed `u128`.
    pub overflow_roots: u64,
    /// Pairs at and under those roots.
    pub overflow_pairs: u64,
    /// Roots left alone because a node there denotes zero.
    pub zero_roots: u64,
    /// Pairs at and under those roots.
    pub zero_pairs: u64,
    /// Ticks of the merge clock ([`LimitConfig::with_merge_clock`]) spent in
    /// the pass, its prune included.
    pub ticks: u64,
}

/// Resource limits and callbacks to install together on an engine.
///
/// Start with [`LimitConfig::none`], set the bounds needed by the application,
/// then install them with [`Limits::scope`] for a block or [`Limits::install`]
/// until explicitly replaced. Installing a configuration replaces every setting;
/// [`Limits::edit`] changes selected settings while preserving the rest.
///
/// ```
/// use tididi::Engine;
/// use tididi::limits::LimitConfig;
///
/// let engine = Engine::new();
/// let config = LimitConfig::none()
///     .with_memory_budget_bytes(Some(64 * 1024 * 1024))
///     .with_output_node_cap(Some(100_000));
/// let _limits = engine.limits().scope(config);
/// // Checked operations here use these limits; dropping _limits restores the prior set.
/// ```
///
/// The byte budget covers charged allocation growth within one operation;
/// it is not a process-memory cap. A deadline is cooperative: it is observed
/// at operation poll points, not by preempting running code. The output-node
/// cap applies only to the operations listed on [`Self::with_output_node_cap`].
#[derive(Clone, Debug, Default)]
pub struct LimitConfig {
    memory_budget_bytes: Option<u64>,
    output_node_cap: Option<u64>,
    stop: StopRules,
    stop_callback: Option<StopCallback>,
    memory_hooks: MemoryHooks,
    conjunction_progress: bool,
    sparse_route: SparseRoute,
    table_regions: Option<TableRegions>,
    table_clock: Option<fn() -> u64>,
    function_merge: bool,
    merge_clock: Option<fn() -> u64>,
}

impl LimitConfig {
    /// No limits or callbacks.
    #[must_use]
    pub fn none() -> LimitConfig {
        LimitConfig::default()
    }

    /// Set the soft byte budget. Best effort: only the reservations routed
    /// through the engine are charged, so an operation can run past it. `None`
    /// arms none; an allocator refusal is still [`OperationError::OverBudget`].
    #[must_use]
    pub fn with_memory_budget_bytes(mut self, bytes: Option<u64>) -> LimitConfig {
        self.memory_budget_bytes = bytes;
        self
    }

    /// Set the cap on emitted nodes for conjunction, checked construction,
    /// structural projection, and care rebuilding; `None` arms none.
    ///
    /// Each operation states which intermediate nodes it counts; exceeding
    /// the cap returns [`OperationError::OutputCap`]. Complementation and the
    /// operations built on it (`or`, `xor`, `ite`, `implies`) are bounded by
    /// the byte budget and the stop rules, not by this cap.
    #[must_use]
    pub fn with_output_node_cap(mut self, cap: Option<u64>) -> LimitConfig {
        self.output_node_cap = cap;
        self
    }

    /// Set cancellation thresholds; `StopRules::default()` disables them.
    #[must_use]
    pub fn with_stop_rules(mut self, stop: StopRules) -> LimitConfig {
        self.stop = stop;
        self
    }

    /// Set a deadline independently of output size, preserving the other stop rules
    /// and callback. [`Self::without_stop_rules`] clears all cancellation settings.
    ///
    /// The deadline replaces any unconditional bound, an earlier deadline or a
    /// bound on the work clock alike; [`Self::with_deadline_at_most`] keeps the
    /// bound already set and stops at whichever comes first.
    ///
    /// A poll reads the clock when 64 polls have passed since the last
    /// reading, or 2^16 units of work have been charged since it, and
    /// otherwise answers from that reading: a stop lands late by at most one
    /// such span, never early. A deadline already past when the
    /// configuration is installed stops the first poll, and a stop callback
    /// sees a fresh instant at every poll.
    #[must_use]
    pub fn with_deadline(mut self, deadline: Option<Instant>) -> LimitConfig {
        self.stop.unconditional = deadline.map(StopAt::Time);
        self
    }

    /// Stop no later than `deadline`, keeping every bound already set.
    ///
    /// An unconditional deadline that falls earlier is kept, and a later one
    /// is moved up to `deadline`. An unconditional bound on the work clock is
    /// kept too, and the deadline is added through the stop callback: the
    /// callback installed in its place stops once `deadline` has passed and
    /// otherwise asks the callback set before, if any. The size-conditional
    /// bound and the other limits are unchanged.
    ///
    /// Use it to give one stage a share of the time while honoring whatever
    /// the caller armed around it, as with [`Limits::edit`]:
    ///
    /// ```
    /// use std::time::{Duration, Instant};
    /// use tididi::Engine;
    /// use tididi::limits::{LimitConfig, StopAt};
    ///
    /// let engine = Engine::new();
    /// let run_ends = Instant::now() + Duration::from_secs(60);
    /// let _run = engine.limits().scope(LimitConfig::none().with_deadline(Some(run_ends)));
    /// {
    ///     // A stage asking for more time than the run has left keeps the run's deadline.
    ///     let _stage = engine.limits().edit(|config| config.with_deadline_at_most(run_ends + Duration::from_secs(5)));
    ///     assert_eq!(engine.limits().armed().stop_rules().unconditional, Some(StopAt::Time(run_ends)));
    /// }
    /// let stage_ends = run_ends - Duration::from_secs(30);
    /// let _stage = engine.limits().edit(|config| config.with_deadline_at_most(stage_ends));
    /// assert_eq!(engine.limits().armed().stop_rules().unconditional, Some(StopAt::Time(stage_ends)));
    /// ```
    #[must_use]
    pub fn with_deadline_at_most(mut self, deadline: Instant) -> LimitConfig {
        match self.stop.unconditional {
            Some(StopAt::Time(earlier)) => self.stop.unconditional = Some(StopAt::Time(earlier.min(deadline))),
            None => self.stop.unconditional = Some(StopAt::Time(deadline)),
            Some(StopAt::WorkUnits(_)) => {
                // One unconditional slot holds one clock, so the wall rides the callback.
                let previous = self.stop_callback.take();
                self.stop_callback = Some(StopCallback::new(move |meters, now| {
                    if now >= deadline {
                        StopDecision::Stop
                    } else {
                        previous.as_ref().map_or(StopDecision::Continue, |callback| callback.decide(meters, now))
                    }
                }));
            }
        }
        self
    }

    /// Remove the stop bounds and callback, leaving memory and output limits unchanged.
    #[must_use]
    pub fn without_stop_rules(mut self) -> LimitConfig {
        self.stop = StopRules::NONE;
        self.stop_callback = None;
        self
    }

    /// Set the cancellation callback; `None` removes it.
    /// See [`Self::stop_callback`] for invocation order.
    #[must_use]
    pub fn with_stop_callback(mut self, s: Option<StopCallback>) -> LimitConfig {
        self.stop_callback = s;
        self
    }

    /// Set the host's memory hooks; [`MemoryHooks::NONE`] disables them.
    #[must_use]
    pub fn with_memory_hooks(mut self, m: MemoryHooks) -> LimitConfig {
        self.memory_hooks = m;
        self
    }

    /// Enable progress reporting through [`OperationMetrics::conjunction`].
    /// Disabling it leaves the last recorded progress unchanged.
    #[must_use]
    pub fn with_conjunction_progress(mut self, on: bool) -> LimitConfig {
        self.conjunction_progress = on;
        self
    }

    /// Set or clear table levels ([`TableRegions`]); none by default.
    #[must_use]
    pub fn with_table_regions(mut self, tables: Option<TableRegions>) -> LimitConfig {
        self.table_regions = tables;
        self
    }

    /// Set or clear the clock read around table work, whose differences
    /// [`TableStats`] sums; none by default. Any monotone counter serves,
    /// an instruction counter included.
    #[must_use]
    pub fn with_table_clock(mut self, clock: Option<fn() -> u64>) -> LimitConfig {
        self.table_clock = clock;
        self
    }

    /// Set when conjunction levels take the sparse route.
    #[must_use]
    pub fn with_sparse_route(mut self, route: SparseRoute) -> LimitConfig {
        self.sparse_route = route;
        self
    }

    /// Turn the function merge on or off; off by default. A full reduction
    /// of a diagram with a summed-out level then computes, at the topmost
    /// subtrees with at most 8 live variables and at most 2^20 pairs, each
    /// node's vector of counts over those variables, and merges the nodes
    /// of the subtree's root whose vectors are equal. Changes the work and
    /// the representation, never a count. Only on unweighted diagrams on a
    /// counted home ([`Home::counted`](crate::vtree::Home::counted)); a full
    /// reduction of any other diagram with a summed-out level refuses it
    /// ([`OperationError::FunctionMergeUnsupported`]).
    #[must_use]
    pub fn with_function_merge(mut self, on: bool) -> LimitConfig {
        self.function_merge = on;
        self
    }

    /// Set or clear the clock read around the function merge, whose
    /// differences [`FunctionMergeStats::ticks`] sums; none by default. Any
    /// monotone counter serves, an instruction counter included.
    #[must_use]
    pub fn with_merge_clock(mut self, clock: Option<fn() -> u64>) -> LimitConfig {
        self.merge_clock = clock;
        self
    }


    /// The soft budget, in bytes, that one operation may grow its storage by
    /// before it fails with [`OperationError::OverBudget`]. `None` disables the
    /// predictive check; the fallible reserves still catch an allocator refusal.
    #[must_use]
    #[inline]
    pub fn memory_budget_bytes(&self) -> Option<u64> {
        self.memory_budget_bytes
    }

    /// The emitted-node cap for the operations listed by [`Self::with_output_node_cap`].
    /// Exceeding it returns [`OperationError::OutputCap`].
    #[must_use]
    #[inline]
    pub fn output_node_cap(&self) -> Option<u64> {
        self.output_node_cap
    }

    /// The installed stop bounds, independently of the callback.
    ///
    /// Read them to change one bound while preserving the other:
    /// `let stop = s.stop_rules().with_after_pairs(Some((n, at))); s.with_stop_rules(stop)`.
    #[must_use]
    #[inline]
    pub fn stop_rules(&self) -> StopRules {
        self.stop
    }

    /// The callback invoked before cancellation thresholds are checked at each poll.
    ///
    /// It receives the current measurements and poll time, even when no threshold
    /// is configured. Returning [`StopDecision::ReplaceRules`] changes the active
    /// thresholds, which [`Limits::armed`] reports.
    #[must_use]
    #[inline]
    pub fn stop_callback(&self) -> Option<StopCallback> {
        self.stop_callback.clone()
    }

    /// The host's memory hooks.
    #[must_use]
    #[inline]
    pub fn memory_hooks(&self) -> MemoryHooks {
        self.memory_hooks.clone()
    }

    /// Whether conjunctions update [`OperationMetrics::conjunction`].
    #[must_use]
    #[inline]
    pub fn conjunction_progress_enabled(&self) -> bool {
        self.conjunction_progress
    }

    /// When conjunction levels take the sparse route.
    #[must_use]
    #[inline]
    pub fn sparse_route(&self) -> SparseRoute {
        self.sparse_route
    }

    /// The table levels set, if any.
    #[must_use]
    #[inline]
    pub fn table_regions(&self) -> Option<TableRegions> {
        self.table_regions
    }

    /// The table clock set, if any ([`Self::with_table_clock`]).
    #[must_use]
    #[inline]
    pub fn table_clock(&self) -> Option<fn() -> u64> {
        self.table_clock
    }

    /// Whether the function merge is on ([`Self::with_function_merge`]).
    #[must_use]
    #[inline]
    pub fn function_merge(&self) -> bool {
        self.function_merge
    }

    /// The merge clock set, if any ([`Self::with_merge_clock`]).
    #[must_use]
    #[inline]
    pub fn merge_clock(&self) -> Option<fn() -> u64> {
        self.merge_clock
    }
}

/// Active resource limits and work measurements for one engine.
///
/// Callbacks may inspect or change settings without holding an internal borrow.
pub struct Limits {
    /// The soft byte budget, or `u64::MAX` when none is armed, which the
    /// saturating in-flight meter never exceeds. Every reservation compares
    /// the meter with this word. It is not an `Option<u64>`: that leaves its
    /// payload unwritten when `None`, and a compare scheduled before the tag
    /// test then branches on unwritten bytes.
    budget_ceiling: Cell<u64>,
    /// Whether a soft budget is armed, `budget_ceiling` holding it.
    budget_armed: Cell<bool>,
    in_flight_bytes: Cell<u64>,
    pairs_in_flight: Cell<u64>,
    pairs_level_charge: Cell<u64>,
    work_clock: Cell<u64>,
    stop: Cell<StopRules>,
    /// The last clock reading a cancellation test took ([`poll::CLOCK_POLLS`]).
    clock: Cell<poll::ClockReading>,
    stop_callback: RefCell<Option<StopCallback>>,
    /// The readings under which `stop` and `stop_callback` cannot stop an
    /// operation, kept with them wherever either is set.
    quiet: Cell<Quiet>,
    output_node_cap: Cell<Option<u64>>,
    bounded_growth: Cell<bool>,
    conjunction_progress: Cell<bool>,
    conjunction: Cell<Option<ConjunctionProgress>>,
    sparse_route: Cell<SparseRoute>,
    table_regions: Cell<Option<TableRegions>>,
    table_clock: Cell<Option<fn() -> u64>>,
    table_stats: Cell<TableStats>,
    /// The operation serial, advanced at each outermost operation.
    op_serial: Cell<u64>,
    /// The home rank ranges of the table roots the last operation that
    /// expanded tables expanded: that operation's serial, its home's
    /// address, the ranges.
    expanded_ranges: RefCell<(u64, usize, Vec<std::ops::Range<u32>>)>,
    function_merge: Cell<bool>,
    merge_clock: Cell<Option<fn() -> u64>>,
    function_merge_stats: Cell<FunctionMergeStats>,
    memory_hooks: RefCell<MemoryHooks>,
    /// Whether `memory_hooks` holds hooks, set with it: a reservation with
    /// none reads this flag and leaves the `RefCell` alone.
    hooked: Cell<bool>,
    /// The address-space ceiling, answered once per install: it is stable for
    /// the life of the memory hooks, and the growth machinery asks per huge level.
    vas_limit: Cell<Option<Option<u64>>>,
    /// The last address-space headroom read from the host in this
    /// operation, with the meters at that read
    /// ([`Limits::headroom_short_of`]); cleared where the meters are.
    room_reading: Cell<Option<memory::RoomReading>>,
    /// Bytes [`Limits::release_bytes`] has given back, never reset: with the
    /// in-flight meter, the bytes charged since a reading.
    released_bytes: Cell<u64>,
    #[cfg(test)]
    poll_stride_pin: Cell<Option<u64>>,
    /// Operations in flight on this engine; the meters are zeroed when it
    /// goes from zero to one.
    op_depth: Cell<u32>,
    #[cfg(test)]
    refuse_after: Cell<Option<u32>>,
    #[cfg(test)]
    width_cap_pin: Cell<Option<usize>>,
    #[cfg(test)]
    slot_cap_pin: Cell<Option<usize>>,
    #[cfg(test)]
    list_cap_pin: Cell<Option<usize>>,
    /// Bytes asked for by the most recent reserve the allocator turned down.
    /// An allocator refusal and a soft-budget refusal both arrive as
    /// [`OperationError::OverBudget`]; the size tells a caller which it was.
    refused_bytes: Cell<Option<u64>>,
    /// The level the operation in flight refused before building it.
    refused_level: Cell<Option<LevelRefusal>>,
}

/// A work-clock reading to compare with [`Limits::work_since`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkMark(u64);

impl std::fmt::Debug for Limits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Limits")
            .field("armed", &self.armed())
            .field("meters", &self.meters())
            .finish()
    }
}

impl Limits {
    /// No configured limits and zeroed measurements.
    #[must_use]
    pub(crate) const fn new() -> Limits {
        Limits {
            budget_ceiling: Cell::new(u64::MAX),
            budget_armed: Cell::new(false),
            in_flight_bytes: Cell::new(0),
            pairs_in_flight: Cell::new(0),
            pairs_level_charge: Cell::new(0),
            work_clock: Cell::new(0),
            stop: Cell::new(StopRules::NONE),
            clock: Cell::new(poll::ClockReading::NONE),
            stop_callback: RefCell::new(None),
            quiet: Cell::new(Quiet::NONE),
            output_node_cap: Cell::new(None),
            bounded_growth: Cell::new(false),
            conjunction_progress: Cell::new(false),
            conjunction: Cell::new(None),
            sparse_route: Cell::new(SparseRoute::DEFAULT),
            table_regions: Cell::new(None),
            table_clock: Cell::new(None),
            table_stats: Cell::new(TableStats::ZERO),
            op_serial: Cell::new(0),
            expanded_ranges: RefCell::new((0, 0, Vec::new())),
            function_merge: Cell::new(false),
            merge_clock: Cell::new(None),
            function_merge_stats: Cell::new(FunctionMergeStats {
                passes: 0,
                roots: 0,
                keyed_pairs: 0,
                nodes: 0,
                classes: 0,
                overflow_roots: 0,
                overflow_pairs: 0,
                zero_roots: 0,
                zero_pairs: 0,
                ticks: 0,
            }),
            memory_hooks: RefCell::new(MemoryHooks::NONE),
            hooked: Cell::new(false),
            vas_limit: Cell::new(None),
            room_reading: Cell::new(None),
            released_bytes: Cell::new(0),
            #[cfg(test)]
            poll_stride_pin: Cell::new(None),
            op_depth: Cell::new(0),
            #[cfg(test)]
            refuse_after: Cell::new(None),
            #[cfg(test)]
            width_cap_pin: Cell::new(None),
            #[cfg(test)]
            slot_cap_pin: Cell::new(None),
            #[cfg(test)]
            list_cap_pin: Cell::new(None),
            refused_bytes: Cell::new(None),
            refused_level: Cell::new(None),
        }
    }


    /// When conjunction levels take the sparse route.
    #[inline]
    pub(crate) fn sparse_route(&self) -> SparseRoute {
        self.sparse_route.get()
    }

    /// The table levels set ([`LimitConfig::with_table_regions`]).
    pub(crate) fn table_regions(&self) -> Option<TableRegions> {
        self.table_regions.get()
    }

    /// What table levels did on this engine so far.
    #[must_use]
    pub fn table_stats(&self) -> TableStats {
        self.table_stats.get()
    }

    /// Change the table statistics.
    pub(crate) fn note_tables(&self, edit: impl FnOnce(&mut TableStats)) {
        let mut s = self.table_stats.get();
        edit(&mut s);
        self.table_stats.set(s);
    }

    /// The table clock now, if one is set.
    pub(crate) fn table_clock(&self) -> Option<u64> {
        self.table_clock.get().map(|clock| clock())
    }

    /// Book the table clock since `start` ([`Self::table_clock`]) to `work`.
    pub(crate) fn record_table_ticks(&self, start: Option<u64>, work: TableWork) {
        let (Some(start), Some(now)) = (start, self.table_clock()) else { return };
        let d = now.saturating_sub(start);
        self.note_tables(|s| match work {
            TableWork::Tabulation => s.tabulation_ticks += d,
            TableWork::Expansion => s.expansion_ticks += d,
            TableWork::Conjunction => s.conjunction_ticks += d,
        });
    }

    /// Record `ranges`, home rank ranges on the home at address `home`, as
    /// expanded by this operation; ranges a previous operation recorded go.
    pub(crate) fn note_expanded_ranges(&self, home: usize, ranges: impl Iterator<Item = std::ops::Range<u32>>) {
        let mut rec = self.expanded_ranges.borrow_mut();
        let serial = self.op_serial.get();
        if rec.0 != serial || rec.1 != home {
            *rec = (serial, home, Vec::new());
        }
        rec.2.extend(ranges);
    }

    /// Whether home rank range `r` on the home at address `home` lies in a
    /// range [`Self::note_expanded_ranges`] holds.
    pub(crate) fn in_expanded_range(&self, home: usize, r: &std::ops::Range<u32>) -> bool {
        let rec = self.expanded_ranges.borrow();
        rec.1 == home && rec.2.iter().any(|q| q.start <= r.start && r.end <= q.end)
    }

    pub(crate) fn record_expanded(&self, roots: u64, words: u64) {
        let mut s = self.table_stats.get();
        s.expansions += roots;
        s.expanded_words += words;
        self.table_stats.set(s);
    }

    /// Whether the function merge is on ([`LimitConfig::with_function_merge`]).
    #[inline]
    pub(crate) fn function_merge(&self) -> bool {
        self.function_merge.get()
    }

    /// What the function merge did on this engine so far.
    #[must_use]
    pub fn function_merge_stats(&self) -> FunctionMergeStats {
        self.function_merge_stats.get()
    }

    pub(crate) fn record_function_merge(&self, f: impl FnOnce(&mut FunctionMergeStats)) {
        let mut s = self.function_merge_stats.get();
        f(&mut s);
        self.function_merge_stats.set(s);
    }

    /// The merge clock now, if one is set.
    pub(crate) fn merge_clock(&self) -> Option<u64> {
        self.merge_clock.get().map(|clock| clock())
    }

    /// Snapshot the active configuration.
    #[must_use]
    pub fn armed(&self) -> LimitConfig {
        LimitConfig {
            memory_budget_bytes: self.budget(),
            output_node_cap: self.output_node_cap.get(),
            stop: self.stop.get(),
            stop_callback: self.stop_callback.borrow().clone(),
            memory_hooks: self.memory_hooks.borrow().clone(),
            conjunction_progress: self.conjunction_progress.get(),
            sparse_route: self.sparse_route.get(),
            table_regions: self.table_regions.get(),
            table_clock: self.table_clock.get(),
            function_merge: self.function_merge.get(),
            merge_clock: self.merge_clock.get(),
        }
    }

    /// Replace the configuration and return the previous settings without resetting measurements.
    ///
    /// ```
    /// use tididi::vtree::Home;
    /// use tididi::{OperationError, Engine, Tdd};
    /// use tididi::limits::LimitConfig;
    /// use tididi::vtree::Vtree;
    ///
    /// let vtree = Home::new(Vtree::balanced(4));
    /// let engine = Engine::new();
    ///
    /// // Nothing is armed on a fresh engine, so the conjunction runs.
    /// let f = Tdd::clause(&vtree, [1, -2])?;
    /// let g = Tdd::clause(&vtree, [2, 3])?;
    /// assert!(engine.and(f, g).is_ok());
    ///
    /// // Arm a byte budget of zero; the next conjunction is refused.
    /// let prior = engine.limits().install(LimitConfig::none().with_memory_budget_bytes(Some(0)));
    /// let (f, g) = (Tdd::clause(&vtree, [1, -2])?, Tdd::clause(&vtree, [2, 3])?);
    /// match engine.and(f, g) {
    ///     Ok(_) => unreachable!("no reservation can be granted"),
    ///     Err(e) => assert_eq!(e, OperationError::OverBudget),
    /// }
    ///
    /// // Put back what was armed before and the engine runs freely again.
    /// let refused = engine.limits().install(prior);
    /// assert_eq!(refused.memory_budget_bytes(), Some(0));
    /// let (f, g) = (Tdd::clause(&vtree, [1, -2])?, Tdd::clause(&vtree, [2, 3])?);
    /// assert!(engine.and(f, g).is_ok());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use = "install returns the prior set; bind it or use scope/edit"]
    pub fn install(&self, set: LimitConfig) -> LimitConfig {
        let prior = self.armed();
        self.set_budget(set.memory_budget_bytes);
        self.output_node_cap.set(set.output_node_cap);
        self.stop.set(set.stop);
        self.quiet.set(Quiet::of(set.stop, set.stop_callback.is_some()));
        self.clock.set(poll::ClockReading::NONE);
        self.stop_callback.replace(set.stop_callback);
        self.conjunction_progress.set(set.conjunction_progress);
        self.sparse_route.set(set.sparse_route);
        self.table_regions.set(set.table_regions);
        self.table_clock.set(set.table_clock);
        self.function_merge.set(set.function_merge);
        self.merge_clock.set(set.merge_clock);
        self.hooked.set(!set.memory_hooks.is_none());
        self.memory_hooks.replace(set.memory_hooks);
        self.vas_limit.set(None);
        self.room_reading.set(None);
        prior
    }

    /// Install `set` until the returned guard drops, then restore the previous
    /// configuration, including during panic unwinding.
    ///
    /// ```
    /// use tididi::vtree::Home;
    /// use tididi::{Engine, OperationError, Vtree};
    /// use tididi::limits::LimitConfig;
    ///
    /// let engine = Engine::new();
    /// let vtree = Home::new(Vtree::balanced(3));
    /// {
    ///     let _limit = engine.limits().scope(LimitConfig::none().with_memory_budget_bytes(Some(0)));
    ///     assert_eq!(engine.clause(&vtree, [1, 2]).err(), Some(OperationError::OverBudget));
    /// }
    /// let f = engine.clause(&vtree, [1, 2]).unwrap(); // the previous limits are restored
    /// assert_eq!(f.model_count()?, 6u32.into());
    /// # tididi::test_helpers::assert_canonical(&f);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use = "the scope restores the prior set when dropped; bind it to a name"]
    pub fn scope(&self, set: LimitConfig) -> LimitScope<'_> {
        LimitScope { lim: self, prior: self.install(set) }
    }

    /// Temporarily change selected settings, preserving the rest.
    /// Dropping the guard restores the previous configuration.
    ///
    /// ```
    /// use tididi::Engine;
    /// use tididi::limits::LimitConfig;
    ///
    /// let engine = Engine::new();
    /// let _outer = engine.limits().scope(LimitConfig::none().with_memory_budget_bytes(Some(4096)));
    /// {
    ///     let _inner = engine.limits().edit(|config| config.with_output_node_cap(Some(10)));
    ///     assert_eq!(engine.limits().armed().memory_budget_bytes(), Some(4096));
    ///     assert_eq!(engine.limits().armed().output_node_cap(), Some(10));
    /// }
    /// assert_eq!(engine.limits().armed().output_node_cap(), None);
    /// ```
    #[must_use = "the scope restores the prior set when dropped; bind it to a name"]
    pub fn edit(&self, edit: impl FnOnce(LimitConfig) -> LimitConfig) -> LimitScope<'_> {
        self.scope(edit(self.armed()))
    }

    /// Set or clear the soft budget alone, for a caller that re-derives it as it
    /// goes (a compile loop refreshing `budget − live` after every step).
    pub fn set_budget(&self, remaining_bytes: Option<u64>) {
        self.budget_armed.set(remaining_bytes.is_some());
        self.budget_ceiling.set(remaining_bytes.unwrap_or(u64::MAX));
    }

    /// The armed soft budget, if any.
    #[inline]
    fn budget(&self) -> Option<u64> {
        self.budget_armed.get().then(|| self.budget_ceiling.get())
    }


    /// Snapshot the meters. What is armed reads back through
    /// [`Limits::armed`].
    #[must_use]
    pub fn meters(&self) -> OperationMetrics {
        OperationMetrics {
            in_flight_bytes: self.in_flight_bytes.get(),
            pairs_in_flight: self.pairs_in_flight.get(),
            work_units: self.work_clock.get(),
            refused_reserve_bytes: self.refused_bytes.get(),
            refused_level: self.refused_level.get(),
            conjunction: self.conjunction.get(),
        }
    }

    /// Zero the in-flight byte meter and forget any recorded allocator refusal.
    ///
    /// Every operation zeroes the meter at entry; this is for a caller that
    /// charges reservations of its own between operations and wants them
    /// metered from zero.
    pub fn reset_meters(&self) {
        self.in_flight_bytes.set(0);
        self.room_reading.set(None);
        self.refused_bytes.set(None);
    }

    /// Enter an operation: zero every per-operation meter unless another
    /// operation on this engine is already in flight, and hold the depth
    /// until the guard drops.
    #[must_use = "the guard marks the operation in flight until it drops; bind it to a name"]
    pub(crate) fn begin_operation(&self) -> OperationScope<'_> {
        if self.op_depth.get() == 0 {
            self.zero_operation_meters();
            self.op_serial.set(self.op_serial.get() + 1);
        }
        self.op_depth.set(self.op_depth.get() + 1);
        OperationScope { lim: self }
    }

    /// Begin the next phase of an operation that runs several operations'
    /// work in one, as the operation the phase stands for would begin: zero
    /// the per-operation meters unless another operation is in flight
    /// around this one, and test the stop.
    pub(crate) fn next_phase(&self) -> Result<(), OperationError> {
        if self.op_depth.get() == 1 {
            self.zero_operation_meters();
        }
        self.check_stop()
    }

    /// Zero the meters an operation reads from its entry.
    fn zero_operation_meters(&self) {
        self.in_flight_bytes.set(0);
        self.room_reading.set(None);
        self.pairs_in_flight.set(0);
        self.pairs_level_charge.set(0);
        self.bounded_growth.set(false);
        self.refused_level.set(None);
    }

    /// Enter an operation and test the stop before anything else, so an armed
    /// stop is reported ahead of any input error. Every public operation opens
    /// with this; [`begin_operation`](Self::begin_operation) alone is for the
    /// scopes an operation opens inside itself.
    pub(crate) fn enter(&self) -> Result<OperationScope<'_>, OperationError> {
        let scope = self.begin_operation();
        self.check_stop()?;
        Ok(scope)
    }

    /// The post-conjunction walks' poll stride.
    #[inline]
    pub(crate) fn reduce_poll_stride(&self) -> u64 {
        #[cfg(test)]
        if let Some(stride) = self.poll_stride_pin.get() { return stride; }
        poll::REDUCE_POLL_STRIDE
    }

    /// The work clock: units the operations run on these limits have polled
    /// through. Monotone and never reset, so an interval is a subtraction of
    /// two reads.
    #[must_use]
    #[inline]
    pub fn work_units(&self) -> u64 {
        self.work_clock.get()
    }

    /// Record the work clock for a later call to [`Self::work_since`].
    /// The clock is never reset, so a mark remains valid across operations.
    ///
    /// ```
    /// use tididi::vtree::Home;
    /// use tididi::{Engine, Vtree};
    ///
    /// let engine = Engine::new();
    /// let vtree = Home::new(Vtree::balanced(3));
    /// let start = engine.limits().mark();
    /// let f = engine.clause(&vtree, [1, 2, 3]).unwrap();
    /// let work = engine.limits().work_since(start);
    /// assert!(work > 0);
    /// # tididi::test_helpers::assert_canonical(&f);
    /// ```
    #[must_use]
    #[inline]
    pub fn mark(&self) -> WorkMark {
        WorkMark(self.work_clock.get())
    }

    /// Units the clock has run since `mark`.
    #[must_use]
    #[inline]
    pub fn work_since(&self, mark: WorkMark) -> u64 {
        self.work_clock.get().saturating_sub(mark.0)
    }

    /// Add `units` to the work clock.
    #[inline]
    pub(crate) fn charge_work(&self, units: u64) {
        self.work_clock
            .set(self.work_clock.get().saturating_add(units));
    }


    /// Charge `bytes` of newly reserved storage against the soft budget.
    #[inline(always)]
    pub(crate) fn charge_bytes(&self, bytes: u64) -> Result<(), OperationError> {
        if bytes == 0 {
            return Ok(());
        }
        let total = self.in_flight_bytes.get().saturating_add(bytes);
        self.in_flight_bytes.set(total);
        if total > self.budget_ceiling.get() {
            return Err(OperationError::OverBudget);
        }
        Ok(())
    }

    /// Give `bytes` back when a transient's backing allocation is actually
    /// freed. The in-flight meter is otherwise monotone within one operation
    /// (persistent storage only grows, and the meter resets at entry), so a
    /// per-level scratch that charged itself and then drops mid-operation must
    /// un-charge here or it permanently consumes headroom it no longer uses.
    /// Only pair with a real free of the exact charged capacity.
    #[inline]
    pub(crate) fn release_bytes(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        self.in_flight_bytes
            .set(self.in_flight_bytes.get().saturating_sub(bytes));
        self.released_bytes
            .set(self.released_bytes.get().wrapping_add(bytes));
    }
}

/// Marks an operation in flight on its engine; see [`Limits::begin_operation`].
#[must_use = "the guard marks the operation in flight until it drops; bind it to a name"]
pub(crate) struct OperationScope<'a> {
    lim: &'a Limits,
}

impl Drop for OperationScope<'_> {
    fn drop(&mut self) {
        self.lim.op_depth.set(self.lim.op_depth.get() - 1);
    }
}

/// Restores the previous configuration when dropped.
/// Created by [`Limits::scope`] or [`Limits::edit`].
#[must_use = "the scope restores the prior set when dropped; bind it to a name"]
pub struct LimitScope<'a> {
    lim: &'a Limits,
    prior: LimitConfig,
}

impl std::fmt::Debug for LimitScope<'_> {
    /// The set that will be restored on drop.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LimitScope").field("restores", &self.prior).finish()
    }
}

impl Drop for LimitScope<'_> {
    fn drop(&mut self) {
        let _restored = self.lim.install(std::mem::take(&mut self.prior));
    }
}

#[cfg(any(test, feature = "testing"))]
impl Limits {
    /// Add a synthetic byte charge for tests without allocating memory.
    #[doc(hidden)]
    pub fn charge_in_flight(&self, bytes: u64) {
        self.in_flight_bytes
            .set(self.in_flight_bytes.get().saturating_add(bytes));
    }
}

#[cfg(test)]
mod tests;
