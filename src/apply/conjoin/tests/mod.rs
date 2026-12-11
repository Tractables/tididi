use super::*;
use super::identity::level_marginal_is_constant_true;

mod borrowed;
mod cap;
mod complete;
pub(crate) mod count_column;
mod conjunction;
mod described_sums;
pub(in crate::apply::conjoin) mod i1_routes;
mod float_targets;
mod implicit;
mod kept_counts;
mod lent;
mod marginal_leaf_target;
mod marginal_level;
mod marginal_subsumed;
mod one_sided;
mod owed;
mod pair_floor;
mod pair_rows;
mod pass_numbered;
mod pass_composed;
mod pass_rows;
mod pass_owed;
mod relabel;
mod probe;
mod projected;
mod reach_columns;
pub(super) mod region;
mod restoring;
mod self_conjunction;
mod single_rows;
mod spine;
mod wanted;
mod wanted_kept;
mod stops;
mod stream_slots;
mod tables;
mod view;
mod word_cells;

mod target_completion;
mod width_cap;
mod workspace;

/// `f ∧ g` on `into`, a vtree holding both operands' leaves, by
/// [`conjoin_onto`] through views, closed as [`and`] closes it.
#[expect(clippy::result_large_err, reason = "the refusal hands back what it was given")]
fn and_on<'a>(eng: &Engine, f: impl Into<Cow<'a, Tdd>>, g: impl Into<Cow<'a, Tdd>>, into: &Arc<Vtree>) -> Result<Tdd, AndRefused<'a>> {
    conjoin_onto(eng, f.into(), g.into(), into, true).map(|mut out| {
        crate::reduce::close_constant(eng, &mut out);
        out
    })
}

/// `t` placed on `u`, a vtree holding its leaves, free levels built: an
/// operand [`conjoin_onto`] placed and then refused.
fn placed_on(eng: &Engine, t: &Tdd, u: &Arc<Vtree>) -> Tdd {
    if Arc::ptr_eq(t.vtree(), u) {
        return t.clone();
    }
    let plan = Plan::build(eng, t.vtree(), u, |v| v, false, Free::Leave).unwrap();
    place_by(eng, Cow::Borrowed(t), u, &plan, Free::Build).map_err(|e| e.0).unwrap()
}

/// `cnf` over variables `1..=k` renamed to `vars[0..k]`.
fn renamed_cnf(cnf: Vec<Vec<i32>>, vars: &[u32]) -> Vec<Vec<i32>> {
    let image = |l: i32| l.signum() * vars[l.unsigned_abs() as usize - 1] as i32;
    cnf.into_iter().map(|c| c.into_iter().map(image).collect()).collect()
}

thread_local! {
    /// Whether a level whose nodes pass the output-node cap is built on this
    /// thread rather than refused before it is built ([`builds_past_cap`]).
    static BUILDS_PAST_CAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread refused before they were built for passing
    /// the output-node cap ([`refused_past_cap`]).
    static REFUSED_PAST_CAP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn builds_past_cap_forced() -> bool {
    BUILDS_PAST_CAP.with(std::cell::Cell::get)
}

/// Run `f` with every level that passes the output-node cap built, and the
/// cap checked at the next level boundary: the oracle the refusal before
/// the build is checked against.
pub(super) fn builds_past_cap<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&BUILDS_PAST_CAP, f)
}

pub(super) fn note_refused_past_cap() {
    REFUSED_PAST_CAP.with(|c| c.set(c.get() + 1));
}

thread_local! {
    /// Whether every sweep on this thread that sums a level takes a spine
    /// whatever its grids hold ([`spine_on`]).
    static SPINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The sweeps on this thread that took a spine, and their spines'
    /// levels ([`spines`]).
    static SPINES: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// [`SPINE`], or `TIDIDI_TEST_SPINE=1`, which runs the whole suite with it.
pub(super) fn spine_forced() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    SPINE.with(std::cell::Cell::get) || *ENV.get_or_init(|| std::env::var("TIDIDI_TEST_SPINE").is_ok_and(|v| v == "1"))
}

/// Run `f` with a spine on every sweep that sums a level and has one.
pub(super) fn spine_on<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&SPINE, f)
}

pub(super) fn note_spine(levels: usize) {
    SPINES.with(|c| {
        let [n, l] = c.get();
        c.set([n + 1, l + levels as u64]);
    });
}

/// The sweeps on this thread that took a spine so far, and their spines'
/// levels.
pub(super) fn spines() -> [u64; 2] {
    SPINES.with(std::cell::Cell::get)
}

thread_local! {
    /// Whether spines are logged on this thread ([`spines_logged`]).
    static SPINE_LOG_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SPINE_LOG: std::cell::RefCell<Vec<SpineLogged>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A spine taken while [`spines_logged`]: its levels, the levels where an
/// operand stores a table, and each (spine level, table level) pair where
/// the spine level below the root is the table level, above it or under it.
#[derive(Debug)]
pub(super) struct SpineLogged {
    pub(super) levels: usize,
    pub(super) tables: usize,
    pub(super) crossing: Vec<(u32, u32)>,
}

pub(in crate::apply::conjoin) fn note_spine_levels(vtree: &Vtree, spine: Vec<VtreeIdx>, tables: Vec<VtreeIdx>) {
    use crate::diagram::tdd::tables::is_under;
    if !SPINE_LOG_ON.with(std::cell::Cell::get) {
        return;
    }
    let below_root = spine.iter().filter(|&&s| s != vtree.root());
    let crossing = below_root
        .flat_map(|&s| tables.iter().map(move |&r| (s, r)))
        .filter(|&(s, r)| s == r || is_under(vtree, r, s) || is_under(vtree, s, r))
        .map(|(s, r)| (s.0, r.0))
        .collect();
    let logged = SpineLogged { levels: spine.len(), tables: tables.len(), crossing };
    SPINE_LOG.with(|log| log.borrow_mut().push(logged));
}

/// `f`'s result and the spines its sweeps took.
pub(super) fn spines_logged<R>(f: impl FnOnce() -> R) -> (R, Vec<SpineLogged>) {
    SPINE_LOG.with(|log| log.borrow_mut().clear());
    let out = with_flag(&SPINE_LOG_ON, f);
    (out, SPINE_LOG.with(|log| std::mem::take(&mut *log.borrow_mut())))
}

thread_local! {
    /// Whether every spine on this thread is passed to its bottom and every
    /// spine level of the stream route under its root folded on its wanted
    /// cells ([`wanted_on`]).
    static WANTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The wanted sets found on this thread, and those of fewer products
    /// than their level's ([`wanted_sets`]).
    static WANTED_SETS: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// [`WANTED`], or `TIDIDI_TEST_WANTED=1`, which runs the whole suite with it.
pub(super) fn wanted_forced() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    WANTED.with(std::cell::Cell::get) || *ENV.get_or_init(|| std::env::var("TIDIDI_TEST_WANTED").is_ok_and(|v| v == "1"))
}

/// Run `f` with every spine passed to its bottom and folded on its wanted
/// cells.
pub(super) fn wanted_on<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&WANTED, f)
}

pub(super) fn note_wanted(_at: usize, products: u64, all: u64) {
    WANTED_SETS.with(|c| {
        let [n, proper, folded] = c.get();
        c.set([n + 1, proper + u64::from(products < all), folded]);
    });
}

pub(super) fn note_wanted_fold() {
    WANTED_SETS.with(|c| {
        let [n, proper, folded] = c.get();
        c.set([n, proper, folded + 1]);
    });
}

thread_local! {
    /// The levels built on their wanted cells on this thread, their wanted
    /// cells and their cells ([`wanted_kept`]).
    static WANTED_KEPT: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
    /// Whether no chain on this thread is built on its wanted cells
    /// ([`kept_off`]).
    static KEPT_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn note_wanted_kept(wanted: u64, cells: u64, cross: bool) {
    WANTED_KEPT.with(|c| {
        let [n, w, all, crossed] = c.get();
        c.set([n + 1, w + wanted, all + cells, crossed + u64::from(cross)]);
    });
}

/// The levels built on their wanted cells on this thread so far, their
/// wanted cells, their cells, and the cross levels among them.
pub(super) fn wanted_kept() -> [u64; 4] {
    WANTED_KEPT.with(std::cell::Cell::get)
}

pub(super) fn kept_forced_off() -> bool {
    KEPT_OFF.with(std::cell::Cell::get)
}

/// Run `f` with every chain built whole.
pub(crate) fn kept_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&KEPT_OFF, f)
}

/// The wanted sets found on this thread so far, those of fewer products
/// than their level's, and the levels folded on their wanted cells.
pub(super) fn wanted_sets() -> [u64; 3] {
    WANTED_SETS.with(std::cell::Cell::get)
}

/// The levels on this thread refused before they were built for passing
/// the output-node cap so far.
pub(super) fn refused_past_cap() -> u64 {
    REFUSED_PAST_CAP.with(std::cell::Cell::get)
}

/// How a test thread sums its streamed float levels ([`FLOAT_ROWS`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FloatRows {
    /// As the library sums them.
    Sum,
    /// A cell at a time, as the row loop's cells are summed: the sums a
    /// row at a time and those off a level's description give each cell
    /// bit for bit.
    Cells,
    /// A row at a time, never off a level's description, reading child rows as floats wherever the column
    /// pairs name grid cells, keeping every row a side comes back to,
    /// adding a row's f pairs to one-pair columns a block at a time, and
    /// summing rows of one f pair a block at a time wherever two or more
    /// follow each other, laying each side's rows side by side.
    Eager,
}

thread_local! {
    /// The way this test thread sums its streamed float levels.
    pub(crate) static FLOAT_ROWS: std::cell::Cell<FloatRows> = const { std::cell::Cell::new(FloatRows::Sum) };
    /// The blocks of f pairs ([`note_block`]) and of rows ([`note_lanes`])
    /// this thread has summed.
    pub(crate) static BLOCKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(crate) static LANE_BLOCKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The wanted rows this thread has summed a row at a time, of one f
    /// pair and of more ([`note_wanted_row`]).
    pub(crate) static WANTED_ROWS: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
    /// Those of them read through their class's cuts, against one-pair
    /// columns and against others ([`note_cut_row`]).
    pub(crate) static CUT_ROWS: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
    /// The streamed float levels this thread has summed off the
    /// description of their pairs ([`note_described_sums`]).
    pub(crate) static DESCRIBED_SUMS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Those of them whose `f` operand level is stored.
    pub(crate) static STORED_SUMS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The child rows this thread has read as floats: as a run of their
    /// column ([`note_row_read`]), and a cell at a time.
    pub(crate) static ROW_READS: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
    /// The runs of one-pair cells this thread has flushed with a refolded
    /// cell before a held one, and with the gate due inside them
    /// ([`note_flush_run`]).
    pub(crate) static FLUSH_RUNS: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

#[cfg(debug_assertions)]
thread_local! {
    /// The child grids this thread checked against their completeness
    /// ([`note_order_check`]): complete structural ones, complete summed
    /// ones, and others.
    pub(crate) static ORDER_CHECKS: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// Count a child grid checked against its completeness on this thread.
#[cfg(debug_assertions)]
pub(crate) fn note_order_check(complete: bool, summed: bool) {
    ORDER_CHECKS.with(|c| {
        let mut n = c.get();
        n[if !complete { 2 } else { usize::from(summed) }] += 1;
        c.set(n);
    });
}

/// Count a child row read as floats on this thread, as a run of its column
/// where `run`.
pub(crate) fn note_row_read(run: bool) {
    ROW_READS.with(|r| {
        let mut n = r.get();
        n[usize::from(!run)] += 1;
        r.set(n);
    });
}

/// Count a run of one-pair cells flushed on this thread under each of
/// [`FLUSH_RUNS`]' cases it is in.
pub(crate) fn note_flush_run(refold: bool, polled: bool) {
    FLUSH_RUNS.with(|r| {
        let mut n = r.get();
        for (k, on) in [refold, polled].into_iter().enumerate() {
            n[k] += u64::from(on);
        }
        r.set(n);
    });
}

/// Count a block of f pairs summed on this thread.
pub(crate) fn note_block() {
    BLOCKS.with(|b| b.set(b.get() + 1));
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
thread_local! {
    /// The blocks of two or three f pairs this thread has summed with
    /// `avx2` ([`note_avx2_block`]), and the child rows it has read with a
    /// gather ([`note_gathered_read`]).
    pub(crate) static AVX2_SHORT_BLOCKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(crate) static GATHERED_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Count a block of `pairs` f pairs summed with `avx2` on this
/// thread, where it is two or three.
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) fn note_avx2_block(pairs: usize) {
    if matches!(pairs, 2 | 3) {
        AVX2_SHORT_BLOCKS.with(|b| b.set(b.get() + 1));
    }
}

/// Count a child row read with a gather on this thread.
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) fn note_gathered_read() {
    GATHERED_READS.with(|b| b.set(b.get() + 1));
}

/// Count a wanted row summed a row at a time on this thread, of one f
/// pair where `one`.
pub(crate) fn note_wanted_row(one: bool) {
    WANTED_ROWS.with(|b| {
        let mut n = b.get();
        n[usize::from(!one)] += 1;
        b.set(n);
    });
}

/// Count a wanted row read through its class's cuts on this thread,
/// against one-pair columns where `ones`.
pub(crate) fn note_cut_row(ones: bool) {
    CUT_ROWS.with(|b| {
        let mut n = b.get();
        n[usize::from(!ones)] += 1;
        b.set(n);
    });
}

/// Count a block of rows summed on this thread.
pub(crate) fn note_lanes() {
    LANE_BLOCKS.with(|b| b.set(b.get() + 1));
}

/// Count a streamed float level summed off the description of its pairs
/// on this thread, its `f` operand level stored where `stored`.
pub(crate) fn note_described_sums(stored: bool) {
    DESCRIBED_SUMS.with(|b| b.set(b.get() + 1));
    if stored {
        STORED_SUMS.with(|b| b.set(b.get() + 1));
    }
}

/// Whether this thread sums streamed float levels a cell at a time.
pub(crate) fn cells_only() -> bool {
    FLOAT_ROWS.with(|m| m.get() == FloatRows::Cells)
}

/// Whether this thread reads child rows as floats and keeps them wherever
/// it can.
pub(crate) fn eager() -> bool {
    FLOAT_ROWS.with(|m| m.get() == FloatRows::Eager)
}

thread_local! {
    /// Whether every conjunction level on this thread reads its child sides
    /// from the grid ([`grid_lookups`]).
    static GRID_LOOKUPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether every complete level on this thread keeps its grid and is
    /// read from it on the summed routes ([`complete_grids`]).
    static COMPLETE_GRIDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The complete levels on this thread that dropped their grid
    /// ([`ungridded_census`]).
    static UNGRIDDED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The summed levels on this thread built in one grid row
    /// ([`one_row_census`]).
    static ONE_ROW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The levels on this thread that read a complete child side by
    /// arithmetic: both sides, the left alone, the right alone; the times a
    /// reserved arena charged the meter for a growth it did not make; the
    /// levels with a complete side whose every column holds one g pair; and
    /// the rows of those written whole ([`complete_census`]).
    static COMPLETE: std::cell::Cell<[u64; 6]> = const { std::cell::Cell::new([0; 6]) };
    /// Whether every cell on this thread reads its column's pairs
    /// ([`column_reads`]).
    static COLUMN_READS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn lone_columns_forced_off() -> bool {
    COLUMN_READS.with(std::cell::Cell::get)
}

/// Run `f` with every cell reading its column's pairs, as if no level held
/// one pair a column: the oracle the levels that do are checked against.
pub(super) fn column_reads<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&COLUMN_READS, f)
}

pub(super) fn grid_lookups_forced() -> bool {
    GRID_LOOKUPS.with(std::cell::Cell::get)
}

pub(super) fn note_lookups(lookups: PlainLookups) {
    let kind = match lookups {
        PlainLookups::Complete { .. } => 0,
        PlainLookups::CompleteLeft { .. } => 1,
        PlainLookups::CompleteRight { .. } => 2,
        PlainLookups::Grid => return,
    };
    count_complete(kind);
}

pub(super) fn note_scheduled_charge() {
    count_complete(3);
}

pub(super) fn note_lone_columns() {
    count_complete(4);
}

pub(super) fn note_whole_row() {
    count_complete(5);
}

fn count_complete(kind: usize) {
    COMPLETE.with(|c| {
        let mut census = c.get();
        census[kind] += 1;
        c.set(census);
    });
}

thread_local! {
    /// The levels on this thread a sweep closed into the description of
    /// their pairs as it finished them, and those of them over a child side
    /// that was not complete ([`closed_in_sweep`]).
    static CLOSED_IN_SWEEP: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

pub(super) fn note_closed_in_sweep(holes: bool) {
    CLOSED_IN_SWEEP.with(|c| {
        let (all, with_holes) = c.get();
        c.set((all + 1, with_holes + u64::from(holes)));
    });
}

/// The levels on this thread a sweep closed as it finished them so far, and
/// those of them over a child side that was not complete.
pub(super) fn closed_in_sweep() -> (u64, u64) {
    CLOSED_IN_SWEEP.with(std::cell::Cell::get)
}

thread_local! {
    /// The fewest arena pairs for which a sweep on this thread closes a
    /// level as it finishes it ([`close_in_sweep_pairs`]).
    static CLOSE_IN_SWEEP_AT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(super::output::CLOSE_IN_SWEEP_PAIRS) };
}

pub(super) fn close_in_sweep_pairs() -> usize {
    CLOSE_IN_SWEEP_AT.with(std::cell::Cell::get)
}

/// Run `f` with a sweep closing every level of `pairs` arena pairs or more
/// as it finishes it, restored on the way out.
pub(super) fn closing_in_sweep_from<R>(pairs: usize, f: impl FnOnce() -> R) -> R {
    with_cell(&CLOSE_IN_SWEEP_AT, pairs, f)
}

thread_local! {
    /// The times a level's pairs arena grew on this thread, filled or ahead
    /// of a projection ([`pairs_grown`]).
    static GROWN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn note_pairs_grown() {
    GROWN.with(|n| n.set(n.get() + 1));
}

/// The times a level's pairs arena grew on this thread so far.
pub(super) fn pairs_grown() -> u64 {
    GROWN.with(std::cell::Cell::get)
}

thread_local! {
    /// The route each level built on this thread took, in build order, and
    /// the arena growths counted as its build began, while [`levels_built`]
    /// lists them.
    static ROUTES: std::cell::RefCell<Option<Vec<(VtreeIdx, Route, u64)>>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn note_route(t: VtreeIdx, route: Route) {
    ROUTES.with(|r| {
        if let Some(routes) = r.borrow_mut().as_mut() {
            routes.push((t, route, pairs_grown()));
        }
    });
}

/// Run `f` and list each level it built, in build order, with its route and
/// the times its pairs arena grew.
pub(super) fn levels_built<R>(f: impl FnOnce() -> R) -> (R, Vec<(VtreeIdx, Route, u64)>) {
    struct Reset(Option<Vec<(VtreeIdx, Route, u64)>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ROUTES.with(|r| *r.borrow_mut() = self.0.take());
        }
    }
    let reset = Reset(ROUTES.with(|r| r.replace(Some(Vec::new()))));
    let out = f();
    let mut levels = ROUTES.with(|r| r.borrow_mut().take()).unwrap_or_default();
    drop(reset);
    // A level is noted as its build starts: its growths are those counted
    // before the next level's note, or before `f` returned.
    let mut next = pairs_grown();
    for (_, _, at) in levels.iter_mut().rev() {
        (*at, next) = (next - *at, *at);
    }
    (out, levels)
}

/// Run `f` and list the route each level it built took, in build order.
pub(super) fn routes_taken<R>(f: impl FnOnce() -> R) -> (R, Vec<(VtreeIdx, Route)>) {
    let (out, levels) = levels_built(f);
    (out, levels.into_iter().map(|(t, route, _)| (t, route)).collect())
}

thread_local! {
    /// Whether no level on this thread builds the dead-pair masks with one
    /// multi-pair operand ([`one_sided_masks_off`]).
    static ONE_SIDED_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread that built the masks with one multi-pair
    /// operand ([`one_sided_masked_levels`]).
    static ONE_SIDED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// Whether no level on this thread builds reach or row columns
    /// ([`reach_columns_off`]).
    static REACH_COLUMNS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The rows on this thread whose live cells were read off the reach
    /// columns ([`reach_columns_rows`]).
    static REACH_COLUMNS_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Whether no level on this thread builds row columns
    /// ([`row_columns_off`]).
    static ROW_COLUMNS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The rows on this thread whose live cells were read off the row
    /// columns ([`row_columns_rows`]).
    static ROW_COLUMNS_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Those of them that read a side whole ([`row_columns_rows`]).
    static ROW_COLUMNS_WHOLE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// Whether no level on this thread is read by pairs
    /// ([`pair_rows_off`]).
    static PAIR_ROWS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether a level read by pairs keeps every row's intersections in
    /// its buffer ([`ands_buffered`]).
    static ANDS_BUFFERED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread read by pairs, those of them with a
    /// complete side, and those of one pair a column
    /// ([`pair_rows_levels`]).
    static PAIR_ROWS: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
    /// The rows on this thread of two f pairs on two one-pair columns
    /// written unrolled ([`pair_rows_unrolled`]).
    static PAIR_ROWS_UNROLLED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// Whether every level on this thread leaves its arenas to grow
    /// ([`without_ahead`]).
    static AHEAD_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread whose arenas were sized ahead, on the
    /// dense route and the sparse one ([`levels_ahead`]).
    static AHEAD: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
    /// The share of a walk on this thread after which its level's arenas
    /// are sized ahead, as one in this many ([`ahead_after`]).
    static AHEAD_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// The most pairs a level's arena is seeded with on this thread
    /// ([`seeded_with`]).
    static SEED_PAIRS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

pub(super) fn seed_pairs_forced() -> Option<usize> {
    SEED_PAIRS.with(std::cell::Cell::get)
}

/// Run `f` with each level's pair arena seeded with at most `pairs`
/// pairs, so that the levels of small diagrams outgrow their seeds.
pub(super) fn seeded_with<R>(pairs: usize, f: impl FnOnce() -> R) -> R {
    with_cell(&SEED_PAIRS, Some(pairs), f)
}

pub(super) fn ahead_after_forced() -> Option<usize> {
    AHEAD_AFTER.with(std::cell::Cell::get)
}

/// Run `f` with each level's arenas sized ahead once one in `share` of
/// its walk is done, so that the levels of small diagrams are.
pub(super) fn ahead_after<R>(share: usize, f: impl FnOnce() -> R) -> R {
    with_cell(&AHEAD_AFTER, Some(share), f)
}

pub(super) fn ahead_forced_off() -> bool {
    AHEAD_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_ahead(sparse: bool) {
    AHEAD.with(|n| {
        let mut seen = n.get();
        seen[usize::from(sparse)] += 1;
        n.set(seen);
    });
}

/// Run `f` with every level's arenas left to grow from their seeds: the
/// oracle the levels sized ahead are checked against.
pub(super) fn without_ahead<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&AHEAD_OFF, f)
}

/// The levels on this thread so far whose arenas were sized ahead, on the
/// dense route and the sparse one.
pub(super) fn levels_ahead() -> [u64; 2] {
    AHEAD.with(std::cell::Cell::get)
}

pub(super) fn pair_rows_forced_off() -> bool {
    PAIR_ROWS_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_pair_rows(complete: bool, one_pair: bool) {
    PAIR_ROWS.with(|n| {
        let [all, whole, one] = n.get();
        n.set([all + 1, whole + u64::from(complete), one + u64::from(one_pair)]);
    });
}

pub(super) fn ands_buffered_forced() -> bool {
    ANDS_BUFFERED.with(std::cell::Cell::get)
}

/// Run `f` with every level read by pairs keeping each row's
/// intersections in its buffer, not only those of a long row.
pub(super) fn ands_buffered<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&ANDS_BUFFERED, f)
}

/// Run `f` with every masked level on the row loop of any level: the
/// oracle the levels read by pairs are checked against.
pub(super) fn pair_rows_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&PAIR_ROWS_OFF, f)
}

/// The levels on this thread so far read by pairs, those of them with a
/// complete side, and those of one pair a column.
pub(super) fn pair_rows_levels() -> [u64; 3] {
    PAIR_ROWS.with(std::cell::Cell::get)
}

thread_local! {
    /// Whether every level read by pairs of many-pair columns reads the
    /// columns of a word off tables ([`reach_tables_on`]).
    static REACH_TABLES_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread that did ([`reach_tables_levels`]).
    static REACH_TABLES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn reach_tables_forced() -> bool {
    REACH_TABLES_ON.with(std::cell::Cell::get)
}

pub(super) fn note_reach_tables() {
    REACH_TABLES.with(|n| n.set(n.get() + 1));
}

/// Run `f` with every level read by pairs of many-pair columns reading the
/// columns of a word off the tables of its bytes' columns, whatever its
/// rows.
pub(super) fn reach_tables_on<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&REACH_TABLES_ON, f)
}

/// The levels on this thread so far that read the columns of a word off
/// tables.
pub(super) fn reach_tables_levels() -> u64 {
    REACH_TABLES.with(std::cell::Cell::get)
}

pub(super) fn note_pair_row_unrolled() {
    PAIR_ROWS_UNROLLED.with(|n| n.set(n.get() + 1));
}

/// The rows on this thread so far of two f pairs on two one-pair columns
/// written unrolled.
pub(super) fn pair_rows_unrolled() -> u64 {
    PAIR_ROWS_UNROLLED.with(std::cell::Cell::get)
}

thread_local! {
    /// Whether every level on this thread that can read its cells by g-pair
    /// vectors does, or none ([`word_cells_on`], [`word_cells_off`]).
    static WORD_CELLS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// The levels on this thread read by g-pair vectors, those of two grids
    /// and those with a complete side, their cells walked in the grouped
    /// order, their rows read by vectors, those of these that walk their
    /// live cells alone, and those that write them off the sorted list of
    /// their live candidates; and the streaming targets' levels among the
    /// levels, and those read through marginal lookups; and the
    /// sparse-marginal levels ([`word_cells_levels`]).
    static WORD_CELLS_LEVELS: std::cell::Cell<[u64; 9]> = const { std::cell::Cell::new([0; 9]) };
}

/// [`WORD_CELLS`], or, where it is unset, `TIDIDI_TEST_WORD_CELLS` (`1`
/// every level that can, `0` none), which runs the whole suite either way.
pub(super) fn word_cells_forced() -> Option<bool> {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    WORD_CELLS.with(std::cell::Cell::get).or_else(|| {
        *ENV.get_or_init(|| std::env::var("TIDIDI_TEST_WORD_CELLS").ok().map(|v| v == "1"))
    })
}

pub(super) fn note_word_cells(what: super::WordNote) {
    WORD_CELLS_LEVELS.with(|n| {
        let mut counts = n.get();
        counts[what as usize] += 1;
        n.set(counts);
    });
}

fn word_cells_set<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_cell(&WORD_CELLS, Some(on), f)
}

/// Run `f` with every level that can read its cells by g-pair vectors
/// reading them, whether or not they pay.
pub(super) fn word_cells_on<R>(f: impl FnOnce() -> R) -> R {
    word_cells_set(true, f)
}

/// Run `f` with no level reading its cells by g-pair vectors: their oracle.
pub(super) fn word_cells_off<R>(f: impl FnOnce() -> R) -> R {
    word_cells_set(false, f)
}

thread_local! {
    /// The stride of the dense levels' poll gates on this thread, where a
    /// test lowered it ([`with_dense_poll_stride`]).
    static DENSE_POLL_STRIDE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

pub(super) fn dense_poll_stride_forced() -> Option<u64> {
    DENSE_POLL_STRIDE.with(std::cell::Cell::get)
}

/// Run `f` with the dense levels' poll gates coming due every `stride`
/// units.
pub(super) fn with_dense_poll_stride<R>(stride: u64, f: impl FnOnce() -> R) -> R {
    with_cell(&DENSE_POLL_STRIDE, Some(stride), f)
}

thread_local! {
    /// Whether every row on this thread read by g-pair vectors that does
    /// not walk its live cells writes them off the sorted list of its live
    /// candidates ([`word_rows_sorted`]).
    static WORD_ROWS_SORTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn word_rows_sorted_forced() -> bool {
    WORD_ROWS_SORTED.with(std::cell::Cell::get)
}

/// Run `f` with every row read by g-pair vectors that does not walk its
/// live cells writing them off the sorted list of its live candidates.
pub(super) fn word_rows_sorted<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&WORD_ROWS_SORTED, f)
}

/// The levels on this thread so far read by g-pair vectors, those of two
/// grids and those with a complete side, their cells walked in the grouped
/// order, their rows read by vectors, those of these that walk their live
/// cells alone, and those that write them off the sorted list of their
/// live candidates; and the streaming targets' levels among the levels,
/// and those read through marginal lookups; and the sparse-marginal
/// levels.
pub(super) fn word_cells_levels() -> [u64; 9] {
    WORD_CELLS_LEVELS.with(std::cell::Cell::get)
}

thread_local! {
    /// Whether no level on this thread takes the loop of one-pair cells
    /// ([`single_rows_off`]).
    static SINGLE_ROWS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread that loop built ([`single_rows_levels`]).
    static SINGLE_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn single_rows_forced_off() -> bool {
    SINGLE_ROWS_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_single_rows() {
    SINGLE_ROWS.with(|n| n.set(n.get() + 1));
}

/// Run `f` with every level of one-pair nodes on the row loop of any
/// level: the oracle the loop of one-pair cells is checked against.
pub(super) fn single_rows_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&SINGLE_ROWS_OFF, f)
}

/// The levels on this thread so far that the loop of one-pair cells built.
pub(super) fn single_rows_levels() -> u64 {
    SINGLE_ROWS.with(std::cell::Cell::get)
}

thread_local! {
    /// Whether no level on this thread is written as the description of
    /// relayed right children ([`relay_off`]).
    static RELAY_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread so written ([`relayed_levels`]).
    static RELAYED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn relay_forced_off() -> bool {
    RELAY_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_relayed() {
    RELAYED.with(|n| n.set(n.get() + 1));
}

/// Run `f` with every level of one-pair cells built by their row loop:
/// the oracle the levels written as a description of relayed right
/// children are checked against.
pub(super) fn relay_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&RELAY_OFF, f)
}

/// The levels on this thread so far written as the description of
/// relayed right children.
pub(super) fn relayed_levels() -> u64 {
    RELAYED.with(std::cell::Cell::get)
}

pub(super) fn row_columns_forced_off() -> bool {
    ROW_COLUMNS_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_row_columns_row(whole: bool) {
    ROW_COLUMNS_ROWS.with(|n| n.set(n.get() + 1));
    ROW_COLUMNS_WHOLE.with(|n| n.set(n.get() + u64::from(whole)));
}

/// Run `f` with no level building row columns: a masked level of few g
/// nodes reads its rows' live columns off the reach masks.
pub(super) fn row_columns_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&ROW_COLUMNS_OFF, f)
}

/// The rows on this thread so far whose live cells were read off the row
/// columns, and those of them that read a side whole.
pub(super) fn row_columns_rows() -> (u64, u64) {
    (ROW_COLUMNS_ROWS.with(std::cell::Cell::get), ROW_COLUMNS_WHOLE.with(std::cell::Cell::get))
}

pub(super) fn reach_columns_forced_off() -> bool {
    REACH_COLUMNS_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_reach_columns_row() {
    REACH_COLUMNS_ROWS.with(|n| n.set(n.get() + 1));
}

/// Run `f` with no level building reach or row columns, every masked row
/// testing its columns' reach masks one by one: the oracle the reach and
/// row columns are checked against.
pub(super) fn reach_columns_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&REACH_COLUMNS_OFF, f)
}

/// The rows on this thread so far whose live cells were read off the
/// reach columns.
pub(super) fn reach_columns_rows() -> u64 {
    REACH_COLUMNS_ROWS.with(std::cell::Cell::get)
}

pub(super) fn one_sided_masks_forced_off() -> bool {
    ONE_SIDED_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_one_sided_masks() {
    ONE_SIDED.with(|n| n.set(n.get() + 1));
}

/// Run `f` with no level building the dead-pair masks with one multi-pair
/// operand, each such level on the row loop without masks: the oracle the
/// one-sided masks are checked against.
pub(super) fn one_sided_masks_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&ONE_SIDED_OFF, f)
}

/// The levels on this thread so far that built the dead-pair masks with one
/// multi-pair operand.
pub(super) fn one_sided_masked_levels() -> u64 {
    ONE_SIDED.with(std::cell::Cell::get)
}

/// Run `f` with every conjunction level reading its child sides from the
/// grid, as if no child were complete: the oracle the arithmetic lookups are
/// checked against.
pub(super) fn grid_lookups<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&GRID_LOOKUPS, f)
}

/// Run `f` with every complete level keeping its grid and its summed
/// parents reading it from there: the oracle the ungridded complete levels
/// are checked against.
pub(super) fn complete_grids<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&COMPLETE_GRIDS, f)
}

pub(super) fn complete_grids_kept() -> bool {
    COMPLETE_GRIDS.with(std::cell::Cell::get)
}

pub(super) fn note_ungridded() {
    UNGRIDDED.with(|c| c.set(c.get() + 1));
}

/// The complete levels on this thread so far that dropped their grid.
pub(super) fn ungridded_census() -> u64 {
    UNGRIDDED.with(std::cell::Cell::get)
}

pub(super) fn note_one_row() {
    ONE_ROW.with(|c| c.set(c.get() + 1));
}

/// The summed levels on this thread so far known complete before their
/// build, which built every row in grid row 0.
pub(super) fn one_row_census() -> u64 {
    ONE_ROW.with(std::cell::Cell::get)
}

/// The levels on this thread so far that read a complete child side by
/// arithmetic: with both sides complete, the left alone, the right alone;
/// the times a reserved arena charged the meter for a growth it did not
/// make; the levels with a complete side whose every column holds one g
/// pair; and the rows of those written whole.
pub(super) fn complete_census() -> [u64; 6] {
    COMPLETE.with(std::cell::Cell::get)
}

/// Borrowed build-mode entry for tests of the sweep's consumption contract.
pub(crate) fn apply_and_fallible(
    eng: &Engine,
    f: &mut Tdd,
    g: &mut Tdd,
    targets: VtreeMask<'_>,
) -> Result<Tdd, OperationError> {
    apply_and_core(eng, f, g, targets, ConjoinMode::Build).map(Conjoined::diagram)
}

thread_local! {
    /// Whether the sparse walks write the levels they would take from f on
    /// this thread ([`no_lend`]).
    static NO_LEND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread a sparse walk took from f ([`lent_levels`]).
    static LENT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn lend_forced_off() -> bool {
    NO_LEND.with(std::cell::Cell::get)
}

pub(super) fn note_lent() {
    LENT.with(|c| c.set(c.get() + 1));
}

/// Run `f` with the sparse walks writing every level they would take from
/// f: the oracle the move is checked against.
pub(super) fn no_lend<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&NO_LEND, f)
}

/// The levels on this thread so far a sparse walk took from f.
pub(super) fn lent_levels() -> u64 {
    LENT.with(std::cell::Cell::get)
}

thread_local! {
    /// The levels on this thread the sparse leaf arm's owner walk read from
    /// f's implied nodes, those whose outer children each hold one product
    /// and the others ([`implied_walks`]).
    static IMPLIED: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

pub(super) fn note_implied_walk(dense: bool) {
    IMPLIED.with(|c| {
        let mut v = c.get();
        v[usize::from(!dense)] += 1;
        c.set(v);
    });
}

/// The levels on this thread so far the sparse leaf arm's owner walk read
/// from f's implied nodes: those whose outer children each hold one product,
/// and the others.
pub(super) fn implied_walks() -> [u64; 2] {
    IMPLIED.with(std::cell::Cell::get)
}

thread_local! {
    /// The levels on this thread a plain conjunction left off its loose
    /// levels only for the leaf arm's held products ([`held_tight_levels`]).
    static HELD_TIGHT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn note_held_tight() {
    HELD_TIGHT.with(|c| c.set(c.get() + 1));
}

/// The levels on this thread so far a plain conjunction left off its loose
/// levels only for the leaf arm's held products.
pub(super) fn held_tight_levels() -> u64 {
    HELD_TIGHT.with(std::cell::Cell::get)
}

thread_local! {
    /// The levels conjunctions built as an operand holds them on this
    /// thread since [`take_as_operand`] last took them, each with whether
    /// the operand is f.
    static AS_OPERAND: std::cell::RefCell<Vec<(u32, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn note_as_operand(t: usize, of_f: bool) {
    AS_OPERAND.with(|c| c.borrow_mut().push((t as u32, of_f)));
}

/// The levels conjunctions built as an operand holds them on this thread
/// since the last call, each with whether the operand is f.
pub(super) fn take_as_operand() -> Vec<(u32, bool)> {
    AS_OPERAND.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

thread_local! {
    /// Whether no pass level on this thread reads its passed child's
    /// product list by carrier node ([`pass_listed_off`]).
    static PASS_LISTED_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The pass levels on this thread so read where the carrier is `g`:
    /// their count, the cells they emitted and the cells of their grids
    /// ([`pass_listed_g_census`]).
    static PASS_LISTED_G: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
    /// The work units pass levels on this thread charged for their column
    /// tables ([`pass_table_census`]).
    static PASS_TABLES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Whether no pass level on this thread is carried whole for keeping
    /// its child's numbering ([`pass_numbered_off`]).
    static PASS_NUMBERED_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether no level a pass level carried whole is recorded as its
    /// carrier's on this thread ([`pass_tight_off`]).
    static PASS_TIGHT_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether no pass level on this thread is recorded for the loose
    /// levels and the contraction owed under it ([`pass_levels_off`]).
    static PASS_LEVELS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The pass levels on this thread so recorded, and those of them that
    /// lost a product ([`pass_levels_census`]).
    static PASS_LEVELS: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
    /// The pass levels on this thread so carried ([`pass_numbered_census`]).
    static PASS_NUMBERED: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
    /// Whether no pass level on this thread is written as its description
    /// ([`pass_composed_off`]).
    static PASS_COMPOSED_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The pass levels on this thread so written, over a complete passed
    /// child and over a slab ([`pass_composed_census`]).
    static PASS_COMPOSED: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
    /// Whether no level over a child grid that is not complete is written
    /// as its description ([`block_composed_off`]).
    static BLOCK_COMPOSED_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread so written ([`block_composed_census`]).
    static BLOCK_COMPOSED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn pass_listed_forced_off() -> bool {
    PASS_LISTED_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_pass_listed(carrier_f: bool, cells: usize, grid: usize) {
    if !carrier_f {
        PASS_LISTED_G.with(|c| {
            let [levels, emitted, all] = c.get();
            c.set([levels + 1, emitted + cells as u64, all + grid as u64]);
        });
    }
}

pub(super) fn note_pass_table(units: u64) {
    PASS_TABLES.with(|c| c.set(c.get() + units));
}

/// The work units pass levels on this thread charged so far for the column
/// tables they built from their passed child's product list.
pub(super) fn pass_table_census() -> u64 {
    PASS_TABLES.with(std::cell::Cell::get)
}

/// Run `f` with every pass level emitting all its cells: the oracle the
/// listed pass levels are checked against.
pub(super) fn pass_listed_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&PASS_LISTED_OFF, f)
}

pub(super) fn pass_composed_forced_off() -> bool {
    PASS_COMPOSED_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_pass_composed(slab: bool) {
    PASS_COMPOSED.with(|c| {
        let mut n = c.get();
        n[usize::from(slab)] += 1;
        c.set(n);
    });
}

/// Run `f` with no pass level written as its description: the oracle that
/// route is checked against.
pub(super) fn pass_composed_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&PASS_COMPOSED_OFF, f)
}

/// The pass levels on this thread so far written as their description,
/// over a complete passed child and over a slab.
pub(super) fn pass_composed_census() -> [u64; 2] {
    PASS_COMPOSED.with(std::cell::Cell::get)
}

pub(super) fn block_composed_forced_off() -> bool {
    BLOCK_COMPOSED_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_block_composed() {
    BLOCK_COMPOSED.with(|c| c.set(c.get() + 1));
}

/// Run `f` with no level over a child grid that is not complete written as
/// its description: the oracle that route is checked against.
pub(super) fn block_composed_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&BLOCK_COMPOSED_OFF, f)
}

/// The levels on this thread so far written as their description over a
/// child grid that is not complete.
pub(super) fn block_composed_census() -> u64 {
    BLOCK_COMPOSED.with(std::cell::Cell::get)
}

pub(super) fn pass_numbered_forced_off() -> bool {
    PASS_NUMBERED_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_pass_numbered(carried: bool) {
    PASS_NUMBERED.with(|c| {
        let [carried_levels, failed] = c.get();
        c.set(if carried { [carried_levels + 1, failed] } else { [carried_levels, failed + 1] });
    });
}

/// Run `f` with no pass level carried whole for keeping its child's
/// numbering: the oracle that route is checked against.
pub(super) fn pass_numbered_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&PASS_NUMBERED_OFF, f)
}

pub(super) fn pass_tight_forced_off() -> bool {
    PASS_TIGHT_OFF.with(std::cell::Cell::get)
}

/// Run `f` with no level a pass level carried whole recorded as its
/// carrier's: the oracle for the loose levels that leaves out.
pub(super) fn pass_tight_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&PASS_TIGHT_OFF, f)
}

pub(super) fn pass_levels_forced_off() -> bool {
    PASS_LEVELS_OFF.with(std::cell::Cell::get)
}

pub(super) fn note_pass_level(dropped: bool) {
    PASS_LEVELS.with(|c| {
        let [levels, lost] = c.get();
        c.set([levels + 1, lost + dropped as u64]);
    });
}

/// Run `f` with no pass level recorded for what its children owe: the
/// oracle that lists them as any built level's.
pub(super) fn pass_levels_off<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&PASS_LEVELS_OFF, f)
}

/// The pass levels on this thread so far recorded for what their children
/// owe, and those of them where a carrier pair lost a product.
pub(super) fn pass_levels_census() -> [u64; 2] {
    PASS_LEVELS.with(std::cell::Cell::get)
}

/// The pass levels on this thread so far carried whole for keeping their
/// passed child's numbering, and those whose carrier's pairs were read for
/// it in vain.
pub(super) fn pass_numbered_census() -> [u64; 2] {
    PASS_NUMBERED.with(std::cell::Cell::get)
}

/// The pass levels with carrier `g` on this thread so far that read their
/// passed child's list by carrier node: their count, the cells they
/// emitted and the cells of their grids.
pub(super) fn pass_listed_g_census() -> [u64; 3] {
    PASS_LISTED_G.with(std::cell::Cell::get)
}

thread_local! {
    /// Whether the relabelling route is closed on this thread ([`no_relabel`]).
    static NO_RELABEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread the relabelling route took: moved whole,
    /// and rebuilt ([`relabel_census`]).
    static RELABELLED: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

pub(super) fn relabel_forced_off() -> bool {
    NO_RELABEL.with(std::cell::Cell::get)
}

pub(super) fn note_relabelled(moved: bool) {
    RELABELLED.with(|c| {
        let mut census = c.get();
        census[usize::from(!moved)] += 1;
        c.set(census);
    });
}

/// Run `f` with the relabelling route closed, every level it would take
/// going to the general routes: the oracle it is checked against.
pub(super) fn no_relabel<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&NO_RELABEL, f)
}

/// The levels on this thread so far the relabelling route moved whole and
/// rebuilt.
pub(super) fn relabel_census() -> [u64; 2] {
    RELABELLED.with(std::cell::Cell::get)
}

thread_local! {
    /// Whether every sparse level on this thread lists each child it joins
    /// ([`list_complete_sides`]).
    static LIST_COMPLETE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The sparse levels on this thread that joined their left child, and
    /// their right one, by arithmetic ([`complete_side_census`]).
    static COMPLETE_SIDES: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

pub(super) fn complete_sides_listed() -> bool {
    LIST_COMPLETE.with(std::cell::Cell::get)
}

pub(super) fn note_complete_side(side: crate::diagram::ChildSide) {
    COMPLETE_SIDES.with(|c| {
        let mut census = c.get();
        census[usize::from(side == crate::diagram::ChildSide::Right)] += 1;
        c.set(census);
    });
}

/// Run `f` with every sparse level listing each child it joins, a complete
/// one too: the oracle the arithmetic reads are checked against.
pub(super) fn list_complete_sides<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&LIST_COMPLETE, f)
}

/// The sparse levels on this thread so far that joined their left child,
/// and their right one, by arithmetic.
pub(super) fn complete_side_census() -> [u64; 2] {
    COMPLETE_SIDES.with(std::cell::Cell::get)
}

thread_local! {
    /// Whether the probe join is closed on this thread ([`no_probe`]).
    static NO_PROBE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the probe join takes every level it is admissible on, whatever
    /// it prices at ([`always_probe`]).
    static ALWAYS_PROBE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The levels on this thread each probe built: by left, by right, by
    /// pair ([`probe_census`]).
    static PROBED: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
    /// The levels on this thread the probe took from f ([`settled_levels`]).
    static SETTLED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Whether the probe by pair hashes `g`'s pairs however few cells a
    /// dense map of them would take ([`hashed_pairs`]).
    static HASHED_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn pairs_hashed_forced() -> bool {
    HASHED_PAIRS.with(std::cell::Cell::get)
}

/// Run `f` with the probe by pair hashing `g`'s pairs on every level.
pub(super) fn hashed_pairs<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&HASHED_PAIRS, f)
}

pub(super) fn probe_forced_off() -> bool {
    NO_PROBE.with(std::cell::Cell::get)
}

pub(super) fn probe_forced() -> bool {
    ALWAYS_PROBE.with(std::cell::Cell::get)
}

pub(super) fn note_probe(probe: super::sparse::probe::Probe) {
    use super::sparse::probe::Probe;
    PROBED.with(|c| {
        let mut census = c.get();
        census[match probe { Probe::Left => 0, Probe::Right => 1, Probe::Pairs => 2 }] += 1;
        c.set(census);
    });
}

/// Run `f` with `cell` set to `val` on this thread, restored on the way out.
fn with_cell<T: Copy + 'static, R>(
    cell: &'static std::thread::LocalKey<std::cell::Cell<T>>,
    val: T,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset<T: Copy + 'static>(&'static std::thread::LocalKey<std::cell::Cell<T>>, T);
    impl<T: Copy + 'static> Drop for Reset<T> {
        fn drop(&mut self) {
            self.0.with(|c| c.set(self.1));
        }
    }
    let _reset = Reset(cell, cell.with(|c| c.replace(val)));
    f()
}

/// Run `f` with `flag` set on this thread, restored on the way out.
fn with_flag<R>(flag: &'static std::thread::LocalKey<std::cell::Cell<bool>>, f: impl FnOnce() -> R) -> R {
    with_cell(flag, true, f)
}

/// Run `f` with the probe join closed, every level it would take going to
/// the scatter: the oracle it is checked against.
pub(super) fn no_probe<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&NO_PROBE, f)
}

/// Run `f` with the probe join taking every level it is admissible on.
pub(super) fn always_probe<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&ALWAYS_PROBE, f)
}

/// The levels on this thread so far each probe built.
pub(super) fn probe_census() -> [u64; 3] {
    PROBED.with(std::cell::Cell::get)
}

pub(super) fn note_settled() {
    SETTLED.with(|c| c.set(c.get() + 1));
}

/// The levels on this thread so far the probe took from f.
pub(super) fn settled_levels() -> u64 {
    SETTLED.with(std::cell::Cell::get)
}
