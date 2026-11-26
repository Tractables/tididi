//! The coefficients of a level built on the dense routes or the
//! sparse-marginal one, written as its pairs are: at a level where only f's
//! level has a column and both operand levels repeat no pair, each product
//! pair comes from one f pair and one g pair, so a pair's coefficient is its
//! f pair's. A side toward a child summed here holds the slot of the child's
//! cell, one per candidate as a node would be. Two candidates of a node give
//! the same pair only next to a vtree leaf, where the driver collects them
//! after the build.

use super::*;
use super::super::liveness::PairTable;
use super::pair_rows::pair_rows;
use crate::diagram::{reserve_node_room, CountColumn, PairCount};
use crate::limits::Limits;

/// The sinks that build a level, which [`Counted`] writes coefficients into.
pub(crate) trait LevelSink: PairSink {
    fn level(&mut self) -> &mut TddLevel;

    /// [`Counted`] made the node of the cell at `grid_pos` itself, outside
    /// the sink's `single` and `end`.
    #[inline(always)]
    fn made_node(&mut self, _eng: &Engine, _node_idx: &[u32], _grid_pos: usize) -> Result<(), OperationError> {
        Ok(())
    }
}

impl LevelSink for EmitSink<'_> {
    #[inline(always)]
    fn level(&mut self) -> &mut TddLevel {
        self.level
    }
}

impl LevelSink for ListSink<'_> {
    #[inline(always)]
    fn level(&mut self) -> &mut TddLevel {
        self.emit.level
    }

    #[inline(always)]
    fn made_node(&mut self, eng: &Engine, node_idx: &[u32], grid_pos: usize) -> Result<(), OperationError> {
        #[cfg(test)]
        super::super::tests::count_column::note_summed(1);
        self.record(eng, node_idx, grid_pos)
    }
}

impl LevelSink for ProjectedEmitSink<'_> {
    #[inline(always)]
    fn level(&mut self) -> &mut TddLevel {
        self.level_mut()
    }
}

/// The coefficients a counted level's build writes: a lane indexed by arena
/// slot, written at every slot the build writes before the row loop ends,
/// and the current f row's coefficients, which each slot's value comes from.
pub(crate) struct LaneState<'f> {
    f_level: &'f TddLevel,
    f_column: &'f CountColumn,
    /// Empty; the slots are written and read through its pointer. Its
    /// capacity covers the slots written and the room [`Counted`] hands
    /// out, not the arena's capacity, which a projection can make many
    /// times what the level writes.
    lane: &'f mut Vec<PairCount>,
    /// The arena's length when the build began.
    start: usize,
    row: usize,
    run: *const PairCount,
    run_len: usize,
    /// The row is one f pair of coefficient above 1.
    hot_one: bool,
    buf: Vec<PairCount>,
    /// Each `(node, slot)` a row wrote inline though its pair's coefficient
    /// is above 1 ([`Lane::lone`]).
    lones: Vec<(u32, u32)>,
    refused: bool,
}

impl<'f> LaneState<'f> {
    pub(super) fn new(lim: &Limits, f_level: &'f TddLevel, lane: &'f mut Vec<PairCount>, (start, cap): (usize, usize)) -> Result<Self, OperationError> {
        let f_column = f_level.pair_counts_column().expect("f's level has a count column");
        lane.clear();
        lim.reserve_exact(lane, start + LANE_SEED.min(cap.saturating_sub(start)))?;
        lane.resize(start, 1);
        // Safety: the slots below `start` are written.
        unsafe { lane.set_len(0) };
        let mut state = LaneState {
            f_level,
            f_column,
            lane,
            start,
            row: usize::MAX,
            run: std::ptr::null(),
            run_len: 0,
            hot_one: false,
            buf: Vec::new(),
            lones: Vec::new(),
            refused: false,
        };
        state.unwritten(start);
        Ok(state)
    }

    /// Zero the lane past `from`, so that the check at the end finds a slot
    /// the build wrote without its coefficient.
    #[inline(always)]
    fn unwritten(&mut self, from: usize) {
        #[cfg(debug_assertions)]
        // Safety: within the capacity.
        unsafe {
            self.lane.as_mut_ptr().add(from).write_bytes(0, self.lane.capacity() - from)
        };
        let _ = from;
    }

    /// The slots past `len` the lane holds.
    #[inline(always)]
    fn room(&self, len: usize) -> usize {
        self.lane.capacity().saturating_sub(len)
    }

    /// Room in the lane for the slots below `need`, the `len` slots below
    /// it written; a lane short of it at least doubles, within an arena of
    /// capacity `cap`.
    #[inline(always)]
    pub(super) fn ensure(&mut self, lim: &Limits, len: usize, need: usize, cap: usize) -> Result<(), OperationError> {
        if self.lane.capacity() < need {
            return self.grow(lim, len, need, cap);
        }
        Ok(())
    }

    #[cold]
    fn grow(&mut self, lim: &Limits, len: usize, need: usize, cap: usize) -> Result<(), OperationError> {
        let to = need.max(self.lane.capacity().saturating_mul(2)).min(cap.max(need));
        // Safety: the slots below `len` are written.
        unsafe { self.lane.set_len(len) };
        let grown = lim.reserve_exact(self.lane, to - len);
        // Safety: as above.
        unsafe { self.lane.set_len(0) };
        grown?;
        self.unwritten(len);
        Ok(())
    }

    #[inline(always)]
    pub(super) fn at(&mut self, slot: usize) -> *mut PairCount {
        debug_assert!(slot < self.lane.capacity(), "a lane slot past its capacity");
        // Safety: within the capacity.
        unsafe { self.lane.as_mut_ptr().add(slot) }
    }

    /// Read f row `i`'s coefficients.
    #[inline(always)]
    pub(super) fn enter(&mut self, i: usize) {
        if i != self.row {
            self.read_row(i);
        }
    }

    fn read_row(&mut self, i: usize) {
        self.row = i;
        let run = match self.f_level.stored_counted_of(i) {
            Some((pairs, Some(start))) => self.f_column.run_of(start, pairs.len(), &mut self.buf),
            _ => &ONE[..],
        };
        self.hot_one = run.len() == 1 && run[0] > 1;
        self.run = run.as_ptr();
        self.run_len = run.len();
    }

    /// Whether every coefficient of the row read last is 1.
    #[inline(always)]
    pub(super) fn run_ones(&self) -> bool {
        // Safety: `run` holds the row's `run_len` coefficients.
        unsafe { std::slice::from_raw_parts(self.run, self.run_len) }.iter().all(|&c| c == 1)
    }

    /// The coefficient of f pair `j` of the row.
    #[inline(always)]
    pub(super) fn coef(&self, j: usize) -> PairCount {
        debug_assert!(j < self.run_len, "f pair {j} past the row's {}", self.run_len);
        // Safety: `j` indexes the row's pairs, which `run` holds.
        unsafe { *self.run.add(j) }
    }

    /// The current f row's coefficients, indexed by f pair.
    #[inline(always)]
    pub(super) fn row_coefs(&self) -> *const PairCount {
        self.run
    }

    /// The column whose words the lane holds, wide ones naming its lane.
    #[inline(always)]
    pub(super) fn f_column(&self) -> &'f CountColumn {
        self.f_column
    }

    #[cold]
    fn lone(&mut self, node: u32, slot: usize) {
        if self.lones.try_reserve(1).is_err() {
            self.refused = true;
            return;
        }
        self.lones.push((node, slot as u32));
    }

    /// The level's column: its nodes of one pair a row wrote inline made
    /// ranges, then the lane copied over the arena's slots.
    fn finish(self, lim: &Limits, level: &mut TddLevel) -> Result<CountColumn, OperationError> {
        if self.refused {
            return Err(OperationError::OverBudget);
        }
        for &(node, slot) in &self.lones {
            let ranged = level.ranged_one(lim, slot as usize)?;
            level.nodes.stored_mut()[node as usize] = ranged;
        }
        let len = level.pairs.stored().map_or(0, |p| p.len());
        // Safety: every slot from `start` to the arena's length is written.
        let lane = unsafe { std::slice::from_raw_parts_mut(self.lane.as_mut_ptr().add(self.start), len - self.start) };
        debug_assert!(!lane.contains(&0), "an arena slot without its coefficient");
        let mut column = CountColumn::default();
        // A wide word names a value in f's wide lane: the level's own lane
        // takes the value, and the slot its word.
        if self.f_column.has_wide() {
            for w in lane.iter_mut().filter(|w| **w >= crate::diagram::WIDE) {
                #[cfg(test)]
                super::super::tests::count_column::note_wide(2);
                *w = column.import(lim, *w, self.f_column)?;
            }
        }
        column.set_run(lim, self.start, lane)?;
        Ok(column)
    }
}

static ONE: [PairCount; 1] = [1];

/// The slots a lane holds past the arena's length when a build begins.
const LANE_SEED: usize = 1 << 16;

/// [`Lane`] of the rows and cells a [`Counted`] sink opens.
pub(crate) struct CoefLane<'a, 'f> {
    lane: *mut PairCount,
    run: *const PairCount,
    state: &'a mut LaneState<'f>,
}

impl<'a, 'f> CoefLane<'a, 'f> {
    #[inline(always)]
    fn new(state: &'a mut LaneState<'f>) -> Self {
        CoefLane { lane: state.lane.as_mut_ptr(), run: state.run, state }
    }
}

impl Lane for CoefLane<'_, '_> {
    const COEFS: bool = true;

    #[inline(always)]
    fn put(&mut self, slot: usize, j: usize) {
        debug_assert!(slot < self.state.lane.capacity(), "a lane slot past its capacity");
        debug_assert!(j < self.state.run_len, "f pair {j} past the row's {}", self.state.run_len);
        // Safety: the lane holds the room the row or cell was opened with,
        // which holds `slot`, and `run` holds the row's f pairs, which `j`
        // indexes. Read from the copy here, not the state: the lane's stores
        // may alias it.
        unsafe { *self.lane.add(slot) = *self.run.add(j) };
    }

    #[inline(always)]
    fn above_one(&self, slot: usize) -> bool {
        // Safety: as in `put`, and the slot is written.
        unsafe { *self.lane.add(slot) > 1 }
    }

    #[inline(always)]
    fn lone(&mut self, node: u32, slot: usize) {
        self.state.lone(node, slot);
    }

    #[inline(always)]
    fn enter(&mut self, i: usize) -> bool {
        self.state.enter(i);
        self.run = self.state.run;
        !self.state.hot_one
    }

    #[inline(always)]
    fn ones(&mut self, i: usize) -> bool {
        self.state.enter(i);
        self.run = self.state.run;
        self.state.run_ones()
    }

    #[inline(always)]
    fn fill_ones(&mut self, from: usize, to: usize) {
        debug_assert!(to <= self.state.lane.capacity(), "a lane slot past its capacity");
        // Safety: the slots below `to` are within the room the row was
        // opened with, which the lane holds.
        unsafe { std::slice::from_raw_parts_mut(self.lane.add(from), to - from) }.fill(1);
    }
}

/// A level sink that gives each pair the coefficient of the f pair the
/// kernel names ([`PairSink::f_pair`], or the index the rows and cells it
/// opens are given), stored in a lane beside the arena at the pair's slot
/// and copied into the level's column when the build ends
/// ([`finish`](Self::finish)). A node of one pair whose coefficient is
/// above 1 is kept in the arena, a range of length 1.
pub(crate) struct Counted<'f, S> {
    sink: S,
    lane: LaneState<'f>,
    lim: &'f Limits,
    /// The coefficient of the current f pair.
    c: PairCount,
}

impl<'f, S: LevelSink> Counted<'f, S> {
    pub(crate) fn new(lim: &'f Limits, mut sink: S, f_level: &'f TddLevel, lane: &'f mut Vec<PairCount>) -> Result<Self, OperationError> {
        let buf = sink.buf();
        let at = (buf.len(), buf.capacity());
        Ok(Counted { sink, lane: LaneState::new(lim, f_level, lane, at)?, lim, c: 1 })
    }

    /// The sink, and the column of the level it built.
    pub(crate) fn finish(mut self, lim: &Limits) -> Result<(S, CountColumn), OperationError> {
        let column = self.lane.finish(lim, self.sink.level())?;
        Ok((self.sink, column))
    }

    /// Room in the lane for the slots below `need`, the slots below `len`
    /// written.
    #[inline(always)]
    fn ensure(&mut self, lim: &Limits, len: usize, need: usize) -> Result<(), OperationError> {
        let cap = self.sink.buf().capacity();
        self.lane.ensure(lim, len, need, cap)
    }

    /// Room in the lane for the arena's length and `bound` slots past it,
    /// where the sink has room for them; `false` where it has not.
    #[inline(always)]
    fn lane_for(&mut self, bound: usize) -> bool {
        let len = self.sink.buf().len();
        if self.lane.room(len) >= bound {
            return true;
        }
        bound <= self.sink.room() && self.ensure(self.lim, len, len + bound).is_ok()
    }

    /// The pair at arena slot `start`, the cell's one, as a node of its own.
    #[cold]
    fn lone(&mut self, eng: &Engine, node_idx: &mut [u32], grid_pos: usize, start: usize) -> Result<(), OperationError> {
        let level = self.sink.level();
        reserve_node_room(eng.limits(), level.nodes.stored_mut(), 1)?;
        let node = level.ranged_one(eng.limits(), start)?;
        node_idx[grid_pos] = level.nodes.stored().len() as u32;
        level.nodes.stored_mut().push(node);
        self.sink.made_node(eng, node_idx, grid_pos)
    }
}

impl<'f, S: LevelSink> PairSink for Counted<'f, S> {
    type Lane<'a> = CoefLane<'a, 'f> where Self: 'a;

    const COEFS: bool = true;
    const SLAB: bool = S::SLAB;

    #[inline(always)]
    fn f_pair(&mut self, j: usize) {
        self.c = self.lane.coef(j);
    }

    #[inline(always)]
    fn lane_fill(&mut self, from: usize, to: usize) {
        let c = self.c;
        // Safety: the slots up to `to` are within the sink's room, which the
        // lane holds.
        unsafe { std::slice::from_raw_parts_mut(self.lane.at(from), to - from) }.fill(c);
    }

    #[inline(always)]
    fn lane_ptrs(&mut self) -> (*mut PairCount, *const PairCount) {
        (self.lane.at(0), self.lane.run)
    }

    #[inline(always)]
    fn single(&mut self, eng: &Engine, node_idx: &mut [u32], grid_pos: usize, lc: u32, rc: u32) -> Result<(), OperationError> {
        if self.c == 1 {
            return self.sink.single(eng, node_idx, grid_pos, lc, rc);
        }
        let start = self.begin();
        self.pair(eng, lc, rc)?;
        self.lone(eng, node_idx, grid_pos, start)
    }

    #[inline(always)]
    fn begin(&mut self) -> usize {
        self.sink.begin()
    }

    #[inline(always)]
    fn pair(&mut self, eng: &Engine, lc: u32, rc: u32) -> Result<(), OperationError> {
        let slot = self.sink.buf().len();
        self.sink.pair(eng, lc, rc)?;
        self.ensure(eng.limits(), slot, slot + 1)?;
        // Safety: `ensure` gave the lane the slot.
        unsafe { *self.lane.at(slot) = self.c };
        Ok(())
    }

    #[inline(always)]
    fn buf(&mut self) -> &mut Vec<ChildPair> {
        self.sink.buf()
    }

    #[inline(always)]
    fn room(&mut self) -> usize {
        let len = self.sink.buf().len();
        self.sink.room().min(self.lane.room(len))
    }

    #[inline(always)]
    fn end(&mut self, eng: &Engine, node_idx: &mut [u32], grid_pos: usize, start: usize) -> Result<(), OperationError> {
        let level = self.sink.level();
        // Safety: the slot at `start` is written.
        if level.pair_tail_len(start) == 1 && unsafe { *self.lane.at(start) } > 1 {
            return self.lone(eng, node_idx, grid_pos, start);
        }
        self.sink.end(eng, node_idx, grid_pos, start)
    }

    #[inline(always)]
    fn row(&mut self, i: usize) {
        self.sink.row(i);
        self.lane.enter(i);
    }

    #[inline(always)]
    fn row_ones(&mut self, i: usize) -> bool {
        self.row(i);
        self.lane.run_ones()
    }

    #[inline(always)]
    fn enter_row(&mut self, eng: &Engine, i: usize) -> Result<(), OperationError> {
        self.lane.enter(i);
        self.sink.enter_row(eng, i)
    }

    #[inline(always)]
    fn open_cell(&mut self, bound: usize) -> Option<ArenaCell<'_, CoefLane<'_, 'f>>> {
        if !self.lane_for(bound) {
            return None;
        }
        let cell = self.sink.open_cell(bound)?;
        Some(cell.with_lane(CoefLane::new(&mut self.lane)))
    }

    /// None for a row of one f pair of coefficient above 1, whose cells of
    /// one survivor are nodes kept in the arena.
    #[inline(always)]
    fn open_row(&mut self, pairs: usize, nodes: usize, width_cap: usize) -> Option<ArenaRow<'_, CoefLane<'_, 'f>>> {
        if self.lane.hot_one || !self.lane_for(pairs) {
            return None;
        }
        let end = self.lane.lane.capacity();
        let row = self.sink.open_row(pairs, nodes, width_cap)?;
        Some(row.with_lane(CoefLane::new(&mut self.lane), end))
    }
}

/// The index of `e` in `s`, which holds it.
#[inline(always)]
pub(super) fn index_in<T>(s: &[T], e: &T) -> usize {
    // Safety: `e` is an element of `s`, so both point into one allocation.
    unsafe { (e as *const T).offset_from(s.as_ptr()) as usize }
}

/// Build a level whose coefficients [`Counted`] writes: by pairs where
/// `table` is given, else by the row loop over its lookups, `dense` the
/// loop of the dense route.
pub(crate) fn run_counted_rows(
    eng: &Engine,
    (dense, lookups): (bool, PlainLookups),
    table: Option<&PairTable>,
    (rows, scratch): (RowLoop<'_>, RowScratch<'_>),
    (level, lane): (&mut TddLevel, &mut Vec<PairCount>),
) -> Result<(), OperationError> {
    let lim = eng.limits();
    let mut inline = 0;
    let f_level = rows.f_level;
    let column = match (table, lookups) {
        (Some(table), PlainLookups::Grid) => {
            let cells = rows.f_width.saturating_mul(rows.ctx.g_width);
            let most = ahead_most(rows.f_level, rows.g_level, cells);
            let sink = ProjectedEmitSink::new(eng.limits(), most, rows.f_width, level, &mut inline);
            let mut sink = Counted::new(lim, sink, f_level, lane)?;
            with_lookups!(lookups, rows.ctx.sides, [Grid], |l, r| {
                pair_rows(eng, rows, scratch, table, l, r, &mut sink)
            })?;
            let (mut sink, built) = sink.finish(lim)?;
            sink.trim();
            built
        }
        (Some(table), _) => {
            let sink = EmitSink { level, charged: lookups.charged(), inline: &mut inline };
            let mut sink = Counted::new(lim, sink, f_level, lane)?;
            with_lookups!(lookups, rows.ctx.sides, [CompleteLeft, CompleteRight], |l, r| {
                pair_rows(eng, rows, scratch, table, l, r, &mut sink)
            })?;
            sink.finish(lim)?.1
        }
        (None, PlainLookups::Grid) => {
            let (left, right) = (DenseLookup::new(&rows.ctx.sides.left), DenseLookup::new(&rows.ctx.sides.right));
            let sink = EmitSink { level, charged: usize::MAX, inline: &mut inline };
            let mut action = Emit { sink: Counted::new(lim, sink, f_level, lane)? };
            match dense {
                true => run_level_rows::<true, _, _, _>(eng, rows, scratch, &left, &right, &mut action)?,
                false => run_level_rows::<false, _, _, _>(eng, rows, scratch, &left, &right, &mut action)?,
            }
            action.sink.finish(lim)?.1
        }
        (None, _) => {
            let sink = EmitSink { level, charged: lookups.charged(), inline: &mut inline };
            let sink = Counted::new(lim, sink, f_level, lane)?;
            let sink = with_lookups!(lookups, rows.ctx.sides, [Complete, CompleteLeft, CompleteRight], |l, r, const BOTH| {
                run_complete_or_lone::<BOTH, _, _, _>(eng, rows, scratch, (l, r), sink)
            })?;
            sink.finish(lim)?.1
        }
    };
    level.leave_written_pairs(inline);
    put_column(level, column);
    Ok(())
}

/// Give `level` the column its counted build wrote, where it holds a
/// coefficient above 1.
pub(crate) fn put_column(level: &mut TddLevel, column: CountColumn) {
    if !column.is_trivial() || column.has_wide() {
        *level.pairs.stored_counted_mut().1 = column;
    }
}
