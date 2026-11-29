//! Cooperative cancellation and amortized work accounting.

use super::{OperationError, Limits, Quiet, StopDecision, StopAt};
use std::time::Instant;

/// Amortization stride for the post-conjunction walks' [`PollGate`]: one poll
/// per ~16384 units, where a unit is one node of the level the walk is standing
/// on (a contracted parent's level, a forget batch's target level, a clustering
/// pivot's pair count).
///
/// Smaller than the conjunction's own strides because the unit is coarser: a
/// whole level's node width rather than one product pair.
pub(super) const REDUCE_POLL_STRIDE: u64 = 1 << 14;

/// Polls a cancellation test may answer from the last clock reading before it
/// reads the clock again, under a wall-clock threshold.
///
/// A clock read is a system call on a host whose clock source has no
/// user-space path (HPET), and a caller that runs many small operations under
/// one deadline polls at least once in each, so reading on every poll would
/// make the deadline cost a share of the work. A test between two reads
/// compares the threshold with the last reading, which is earlier than the
/// true instant: a stop can land late, never early, and once a reading has
/// passed the threshold every later test stops. The bound on how late is
/// [`CLOCK_POLL_WORK`]'s.
pub(super) const CLOCK_POLLS: u32 = 64;

/// Work units after which a cancellation test reads the clock whatever
/// [`CLOCK_POLLS`] says: a poll of the conjunction's sparse scatter (one per
/// 2^20 units) or dense cells (2^16) reads it every time, as before, and a
/// walk polling every [`REDUCE_POLL_STRIDE`] every fourth poll. So a stop is
/// late by at most the time of one such span of work, or of [`CLOCK_POLLS`]
/// polls that between them charged less.
pub(super) const CLOCK_POLL_WORK: u64 = 1 << 16;

/// Pairs a walk reads between two time tests ([`Limits::check_time`]) where
/// it is charged by nodes, or by nothing: one node can hold hundreds of
/// millions of pairs.
pub(crate) const TIME_TEST_PAIRS: usize = 1 << 16;

/// A walk's time tests: one [`Limits::check_time`] each [`TIME_TEST_PAIRS`]
/// steps, where [`Limits::timed`] held when the walk began, and none
/// otherwise.
pub(crate) struct TimeTests<'a> {
    lim: Option<&'a Limits>,
    steps: usize,
}

impl<'a> TimeTests<'a> {
    pub(crate) fn new(lim: Option<&'a Limits>) -> Self {
        Self { lim: lim.filter(|lim| lim.timed()), steps: 0 }
    }

    /// Count `steps` more, and test the time once they reach
    /// [`TIME_TEST_PAIRS`].
    #[inline]
    pub(crate) fn after(&mut self, steps: usize) -> Result<(), OperationError> {
        if let Some(lim) = self.lim {
            self.steps += steps;
            if self.steps >= TIME_TEST_PAIRS {
                self.steps = 0;
                lim.check_time()?;
            }
        }
        Ok(())
    }
}

/// The last clock reading a cancellation test took, and how many more tests
/// may answer from it ([`CLOCK_POLLS`], [`CLOCK_POLL_WORK`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct ClockReading {
    pub(super) at: Option<Instant>,
    pub(super) polls_left: u32,
    pub(super) work_at: u64,
}

impl ClockReading {
    /// No reading: the next test reads the clock. What installing a
    /// configuration leaves, so a deadline already past stops the first poll.
    pub(super) const NONE: ClockReading = ClockReading { at: None, polls_left: 0, work_at: 0 };
}

/// The accumulator an in-operation loop polls through: one poll per `stride`
/// units of work, amortizing the check. The stop axis is the only
/// mid-level cut.
///
/// A gate holds the limits it reports to, so going out of scope charges
/// whatever it still carries. See [`PollGate::flush`] for why the residue
/// matters.
pub(crate) struct PollGate<'a> {
    lim: &'a Limits,
    work: u64,
    stride: u64,
}

impl Limits {
    /// A gate striding at [`Limits::reduce_poll_stride`], which is what every
    /// walk between two conjunctions uses.
    #[inline]
    pub(crate) fn gate(&self) -> PollGate<'_> {
        self.gate_with(self.reduce_poll_stride())
    }

    /// A gate striding at `stride`, for the walks whose unit is finer than a
    /// level: the sparse scatter and the dense cell kernel.
    #[inline]
    pub(crate) fn gate_with(&self, stride: u64) -> PollGate<'_> {
        PollGate { lim: self, work: 0, stride }
    }
}

impl PollGate<'_> {
    /// Add `work` units and, once the gate comes due, charge the work clock and
    /// test cancellation.
    ///
    /// The one amortized cut every in-operation loop makes: the dense level
    /// walk, the sparse scatter and collapse collectors, and the walks that run
    /// between two conjunctions of one step.
    #[inline(always)]
    pub(crate) fn poll(&mut self, work: u64) -> Result<(), OperationError> {
        self.work += work;
        if self.work < self.stride {
            return Ok(());
        }
        let done = std::mem::replace(&mut self.work, 0);
        self.lim.poll_now(done)
    }

    /// The limits the gate polls.
    #[inline(always)]
    pub(crate) fn limits(&self) -> &Limits {
        self.lim
    }

    /// How many units the gate takes before a [`poll`](Self::poll) comes
    /// due: a poll of at least this many charges the clock.
    #[inline(always)]
    pub(crate) fn due_in(&self) -> u64 {
        self.stride.saturating_sub(self.work)
    }

    /// Add `work` units, fewer than [`due_in`](Self::due_in), as polls that
    /// add up to them would: none comes due. For a loop that counts its
    /// polls down from `due_in` and polls the one that comes due.
    #[inline(always)]
    pub(crate) fn add_short(&mut self, work: u64) {
        debug_assert!(work == 0 || work < self.due_in(), "the units added bring the gate due");
        self.work += work;
    }

    /// Add `units` units as that many polls of one unit would: the clock is
    /// charged and cancellation tested at the same points, each time the gate
    /// comes due. For a loop that charges one unit an item and whose items
    /// have no other effect on the limits, so it can charge them all in one
    /// call, before or after the loop.
    #[inline]
    pub(crate) fn poll_each(&mut self, units: u64) -> Result<(), OperationError> {
        self.poll_times(1, units)
    }

    /// A poll a run of `work` units an item, where `ends` are the runs' end
    /// items in ascending order, the first run starting at item 0: the clock is
    /// charged the same amounts and cancellation tested at the same points as
    /// those polls would. A search over `ends` finds each poll that comes due,
    /// and the polls between two of them are added in one.
    pub(crate) fn poll_runs(&mut self, work: u64, ends: &[u32]) -> Result<(), OperationError> {
        if work == 0 {
            return ends.iter().try_for_each(|_| self.poll(0));
        }
        let (mut base, mut next) = (0u64, 0usize);
        while next < ends.len() {
            let need = base + self.due_in().div_ceil(work);
            let k = next + ends[next..].partition_point(|&e| u64::from(e) < need);
            let Some(&end) = ends.get(k) else {
                self.add_short((u64::from(ends[ends.len() - 1]) - base) * work);
                return Ok(());
            };
            self.poll((u64::from(end) - base) * work)?;
            base = u64::from(end);
            next = k + 1;
        }
        Ok(())
    }

    /// [`poll`](Self::poll) `work` units `times` times over: the clock is
    /// charged the same amounts and cancellation tested at the same points
    /// as those polls would, in a step per charge. For a loop that charges
    /// `work` units an item and whose items have no other effect on the
    /// limits, so it can charge them all in one call, whether or not it
    /// reads every item.
    #[inline]
    pub(crate) fn poll_times(&mut self, work: u64, times: u64) -> Result<(), OperationError> {
        let mut left = times;
        while left > 0 {
            // The polls up to the one that comes due: none ever does when
            // they add nothing to a gate below its stride.
            let short = self.stride.saturating_sub(self.work);
            let polls = match work {
                0 if short > 0 => return Ok(()),
                0 => 1,
                _ => short.div_ceil(work).max(1),
            };
            if polls > left {
                self.work += left * work;
                return Ok(());
            }
            let done = std::mem::replace(&mut self.work, 0) + polls * work;
            left -= polls;
            self.lim.poll_now(done)?;
        }
        Ok(())
    }

    /// Charge whatever the gate still holds and test cancellation now.
    ///
    /// A gate that spans a whole level ends it holding less than one stride,
    /// and that remainder is real work: without it the clock loses up to one
    /// stride per level, which on a diagram of many small levels is most of the
    /// work there was. Dropping the gate charges the same residue, so calling
    /// this buys one thing only — the cancellation test, which a `Drop` cannot
    /// make because it cannot return an error.
    pub(crate) fn flush(&mut self) -> Result<(), OperationError> {
        let done = std::mem::replace(&mut self.work, 0);
        if done == 0 {
            return Ok(());
        }
        self.lim.poll_now(done)
    }

    /// Charge the residue and test cancellation even when the gate is empty:
    /// the last check a query makes before it returns its answer.
    pub(crate) fn finish(mut self) -> Result<(), OperationError> {
        self.lim.charge_work(std::mem::replace(&mut self.work, 0));
        self.lim.check_stop()
    }
}

impl Drop for PollGate<'_> {
    /// The clock half of [`PollGate::flush`], for the gates that end a level
    /// without one. Work already counted here is never counted twice: both
    /// paths take the residue out of the gate.
    fn drop(&mut self) {
        if self.work > 0 {
            self.lim.charge_work(self.work);
        }
    }
}

impl Limits {
    /// The cold half of [`PollGate::poll`].
    ///
    /// `done` is what the gate actually held, not the stride it crossed: a
    /// single poll can carry a whole dense row, which may be many strides wide
    /// on its own, and charging one stride per poll would price that row the
    /// same as the narrowest one that trips the gate.
    #[cold]
    fn poll_now(&self, done: u64) -> Result<(), OperationError> {
        self.charge_work(done);
        self.check_stop()
    }
}

impl Limits {
    /// Charge `units` of the host's own work to the work clock and test
    /// cancellation, as an operation's poll does.
    ///
    /// For computation the host runs on the engine's diagrams outside its
    /// operations, such as a count that walks a diagram itself, which a
    /// [`StopAt::WorkUnits`] threshold should cover as it covers the
    /// operations. The host chooses how many units its work is worth.
    ///
    /// ```
    /// use tididi::Engine;
    /// use tididi::limits::{LimitConfig, StopAt, StopRules};
    ///
    /// let engine = Engine::new();
    /// let limits = engine.limits();
    /// let start = limits.work_units();
    /// let rules = StopRules::default().with_unconditional(Some(StopAt::WorkUnits(start + 100)));
    /// let _scope = limits.scope(LimitConfig::none().with_stop_rules(rules));
    /// assert!(limits.poll_host_work(60).is_ok());
    /// assert_eq!(limits.poll_host_work(60), Err(tididi::OperationError::Stopped));
    /// assert_eq!(limits.work_units(), start + 120);
    /// ```
    ///
    /// # Errors
    ///
    /// [`OperationError::Stopped`] when an installed stop rule is reached or
    /// the stop callback decides to stop. The units are charged either way.
    pub fn poll_host_work(&self, units: u64) -> Result<(), OperationError> {
        self.poll_now(units)
    }

    /// Whether a stop rule reads the time or a stop callback is installed:
    /// read once before a stretch of work that tests the time inside it
    /// ([`check_time`](Self::check_time)), so that a run with neither takes
    /// the stretch's untested loop.
    #[inline]
    pub(crate) fn timed(&self) -> bool {
        let stop = self.stop.get();
        let timed = |at: Option<StopAt>| at.is_some_and(|at| at.time().is_some());
        timed(stop.unconditional)
            || timed(stop.after_pairs.map(|(_, at)| at))
            || self.stop_callback.borrow().is_some()
    }

    /// Test cancellation with the clock read afresh, and charge nothing: a
    /// stop point inside a stretch of work whose units a poll after it
    /// charges, where [`timed`](Self::timed) holds. A work-unit rule sees the
    /// units the last poll saw.
    #[cold]
    #[inline(never)]
    pub(crate) fn check_time(&self) -> Result<(), OperationError> {
        self.forget_reading();
        if self.should_stop_now() {
            return Err(OperationError::Stopped);
        }
        Ok(())
    }

    /// Drop the last clock reading, so that the next test reads the clock:
    /// after a stretch of work no test cuts, which the polls' units can
    /// undercount by seconds.
    #[inline]
    pub(crate) fn forget_reading(&self) {
        self.clock.set(ClockReading::NONE);
    }

    /// Test cancellation now and report it as an error.
    ///
    /// For the checks a walk makes on its own account rather than through a
    /// [`PollGate`]: once at the top of an operation, and once per round of a
    /// loop whose rounds are each large enough that one test apiece costs
    /// nothing. It charges no work, because the walk inside the round charges
    /// its own.
    #[inline]
    pub(crate) fn check_stop(&self) -> Result<(), OperationError> {
        if self.should_stop() {
            return Err(OperationError::Stopped);
        }
        Ok(())
    }

    /// Ask the callback before checking thresholds, allowing it to replace an
    /// expired rule and let the operation continue.
    ///
    /// Read the clock at most once, only for a reached pair floor with a time
    /// threshold, an unconditional deadline, or a callback that needs it.
    /// Work-unit-only rules avoid a clock read on each poll, a poll below
    /// every work-unit threshold reads neither the rules nor the callback,
    /// and a time threshold reads the clock once per [`CLOCK_POLLS`] tests or
    /// [`CLOCK_POLL_WORK`] work units, answering the tests between from the
    /// last reading.
    #[inline(always)]
    pub(crate) fn should_stop(&self) -> bool {
        if self.quiet.get().holds(self.work_clock.get(), self.pairs_in_flight.get()) {
            return false;
        }
        self.should_stop_now()
    }

    /// [`should_stop`](Self::should_stop) past its quiet bounds.
    #[cold]
    #[inline(never)]
    pub(super) fn should_stop_now(&self) -> bool {
        let stop = self.stop.get();
        let callback = self.stop_callback.borrow().clone();
        if !stop.armed() && callback.is_none() {
            return false;
        }
        let mut now = Clock::unread(self);
        let stop = match callback {
            // A callback sees the instant it is asked at, every poll.
            Some(decide) => match decide.decide(&self.meters(), now.read_fresh()) {
                StopDecision::Stop => return true,
                StopDecision::Continue => stop,
                StopDecision::ReplaceRules(next) => {
                    self.stop.set(next);
                    // The callback may have installed another configuration
                    // while it decided; the bounds follow whichever is in place.
                    self.quiet.set(Quiet::of(next, self.stop_callback.borrow().is_some()));
                    next
                }
            },
            None => stop,
        };
        // The pair meter first: it is the cheaper half now that the clock is
        // read on demand, and below the floor the threshold does not matter.
        if let Some((floor_pairs, at)) = stop.after_pairs
            && self.pairs_in_flight.get() >= floor_pairs
            && self.reached(at, &mut now)
        {
            return true;
        }
        stop.unconditional.is_some_and(|at| self.reached(at, &mut now))
    }

    /// Whether `pairs` more on the output-pair meter would reach the armed
    /// pair floor.
    pub(crate) fn pairs_reach_floor(&self, pairs: u64) -> bool {
        self.stop.get().after_pairs.is_some_and(|(floor, _)| self.pairs_in_flight.get().saturating_add(pairs) >= floor)
    }

    /// Whether no stop can fire while `work` more units reach the work clock
    /// and `pairs` more the output-pair meter, whenever the polls between
    /// fall: no callback decides, no rule reads the time, and each rule's
    /// threshold lies past the clock's end or its pair floor past the
    /// meter's. A route that knows its work beforehand may then charge it in
    /// one go and poll once.
    pub(crate) fn cannot_stop_within(&self, work: u64, pairs: u64) -> bool {
        if self.stop_callback.borrow().is_some() {
            return false;
        }
        let end = self.work_clock.get().saturating_add(work);
        let before = |at: StopAt| matches!(at, StopAt::WorkUnits(units) if end < units);
        let stop = self.stop.get();
        stop.unconditional.is_none_or(before)
            && stop.after_pairs.is_none_or(|(floor, at)| {
                self.pairs_in_flight.get().saturating_add(pairs) < floor || before(at)
            })
    }

    #[inline]
    fn reached(&self, at: StopAt, now: &mut Clock<'_>) -> bool {
        match at {
            StopAt::Time(t) => now.read() >= t,
            StopAt::WorkUnits(units) => self.work_clock.get() >= units,
        }
    }
}

/// The instant one cancellation test runs at, taken on first use and not at
/// all when no threshold is a wall-clock one: the clock read afresh, or the
/// last reading while [`CLOCK_POLLS`] and [`CLOCK_POLL_WORK`] allow.
struct Clock<'a> {
    lim: &'a Limits,
    at: Option<Instant>,
}

impl<'a> Clock<'a> {
    /// A clock the host has not been asked for yet.
    #[inline]
    fn unread(lim: &'a Limits) -> Clock<'a> {
        Clock { lim, at: None }
    }

    /// The instant this test runs at, or the last reading if it may stand in.
    /// Every rule in one test sees the same one.
    #[inline]
    fn read(&mut self) -> Instant {
        let lim = self.lim;
        *self.at.get_or_insert_with(|| {
            let last = lim.clock.get();
            match last.at {
                Some(at) if last.polls_left > 0
                    && lim.work_clock.get().saturating_sub(last.work_at) < CLOCK_POLL_WORK =>
                {
                    lim.clock.set(ClockReading { polls_left: last.polls_left - 1, ..last });
                    at
                }
                _ => lim.read_clock(),
            }
        })
    }

    /// The instant this test runs at, read from the host.
    #[inline]
    fn read_fresh(&mut self) -> Instant {
        let lim = self.lim;
        *self.at.get_or_insert_with(|| lim.read_clock())
    }
}

impl Limits {
    /// Read the clock and keep the reading for the tests that follow.
    #[cold]
    fn read_clock(&self) -> Instant {
        let at = Instant::now();
        self.clock.set(ClockReading { at: Some(at), polls_left: CLOCK_POLLS - 1, work_at: self.work_clock.get() });
        at
    }
}
