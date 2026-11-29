//! The coefficient of each arena pair on a count level.
//!
//! A node of a level with a summed-out level under it denotes
//! `Σ c·⟦left⟧·⟦right⟧` over its pairs. Where a side is a value reference,
//! `c` is that value; between two nodes it is the pair's entry here.

use num_bigint::BigUint;
use rustc_hash::FxHashMap;

use super::count_overflow::CountOverflow;
use crate::limits::{Limits, OperationError};
use crate::value::{Count, CountRead};

/// How many copies of a pair a node denotes, read by
/// [`TddLevel::node_pairs`](super::TddLevel::node_pairs).
#[derive(Clone, Copy, Debug)]
pub struct Coefficient<'a>(pub(super) CountRead<'a>);

impl Coefficient<'_> {
    /// The value, or `None` past `u128`.
    #[inline]
    pub fn to_u128(self) -> Option<u128> {
        match self.0 {
            CountRead::Fast(k) => Some(k),
            CountRead::Big(k) => u128::try_from(k).ok(),
        }
    }

    /// The value.
    pub fn to_biguint(self) -> BigUint {
        self.0.to_biguint()
    }
}

/// A node-node pair's coefficient as a column word: the value itself below
/// [`WIDE`], otherwise [`WIDE`] plus the index of the value in its column's
/// [`WideLane`]. Its width is the inline width.
pub(crate) type PairCount = u32;

/// The least word that names a slot of the wide lane.
pub(crate) const WIDE: PairCount = 1 << (PairCount::BITS - 1);

/// The coefficients of a chunk no pair gives one above 1.
static ONES: [PairCount; COUNT_CHUNK] = [1; COUNT_CHUNK];

/// Why a loop over words stopped. A loop runs with `LANE` false where no
/// word it reads is wide, and on [`Stop::Wide`] is resumed or rerun with
/// `LANE` true.
pub(crate) enum Stop {
    /// A sum or product would be wide.
    Wide,
    Err(OperationError),
}

impl From<OperationError> for Stop {
    fn from(e: OperationError) -> Self {
        Stop::Err(e)
    }
}

impl Stop {
    /// The error of a loop run with `LANE` true, which never stops at a
    /// wide word.
    pub(crate) fn into_err(self) -> OperationError {
        match self {
            Stop::Err(e) => e,
            Stop::Wide => unreachable!("a loop with a lane stopped at a wide word"),
        }
    }
}

/// The column of a level without one.
static NO_COLUMN: CountColumn = CountColumn { chunks: Vec::new(), wide: None };

/// The values of a column's words at or above [`WIDE`], in the encoding of
/// a count-marginal level's store. Each value is held once, so two words of
/// one column are equal exactly when their values are, and the readers that
/// compare or hash words read them as values. A slot no word names any more
/// stays until its column is dropped.
#[derive(Clone, Debug, Default)]
pub(crate) struct WideLane {
    /// `u128::MAX` marks a value whose exact form `big` holds.
    fast: Vec<u128>,
    big: Option<CountOverflow>,
    index: FxHashMap<Count, PairCount>,
}

impl WideLane {
    fn value(&self, w: PairCount) -> CountRead<'_> {
        CountRead::from_slot(&self.fast, self.big.as_ref(), (w - WIDE) as usize)
    }

    fn word(&mut self, lim: &Limits, v: Count) -> Result<PairCount, OperationError> {
        if let Some(&w) = self.index.get(&v) {
            return Ok(w);
        }
        let slot = self.fast.len();
        let w = PairCount::try_from(slot).ok().filter(|&s| s < WIDE).ok_or(OperationError::OverBudget)? | WIDE;
        lim.reserve(&mut self.fast, 1)?;
        lim.reserve_map(&mut self.index, 1)?;
        match &v {
            Count::Fast(x) => self.fast.push(*x),
            Count::Big(b) => {
                self.big.get_or_insert_with(CountOverflow::default).try_insert_within(lim, slot, b.clone())?;
                self.fast.push(crate::value::COUNT_OVERFLOW);
            }
        }
        self.index.insert(v, w);
        Ok(w)
    }

    fn bytes(&self) -> u64 {
        (self.fast.capacity() * std::mem::size_of::<u128>()
            + self.index.capacity() * (std::mem::size_of::<(Count, PairCount)>() + 1)) as u64
            + self.big.as_ref().map_or(0, CountOverflow::buffer_bytes)
    }
}

/// `a + b`, or `a · b` where `mul`, of two read values.
fn combined(a: &CountRead<'_>, b: &CountRead<'_>, mul: bool) -> Count {
    if let (&CountRead::Fast(x), &CountRead::Fast(y)) = (a, b)
        && let Some(v) = if mul { x.checked_mul(y) } else { x.checked_add(y) }
    {
        return Count::from_u128(v);
    }
    let (x, y) = (a.to_biguint(), b.to_biguint());
    count_of(if mul { x * y } else { x + y })
}

/// `v` in the form [`Count`] stores it.
pub(crate) fn count_of(v: BigUint) -> Count {
    match u128::try_from(&v) {
        Ok(x) => Count::from_u128(x),
        Err(_) => Count::Big(v),
    }
}

/// [`CountColumn::run_mut`]'s view of a range of slots.
pub(crate) enum RunMut<'a> {
    /// Every slot of the range has coefficient 1, in no chunk.
    Ones,
    /// The coefficients of the range, within one chunk.
    Counts(&'a mut [PairCount]),
    /// The range crosses a chunk's end.
    Straddles,
}

/// [`CountColumn::slide_run`]'s view of the coefficients of `len` slots
/// read from `start` and written from `cursor`.
pub(crate) enum SlideRun<'a> {
    /// Every slot read and written has coefficient 1, in no chunk, and
    /// keeps it.
    Ones,
    /// The slots written, from `cursor`, in a chunk; those read have
    /// coefficient 1.
    FillOnes(&'a mut [PairCount]),
    /// The slots from `cursor` to `start + len`, within one chunk.
    Same(&'a mut [PairCount]),
    /// The slots read, then the slots written, in two chunks.
    Apart(&'a [PairCount], &'a mut [PairCount]),
    /// The slots read or those written cross a chunk's end.
    Straddles,
}

/// Arena slots per chunk of the column. The unit tests take chunks of 8
/// slots, so that their small levels cross chunk ends.
pub(crate) const COUNT_CHUNK: usize = if cfg!(test) { 8 } else { 1 << 12 };

/// The coefficients of a level's arena slots, a chunk of [`COUNT_CHUNK`]
/// slots at a time. A slot of an absent chunk, or past the chunks, has
/// coefficient 1; so does every slot past the arena's length, so that a
/// pair pushed onto the arena has coefficient 1 until it is set. Where
/// `wide` is `None`, no word is at or above [`WIDE`].
#[derive(Clone, Debug, Default)]
pub(crate) struct CountColumn {
    chunks: Vec<Option<Box<[PairCount]>>>,
    wide: Option<Box<WideLane>>,
}

impl PartialEq for CountColumn {
    /// Equal where each slot has the same value, wide or not.
    fn eq(&self, other: &Self) -> bool {
        let len = self.chunks.len().max(other.chunks.len()) * COUNT_CHUNK;
        (0..len).all(|s| {
            let (a, b) = (self.get(s), other.get(s));
            if (a | b) < WIDE { a == b } else { self.value(a).to_biguint() == other.value(b).to_biguint() }
        })
    }
}

impl Eq for CountColumn {}

impl CountColumn {
    /// The column of a level without one: every slot 1.
    pub(crate) fn none() -> &'static CountColumn {
        &NO_COLUMN
    }

    /// Whether some word may name the wide lane.
    #[inline]
    pub(crate) fn has_wide(&self) -> bool {
        self.wide.is_some()
    }

    /// The value of word `w` of this column.
    #[inline]
    pub(crate) fn value(&self, w: PairCount) -> CountRead<'_> {
        if w < WIDE {
            return CountRead::Fast(u128::from(w));
        }
        self.wide_value(w)
    }

    #[cold]
    #[inline(never)]
    fn wide_value(&self, w: PairCount) -> CountRead<'_> {
        self.wide.as_ref().expect("a wide word has a lane").value(w)
    }

    /// The word of this column for value `v`, at least 1.
    #[inline]
    pub(crate) fn word(&mut self, lim: &Limits, v: Count) -> Result<PairCount, OperationError> {
        match v {
            Count::Fast(x) if x < u128::from(WIDE) => Ok(x as PairCount),
            v => self.wide_word(lim, v),
        }
    }

    #[cold]
    #[inline(never)]
    fn wide_word(&mut self, lim: &Limits, v: Count) -> Result<PairCount, OperationError> {
        if self.wide.is_none() {
            lim.charge_bytes(std::mem::size_of::<WideLane>() as u64)?;
        }
        self.wide.get_or_insert_with(Default::default).word(lim, v)
    }

    /// Word `w` of `src` as a word of this column.
    #[inline]
    pub(crate) fn import(&mut self, lim: &Limits, w: PairCount, src: &CountColumn) -> Result<PairCount, OperationError> {
        if w < WIDE {
            return Ok(w);
        }
        self.word(lim, src.value(w).to_count())
    }

    /// The word for the sum of words `a` and `b`.
    #[inline]
    pub(crate) fn sum(&mut self, lim: &Limits, a: PairCount, b: PairCount) -> Result<PairCount, OperationError> {
        if (a | b) < WIDE && a + b < WIDE {
            return Ok(a + b);
        }
        self.wide_sum(lim, a, b)
    }

    #[cold]
    #[inline(never)]
    fn wide_sum(&mut self, lim: &Limits, a: PairCount, b: PairCount) -> Result<PairCount, OperationError> {
        let v = combined(&self.value(a), &self.value(b), false);
        self.word(lim, v)
    }

    /// The word of this column for the product of word `a` of column `ca`
    /// and word `b` of column `cb`.
    #[inline]
    pub(crate) fn product(
        &mut self,
        lim: &Limits,
        (a, ca): (PairCount, &CountColumn),
        (b, cb): (PairCount, &CountColumn),
    ) -> Result<PairCount, OperationError> {
        if (a | b) < WIDE && u64::from(a) * u64::from(b) < u64::from(WIDE) {
            return Ok(a * b);
        }
        self.wide_product(lim, (a, ca), (b, cb))
    }

    #[cold]
    #[inline(never)]
    fn wide_product(
        &mut self,
        lim: &Limits,
        (a, ca): (PairCount, &CountColumn),
        (b, cb): (PairCount, &CountColumn),
    ) -> Result<PairCount, OperationError> {
        let v = combined(&ca.value(a), &cb.value(b), true);
        self.word(lim, v)
    }

    /// [`sum`](Self::sum) where `LANE`; otherwise the sum of two inline
    /// words, or [`Stop::Wide`] where it would be wide, and no lane is
    /// touched.
    #[inline(always)]
    pub(crate) fn sum_as<const LANE: bool>(&mut self, lim: &Limits, a: PairCount, b: PairCount) -> Result<PairCount, Stop> {
        if LANE {
            return self.sum(lim, a, b).map_err(Stop::Err);
        }
        debug_assert!((a | b) < WIDE, "a wide word in a loop without a lane");
        Some(a + b).filter(|&s| s < WIDE).ok_or(Stop::Wide)
    }

    /// [`product`](Self::product) where `LANE`; otherwise as
    /// [`sum_as`](Self::sum_as).
    #[inline(always)]
    pub(crate) fn product_as<const LANE: bool>(
        &mut self,
        lim: &Limits,
        (a, ca): (PairCount, &CountColumn),
        (b, cb): (PairCount, &CountColumn),
    ) -> Result<PairCount, Stop> {
        if LANE {
            return self.product(lim, (a, ca), (b, cb)).map_err(Stop::Err);
        }
        a.checked_mul(b).filter(|&p| p < WIDE).ok_or(Stop::Wide)
    }

    /// The value of word `w` as a `u64`, `None` past it.
    #[inline]
    pub(crate) fn value_u64(&self, w: PairCount) -> Option<u64> {
        if w < WIDE {
            return Some(u64::from(w));
        }
        match self.wide_value(w) {
            CountRead::Fast(v) => u64::try_from(v).ok(),
            CountRead::Big(_) => None,
        }
    }

    /// The value of word `w` as a number of copies of its pair.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::WideCoefficient)` for a wide word: that many
    /// copies is past any arena.
    #[inline]
    pub(crate) fn copies(w: PairCount) -> Result<usize, OperationError> {
        if w < WIDE { Ok(w as usize) } else { Err(OperationError::WideCoefficient) }
    }

    /// The coefficient of arena slot `slot`.
    #[inline]
    pub(crate) fn get(&self, slot: usize) -> PairCount {
        match self.chunks.get(slot / COUNT_CHUNK) {
            Some(Some(chunk)) => chunk[slot % COUNT_CHUNK],
            _ => 1,
        }
    }

    /// Set slot `slot`'s coefficient, allocating its chunk where `c` is not
    /// 1, charged to `lim`.
    pub(crate) fn set(&mut self, lim: &Limits, slot: usize, c: PairCount) -> Result<(), OperationError> {
        self.put(Some(lim), slot, c)
    }

    #[inline]
    fn put(&mut self, lim: Option<&Limits>, slot: usize, c: PairCount) -> Result<(), OperationError> {
        debug_assert!(c >= 1, "a stored pair has a coefficient of at least 1");
        debug_assert!(c < WIDE || self.has_wide(), "a wide word in a column without a lane");
        let at = slot / COUNT_CHUNK;
        if let Some(Some(chunk)) = self.chunks.get_mut(at) {
            chunk[slot % COUNT_CHUNK] = c;
            return Ok(());
        }
        if c == 1 {
            return Ok(());
        }
        self.chunk_made(lim, at)?[slot % COUNT_CHUNK] = c;
        Ok(())
    }

    /// Chunk `at`, allocated, all 1, where it is absent, charged to `lim`
    /// where given.
    #[cold]
    fn chunk_made(&mut self, lim: Option<&Limits>, at: usize) -> Result<&mut [PairCount], OperationError> {
        if at >= self.chunks.len() {
            self.chunks.try_reserve(at + 1 - self.chunks.len()).map_err(|_| OperationError::OverBudget)?;
            self.chunks.resize_with(at + 1, || None);
        }
        let chunk = match &mut self.chunks[at] {
            Some(chunk) => chunk,
            slot_chunk => {
                if let Some(lim) = lim {
                    lim.charge_bytes((COUNT_CHUNK * std::mem::size_of::<PairCount>()) as u64)?;
                }
                let mut v = Vec::new();
                v.try_reserve_exact(COUNT_CHUNK).map_err(|_| OperationError::OverBudget)?;
                v.resize(COUNT_CHUNK, 1);
                slot_chunk.insert(v.into_boxed_slice())
            }
        };
        Ok(chunk)
    }

    /// The coefficients of `slots` less one each, at most `u64::MAX`.
    pub(crate) fn excess(&self, slots: std::ops::Range<usize>) -> u64 {
        if self.has_wide() {
            return slots.map(|s| self.value_u64(self.get(s)).map_or(u64::MAX, |k| k - 1)).fold(0, u64::saturating_add);
        }
        let mut sum = 0;
        let mut at = slots.start;
        while at < slots.end {
            let chunk = at / COUNT_CHUNK;
            let end = slots.end.min((chunk + 1) * COUNT_CHUNK);
            match self.chunks.get(chunk) {
                Some(Some(c)) => sum += c[at % COUNT_CHUNK..at % COUNT_CHUNK + (end - at)].iter().map(|&k| u64::from(k - 1)).sum::<u64>(),
                Some(None) => {}
                None => break,
            }
            at = end;
        }
        sum
    }

    /// Set the coefficients of the slots from `start` to `cs`, a chunk at a
    /// time, allocating only the chunks given one above 1.
    pub(crate) fn set_run(&mut self, lim: &Limits, start: usize, cs: &[PairCount]) -> Result<(), OperationError> {
        debug_assert!(self.has_wide() || cs.iter().all(|&c| c < WIDE), "a wide word in a column without a lane");
        let mut done = 0;
        while done < cs.len() {
            let slot = start + done;
            let (at, from) = (slot / COUNT_CHUNK, slot % COUNT_CHUNK);
            let run = &cs[done..cs.len().min(done + COUNT_CHUNK - from)];
            done += run.len();
            match self.chunks.get_mut(at) {
                Some(Some(chunk)) => chunk[from..from + run.len()].copy_from_slice(run),
                _ => {
                    let Some(k) = run.iter().position(|&c| c != 1) else { continue };
                    self.put(Some(lim), slot + k, run[k])?;
                    let chunk = self.chunks[at].as_mut().expect("a chunk given a coefficient above 1 is allocated");
                    chunk[from..from + run.len()].copy_from_slice(run);
                }
            }
        }
        Ok(())
    }

    /// Push onto `out` the coefficient of slot `start + j` for each `j` of
    /// `places`, which ascend.
    #[inline]
    pub(crate) fn extend_at(&self, start: usize, mut places: &[u32], out: &mut Vec<PairCount>) {
        debug_assert!(places.is_sorted(), "places out of order");
        while let Some(&j) = places.first() {
            let at = (start + j as usize) / COUNT_CHUNK;
            let base = at * COUNT_CHUNK;
            let cut = places.partition_point(|&j| start + (j as usize) < base + COUNT_CHUNK);
            let (piece, rest) = places.split_at(cut);
            match self.chunks.get(at) {
                Some(Some(chunk)) => out.extend(piece.iter().map(|&j| chunk[start + j as usize - base])),
                _ => out.extend(piece.iter().map(|_| 1)),
            }
            places = rest;
        }
    }

    /// The coefficients of the `n` slots from `start`: a chunk's slice where
    /// they lie in one, else copied into `buf`.
    #[inline]
    pub(crate) fn run_of<'a>(&'a self, start: usize, n: usize, buf: &'a mut Vec<PairCount>) -> &'a [PairCount] {
        let (at, from) = (start / COUNT_CHUNK, start % COUNT_CHUNK);
        if from + n <= COUNT_CHUNK {
            return match self.chunks.get(at) {
                Some(Some(chunk)) => &chunk[from..from + n],
                _ => &ONES[..n],
            };
        }
        self.run_across(start, n, buf)
    }

    #[cold]
    fn run_across<'a>(&self, start: usize, n: usize, buf: &'a mut Vec<PairCount>) -> &'a [PairCount] {
        buf.clear();
        let mut slot = start;
        while slot < start + n {
            let (at, from) = (slot / COUNT_CHUNK, slot % COUNT_CHUNK);
            let to = COUNT_CHUNK.min(from + start + n - slot);
            match self.chunks.get(at) {
                Some(Some(chunk)) => buf.extend_from_slice(&chunk[from..to]),
                _ => buf.resize(buf.len() + (to - from), 1),
            }
            slot += to - from;
        }
        buf
    }

    /// The number of slots of `range` with a coefficient above 1.
    pub(crate) fn above_one(&self, range: std::ops::Range<usize>) -> usize {
        let (mut n, mut slot) = (0, range.start);
        while slot < range.end {
            let (at, from) = (slot / COUNT_CHUNK, slot % COUNT_CHUNK);
            let to = COUNT_CHUNK.min(from + range.end - slot);
            if let Some(Some(chunk)) = self.chunks.get(at) {
                n += chunk[from..to].iter().filter(|&&c| c != 1).count();
            }
            slot += to - from;
        }
        n
    }

    /// Whether every slot has coefficient 1.
    pub(crate) fn is_trivial(&self) -> bool {
        self.chunks.iter().all(Option::is_none)
    }

    /// Give every slot from `len` on coefficient 1, dropping the chunks
    /// wholly past it: what a truncation of the arena to `len` leaves.
    pub(crate) fn reset_from(&mut self, len: usize) {
        let keep = len.div_ceil(COUNT_CHUNK);
        self.chunks.truncate(keep);
        if let Some(Some(chunk)) = self.chunks.get_mut(len / COUNT_CHUNK) {
            chunk[len % COUNT_CHUNK..].fill(1);
        }
    }

    /// Call `f(slot, cs)` over `slots` in pieces that each lie within one
    /// chunk, `cs` the coefficients of the piece's slots from `slot`, up to
    /// the first `Err`, which it returns.
    #[inline(always)]
    pub(crate) fn try_for_each_run<E>(
        &self,
        slots: std::ops::Range<usize>,
        mut f: impl FnMut(usize, &[PairCount]) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut at = slots.start;
        while at < slots.end {
            let (chunk, from) = (at / COUNT_CHUNK, at % COUNT_CHUNK);
            let n = (slots.end - at).min(COUNT_CHUNK - from);
            match self.chunks.get(chunk) {
                Some(Some(c)) => f(at, &c[from..from + n])?,
                _ => f(at, &ONES[..n])?,
            }
            at += n;
        }
        Ok(())
    }

    /// Give the slots from `dst`, all of coefficient 1, the coefficients of
    /// `src`'s `slots`, a chunk's piece at a time.
    pub(crate) fn copy_from(
        &mut self,
        lim: &Limits,
        dst: usize,
        src: &CountColumn,
        slots: std::ops::Range<usize>,
    ) -> Result<(), OperationError> {
        let mut at = slots.start;
        while at < slots.end {
            let (chunk, from) = (at / COUNT_CHUNK, at % COUNT_CHUNK);
            let n = (slots.end - at).min(COUNT_CHUNK - from);
            match src.chunks.get(chunk) {
                Some(Some(c)) if src.has_wide() => self.set_imported(lim, dst + (at - slots.start), &c[from..from + n], src)?,
                Some(Some(c)) => self.set_run(lim, dst + (at - slots.start), &c[from..from + n])?,
                Some(None) => {}
                None => break,
            }
            at += n;
        }
        Ok(())
    }

    /// [`set_run`](Self::set_run) of words of `src`.
    #[cold]
    #[inline(never)]
    fn set_imported(&mut self, lim: &Limits, start: usize, cs: &[PairCount], src: &CountColumn) -> Result<(), OperationError> {
        for (j, &w) in cs.iter().enumerate() {
            let w = self.import(lim, w, src)?;
            self.put(Some(lim), start + j, w)?;
        }
        Ok(())
    }

    /// The coefficients of `slots` to change in place.
    #[inline]
    pub(crate) fn run_mut(&mut self, slots: std::ops::Range<usize>) -> RunMut<'_> {
        let (chunk, from) = (slots.start / COUNT_CHUNK, slots.start % COUNT_CHUNK);
        if slots.is_empty() || (slots.end - 1) / COUNT_CHUNK != chunk {
            return RunMut::Straddles;
        }
        match self.chunks.get_mut(chunk) {
            Some(Some(c)) => RunMut::Counts(&mut c[from..from + slots.len()]),
            _ => RunMut::Ones,
        }
    }

    /// The coefficients a slide of `len` slots from `start` down to `cursor`
    /// reads and writes; a chunk is made for the destination only where
    /// the source has a coefficient above 1.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when that chunk is refused.
    #[inline]
    pub(crate) fn slide_run(&mut self, lim: &Limits, start: usize, cursor: usize, len: usize) -> Result<SlideRun<'_>, OperationError> {
        debug_assert!(cursor <= start && len > 0);
        let (sc, dc) = (start / COUNT_CHUNK, cursor / COUNT_CHUNK);
        if (start + len - 1) / COUNT_CHUNK != sc || (cursor + len - 1) / COUNT_CHUNK != dc {
            return Ok(SlideRun::Straddles);
        }
        let (so, d_o) = (start % COUNT_CHUNK, cursor % COUNT_CHUNK);
        if sc == dc {
            return Ok(match self.chunks.get_mut(sc) {
                Some(Some(c)) => SlideRun::Same(&mut c[d_o..so + len]),
                _ => SlideRun::Ones,
            });
        }
        if !matches!(self.chunks.get(sc), Some(Some(c)) if c[so..so + len].iter().any(|&k| k != 1)) {
            return Ok(match self.chunks.get_mut(dc) {
                Some(Some(c)) => SlideRun::FillOnes(&mut c[d_o..d_o + len]),
                _ => SlideRun::Ones,
            });
        }
        self.chunk_made(Some(lim), dc)?;
        let (lo, hi) = self.chunks.split_at_mut(sc);
        let src = &hi[0].as_ref().expect("a chunk with a coefficient above 1 is present")[so..so + len];
        let dst = &mut lo[dc].as_mut().expect("made above")[d_o..d_o + len];
        Ok(SlideRun::Apart(src, dst))
    }

    /// Move the coefficients of slots `src` to the slots from `dst`, as
    /// [`slice::copy_within`] moves the pairs, a chunk's piece at a time.
    /// Not charged: a sweep that moves pairs frees at least the slots it
    /// fills.
    pub(crate) fn copy_within(&mut self, src: std::ops::Range<usize>, dst: usize) -> Result<(), OperationError> {
        let n = src.len();
        if dst > src.start {
            for i in (0..n).rev() {
                self.put(None, dst + i, self.get(src.start + i))?;
            }
            return Ok(());
        }
        let mut i = 0;
        while i < n {
            let (s, d) = (src.start + i, dst + i);
            let len = (n - i).min(COUNT_CHUNK - s % COUNT_CHUNK).min(COUNT_CHUNK - d % COUNT_CHUNK);
            let (sc, dc) = (s / COUNT_CHUNK, d / COUNT_CHUNK);
            let (so, d_o) = (s % COUNT_CHUNK, d % COUNT_CHUNK);
            let has = |c: usize| matches!(self.chunks.get(c), Some(Some(_)));
            match (has(sc), has(dc)) {
                (false, false) => {}
                (false, true) => self.chunks[dc].as_mut().expect("present")[d_o..d_o + len].fill(1),
                (true, _) if sc == dc => self.chunks[sc].as_mut().expect("present").copy_within(so..so + len, d_o),
                (true, dst_has) => {
                    let from = &self.chunks[sc].as_ref().expect("present")[so..so + len];
                    if dst_has || from.iter().any(|&c| c != 1) {
                        self.chunk_made(None, dc)?;
                        // `dst` below `src`: the destination chunk precedes.
                        let (lo, hi) = self.chunks.split_at_mut(sc);
                        let from = &hi[0].as_ref().expect("present")[so..so + len];
                        lo[dc].as_mut().expect("present")[d_o..d_o + len].copy_from_slice(from);
                    }
                }
            }
            i += len;
        }
        Ok(())
    }

    /// The bytes the chunks hold.
    pub(crate) fn bytes(&self) -> u64 {
        let held = self.chunks.iter().filter(|c| c.is_some()).count();
        (held * COUNT_CHUNK * std::mem::size_of::<PairCount>()
            + self.chunks.capacity() * std::mem::size_of::<Option<Box<[PairCount]>>>()) as u64
            + self.wide.as_ref().map_or(0, |w| std::mem::size_of::<WideLane>() as u64 + w.bytes())
    }
}

#[cfg(debug_assertions)]
thread_local! {
    static STRUCTURAL_READS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While held, the pair readers that drop coefficients may read a level
/// that has some, in a debug build too: for a caller that puts the
/// coefficients on what it built from those pairs itself.
pub(crate) struct StructuralReads {
    #[cfg(debug_assertions)]
    was: bool,
}

impl StructuralReads {
    pub(crate) fn begin() -> Self {
        StructuralReads {
            #[cfg(debug_assertions)]
            was: STRUCTURAL_READS.with(|on| on.replace(true)),
        }
    }
}

impl Drop for StructuralReads {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        STRUCTURAL_READS.with(|on| on.set(self.was));
    }
}

/// Whether a [`StructuralReads`] is held; read only by debug assertions.
#[inline]
pub(crate) fn structural_reads() -> bool {
    #[cfg(debug_assertions)]
    return STRUCTURAL_READS.with(std::cell::Cell::get);
    #[cfg(not(debug_assertions))]
    true
}

/// Pairs [`collect_pairs`] compares each against those kept before it; a
/// longer list goes through a hash table.
const SCANNED_PAIRS: usize = 16;

/// How many pairs ahead a long list's table slot is asked of the cache.
const AHEAD: usize = 16;

/// The log of a long list's table size: four to eight slots a pair. At two
/// to four, a probe meets an occupied slot often enough (a mispredicted
/// branch and a read of the pair the slot names) to cost more than the
/// larger table's cache misses.
fn table_bits(n: usize) -> u32 {
    (4 * n).next_power_of_two().trailing_zeros()
}

#[inline(always)]
fn table_slot(p: crate::diagram::ChildPair, bits: u32) -> usize {
    (p.key().wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits)) as usize
}

/// Whether `pairs` holds one pair twice. `table` is scratch for a long
/// list.
pub(crate) fn repeats_a_pair(lim: &Limits, pairs: &[crate::diagram::ChildPair], table: &mut Vec<u32>) -> Result<bool, OperationError> {
    let n = pairs.len();
    if n <= SCANNED_PAIRS {
        return Ok((1..n).any(|j| pairs[..j].contains(&pairs[j])));
    }
    let bits = table_bits(n);
    let mask = (1usize << bits) - 1;
    table.clear();
    lim.try_resize(table, mask + 1, u32::MAX)?;
    for (j, p) in pairs.iter().enumerate() {
        if let Some(&ahead) = pairs.get(j + AHEAD) {
            crate::isa::prefetch_at(table, table_slot(ahead, bits));
        }
        let mut h = table_slot(*p, bits);
        loop {
            let at = table[h];
            if at == u32::MAX {
                table[h] = j as u32;
                break;
            }
            if pairs[at as usize] == *p {
                return Ok(true);
            }
            h = (h + 1) & mask;
        }
    }
    Ok(false)
}

/// Sum the coefficients of equal pairs into the first of them, in place,
/// the pairs kept in the order they first come; the words are `column`'s.
/// `table` is scratch for a long list.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when the table or a slot of the wide
/// lane is refused.
pub(crate) fn collect_pairs(
    lim: &Limits,
    pairs: &mut Vec<(crate::diagram::ChildPair, PairCount)>,
    table: &mut Vec<u32>,
    column: &mut CountColumn,
) -> Result<(), OperationError> {
    let n = pairs.len();
    if n > SCANNED_PAIRS {
        table.clear();
        lim.try_resize(table, 1 << table_bits(n), u32::MAX)?;
    }
    let mut at = (0, 0);
    if column.has_wide() {
        return collect_wide(lim, pairs, table, column, at);
    }
    match collect_from::<false>(lim, pairs, table, column, &mut at) {
        Err(Stop::Wide) => collect_wide(lim, pairs, table, column, at),
        done => done.map_err(Stop::into_err),
    }
}

#[cold]
#[inline(never)]
fn collect_wide(
    lim: &Limits,
    pairs: &mut Vec<(crate::diagram::ChildPair, PairCount)>,
    table: &mut [u32],
    column: &mut CountColumn,
    mut at: (usize, usize),
) -> Result<(), OperationError> {
    collect_from::<true>(lim, pairs, table, column, &mut at).map_err(Stop::into_err)
}

/// [`collect_pairs`] from pair `at.0` on, `at.1` pairs kept so far, a
/// list longer than [`SCANNED_PAIRS`] through `table`; `at` is left at the
/// pair it stopped at.
#[inline(always)]
fn collect_from<const LANE: bool>(
    lim: &Limits,
    pairs: &mut Vec<(crate::diagram::ChildPair, PairCount)>,
    table: &mut [u32],
    column: &mut CountColumn,
    at: &mut (usize, usize),
) -> Result<(), Stop> {
    let n = pairs.len();
    let (j0, mut k) = *at;
    if n <= SCANNED_PAIRS {
        for j in j0..n {
            let (p, c) = pairs[j];
            match pairs[..k].iter().position(|&(q, _)| q == p) {
                Some(i) => match column.sum_as::<LANE>(lim, pairs[i].1, c) {
                    Ok(s) => pairs[i].1 = s,
                    Err(stop) => {
                        *at = (j, k);
                        return Err(stop);
                    }
                },
                None => {
                    pairs[k] = (p, c);
                    k += 1;
                }
            }
        }
    } else {
        let (mask, bits) = (table.len() - 1, table.len().trailing_zeros());
        for j in j0..n {
            if let Some(&(ahead, _)) = pairs.get(j + AHEAD) {
                crate::isa::prefetch_at(table, table_slot(ahead, bits));
            }
            let (p, c) = pairs[j];
            let mut h = table_slot(p, bits);
            loop {
                let i = table[h] as usize;
                if i == u32::MAX as usize {
                    table[h] = k as u32;
                    pairs[k] = (p, c);
                    k += 1;
                    break;
                }
                if pairs[i].0 == p {
                    match column.sum_as::<LANE>(lim, pairs[i].1, c) {
                        Ok(s) => pairs[i].1 = s,
                        Err(stop) => {
                            *at = (j, k);
                            return Err(stop);
                        }
                    }
                    break;
                }
                h = (h + 1) & mask;
            }
        }
    }
    pairs.truncate(k);
    Ok(())
}

impl super::TddLevel {
    /// The pairs this level denotes: its live pairs, with a pair of
    /// coefficient `k` counted `k` times, as the level holds them
    /// once every coefficient is written as copies. Equal to the live pairs
    /// on a level without a count column.
    pub fn pair_copies(&self) -> usize {
        self.live_pairs() + self.copies_beyond_pairs()
    }

    /// The coefficients of the live pairs less one each, saturating.
    pub(crate) fn copies_beyond_pairs(&self) -> usize {
        let Some(column) = self.pairs.counts() else { return 0 };
        let mut sum = 0u64;
        for node in self.nodes.stored() {
            if let Some(slots) = self.arena_range(node.kind()) {
                sum = sum.saturating_add(column.excess(slots));
            }
        }
        usize::try_from(sum).unwrap_or(usize::MAX)
    }

    /// Calls `f(i, pairs, cs)` with every node `i` of this stored level, in
    /// node order, its pairs and their coefficients, up to the first `Err`,
    /// which it returns. A node whose pairs cross the end of a chunk of the
    /// column comes in a call per chunk.
    #[inline(always)]
    pub(crate) fn try_for_each_counted_node<E>(
        &self,
        mut f: impl FnMut(usize, &[crate::diagram::ChildPair], &[PairCount]) -> Result<(), E>,
    ) -> Result<(), E> {
        let stored = self.stored_counted().expect("a counted level is stored");
        let arena = self.pairs.stored().expect("a counted level is stored");
        let column = self.pairs.counts().unwrap_or(&NO_COLUMN);
        for (i, node) in stored.nodes().iter().enumerate() {
            match self.arena_range(node.kind()) {
                None => f(i, stored.of(node), &ONES[..1])?,
                Some(r) => column.try_for_each_run(r, |at, cs| f(i, &arena[at..at + cs.len()], cs))?,
            }
        }
        Ok(())
    }

    /// [`try_for_each_counted_node`](Self::try_for_each_counted_node) with
    /// an `f` that cannot fail.
    #[inline(always)]
    pub(crate) fn for_each_counted_node(&self, mut f: impl FnMut(usize, &[crate::diagram::ChildPair], &[PairCount])) {
        let _: Result<(), std::convert::Infallible> = self.try_for_each_counted_node(|i, pairs, cs| {
            f(i, pairs, cs);
            Ok(())
        });
    }

    /// Calls `f(i, pairs, at)` with every node `i` of this stored level, in
    /// node order, its stored pairs and the arena slot of the first as
    /// [`stored_counted_of`](Self::stored_counted_of) gives them, up to the
    /// first `Err`, which it returns.
    #[inline(always)]
    pub(crate) fn try_for_each_stored_node<E>(
        &self,
        mut f: impl FnMut(usize, &[crate::diagram::ChildPair], Option<usize>) -> Result<(), E>,
    ) -> Result<(), E> {
        let stored = self.stored_counted().expect("a counted level is stored");
        let arena = self.pairs.stored().expect("a counted level is stored");
        for (i, node) in stored.nodes().iter().enumerate() {
            match self.arena_range(node.kind()) {
                None => f(i, stored.of(node), None)?,
                Some(r) => {
                    let at = r.start;
                    f(i, &arena[r], Some(at))?;
                }
            }
        }
        Ok(())
    }

    /// Node `i`'s stored pairs, whatever coefficients they have, and the
    /// arena slot of the first where they lie in the arena; `None` for a
    /// node the level's description implies.
    #[inline]
    pub(crate) fn stored_counted_of(&self, i: usize) -> Option<(&[crate::diagram::ChildPair], Option<usize>)> {
        let node = self.nodes.stored().get(i)?;
        match self.arena_range(node.kind()) {
            None => Some((crate::diagram::inline_pair(node), None)),
            Some(range) => {
                let start = range.start;
                self.pairs.slots(range).map(|pairs| (pairs, Some(start)))
            }
        }
    }

    /// The value of word `w` of this level's column.
    #[inline]
    pub(crate) fn coef(&self, w: PairCount) -> CountRead<'_> {
        self.pairs.counts().unwrap_or(&NO_COLUMN).value(w)
    }

    /// [`coef`](Self::coef) as a `u64`, `None` past it.
    #[inline]
    pub(crate) fn coef_u64(&self, w: PairCount) -> Option<u64> {
        self.pairs.counts().unwrap_or(&NO_COLUMN).value_u64(w)
    }

    /// The arena slot, pair and coefficient of each pair whose coefficient
    /// is above 1, in arena order within a node.
    pub(crate) fn counted_slots(&self) -> impl Iterator<Item = (usize, crate::diagram::ChildPair, CountRead<'_>)> + '_ {
        (0..self.nodes().len()).flat_map(move |i| {
            let start = self.arena_range(self.node(i).kind()).map_or(0, |r| r.start);
            self.counted_pairs_of_idx(i)
                .enumerate()
                .filter(|&(_, (_, c))| c > 1)
                .map(move |(j, (p, c))| (start + j, p, self.coef(c)))
        })
    }

    /// Write each `(slot, raw)` of `scaled` on `side` of the pair at that
    /// arena slot and drop the count column: `scaled` names every pair of
    /// coefficient above 1, each now naming a value that carries it. A lone
    /// pair in the ranged form goes inline, the form a level without a
    /// column gives it.
    pub(crate) fn settle_counted_side(&mut self, side: crate::diagram::ChildSide, scaled: &[(usize, u32)]) {
        use crate::diagram::primitives::{EncodedNode, NodeKind};
        let (arena, _) = self.pairs.stored_counted_mut();
        for &(slot, raw) in scaled {
            match side {
                crate::diagram::ChildSide::Left => arena[slot].left.0 = raw,
                crate::diagram::ChildSide::Right => arena[slot].right.0 = raw,
            }
        }
        self.pairs.drop_counts();
        let mut dead = 0;
        for i in 0..self.nodes().len() {
            if let NodeKind::MultiRanged(r) = self.node(i).kind()
                && self.ranges[r as usize].len == 1
            {
                let pair = self.pairs.stored().expect("a counted level is stored")[self.ranges[r as usize].start as usize];
                self.nodes.stored_mut()[i] = EncodedNode::inline(pair);
                dead += 1;
            }
        }
        self.note_dead_pairs(dead);
    }

    /// A stored level of `n` nodes, node `i` the pairs and coefficients
    /// `node(i, buf, column)` leaves in `buf`, words of `column`, the new
    /// level's column, with `like`'s value-reference sides: how a pass that
    /// moves or merges a counted level's pairs writes it.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when an allocation is refused, or
    /// what `node` returns.
    pub(crate) fn build_counted(
        lim: &Limits,
        like: &super::TddLevel,
        n: usize,
        mut node: impl FnMut(usize, &mut Vec<(crate::diagram::ChildPair, PairCount)>, &mut CountColumn) -> Result<(), OperationError>,
    ) -> Result<super::TddLevel, OperationError> {
        let mut out = super::TddLevel::new();
        out.value_ref_sides = like.value_ref_sides;
        let (mut buf, mut pairs, mut set) = (Vec::new(), Vec::new(), Vec::new());
        let mut column = CountColumn::default();
        for i in 0..n {
            buf.clear();
            node(i, &mut buf, &mut column)?;
            if let [(p, c)] = buf[..]
                && c > 1
            {
                let (_, slot) = out.push_lone_ranged(lim, p)?;
                lim.try_push(&mut set, (slot, c))?;
                continue;
            }
            pairs.clear();
            lim.reserve(&mut pairs, buf.len())?;
            pairs.extend(buf.iter().map(|&(p, _)| p));
            let idx = out.push_node(lim, &pairs)?;
            if buf.iter().any(|&(_, c)| c > 1) {
                let range = out.arena_range(out.node(idx.idx()).kind()).expect("a node of two pairs or more is in the arena");
                for (j, &(_, c)) in buf.iter().enumerate() {
                    if c > 1 {
                        lim.try_push(&mut set, (range.start + j, c))?;
                    }
                }
            }
        }
        if !set.is_empty() {
            let (_, counts) = out.pairs.stored_counted_mut();
            *counts = column;
            for (slot, c) in set {
                counts.set(lim, slot, c)?;
            }
        }
        Ok(out)
    }

    /// Collect the repeated pairs of each stored node into one pair whose
    /// coefficient is the sum of theirs: pair fusion keyed by both
    /// references. A node left with
    /// one pair of coefficient above 1 takes the ranged form, the only one
    /// that holds a single pair in the arena. Returns the number of nodes
    /// rewritten.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when an allocation is refused; the
    /// node being rewritten is then left mid-rewrite, so the diagram must be
    /// discarded.
    pub(crate) fn collect_pair_counts(&mut self, lim: &Limits) -> Result<usize, OperationError> {
        Ok(self.collect_pair_counts_where(lim, false)?.unwrap_or(0))
    }

    /// [`collect_pair_counts`](Self::collect_pair_counts), declined (`None`,
    /// the level left as it is) on a level without a column whose nodes that
    /// repeat a pair, at least one, hold under nine tenths of its pairs, or
    /// whose collection would remove under a fifth of its pairs: there the
    /// counted readers cost more than the pairs collected save.
    pub(crate) fn collect_dense_pair_counts(&mut self, lim: &Limits) -> Result<Option<usize>, OperationError> {
        self.collect_pair_counts_where(lim, true)
    }

    fn collect_pair_counts_where(&mut self, lim: &Limits, dense_only: bool) -> Result<Option<usize>, OperationError> {
        if self.implicit().is_some() || self.is_marginal() {
            return Ok(Some(0));
        }
        // Nearly every node repeats no pair: they are found on the pair
        // slices, and only those that do read with their coefficients.
        let (mut repeating, mut table): (Vec<usize>, Vec<u32>) = (Vec::new(), Vec::new());
        let (mut in_repeating, mut all) = (0usize, 0usize);
        self.try_for_each_node_ignoring_counts(0..self.nodes().len(), |i, pairs| {
            all += pairs.len();
            if pairs.len() >= 2 && repeats_a_pair(lim, pairs, &mut table)? {
                in_repeating += pairs.len();
                lim.try_push(&mut repeating, i)?;
            }
            Ok::<(), OperationError>(())
        })?;
        // Nine tenths: measured on model counts, between 0.8 and 0.95 the
        // result moves by a tenth of a percent, at 0.99 levels that pay are
        // declined.
        if dense_only && !repeating.is_empty() && self.pairs.counts().is_none() && 10 * in_repeating < 9 * all {
            return Ok(None);
        }
        // A level that would start its column is also declined where the
        // collection removes under a fifth of its pairs. Its nodes are
        // collected into `held` until that much is removed, then rewritten.
        // A level that repeats no pair is recorded fused, not declined.
        let mut to_remove = if dense_only && !repeating.is_empty() && self.pairs.counts().is_none() { all.div_ceil(5) } else { 0 };
        let mut held: Vec<(crate::diagram::ChildPair, PairCount)> = Vec::new();
        let mut held_ends: Vec<usize> = Vec::new();
        let mut buf: Vec<(crate::diagram::ChildPair, PairCount)> = Vec::new();
        for (k, &i) in repeating.iter().enumerate() {
            let len = self.arena_range(self.node(i).kind()).expect("a node of two pairs is in the arena").len();
            buf.clear();
            lim.reserve_exact(&mut buf, len)?;
            buf.extend(self.counted_pairs_of_idx(i));
            let mut ones = CountColumn::default();
            let column = self.pairs.stored_with_counts_mut().1.unwrap_or(&mut ones);
            collect_pairs(lim, &mut buf, &mut table, column)?;
            debug_assert!(!ones.has_wide(), "sums of coefficients 1 stay inline");
            if to_remove == 0 {
                self.rewrite_counted_node(lim, i, &buf)?;
                continue;
            }
            lim.reserve(&mut held, buf.len())?;
            held.extend_from_slice(&buf);
            lim.try_push(&mut held_ends, held.len())?;
            to_remove = to_remove.saturating_sub(len - buf.len());
            if to_remove == 0 {
                let mut start = 0;
                for (&j, &end) in repeating[..=k].iter().zip(&held_ends) {
                    self.rewrite_counted_node(lim, j, &held[start..end])?;
                    start = end;
                }
                held = Vec::new();
            }
        }
        if to_remove > 0 {
            return Ok(None);
        }
        if !repeating.is_empty() {
            self.forget_held_pairs();
        }
        self.pairs.drop_trivial_counts();
        Ok(Some(repeating.len()))
    }

    /// Shrink node `i`, whose pairs lie in `range`, to its first `k`, which
    /// are written there with their coefficients; a lone pair of
    /// coefficient above 1 keeps its slot, in the ranged form of length 1.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when the range table's growth is
    /// refused; the node is then as long as before.
    pub(crate) fn shrink_counted_node(
        &mut self,
        lim: &Limits,
        i: usize,
        range: std::ops::Range<usize>,
        k: usize,
    ) -> Result<(), OperationError> {
        use crate::diagram::primitives::NodeKind;
        debug_assert!(k < range.len());
        let lone = k == 1 && self.pairs.counts().is_some_and(|c| c.get(range.start) > 1);
        if !lone {
            let dead = self.reencode_shrunk(i, range.start, range.len(), k);
            self.note_dead_pairs(dead);
            return Ok(());
        }
        match self.node(i).kind() {
            NodeKind::MultiRanged(r) => self.ranges[r as usize].len = 1,
            _ => self.nodes.stored_mut()[i] = self.ranged_one(lim, range.start)?,
        }
        self.note_dead_pairs(range.len() - 1);
        Ok(())
    }

    /// The nodes of one pair kept in the arena for their coefficient
    /// ([`ranged_one`](Self::ranged_one)).
    pub(crate) fn ranged_ones(&self) -> u64 {
        use crate::diagram::primitives::NodeKind;
        if self.ranges.is_empty() {
            return 0;
        }
        let ones = self.nodes.stored().iter().filter(|node| matches!(node.kind(), NodeKind::MultiRanged(r) if self.ranges[r as usize].len == 1));
        ones.count() as u64
    }

    /// The node of the one pair at arena slot `slot`, kept in the arena so
    /// that the slot can hold its coefficient: a range of length 1, which a
    /// node's own encoding cannot express.
    pub(crate) fn ranged_one(&mut self, lim: &Limits, slot: usize) -> Result<crate::diagram::primitives::EncodedNode, OperationError> {
        use crate::diagram::primitives::{EncodedNode, PairRange};
        let r = self.ranges.len();
        if self.ranges.len() == self.ranges.capacity() {
            self.ranges.grow(lim, 1)?;
        }
        self.ranges.push(PairRange { start: slot as u64, len: 1 });
        Ok(EncodedNode::multi_ranged(r as u32))
    }

    /// Give stored node `i` the pairs `pairs` with their coefficients, at
    /// most as many as it holds; an inline node given one pair of
    /// coefficient above 1 moves it to the arena's end, ranged, length 1.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when an allocation is refused; the
    /// node may then be left mid-rewrite, so the level must be discarded.
    pub(crate) fn rewrite_counted_node(
        &mut self,
        lim: &Limits,
        i: usize,
        pairs: &[(crate::diagram::ChildPair, PairCount)],
    ) -> Result<(), OperationError> {
        let k = pairs.len();
        let Some(range) = self.arena_range(self.node(i).kind()) else {
            debug_assert_eq!(k, 1, "an inline node holds one pair");
            let (p, c) = pairs[0];
            if c > 1 {
                let slot = self.pairs.len();
                let (stored, counts) = self.pairs.stored_counted_mut();
                lim.reserve(stored, 1)?;
                stored.push(p);
                counts.set(lim, slot, c)?;
                self.nodes.stored_mut()[i] = self.ranged_one(lim, slot)?;
            }
            return Ok(());
        };
        debug_assert!((1..=range.len()).contains(&k), "node {i} rewritten with {k} of its {} pairs", range.len());
        let (stored, counts) = self.pairs.stored_counted_mut();
        for (slot, &(p, _)) in stored[range.start..range.start + k].iter_mut().zip(pairs) {
            *slot = p;
        }
        match counts.run_mut(range.start..range.start + k) {
            RunMut::Counts(cs) => {
                for (slot, &(_, c)) in cs.iter_mut().zip(pairs) {
                    *slot = c;
                }
            }
            RunMut::Ones if pairs.iter().all(|&(_, c)| c == 1) => {}
            _ => {
                for (j, &(_, c)) in pairs.iter().enumerate() {
                    counts.set(lim, range.start + j, c)?;
                }
            }
        }
        if k < range.len() {
            self.shrink_counted_node(lim, i, range, k)?;
        }
        Ok(())
    }

    /// Take each coefficient above 1 into its pair's `side`, which `fold`
    /// rewrites given the side and the coefficient's value, and drop the
    /// column.
    ///
    /// # Errors
    ///
    /// What `fold` returns; the level is then left mid-rewrite and must be
    /// discarded.
    pub(crate) fn fold_pair_counts(
        &mut self,
        side: crate::diagram::ChildSide,
        mut fold: impl FnMut(crate::diagram::EncodedChildRef, CountRead<'_>) -> Result<crate::diagram::EncodedChildRef, OperationError>,
    ) -> Result<(), OperationError> {
        use crate::diagram::primitives::EncodedNode;
        use crate::diagram::ChildSide;
        if self.pairs.counts().is_none() {
            return Ok(());
        }
        for i in 0..self.nodes().len() {
            let Some(range) = self.arena_range(self.node(i).kind()) else { continue };
            let (stored, counts) = self.pairs.stored_counted_mut();
            for s in range.clone() {
                let k = counts.get(s);
                if k > 1 {
                    let p = &mut stored[s];
                    match side {
                        ChildSide::Left => p.left = fold(p.left, counts.value(k))?,
                        ChildSide::Right => p.right = fold(p.right, counts.value(k))?,
                    }
                }
            }
            // A lone pair is in the arena only for its coefficient.
            if range.len() == 1 {
                let p = stored[range.start];
                self.nodes.stored_mut()[i] = EncodedNode::inline(p);
                self.note_dead_pairs(1);
            }
        }
        self.pairs.drop_counts();
        self.forget_held_pairs();
        Ok(())
    }

    /// Write each pair of coefficient `c` as `c` copies, and drop the
    /// column: the form an operation that does not read coefficients takes.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when an allocation is refused, and
    /// `Err(OperationError::WideCoefficient)` for a coefficient at or above
    /// [`WIDE`] (2^31 copies); the level is then unchanged.
    pub(crate) fn expand_pair_counts(&mut self, lim: &Limits) -> Result<(), OperationError> {
        if self.pairs.counts().is_none() {
            return Ok(());
        }
        *self = self.expanded(lim)?;
        Ok(())
    }

    /// The level with each pair of coefficient `c` written as `c` copies,
    /// stored and without a column, built beside this one.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when an allocation is refused, and
    /// `Err(OperationError::WideCoefficient)` for a coefficient at or above
    /// [`WIDE`] (2^31 copies).
    pub(crate) fn expanded(&self, lim: &Limits) -> Result<Self, OperationError> {
        #[cfg(test)]
        crate::reduce::tests::count_column::note_expanded();
        let mut out = super::TddLevel::new();
        out.value_ref_sides = self.value_ref_sides;
        let mut buf = Vec::new();
        for i in 0..self.nodes().len() {
            buf.clear();
            for (p, c) in self.counted_pairs_of_idx(i) {
                let c = CountColumn::copies(c)?;
                lim.reserve(&mut buf, c)?;
                buf.extend(std::iter::repeat_n(p, c));
            }
            out.push_node(lim, &buf)?;
        }
        Ok(out)
    }
}


impl crate::diagram::Tdd {
    /// Whether any level holds a count column.
    pub(crate) fn has_pair_counts(&self) -> bool {
        self.vtree().counted() && self.levels.iter().any(|l| l.pair_counts_column().is_some())
    }

    /// [`expand_pair_counts`](super::TddLevel::expand_pair_counts) at every
    /// level, at the entry of an operation that reads no coefficients.
    pub(crate) fn expand_pair_counts(&mut self, lim: &Limits) -> Result<(), OperationError> {
        if self.has_tables() {
            crate::diagram::tdd::tables::expand_tables_in(lim, self)?;
        }
        if !self.has_pair_counts() {
            return Ok(());
        }
        for t in 0..self.levels.len() {
            self.expand_level_counts(lim, crate::vtree::VtreeIdx(t as u32))?;
        }
        self.close_marked_levels();
        Ok(())
    }

    /// `f` with every coefficient written as copies, cloned only where it
    /// has some: the entry of an operation that reads none.
    pub(crate) fn uncounted<'a>(lim: &Limits, f: std::borrow::Cow<'a, Self>) -> Result<std::borrow::Cow<'a, Self>, OperationError> {
        if !f.has_pair_counts() && !f.has_tables() {
            return Ok(f);
        }
        let mut f = f.into_owned();
        f.expand_pair_counts(lim)?;
        Ok(std::borrow::Cow::Owned(f))
    }

    /// Level `t`'s coefficients taken out, for a pass at `t` that does not
    /// read them: folded into the values of a marginal child where the
    /// diagram is unweighted and `t` is structural ([`fold_into_values`]),
    /// written as copies ([`expand_pair_counts`](super::TddLevel::expand_pair_counts))
    /// otherwise. A coefficient that sums a subtree is never that many
    /// pairs, so copies can exhaust memory where the fold writes one value.
    /// Its record of no repeated pair is dropped.
    ///
    /// # Errors
    ///
    /// `Err(OperationError::OverBudget)` when an allocation is refused, and
    /// `Err(OperationError::WideCoefficient)` for copies of a coefficient at
    /// or above [`WIDE`]; the diagram is then unchanged.
    pub(crate) fn expand_level_counts(&mut self, lim: &Limits, t: crate::vtree::VtreeIdx) -> Result<(), OperationError> {
        if self.levels[t.idx()].pair_counts_column().is_none() {
            return Ok(());
        }
        let Some(child) = self.value_child(t) else {
            return self.write_level_copies(lim, t);
        };
        self.fold_level_counts(lim, t, child)?;
        self.levels.mark_changed(t);
        self.dirty.forget_fused(t.0);
        Ok(())
    }

    /// The pairs [`expand_level_counts`](Self::expand_level_counts) at every
    /// level would add as copies, saturating.
    pub(crate) fn copies_to_write(&self) -> usize {
        let levels = self.vtree.internal_bottomup_slice().iter().filter(|&&t| self.value_child(t).is_none());
        levels.fold(0usize, |sum, &t| sum.saturating_add(self.levels[t.idx()].copies_beyond_pairs()))
    }

    /// Level `t`'s coefficients written as copies
    /// ([`expand_pair_counts`](super::TddLevel::expand_pair_counts)), where
    /// it has a column. Its record of no repeated pair is dropped.
    ///
    /// # Errors
    ///
    /// As [`expand_pair_counts`](super::TddLevel::expand_pair_counts); the
    /// diagram is then unchanged.
    pub(crate) fn write_level_copies(&mut self, lim: &Limits, t: crate::vtree::VtreeIdx) -> Result<(), OperationError> {
        if self.levels[t.idx()].pair_counts_column().is_some() {
            self.levels[t.idx()].expand_pair_counts(lim)?;
            self.levels.mark_changed(t);
            self.dirty.forget_fused(t.0);
        }
        Ok(())
    }

    /// The marginal child of structural level `t` of an unweighted diagram,
    /// whose count values can take `t`'s coefficients, and its side.
    fn value_child(&self, t: crate::vtree::VtreeIdx) -> Option<(usize, crate::diagram::ChildSide)> {
        use crate::diagram::ChildSide;
        if self.weight_table().is_some() || self.levels[t.idx()].is_marginal() {
            return None;
        }
        let (l, r) = self.vtree.children(t);
        let counts = |c: crate::vtree::VtreeIdx| self.levels[c.idx()].is_marginal() && self.levels[c.idx()].count_column().is_some();
        match (counts(l), counts(r)) {
            (true, _) => Some((l.idx(), ChildSide::Left)),
            (false, true) => Some((r.idx(), ChildSide::Right)),
            (false, false) => None,
        }
    }

    /// [`fold_into_values`] at `t` with its marginal child `child`, on
    /// copies of both levels kept until it is done, so a refusal leaves the
    /// diagram as it was.
    #[cold]
    fn fold_level_counts(&mut self, lim: &Limits, t: crate::vtree::VtreeIdx, child: (usize, crate::diagram::ChildSide)) -> Result<(), OperationError> {
        let mut saved = [super::TddLevel::new(), super::TddLevel::new()];
        for (copy, u) in saved.iter_mut().zip([t.idx(), child.0]) {
            self.levels[u].try_clone_over(lim, 0, 0, copy)?;
        }
        if let Err(e) = fold_into_values(lim, &mut self.levels[..], t.idx(), child) {
            let [lt, lc] = saved;
            self.levels[t.idx()] = lt;
            self.levels[child.0] = lc;
            return Err(e);
        }
        self.levels.mark_changed(crate::vtree::VtreeIdx(child.0 as u32));
        Ok(())
    }

    /// The count levels, bottom up: the structural levels with a summed-out
    /// level under them and no summed-out child, where pair fusion keyed by
    /// the structural side does not reach. A table level holds no pairs and
    /// is never one, so absorption and the collection of repeated pairs
    /// leave tables alone.
    pub(crate) fn count_levels(&self, lim: &Limits) -> Result<Vec<crate::vtree::VtreeIdx>, OperationError> {
        let n = self.vtree.num_nodes().min(self.levels.len());
        let mut below = Vec::new();
        lim.try_resize(&mut below, n, false)?;
        let mut out = Vec::new();
        for &t in self.vtree.internal_bottomup_slice() {
            let (l, r) = self.vtree.children(t);
            let marginal = |c: crate::vtree::VtreeIdx| self.levels[c.idx()].is_marginal();
            below[t.idx()] = marginal(t) || marginal(l) || marginal(r) || below[l.idx()] || below[r.idx()];
            let level = &self.levels[t.idx()];
            if marginal(t) || marginal(l) || marginal(r) || level.is_table() || level.any_value_ref_side() || !(below[l.idx()] || below[r.idx()]) {
                continue;
            }
            lim.try_push(&mut out, t)?;
        }
        Ok(out)
    }

    /// Collect repeated pairs at the count levels without a record, each
    /// collected or declined ([`TddLevel::collect_dense_pair_counts`]) and
    /// recorded so (`Dirty::is_fused`, which no other pass reads at a count
    /// level, as it has no summed-out child, or `Dirty::is_declined`): an
    /// edit that can repeat a pair pushes its level, which drops the record.
    pub(crate) fn collect_unrecorded_pair_counts(&mut self, eng: &crate::Engine) -> Result<usize, OperationError> {
        let lim = eng.limits();
        let mut rewritten = 0;
        for t in self.count_levels(lim)? {
            if self.dirty.is_fused(t.0) {
                debug_assert_eq!(
                    self.levels[t.idx()].clone().collect_pair_counts(lim).ok(),
                    Some(0),
                    "count level {} recorded without a repeated pair holds one",
                    t.0
                );
                continue;
            }
            if self.dirty.is_declined(t.0) {
                debug_assert!(
                    matches!(self.levels[t.idx()].clone().collect_dense_pair_counts(lim), Ok(None | Some(0))),
                    "count level {} recorded declined would be collected",
                    t.0
                );
                continue;
            }
            #[cfg(test)]
            crate::reduce::tests::count_column::note_scanned();
            match self.levels[t.idx()].collect_dense_pair_counts(lim)? {
                None => self.dirty.set_declined(eng, t.0),
                Some(k) => {
                    if k > 0 {
                        self.levels.mark_changed(t);
                        rewritten += k;
                    }
                    self.dirty.set_fused(eng, t.0);
                }
            }
        }
        Ok(rewritten)
    }
}

/// Take the coefficients of level `t`, whose child `c` on `side` is
/// marginal, into the values that side names: the pair (l, v; k) becomes
/// (l, k·v; 1), the value written inline where it fits and appended to
/// `c`'s store otherwise, and the level keeps no column.
///
/// # Errors
///
/// `Err(OperationError::OverBudget)` when an allocation is refused; the
/// level is then left mid-rewrite and must be discarded.
pub(crate) fn fold_into_values(
    lim: &Limits,
    levels: &mut [super::TddLevel],
    t: usize,
    (c, side): (usize, crate::diagram::ChildSide),
) -> Result<(), OperationError> {
    use crate::diagram::{ChildDecoder, EncodedChildRef};
    use crate::value::slots::SlotValues;
    use crate::value::IntFold;
    if levels[t].pair_counts_column().is_none() {
        return Ok(());
    }
    debug_assert!(levels[c].count_column().is_some(), "level {c} holds no counts");
    let (lo, hi) = levels.split_at_mut(t.max(c));
    let (level, child) = if t > c { (&mut hi[0], &mut lo[c]) } else { (&mut lo[t], &mut hi[0]) };
    level.fold_pair_counts(side, |r, k| {
        let values = child.count_column().expect("a marginal child of an unweighted conjunction holds counts");
        let v = match (values.read(ChildDecoder::marginal(), r), k) {
            (CountRead::Fast(v), CountRead::Fast(k)) => {
                v.checked_mul(k).map_or_else(|| Count::Big(BigUint::from(v) * k), Count::from_u128)
            }
            (v, k) => count_of(v.to_biguint() * k.to_biguint()),
        };
        let raw = match IntFold::inline_ref(&v) {
            Some(raw) => raw,
            None => {
                let (fast, big) = child.marginal_store_mut().expect("a marginal child holds a store");
                let slot = lim.next_slot(fast.len())?;
                super::push_count(lim, fast, big, v)?;
                slot
            }
        };
        Ok(EncodedChildRef::from_raw(raw))
    })
}
