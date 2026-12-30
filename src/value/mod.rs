//! Integer, weighted, and scaled-float value folds and their column storage.
//!
//! [`IntFold`], [`WeightFold`], and [`FloatFold`] share the bottom-up traversal through
//! [`ValueDomain::ensure`] and [`walk_bottom_up`]. Marginalization and
//! streaming apply use the same folds; finished columns belong to `TddLevel`,
//! `Weights`, or [`FloatCol`].
//!
//! Integer columns keep `u128` values in a dense array and exact larger values
//! in a sparse [`CountOverflow`] table. [`Count`], [`CountRead`] and [`CountVec`]
//! own the overflow encoding and promotion rule.

use crate::limits::{Charged, OperationError};
use crate::Engine;

use num_bigint::BigUint;

use crate::diagram::{ChildDecoder, ChildRef, CountOverflow, EncodedChildRef, NodeIdx, ValueRef};

/// The "u128 fold overflowed" sentinel. A fold total equal to this value is
/// ambiguous between a true count of `u128::MAX` and an overflow whose real
/// value lives in the side table; [`Count::from_u128`] resolves it.
pub(crate) const COUNT_OVERFLOW: u128 = u128::MAX;

/// The scalar result of one integer count fold: either it fit in a `u128`, or
/// it overflowed into an exact arbitrary-precision count.
///
/// Also the key a marginal store is deduped by, which is the same two cases
/// asking the same question of a value: does it fit the fast lane, or does it
/// live in the side table.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum Count {
    Fast(u128),
    Big(BigUint),
}

impl Count {
    /// Build a `Count` from a raw `u128` fold total, applying the one
    /// exact-max promotion rule: a total that lands exactly on
    /// [`COUNT_OVERFLOW`] (`u128::MAX`) is indistinguishable from the
    /// overflow sentinel itself, so it is promoted to `Big` even though it
    /// numerically fits in a `u128`. No fold site outside this constructor
    /// may re-derive the `v == COUNT_OVERFLOW` check.
    pub(crate) fn from_u128(v: u128) -> Count {
        if v == COUNT_OVERFLOW {
            Count::Big(BigUint::from(u128::MAX))
        } else {
            Count::Fast(v)
        }
    }
}

/// A borrowed read of one stored [`CountVec`] slot — the decoded counterpart
/// of [`Count`] (which owns its `Big` value; this borrows it).
#[derive(Clone, Copy, Debug)]
pub(crate) enum CountRead<'a> {
    Fast(u128),
    Big(&'a BigUint),
}

impl<'a> CountRead<'a> {
    /// Decode slot `i` of a `(fast, big)` column: a fast value equal to
    /// [`COUNT_OVERFLOW`] reads through to the big table, which holds an
    /// entry for every such slot. Every reader of a stored count's value
    /// decodes through here; the builder's check of that invariant and the
    /// passes that move raw words between stores compare against
    /// [`COUNT_OVERFLOW`] instead.
    pub(crate) fn from_slot(fast: &[u128], big: Option<&'a CountOverflow>, i: usize) -> Self {
        let raw = fast[i];
        if raw == COUNT_OVERFLOW {
            CountRead::Big(
                big.and_then(|b| b.get(i))
                    .expect("the overflow sentinel requires a big entry for the slot"),
            )
        } else {
            CountRead::Fast(raw)
        }
    }

    /// The owned value.
    #[inline]
    pub(crate) fn to_count(self) -> Count {
        match self {
            CountRead::Fast(c) => Count::Fast(c),
            CountRead::Big(b) => Count::Big(b.clone()),
        }
    }

    pub(crate) fn to_biguint(self) -> BigUint {
        match self {
            CountRead::Fast(c) => BigUint::from(c),
            CountRead::Big(b) => b.clone(),
        }
    }
}

/// The count column: a `width`-indexed sequence of [`Count`] values, stored as
/// a dense `u128` fast array plus a sparse, slot-keyed [`CountOverflow`] holding the
/// exact value of the slots that overflowed.
///
/// Invariants:
/// - `fast[i] == COUNT_OVERFLOW` ⇔ `big` holds an entry for slot `i`.
/// - The side table carries one entry per overflowing slot, never one per
///   slot, so a column with no overflow owns no side-table heap. See
///   [`CountOverflow`].
/// - `all_u64` is true only if every stored value fits in `u64`. It is
///   maintained incrementally and monotonically: a `Big` value or a `Fast`
///   value `> u64::MAX` clears it for good, even if that slot is later
///   overwritten with a small value.
///
/// Backing buffers reserve through the engine and return allocation refusals.
pub(crate) struct CountVec {
    fast: Vec<u128>,
    big: Option<CountOverflow>,
    all_u64: bool,
}

impl Default for CountVec {
    fn default() -> Self {
        Self { fast: Vec::new(), big: None, all_u64: true }
    }
}

impl Charged for CountVec {
    /// Reserved buffer bytes, excluding the numeric payloads owned by big integers.
    fn charged_bytes(&self) -> u64 {
        self.fast.charged_bytes() + self.big.as_ref().map_or(0, CountOverflow::buffer_bytes)
    }
}

impl CountVec {
    /// A fresh `width`-element column, all zeroed (0 fits `u64`, so
    /// `all_u64` starts `true`). Reserves exactly `width` before filling.
    pub(crate) fn try_with_width(eng: &Engine, width: usize) -> Result<Self, OperationError> {
        let mut column = Self::try_with_capacity(eng, width)?;
        column.fast.resize(width, 0u128);
        Ok(column)
    }

    /// An empty column with `cap` slots reserved exactly up front (the
    /// streaming output column pre-reserves `f_width.max(g_width)` and then grows
    /// fallibly via [`Self::push`]).
    ///
    /// Forced inline: sharing the constructor across the width and capacity
    /// paths cost 20% of the instructions it retired on a mid-size model-count
    /// fixture, and forcing it back inline recovered them.
    #[inline(always)]
    pub(crate) fn try_with_capacity(eng: &Engine, cap: usize) -> Result<Self, OperationError> {
        let mut fast: Vec<u128> = Vec::new();
        eng.limits().reserve_exact(&mut fast, cap)?;
        Ok(CountVec {
            fast,
            big: None,
            all_u64: true,
        })
    }

    /// A column of `fast` values, none of them the overflow sentinel.
    pub(crate) fn from_fast(fast: Vec<u128>) -> Self {
        debug_assert!(fast.iter().all(|&v| v != COUNT_OVERFLOW), "a fast column holds the overflow sentinel");
        let all_u64 = certify_all_u64(&fast);
        CountVec { fast, big: None, all_u64 }
    }

    /// A copy of this column, its buffers reserved through `eng`.
    pub(crate) fn try_clone_on(&self, eng: &Engine) -> Result<Self, OperationError> {
        let mut fast: Vec<u128> = Vec::new();
        eng.limits().reserve_exact(&mut fast, self.fast.len())?;
        fast.extend_from_slice(&self.fast);
        Ok(CountVec { fast, big: self.big.clone(), all_u64: self.all_u64 })
    }

    /// Borrow this column as a [`CountRef`], carrying the certificate rather
    /// than re-deriving it (a re-scan could disagree with the incrementally
    /// maintained flag on a column whose overflow slot was later overwritten).
    pub(crate) fn as_count_ref(&self) -> CountRef<'_> {
        CountRef {
            fast: &self.fast,
            big: self.big.as_ref(),
            all_u64: self.all_u64,
        }
    }

    /// Overwrite slot `i` (pre-sized fill; see [`Self::try_with_width`]).
    ///
    /// Inline, the side table's work out of line: a count fold sets every
    /// leaf slot on every pass, and the call cost a pinned counter 8% of its
    /// instructions.
    #[inline(always)]
    pub(crate) fn set(&mut self, eng: &Engine, i: usize, c: Count) -> Result<(), OperationError> {
        match c {
            Count::Fast(v) => {
                debug_assert!(
                    v != COUNT_OVERFLOW,
                    "Count::Fast carrying the overflow sentinel — Count::from_u128 should have promoted this to Big"
                );
                // A slot that stops overflowing must lose its side-table entry,
                // or the sentinel ⇔ entry invariant breaks; only a Big→Fast
                // transition touches the table.
                if std::mem::replace(&mut self.fast[i], v) == COUNT_OVERFLOW {
                    self.clear_big(i);
                }
                self.all_u64 &= v <= u64::MAX as u128;
                Ok(())
            }
            Count::Big(b) => self.set_big(eng, i, b),
        }
    }

    /// Overwrite the first `N` slots with values that fit `u64`.
    #[inline(always)]
    pub(crate) fn set_u64_prefix<const N: usize>(&mut self, values: [u64; N]) {
        if self.big.is_some() {
            self.clear_big_prefix(N);
        }
        for (slot, v) in self.fast[..N].iter_mut().zip(values) {
            *slot = u128::from(v);
        }
    }

    #[inline(never)]
    fn clear_big_prefix(&mut self, n: usize) {
        for i in 0..n {
            if self.fast[i] == COUNT_OVERFLOW {
                self.clear_big(i);
            }
        }
    }

    #[inline(never)]
    fn clear_big(&mut self, i: usize) {
        if let Some(big) = self.big.as_mut() {
            big.take(i);
        }
    }

    #[inline(never)]
    fn set_big(&mut self, eng: &Engine, i: usize, b: BigUint) -> Result<(), OperationError> {
        self.big
            .get_or_insert_with(CountOverflow::default)
            .try_insert(eng, i, b)?;
        self.fast[i] = COUNT_OVERFLOW;
        self.all_u64 = false;
        Ok(())
    }

    /// Fill the slots `range` with `fold(i)` while it gives a value that fits
    /// the fast lane, returning the first slot it did not fill (`range.end`
    /// when it filled them all). Fills nothing on a column with an overflow
    /// slot, whose side table a fast write would leave stale; the caller then
    /// stores each value with [`Self::set`].
    #[inline]
    pub(crate) fn fill_fast(&mut self, range: std::ops::Range<usize>, mut fold: impl FnMut(usize) -> Option<u128>) -> usize {
        if self.big.is_some() {
            return range.start;
        }
        let mut all_u64 = self.all_u64;
        let fast = &mut self.fast[range.clone()];
        let mut filled = range.end;
        for (slot, i) in fast.iter_mut().zip(range.clone()) {
            match fold(i) {
                Some(v) if v != COUNT_OVERFLOW => {
                    *slot = v;
                    all_u64 &= v <= u64::MAX as u128;
                }
                _ => {
                    filled = i;
                    break;
                }
            }
        }
        self.all_u64 = all_u64;
        filled
    }

    /// Append one value, growing by amortized doubling. A `Big` append records
    /// one side-table entry under the new slot's index; a `Fast` append leaves
    /// the side table untouched.
    pub(crate) fn push(&mut self, eng: &Engine, c: Count) -> Result<(), OperationError> {
        let fits_u64 = matches!(c, Count::Fast(v) if v <= u64::MAX as u128);
        append_count(eng, &mut self.fast, &mut self.big, c)?;
        self.all_u64 &= fits_u64;
        Ok(())
    }

    /// Decode slot `i`: a sentinel fast value reads through to the big table.
    pub(crate) fn get(&self, i: usize) -> CountRead<'_> {
        CountRead::from_slot(&self.fast, self.big.as_ref(), i)
    }

    pub(crate) fn len(&self) -> usize {
        self.fast.len()
    }

    /// Zero every slot, keeping the dense buffer; the side table goes, its
    /// charge returned.
    pub(crate) fn zero(&mut self, eng: &Engine) {
        if let Some(big) = self.big.take() {
            eng.limits().release_bytes(big.buffer_bytes());
        }
        self.fast.fill(0);
        self.all_u64 = true;
    }

    /// Storage-handoff escape hatch: unwrap into the raw `(fast, big)` pair at
    /// the `become_marginal` boundary. Both halves are exactly what `TddLevel`
    /// stores, so the handoff is a move — no re-shaping.
    pub(crate) fn into_parts(self) -> (Vec<u128>, Option<CountOverflow>) {
        (self.fast, self.big)
    }

    /// Merge equal values onto the first slot holding each, so that no two
    /// slots share one (invariant 10), and return where each slot's value
    /// went, `remap[old] = new` ([`slots::dedup_fresh_store`]). The
    /// certificate stays sound: the values kept are some of those it covered.
    pub(crate) fn dedup(&mut self) -> Vec<u32> {
        let (fast, big, remap) = slots::dedup_fresh_store(std::mem::take(&mut self.fast), self.big.take());
        self.fast = fast;
        self.big = big;
        remap
    }
}

/// Append one count, reserving both stores before committing its dense slot.
/// On refusal the existing values and length are unchanged; capacity may grow.
fn append_count(
    eng: &Engine,
    fast: &mut Vec<u128>,
    big: &mut Option<CountOverflow>,
    value: Count,
) -> Result<(), OperationError> {
    eng.limits().reserve(fast, 1)?;
    let raw = match value {
        Count::Fast(v) => {
            debug_assert!(v != COUNT_OVERFLOW, "Count::from_u128 must promote the overflow sentinel");
            v
        }
        Count::Big(value) => {
            big.get_or_insert_with(CountOverflow::default)
                .try_insert(eng, fast.len(), value)?;
            COUNT_OVERFLOW
        }
    };
    fast.push(raw);
    Ok(())
}

/// The `all_u64` certificate of a raw fast column: every stored value fits in
/// `u64`. A sentinel (`COUNT_OVERFLOW`) or any value `> u64::MAX` fails it, so
/// `all_u64 ⇒ no overflow slot present`.
#[inline]
fn certify_all_u64(fast: &[u128]) -> bool {
    fast.iter().all(|&c| c <= u64::MAX as u128)
}

/// Borrowed twin of [`CountVec`]: a read-only view over raw `(fast, big)`
/// arrays plus their certificate, with the same decode rules and no ownership.
///
/// Lets a fold read a column that lives elsewhere (a `TddLevel`'s
/// `marginal_counts` storage, or another `CountVec`) without copying it; the
/// apply-side streaming child columns are wide marginal stores a copy would
/// double.
#[derive(Clone, Copy)]
pub(crate) struct CountRef<'a> {
    fast: &'a [u128],
    big: Option<&'a CountOverflow>,
    all_u64: bool,
}

impl<'a> CountRef<'a> {
    /// View raw arrays that are not a `CountVec`: a level's marginal storage
    /// ([`TddLevel::count_column`](crate::diagram::TddLevel::count_column)),
    /// or the fixed leaf-label slots. Nothing is scanned, so the view carries
    /// no certificate and [`Self::all_u64`] is false until [`Self::certified`].
    #[inline]
    pub(crate) fn new(fast: &'a [u128], big: Option<&'a CountOverflow>) -> Self {
        CountRef { fast, big, all_u64: false }
    }

    /// This view with its `all_u64` certificate scanned
    /// ([`certify_all_u64`]), for a reader that takes the fast path when every
    /// value fits `u64`.
    #[inline]
    pub(crate) fn certified(self) -> Self {
        CountRef { all_u64: certify_all_u64(self.fast), ..self }
    }

    /// Raw view of the fast column (sentinels included) — for the
    /// monomorphized unchecked-read fold fast path (`value::domain::count::read_fast`).
    pub(crate) fn fast_slice(&self) -> &'a [u128] {
        self.fast
    }

    /// The counts past `u128`, in slot order.
    pub(crate) fn bigs(&self) -> impl ExactSizeIterator<Item = &'a BigUint> + use<'a> {
        self.big.map_or(&[][..], CountOverflow::entries).iter().map(|(_, v)| v)
    }

    /// Read a stored value, borrowing its exact count when the fast slot overflowed.
    #[inline]
    pub(crate) fn get(&self, i: usize) -> CountRead<'a> {
        CountRead::from_slot(self.fast, self.big, i)
    }

    /// Read the value a parent's child reference `r` names in this column:
    /// an inline count carried in the reference itself, or the slot or node
    /// index `view` decodes it to.
    #[inline]
    pub(crate) fn read(&self, view: ChildDecoder, r: EncodedChildRef) -> CountRead<'a> {
        match view.child(r) {
            ChildRef::Value(ValueRef::Inline(c)) => CountRead::Fast(c as u128),
            ChildRef::Node(NodeIdx(i)) | ChildRef::Value(ValueRef::Slot(i)) => self.get(i as usize),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.fast.len()
    }

    pub(crate) fn all_u64(&self) -> bool {
        self.all_u64
    }
}

mod domain;
pub(crate) mod float_col;
mod fold;
mod limbs;
pub(crate) mod slots;
mod stream_cache;

pub(crate) use fold::*;
pub(crate) use limbs::{add_product, push_limbs, Limbs, SCHOOLBOOK_LIMBS};
pub use fold::Retention;
pub(crate) use domain::{plain_floats, CheckedProducts, Factors, FoldInput, PlainProducts, StreamChild, ValueDomain};
pub(crate) use stream_cache::{StreamCache, StreamKind};
pub(crate) use float_col::{FloatCol, FloatSlice};


#[cfg(test)]
mod tests;
