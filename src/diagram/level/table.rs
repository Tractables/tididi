//! Table levels: a count subtree over few live variables stored as one
//! vector of counts per slot.
//!
//! A table root is an internal own node `t` of a counted home with `a`
//! variable leaves under it (`a` read from the vtree, never stored). Slot
//! `i` holds the `2^a` counts `words[i << a .. (i + 1) << a]`, indexed by
//! the assignment `y` of those leaves in rank order, `x_0` the most
//! significant bit, so with children `l` and `r` the index is
//! `(index_l << a_r) | index_r`. The own nodes under `t` hold the table
//! state with no slots.

use rustc_hash::FxHashMap;

use crate::limits::{Limits, OperationError};
use crate::value::{Count, CountRead};

use super::{CountOverflow, LevelState, TddLevel, ValueBox};

/// The least word that names a value of the level's [`TableLane`].
pub(crate) const TABLE_WIDE: u64 = 1 << 63;

/// A table level's values.
#[derive(Clone, Debug, Default)]
pub(crate) struct TableState {
    /// `slots << a` words, slot-major.
    pub(crate) words: Vec<u64>,
    pub(crate) slots: u32,
    /// Values at or above [`TABLE_WIDE`], each held once, so equal words
    /// are equal values and vectors compare and hash by their words.
    pub(crate) wide: Option<TableLane>,
    pub(crate) retired: u32,
}

pub(crate) type TableBox = ValueBox<TableState>;

/// The values of a table level's wide words, `TABLE_WIDE + i` naming entry
/// `i`.
#[derive(Clone, Debug, Default)]
pub(crate) struct TableLane {
    values: Vec<Count>,
    index: FxHashMap<Count, u64>,
}

impl TableLane {
    pub(crate) fn value(&self, w: u64) -> CountRead<'_> {
        match &self.values[(w - TABLE_WIDE) as usize] {
            Count::Fast(x) => CountRead::Fast(*x),
            Count::Big(b) => CountRead::Big(b),
        }
    }

    /// The word naming `v`, a value at or above [`TABLE_WIDE`].
    pub(crate) fn word(&mut self, lim: &Limits, v: Count) -> Result<u64, OperationError> {
        if let Some(&w) = self.index.get(&v) {
            return Ok(w);
        }
        let w = TABLE_WIDE + self.values.len() as u64;
        lim.reserve(&mut self.values, 1)?;
        lim.reserve_map(&mut self.index, 1)?;
        self.values.push(v.clone());
        self.index.insert(v, w);
        Ok(w)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    /// The bytes a copy holds: each value twice, in the list and as a key
    /// of the index, and its word. A big value's digits are not counted.
    pub(crate) fn charged_bytes(&self) -> u64 {
        (self.values.len() * (2 * std::mem::size_of::<Count>() + std::mem::size_of::<u64>())) as u64
    }
}

/// The value of a table word.
#[inline]
pub(crate) fn table_value(w: u64, wide: Option<&TableLane>) -> Count {
    if w < TABLE_WIDE {
        return Count::Fast(u128::from(w));
    }
    match wide.expect("a wide table word without a lane").value(w) {
        CountRead::Fast(x) => Count::Fast(x),
        CountRead::Big(b) => Count::Big(b.clone()),
    }
}

/// The word for `v` in a level whose lane is `wide`.
pub(crate) fn table_word(lim: &Limits, wide: &mut Option<TableLane>, v: Count) -> Result<u64, OperationError> {
    match v {
        Count::Fast(x) if x < u128::from(TABLE_WIDE) => Ok(x as u64),
        v => wide.get_or_insert_with(TableLane::default).word(lim, v),
    }
}

/// `v` written into a count store's `(fast, big)` column at `slot`.
pub(crate) fn push_count(
    lim: &Limits,
    fast: &mut Vec<u128>,
    big: &mut Option<CountOverflow>,
    v: Count,
) -> Result<(), OperationError> {
    let slot = fast.len();
    lim.reserve(fast, 1)?;
    match v {
        Count::Fast(x) => fast.push(x),
        Count::Big(b) => {
            big.get_or_insert_with(CountOverflow::default).try_insert_within(lim, slot, b)?;
            fast.push(crate::value::COUNT_OVERFLOW);
        }
    }
    Ok(())
}

impl TddLevel {
    /// True on a table root and on the own nodes under it.
    #[inline]
    pub fn is_table(&self) -> bool {
        matches!(self.state, LevelState::Tables(_))
    }

    /// The level's table, if it is a table level.
    #[inline]
    pub(crate) fn table(&self) -> Option<&TableState> {
        match &self.state {
            LevelState::Tables(t) => Some(t),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn table_mut(&mut self) -> Option<&mut TableState> {
        match &mut self.state {
            LevelState::Tables(t) => Some(t),
            _ => None,
        }
    }

    /// Replace this level's structure with `table`.
    pub(crate) fn become_table(&mut self, table: TableState) {
        self.drop_structure();
        self.state = LevelState::Tables(ValueBox::new(table));
    }

    /// Append a node of `pairs`, sorted, each with its coefficient, the
    /// coefficients above 1 left in `owed` by arena slot for
    /// [`set_owed_counts`](Self::set_owed_counts), since a level with a
    /// count column takes no plain push. On a stored level.
    pub(crate) fn push_counted_node(
        &mut self,
        lim: &Limits,
        pairs: &[(crate::diagram::ChildPair, Count)],
        owed: &mut Vec<(usize, Count)>,
    ) -> Result<(), OperationError> {
        let plain: Vec<crate::diagram::ChildPair> = pairs.iter().map(|&(p, _)| p).collect();
        let ones = pairs.iter().all(|(_, c)| *c == Count::Fast(1));
        if let ([(p, c)], false) = (pairs, ones) {
            let (_, slot) = self.push_lone_ranged(lim, *p)?;
            return lim.try_push(owed, (slot, c.clone()));
        }
        let idx = self.push_node(lim, &plain)?;
        if ones {
            return Ok(());
        }
        let start = self.arena_range(self.node(idx.idx()).kind()).expect("a node of two pairs is in the arena").start;
        for (j, (_, c)) in pairs.iter().enumerate() {
            if *c != Count::Fast(1) {
                lim.try_push(owed, (start + j, c.clone()))?;
            }
        }
        Ok(())
    }

    /// Write the coefficients [`push_counted_node`](Self::push_counted_node)
    /// left owed.
    pub(crate) fn set_owed_counts(&mut self, lim: &Limits, owed: Vec<(usize, Count)>) -> Result<(), OperationError> {
        if owed.is_empty() {
            return Ok(());
        }
        let (_, column) = self.pairs.stored_counted_mut();
        for (slot, c) in owed {
            let w = column.word(lim, c)?;
            column.set(lim, slot, w)?;
        }
        Ok(())
    }

    /// Whether the level has no pairs to read: summed out, or a table level.
    #[inline]
    pub(crate) fn has_no_pairs(&self) -> bool {
        !matches!(self.state, LevelState::Structural(_))
    }
}
