//! The count fold of a level many of whose child counts leave `u128`: each
//! child's counts are copied to rows of one width, so that a pair reads two
//! rows at computed places.

use crate::diagram::TddLevel;
use crate::isa::prefetch_at;
use crate::limits::{Limits, OperationError, PollGate};
use crate::value::{add_product, push_limbs, CountRead, CountRef, CountVec, Limbs, COUNT_OVERFLOW, SCHOOLBOOK_LIMBS};
use crate::Engine;

use super::super::fold::Side;

/// The pairs ahead of the one summed whose rows are requested.
const AHEAD: usize = 8;

/// Counts in rows of `width` limbs.
struct Table {
    limbs: Vec<u64>,
    width: usize,
}

impl Table {
    /// `col`'s counts; `None` where one is wider than [`SCHOOLBOOK_LIMBS`],
    /// the rows would take twice the limbs `col` does, or `lim` refuses them.
    fn of(lim: &Limits, col: CountRef<'_>) -> Option<Table> {
        let (mut width, mut used) = (if col.all_u64() { 1 } else { 2 }, 2 * col.len());
        for b in col.bigs() {
            let n = b.iter_u64_digits().len();
            width = width.max(n);
            used += n;
        }
        if width > SCHOOLBOOK_LIMBS || col.len() * width > 2 * used {
            return None;
        }
        let mut limbs = Vec::new();
        // A limb more, as a fast count is pushed as two and cut to one.
        lim.reserve_exact(&mut limbs, col.len() * width + 1).ok()?;
        let mut bigs = col.bigs();
        for (i, &v) in col.fast_slice().iter().enumerate() {
            let big = if v == COUNT_OVERFLOW { bigs.next() } else { None };
            push_limbs(&mut limbs, big.map_or(CountRead::Fast(v), CountRead::Big));
            limbs.resize((i + 1) * width, 0);
        }
        Some(Table { limbs, width })
    }

    #[inline(always)]
    fn row(&self, i: u32) -> &[u64] {
        &self.limbs[i as usize * self.width..][..self.width]
    }
}

/// Fill `col` with the counts of `level`'s nodes; `false`, with nothing
/// stored, unless an eighth of a child's counts leave `u128` and both
/// children's fit a [`Table`].
pub(super) fn fill(
    eng: &Engine,
    level: &TddLevel,
    left: Side<'_, CountVec>,
    right: Side<'_, CountVec>,
    col: &mut CountVec,
    gate: &mut PollGate,
) -> Result<bool, OperationError> {
    let (lc, rc) = (left.col.as_count_ref(), right.col.as_count_ref());
    let many = |c: CountRef<'_>| c.bigs().len() * 8 > c.len();
    if left.view.is_marginal() || right.view.is_marginal() || !(many(lc) || many(rc)) {
        return Ok(false);
    }
    let lim = eng.limits();
    let Some(l) = Table::of(lim, lc) else { return Ok(false) };
    let r = Table::of(lim, rc);
    let done = r.as_ref().map(|r| sum_nodes(eng, level, &l, r, col, gate));
    lim.discard(l.limbs);
    r.into_iter().for_each(|r| lim.discard(r.limbs));
    done.transpose().map(|done| done.is_some())
}

/// Store each node's sum of products of the rows its pairs name.
fn sum_nodes(eng: &Engine, level: &TddLevel, l: &Table, r: &Table, col: &mut CountVec, gate: &mut PollGate) -> Result<(), OperationError> {
    let mut limbs = Limbs::default();
    level.try_for_each_node(0..level.slot_count(), |i, pairs| {
        gate.poll(1)?;
        limbs.sum.clear();
        limbs.sum.resize(l.width + r.width + 1, 0);
        for (j, p) in pairs.iter().enumerate() {
            if let Some(p) = pairs.get(j + AHEAD) {
                prefetch_at(&l.limbs, p.left.0 as usize * l.width);
                prefetch_at(&r.limbs, p.right.0 as usize * r.width);
            }
            add_product(&mut limbs.sum, l.row(p.left.0), r.row(p.right.0));
        }
        col.set(eng, i, limbs.total())
    })
}
