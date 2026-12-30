//! Exact sums of products in 64-bit limbs, least significant first.

use num_bigint::BigUint;

use super::{Count, CountRead};

/// The limb count from which a product is left to `BigUint`, whose
/// multiplication is subquadratic there.
pub(crate) const SCHOOLBOOK_LIMBS: usize = 32;

/// A sum of products, its buffers kept from one sum to the next.
#[derive(Default)]
pub(crate) struct Limbs {
    pub(crate) sum: Vec<u64>,
    a: Vec<u64>,
    b: Vec<u64>,
    digits: Vec<u32>,
}

/// Append the limbs of `x`, those of a fast count both.
#[inline]
pub(crate) fn push_limbs(out: &mut Vec<u64>, x: CountRead<'_>) {
    match x {
        CountRead::Fast(c) => out.extend([c as u64, (c >> 64) as u64]),
        CountRead::Big(b) => out.extend(b.iter_u64_digits()),
    }
}

/// Add `a × b` to `sum`, which has a limb more than the total needs.
#[inline(always)]
pub(crate) fn add_product(sum: &mut [u64], a: &[u64], b: &[u64]) {
    let (a, b) = if a.len() < b.len() { (b, a) } else { (a, b) };
    for (j, &y) in b.iter().enumerate() {
        if y == 0 {
            continue;
        }
        let (low, high) = sum[j..].split_at_mut(a.len());
        let mut carry = 0;
        for (s, &x) in low.iter_mut().zip(a) {
            let t = u128::from(x) * u128::from(y) + u128::from(*s) + u128::from(carry);
            *s = t as u64;
            carry = (t >> 64) as u64;
        }
        for s in high {
            let (t, over) = s.overflowing_add(carry);
            *s = t;
            carry = over.into();
            if !over {
                break;
            }
        }
    }
}

impl Limbs {
    /// Add `x × y`, making the room it needs.
    pub(crate) fn mul_add(&mut self, x: CountRead<'_>, y: CountRead<'_>) {
        self.a.clear();
        self.b.clear();
        push_limbs(&mut self.a, x);
        push_limbs(&mut self.b, y);
        if let (CountRead::Big(x), CountRead::Big(y)) = (x, y)
            && self.a.len().min(self.b.len()) >= SCHOOLBOOK_LIMBS
        {
            self.a.clear();
            self.b.clear();
            self.a.extend((x * y).iter_u64_digits());
            self.b.push(1);
        }
        let n = self.a.len() + self.b.len();
        if self.sum.len() <= n || self.sum.last() != Some(&0) {
            self.sum.resize(self.sum.len().max(n) + 1, 0);
        }
        add_product(&mut self.sum, &self.a, &self.b);
    }

    /// The count [`Self::sum`] holds.
    pub(crate) fn total(&mut self) -> Count {
        let top = self.sum.iter().rposition(|&l| l != 0).map_or(0, |p| p + 1);
        match self.sum[..top] {
            [] => Count::Fast(0),
            [lo] => Count::Fast(lo.into()),
            [lo, hi] => Count::from_u128(u128::from(hi) << 64 | u128::from(lo)),
            ref limbs => {
                self.digits.clear();
                self.digits.extend(limbs.iter().flat_map(|&l| [l as u32, (l >> 32) as u32]));
                Count::Big(BigUint::from_slice(&self.digits))
            }
        }
    }
}

#[cfg(test)]
#[path = "tests/limbs.rs"]
mod tests;
