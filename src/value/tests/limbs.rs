use super::*;

/// Counts of one to forty limbs, and the small ones at the lane's edges.
fn operands() -> Vec<BigUint> {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut out: Vec<BigUint> = [0u128, 1, u64::MAX as u128, u64::MAX as u128 + 1, u128::MAX - 1, u128::MAX]
        .into_iter()
        .map(BigUint::from)
        .collect();
    for limbs in [1, 2, 3, 5, 31, 32, 33, 40] {
        let digits: Vec<u32> = (0..2 * limbs).map(|_| next() as u32).collect();
        out.push(BigUint::new(digits));
    }
    out.push((BigUint::from(1u8) << 640) - 1u8);
    out
}

fn read(b: &BigUint) -> CountRead<'_> {
    match u128::try_from(b) {
        Ok(v) if v != u128::MAX => CountRead::Fast(v),
        _ => CountRead::Big(b),
    }
}

#[test]
fn limbs_sum_products_exactly() {
    let ops = operands();
    let mut limbs = Limbs::default();
    let mut want = BigUint::ZERO;
    for a in &ops {
        for b in &ops {
            limbs.mul_add(read(a), read(b));
            want += a * b;
            assert_eq!(limbs.total(), read(&want).to_count());
        }
    }
    limbs.sum.clear();
    limbs.mul_add(CountRead::Fast(u128::MAX - 1), CountRead::Fast(1));
    assert_eq!(limbs.total(), Count::Fast(u128::MAX - 1));
    limbs.mul_add(CountRead::Fast(1), CountRead::Fast(1));
    assert_eq!(limbs.total(), Count::from_u128(u128::MAX));
}
