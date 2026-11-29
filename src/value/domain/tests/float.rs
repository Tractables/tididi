//! A cell whose child columns are narrow is summed in plain floats, each
//! column's floats centred by a power of two where the cell needs it, and
//! the sum is the scaled-float fold's, bit for bit.

use super::{
    CheckedProducts, FloatColumn, Offsets, PLAIN_HI, PLAIN_LO, Plain, PlainProducts, plain_fold,
    plain_fold_centred, pow2,
};
use crate::diagram::{ChildDecoder, ChildPair, EncodedChildRef, ScaledFloat};
use crate::test_helpers::Lcg;
use crate::value::{FloatCol, FloatFold, StreamChild};

/// A float at offset `d`, `m · 2^d` with `m` in `[0.5, 1)`, of random
/// fraction and sign; zero one time in eight.
fn float_at(rng: &mut Lcg, d: i64) -> f64 {
    if rng.below(8) == 0 {
        return 0.0;
    }
    let sign = if rng.coin() { 1u64 << 63 } else { 0 };
    f64::from_bits(sign | ((d + 1022) as u64) << 52 | rng.next_u64() >> 12)
}

/// `len` floats at offsets in `lo..=hi`.
fn column(rng: &mut Lcg, len: usize, lo: i64, hi: i64) -> Vec<f64> {
    (0..len)
        .map(|_| {
            let d = lo + rng.below((hi - lo + 1) as u64) as i64;
            float_at(rng, d)
        })
        .collect()
}

fn bits(v: ScaledFloat) -> (u64, i64) {
    (v.mantissa().to_bits(), v.exponent())
}

fn pair(left: u32, right: u32) -> ChildPair {
    ChildPair {
        left: EncodedChildRef::from_raw(left),
        right: EncodedChildRef::from_raw(right),
    }
}

/// A narrow child column read through its slots.
fn child(col: Plain<'_>) -> StreamChild<'_, FloatFold> {
    StreamChild {
        col: FloatColumn::Narrow(col),
        view: ChildDecoder::structural(),
    }
}

/// The scaled-float fold of the same cell.
fn scaled_fold(pairs: &[ChildPair], l: &[f64], ls: i64, r: &[f64], rs: i64) -> ScaledFloat {
    let view = ChildDecoder::structural();
    FloatFold::fold(
        pairs.iter().copied(),
        |k| ScaledFloat::at_offset(l[view.index(k)], ls),
        |k| ScaledFloat::at_offset(r[view.index(k)], rs),
    )
}

const RANGES: [(i64, i64); 8] = [
    (-3, 3),
    (-200, 40),
    (PLAIN_LO / 2, PLAIN_LO / 2 + 30),
    (PLAIN_HI / 2 - 30, PLAIN_HI / 2),
    (-900, 900),
    (-1021, -500),
    (600, 1024),
    (-1021, 200),
];

/// Random cells of signed values, near both ends of the offsets the plain
/// sum takes, well inside them and past them on either side, under random
/// scales: every cell whose columns' offsets fit, as they are or centred,
/// is summed in plain floats.
#[test]
fn a_plain_sum_is_the_scaled_fold_bit_for_bit() {
    let mut rng = Lcg::new(0xf10a7);
    let view = ChildDecoder::structural();
    let (mut plain, mut centred, mut outside) = (0, 0, 0);
    for round in 0..800 {
        let (lo, hi) = RANGES[round % RANGES.len()];
        let (l, r) = (column(&mut rng, 40, lo, hi), column(&mut rng, 40, lo, hi));
        let (ls, rs) = (rng.below(4000) as i64 - 2000, rng.below(4000) as i64 - 2000);
        let (left, right) = (Plain::new(&l, ls), Plain::new(&r, rs));
        let n = 1 + rng.below(30) as usize;
        let pairs: Vec<ChildPair> = (0..n)
            .map(|_| pair(rng.below(40) as u32, rng.below(40) as u32))
            .collect();
        let fits = left.at.lo + right.at.lo >= PLAIN_LO && left.at.hi + right.at.hi <= PLAIN_HI;
        let got = match fits {
            true => plain_fold(&pairs, left, view, right, view),
            false => plain_fold_centred(&pairs, &child(left), &child(right)),
        };
        match (got, fits) {
            (Some(got), _) => {
                assert_eq!(
                    bits(got),
                    bits(scaled_fold(&pairs, &l, ls, &r, rs)),
                    "round {round}"
                );
                match fits {
                    true => plain += 1,
                    false => centred += 1,
                }
            }
            (None, false) => outside += 1,
            (None, true) => {}
        }
    }
    assert!(
        plain > 300 && centred > 100 && outside > 50,
        "{plain} plain, {centred} centred, {outside} outside"
    );
}

/// A column inside its half of the plain range is read as it is; one past
/// it, of offsets spanning less than the half, is centred in it; one wider
/// than the half is read as it is.
#[test]
fn a_column_away_from_the_middle_is_centred() {
    let mut rng = Lcg::new(0xce47);
    let (lo, hi) = (PLAIN_LO / 2, PLAIN_HI / 2);
    for (a, b, moved) in [
        (-500, 0, false),
        (-1000, -700, true),
        (700, 1024, true),
        (-1021, 0, false),
    ] {
        let vals: Vec<f64> = (0..64)
            .map(|i| float_at(&mut rng, if i % 2 == 0 { a } else { b }))
            .collect();
        let plain = Plain::new(&vals, 17);
        assert_eq!(plain.centre != 0, moved, "{a}..{b}");
        let at = plain.centred();
        if moved {
            assert!(at.lo >= lo && at.hi <= hi, "{a}..{b}: {at:?}");
        }
        let by = pow2(plain.centre);
        for &x in &vals {
            assert_eq!(
                bits(ScaledFloat::at_offset(x * by, at.scale)),
                bits(ScaledFloat::at_offset(x, 17))
            );
            assert!(x == 0.0 || (x * by).is_normal());
        }
    }
}

/// Two products that cancel to below the normal floats: the plain sum
/// declines the cell, whose value the scaled fold holds exactly.
#[test]
fn a_sum_cancelled_below_the_normal_floats_is_declined() {
    let view = ChildDecoder::structural();
    let x = 2f64.powi(-510);
    let l = [x * (1.0 + f64::EPSILON), -x];
    let r = [x];
    let pairs = [pair(0, 0), pair(1, 0)];
    let (left, right) = (Plain::new(&l, 0), Plain::new(&r, 0));
    assert!(left.centre == 0 && right.centre == 0 && left.at.lo + right.at.lo >= PLAIN_LO);
    assert!(plain_fold(&pairs, left, view, right, view).is_none());
    let exact = scaled_fold(&pairs, &l, 0, &r, 0);
    assert_eq!(bits(exact), (0.5f64.to_bits(), -1071));
}

/// Cells of nonnegative values under random scales: where the two columns'
/// offsets fit the plain range, as they are or centred, each cell's
/// products, summed in pair order, are the float a column under the
/// products' scale holds for the scaled fold's value, bit for bit. Offsets
/// that fit neither way, or a negative float, decline the level.
#[test]
fn plain_products_sum_to_the_scaled_fold_bit_for_bit() {
    let mut rng = Lcg::new(0x9a1d);
    let (mut raw, mut centred, mut declined) = (0, 0, 0);
    for round in 0..800 {
        let (lo, hi) = RANGES[round % RANGES.len()];
        let draw = |rng: &mut Lcg| {
            column(rng, 40, lo, hi)
                .into_iter()
                .map(f64::abs)
                .collect::<Vec<f64>>()
        };
        let (l, r) = (draw(&mut rng), draw(&mut rng));
        let (ls, rs) = (rng.below(4000) as i64 - 2000, rng.below(4000) as i64 - 2000);
        let (left, right) = (child(Plain::new(&l, ls)), child(Plain::new(&r, rs)));
        let Some(products) = PlainProducts::of(&left, &right) else {
            declined += 1;
            continue;
        };
        match products.by == (1.0, 1.0) {
            true => raw += 1,
            false => centred += 1,
        }
        let cells: Vec<Vec<ChildPair>> = (0..8)
            .map(|_| {
                (0..1 + rng.below(30))
                    .map(|_| pair(rng.below(40) as u32, rng.below(40) as u32))
                    .collect()
            })
            .collect();
        let mut col = FloatCol::default();
        let out = col
            .narrow_under(products.scale)
            .expect("an empty column takes any scale");
        for cell in &cells {
            out.push(
                cell.iter()
                    .fold(0.0, |sum, p| sum + products.product(p.left.0, p.right.0)),
            );
        }
        for (i, cell) in cells.iter().enumerate() {
            assert_eq!(
                bits(col.get(i)),
                bits(scaled_fold(cell, &l, ls, &r, rs)),
                "round {round}, cell {i}"
            );
        }
    }
    assert!(
        raw > 300 && centred > 100 && declined > 50,
        "{raw} raw, {centred} centred, {declined} declined"
    );
    let (l, r) = ([0.75, -0.5], [0.5]);
    assert!(PlainProducts::of(&child(Plain::new(&l, 0)), &child(Plain::new(&r, 0))).is_none());
}

/// A column read under two scales, one leaving its floats near one and one
/// far from it, against a column of wide offsets: checked products keep
/// every product a normal float under either scale, where the floats far
/// from one as they are would leave the normal floats, and each cell sums
/// to the scaled fold's value, bit for bit, the same under both scales.
#[test]
fn checked_products_read_a_column_alike_under_either_scale() {
    let mut rng = Lcg::new(0xce47);
    let view = ChildDecoder::structural();
    let abs = |v: Vec<f64>| v.into_iter().map(f64::abs).collect::<Vec<f64>>();
    let mut uncentred = 0;
    for round in 0..400 {
        let shift = [-900i64, -600, 600, 900][round % 4];
        let near = abs(column(&mut rng, 40, -60, 60));
        let far: Vec<f64> = near
            .iter()
            .map(|&x| if x == 0.0 { 0.0 } else { f64::from_bits(x.to_bits().wrapping_add((shift as u64) << 52)) })
            .collect();
        let r = abs(column(&mut rng, 40, -300, 300));
        let (ls, rs) = (rng.below(4000) as i64 - 2000, rng.below(200) as i64 - 100);
        let cells: Vec<Vec<ChildPair>> = (0..8)
            .map(|_| (0..1 + rng.below(30)).map(|_| pair(rng.below(40) as u32, rng.below(40) as u32)).collect())
            .collect();
        // `far` under `ls - shift` holds the values `near` holds under `ls`.
        let mut sums = Vec::new();
        for (l, s) in [(&near, ls), (&far, ls - shift)] {
            let products = CheckedProducts::new(Plain::new(l, s), view, Plain::new(&r, rs), view);
            for (i, cell) in cells.iter().enumerate() {
                let (sum, exact) = cell.iter().fold((0.0, true), |(sum, exact), p| {
                    let (x, ok) = products.product(p.left.0, p.right.0);
                    (sum + x, exact && ok)
                });
                uncentred += cell
                    .iter()
                    .any(|p| !CheckedProducts::times(l[view.index(p.left)], r[view.index(p.right)]).1)
                    as usize;
                assert!(exact && sum.is_finite(), "round {round}, cell {i}, shift {shift}");
                let v = ScaledFloat::at_offset(sum, products.scale());
                assert_eq!(bits(v), bits(scaled_fold(cell, l, s, &r, rs)), "round {round}, cell {i}");
                sums.push(bits(v));
            }
        }
        assert_eq!(sums[..cells.len()], sums[cells.len()..], "round {round}");
    }
    assert!(uncentred > 1000, "{uncentred} cells leave the floats uncentred");
}

/// A left float read through `run_left` times a sum of right floats as the
/// column holds them is the sum of their products up to rounding, and
/// right floats whose sum may overflow decline it.
#[test]
fn a_left_float_times_a_sum_of_right_floats_is_the_sum_of_products() {
    let mut rng = Lcg::new(0x51ab);
    let (mut summed, mut declined) = (0, 0);
    for round in 0..800 {
        let (lo, hi) = RANGES[round % RANGES.len()];
        let draw = |rng: &mut Lcg| column(rng, 40, lo, hi).into_iter().map(f64::abs).collect::<Vec<f64>>();
        let (l, r) = (draw(&mut rng), draw(&mut rng));
        let (ls, rs) = (rng.below(4000) as i64 - 2000, rng.below(4000) as i64 - 2000);
        let (left, right) = (child(Plain::new(&l, ls)), child(Plain::new(&r, rs)));
        let Some(products) = PlainProducts::of(&left, &right) else {
            continue;
        };
        if !products.sums_runs() {
            declined += 1;
            continue;
        }
        summed += 1;
        let lc = rng.below(40) as u32;
        let rcs: Vec<u32> = (0..1 + rng.below(30)).map(|_| rng.below(40) as u32).collect();
        let want = rcs.iter().fold(0.0, |sum, &rc| sum + products.product(lc, rc));
        let got = products.run_left(lc) * rcs.iter().fold(0.0, |sum, &rc| sum + products.right_float(rc));
        assert!(
            (got - want).abs() <= want * 64.0 * f64::EPSILON && (want == 0.0 || got.is_normal()),
            "round {round}: {got} against {want}"
        );
    }
    assert!(summed > 300 && declined > 50, "{summed} summed, {declined} declined");
    let (l, r) = ([2f64.powi(-1000)], [2f64.powi(1000)]);
    let (left, right) = (child(Plain::new(&l, 0)), child(Plain::new(&r, 0)));
    assert!(!PlainProducts::of(&left, &right).expect("offsets fit").sums_runs());
}

/// A column's offsets as a branch a float finds them: the least and
/// greatest offset of its nonzero floats, and whether a sign bit is set.
fn offsets_by_branch(vals: &[f64]) -> (i64, i64, bool) {
    let (mut lo, mut hi, mut neg) = (i64::MAX, i64::MIN, false);
    for &x in vals {
        neg |= x.is_sign_negative();
        if x != 0.0 {
            let d = ((x.to_bits() >> 52) & 0x7ff) as i64 - 1022;
            (lo, hi) = (lo.min(d), hi.max(d));
        }
    }
    if lo <= hi { (lo, hi, neg) } else { (0, 0, neg) }
}

/// The offsets read without a branch, compiled for the target and with
/// `avx2` where the processor has it, are those a branch a float finds,
/// on zeros of either sign, subnormals, the extreme floats and random
/// columns long and short.
#[test]
fn offsets_match_a_branch_a_float() {
    let edges = [
        0.0,
        -0.0,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::from_bits(1 << 51),
        0.5,
        1.0,
        -2.0,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
    ];
    let mut cases: Vec<Vec<f64>> = vec![Vec::new(), vec![0.0; 40], vec![-0.0; 40]];
    for (i, &a) in edges.iter().enumerate() {
        cases.push(vec![a]);
        for &b in &edges[i..] {
            cases.push(vec![a, b]);
            cases.push(vec![b, 0.0, a]);
            let mut long = vec![0.0; 37];
            (long[3], long[36]) = (a, b);
            cases.push(long);
        }
    }
    let mut rng = Lcg::new(0x0ff5);
    for len in [1, 7, 31, 32, 64, 333] {
        cases.push(column(&mut rng, len, -1021, 1023));
        cases.push(column(&mut rng, len, -3, 3));
    }
    for vals in &cases {
        for at in [Offsets::of(vals, 5), Offsets::read(vals, 5)] {
            assert_eq!((at.lo, at.hi, at.neg), offsets_by_branch(vals), "{vals:?}");
            assert_eq!(at.scale, 5);
        }
    }
}
