//! The value kernels compiled with `avx2` against the scalar loops they stand in for, on
//! inputs drawn to reach each branch: dead cells and columns, products
//! that underflow, overflow or have a zero factor, short remainders.

use super::*;
use crate::diagram::ChildDecoder;
use crate::test_helpers::Lcg;

/// A factor as a value row holds it: zero, or a normal float far enough
/// from one that a product of two may underflow or overflow.
fn draw_factor(rng: &mut Lcg, binades: &[i32]) -> f64 {
    if rng.below(6) == 0 {
        return 0.0;
    }
    let m = 1.0 + rng.below(1 << 20) as f64 / f64::from(1 << 20);
    m * 2f64.powi(binades[rng.below(binades.len() as u64) as usize])
}

/// A row of `n` cells and the slot past them, a cell dead one time in
/// four: the floats and the marks as [`ValueSide::read`] writes them.
fn draw_row(rng: &mut Lcg, n: usize) -> (Vec<f64>, Vec<u8>) {
    let mut vals = Vec::with_capacity(n + 1);
    let mut dead = Vec::with_capacity(n + 1);
    for _ in 0..n {
        let d = rng.below(4) == 0;
        vals.push(if d { -0.0 } else { draw_factor(rng, &[-1020, -540, -3, 0, 2, 540, 1000]) });
        dead.push(u8::from(d));
    }
    vals.push(-0.0);
    dead.push(1);
    (vals, dead)
}

fn row_floats<'r>((vals, dead): &'r (Vec<f64>, Vec<u8>)) -> RowFloats<'r> {
    RowFloats { vals, dead, any_dead: true, lo: 0.0, hi: f64::INFINITY }
}

/// One draw of [`avx2_add_pairs_matches_the_scalar_sums`] for `N` f pairs.
fn add_pairs_case<const N: usize, S: RowSum>(avx2: Avx2, rng: &mut Lcg, check: bool) {
    let (nl, nr) = (rng.below(6) as usize, rng.below(6) as usize);
    let lrows: Vec<_> = (0..N).map(|_| draw_row(rng, nl)).collect();
    let rrows: Vec<_> = (0..N).map(|_| draw_row(rng, nr)).collect();
    let width = rng.below(12) as usize;
    let ones: Vec<ChildPair> = (0..width)
        .map(|_| {
            if nl == 0 || nr == 0 || rng.below(5) == 0 {
                DEAD_PAIR
            } else {
                ChildPair {
                    left: EncodedChildRef::from_raw(rng.below(nl as u64) as u32),
                    right: EncodedChildRef::from_raw(rng.below(nr as u64) as u32),
                }
            }
        })
        .collect();
    let sums: Vec<f64> = (0..width).map(|_| if rng.below(2) == 0 { 0.0 } else { draw_factor(rng, &[0]) }).collect();
    let flags: Vec<u8> = (0..width).map(|_| rng.below(4) as u8).collect();
    let l: [RowFloats<'_>; N] = std::array::from_fn(|k| row_floats(&lrows[k]));
    let r: [RowFloats<'_>; N] = std::array::from_fn(|k| row_floats(&rrows[k]));
    let (mut want, mut want_flags) = (sums.clone(), flags.clone());
    Base.add_pairs::<N, S>((true, check), (&mut want, &mut want_flags), &ones, (l, r));
    let (mut got, mut got_flags) = (sums, flags);
    avx2.add_pairs::<N, S>((true, check), (&mut got, &mut got_flags), &ones, (l, r));
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got), bits(&want), "sums, {N} pairs, width {width}, check {check}, rows {nl} and {nr}");
    assert_eq!(got_flags, want_flags, "flags, {N} pairs, width {width}, check {check}, rows {nl} and {nr}");
}

/// [`avx2_add_pairs`] gives the sums bit for bit and the flags of
/// [`add_block`] ([`add_values`] for one pair): one to four f pairs,
/// widths 0 to 11, dead cells and [`DEAD_PAIR`] columns, sums and flags
/// already set, checked and not.
#[test]
fn avx2_add_pairs_matches_the_scalar_sums() {
    let Some(avx2) = Avx2::detect() else {
        eprintln!("the processor lacks avx2: nothing to compare");
        return;
    };
    let mut rng = Lcg::new(0xadd_9a1);
    for _ in 0..400 {
        add_pairs_case::<1, PlainSink<'static>>(avx2, &mut rng, false);
        add_pairs_case::<2, PlainSink<'static>>(avx2, &mut rng, false);
        add_pairs_case::<3, PlainSink<'static>>(avx2, &mut rng, false);
        add_pairs_case::<4, PlainSink<'static>>(avx2, &mut rng, false);
        add_pairs_case::<1, CheckedSum<'static, 'static>>(avx2, &mut rng, true);
        add_pairs_case::<2, CheckedSum<'static, 'static>>(avx2, &mut rng, true);
        add_pairs_case::<3, CheckedSum<'static, 'static>>(avx2, &mut rng, true);
        add_pairs_case::<4, CheckedSum<'static, 'static>>(avx2, &mut rng, true);
    }
}

/// The factor of `c` as the scalar loop of [`ValueSide::read`] reads it
/// through a sum's `left_factor`, the side's view decoding `c`.
fn scalar_factor(f: Factors<'_>, c: u32) -> Option<f64> {
    if c == NO_PRODUCT {
        return None;
    }
    let view = if f.inline == 0 { ChildDecoder::structural() } else { ChildDecoder::marginal() };
    let i = view.child(EncodedChildRef::from_raw(c)).index()?;
    f.vals.get(i).map(|&x| x * f.by)
}

/// [`avx2_read_cells`] writes the floats bit for bit, the marks and the
/// flag the scalar loop of [`ValueSide::read`] gives: cells in range, at
/// and past the column's length, [`NO_PRODUCT`] and with bit 30 set,
/// structural and marginal views, scaled and not, 0 to 9 cells.
#[test]
fn avx2_read_cells_matches_the_scalar_read() {
    let Some(avx2) = Avx2::detect() else {
        eprintln!("the processor lacks avx2: nothing to compare");
        return;
    };
    let mut rng = Lcg::new(0x9a7e5);
    for round in 0..3000 {
        let len = [0usize, 1, 2, 5, 17][round % 5];
        let column: Vec<f64> = (0..len).map(|_| draw_factor(&mut rng, &[-200, -1, 0, 3, 200])).collect();
        let inline = if rng.below(2) == 0 { 0 } else { 1 << 30 };
        let by = [1.0, 2f64.powi(-300), 2f64.powi(300)][rng.below(3) as usize];
        let f = Factors { vals: &column, inline, by };
        let n = rng.below(10) as usize;
        let cells: Vec<u32> = (0..n)
            .map(|_| match rng.below(6) {
                0 => len as u32,
                1 => len as u32 + 1 + rng.below(3) as u32,
                2 => NO_PRODUCT,
                3 => rng.below(len.max(1) as u64) as u32 | 1 << 30,
                _ => rng.below(len.max(1) as u64) as u32,
            })
            .collect();
        let (mut want, mut want_dead) = (vec![7.0; n + 2], vec![9u8; n + 2]);
        let mut any = 0;
        for (q, &c) in cells.iter().enumerate() {
            let x = scalar_factor(f, c);
            assert_eq!(f.get(c).map(f64::to_bits), x.map(f64::to_bits), "Factors::get of cell {c:#x}");
            want[q] = x.unwrap_or(-0.0);
            want_dead[q] = u8::from(x.is_none());
            any |= want_dead[q];
        }
        let (mut got, mut got_dead) = (vec![7.0; n + 2], vec![9u8; n + 2]);
        let flag = avx2.read_cells(&cells, f, &mut got[..n], &mut got_dead[..n]);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let case = format!("cells {cells:x?}, length {len}, inline {inline:#x}, by {by:e}");
        assert_eq!(flag, Some(any), "flag, {case}");
        assert_eq!(bits(&got), bits(&want), "floats, {case}");
        assert_eq!(got_dead, want_dead, "marks, {case}");
    }
}
