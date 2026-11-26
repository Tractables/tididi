use crate::diagram::level::pair_counts::{collect_pairs, repeats_a_pair, CountColumn, PairCount};
use crate::diagram::primitives::{ChildPair, EncodedChildRef};
use crate::limits::Limits;

fn naive(pairs: &[(ChildPair, PairCount)]) -> Vec<(ChildPair, PairCount)> {
    let mut out: Vec<(ChildPair, PairCount)> = Vec::new();
    for &(p, c) in pairs {
        match out.iter_mut().find(|(q, _)| *q == p) {
            Some(e) => e.1 += c,
            None => out.push((p, c)),
        }
    }
    out
}

#[test]
fn long_lists_collect_as_the_pairwise_scan() {
    let lim = Limits::new();
    let mut scratch = Vec::new();
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for n in [2, 16, 17, 40, 300, 5000] {
        for spread in [3, n as u64, 100 * n as u64, 1 << 30] {
            let pairs: Vec<(ChildPair, PairCount)> = (0..n)
                .map(|_| {
                    let side = |v: u64| EncodedChildRef((v % spread.max(1)) as u32);
                    (ChildPair::new(side(next()), side(next())), (next() % 5 + 1) as PairCount)
                })
                .collect();
            let want = naive(&pairs);
            let plain: Vec<ChildPair> = pairs.iter().map(|&(p, _)| p).collect();
            assert_eq!(repeats_a_pair(&lim, &plain, &mut scratch).unwrap(), want.len() < n, "n {n} spread {spread}");
            let mut got = pairs.clone();
            collect_pairs(&lim, &mut got, &mut scratch, &mut CountColumn::default()).unwrap();
            assert_eq!(got, want, "n {n} spread {spread}");
        }
    }
}
