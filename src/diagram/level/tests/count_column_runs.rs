/// The column's run reads and moves against a plain vector of
/// coefficients, over ranges that cross chunks.
#[test]
fn column_runs_match_a_plain_vector() {
    use crate::diagram::level::pair_counts::{CountColumn, RunMut, COUNT_CHUNK as CHUNK};
    use crate::test_helpers::Lcg;
    let eng = crate::Engine::new();
    let lim = eng.limits();
    let len = 3 * CHUNK + 100;
    for seed in 0..40u64 {
        let mut rng = Lcg::new(seed ^ 0xC0_1A11);
        let (mut col, mut plain) = (CountColumn::default(), vec![1u32; len]);
        // Some chunks left without a coefficient above 1.
        for _ in 0..200 {
            let at = rng.below(len as u64) as usize;
            if at / CHUNK == 1 && seed % 2 == 0 {
                continue;
            }
            let c = 1 + rng.below(4) as u32;
            col.set(lim, at, c).unwrap();
            plain[at] = c;
        }
        let check = |col: &CountColumn, plain: &[u32], what: &str| {
            for (i, &c) in plain.iter().enumerate() {
                assert_eq!(col.get(i), c, "seed {seed}, {what}, slot {i}");
            }
        };
        for _ in 0..20 {
            let a = rng.below(len as u64) as usize;
            let b = a + rng.below((len - a) as u64 + 1) as usize;
            let mut read = Vec::new();
            col.try_for_each_run(a..b, |at, cs| {
                assert_eq!(at, a + read.len());
                read.extend_from_slice(cs);
                Ok::<(), ()>(())
            })
            .unwrap();
            assert_eq!(read, plain[a..b], "seed {seed}, run {a}..{b}");
            let mut fresh = CountColumn::default();
            fresh.copy_from(lim, 7, &col, a..b).unwrap();
            for (j, &c) in plain[a..b].iter().enumerate() {
                assert_eq!(fresh.get(7 + j), c, "seed {seed}, copy of {a}..{b}");
            }
            match col.run_mut(a..b) {
                RunMut::Ones => assert!(plain[a..b].iter().all(|&c| c == 1)),
                RunMut::Counts(cs) => assert_eq!(cs, &plain[a..b]),
                RunMut::Straddles => assert!(a == b || a / CHUNK != (b - 1) / CHUNK),
            }
            let dst = a - rng.below(a as u64 + 1) as usize;
            col.copy_within(a..b, dst).unwrap();
            plain.copy_within(a..b, dst);
            check(&col, &plain, &format!("copy_within {a}..{b} to {dst}"));
        }
    }
}
