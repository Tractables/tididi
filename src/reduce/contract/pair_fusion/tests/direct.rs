//! The direct path leaves the level and store the plan path leaves: every
//! boundary a test fuses directly on a small diagram is fused again by plans
//! on a copy and compared, and two copies of random diagrams, one fused each
//! way, stay equal through marginalization and minimization.

use super::*;
use crate::diagram::ChildSide;
use crate::test_helpers::{compile_clauses_on, rand_cnf, vtree_shapes, CnfShape};
use crate::vtree::rng::Lcg;

thread_local! {
    /// Whether the direct path is off on this thread ([`pin_direct`]).
    static DIRECT_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Boundaries compared, and those of them with a group fused.
    static COMPARED: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Turn the direct path on or off on this thread; returns whether it was on.
pub(crate) fn pin_direct(on: bool) -> bool {
    !DIRECT_OFF.with(|off| off.replace(!on))
}

pub(in crate::reduce::contract::pair_fusion) fn direct_enabled() -> bool {
    !DIRECT_OFF.with(std::cell::Cell::get)
}

/// The most nodes a diagram has for its boundaries to be compared.
const SHADOW_NODES: usize = 1 << 12;

/// A copy of `tdd` to fuse by plans, where it is small enough.
pub(in crate::reduce::contract::pair_fusion) fn shadow_before(tdd: &Tdd) -> Option<Tdd> {
    let nodes: usize = tdd.levels.iter().map(|level| level.nodes().len()).sum();
    (nodes <= SHADOW_NODES).then(|| tdd.clone())
}

/// [`fuse_direct`], then [`shadow_check`] on a small diagram.
pub(in crate::reduce::contract::pair_fusion) fn fuse_direct_checked(
    eng: &Engine,
    tdd: &mut Tdd,
    boundary: Boundary,
    listed: Option<&[u32]>,
    scratch: &mut ContractScratch,
    fused: &mut usize,
) -> Result<(), OperationError> {
    let (shadow, before) = (shadow_before(tdd), *fused);
    let done = fuse_direct(eng, tdd, boundary, listed, scratch, fused);
    if done.is_ok() {
        shadow_check(shadow, tdd, boundary, listed, *fused - before);
    }
    done
}

/// A level's nodes as their pairs' raw refs, left then right, its count
/// store and its inline markers.
type LevelImage = (Vec<Vec<(u32, u32)>>, Option<Vec<u128>>, [bool; 2]);

fn image(level: &crate::diagram::TddLevel) -> LevelImage {
    let mut buf = Vec::new();
    let nodes = match level.is_marginal() {
        true => Vec::new(),
        false => (0..level.nodes().len())
            .map(|n| level.pairs_read(n, &mut buf).iter().map(|p| (p.left.0, p.right.0)).collect())
            .collect(),
    };
    let marks = [level.has_value_refs(ChildSide::Left), level.has_value_refs(ChildSide::Right)];
    (nodes, level.marginal_counts().map(<[u128]>::to_vec), marks)
}

/// Every level's image, its coefficients written as copies.
fn levels(tdd: &Tdd) -> Vec<LevelImage> {
    crate::test_helpers::check::uncounted(tdd).levels.iter().map(image).collect()
}

/// Fuse `shadow` at `boundary` by plans on an engine of its own and assert
/// it equals `tdd` and fused as many groups.
pub(in crate::reduce::contract::pair_fusion) fn shadow_check(
    shadow: Option<Tdd>,
    tdd: &Tdd,
    boundary: Boundary,
    listed: Option<&[u32]>,
    fused: usize,
) {
    let Some(mut shadow) = shadow else {
        return;
    };
    let eng = Engine::new();
    let mut scratch = eng.scratch.reduce.contract.checkout(&eng);
    let mut planned = 0;
    fuse_boundary::<IntFold>(&eng, &mut shadow, boundary, listed, &mut scratch, &mut planned)
        .expect("the plan path fuses what the direct path fused");
    assert_eq!(planned, fused, "groups fused at level {}", boundary.parent.0);
    // The fusion writes the parent's pairs and the marginal child's store
    // alone, and the parent holds no coefficient column by now.
    for t in [boundary.parent, boundary.v] {
        assert!(
            image(&shadow.levels[t.idx()]) == image(&tdd.levels[t.idx()]),
            "the direct path left another level {} fusing at {}",
            t.0,
            boundary.parent.0
        );
    }
    COMPARED.with(|c| {
        let (all, with) = c.get();
        c.set((all + 1, with + usize::from(fused > 0)));
    });
}

/// Random formulas on every vtree shape, a level marginalized at a time and
/// minimized after each, once with the direct path and once by plans: the
/// diagrams are the same after every step, and boundaries with groups were
/// compared one by one.
#[test]
fn the_direct_path_leaves_the_diagram_plans_leave() {
    let mut rng = Lcg::new(57);
    let (_, with_before) = COMPARED.with(std::cell::Cell::get);
    for num_vars in 4..10u32 {
        for (shape, vtree) in vtree_shapes(num_vars) {
            let eng = Engine::new();
            let clauses = rand_cnf(&mut rng, num_vars, CnfShape { clauses: 2 * num_vars as usize, width: 3 });
            let mut direct = compile_clauses_on(&eng, &vtree, &clauses);
            if direct.is_zero() {
                continue;
            }
            let mut planned = direct.clone();
            let below_root: Vec<VtreeIdx> =
                (0..vtree.num_nodes() as u32).map(VtreeIdx).filter(|&t| t != vtree.root()).collect();
            for step in 0..4 {
                let target = below_root[rng.below(below_root.len() as u64) as usize];
                crate::test_helpers::marginalize_under(&eng, &mut direct, &[target]).unwrap();
                eng.minimize(&mut direct).unwrap();
                let prior = pin_direct(false);
                crate::test_helpers::marginalize_under(&eng, &mut planned, &[target]).unwrap();
                eng.minimize(&mut planned).unwrap();
                pin_direct(prior);
                assert!(levels(&direct) == levels(&planned), "{shape} over {num_vars} variables, step {step}");
            }
        }
    }
    let (_, with_after) = COMPARED.with(std::cell::Cell::get);
    assert!(with_after > with_before, "no boundary with a group was compared");
}
