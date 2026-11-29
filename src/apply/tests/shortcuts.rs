use crate::vtree::Home;
use super::*;
use crate::limits::{LimitConfig, StopAt, StopRules};
use crate::{Literal, OperationError};

/// Exercise constant and empty requests through the public transformation methods.
fn shortcut(eng: &Engine, tree: &Arc<Vtree>, f: Tdd, case: usize) -> Result<Tdd, OperationError> {
    match case {
        0 => eng.and(f.clone(), f),
        1 => eng.or(eng.zero(&crate::vtree::Home::new(std::sync::Arc::clone(tree))), f),
        2 => eng.or(f, eng.zero(&crate::vtree::Home::new(std::sync::Arc::clone(tree)))),
        3 => eng.condition(f, [] as [i32; 0]),
        4 => eng.condition(f, [1, -1]),
        5 => eng.condition(eng.zero(&crate::vtree::Home::new(std::sync::Arc::clone(tree))), [1]),
        6 => eng.condition_var(f, VarId(1), true),
        7 => eng.condition_vars(f, &[], true),
        8 => eng.exists_var(eng.zero(&crate::vtree::Home::new(std::sync::Arc::clone(tree))), VarId(1)),
        9 => eng.exists_vars(f, &[]),
        10 => eng.restrict_to_care(eng.zero(&crate::vtree::Home::new(std::sync::Arc::clone(tree))), &f).map(|r| r.into_tdd()),
        11 => eng.restrict_to_care(f, &eng.zero(&crate::vtree::Home::new(std::sync::Arc::clone(tree)))).map(|r| r.into_tdd()),
        12 => eng.substitute(f, &[]),
        13 => eng.rename_vars(f, &[]),
        14 => eng.and(f, eng.zero(&crate::vtree::Home::new(std::sync::Arc::clone(tree)))),
        15 => eng.and(eng.zero(&crate::vtree::Home::new(std::sync::Arc::clone(tree))), f),
        16 => eng.and(eng.zero(&crate::vtree::Home::new(std::sync::Arc::clone(tree))), eng.zero(&crate::vtree::Home::new(std::sync::Arc::clone(tree)))),
        _ => unreachable!(),
    }
}

#[test]
fn constant_and_empty_transforms_honor_entry_stops_and_recover() {
    for n in [1, 3] {
        let tree = Home::new(Vtree::balanced(n));
        let f = crate::literal(&tree, 1).unwrap();
        assert_canonical(&f);
        for case in 0..17 {
            let eng = Engine::new();
            let expected = shortcut(&eng, &tree, f.clone(), case).unwrap();
            {
                let _scope = eng.limits().scope(LimitConfig::none().with_stop_rules(StopRules {
                    unconditional: Some(StopAt::WorkUnits(0)),
                    after_pairs: None,
                }));
                assert_eq!(shortcut(&eng, &tree, f.clone(), case).err(), Some(OperationError::Stopped), "{n} leaves, case {case}");
            }
            let recovered = shortcut(&eng, &tree, f.clone(), case).unwrap();
            assert_canonical(&recovered);
            assert!(eng.equivalent(&recovered, &expected).unwrap());
        }
    }
}

#[test]
fn conditioning_polls_while_reading_an_assignment() {
    let eng = Engine::new();
    let tree = Home::new(Vtree::balanced(1));
    let f = eng.literal(&tree, 1).unwrap();
    assert_canonical(&f);
    eng.limits().pin_reduce_poll_stride(Some(1));
    let read = std::cell::Cell::new(0);
    {
        let _scope = eng.limits().scope(LimitConfig::none().with_stop_rules(StopRules {
            unconditional: Some(StopAt::WorkUnits(3)),
            after_pairs: None,
        }));
        let assignment = (0..100).map(|_| { read.set(read.get() + 1); Literal::pos(VarId(1)) });
        assert_eq!(eng.condition(f.clone(), assignment).err(), Some(OperationError::Stopped));
        assert!(read.get() < 100);
    }
    assert_canonical(&eng.condition(f, [1]).unwrap());
}

/// Retain an unreachable twin at the root to exercise identity-result canonicity.
fn with_unreachable_twin(mut f: Tdd) -> Tdd {
    let root = f.output().vtree;
    let node = f.levels[root.idx()].node(f.output().local.idx());
    f.levels[root.idx()].nodes.stored_mut().push(node);
    let mut checked = f.clone();
    checked.minimize().unwrap();
    assert_canonical(&checked);
    assert!(checked.stored_level(root).nodes().len() < f.stored_level(root).nodes().len());
    f
}

#[test]
#[ignore = "on a projection, substitute with an empty map reserves memory: OverBudget under a zero budget"]
fn empty_substitution_and_renaming_preserve_storage_without_reserving() {
    let eng = Engine::new();
    let tree = crate::vtree::Home::new(Vtree::balanced(4));
    let f = with_unreachable_twin(eng.clause(&tree, [1, 3]).unwrap());
    for rename in [false, true] {
        let input = f.clone();
        let root = input.output().vtree;
        let ptr = input.stored_level(root).nodes.stored().as_ptr();
        let result = {
            let _scope = eng.limits().scope(LimitConfig::none().with_memory_budget_bytes(Some(0)));
            if rename { eng.rename_vars(input, &[]) } else { eng.substitute(input, &[]) }
        }.unwrap();
        assert_eq!(result.stored_level(root).nodes.stored().as_ptr(), ptr);
        assert_eq!(result.stored_level(root).nodes, f.stored_level(root).nodes);
        assert!(eng.equivalent(&result, &f).unwrap());
    }
}

#[test]
fn empty_replacement_maps_still_reject_discarded_structure() {
    let eng = Engine::new();
    let tree = crate::vtree::Home::new(Vtree::balanced(2));
    let mut f = eng.clause(&tree, [1, 2]).unwrap();
    eng.marginalize(&mut f, |v| v == VarId(1)).unwrap();
    assert!(matches!(eng.substitute(f.clone(), &[]), Err(OperationError::MarginalLevel(_))));
    assert!(matches!(eng.rename_vars(f, &[]), Err(OperationError::MarginalLevel(_))));
}

#[test]
fn composition_of_nonminimal_operands_on_identity_paths_minimizes_to_canonical() {
    let eng = Engine::new();
    let tree = crate::vtree::Home::new(Vtree::balanced(4));
    let f = with_unreachable_twin(eng.clause(&tree, [1, 3]).unwrap());
    let mut zero = f.clone();
    zero.output.local = crate::diagram::ZERO;
    for vars in [vec![], vec![VarId(1)]] {
        for input in [&f, &zero] {
            let result = crate::test_helpers::minimized(&eng, eng.and_exists(input.clone(), input.clone(), &vars));
            assert_canonical(&result);
            let expected = eng.exists_vars(input.clone(), &vars).unwrap();
            assert!(eng.equivalent(&result, &expected).unwrap());
        }
    }
    for condition in [eng.zero(&tree), eng.one(&tree), f.clone()] {
        for otherwise in [zero.clone(), f.clone()] {
            let result = crate::test_helpers::minimized(&eng, eng.ite(condition.clone(), f.clone(), otherwise.clone()));
            assert_canonical(&result);
            for row in 0..16 {
                let assignment: Vec<_> = (0..4).map(|v| row & (1 << v) != 0).collect();
                assert_eq!(eval(&result, &assignment), eval(if eval(&condition, &assignment) { &f } else { &otherwise }, &assignment));
            }
        }
    }
}

#[test]
fn nonempty_substitution_minimizes_false_inputs_with_unreachable_storage() {
    let eng = Engine::new();
    let tree = crate::vtree::Home::new(Vtree::balanced(4));
    let mut f = with_unreachable_twin(eng.clause(&tree, [1, 3]).unwrap());
    f.output.local = crate::diagram::ZERO;
    let replacement = eng.literal(&tree, 2).unwrap();
    for result in [
        eng.substitute(f.clone(), &[(VarId(1), &replacement)]).unwrap(),
        eng.rename_vars(f, &[(VarId(1), VarId(2))]).unwrap(),
    ] {
        assert!(result.is_zero());
        assert_canonical(&result);
    }
}
