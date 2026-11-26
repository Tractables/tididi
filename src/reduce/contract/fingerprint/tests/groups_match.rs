use super::*;
use crate::Engine;
use crate::execution::pool::PooledScratch;
use crate::diagram::{ChildPair, LeafLabel, NodeIdx, Tdd, TddLevel, TddNodeId};
use crate::vtree::rng::Lcg;
use crate::vtree::Vtree;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::reduce::contract::scratch::Marks;

/// The twin groups of a child level, found by listing every node's sorted
/// contexts: members ascending, groups by their lowest member. A node no
/// pair names has no twin.
fn listed_groups(parent: &TddLevel, child: &TddLevel, side: ChildSide) -> Vec<Vec<u32>> {
    let mut contexts: Vec<Vec<(u32, u32)>> = vec![Vec::new(); child.slot_count()];
    for (p, node) in parent.nodes().iter().enumerate() {
        for pair in parent.pairs_iter_of(&node) {
            let (t, s) = split_pair(&pair, side);
            contexts[t as usize].push((p as u32, s));
        }
    }
    let mut by_contexts: HashMap<Vec<(u32, u32)>, Vec<u32>> = HashMap::new();
    for (t, mut c) in contexts.into_iter().enumerate().filter(|(_, c)| !c.is_empty()) {
        c.sort_unstable();
        by_contexts.entry(c).or_default().push(t as u32);
    }
    let mut groups: Vec<Vec<u32>> = by_contexts.into_values().filter(|g| g.len() > 1).collect();
    groups.sort();
    groups
}

/// Put a parent node's pairs, sorted by node, in one of three orders by
/// `order`: as they are, by sibling, or shuffled.
fn reorder(pairs: &mut [(u32, u32)], order: usize, rng: &mut Lcg) {
    match order % 3 {
        0 => {}
        1 => pairs.sort_unstable_by_key(|&(t, s)| (s, t)),
        _ => {
            for i in (1..pairs.len()).rev() {
                pairs.swap(i, rng.below(i as u64 + 1) as usize);
            }
        }
    }
}

/// The rounds a randomized test runs: `full` natively and `few` under Miri,
/// which interprets each round far slower. The few rounds still take every
/// path a test reaches through the pair views; the counts of what the
/// fixtures hold are asserted on full runs only.
fn rounds(full: u32, few: u32) -> u32 {
    if cfg!(miri) { few } else { full }
}

fn scratch_groups(scratch: &ContractScratch) -> Vec<Vec<u32>> {
    scratch
        .group_starts
        .iter()
        .enumerate()
        .map(|(g, &start)| {
            let end = scratch.group_starts.get(g + 1).map_or(scratch.flat_groups.len(), |&e| e as usize);
            scratch.flat_groups[start as usize..end].to_vec()
        })
        .collect()
}

fn empty_levels(vtree: &Vtree, left: (VtreeIdx, u32), right: (VtreeIdx, u32)) -> Vec<TddLevel> {
    let filler = ChildPair::new(NodeIdx(LeafLabel::Pos as u32), NodeIdx(LeafLabel::One as u32));
    let mut levels: Vec<TddLevel> = (0..vtree.num_nodes()).map(|_| TddLevel::new()).collect();
    for (v, w) in [left, right] {
        for _ in 0..w {
            levels[v.idx()].push_internal_node(&[filler]);
        }
    }
    levels
}

fn side_pair(side: ChildSide, t: u32, s: u32) -> ChildPair {
    let (l, r) = side.pick((t, s), (s, t));
    ChildPair::new(NodeIdx(l), NodeIdx(r))
}

fn random_classes(rng: &mut Lcg, width: u32, max_span: u64) -> Vec<Vec<u32>> {
    let mut order: Vec<u32> = (0..width).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let mut classes = Vec::new();
    let mut rest = &order[..];
    while !rest.is_empty() {
        let k = (1 + rng.below(max_span) as usize).min(rest.len());
        classes.push(rest[..k].to_vec());
        rest = &rest[k..];
    }
    classes
}

/// The twin search finds the groups a listing of every node's contexts
/// gives, on either side. Parent nodes that draw from few siblings repeat
/// contexts, and twins occur; parent nodes that draw from many seldom
/// repeat a sibling, and the search stops before fingerprinting unless two
/// nodes no pair names share their empty context.
#[test]
fn the_twin_groups_are_the_nodes_with_equal_contexts() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(11);
    let mut scratch = ContractScratch::default();
    let mut seen_groups = 0;
    let mut stopped_early = 0;
    let mut marked = 0;
    for round in 0..rounds(300, 24) {
        // Every third round draws siblings from a wide level, so most
        // parent nodes repeat none and the levels often have no twin.
        let widths = [1 + rng.below(40) as u32, 1 + rng.below(if round % 3 == 0 { 400 } else { 6 }) as u32];
        let mut levels = empty_levels(&vtree, (v_left, widths[0]), (v_right, widths[1]));
        let mut used: HashSet<(u32, u32)> = HashSet::new();
        let mut pairs: Vec<ChildPair> = Vec::new();
        for _ in 0..1 + rng.below(30) {
            pairs.clear();
            let most = if rng.below(2) == 0 { 3 } else { 40 };
            for _ in 0..1 + rng.below(most) {
                let (l, r) = (rng.below(widths[0] as u64) as u32, rng.below(widths[1] as u64) as u32);
                if used.insert((l, r)) {
                    pairs.push(ChildPair::new(NodeIdx(l), NodeIdx(r)));
                }
            }
            if !pairs.is_empty() {
                levels[root.idx()].push_internal_node(&pairs[..]);
            }
        }
        let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
        for (child, side) in [(v_left, ChildSide::Left), (v_right, ChildSide::Right)] {
            let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[child.idx()], side);
            let entries = ContextEntries {
                parent_level: &tdd.levels[root.idx()],
                t1_side: side,
                early_stop: true,
            };
            let width = tdd.levels[child.idx()].slot_count();
            if entries.no_twin(eng.limits(), &mut scratch, width).expect("no_twin") {
                assert!(want.is_empty(), "round {round}, {side:?}: a level with twins passed the early stop");
                stopped_early += 1;
            }
            let found = twin_groups(&eng, &tdd, child, root, side, &mut scratch, round % 2 == 1);
            let got = if found { scratch_groups(&scratch) } else { Vec::new() };
            assert_eq!(found, !want.is_empty(), "round {round}, {side:?}");
            assert_eq!(got, want, "round {round}, {side:?}");
            if let (true, Some(marks)) = (found, scratch.marked) {
                check_marks(&tdd.levels[child.idx()], &scratch, marks);
                marked += 1;
            }
            seen_groups += want.len();
        }
    }
    assert!(cfg!(miri) || seen_groups > 100, "the fixtures hold twins: {seen_groups}");
    assert!(cfg!(miri) || stopped_early > 20, "the search stops early on some fixtures: {stopped_early}");
    assert!(cfg!(miri) || marked > 20, "the refinement marks the members it lists: {marked}");
}

/// [`find_twin_groups`] with every group listed whole: a search that marks
/// the members lists each group's lowest member alone ([`list_members`]).
fn twin_groups(
    eng: &Engine,
    tdd: &Tdd,
    child: VtreeIdx,
    parent: VtreeIdx,
    side: ChildSide,
    scratch: &mut ContractScratch,
    screen: bool,
) -> bool {
    let found = find_twin_groups(eng, tdd, child, parent, side, scratch, screen).expect("find_twin_groups");
    list_members(eng.limits(), scratch).expect("list_members");
    found
}

/// The marks a search left with its groups are the merge's: every member
/// but a group's lowest absorbed into the lowest, no other node absorbed,
/// and each group's pairs counted at its class.
fn check_marks(child: &TddLevel, scratch: &ContractScratch, marks: Marks) {
    let dropped = crate::reduce::contract::merge::DROPPED;
    let (groups, starts) = (&scratch.flat_groups, &scratch.group_starts);
    let absorbed = |t: u32| scratch.remap.absorbed[(t / 64) as usize] >> (t % 64) & 1 == 1;
    for (g, &start) in starts.iter().enumerate() {
        let end = starts.get(g + 1).map_or(groups.len(), |&e| e as usize);
        let keep = groups[start as usize];
        assert!(!absorbed(keep), "a group's lowest member survives");
        for &t in &groups[start as usize + 1..end] {
            assert!(absorbed(t), "member {t} is absorbed");
            assert_eq!(scratch.remap.final_remap[t as usize].0, keep | dropped, "member {t} merges into {keep}");
        }
    }
    let mut inline = 0;
    for (g, &start) in starts.iter().enumerate() {
        let end = starts.get(g + 1).map_or(groups.len(), |&e| e as usize);
        let members = &groups[start as usize..end];
        let pairs: usize = members.iter().map(|&t| child.pair_count_at(t as usize)).sum();
        let keep = members[0] as usize;
        assert_eq!(scratch.classes[scratch.twin_class[keep] as usize].hits as usize, pairs, "group {g}'s pairs");
        inline += members.iter().filter(|&&t| !child.node(t as usize).kind().pairs_in_arena()).count();
    }
    assert_eq!(marks.inline, inline, "the members of one pair");
    let mut members: Vec<(u32, u32)> = Vec::new();
    for (g, &start) in starts.iter().enumerate() {
        let end = starts.get(g + 1).map_or(groups.len(), |&e| e as usize);
        members.extend(groups[start as usize + 1..end].iter().map(|&t| (t, g as u32)));
    }
    members.sort_unstable();
    let by_node: Vec<u32> = members.iter().map(|&(_, g)| g).collect();
    assert_eq!(scratch.member_groups, by_node, "each member's group, in node order");
    let words = child.slot_count().div_ceil(64);
    let count: usize = scratch.remap.absorbed[..words].iter().map(|w| w.count_ones() as usize).sum();
    assert_eq!(count, groups.len() - starts.len(), "only the members are absorbed");
}

/// The sibling table's stamp wraps to 1 only after every cell is zeroed, so
/// a cell stamped 1 before the wrap is not read as a sibling the node filed.
#[test]
fn a_wrapped_stamp_reads_no_older_cell() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    // Wider than the nodes the test sorts, so that it files them.
    let width = refine::SMALL_PAIRS as u32 + 4;
    let mut levels = empty_levels(&vtree, (v_left, width), (v_right, width));
    // One parent node pairing left node i with right node i: no sibling
    // repeats, and every node is named.
    let pairs: Vec<ChildPair> = (0..width).map(|i| ChildPair::new(NodeIdx(i), NodeIdx(i))).collect();
    levels[root.idx()].push_internal_node(&pairs);
    let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
    let entries = ContextEntries {
        parent_level: &tdd.levels[root.idx()],
        t1_side: ChildSide::Left,
        early_stop: true,
    };
    // Every cell of the node's window stamped 1 and filing one of its
    // siblings: read under the wrapped stamp, each would be a repeat.
    let cells = (2 * width as usize).next_power_of_two().min(TWIN_TABLE_START_CELLS) as u64;
    let mut scratch = ContractScratch {
        twin_local: (0..cells).map(|i| (1 << 32) | (i % u64::from(width))).collect(),
        twin_generation: u32::MAX,
        ..ContractScratch::default()
    };
    assert!(entries.no_twin(eng.limits(), &mut scratch, width as usize).expect("no_twin"));
    assert_eq!(scratch.twin_generation, 1);
}

/// A parent node wider than the sibling table's first size doubles the
/// table as it files: distinct siblings pass the test, and a sibling filed
/// before the table doubled is still found when a later pair repeats it.
#[test]
fn a_doubled_table_keeps_the_siblings_filed_before() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let width = 3 * TWIN_TABLE_START_CELLS as u32;
    for repeat in [false, true] {
        let mut levels = empty_levels(&vtree, (v_left, width), (v_right, width));
        // Left node i paired with right node i: every left node is named
        // once, beside a sibling no other pair names. The repeating fixture's
        // last pair names right node 7 again, after the table has doubled.
        let mut pairs: Vec<ChildPair> = (0..width).map(|i| ChildPair::new(NodeIdx(i), NodeIdx(i))).collect();
        if repeat {
            pairs.last_mut().expect("a pair").right = ChildPair::new(NodeIdx(0), NodeIdx(7)).right;
        }
        levels[root.idx()].push_internal_node(&pairs);
        let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
        let entries = ContextEntries {
            parent_level: &tdd.levels[root.idx()],
            t1_side: ChildSide::Left,
            early_stop: true,
        };
        let mut scratch = ContractScratch::default();
        let passed = entries.no_twin(eng.limits(), &mut scratch, width as usize).expect("no_twin");
        assert_eq!(passed, !repeat, "repeat {repeat}");
        assert!(scratch.twin_local.len() >= 4 * TWIN_TABLE_START_CELLS, "the table doubled: {}", scratch.twin_local.len());
    }
}

/// Levels whose left nodes one parent pair names each, some given a second
/// pair or none: the radix grouping finds the groups a listing of every
/// node's contexts gives wherever it runs, on either side, and declines a
/// level where a node has no entry or several. A level past the width the
/// search tries it at is grouped through `find_twin_groups`.
#[test]
fn single_entry_levels_are_grouped_by_sorting() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(23);
    let mut scratch = ContractScratch::default();
    let (mut grouped, mut with_groups, mut declined) = (0, 0, 0);
    for round in 0..rounds(80, 7) {
        let wide = round == 78;
        let width = if wide { groups::SINGLE_ENTRY_MIN_WIDTH as u32 + 4321 } else { 1 + rng.below(3000) as u32 };
        let siblings = 1 + rng.below(if round % 2 == 0 { 8 } else { 3000 }) as u32;
        let parents = 1 + rng.below(if round % 3 == 0 { 1 } else { 20 }) as usize;
        let mut levels = empty_levels(&vtree, (v_left, width), (v_right, siblings));
        // Each left node beside one sibling in one parent node; every fifth
        // round node 0 gets a second pair, every seventh round one node gets
        // none.
        let mut by_parent: Vec<Vec<ChildPair>> = vec![Vec::new(); parents];
        let twice = round % 5 == 4 && (parents > 1 || siblings > 1);
        let never = round % 7 == 6 && width > 1;
        for t in 0..width {
            if never && t == width / 2 {
                continue;
            }
            let s = rng.below(siblings as u64) as u32;
            let p = rng.below(parents as u64) as usize;
            by_parent[p].push(ChildPair::new(NodeIdx(t), NodeIdx(s)));
            if twice && t == 0 {
                // Another sibling in the same parent node, or the same
                // sibling in another.
                let (p, s) = if siblings > 1 { (p, (s + 1) % siblings) } else { ((p + 1) % parents, s) };
                by_parent[p].push(ChildPair::new(NodeIdx(t), NodeIdx(s)));
            }
        }
        for pairs in &mut by_parent {
            pairs.sort_unstable();
            if !pairs.is_empty() {
                levels[root.idx()].push_internal_node(&pairs[..]);
            }
        }
        let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
        for (child, side) in [(v_left, ChildSide::Left), (v_right, ChildSide::Right)] {
            let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[child.idx()], side);
            let width = tdd.levels[child.idx()].slot_count();
            let entries = ContextEntries {
                parent_level: &tdd.levels[root.idx()],
                t1_side: side,
                early_stop: true,
            };
            scratch.flat_groups.clear();
            scratch.group_starts.clear();
            let found = if wide {
                Some(twin_groups(&eng, &tdd, child, root, side, &mut scratch, round % 2 == 1))
            } else {
                groups::group_single_entries(&eng, &entries, width, &mut scratch).expect("group_single_entries")
            };
            let Some(found) = found else {
                if side == ChildSide::Left {
                    assert!(twice || never, "round {round}: a level of one entry a node was declined");
                }
                declined += 1;
                continue;
            };
            if side == ChildSide::Left && !wide {
                assert!(!twice && !never, "round {round}: a node with no entry or two was grouped");
            }
            let got = if found { scratch_groups(&scratch) } else { Vec::new() };
            assert_eq!(found, !want.is_empty(), "round {round}, {side:?}");
            assert_eq!(got, want, "round {round}, {side:?}");
            grouped += 1;
            with_groups += usize::from(found);
        }
    }
    assert!(cfg!(miri) || (grouped > 50 && with_groups > 20 && declined > 20),
        "grouped {grouped}, with groups {with_groups}, declined {declined}");
}

/// Wide levels with planted twin classes, under parent nodes of a few pairs
/// and every fiftieth of many: the search finds the groups a listing of
/// every node's contexts gives, on either side.
#[test]
fn wide_levels_with_planted_twins_find_every_twin() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(31);
    let mut scratch = ContractScratch::default();
    let mut seen_groups = 0;
    for round in 0..rounds(12, 1) {
        let width = 4096 + rng.below(2000) as u32;
        let siblings = if round % 3 == 0 { 8 } else { 1 + rng.below(4000) as u32 };
        let classes = random_classes(&mut rng, width, 4);
        for side in [ChildSide::Left, ChildSide::Right] {
            let (target, other) = side.pick((v_left, v_right), (v_right, v_left));
            let mut levels = empty_levels(&vtree, (target, width), (other, siblings));
            let mut used: HashSet<(usize, u32)> = HashSet::new();
            let mut pairs: Vec<ChildPair> = Vec::new();
            for p in 0..width as usize / 2 {
                pairs.clear();
                // Every fiftieth parent node is wide and draws from a few
                // siblings, so the table files many shared pairs.
                let (k, range) = if p % 50 == 0 { (20 + rng.below(100), siblings.min(6)) } else { (1 + rng.below(4), siblings) };
                for _ in 0..k {
                    let c = rng.below(classes.len() as u64) as usize;
                    let s = rng.below(u64::from(range)) as u32;
                    if used.insert((c, s)) {
                        for &t in &classes[c] {
                            pairs.push(side_pair(side, t, s));
                        }
                    }
                }
                if !pairs.is_empty() {
                    levels[root.idx()].push_internal_node(&pairs[..]);
                }
            }
            let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
            let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[target.idx()], side);
            // A new diagram: the scratch is checked out afresh, as a
            // contraction checks it out.
            scratch.prepare();
            let found = twin_groups(&eng, &tdd, target, root, side, &mut scratch, round % 2 == 1);
            let got = scratch_groups(&scratch);
            assert_eq!(found, !want.is_empty(), "round {round}, {side:?}");
            assert_eq!(got, want, "round {round}, {side:?}");
            seen_groups += want.len();
        }
    }
    assert!(cfg!(miri) || seen_groups > 1000, "the fixtures hold twins: {seen_groups}");
}

/// Nodes first named together with one sibling set and told apart only by
/// later parent nodes, some of them wide: a parent node names one member of
/// a planted twin class alone, or every member but one, as well as whole
/// classes, and some parent nodes hold a pair twice. The wide parent nodes
/// list their pairs in node order, in sibling order or shuffled. The search
/// finds the groups a listing of every node's context multiset gives, on
/// either side.
#[test]
fn classes_are_split_by_later_contexts() {
    let eng = Engine::new();
    let vtree = Arc::new(Vtree::balanced(4));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(47);
    let mut shuffle = Lcg::new(48);
    let mut scratch = ContractScratch::default();
    let mut seen_groups = 0;
    for round in 0..rounds(40, 4) {
        let width = 256 + rng.below(600) as u32;
        let siblings = 2 + rng.below(if round % 2 == 0 { 3 } else { 40 }) as u32;
        let classes = random_classes(&mut rng, width, 5);
        for side in [ChildSide::Left, ChildSide::Right] {
            let (target, other) = side.pick((v_left, v_right), (v_right, v_left));
            let mut levels = empty_levels(&vtree, (target, width), (other, siblings));
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            for p in 0..width as usize / 3 {
                pairs.clear();
                // Every fifteenth parent node is wide.
                let draws = if p % 15 == 0 { 3 + rng.below(12) } else { 1 + rng.below(3) };
                for _ in 0..draws {
                    let class = &classes[rng.below(classes.len() as u64) as usize];
                    let s = rng.below(u64::from(siblings)) as u32;
                    match rng.below(6) {
                        // One member alone: the class splits here.
                        0 => pairs.push((class[rng.below(class.len() as u64) as usize], s)),
                        // Every member but one.
                        1 if class.len() > 2 => {
                            let skip = rng.below(class.len() as u64) as usize;
                            pairs.extend(class.iter().enumerate().filter(|&(j, _)| j != skip).map(|(_, &t)| (t, s)));
                        }
                        _ => pairs.extend(class.iter().map(|&t| (t, s))),
                    }
                }
                pairs.sort_unstable();
                // Every fourth round keeps a pair drawn twice, as a parent
                // node may only in a diagram with a marginal level: there
                // the sibling level is marginal.
                if round % 4 != 3 {
                    pairs.dedup();
                }
                reorder(&mut pairs, p / 15, &mut shuffle);
                if !pairs.is_empty() {
                    let node: Vec<ChildPair> = pairs.iter().map(|&(t, s)| side_pair(side, t, s)).collect();
                    levels[root.idx()].push_internal_node(&node[..]);
                }
            }
            if round % 4 == 3 {
                levels[other.idx()].become_marginal(vec![1; siblings as usize], None);
            }
            let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
            let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[target.idx()], side);
            // A new diagram: the scratch is checked out afresh, as a
            // contraction checks it out.
            scratch.prepare();
            let found = twin_groups(&eng, &tdd, target, root, side, &mut scratch, round % 2 == 1);
            let got = scratch_groups(&scratch);
            assert_eq!(found, !want.is_empty(), "round {round}, {side:?}");
            assert_eq!(got, want, "round {round}, {side:?}");
            seen_groups += want.len();
        }
    }
    assert!(cfg!(miri) || seen_groups > 200, "the fixtures hold twins: {seen_groups}");
}

/// Wide parent nodes whose nodes' sibling sets are nested, each a prefix of
/// one order of the siblings, so that a node's degree there names its
/// siblings, and wide parent nodes whose sets are not, over planted twin
/// classes some parent nodes split; nodes of different classes share
/// degrees, and some wide parent nodes name every member but one of a
/// class. The search finds the groups a listing of every node's contexts
/// gives, on either side. Their pairs come in node order, where the
/// degree split reads those of more than four siblings, in sibling order or
/// shuffled.
#[test]
fn nested_wide_nodes_are_split_by_degree() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(59);
    let mut shuffle = Lcg::new(60);
    let mut scratch = ContractScratch::default();
    let mut seen_groups = 0;
    for round in 0..rounds(40, 2) {
        let width = 64 + rng.below(400) as u32;
        let siblings = 4 + rng.below(if round % 2 == 0 { 8 } else { 60 }) as u32;
        let classes = random_classes(&mut rng, width, 4);
        for side in [ChildSide::Left, ChildSide::Right] {
            let (target, other) = side.pick((v_left, v_right), (v_right, v_left));
            let mut levels = empty_levels(&vtree, (target, width), (other, siblings));
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            let mut by: Vec<u32> = (0..siblings).collect();
            for p in 0..width as usize / 4 {
                pairs.clear();
                if p % 3 == 0 {
                    // Nested: each class drawn takes a prefix of one order
                    // of the siblings, its degree drawn from few.
                    for i in (1..by.len()).rev() {
                        by.swap(i, rng.below(i as u64 + 1) as usize);
                    }
                    for _ in 0..2 + rng.below(8) {
                        let class = &classes[rng.below(classes.len() as u64) as usize];
                        let d = 1 + rng.below(u64::from(siblings.min(8))) as usize;
                        let skip = if class.len() > 2 && rng.below(4) == 0 { rng.below(class.len() as u64) as usize } else { usize::MAX };
                        for (j, &t) in class.iter().enumerate() {
                            if j != skip {
                                pairs.extend(by[..d].iter().map(|&s| (t, s)));
                            }
                        }
                    }
                } else {
                    for _ in 0..1 + rng.below(if p % 3 == 1 { 3 } else { 12 }) {
                        let class = &classes[rng.below(classes.len() as u64) as usize];
                        let s = rng.below(u64::from(siblings)) as u32;
                        if rng.below(5) == 0 {
                            pairs.push((class[rng.below(class.len() as u64) as usize], s));
                        } else {
                            pairs.extend(class.iter().map(|&t| (t, s)));
                        }
                    }
                }
                pairs.sort_unstable();
                pairs.dedup();
                reorder(&mut pairs, p / 3, &mut shuffle);
                if !pairs.is_empty() {
                    let node: Vec<ChildPair> = pairs.iter().map(|&(t, s)| side_pair(side, t, s)).collect();
                    levels[root.idx()].push_internal_node(&node[..]);
                }
            }
            let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
            let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[target.idx()], side);
            // A new diagram: the scratch is checked out afresh, as a
            // contraction checks it out.
            scratch.prepare();
            let found = twin_groups(&eng, &tdd, target, root, side, &mut scratch, round % 2 == 1);
            let got = scratch_groups(&scratch);
            assert_eq!(found, !want.is_empty(), "round {round}, {side:?}");
            assert_eq!(got, want, "round {round}, {side:?}");
            seen_groups += want.len();
        }
    }
    assert!(cfg!(miri) || seen_groups > 100, "the fixtures hold twins: {seen_groups}");
}

/// Wide parent nodes most of whose pairs name nodes a parent node of one
/// pair, refined first, has left without a twin, beside none, one, two, a
/// few or many pairs of nodes still in a class: whole planted classes with
/// one sibling, or single members, which split their class. Their pairs
/// come in node order, in sibling order or shuffled. The search finds the
/// groups a listing of every node's contexts gives, on either side.
#[test]
fn wide_nodes_of_mostly_lone_nodes_are_split_by_the_rest() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(71);
    let mut shuffle = Lcg::new(72);
    let mut scratch = ContractScratch::default();
    let mut seen_groups = 0;
    for round in 0..rounds(40, 2) {
        let width = 200 + rng.below(300) as u32;
        let siblings = 2 + rng.below(if round % 2 == 0 { 4 } else { 50 }) as u32;
        // Classes of one to four nodes; the nodes of the first three
        // quarters of them each have a parent node of their own.
        let classes = random_classes(&mut rng, width, 4);
        let lone: Vec<u32> = classes[..classes.len() * 3 / 4].iter().flat_map(|c| c.iter().copied()).collect();
        let kept = &classes[classes.len() * 3 / 4..];
        for side in [ChildSide::Left, ChildSide::Right] {
            let (target, other) = side.pick((v_left, v_right), (v_right, v_left));
            let mut levels = empty_levels(&vtree, (target, width), (other, siblings));
            for &t in &lone {
                levels[root.idx()].push_internal_node(&[side_pair(side, t, rng.below(u64::from(siblings)) as u32)]);
            }
            for class in kept {
                let s = rng.below(u64::from(siblings)) as u32;
                let node: Vec<ChildPair> = class.iter().map(|&t| side_pair(side, t, s)).collect();
                levels[root.idx()].push_internal_node(&node[..]);
            }
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            for p in 0..width as usize / 8 {
                pairs.clear();
                for _ in 0..refine::SMALL_PAIRS + 1 + rng.below(60) as usize {
                    pairs.push((lone[rng.below(lone.len() as u64) as usize], rng.below(u64::from(siblings)) as u32));
                }
                let want = [0, 1, 2, 5, 20][rng.below(5) as usize];
                let mut live = 0;
                while live < want {
                    let class = &kept[rng.below(kept.len() as u64) as usize];
                    let s = rng.below(u64::from(siblings)) as u32;
                    if want - live < class.len() || rng.below(3) == 0 {
                        pairs.push((class[rng.below(class.len() as u64) as usize], s));
                        live += 1;
                    } else {
                        pairs.extend(class.iter().map(|&t| (t, s)));
                        live += class.len();
                    }
                }
                pairs.sort_unstable();
                pairs.dedup();
                reorder(&mut pairs, p, &mut shuffle);
                let node: Vec<ChildPair> = pairs.iter().map(|&(t, s)| side_pair(side, t, s)).collect();
                levels[root.idx()].push_internal_node(&node[..]);
            }
            let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
            let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[target.idx()], side);
            // A new diagram: the scratch is checked out afresh, as a
            // contraction checks it out.
            scratch.prepare();
            let found = twin_groups(&eng, &tdd, target, root, side, &mut scratch, round % 2 == 1);
            let got = scratch_groups(&scratch);
            assert_eq!(found, !want.is_empty(), "round {round}, {side:?}");
            assert_eq!(got, want, "round {round}, {side:?}");
            seen_groups += want.len();
        }
    }
    assert!(cfg!(miri) || seen_groups > 100, "the fixtures hold twins: {seen_groups}");
}

/// Wide parent nodes over one to six siblings, on planted twin classes:
/// each class a parent node names gets a set of siblings, given to all its
/// members, to all but one, to one, or split between two codes, so that
/// the classes split into their members of each code and the rest. Their
/// pairs come in node order, in sibling order, or shuffled. Parent nodes of
/// up to four siblings are split by codes, by their runs' where their pairs
/// come in node order, and wider ones by degree or by the sibling buckets.
/// The search finds the groups a listing of every node's contexts gives,
/// on either side.
#[test]
fn scattered_wide_nodes_of_few_siblings_are_split_by_codes() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(71);
    let mut scratch = ContractScratch::default();
    let (mut seen_groups, mut few, mut many) = (0, 0, 0);
    for round in 0..rounds(60, 2) {
        let width = 64 + rng.below(700) as u32;
        let siblings = 1 + rng.below(6) as u32;
        let classes = random_classes(&mut rng, width, 6);
        for side in [ChildSide::Left, ChildSide::Right] {
            let (target, other) = side.pick((v_left, v_right), (v_right, v_left));
            let mut levels = empty_levels(&vtree, (target, width), (other, siblings));
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            for p in 0..width as usize / 4 {
                pairs.clear();
                // Most parent nodes are wide.
                let draws = if p % 4 == 0 { 1 + rng.below(2) } else { 3 + rng.below(10) };
                for _ in 0..draws {
                    let class = &classes[rng.below(classes.len() as u64) as usize];
                    let code = 1 + rng.below((1u64 << siblings) - 1);
                    let set: Vec<u32> = (0..siblings).filter(|&s| code >> s & 1 == 1).collect();
                    let give = |pairs: &mut Vec<(u32, u32)>, t: u32, set: &[u32]| pairs.extend(set.iter().map(|&s| (t, s)));
                    match rng.below(5) {
                        0 => give(&mut pairs, class[rng.below(class.len() as u64) as usize], &set),
                        1 if class.len() > 2 => {
                            let skip = rng.below(class.len() as u64) as usize;
                            for (j, &t) in class.iter().enumerate() {
                                if j != skip {
                                    give(&mut pairs, t, &set);
                                }
                            }
                        }
                        2 if class.len() > 1 => {
                            // Two codes: the first half of the class gets
                            // `set`, the rest one other sibling more or less.
                            let other_set: Vec<u32> = (0..siblings).filter(|&s| (code ^ 1) >> s & 1 == 1).collect();
                            let half = class.len() / 2;
                            for &t in &class[..half] {
                                give(&mut pairs, t, &set);
                            }
                            for &t in &class[half..] {
                                give(&mut pairs, t, if other_set.is_empty() { &set } else { &other_set });
                            }
                        }
                        _ => {
                            for &t in class {
                                give(&mut pairs, t, &set);
                            }
                        }
                    }
                }
                pairs.sort_unstable();
                pairs.dedup();
                reorder(&mut pairs, p / 4, &mut rng);
                if pairs.len() > refine::SMALL_PAIRS {
                    let named: HashSet<u32> = pairs.iter().map(|&(_, s)| s).collect();
                    if named.len() <= 4 {
                        few += 1;
                    } else {
                        many += 1;
                    }
                }
                if !pairs.is_empty() {
                    let node: Vec<ChildPair> = pairs.iter().map(|&(t, s)| side_pair(side, t, s)).collect();
                    levels[root.idx()].push_internal_node(&node[..]);
                }
            }
            let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
            let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[target.idx()], side);
            scratch.prepare();
            let found = twin_groups(&eng, &tdd, target, root, side, &mut scratch, false);
            let got = scratch_groups(&scratch);
            assert_eq!(found, !want.is_empty(), "round {round}, {side:?}");
            assert_eq!(got, want, "round {round}, {side:?}");
            seen_groups += want.len();
        }
    }
    assert!(cfg!(miri) || seen_groups > 200, "the fixtures hold twins: {seen_groups}");
    assert!(cfg!(miri) || (few > 1000 && many > 200), "wide parent nodes of few and of more siblings: {few}, {many}");
}

/// Parent nodes of three and four pairs naming one or two nodes, the shapes
/// read without a sort, mixed with ones naming three nodes or more: the
/// twin groups are the nodes with equal contexts, on either side and in
/// any pair order.
#[test]
fn few_pair_parent_nodes_of_two_nodes_split_as_their_contexts_say() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(83);
    let mut scratch = ContractScratch::default();
    let (mut seen_groups, mut two_two) = (0, 0);
    for round in 0..rounds(200, 6) {
        let width = 2 + rng.below(12) as u32;
        let siblings = 1 + rng.below(3) as u32;
        for side in [ChildSide::Left, ChildSide::Right] {
            let (target, other) = side.pick((v_left, v_right), (v_right, v_left));
            let mut levels = empty_levels(&vtree, (target, width), (other, siblings));
            // Nodes 2k and 2k + 1 are twins unless a parent node of the
            // last kind below names one without the other.
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            for _ in 0..2 + rng.below(3 * width as u64) {
                pairs.clear();
                let any = |rng: &mut Lcg| rng.below(width as u64) as u32;
                let sibling = |rng: &mut Lcg| rng.below(siblings as u64) as u32;
                match rng.below(10) {
                    // Both nodes of a would-be twin pair, with the same one
                    // or two siblings each.
                    0..=7 => {
                        let a = any(&mut rng) & !1;
                        let (s0, s1) = (sibling(&mut rng), sibling(&mut rng));
                        for t in [a, a + 1] {
                            if t < width {
                                pairs.extend([(t, s0), (t, s1)]);
                            }
                        }
                    }
                    // Two nodes, or the same node twice, of up to two
                    // siblings each, or three nodes of one sibling each.
                    _ => {
                        let a = any(&mut rng);
                        let b = if rng.below(4) == 0 { a } else { any(&mut rng) };
                        for t in [a, b] {
                            for _ in 0..1 + rng.below(2) {
                                pairs.push((t, sibling(&mut rng)));
                            }
                        }
                        if rng.below(5) == 0 {
                            pairs.push((any(&mut rng), sibling(&mut rng)));
                        }
                    }
                }
                pairs.sort_unstable();
                pairs.dedup();
                for i in (1..pairs.len()).rev() {
                    pairs.swap(i, rng.below(i as u64 + 1) as usize);
                }
                let nodes: HashSet<u32> = pairs.iter().map(|&(t, _)| t).collect();
                if pairs.len() == 4 && nodes.len() == 2 {
                    two_two += 1;
                }
                if !pairs.is_empty() {
                    let node: Vec<ChildPair> = pairs.iter().map(|&(t, s)| side_pair(side, t, s)).collect();
                    levels[root.idx()].push_internal_node(&node[..]);
                }
            }
            let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
            let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[target.idx()], side);
            scratch.prepare();
            let found = twin_groups(&eng, &tdd, target, root, side, &mut scratch, false);
            let got = scratch_groups(&scratch);
            assert_eq!(found, !want.is_empty(), "round {round}, {side:?}");
            assert_eq!(got, want, "round {round}, {side:?}");
            seen_groups += want.len();
        }
    }
    assert!(cfg!(miri) || seen_groups > 100, "the fixtures hold twins: {seen_groups}");
    assert!(cfg!(miri) || two_two > 300, "parent nodes of two nodes of two siblings each: {two_two}");
}

/// A parent node of [`refine::HAND_OFF_PAIRS`] pairs or more in no order,
/// naming many siblings, ends a refinement allowed to give up; the twin
/// search then finds the groups by fingerprints, on either side.
#[test]
#[cfg_attr(miri, ignore = "the hand-off takes no path the smaller fixtures miss, at a size Miri takes hours to interpret")]
fn a_large_scattered_parent_node_leaves_the_level_to_the_fingerprints() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(29);
    let mut scratch = ContractScratch::default();
    let (width, siblings) = (4096u32, 80u32);
    // Each node pairs every sibling but two drawn at random: nodes that
    // draw the same two are twins.
    let skips: Vec<(u32, u32)> = (0..width).map(|_| (rng.below(siblings as u64) as u32, rng.below(siblings as u64) as u32)).collect();
    for side in [ChildSide::Left, ChildSide::Right] {
        let (target, other) = side.pick((v_left, v_right), (v_right, v_left));
        let mut levels = empty_levels(&vtree, (target, width), (other, siblings));
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for (t, &(a, b)) in skips.iter().enumerate() {
            pairs.extend((0..siblings).filter(|&s| s != a && s != b).map(|s| (t as u32, s)));
        }
        assert!(pairs.len() >= refine::HAND_OFF_PAIRS, "the parent node is large: {}", pairs.len());
        reorder(&mut pairs, 2, &mut rng);
        let node: Vec<ChildPair> = pairs.iter().map(|&(t, s)| side_pair(side, t, s)).collect();
        levels[root.idx()].push_internal_node(&node[..]);
        // A narrow parent node in node order splits some groups first.
        let few: Vec<ChildPair> = (0..width).step_by(3).map(|t| side_pair(side, t, 0)).collect();
        levels[root.idx()].push_internal_node(&few[..]);
        let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
        let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[target.idx()], side);
        assert!(want.len() > 100, "the fixture holds twins: {}", want.len());
        let child = tdd.levels[target.idx()].stored().map(|stored| stored.nodes());
        for hand_off in [true, false] {
            scratch.prepare();
            let found = refine::refine_context_groups(
                &tdd.levels[root.idx()],
                side,
                eng.limits(),
                &mut scratch,
                width as usize,
                refine::Start::Whole { hand_off },
                child,
            )
            .expect("refine_context_groups");
            assert_eq!(found, if hand_off { None } else { Some(true) }, "{side:?}, hand_off {hand_off}");
        }
        scratch.prepare();
        let found = twin_groups(&eng, &tdd, target, root, side, &mut scratch, false);
        let got = scratch_groups(&scratch);
        assert!(found, "{side:?}");
        assert_eq!(got, want, "{side:?}");
    }
}

/// Wide parent nodes whose pairs name many siblings, most of them only with
/// nodes a parent node of one pair has left without a twin, and at most a
/// few, or more, with nodes still in a class: planted classes given a set
/// of those siblings whole, all but one member, one member, or split
/// between two sets. Their pairs come in node order, in sibling order or
/// shuffled, on levels where most nodes are alone and where few are. The
/// nodes of a class some parent node splits off leave a last member that a
/// later parent node names. The search finds the groups a listing of every
/// node's contexts gives, on either side.
#[test]
fn wide_nodes_split_by_the_siblings_of_their_nodes_not_alone() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(83);
    let mut shuffle = Lcg::new(84);
    let mut scratch = ContractScratch::default();
    let (mut seen_groups, mut few_live, mut many_live) = (0, 0, 0);
    for round in 0..rounds(60, 3) {
        let width = 200 + rng.below(500) as u32;
        let siblings = 6 + rng.below(60) as u32;
        // The siblings the nodes still in a class are paired with: at most
        // four on most rounds, up to eight on the others.
        let live_count = (1 + rng.below(if round % 3 == 2 { 8 } else { 4 }) as usize).min(siblings as usize);
        let mut live_siblings: Vec<u32> = (0..siblings).collect();
        for i in (1..live_siblings.len()).rev() {
            live_siblings.swap(i, rng.below(i as u64 + 1) as usize);
        }
        live_siblings.truncate(live_count);
        let classes = random_classes(&mut rng, width, 5);
        // Three quarters of the classes alone on even rounds, a quarter on
        // odd ones.
        let split = if round % 2 == 0 { classes.len() * 3 / 4 } else { classes.len() / 4 };
        let lone: Vec<u32> = classes[..split].iter().flat_map(|c| c.iter().copied()).collect();
        let kept = &classes[split..];
        if lone.is_empty() || kept.is_empty() {
            continue;
        }
        for side in [ChildSide::Left, ChildSide::Right] {
            let (target, other) = side.pick((v_left, v_right), (v_right, v_left));
            let mut levels = empty_levels(&vtree, (target, width), (other, siblings));
            for &t in &lone {
                levels[root.idx()].push_internal_node(&[side_pair(side, t, rng.below(u64::from(siblings)) as u32)]);
            }
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            for p in 0..width as usize / 6 {
                pairs.clear();
                for _ in 0..refine::SMALL_PAIRS + 1 + rng.below(60) as usize {
                    pairs.push((lone[rng.below(lone.len() as u64) as usize], rng.below(u64::from(siblings)) as u32));
                }
                for _ in 0..rng.below(6) {
                    let class = &kept[rng.below(kept.len() as u64) as usize];
                    let code = 1 + rng.below((1u64 << live_count) - 1);
                    let set: Vec<u32> = (0..live_count).filter(|&j| code >> j & 1 == 1).map(|j| live_siblings[j]).collect();
                    let other_set: Vec<u32> =
                        (0..live_count).filter(|&j| (code ^ 1) >> j & 1 == 1).map(|j| live_siblings[j]).collect();
                    let give = |pairs: &mut Vec<(u32, u32)>, t: u32, set: &[u32]| pairs.extend(set.iter().map(|&s| (t, s)));
                    match rng.below(4) {
                        0 => give(&mut pairs, class[rng.below(class.len() as u64) as usize], &set),
                        1 if class.len() > 2 => {
                            let skip = rng.below(class.len() as u64) as usize;
                            for (j, &t) in class.iter().enumerate() {
                                if j != skip {
                                    give(&mut pairs, t, &set);
                                }
                            }
                        }
                        2 if class.len() > 1 && !other_set.is_empty() => {
                            let half = class.len() / 2;
                            for &t in &class[..half] {
                                give(&mut pairs, t, &set);
                            }
                            for &t in &class[half..] {
                                give(&mut pairs, t, &other_set);
                            }
                        }
                        _ => {
                            for &t in class {
                                give(&mut pairs, t, &set);
                            }
                        }
                    }
                }
                pairs.sort_unstable();
                pairs.dedup();
                reorder(&mut pairs, p, &mut shuffle);
                let live: HashSet<u32> = pairs.iter().filter(|&&(t, _)| !lone.contains(&t)).map(|&(_, s)| s).collect();
                if live.len() >= 2 && live.len() <= 4 {
                    few_live += 1;
                } else if live.len() > 4 {
                    many_live += 1;
                }
                let node: Vec<ChildPair> = pairs.iter().map(|&(t, s)| side_pair(side, t, s)).collect();
                levels[root.idx()].push_internal_node(&node[..]);
            }
            let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
            let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[target.idx()], side);
            scratch.prepare();
            let found = twin_groups(&eng, &tdd, target, root, side, &mut scratch, false);
            let got = scratch_groups(&scratch);
            assert_eq!(found, !want.is_empty(), "round {round}, {side:?}");
            assert_eq!(got, want, "round {round}, {side:?}");
            seen_groups += want.len();
        }
    }
    assert!(cfg!(miri) || seen_groups > 200, "the fixtures hold twins: {seen_groups}");
    assert!(
        cfg!(miri) || (few_live > 500 && many_live > 100),
        "wide parent nodes of few and of more siblings of nodes not alone: {few_live}, {many_live}"
    );
}

/// The screen against a reading of every parent node: a level whose parent
/// nodes repeat no sibling is `Apart`; one where a parent node names two
/// nodes with the same siblings, or one of more than
/// [`refine::SMALL_PAIRS`] pairs repeats a sibling, is `Alike`; any other
/// is `Named` and has no twin, and [`mark_named`] then marks exactly the
/// nodes some pair names.
#[test]
fn the_screen_marks_the_named_nodes_of_a_level_with_no_two_alike() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let filler = ChildPair::new(NodeIdx(LeafLabel::Pos as u32), NodeIdx(LeafLabel::One as u32));
    let mut rng = Lcg::new(31);
    let mut scratch = ContractScratch::default();
    let mut seen = [0usize; 3];
    for round in 0..rounds(600, 30) {
        let width = 1 + rng.below(40) as u32;
        let siblings = 3 + rng.below(if round % 2 == 0 { 4 } else { 60 }) as u32;
        let side = if round % 4 < 2 { ChildSide::Left } else { ChildSide::Right };
        let (target, other) = if side == ChildSide::Left { (v_left, v_right) } else { (v_right, v_left) };
        let mut levels: Vec<TddLevel> = (0..vtree.num_nodes()).map(|_| TddLevel::new()).collect();
        for (v, w) in [(target, width), (other, siblings)] {
            for _ in 0..w {
                levels[v.idx()].push_internal_node(&[filler]);
            }
        }
        let pair = |t: u32, s: u32| if side == ChildSide::Left { ChildPair::new(NodeIdx(t), NodeIdx(s)) } else { ChildPair::new(NodeIdx(s), NodeIdx(t)) };
        let mut nodes: Vec<Vec<(u32, u32)>> = Vec::new();
        for _ in 0..1 + rng.below(8) {
            let mut used: HashSet<(u32, u32)> = HashSet::new();
            let mut pairs: Vec<(u32, u32)> = Vec::new();
            let mut add = |t: u32, s: u32| {
                if used.insert((t, s)) {
                    pairs.push((t, s));
                }
            };
            if round % 3 == 2 {
                // A staircase: the i-th node it names has i + 1 siblings
                // from one start, so its nodes repeat a sibling and no two
                // are alike, unless the stray pair makes two so.
                let start = rng.below(siblings as u64) as u32;
                for i in 0..1 + rng.below(3) as u32 {
                    let t = rng.below(width as u64) as u32;
                    for j in 0..=i {
                        add(t, (start + j) % siblings);
                    }
                }
                if rng.below(4) == 0 {
                    add(rng.below(width as u64) as u32, rng.below(siblings as u64) as u32);
                }
            } else {
                for _ in 0..1 + rng.below(12) {
                    add(rng.below(width as u64) as u32, rng.below(siblings as u64) as u32);
                }
            }
            pairs.sort_unstable();
            nodes.push(pairs);
        }
        for pairs in &nodes {
            let node: Vec<ChildPair> = pairs.iter().map(|&(t, s)| pair(t, s)).collect();
            levels[root.idx()].push_internal_node(&node[..]);
        }
        let tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
        let repeats = |pairs: &[(u32, u32)]| pairs.iter().any(|a| pairs.iter().any(|b| a.1 == b.1 && a.0 != b.0));
        let alike = |pairs: &[(u32, u32)]| {
            if 2 * pairs.len() > TWIN_TABLE_START_CELLS {
                return true;
            }
            if pairs.len() > refine::SMALL_PAIRS {
                return repeats(pairs);
            }
            let mut sets: HashMap<u32, Vec<u32>> = HashMap::new();
            for &(t, s) in pairs {
                sets.entry(t).or_default().push(s);
            }
            let sets: Vec<Vec<u32>> = sets.into_values().map(|mut v| {
                v.sort_unstable();
                v
            }).collect();
            (0..sets.len()).any(|i| (i + 1..sets.len()).any(|j| sets[i] == sets[j]))
        };
        let want = if !nodes.iter().any(|p| repeats(p)) {
            Screen::Apart
        } else if nodes.iter().any(|p| alike(p)) {
            Screen::Alike
        } else {
            Screen::Named
        };
        let got = screen_twins(&tdd.levels[root.idx()], side, eng.limits(), &mut scratch).expect("screen_twins");
        assert_eq!(got, want, "round {round}, {side:?}: {nodes:?}");
        if got == Screen::Named {
            let stored = tdd.levels[root.idx()].stored().expect("a stored level");
            mark_named(stored, side, width as usize, eng.limits(), &mut scratch.twin_named).expect("mark_named");
            let named: HashSet<u32> = nodes.iter().flatten().map(|&(t, _)| t).collect();
            for t in 0..width {
                let bit = scratch.twin_named[(t / 64) as usize] >> (t % 64) & 1 == 1;
                assert_eq!(bit, named.contains(&t), "round {round}: node {t}");
            }
            assert!(listed_groups(&tdd.levels[root.idx()], &tdd.levels[target.idx()], side).is_empty(), "round {round}: twins in a Named level");
        }
        seen[got as usize] += 1;
    }
    assert!(cfg!(miri) || seen.iter().all(|&n| n > 20), "every outcome occurs: {seen:?}");
}

/// A screened search of a level the screen finds twin-free after a parent
/// node repeats a sibling ends as a refinement of the whole level does:
/// two or more nodes no pair names are listed, and every other node is
/// known named unless exactly one is not. A level whose parent nodes
/// repeat no sibling lists nothing.
#[test]
#[cfg_attr(miri, ignore = "the screened route starts at a width Miri takes long to interpret")]
fn a_screened_twin_free_level_lists_its_unnamed_nodes() {
    let eng = Engine::new();
    let vtree = Arc::clone(&crate::vtree::Home::new(Vtree::balanced(4)));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let filler = ChildPair::new(NodeIdx(LeafLabel::Pos as u32), NodeIdx(LeafLabel::One as u32));
    let mut scratch = ContractScratch::default();
    let width = NARROW_SCREENED_WIDTH as u32;
    for side in [ChildSide::Left, ChildSide::Right] {
        let (target, other) = if side == ChildSide::Left { (v_left, v_right) } else { (v_right, v_left) };
        let pair = |t: u32, s: u32| if side == ChildSide::Left { ChildPair::new(NodeIdx(t), NodeIdx(s)) } else { ChildPair::new(NodeIdx(s), NodeIdx(t)) };
        // The parent node of three pairs: nodes 0 and 1 share sibling 0,
        // and node 1 has sibling 1 too, unless they are alike; with
        // distinct siblings no parent node repeats one. One wider than the
        // sibling table's first size is taken to name two nodes alike, and
        // the level is refined.
        let wide: Vec<ChildPair> = [pair(0, 0), pair(1, 0), pair(1, 1)]
            .into_iter()
            .chain((2..TWIN_TABLE_START_CELLS as u32 / 2).map(|t| pair(t, t)))
            .collect();
        for (shape, middle) in [
            ("named", vec![pair(0, 0), pair(1, 0), pair(1, 1)]),
            ("alike", vec![pair(0, 0), pair(1, 0)]),
            ("apart", vec![pair(0, 0), pair(1, 1)]),
            ("wide", wide.clone()),
        ] {
            for unnamed in [0u32, 1, 3] {
                let mut levels: Vec<TddLevel> = (0..vtree.num_nodes()).map(|_| TddLevel::new()).collect();
                for v in [target, other] {
                    for _ in 0..width {
                        levels[v.idx()].push_internal_node(&[filler]);
                    }
                }
                // Every other node named once, by a sibling of its own; the
                // last `unnamed` nodes named by none.
                for t in 2..width - unnamed {
                    if t == width / 2 {
                        levels[root.idx()].push_internal_node(&middle[..]);
                    }
                    levels[root.idx()].push_internal_node(&[pair(t, t)]);
                }
                let mut tdd = Tdd::from_levels_unchecked(vtree.clone(), levels, TddNodeId { vtree: root, local: NodeIdx(0) });
                let want = listed_groups(&tdd.levels[root.idx()], &tdd.levels[target.idx()], side);
                let at = format!("{side:?}, {shape}, {unnamed} unnamed");
                let screened = screen_twins(&tdd.levels[root.idx()], side, eng.limits(), &mut scratch).expect("screen_twins");
                let screens = [("named", Screen::Named), ("alike", Screen::Alike), ("apart", Screen::Apart), ("wide", Screen::Alike)];
                assert_eq!(Some(screened), screens.iter().find(|s| s.0 == shape).map(|s| s.1), "{at}");
                if shape == "named" {
                    // Listed loose, the level is searched as where its
                    // loose levels are not known; listed tight, it has every
                    // node named, which the screen reads off the list.
                    let tight = unnamed == 0;
                    for loose in [vec![target.0], Vec::new()].into_iter().filter(|l| tight || !l.is_empty()) {
                        tdd.dirty.set_loose(Some(loose.clone()));
                        scratch.prepare();
                        assert!(!twin_groups(&eng, &tdd, target, root, side, &mut scratch, true), "{at}, loose {loose:?}");
                        let listed: Vec<u32> = if unnamed >= 2 { (width - unnamed..width).collect() } else { Vec::new() };
                        assert_eq!(scratch.unnamed, listed, "{at}, loose {loose:?}");
                        assert_eq!(scratch.unnamed_exact, unnamed != 1, "{at}, loose {loose:?}");
                    }
                    tdd.dirty.set_loose(None);
                }
                scratch.prepare();
                let found = twin_groups(&eng, &tdd, target, root, side, &mut scratch, true);
                assert_eq!(found, shape == "alike", "{at}");
                assert_eq!(found, !want.is_empty(), "{at}");
                // The refinement of the alike level lists them too.
                let listed: Vec<u32> = if shape != "apart" && unnamed >= 2 { (width - unnamed..width).collect() } else { Vec::new() };
                assert_eq!(scratch.unnamed, listed, "{at}");
                if shape == "named" {
                    assert_eq!(scratch.unnamed_exact, unnamed != 1, "{at}");
                    // A refinement of the whole level lists the same nodes,
                    // and knows the rest named only where the screen does.
                    let (screened, exact) = (std::mem::take(&mut scratch.unnamed), scratch.unnamed_exact);
                    scratch.prepare();
                    let child = tdd.levels[target.idx()].stored().map(|stored| stored.nodes());
                    let found = refine::refine_context_groups(
                        &tdd.levels[root.idx()],
                        side,
                        eng.limits(),
                        &mut scratch,
                        width as usize,
                        refine::Start::Whole { hand_off: true },
                        child,
                    )
                    .expect("refine_context_groups");
                    assert_eq!(found, Some(false), "{at}");
                    assert_eq!(scratch.unnamed, screened, "{at}");
                    assert!(!scratch.unnamed_exact || exact, "{at}");
                } else if shape == "apart" {
                    assert!(!scratch.unnamed_exact, "{at}");
                }
            }
        }
    }
}

/// Counted parent levels with planted twin classes: a class's coefficient
/// on a context is now and then split over records of 1 in the same parent
/// node, and every parent node's records are shuffled, so twins differ as
/// written. Some rounds give each node one context, one of them past the
/// single-entry width. The search finds the groups a listing of every
/// node's contexts, coefficients summed, gives.
#[test]
fn counted_levels_are_grouped_by_contexts_and_coefficients() {
    let eng = Engine::new();
    let vtree = Arc::new(Vtree::balanced(4));
    let root = VtreeIdx((vtree.num_nodes() - 1) as u32);
    let (v_left, v_right) = vtree.children(root);
    let mut rng = Lcg::new(41);
    let mut scratch = ContractScratch::default();
    let (mut with_groups, mut split, mut singles) = (0, 0, 0);
    for round in 0..rounds(40, 4) {
        let wide = round == 37;
        let single = wide || round % 4 == 1;
        let width = if wide { groups::SINGLE_ENTRY_MIN_WIDTH as u32 + 999 } else { 2 + rng.below(2000) as u32 };
        let siblings = 1 + rng.below(4) as u32;
        let parents = 1 + rng.below(6);
        let classes = 1 + rng.below(u64::from(width) / 3 + 1);
        let contexts: Vec<Vec<(usize, u32, u32)>> = (0..classes)
            .map(|_| {
                let k = if single { 1 } else { 1 + rng.below(3) };
                let mut ctx: Vec<_> = (0..k)
                    .map(|_| (rng.below(parents) as usize, rng.below(u64::from(siblings)) as u32, 1 + rng.below(3) as u32))
                    .collect();
                ctx.sort_unstable();
                ctx.dedup_by_key(|&mut (p, s, _)| (p, s));
                ctx
            })
            .collect();
        let mut by_parent: Vec<Vec<(ChildPair, u32)>> = vec![Vec::new(); parents as usize];
        for t in 0..width {
            for &(p, s, c) in &contexts[rng.below(classes) as usize] {
                let pair = ChildPair::new(NodeIdx(t), NodeIdx(s));
                if !single && c > 1 && rng.below(3) == 0 {
                    split += 1;
                    by_parent[p].extend((0..c).map(|_| (pair, 1)));
                } else {
                    by_parent[p].push((pair, c));
                }
            }
        }
        by_parent.retain(|records| !records.is_empty());
        for records in &mut by_parent {
            for i in (1..records.len()).rev() {
                records.swap(i, rng.below(i as u64 + 1) as usize);
            }
        }
        let mut levels = empty_levels(&vtree, (v_left, width), (v_right, siblings));
        levels[root.idx()] = TddLevel::build_counted(eng.limits(), &TddLevel::new(), by_parent.len(), |i, buf, _| {
            buf.extend_from_slice(&by_parent[i]);
            Ok(())
        })
        .expect("build_counted");
        let parent = &levels[root.idx()];
        if parent.pair_counts_column().is_none() {
            continue;
        }
        let mut listed: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new(); width as usize];
        parent.for_each_counted_node(|p, pairs, cs| {
            for (pair, &c) in pairs.iter().zip(cs) {
                listed[pair.left.0 as usize].push((p as u32, pair.right.0, c));
            }
        });
        let mut by_contexts: HashMap<Vec<(u32, u32, u32)>, Vec<u32>> = HashMap::new();
        for (t, mut ctx) in listed.into_iter().enumerate().filter(|(_, c)| !c.is_empty()) {
            ctx.sort_unstable();
            let mut summed: Vec<(u32, u32, u32)> = Vec::new();
            for (p, s, c) in ctx {
                match summed.last_mut() {
                    Some(last) if (last.0, last.1) == (p, s) => last.2 += c,
                    _ => summed.push((p, s, c)),
                }
            }
            by_contexts.entry(summed).or_default().push(t as u32);
        }
        let mut want: Vec<Vec<u32>> = by_contexts.into_values().filter(|g| g.len() > 1).collect();
        want.sort();
        let entries = ContextEntries { parent_level: parent, t1_side: ChildSide::Left, early_stop: round % 2 == 0 };
        assert!(entries.counted());
        if single {
            singles += 1;
            scratch.flat_groups.clear();
            scratch.group_starts.clear();
            let found = groups::group_single_entries(&eng, &entries, width as usize, &mut scratch)
                .expect("group_single_entries")
                .expect("one context a node is grouped by sorting");
            assert_eq!(found, !want.is_empty(), "round {round}");
            assert_eq!(if found { scratch_groups(&scratch) } else { Vec::new() }, want, "round {round}");
        }
        let found = group_twins_by_entries(&eng, &entries, width as usize, &mut scratch).expect("group_twins_by_entries");
        let got = if found { scratch_groups(&scratch) } else { Vec::new() };
        assert_eq!(got, want, "round {round}");
        with_groups += usize::from(found);
    }
    assert!(cfg!(miri) || (with_groups > 20 && split > 100 && singles >= 8),
        "with groups {with_groups}, split {split}, singles {singles}");
}
