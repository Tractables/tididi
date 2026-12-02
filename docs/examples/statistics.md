<!-- scenario: docs/scenarios.md#statistics -->

# Inspect the stored circuit

Find the circuit node with the most child pairs and the vtree level where
it lives. This helps locate the largest decomposition in a stored diagram.

Run the complete program with `cargo run --example statistics`. Read the
[data model](crate::guide::model) first
if the distinction between a vtree level, a TDD node, and a child pair is new.

## Inspect an exclusive disjunction

Use a balanced vtree over four variables. The exclusive OR of its first two
variables is **(x1 ∧ ¬x2) ∨ (¬x1 ∧ x2)**. Build it with [`xor`](crate::xor),
copying `x1` so we can inspect the literal separately. A diagram on a home
stores levels only on the projection of the vtree on the variables it uses,
here x1 and x2: the circuit is one node at the vtree node over x1 and x2,
with one child pair per alternative. x3 and x4 have no level.

```rust,ignore,{class=tested-example}
use tididi::{literal, xor, Tdd};
use tididi::vtree::{Home, Vtree, VtreeIdx};

let vtree = Home::new(Vtree::balanced(4));
let x1 = literal(&vtree, 1)?;
let x2 = literal(&vtree, 2)?;
let exclusive = xor(x1.clone(), x2)?;
```

## Find the widest node

At each level, `pair_count_at(i)` reads how many pairs node `i` stores off
the node itself, without decoding its children; a leaf level or a
marginalized level holds no nodes, and `level` refuses a table level
(`OperationError::TableLevel`), which holds its counts in a table.

The helper returns `(root, 0)` if there are no stored nodes and keeps the
first maximum on ties. Its vtree node is a node of the projection;
[`home_node`](crate::vtree::Vtree::home_node) names the node of the home's
vtree it stands for.

```rust,ignore,{class=tested-example}
fn widest_node(circuit: &Tdd) -> Result<(VtreeIdx, usize), tididi::OperationError> {
    let mut best = (circuit.vtree().root(), 0usize);
    for v in circuit.vtree().bottomup() {
        let level = circuit.level(v)?;
        for i in 0..level.nodes().len() {
            let n = level.pair_count_at(i);
            if n > best.1 {
                best = (v, n);
            }
        }
    }
    Ok(best)
}

let (level, pairs) = widest_node(&exclusive)?;
println!("Widest XOR node: {pairs} pairs at vtree node {}", exclusive.vtree().home_node(level).idx());
```

Output:

```text
Widest XOR node: 2 pairs at vtree node 4
```

For comparison, a single positive literal is decided by its variable's leaf
alone, so it stores no internal node:

```rust,ignore,{class=tested-example}
println!("Widest literal node: {} pairs", widest_node(&x1)?.1);
```

Output:

```text
Widest literal node: 0 pairs
```

## Compare with total storage

The built-in [`pair_count`](crate::Tdd::pair_count) sums pairs over all stored
nodes. Compare that storage with the number of satisfying assignments:

```rust,ignore,{class=tested-example}
println!("Total XOR pairs: {}", exclusive.pair_count());
println!("Satisfying assignments: {}", exclusive.model_count()?);
```

Output:

```text
Total XOR pairs: 2
Satisfying assignments: 8
```

Exactly one of `x1` and `x2` is true, giving two choices. Each of the other
two variables is free, so the model count is 2 × 2 × 2 = 8. The two stored
pairs describe those eight assignments.

Adapt the same traversal for a histogram of node sizes or a per-level report.
The [complete program](https://github.com/Tractables/tididi/blob/v0.3.0/examples/statistics.rs)
includes the runnable entry point.
