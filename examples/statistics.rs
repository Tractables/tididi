// scenario: docs/scenarios.md#statistics

//! A custom statistic over the stored encoding: the node with the most pairs
//! and the vtree level it sits at. Run with `cargo run --example statistics`.

fn main() -> Result<(), tididi::OperationError> {
    use tididi::{literal, xor, Tdd};
    use tididi::vtree::{Home, Vtree, VtreeIdx};

    let vtree = Home::new(Vtree::balanced(4));
    let x1 = literal(&vtree, 1)?;
    let x2 = literal(&vtree, 2)?;
    let exclusive = xor(x1.clone(), x2)?;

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

    println!("Widest literal node: {} pairs", widest_node(&x1)?.1);

    println!("Total XOR pairs: {}", exclusive.pair_count());
    println!("Satisfying assignments: {}", exclusive.model_count()?);
    Ok(())
}
