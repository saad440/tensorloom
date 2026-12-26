# TensorLoom

[![crates.io](https://img.shields.io/crates/v/tensorloom)](https://crates.io/crates/tensorloom)
[![docs.rs](https://img.shields.io/docsrs/tensorloom)](https://docs.rs/tensorloom)

Rust Library for Tensor Network Calculations. Early development, API unstable.

**Currently:** Dense tensors with ITensor-style identity-based indices,
tensor networks built from them, network contraction planning, and
diagram rendering.

**Planned:** MPS, block-sparse symmetry, Python bindings.

## Installation

Add with `cargo add tensorloom`, or:

```toml
[dependencies]
tensorloom = "0.0.4"
```

API documentation: [docs.rs](https://docs.rs/tensorloom).

## Usage Example

Tensors contract pairwise over shared legs, and join into networks
wherever they share a leg. The network's contraction order is a plain
value: find it, inspect it, then run it.

```rust
use tensorloom::contraction::contract;
use tensorloom::index::{Arrow, Index};
use tensorloom::network::TensorNetwork;
use tensorloom::path::greedy_path;
use tensorloom::tensor::Tensor;

fn main() {
    // Define indices. Arrows are currently not fully implemented
    // and do not affect contraction.
    let i = Index::new(2, Arrow::Out);
    let j = Index::new(3, Arrow::In);
    let k = Index::new(2, Arrow::Out);
    let l = Index::new(2, Arrow::Out);

    // Build tensors from a function.
    let a = Tensor::from_fn(&[i.clone(), j.clone()], |c| (c[0] + c[1]) as f64);
    let b = Tensor::from_fn(&[j.clone(), k.clone()], |c| (c[0] * c[1]) as f64);
    let c = Tensor::from_fn(&[k.clone(), l.clone()], |c| c[0] as f64 - c[1] as f64);

    // Pairwise contraction: sums `a` and `b` over the shared leg `j`.
    let ab = contract(&a, &b);

    // Network contraction: shared legs join the tensors into a graph,
    // the greedy finder plans the cheapest order, and the network
    // collapses to its open legs [i, l].
    let mut net = TensorNetwork::new();
    net.add_tensor(a).unwrap();
    net.add_tensor(b).unwrap();
    net.add_tensor(c).unwrap();
    let path = greedy_path(&net).unwrap();
    let abc = net.contract(&path).unwrap();

    println!("{ab}");
    println!("{abc}");
}
```

## Planning contraction orders

The order in which a network's tensors merge changes the total work
enormously: contracting a 2x1000, a 1000x2 and a 2x1000 tensor takes
8 000 multiply-adds in one order and 4 000 000 in another. Plans are
plain values, and three strategies pick them:

- `Sequential` folds tensors in insertion order - the correct
  baseline.
- `Greedy` repeatedly merges the cheapest pair - fast at any size,
  usually good.
- `Optimal` finds the exact cheapest order via subset search, for
  networks of up to 12 nodes.

Every plan can be scored before it runs, so strategies can be
compared on a given network:

```rust
use tensorloom::path::{find_path, PathStrategy};

let greedy = find_path(PathStrategy::Greedy, &net).unwrap();
let optimal = find_path(PathStrategy::Optimal, &net).unwrap();

// Estimated flop counts, for comparing plans before running them.
let greedy_cost = greedy.estimated_cost(&net).unwrap();
let optimal_cost = optimal.estimated_cost(&net).unwrap();
assert!(optimal_cost <= greedy_cost);

// Run the optimal plan.
let abc = net.contract(&optimal).unwrap();
```

Planning and running can also be separated: `plan` checks a network
and a path without doing any arithmetic, and the contraction runs on
demand - one merge at a time, with the intermediate tensors
inspectable between steps, or all at once:

```rust
let path = find_path(PathStrategy::Greedy, &net).unwrap();
let mut stepped = net.plan(&path).unwrap();

// Run one merge: the intermediate lives at the step's first handle,
// the second handle is consumed.
while let Some(step) = stepped.contract_step() {
    println!("merged {step:?}, {} merges left", stepped.steps_remaining());
}

// Finish the contraction.
let abc = stepped.evaluate();
```

## Rendering diagrams

Every network can be drawn. `to_diagram` extracts its structure -
which tensor joins which leg, which legs stay open - as a small
serializable value, and renderers turn that into what you need:

```rust
use tensorloom::render::Svg;

// The network's shape as a small serializable value.
let diagram = net.to_diagram().unwrap();

// Wire listing (also the Display form).
println!("{diagram}");

// SVG drawing, written to a file. DOT export works the same way.
Svg.render_to_file(&diagram, "net.svg").unwrap();
```

## License

MIT or Apache-2.0 — See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
