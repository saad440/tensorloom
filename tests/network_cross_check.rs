//! Cross-check of network contraction against numpy reference data.
//!
//! The `network` fixture (`tests/fixtures/network-*.npy`) is a
//! four-tensor chain: seeded random operands and their full
//! contraction, computed once by
//! `tests/fixtures/generate_numpy_fixtures.py` with `numpy.einsum`.
//! Each subscript letter appears in at most two operands, so every leg
//! is pairwise. The reference output order `pqrs` is the canonical
//! first-appearance order of the open letters - the same rule
//! [`TensorNetwork::open_indices`] uses.
//!
//! The test rebuilds the network, contracts it along two different
//! plans (sequential and greedy), and compares both results with the
//! reference element-wise. Summation order differs between
//! implementations, so bit equality is not expected.

use ndarray::ArrayD;
use tensorloom::index::{Arrow, Index};
use tensorloom::network::{NetworkError, NodeId, TensorNetwork};
use tensorloom::path::{find_path, greedy_path, sequential_path, Path, PathStrategy};
use tensorloom::tensor::{Dense, Tensor};

/// Relative comparison bound. Independent f64 contraction paths on
/// these small shapes agree to ~1e-15; 1e-9 leaves orders of magnitude
/// of slack for differing summation orders.
const RELATIVE_TOLERANCE: f64 = 1e-9;
/// Floor for near-zero elements, where relative bounds get too strict.
const ABSOLUTE_TOLERANCE: f64 = 1e-12;


#[test]
fn network_contraction_matches_numpy_fixtures() {
    let golden = load_array("out");

    // Shared legs (a, b, c; dim 8) are each one Index cloned into its
    // two carriers - cloning is writing the same summation letter on
    // two legs, which is what the network joins on. Open legs (p, q,
    // r, s; dim 2) are fresh indices.
    let p = Index::new(2, Arrow::Out);
    let q = Index::new(2, Arrow::Out);
    let r = Index::new(2, Arrow::Out);
    let s = Index::new(2, Arrow::Out);
    let a = Index::new(8, Arrow::Out);
    let b = Index::new(8, Arrow::Out);
    let c = Index::new(8, Arrow::Out);

    let operands = [
        operand(0, &[p.clone(), a.clone()]),
        operand(1, &[a.clone(), q.clone(), b.clone()]),
        operand(2, &[b.clone(), r.clone(), c.clone()]),
        operand(3, &[c.clone(), s.clone()]),
    ];
    let expected_ids: Vec<u64> = [&p, &q, &r, &s].iter().map(|l| l.id()).collect();

    let mut network = TensorNetwork::new();
    for tensor in operands {
        network
            .add_tensor(tensor)
            .expect("operands carry no repeated legs");
    }

    // The open legs must come out in canonical first-appearance order
    // already, before any contraction.
    let open_ids: Vec<u64> = network.open_indices().iter().map(|l| l.id()).collect();
    assert_eq!(
        open_ids, expected_ids,
        "open legs are not in canonical first-appearance order"
    );

    let sequential = sequential_path(&network).expect("chain network plans");
    let from_sequential = network
        .clone()
        .contract(&sequential)
        .expect("valid path executes");

    let greedy = greedy_path(&network).expect("chain network plans");
    let from_greedy = network.contract(&greedy).expect("valid path executes");

    for (name, result) in [("sequential", &from_sequential), ("greedy", &from_greedy)] {
        let got_ids: Vec<u64> = result.indices().iter().map(|l| l.id()).collect();
        assert_eq!(
            got_ids, expected_ids,
            "{name}: result leg order disagrees with the canonical order"
        );

        assert_close(name, result.storage().as_array(), &golden);
    }
}

/// Serialization round trip: the plan is a value that outlives the
/// process - plan once, store it, reload it, run it. The greedy plan
/// goes to JSON and back, the reloaded path must be the same data and
/// still execute to the numpy reference result. A reloaded path is
/// untrusted input, so a tampered (truncated) path must be rejected by
/// the executor's validation - never silently under-contracted.
#[test]
fn reloaded_paths_round_trip_and_stay_executable() {
    let golden = load_array("out");

    let p = Index::new(2, Arrow::Out);
    let q = Index::new(2, Arrow::Out);
    let r = Index::new(2, Arrow::Out);
    let s = Index::new(2, Arrow::Out);
    let a = Index::new(8, Arrow::Out);
    let b = Index::new(8, Arrow::Out);
    let c = Index::new(8, Arrow::Out);

    let mut network = TensorNetwork::new();
    for tensor in [
        operand(0, &[p.clone(), a.clone()]),
        operand(1, &[a.clone(), q.clone(), b.clone()]),
        operand(2, &[b.clone(), r.clone(), c.clone()]),
        operand(3, &[c.clone(), s.clone()]),
    ] {
        network
            .add_tensor(tensor)
            .expect("operands carry no repeated legs");
    }

    // `contract` consumes the network, and the tamper check below
    // needs one more copy of it.
    let tampered_network = network.clone();

    let plan = greedy_path(&network).expect("chain network plans");
    let text = serde_json::to_string(&plan).expect("paths serialize");
    let reloaded: Path = serde_json::from_str(&text).expect("paths deserialize");

    // The round trip is lossless: the reloaded plan is the same data.
    assert_eq!(reloaded, plan, "json round trip changed the plan");

    // ...and still executable: the cached plan, run later, contracts
    // to the same reference result.
    let result = network.contract(&reloaded).expect("reloaded path executes");
    let expected_ids: Vec<u64> = [&p, &q, &r, &s].iter().map(|l| l.id()).collect();
    let got_ids: Vec<u64> = result.indices().iter().map(|l| l.id()).collect();
    assert_eq!(
        got_ids, expected_ids,
        "reloaded path: result leg order disagrees with the canonical order"
    );
    assert_close("reloaded", result.storage().as_array(), &golden);

    // Trust boundary: a path from a file is data, not code. Dropping a
    // step must surface as a validation error, not a shorter
    // contraction.
    let truncated = Path::new(reloaded.steps()[..1].to_vec());
    assert!(
        matches!(
            tampered_network.contract(&truncated),
            Err(NetworkError::PathLengthMismatch { .. })
        ),
        "a truncated path must fail validation, not execute"
    );
}

/// Load one operand fixture (subscript letter `pa`, `aqb`, `brc` or
/// `cs`) and attach its index list. The fixture's storage order must
/// match the order of `indices` (axis k = leg k), which is how the
/// generator writes it; the expected shape is the dims of `indices`.
fn operand(part: usize, indices: &[Index]) -> Tensor<f64> {
    let letter = (b'a' + part as u8) as char;
    let data = load_array(&letter.to_string());
    let expected: Vec<usize> = indices.iter().map(|l| l.dim()).collect();
    assert_eq!(
        data.shape(),
        &expected[..],
        "operand {letter}: fixture shape {:?} disagrees with the index list {:?}",
        data.shape(),
        expected,
    );
    Tensor::new(indices.to_vec(), Dense::from_array(data))
        .expect("fixture shape matches the index list")
}

/// Read one reference array from `tests/fixtures/`.
fn load_array(part: &str) -> ArrayD<f64> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("network-{part}.npy"));
    ndarray_npy::read_npy(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()))
}

/// Element-wise relative comparison against the reference array. One
/// helper so every comparison in this file shares the same tolerances.
fn assert_close(name: &str, got: &ArrayD<f64>, expected: &ArrayD<f64>) {
    assert_eq!(
        got.shape(),
        expected.shape(),
        "{name}: result shape {:?} disagrees with the reference shape {:?}",
        got.shape(),
        expected.shape(),
    );
    for (flat, (got_elem, expected_elem)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            approx::relative_eq!(
                got_elem,
                expected_elem,
                epsilon = ABSOLUTE_TOLERANCE,
                max_relative = RELATIVE_TOLERANCE,
            ),
            "{name}, element {flat}: got {got_elem}, expected {expected_elem}",
        );
    }
}

/// The exact finder: on the fixture chain it plans no worse than
/// greedy and executes to the golden result; on a small irregular
/// network its cost equals the brute-force minimum over every
/// possible plan; above the node cap it refuses with the typed
/// error instead of exploding or silently falling back.
#[test]
fn optimal_path_matches_brute_force_and_refuses_oversize() {
    let golden = load_array("out");

    let p = Index::new(2, Arrow::Out);
    let q = Index::new(2, Arrow::Out);
    let r = Index::new(2, Arrow::Out);
    let s = Index::new(2, Arrow::Out);
    let a = Index::new(8, Arrow::Out);
    let b = Index::new(8, Arrow::Out);
    let c = Index::new(8, Arrow::Out);

    let mut network = TensorNetwork::new();
    for tensor in [
        operand(0, &[p.clone(), a.clone()]),
        operand(1, &[a.clone(), q.clone(), b.clone()]),
        operand(2, &[b.clone(), r.clone(), c.clone()]),
        operand(3, &[c.clone(), s.clone()]),
    ] {
        network
            .add_tensor(tensor)
            .expect("operands carry no repeated legs");
    }

    let greedy = find_path(PathStrategy::Greedy, &network).expect("chain network plans");
    let optimal = find_path(PathStrategy::Optimal, &network).expect("chain network plans");
    let greedy_cost = greedy.estimated_cost(&network).expect("valid path costs");
    let optimal_cost = optimal.estimated_cost(&network).expect("valid path costs");
    assert!(
        optimal_cost <= greedy_cost,
        "exact search cost {optimal_cost} must not be worse than greedy cost {greedy_cost}"
    );

    // The optimal plan executes to the golden result, legs in
    // canonical order.
    let expected_ids: Vec<u64> = network.open_indices().iter().map(|l| l.id()).collect();
    let result = network.contract(&optimal).expect("optimal path executes");
    let got_ids: Vec<u64> = result.indices().iter().map(|l| l.id()).collect();
    assert_eq!(
        got_ids, expected_ids,
        "optimal path: result leg order disagrees with the canonical order"
    );
    assert_close("optimal", result.storage().as_array(), &golden);

    // Exactness: the DP cost equals the cheapest of all plans,
    // enumerated by brute force on a small irregular network.
    let sample = sample_network();
    let brute_min = brute_force_costs(&sample)
        .into_iter()
        .min()
        .expect("a small network has plans");
    let plan = find_path(PathStrategy::Optimal, &sample).expect("5 nodes plan");
    let cost = plan.estimated_cost(&sample).expect("valid path costs");
    assert_eq!(
        cost, brute_min,
        "exact DP cost disagrees with the brute-force minimum"
    );

    // The cap refuses before any search work: 13 nodes, no
    // exponential blowup, no silent fallback to a heuristic.
    let mut big = TensorNetwork::<f64>::new();
    let mut prev = Index::new(2, Arrow::Out);
    for _ in 0..13 {
        let next = Index::new(2, Arrow::Out);
        let tensor = Tensor::from_fn(&[prev.clone(), next.clone()], |_| 0.0);
        big.add_tensor(tensor)
            .expect("chain tensors carry distinct legs");
        prev = next;
    }
    assert!(matches!(
        find_path(PathStrategy::Optimal, &big),
        Err(NetworkError::NetworkTooLargeForOptimal { .. })
    ));
}

/// A fixed 5-node network with irregular shapes: four shared legs of
/// differing dims join the tensors, four open legs survive. Small
/// enough to brute-force every plan; rich enough that greedy is not
/// obviously optimal.
fn sample_network() -> TensorNetwork<f64> {
    let open = [
        Index::new(3, Arrow::Out),
        Index::new(2, Arrow::Out),
        Index::new(2, Arrow::Out),
        Index::new(3, Arrow::Out),
    ];
    let s0 = Index::new(4, Arrow::Out);
    let s1 = Index::new(5, Arrow::Out);
    let s2 = Index::new(6, Arrow::Out);
    let s3 = Index::new(4, Arrow::Out);

    let mut network = TensorNetwork::<f64>::new();
    for dims in [
        vec![open[0].clone(), s0.clone()],
        vec![s0.clone(), s1.clone(), open[1].clone()],
        vec![s1.clone(), s2.clone()],
        vec![s2.clone(), s3.clone(), open[2].clone()],
        vec![s3.clone(), open[3].clone()],
    ] {
        let tensor = Tensor::from_fn(&dims, |_| 0.0);
        network
            .add_tensor(tensor)
            .expect("the sample carries no repeated legs");
    }
    network
}

/// The cost of every possible pairwise plan, by brute force:
/// recursively contract every ordered pair of live nodes, simulating
/// the same first-handle rule the executor applies (the result lives
/// at the first input's handle). Exponential - tiny networks only.
fn brute_force_costs(network: &TensorNetwork<f64>) -> Vec<u128> {
    fn recurse(live: &[(NodeId, Vec<(u64, usize)>)], cost: u128, out: &mut Vec<u128>) {
        if live.len() == 1 {
            out.push(cost);
            return;
        }
        for i in 0..live.len() {
            for j in 0..live.len() {
                if i == j {
                    continue;
                }
                let x = live[i].0;
                let legs_x = &live[i].1;
                let legs_y = &live[j].1;
                let mut shared_dim = 1u128;
                let mut result_dim = 1u128;
                for &(id, dim) in legs_x {
                    if legs_y.iter().any(|&(other, _)| other == id) {
                        shared_dim *= dim as u128;
                    } else {
                        result_dim *= dim as u128;
                    }
                }
                for &(id, dim) in legs_y {
                    if !legs_x.iter().any(|&(other, _)| other == id) {
                        result_dim *= dim as u128;
                    }
                }
                let mut merged = legs_x.clone();
                for &(id, dim) in legs_y {
                    if !merged.iter().any(|&(kept, _)| kept == id) {
                        merged.push((id, dim));
                    }
                }
                // The result lives at x (first input). Rebuild the
                // live list without j, with x's entry replaced.
                let mut next = Vec::with_capacity(live.len() - 1);
                for (k, entry) in live.iter().enumerate() {
                    if k == j {
                        continue;
                    }
                    if k == i {
                        next.push((x, merged.clone()));
                    } else {
                        next.push(entry.clone());
                    }
                }
                recurse(&next, cost + result_dim * shared_dim, out);
            }
        }
    }

    let live: Vec<(NodeId, Vec<(u64, usize)>)> = network
        .iter()
        .map(|(handle, tensor)| {
            (
                handle,
                tensor
                    .indices()
                    .iter()
                    .map(|leg| (leg.id(), leg.dim()))
                    .collect(),
            )
        })
        .collect();
    let mut out = Vec::new();
    recurse(&live, 0, &mut out);
    out
}

/// Lazy execution: `plan` validates before any arithmetic, stepping
/// runs the merges one at a time with the intermediates inspectable,
/// and `evaluate` lands exactly where the eager executor lands - the
/// numpy reference, legs in canonical order. A truncated path is
/// rejected at `plan` time, before any tensor has moved, because
/// planning is the trust boundary.
#[test]
fn lazy_plan_steps_to_the_reference_result() {
    let golden = load_array("out");

    let p = Index::new(2, Arrow::Out);
    let q = Index::new(2, Arrow::Out);
    let r = Index::new(2, Arrow::Out);
    let s = Index::new(2, Arrow::Out);
    let a = Index::new(8, Arrow::Out);
    let b = Index::new(8, Arrow::Out);
    let c = Index::new(8, Arrow::Out);

    let mut network = TensorNetwork::new();
    for tensor in [
        operand(0, &[p.clone(), a.clone()]),
        operand(1, &[a.clone(), q.clone(), b.clone()]),
        operand(2, &[b.clone(), r.clone(), c.clone()]),
        operand(3, &[c.clone(), s.clone()]),
    ] {
        network
            .add_tensor(tensor)
            .expect("operands carry no repeated legs");
    }

    // Step through the plan manually: each call runs one merge, the
    // countdown matches the plan, the consumed second input is gone,
    // and the intermediate accumulates at the first handle. The last
    // call reports `None` - nothing left to run.
    let path = greedy_path(&network).expect("chain network plans");
    let total = path.steps().len();
    let mut stepped = network.plan(&path).expect("valid path plans");
    for (done, step) in path.steps().iter().enumerate() {
        assert_eq!(stepped.steps_remaining(), total - done);
        let [x, y] = *step;
        assert_eq!(stepped.contract_step(), Some([x, y]));
        assert!(stepped.get(y).is_none(), "consumed handle must be gone");
        assert!(stepped.get(x).is_some(), "the intermediate lives at x");
    }
    assert_eq!(stepped.steps_remaining(), 0);
    assert_eq!(stepped.contract_step(), None, "no steps left");

    // The fully stepped plan evaluates to the reference result.
    let result = stepped.evaluate();
    let expected_ids: Vec<u64> = [&p, &q, &r, &s].iter().map(|l| l.id()).collect();
    let got_ids: Vec<u64> = result.indices().iter().map(|l| l.id()).collect();
    assert_eq!(
        got_ids, expected_ids,
        "stepped plan: result leg order disagrees with the canonical order"
    );
    assert_close("stepped", result.storage().as_array(), &golden);

    // Trust boundary, moved to plan time: a path from a file is data,
    // not code. Dropping a step must surface as a validation error
    // before any arithmetic - never a shorter contraction. A fresh
    // network, because `plan` consumed the first one.
    let truncated = Path::new(path.steps()[..1].to_vec());
    let mut replay = TensorNetwork::new();
    for tensor in [
        operand(0, &[p.clone(), a.clone()]),
        operand(1, &[a.clone(), q.clone(), b.clone()]),
        operand(2, &[b.clone(), r.clone(), c.clone()]),
        operand(3, &[c.clone(), s.clone()]),
    ] {
        replay
            .add_tensor(tensor)
            .expect("operands carry no repeated legs");
    }
    assert!(
        matches!(
            replay.plan(&truncated),
            Err(NetworkError::PathLengthMismatch { .. })
        ),
        "a truncated path must fail planning, not execute"
    );
}
