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
use tensorloom::network::{NetworkError, TensorNetwork};
use tensorloom::path::{greedy_path, sequential_path, Path};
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
