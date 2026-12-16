//! A [`Path`] fixes the order in which a [`TensorNetwork`]'s nodes
//! merge: a sequence of node-handle pairs. It is plain data -
//! inspectable, cacheable, serializable (serde) - so planning
//! ([`sequential_path`], [`greedy_path`], or dispatching a
//! [`PathStrategy`] with [`find_path`]) is separable from execution
//! ([`TensorNetwork::contract`]).
//!
//! The order matters: contracting the same network in a different
//! order can change the total work by orders of magnitude. Which
//! finder to reach for is a per-network trade-off:
//! sequential is the trivial baseline, greedy is fast and usually
//! good, optimal is exact but capped at [`OPTIMAL_MAX_NODES`] nodes.
//!
//! Two conventions tie paths to execution and make plans exact:
//!
//! - Steps reference the handles handed out at construction time. When
//!   a step contracts `x` and `y`, the intermediate is stored in `x`.
//!   Later steps naming `x` contract the intermediate, while `y`'s
//!   handle is consumed and must never be referenced again.
//! - Contracting `n` nodes takes `n - 1` steps.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::network::{NetworkError, NodeId, TensorNetwork};
use crate::scalar::Scalar;

/// A contraction order: the sequence of node-pair merges.
///
/// Paths are scalar-agnostic but instance-bound: the handles refer to
/// one specific network, and [`TensorNetwork::contract`] validates a
/// path against the network it is applied to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Path {
    steps: Vec<[NodeId; 2]>,
}

impl Path {
    /// A path from raw steps, in execution order.
    pub fn new(steps: Vec<[NodeId; 2]>) -> Self {
        Path { steps }
    }

    /// The steps, in execution order.
    pub fn steps(&self) -> &[[NodeId; 2]] {
        &self.steps
    }

    /// The estimated flop count of running this path on `network`.
    ///
    /// Each step contributes the result's element count times the
    /// contraction depth - the same model [`greedy_path`] minimizes -
    /// and the step costs are summed. The path is validated first,
    /// exactly as in [`TensorNetwork::contract`]; a path that cannot
    /// execute has no cost.
    ///
    /// # Errors
    ///
    /// See [`NetworkError`].
    pub fn estimated_cost<S: Scalar>(
        &self,
        network: &TensorNetwork<S>,
    ) -> Result<u128, NetworkError> {
        // Same upfront checks as `contract`: empty network, malformed
        // structure, then the path dry run. A path that cannot
        // execute has no cost.
        if network.is_empty() {
            return Err(NetworkError::EmptyNetwork);
        }
        network.validate_structure()?;
        network.validate_path(self)?;

        // Number-free simulation, the greedy finder's shape: per-node
        // leg summaries, each step pops both handles and stores the
        // merge under x (the first input keeps the name).
        let mut live: BTreeMap<NodeId, Vec<(u64, usize)>> = BTreeMap::new();
        for (handle, tensor) in network.iter() {
            live.insert(
                handle,
                tensor
                    .indices()
                    .iter()
                    .map(|leg| (leg.id(), leg.dim()))
                    .collect(),
            );
        }
        let mut total = 0u128;
        for &[x, y] in self.steps() {
            let legs_x = live
                .remove(&x)
                .expect("internal bug: the path dry run missed an invalid step");
            let legs_y = live
                .remove(&y)
                .expect("internal bug: the path dry run missed an invalid step");
            let mut shared_dim = 1u128;
            let mut result_dim = 1u128;
            for &(id, dim) in &legs_x {
                if legs_y.iter().any(|&(other, _)| other == id) {
                    shared_dim *= dim as u128;
                } else {
                    result_dim *= dim as u128;
                }
            }
            for &(id, dim) in &legs_y {
                if !legs_x.iter().any(|&(other, _)| other == id) {
                    result_dim *= dim as u128;
                }
            }
            total += result_dim * shared_dim;
            let mut merged = legs_x;
            for (id, dim) in legs_y {
                if !merged.iter().any(|&(kept, _)| kept == id) {
                    merged.push((id, dim));
                }
            }
            live.insert(x, merged);
        }
        Ok(total)
    }
}

/// The trivial order: fold nodes in insertion order - `(n0, n1)`, then
/// `(n0, n2)`, and so on, with the first handle carrying the running
/// result.
/// Fine for chains, but its cost explodes on wide networks.
pub fn sequential_path<S: Scalar>(network: &TensorNetwork<S>) -> Result<Path, NetworkError> {
    if network.is_empty() {
        return Err(NetworkError::EmptyNetwork);
    }
    // Fold in insertion order: the first handle carries the running
    // result, every following node merges into it. The intermediate
    // keeps living at the first handle, so one constant name folds
    // the whole chain.
    let mut handles = network.iter().map(|(handle, _)| handle);
    let first = handles
        .next()
        .expect("internal bug: network checked non-empty above");
    let steps: Vec<[NodeId; 2]> = handles.map(|h| [first, h]).collect();
    Ok(Path::new(steps))
}

/// A greedy order: repeatedly contract the cheapest live pair.
///
/// Cost model per candidate pair: an estimate of the flop count,
/// `|result| * |shared|` - the result's element count times the
/// contraction depth - computed from leg ids and dimensions only.
/// Ties break on the smaller result size, then on the handles in
/// insertion order, so the same network always plans identically.
pub fn greedy_path<S: Scalar>(network: &TensorNetwork<S>) -> Result<Path, NetworkError> {
    // Fail fast on malformed structure.
    network.validate_structure()?;
    if network.is_empty() {
        return Err(NetworkError::EmptyNetwork);
    }
    // Planning is number-free: per-node leg summaries (id, dim) carry
    // everything the cost model needs, no tensor values involved.
    // BTreeMap iterates in slot order (= insertion order here), which
    // is what the tie-break leans on.
    // live: handle -> [(leg id, dim), ...] for that node.
    // Entries change as merges happen (merged = union minus shared).
    let mut live: BTreeMap<NodeId, Vec<(u64, usize)>> = BTreeMap::new();
    for (handle, tensor) in network.iter() {
        live.insert(
            handle,
            tensor
                .indices()
                .iter()
                .map(|leg| (leg.id(), leg.dim()))
                .collect(),
        );
    }
    let mut steps: Vec<[NodeId; 2]> = Vec::with_capacity(network.len() - 1);
    while live.len() > 1 {
        // Scan all pairs (x, y), x < y in insertion order. The cost of
        // contracting a pair is the same product one pairwise `contract`
        // multiplies through: result element count times contraction
        // depth. `best` compares (cost, result size, x, y)
        // lexicographically, so the same network always plans the same
        // way. u128 keeps the products overflow-free.
        let mut best: Option<(u128, u128, NodeId, NodeId)> = None;
        let keys: Vec<NodeId> = live.keys().copied().collect();
        for i in 0..keys.len() {
            for j in i + 1..keys.len() {
                let (x, y) = (keys[i], keys[j]);
                let legs_x = &live[&x];
                let legs_y = &live[&y];
                let mut shared_dim = 1u128; // product of shared legs' dims
                let mut result_dim = 1u128; // product of surviving legs' dims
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
                let candidate = (result_dim * shared_dim, result_dim, x, y);
                if best.is_none_or(|prior| candidate < prior) {
                    best = Some(candidate);
                }
            }
        }
        // Merge the pair: the result's legs are the union minus the
        // shared ids, and the intermediate is stored under x, so
        // the emitted path is exactly executable.
        let (_, _, x, y) =
            best.expect("internal bug: no pair exists while more than one node is live");
        let mut merged = live
            .remove(&x)
            .expect("internal bug: x is not in the live set");
        for (id, dim) in live
            .remove(&y)
            .expect("internal bug: y is not in the live set")
        {
            if !merged.iter().any(|&(kept, _)| kept == id) {
                merged.push((id, dim));
            }
        }
        live.insert(x, merged);
        steps.push([x, y]);
    }
    Ok(Path::new(steps))
}

/// Which planning algorithm picks the contraction order (see
/// [`find_path`]).
///
/// Plain data, serializable like [`Path`], so a planning choice can
/// be stored alongside a saved path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PathStrategy {
    /// [`sequential_path`]: fold nodes in insertion order. The
    /// trivially-correct baseline; fine for chains.
    Sequential,
    /// [`greedy_path`]: repeatedly contract the cheapest live pair.
    /// Fast at any size, usually good, but no optimality guarantee.
    Greedy,
    /// [`optimal_path`]: exact cheapest order via subset search,
    /// capped at [`OPTIMAL_MAX_NODES`] nodes. Use when the network
    /// is small and the guaranteed-best plan is worth the search.
    Optimal,
}

/// Plan a contraction order with the given strategy.
///
/// # Errors
///
/// See [`NetworkError`] and the strategy's finder.
pub fn find_path<S: Scalar>(
    strategy: PathStrategy,
    network: &TensorNetwork<S>,
) -> Result<Path, NetworkError> {
    match strategy {
        PathStrategy::Sequential => sequential_path(network),
        PathStrategy::Greedy => greedy_path(network),
        PathStrategy::Optimal => optimal_path(network),
    }
}

/// Node cap for [`optimal_path`]. The exact search keeps one dp row
/// per node subset (2^n rows) and, for each subset, considers every
/// way to split it in two (about 3^n split evaluations in total,
/// instant at 12 nodes, minutes at 20). Beyond the cap the search
/// refuses instead of silently running too long or silently falling
/// back to a heuristic. Raise only with a benchmark in hand.
pub const OPTIMAL_MAX_NODES: usize = 12;

/// The exact cheapest order: minimize the total estimated cost over
/// every possible pairwise merge order (subset dynamic programming).
///
/// # Errors
///
/// [`NetworkError::EmptyNetwork`] on an empty network,
/// [`NetworkError::NetworkTooLargeForOptimal`] above the node cap.
pub fn optimal_path<S: Scalar>(network: &TensorNetwork<S>) -> Result<Path, NetworkError> {
    // Fail fast on malformed structure and oversize before any
    // search work.
    network.validate_structure()?;
    if network.is_empty() {
        return Err(NetworkError::EmptyNetwork);
    }
    let handles: Vec<NodeId> = network.iter().map(|(handle, _)| handle).collect();
    let nodes = handles.len();
    if nodes > OPTIMAL_MAX_NODES {
        return Err(NetworkError::NetworkTooLargeForOptimal {
            nodes,
            max: OPTIMAL_MAX_NODES,
        });
    }

    // Node k <-> mask bit k, in slotmap order (= insertion order), so
    // plans are deterministic. Planning is number-free: per-node leg
    // summaries carry everything, no tensor values involved.
    let node_legs: Vec<Vec<(u64, usize)>> = network
        .iter()
        .map(|(_, tensor)| {
            tensor
                .indices()
                .iter()
                .map(|leg| (leg.id(), leg.dim()))
                .collect()
        })
        .collect();

    let full: u32 = (1u32 << nodes) - 1;
    // legs[mask] is the intermediate that contracting all of `mask`
    // collapses to: the union of the members' legs minus every leg
    // whose both carriers are inside the mask. Because every leg has
    // at most two carriers, this depends on the mask alone, which is
    // what makes the subset DP sound. size[mask] is that
    // intermediate's element count. BTreeMap keeps the per-mask leg
    // order deterministic.
    let mut legs_of: Vec<Vec<(u64, usize)>> = Vec::with_capacity(full as usize + 1);
    let mut size_of: Vec<u128> = Vec::with_capacity(full as usize + 1);
    for mask in 0..=full {
        let mut multiplicity: BTreeMap<u64, usize> = BTreeMap::new();
        let mut dims: BTreeMap<u64, usize> = BTreeMap::new();
        for k in 0..nodes {
            if mask & (1 << k) != 0 {
                for &(id, dim) in &node_legs[k] {
                    *multiplicity.entry(id).or_insert(0) += 1;
                    dims.insert(id, dim);
                }
            }
        }
        let legs: Vec<(u64, usize)> = multiplicity
            .iter()
            .filter(|&(_, &count)| count == 1)
            .map(|(&id, _)| (id, dims[&id]))
            .collect();
        let size: u128 = legs.iter().map(|&(_, dim)| dim as u128).product();
        legs_of.push(legs);
        size_of.push(size);
    }

    // dp[mask]: minimum total cost of fully contracting the set;
    // splits[mask]: the (A, B) halves that achieved that minimum -
    // the trail that the reconstruction walk follows below.
    // Sets run in ascending mask order, so both halves of every
    // split are already done, and singleton sets are free (dp starts
    // at zero).
    let mut dp = vec![0u128; full as usize + 1];
    let mut splits = vec![(0u32, 0u32); full as usize + 1];
    for mask in 1..=full {
        if mask.count_ones() < 2 {
            continue;
        }
        // Every proper non-empty submask `a` (its partner is
        // `mask ^ a`), in a fixed descending order so cost ties break
        // deterministically.
        let mut best = u128::MAX;
        let mut best_split = (0u32, 0u32);
        let mut a = (mask - 1) & mask;
        while a > 0 {
            let b = mask ^ a;
            // Contracting the two intermediates: result element count
            // (the a|b intermediate - the shared legs are exactly
            // what drops out) times contraction depth (the shared
            // legs' dim product).
            let mut shared_dim = 1u128;
            for &(id, dim) in &legs_of[a as usize] {
                if legs_of[b as usize].iter().any(|&(other, _)| other == id) {
                    shared_dim *= dim as u128;
                }
            }
            let cost = dp[a as usize] + dp[b as usize] + size_of[(a | b) as usize] * shared_dim;
            if cost < best {
                best = cost;
                best_split = (a, b);
            }
            a = (a - 1) & mask;
        }
        dp[mask as usize] = best;
        splits[mask as usize] = best_split;
    }

    // Reconstruct the step list from the argmin tree. A set's
    // intermediate lives at the first input's handle (the executor's
    // rule), so merging subsets (a, b) emits [carrier_a, carrier_b]
    // and the merged set inherits carrier_a. Post-order emission
    // means both halves are fully merged before they meet.
    fn emit(
        mask: u32,
        splits: &[(u32, u32)],
        handles: &[NodeId],
        carriers: &mut [Option<NodeId>],
        steps: &mut Vec<[NodeId; 2]>,
    ) -> NodeId {
        if let Some(handle) = carriers[mask as usize] {
            return handle;
        }
        let (a, b) = splits[mask as usize];
        let left = emit(a, splits, handles, carriers, steps);
        let right = emit(b, splits, handles, carriers, steps);
        steps.push([left, right]);
        carriers[mask as usize] = Some(left);
        left
    }
    let mut carriers: Vec<Option<NodeId>> = vec![None; full as usize + 1];
    for k in 0..nodes {
        carriers[1usize << k] = Some(handles[k]);
    }
    let mut steps: Vec<[NodeId; 2]> = Vec::with_capacity(nodes - 1);
    emit(full, &splits, &handles, &mut carriers, &mut steps);

    Ok(Path::new(steps))
}
