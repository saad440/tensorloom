//! Tensor networks: tensors joined by shared leg identity.
//!
//! A [`TensorNetwork`] holds tensors as graph nodes ([`NodeId`]). The
//! joins are derived, never stored. An [`Index`] whose id occurs on
//! two nodes connects them (an internal leg, summed on contraction),
//! and an id occurring on one node only is an open leg and survives
//! contraction. Legs on three or more nodes are rejected up front
//! (see [`NetworkError::HyperedgeNotSupported`]).
//!
//! Planning is separate from execution for contraction.
//! A [`Path`] produced by
//! [`sequential_path`](crate::path::sequential_path) or
//! [`greedy_path`](crate::path::greedy_path) sets the order in which
//! node pairs merge, and [`TensorNetwork::contract`] runs it as
//! pairwise [`crate::contraction::contract`] calls. Alternatively,
//! [`TensorNetwork::plan`] hands back a [`LazyContraction`]: the same
//! validated plan, held ready to run step by step or all at once.

use std::collections::{BTreeMap, HashMap, HashSet};

use slotmap::SlotMap;
use thiserror::Error;

use crate::diagram::{Diagram, DiagramEdge, DiagramNode};
use crate::index::Index;
use crate::lazy::LazyContraction;
use crate::path::Path;
use crate::scalar::Scalar;
use crate::tensor::Tensor;

slotmap::new_key_type! {
    /// Handle to one tensor inside a [`TensorNetwork`].
    /// A handle stays valid until its node is contracted away as the
    /// second input of a step (see [`Path`](crate::path::Path)).
    pub struct NodeId;
}

/// Errors raised when building or contracting a [`TensorNetwork`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NetworkError {
    /// The network holds no tensors, so there is nothing to plan for
    /// or to contract.
    #[error("the network holds no tensors")]
    EmptyNetwork,

    /// A tensor carries the same leg id twice. Self-contractions (a
    /// tensor joined to itself) are not supported yet.
    #[error("a tensor carries leg {id} more than once")]
    DuplicateLegInTensor {
        /// The repeated leg id.
        id: u64,
    },

    /// A leg id occurs on more than two nodes. Pairwise contraction
    /// would sum it before all carriers have contributed, so such
    /// networks are rejected before any arithmetic runs.
    #[error("leg {id} occurs on {multiplicity} nodes; only pairwise legs are supported")]
    HyperedgeNotSupported {
        /// The offending leg id.
        id: u64,
        /// How many nodes carry the leg.
        multiplicity: usize,
    },

    /// The path references a node handle the network does not contain.
    #[error("path references node {node:?}, which is not in the network")]
    UnknownNode {
        /// The unknown node handle.
        node: NodeId,
    },

    /// The path references a node that an earlier step contracted away.
    /// Every step's second input loses its identity. Only the first
    /// input's handle lives on as the intermediate's name.
    #[error("path references node {node:?} after it was contracted away")]
    NodeConsumed {
        /// The consumed node handle.
        node: NodeId,
    },

    /// The path has the wrong number of steps: contracting a network
    /// of `n` nodes takes `n - 1` pairwise merges.
    #[error("path has {actual} steps, but {expected} are needed for this network")]
    PathLengthMismatch {
        /// Number of steps required (node_count - 1).
        expected: usize,
        /// Number of steps the path carries.
        actual: usize,
    },

    /// The path contracts a node with itself in one step. Such a step
    /// has no meaningful merge. A node cannot pair its own legs.
    #[error("path contracts node {node:?} with itself")]
    ContractsWithItself {
        /// The node named on both sides of one step.
        node: NodeId,
    },

    /// The exact search behind
    /// [`crate::path::PathStrategy::Optimal`] refuses networks above
    /// its node cap (see [`crate::path::OPTIMAL_MAX_NODES`]). It will
    /// not silently run an exponential search, nor silently fall
    /// back to a heuristic.
    #[error("optimal path search is capped at {max} nodes, network has {nodes}")]
    NetworkTooLargeForOptimal {
        /// Number of nodes in the network.
        nodes: usize,
        /// The cap ([`crate::path::OPTIMAL_MAX_NODES`]).
        max: usize,
    },
}

/// A collection of tensors joined by shared leg identity.
///
/// The graph structure is derived from the nodes' leg lists, so
/// that construction cannot desynchronize structure and data.
#[derive(Debug, Clone)]
pub struct TensorNetwork<S: Scalar> {
    nodes: SlotMap<NodeId, Tensor<S>>,
}

impl<S: Scalar> Default for TensorNetwork<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Scalar> TensorNetwork<S> {
    /// An empty network.
    pub fn new() -> Self {
        TensorNetwork {
            // slotmap's `new()` exists only for `DefaultKey`.
            // Custom key types construct with `with_key()`.
            nodes: SlotMap::<NodeId, Tensor<S>>::with_key(),
        }
    }

    /// Add `tensor` as a node and return its handle.
    ///
    /// To share a leg with an existing node, pass a clone of one of
    /// its indices. That is what joins the nodes. Errors with
    /// [`NetworkError::DuplicateLegInTensor`] if the tensor repeats one
    /// of its own leg ids.
    pub fn add_tensor(&mut self, tensor: Tensor<S>) -> Result<NodeId, NetworkError> {
        // Check before inserting so that a rejected tensor is not left
        // inside the network. A repeated id would join the tensor to
        // itself - a self-contraction, which `contract` cannot pair.
        // Ids are unique per leg, so `seen` fails exactly on the
        // second copy.
        let mut seen = HashSet::new();
        for leg in tensor.indices() {
            if !seen.insert(leg.id()) {
                return Err(NetworkError::DuplicateLegInTensor { id: leg.id() });
            }
        }
        Ok(self.nodes.insert(tensor))
    }

    /// The tensor stored at `node`, if present.
    pub fn get(&self, node: NodeId) -> Option<&Tensor<S>> {
        self.nodes.get(node)
    }

    /// The number of nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True when the network holds no tensors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Iterate over all nodes in insertion order, alongside their
    /// handles. Insertion order because currently we do not go
    /// beyond the first generation of the slotmap.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &Tensor<S>)> {
        self.nodes.iter()
    }

    /// The open legs: leg ids occurring on exactly one node, in
    /// canonical order - first appearance while scanning nodes in
    /// insertion order and each node's legs in storage order.
    ///
    /// Contraction returns its result with same legs in same order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensorloom::index::{Arrow, Index};
    /// use tensorloom::network::TensorNetwork;
    /// use tensorloom::tensor::Tensor;
    ///
    /// let i = Index::new(2, Arrow::Out);
    /// let j = Index::new(3, Arrow::In);
    /// let k = Index::new(4, Arrow::Out);
    /// let mut net = TensorNetwork::new();
    /// net.add_tensor(Tensor::from_fn(&[i.clone(), j.clone()], |_| 0.0)).unwrap();
    /// net.add_tensor(Tensor::from_fn(&[j.clone(), k.clone()], |_| 0.0)).unwrap();
    ///
    /// // j occurs on both tensors (internal); i and k occur once.
    /// // Open legs come back in first-appearance order.
    /// let open = net.open_indices();
    /// assert_eq!(open.len(), 2);
    /// assert_eq!(open[0].id(), i.id());
    /// assert_eq!(open[1].id(), k.id());
    /// ```
    pub fn open_indices(&self) -> Vec<Index> {
        // 1. Multiplicity per id across the network.
        let multiplicity = self.leg_multiplicities();
        // 2. Keep the multiplicity-1 indices. Each occurs exactly once,
        //    so the scan order itself (nodes by insertion, legs by
        //    storage position) already is the canonical order.
        let mut open = Vec::new();
        for node in self.nodes.values() {
            for leg in node.indices() {
                if multiplicity[&leg.id()] == 1 {
                    open.push(leg.clone());
                }
            }
        }
        open
    }

    /// Multiplicity of each leg id across the whole network: how many
    /// legs carry it, over all nodes.
    ///
    /// Derived per call from the leg lists - the single source of truth.
    /// If a cache is ever needed, it would be added inside this function,
    /// behind the same signature, so that callers stay unchanged.
    /// BTreeMap so iteration order is deterministic.
    pub(crate) fn leg_multiplicities(&self) -> BTreeMap<u64, usize> {
        let mut multiplicity: BTreeMap<u64, usize> = BTreeMap::new();
        for node in self.nodes.values() {
            for leg in node.indices() {
                *multiplicity.entry(leg.id()).or_insert(0) += 1;
            }
        }
        multiplicity
    }

    /// Reject malformed structure up front:
    /// - ids repeated inside a node.
    /// - ids carried by more than two nodes.
    ///
    /// `add_tensor` already rejects within-tensor duplicates at build time.
    /// This re-checks them so validity holds for a network however it was assembled.
    pub(crate) fn validate_structure(&self) -> Result<(), NetworkError> {
        // 1. Within-tensor duplicates (self-contractions). Checked per
        //    node - a different question than the network-wide
        //    multiplicity below, so it keeps its own pass.
        //    `add_tensor` already rejects them at build time. This
        //    re-checks so validity holds however the network was
        //    assembled.
        for node in self.nodes.values() {
            let mut seen = HashSet::new();
            for leg in node.indices() {
                if !seen.insert(leg.id()) {
                    return Err(NetworkError::DuplicateLegInTensor { id: leg.id() });
                }
            }
        }
        // 2. Legs on more than two nodes: a leg shared by exactly two
        //    nodes is the normal internal leg, summed when its two
        //    carriers meet in one pairwise contraction. Three or more
        //    carriers would be summed before all of them contributed,
        //    so the network is rejected here instead of computing a
        //    wrong value. BTreeMap iteration makes the error that
        //    surfaces first deterministic (the smallest offending id).
        for (id, count) in self.leg_multiplicities() {
            if count > 2 {
                return Err(NetworkError::HyperedgeNotSupported {
                    id,
                    multiplicity: count,
                });
            }
        }
        Ok(())
    }

    /// Contract the whole network down to one tensor, following `path`.
    ///
    /// The path must take the network from `n` nodes to one in `n - 1`
    /// steps, referencing only live nodes (see
    /// [`crate::path::Path`]). The result carries the open legs in
    /// canonical order (see [`TensorNetwork::open_indices`]).
    /// [`TensorNetwork::plan`] runs the same validation and hands back
    /// a steppable [`LazyContraction`] instead.
    ///
    /// # Errors
    ///
    /// See [`NetworkError`]. All validation - empty network, malformed
    /// structure, invalid path - happens before any arithmetic runs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensorloom::index::{Arrow, Index};
    /// use tensorloom::network::TensorNetwork;
    /// use tensorloom::path::Path;
    /// use tensorloom::tensor::Tensor;
    ///
    /// let i = Index::new(2, Arrow::Out);
    /// let j = Index::new(3, Arrow::In);
    /// let k = Index::new(4, Arrow::Out);
    /// let mut net = TensorNetwork::new();
    /// let a = net
    ///     .add_tensor(Tensor::from_fn(&[i.clone(), j.clone()], |c| {
    ///         (c[0] + 2 * c[1]) as f64
    ///     }))
    ///     .unwrap();
    /// let b = net
    ///     .add_tensor(Tensor::from_fn(&[j.clone(), k.clone()], |c| {
    ///         c[0] as f64 - c[1] as f64
    ///     }))
    ///     .unwrap();
    ///
    /// // One step: merge a and b. The result is exactly
    /// // contraction::contract of the two tensors, with legs in
    /// // canonical order [i, k].
    /// let result = net.contract(&Path::new(vec![[a, b]])).unwrap();
    /// assert_eq!(result.rank(), 2);
    /// assert_eq!(result.indices()[0].id(), i.id());
    /// assert_eq!(result.indices()[1].id(), k.id());
    /// assert_eq!(result.storage().as_array()[[0, 0]], 10.0);
    /// ```
    pub fn contract(self, path: &Path) -> Result<Tensor<S>, NetworkError> {
        // Plan, then run: the merge loop and the canonical reorder
        // live only in `LazyContraction::evaluate`, so the eager API
        // and the steppable one share a single executor and cannot
        // drift apart.
        Ok(self.plan(path)?.evaluate())
    }

    /// Plan this network's contraction along `path`, without running it.
    ///
    /// Validates everything that can fail - empty network, malformed
    /// structure, an unexecutable path - before any arithmetic runs,
    /// then returns a [`LazyContraction`] holding the tensors and the
    /// plan. Execution happens explicitly: step by step with
    /// [`LazyContraction::contract_step`], or all at once with
    /// [`LazyContraction::evaluate`]. [`TensorNetwork::contract`] is
    /// exactly `plan` plus `evaluate`.
    ///
    /// Consumes the network: a planned contraction owns its tensors.
    ///
    /// # Errors
    ///
    /// See [`NetworkError`]. Every failure surfaces here, before any
    /// arithmetic runs.
    pub fn plan(self, path: &Path) -> Result<LazyContraction<S>, NetworkError> {
        // 1. Up-front validation, all of it before any arithmetic: the
        //    same checks `contract` runs, at the same boundary. Paths
        //    are data that may arrive from elsewhere (a cache, a file),
        //    so they are checked before any tensor moves.
        if self.nodes.is_empty() {
            return Err(NetworkError::EmptyNetwork);
        }
        self.validate_structure()?;
        // canonical: the result's required leg order (open legs, first
        // appearance). A property of the original network - stashed
        // here because the live map cannot recover it once merges have
        // reshuffled legs.
        let canonical = self.open_indices();
        self.validate_path(path)?;
        // 2. Hand the tensors over: the planned contraction owns them.
        //    Every step was dry-run above, so the remaining execution
        //    cannot fail on caller input.
        let live: HashMap<NodeId, Tensor<S>> = self.nodes.into_iter().collect();
        Ok(LazyContraction::new(live, canonical, path.clone()))
    }

    /// Dry-run the path over handles only: the right number of steps,
    /// every handle known, none referenced after its node was consumed
    /// as a step's second input. Catches a step contracting a node
    /// with itself, too.
    pub(crate) fn validate_path(&self, path: &Path) -> Result<(), NetworkError> {
        let expected = self.nodes.len() - 1;
        let actual = path.steps().len();
        if actual != expected {
            return Err(NetworkError::PathLengthMismatch { expected, actual });
        }
        // Extinction replay: a handle dies when it is the second input
        // of a step; the first input lives on as the intermediate's
        // name. References to dead handles are what the executor would
        // otherwise trip over.
        let mut consumed: HashSet<NodeId> = HashSet::new();
        for &[x, y] in path.steps() {
            if !self.nodes.contains_key(x) {
                return Err(NetworkError::UnknownNode { node: x });
            }
            if !self.nodes.contains_key(y) {
                return Err(NetworkError::UnknownNode { node: y });
            }
            if x == y {
                return Err(NetworkError::ContractsWithItself { node: x });
            }
            if consumed.contains(&x) {
                return Err(NetworkError::NodeConsumed { node: x });
            }
            if consumed.contains(&y) {
                return Err(NetworkError::NodeConsumed { node: y });
            }
            consumed.insert(y);
        }
        Ok(())
    }

    /// Find an order with [`crate::path::greedy_path`] and run it.
    pub fn contract_greedy(self) -> Result<Tensor<S>, NetworkError> {
        let path = crate::path::greedy_path(&self)?;
        self.contract(&path)
    }

    /// The network's shape as a [`Diagram`]: a pure description with
    /// no tensors and no node handles, safe to store, reload, and
    /// render in another process.
    ///
    /// Nodes are named `n0`, `n1`, ... in insertion order. Legs are
    /// labeled `e0`, `e1`, ... by first appearance while scanning
    /// nodes in insertion order and each node's legs in storage
    /// order. Each edge carries its leg's dimension; its endpoints
    /// name the one (open leg) or two (internal leg) nodes carrying
    /// that leg id. The open legs, read by ascending label, are
    /// exactly the canonical open-leg order of
    /// [`TensorNetwork::open_indices`].
    ///
    /// # Errors
    ///
    /// See [`NetworkError`]. An empty network and malformed
    /// structure are rejected here, so only well-formed networks
    /// produce diagrams.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensorloom::index::{Arrow, Index};
    /// use tensorloom::network::TensorNetwork;
    /// use tensorloom::tensor::Tensor;
    ///
    /// let i = Index::new(2, Arrow::Out);
    /// let j = Index::new(3, Arrow::In);
    /// let mut net = TensorNetwork::new();
    /// net.add_tensor(Tensor::from_fn(&[i.clone(), j.clone()], |_| 0.0)).unwrap();
    /// net.add_tensor(Tensor::from_fn(&[j.clone()], |_| 0.0)).unwrap();
    ///
    /// // Nodes are named in insertion order; legs are labeled by
    /// // first appearance: i comes first (open), j second (it
    /// // joins both nodes).
    /// let diagram = net.to_diagram().unwrap();
    /// assert_eq!(diagram.nodes()[0].name, "n0");
    /// assert_eq!(diagram.nodes()[1].name, "n1");
    /// assert_eq!(diagram.edges()[0].label, "e0");
    /// assert_eq!(diagram.edges()[0].endpoints, vec!["n0".to_string()]);
    /// assert_eq!(diagram.edges()[1].label, "e1");
    /// assert_eq!(diagram.edges()[1].endpoints, vec!["n0".to_string(), "n1".to_string()]);
    ///
    /// // The open edges, read by ascending label, are the
    /// // canonical open-leg order: here just i.
    /// let open: Vec<&str> = diagram
    ///     .open_edges()
    ///     .iter()
    ///     .map(|edge| edge.label.as_str())
    ///     .collect();
    /// assert_eq!(open, vec!["e0"]);
    /// ```
    pub fn to_diagram(&self) -> Result<Diagram, NetworkError> {
        if self.nodes.is_empty() {
            return Err(NetworkError::EmptyNetwork);
        }
        self.validate_structure()?;
        // Nodes are named n0, n1, ... in insertion order. Legs are
        // labeled e0, e1, ... by first appearance while scanning
        // nodes in insertion order and each node's legs in storage
        // order - the same scan that defines the canonical
        // open-leg order, so open edges read by ascending label
        // are exactly `open_indices`.
        let mut edges: Vec<DiagramEdge> = Vec::new();
        let mut edge_of_id: HashMap<u64, usize> = HashMap::new();
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for (k, tensor) in self.nodes.values().enumerate() {
            let name = format!("n{}", k);
            let mut legs = Vec::with_capacity(tensor.rank());
            for leg in tensor.indices() {
                let index = match edge_of_id.get(&leg.id()) {
                    Some(&index) => index,
                    None => {
                        let index = edges.len();
                        edges.push(DiagramEdge {
                            label: format!("e{}", index),
                            dim: leg.dim(),
                            endpoints: Vec::new(),
                        });
                        edge_of_id.insert(leg.id(), index);
                        index
                    }
                };
                edges[index].endpoints.push(name.clone());
                legs.push(edges[index].label.clone());
            }
            nodes.push(DiagramNode {
                name,
                legs,
                pos: None,
            });
        }
        // A validated network cannot produce a malformed diagram:
        // node names and edge labels are unique by construction,
        // and every endpoint names a node built above.
        Ok(Diagram::new(nodes, edges).expect(
            "internal bug: a validated network produced a malformed diagram",
        ))
    }
}
