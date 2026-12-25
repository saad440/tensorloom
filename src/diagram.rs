//! The diagram IR (intermediate representation): a network's shape
//! as pure, serializable data.
//!
//! A [`Diagram`] records what a tensor network looks like - nodes,
//! the legs joining them, open legs - with no tensors, no scalars,
//! and no node handles from any particular network instance. Names
//! and labels are plain strings, so a diagram can be stored, reloaded,
//! and rendered in a fresh process (serde). Renderers turn it into
//! a wire listing, DOT, or SVG; see the [`crate::render`] module.
//!
//! The IR is the seam between network structure and drawing:
//! [`TensorNetwork::to_diagram`](crate::network::TensorNetwork::to_diagram)
//! extracts it, every renderer consumes it, so adding a format never
//! touches the network layer.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// One tensor of the source network, as a named box with named legs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramNode {
    /// Stable name; the label renderers draw for the box.
    pub name: String,
    /// The node's legs in storage order. Each entry is the label of
    /// an edge of the parent diagram, so a diagram is navigable from
    /// both sides: node to its legs, edge to its endpoints.
    pub legs: Vec<String>,
    /// Optional drawing position of the node's center. `None` lets a
    /// renderer pick a layout; `Some((x, y))` pins the position in
    /// the renderer's own units (SVG: user units; DOT ignores it and
    /// lets graphviz lay out).
    pub pos: Option<(f64, f64)>,
}

/// One leg of the source network, as a labeled wire.
///
/// An edge with two endpoints is an internal leg (summed when its
/// two carriers meet in a contraction); an edge with one endpoint is
/// an open leg (survives contraction). More than two endpoints is
/// representable - a hyperedge, kept for a future network feature -
/// but [`TensorNetwork::to_diagram`](crate::network::TensorNetwork::to_diagram)
/// never produces one today.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramEdge {
    /// Stable label; the name renderers draw on the wire.
    pub label: String,
    /// The leg's dimension (the index dimension shared by all
    /// carriers of the leg id).
    pub dim: usize,
    /// Names of the nodes carrying this leg, in first-appearance
    /// order (nodes in insertion order, legs in storage order).
    pub endpoints: Vec<String>,
}

/// Errors raised when assembling a [`Diagram`] by hand or reloading
/// one from untrusted data.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DiagramError {
    /// Two nodes carry the same name. Names are the IR's only node
    /// identity; duplicates would make edges ambiguous.
    #[error("two nodes are named {name:?}")]
    DuplicateNodeName {
        /// The repeated node name.
        name: String,
    },

    /// Two edges carry the same label. Labels are the legs'
    /// identity; duplicates would make node leg lists ambiguous.
    #[error("two edges are labeled {label:?}")]
    DuplicateEdgeLabel {
        /// The repeated edge label.
        label: String,
    },

    /// An edge has no endpoints. Even an open leg has exactly one
    /// carrier.
    #[error("edge {edge:?} has no endpoints")]
    EdgeWithoutEndpoints {
        /// The offending edge label.
        edge: String,
    },

    /// An edge names a node the diagram does not contain.
    #[error("edge {edge:?} references node {node:?}, which is not in the diagram")]
    UnknownEndpoint {
        /// The edge holding the dangling reference.
        edge: String,
        /// The unknown node name.
        node: String,
    },
}

/// A pure description of a tensor network's shape: named nodes, named
/// legs, optional drawing positions. Serializable, so a diagram
/// outlives the process that built it.
///
/// Construct via [`Diagram::new`] (validated) or
/// [`TensorNetwork::to_diagram`](crate::network::TensorNetwork::to_diagram).
/// Render with the [`DiagramRenderer`](crate::render::DiagramRenderer)
/// implementations, or `to_string()` for the wire listing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diagram {
    nodes: Vec<DiagramNode>,
    edges: Vec<DiagramEdge>,
}

impl Diagram {
    /// Assemble a diagram from nodes and edges, checking the
    /// invariants renderers rely on: node names unique, edge labels
    /// unique, every edge carrying at least one endpoint that names
    /// a node in `nodes`.
    ///
    /// # Errors
    ///
    /// See [`DiagramError`]. The first failure in scan order wins:
    /// node names first, then edges with their endpoints.
    pub fn new(nodes: Vec<DiagramNode>, edges: Vec<DiagramEdge>) -> Result<Self, DiagramError> {
        // Node names are the endpoint address space: checked first,
        // so the edge pass can lean on lookups.
        let mut names = HashSet::new();
        for node in &nodes {
            if !names.insert(node.name.as_str()) {
                return Err(DiagramError::DuplicateNodeName {
                    name: node.name.clone(),
                });
            }
        }
        let mut labels = HashSet::new();
        for edge in &edges {
            if !labels.insert(edge.label.as_str()) {
                return Err(DiagramError::DuplicateEdgeLabel {
                    label: edge.label.clone(),
                });
            }
            if edge.endpoints.is_empty() {
                return Err(DiagramError::EdgeWithoutEndpoints {
                    edge: edge.label.clone(),
                });
            }
            for node in &edge.endpoints {
                if !names.contains(node.as_str()) {
                    return Err(DiagramError::UnknownEndpoint {
                        edge: edge.label.clone(),
                        node: node.clone(),
                    });
                }
            }
        }
        Ok(Diagram { nodes, edges })
    }

    /// The nodes, in insertion order of the source network.
    pub fn nodes(&self) -> &[DiagramNode] {
        &self.nodes
    }

    /// The edges, in first-appearance label order (e0, e1, ...).
    pub fn edges(&self) -> &[DiagramEdge] {
        &self.edges
    }

    /// The open legs: edges with exactly one endpoint, in edge-list
    /// order. For a diagram extracted by `to_diagram`, that order is
    /// the source network's canonical open-leg order.
    pub fn open_edges(&self) -> Vec<&DiagramEdge> {
        self.edges
            .iter()
            .filter(|edge| edge.endpoints.len() == 1)
            .collect()
    }
}
