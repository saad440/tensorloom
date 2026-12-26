//! TensorLoom — a tensor network library (early development).
//!
//! Layers so far: [`index`] (diagrammatic leg identity), [`scalar`]
//! (supported element types), [`tensor`] (dense tensors),
//! [`contraction`] (id-based pairwise contraction), [`network`]
//! with [`path`] (tensors joined into networks, plus their contraction
//! orders), [`lazy`] (planned contractions executed on demand), and
//! [`diagram`] with [`render`] (a network's shape as a serializable
//! description, plus its renderings: wire listing, DOT, SVG).

#![warn(missing_docs)]

pub(crate) mod gemm;
pub mod contraction;
pub mod diagram;
pub mod index;
pub mod lazy;
pub mod network;
pub mod path;
pub mod render;
pub mod scalar;
pub mod tensor;

pub use diagram::{Diagram, DiagramEdge, DiagramError, DiagramNode};
pub use index::{Arrow, Index, IndexMeta};
pub use lazy::LazyContraction;
pub use network::{NetworkError, NodeId, TensorNetwork};
pub use path::Path;
pub use render::{DiagramRenderer, Dot, Svg, WireList};
pub use scalar::Scalar;
pub use tensor::{Dense, Tensor, TensorError};
