//! Lazy planned contraction:
//! a [`TensorNetwork`](crate::network::TensorNetwork) with a validated
//! [`Path`], held ready to execute.
//!
//! [`TensorNetwork::contract`](crate::network::TensorNetwork::contract)
//! runs all merges inside one call. Planning with
//! [`TensorNetwork::plan`](crate::network::TensorNetwork::plan) instead
//! hands back this value: validation is done, but no arithmetic has
//! run. The contraction happens only when asked - one merge per
//! [`LazyContraction::contract_step`] call, or all at once with
//! [`LazyContraction::evaluate`].
//!
//! Stepping makes execution observable: between steps the live tensors
//! (originals and intermediates alike) are readable via
//! [`LazyContraction::get`], and a partially contracted state can be
//! held as long as needed.

use std::collections::HashMap;

use crate::contraction::contract;
use crate::index::Index;
use crate::network::NodeId;
use crate::path::Path;
use crate::scalar::Scalar;
use crate::tensor::{Dense, Tensor};

/// A [`TensorNetwork`](crate::network::TensorNetwork) with a validated
/// [`Path`], not yet executed.
///
/// Created by [`TensorNetwork::plan`](crate::network::TensorNetwork::plan),
/// which validates the path against the network before any arithmetic
/// runs. Execution is then explicit: step by step
/// ([`LazyContraction::contract_step`]) or all at once
/// ([`LazyContraction::evaluate`]). Neither carries an error type:
/// `plan` has already rejected everything a caller can get wrong, so
/// a failure here would be an internal bug, not a `Result`.
#[derive(Debug)]
pub struct LazyContraction<S: Scalar> {
    /// Live tensors keyed by the handle that names them: the original
    /// operands at plan time, then every merge stores its result under
    /// the step's first handle (the first-handle rule) and removes the
    /// second.
    live: HashMap<NodeId, Tensor<S>>,
    /// The result's required leg order: the original network's open
    /// legs in canonical first-appearance order, stashed at plan time.
    /// A pure function of the network as planned - the live map alone
    /// cannot recover it once merges have reshuffled legs.
    canonical: Vec<Index>,
    /// The validated plan.
    path: Path,
    /// Index into `path.steps()` of the next step to run.
    next_step: usize,
}

impl<S: Scalar> LazyContraction<S> {
    /// Assembles a planned contraction from parts already validated by
    /// [`TensorNetwork::plan`](crate::network::TensorNetwork::plan).
    pub(crate) fn new(
        live: HashMap<NodeId, Tensor<S>>,
        canonical: Vec<Index>,
        path: Path,
    ) -> Self {
        LazyContraction {
            live,
            canonical,
            path,
            next_step: 0,
        }
    }

    /// The tensor currently living at `node`: an original operand
    /// before its step ran, an intermediate after it merged as a step's
    /// first input, or `None` once consumed as a second input.
    pub fn get(&self, node: NodeId) -> Option<&Tensor<S>> {
        self.live.get(&node)
    }

    /// The open legs of the result, in canonical order - the same list
    /// [`TensorNetwork::open_indices`](crate::network::TensorNetwork::open_indices)
    /// produced for the network at plan time, and the leg order
    /// [`LazyContraction::evaluate`] returns.
    #[must_use]
    pub fn open_indices(&self) -> &[Index] {
        &self.canonical
    }

    /// The validated plan this contraction runs.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// How many merges are left before the result is ready.
    #[must_use]
    pub fn steps_remaining(&self) -> usize {
        self.path.steps().len() - self.next_step
    }

    /// Run the next merge, if any.
    ///
    /// Contracts the two nodes named by the step and stores the result
    /// under the step's first handle (the first-handle rule). Returns
    /// the step that ran, or `None` when every step has run and
    /// [`LazyContraction::evaluate`] can produce the final tensor.
    pub fn contract_step(&mut self) -> Option<[NodeId; 2]> {
        let &[x, y] = self.path.steps().get(self.next_step)?;
        let a = self
            .live
            .remove(&x)
            .expect("internal bug: the path dry run missed an invalid step");
        let b = self
            .live
            .remove(&y)
            .expect("internal bug: the path dry run missed an invalid step");
        let merged = contract(&a, &b);
        self.live.insert(x, merged);
        self.next_step += 1;
        Some([x, y])
    }

    /// Run all remaining merges and return the fully contracted tensor,
    /// with legs reordered into the canonical open order
    /// (see [`LazyContraction::open_indices`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use tensorloom::index::{Arrow, Index};
    /// use tensorloom::network::TensorNetwork;
    /// use tensorloom::path::sequential_path;
    /// use tensorloom::tensor::Tensor;
    ///
    /// let i = Index::new(2, Arrow::Out);
    /// let j = Index::new(3, Arrow::In);
    /// let k = Index::new(4, Arrow::In);
    /// let l = Index::new(5, Arrow::Out);
    /// let mut net = TensorNetwork::new();
    /// let a = net
    ///     .add_tensor(Tensor::from_fn(&[i.clone(), j.clone()], |c| {
    ///         c[0] as f64 + c[1] as f64
    ///     }))
    ///     .unwrap();
    /// let b = net
    ///     .add_tensor(Tensor::from_fn(&[j.clone(), k.clone()], |c| {
    ///         c[0] as f64 - c[1] as f64
    ///     }))
    ///     .unwrap();
    /// let c = net
    ///     .add_tensor(Tensor::from_fn(&[k.clone(), l.clone()], |c| {
    ///         (2 * c[0]) as f64 - c[1] as f64
    ///     }))
    ///     .unwrap();
    ///
    /// // Plan, then run one merge at a time. After the first step the
    /// // intermediate lives at `a` (the first handle keeps its name);
    /// // `b` is consumed.
    /// let path = sequential_path(&net).unwrap();
    /// let mut stepped = net.plan(&path).unwrap();
    /// assert_eq!(stepped.steps_remaining(), 2);
    /// assert_eq!(stepped.contract_step(), Some([a, b]));
    /// assert!(stepped.get(b).is_none());
    /// assert_eq!(stepped.get(a).unwrap().rank(), 2);
    ///
    /// // The remaining merge finishes the contraction; the result's
    /// // legs are the open legs in canonical order [i, l].
    /// let result = stepped.evaluate();
    /// assert_eq!(result.rank(), 2);
    /// assert_eq!(result.indices()[0].id(), i.id());
    /// assert_eq!(result.indices()[1].id(), l.id());
    /// ```
    pub fn evaluate(mut self) -> Tensor<S> {
        while self.contract_step().is_some() {}
        let LazyContraction {
            live,
            canonical,
            path: _,
            next_step: _,
        } = self;
        // One node remains: its legs are the open legs, in whatever
        // order this path happened to produce. Reordering into the
        // canonical order makes results line up with `open_indices`
        // (and with reference data) for every valid path.
        let survivor = live
            .into_values()
            .next()
            .expect("internal bug: n - 1 merges did not leave one node");
        // Reorder into the canonical order. Axis k of a tensor's
        // storage carries its k-th leg (the tensor.rs bridge rule), so
        // after the merges the survivor's legs sit in whatever axis
        // order this path produced - say [l, i] where canonical is
        // [i, l]. `permuted_axes` reads its argument as "new axis k
        // takes old axis order[k]", so order[k] must be where
        // canonical[k] currently sits, looked up per leg by id:
        // survivor legs [l, i], canonical [i, l] -> order [1, 0].
        let mut order = Vec::with_capacity(canonical.len());
        for leg in &canonical {
            let current_axis = survivor
                .indices()
                .iter()
                .position(|l| l.id() == leg.id())
                .expect("internal bug: an open leg did not survive contraction");
            order.push(current_axis);
        }
        let data = survivor
            .storage()
            .as_array()
            .view()
            .permuted_axes(order)
            .into_owned();
        // The `.expect` is sound: the survivor's legs are exactly the
        // open legs - same ids, hence same dims - so the product rule
        // holds by construction.
        Tensor::new(canonical, Dense::from_array(data))
            .expect("internal bug: survivor legs do not satisfy the product rule")
    }
}
