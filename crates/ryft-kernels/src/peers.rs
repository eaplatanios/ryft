//! Kernel definitions for a pair of devices that read each other's inputs or write each other's outputs.
//!
//! Each device supplies the same sequence of local input types. Both sets of inputs must be ready before either
//! device starts and remain immutable until both finish. Each output has a single producing device. A peer output
//! is written directly into a separate buffer on the other device. Neither body can read it. Once both devices
//! finish, each receives its local outputs together with the peer outputs produced by the other device.
//!
//! The [`kernel`](ryft_macros::kernel) macro accepts `peer = local` on a read-only input and `peer` on a write-only
//! output. The named input determines the full array type. Each reference can independently select a window.
//!
//! ```rust
//! use ryft_core::{Array, ArrayType, DataType};
//! use ryft_macros::kernel;
//!
//! #[kernel(crate = "ryft_kernels")]
//! fn difference(
//!     #[input(data_type = F32, rank = 1)] local: &Array,
//!     #[input(peer = local)] remote: &Array,
//!     #[output(data_type = F32, shape = [local.shape()[0]])] output: &mut Array,
//! ) {
//!     output.store(local.load() - remote.load());
//! }
//!
//! let kernel = difference::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
//! let first = Array::vector(vec![1f32, 5.]).unwrap();
//! let second = Array::vector(vec![3f32, 2.]).unwrap();
//! let [left, right] = kernel.interpret([&[first], &[second]], 1).unwrap();
//! assert_eq!(left, [Array::vector(vec![-2f32, 3.]).unwrap()]);
//! assert_eq!(right, [Array::vector(vec![2f32, -3.]).unwrap()]);
//! ```

use std::mem::swap;

use serde::{Deserialize, Deserializer, Serialize};

use ryft_core::macros::check_count;
use ryft_core::programs::serialization::deserialize_bounded_records;
use ryft_core::{Array, ArrayAddressing, Memory, ProgramError, ReferenceAccessMode, TypeError, Typed};

use crate::calls::{KernelDefinition, KernelError};
use crate::validation::KernelParameterAccess;

/// A parameter backed by memory on the other device. Indices count all parameters in declaration order,
/// including outputs, starting at zero.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PeerBinding {
    /// Read the other device's local input at `source` through the window of `parameter`.
    Input { parameter: usize, source: usize },

    /// Write the output at `parameter` into a separate buffer owned by the other device.
    Output { parameter: usize },
}

impl PeerBinding {
    /// Returns the index of the parameter backed by the other device.
    pub const fn parameter(&self) -> usize {
        match self {
            Self::Input { parameter, .. } | Self::Output { parameter } => *parameter,
        }
    }
}

/// A two-device call with one portable program and a mapping of peer references to the other device's buffers.
///
/// The mapping is part of the call's identity. Compilers and runtime integrations must keep it alongside the
/// [`KernelDefinition`] when caching or restoring a call. The ordinary definition alone describes only the body
/// with all its inputs supplied explicitly.
///
/// Serialization pairs the versioned [kernel source](crate::serialization::KernelSource) with the bindings.
/// Deserialization checks both through [`Self::new`] and recomputes the local signature. Device ordinals,
/// addresses and runtime resources stay with the launcher.
#[derive(Clone, Debug, Serialize)]
pub struct PeerKernel {
    /// The physical program on each device.
    definition: KernelDefinition,

    /// Input and output bindings, sorted by physical parameter index.
    peers: Vec<PeerBinding>,

    /// Physical parameter indices and byte counts, computed once for repeated uploads in local input order.
    #[serde(skip)]
    local: Vec<(usize, usize)>,
}

impl PeerKernel {
    /// Binds references to inputs and outputs on the other device. Multiple inputs may share one source. Every
    /// peer output must have its own storage and may only be written. Only the receiving device owns that result.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError::Type`] for an empty mapping, duplicate bindings, a peer input without a matching
    /// read-only local source or a peer output with any access other than a write. The grid must be static,
    /// parameters must be dense row-major device arrays and the call cannot take prefetched scalars or update
    /// inputs. For calls with peer outputs, propagates [`KernelDefinition::verify`] errors as [`KernelError::Program`]
    /// if the launch cannot prove initialization and disjointness.
    pub fn new(definition: KernelDefinition, mut peers: Vec<PeerBinding>) -> Result<Self, KernelError> {
        let operation = definition.operation();
        if operation.grid().axes().iter().any(|axis| axis.extent().value().is_none())
            || !operation.prefetch_types().is_empty()
        {
            return Err(TypeError::invalid("peer kernels require a static grid without scalar prefetches").into());
        }

        if peers.is_empty() {
            return Err(TypeError::invalid("peer kernels require at least one peer binding").into());
        }

        let parameters = operation.parameters();
        let mut local = Vec::new();
        peers.sort_unstable_by_key(PeerBinding::parameter);
        for (index, parameter) in parameters.iter().enumerate() {
            let array = parameter.r#type();
            if parameter.access() == KernelParameterAccess::ReadWrite {
                return Err(TypeError::invalid("peer kernels cannot update inputs").into());
            }

            if array.memory() != Memory::Device || !array.has_contiguous_row_major_layout() {
                return Err(TypeError::invalid(format!(
                    "peer kernel parameter {index} must be a dense row-major device array",
                ))
                .into());
            }

            if parameter.access() == KernelParameterAccess::ReadOnly
                && peers.binary_search_by_key(&index, PeerBinding::parameter).is_err()
            {
                local.push((index, ArrayAddressing::new(array.into_owned())?.storage_byte_len()));
            }
        }

        let input = |position: usize| {
            parameters
                .get(position)
                .filter(|parameter| parameter.access() == KernelParameterAccess::ReadOnly)
                .ok_or_else(|| TypeError::invalid(format!("peer binding requires a read-only input at {position}")))
        };

        for (index, &peer) in peers.iter().enumerate() {
            let parameter = peer.parameter();
            if index != 0 && peers[index - 1].parameter() == parameter {
                return Err(TypeError::invalid(format!("duplicate peer binding for parameter {parameter}")).into());
            }

            match peer {
                PeerBinding::Input { source, .. } => {
                    if peers.binary_search_by_key(&source, PeerBinding::parameter).is_ok() {
                        return Err(TypeError::invalid(format!("peer source {source} must be a local input")).into());
                    }

                    if input(parameter)?.r#type() != input(source)?.r#type() {
                        return Err(TypeError::invalid(format!(
                            "peer input {parameter} has a different type from source {source}",
                        ))
                        .into());
                    }
                }
                PeerBinding::Output { .. } => {
                    // The declared access alone permits reads after initialization. The summary also covers aliases,
                    // nested regions and swaps whose old value is dead.
                    if !definition.references().parameter(parameter).is_some_and(|summary| {
                        summary.access() == KernelParameterAccess::WriteOnly
                            && summary.modes().iter().copied().eq([ReferenceAccessMode::Write])
                    }) {
                        return Err(TypeError::invalid(format!(
                            "peer output {parameter} must be a write-only result accessed only by stores",
                        ))
                        .into());
                    }
                }
            }
        }

        if peers.iter().any(|binding| matches!(binding, PeerBinding::Output { .. })) {
            definition.verify().map_err(ProgramError::custom)?;
        }

        Ok(Self { definition, peers, local })
    }

    /// Returns the definition on each device, with a separate physical parameter for each peer reference.
    #[inline]
    pub fn definition(&self) -> &KernelDefinition {
        &self.definition
    }

    /// Returns the peer bindings in increasing parameter order.
    #[inline]
    pub fn peers(&self) -> &[PeerBinding] {
        &self.peers
    }

    /// Returns the physical parameter indices supplied by each device in local input order. Outputs and references
    /// to the other device's inputs are omitted.
    #[inline]
    pub fn local_inputs(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.local.iter().map(|&(index, _)| index)
    }

    /// Validates the local inputs of both devices before transferring or interpreting either set of arrays.
    /// Each slice follows [`Self::local_inputs`] order. Only the physical byte count is checked for each buffer.
    /// The element encodings follow the ordinary [`Array`] contract.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] for a missing or extra input and [`ProgramError::Type`] for a
    /// mismatched type or byte count.
    pub fn validate_inputs(&self, inputs: [&[Array]; 2]) -> Result<(), ProgramError> {
        for arrays in inputs {
            check_count!("input", arrays, self.local.len(), ProgramError);
        }

        for (position, &(index, bytes)) in self.local.iter().enumerate() {
            let expected = self.definition.operation().parameters()[index].r#type();
            for (rank, arrays) in inputs.iter().enumerate() {
                let array = &arrays[position];
                let actual = array.r#type();
                if actual != expected {
                    return Err(TypeError::invalid(format!(
                        "peer kernel rank {rank} expects input {position} of type `{expected}` but got `{actual}`",
                    ))
                    .into());
                }

                let length = array.storage_bytes().len();
                if length != bytes {
                    return Err(TypeError::invalid(format!(
                        "peer kernel rank {rank} expects {bytes} bytes for input {position} but got {length}",
                    ))
                    .into());
                }
            }
        }

        Ok(())
    }

    /// Interprets both devices on the host. Each input slice supplies only local inputs in declaration order.
    /// Each returned vector contains the outputs received by that device in declaration order. Peer outputs
    /// come from the body running on the other device.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::validate_inputs`] and [`KernelDefinition::interpret`] with `maximum_programs`
    /// applied per device.
    pub fn interpret(&self, inputs: [&[Array]; 2], maximum_programs: usize) -> Result<[Vec<Array>; 2], ProgramError> {
        self.validate_inputs(inputs)?;

        // Resolve physical parameter indices only after collecting every local input. A peer may precede its source.
        let execute = |rank: usize| {
            let mut arguments = vec![None; self.definition.operation().parameters().len()];
            for (index, array) in self.local_inputs().zip(inputs[rank]) {
                arguments[index] = Some(array.clone());
            }
            for &binding in &self.peers {
                if let PeerBinding::Input { parameter, source } = binding {
                    let position = self.local.binary_search_by_key(&source, |pair| pair.0).unwrap();
                    arguments[parameter] = Some(inputs[1 - rank][position].clone());
                }
            }
            self.definition.interpret(arguments.into_iter().flatten().collect(), maximum_programs)
        };

        let mut first = execute(0)?;
        let mut second = execute(1)?;
        for (parameter, (_, output)) in self.definition.operation().parameter_slots().enumerate() {
            if let Some(slot) = output
                && self.peers.binary_search_by_key(&parameter, PeerBinding::parameter).is_ok()
            {
                swap(&mut first[slot], &mut second[slot]);
            }
        }

        Ok([first, second])
    }
}

impl<'de> Deserialize<'de> for PeerKernel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// The signature and byte lengths are derived from the validated definition on the receiving host.
        #[derive(Deserialize)]
        #[serde(rename = "PeerKernel", deny_unknown_fields)]
        struct Source {
            /// Portable physical program.
            definition: KernelDefinition,

            /// Indices into the program's parameter list.
            #[serde(deserialize_with = "deserialize_bounded_records")]
            peers: Vec<PeerBinding>,
        }

        let source = Source::deserialize(deserializer)?;
        Self::new(source.definition, source.peers).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayType, DataType, DimensionBounds, DimensionVariable, ReferenceAddUpdate, ReferenceAtomicAddUpdate,
        ReferenceRead, ReferenceSwap, ReferenceWrite,
    };
    use ryft_macros::kernel;

    use crate::authoring::ParameterWindow;
    use crate::calls::{KernelCallOperation, KernelParameter};
    use crate::grids::{Grid, GridAxis};
    use crate::initialization::KernelInitializationError;
    use crate::validation::KernelParameterAccess::{ReadOnly, ReadWrite, WriteOnly};

    use super::PeerBinding::{Input, Output};
    use super::*;

    #[test]
    fn test_peer_kernel_new() {
        let vector = ArrayType::new_static(DataType::I32, [4]);
        let input = KernelParameter::whole_array(vector.clone(), ReadOnly).unwrap();
        let output = input.clone().with_access(WriteOnly);
        let other = KernelParameter::whole_array(ArrayType::new_static(DataType::I32, [2]), ReadOnly).unwrap();
        let operation =
            KernelCallOperation::new(Grid::empty(), vec![input.clone(), output, input.clone(), input, other]).unwrap();
        let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();

        let kernel = PeerKernel::new(
            definition.clone(),
            vec![Input { parameter: 3, source: 2 }, Input { parameter: 0, source: 2 }],
        )
        .unwrap();
        assert_eq!(kernel.peers(), &[Input { parameter: 0, source: 2 }, Input { parameter: 3, source: 2 }]);
        assert_eq!(kernel.definition().operation(), definition.operation());
        assert_eq!(kernel.local_inputs().collect::<Vec<_>>(), [2, 4]);

        for (peers, message) in [
            (vec![], "peer kernels require at least one peer binding"),
            (
                vec![Input { parameter: 0, source: 2 }, Input { parameter: 0, source: 3 }],
                "duplicate peer binding for parameter 0",
            ),
            (
                vec![Input { parameter: 0, source: 2 }, Input { parameter: 2, source: 3 }],
                "peer source 2 must be a local input",
            ),
            (vec![Input { parameter: 0, source: 0 }], "peer source 0 must be a local input"),
            (vec![Input { parameter: 0, source: 1 }], "peer binding requires a read-only input at 1"),
            (vec![Input { parameter: 1, source: 0 }], "peer binding requires a read-only input at 1"),
            (vec![Input { parameter: 5, source: 3 }], "peer binding requires a read-only input at 5"),
            (vec![Input { parameter: 2, source: 4 }], "peer input 2 has a different type from source 4"),
            (vec![Output { parameter: 0 }], "peer output 0 must be a write-only result accessed only by stores"),
            (vec![Output { parameter: 1 }], "peer output 1 must be a write-only result accessed only by stores"),
            (vec![Output { parameter: 5 }], "peer output 5 must be a write-only result accessed only by stores"),
        ] {
            assert_eq!(
                PeerKernel::new(definition.clone(), peers).unwrap_err(),
                KernelError::Type(TypeError::invalid(message)),
            );
        }

        let updated = definition.with_parameter_access(1, ReadWrite).unwrap();
        assert_eq!(
            PeerKernel::new(updated, vec![Input { parameter: 0, source: 2 }]).unwrap_err(),
            KernelError::Type(TypeError::invalid("peer kernels cannot update inputs")),
        );

        let host = vector.with_memory(Memory::Host { pinned: true });
        let input = KernelParameter::whole_array(host, ReadOnly).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![input.clone(), input]).unwrap();
        let definition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        assert_eq!(
            PeerKernel::new(definition, vec![Input { parameter: 0, source: 1 }]).unwrap_err(),
            KernelError::Type(TypeError::invalid("peer kernel parameter 0 must be a dense row-major device array")),
        );
    }

    #[test]
    fn test_peer_kernel_new_unspecialized() {
        let extent = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
        let dynamic = Grid::new(vec![GridAxis::parallel(extent)]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        for (grid, prefetch) in [(dynamic, vec![]), (Grid::empty(), vec![scalar.clone()])] {
            let parameters = vec![
                (scalar.clone(), ReadOnly, ParameterWindow::WholeArray),
                (scalar.clone(), ReadOnly, ParameterWindow::WholeArray),
            ];
            let operation = KernelCallOperation::from_windows(grid, parameters, prefetch).unwrap();
            let definition = KernelDefinition::trace_with_prefetch(operation, |_| Ok(())).unwrap();
            assert_eq!(
                PeerKernel::new(definition, vec![Input { parameter: 1, source: 0 }]).unwrap_err(),
                KernelError::Type(TypeError::invalid("peer kernels require a static grid without scalar prefetches")),
            );
        }
    }

    #[test]
    fn test_peer_kernel_new_output_access() {
        let input = KernelParameter::whole_array(ArrayType::scalar(DataType::I32), ReadOnly).unwrap();
        let output = input.clone().with_access(WriteOnly);
        let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        for mode in [
            ReferenceAccessMode::Read,
            ReferenceAccessMode::ReadWrite,
            ReferenceAccessMode::Accumulate,
            ReferenceAccessMode::AtomicAccumulate,
        ] {
            let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let value = references[0].read()?;
                let output = &references[1];
                output.write(&value)?;
                match mode {
                    ReferenceAccessMode::Read => output.write(&output.read()?),
                    ReferenceAccessMode::ReadWrite => output.swap(&value).map(drop),
                    ReferenceAccessMode::Accumulate => output.add_update(&value),
                    ReferenceAccessMode::AtomicAccumulate => output.atomic_add_update(&value),
                    _ => unreachable!(),
                }
            })
            .unwrap();
            assert_eq!(
                PeerKernel::new(definition, vec![Output { parameter: 1 }]).unwrap_err(),
                KernelError::Type(TypeError::invalid(
                    "peer output 1 must be a write-only result accessed only by stores",
                )),
            );
        }
    }

    #[test]
    fn test_peer_kernel_new_output_windows() {
        #[kernel(crate = "crate", grid(i = 2))]
        fn incomplete(#[output(peer, data_type = I32, shape = [5], block = [2], index = [i])] output: &mut Array) {
            output.store(ones::<i32>([2]));
        }

        #[kernel(crate = "crate", grid(i = 2))]
        fn overlapping(#[output(peer, data_type = I32, shape = [2])] output: &mut Array) {
            output.store(ones::<i32>([2]));
        }

        assert_eq!(
            incomplete::definition().unwrap_err(),
            KernelError::Program(ProgramError::custom(KernelInitializationError::IncompleteOutput { parameter: 0 })),
        );
        assert_eq!(
            overlapping::definition().unwrap_err(),
            KernelError::Program(ProgramError::custom(KernelInitializationError::OverlappingWindows { parameter: 0 })),
        );
    }

    #[test]
    fn test_peer_kernel_validate_inputs() {
        #[kernel(crate = "crate")]
        fn copy(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(peer = local)] remote: &Array,
            #[output(data_type = I32, shape = [local.shape()[0]])] output: &mut Array,
        ) {
            output.store(remote.load());
        }

        let vector = ArrayType::new_static(DataType::I32, [2]);
        let kernel = copy::definition(&vector).unwrap();
        let values = [Array::vector(vec![1i32, 2]).unwrap()];
        assert_eq!(kernel.validate_inputs([&values, &values]), Ok(()));
        assert_eq!(
            kernel.validate_inputs([&values, &[]]),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
        );

        let wrong = [Array::vector(vec![2u32, 3]).unwrap()];
        assert_eq!(
            kernel.validate_inputs([&values, &wrong]),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "peer kernel rank 1 expects input 0 of type `{vector}` but got `{}`",
                wrong[0].r#type(),
            )))),
        );
        for bytes in [4, 12] {
            let invalid = [Array::new_unchecked(vector.clone(), Arc::new(vec![0; bytes]))];
            assert_eq!(
                kernel.interpret([&invalid, &values], 1),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "peer kernel rank 0 expects 8 bytes for input 0 but got {bytes}",
                )))),
            );
        }
    }

    #[test]
    fn test_peer_kernel_interpret() {
        // An interleaved output counts as a physical parameter but takes no argument on either device.
        #[kernel(crate = "crate", grid(i = 2))]
        fn difference(
            #[input(data_type = I32, rank = 1, block = [2], index = [i])] left: &Array,
            #[output(data_type = I32, shape = [remote.shape()[0]], block = [2], index = [i])] output: &mut Array,
            #[input(data_type = I32, rank = 1, block = [2], index = [i])] right: &Array,
            #[input(peer = right)] remote: &Array,
        ) {
            let tiles = remote.tiles([2]).pad(0);
            output.store(left.load() + right.load() - tiles.load([i]));
        }

        let vector = ArrayType::new_static(DataType::I32, [4]);
        let kernel = difference::definition(&vector, &vector).unwrap();
        assert_eq!(kernel.peers(), &[Input { parameter: 3, source: 2 }]);
        let first = [Array::vector(vec![1i32, 2, 3, 4]).unwrap(), Array::vector(vec![7i32, 10, 9, 6]).unwrap()];
        let second = [Array::vector(vec![5i32, 8, 1, 7]).unwrap(), Array::vector(vec![8i32, 0, 5, 2]).unwrap()];
        assert_eq!(
            kernel.interpret([&first, &second], 2),
            Ok([
                vec![Array::vector(vec![0i32, 12, 7, 8]).unwrap()],
                vec![Array::vector(vec![6i32, -2, -3, 3]).unwrap()],
            ]),
        );
    }

    #[test]
    fn test_peer_kernel_interpret_outputs() {
        #[kernel(crate = "crate")]
        fn send(
            #[input(data_type = I32, rank = 0)] local: &Array,
            #[output(peer, data_type = I32, shape = [])] output: &mut Array,
        ) {
            output.store(local.load());
        }

        #[kernel(crate = "crate")]
        fn exchange(
            #[input(data_type = I32, rank = 0)] local: &Array,
            #[output(data_type = I32, shape = [])] retained: &mut Array,
            #[input(peer = local)] remote: &Array,
            #[output(peer, data_type = I32, shape = [])] sent: &mut Array,
        ) {
            retained.store(local.load());
            sent.store(local.load() - remote.load());
        }

        let scalar = ArrayType::scalar(DataType::I32);
        let first = [Array::scalar(7i32).unwrap()];
        let second = [Array::scalar(2i32).unwrap()];
        let kernel = send::definition(&scalar).unwrap();
        assert_eq!(kernel.peers(), &[Output { parameter: 1 }]);
        assert_eq!(kernel.interpret([&first, &second], 1), Ok([second.to_vec(), first.to_vec()]));

        let kernel = exchange::definition(&scalar).unwrap();
        let mut source = serde_json::to_value(&kernel).unwrap();
        let kernel = serde_json::from_value::<PeerKernel>(source.clone()).unwrap();
        assert_eq!(kernel.local_inputs().collect::<Vec<_>>(), [0]);
        assert_eq!(kernel.peers(), &[Input { parameter: 2, source: 0 }, Output { parameter: 3 }]);
        assert_eq!(
            kernel.interpret([&first, &second], 1),
            Ok([
                vec![first[0].clone(), Array::scalar(-5i32).unwrap()],
                vec![second[0].clone(), Array::scalar(5i32).unwrap()],
            ]),
        );

        source["peers"][0]["Input"]["source"] = serde_json::json!(3);
        assert_eq!(
            serde_json::from_value::<PeerKernel>(source).unwrap_err().to_string(),
            "peer source 3 must be a local input",
        );
    }
}
