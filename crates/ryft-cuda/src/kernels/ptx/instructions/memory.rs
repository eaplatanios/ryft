//! Loads, stores and addresses.
//!
//! Accesses move elements of the pointer type, one at a time or as vectors of consecutive elements. A vector of 16
//! bytes is the widest access in every address space, and global memory also supports 32 bytes. Each access needs an
//! address that is aligned to its complete width.

use std::array::from_fn;
use std::iter::repeat_n;

use crate::kernels::ptx::emission::PtxVersion;
use crate::kernels::ptx::instructions::{Effect, InputKind, InstructionFamily, Operand, Operation, Variation};
use crate::kernels::ptx::types::{
    AddressSpace, ClusterShared, Element, ElementType, Global, RegisterClass, Shared, Space, WritableSpace,
};
use crate::kernels::ptx::values::{IntoValue, Pointer, Value};

/// Load, store or computation of an address.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MemoryOperation {
    /// Load of consecutive registers.
    Load {
        /// Address space of the memory operand.
        space: AddressSpace,

        /// Class of each register.
        class: RegisterClass,

        /// Number of registers.
        count: u32,
    },

    /// Load of one register from global memory that nothing changes during the launch.
    LoadInvariant(RegisterClass),

    /// Store of consecutive registers.
    Store {
        /// Address space of the memory operand.
        space: AddressSpace,

        /// Class of each register.
        class: RegisterClass,

        /// Number of registers.
        count: u32,
    },

    /// Atomic addition of an `f32` value to an element in global memory.
    AtomicAdd,

    /// Load of a scalar or pointer parameter.
    LoadParameter(ElementType),

    /// Generic address of a by-value parameter, which descriptor operands need.
    ParameterAddress,

    /// Address of a symbol in the given space.
    AddressOf(AddressSpace),

    /// Address in the shared memory of another block of the cluster that corresponds to an address in this block.
    ClusterAddress,
}

impl InstructionFamily for MemoryOperation {
    fn inputs(&self) -> Vec<InputKind> {
        match self {
            Self::Load { space, .. } => vec![InputKind::Memory(*space)],
            Self::LoadInvariant(_) => vec![InputKind::Memory(AddressSpace::Global)],
            Self::Store { space, class, count } => {
                // PTX stores accept no immediates for elements of half precision, so all narrow elements use registers.
                let value = if *class == RegisterClass::Bits16 {
                    InputKind::Register(*class)
                } else {
                    InputKind::Value(*class)
                };
                let mut inputs = vec![InputKind::Memory(*space)];
                inputs.extend(repeat_n(value, *count as usize));
                inputs
            }
            Self::AtomicAdd => {
                vec![InputKind::Memory(AddressSpace::Global), InputKind::Value(RegisterClass::Bits32)]
            }
            Self::LoadParameter(_) | Self::ParameterAddress | Self::AddressOf(_) => vec![InputKind::Symbol],
            Self::ClusterAddress => {
                vec![InputKind::Register(RegisterClass::Bits32), InputKind::Value(RegisterClass::Bits32)]
            }
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        match self {
            Self::Load { class, count, .. } => vec![*class; *count as usize],
            Self::LoadInvariant(class) => vec![*class],
            Self::Store { .. } | Self::AtomicAdd => vec![],
            Self::LoadParameter(r#type) => vec![r#type.register_class()],
            Self::ParameterAddress => vec![RegisterClass::Bits64],
            Self::AddressOf(space) => vec![space.address_type().register_class()],
            Self::ClusterAddress => vec![RegisterClass::Bits32],
        }
    }

    fn validate(&self) -> Result<(), String> {
        let (space, class, count) = match self {
            Self::Load { space, class, count } | Self::Store { space, class, count } => (space, class, count),
            Self::LoadInvariant(class) => (&AddressSpace::Global, class, &1),
            _ => return Ok(()),
        };

        let bytes = count
            * match class {
                RegisterClass::Bits16 => 2,
                RegisterClass::Bits32 => 4,
                RegisterClass::Bits64 => 8,
                RegisterClass::Predicate | RegisterClass::Bits128 => {
                    return Err(format!("`{}` registers have no memory representation", class.name()));
                }
            };

        let maximum = if *space == AddressSpace::Global { 32 } else { 16 };
        if !matches!(count, 1 | 2 | 4 | 8) || bytes > maximum || (*count == 8 && bytes < 32) {
            return Err(format!("`{}` memory has no access to {count} elements of `{}`", space.name(), class.name()));
        }

        Ok(())
    }

    fn effects(&self) -> Vec<Effect> {
        match self {
            Self::Load { space, .. } => vec![Effect::Read(*space)],
            Self::Store { space, .. } => vec![Effect::Write(*space)],
            Self::AtomicAdd => vec![Effect::Write(AddressSpace::Global)],
            Self::LoadInvariant(_)
            | Self::LoadParameter(_)
            | Self::ParameterAddress
            | Self::AddressOf(_)
            | Self::ClusterAddress => vec![],
        }
    }

    fn variation(&self, inputs: &[Variation]) -> Variation {
        match self {
            // Equal addresses are different memory in the private memory of each thread.
            Self::Load { space: AddressSpace::Local, .. } => Variation::Thread,

            // Loads must not race with writes, but different warps can load at different times.
            Self::Load { .. } => inputs[0].max(Variation::Warp),
            _ => inputs.iter().copied().max().unwrap_or(Variation::Block),
        }
    }

    fn version(&self) -> PtxVersion {
        match self {
            Self::Load { class, count, .. } | Self::Store { class, count, .. } => match (class, count) {
                (_, 8) | (RegisterClass::Bits64, 4) => PtxVersion::new(8, 8),
                _ => PtxVersion::MINIMUM,
            },
            _ => PtxVersion::MINIMUM,
        }
    }

    fn is_multiline(&self) -> bool {
        *self == Self::ParameterAddress
    }

    fn mnemonic(&self) -> String {
        let vector = |count: &u32| if *count == 1 { String::new() } else { format!(".v{count}") };
        match self {
            Self::Load { space, class, count } => format!("ld.{}{}.{}", space.name(), vector(count), class.name()),
            Self::LoadInvariant(class) => format!("ld.global.{}", class.name()),
            Self::Store { space, class, count } => format!("st.{}{}.{}", space.name(), vector(count), class.name()),
            Self::AtomicAdd => "red.global.add.f32".to_string(),
            Self::LoadParameter(r#type) => format!("ld.param.{}", r#type.register_class().name()),
            Self::ParameterAddress => "cvta.param.u64".to_string(),
            Self::AddressOf(space) => format!("mov.{}", space.address_type().register_class().name()),
            Self::ClusterAddress => "mapa.shared::cluster.u32".to_string(),
        }
    }

    fn print(&self, inputs: &[String], outputs: &[String]) -> String {
        let vector = |registers: &[String]| match registers {
            [register] => register.clone(),
            registers => format!("{{{}}}", registers.join(", ")),
        };
        let mnemonic = self.mnemonic();
        match self {
            Self::Load { .. } | Self::LoadInvariant(_) => format!("{mnemonic} {}, {}", vector(outputs), inputs[0]),
            Self::Store { .. } => format!("{mnemonic} {}, {}", inputs[0], vector(&inputs[1..])),
            Self::AtomicAdd => format!("{mnemonic} {}", inputs.join(", ")),
            Self::LoadParameter(_) => format!("{mnemonic} {}, [{}]", outputs[0], inputs[0]),
            Self::ParameterAddress => {
                let output = &outputs[0];
                format!("mov.b64 {output}, {};\n{mnemonic} {output}, {output}", inputs[0])
            }
            Self::AddressOf(_) | Self::ClusterAddress => format!("{mnemonic} {}, {}", outputs[0], inputs.join(", ")),
        }
    }
}

impl<'k, S: Space, T: Element> Pointer<'k, S, T> {
    /// Loads one element.
    #[track_caller]
    pub fn load(self) -> Value<'k, T> {
        let [value] = self.load_vector();
        value
    }

    /// Loads `N` consecutive elements with one instruction.
    #[track_caller]
    pub fn load_vector<const N: usize>(self) -> [Value<'k, T>; N] {
        let operation = MemoryOperation::Load { space: S::SPACE, class: T::TYPE.register_class(), count: N as u32 };
        let memory = self.vector(operation, N as u32);
        let registers = self.kernel().record(Operation::Memory(operation), vec![memory]);
        from_fn(|index| Value::from_operand(self.kernel(), Operand::Register(registers[index])))
    }

    /// Returns the memory operand of a load or store of `count` elements.
    #[track_caller]
    fn vector(self, operation: MemoryOperation, count: u32) -> Operand {
        // No alignment helps a vector that the address space does not support, so this error comes first.
        let mnemonic = operation.mnemonic();
        if let Err(message) = operation.validate() {
            self.kernel().fail(&mnemonic, message);
        }

        let bytes = count * T::TYPE.size_bytes();
        self.memory(&mnemonic, bytes, bytes.next_power_of_two())
    }
}

impl<'k, T: Element> Pointer<'k, Global, T> {
    /// Loads one element with the caller's promise that nothing changes it during the launch.
    ///
    /// Threads that load from equal addresses then get equal values, whenever they load. The verifier relies on this,
    /// so all roles of a block can base a decision on the value, such as the number of iterations of a loop or a call
    /// of [`KernelBuilder::retire`](crate::kernels::ptx::KernelBuilder::retire). With [`Self::load`], different warps
    /// can get different values. A typical use is the size of a problem that the host has written to device memory.
    ///
    /// The promise covers the time from the start of the launch until its last block has ended. Nothing may write the
    /// element in this time. That includes all blocks of the launch, copies through tensor maps, other parameters that
    /// point to the same memory, other kernels and the host. Writes from before the launch must be complete.
    /// The verifier rejects stores and atomic additions through the same parameter, even to other elements, and finds
    /// no other write. If the promise does not hold, warps can wait for each other forever.
    ///
    /// The verifier compares the threads of one block. Blocks of a cluster that have to agree must load from the same
    /// address.
    #[track_caller]
    pub fn load_invariant(self) -> Value<'k, T> {
        let operation = MemoryOperation::LoadInvariant(T::TYPE.register_class());
        let memory = self.vector(operation, 1);
        let register = self.kernel().record_register(Operation::Memory(operation), vec![memory]);
        Value::from_operand(self.kernel(), Operand::Register(register))
    }
}

impl<'k, S: WritableSpace, T: Element> Pointer<'k, S, T> {
    /// Stores one element.
    #[track_caller]
    pub fn store(self, value: impl IntoValue<'k, T>) {
        self.store_vector([value.into_value(self.kernel())]);
    }

    /// Stores `N` consecutive elements with one instruction.
    #[track_caller]
    pub fn store_vector<const N: usize>(self, values: [Value<'k, T>; N]) {
        let operation = MemoryOperation::Store { space: S::SPACE, class: T::TYPE.register_class(), count: N as u32 };
        let mut inputs = vec![self.vector(operation, N as u32)];
        inputs.extend(values.map(Value::operand));
        self.kernel().record(Operation::Memory(operation), inputs);
    }
}

impl<'k> Pointer<'k, Global, f32> {
    /// Adds `value` to the element. The update is atomic, so all threads on the device can add to the same element.
    ///
    /// The order of the additions is not fixed, so the last bits of a sum can differ between runs. Subnormal numbers
    /// count as zero. The addition does not order other memory accesses, and the thread does not wait for it. To add
    /// a tile or an array from shared memory, use [`TensorTiles::add`](crate::kernels::ptx::TensorTiles::add) or
    /// [`Pointer::add_bulk`].
    #[track_caller]
    pub fn atomic_add(self, value: impl IntoValue<'k, f32>) {
        let operation = MemoryOperation::AtomicAdd;
        let memory = self.memory(&operation.mnemonic(), 4, 4);
        let value = value.into_value(self.kernel()).operand();
        self.kernel().record(Operation::Memory(operation), vec![memory, value]);
    }
}

impl<'k, T: Element> Pointer<'k, Shared, T> {
    /// Returns the pointer to the same offset in the shared memory of the block with the given rank in the cluster.
    /// The verifier checks a rank that follows from constants and the rank of the executing block. The author ensures
    /// that any other rank is less than the number of blocks.
    #[track_caller]
    pub fn in_cluster_block(self, rank: impl IntoValue<'k, u32>) -> Pointer<'k, ClusterShared, T> {
        let kernel = self.kernel();
        let inputs = vec![Operand::Register(self.address()), rank.into_value(kernel).operand()];
        let register = kernel.record_register(Operation::Memory(MemoryOperation::ClusterAddress), inputs);
        Pointer::from_register(kernel, register, self.alignment())
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::CudaKernelArgument;
    use crate::kernels::ptx::tests::{Device, instructions, trace_error};
    use crate::kernels::ptx::{
        BF16, KernelBuilder, KernelSignature, Pair, Program, Rounding, SpecialRegister, WarpLayout,
    };

    use super::*;

    #[test]
    fn test_pointer_load() {
        let ptx = instructions(|k, data, sink| {
            sink.keep((data.load(), data.offset(1).load(), data.offset(-3).cast::<BF16>().load()));
            sink.keep((k.shared::<f32>(4, 16).offset(2).load(), k.local::<u64>(2, 8).load()));
        });
        assert_eq!(
            ptx,
            indoc! {"
                .local .align 8 .b8 ryft_local[16];
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                ld.global.b32 %r2, [%rd2+4];
                ld.global.b16 %rs1, [%rd2+-12];
                ld.shared.b32 %r3, [ryft_shared+8];
                ld.local.b64 %rd3, [ryft_local];
            "},
        );
    }

    #[test]
    fn test_memory_operation_variation() {
        // Threads that load from the same address agree on the value, except in their private memory.
        let branch = |body: for<'k> fn(KernelBuilder<'k>, Pointer<'k, Global, u32>) -> Value<'k, u32>| {
            let ptx = instructions(|k, data, _| {
                k.repeat((), |iteration, ()| iteration.exit_when(body(k, data).equal(1), ()));
            });
            ptx.lines().find(|line| line.contains("bra")).unwrap().to_string()
        };
        assert_eq!(branch(|_, data| data.load()), "@!%p1 bra.uni $L1;");
        assert_eq!(branch(|k, _| k.local::<u32>(1, 4).load()), "@!%p1 bra $L1;");
    }

    #[test]
    fn test_pointer_load_vector() {
        let ptx = instructions(|_, data, sink| {
            sink.keep((data.load_vector::<4>(), data.cast::<Pair<f32>>().load_vector::<2>()));
            sink.keep((data.load_vector::<8>(), data.cast::<u64>().load_vector::<4>()));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v4.b32 {%r1, %r2, %r3, %r4}, [%rd2];
                ld.global.v2.b64 {%rd3, %rd4}, [%rd2];
                ld.global.v8.b32 {%r5, %r6, %r7, %r8, %r9, %r10, %r11, %r12}, [%rd2];
                ld.global.v4.b64 {%rd5, %rd6, %rd7, %rd8}, [%rd2];
            "},
        );
    }

    #[test]
    fn test_pointer_load_invariant() {
        // Equal loads become one instruction, and a load without a use disappears.
        let ptx = instructions(|_, data, sink| {
            sink.keep((data.offset(1).load_invariant(), data.offset(1).load_invariant()));
            data.offset(2).load_invariant();
        });
        assert_eq!(ptx, "ld.param.b64 %rd2, [test_data];\nld.global.b32 %r1, [%rd2+4];\n");

        // All warps can agree on a decision that depends on the value, unless the address depends on the thread.
        fn join<'k>(k: KernelBuilder<'k>, value: Value<'k, u32>) {
            k.when(value.equal(0), || k.block_barrier().join());
        }
        instructions(|k, data, _| join(k, data.load_invariant()));
        let warps = "some warps can be missing because an enclosing condition, an earlier exit or a retirement depends \
                     on the warp";
        assert_eq!(trace_error(|k, data, _| join(k, data.load())), ("bar.sync".to_string(), warps.to_string()));
        let warp = SpecialRegister::WarpIndex;
        assert_eq!(trace_error(|k, data, _| join(k, data.offset(k.special(warp)).load_invariant())).1, warps);
    }

    #[test]
    fn test_pointer_store() {
        let ptx = instructions(|k, data, _| {
            let shared = k.shared::<BF16>(8, 16);
            data.store(5);
            shared.offset(1).store(BF16::from_bits(0x3f80));
            shared.cast::<Pair<f32>>().store_vector([k.value(Pair::new(1.0, 2.0)); 2]);
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd1, [test_data];
                st.global.b32 [%rd1], 5;
                mov.b16 %rs1, 0x3f80;
                st.shared.b16 [ryft_shared+2], %rs1;
                st.shared.v2.b64 [ryft_shared], {0x400000003f800000, 0x400000003f800000};
            "},
        );
    }

    #[test]
    fn test_pointer_atomic_add() {
        // Equal additions stay separate.
        let ptx = instructions(|k, data, _| {
            let data = data.cast::<f32>();
            data.atomic_add(1.0);
            data.atomic_add(1.0);
            data.offset(k.special(SpecialRegister::WarpThreadIndex)).offset(1).atomic_add(data.load());
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd1, [test_data];
                red.global.add.f32 [%rd1], 0f3f800000;
                red.global.add.f32 [%rd1], 0f3f800000;
                mov.u32 %r1, %laneid;
                mul.wide.u32 %rd2, %r1, 4;
                add.u64 %rd3, %rd1, %rd2;
                ld.global.b32 %r2, [%rd1];
                red.global.add.f32 [%rd3+4], %r2;
            "},
        );

        assert_eq!(
            trace_error(|_, data, _| data.cast::<BF16>().offset(1).cast::<f32>().atomic_add(1.0)),
            (
                "red.global.add.f32".to_string(),
                "the access needs an address that is a multiple of 4 bytes, but only 2 is known".to_string(),
            ),
        );
    }

    #[test]
    #[ignore = "requires a B200 or DGX Spark and ptxas"]
    fn test_pointer_atomic_add_gpu() {
        // All threads of 64 blocks add to the first element. Those with the same index also add to another one.
        let mut signature = KernelSignature::new("additions");
        let sums = signature.pointer::<f32>("sums", 4);
        let program = Program::trace(&signature, &WarpLayout::uniform(4), |k| {
            let (thread, sums) = (k.special(SpecialRegister::ThreadIndex), k.parameter(sums));
            k.repeat(k.value(0u32), |iteration, index| {
                iteration.exit_when(index.equal(8), index);
                sums.atomic_add((thread + index).round::<f32>(Rounding::NearestEven));
                sums.offset(thread + 1).atomic_add(1.0);
                index + 1
            });
            Ok(())
        });

        let device = Device::new();
        let output = device.upload(&[0.5f32; 129]);
        device.launch(program.unwrap(), [64, 1, 1], vec![CudaKernelArgument::from(output)]);

        let mut expected = [512.5; 129];
        expected[0] = (0..128).map(|thread| (0..8).map(|index| 64 * (thread + index)).sum::<u32>()).sum::<u32>() as f32;
        expected[0] += 0.5;
        assert_eq!(device.download::<f32>(output, 129), expected);
    }

    #[test]
    fn test_pointer_in_cluster_block() {
        let ptx = instructions(|k, _, sink| {
            let remote = k.shared::<u32>(8, 16).offset(4).in_cluster_block(1);
            sink.keep(remote.load());
            remote.offset(1).store(3);
        });
        assert_eq!(
            ptx,
            indoc! {"
                mov.b32 %r1, ryft_shared;
                add.u32 %r2, %r1, 16;
                mapa.shared::cluster.u32 %r3, %r2, 1;
                ld.shared::cluster.b32 %r4, [%r3];
                st.shared::cluster.b32 [%r3+4], 3;
            "},
        );
    }

    #[test]
    fn test_memory_operation_validate() {
        let error = |body: fn(KernelBuilder<'_>)| trace_error(|k, _, _| body(k));
        assert_eq!(
            error(|k| {
                k.shared::<u32>(8, 32).load_vector::<8>();
            }),
            ("ld.shared.v8.b32".to_string(), "`shared` memory has no access to 8 elements of `b32`".to_string()),
        );
        assert_eq!(
            error(|k| {
                k.shared::<u32>(3, 16).load_vector::<3>();
            })
            .1,
            "`shared` memory has no access to 3 elements of `b32`",
        );
        assert_eq!(
            error(|k| {
                k.shared::<u32>(8, 16).offset(1).load_vector::<2>();
            })
            .1,
            "the access needs an address that is a multiple of 8 bytes, but only 4 is known",
        );

        // No alignment makes this vector valid.
        assert_eq!(
            trace_error(|_, data, _| {
                data.cast::<u64>().load_vector::<8>();
            }),
            ("ld.global.v8.b64".to_string(), "`global` memory has no access to 8 elements of `b64`".to_string()),
        );
    }

    #[test]
    fn test_memory_operation_version() {
        let load = |class, count| MemoryOperation::Load { space: AddressSpace::Global, class, count };
        assert_eq!(load(RegisterClass::Bits32, 4).version(), PtxVersion::MINIMUM);
        assert_eq!(load(RegisterClass::Bits32, 8).version(), PtxVersion::new(8, 8));
        assert_eq!(load(RegisterClass::Bits64, 4).version(), PtxVersion::new(8, 8));
    }
}
