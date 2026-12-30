//! Explicit register arithmetic outside the checked set of [GPU operations](super::GpuOperation).
//!
//! A [`NativeBlock`] maps equally shaped `F32` arrays through straight-line code. Each [intrinsic](NativeIntrinsic)
//! consumes registers in the current thread and produces another register. The last result becomes an element of
//! the output. For example, an intrinsic with inputs `[0, 1]` followed by one with inputs `[2]` describes:
//!
//! ```text
//!   %0 = lhs[i] ─┐
//!                ├─► first(%0, %1) ─► %2 ─► second(%2) ─► output[i]
//!   %1 = rhs[i] ─┘
//! ```
//!
//! The compiler owns the iteration, loads, stores, scratch allocation and publication barrier. The declaration permits
//! no reference inputs, memory effects, communication, asynchronous work or additional scratch. Intrinsic names,
//! signatures and behavior are trusted. Admission requires an [opt-in][unverified] for the exact kernel. Neither
//! [`Compiler::interpret`](super::Compiler::interpret) nor the
//! [host interpreter](ryft_kernels::KernelDefinition::interpret) can execute these operations.
//!
//! [unverified]: crate::kernels::gpu::scheduling::Schedule::with_unverified_native_code

use ryft_core::{ArrayIrType, DataType, TypeError};

/// One call in a [`NativeBlock`]. Its result is available to subsequent calls in the block.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct NativeIntrinsic {
    /// LLVM intrinsic name, including the `llvm.` prefix and any overload suffix.
    name: &'static str,

    /// Registers passed as arguments, in call order. The inputs of the enclosing block occupy the first registers and
    /// each preceding call adds one more.
    inputs: &'static [usize],
}

impl NativeIntrinsic {
    /// Describes one call. [Block construction](NativeBlock::new) checks that all input registers are defined.
    pub const fn new(name: &'static str, inputs: &'static [usize]) -> Self {
        Self { name, inputs }
    }

    /// Returns the LLVM intrinsic name, including any overload suffix.
    #[inline]
    pub fn name(self) -> &'static str {
        self.name
    }

    /// Returns the register indices. Block inputs come first, followed by the result of each preceding call.
    #[inline]
    pub fn inputs(self) -> &'static [usize] {
        self.inputs
    }
}

/// A register computation for [`GpuOperation::Native`](super::GpuOperation::Native).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct NativeBlock {
    /// Number of input arrays, which is always positive. Their current elements occupy registers `0..inputs`.
    inputs: usize,

    /// Non-empty sequence of calls in issue order. Call `i` defines register `inputs + i` and reads only registers
    /// defined before it. The last call produces the output element.
    calls: &'static [NativeIntrinsic],
}

impl NativeBlock {
    /// Declares a pointwise function with `inputs` arguments and one result. All registers have type `F32`.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] for an empty block, a missing argument, an invalid name or an undefined register.
    ///
    /// # Safety
    ///
    /// Each call must name a valid LLVM intrinsic with the declared `F32` arguments and one `F32` result on every
    /// target where this block can be compiled. It must accept every `F32` bit pattern, including NaNs, and be
    /// deterministic, free of effects and independent of other threads. It must never access memory or synchronize.
    /// Violating this contract can invalidate compiler assumptions or cause undefined behavior in the native compiler
    /// or the generated program.
    pub unsafe fn new(inputs: usize, calls: &'static [NativeIntrinsic]) -> Result<Self, TypeError> {
        if inputs == 0 || calls.is_empty() || inputs.checked_add(calls.len()).is_none() {
            return Err(TypeError::invalid("a native block requires inputs and a non-empty register sequence"));
        }

        for (index, call) in calls.iter().enumerate() {
            if !call.name.starts_with("llvm.") || call.name.len() == 5 || call.name.contains('\0') {
                return Err(TypeError::invalid(format!("invalid LLVM intrinsic name at call {index}")));
            }

            if let Some(input) = call.inputs.iter().find(|&&input| input >= inputs + index) {
                return Err(TypeError::invalid(format!("native call {index} uses undefined register {input}")));
            }
        }

        Ok(Self { inputs, calls })
    }

    /// Returns the number of input arrays.
    #[inline]
    pub fn input_count(&self) -> usize {
        self.inputs
    }

    /// Returns the intrinsic calls in issue order.
    #[inline]
    pub fn calls(&self) -> &'static [NativeIntrinsic] {
        self.calls
    }

    /// Requires the same logical and physical array type for every argument and the result.
    pub(super) fn infer_output_types(&self, inputs: &[ArrayIrType]) -> Result<Vec<ArrayIrType>, TypeError> {
        if inputs.len() != self.inputs
            || !matches!(&inputs[0], ArrayIrType::Array(array) if array.data_type() == DataType::F32)
            || inputs.iter().any(|input| input != &inputs[0])
        {
            return Err(TypeError::invalid(format!(
                "a native block requires {} arrays with the same `F32` type",
                self.inputs,
            )));
        }

        Ok(vec![inputs[0].clone()])
    }

    /// Encodes register identities and intrinsic names by value. No process-local pointers enter the key.
    pub(super) fn semantic_key(&self) -> Vec<u8> {
        let mut key = b"ryft-mosaic.gpu.operations.v1\0native\0".to_vec();
        key.extend_from_slice(&(self.inputs as u64).to_le_bytes());
        key.extend_from_slice(&(self.calls.len() as u64).to_le_bytes());
        for call in self.calls {
            key.extend_from_slice(call.name.as_bytes());
            key.push(0);
            key.extend_from_slice(&(call.inputs.len() as u64).to_le_bytes());
            for &input in call.inputs {
                key.extend_from_slice(&(input as u64).to_le_bytes());
            }
        }
        key
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, ArrayType, Context, Mul, ProgramError, ReferenceRead, ReferenceWrite};
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration,
        KernelDefinition, KernelOperation, KernelParameter, KernelParameterAccess, KernelSchedule, KernelSetting,
    };

    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::scheduling::explicit::Schedule;
    use crate::kernels::gpu::scheduling::work::LoopWork;
    use crate::kernels::gpu::{Compiler, Error, ExplicitKernel, Launch, Options, Target};

    use super::*;

    /// A pure unary intrinsic whose input is the first register of the block.
    const EXPONENTIAL: NativeIntrinsic = NativeIntrinsic::new("llvm.nvvm.ex2.approx.ftz", &[0]);

    /// Applies two base-two exponentials to the input register. Otherwise only the first result is used.
    fn exponential_block(twice: bool) -> NativeBlock {
        const SECOND: NativeIntrinsic = NativeIntrinsic::new("llvm.nvvm.ex2.approx.ftz", &[1]);

        // SAFETY: Each call takes and returns a single `F32` register. The native approximation has no memory effects
        // and each thread can evaluate it independently for every `F32` input.
        unsafe { NativeBlock::new(1, if twice { &[EXPONENTIAL, SECOND] } else { &[EXPONENTIAL, EXPONENTIAL] }) }
            .unwrap()
    }

    /// Binds one array that the kernel reads and overwrites.
    fn call(length: usize) -> KernelCallOperation {
        let array = ArrayType::new_static(DataType::F32, [length]);
        let parameter = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap()
    }

    /// Applies an [`exponential_block`] to every element of the input in place.
    fn exponential(twice: bool) -> KernelDefinition<GpuOperation> {
        KernelDefinition::trace(call(32), |(references, _)| {
            let operation = KernelOperation::Extension(GpuOperation::Native(exponential_block(twice)));
            let result = references[0].context().bind(operation, vec![], &[references[0].read()?])?;
            references[0].write(&result[0])
        })
        .unwrap()
    }

    #[test]
    fn test_native_block_new() {
        // The first result would occupy register 1, so a call cannot consume its own output.
        const FORWARD: NativeIntrinsic = NativeIntrinsic::new("llvm.nvvm.ex2.approx.ftz", &[1]);
        const EMPTY: NativeIntrinsic = NativeIntrinsic::new("llvm.", &[0]);
        const FOREIGN: NativeIntrinsic = NativeIntrinsic::new("nvvm.ex2.approx.ftz", &[0]);
        const TERMINATED: NativeIntrinsic = NativeIntrinsic::new("llvm.nvvm\0", &[0]);
        let cases: [(usize, &'static [NativeIntrinsic], &str); 6] = [
            (0, &[EXPONENTIAL], "a native block requires inputs and a non-empty register sequence"),
            (1, &[], "a native block requires inputs and a non-empty register sequence"),
            (1, &[FORWARD], "native call 0 uses undefined register 1"),
            (1, &[EXPONENTIAL, EMPTY], "invalid LLVM intrinsic name at call 1"),
            (1, &[FOREIGN], "invalid LLVM intrinsic name at call 0"),
            (1, &[TERMINATED], "invalid LLVM intrinsic name at call 0"),
        ];
        for (inputs, calls, expected) in cases {
            // SAFETY: Construction rejects each block before it can be compiled.
            let result = unsafe { NativeBlock::new(inputs, calls) };
            assert_eq!(result, Err(TypeError::invalid(expected)));
        }
    }

    #[test]
    fn test_native_block_infer_output_types() {
        // SAFETY: The test infers types without compiling the block.
        let block = unsafe { NativeBlock::new(2, &[EXPONENTIAL]) }.unwrap();
        let array = |data_type, length| ArrayIrType::Array(ArrayType::new_static(data_type, [length]));
        let input = array(DataType::F32, 4);
        assert_eq!(block.infer_output_types(&[input.clone(), input.clone()]), Ok(vec![input.clone()]));
        for inputs in [
            vec![input.clone()],
            vec![input.clone(), array(DataType::F32, 8)],
            vec![array(DataType::F16, 4), array(DataType::F16, 4)],
        ] {
            assert_eq!(
                block.infer_output_types(&inputs),
                Err(TypeError::invalid("a native block requires 2 arrays with the same `F32` type")),
            );
        }
    }

    #[test]
    fn test_schedule_with_unverified_native_code() {
        let definition = exponential(true);
        let input = Array::vector(vec![1.0f32; 32]).unwrap();
        assert!(matches!(
            definition.interpret(vec![input.clone()], 1),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "the host interpreter cannot execute unchecked native code",
        ));

        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::default();
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Unsupported { operation: "mosaic_gpu.native", requested, .. })
                if requested == "unchecked native code requires `Schedule::with_unverified_native_code` \
                    for this kernel",
        ));
        let rejected = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(rejected.tuning_key(vec![]), None);

        let work = LoopWork::new(&kernel).unwrap();
        let unverified =
            options.clone().with_loop_schedule(Schedule::ordinary(&work).with_unverified_native_code().unwrap());
        let report = Compiler.report(&kernel, &target, &unverified, &schedule);
        assert_eq!(report.settings()["unverified_native_code"], KernelSetting::Applied("2".into()));
        assert_ne!(
            Compiler.configuration_key(&target, &options, &schedule).unwrap(),
            Compiler.configuration_key(&target, &unverified, &schedule).unwrap(),
        );
        Compiler.compile(&kernel, &target, &unverified, &schedule).unwrap();

        // The opt-in authorizes the device code. The host still has no implementation of the intrinsics.
        assert!(matches!(
            Compiler.interpret(&kernel, &target, &unverified, &schedule, vec![input], 1),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "cannot interpret an unverified GPU schedule",
        ));

        // Both blocks use the same instructions. Only the input register of the second call changes.
        let other = exponential(false);
        assert_ne!(definition.semantic_key().unwrap(), other.semantic_key().unwrap());
        assert!(matches!(
            Compiler.admit(&other.verify().unwrap(), &target, &unverified, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "the loop schedule belongs to a different kernel or loop configuration",
        ));
    }

    #[test]
    fn test_schedule_with_unverified_native_code_of_traced_kernel() {
        // Only the second warp squares the input. The whole block then evaluates the native exponentials.
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(64).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call(64), launch, |kernel, references, _| {
            let input = references[0].read()?;
            let square = kernel.warps(1..2, || input.mul(&input))?;
            let operation = KernelOperation::Extension(GpuOperation::Native(exponential_block(true)));
            let result = references[0].context().bind(operation, vec![], &[square])?;
            references[0].write(&result[0])
        })
        .unwrap();

        // Tracing binds the launch and the warp role. It never authorizes unchecked code on its own.
        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new();
        let traced = Options::default().with_loop_schedule(choice.clone());
        assert!(matches!(
            Compiler.admit(&kernel, &target, &traced, &schedule),
            Err(KernelCompilationError::Unsupported { operation: "mosaic_gpu.native", .. }),
        ));

        // The opt-in composes with the role and with any other ordinary choice.
        let choice = choice.with_unverified_native_code().unwrap().with_dynamic_grid().unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let work = LoopWork::new(&kernel).unwrap();
        let id = work.entry().rows().next().unwrap().instruction();
        assert_eq!(report.settings()["unverified_native_code"], KernelSetting::Applied("2".into()));
        assert_eq!(
            report.settings()[&format!("row_warps[{},{}]", id.region().index(), id.index())],
            KernelSetting::Applied("1..2, strip width 1, shared memory".into()),
        );
        report.require_applied("dynamic_grid").unwrap();
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
    }
}
