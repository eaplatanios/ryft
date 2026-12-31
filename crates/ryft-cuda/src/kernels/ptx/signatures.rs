//! Names and types of the parameters of a kernel.

use std::iter::once;
use std::marker::PhantomData;

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::memory::MemoryOperation;
use crate::kernels::ptx::instructions::{Operand, Operation, Register, Symbol};
use crate::kernels::ptx::types::{Element, ElementType, Global};
use crate::kernels::ptx::values::{Pointer, Value};

/// Exported name and parameters of a kernel.
///
/// Each declaration returns a typed handle that [`KernelBuilder::parameter`] resolves inside the trace.
/// Launch arguments follow the order of the declarations.
///
/// ```
/// # use ryft_cuda::kernels::ptx::KernelSignature;
/// let mut signature = KernelSignature::new("scale");
/// let array = signature.pointer::<f32>("array", 16);
/// let count = signature.scalar::<u32>("count");
/// # let _ = (array, count);
/// ```
#[derive(Clone, Debug)]
pub struct KernelSignature {
    /// Exported symbol.
    name: String,

    /// Parameters in launch order.
    parameters: Vec<Parameter>,
}

impl KernelSignature {
    /// Creates a signature without parameters.
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), parameters: vec![] }
    }

    /// Declares a pointer to device memory whose address is a multiple of `alignment` bytes. The launcher rejects
    /// addresses that are not aligned to the largest alignment of any parameter.
    pub fn pointer<T: Element>(&mut self, name: impl Into<String>, alignment: u32) -> PointerParameter<T> {
        let index = self.declare(name.into(), ParameterType::Pointer { alignment });
        PointerParameter { index, alignment, marker: PhantomData }
    }

    /// Declares a scalar that is passed by value.
    pub fn scalar<T: Element>(&mut self, name: impl Into<String>) -> ScalarParameter<T> {
        let index = self.declare(name.into(), ParameterType::Scalar(T::TYPE));
        ScalarParameter { index, marker: PhantomData }
    }

    /// Declares a tensor map that is passed by value. A tensor map is an opaque 128-byte descriptor that the CUDA
    /// driver encodes.
    pub fn tensor_map(&mut self, name: impl Into<String>) -> TensorMapParameter {
        TensorMapParameter { index: self.declare(name.into(), ParameterType::TensorMap) }
    }

    /// Returns the exported symbol.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the parameters in launch order.
    pub(super) fn parameters(&self) -> &[Parameter] {
        &self.parameters
    }

    /// Checks that all names are valid and unique and that the types can be parameters.
    pub(super) fn validate(&self) -> Result<(), Error> {
        let invalid = |message: String| Err(Error::InvalidSignature { message });
        for name in once(&self.name).chain(self.parameters.iter().map(|parameter| &parameter.name)) {
            let valid = name.starts_with(|character: char| character.is_ascii_alphabetic())
                && name.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
            if !valid {
                return invalid(format!("`{name}` is not a letter followed by letters, digits and underscores"));
            }
        }

        // The symbols of the emitted module start with this prefix.
        if self.name == "ryft" || self.name.starts_with("ryft_") {
            return invalid(format!("kernel `{}` has a name that is reserved for generated symbols", self.name));
        }

        for (index, parameter) in self.parameters.iter().enumerate() {
            if self.parameters[..index].iter().any(|other| other.name == parameter.name) {
                return invalid(format!("parameter `{}` is declared twice", parameter.name));
            }

            match parameter.r#type {
                ParameterType::Pointer { alignment } if !alignment.is_power_of_two() => {
                    return invalid(format!(
                        "the alignment {} of parameter `{}` is not a power of two",
                        alignment, parameter.name,
                    ));
                }
                ParameterType::Scalar(r#type) if r#type.is_pair() => {
                    return invalid(format!("parameter `{}` cannot have the packed type `{}`", parameter.name, r#type));
                }
                _ => {}
            }
        }

        Ok(())
    }

    /// Appends a parameter and returns its index.
    fn declare(&mut self, name: String, r#type: ParameterType) -> u32 {
        self.parameters.push(Parameter { name, r#type });
        self.parameters.len() as u32 - 1
    }
}

/// Name and type of one parameter.
#[derive(Clone, Debug)]
pub(super) struct Parameter {
    /// Name in the emitted PTX, which also contains the name of the kernel.
    name: String,

    /// Type of the launch argument.
    r#type: ParameterType,
}

impl Parameter {
    /// Returns the name of the parameter.
    pub(super) fn name(&self) -> &str {
        &self.name
    }

    /// Returns the type of the launch argument.
    pub(super) fn r#type(&self) -> ParameterType {
        self.r#type
    }
}

/// Type of a launch argument.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum ParameterType {
    /// Address in device memory.
    Pointer {
        /// Power of two that divides the address.
        alignment: u32,
    },

    /// Scalar passed by value.
    Scalar(ElementType),

    /// Opaque tensor map descriptor passed by value.
    TensorMap,
}

/// Handle of a declared parameter that a trace turns into a device value.
pub trait KernelParameter: private::Sealed + Copy {
    /// Device value of the parameter in a trace.
    type Value<'k>;

    /// Records the access to the parameter.
    #[track_caller]
    fn read(self, kernel: KernelBuilder<'_>) -> Self::Value<'_>;
}

/// Handle of a pointer parameter.
#[derive(Copy, Clone, Debug)]
pub struct PointerParameter<T> {
    /// Position in the signature.
    index: u32,

    /// Declared alignment in bytes.
    alignment: u32,

    /// Element type of the memory.
    marker: PhantomData<T>,
}

impl<T: Element> private::Sealed for PointerParameter<T> {}

impl<T: Element> KernelParameter for PointerParameter<T> {
    type Value<'k> = Pointer<'k, Global, T>;

    #[track_caller]
    fn read(self, kernel: KernelBuilder<'_>) -> Pointer<'_, Global, T> {
        let expected = ParameterType::Pointer { alignment: self.alignment };
        let register = load_parameter(kernel, self.index, expected, MemoryOperation::LoadParameter(ElementType::U64));
        Pointer::from_register(kernel, register, self.alignment)
    }
}

/// Handle of a scalar parameter.
#[derive(Copy, Clone, Debug)]
pub struct ScalarParameter<T> {
    /// Position in the signature.
    index: u32,

    /// Type of the scalar.
    marker: PhantomData<T>,
}

impl<T: Element> private::Sealed for ScalarParameter<T> {}

impl<T: Element> KernelParameter for ScalarParameter<T> {
    type Value<'k> = Value<'k, T>;

    #[track_caller]
    fn read(self, kernel: KernelBuilder<'_>) -> Value<'_, T> {
        let expected = ParameterType::Scalar(T::TYPE);
        let register = load_parameter(kernel, self.index, expected, MemoryOperation::LoadParameter(T::TYPE));
        Value::from_operand(kernel, Operand::Register(register))
    }
}

/// Handle of a tensor map parameter.
#[derive(Copy, Clone, Debug)]
pub struct TensorMapParameter {
    /// Position in the signature.
    index: u32,
}

impl private::Sealed for TensorMapParameter {}

impl KernelParameter for TensorMapParameter {
    type Value<'k> = TensorMap<'k>;

    #[track_caller]
    fn read(self, kernel: KernelBuilder<'_>) -> TensorMap<'_> {
        let register = load_parameter(kernel, self.index, ParameterType::TensorMap, MemoryOperation::ParameterAddress);
        TensorMap { kernel, address: register }
    }
}

/// Descriptor of a tensor in device memory, which bulk copies address by coordinates.
#[derive(Copy, Clone, Debug)]
pub struct TensorMap<'k> {
    /// Builder that records the copies.
    kernel: KernelBuilder<'k>,

    /// Generic address of the descriptor.
    address: Register,
}

impl<'k> TensorMap<'k> {
    /// Returns the builder that records the copies.
    pub(super) fn kernel(self) -> KernelBuilder<'k> {
        self.kernel
    }

    /// Returns the generic address of the descriptor.
    pub(super) fn address(self) -> Register {
        self.address
    }
}

/// Records an access to the parameter at `index` after checking that the handle belongs to the traced signature.
#[track_caller]
fn load_parameter(
    kernel: KernelBuilder<'_>,
    index: u32,
    expected: ParameterType,
    operation: MemoryOperation,
) -> Register {
    if kernel.parameter_type(index) != Some(expected) {
        kernel.fail("ld.param", "the parameter handle belongs to another signature".to_string());
    }

    kernel.record_register(Operation::Memory(operation), vec![Operand::Symbol(Symbol::Parameter(index))])
}

/// Seals the traits of this module.
mod private {
    /// Prevents implementations outside this module.
    pub trait Sealed {}
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::trace_error;
    use crate::kernels::ptx::types::{BF16, Pair};
    use crate::kernels::ptx::{Program, Target, WarpLayout};

    use super::*;

    #[test]
    fn test_kernel_signature_validate() {
        /// Declares two parameters and returns the error of the signature.
        fn error(name: &str, declare: impl FnOnce(&mut KernelSignature)) -> String {
            let mut signature = KernelSignature::new(name);
            signature.scalar::<u32>("count");
            declare(&mut signature);
            signature.validate().unwrap_err().to_string()
        }

        let message = "is not a letter followed by letters, digits and underscores";
        assert_eq!(error("1st", |_| {}), format!("`1st` {message}"));
        assert_eq!(error("", |_| {}), format!("`` {message}"));
        assert_eq!(
            error("ryft_shared", |_| {}),
            "kernel `ryft_shared` has a name that is reserved for generated symbols"
        );
        assert_eq!(
            error("test", |signature| {
                signature.tensor_map("a.b");
            }),
            format!("`a.b` {message}"),
        );
        assert_eq!(
            error("test", |signature| {
                signature.pointer::<f32>("count", 4);
            }),
            "parameter `count` is declared twice",
        );
        assert_eq!(
            error("test", |signature| {
                signature.pointer::<f32>("array", 12);
            }),
            "the alignment 12 of parameter `array` is not a power of two",
        );
        assert_eq!(
            error("test", |signature| {
                signature.scalar::<Pair<f32>>("pair");
            }),
            "parameter `pair` cannot have the packed type `f32x2`",
        );
    }

    #[test]
    fn test_kernel_parameter_read() {
        let mut signature = KernelSignature::new("test");
        let array = signature.pointer::<f64>("array", 8);
        let half = signature.scalar::<BF16>("half");
        let map = signature.tensor_map("map");
        let program = Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            let array = k.parameter(array);
            assert_eq!(array.alignment(), 8);
            array.store(k.parameter(half).convert::<f32>().convert::<f64>());
            array
                .cast::<u64>()
                .offset(1)
                .store(Value::from_operand(k, Operand::Register(k.parameter(map).address())));
            Ok(())
        });
        let ptx = program.unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        assert_eq!(
            ptx.text(),
            indoc! {"
                .version 8.6
                .target sm_100a
                .address_size 64

                .visible .entry test(
                    .param .u64 .ptr .global .align 8 test_array,
                    .param .b16 test_half,
                    .param .align 64 .b8 test_map[128]
                )
                .reqntid 32, 1, 1
                {
                    .reg .b16 %rs<2>;
                    .reg .b32 %r<2>;
                    .reg .b64 %rd<4>;

                    ld.param.b64 %rd1, [test_array];
                    ld.param.b16 %rs1, [test_half];
                    cvt.f32.bf16 %r1, %rs1;
                    cvt.f64.f32 %rd2, %r1;
                    st.global.b64 [%rd1], %rd2;
                    mov.b64 %rd3, test_map;
                    cvta.param.u64 %rd3, %rd3;
                    st.global.b64 [%rd1+8], %rd3;
                    ret;
                }
            "},
        );

        // A handle from another signature does not match.
        let (instruction, message) = trace_error(|k, _, sink| sink.keep(k.parameter(half)));
        assert_eq!(instruction, "ld.param");
        assert_eq!(message, "the parameter handle belongs to another signature");
    }
}
