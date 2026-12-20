// ANCHOR: imports
use std::borrow::Cow;
use std::cell::Cell;
use std::fmt;
use std::rc::Rc;

use ryft::{
    Array, ArrayType, AttachedRegions, BroadcastOperation, Context, DataType,
    Domain, Mul, MulOperation, NamedAxes, NamedAxis, Operation,
    OperationProvider, ParallelVaryOperation, Parameter, ProgramError,
    Provenance, ProvenanceScope, Reduce, ReduceOperation, ReductionKind,
    RegionDriver, Typed, Value, ValueDomainDispatch,
};
// ANCHOR_END: imports

// ANCHOR: value
/// One sampled signal held in host memory, or the scalar computed from it.
#[derive(Clone, Debug)]
struct Signal {
    r#type: ArrayType,
    samples: Vec<f32>,
    context: SignalContext,
}

impl Typed for Signal {
    type Type = ArrayType;

    fn r#type(&self) -> Cow<'_, ArrayType> {
        Cow::Borrowed(&self.r#type)
    }
}

impl fmt::Display for Signal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {:?}", self.r#type, self.samples)
    }
}

// A signal can be a leaf of a parameterized structure.
impl Parameter for Signal {}

impl Value for Signal {
    // Capabilities such as `Mul` bind their operation through the context
    // that `domain` returns, instead of being implemented on `Signal`.
    type Dispatch = ValueDomainDispatch;
    type Domain = SignalContext;

    fn domain(&self) -> SignalContext {
        self.context.clone()
    }
}
// ANCHOR_END: value

// ANCHOR: operations
/// The operations that this backend accepts. Each variant wraps an
/// operation that `ryft` defines, together with its type rules.
#[derive(Clone, Debug, Operation)]
#[ryft(type(ArrayType), constant(Signal))]
enum SignalOperation {
    Mul(MulOperation<ArrayType>),
    Reduce(ReduceOperation),
}

// Binary capabilities such as `Mul` first align their inputs across the
// manual axes of a device mesh. Signals never vary over such an axis, so
// the family rejects the two operations that alignment would request.
impl OperationProvider<ArrayType, ParallelVaryOperation> for SignalOperation {
    type Operation = Self;

    fn provide(
        request: ParallelVaryOperation,
        input_types: &[&ArrayType],
    ) -> Result<Self, ProgramError> {
        let _ = (request, input_types);
        Err(ProgramError::UnsupportedOperation {
            message: "signal backend has no device mesh".to_string(),
        })
    }
}

impl OperationProvider<ArrayType, BroadcastOperation> for SignalOperation {
    type Operation = Self;

    fn provide(
        request: BroadcastOperation,
        input_types: &[&ArrayType],
    ) -> Result<Self, ProgramError> {
        let _ = (request, input_types);
        Err(ProgramError::UnsupportedOperation {
            message: "signal backend has no device mesh".to_string(),
        })
    }
}
// ANCHOR_END: operations

// ANCHOR: context
/// Executes operations on signals as soon as they are bound, and counts
/// them. Clones share one count.
#[derive(Clone, Debug, Default)]
struct SignalContext {
    bound: Rc<Cell<usize>>,
}

impl SignalContext {
    /// Stores one sample per entry of a rank-1 array.
    fn signal(&self, samples: Vec<f32>) -> Signal {
        let r#type = ArrayType::new_static(DataType::F32, [samples.len()]);
        Signal { r#type, samples, context: self.clone() }
    }

    /// Counts successful calls to `bind` across clones of this context.
    fn bound_operations(&self) -> usize {
        self.bound.get()
    }
}

impl Domain for SignalContext {
    type Type = ArrayType;
    type Value = Signal;
    type Constant = Signal;
    type Operation = SignalOperation;
}

impl Context for SignalContext {
    fn lift(&self, constant: Signal) -> Result<Signal, ProgramError> {
        Ok(constant)
    }

    fn bind<'r, O, R>(
        &self,
        operation: O,
        regions: R,
        inputs: &[Signal],
    ) -> Result<Vec<Signal>, ProgramError>
    where
        O: Into<SignalOperation>,
        R: Into<AttachedRegions<'r, Signal, SignalOperation>>,
        Signal: 'r,
        SignalOperation: 'r,
    {
        // Check the inputs with the type rules of the operation, which also
        // compute the type of the output.
        let operation = operation.into();
        let regions = regions.into();
        operation.validate_region_interfaces(&regions.region_interfaces())?;
        let input_types = inputs.iter().map(|input| input.r#type.clone());
        let input_types = input_types.collect::<Vec<_>>();
        let r#type = operation.infer_output_types(&input_types, &[])?.remove(0);

        // Compute the output for the cases this backend implements.
        let samples = match &operation {
            SignalOperation::Mul(_) if input_types[0] == input_types[1] => {
                let (left, right) = (&inputs[0].samples, &inputs[1].samples);
                left.iter().zip(right).map(|(l, r)| l * r).collect()
            }
            SignalOperation::Reduce(reduce)
                if reduce.kind() == ReductionKind::Sum =>
            {
                // A scalar has no axes and a vector has just axis 0.
                // With no axes to reduce, keep every sample.
                if reduce.axes().is_empty() {
                    inputs[0].samples.clone()
                } else {
                    vec![inputs[0].samples.iter().sum()]
                }
            }
            _ => {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!("signal backend cannot run `{operation}`"),
                });
            }
        };

        self.bound.set(self.bound.get() + 1);

        Ok(vec![Signal { r#type, samples, context: self.clone() }])
    }

    fn is_eager(&self) -> bool {
        true
    }

    fn provenance(&self) -> Provenance {
        Provenance::unknown()
    }

    fn invoke_with_provenance_origin<T, F: FnOnce() -> T>(
        &self,
        origin: Provenance,
        function: F,
    ) -> T {
        let _ = origin;
        function()
    }

    fn invoke_with_provenance_scope<T, F: FnOnce() -> T>(
        &self,
        scope: ProvenanceScope,
        function: F,
    ) -> T {
        let _ = scope;
        function()
    }
}

// The context binds no named axes, because the backend has no device mesh
// and no batching transform runs inside it.
impl NamedAxes for SignalContext {
    fn named_axis(&self, name: &str) -> Option<NamedAxis> {
        let _ = name;
        None
    }

    fn named_axes(&self) -> Vec<(String, NamedAxis)> {
        Vec::new()
    }
}
// ANCHOR_END: context

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Run the function on the reference backend.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let expected = energy(samples)?.elements::<f32>()?;
    println!("Array:  energy = {expected:?}");

    // Create a context for the new backend and run the same function
    // on a signal that belongs to it.
    let context = SignalContext::default();
    let samples = context.signal(vec![-2.0, 0.0, 3.0]);
    let output = energy(samples.clone())?;
    println!("Signal: energy = {output}");
    println!("bound operations: {}", context.bound_operations());
    assert_eq!(output.samples, expected);
    assert_eq!(context.bound_operations(), 2);

    // Bind a sum over no axes directly. Calling `sum(&[])` would skip
    // the backend, so it would miss a mistake in this case of `bind`.
    let identity = ReduceOperation::new(vec![], ReductionKind::Sum);
    let inputs = std::slice::from_ref(&samples);
    let outputs = context.bind(identity, Vec::new(), inputs)?;
    let unchanged = &outputs[0];
    println!("sum over no axes: {unchanged}");
    assert_eq!(context.bound_operations(), 3);
    assert_eq!(unchanged.r#type, samples.r#type);
    let count = unchanged.r#type.element_count()?;
    assert_eq!(count, Some(unchanged.samples.len()));
    assert_eq!(unchanged.samples, samples.samples);

    // Ask for broadcasting and a maximum. These are valid for the input
    // types, but both fail on this backend and leave the count unchanged.
    assert!(matches!(
        samples.mul(&output),
        Err(ProgramError::UnsupportedOperation { .. })
    ));
    let error = samples.max(&[0]).unwrap_err();
    println!("max: {error}");
    assert!(matches!(error, ProgramError::UnsupportedOperation { .. }));
    assert_eq!(context.bound_operations(), 3);

    Ok(())
}
// ANCHOR_END: main
