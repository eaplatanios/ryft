//! Kernel definitions with an explicit operation family, a Rust schedule function and a renamed namespace.

use std::error::Error;

use pretty_assertions::assert_eq;

use ryft_core::{Array, ArrayType, DataType, TypeError};
use ryft_kernels::{
    KernelDefinition, KernelError, KernelInitializationError, KernelParameterAccess, KernelSchedule, PeerKernel,
    VerifiedKernel,
};
use ryft_macros::kernel;

use crate::kernels_alias;

/// Selects the portable family explicitly so the same kernel can also be checked with the host interpreter.
type Family = kernels_alias::NoKernelExtension;

/// Require a whole tile of the selected width even though the portable kernel accepts any width. The name deliberately
/// coincides with the generated companion.
fn scheduled<const WIDTH: usize>(kernel: &VerifiedKernel<'_>) -> Result<KernelSchedule, TypeError> {
    let tile = kernel.definition().operation().parameters()[0].referent_type();
    if tile.dimension(0).value() != Some(WIDTH) {
        return Err(TypeError::invalid("incompatible tile width"));
    }

    Ok(KernelSchedule::new().with_maximum_scratch_bytes(WIDTH * size_of::<i32>()))
}

#[kernel(
    crate = "self::kernels_alias",
    extension = self::Family,
    schedule = self::scheduled::<2> -> Result<KernelSchedule, Box<dyn Error>>,
)]
fn update(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    state.store(state.load() + 1);
}

#[kernel(crate = "self::kernels_alias", extension = self::Family)]
fn exchange(
    #[input(data_type = I32, rank = 1)] local: &Array,
    #[output(peer, data_type = I32, shape = [local.shape()[0]])] remote: &mut Array,
) {
    remote.store(local.load());
}

/// Omitting the family also exposes the portable callable.
#[kernel(crate = "crate::kernels_alias", schedule = scheduled::<2> -> Result<KernelSchedule, Box<dyn Error>>)]
fn portable_update(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    state.store(state.load() + 1);
}

#[kernel(crate = "ryft_kernels", schedule = scheduled::<2> -> Result<KernelSchedule, Box<dyn Error>>)]
fn incomplete(#[output(data_type = I32, shape = [1])] output: &mut Array) {}

#[test]
fn test_kernel_explicit_extension() {
    let r#type = ArrayType::new_static(DataType::I32, [2]);
    let definition: KernelDefinition<Family> = update::definition(&r#type).unwrap();
    let portable = portable_update::definition(&r#type).unwrap();
    assert_eq!(definition.semantic_key().unwrap(), portable.semantic_key().unwrap());
    assert_eq!(definition.body().to_string(), portable.body().to_string());
    assert_eq!(definition.references(), portable.references());
    assert_eq!(definition.references().parameter(0).unwrap().access(), KernelParameterAccess::ReadWrite);
    assert_eq!(definition.operation().aliases(), vec![(0, 0)]);
    definition.verify().unwrap();

    let input = Array::vector(vec![2i32, -1]).unwrap();
    let expected = Array::vector(vec![3i32, 0]).unwrap();
    assert_eq!(portable_update(&input), Ok(expected.clone()));
    assert_eq!(definition.interpret(vec![input], 1), Ok(vec![expected]));
}

#[test]
fn test_kernel_explicit_extension_peers() {
    let r#type = ArrayType::new_static(DataType::I32, [2]);
    let kernel: PeerKernel<Family> = exchange::definition(&r#type).unwrap();
    let first = [Array::vector(vec![3i32, -4]).unwrap()];
    let second = [Array::vector(vec![0i32, 2]).unwrap()];
    assert_eq!(kernel.interpret([&first, &second], 1), Ok([second.to_vec(), first.to_vec()]));
}

#[test]
fn test_kernel_scheduled() {
    let r#type = ArrayType::new_static(DataType::I32, [2]);
    let (definition, schedule) = update::scheduled(&r#type).unwrap();
    let (portable, portable_schedule) = portable_update::scheduled(&r#type).unwrap();
    assert_eq!(definition.semantic_key().unwrap(), portable.semantic_key().unwrap());
    assert_eq!(schedule, KernelSchedule::new().with_maximum_scratch_bytes(8));
    assert_eq!(portable_schedule, scheduled::<2>(&portable.verify().unwrap()).unwrap());

    // Only the companion asks the schedule function to accept this specialization.
    let narrow = ArrayType::new_static(DataType::I32, [1]);
    let error = portable_update::scheduled(&narrow).unwrap_err();
    assert_eq!(error.downcast_ref::<TypeError>(), Some(&TypeError::invalid("incompatible tile width")));
    portable_update::definition(&narrow).unwrap().verify().unwrap();
    assert_eq!(portable_update(&Array::vector(vec![4i32]).unwrap()), Ok(Array::vector(vec![5i32]).unwrap()));
}

#[test]
fn test_kernel_scheduled_errors() {
    let scalar = ArrayType::scalar(DataType::I32);
    let error = update::scheduled(&scalar).unwrap_err();
    assert_eq!(error.downcast_ref::<KernelError>(), Some(&update::definition(&scalar).unwrap_err()));

    // Verification must reject the unwritten output before the schedule function checks the tile width.
    let error = incomplete::scheduled().unwrap_err();
    assert_eq!(
        error.downcast_ref::<KernelInitializationError>(),
        Some(&KernelInitializationError::IncompleteBody { parameter: 0 }),
    );
}
