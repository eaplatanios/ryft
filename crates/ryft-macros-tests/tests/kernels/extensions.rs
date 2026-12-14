//! Definition-only kernels with an explicit operation family and a renamed namespace.

use pretty_assertions::assert_eq;
use ryft_core::{Array, ArrayType, DataType};
use ryft_kernels::{KernelDefinition, KernelParameterAccess};
use ryft_macros::kernel;

use crate::kernels_alias;

/// Selects the portable family explicitly so the same kernel can also be checked with the host interpreter.
type Family = kernels_alias::NoKernelExtension;

#[kernel(crate = "self::kernels_alias", extension = self::Family)]
fn update(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    state.store(state.load() + 1);
}

/// Omitting the family also exposes the portable callable.
#[kernel(crate = "crate::kernels_alias")]
fn portable_update(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    state.store(state.load() + 1);
}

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
