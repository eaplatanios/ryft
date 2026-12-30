//! The StableHLO dialect provides an [`Operation`](crate::Operation) set for high-level operations (HLO) in machine
//! learning (ML) models. StableHLO works as a portability layer between different ML frameworks and ML compilers:
//! ML frameworks that produce StableHLO programs are compatible with ML compilers that consume StableHLO programs.
//!
//! Refer to the [official StableHLO documentation](https://openxla.org/stablehlo/spec) for more information.
use ryft_xla_sys::bindings::mlirGetDialectHandle__stablehlo__;

use crate::{DialectHandle, Error};

pub mod attributes;
pub mod operations;
pub mod passes;
pub mod serialization;
pub mod types;

pub use attributes::*;
#[allow(deprecated)]
pub use operations::*;
pub use passes::*;
pub use serialization::*;
pub use types::*;

impl DialectHandle<'_, '_> {
    /// Returns a [`DialectHandle`] for the StableHLO [`Dialect`](crate::Dialect).
    pub fn stable_hlo() -> Result<Self, Error> {
        unsafe { Self::from_c_api(mlirGetDialectHandle__stablehlo__()) }
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_xla_sys::bindings::stablehloEvalModule;

    use crate::{Attribute, AttributeRef, Context, DialectHandle, DialectRegistry};

    #[test]
    fn test_stable_hlo_dialect() {
        let handle = DialectHandle::stable_hlo().unwrap();
        assert_eq!(handle.namespace().unwrap(), "stablehlo");

        // Check that registration works (both in the context and in a registry).
        let context = Context::new();
        let registry = DialectRegistry::new();
        registry.insert(handle);
        context.register_dialect(handle);

        // Check that loading works.
        let context = Context::new();
        let dialect_1 = context.load_dialect(handle).unwrap();
        assert_eq!(dialect_1.namespace().unwrap(), "stablehlo");

        // Check that comparison works.
        let dialect_2 = context.load_dialect(DialectHandle::stable_hlo().unwrap()).unwrap();
        assert_eq!(dialect_1, dialect_2);
    }

    #[test]
    fn test_stable_hlo_evaluate_unsigned_indices() {
        let context = Context::new();
        context.load_dialect(DialectHandle::func().unwrap()).unwrap();
        context.load_dialect(DialectHandle::stable_hlo().unwrap()).unwrap();
        let module = context
            .parse_module(indoc! {r#"
                module {
                  func.func @main() -> (tensor<2xi32>, tensor<2x2xi32>, tensor<4xi32>) {
                    %a = stablehlo.constant dense<[1, 2, 3, 4]> : tensor<4xi32>
                    %i = stablehlo.constant dense<200> : tensor<ui8>
                    %j = stablehlo.constant dense<[1, 18446744073709551615]> : tensor<2xui64>
                    %slice = stablehlo.dynamic_slice %a, %i, sizes = [2] : (tensor<4xi32>, tensor<ui8>) -> tensor<2xi32>
                    %gather = "stablehlo.gather"(%a, %j) {
                      dimension_numbers = #stablehlo.gather<
                        offset_dims = [1], start_index_map = [0], index_vector_dim = 1>,
                      slice_sizes = array<i64: 2>
                    } : (tensor<4xi32>, tensor<2xui64>) -> tensor<2x2xi32>
                    %updates = stablehlo.constant dense<[[5, 6], [7, 8]]> : tensor<2x2xi32>
                    %scatter = "stablehlo.scatter"(%a, %j, %updates) ({
                      ^bb0(%old: tensor<i32>, %new: tensor<i32>):
                        stablehlo.return %new : tensor<i32>
                    }) {
                      scatter_dimension_numbers = #stablehlo.scatter<
                        update_window_dims = [1], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>
                    } : (tensor<4xi32>, tensor<2xui64>, tensor<2x2xi32>) -> tensor<4xi32>
                    return %slice, %gather, %scatter : tensor<2xi32>, tensor<2x2xi32>, tensor<4xi32>
                  }
                }
            "#})
            .unwrap();

        // Reads clamp to the last complete window. An out-of-bounds scatter must skip the entire window,
        // even when adding the second element's offset to the start index would overflow.
        let mut error = 0;
        let results = {
            let _guard = context.borrow_mut();
            unsafe { stablehloEvalModule(module.to_c_api(), 0, std::ptr::null(), c"".as_ptr(), &mut error) }
        };
        assert_eq!(error, 0);
        let results = unsafe { AttributeRef::from_c_api(results, &context) }.unwrap();
        assert_eq!(
            results.to_string(),
            concat!(
                "[dense<[3, 4]> : tensor<2xi32>, dense<[[2, 3], [3, 4]]> : tensor<2x2xi32>, ",
                "dense<[1, 5, 6, 4]> : tensor<4xi32>]",
            ),
        );
    }
}
