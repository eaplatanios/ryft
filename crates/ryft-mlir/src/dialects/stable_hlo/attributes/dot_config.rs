use ryft_xla_sys::bindings::MlirAttribute;
use ryft_xla_sys::mlir::dialects::stable_hlo::{
    mlirAttributeIsAStableHloBlockScalingConfigAttr, mlirAttributeIsAStableHloSparsityConfigAttr,
    mlirAttributeIsAStableHloTensorBlockScalingConfigAttr, mlirAttributeIsAStableHloTensorSparsityConfigAttr,
    mlirStableHloBlockScalingConfigAttrGet, mlirStableHloBlockScalingConfigAttrGetLhs,
    mlirStableHloBlockScalingConfigAttrGetRhs, mlirStableHloSparsityConfigAttrGet,
    mlirStableHloSparsityConfigAttrGetLhs, mlirStableHloSparsityConfigAttrGetRhs,
    mlirStableHloTensorBlockScalingConfigAttrGet, mlirStableHloTensorBlockScalingConfigAttrGetBlockSizes,
    mlirStableHloTensorBlockScalingConfigAttrGetScaleIndex, mlirStableHloTensorBlockScalingConfigAttrGetSteps,
    mlirStableHloTensorBlockScalingConfigAttrGetStrides, mlirStableHloTensorBlockScalingConfigAttrGetZeroIndex,
    mlirStableHloTensorSparsityConfigAttrGet, mlirStableHloTensorSparsityConfigAttrGetBlockSize,
    mlirStableHloTensorSparsityConfigAttrGetDimension, mlirStableHloTensorSparsityConfigAttrGetIndex,
    mlirStableHloTensorSparsityConfigAttrGetNumNonZero, mlirStableHloTensorSparsityConfigAttrGetStride,
};

use crate::{Attribute, Context, DialectHandle, Error, mlir_subtype_trait_impls};

/// Block scaling for one input of a StableHLO general dot product. Operand indices are absolute, counting the two
/// matrix inputs first.
#[derive(Copy, Clone)]
pub struct TensorBlockScalingConfigAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> TensorBlockScalingConfigAttributeRef<'c, 't> {
    /// Returns the dot operand index of the scale tensor.
    pub fn scale_index(&self) -> i64 {
        unsafe { mlirStableHloTensorBlockScalingConfigAttrGetScaleIndex(self.handle) }
    }

    /// Returns the dot operand index of the optional zero-point tensor.
    pub fn zero_index(&self) -> Option<i64> {
        let mut value = 0;
        unsafe { mlirStableHloTensorBlockScalingConfigAttrGetZeroIndex(self.handle, &mut value) }.then_some(value)
    }

    /// Returns the distances between successive chunks of each block.
    pub fn strides(&self) -> &'c [i64] {
        // StableHLO uniques these immutable dimensions in the attribute's context.
        unsafe { mlirStableHloTensorBlockScalingConfigAttrGetStrides(self.handle).as_slice() }
    }

    /// Returns the numbers of consecutive elements in each chunk.
    pub fn steps(&self) -> &'c [i64] {
        // StableHLO uniques these immutable dimensions in the attribute's context.
        unsafe { mlirStableHloTensorBlockScalingConfigAttrGetSteps(self.handle).as_slice() }
    }

    /// Returns the explicit block sizes, or an empty slice for sizes inferred from the operand and scale shapes.
    pub fn block_sizes(&self) -> &'c [i64] {
        // StableHLO uniques these immutable dimensions in the attribute's context.
        unsafe { mlirStableHloTensorBlockScalingConfigAttrGetBlockSizes(self.handle).as_slice() }
    }
}

impl<'c, 't> Attribute<'c, 't> for TensorBlockScalingConfigAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if unsafe { mlirAttributeIsAStableHloTensorBlockScalingConfigAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected a StableHLO `tensor_block_scaling_config` attribute"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(TensorBlockScalingConfigAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

impl<'t> Context<'t> {
    /// Creates a [`TensorBlockScalingConfigAttributeRef`] owned by this context.
    ///
    /// # Parameters
    ///
    ///   - `scale_index`: Absolute dot operand index of the scale tensor.
    ///   - `zero_index`: Absolute dot operand index of the optional zero-point tensor.
    ///   - `strides`: Per-dimension distances between successive chunks of each block.
    ///   - `steps`: Per-dimension chunk sizes. Empty strides and steps select contiguous blocks.
    ///   - `block_sizes`: Explicit sizes for padded scales. An empty slice infers sizes from the input and scale
    ///     shapes.
    pub fn stable_hlo_tensor_block_scaling_config<'c>(
        &'c self,
        scale_index: i64,
        zero_index: Option<i64>,
        strides: &[i64],
        steps: &[i64],
        block_sizes: &[i64],
    ) -> Result<TensorBlockScalingConfigAttributeRef<'c, 't>, Error> {
        self.load_dialect(DialectHandle::stable_hlo()?)?;
        unsafe {
            TensorBlockScalingConfigAttributeRef::from_c_api(
                mlirStableHloTensorBlockScalingConfigAttrGet(
                    *self.handle.borrow(),
                    scale_index,
                    zero_index.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
                    strides.into(),
                    steps.into(),
                    block_sizes.into(),
                ),
                self,
            )
        }
    }
}

/// Block scaling configurations for the left-hand side and right-hand side inputs of a StableHLO general dot product.
#[derive(Copy, Clone)]
pub struct BlockScalingConfigAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> BlockScalingConfigAttributeRef<'c, 't> {
    /// Returns the configuration for the left-hand side input, if present.
    pub fn lhs(&self) -> Result<Option<TensorBlockScalingConfigAttributeRef<'c, 't>>, Error> {
        let handle = unsafe { mlirStableHloBlockScalingConfigAttrGetLhs(self.handle) };
        if handle.ptr.is_null() {
            Ok(None)
        } else {
            unsafe { TensorBlockScalingConfigAttributeRef::from_c_api(handle, self.context).map(Some) }
        }
    }

    /// Returns the configuration for the right-hand side input, if present.
    pub fn rhs(&self) -> Result<Option<TensorBlockScalingConfigAttributeRef<'c, 't>>, Error> {
        let handle = unsafe { mlirStableHloBlockScalingConfigAttrGetRhs(self.handle) };
        if handle.ptr.is_null() {
            Ok(None)
        } else {
            unsafe { TensorBlockScalingConfigAttributeRef::from_c_api(handle, self.context).map(Some) }
        }
    }
}

impl<'c, 't> Attribute<'c, 't> for BlockScalingConfigAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if unsafe { mlirAttributeIsAStableHloBlockScalingConfigAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected a StableHLO `block_scaling_config` attribute"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(BlockScalingConfigAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

impl<'t> Context<'t> {
    /// Creates a [`BlockScalingConfigAttributeRef`] owned by this context.
    pub fn stable_hlo_block_scaling_config<'c>(
        &'c self,
        lhs: Option<TensorBlockScalingConfigAttributeRef<'c, 't>>,
        rhs: Option<TensorBlockScalingConfigAttributeRef<'c, 't>>,
    ) -> Result<BlockScalingConfigAttributeRef<'c, 't>, Error> {
        if [lhs, rhs].into_iter().flatten().any(|attr| !std::ptr::eq(attr.context(), self)) {
            return Err(Error::invalid_argument("dot configuration attributes must belong to the same context"));
        }
        self.load_dialect(DialectHandle::stable_hlo()?)?;
        unsafe {
            BlockScalingConfigAttributeRef::from_c_api(
                mlirStableHloBlockScalingConfigAttrGet(
                    *self.handle.borrow(),
                    lhs.map_or(MlirAttribute { ptr: std::ptr::null() }, |attr| attr.to_c_api()),
                    rhs.map_or(MlirAttribute { ptr: std::ptr::null() }, |attr| attr.to_c_api()),
                ),
                self,
            )
        }
    }
}

/// Structured sparsity along one contracting dimension of a StableHLO general dot product input.
#[derive(Copy, Clone)]
pub struct TensorSparsityConfigAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> TensorSparsityConfigAttributeRef<'c, 't> {
    /// Returns the number of retained elements per block.
    pub fn num_non_zero(&self) -> i64 {
        unsafe { mlirStableHloTensorSparsityConfigAttrGetNumNonZero(self.handle) }
    }

    /// Returns the number of logical elements per sparsity block.
    pub fn block_size(&self) -> i64 {
        unsafe { mlirStableHloTensorSparsityConfigAttrGetBlockSize(self.handle) }
    }

    /// Returns the contracting dimension along which the input is compressed.
    pub fn dimension(&self) -> i64 {
        unsafe { mlirStableHloTensorSparsityConfigAttrGetDimension(self.handle) }
    }

    /// Returns the distance between consecutive logical elements of a block.
    pub fn stride(&self) -> i64 {
        unsafe { mlirStableHloTensorSparsityConfigAttrGetStride(self.handle) }
    }

    /// Returns the absolute operand index of the sparsity metadata tensor.
    pub fn index(&self) -> i64 {
        unsafe { mlirStableHloTensorSparsityConfigAttrGetIndex(self.handle) }
    }
}

impl<'c, 't> Attribute<'c, 't> for TensorSparsityConfigAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if unsafe { mlirAttributeIsAStableHloTensorSparsityConfigAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected a StableHLO `tensor_sparsity_config` attribute"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(TensorSparsityConfigAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

impl<'t> Context<'t> {
    /// Creates a [`TensorSparsityConfigAttributeRef`] owned by this context.
    ///
    /// `num_non_zero` of each `block_size` logical elements along the contracting `dimension` are retained.
    /// `stride` spaces consecutive elements in a block, and `index` is the absolute operand index of the metadata.
    pub fn stable_hlo_tensor_sparsity_config<'c>(
        &'c self,
        num_non_zero: i64,
        block_size: i64,
        dimension: i64,
        stride: i64,
        index: i64,
    ) -> Result<TensorSparsityConfigAttributeRef<'c, 't>, Error> {
        self.load_dialect(DialectHandle::stable_hlo()?)?;
        unsafe {
            TensorSparsityConfigAttributeRef::from_c_api(
                mlirStableHloTensorSparsityConfigAttrGet(
                    *self.handle.borrow(),
                    num_non_zero,
                    block_size,
                    dimension,
                    stride,
                    index,
                ),
                self,
            )
        }
    }
}

/// Sparsity configurations for the left-hand side and right-hand side inputs of a StableHLO general dot product.
#[derive(Copy, Clone)]
pub struct SparsityConfigAttributeRef<'c, 't> {
    /// Handle that represents this [`Attribute`] in the MLIR C API.
    handle: MlirAttribute,

    /// [`Context`] that owns this [`Attribute`].
    context: &'c Context<'t>,
}

impl<'c, 't> SparsityConfigAttributeRef<'c, 't> {
    /// Returns the configuration for the left-hand side input, if present.
    pub fn lhs(&self) -> Result<Option<TensorSparsityConfigAttributeRef<'c, 't>>, Error> {
        let handle = unsafe { mlirStableHloSparsityConfigAttrGetLhs(self.handle) };
        if handle.ptr.is_null() {
            Ok(None)
        } else {
            unsafe { TensorSparsityConfigAttributeRef::from_c_api(handle, self.context).map(Some) }
        }
    }

    /// Returns the configuration for the right-hand side input, if present.
    pub fn rhs(&self) -> Result<Option<TensorSparsityConfigAttributeRef<'c, 't>>, Error> {
        let handle = unsafe { mlirStableHloSparsityConfigAttrGetRhs(self.handle) };
        if handle.ptr.is_null() {
            Ok(None)
        } else {
            unsafe { TensorSparsityConfigAttributeRef::from_c_api(handle, self.context).map(Some) }
        }
    }
}

impl<'c, 't> Attribute<'c, 't> for SparsityConfigAttributeRef<'c, 't> {
    unsafe fn from_c_api(handle: MlirAttribute, context: &'c Context<'t>) -> Result<Self, Error> {
        if unsafe { mlirAttributeIsAStableHloSparsityConfigAttr(handle) } {
            Ok(Self { handle, context })
        } else {
            Err(Error::invalid_argument("expected a StableHLO `sparsity_config` attribute"))
        }
    }

    unsafe fn to_c_api(&self) -> MlirAttribute {
        self.handle
    }

    fn context(&self) -> &'c Context<'t> {
        self.context
    }
}

mlir_subtype_trait_impls!(SparsityConfigAttributeRef<'c, 't> as Attribute, mlir_type = Attribute);

impl<'t> Context<'t> {
    /// Creates a [`SparsityConfigAttributeRef`] owned by this context.
    pub fn stable_hlo_sparsity_config<'c>(
        &'c self,
        lhs: Option<TensorSparsityConfigAttributeRef<'c, 't>>,
        rhs: Option<TensorSparsityConfigAttributeRef<'c, 't>>,
    ) -> Result<SparsityConfigAttributeRef<'c, 't>, Error> {
        if [lhs, rhs].into_iter().flatten().any(|attr| !std::ptr::eq(attr.context(), self)) {
            return Err(Error::invalid_argument("dot configuration attributes must belong to the same context"));
        }
        self.load_dialect(DialectHandle::stable_hlo()?)?;
        unsafe {
            SparsityConfigAttributeRef::from_c_api(
                mlirStableHloSparsityConfigAttrGet(
                    *self.handle.borrow(),
                    lhs.map_or(MlirAttribute { ptr: std::ptr::null() }, |attr| attr.to_c_api()),
                    rhs.map_or(MlirAttribute { ptr: std::ptr::null() }, |attr| attr.to_c_api()),
                ),
                self,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::Context;
    use crate::attributes::tests::{test_attribute_casting, test_attribute_display_and_debug};

    #[test]
    fn test_tensor_block_scaling_config() {
        let context = Context::new();
        let attr = context.stable_hlo_tensor_block_scaling_config(2, Some(3), &[0, 16], &[0, 4], &[1, 8]).unwrap();
        assert_eq!(attr.scale_index(), 2);
        assert_eq!(attr.zero_index(), Some(3));
        assert_eq!(attr.strides(), &[0, 16]);
        assert_eq!(attr.steps(), &[0, 4]);
        assert_eq!(attr.block_sizes(), &[1, 8]);
        assert_eq!(
            attr,
            context.stable_hlo_tensor_block_scaling_config(2, Some(3), &[0, 16], &[0, 4], &[1, 8]).unwrap()
        );
        test_attribute_casting(attr);
        test_attribute_display_and_debug(
            attr,
            "#stablehlo.tensor_block_scaling_config<scale_idx = 2, zero_idx = 3, \
             strides = [0, 16], steps = [0, 4], block_sizes = [1, 8]>",
        );
        let inferred = context.stable_hlo_tensor_block_scaling_config(2, None, &[], &[], &[]).unwrap();
        assert_eq!(inferred.zero_index(), None);
        assert!(inferred.strides().is_empty());
        assert!(inferred.steps().is_empty());
        assert!(inferred.block_sizes().is_empty());
    }

    #[test]
    fn test_block_scaling_config() {
        let context = Context::new();
        let tensor = context.stable_hlo_tensor_block_scaling_config(2, None, &[], &[], &[]).unwrap();
        let attr = context.stable_hlo_block_scaling_config(Some(tensor), None).unwrap();
        assert_eq!(attr.lhs().unwrap(), Some(tensor));
        assert_eq!(attr.rhs().unwrap(), None);
        assert_eq!(attr, context.stable_hlo_block_scaling_config(Some(tensor), None).unwrap());
        test_attribute_casting(attr);
        test_attribute_display_and_debug(attr, "#stablehlo.block_scaling_config<lhs = <scale_idx = 2>>");
        assert!(Context::new().stable_hlo_block_scaling_config(Some(tensor), None).is_err());
    }

    #[test]
    fn test_tensor_sparsity_config() {
        let context = Context::new();
        let attr = context.stable_hlo_tensor_sparsity_config(1, 4, 2, 1, 3).unwrap();
        assert_eq!(attr.num_non_zero(), 1);
        assert_eq!(attr.block_size(), 4);
        assert_eq!(attr.dimension(), 2);
        assert_eq!(attr.stride(), 1);
        assert_eq!(attr.index(), 3);
        assert_eq!(attr, context.stable_hlo_tensor_sparsity_config(1, 4, 2, 1, 3).unwrap());
        test_attribute_casting(attr);
        test_attribute_display_and_debug(
            attr,
            "#stablehlo.tensor_sparsity_config<num_non_zero = 1, block_size = 4, dimension = 2, stride = 1, idx = 3>",
        );
    }

    #[test]
    fn test_sparsity_config() {
        let context = Context::new();
        let tensor = context.stable_hlo_tensor_sparsity_config(1, 4, 2, 1, 3).unwrap();
        let attr = context.stable_hlo_sparsity_config(None, Some(tensor)).unwrap();
        assert_eq!(attr.lhs().unwrap(), None);
        assert_eq!(attr.rhs().unwrap(), Some(tensor));
        assert_eq!(attr, context.stable_hlo_sparsity_config(None, Some(tensor)).unwrap());
        test_attribute_casting(attr);
        test_attribute_display_and_debug(
            attr,
            "#stablehlo.sparsity_config<rhs = <num_non_zero = 1, block_size = 4, dimension = 2, stride = 1, idx = 3>>",
        );
        assert!(Context::new().stable_hlo_sparsity_config(None, Some(tensor)).is_err());
    }
}
