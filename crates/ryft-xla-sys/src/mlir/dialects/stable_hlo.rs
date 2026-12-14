#![allow(non_snake_case)]

use crate::bindings::{MlirAttribute, MlirContext};

/// Borrowed array of dimensions used by StableHLO's tensor block scaling configuration.
#[repr(C)]
pub struct MlirStableHloDimensions {
    pub data: *const i64,
    pub size: usize,
}

impl MlirStableHloDimensions {
    /// Borrows the dimensions returned by the native StableHLO configuration attribute accessors.
    ///
    /// # Safety
    ///
    /// The dimensions must come from a live attribute whose context outlives the returned slice.
    pub unsafe fn as_slice<'c>(&self) -> &'c [i64] {
        if self.size == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.data, self.size) } }
    }
}

impl From<&[i64]> for MlirStableHloDimensions {
    fn from(dimensions: &[i64]) -> Self {
        Self { data: dimensions.as_ptr(), size: dimensions.len() }
    }
}

unsafe extern "C" {
    pub fn mlirAttributeIsAStableHloTensorBlockScalingConfigAttr(attribute: MlirAttribute) -> bool;
    pub fn mlirStableHloTensorBlockScalingConfigAttrGet(
        context: MlirContext,
        scale_index: i64,
        zero_index: *const i64,
        strides: MlirStableHloDimensions,
        steps: MlirStableHloDimensions,
        block_sizes: MlirStableHloDimensions,
    ) -> MlirAttribute;
    pub fn mlirStableHloTensorBlockScalingConfigAttrGetScaleIndex(attribute: MlirAttribute) -> i64;
    pub fn mlirStableHloTensorBlockScalingConfigAttrGetZeroIndex(
        attribute: MlirAttribute,
        zero_index: *mut i64,
    ) -> bool;
    pub fn mlirStableHloTensorBlockScalingConfigAttrGetStrides(attribute: MlirAttribute) -> MlirStableHloDimensions;
    pub fn mlirStableHloTensorBlockScalingConfigAttrGetSteps(attribute: MlirAttribute) -> MlirStableHloDimensions;
    pub fn mlirStableHloTensorBlockScalingConfigAttrGetBlockSizes(attribute: MlirAttribute) -> MlirStableHloDimensions;

    pub fn mlirAttributeIsAStableHloBlockScalingConfigAttr(attribute: MlirAttribute) -> bool;
    pub fn mlirStableHloBlockScalingConfigAttrGet(
        context: MlirContext,
        lhs: MlirAttribute,
        rhs: MlirAttribute,
    ) -> MlirAttribute;
    pub fn mlirStableHloBlockScalingConfigAttrGetLhs(attribute: MlirAttribute) -> MlirAttribute;
    pub fn mlirStableHloBlockScalingConfigAttrGetRhs(attribute: MlirAttribute) -> MlirAttribute;

    pub fn mlirAttributeIsAStableHloTensorSparsityConfigAttr(attribute: MlirAttribute) -> bool;
    pub fn mlirStableHloTensorSparsityConfigAttrGet(
        context: MlirContext,
        num_non_zero: i64,
        block_size: i64,
        dimension: i64,
        stride: i64,
        index: i64,
    ) -> MlirAttribute;
    pub fn mlirStableHloTensorSparsityConfigAttrGetNumNonZero(attribute: MlirAttribute) -> i64;
    pub fn mlirStableHloTensorSparsityConfigAttrGetBlockSize(attribute: MlirAttribute) -> i64;
    pub fn mlirStableHloTensorSparsityConfigAttrGetDimension(attribute: MlirAttribute) -> i64;
    pub fn mlirStableHloTensorSparsityConfigAttrGetStride(attribute: MlirAttribute) -> i64;
    pub fn mlirStableHloTensorSparsityConfigAttrGetIndex(attribute: MlirAttribute) -> i64;

    pub fn mlirAttributeIsAStableHloSparsityConfigAttr(attribute: MlirAttribute) -> bool;
    pub fn mlirStableHloSparsityConfigAttrGet(
        context: MlirContext,
        lhs: MlirAttribute,
        rhs: MlirAttribute,
    ) -> MlirAttribute;
    pub fn mlirStableHloSparsityConfigAttrGetLhs(attribute: MlirAttribute) -> MlirAttribute;
    pub fn mlirStableHloSparsityConfigAttrGetRhs(attribute: MlirAttribute) -> MlirAttribute;
}
