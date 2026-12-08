#include "stable_hlo.h"

#include <optional>

#include "mlir/CAPI/IR.h"
#include "stablehlo/dialect/StablehloOps.h"

using namespace mlir::stablehlo;

bool mlirAttributeIsAStableHloTensorBlockScalingConfigAttr(MlirAttribute attribute) {
  return llvm::isa_and_nonnull<TensorBlockScalingConfigAttr>(unwrap(attribute));
}

MlirAttribute mlirStableHloTensorBlockScalingConfigAttrGet(MlirContext context, int64_t scale_index,
                                                           const int64_t *zero_index, MlirStableHloDimensions strides,
                                                           MlirStableHloDimensions steps,
                                                           MlirStableHloDimensions block_sizes) {
  return wrap(TensorBlockScalingConfigAttr::get(
      unwrap(context), scale_index, zero_index ? std::optional<int64_t>(*zero_index) : std::nullopt,
      {strides.data, strides.size}, {steps.data, steps.size}, {block_sizes.data, block_sizes.size}));
}

int64_t mlirStableHloTensorBlockScalingConfigAttrGetScaleIndex(MlirAttribute attribute) {
  return llvm::cast<TensorBlockScalingConfigAttr>(unwrap(attribute)).getScaleIdx();
}

bool mlirStableHloTensorBlockScalingConfigAttrGetZeroIndex(MlirAttribute attribute, int64_t *zero_index) {
  auto index = llvm::cast<TensorBlockScalingConfigAttr>(unwrap(attribute)).getZeroIdx();
  if (index) *zero_index = *index;
  return index.has_value();
}

MlirStableHloDimensions mlirStableHloTensorBlockScalingConfigAttrGetStrides(MlirAttribute attribute) {
  auto dimensions = llvm::cast<TensorBlockScalingConfigAttr>(unwrap(attribute)).getStrides();
  return {dimensions.data(), dimensions.size()};
}

MlirStableHloDimensions mlirStableHloTensorBlockScalingConfigAttrGetSteps(MlirAttribute attribute) {
  auto dimensions = llvm::cast<TensorBlockScalingConfigAttr>(unwrap(attribute)).getSteps();
  return {dimensions.data(), dimensions.size()};
}

MlirStableHloDimensions mlirStableHloTensorBlockScalingConfigAttrGetBlockSizes(MlirAttribute attribute) {
  auto dimensions = llvm::cast<TensorBlockScalingConfigAttr>(unwrap(attribute)).getBlockSizes();
  return {dimensions.data(), dimensions.size()};
}

bool mlirAttributeIsAStableHloBlockScalingConfigAttr(MlirAttribute attribute) {
  return llvm::isa_and_nonnull<BlockScalingConfigAttr>(unwrap(attribute));
}

MlirAttribute mlirStableHloBlockScalingConfigAttrGet(MlirContext context, MlirAttribute lhs, MlirAttribute rhs) {
  return wrap(BlockScalingConfigAttr::get(unwrap(context),
                                          llvm::cast_if_present<TensorBlockScalingConfigAttr>(unwrap(lhs)),
                                          llvm::cast_if_present<TensorBlockScalingConfigAttr>(unwrap(rhs))));
}

MlirAttribute mlirStableHloBlockScalingConfigAttrGetLhs(MlirAttribute attribute) {
  return wrap(llvm::cast<BlockScalingConfigAttr>(unwrap(attribute)).getLhs());
}

MlirAttribute mlirStableHloBlockScalingConfigAttrGetRhs(MlirAttribute attribute) {
  return wrap(llvm::cast<BlockScalingConfigAttr>(unwrap(attribute)).getRhs());
}

bool mlirAttributeIsAStableHloTensorSparsityConfigAttr(MlirAttribute attribute) {
  return llvm::isa_and_nonnull<TensorSparsityConfigAttr>(unwrap(attribute));
}

MlirAttribute mlirStableHloTensorSparsityConfigAttrGet(MlirContext context, int64_t num_non_zero, int64_t block_size,
                                                       int64_t dimension, int64_t stride, int64_t index) {
  return wrap(TensorSparsityConfigAttr::get(unwrap(context), num_non_zero, block_size, dimension, stride, index));
}

int64_t mlirStableHloTensorSparsityConfigAttrGetNumNonZero(MlirAttribute attribute) {
  return llvm::cast<TensorSparsityConfigAttr>(unwrap(attribute)).getNumNonZero();
}

int64_t mlirStableHloTensorSparsityConfigAttrGetBlockSize(MlirAttribute attribute) {
  return llvm::cast<TensorSparsityConfigAttr>(unwrap(attribute)).getBlockSize();
}

int64_t mlirStableHloTensorSparsityConfigAttrGetDimension(MlirAttribute attribute) {
  return llvm::cast<TensorSparsityConfigAttr>(unwrap(attribute)).getDimension();
}

int64_t mlirStableHloTensorSparsityConfigAttrGetStride(MlirAttribute attribute) {
  return llvm::cast<TensorSparsityConfigAttr>(unwrap(attribute)).getStride();
}

int64_t mlirStableHloTensorSparsityConfigAttrGetIndex(MlirAttribute attribute) {
  return llvm::cast<TensorSparsityConfigAttr>(unwrap(attribute)).getIdx();
}

bool mlirAttributeIsAStableHloSparsityConfigAttr(MlirAttribute attribute) {
  return llvm::isa_and_nonnull<SparsityConfigAttr>(unwrap(attribute));
}

MlirAttribute mlirStableHloSparsityConfigAttrGet(MlirContext context, MlirAttribute lhs, MlirAttribute rhs) {
  return wrap(SparsityConfigAttr::get(unwrap(context), llvm::cast_if_present<TensorSparsityConfigAttr>(unwrap(lhs)),
                                      llvm::cast_if_present<TensorSparsityConfigAttr>(unwrap(rhs))));
}

MlirAttribute mlirStableHloSparsityConfigAttrGetLhs(MlirAttribute attribute) {
  return wrap(llvm::cast<SparsityConfigAttr>(unwrap(attribute)).getLhs());
}

MlirAttribute mlirStableHloSparsityConfigAttrGetRhs(MlirAttribute attribute) {
  return wrap(llvm::cast<SparsityConfigAttr>(unwrap(attribute)).getRhs());
}
