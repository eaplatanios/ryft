#pragma once

#include "../../common.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

// Borrows the caller's dimensions during construction or the attribute's immutable storage on return.
typedef struct {
  const int64_t *data;
  size_t size;
} MlirStableHloDimensions;

RYFT_XLA_SYS_EXPORT bool mlirAttributeIsAStableHloTensorBlockScalingConfigAttr(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT MlirAttribute mlirStableHloTensorBlockScalingConfigAttrGet(MlirContext context, int64_t scale_index,
                                                                               const int64_t *zero_index,
                                                                               MlirStableHloDimensions strides,
                                                                               MlirStableHloDimensions steps,
                                                                               MlirStableHloDimensions block_sizes);
RYFT_XLA_SYS_EXPORT int64_t mlirStableHloTensorBlockScalingConfigAttrGetScaleIndex(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT bool mlirStableHloTensorBlockScalingConfigAttrGetZeroIndex(MlirAttribute attribute,
                                                                               int64_t *zero_index);
RYFT_XLA_SYS_EXPORT MlirStableHloDimensions
mlirStableHloTensorBlockScalingConfigAttrGetStrides(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT MlirStableHloDimensions mlirStableHloTensorBlockScalingConfigAttrGetSteps(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT MlirStableHloDimensions
mlirStableHloTensorBlockScalingConfigAttrGetBlockSizes(MlirAttribute attribute);

RYFT_XLA_SYS_EXPORT bool mlirAttributeIsAStableHloBlockScalingConfigAttr(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT MlirAttribute mlirStableHloBlockScalingConfigAttrGet(MlirContext context, MlirAttribute lhs,
                                                                         MlirAttribute rhs);
RYFT_XLA_SYS_EXPORT MlirAttribute mlirStableHloBlockScalingConfigAttrGetLhs(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT MlirAttribute mlirStableHloBlockScalingConfigAttrGetRhs(MlirAttribute attribute);

RYFT_XLA_SYS_EXPORT bool mlirAttributeIsAStableHloTensorSparsityConfigAttr(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT MlirAttribute mlirStableHloTensorSparsityConfigAttrGet(MlirContext context, int64_t num_non_zero,
                                                                           int64_t block_size, int64_t dimension,
                                                                           int64_t stride, int64_t index);
RYFT_XLA_SYS_EXPORT int64_t mlirStableHloTensorSparsityConfigAttrGetNumNonZero(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT int64_t mlirStableHloTensorSparsityConfigAttrGetBlockSize(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT int64_t mlirStableHloTensorSparsityConfigAttrGetDimension(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT int64_t mlirStableHloTensorSparsityConfigAttrGetStride(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT int64_t mlirStableHloTensorSparsityConfigAttrGetIndex(MlirAttribute attribute);

RYFT_XLA_SYS_EXPORT bool mlirAttributeIsAStableHloSparsityConfigAttr(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT MlirAttribute mlirStableHloSparsityConfigAttrGet(MlirContext context, MlirAttribute lhs,
                                                                     MlirAttribute rhs);
RYFT_XLA_SYS_EXPORT MlirAttribute mlirStableHloSparsityConfigAttrGetLhs(MlirAttribute attribute);
RYFT_XLA_SYS_EXPORT MlirAttribute mlirStableHloSparsityConfigAttrGetRhs(MlirAttribute attribute);

#ifdef __cplusplus
}
#endif
