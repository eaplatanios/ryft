#pragma once

#include "../../common.h"

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

RYFT_XLA_SYS_EXPORT bool mlirShardyIsElementwise(MlirOperation operation);

#ifdef __cplusplus
}
#endif
