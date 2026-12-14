#include "shardy.h"

#include "mlir/CAPI/IR.h"
#include "mlir/IR/BuiltinTypes.h"
#include "shardy/dialect/sdy/transforms/common/op_properties.h"
#include "stablehlo/dialect/StablehloOps.h"

bool mlirShardyIsElementwise(MlirOperation operation) {
  auto* op = unwrap(operation);
  if (!op || !op->isRegistered()) {
    return false;
  }

  // Shardy reads both shapes of a bitcast directly. A caller can query an operation before verification.
  if (llvm::isa<mlir::stablehlo::BitcastConvertOp>(op) &&
      (op->getNumOperands() != 1 || op->getNumResults() != 1 || !op->getOperand(0) ||
       !llvm::isa<mlir::RankedTensorType>(op->getOperand(0).getType()) ||
       !llvm::isa<mlir::RankedTensorType>(op->getResult(0).getType()))) {
    return false;
  }

  return mlir::sdy::isElementwise(op);
}
