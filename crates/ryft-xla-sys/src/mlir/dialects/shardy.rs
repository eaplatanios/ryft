use crate::bindings::MlirOperation;

unsafe extern "C" {
    /// Returns whether Shardy treats the borrowed MLIR operation as elementwise during sharding propagation.
    pub fn mlirShardyIsElementwise(operation: MlirOperation) -> bool;
}
