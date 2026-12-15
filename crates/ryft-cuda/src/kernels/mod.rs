// TODO(eaplatanios): Review this module.

#[cfg(feature = "cutile")]
pub mod cutile;

/// Maximum number of elements per block of a subdivided cuTile map. Direct execution also needs this
/// geometry when extracting a compiled map from an XLA call without the compiler feature.
pub(crate) const CUTILE_BLOCK_ELEMENTS: usize = 1024;

/// Reviewed cuTile source digest after merging the compiler feature. Keep it outside the hashed sources to
/// avoid hashing the digest itself. The historical digests and their use are part of the reviewed sources.
/// Replace it only after verifying that admission, code generation, the launch ABI and tuning behavior are unchanged.
#[cfg(feature = "cutile")]
const REVIEWED_CUTILE_LOWERING_SHA256: &str = "06439f1862e64c65643c74cb4d4d8b4084841510983090fa473af4defad3c099";
