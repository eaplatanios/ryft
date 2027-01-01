//! GPU architectures and what distinguishes them.
//!
//! An instruction that not every target has names the [`Capability`] that it needs, and each target lists the ones that
//! it has. A new target therefore changes no instruction family.

use std::fmt::{Display, Formatter};

use crate::artifacts::CudaComputeCapability;
use crate::kernels::ptx::emission::PtxVersion;

/// GPU architecture for which a program is verified and assembled.
///
/// Images for a target with the suffix `a` run only on GPUs with exactly this compute capability. Other images also run
/// on GPUs with a later minor revision. The tests of this crate ran on both targets.
// TODO(eaplatanios): Hopper GPUs such as H100 need a target `sm_90a`, which has register requests and copies to several
//  blocks but none of the other capabilities. Packed `f32` arithmetic, mixed products of `BF16` and `f32` values, the
//  maximum of three values, vectors of 32 bytes and all cluster claims would become new capabilities.
// TODO(eaplatanios): Ampere and Ada GPUs such as A100 and RTX 4090 need targets `sm_80` and `sm_89`. They lack what
//  Hopper lacks, and also transaction barriers, bulk copies, clusters, `elect`, `stmatrix`, and some operations on
//  `BF16`.
// TODO(eaplatanios): The following GPUs only need a target. Measure the limit of their shared memory on a device first.
//  - B300 (i.e., `sm_103a`) has every capability and needs PTX 8.8.
//  - Rubin (i.e., `sm_107a`) has every capability and needs PTX 9.4.
//  - Jetson Thor (i.e., `sm_110a`) has every capability except `FloatWarpReduction` and needs PTX 9.0.
//  - Blackwell GPUs with compute capability 12.0 (i.e., `sm_120`) have the capabilities of `Sm121` and need PTX 8.7.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// Blackwell data center GPUs such as B200, with all features that are specific to compute capability 10.0.
    Sm100a,

    /// Blackwell GPUs with compute capability 12.1, such as the one of a DGX Spark. They have no tensor memory, and
    /// their matrix products use a [`RegisterMatrix`](crate::kernels::ptx::RegisterMatrix).
    Sm121,
}

impl Target {
    /// Returns the target for GPUs with the given compute capability, or [`None`] if there is none.
    pub const fn for_device(compute_capability: CudaComputeCapability) -> Option<Self> {
        match (compute_capability.major(), compute_capability.minor()) {
            (10, 0) => Some(Self::Sm100a),
            (12, 1) => Some(Self::Sm121),
            _ => None,
        }
    }

    /// Returns the name that PTX and `ptxas` use.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sm100a => "sm_100a",
            Self::Sm121 => "sm_121",
        }
    }

    /// Returns the first PTX version that supports the target.
    pub const fn ptx_version(self) -> PtxVersion {
        match self {
            Self::Sm100a => PtxVersion::new(8, 6),
            Self::Sm121 => PtxVersion::new(8, 8),
        }
    }

    /// Returns the largest dynamic shared memory of a block in bytes. A kernel can choose its number of slots with it.
    pub const fn maximum_shared_bytes(self) -> u32 {
        match self {
            Self::Sm100a => 232_448,
            Self::Sm121 => 101_376,
        }
    }

    /// Returns whether the target has the given capability.
    pub(super) const fn supports(self, capability: Capability) -> bool {
        match self {
            Self::Sm100a => match capability {
                Capability::ClusterClaims
                | Capability::FloatWarpReduction
                | Capability::Multicast
                | Capability::RegisterRequests
                | Capability::TensorMemory => true,
            },
            Self::Sm121 => match capability {
                Capability::ClusterClaims
                | Capability::FloatWarpReduction
                | Capability::Multicast
                | Capability::RegisterRequests
                | Capability::TensorMemory => false,
            },
        }
    }
}

impl Display for Target {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Hardware feature that some instructions need and that not every [`Target`] has.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Capability {
    /// Requests for further work on behalf of all blocks of a cluster.
    ClusterClaims,

    /// Minimum and maximum of the `f32` values of a warp with one instruction.
    FloatWarpReduction,

    /// Copies that fill the shared memory of several blocks.
    Multicast,

    /// Requests of warpgroups for another number of registers.
    RegisterRequests,

    /// Tensor memory with its matrix products, and copies that report to the other block of a pair.
    TensorMemory,
}

impl Display for Capability {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::ClusterClaims => "claims for all blocks of a cluster",
            Self::FloatWarpReduction => "warp reductions of `f32` values",
            Self::Multicast => "copies to several blocks",
            Self::RegisterRequests => "register requests of warpgroups",
            Self::TensorMemory => "tensor memory",
        })
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::CudaKernelArgument;
    use crate::kernels::ptx::tests::Device;
    use crate::kernels::ptx::{KernelSignature, Program, WarpLayout};

    use super::*;

    #[test]
    fn test_target_for_device() {
        let target = |major, minor| Target::for_device(CudaComputeCapability::new(major, minor).unwrap());
        assert_eq!(target(10, 0), Some(Target::Sm100a));
        assert_eq!(target(12, 1), Some(Target::Sm121));
        assert_eq!(target(9, 0), None);
        assert_eq!(target(10, 3), None);
        assert_eq!(target(12, 0), None);
    }

    #[test]
    #[ignore = "requires a B200 or DGX Spark and ptxas"]
    fn test_target_maximum_shared_bytes_gpu() {
        let device = Device::new();
        let count = device.target().maximum_shared_bytes() / 4;
        let mut signature = KernelSignature::new("limit");
        let output = signature.pointer::<u32>("output", 4);
        let program = Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            k.when(k.elect(), || {
                let last = k.shared::<u32>(count, 1024).offset(count - 1);
                last.store(7);
                k.parameter(output).store(last.load());
            });
            Ok(())
        });

        let output = device.upload(&[0u32]);
        device.launch(program.unwrap(), [1; 3], vec![CudaKernelArgument::from(output)]);
        assert_eq!(device.download::<u32>(output, 1), [7]);
    }
}
