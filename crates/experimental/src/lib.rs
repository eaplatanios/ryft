//! Cross-adapter kernel tests, independent GPU interoperability probes and workload experiments.

#![cfg(test)]

mod jax;
mod kernels;

mod tests {
    use ryft_cuda::xla::DeviceExtension;
    #[cfg(any(feature = "cuda-12", feature = "cuda-13", feature = "rocm-10"))]
    use ryft_pjrt::GpuClientOptions;
    use ryft_pjrt::protos::{CompilationOptions, ExecutableCompilationOptions};
    use ryft_pjrt::{Client, ClientOptions, CpuClientOptions, Device, Plugin, load_cpu_plugin};
    use ryft_xla::Session;

    /// Returns single-device compilation options shared by the interoperability probes.
    pub(crate) fn test_compilation_options() -> CompilationOptions {
        CompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                device_ordinal: -1,
                replica_count: 1,
                partition_count: 1,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    /// Returns the major and minor CUDA revisions used to select a compiler target.
    pub(crate) fn cuda_compute_capability(device: &Device<'_>) -> (u32, u32) {
        let capability = device.cuda_compute_capability().unwrap();
        (capability.major(), capability.minor())
    }

    /// Platform selected by [`test_for_each_platform`]. Host builds check GPU test bodies without loading GPU plugins.
    #[allow(dead_code)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    pub(crate) enum TestPlatform {
        Cpu,
        Cuda12,
        Cuda13,
        Rocm10,
    }

    /// Runs a test on CPU and each enabled GPU backend, sharing clients with the same options across tests.
    pub(crate) fn test_for_each_platform(mut test: impl FnMut(&Plugin, &'static Client<'static>, TestPlatform)) {
        let mut run = |plugin: Plugin, options, platform| {
            let session = Session::builder().plugin(plugin.clone()).client_options(options).build().unwrap();
            test(&plugin, session.client(), platform);
        };

        let cpu = ClientOptions::CPU(CpuClientOptions { device_count: Some(8), ..Default::default() });
        run(load_cpu_plugin().unwrap(), cpu, TestPlatform::Cpu);

        #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
        let cuda = || {
            ClientOptions::GPU(GpuClientOptions {
                allocator: ryft_pjrt::GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            })
        };
        #[cfg(feature = "cuda-12")]
        run(ryft_pjrt::load_cuda_12_plugin().unwrap(), cuda(), TestPlatform::Cuda12);
        #[cfg(feature = "cuda-13")]
        run(ryft_pjrt::load_cuda_13_plugin().unwrap(), cuda(), TestPlatform::Cuda13);

        #[cfg(feature = "rocm-10")]
        {
            let rocm = ClientOptions::GPU(GpuClientOptions {
                platform: Some(ryft_pjrt::GpuPlatform::ROCm),
                ..Default::default()
            });
            run(ryft_pjrt::load_rocm_10_plugin().unwrap(), rocm, TestPlatform::Rocm10);
        }
    }
}
