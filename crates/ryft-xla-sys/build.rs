use std::fmt::Display;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;
use std::{env, fs};

use anyhow::{Context, Result, anyhow, bail};
use flate2::Compression;
use flate2::write::GzEncoder;
use reqwest::Url;
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use zip::ZipArchive;

/// Name of the environment variable that contains the path to a precompiled `ryft-xla-sys` archive.
static RYFT_XLA_SYS_ARCHIVE: &str = "RYFT_XLA_SYS_ARCHIVE";

/// Name of the environment variable that contains the path to a precompiled PJRT CUDA 12 plugin.
static PJRT_PLUGIN_CUDA_12_LIB: &str = "PJRT_PLUGIN_CUDA_12_LIB";

/// Name of the environment variable that contains the path to a precompiled PJRT CUDA 13 plugin.
static PJRT_PLUGIN_CUDA_13_LIB: &str = "PJRT_PLUGIN_CUDA_13_LIB";

/// Name of the environment variable that contains the path to a precompiled PJRT ROCm 10 plugin.
static PJRT_PLUGIN_ROCM_10_LIB: &str = "PJRT_PLUGIN_ROCM_10_LIB";

/// Name of the environment variable that contains the path to a precompiled PJRT TPU plugin.
static PJRT_PLUGIN_TPU_LIB: &str = "PJRT_PLUGIN_TPU_LIB";

/// Name of the environment variable that contains the path to a precompiled PJRT Neuron plugin.
static PJRT_PLUGIN_NEURON_LIB: &str = "PJRT_PLUGIN_NEURON_LIB";

/// Name of the environment variable that contains the path to a precompiled PJRT Metal plugin.
static PJRT_PLUGIN_METAL_LIB: &str = "PJRT_PLUGIN_METAL_LIB";

/// Name of the environment variable that contains the path to a precompiled PJRT MPS plugin.
static PJRT_PLUGIN_MPS_LIB: &str = "PJRT_PLUGIN_MPS_LIB";

/// OpenXLA commit currently pinned in [`MODULE.bazel`].
static XLA_COMMIT: LazyLock<&'static str> = LazyLock::new(|| {
    include_str!("MODULE.bazel")
        .lines()
        .find_map(|line| line.trim().strip_prefix("XLA_COMMIT = \""))
        .and_then(|line| line.strip_suffix('"'))
        .expect("failed to parse `XLA_COMMIT` from `MODULE.bazel`")
});

/// Number of the native build for [`XLA_COMMIT`] currently set in [`MODULE.bazel`].
static XLA_BUILD: LazyLock<&'static str> = LazyLock::new(|| {
    include_str!("MODULE.bazel")
        .lines()
        .find_map(|line| line.trim().strip_prefix("XLA_BUILD = \""))
        .and_then(|line| line.strip_suffix('"'))
        .expect("failed to parse `XLA_BUILD` from `MODULE.bazel`")
});

/// JAX commit currently pinned in [`MODULE.bazel`].
static JAX_COMMIT: LazyLock<&'static str> = LazyLock::new(|| {
    include_str!("MODULE.bazel")
        .lines()
        .find_map(|line| line.trim().strip_prefix("JAX_COMMIT = \""))
        .and_then(|line| line.strip_suffix('"'))
        .expect("failed to parse `JAX_COMMIT` from `MODULE.bazel`")
});

/// Expected Triton commit for the OpenXLA revision pinned in [`MODULE.bazel`].
static TRITON_COMMIT: LazyLock<&'static str> = LazyLock::new(|| {
    include_str!("MODULE.bazel")
        .lines()
        .find_map(|line| line.trim().strip_prefix("TRITON_COMMIT = \""))
        .and_then(|line| line.strip_suffix('"'))
        .expect("failed to parse `TRITON_COMMIT` from `MODULE.bazel`")
});

/// Crate-relative files and directories required by the Bazel native build. Directory entries are copied recursively.
/// Keeping one inventory for copying and Cargo change tracking prevents clean source builds from silently missing
/// native sources that are referenced by `BUILD.bazel`.
static BAZEL_BUILD_PATHS: &[&str] = &[
    ".bazelrc",
    ".bazelversion",
    "bazel",
    "BUILD.bazel",
    "patches",
    "pjrt_plugin.def",
    "pjrt_plugin_exported_symbols.txt",
    "pjrt_plugin_version_script.lds",
    "src/c++",
    "tests",
    "tools",
    "MODULE.bazel",
    "MODULE.bazel.lock",
];

/// Copies `source` recursively to `target` while preserving its relative directory structure.
fn copy_build_path(source: &Path, target: &Path) -> Result<()> {
    if source.is_dir() {
        fs::create_dir_all(target)?;
        for entry in fs::read_dir(source)? {
            let entry = entry?;
            copy_build_path(&entry.path(), &target.join(entry.file_name()))?;
        }
    } else {
        let target_directory = target.parent().unwrap();
        fs::create_dir_all(target_directory)?;
        fs::copy(source, target)?;
    }
    Ok(())
}

/// URL paired with an expected SHA-256 checksum for verifying downloads.
#[derive(Clone, PartialEq, Eq, Hash)]
struct UrlWithChecksum {
    /// Remote URL.
    url: Url,

    /// Hex-encoded SHA-256 checksum for the content at `url`.
    checksum: String,
}

impl UrlWithChecksum {
    /// Downloads the contents pointed to by the current [`UrlWithChecksum::url`] to `path`, verifying that they have
    /// the expected checksum (and re-downloading if there is a mismatch).
    fn download(&self, path: &Path) -> Result<()> {
        println!("cargo::warning=Attempting to download file from '{}'.", self.url);

        // Check if the file already exists and that the checksum matches.
        if path.exists() {
            println!("cargo::warning=Found cached file at '{}', verifying checksum...", path.display());
            if self.verify_checksum(path).is_ok() {
                println!("cargo::warning=Checksum verification succeeded; skipping download.");
                return Ok(());
            } else {
                println!("cargo::warning=Checksum verification failed; re-downloading file...");
                fs::remove_file(path)?;
            }
        }

        // Download the file content.
        let client = Client::new();
        let response = client.get(self.url.clone()).send()?;
        if !response.status().is_success() {
            bail!("encountered HTTP error ({}) while downloading '{}'", response.status(), self.url);
        }

        // Create the parent directory of the destination `Path` if it does not exist already.
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        // Write the downloaded content into a `File` at the destination `Path`.
        let content = response.bytes()?;
        let mut file = File::create(path)?;
        file.write_all(&content)?;

        // Verify the checksum of the downloaded file.
        self.verify_checksum(path)?;

        println!("cargo::warning=Successfully downloaded '{}' from '{}'.", path.display(), self.url);
        Ok(())
    }

    /// Verifies that the file at `path` matches the current [`UrlWithChecksum::checksum`].
    fn verify_checksum(&self, path: &Path) -> Result<()> {
        // Hashers no longer implement `std::io::Write` as of `sha2` 0.11, so the file is streamed into them in chunks.
        let mut file = File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            hasher.update(&buffer[..count]);
        }
        let hash_bytes = hasher.finalize();
        let hash = hex::encode(hash_bytes);
        if hash != self.checksum {
            bail!("checksum mismatch (expected '{}' but got '{}')", self.checksum, hash);
        }
        Ok(())
    }
}

/// Target operating system for this build that is determined based on the `CARGO_CFG_TARGET_OS` environment variable.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum OperatingSystem {
    Linux,
    MacOS,
    Windows,
}

impl OperatingSystem {
    /// Parses the target [`OperatingSystem`] of this build from the `CARGO_CFG_TARGET_OS` environment variable.
    fn from_environment() -> Result<Self> {
        match env::var("CARGO_CFG_TARGET_OS").map_err(|_| anyhow!("failed to get the target OS"))?.as_str() {
            "linux" => Ok(Self::Linux),
            "macos" => Ok(Self::MacOS),
            "windows" => Ok(Self::Windows),
            os => Err(anyhow!("unsupported operating system: '{os}'")),
        }
    }

    /// Returns the filename prefix for shared/dynamic or static libraries on this [`OperatingSystem`].
    fn library_prefix(&self) -> &'static str {
        match self {
            OperatingSystem::Linux => "lib",
            OperatingSystem::MacOS => "lib",
            OperatingSystem::Windows => "",
        }
    }

    /// Returns the file extension used for shared/dynamic libraries on this [`OperatingSystem`].
    fn dynamic_library_extension(&self) -> &'static str {
        match self {
            OperatingSystem::Linux => "so",
            OperatingSystem::MacOS => "dylib",
            OperatingSystem::Windows => "dll",
        }
    }

    /// Returns the file extension used for static libraries on this [`OperatingSystem`].
    fn static_library_extension(&self) -> &'static str {
        match self {
            OperatingSystem::Linux => "a",
            OperatingSystem::MacOS => "a",
            OperatingSystem::Windows => "lib",
        }
    }
}

impl Display for OperatingSystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OperatingSystem::Linux => write!(f, "linux"),
            OperatingSystem::MacOS => write!(f, "macos"),
            OperatingSystem::Windows => write!(f, "windows"),
        }
    }
}

/// Target CPU architecture for this build that is determined based on the `CARGO_CFG_TARGET_ARCH` environment variable.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Architecture {
    /// x86_64 / amd64 architecture.
    X86_64,

    /// AArch64 / arm64 architecture.
    AArch64,
}

impl Architecture {
    /// Parses the target [`Architecture`] of this build from the `CARGO_CFG_TARGET_ARCH` environment variable.
    fn from_environment() -> Result<Self> {
        match env::var("CARGO_CFG_TARGET_ARCH")
            .map_err(|_| anyhow!("failed to get the target architecture"))?
            .as_str()
        {
            "x86_64" => Ok(Self::X86_64),
            "aarch64" => Ok(Self::AArch64),
            architecture => Err(anyhow!("unsupported architecture: '{architecture}'")),
        }
    }
}

impl Display for Architecture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Architecture::X86_64 => write!(f, "amd64"),
            Architecture::AArch64 => write!(f, "arm64"),
        }
    }
}

/// Target accelerator device/backend variant for which to build or fetch the native XLA artifacts.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Device {
    /// CPU (i.e., no accelerator).
    Cpu,

    /// Nvidia CUDA 12 devices/GPUs.
    Cuda12,

    /// Nvidia CUDA 13 devices/GPUs.
    Cuda13,

    /// AMD ROCm 10 devices/GPUs.
    Rocm10,

    /// Google TPU devices.
    Tpu,

    /// AWS Neuron devices (i.e., Inferentia and Trainium).
    Neuron,

    /// Apple Silicon devices using Metal.
    Metal,

    /// Apple Silicon devices using Metal Performance Shaders (MPS).
    Mps,
}

impl Device {
    /// Returns the [`Device`]s whose PJRT plugins are enabled through Cargo features, in the order in which their
    /// plugins are configured.
    fn enabled_pjrt_plugins() -> Vec<Device> {
        let mut devices = Vec::new();
        if cfg!(feature = "cuda-12") {
            devices.push(Device::Cuda12);
        }

        if cfg!(feature = "cuda-13") {
            devices.push(Device::Cuda13);
        }

        if cfg!(feature = "rocm-10") {
            devices.push(Device::Rocm10);
        }

        if cfg!(feature = "tpu") {
            devices.push(Device::Tpu);
        }

        if cfg!(feature = "neuron") {
            devices.push(Device::Neuron);
        }

        if cfg!(feature = "metal") {
            devices.push(Device::Metal);
        }

        if cfg!(feature = "mps") {
            devices.push(Device::Mps);
        }

        devices
    }

    /// Sets the build-time environment variable from which `src/lib.rs` reads the PJRT plugin path for this
    /// [`Device`] (e.g., `RYFT_PJRT_PLUGIN_CUDA_13` for [`Device::Cuda13`]).
    fn set_pjrt_plugin_path(&self, path: &Path) {
        println!(
            "cargo::rustc-env=RYFT_PJRT_PLUGIN_{}={}",
            self.to_string().to_uppercase().replace("-", "_"),
            path.display(),
        );
    }
}

impl Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device::Cpu => write!(f, "cpu"),
            Device::Cuda12 => write!(f, "cuda-12"),
            Device::Cuda13 => write!(f, "cuda-13"),
            Device::Rocm10 => write!(f, "rocm-10"),
            Device::Tpu => write!(f, "tpu"),
            Device::Neuron => write!(f, "neuron"),
            Device::Metal => write!(f, "metal"),
            Device::Mps => write!(f, "mps"),
        }
    }
}

/// Type of XLA artifact that needs to be downloaded or built.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Artifact {
    /// Core XLA bindings library for Ryft.
    RyftXlaSys,

    /// PJRT plugin.
    PjrtPlugin,
}

impl Artifact {
    /// Returns the name of this [`Artifact`], which is used for logging purposes.
    fn name(&self) -> &str {
        match self {
            Artifact::RyftXlaSys => "ryft-xla-sys",
            Artifact::PjrtPlugin => "pjrt-plugin",
        }
    }
}

/// Build configuration that encompasses information about the target of this build.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct BuildConfiguration {
    /// Target [`OperatingSystem`] of this build.
    operating_system: OperatingSystem,

    /// Target [`Architecture`] of this build.
    architecture: Architecture,

    /// Target [`Device`] of this build.
    device: Device,
}

impl BuildConfiguration {
    /// Selects the linked archive from Cargo's target and features. The CUDA archives support both Triton targets,
    /// so prefer CUDA over ROCm when multiple GPU features are enabled and prefer CUDA 13 over CUDA 12.
    fn from_environment() -> Result<Self> {
        let operating_system = OperatingSystem::from_environment()?;
        let device = match (operating_system, cfg!(feature = "triton")) {
            (OperatingSystem::Linux, true) if cfg!(feature = "cuda-13") => Device::Cuda13,
            (OperatingSystem::Linux, true) if cfg!(feature = "cuda-12") => Device::Cuda12,
            (OperatingSystem::Linux, true) if cfg!(feature = "rocm-10") => Device::Rocm10,
            _ => Device::Cpu,
        };
        Ok(Self { operating_system, architecture: Architecture::from_environment()?, device })
    }

    /// Downloads or builds the `ryft-xla-sys` native library and emits linking directives for it.
    fn configure_ryft_xla_sys(&self) {
        let ryft_xla_sys_directory = self.artifact_directory(Artifact::RyftXlaSys).unwrap();
        let library_directory = ryft_xla_sys_directory.join("lib");
        let library_directory = library_directory.canonicalize().unwrap_or(library_directory);

        // The merged archive contains registration-only objects from upstream `alwayslink` libraries.
        // Preserve their initializers when linking outside Bazel, including the PJRT CPU compiler registration.
        println!("cargo::rustc-link-lib=static:+whole-archive=ryft-xla-sys");
        match &self.operating_system {
            OperatingSystem::Linux => {
                println!("cargo::rustc-link-lib=stdc++");
                println!("cargo::rustc-link-arg=-g");
                println!("cargo::rustc-link-search=native={}", library_directory.display());
                println!("cargo::rustc-link-arg=-Wl,-rpath,{}", library_directory.display());
            }
            OperatingSystem::MacOS => {
                // XNNPACK's Arm SME kernels call compiler-rt routines such as `__arm_tpidr2_save`. Rust passes
                // `-nodefaultlibs` to Clang, so consumers of the static archive must link the runtime explicitly.
                if self.architecture == Architecture::AArch64 {
                    let runtime = Command::new("clang")
                        .args(["--target=arm64-apple-macos", "--print-runtime-dir"])
                        .output()
                        .expect("failed to locate the macOS Clang runtime");
                    assert!(runtime.status.success(), "{}", String::from_utf8_lossy(&runtime.stderr));
                    println!("cargo::rustc-link-search=native={}", String::from_utf8_lossy(&runtime.stdout).trim());
                    println!("cargo::rustc-link-lib=static:-bundle=clang_rt.osx");
                }

                println!("cargo::rustc-link-lib=c++");
                println!("cargo::rustc-link-lib=framework=CoreFoundation");
                println!("cargo::rustc-link-arg=-g");
                println!("cargo::rustc-link-search=native={}", library_directory.display());
                println!("cargo::rustc-link-arg=-Wl,-rpath,{}", library_directory.display());
            }
            OperatingSystem::Windows => {
                println!("cargo::rustc-link-lib=winhttp");
                println!("cargo::rustc-link-arg=/DEBUG");
                println!("cargo::rustc-link-search=native={}", library_directory.display());
                println!("cargo::rustc-env=RUSTFLAGS=-C target-feature=+crt-static");
            }
        }

        #[cfg(feature = "generate-bindings")]
        self.generate_c_bindings(&ryft_xla_sys_directory);
    }

    /// Generates the C API bindings for the `ryft-xla-sys` library using [`bindgen`].
    #[cfg(feature = "generate-bindings")]
    fn generate_c_bindings(&self, ryft_xla_sys_directory: &Path) {
        let out_dir = env::var("OUT_DIR").expect("the `OUT_DIR` environment variable is not set");
        let include_path = ryft_xla_sys_directory.join("include");
        let xla_include_path = include_path.join("xla");
        let pjrt_include_path = xla_include_path.join("pjrt").join("c");
        let mlir_c_include_path = include_path.join("mlir-c");
        let stablehlo_integrations_include_path = include_path.join("stablehlo").join("integrations");
        bindgen::builder()
            .header(pjrt_include_path.join("pjrt_c_api.h").to_str().unwrap())
            .header(pjrt_include_path.join("pjrt_c_api_abi_version_extension.h").to_str().unwrap())
            .header(pjrt_include_path.join("pjrt_c_api_ffi_extension.h").to_str().unwrap())
            .header(pjrt_include_path.join("pjrt_c_api_layouts_extension.h").to_str().unwrap())
            .header(pjrt_include_path.join("pjrt_c_api_memory_descriptions_extension.h").to_str().unwrap())
            .header(pjrt_include_path.join("pjrt_c_api_phase_compile_extension.h").to_str().unwrap())
            .header(pjrt_include_path.join("pjrt_c_api_profiler_extension.h").to_str().unwrap())
            .header(pjrt_include_path.join("pjrt_c_api_xla_transform_extension.h").to_str().unwrap())
            .header(xla_include_path.join("ffi").join("api").join("c_api.h").to_str().unwrap())
            .header(xla_include_path.join("service").join("custom_call_status.h").to_str().unwrap())
            .header(
                xla_include_path
                    .join("service")
                    .join("spmd")
                    .join("shardy")
                    .join("integrations")
                    .join("c")
                    .join("passes.h")
                    .to_str()
                    .unwrap(),
            )
            .header(xla_include_path.join("mlir_hlo").join("bindings").join("c").join("Attributes.h").to_str().unwrap())
            .header(xla_include_path.join("mlir_hlo").join("bindings").join("c").join("Dialects.h").to_str().unwrap())
            .header(xla_include_path.join("mlir_hlo").join("bindings").join("c").join("Passes.h").to_str().unwrap())
            .header(xla_include_path.join("mlir_hlo").join("bindings").join("c").join("Types.h").to_str().unwrap())
            .header(stablehlo_integrations_include_path.join("c").join("ChloAttributes.h").to_str().unwrap())
            .header(stablehlo_integrations_include_path.join("c").join("ChloDialect.h").to_str().unwrap())
            .header(stablehlo_integrations_include_path.join("c").join("InterpreterDialect.h").to_str().unwrap())
            .header(stablehlo_integrations_include_path.join("c").join("StablehloAttributes.h").to_str().unwrap())
            .header(stablehlo_integrations_include_path.join("c").join("StablehloDialect.h").to_str().unwrap())
            .header(stablehlo_integrations_include_path.join("c").join("StablehloDialectApi.h").to_str().unwrap())
            .header(stablehlo_integrations_include_path.join("c").join("StablehloPasses.h").to_str().unwrap())
            .header(stablehlo_integrations_include_path.join("c").join("StablehloTypes.h").to_str().unwrap())
            .header(stablehlo_integrations_include_path.join("c").join("StablehloUnifiedApi.h").to_str().unwrap())
            .header(stablehlo_integrations_include_path.join("c").join("VhloDialect.h").to_str().unwrap())
            .header(include_path.join("shardy").join("integrations").join("c").join("attributes.h").to_str().unwrap())
            .header(include_path.join("shardy").join("integrations").join("c").join("dialect.h").to_str().unwrap())
            .header(include_path.join("shardy").join("integrations").join("c").join("passes.h").to_str().unwrap())
            .header(mlir_c_include_path.join("AffineExpr.h").to_str().unwrap())
            .header(mlir_c_include_path.join("AffineMap.h").to_str().unwrap())
            .header(mlir_c_include_path.join("BuiltinAttributes.h").to_str().unwrap())
            .header(mlir_c_include_path.join("BuiltinTypes.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Conversion.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Debug.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Diagnostics.h").to_str().unwrap())
            .header(mlir_c_include_path.join("ExecutionEngine.h").to_str().unwrap())
            .header(mlir_c_include_path.join("IR.h").to_str().unwrap())
            .header(mlir_c_include_path.join("IntegerSet.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Interfaces.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Pass.h").to_str().unwrap())
            .header(mlir_c_include_path.join("RegisterEverything.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Rewrite.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Support.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Transforms.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("AMDGPU.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Arith.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Async.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("ControlFlow.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("EmitC.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Func.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("GPU.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect/GPU/NVVMPasses.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect/GPU/ROCDLPasses.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect/GPU/SPIRVPasses.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect/GPU/XeVMPasses.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Index.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("IRDL.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Linalg.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("LLVM.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Math.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("MemRef.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("MLProgram.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("NVGPU.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("NVVM.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("PDL.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Quant.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("ROCDL.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("SCF.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Shape.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("SMT.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("SparseTensor.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Tensor.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Transform.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Transform").join("Interpreter.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Dialect").join("Vector.h").to_str().unwrap())
            .header(mlir_c_include_path.join("Target").join("LLVMIR.h").to_str().unwrap())
            .clang_arg(format!("-I{}", include_path.display()))
            .allowlist_item("GetPjrtApi")
            .allowlist_item("XLA_FFI.*")
            .allowlist_item("XlaCustomCallStatus.*")
            .allowlist_item("PJRT.*")
            .allowlist_item("Mlir.*")
            .allowlist_item("mlir.*")
            .allowlist_item("chlo.*")
            .allowlist_item("stablehlo.*")
            .allowlist_item("sdy.*")
            .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
            .generate()
            .unwrap()
            .write_to_file(Path::new(&out_dir).join("bindings.rs"))
            .expect("failed to generate C bindings");
    }

    /// Downloads or builds a PJRT plugin for the provided [`Device`] and sets a build-time environment variable
    /// to the path of the resulting shared library such that it can be loaded by `ryft-pjrt`.
    fn configure_pjrt_plugin(&self, device: Device) {
        let build_configuration = Self { device, ..*self };
        let plugin_path = build_configuration.artifact_directory(Artifact::PjrtPlugin).unwrap();
        let plugin_path = if plugin_path.is_file() {
            plugin_path
        } else {
            plugin_path.join(build_configuration.pjrt_plugin_library_file_name())
        };
        device.set_pjrt_plugin_path(&plugin_path);
    }

    /// Returns the expected PJRT plugin library file name for this [`BuildConfiguration`].
    fn pjrt_plugin_library_file_name(&self) -> String {
        format!(
            "{}pjrt-plugin-{}.{}",
            self.operating_system.library_prefix(),
            self.device,
            self.operating_system.dynamic_library_extension(),
        )
    }

    /// Returns a directory containing the requested [`Artifact`] by attempting to find it using the following
    /// approaches, in this order, and returning an [`Err`] if it is not found:
    ///
    ///   1. If a path is provided via the appropriate environment variable (e.g., `RYFT_XLA_SYS_ARCHIVE` or
    ///      `PJRT_PLUGIN_*_LIB`), extract the archive pointed to by that path, if it is a `.tar.gz` or `.whl` archive,
    ///      and return the extracted path. Note that the archive will be extracted into a local cache directory
    ///      so that it can be reused in subsequent builds.
    ///   2. If the extracted archive containing the artifact is found in a local cache (e.g., from an earlier build),
    ///      return it. Otherwise, move on to step 3. Note that steps 1 and 3, if successful, will update the local
    ///      cache so that the extracted [`Artifact`] can be reused in subsequent builds.
    ///   3. Otherwise, try to download and extract a precompiled archive and return the extracted path if successful.
    ///      Note that the downloaded archive will be extracted into a local cache directory so that it can be reused
    ///      in subsequent builds.
    ///   4. Otherwise, try to build the artifact from source using Bazel. Note that this is not supported when using
    ///      `cargo vendor` because it requires having access to the internet during the build process.
    ///
    /// When the resolved path is a `.tar.gz` or `.whl` archive, it is extracted into the cache directory and
    /// any existing extracted directory is replaced to keep the contents up to date. For extracted
    /// `ryft-xla-sys` archives, post-processing (e.g., renaming the static library) is applied.
    fn artifact_directory(&self, artifact: Artifact) -> Result<PathBuf> {
        // Use the build number until the published checksums are available. Two builds of the same sources can
        // have different link dependencies.
        let artifact_name = self.precompiled_artifact_name(artifact);
        let artifact_name = artifact_name.trim_end_matches(".tar.gz").trim_end_matches(".whl");
        let revision = self.precompiled_artifact_checksum(artifact).unwrap_or(*XLA_BUILD);
        let archive_name = match artifact {
            Artifact::RyftXlaSys => format!("{artifact_name}-{}-{}-{revision}", *XLA_COMMIT, *JAX_COMMIT),
            Artifact::PjrtPlugin => format!("{artifact_name}-{}-{revision}", *XLA_COMMIT),
        };

        let extracted_path = dirs::cache_dir()
            .map(|cache_dir| cache_dir.join("ryft").join("xla"))
            .unwrap_or(Path::new(&env::var("OUT_DIR").with_context(|| "`OUT_DIR` not set")?).join("cache"))
            .join("extracted")
            .join(archive_name.as_str());

        let artifact_path = match self.artifact_path_from_environment(artifact)? {
            Some(artifact_path) => artifact_path,
            None => {
                // Check if the extracted artifact already exists in the cache and return immediately if it does.
                let cached_artifact_found = match artifact {
                    Artifact::RyftXlaSys => fs::exists(extracted_path.join("lib").join(format!(
                        "{}ryft-xla-sys.{}",
                        self.operating_system.library_prefix(),
                        self.operating_system.static_library_extension()
                    )))
                    .unwrap_or(false),
                    Artifact::PjrtPlugin => {
                        let plugin_library_exists =
                            fs::exists(extracted_path.join(self.pjrt_plugin_library_file_name())).unwrap_or(false);
                        let plugin_resources_exist = match self.device {
                            Device::Mps => fs::exists(extracted_path.join("mlx.metallib")).unwrap_or(false),
                            _ => true,
                        };
                        plugin_library_exists && plugin_resources_exist
                    }
                };

                if cached_artifact_found {
                    return Ok(extracted_path);
                }

                // Try to download a precompiled build artifact if one exists.
                println!("cargo::warning=Attempting to download a precompiled artifact instead.");
                match self.download_precompiled_artifact_archive(artifact) {
                    Ok(artifact_path) => artifact_path,
                    Err(error) => {
                        println!("cargo::warning={error}\nAttempting to build from source instead.");

                        // Try to build the artifact from source using Bazel.
                        match self.build_artifact(artifact) {
                            Ok(artifact_path) => artifact_path,
                            Err(error) => bail!(error),
                        }
                    }
                }
            }
        };

        // Check if the artifact path points to a `.tar.gz` or a `.whl` file that needs extraction
        // and extract it if it does.
        let extension = artifact_path.extension().and_then(|extension| extension.to_str());

        if !matches!(extension, Some("gz" | "whl")) {
            Ok(artifact_path)
        } else {
            // Construct a path in the user's cache directory in which to extract the artifact archive, if needed.
            let cache_dir = dirs::cache_dir()
                .map(|cache_dir| cache_dir.join("ryft").join("xla"))
                .unwrap_or(Path::new(&env::var("OUT_DIR").with_context(|| "`OUT_DIR` not set")?).join("cache"));
            let extracted_path = cache_dir.join("extracted").join(archive_name.as_str());

            // If the extracted path already exists, delete it and re-extract the archive.
            // This is done to ensure that the extracted files are always up to date.
            if extracted_path.exists() {
                fs::remove_dir_all(&extracted_path)
                    .with_context(|| format!("failed to delete the {} path", extracted_path.display()))?;
            }

            // Create a directory for the extracted files.
            fs::create_dir_all(&extracted_path)
                .with_context(|| format!("failed to create extraction directory `{}`", extracted_path.display()))?;

            // Extract the artifact archive.
            if extension == Some("gz") {
                let tar_gz = File::open(&artifact_path)
                    .with_context(|| format!("failed to open artifact archive `{}`", artifact_path.display()))?;
                let tar = flate2::read::GzDecoder::new(tar_gz);
                let mut archive = tar::Archive::new(tar);
                archive.unpack(&extracted_path).with_context(|| {
                    format!(
                        "failed to extract artifact archive `{}` into `{}`",
                        artifact_path.display(),
                        extracted_path.display(),
                    )
                })?;
            } else if extension == Some("whl") {
                let archive_file = File::open(&artifact_path)
                    .with_context(|| format!("failed to open artifact archive `{}`", artifact_path.display()))?;
                let mut archive = ZipArchive::new(archive_file)
                    .with_context(|| format!("failed to read wheel archive `{}`", artifact_path.display()))?;
                archive.extract(&extracted_path).with_context(|| {
                    format!(
                        "failed to extract artifact archive `{}` into `{}`",
                        artifact_path.display(),
                        extracted_path.display(),
                    )
                })?;
            }

            // Make any file renames that are necessary for downstream code to function as expected.
            match artifact {
                Artifact::RyftXlaSys => {
                    // Rename the `ryft-xla-sys` static library to remove the `-static` suffix from its name.
                    // This makes it such that the `links = "ryft-xla-sys"` attribute in the `Cargo.toml` is accurate.
                    let file_name_prefix = self.operating_system.library_prefix();
                    let file_extension = self.operating_system.static_library_extension();
                    let current_file_name = format!("{file_name_prefix}ryft-xla-sys-static-library.{file_extension}");
                    let new_file_name = format!("{file_name_prefix}ryft-xla-sys.{file_extension}");
                    fs::rename(
                        extracted_path.join("lib").join(current_file_name),
                        extracted_path.join("lib").join(new_file_name),
                    )
                    .with_context(|| "failed to rename the `ryft-xla-sys` static library")?;
                }
                Artifact::PjrtPlugin => {
                    let new_file = extracted_path.join(self.pjrt_plugin_library_file_name());
                    let current_file = match self.device {
                        Device::Tpu => extracted_path.join("libtpu").join("libtpu.so"),
                        Device::Neuron => extracted_path.join("libneuronxla").join("libneuronpjrt.so"),
                        Device::Metal => {
                            extracted_path.join("jax_plugins").join("metal_plugin").join("pjrt_plugin_metal_14.dylib")
                        }
                        Device::Mps => {
                            extracted_path.join("jax_plugins").join("mps").join("lib").join("libpjrt_plugin_mps.dylib")
                        }
                        _ => new_file.clone(),
                    };
                    if fs::exists(&current_file)? {
                        fs::rename(current_file, &new_file)
                            .with_context(|| format!("failed to rename the PJRT {} plugin library", self.device))?;
                    }
                    if self.device == Device::Mps {
                        let current_file =
                            extracted_path.join("jax_plugins").join("mps").join("lib").join("mlx.metallib");
                        let new_file = extracted_path.join("mlx.metallib");
                        if fs::exists(&current_file)? {
                            fs::rename(current_file, &new_file)
                                .with_context(|| "failed to move the `jax-mps` Metal shader library")?;
                        } else if !fs::exists(&new_file)? {
                            bail!("failed to find the `jax-mps` Metal shader library in the extracted wheel");
                        }
                    }
                }
            }

            Ok(extracted_path)
        }
    }

    /// Returns a string that corresponds to the target platform of this [`BuildConfiguration`]
    /// and which is primarily used for naming files (e.g., `linux-amd64-cpu`).
    fn platform_string(&self) -> String {
        format!("{}-{}-{}", self.operating_system, self.architecture, self.device)
    }

    /// Returns the path to the requested [`Artifact`] set via environment variables, if present.
    fn artifact_path_from_environment(&self, artifact: Artifact) -> Result<Option<PathBuf>> {
        let artifact_name = artifact.name();

        let environment_variable = match (artifact, self.device) {
            (Artifact::RyftXlaSys, _) => Some(RYFT_XLA_SYS_ARCHIVE),
            (Artifact::PjrtPlugin, Device::Cuda12) => Some(PJRT_PLUGIN_CUDA_12_LIB),
            (Artifact::PjrtPlugin, Device::Cuda13) => Some(PJRT_PLUGIN_CUDA_13_LIB),
            (Artifact::PjrtPlugin, Device::Rocm10) => Some(PJRT_PLUGIN_ROCM_10_LIB),
            (Artifact::PjrtPlugin, Device::Tpu) => Some(PJRT_PLUGIN_TPU_LIB),
            (Artifact::PjrtPlugin, Device::Neuron) => Some(PJRT_PLUGIN_NEURON_LIB),
            (Artifact::PjrtPlugin, Device::Metal) => Some(PJRT_PLUGIN_METAL_LIB),
            (Artifact::PjrtPlugin, Device::Mps) => Some(PJRT_PLUGIN_MPS_LIB),
            _ => None,
        };

        if let Some(environment_variable) = environment_variable {
            if let Some(path) = env::var_os(environment_variable).map(PathBuf::from) {
                println!(
                    "cargo:warning=Using the `{artifact_name}` artifact specified \
                    in the `{environment_variable}` environment variable: {}.",
                    path.display(),
                );
                Ok(Some(path))
            } else {
                Ok(None)
            }
        } else {
            Ok(None)
        }
    }

    /// Downloads a precompiled archive for the requested [`Artifact`] into a local cache directory if such a
    /// precompiled archive exists for this [`BuildConfiguration`].
    fn download_precompiled_artifact_archive(&self, artifact: Artifact) -> Result<PathBuf> {
        let artifact_name = artifact.name();
        let cache_dir = dirs::cache_dir()
            .map(|cache_dir| cache_dir.join("ryft").join("xla"))
            .unwrap_or(Path::new(&env::var("OUT_DIR").with_context(|| "`OUT_DIR` not set")?).join("cache"));
        let downloads_path = cache_dir.join("downloads");
        let url_prefix = self.precompiled_artifact_url_prefix(artifact);
        let archive_name = self.precompiled_artifact_name(artifact);
        let archive_download_path = downloads_path.join(archive_name.as_str());
        let url = Url::parse(format!("{url_prefix}/{archive_name}").as_str())?;
        let checksum = self.precompiled_artifact_checksum(artifact);
        let url_with_checksum = checksum.map(|checksum| UrlWithChecksum { url, checksum: checksum.to_string() });
        if let Some(url) = url_with_checksum {
            let download_result = url.download(&archive_download_path);
            if download_result.is_ok() {
                Ok(archive_download_path)
            } else {
                Err(anyhow!(
                    "failed to download a precompiled `{artifact_name}` artifact for the current \
                    build configuration due to the following reason: {download_result:?}",
                ))
            }
        } else {
            Err(anyhow!("no precompiled `{artifact_name}` artifact found for this build configuration ({self})"))
        }
    }

    /// Builds the requested [`Artifact`] using Bazel for this [`BuildConfiguration`] and returns a [`PathBuf`]
    /// pointing to the built [`Artifact`] compressed into a `.tar.gz` archive.
    fn build_artifact(&self, artifact: Artifact) -> Result<PathBuf> {
        println!("cargo::warning=Starting `{}` compilation using Bazel...", artifact.name());

        let current_path = env::current_dir().with_context(|| "Failed to get the current directory.")?;
        let output_path = PathBuf::from(env::var("OUT_DIR").with_context(|| "`OUT_DIR` not set")?);

        // Copy the complete, scoped Bazel source inventory to the output directory. This is the workspace
        // used when Cargo must build a native archive from source rather than consume a precompiled one.
        for path in BAZEL_BUILD_PATHS {
            let source = current_path.join(path);
            let target = output_path.join(path);
            copy_build_path(&source, &target)
                .with_context(|| format!("failed to copy {} to {}", source.display(), target.display()))?;
        }

        let bazel_configs = match (self.operating_system, self.architecture, self.device) {
            (OperatingSystem::Linux, Architecture::X86_64, Device::Cpu) => vec!["linux_x86_64"],
            (OperatingSystem::Linux, Architecture::X86_64, Device::Cuda12) => vec!["linux_x86_64", "cuda-12"],
            (OperatingSystem::Linux, Architecture::X86_64, Device::Cuda13) => vec!["linux_x86_64", "cuda-13"],
            (OperatingSystem::Linux, Architecture::X86_64, Device::Rocm10) => vec!["linux_x86_64", "rocm-10"],
            (OperatingSystem::Linux, Architecture::AArch64, Device::Cpu) => vec!["linux_aarch64"],
            (OperatingSystem::Linux, Architecture::AArch64, Device::Cuda12) => vec!["linux_aarch64", "cuda-12"],
            (OperatingSystem::Linux, Architecture::AArch64, Device::Cuda13) => vec!["linux_aarch64", "cuda-13"],
            (OperatingSystem::Linux, Architecture::AArch64, Device::Rocm10) => vec!["linux_aarch64", "rocm-10"],
            (OperatingSystem::MacOS, _, Device::Cpu) => vec!["macos"],
            (OperatingSystem::Windows, _, Device::Cpu) => vec!["windows"],
            (_, _, Device::Tpu | Device::Neuron | Device::Metal) => {
                bail!("the PJRT {} plugin is closed source and does not support Bazel compilation", self.device)
            }
            (_, _, Device::Mps) => {
                bail!(
                    "the PJRT {} plugin is not built by ryft's Bazel build; you must provide a precompiled artifact",
                    self.device,
                )
            }
            _ => {
                bail!(
                    "the PJRT {} plugin does not support Bazel compilation on {} {}",
                    self.device,
                    self.operating_system,
                    self.architecture,
                )
            }
        };

        let bazel_target = match &artifact {
            Artifact::RyftXlaSys => "//:ryft-xla-sys-archive",
            Artifact::PjrtPlugin => "//:pjrt-gpu-plugin",
        };

        let mut bazel_command = Command::new("bazel");
        bazel_command.current_dir(&output_path).arg("build");
        for bazel_config in bazel_configs {
            bazel_command.arg(format!("--config={bazel_config}"));
        }
        let status = bazel_command.arg("--verbose_failures").arg(bazel_target).status()?;

        if !status.success() {
            bail!("failed to build {}: '{status}'", artifact.name());
        }

        println!("cargo::warning=Compiled `{}` successfully using Bazel.", artifact.name());

        let artifact_path = match &artifact {
            Artifact::RyftXlaSys => output_path.join("bazel-bin/ryft-xla-sys-archive.tar.gz"),
            Artifact::PjrtPlugin => {
                // For PJRT plugins, we need to create a `.tar.gz` file that contains the plugin library to match the
                // format that this function is expected to return (and in which the precompiled binaries are provided
                // in, when downloaded from the official releases page).
                let output_archive_path = output_path.join(format!("pjrt-plugin-{}.tar.gz", self.device));
                let output_archive = File::create(&output_archive_path)?;
                let encoder = GzEncoder::new(output_archive, Compression::default());
                let mut tar = tar::Builder::new(encoder);
                let plugin_library_file_name = match self.device {
                    Device::Cpu => format!(
                        "{}pjrt-cpu-plugin.{}",
                        self.operating_system.library_prefix(),
                        self.operating_system.dynamic_library_extension(),
                    ),
                    Device::Cuda12 | Device::Cuda13 | Device::Rocm10 => format!(
                        "{}pjrt-gpu-plugin.{}",
                        self.operating_system.library_prefix(),
                        self.operating_system.dynamic_library_extension(),
                    ),
                    Device::Tpu | Device::Neuron | Device::Metal => {
                        bail!(
                            "the PJRT {} plugin is closed source and does not support Bazel compilation",
                            self.device,
                        );
                    }
                    Device::Mps => {
                        bail!(
                            "the PJRT {} plugin is not built by ryft's Bazel build; you must provide a precompiled artifact",
                            self.device,
                        );
                    }
                };
                let plugin_library_path = output_path.join("bazel-bin").join(plugin_library_file_name);
                let mut plugin_library_file = File::open(&plugin_library_path)?;
                tar.append_file(self.pjrt_plugin_library_file_name(), &mut plugin_library_file)?;
                tar.into_inner()?.finish()?;
                output_archive_path
            }
        };

        Ok(artifact_path)
    }

    /// Returns the compiled archive file name for the provided [`Artifact`] and this [`BuildConfiguration`].
    fn precompiled_artifact_name(&self, artifact: Artifact) -> String {
        match artifact {
            Artifact::RyftXlaSys => format!("ryft-xla-sys-{self}.tar.gz"),
            Artifact::PjrtPlugin => match self.device {
                Device::Tpu => "libtpu-0.0.55-cp311-cp311-manylinux_2_31_x86_64.whl".to_string(),
                Device::Neuron => "libneuronxla-3.0.14080.0%2Bc36166a1-py3-none-linux_x86_64.whl".to_string(),
                Device::Metal => "jax_metal-0.1.1-py3-none-macosx_13_0_arm64.whl".to_string(),
                Device::Mps => "jax_mps-0.11.1-py3-none-macosx_14_0_arm64.whl".to_string(),
                _ => format!("pjrt-plugin-{}.tar.gz", self.platform_string()),
            },
        }
    }

    /// Returns the URL prefix to use for downloading the pre-compiled archive that corresponds to the provided
    /// [`Artifact`] and this [`BuildConfiguration`].
    fn precompiled_artifact_url_prefix(&self, artifact: Artifact) -> String {
        match (artifact, self.device) {
            (Artifact::PjrtPlugin, Device::Tpu) => {
                "https://files.pythonhosted.org/packages/48/50/448de2fde6fc53cd035c79d0106bf30842cd64059d61f1b4601434d1a672"
                    .to_string()
            }
            (Artifact::PjrtPlugin, Device::Neuron) => "https://pip.repos.neuron.amazonaws.com/libneuronxla".to_string(),
            (Artifact::PjrtPlugin, Device::Metal) => {
                "https://files.pythonhosted.org/packages/09/dc/6d8fbfc29d902251cf333414cf7dcfaf4b252a9920c881354584ed36270d"
                    .to_string()
            }
            (Artifact::PjrtPlugin, Device::Mps) => {
                "https://files.pythonhosted.org/packages/fc/a1/d5d1d08ec568ab6addc3d79b724637137ccee966abd2fa56e840426e6467"
                    .to_string()
            }
            _ => format!(
                "https://github.com/eaplatanios/ryft/releases/download/ryft-xla-sys-{}-{}",
                *XLA_COMMIT, *XLA_BUILD,
            ),
        }
    }

    /// Returns the SHA-256 checksum for the pre-compiled archive that corresponds to the provided [`Artifact`]
    /// and this [`BuildConfiguration`].
    fn precompiled_artifact_checksum(&self, artifact: Artifact) -> Option<&'static str> {
        match (artifact, self.operating_system, self.architecture, self.device) {
            (Artifact::RyftXlaSys, OperatingSystem::Linux, Architecture::X86_64, Device::Cpu) => {
                Some("a1a79deea43fcf42f83341ef1246b484b6d486b5f921ca583b1579cade7df210")
            }
            (Artifact::RyftXlaSys, OperatingSystem::Linux, Architecture::AArch64, Device::Cpu) => {
                Some("abab6075903c9ce87c3b050cc5d503208d362e056a104d61215072abe5f6e3a2")
            }
            (Artifact::RyftXlaSys, OperatingSystem::MacOS, Architecture::AArch64, Device::Cpu) => {
                Some("37844ef566eb5634739068d0c35cd0c09feaa11acf84bd31774e60ca8944668c")
            }
            (Artifact::RyftXlaSys, OperatingSystem::Windows, Architecture::X86_64, Device::Cpu) => {
                Some("d8e178b77422e119ed2fd1afa77bc73cfd1bf9dd46b2d52f9b74a05843626599")
            }
            (Artifact::RyftXlaSys, OperatingSystem::Linux, Architecture::X86_64, Device::Cuda12) => {
                Some("96c07a5c90e2565e61039311dcce8db6b71cf5cbd85bc35f0c77074d06936f73")
            }
            (Artifact::RyftXlaSys, OperatingSystem::Linux, Architecture::AArch64, Device::Cuda12) => {
                Some("2d92435a3767fa30d96ca2e215a7221efb7992f843c3fa70a69591222fd4f23b")
            }
            (Artifact::RyftXlaSys, OperatingSystem::Linux, Architecture::X86_64, Device::Cuda13) => {
                Some("1938d0413f8b6dc097f4eebd040db166a5c0bc0eda9e25264357e7ba5ad2e047")
            }
            (Artifact::RyftXlaSys, OperatingSystem::Linux, Architecture::AArch64, Device::Cuda13) => {
                Some("d5ddaf16d3c5fceaf4c92ffd34010d2e31ad7c173b34ad18317f99154d7eb437")
            }
            (Artifact::RyftXlaSys, OperatingSystem::Linux, Architecture::X86_64, Device::Rocm10) => {
                Some("4c21aa17cfc956ad63b42129fdfadd72f1dcb3b5e67e81781b83a3e4dda2c819")
            }
            (Artifact::PjrtPlugin, OperatingSystem::Linux, Architecture::X86_64, Device::Cuda12) => {
                Some("2e33cefaf0849d05d288ff61c27cecea1a5dce866c249dfc9bf91c08bf874403")
            }
            (Artifact::PjrtPlugin, OperatingSystem::Linux, Architecture::AArch64, Device::Cuda12) => {
                Some("3614f23ac6799d98abf9ffff5a11dbaf31d3e7bed85d9da106a4b8afb59c5f09")
            }
            (Artifact::PjrtPlugin, OperatingSystem::Linux, Architecture::X86_64, Device::Cuda13) => {
                Some("ca23f25c5ad0260895f5a1e46017b9b166f81b6dc37037d8226e664d9fe41b59")
            }
            (Artifact::PjrtPlugin, OperatingSystem::Linux, Architecture::AArch64, Device::Cuda13) => {
                Some("b00970e9789f96f4f2bfc612e1039ec5602c01a509de5432796151dc6766701f")
            }
            (Artifact::PjrtPlugin, OperatingSystem::Linux, Architecture::X86_64, Device::Rocm10) => {
                Some("d44da536b6dcd1d415ee5fa556fba5843076beb07fa4fddda9cd76680c4bbdc8")
            }
            (Artifact::PjrtPlugin, OperatingSystem::Linux, Architecture::X86_64, Device::Tpu) => {
                Some("42f11fcd905b03e50d555eb1abfe769a1483695a30cd80e52f7c6c86b8902abc")
            }
            (Artifact::PjrtPlugin, OperatingSystem::Linux, Architecture::X86_64, Device::Neuron) => {
                Some("5259a423c52671524e54077d3356fbbc5a5ed4c1cc140b132798b2d29c73d68b")
            }
            (Artifact::PjrtPlugin, OperatingSystem::MacOS, Architecture::AArch64, Device::Metal) => {
                Some("f1dbfecb298cdd3ba6da3ad6dc9a2adb63d71741f8b8ece28c296b32d608b6c8")
            }
            (Artifact::PjrtPlugin, OperatingSystem::MacOS, Architecture::AArch64, Device::Mps) => {
                Some("defef43da225b50689e72300f33772610003189377cc09b0acb0f9a1364d4e2a")
            }
            _ => None,
        }
    }
}

impl Display for BuildConfiguration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.platform_string())
    }
}

fn main() {
    println!("cargo::rustc-env=RYFT_XLA_COMMIT={}", *XLA_COMMIT);
    println!("cargo::rustc-env=RYFT_XLA_BUILD={}", *XLA_BUILD);
    println!("cargo::rustc-env=RYFT_JAX_COMMIT={}", *JAX_COMMIT);
    println!("cargo::rustc-env=RYFT_TRITON_COMMIT={}", *TRITON_COMMIT);

    // Documentation mode, used by docs.rs and by our API reference build, skips fetching, building, binding generation
    // and linking. Any value of `DOCS_RS` selects it, including `0`, so normal builds must leave it unset. This is
    // separate from rustdoc's `cfg(docsrs)`. Rerunning on changes to `DOCS_RS` keeps a reused target directory from
    // mixing the two modes. Each enabled plugin path points to a non-existent file so that `src/lib.rs` compiles and
    // any attempt to load that plugin from a documentation build fails.
    println!("cargo::rerun-if-env-changed=DOCS_RS");
    if env::var("DOCS_RS").is_ok() {
        for device in Device::enabled_pjrt_plugins() {
            device.set_pjrt_plugin_path(Path::new(&format!(
                "/non-existent/ryft-xla-sys-documentation-build/pjrt-plugin-{device}",
            )));
        }
        return;
    }

    for path in BAZEL_BUILD_PATHS {
        println!("cargo::rerun-if-changed={path}");
    }

    println!("cargo::rerun-if-env-changed={RYFT_XLA_SYS_ARCHIVE}");
    println!("cargo::rerun-if-env-changed={PJRT_PLUGIN_CUDA_12_LIB}");
    println!("cargo::rerun-if-env-changed={PJRT_PLUGIN_CUDA_13_LIB}");
    println!("cargo::rerun-if-env-changed={PJRT_PLUGIN_ROCM_10_LIB}");
    println!("cargo::rerun-if-env-changed={PJRT_PLUGIN_TPU_LIB}");
    println!("cargo::rerun-if-env-changed={PJRT_PLUGIN_NEURON_LIB}");
    println!("cargo::rerun-if-env-changed={PJRT_PLUGIN_METAL_LIB}");
    println!("cargo::rerun-if-env-changed={PJRT_PLUGIN_MPS_LIB}");

    let build_configuration = BuildConfiguration::from_environment().unwrap();

    build_configuration.configure_ryft_xla_sys();
    for device in Device::enabled_pjrt_plugins() {
        build_configuration.configure_pjrt_plugin(device);
    }
}
