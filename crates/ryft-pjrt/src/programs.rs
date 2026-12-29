use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::future::poll_fn;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::task::{Poll, Waker};

use prost::Message;

use crate::extensions::multi_slice::MultiSliceConfig;
use crate::protos::CompilationOptions;
use crate::{
    Api, Buffer, BufferType, Chunk, Client, ComputationId, CopyToDeviceStream, Device, DeviceAssignment, Error, Event,
    NamedValue, Plugin, ReplicaId, SerializedDeviceAssignment, Topology, Value, hash_map_from_c_api,
    invoke_pjrt_api_error_fn, slice_from_c_api, str_from_c_api,
};

/// Program that can be compiled using a PJRT [`Client`]. Programs can be provided in multiple formats though not all
/// PJRT [`Plugin`]s support all formats. The [`Program::Mlir`] format is the recommended format to use.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Program {
    /// [MLIR](https://mlir.llvm.org/) program represented using its MLIR bytecode. Note that different PJRT
    /// [`Plugin`]s may support different MLIR dialects and so not all programs are necessarily
    /// compatible with all PJRT plugins.
    Mlir {
        /// MLIR bytecode that represents a program.
        bytecode: Vec<u8>,
    },

    /// XLA HLO program.
    Hlo {
        /// Serialized [`HloModuleProto`](https://github.com/openxla/xla/blob/main/xla/service/hlo.proto#L557)
        /// message that represents a program.
        proto: Vec<u8>,
    },

    /// XLA HLO program paired with a configuration.
    HloWithConfig {
        /// Serialized [`HloModuleProtoWithConfig`](https://github.com/openxla/xla/blob/main/xla/xla.proto#L1725)
        /// message that represents a program.
        proto: Vec<u8>,
    },
}

impl Program {
    /// Returns the code of this [`Program`] that can be passed to functions in the PJRT C API.
    #[allow(deprecated)]
    fn code(&self) -> &[u8] {
        match self {
            Self::Mlir { bytecode } => bytecode,
            Self::Hlo { proto } => proto,
            Self::HloWithConfig { proto } => proto,
        }
    }

    /// Returns the format of this [`Program`] that can be passed to functions in the PJRT C API.
    #[allow(deprecated)]
    fn format(&self) -> std::ffi::CString {
        match self {
            Self::Mlir { .. } => std::ffi::CString::new("mlir").unwrap(),
            Self::Hlo { .. } => std::ffi::CString::new("hlo").unwrap(),
            Self::HloWithConfig { .. } => std::ffi::CString::new("hlo_with_config").unwrap(),
        }
    }
}

/// Represents a compiled [`Program`] that can be serialized and deserialized to e.g., cache compilation artifacts.
pub struct Executable {
    /// Handle that represents this [`Executable`] in the PJRT C API.
    handle: *mut ffi::PJRT_Executable,

    /// Underlying PJRT [`Api`].
    api: Api,

    /// Cached [`Executable::cost_analysis`] of this [`Executable`] so that it will only be constructed once.
    cost_analysis: OnceLock<Result<HashMap<String, Value>, Error>>,
}

impl Executable {
    /// Constructs a new [`Executable`] from the provided [`PJRT_Executable`](ffi::PJRT_Executable)
    /// handle that came from a function in the PJRT C API.
    pub(crate) unsafe fn from_c_api(handle: *mut ffi::PJRT_Executable, api: Api) -> Result<Self, Error> {
        if handle.is_null() {
            Err(Error::invalid_argument("the provided PJRT executable handle is a null pointer"))
        } else {
            Ok(Self { handle, api, cost_analysis: OnceLock::new() })
        }
    }

    /// Returns the [`PJRT_Executable`](ffi::PJRT_Executable) that corresponds to this [`Executable`]
    /// and which can be passed to functions in the PJRT C API.
    pub(crate) unsafe fn to_c_api(&self) -> *mut ffi::PJRT_Executable {
        self.handle
    }

    /// Returns the underlying PJRT [`Api`].
    pub(crate) fn api(&self) -> Api {
        self.api
    }

    /// Returns a string that identifies this [`Executable`].
    pub fn name(&'_ self) -> Result<Cow<'_, str>, Error> {
        use ffi::PJRT_Executable_Name_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_Name,
            { executable = self.to_c_api() },
            { executable_name, executable_name_size },
        )
        .map(|(string, string_len)| str_from_c_api(string, string_len))
    }

    /// Returns the number of replicas of this [`Executable`].
    pub fn replica_count(&self) -> Result<usize, Error> {
        use ffi::PJRT_Executable_NumReplicas_Args;
        invoke_pjrt_api_error_fn!(self.api(), PJRT_Executable_NumReplicas, { executable = self.to_c_api() }, {
            num_replicas
        })
    }

    /// Returns the number of computations/partitions of this [`Executable`].
    pub fn computation_count(&self) -> Result<usize, Error> {
        use ffi::PJRT_Executable_NumPartitions_Args;
        invoke_pjrt_api_error_fn!(self.api(), PJRT_Executable_NumPartitions, { executable = self.to_c_api() }, {
            num_partitions
        })
    }

    /// Returns the [`Memory`](crate::Memory) kind of each input/parameter of this [`Executable`].
    pub fn input_memory_kinds(&self) -> Result<Vec<Cow<'_, str>>, Error> {
        use ffi::PJRT_Executable_ParameterMemoryKinds_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_ParameterMemoryKinds,
            { executable = self.to_c_api() },
            { num_parameters, memory_kinds, memory_kind_sizes },
        )
        .map(|(parameter_count, memory_kinds, memory_kind_sizes)| unsafe {
            let memory_kind_sizes = slice_from_c_api(memory_kind_sizes, parameter_count);
            let mut input_memory_kinds = Vec::with_capacity(parameter_count);
            for (index, memory_kind_size) in memory_kind_sizes.iter().enumerate() {
                input_memory_kinds.push(str_from_c_api(*(memory_kinds.add(index)), *memory_kind_size));
            }
            input_memory_kinds
        })
    }

    /// Returns the number of outputs of this [`Executable`] per [`Device`].
    pub fn output_count(&self) -> Result<usize, Error> {
        use ffi::PJRT_Executable_NumOutputs_Args;
        invoke_pjrt_api_error_fn!(self.api(), PJRT_Executable_NumOutputs, { executable = self.to_c_api() }, {
            num_outputs
        })
    }

    /// Returns the [`BufferType`] for each of the outputs of this [`Executable`].
    pub fn output_element_types(&self) -> Result<Vec<BufferType>, Error> {
        use ffi::PJRT_Executable_OutputElementTypes_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_OutputElementTypes,
            { executable = self.to_c_api() },
            { output_types, num_output_types },
        )
        .map(|(output_types, output_type_count)| {
            unsafe { slice_from_c_api(output_types, output_type_count) }
                .iter()
                .map(|r#type| unsafe { BufferType::from_c_api(*r#type) })
                .collect()
        })
    }

    /// Returns the dimension sizes of each output of this [`Executable`].
    pub fn output_dimensions(&self) -> Result<Vec<Vec<u64>>, Error> {
        use ffi::PJRT_Executable_OutputDimensions_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_OutputDimensions,
            { executable = self.to_c_api() },
            { num_outputs, dims, dim_sizes },
        )
        .map(|(output_count, dimensions, dimension_counts)| unsafe {
            let dimension_counts = slice_from_c_api(dimension_counts, output_count);
            let mut dimensions_offset = 0;
            let mut output_dimensions = Vec::with_capacity(output_count);
            for dimension_count in dimension_counts {
                if dimensions.is_null() || *dimension_count == 0 {
                    output_dimensions.push(Vec::new());
                } else {
                    output_dimensions.push(
                        slice_from_c_api(dimensions.add(dimensions_offset) as *const u64, *dimension_count).to_vec(),
                    );
                }
                dimensions_offset += *dimension_count;
            }
            output_dimensions
        })
    }

    /// Returns the [`Memory`](crate::Memory) kind of each output of this [`Executable`].
    pub fn output_memory_kinds(&self) -> Result<Vec<Cow<'_, str>>, Error> {
        use ffi::PJRT_Executable_OutputMemoryKinds_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_OutputMemoryKinds,
            { executable = self.to_c_api() },
            { num_outputs, memory_kinds, memory_kind_sizes },
        )
        .map(|(output_count, memory_kinds, memory_kind_sizes)| unsafe {
            let memory_kind_sizes = slice_from_c_api(memory_kind_sizes, output_count);
            let mut output_memory_kinds = Vec::with_capacity(output_count);
            for (index, memory_kind_size) in memory_kind_sizes.iter().enumerate() {
                output_memory_kinds.push(str_from_c_api(*(memory_kinds.add(index)), *memory_kind_size));
            }
            output_memory_kinds
        })
    }

    /// Returns the size of the generated code for this [`Executable`] as a number of bytes. Note that,
    /// for [`Executable`]s that are the result of ahead-of-time compilation (e.g., using [`Plugin::compile`],
    /// as opposed to [`Client::compile`] followed by [`LoadedExecutable::executable`]), this function may return
    /// an [`Error::Unavailable`]. That is because the size of the generated code may depend on the number and
    /// type of addressable [`Device`]s after it is loaded, for example. Note that zero is a valid size;
    /// only a negative native size indicates that the generated code size is unknown.
    pub fn generated_code_size_in_bytes(&self) -> Result<usize, Error> {
        use ffi::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args;
        let size = invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_SizeOfGeneratedCodeInBytes,
            { executable = self.to_c_api() },
            { size_in_bytes },
        )?;
        if size < 0 { Err(Error::unavailable("generated code size is unknown".to_string())) } else { Ok(size as usize) }
    }

    /// Returns a unique fingerprint for this [`Executable`]. Two [`Executable`]s that were produced by compiling with
    /// identical inputs (i.e., with the same [`Program`], [`CompilationOptions`], compiler version, etc.) should have
    /// the same fingerprint. Note that this function may not be implemented by all platforms.
    pub fn fingerprint(&self) -> Result<Cow<'_, str>, Error> {
        use ffi::PJRT_Executable_Fingerprint_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_Fingerprint,
            { executable = self.to_c_api() },
            { executable_fingerprint, executable_fingerprint_size },
        )
        .map(|(string, string_len)| str_from_c_api(string, string_len))
    }

    /// Returns the [`CompilationOptions`] that were used to compile this [`Executable`]. Note that the returned
    /// [`CompilationOptions`] may not be identical to the original [`CompilationOptions`] used to compile the
    /// [`Executable`], as the underlying PJRT [`Plugin`] may have added more information to them (e.g., information
    /// about the inferred output/result shapes of this [`Executable`]).
    pub fn compilation_options(&self) -> Result<CompilationOptions, Error> {
        use ffi::PJRT_Executable_GetCompileOptions_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_GetCompileOptions,
            { executable = self.to_c_api() },
            { serialized_bytes, serialized_bytes_size, serialized_compile_options, serialized_compile_options_deleter },
        )
        .and_then(
            |(
                serialized_bytes,
                serialized_bytes_size,
                serialized_compile_options,
                serialized_compile_options_deleter,
            )| {
                SerializedCompilationOptions {
                    handle: serialized_compile_options,
                    deleter: serialized_compile_options_deleter,
                    data: serialized_bytes,
                    data_size: serialized_bytes_size,
                }
                .proto()
            },
        )
    }

    /// Returns the optimized [`Program`] that corresponds to this [`Executable`].
    #[allow(deprecated)]
    pub fn optimized_program(&self) -> Result<Program, Error> {
        use ffi::PJRT_Executable_OptimizedProgram_Args;
        let mut program = ffi::PJRT_Program::new(std::ptr::null_mut(), 0, std::ptr::null(), 0);
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_OptimizedProgram,
            {
                executable = self.to_c_api(),
                program = &mut program as *mut _,
            },
        )?;
        let mut code = Vec::<u8>::with_capacity(program.code_size);
        program.code = code.as_mut_ptr() as *mut _;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_OptimizedProgram,
            {
                executable = self.to_c_api(),
                program = &mut program as *mut _,
            },
        )?;
        unsafe { code.set_len(program.code_size) };
        let format = str::from_utf8(unsafe { slice_from_c_api(program.format as *const _, program.format_size) });
        match format {
            Ok("mlir") => Ok(Program::Mlir { bytecode: code }),
            Ok("hlo") => Ok(Program::Hlo { proto: code }),
            Ok("hlo_with_config") => Ok(Program::HloWithConfig { proto: code }),
            Ok(format) => Err(Error::plugin_version_mismatch(format!("unknown program format: {format}"))),
            _ => Err(Error::plugin_version_mismatch("unknown program format".to_string())),
        }
    }

    /// Returns [`ExecutableMemoryStatistics`] for this [`Executable`] that allow callers to estimate memory usage
    /// for when they will run this [`Executable`]. The returned memory statistics may contain usage information for
    /// multiple [`Memory`](crate::Memory)s (e.g., HBM for GPUs or TPUs and host memory for CPUs).
    pub fn memory_statistics(&self) -> Result<ExecutableMemoryStatistics, Error> {
        use ffi::PJRT_Executable_GetCompiledMemoryStats_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_GetCompiledMemoryStats,
            { executable = self.to_c_api() },
            {
                generated_code_size_in_bytes,
                argument_size_in_bytes,
                output_size_in_bytes,
                alias_size_in_bytes,
                temp_size_in_bytes,
                host_generated_code_size_in_bytes,
                host_argument_size_in_bytes,
                host_output_size_in_bytes,
                host_alias_size_in_bytes,
                host_temp_size_in_bytes,
                peak_memory_in_bytes,
                total_size_in_bytes,
                total_allocation_bytes,
                indefinite_allocations,
                peak_unpadded_heap_bytes,
            },
        )
        .map(
            |(
                generated_code_size_in_bytes,
                argument_size_in_bytes,
                output_size_in_bytes,
                alias_size_in_bytes,
                temp_size_in_bytes,
                host_generated_code_size_in_bytes,
                host_argument_size_in_bytes,
                host_output_size_in_bytes,
                host_alias_size_in_bytes,
                host_temp_size_in_bytes,
                peak_memory_in_bytes,
                total_size_in_bytes,
                total_allocation_bytes,
                indefinite_allocations,
                peak_unpadded_heap_bytes,
            )| ExecutableMemoryStatistics {
                device_generated_code_size_in_bytes: generated_code_size_in_bytes as usize,
                device_input_size_in_bytes: argument_size_in_bytes as usize,
                device_output_size_in_bytes: output_size_in_bytes as usize,
                device_alias_size_in_bytes: alias_size_in_bytes as usize,
                device_temporary_size_in_bytes: temp_size_in_bytes as usize,
                device_peak_memory_in_bytes: peak_memory_in_bytes as usize,
                device_total_memory_in_bytes: total_size_in_bytes as usize,
                device_total_allocation_bytes: total_allocation_bytes as usize,
                device_indefinite_allocations: indefinite_allocations as usize,
                device_peak_unpadded_heap_bytes: peak_unpadded_heap_bytes as usize,
                host_generated_code_size_in_bytes: host_generated_code_size_in_bytes as usize,
                host_input_size_in_bytes: host_argument_size_in_bytes as usize,
                host_output_size_in_bytes: host_output_size_in_bytes as usize,
                host_alias_size_in_bytes: host_alias_size_in_bytes as usize,
                host_temporary_size_in_bytes: host_temp_size_in_bytes as usize,
            },
        )
    }

    /// Returns the cost properties for this [`Executable`] after performing a cost analysis. Note that different
    /// platforms may return different properties. For example, some platforms may return the number of operations
    /// or the memory size of the inputs/outputs of the executable, based on performing program analysis. Other
    /// platforms may return different cost properties.
    ///
    /// Note that, for [`Executable`]s that are the result of ahead-of-time compilation (e.g., using
    /// [`Plugin::compile`], as opposed to [`Client::compile`] followed by [`LoadedExecutable::executable`]), this
    /// function may return an [`Error`]. That is because the cost analysis may depend on the number and type of
    /// addressable [`Device`]s after it is loaded, for example.
    pub fn cost_analysis(&self) -> Result<&HashMap<String, Value>, Error> {
        self.cost_analysis
            .get_or_init(|| {
                use ffi::PJRT_Executable_GetCostAnalysis_Args;
                let (properties, property_count) = invoke_pjrt_api_error_fn!(
                    self.api(),
                    PJRT_Executable_GetCostAnalysis,
                    { executable = self.to_c_api() },
                    { properties, num_properties },
                )?;
                Ok(hash_map_from_c_api(properties, property_count))
            })
            .as_ref()
            .map_err(|error| error.clone())
    }

    /// Acquires another owning reference to the same compiled program. Either [`Executable`] can be dropped
    /// independently. This does not recompile the program or load it onto a device.
    ///
    /// Returns [`Error::MissingFunction`] if the plugin does not support retaining executables, as this functionality
    /// was added in PJRT 0.121.
    pub fn try_clone(&self) -> Result<Self, Error> {
        let version = self.api().version();
        let unavailable = || Error::missing_function("PJRT_Executable_FunctionTable::inc_ref", version);

        // Executables were opaque before PJRT 0.121. Only read the table pointer after checking the plugin version.
        if version.major != crate::VERSION.major || version.minor < 121 {
            return Err(unavailable());
        }

        let table = unsafe { (*self.handle).vtable };
        if table.is_null() || unsafe { (*table).struct_size } < size_of::<ffi::PJRT_Executable_FunctionTable>() {
            return Err(unavailable());
        }

        let inc_ref = unsafe { (*table).inc_ref }.ok_or_else(unavailable)?;

        // Each owner releases one reference through `PJRT_Executable_Destroy`.
        unsafe {
            inc_ref(self.handle);
            Self::from_c_api(self.handle, self.api())
        }
    }

    /// Serializes this [`Executable`] into a string (i.e., byte array).
    pub fn serialize(&self) -> Result<SerializedExecutable, Error> {
        use ffi::PJRT_Executable_Serialize_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_Serialize,
            { executable = self.to_c_api() },
            { serialized_bytes, serialized_bytes_size, serialized_executable, serialized_executable_deleter },
        )
        .map(
            |(serialized_bytes, serialized_bytes_size, serialized_executable, serialized_executable_deleter)| {
                SerializedExecutable {
                    handle: serialized_executable,
                    deleter: serialized_executable_deleter,
                    data: serialized_bytes,
                    data_size: serialized_bytes_size,
                }
            },
        )
    }
}

impl Drop for Executable {
    fn drop(&mut self) {
        use ffi::PJRT_Executable_Destroy_Args;
        invoke_pjrt_api_error_fn!(self.api(), PJRT_Executable_Destroy, { executable = self.to_c_api() })
            .expect("failed to destroy PJRT executable");
    }
}

/// Platform-specific serialized representation of an [`Executable`]. Note that the serialization format is not
/// guaranteed to be stable over time.
pub struct SerializedExecutable {
    /// Handle that represents this [`SerializedExecutable`] in the PJRT C API.
    handle: *mut ffi::PJRT_SerializedExecutable,

    /// Optional function that must be called to free the underlying memory when dropping this instance.
    deleter: Option<unsafe extern "C" fn(executable: *mut ffi::PJRT_SerializedExecutable)>,

    /// Pointer to the underlying bytes of this [`SerializedExecutable`].
    data: *const std::ffi::c_char,

    /// Size (i.e., number of bytes) of this [`SerializedExecutable`].
    data_size: usize,
}

impl SerializedExecutable {
    /// Returns a pointer to the underlying bytes of this [`SerializedExecutable`].
    pub fn data(&self) -> &[u8] {
        unsafe { slice_from_c_api(self.data as *const _, self.data_size) }
    }
}

impl PartialEq for SerializedExecutable {
    fn eq(&self, other: &Self) -> bool {
        self.data() == other.data()
    }
}

impl Eq for SerializedExecutable {}

impl Hash for SerializedExecutable {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.data().hash(state);
    }
}

unsafe impl Send for SerializedExecutable {}
unsafe impl Sync for SerializedExecutable {}

impl Drop for SerializedExecutable {
    fn drop(&mut self) {
        if let Some(deleter) = self.deleter {
            unsafe { deleter(self.handle) };
        }
    }
}

impl TryFrom<LoadedExecutable<'_>> for Executable {
    type Error = Error;

    fn try_from(value: LoadedExecutable<'_>) -> Result<Self, Self::Error> {
        value.executable()
    }
}

/// Serialized representation of a [`CompilationOptions`] instance. The result of [`SerializedCompilationOptions::data`]
/// matches the result of [`CompilationOptions::encode_to_vec`] (as a slice).
pub struct SerializedCompilationOptions {
    /// Handle that represents this [`SerializedCompilationOptions`] in the PJRT C API.
    handle: *mut ffi::PJRT_SerializedCompileOptions,

    /// Optional function that must be called to free the underlying memory when dropping this instance.
    deleter: Option<unsafe extern "C" fn(options: *mut ffi::PJRT_SerializedCompileOptions)>,

    /// Pointer to the underlying bytes of this [`SerializedCompilationOptions`].
    data: *const std::ffi::c_char,

    /// Size (i.e., number of bytes) of this [`SerializedCompilationOptions`].
    data_size: usize,
}

impl SerializedCompilationOptions {
    /// Returns a pointer to the underlying bytes of this [`SerializedCompilationOptions`].
    pub fn data(&self) -> &[u8] {
        unsafe { slice_from_c_api(self.data as *const _, self.data_size) }
    }

    /// Returns the Protobuf message that corresponds to this [`SerializedCompilationOptions`].
    pub fn proto(&self) -> Result<CompilationOptions, Error> {
        CompilationOptions::decode(self.data()).map_err(|error| Error::invalid_argument(error.to_string()))
    }
}

impl PartialEq for SerializedCompilationOptions {
    fn eq(&self, other: &Self) -> bool {
        self.data() == other.data()
    }
}

impl Eq for SerializedCompilationOptions {}

impl Hash for SerializedCompilationOptions {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.data().hash(state);
    }
}

unsafe impl Send for SerializedCompilationOptions {}
unsafe impl Sync for SerializedCompilationOptions {}

impl Drop for SerializedCompilationOptions {
    fn drop(&mut self) {
        if let Some(deleter) = self.deleter {
            unsafe { deleter(self.handle) };
        }
    }
}

/// Options that control how a serialized [`Executable`] is loaded into a [`Client`].
#[derive(Clone, Debug, Default)]
pub struct LoadOptions<'m> {
    /// Origin of the sub-slice of the target topology on which to run the loaded computation. When unset, PJRT uses
    /// the plugin's default loading behavior for the current topology.
    pub computation_origin: Option<Vec<i32>>,

    /// Multi-slice configuration to associate with the loaded executable. When unset, PJRT loads the executable
    /// without an explicit multi-slice configuration.
    pub multi_slice_config: Option<&'m MultiSliceConfig>,
}

impl LoadOptions<'_> {
    /// Returns the [`PJRT_LoadOptions`](ffi::PJRT_LoadOptions) that corresponds to these [`LoadOptions`].
    pub(crate) fn to_c_api(&self) -> ffi::PJRT_LoadOptions {
        let computation_origin = self.computation_origin.as_deref();
        ffi::PJRT_LoadOptions::new(
            computation_origin.map(|origin| origin.as_ptr()).unwrap_or(std::ptr::null()),
            computation_origin.map(|origin| origin.len()).unwrap_or(0),
            self.multi_slice_config.map_or(std::ptr::null(), |config| unsafe { config.to_c_api() }),
        )
    }
}

impl PartialEq for LoadOptions<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.computation_origin == other.computation_origin
            && self.multi_slice_config.map(|config| unsafe { config.to_c_api() })
                == other.multi_slice_config.map(|config| unsafe { config.to_c_api() })
    }
}

impl Eq for LoadOptions<'_> {}

impl PartialOrd for LoadOptions<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LoadOptions<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.computation_origin.cmp(&other.computation_origin).then_with(|| {
            self.multi_slice_config
                .map(|config| unsafe { config.to_c_api() as usize })
                .cmp(&other.multi_slice_config.map(|config| unsafe { config.to_c_api() as usize }))
        })
    }
}

impl Hash for LoadOptions<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.computation_origin.hash(state);
        self.multi_slice_config.map(|config| unsafe { config.to_c_api() as usize }).hash(state);
    }
}

/// Statistics about the [`Memory`](crate::Memory) consumption of an [`Executable`] (i.e., a compiled [`Program`]).
/// The total device memory required to run the [`Executable`] that corresponds to these statistics is:
///
/// ```text
/// device_generated_code_size_in_bytes
///   + device_input_size_in_bytes
///   + device_output_size_in_bytes
///   - device_alias_size_in_bytes
///   + device_temporary_size_in_bytes
/// ```
///
/// The total host memory required to run that same [`Executable`] can be computed similarly using the host-specific
/// fields of [`ExecutableMemoryStatistics`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExecutableMemoryStatistics {
    /// Number of bytes used for storing the generated code in device memory.
    pub device_generated_code_size_in_bytes: usize,

    /// Number of bytes used for storing the [`Executable`] input buffers in device memory.
    pub device_input_size_in_bytes: usize,

    /// Number of bytes used for storing the [`Executable`] output buffers in device memory.
    pub device_output_size_in_bytes: usize,

    /// Number of _aliased_ (i.e., re-used) bytes in device memory.
    pub device_alias_size_in_bytes: usize,

    /// Number of bytes used for temporary buffers in device memory.
    pub device_temporary_size_in_bytes: usize,

    /// Peak number of bytes used in device memory.
    pub device_peak_memory_in_bytes: usize,

    /// Total number of bytes available in device memory.
    pub device_total_memory_in_bytes: usize,

    /// Number of bytes held by the device allocator, which may exceed
    /// [`ExecutableMemoryStatistics::device_peak_memory_in_bytes`] when the allocator keeps a pool of memory alive.
    pub device_total_allocation_bytes: usize,

    /// Number of device allocations whose lifetime is not modeled as a bounded allocation/deallocation interval by the
    /// backend allocator. These are typically long-lived allocations, such as live-out or aliased buffers, that stay
    /// resident outside the ordinary temporary heap schedule.
    pub device_indefinite_allocations: usize,

    /// Peak number of bytes in the unpadded heap used by the device allocator.
    pub device_peak_unpadded_heap_bytes: usize,

    /// Number of bytes used for storing the generated code in host memory.
    pub host_generated_code_size_in_bytes: usize,

    /// Number of bytes used for storing the [`Executable`] input buffers in host memory.
    pub host_input_size_in_bytes: usize,

    /// Number of bytes used for storing the [`Executable`] output buffers in host memory.
    pub host_output_size_in_bytes: usize,

    /// Number of _aliased_ (i.e., re-used) bytes in host memory.
    pub host_alias_size_in_bytes: usize,

    /// Number of bytes used for temporary buffers in host memory.
    pub host_temporary_size_in_bytes: usize,
}

/// In-memory [`Executable`] that represents a compiled [`Program`] which has been loaded by a compatible [`Client`] and
/// is ready to be executed. In PJRT, this is a subclass of [`Executable`].
///
/// The lifetime parameter `'c` captures the lifetime of the [`Client`] that owns this [`LoadedExecutable`],
/// ensuring that the client outlives the loaded executable.
pub struct LoadedExecutable<'c> {
    /// Handle that represents this [`LoadedExecutable`] in the PJRT C API.
    handle: *mut ffi::PJRT_LoadedExecutable,

    /// Underlying PJRT [`Api`].
    api: Api,

    /// Handle of the [`Client`] that owns this [`LoadedExecutable`]. Note that it is safe to hold a raw pointer here
    /// because the corresponding [`Client`] is guaranteed to outlive this [`LoadedExecutable`] by design. The reason we
    /// do not hold a reference to the [`Client`] itself is to avoid having to carry around an additional lifetime for
    /// the [`KeyValueStore`](crate::KeyValueStore) that is associated with that [`Client`].
    client: *mut crate::clients::ffi::PJRT_Client,

    /// Addressable device count and output count of this [`LoadedExecutable`], which are fixed once it is loaded and
    /// which [`Self::execute`] needs on every call. They are queried once on first use, because querying the output
    /// count goes through [`Self::executable`], which creates (and later destroys) a fresh PJRT executable wrapper
    /// that recomputes the output dimensions of the program. Only successful queries are cached, so a failed query
    /// is retried by the next execution instead of failing every later one.
    execution_counts: OnceLock<(usize, usize)>,

    /// [`PhantomData`] used to track the lifetime of the [`Client`] that owns this [`LoadedExecutable`].
    owner: PhantomData<&'c ()>,
}

impl<'c> LoadedExecutable<'c> {
    /// Constructs a new [`LoadedExecutable`] from the provided [`PJRT_LoadedExecutable`](ffi::PJRT_LoadedExecutable)
    /// handle that came from a function in the PJRT C API.
    pub(crate) unsafe fn from_c_api(
        handle: *mut ffi::PJRT_LoadedExecutable,
        api: Api,
        client: *mut crate::clients::ffi::PJRT_Client,
    ) -> Result<Self, Error> {
        if handle.is_null() {
            Err(Error::invalid_argument("the provided PJRT loaded executable handle is a null pointer"))
        } else if client.is_null() {
            Err(Error::invalid_argument("the provided PJRT client handle is a null pointer"))
        } else {
            Ok(Self { handle, api, client, execution_counts: OnceLock::new(), owner: PhantomData })
        }
    }

    /// Returns the [`PJRT_LoadedExecutable`](ffi::PJRT_LoadedExecutable) that corresponds to this [`LoadedExecutable`]
    /// and which can be passed to functions in the PJRT C API.
    pub(crate) unsafe fn to_c_api(&self) -> *mut ffi::PJRT_LoadedExecutable {
        self.handle
    }

    /// Returns the underlying PJRT [`Api`].
    pub(crate) fn api(&self) -> Api {
        self.api
    }

    /// Returns `true` if this [`LoadedExecutable`] is owned by the provided [`Client`] (i.e., if the provided
    /// [`Client`] wraps the same underlying PJRT client as the one that created this executable). This check lets
    /// higher-level runtimes reject a caller-supplied foreign client before enqueueing execution or donating inputs.
    #[inline]
    pub fn is_owned_by(&self, client: &Client<'_>) -> bool {
        self.client == unsafe { client.to_c_api() }
    }

    /// Returns the [`Executable`] that corresponds to this [`LoadedExecutable`].
    pub fn executable(&self) -> Result<Executable, Error> {
        use ffi::PJRT_LoadedExecutable_GetExecutable_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_LoadedExecutable_GetExecutable,
            { loaded_executable = self.to_c_api() },
            { executable },
        )
        .and_then(|handle| unsafe { Executable::from_c_api(handle, self.api()) })
    }

    /// Results the _addressable_ [`Device`]s that this [`LoadedExecutable`] will run on.
    pub fn addressable_devices(&'_ self) -> Result<Vec<Device<'_>>, Error> {
        use ffi::PJRT_LoadedExecutable_AddressableDevices_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_LoadedExecutable_AddressableDevices,
            { executable = self.to_c_api() },
            { addressable_devices, num_addressable_devices },
        )
        .and_then(|(devices, devices_count)| {
            unsafe { slice_from_c_api(devices, devices_count) }
                .iter()
                .map(|handle| unsafe { Device::from_c_api(*handle, self.api()) })
                .collect::<Result<Vec<_>, _>>()
        })
    }

    /// Returns the logical `(replica, partition)` IDs for the _addressable_ devices that this [`LoadedExecutable`]
    /// will execute on.
    pub fn addressable_device_logical_ids(&self) -> Result<Vec<(ReplicaId, ComputationId)>, Error> {
        use ffi::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_LoadedExecutable_AddressableDeviceLogicalIds,
            { executable = self.to_c_api() },
            { addressable_device_logical_ids, num_addressable_device_logical_ids },
        )
        .map(|(logical_ids, logical_ids_count)| {
            unsafe { slice_from_c_api(logical_ids, logical_ids_count) }
                .iter()
                .map(|logical_id| (logical_id.replica as ReplicaId, logical_id.partition as ComputationId))
                .collect::<Vec<_>>()
        })
    }

    /// Returns the [`DeviceAssignment`] of this [`LoadedExecutable`].
    pub fn device_assignment(&self) -> Result<DeviceAssignment, Error> {
        use ffi::PJRT_LoadedExecutable_GetDeviceAssignment_Args;
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_LoadedExecutable_GetDeviceAssignment,
            { executable = self.to_c_api() },
            {
                serialized_bytes,
                serialized_bytes_size,
                serialized_device_assignment,
                serialized_device_assignment_deleter,
            },
        )
        .and_then(
            |(
                serialized_bytes,
                serialized_bytes_size,
                serialized_device_assignment,
                serialized_device_assignment_deleter,
            )| {
                unsafe {
                    SerializedDeviceAssignment::from_c_api(
                        serialized_device_assignment,
                        serialized_device_assignment_deleter,
                        serialized_bytes,
                        serialized_bytes_size,
                    )
                }
                .deserialize()
            },
        )
    }

    /// Executes this [`LoadedExecutable`] on its _addressable_ devices (or on a single _addressable_ device if `device`
    /// is provided) using the provided inputs. Note that the execution of PJRT programs is asynchronous and so the
    /// runtime may not have completed execution by the time this function returns. The returned [`Execution`] pairs the
    /// per-device output [`Buffer`]s with the whole-execution [`ExecutionFence`] that joins every device's completion
    /// event. Use [`Execution::block_until_ready`] (or the fence directly) to wait for the launch to complete and
    /// observe asynchronous execution errors, or [`Buffer::ready`] to wait for individual outputs.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: [`ExecutionDeviceInputs`]s for each [`Device`] that is _addressable_ by this [`LoadedExecutable`].
    ///     If `device` is not [`None`], this must contain exactly one entry corresponding to that [`Device`].
    ///     Otherwise, the length of this slice must match the length of [`LoadedExecutable::addressable_devices`]
    ///     for this [`LoadedExecutable`].
    ///   - `hlo_output_callbacks`: [`HloOutputCallback`]s to use for HLO output callback custom calls in the
    ///     corresponding [`Program`]. In contrast to the [`SendCallback`]s and [`ReceiveCallback`]s provided
    ///     through `inputs`, each [`HloOutputCallback`] handles invocations across all replicas and partitions
    ///     of the execution and so this is a single flat list for the whole execution.
    ///   - `launch_id`: Identifier for this execution/launch as part of a potentially multi-device launch. This can be
    ///     used to detect scheduling errors (e.g. if multi-host programs are launched in different orders on different
    ///     hosts, the launch IDs may be used by the runtime to detect the mismatch).
    ///   - `context`: Optional execution context to pass through to the runtime. PJRT only borrows the native context,
    ///     so the returned [`ExecutionFence`] owns it, together with any send, receive, and HLO output callbacks, until
    ///     every participating device completes. Ownership is released before the fence publishes readiness, so callers
    ///     that own pointees of the context's user data must keep them alive until the fence is ready. Executing with
    ///     such owners requires native `PJRT_Event_OnReady` or `PJRT_Event_Await` support.
    ///   - `call_location`: Optional string that can be used to pass down call site location information for
    ///     diagnostics (e.g., `"file.rs:42:71"` describing the location as column 71 in line 42 of the file `file.rs`).
    ///     This field stores the source location of the Rust code that triggered the execution of this
    ///     [`LoadedExecutable`]. This differs from the source location metadata stored in the program's MLIR
    ///     representation, which typically refer to the origin of individual operations within the StableHLO module.
    ///     The PJRT plugin can use `call_location` for debugging and error reporting, allowing users to pinpoint which
    ///     program execution led to an issue.
    ///   - `incarnation_ids`: Optional mapping from task IDs to incarnation IDs for multi-host execution.
    ///     For more information on what task IDs and incarnation IDs are, refer to the documentation of
    ///     [`ProcessInformation`](crate::ProcessInformation).
    ///   - `device`: Optional _addressable_ [`Device`] on which to execute this [`LoadedExecutable`]. When provided,
    ///     the execution is launched only on that device and `inputs` must contain only inputs for this device. This
    ///     argument can be used with a multi-device [`LoadedExecutable`] to launch its execution only on one device.
    ///     In that case, the callers are responsible for separately launching execution on all participating devices
    ///     specified at compile time. Note that not all PJRT [`Plugin`]s or [`LoadedExecutable`]s support overriding
    ///     the execution device.
    ///   - `custom_options`: Per-execution runtime options. PJRT copies these values if it retains them after the call.
    ///     The [`EXECUTION_CONTEXT_OPTION`] marker opts into FFI user data lookup and requires a supplied `context`.
    ///
    /// If native submission succeeds but a later step of this function fails or unwinds, this function waits for every
    /// participating device to complete before returning, so borrowed resources are never released early. Use
    /// [`Self::submit`] when the caller must distinguish rejection from an error converting an accepted launch's
    /// outputs, for example to decide whether an input may have been donated.
    #[allow(clippy::too_many_arguments)]
    pub fn execute<'l>(
        &self,
        inputs: Vec<ExecutionDeviceInputs<'c, 'l>>,
        hlo_output_callbacks: Vec<HloOutputCallback>,
        launch_id: usize,
        context: Option<ExecutionContext>,
        call_location: Option<&str>,
        incarnation_ids: Option<HashMap<usize, usize>>,
        device: Option<&Device<'c>>,
        custom_options: &[NamedValue],
    ) -> Result<Execution<Vec<ExecutionDeviceOutputs<'c>>>, Error> {
        let execution = self.submit(
            inputs,
            hlo_output_callbacks,
            launch_id,
            context,
            call_location,
            incarnation_ids,
            device,
            custom_options,
        )?;
        let (outputs, fence) = execution.into_parts();
        Ok(Execution::new(outputs?, fence))
    }

    /// Submits an execution with the same arguments and ownership rules as [`Self::execute`]. A successful submission
    /// always returns an [`Execution`] with the fence of the whole launch. Its output is a [`Result`] so a caller can
    /// account for donated inputs and effects even when PJRT returned invalid output handles.
    ///
    /// # Errors
    ///
    /// The outer result reports validation or submission failure. The inner result reports an error converting the
    /// output handles after native submission. In that case cleanup waits for all devices before returning, and the
    /// fence still reports any execution error independently of the conversion error.
    #[allow(clippy::too_many_arguments)]
    pub fn submit<'l>(
        &self,
        inputs: Vec<ExecutionDeviceInputs<'c, 'l>>,
        hlo_output_callbacks: Vec<HloOutputCallback>,
        launch_id: usize,
        context: Option<ExecutionContext>,
        call_location: Option<&str>,
        incarnation_ids: Option<HashMap<usize, usize>>,
        device: Option<&Device<'c>>,
        custom_options: &[NamedValue],
    ) -> Result<Execution<Result<Vec<ExecutionDeviceOutputs<'c>>, Error>>, Error> {
        use ffi::PJRT_LoadedExecutable_Execute_Args;

        if context.is_none() && custom_options.iter().any(|option| option.name == EXECUTION_CONTEXT_OPTION) {
            return Err(Error::invalid_argument(format!(
                "the `{EXECUTION_CONTEXT_OPTION}` execute option requires an execution context",
            )));
        }

        let mut inputs = inputs;
        let (addressable_device_count, output_count) = match self.execution_counts.get() {
            Some(counts) => *counts,
            None => {
                let counts = (self.addressable_devices()?.len(), self.executable()?.output_count()?);
                *self.execution_counts.get_or_init(|| counts)
            }
        };
        let device_count = if device.is_some() { 1 } else { addressable_device_count };
        let input_count = inputs.first().map(|inputs| inputs.inputs.len()).unwrap_or(0);
        let first_device_inputs = inputs.first().map(|inputs| inputs.inputs).unwrap_or_default();
        let send_callback_count = inputs.first().map(|inputs| inputs.send_callbacks.len()).unwrap_or(0);
        let receive_callback_count = inputs.first().map(|inputs| inputs.receive_callbacks.len()).unwrap_or(0);

        if inputs.len() != device_count {
            return Err(Error::invalid_argument(format!(
                "expected inputs for {device_count} device(s) but got inputs for {} device(s)",
                inputs.len(),
            )));
        }

        for (device_index, device_inputs) in inputs.iter().enumerate() {
            if device_inputs.inputs.len() != input_count {
                return Err(Error::invalid_argument(format!(
                    "expected {input_count} input(s) for each device but got {} for device {device_index}",
                    device_inputs.inputs.len(),
                )));
            }

            for (input_index, input) in device_inputs.inputs.iter().enumerate() {
                if input.donatable != first_device_inputs[input_index].donatable {
                    return Err(Error::invalid_argument(format!(
                        "input {input_index} is not marked consistently across all devices \
                            as donatable or non-donatable",
                    )));
                }
            }

            if device_inputs.send_callbacks.len() != send_callback_count {
                return Err(Error::invalid_argument(format!(
                    "expected {send_callback_count} send callback(s) for each device \
                        but got {} for device {device_index}",
                    device_inputs.send_callbacks.len(),
                )));
            }

            if device_inputs.receive_callbacks.len() != receive_callback_count {
                return Err(Error::invalid_argument(format!(
                    "expected {receive_callback_count} receive callback(s) for each device \
                        but got {} for device {device_index}",
                    device_inputs.receive_callbacks.len(),
                )));
            }
        }

        // We need to handle memory related to send and receive callbacks _very_ carefully here. Specifically,
        // `SendCallback::to_c_api` returns a data structure which contains a pointer that was allocated by using
        // `Box::into_raw`. We shall pass those pointers to the C API `PJRT_LoadedExecutable_Execute` function later on,
        // but we need to make sure that we free the underlying memory _after_ the execution completes and also in the
        // case when something goes wrong. For that reason, we take ownership of these pointers using `Box::from_raw`
        // in `owned_send_callbacks`. This will ensure that if anything goes wrong later on in this function, the
        // underlying memory will be freed. Furthermore, after the call to `PJRT_LoadedExecutable_Execute` and assuming
        // that everything went well, the whole-execution fence retains them until every device completes.

        // Executions without send or receive callbacks (the common case) skip building these per-device containers.
        let mut send_callback_infos = if send_callback_count == 0 {
            Vec::new()
        } else {
            unsafe {
                inputs
                    .iter_mut()
                    .map(|i| i.send_callbacks.drain(..).map(|c| c.to_c_api()).collect::<Vec<_>>())
                    .collect::<Vec<_>>()
            }
        };
        let mut send_callback_ptrs = send_callback_infos.iter_mut().map(|c| c.as_mut_ptr()).collect::<Vec<_>>();
        let send_callbacks = send_callback_infos
            .iter()
            .map(|c| c.iter().map(|c| unsafe { Box::from_raw(c.user_arg as *mut SendCallback) }).collect::<Vec<_>>())
            .collect::<Vec<_>>();

        // We handle receive callbacks in exactly the same way as send callbacks.
        let mut receive_callback_infos = if receive_callback_count == 0 {
            Vec::new()
        } else {
            inputs
                .iter_mut()
                .map(|i| i.receive_callbacks.drain(..).map(|c| unsafe { c.to_c_api() }).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let mut receive_callback_ptrs = receive_callback_infos.iter_mut().map(|c| c.as_mut_ptr()).collect::<Vec<_>>();
        let receive_callbacks = receive_callback_infos
            .iter()
            .map(|c| c.iter().map(|c| unsafe { Box::from_raw(c.user_arg as *mut ReceiveCallback) }).collect::<Vec<_>>())
            .collect::<Vec<_>>();

        // We handle HLO output callbacks in the same way as send and receive callbacks, except that they are flat
        // (i.e., not per-device) and so their owned state must be freed only after execution completes on _all_
        // participating devices. The whole-execution fence retains this shared state through that transition.
        let hlo_output_callback_count = hlo_output_callbacks.len();
        let mut hlo_output_callback_infos =
            hlo_output_callbacks.into_iter().map(|c| unsafe { c.to_c_api() }).collect::<Vec<_>>();
        let hlo_output_callbacks = hlo_output_callback_infos
            .iter()
            .map(|c| unsafe { Box::from_raw(c.user_arg as *mut HloOutputCallback) })
            .collect::<Vec<_>>();

        let non_donatable_input_indices = first_device_inputs
            .iter()
            .enumerate()
            .filter_map(|(index, input)| if input.donatable { None } else { Some(index as i64) })
            .collect::<Vec<_>>();

        let call_location = call_location
            .map(std::ffi::CString::new)
            .transpose()
            .map_err(|error| Error::invalid_argument(error.to_string()))?;

        let incarnation_count = incarnation_ids.as_ref().map(|ids| ids.len()).unwrap_or(0);
        let mut task_ids = Vec::with_capacity(incarnation_count);
        let mut incarnation_ids_list = Vec::with_capacity(incarnation_count);
        incarnation_ids.iter().for_each(|ids| {
            ids.iter().for_each(|(task_id, incarnation_id)| {
                task_ids.push(*task_id as std::ffi::c_int);
                incarnation_ids_list.push(*incarnation_id as i64);
            });
        });

        // PJRT copies these values before returning, so the borrowed named values and this array outlive
        // the native call.
        let custom_options = custom_options.iter().map(|option| unsafe { option.to_c_api() }).collect::<Vec<_>>();
        let mut options = ffi::PJRT_ExecuteOptions::new(
            send_callback_ptrs.as_mut_ptr(),
            receive_callback_ptrs.as_mut_ptr(),
            send_callback_count,
            receive_callback_count,
            launch_id as i32,
            non_donatable_input_indices.as_ptr(),
            non_donatable_input_indices.len(),
            context.as_ref().map(|context| unsafe { context.to_c_api() }).unwrap_or(std::ptr::null_mut()),
            call_location.as_ref().map(|location| location.as_ptr()).unwrap_or(std::ptr::null()),
            task_ids.len(),
            task_ids.as_mut_ptr(),
            incarnation_ids_list.as_mut_ptr(),
            // TODO(eaplatanios): Add support for multi-slice configurations along with the relevant PJRT extension.
            std::ptr::null(),
            hlo_output_callback_infos.as_mut_ptr(),
            hlo_output_callback_count,
            custom_options.as_ptr(),
            custom_options.len(),
        );

        // We prepare the input buffer handles array. This is an array of `Buffer` handle arrays where the outer
        // dimension corresponds to devices and the inner dimension corresponds to program inputs. The handles of
        // all devices share one flat allocation.
        let input_handles = inputs
            .iter()
            .flat_map(|inputs| inputs.inputs.iter().map(|input| unsafe { input.buffer.to_c_api() }))
            .collect::<Vec<_>>();
        let input_pointers = (0..device_count)
            .map(|device_index| unsafe { input_handles.as_ptr().add(device_index * input_count) })
            .collect::<Vec<_>>();

        // We pre-allocate the backing arrays for the output `Buffer` and `Event` handles. The output buffer handles
        // array is an array of `Buffer` handles arrays where the outer dimension corresponds to devices and the inner
        // dimension corresponds to program outputs. The `Event` handles array contains an `Event` for each `Device`,
        // which can be used to track when the computation for this program is completed on each `Device`.
        let mut output_buffers: Vec<*mut crate::buffers::ffi::PJRT_Buffer> =
            vec![std::ptr::null_mut(); device_count * output_count];
        let output_buffer_pointers = (0..device_count)
            .map(|device_index| unsafe { output_buffers.as_mut_ptr().add(device_index * output_count) })
            .collect::<Vec<_>>();
        let mut done_events: Vec<*mut crate::events::ffi::PJRT_Event> = vec![std::ptr::null_mut(); device_count];

        // Own all native launch data before handoff. `Vec` moves preserve the callback/output allocations whose
        // pointers are already present in the native argument structures.
        let has_keepalive = context.is_some()
            || !send_callbacks.is_empty()
            || !receive_callbacks.is_empty()
            || !hlo_output_callbacks.is_empty();
        if has_keepalive {
            let native_api = unsafe { self.api().to_c_api() };
            let native_api_size = unsafe { (*native_api).struct_size };
            let has_on_ready = native_api_size
                >= std::mem::offset_of!(crate::ffi::PJRT_Api, PJRT_Event_OnReady)
                    + size_of::<Option<crate::events::ffi::PJRT_Event_OnReady>>()
                && unsafe { (*native_api).PJRT_Event_OnReady.is_some() };
            let has_await = native_api_size
                >= std::mem::offset_of!(crate::ffi::PJRT_Api, PJRT_Event_Await)
                    + size_of::<Option<crate::events::ffi::PJRT_Event_Await>>()
                && unsafe { (*native_api).PJRT_Event_Await.is_some() };
            if !has_on_ready && !has_await {
                return Err(Error::missing_function("PJRT_Event_Await", self.api().version()));
            }
        }
        let mut submission = ExecutionSubmission {
            api: self.api(),
            client: self.client,
            outputs: output_buffers,
            fence: None,
            submitted: false,
            keepalive: has_keepalive.then(|| {
                Box::new(ExecutionKeepalive {
                    context: context.map(|context| FrozenExecutionContext { context }),
                    send_callbacks,
                    receive_callbacks,
                    hlo_output_callbacks,
                }) as Box<dyn Send>
            }),
        };

        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_LoadedExecutable_Execute,
            {
                executable = self.to_c_api(),
                options = &mut options as *mut _,
                argument_lists = input_pointers.as_ptr(),
                num_devices = device_count,
                num_args = input_count,
                output_lists = output_buffer_pointers.as_ptr(),
                device_complete_events = done_events.as_mut_ptr(),
                execute_device = device.map(|device| device.to_c_api()).unwrap_or(std::ptr::null_mut()),
            },
        )?;

        submission.submitted = true;

        // Establish completion for every device before performing fallible output conversion.
        let mut completion_events = Vec::with_capacity(device_count);
        for handle in done_events {
            // Native success must provide one event per participating device. If a plugin violates that contract,
            // the submission guard cannot establish completion and deliberately retains the calling stack.
            completion_events.push(unsafe { Event::from_c_api(handle, self.api(), ()) }?);
        }
        let fence = ExecutionFence::with_keepalive(completion_events, submission.keepalive.take());
        submission.fence = Some(fence.clone());

        let mut execution_outputs = Vec::with_capacity(device_count);
        for device_index in 0..device_count {
            let mut outputs = Vec::with_capacity(output_count);
            for output_index in 0..output_count {
                let slot = device_index * output_count + output_index;
                let buffer = match unsafe { Buffer::from_c_api(submission.outputs[slot], self.api(), self.client) } {
                    Ok(buffer) => buffer,
                    Err(error) => {
                        // The submission guard still drains the launch and releases any remaining handles.
                        return Ok(Execution::new(Err(error), fence));
                    }
                };
                submission.outputs[slot] = std::ptr::null_mut();
                outputs.push(buffer);
            }
            execution_outputs.push(ExecutionDeviceOutputs { outputs });
        }

        submission.fence = None;
        submission.submitted = false;

        // All output handles and launch owners have transferred to their asynchronous owners.
        submission.outputs.clear();

        Ok(Execution::new(Ok(execution_outputs), fence))
    }

    /// Returns `true` if and only if this [`LoadedExecutable`] has been deleted using [`LoadedExecutable::delete`].
    ///
    /// Note that the reference PJRT plugin implementations of this query are currently unreliable. The `StreamExecutor`
    /// GPU implementation reports inverted results (i.e., fresh executables report `true` and deleted executables
    /// report `false` because their `IsDeleted` returns `executable_ != nullptr`), and the CPU implementation always
    /// reports `false` because its `Delete` is a no-op and its `IsDeleted` is hardcoded to `false`.
    pub fn is_deleted(&self) -> Result<bool, Error> {
        use ffi::PJRT_LoadedExecutable_IsDeleted_Args;
        invoke_pjrt_api_error_fn!(self.api(), PJRT_LoadedExecutable_IsDeleted, { executable = self.to_c_api() }, {
            is_deleted
        })
    }

    /// Drops this [`LoadedExecutable`]'s reference to its associated internal runtime object and resources without
    /// dropping this [`LoadedExecutable`] instance itself. After this function is called, this executable should only
    /// be used as a placeholder. The underlying internal runtime object will be freed after the last execution
    /// completes.
    ///
    /// # Safety
    ///
    /// This function is marked as unsafe because it results in eagerly dropping this [`LoadedExecutable`]'s reference
    /// to its associated internal runtime object before the [`LoadedExecutable`] instance is dropped, making it unsafe
    /// to use. Only [`LoadedExecutable::is_deleted`] is considered safe to call on this [`LoadedExecutable`] after this
    /// function has been called.
    pub unsafe fn delete(&self) -> Result<(), Error> {
        use ffi::PJRT_LoadedExecutable_Delete_Args;
        invoke_pjrt_api_error_fn!(self.api(), PJRT_LoadedExecutable_Delete, { executable = self.to_c_api() })
    }
}

// PJRT loaded executables are designed to be shared across threads. The plugin is responsible for making the underlying
// `PJRT_LoadedExecutable` thread-safe. Multiple threads can invoke `Execute` on the same loaded executable concurrently
// per the PJRT API contract (compiled artifacts are immutable).
unsafe impl Send for LoadedExecutable<'_> {}
unsafe impl Sync for LoadedExecutable<'_> {}

impl Drop for LoadedExecutable<'_> {
    fn drop(&mut self) {
        use ffi::PJRT_LoadedExecutable_Destroy_Args;
        invoke_pjrt_api_error_fn!(self.api(), PJRT_LoadedExecutable_Destroy, { event = self.to_c_api() })
            .expect("failed to destroy PJRT loaded executable");
    }
}

/// Represents a [`Buffer`] that is used as input in a [`LoadedExecutable::execute`] invocation.
pub struct ExecutionInput<'o> {
    /// Reference-counted [`Buffer`] to use as the input value. [`ExecutionInput`] holds an [`Arc<Buffer>`] rather
    /// than an owned [`Buffer`] so that callers can share a single PJRT handle across multiple concurrent executions
    /// and across long-lived array containers, without a per-execute PJRT-level copy.
    pub buffer: Arc<Buffer<'o>>,

    /// Boolean flag indicating whether `buffer` should be treated as _donatable_, meaning that the runtime would be
    /// allowed to reuse the [`Buffer`]'s storage for output values and force treating the `buffer` as invalid after
    /// the execution completes. Note that, when executing on multiple [`Device`]s, this flag must be set to the same
    /// value for all corresponding [`ExecutionInput`]s on its [`Device`] (i.e., inputs at the same position).
    ///
    /// Donation is only meaningful when the caller holds the unique [`Arc`] clone for `buffer`; otherwise, other clones
    /// would observe an invalidated PJRT handle after execution completes.
    ///
    /// # Copy Protection
    ///
    /// Note that is a program input was declared as an alias paired with an output (i.e., this would correspond to
    /// a _donatable_ input) but that input has `donatable` set to `false` then _copy-protection_ kicks in. An extra
    /// output buffer will be allocated, and the contents of the input buffer that was meant to be aliased will be
    /// copied into that output buffer. This is so that the program can execute as if that output buffer was donated
    /// at runtime.
    ///
    /// For more information on buffer donation and aliasing, refer to
    /// [the official XLA documentation](https://openxla.org/xla/aliasing).
    pub donatable: bool,
}

impl<'o> From<Buffer<'o>> for ExecutionInput<'o> {
    fn from(buffer: Buffer<'o>) -> Self {
        Self { buffer: Arc::new(buffer), donatable: false }
    }
}

impl<'o> From<Arc<Buffer<'o>>> for ExecutionInput<'o> {
    fn from(buffer: Arc<Buffer<'o>>) -> Self {
        Self { buffer, donatable: false }
    }
}

/// Represents the input [`Buffer`]s on a single [`Device`] in a call to [`LoadedExecutable::execute`], paired with
/// information on whether they should be treated as _donatable_ or not, as well as with [`SendCallback`]s and
/// [`ReceiveCallback`]s to be used for that execution on that [`Device`].
#[derive(Default)]
pub struct ExecutionDeviceInputs<'o, 'l> {
    /// Slice that contains the [`ExecutionInput`] that corresponds to each input of the [`LoadedExecutable`] that is
    /// being executed. The length of this slice must match the number of inputs of the corresponding executable.
    pub inputs: &'l [ExecutionInput<'o>],

    /// [`SendCallback`]s to use for _send_ operations that involve the host. There must be one [`SendCallback`] per
    /// `stablehlo.send` operation in the corresponding [`LoadedExecutable`]. The order of the callbacks in this [`Vec`]
    /// does not matter because [`SendCallback::channel_id`] is used to match callbacks to their corresponding
    /// `stablehlo.send` operations.
    pub send_callbacks: Vec<SendCallback>,

    /// [`ReceiveCallback`]s to use for _receive_ operations that involve the host. There must be one
    /// [`ReceiveCallback`] per `stablehlo.recv` operation in the corresponding [`LoadedExecutable`]. The order of the
    /// callbacks in this [`Vec`] does not matter because [`ReceiveCallback::channel_id`] is used to match callbacks
    /// to their corresponding `stablehlo.recv` operations.
    pub receive_callbacks: Vec<ReceiveCallback>,
}

impl<'o, 'l> From<&'l [ExecutionInput<'o>]> for ExecutionDeviceInputs<'o, 'l> {
    fn from(inputs: &'l [ExecutionInput<'o>]) -> Self {
        Self { inputs, ..Default::default() }
    }
}

/// Represents the output [`Buffer`]s on a single [`Device`] of a call to [`LoadedExecutable::execute`]. Whole-launch
/// completion (including work with no corresponding output buffer, such as effects) is tracked by the
/// [`ExecutionFence`] of the [`Execution`] returned by [`LoadedExecutable::execute`], which joins the per-device
/// completion events of the launch.
pub struct ExecutionDeviceOutputs<'o> {
    /// [`Vec`] that contains the output [`Buffer`] that corresponds to each output of the [`LoadedExecutable`]
    /// that was executed.
    pub outputs: Vec<Buffer<'o>>,
}

/// Native launch owners released before the joined completion result becomes observable. The fields are only retained
/// for their destructors, which run in declaration order. Each callback is boxed because the native launch arguments
/// hold its `user_arg` pointer into that box's allocation. Storing the callbacks inline in their vectors would move
/// them and leave those pointers dangling.
#[allow(dead_code)]
struct ExecutionKeepalive {
    /// Optional invocation context, whose userdata pointees are retained by the caller.
    context: Option<FrozenExecutionContext>,

    /// Send callbacks submitted across all participating devices.
    #[allow(clippy::vec_box)]
    send_callbacks: Vec<Vec<Box<SendCallback>>>,

    /// Receive callbacks submitted across all participating devices.
    #[allow(clippy::vec_box)]
    receive_callbacks: Vec<Vec<Box<ReceiveCallback>>>,

    /// HLO callbacks shared by all replicas and partitions.
    #[allow(clippy::vec_box)]
    hlo_output_callbacks: Vec<Box<HloOutputCallback>>,
}

/// Synchronous cleanup on a fallible path after native submission, before ownership reaches the public result.
struct ExecutionSubmission {
    /// API used to release output handles not yet converted into Rust owners.
    api: Api,

    /// Client owning the submitted output handles.
    client: *mut crate::clients::ffi::PJRT_Client,

    /// Unclaimed output handles, with null entries for handles already transferred to buffers.
    outputs: Vec<*mut crate::buffers::ffi::PJRT_Buffer>,

    /// Whole-launch completion, established before output conversion.
    fence: Option<ExecutionFence>,

    /// Whether native submission succeeded but asynchronous ownership has not been transferred completely.
    submitted: bool,

    /// Context and callback allocations owned before the native handoff.
    keepalive: Option<Box<dyn Send>>,
}

impl Drop for ExecutionSubmission {
    fn drop(&mut self) {
        if self.submitted {
            if let Some(fence) = &self.fence {
                // Both success and asynchronous failure are terminal only after every device has completed.
                match fence.block_until_ready() {
                    Ok(()) | Err(_) => {}
                }
            } else {
                // A successful native call without valid completion events violates the PJRT contract. Returning
                // would release caller-owned userdata without knowing whether native work still borrows it.
                loop {
                    std::thread::park();
                }
            }
        }
        for handle in self.outputs.drain(..).filter(|handle| !handle.is_null()) {
            // The launch has completed, and only non-null, unclaimed handles remain in this collection.
            drop(unsafe { Buffer::from_c_api(handle, self.api, self.client) }.unwrap());
        }
    }
}

/// Frozen execute context moved into whole-launch ownership after all userdata mutation has finished.
/// The PJRT execute contract permits runtime threads to read the supplied context; exclusive ownership moves its
/// eventual destruction to the last-completing device thread. The mutable preparation wrapper remains non-[`Sync`].
#[allow(dead_code)]
struct FrozenExecutionContext {
    /// Unique native context owner, retained without exposing mutable preparation access.
    context: ExecutionContext,
}

// The native context is frozen before this wrapper is constructed and has exactly one Rust destruction owner.
// PJRT APIs and execution callbacks are thread-safe, and plugin code remains loaded through the plugin manager.
unsafe impl Send for FrozenExecutionContext {}

/// Callback invoked once with an [`ExecutionFence`]'s terminal result.
type ExecutionFenceCallback = Box<dyn FnOnce(Result<(), Error>) + Send + 'static>;

/// Mutable state for the dependencies of an [`ExecutionFence`].
struct ExecutionFenceCompletion {
    /// Number of dependencies that have yet to report their terminal result.
    remaining: usize,

    /// First observed asynchronous execution or callback-registration failure.
    error: Option<Error>,

    /// Consumers awaiting asynchronous notification.
    callbacks: Vec<ExecutionFenceCallback>,
}

/// Shared storage underlying an [`ExecutionFence`].
struct ExecutionFenceState {
    /// Native context and callback owners destroyed before terminal readiness is published.
    keepalive: Mutex<Option<Box<dyn Send>>>,

    /// Events retained for the complete lifetime of their native callback registrations.
    events: Mutex<Vec<Event<()>>>,

    /// Dependency accounting and callbacks waiting for publication.
    completion: Mutex<ExecutionFenceCompletion>,

    /// Immutable result shared by polling and blocking waiters, published after native cleanup.
    result: OnceLock<Result<(), Error>>,
}

impl ExecutionFenceState {
    /// Creates shared completion state for `remaining` dependencies.
    fn new(remaining: usize, keepalive: Option<Box<dyn Send>>) -> Self {
        // Empty joins and completed launches return a fence without shared state.
        debug_assert!(remaining > 0);
        Self {
            keepalive: Mutex::new(keepalive),
            events: Mutex::new(Vec::new()),
            completion: Mutex::new(ExecutionFenceCompletion { remaining, error: None, callbacks: Vec::new() }),
            result: OnceLock::new(),
        }
    }

    /// Locks the recorded completion state even if the mutex was poisoned. Native cleanup and callbacks run outside
    /// this lock, and callers still use the result published by [`Self::record`] after cleanup finishes.
    fn lock_completion(&self) -> MutexGuard<'_, ExecutionFenceCompletion> {
        self.completion.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Records one dependency's result and invokes terminal callbacks after releasing the state lock.
    fn record(&self, error: Option<Error>) {
        let result = {
            let mut completion = self.lock_completion();
            if completion.remaining == 0 {
                return;
            }
            if completion.error.is_none() {
                completion.error = error;
            }
            completion.remaining -= 1;
            (completion.remaining == 0).then(|| completion.error.take().map_or(Ok(()), Err))
        };
        if let Some(result) = result {
            // The owner locks protect ownership transfers. Recover their contents so cleanup can finish after poison.
            // Native context destruction can inspect userdata. It must finish while callers still see this fence
            // as pending and therefore retain every borrowed userdata allocation.
            let keepalive = self.keepalive.lock().unwrap_or_else(PoisonError::into_inner).take();
            drop(keepalive);

            // Native callbacks retain this state so registered completion consumers survive after every public fence
            // handle is dropped. Releasing the retained events breaks the temporary `state -> event -> callback ->
            // state` cycle. A fence whose events never complete retains that cycle deliberately, like a bare pending
            // event (refer to the ownership-cycle explanation on `EventState::waker`).
            //
            // For native events, this transition can run inside the final `PJRT_Event_OnReady` callback. The upstream
            // `ConvertCEventToCppFuture` bridge likewise calls `PJRT_Event_Destroy` as its callback's final action
            // (refer to `pjrt_c_api_helpers.cc`). Destruction runs outside locks.
            let events = std::mem::take(&mut *self.events.lock().unwrap_or_else(PoisonError::into_inner));
            drop(events);

            // Only the last dependency publishes. Serialize publication with callback registration so a racing
            // callback is either queued here or observes the terminal result and runs inline.
            let (result, callbacks) = {
                let mut completion = self.lock_completion();
                let result = self.result.get_or_init(|| result);
                (result, std::mem::take(&mut completion.callbacks))
            };

            for callback in callbacks {
                // Catch each panic before it can skip later callbacks or reach PJRT's native callback boundary.
                if let Err(payload) = catch_unwind(AssertUnwindSafe(|| callback(result.clone())))
                    && let Err(drop_panic) = catch_unwind(AssertUnwindSafe(|| drop(payload)))
                    && !drop_panic.is::<&'static str>()
                    && !drop_panic.is::<String>()
                {
                    // Ordinary panic messages drop safely. A custom payload could start another unwind, so forget it.
                    std::mem::forget(drop_panic);
                }
            }
        }
    }
}

/// Shared completion state for asynchronous PJRT work. A fence can observe the events of one launch across all
/// participating devices or join fences for several launches and transfers. PJRT execution is enqueued before this
/// value is constructed. Creation is asynchronous when native callback registration
/// succeeds while registration failure waits for the affected event before publishing its terminal error. Cloning never
/// waits. Native event callbacks join device completion into one immutable terminal result shared by blocking waiters,
/// readiness queries, and callbacks registered through [`Self::on_ready`]. Call [`Self::block_until_ready`] only
/// at an explicit host synchronization boundary. This fence plays the role that [`tsl::JoinFutures`](
/// https://github.com/openxla/xla/blob/main/xla/tsl/concurrency/future.h) plays for JAX. XLA joins the per-device
/// completion futures returned by [`PjRtLoadedExecutable::Execute`](
/// https://github.com/openxla/xla/blob/main/xla/pjrt/pjrt_client.h) into a single all-of/first-error future that is
/// then shared by every output array of the launch. XLA futures are multi-consumer values backed by shared state;
/// this fence recreates that shared observation over PJRT C API events.
///
/// Note that, executions whose events have all completed successfully by the time the fence is created (as small CPU
/// programs typically have once [`LoadedExecutable::execute`] returns) need no shared state at all. Such fences are
/// trivially ready, allocate nothing, and register no native callbacks.
#[derive(Clone)]
pub struct ExecutionFence {
    /// Shared per-execution events and joined completion state, or [`None`] for an execution that had already
    /// completed successfully when this fence was created.
    state: Option<Arc<ExecutionFenceState>>,
}

impl ExecutionFence {
    /// Creates a new [`ExecutionFence`] from the provided per-device completion [`Event`]s. Callback registration
    /// failures wait for native completion before publishing an error. A plugin missing both native completion
    /// functions leaves the fence pending because device completion cannot be established safely.
    #[inline]
    pub fn new(events: Vec<Event<()>>) -> Self {
        Self::with_keepalive(events, None)
    }

    /// Returns a fence that completes when every input fence completes and reports the first error it observes.
    /// This function registers callbacks without waiting for pending work.
    pub fn join<F: IntoIterator<Item = Self>>(fences: F) -> Self {
        let mut fences = fences.into_iter().filter(|fence| fence.state.is_some()).collect::<Vec<_>>();
        if fences.len() <= 1 {
            return fences.pop().unwrap_or(Self { state: None });
        }
        let state = Arc::new(ExecutionFenceState::new(fences.len(), None));
        for fence in fences {
            let state = Arc::clone(&state);
            fence.on_ready(move |result| state.record(result.err()));
        }
        Self { state: Some(state) }
    }

    /// Joins native completion while retaining launch owners through the terminal transition.
    fn with_keepalive(events: Vec<Event<()>>, keepalive: Option<Box<dyn Send>>) -> Self {
        if events.iter().all(|event| event.ready().unwrap_or(false) && event.ready_error().is_none()) {
            drop(keepalive);
            return Self { state: None };
        }

        let state = Arc::new(ExecutionFenceState::new(events.len(), keepalive));
        let mut retained_events = Vec::with_capacity(events.len());
        for event in events {
            let callback_state = Arc::clone(&state);
            if let Err(error) = event.on_ready(move |error| callback_state.record(error)) {
                // Registration failure is not device completion. Only a dispatched native await establishes readiness.
                // Dropping its unit-payload event does not complete this fence. Execution owners still retain their
                // resources while the fence is pending.
                match event.r#await() {
                    Err(Error::MissingFunction { function_name: "PJRT_Event_Await", .. }) => {
                        // No observer can establish completion. Pin owned launch data rather than freeing pointers
                        // that a non-conforming plugin may still borrow after all public fence handles disappear.
                        if state.keepalive.lock().unwrap_or_else(PoisonError::into_inner).is_some() {
                            std::mem::forget(Arc::clone(&state));
                        }
                        continue;
                    }
                    Err(error) => state.record(Some(error)),
                    Ok(()) => state.record(Some(error)),
                }
            } else {
                retained_events.push(event);
            }
        }

        *state.events.lock().unwrap_or_else(PoisonError::into_inner) = retained_events;

        // If every event completed while its callback was still being registered, the terminal transition has already
        // run against an empty retention vector, and no later `record` call will release the events that were just
        // installed. Releasing them here, on the constructing thread, keeps the ownership cycle bounded in that race
        // as well: a concurrent terminal `record` and this cleanup take from the same vector, so the events are dropped
        // exactly once.
        if state.lock_completion().remaining == 0 {
            let events = std::mem::take(&mut *state.events.lock().unwrap_or_else(PoisonError::into_inner));
            drop(events);
        }

        Self { state: Some(state) }
    }

    /// Returns `Ok(false)` while any dependency or native cleanup is pending, then `Ok(true)` on success or the
    /// first observed error. Polling reads the same immutable result as [`Self::block_until_ready`] without taking
    /// the callback registration lock.
    #[inline]
    pub fn is_ready(&self) -> Result<bool, Error> {
        let Some(state) = &self.state else {
            return Ok(true);
        };

        state.result.get().map_or(Ok(false), |result| result.clone().map(|_| true))
    }

    /// Blocks until every dependency completes and returns the first observed error, if any.
    pub fn block_until_ready(&self) -> Result<(), Error> {
        let Some(state) = &self.state else {
            return Ok(());
        };

        state.result.wait().clone()
    }

    /// Waits asynchronously until every dependency completes and returns the first observed error, if any. A
    /// pending fence suspends the task and wakes it from the thread that completes the last dependency (refer to
    /// [`Self::on_ready`]). A fence can stay pending while another process is preparing to receive a transfer.
    pub async fn ready(&self) -> Result<(), Error> {
        // Allocate a shared waker only if the first poll needs to suspend the task.
        let mut registered = None::<Arc<Mutex<Option<Waker>>>>;
        poll_fn(|context| match self.is_ready() {
            Ok(true) => Poll::Ready(Ok(())),
            Err(error) => Poll::Ready(Err(error)),
            Ok(false) => {
                let task_waker = context.waker().clone();
                if let Some(waker) = &registered {
                    let previous = waker.lock().unwrap_or_else(PoisonError::into_inner).replace(task_waker);
                    if previous.is_none() {
                        // Completion took the old waker after the poll. It has already published the result,
                        // so return it immediately in case the old waker targets a different task.
                        return Poll::Ready(self.block_until_ready());
                    }

                    // A waker's destructor can run executor code. Drop it after releasing the slot mutex.
                    drop(previous);
                } else {
                    let waker = Arc::new(Mutex::new(Some(task_waker)));
                    registered = Some(Arc::clone(&waker));

                    // A fence that completed since the readiness check runs this callback inline, which wakes the
                    // task so that it is polled again and observes the terminal result.
                    self.on_ready(move |_| {
                        // Take the stored waker before invoking executor code outside the mutex.
                        let task_waker = waker.lock().unwrap_or_else(PoisonError::into_inner).take();
                        if let Some(task_waker) = task_waker {
                            task_waker.wake();
                        }
                    });
                }

                Poll::Pending
            }
        })
        .await
    }

    /// Registers `callback` to run exactly once with this fence's terminal result. If the fence is already terminal,
    /// the callback runs inline on the calling thread before this function returns. Otherwise, it runs on whichever
    /// thread completes the last participating event. Registered callbacks are retained by the shared fence state,
    /// which the native event callbacks themselves keep alive, so delivery survives dropping every public
    /// [`ExecutionFence`] handle. The callback must therefore own its captured state for the full asynchronous
    /// lifetime and be safe to send between threads.
    ///
    /// During fence completion, each queued callback's unwinding panic is caught so the remaining callbacks can
    /// run. Panics from callbacks invoked inline by this function propagate to the caller.
    pub fn on_ready(&self, callback: impl FnOnce(Result<(), Error>) + Send + 'static) {
        let Some(state) = &self.state else {
            return callback(Ok(()));
        };

        let result = if let Some(result) = state.result.get() {
            result
        } else {
            // Recheck under the lock in case the last dependency published while we were acquiring it.
            let mut completion = state.lock_completion();
            let Some(result) = state.result.get() else {
                completion.callbacks.push(Box::new(callback));
                return;
            };
            result
        };

        callback(result.clone());
    }
}

/// Output of an asynchronously enqueued PJRT execution together with its whole-execution completion fence,
/// as returned by [`LoadedExecutable::execute`].
pub struct Execution<Output> {
    /// Output of the execution, which may still be pending (i.e., its underlying buffers may not be ready yet).
    output: Output,

    /// Whole-execution completion [`ExecutionFence`] shared by all consumers of this execution's outputs.
    fence: ExecutionFence,
}

impl<Output> Execution<Output> {
    /// Creates a new [`Execution`].
    #[inline]
    pub fn new(output: Output, fence: ExecutionFence) -> Self {
        Self { output, fence }
    }

    /// Returns the output of this [`Execution`] without waiting for it to complete. The returned output may still be
    /// pending (i.e., its underlying buffers may not be ready yet), but it is immediately usable (e.g., it can be
    /// fed into further executions, which the PJRT runtime will order after this execution on the devices).
    #[inline]
    pub fn output(&self) -> &Output {
        &self.output
    }

    /// Returns the whole-execution completion [`ExecutionFence`] of this [`Execution`].
    #[inline]
    pub fn fence(&self) -> &ExecutionFence {
        &self.fence
    }

    /// Consumes this [`Execution`] and returns its possibly still pending output without waiting.
    #[inline]
    pub fn into_output(self) -> Output {
        self.output
    }

    /// Consumes this [`Execution`] and returns its possibly still pending output and whole-execution fence
    /// without waiting.
    #[inline]
    pub fn into_parts(self) -> (Output, ExecutionFence) {
        (self.output, self.fence)
    }

    /// Blocks until this entire [`Execution`] completes, returning its output or the first execution error.
    pub fn block_until_ready(self) -> Result<Output, Error> {
        self.fence.block_until_ready()?;
        Ok(self.output)
    }
}

/// Callback function that is invoked from the runtime when executing _send_ operations in [`Program`]s. The channel ID
/// used in the [`Program`] _send_ operation must match [`SendCallback::channel_id`] for the callback. Note that there
/// is no guarantee that [`SendCallback`]s will be invoked in the same order as their corresponding _send_ operations in
/// the [`Program`].
///
/// [`SendCallback`]s are used to send data from the PJRT runtime to the host while executing programs. In some ways,
/// they are the opposite of [`ReceiveCallback`]s that are used to receive data in the PJRT runtime from the host while
/// executing programs.
///
/// # Safety
///
/// Certain PJRT implementations might **not** signal [`Error`]s returned by this callback to the execution, and the
/// execution will run to completion with _undefined_ data returned by the callback in that case. If there is any
/// potential control flow that depends on the value of the returned data, returning an [`Error`] may be unsafe.
pub struct SendCallback {
    /// Channel ID that is used to identify the [`Program`] _send_ operation for which this callback will be invoked.
    pub channel_id: usize,

    /// Callback function that is invoked when the [`Program`] _send_ operation corresponding to this callback is
    /// executed. This function may be invoked multiple times for each _send_ operation as it is a _streaming_ callback.
    /// Specifically, the data will be sent in [`Chunk`]s and this function will be invoked for each chunk. Along with
    /// the chunk it has two additional inputs: the total number of bytes that is being sent over and a boolean value
    /// indicating whether the chunk in the current invocation is the last one or not for the ongoing _send_ operation.
    /// If this function returns an [`Error`], then PJRT might propagate that error properly, though not all
    /// implementations will do that; there may be cases where an implementation continues executing the program with
    /// _undefined_ data being sent downstream which can be _unsafe_.
    pub function: Box<dyn FnMut(Chunk, usize, bool) -> Result<(), Error> + Send>,
}

impl SendCallback {
    /// Returns the [`PJRT_SendCallbackInfo`](ffi::PJRT_SendCallbackInfo) that corresponds to this [`SendCallback`]
    /// and which can be passed to functions in the PJRT C API.
    ///
    /// # Safety
    ///
    /// This consumes the callback. The returned [`PJRT_SendCallbackInfo`](ffi::PJRT_SendCallbackInfo) owns the callback
    /// state. The caller must free [`user_arg`](ffi::PJRT_SendCallbackInfo::user_arg) after the execution that uses the
    /// callback completes. [`LoadedExecutable::execute`] ties cleanup to the execution completion events.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) unsafe fn to_c_api(self) -> ffi::PJRT_SendCallbackInfo {
        extern "C" fn callback(
            chunk: *mut crate::transfers::ffi::PJRT_Chunk,
            callback_error: *mut crate::errors::ffi::PJRT_CallbackError,
            total_size_in_bytes: usize,
            done: bool,
            user_arg: *mut std::ffi::c_void,
        ) -> *mut crate::errors::ffi::PJRT_Error {
            unsafe {
                let user_arg = &mut *(user_arg as *mut SendCallback);
                match Chunk::from_c_api(chunk).and_then(|chunk| (user_arg.function)(chunk, total_size_in_bytes, done)) {
                    Ok(()) => std::ptr::null_mut(),
                    Err(error) => {
                        let error_message = error.message();
                        (*callback_error)(error.code(), error_message.as_ptr(), error_message.count_bytes())
                    }
                }
            }
        }

        ffi::PJRT_SendCallbackInfo {
            channel_id: self.channel_id as i64,
            user_arg: Box::into_raw(Box::new(self)) as *mut _,
            send_callback: callback,
        }
    }
}

/// Callback function that is invoked from the runtime when executing _receive_ operations in [`Program`]s. The
/// channel ID used in the [`Program`] _receive_ operation must match [`ReceiveCallback::channel_id`] for the callback.
/// Note that there is no guarantee that [`ReceiveCallback`]s will be invoked in the same order as their corresponding
/// _receive_ operations in the [`Program`].
///
/// [`ReceiveCallback`]s are used to receive data in the PJRT runtime from the host while executing programs. In some
/// ways, they are the opposite of [`SendCallback`]s that are used to send data from the PJRT runtime to the host while
/// executing programs.
pub struct ReceiveCallback {
    /// Channel ID that is used to identify the [`Program`] _send_ operation for which this callback will be invoked.
    pub channel_id: usize,

    /// Callback function that is invoked when the [`Program`] _receive_ operation corresponding to this callback
    /// is executed. This function will be invoked once for each _receive_ operation. It receives as input a
    /// [`CopyToDeviceStream`] which must be used to _stream_ data to the PJRT runtime. Specifically, the data
    /// will be sent in [`Chunk`]s.
    pub function: Box<dyn FnMut(CopyToDeviceStream<'_>) + Send>,

    /// Underlying PJRT [`Api`].
    api: Api,
}

impl ReceiveCallback {
    /// Returns the [`PJRT_RecvCallbackInfo`](ffi::PJRT_RecvCallbackInfo) that corresponds to this [`ReceiveCallback`]
    /// and which can be passed to functions in the PJRT C API.
    ///
    /// # Safety
    ///
    /// This consumes the callback. The returned [`PJRT_RecvCallbackInfo`](ffi::PJRT_RecvCallbackInfo) owns the callback
    /// state. The caller must free [`user_arg`](ffi::PJRT_RecvCallbackInfo::user_arg) after the execution that uses the
    /// callback completes. [`LoadedExecutable::execute`] ties cleanup to the execution completion events.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) unsafe fn to_c_api(self) -> ffi::PJRT_RecvCallbackInfo {
        extern "C" fn callback(
            stream: *mut crate::transfers::ffi::PJRT_CopyToDeviceStream,
            user_arg: *mut std::ffi::c_void,
        ) {
            unsafe {
                let user_arg = &mut *(user_arg as *mut ReceiveCallback);
                let stream = CopyToDeviceStream::from_c_api(stream, user_arg.api).unwrap();
                (user_arg.function)(stream);
            }
        }

        ffi::PJRT_RecvCallbackInfo {
            channel_id: self.channel_id as i64,
            user_arg: Box::into_raw(Box::new(self)) as *mut _,
            recv_callback: callback,
        }
    }
}

/// Single operand value passed to an [`HloOutputCallback`] invocation. The runtime invokes the callback function once
/// per operand of the corresponding callback custom call, for each replica and partition of the execution, and each
/// invocation receives one [`HloOutputOperand`].
pub struct HloOutputOperand<'a> {
    /// ID of the replica that produced this operand value.
    pub replica_id: ReplicaId,

    /// ID of the computation (i.e., partition) that produced this operand value.
    pub computation_id: ComputationId,

    /// Index of this operand among the operands of the corresponding callback custom call.
    pub operand_index: usize,

    /// [`BufferType`] of the elements of this operand value. This is set to [`BufferType::Invalid`] when the runtime
    /// did not produce a value for this operand (in which case [`HloOutputOperand::data`] is [`None`]).
    pub element_type: BufferType,

    /// Dimensions of this operand value.
    pub dimensions: &'a [i64],

    /// Dense row-major bytes of this operand value, or [`None`] if the runtime did not produce a value for this
    /// operand. The data is only valid for the duration of the callback invocation and must be copied if it needs
    /// to be retained.
    pub data: Option<&'a [u8]>,
}

/// Callback function that is invoked from the runtime when executing HLO output callback custom calls in [`Program`]s.
/// The callback ID used in the [`Program`] must match [`HloOutputCallback::callback_id`] for the callback. In contrast
/// to [`SendCallback`]s and [`ReceiveCallback`]s which are provided per [`Device`], a single [`HloOutputCallback`]
/// handles invocations across all replicas and partitions of an execution.
pub struct HloOutputCallback {
    /// Callback ID that is used to identify the [`Program`] callback custom call for which this callback will
    /// be invoked.
    pub callback_id: usize,

    /// Number of operands that the corresponding [`Program`] callback custom call passes to this callback.
    pub operand_count: usize,

    /// Callback function that is invoked once per operand of the corresponding callback custom call, for each replica
    /// and partition of the execution. Note that there is no guarantee on the order of the invocations across replicas
    /// and partitions, and the provided [`HloOutputOperand::data`] is only valid for the duration of each invocation.
    pub function: Box<dyn FnMut(HloOutputOperand<'_>) + Send>,
}

impl HloOutputCallback {
    /// Returns the [`PJRT_HloOutputCallbackInfo`](ffi::PJRT_HloOutputCallbackInfo) that corresponds to this
    /// [`HloOutputCallback`] and which can be passed to functions in the PJRT C API.
    ///
    /// # Safety
    ///
    /// This consumes the callback. The returned [`PJRT_HloOutputCallbackInfo`](ffi::PJRT_HloOutputCallbackInfo) owns
    /// the callback state. The caller must free [`user_arg`](ffi::PJRT_HloOutputCallbackInfo::user_arg) after the
    /// execution that uses the callback completes. [`LoadedExecutable::execute`] ties cleanup to the execution
    /// completion events.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) unsafe fn to_c_api(self) -> ffi::PJRT_HloOutputCallbackInfo {
        unsafe extern "C" fn callback(
            replica_id: i64,
            partition_id: i64,
            data: *const std::ffi::c_void,
            shape_dims: *const i64,
            shape_num_dims: usize,
            shape_element_type: crate::buffers::ffi::PJRT_Buffer_Type,
            operand_index: i64,
            user_arg: *mut std::ffi::c_void,
        ) {
            unsafe {
                let user_arg = &mut *(user_arg as *mut HloOutputCallback);
                let element_type = BufferType::from_c_api(shape_element_type);
                let dimensions = slice_from_c_api(shape_dims, shape_num_dims);
                let data = if data.is_null() {
                    None
                } else {
                    // The runtime only provides non-null data pointers together with valid element types.
                    let element_size = element_type
                        .element_size_in_bytes()
                        .expect("PJRT provided HLO output callback data with an invalid element type");
                    let element_count = dimensions.iter().product::<i64>() as usize;
                    Some(std::slice::from_raw_parts(data as *const u8, element_size * element_count))
                };
                (user_arg.function)(HloOutputOperand {
                    replica_id: replica_id as ReplicaId,
                    computation_id: partition_id as ComputationId,
                    operand_index: operand_index as usize,
                    element_type,
                    dimensions,
                    data,
                });
            }
        }

        let callback_id = self.callback_id as i64;
        let num_operands = self.operand_count;
        ffi::PJRT_HloOutputCallbackInfo {
            user_arg: Box::into_raw(Box::new(self)) as *mut _,
            callback,
            callback_id,
            num_operands,
        }
    }
}

/// Reserved PJRT execute option for FFI handlers that look up user data in an [`ExecutionContext`].
/// [`LoadedExecutable::execute`] requires a context whenever this option is present. Omit the option to keep
/// user data private from handlers that only read it when the caller opts in.
pub const EXECUTION_CONTEXT_OPTION: &str = "ryft.execution_context";

/// Opaque context that can be provided when executing [`LoadedExecutable`]s to supply additional information
/// to the runtime.
pub struct ExecutionContext {
    /// Handle that represents this [`ExecutionContext`] in the PJRT C API.
    handle: *mut ffi::PJRT_ExecuteContext,

    /// Underlying PJRT [`Api`].
    api: Api,
}

impl ExecutionContext {
    /// Constructs a new [`ExecutionContext`] from the provided [`PJRT_ExecuteContext`](ffi::PJRT_ExecuteContext)
    /// handle that came from a function in the PJRT C API.
    pub(crate) unsafe fn from_c_api(handle: *mut ffi::PJRT_ExecuteContext, api: Api) -> Result<Self, Error> {
        if handle.is_null() {
            Err(Error::invalid_argument("the provided PJRT execute context handle is a null pointer"))
        } else {
            Ok(Self { handle, api })
        }
    }

    /// Returns the [`PJRT_ExecuteContext`](ffi::PJRT_ExecuteContext) that corresponds to this [`ExecutionContext`]
    /// and which can be passed to functions in the PJRT C API.
    ///
    /// # Safety
    ///
    /// This [`ExecutionContext`] **must outlive** the entire execution that the resulting
    /// [`PJRT_ExecuteContext`](ffi::PJRT_ExecuteContext) will be passed to. Note that this _really_
    /// means the entire execution and not just the call to the function that kicks off the execution.
    pub(crate) unsafe fn to_c_api(&self) -> *mut ffi::PJRT_ExecuteContext {
        self.handle
    }

    /// Returns the underlying PJRT [`Api`].
    pub(crate) fn api(&self) -> Api {
        self.api
    }
}

impl Drop for ExecutionContext {
    fn drop(&mut self) {
        use ffi::PJRT_ExecuteContext_Destroy_Args;
        invoke_pjrt_api_error_fn!(self.api(), PJRT_ExecuteContext_Destroy, { event = self.to_c_api() })
            .expect("failed to destroy PJRT execution context");
    }
}

impl<'s> Client<'s> {
    /// Compiles a [`Program`] turning it into a [`LoadedExecutable`] which can be executed using this [`Client`].
    /// The compilation is aware of the _addressable_ [`Device`]s of this client, its memory configuration, its
    /// [`Topology`], and any other platform-specific attributes, and will thus be optimized accordingly. The resulting
    /// executable program will be compiled _specifically_ for the [`Device`]s managed by this [`Client`], and will be
    /// ready to be executed on those devices.
    ///
    /// This function is typically used for Just-In-Time (JIT) compilation of [`Program`]s in PJRT. If you want to
    /// perform Ahead-Of-Time (AOT) compilation for a specific [`Topology`] and without necessarily having access to
    /// an initialized [`Client`], then you must use [`Plugin::compile`] instead.
    pub fn compile(&'_ self, program: &Program, options: &CompilationOptions) -> Result<LoadedExecutable<'_>, Error> {
        use ffi::{PJRT_Client_Compile_Args, PJRT_Program};
        let code = program.code();
        let format = program.format();
        let program = PJRT_Program::new(code.as_ptr() as *mut _, code.len(), format.as_ptr(), format.count_bytes());
        let options = options.encode_to_vec();
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Client_Compile,
            {
                client = self.to_c_api(),
                program = &program as *const _,
                compile_options = options.as_ptr() as *const _,
                compile_options_size = options.len(),
            },
            { executable },
        )
        .and_then(|handle| unsafe { LoadedExecutable::from_c_api(handle, self.api(), self.to_c_api()) })
    }

    /// Loads the provided [`Executable`] into this [`Client`], returning a [`LoadedExecutable`] that is ready for
    /// execution. The plugin decides whether to apply the provided [`CompilationOptions`]. The XLA CPU plugin
    /// retains the options recorded during compilation, including the resolved layouts and device assignment.
    ///
    /// Older plugins may reject an [`Executable`] obtained from [`LoadedExecutable::executable`]. In that case,
    /// this method falls back to serializing it and calling [`Client::deserialize_and_load_executable`].
    pub fn load_executable(
        &'_ self,
        executable: &Executable,
        options: Option<&CompilationOptions>,
    ) -> Result<LoadedExecutable<'_>, Error> {
        use ffi::PJRT_Client_Load_Args;
        let options_bytes = options.map(|options| options.encode_to_vec());
        let loaded_executable = invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Client_Load,
            {
                client = self.to_c_api(),
                executable = executable.to_c_api(),
                compile_options = options_bytes
                    .as_ref()
                    .map(|options| options.as_ptr() as *const _)
                    .unwrap_or(std::ptr::null()),
                compile_options_size = options_bytes.as_ref().map(|options| options.len()).unwrap_or(0),
            },
            { loaded_executable },
        )
        .and_then(|handle| unsafe { LoadedExecutable::from_c_api(handle, self.api(), self.to_c_api()) });
        match loaded_executable {
            Ok(loaded_executable) => Ok(loaded_executable),
            Err(Error::InvalidArgument { message, .. }) if message.contains("Missing shared_executable") => {
                self.deserialize_and_load_executable(executable.serialize()?.data(), options, &LoadOptions::default())
            }
            Err(error) => Err(error),
        }
    }

    /// Deserializes the provided data into a [`LoadedExecutable`]. Note that the provided data must be the result of
    /// [`Executable::serialize`] and must have been produced by the same platform and PJRT version that this [`Client`]
    /// is using.
    pub fn deserialize_and_load_executable(
        &'_ self,
        data: &[u8],
        compilation_options: Option<&CompilationOptions>,
        load_options: &LoadOptions<'_>,
    ) -> Result<LoadedExecutable<'_>, Error> {
        use ffi::PJRT_Executable_DeserializeAndLoad_Args;
        let compilation_options = compilation_options.map(|compilation_options| compilation_options.encode_to_vec());
        let compilation_options = compilation_options.as_ref();
        let mut load_options = load_options.to_c_api();
        invoke_pjrt_api_error_fn!(
            self.api(),
            PJRT_Executable_DeserializeAndLoad,
            {
                client = self.to_c_api(),
                serialized_executable = data.as_ptr() as *const _,
                serialized_executable_size = data.len(),
                overridden_serialized_compile_options = compilation_options
                    .map(|compilation_options| compilation_options.as_ptr() as *const _)
                    .unwrap_or(std::ptr::null()),
                overridden_serialized_compile_options_size = compilation_options
                    .map(|compilation_options| compilation_options.len())
                    .unwrap_or(0),
                load_options = &mut load_options as *mut _,
            },
            { loaded_executable },
        )
        .and_then(|handle| unsafe { LoadedExecutable::from_c_api(handle, self.api(), self.to_c_api()) })
    }

    /// Creates a new [`SendCallback`] for the provided channel ID and using the provided callback function.
    /// The channel ID provided here **must match** the corresponding channel ID in a _send_ operation in the
    /// [`Program`] that will be executed.
    pub fn send_callback<F: 'static + Send + FnMut(Chunk, usize, bool) -> Result<(), Error>>(
        &self,
        channel_id: usize,
        function: F,
    ) -> SendCallback {
        self.api().send_callback(channel_id, function)
    }

    /// Creates a new [`ReceiveCallback`] for the provided channel ID and using the provided callback function.
    /// The channel ID provided here **must match** the corresponding channel ID in a _receive_ operation in the
    /// [`Program`] that will be executed.
    pub fn receive_callback<F: 'static + Send + FnMut(CopyToDeviceStream<'_>)>(
        &self,
        channel_id: usize,
        function: F,
    ) -> ReceiveCallback {
        self.api().receive_callback(channel_id, function)
    }

    /// Creates a new [`ExecutionContext`].
    pub fn execution_context(&self) -> Result<ExecutionContext, Error> {
        self.api().execution_context()
    }
}

impl Plugin {
    /// Compiles a [`Program`] turning it into an [`Executable`] such that it can be executed by [`Client`]s with the
    /// specified [`Topology`]. This is more of a "standalone" version of [`Client::compile`] which can be used for
    /// Ahead-Of-Time (AOT) compilation, as opposed to Just-In-Time (JIT) compilation. If you are interested in the
    /// latter (which is the most typical use case), and you have a [`Client`] available, then you should use
    /// [`Client::compile`] instead. This function is useful for situations where you want to compile a program
    /// for a specific hardware target (e.g., TPU v4) without actually having that hardware physically attached
    /// to the machine you are currently running on.
    ///
    /// # Parameters
    ///
    ///   - `program`: [`Program`] to compile.
    ///   - `topology`: [`Topology`] to compile for. This is necessary in this case because the compiler needs
    ///     to know how many devices will be available when executing this program, as well as their performance
    ///     characteristics, to optimize for them.
    ///   - `options`: Compilation options.
    pub fn compile(
        &self,
        program: &Program,
        topology: &Topology,
        options: &CompilationOptions,
    ) -> Result<Executable, Error> {
        self.api().compile(program, topology, options)
    }

    /// Creates a new [`SendCallback`] for the provided channel ID and using the provided callback function.
    /// The channel ID provided here **must match** the corresponding channel ID in a _send_ operation in the
    /// [`Program`] that will be executed.
    pub fn send_callback<F: 'static + Send + FnMut(Chunk, usize, bool) -> Result<(), Error>>(
        &self,
        channel_id: usize,
        function: F,
    ) -> SendCallback {
        self.api().send_callback(channel_id, function)
    }

    /// Creates a new [`ReceiveCallback`] for the provided channel ID and using the provided callback function.
    /// The channel ID provided here **must match** the corresponding channel ID in a _receive_ operation in the
    /// [`Program`] that will be executed.
    pub fn receive_callback<F: 'static + Send + FnMut(CopyToDeviceStream<'_>)>(
        &self,
        channel_id: usize,
        function: F,
    ) -> ReceiveCallback {
        self.api().receive_callback(channel_id, function)
    }

    /// Creates a new [`ExecutionContext`].
    pub fn execution_context(&self) -> Result<ExecutionContext, Error> {
        self.api().execution_context()
    }
}

impl Api {
    /// Compiles a [`Program`] turning it into an [`Executable`] such that it can be executed by [`Client`]s with the
    /// specified [`Topology`]. This is more of a "standalone" version of [`Client::compile`] which can be used for
    /// Ahead-Of-Time (AOT) compilation, as opposed to Just-In-Time (JIT) compilation. If you are interested in the
    /// latter (which is the most typical use case), and you have a [`Client`] available, then you should use
    /// [`Client::compile`] instead. This function is useful for situations where you want to compile a program
    /// for a specific hardware target (e.g., TPU v4) without actually having that hardware physically attached
    /// to the machine you are currently running on.
    ///
    /// # Parameters
    ///
    ///   - `program`: [`Program`] to compile.
    ///   - `topology`: [`Topology`] to compile for. This is necessary in this case because the compiler needs
    ///     to know how many devices will be available when executing this program, as well as their performance
    ///     characteristics, to optimize for them.
    ///   - `options`: Compilation options.
    pub(crate) fn compile(
        &self,
        program: &Program,
        topology: &Topology,
        options: &CompilationOptions,
    ) -> Result<Executable, Error> {
        use ffi::{PJRT_Compile_Args, PJRT_Program};
        let code = program.code();
        let format = program.format();
        let program = PJRT_Program::new(code.as_ptr() as *mut _, code.len(), format.as_ptr(), format.count_bytes());
        let options = options.encode_to_vec();
        invoke_pjrt_api_error_fn!(
            *self,
            PJRT_Compile,
            {
                topology = topology.to_c_api(),
                program = &program as *const _,
                compile_options = options.as_ptr() as *const _,
                compile_options_size = options.len(),
                client = std::ptr::null_mut(),
            },
            { executable },
        )
        .and_then(|handle| unsafe { Executable::from_c_api(handle, *self) })
    }

    /// Creates a new [`SendCallback`] for the provided channel ID and using the provided callback function.
    /// The channel ID provided here **must match** the corresponding channel ID in a _send_ operation in the
    /// [`Program`] that will be executed.
    pub(crate) fn send_callback<F: 'static + Send + FnMut(Chunk, usize, bool) -> Result<(), Error>>(
        &self,
        channel_id: usize,
        function: F,
    ) -> SendCallback {
        SendCallback { channel_id, function: Box::new(function) }
    }

    /// Creates a new [`ReceiveCallback`] for the provided channel ID and using the provided callback function.
    /// The channel ID provided here **must match** the corresponding channel ID in a _receive_ operation in the
    /// [`Program`] that will be executed.
    pub(crate) fn receive_callback<F: 'static + Send + FnMut(CopyToDeviceStream<'_>)>(
        &self,
        channel_id: usize,
        function: F,
    ) -> ReceiveCallback {
        ReceiveCallback { channel_id, function: Box::new(function), api: *self }
    }

    /// Creates a new [`ExecutionContext`].
    pub(crate) fn execution_context(&self) -> Result<ExecutionContext, Error> {
        use ffi::PJRT_ExecuteContext_Create_Args;
        invoke_pjrt_api_error_fn!(*self, PJRT_ExecuteContext_Create, {}, { context })
            .and_then(|handle| unsafe { ExecutionContext::from_c_api(handle, *self) })
    }
}

#[allow(dead_code, non_camel_case_types, non_snake_case, non_upper_case_globals)]
pub(crate) mod ffi {
    use std::marker::{PhantomData, PhantomPinned};

    use crate::buffers::ffi::{PJRT_Buffer, PJRT_Buffer_Type};
    use crate::clients::ffi::PJRT_Client;
    use crate::devices::ffi::{PJRT_Device, PJRT_DeviceAssignmentSerialized};
    use crate::errors::ffi::{PJRT_CallbackError, PJRT_Error};
    use crate::events::ffi::PJRT_Event;
    use crate::ffi::PJRT_Extension_Base;
    use crate::topologies::ffi::PJRT_TopologyDescription;
    use crate::transfers::ffi::{PJRT_Chunk, PJRT_CopyToDeviceStream};
    use crate::values::ffi::PJRT_NamedValue;

    #[repr(C)]
    pub struct PJRT_Program {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub code: *mut std::ffi::c_char,
        pub code_size: usize,
        pub format: *const std::ffi::c_char,
        pub format_size: usize,
    }

    impl PJRT_Program {
        pub fn new(
            code: *mut std::ffi::c_char,
            code_size: usize,
            format: *const std::ffi::c_char,
            format_size: usize,
        ) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                code,
                code_size,
                format,
                format_size,
            }
        }

        pub fn empty() -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                code: std::ptr::null_mut(),
                code_size: 0,
                format: std::ptr::null(),
                format_size: 0,
            }
        }
    }

    #[repr(C)]
    pub struct PJRT_Executable_FunctionTable {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub instance_struct_size: usize,
        pub inc_ref: Option<unsafe extern "C" fn(*mut PJRT_Executable)>,
        pub dec_ref: Option<unsafe extern "C" fn(*mut PJRT_Executable)>,
        pub get_or_create_user_data: Option<
            unsafe extern "C" fn(
                *mut PJRT_Executable,
                *const std::ffi::c_void,
                Option<unsafe extern "C" fn(*mut PJRT_Executable) -> *mut std::ffi::c_void>,
                Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
            ) -> *mut std::ffi::c_void,
        >,
    }

    #[repr(C)]
    pub struct PJRT_Executable {
        pub vtable: *const PJRT_Executable_FunctionTable,
    }

    #[repr(C)]
    pub struct PJRT_Executable_Name_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub executable_name: *const std::ffi::c_char,
        pub executable_name_size: usize,
    }

    impl PJRT_Executable_Name_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                executable_name: std::ptr::null(),
                executable_name_size: 0,
            }
        }
    }

    pub type PJRT_Executable_Name = unsafe extern "C" fn(args: *mut PJRT_Executable_Name_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_NumReplicas_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub num_replicas: usize,
    }

    impl PJRT_Executable_NumReplicas_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self { struct_size: size_of::<Self>(), extension_start: std::ptr::null_mut(), executable, num_replicas: 0 }
        }
    }

    pub type PJRT_Executable_NumReplicas =
        unsafe extern "C" fn(args: *mut PJRT_Executable_NumReplicas_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_NumPartitions_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub num_partitions: usize,
    }

    impl PJRT_Executable_NumPartitions_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                num_partitions: 0,
            }
        }
    }

    pub type PJRT_Executable_NumPartitions =
        unsafe extern "C" fn(args: *mut PJRT_Executable_NumPartitions_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_ParameterMemoryKinds_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub num_parameters: usize,
        pub memory_kinds: *const *const std::ffi::c_char,
        pub memory_kind_sizes: *const usize,
    }

    impl PJRT_Executable_ParameterMemoryKinds_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                num_parameters: 0,
                memory_kinds: std::ptr::null(),
                memory_kind_sizes: std::ptr::null(),
            }
        }
    }

    pub type PJRT_Executable_ParameterMemoryKinds =
        unsafe extern "C" fn(args: *mut PJRT_Executable_ParameterMemoryKinds_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_NumOutputs_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub num_outputs: usize,
    }

    impl PJRT_Executable_NumOutputs_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self { struct_size: size_of::<Self>(), extension_start: std::ptr::null_mut(), executable, num_outputs: 0 }
        }
    }

    pub type PJRT_Executable_NumOutputs =
        unsafe extern "C" fn(args: *mut PJRT_Executable_NumOutputs_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_OutputElementTypes_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub output_types: *mut PJRT_Buffer_Type,
        pub num_output_types: usize,
    }

    impl PJRT_Executable_OutputElementTypes_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                output_types: std::ptr::null_mut(),
                num_output_types: 0,
            }
        }
    }

    pub type PJRT_Executable_OutputElementTypes =
        unsafe extern "C" fn(args: *mut PJRT_Executable_OutputElementTypes_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_OutputDimensions_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub num_outputs: usize,
        pub dims: *const i64,
        pub dim_sizes: *const usize,
    }

    impl PJRT_Executable_OutputDimensions_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                num_outputs: 0,
                dims: std::ptr::null(),
                dim_sizes: std::ptr::null(),
            }
        }
    }

    pub type PJRT_Executable_OutputDimensions =
        unsafe extern "C" fn(args: *mut PJRT_Executable_OutputDimensions_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_OutputMemoryKinds_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub num_outputs: usize,
        pub memory_kinds: *const *const std::ffi::c_char,
        pub memory_kind_sizes: *const usize,
    }

    impl PJRT_Executable_OutputMemoryKinds_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                num_outputs: 0,
                memory_kinds: std::ptr::null(),
                memory_kind_sizes: std::ptr::null(),
            }
        }
    }

    pub type PJRT_Executable_OutputMemoryKinds =
        unsafe extern "C" fn(args: *mut PJRT_Executable_OutputMemoryKinds_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_SizeOfGeneratedCodeInBytes_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub size_in_bytes: i64,
    }

    impl PJRT_Executable_SizeOfGeneratedCodeInBytes_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self { struct_size: size_of::<Self>(), extension_start: std::ptr::null_mut(), executable, size_in_bytes: 0 }
        }
    }

    pub type PJRT_Executable_SizeOfGeneratedCodeInBytes =
        unsafe extern "C" fn(args: *mut PJRT_Executable_SizeOfGeneratedCodeInBytes_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_Fingerprint_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub executable_fingerprint: *const std::ffi::c_char,
        pub executable_fingerprint_size: usize,
    }

    impl PJRT_Executable_Fingerprint_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                executable_fingerprint: std::ptr::null_mut(),
                executable_fingerprint_size: 0,
            }
        }
    }

    pub type PJRT_Executable_Fingerprint =
        unsafe extern "C" fn(args: *mut PJRT_Executable_Fingerprint_Args) -> *mut PJRT_Error;

    // We represent opaque C types as structs with a particular structure that is following the convention
    // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
    #[repr(C)]
    pub struct PJRT_SerializedCompileOptions {
        _data: [u8; 0],
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    #[repr(C)]
    pub struct PJRT_Executable_GetCompileOptions_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *const PJRT_Executable,
        pub serialized_bytes: *const std::ffi::c_char,
        pub serialized_bytes_size: usize,
        pub serialized_compile_options: *mut PJRT_SerializedCompileOptions,
        pub serialized_compile_options_deleter: Option<unsafe extern "C" fn(exec: *mut PJRT_SerializedCompileOptions)>,
    }

    impl PJRT_Executable_GetCompileOptions_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                serialized_bytes: std::ptr::null(),
                serialized_bytes_size: 0,
                serialized_compile_options: std::ptr::null_mut(),
                serialized_compile_options_deleter: None,
            }
        }
    }

    pub type PJRT_Executable_GetCompileOptions =
        unsafe extern "C" fn(args: *mut PJRT_Executable_GetCompileOptions_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_OptimizedProgram_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub program: *mut PJRT_Program,
    }

    impl PJRT_Executable_OptimizedProgram_Args {
        pub fn new(executable: *mut PJRT_Executable, program: *mut PJRT_Program) -> Self {
            Self { struct_size: size_of::<Self>(), extension_start: std::ptr::null_mut(), executable, program }
        }
    }

    pub type PJRT_Executable_OptimizedProgram =
        unsafe extern "C" fn(args: *mut PJRT_Executable_OptimizedProgram_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_GetCompiledMemoryStats_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub generated_code_size_in_bytes: i64,
        pub argument_size_in_bytes: i64,
        pub output_size_in_bytes: i64,
        pub alias_size_in_bytes: i64,
        pub temp_size_in_bytes: i64,
        pub host_generated_code_size_in_bytes: i64,
        pub host_argument_size_in_bytes: i64,
        pub host_output_size_in_bytes: i64,
        pub host_alias_size_in_bytes: i64,
        pub host_temp_size_in_bytes: i64,
        pub peak_memory_in_bytes: i64,
        pub total_size_in_bytes: i64,
        pub total_allocation_bytes: i64,
        pub indefinite_allocations: i64,
        pub peak_unpadded_heap_bytes: i64,
    }

    impl PJRT_Executable_GetCompiledMemoryStats_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                generated_code_size_in_bytes: 0,
                argument_size_in_bytes: 0,
                output_size_in_bytes: 0,
                alias_size_in_bytes: 0,
                temp_size_in_bytes: 0,
                host_generated_code_size_in_bytes: 0,
                host_argument_size_in_bytes: 0,
                host_output_size_in_bytes: 0,
                host_alias_size_in_bytes: 0,
                host_temp_size_in_bytes: 0,
                peak_memory_in_bytes: 0,
                total_size_in_bytes: 0,
                total_allocation_bytes: 0,
                indefinite_allocations: 0,
                peak_unpadded_heap_bytes: 0,
            }
        }
    }

    pub type PJRT_Executable_GetCompiledMemoryStats =
        unsafe extern "C" fn(args: *mut PJRT_Executable_GetCompiledMemoryStats_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_GetCostAnalysis_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
        pub num_properties: usize,
        pub properties: *const PJRT_NamedValue,
    }

    impl PJRT_Executable_GetCostAnalysis_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                num_properties: 0,
                properties: std::ptr::null_mut(),
            }
        }
    }

    pub type PJRT_Executable_GetCostAnalysis =
        unsafe extern "C" fn(args: *mut PJRT_Executable_GetCostAnalysis_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Executable_Destroy_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_Executable,
    }

    impl PJRT_Executable_Destroy_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self { struct_size: size_of::<Self>(), extension_start: std::ptr::null_mut(), executable }
        }
    }

    pub type PJRT_Executable_Destroy = unsafe extern "C" fn(args: *mut PJRT_Executable_Destroy_Args) -> *mut PJRT_Error;

    // We represent opaque C types as structs with a particular structure that is following the convention
    // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
    #[repr(C)]
    pub struct PJRT_SerializedExecutable {
        _data: [u8; 0],
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    #[repr(C)]
    pub struct PJRT_Executable_Serialize_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *const PJRT_Executable,
        pub serialized_bytes: *const std::ffi::c_char,
        pub serialized_bytes_size: usize,
        pub serialized_executable: *mut PJRT_SerializedExecutable,
        pub serialized_executable_deleter: Option<unsafe extern "C" fn(exec: *mut PJRT_SerializedExecutable)>,
    }

    impl PJRT_Executable_Serialize_Args {
        pub fn new(executable: *mut PJRT_Executable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                serialized_bytes: std::ptr::null(),
                serialized_bytes_size: 0,
                serialized_executable: std::ptr::null_mut(),
                serialized_executable_deleter: None,
            }
        }
    }

    pub type PJRT_Executable_Serialize =
        unsafe extern "C" fn(args: *mut PJRT_Executable_Serialize_Args) -> *mut PJRT_Error;

    // We represent opaque C types as structs with a particular structure that is following the convention
    // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
    #[repr(C)]
    pub struct PJRT_LoadedExecutable {
        _data: [u8; 0],
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    #[repr(C)]
    pub struct PJRT_LoadedExecutable_Fingerprint_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_LoadedExecutable,
        pub executable_fingerprint: *const std::ffi::c_char,
        pub executable_fingerprint_size: usize,
    }

    impl PJRT_LoadedExecutable_Fingerprint_Args {
        pub fn new(executable: *mut PJRT_LoadedExecutable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                executable_fingerprint: std::ptr::null_mut(),
                executable_fingerprint_size: 0,
            }
        }
    }

    pub type PJRT_LoadedExecutable_Fingerprint =
        unsafe extern "C" fn(args: *mut PJRT_LoadedExecutable_Fingerprint_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_LoadedExecutable_GetExecutable_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub loaded_executable: *mut PJRT_LoadedExecutable,
        pub executable: *mut PJRT_Executable,
    }

    impl PJRT_LoadedExecutable_GetExecutable_Args {
        pub fn new(loaded_executable: *mut PJRT_LoadedExecutable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                loaded_executable,
                executable: std::ptr::null_mut(),
            }
        }
    }

    pub type PJRT_LoadedExecutable_GetExecutable =
        unsafe extern "C" fn(args: *mut PJRT_LoadedExecutable_GetExecutable_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_LoadedExecutable_AddressableDevices_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_LoadedExecutable,
        pub addressable_devices: *const *mut PJRT_Device,
        pub num_addressable_devices: usize,
    }

    impl PJRT_LoadedExecutable_AddressableDevices_Args {
        pub fn new(executable: *mut PJRT_LoadedExecutable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                addressable_devices: std::ptr::null(),
                num_addressable_devices: 0,
            }
        }
    }

    pub type PJRT_LoadedExecutable_AddressableDevices =
        unsafe extern "C" fn(args: *mut PJRT_LoadedExecutable_AddressableDevices_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_LogicalDeviceIds {
        pub replica: std::ffi::c_int,
        pub partition: std::ffi::c_int,
    }

    #[repr(C)]
    pub struct PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_LoadedExecutable,
        pub addressable_device_logical_ids: *const PJRT_LogicalDeviceIds,
        pub num_addressable_device_logical_ids: usize,
    }

    impl PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args {
        pub fn new(executable: *mut PJRT_LoadedExecutable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                addressable_device_logical_ids: std::ptr::null(),
                num_addressable_device_logical_ids: 0,
            }
        }
    }

    pub type PJRT_LoadedExecutable_AddressableDeviceLogicalIds =
        unsafe extern "C" fn(args: *mut PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_LoadedExecutable_GetDeviceAssignment_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_LoadedExecutable,
        pub serialized_bytes: *const std::ffi::c_char,
        pub serialized_bytes_size: usize,
        pub serialized_device_assignment: *mut PJRT_DeviceAssignmentSerialized,
        pub serialized_device_assignment_deleter:
            Option<unsafe extern "C" fn(da: *mut PJRT_DeviceAssignmentSerialized)>,
    }

    impl PJRT_LoadedExecutable_GetDeviceAssignment_Args {
        pub fn new(executable: *mut PJRT_LoadedExecutable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                serialized_bytes: std::ptr::null(),
                serialized_bytes_size: 0,
                serialized_device_assignment: std::ptr::null_mut(),
                serialized_device_assignment_deleter: None,
            }
        }
    }

    pub type PJRT_LoadedExecutable_GetDeviceAssignment =
        unsafe extern "C" fn(args: *mut PJRT_LoadedExecutable_GetDeviceAssignment_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_LoadedExecutable_IsDeleted_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_LoadedExecutable,
        pub is_deleted: bool,
    }

    impl PJRT_LoadedExecutable_IsDeleted_Args {
        pub fn new(executable: *mut PJRT_LoadedExecutable) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                is_deleted: false,
            }
        }
    }

    pub type PJRT_LoadedExecutable_IsDeleted =
        unsafe extern "C" fn(args: *mut PJRT_LoadedExecutable_IsDeleted_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_LoadedExecutable_Delete_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_LoadedExecutable,
    }

    impl PJRT_LoadedExecutable_Delete_Args {
        pub fn new(executable: *mut PJRT_LoadedExecutable) -> Self {
            Self { struct_size: size_of::<Self>(), extension_start: std::ptr::null_mut(), executable }
        }
    }

    pub type PJRT_LoadedExecutable_Delete =
        unsafe extern "C" fn(args: *mut PJRT_LoadedExecutable_Delete_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_LoadedExecutable_Destroy_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_LoadedExecutable,
    }

    impl PJRT_LoadedExecutable_Destroy_Args {
        pub fn new(executable: *mut PJRT_LoadedExecutable) -> Self {
            Self { struct_size: size_of::<Self>(), extension_start: std::ptr::null_mut(), executable }
        }
    }

    pub type PJRT_LoadedExecutable_Destroy =
        unsafe extern "C" fn(args: *mut PJRT_LoadedExecutable_Destroy_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Compile_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub topology: *const PJRT_TopologyDescription,
        pub program: *const PJRT_Program,
        pub compile_options: *const std::ffi::c_char,
        pub compile_options_size: usize,
        pub client: *mut PJRT_Client,
        pub executable: *mut PJRT_Executable,
    }

    impl PJRT_Compile_Args {
        pub fn new(
            topology: *const PJRT_TopologyDescription,
            program: *const PJRT_Program,
            compile_options: *const std::ffi::c_char,
            compile_options_size: usize,
            client: *mut PJRT_Client,
        ) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                topology,
                program,
                compile_options,
                compile_options_size,
                client,
                executable: std::ptr::null_mut(),
            }
        }
    }

    pub type PJRT_Compile = unsafe extern "C" fn(args: *mut PJRT_Compile_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Client_Compile_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub client: *mut PJRT_Client,
        pub program: *const PJRT_Program,
        pub compile_options: *const std::ffi::c_char,
        pub compile_options_size: usize,
        pub executable: *mut PJRT_LoadedExecutable,
    }

    impl PJRT_Client_Compile_Args {
        pub fn new(
            client: *mut PJRT_Client,
            program: *const PJRT_Program,
            compile_options: *const std::ffi::c_char,
            compile_options_size: usize,
        ) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                client,
                program,
                compile_options,
                compile_options_size,
                executable: std::ptr::null_mut(),
            }
        }
    }

    pub type PJRT_Client_Compile = unsafe extern "C" fn(args: *mut PJRT_Client_Compile_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_Client_Load_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub client: *mut PJRT_Client,
        pub executable: *mut PJRT_Executable,
        pub compile_options: *const std::ffi::c_char,
        pub compile_options_size: usize,
        pub loaded_executable: *mut PJRT_LoadedExecutable,
    }

    impl PJRT_Client_Load_Args {
        pub fn new(
            client: *mut PJRT_Client,
            executable: *mut PJRT_Executable,
            compile_options: *const std::ffi::c_char,
            compile_options_size: usize,
        ) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                client,
                executable,
                compile_options,
                compile_options_size,
                loaded_executable: std::ptr::null_mut(),
            }
        }
    }

    pub type PJRT_Client_Load = unsafe extern "C" fn(args: *mut PJRT_Client_Load_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_LoadOptions {
        pub struct_size: usize,
        pub computation_origin: *const i32,
        pub computation_origin_size: usize,
        pub multi_slice_config: *const PJRT_MultiSlice_Config,
    }

    impl PJRT_LoadOptions {
        pub fn new(
            computation_origin: *const i32,
            computation_origin_size: usize,
            multi_slice_config: *const PJRT_MultiSlice_Config,
        ) -> Self {
            Self { struct_size: size_of::<Self>(), computation_origin, computation_origin_size, multi_slice_config }
        }
    }

    #[repr(C)]
    pub struct PJRT_Executable_DeserializeAndLoad_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub client: *mut PJRT_Client,
        pub serialized_executable: *const std::ffi::c_char,
        pub serialized_executable_size: usize,
        pub loaded_executable: *mut PJRT_LoadedExecutable,
        pub overridden_serialized_compile_options: *const std::ffi::c_char,
        pub overridden_serialized_compile_options_size: usize,
        pub load_options: *mut PJRT_LoadOptions,
    }

    impl PJRT_Executable_DeserializeAndLoad_Args {
        pub fn new(
            client: *mut PJRT_Client,
            serialized_executable: *const std::ffi::c_char,
            serialized_executable_size: usize,
            overridden_serialized_compile_options: *const std::ffi::c_char,
            overridden_serialized_compile_options_size: usize,
            load_options: *mut PJRT_LoadOptions,
        ) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                client,
                serialized_executable,
                serialized_executable_size,
                loaded_executable: std::ptr::null_mut(),
                overridden_serialized_compile_options,
                overridden_serialized_compile_options_size,
                load_options,
            }
        }
    }

    pub type PJRT_Executable_DeserializeAndLoad =
        unsafe extern "C" fn(args: *mut PJRT_Executable_DeserializeAndLoad_Args) -> *mut PJRT_Error;

    pub type PJRT_SendCallback = unsafe extern "C" fn(
        chunk: *mut PJRT_Chunk,
        callback_error: *mut PJRT_CallbackError,
        total_size_in_bytes: usize,
        done: bool,
        user_arg: *mut std::ffi::c_void,
    ) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_SendCallbackInfo {
        pub channel_id: i64,
        pub user_arg: *mut std::ffi::c_void,
        pub send_callback: PJRT_SendCallback,
    }

    pub type PJRT_RecvCallback =
        unsafe extern "C" fn(stream: *mut PJRT_CopyToDeviceStream, user_arg: *mut std::ffi::c_void);

    #[repr(C)]
    pub struct PJRT_RecvCallbackInfo {
        pub channel_id: i64,
        pub user_arg: *mut std::ffi::c_void,
        pub recv_callback: PJRT_RecvCallback,
    }

    pub type PJRT_HloOutputCallback = unsafe extern "C" fn(
        replica_id: i64,
        partition_id: i64,
        data: *const std::ffi::c_void,
        shape_dims: *const i64,
        shape_num_dims: usize,
        shape_element_type: crate::buffers::ffi::PJRT_Buffer_Type,
        operand_index: i64,
        user_arg: *mut std::ffi::c_void,
    );

    #[repr(C)]
    pub struct PJRT_HloOutputCallbackInfo {
        pub user_arg: *mut std::ffi::c_void,
        pub callback: PJRT_HloOutputCallback,
        pub callback_id: i64,
        pub num_operands: usize,
    }

    // We represent opaque C types as structs with a particular structure that is following the convention
    // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
    #[repr(C)]
    pub struct PJRT_ExecuteContext {
        _data: [u8; 0],
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    #[repr(C)]
    pub struct PJRT_MultiSlice_Config_FunctionTable {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub instance_struct_size: usize,
        pub inc_ref: Option<unsafe extern "C" fn(*const PJRT_MultiSlice_Config)>,
        pub dec_ref: Option<unsafe extern "C" fn(*const PJRT_MultiSlice_Config)>,
        pub is_unique: Option<unsafe extern "C" fn(*const PJRT_MultiSlice_Config) -> bool>,
    }

    #[repr(C)]
    pub struct PJRT_MultiSlice_Config {
        pub vtable: *const PJRT_MultiSlice_Config_FunctionTable,
    }

    #[repr(C)]
    pub struct PJRT_ExecuteContext_Create_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub context: *mut PJRT_ExecuteContext,
    }

    impl PJRT_ExecuteContext_Create_Args {
        pub fn new() -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                context: std::ptr::null_mut(),
            }
        }
    }

    pub type PJRT_ExecuteContext_Create =
        unsafe extern "C" fn(args: *mut PJRT_ExecuteContext_Create_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_ExecuteContext_Destroy_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub context: *mut PJRT_ExecuteContext,
    }

    impl PJRT_ExecuteContext_Destroy_Args {
        pub fn new(context: *mut PJRT_ExecuteContext) -> Self {
            Self { struct_size: size_of::<Self>(), extension_start: std::ptr::null_mut(), context }
        }
    }

    pub type PJRT_ExecuteContext_Destroy =
        unsafe extern "C" fn(args: *mut PJRT_ExecuteContext_Destroy_Args) -> *mut PJRT_Error;

    #[repr(C)]
    pub struct PJRT_ExecuteOptions {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub send_callbacks: *mut *mut PJRT_SendCallbackInfo,
        pub recv_callbacks: *mut *mut PJRT_RecvCallbackInfo,
        pub num_send_ops: usize,
        pub num_recv_ops: usize,
        pub launch_id: std::ffi::c_int,
        pub non_donatable_input_indices: *const i64,
        pub num_non_donatable_input_indices: usize,
        pub context: *mut PJRT_ExecuteContext,
        pub call_location: *const std::ffi::c_char,
        pub num_tasks: usize,
        pub task_ids: *mut std::ffi::c_int,
        pub incarnation_ids: *mut i64,
        pub multi_slice_config: *const PJRT_MultiSlice_Config,
        pub use_major_to_minor_data_layout_for_callbacks: bool,
        pub hlo_output_callbacks: *mut PJRT_HloOutputCallbackInfo,
        pub num_hlo_output_callbacks: usize,
        pub custom_options: *const PJRT_NamedValue,
        pub num_custom_options: usize,
    }

    impl PJRT_ExecuteOptions {
        #[allow(clippy::too_many_arguments)]
        pub fn new(
            send_callbacks: *mut *mut PJRT_SendCallbackInfo,
            recv_callbacks: *mut *mut PJRT_RecvCallbackInfo,
            num_send_ops: usize,
            num_recv_ops: usize,
            launch_id: std::ffi::c_int,
            non_donatable_input_indices: *const i64,
            num_non_donatable_input_indices: usize,
            context: *mut PJRT_ExecuteContext,
            call_location: *const std::ffi::c_char,
            num_tasks: usize,
            task_ids: *mut std::ffi::c_int,
            incarnation_ids: *mut i64,
            multi_slice_config: *const PJRT_MultiSlice_Config,
            hlo_output_callbacks: *mut PJRT_HloOutputCallbackInfo,
            num_hlo_output_callbacks: usize,
            custom_options: *const PJRT_NamedValue,
            num_custom_options: usize,
        ) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                send_callbacks,
                recv_callbacks,
                num_send_ops,
                num_recv_ops,
                launch_id,
                non_donatable_input_indices,
                num_non_donatable_input_indices,
                context,
                call_location,
                num_tasks,
                task_ids,
                incarnation_ids,
                multi_slice_config,
                use_major_to_minor_data_layout_for_callbacks: false,
                hlo_output_callbacks,
                num_hlo_output_callbacks,
                custom_options,
                num_custom_options,
            }
        }
    }

    #[repr(C)]
    pub struct PJRT_LoadedExecutable_Execute_Args {
        pub struct_size: usize,
        pub extension_start: *mut PJRT_Extension_Base,
        pub executable: *mut PJRT_LoadedExecutable,
        pub options: *mut PJRT_ExecuteOptions,
        pub argument_lists: *const *const *mut PJRT_Buffer,
        pub num_devices: usize,
        pub num_args: usize,
        pub output_lists: *const *mut *mut PJRT_Buffer,
        pub device_complete_events: *mut *mut PJRT_Event,
        pub execute_device: *mut PJRT_Device,
    }

    impl PJRT_LoadedExecutable_Execute_Args {
        #[allow(clippy::too_many_arguments)]
        pub fn new(
            executable: *mut PJRT_LoadedExecutable,
            options: *mut PJRT_ExecuteOptions,
            argument_lists: *const *const *mut PJRT_Buffer,
            num_devices: usize,
            num_args: usize,
            output_lists: *const *mut *mut PJRT_Buffer,
            device_complete_events: *mut *mut PJRT_Event,
            execute_device: *mut PJRT_Device,
        ) -> Self {
            Self {
                struct_size: size_of::<Self>(),
                extension_start: std::ptr::null_mut(),
                executable,
                options,
                argument_lists,
                num_devices,
                num_args,
                output_lists,
                device_complete_events,
                execute_device,
            }
        }
    }

    pub type PJRT_LoadedExecutable_Execute =
        unsafe extern "C" fn(args: *mut PJRT_LoadedExecutable_Execute_Args) -> *mut PJRT_Error;
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::future::Future;
    use std::mem::ManuallyDrop;
    use std::pin::pin;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::task::{Context, Wake};
    use std::time::Duration;

    use indoc::indoc;

    use crate::extensions::ffi::{
        FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiInput, FfiOutput,
        FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
    };
    use crate::extensions::multi_slice::{self, MultiSliceConfig, MultiSliceExtension};
    use crate::protos::{CompilationOptions, ExecutableCompilationOptions, Precision};
    use crate::tests::{TestPlatform, test_cpu_client, test_cpu_plugin, test_for_each_platform};
    use crate::{
        BufferSpecification, BufferType, Chunk, ClientOptions, CpuClientOptions, DeviceAssignment, Error,
        slice_from_c_api,
    };

    use super::*;

    /// One bounded gate shared only by this test's registered CPU handler.
    struct NativeEffectGate {
        /// Invocation order of the callbacks.
        entered: mpsc::Sender<usize>,
        /// Explicit release of the first callback; bounded to avoid stranding a scoped submitter.
        release: Mutex<mpsc::Receiver<()>>,
        /// Next invocation index.
        invocation: AtomicUsize,
    }

    /// Handler registrations outlive clients, so their state contains no client or buffer handles.
    static NATIVE_EFFECT_GATE: OnceLock<NativeEffectGate> = OnceLock::new();

    thread_local! {
        /// Completion handles transferred to the synchronous test launch on this thread.
        static SUBMISSION_EVENTS: RefCell<Vec<*mut crate::events::ffi::PJRT_Event>> = const { RefCell::new(Vec::new()) };
    }

    /// Poisons `mutex` by unwinding while holding its lock.
    fn poison_mutex<T>(mutex: &Mutex<T>) {
        let panic = std::panic::catch_unwind(|| {
            let _guard = mutex.lock().unwrap();
            panic!("fixture poisoned the mutex");
        });
        assert_eq!(panic.unwrap_err().downcast_ref::<&str>(), Some(&"fixture poisoned the mutex"));
        assert!(mutex.is_poisoned());
    }

    /// Transfers controlled real native events through a successful launch while leaving output handles null.
    unsafe extern "C" fn submit_controlled_events(
        args: *mut ffi::PJRT_LoadedExecutable_Execute_Args,
    ) -> *mut crate::errors::ffi::PJRT_Error {
        let args = unsafe { &mut *args };
        SUBMISSION_EVENTS.with(|events| {
            let events = std::mem::take(&mut *events.borrow_mut());
            assert_eq!(events.len(), args.num_devices);
            for (index, event) in events.into_iter().enumerate() {
                unsafe { *args.device_complete_events.add(index) = event };
            }
        });
        std::ptr::null_mut()
    }

    /// Drops a uniquely owned simulated context and records its native destruction.
    unsafe extern "C" fn destroy_counted_context(
        args: *mut ffi::PJRT_ExecuteContext_Destroy_Args,
    ) -> *mut crate::errors::ffi::PJRT_Error {
        let context = unsafe { Box::from_raw((*args).context as *mut Arc<AtomicUsize>) };
        context.fetch_add(1, Ordering::SeqCst);
        std::ptr::null_mut()
    }

    /// Creates an opaque context whose native destruction can be observed across completion threads.
    fn counted_context(api: Api, drops: &Arc<AtomicUsize>) -> ExecutionContext {
        let handle = Box::into_raw(Box::new(Arc::clone(drops))) as *mut ffi::PJRT_ExecuteContext;
        unsafe { ExecutionContext::from_c_api(handle, api) }.unwrap()
    }

    /// Completes a controlled event whose unique native destruction owner is the submitted launch.
    struct NativeCompletion {
        /// Event pointer, accessed only once by this producer while the launch is pending.
        handle: usize,
        /// API owning the event and its setter.
        api: Api,
    }

    /// Counts exact-once release of fence-owned launch state.
    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl NativeCompletion {
        fn set(self, error: Option<Error>) {
            use crate::events::ffi::PJRT_Event_Set_Args;
            let message = error.as_ref().map(|error| error.message());
            invoke_pjrt_api_error_fn!(
                self.api,
                PJRT_Event_Set,
                {
                    event = self.handle as *mut crate::events::ffi::PJRT_Event,
                    error_code = error.as_ref().map(|error| error.code()).unwrap_or(crate::errors::ffi::PJRT_Error_Code_OK),
                    error_message = message.as_ref().map(|message| message.as_ptr()).unwrap_or(std::ptr::null()),
                    error_message_size = message.as_ref().map(|message| message.count_bytes()).unwrap_or(0),
                },
            ).unwrap();
        }
    }

    /// Creates events for the controlled launch without constructing a competing native destruction owner.
    fn control_submission_events(api: Api, count: usize) -> Vec<NativeCompletion> {
        use crate::events::ffi::PJRT_Event_Create_Args;
        SUBMISSION_EVENTS.with(|handles| {
            let mut handles = handles.borrow_mut();
            assert!(handles.is_empty());
            let mut completions = Vec::new();
            for _ in 0..count {
                let handle = invoke_pjrt_api_error_fn!(api, PJRT_Event_Create, {}, { event }).unwrap();
                handles.push(handle);
                completions.push(NativeCompletion { handle: handle as usize, api });
            }
            completions
        })
    }

    /// Builds a launch-only fixture: the selected native submitter ignores the opaque executable handle.
    fn controlled_executable<'c>(
        client: &'c crate::Client<'_>,
        api: Api,
        devices: usize,
        outputs: usize,
    ) -> ManuallyDrop<LoadedExecutable<'c>> {
        ManuallyDrop::new(LoadedExecutable {
            handle: std::ptr::dangling_mut(),
            api,
            client: unsafe { client.to_c_api() },
            execution_counts: OnceLock::from((devices, outputs)),
            owner: PhantomData,
        })
    }

    /// Validates the native token ABI and holds the first effect until explicitly released.
    fn invoke_native_effect(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        if frame.input_count() != 1 || frame.output_count() != 1 {
            return Err(FfiError::invalid_argument("native effect expects one input and one output"));
        }
        let FfiInput::Buffer { buffer: input } = frame.input(0)?;
        let FfiOutput::Buffer { buffer: output } = frame.output(0)?;
        if input.element_type() != FfiBufferType::Token || output.element_type() != FfiBufferType::Token {
            return Err(FfiError::invalid_argument("native effect requires token input and output"));
        }
        let gate = NATIVE_EFFECT_GATE.get().ok_or_else(|| FfiError::internal("effect gate is not installed"))?;
        let invocation = gate.invocation.fetch_add(1, Ordering::SeqCst);
        gate.entered.send(invocation).map_err(|error| FfiError::internal(error.to_string()))?;
        if invocation == 0 {
            gate.release
                .lock()
                .map_err(|_| FfiError::internal("effect gate mutex poisoned"))?
                .recv_timeout(Duration::from_secs(20))
                .map_err(|error| FfiError::deadline_exceeded(error.to_string()))?;
        }
        Ok(())
    }

    /// Exposes the test handler to XLA while reporting failures through the FFI error surface.
    unsafe extern "C" fn native_effect(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        // XLA owns this frame during the callback. No buffer view or client-bound resource escapes the callback.
        unsafe {
            match FfiCallFrame::from_c_api(frame) {
                Err(_) => std::ptr::null_mut(),
                Ok(frame) if frame.register_metadata(FfiTypeId::default()) => std::ptr::null_mut(),
                Ok(frame) if frame.stage() != FfiExecutionStage::Execution => std::ptr::null_mut(),
                Ok(frame) => match frame.api() {
                    Err(_) => std::ptr::null_mut(),
                    Ok(api) => match invoke_native_effect(&frame) {
                        Ok(()) => std::ptr::null_mut(),
                        Err(error) => error.to_c_api(api),
                    },
                },
            }
        }
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn test_program(include_send_operation: bool, include_receive_operation: bool) -> Program {
        let module = match (include_send_operation, include_receive_operation) {
            (false, false) => indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x1xi32>, %arg1: tensor<2x1xi32>) -> tensor<2x1xi32> {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<2x1xi32>
                    return %0 : tensor<2x1xi32>
                  }
                }
            "},
            (true, false) => indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x1xi32>, %arg1: tensor<2x1xi32>) -> tensor<2x1xi32> {
                    %0 = stablehlo.add %arg0, %arg1 : tensor<2x1xi32>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = \"stablehlo.send\"(%0, %1) <{\
                      channel_handle = #stablehlo.channel_handle<handle = 2, type = 2>, \
                      is_host_transfer = true\
                    }> : (tensor<2x1xi32>, !stablehlo.token) -> !stablehlo.token
                    return %0 : tensor<2x1xi32>
                  }
                }
            "},
            (false, true) => indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x1xi32>) -> tensor<2x1xi32> {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1:2 = \"stablehlo.recv\"(%0) <{\
                      channel_handle = #stablehlo.channel_handle<handle = 1, type = 3>, \
                      is_host_transfer = true\
                    }> : (!stablehlo.token) -> (tensor<2x1xi32>, !stablehlo.token)
                    %2 = stablehlo.add %arg0, %1#0 : tensor<2x1xi32>
                    return %2 : tensor<2x1xi32>
                  }
                }
            "},
            (true, true) => indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x1xi32>) -> tensor<2x1xi32> {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1:2 = \"stablehlo.recv\"(%0) <{\
                      channel_handle = #stablehlo.channel_handle<handle = 1, type = 3>, \
                      is_host_transfer = true\
                    }> : (!stablehlo.token) -> (tensor<2x1xi32>, !stablehlo.token)
                    %2 = stablehlo.add %arg0, %1#0 : tensor<2x1xi32>
                    %3 = stablehlo.after_all  : !stablehlo.token
                    %4 = \"stablehlo.send\"(%2, %3) <{\
                      channel_handle = #stablehlo.channel_handle<handle = 2, type = 2>, \
                      is_host_transfer = true\
                    }> : (tensor<2x1xi32>, !stablehlo.token) -> !stablehlo.token
                    return %2 : tensor<2x1xi32>
                  }
                }
            "},
        };
        Program::Mlir { bytecode: module.as_bytes().to_vec() }
    }

    fn test_compilation_options() -> CompilationOptions {
        CompilationOptions {
            argument_layouts: Vec::new(),
            parameter_is_tupled_arguments: false,
            executable_build_options: Some(ExecutableCompilationOptions {
                device_ordinal: -1,
                replica_count: 1,
                partition_count: 1,
                ..Default::default()
            }),
            compile_portable_executable: false,
            profile_version: 0,
            individually_defined_output_indices: Vec::new(),
            serialized_multi_slice_configuration: Vec::new(),
            environment_option_overrides: HashMap::new(),
            target_config: None,
            allow_in_place_mlir_modification: false,
            matrix_unit_operand_precision: Precision::Default as i32,
            ..Default::default()
        }
    }

    #[test]
    fn test_null_pointer_handling() {
        let api = test_cpu_plugin().api();
        let client = std::ptr::NonNull::<crate::clients::ffi::PJRT_Client>::dangling().as_ptr();
        let loaded_executable = std::ptr::NonNull::<crate::programs::ffi::PJRT_LoadedExecutable>::dangling().as_ptr();
        assert!(matches!(
            unsafe { Executable::from_c_api(std::ptr::null_mut(), api) },
            Err(Error::InvalidArgument { message, .. })
                if message == "the provided PJRT executable handle is a null pointer",
        ));
        assert!(matches!(
            unsafe { LoadedExecutable::from_c_api(std::ptr::null_mut(), api, client) },
            Err(Error::InvalidArgument { message, .. })
                if message == "the provided PJRT loaded executable handle is a null pointer",
        ));
        assert!(matches!(
            unsafe { LoadedExecutable::from_c_api(loaded_executable, api, std::ptr::null_mut()) },
            Err(Error::InvalidArgument { message, .. })
                if message == "the provided PJRT client handle is a null pointer",
        ));
        assert!(matches!(
            unsafe { ExecutionContext::from_c_api(std::ptr::null_mut(), api) },
            Err(Error::InvalidArgument { message, .. })
                if message == "the provided PJRT execute context handle is a null pointer",
        ));
        let mut extension_handle = multi_slice::ffi::PJRT_MultiSlice_Extension {
            base: crate::ffi::PJRT_Extension_Base {
                struct_size: size_of::<multi_slice::ffi::PJRT_MultiSlice_Extension>(),
                extension_type: crate::ffi::PJRT_Extension_Type_MultiSlice,
                next: std::ptr::null_mut(),
            },
            PJRT_MultiSlice_Config_Destroy: None,
            PJRT_MultiSlice_Config_NumSlices: None,
            PJRT_MultiSlice_Config_SliceId: None,
            PJRT_MultiSlice_Config_NumDevicesPerSlice: None,
            PJRT_MultiSlice_Config_Serialize: None,
        };
        let extension = unsafe { MultiSliceExtension::from_c_api(&mut extension_handle.base as *mut _, api).unwrap() };
        assert!(matches!(
            unsafe { MultiSliceConfig::from_c_api(std::ptr::null_mut(), extension) },
            Err(Error::InvalidArgument { message, .. })
                if message == "the provided PJRT multi-slice config handle is a null pointer",
        ));
    }

    #[test]
    fn test_program_code_and_format() {
        let program = test_program(false, false);
        assert_eq!(program.format().to_str().unwrap(), "mlir");
        assert!(!program.code().is_empty());
    }

    #[test]
    fn test_client_compile() {
        test_for_each_platform!(|_plugin, client, platform| {
            let client_addressable_devices = client.addressable_devices().unwrap();
            let program = test_program(false, false);
            let options = test_compilation_options();
            let loaded_executable = client.compile(&program, &options).unwrap();
            let executable_addressable_devices = loaded_executable.addressable_devices().unwrap();
            assert_eq!(executable_addressable_devices, client_addressable_devices[..1]);
            match platform {
                TestPlatform::Mps => {
                    assert!(matches!(
                        loaded_executable.addressable_device_logical_ids(),
                        Err(Error::Unimplemented { .. }),
                    ));
                }
                _ => assert_eq!(loaded_executable.addressable_device_logical_ids(), Ok(vec![(0, 0)])),
            };
            assert_eq!(
                loaded_executable.device_assignment(),
                Ok(DeviceAssignment { replica_count: 1, computation_count: 1, assignment: vec![0] }),
            );
            let executable = loaded_executable.executable().unwrap();
            match platform {
                TestPlatform::Mps => {
                    assert_eq!(executable.name().unwrap(), "mps_executable");
                    assert_eq!(executable.replica_count(), Ok(1));
                    assert_eq!(executable.computation_count(), Ok(1));
                    assert_eq!(executable.output_count(), Ok(1));
                    assert_eq!(executable.output_element_types(), Ok(vec![BufferType::F32]));
                    assert_eq!(executable.output_dimensions(), Ok(vec![vec![]]));
                    assert!(matches!(executable.input_memory_kinds(), Err(Error::Unimplemented { .. })));
                    assert_eq!(executable.output_memory_kinds().unwrap(), vec!["device"]);
                    assert!(matches!(executable.generated_code_size_in_bytes(), Err(Error::Unavailable { .. })));
                    assert_eq!(executable.cost_analysis().map(|analysis| analysis.is_empty()), Ok(true));
                    assert_eq!(executable.fingerprint().unwrap(), "mps_exec_fingerprint");
                    assert!(matches!(executable.compilation_options(), Err(Error::Unimplemented { .. })));
                    assert!(matches!(executable.optimized_program(), Err(Error::Unimplemented { .. })));
                    assert!(matches!(executable.memory_statistics(), Err(Error::Unimplemented { .. })));
                    assert!(matches!(executable.serialize(), Err(Error::Unimplemented { .. })));
                }
                _ => {
                    assert_eq!(executable.name().unwrap(), "main");
                    assert_eq!(executable.replica_count(), Ok(1));
                    assert_eq!(executable.computation_count(), Ok(1));
                    assert_eq!(executable.output_count(), Ok(1));
                    assert_eq!(executable.output_element_types(), Ok(vec![BufferType::I32]));
                    assert_eq!(executable.output_dimensions(), Ok(vec![vec![2, 1]]));

                    // The CPU plugin reports a valid zero code size but does not expose cost analysis.
                    let input_memory_kinds = executable.input_memory_kinds();
                    let output_memory_kinds = executable.output_memory_kinds();
                    assert_eq!(input_memory_kinds.unwrap(), vec!["device", "device"]);
                    assert_eq!(output_memory_kinds.unwrap(), vec!["device"]);
                    match platform {
                        TestPlatform::Cpu => {
                            assert_eq!(executable.generated_code_size_in_bytes(), Ok(0));
                            assert!(matches!(executable.cost_analysis(), Err(Error::Unimplemented { .. })));
                        }
                        _ => {
                            let generated_code_size = executable.generated_code_size_in_bytes();
                            assert!(generated_code_size.is_ok(), "{generated_code_size:?}");
                            assert!(executable.cost_analysis().is_ok());
                        }
                    }

                    assert!(executable.fingerprint().is_ok());
                    assert!(executable.compilation_options().is_ok());
                    assert!(matches!(executable.optimized_program(), Ok(Program::HloWithConfig { .. })));
                    assert!(executable.memory_statistics().is_ok());
                    assert!(executable.serialize().is_ok());
                }
            };
        });
    }

    #[test]
    fn test_client_load() {
        test_for_each_platform!(|plugin, client, platform| {
            let topology = client.topology().unwrap();
            let program = test_program(false, false);
            let options = test_compilation_options();

            // Test using an Ahead-Of-Time (AOT)-compiled executable which goes through the main code path.
            let executable = plugin.compile(&program, &topology, &options);
            match platform {
                TestPlatform::Mps => assert!(executable.is_err()),
                _ => {
                    let executable = executable.unwrap();
                    let loaded_executable = client.load_executable(&executable, Some(&options)).unwrap();
                    assert_eq!(loaded_executable.addressable_device_logical_ids(), Ok(vec![(0, 0)]),);
                    assert_eq!(
                        loaded_executable.device_assignment(),
                        Ok(DeviceAssignment { replica_count: 1, computation_count: 1, assignment: vec![0] }),
                    );
                    let executable_from_loaded_executable = loaded_executable.executable().unwrap();
                    // PJRT augments layouts and debug options while preserving the supplied compilation settings.
                    let loaded_options = executable_from_loaded_executable.compilation_options().unwrap();
                    assert_eq!(loaded_options.profile_version, options.profile_version);
                    assert_eq!(loaded_options.compile_portable_executable, options.compile_portable_executable);
                    assert_eq!(loaded_options.parameter_is_tupled_arguments, options.parameter_is_tupled_arguments);
                    let loaded_build_options = loaded_options.executable_build_options.unwrap();
                    let build_options = options.executable_build_options.as_ref().unwrap();
                    assert_eq!(loaded_build_options.replica_count, build_options.replica_count);
                    assert_eq!(loaded_build_options.partition_count, build_options.partition_count);
                    assert_eq!(executable_from_loaded_executable.name(), executable.name());
                    assert_eq!(executable_from_loaded_executable.replica_count(), executable.replica_count());
                    assert_eq!(executable_from_loaded_executable.computation_count(), executable.computation_count());
                    assert_eq!(executable_from_loaded_executable.output_count(), executable.output_count());
                    assert_eq!(
                        executable_from_loaded_executable.output_element_types(),
                        executable.output_element_types(),
                    );
                    assert_eq!(executable_from_loaded_executable.output_dimensions(), executable.output_dimensions());
                }
            };

            // Test reloading a Just-In-Time (JIT)-compiled executable.
            let loaded_executable = client.compile(&program, &options).unwrap();
            let executable = loaded_executable.executable().unwrap();
            let loaded_executable_from_executable = client.load_executable(&executable, Some(&options));
            match platform {
                TestPlatform::Mps => {
                    assert!(matches!(loaded_executable_from_executable, Err(Error::Unimplemented { .. })));
                }
                _ => {
                    let loaded_executable_from_executable = loaded_executable_from_executable.unwrap();
                    assert_eq!(
                        loaded_executable_from_executable.addressable_devices(),
                        loaded_executable.addressable_devices(),
                    );
                    assert_eq!(
                        loaded_executable_from_executable.addressable_device_logical_ids(),
                        loaded_executable.addressable_device_logical_ids(),
                    );
                    assert_eq!(
                        loaded_executable_from_executable.device_assignment(),
                        loaded_executable.device_assignment(),
                    );
                    let executable_from_loaded_executable = loaded_executable_from_executable.executable().unwrap();
                    assert_eq!(executable_from_loaded_executable.name(), executable.name());
                    assert_eq!(executable_from_loaded_executable.replica_count(), executable.replica_count());
                    assert_eq!(executable_from_loaded_executable.computation_count(), executable.computation_count());
                    assert_eq!(executable_from_loaded_executable.output_count(), executable.output_count());
                    assert_eq!(
                        executable_from_loaded_executable.output_element_types(),
                        executable.output_element_types(),
                    );
                    assert_eq!(executable_from_loaded_executable.output_dimensions(), executable.output_dimensions());
                    match platform {
                        TestPlatform::Cpu | TestPlatform::Cuda12 | TestPlatform::Cuda13 => {
                            assert_eq!(executable_from_loaded_executable.generated_code_size_in_bytes(), Ok(0));
                        }
                        _ => assert!(matches!(
                            executable_from_loaded_executable.generated_code_size_in_bytes(),
                            Err(Error::Unavailable { .. }),
                        )),
                    }
                    assert_eq!(executable_from_loaded_executable.fingerprint(), executable.fingerprint());
                    let compiled_options = executable.compilation_options().unwrap();
                    assert_eq!(executable_from_loaded_executable.compilation_options(), Ok(compiled_options));

                    // The loaded executable optimized program and memory statistics
                    // are not guaranteed to match the original.
                    assert!(executable_from_loaded_executable.optimized_program().is_ok());
                    assert!(executable_from_loaded_executable.memory_statistics().is_ok());
                    match platform {
                        TestPlatform::Cpu => assert!(matches!(
                            executable_from_loaded_executable.cost_analysis(),
                            Err(Error::Unimplemented { .. }),
                        )),
                        TestPlatform::Cuda12 | TestPlatform::Cuda13 => {
                            assert!(!executable_from_loaded_executable.cost_analysis().unwrap().is_empty());
                        }
                        _ => assert!(executable_from_loaded_executable.cost_analysis().is_err()),
                    }
                }
            };
        });
    }

    #[test]
    fn test_client_deserialize_and_load_executable() {
        test_for_each_platform!(|_plugin, client, platform| {
            let program = test_program(false, false);
            let options = test_compilation_options();
            let load_options = LoadOptions::default();
            match platform {
                TestPlatform::Mps => {
                    assert!(matches!(
                        client.deserialize_and_load_executable(&[], Some(&options), &load_options),
                        Err(Error::Unimplemented { .. }),
                    ));
                }
                _ => {
                    let loaded_executable = client.compile(&program, &options).unwrap();
                    let executable = loaded_executable.executable().unwrap();
                    let serialized_executable = executable.serialize().unwrap();
                    let serialized_executable = serialized_executable.data();
                    let deserialized_loaded_executable = client
                        .deserialize_and_load_executable(serialized_executable, Some(&options), &load_options)
                        .unwrap();
                    assert_eq!(
                        deserialized_loaded_executable.addressable_devices(),
                        loaded_executable.addressable_devices(),
                    );
                    assert_eq!(
                        deserialized_loaded_executable.device_assignment(),
                        loaded_executable.device_assignment()
                    );
                    let deserialized_executable = deserialized_loaded_executable.executable().unwrap();
                    assert_eq!(deserialized_executable.name(), executable.name());
                    assert_eq!(deserialized_executable.replica_count(), executable.replica_count());
                    assert_eq!(deserialized_executable.computation_count(), executable.computation_count());
                    assert_eq!(deserialized_executable.output_count(), executable.output_count());
                    assert_eq!(deserialized_executable.output_element_types(), executable.output_element_types());
                    assert_eq!(deserialized_executable.output_dimensions(), executable.output_dimensions());
                    assert_eq!(deserialized_executable.output_memory_kinds(), executable.output_memory_kinds());
                    assert_eq!(
                        deserialized_executable.generated_code_size_in_bytes(),
                        executable.generated_code_size_in_bytes(),
                    );
                    assert_eq!(deserialized_executable.fingerprint(), executable.fingerprint());
                    assert_eq!(deserialized_executable.compilation_options(), Ok(options));
                    // The deserialized executable optimized program and memory statistics
                    // are not guaranteed to match the original.
                    assert!(deserialized_executable.optimized_program().is_ok());
                    assert!(deserialized_executable.memory_statistics().is_ok());
                    assert_eq!(deserialized_executable.cost_analysis(), executable.cost_analysis());
                }
            }
        });
    }

    #[test]
    fn test_load_options() {
        let options = LoadOptions::default();
        let handle = options.to_c_api();
        assert_eq!(handle.struct_size, size_of::<ffi::PJRT_LoadOptions>());
        assert!(handle.computation_origin.is_null());
        assert_eq!(handle.computation_origin_size, 0);
        assert!(handle.multi_slice_config.is_null());

        let options = LoadOptions { computation_origin: Some(vec![0, 1, 2]), ..LoadOptions::default() };
        let handle = options.to_c_api();
        assert_eq!(handle.struct_size, size_of::<ffi::PJRT_LoadOptions>());
        assert_eq!(unsafe { slice_from_c_api(handle.computation_origin, handle.computation_origin_size) }, &[0, 1, 2]);
        assert!(handle.multi_slice_config.is_null());

        let mut extension_handle = multi_slice::ffi::PJRT_MultiSlice_Extension {
            base: crate::ffi::PJRT_Extension_Base {
                struct_size: size_of::<multi_slice::ffi::PJRT_MultiSlice_Extension>(),
                extension_type: crate::ffi::PJRT_Extension_Type_MultiSlice,
                next: std::ptr::null_mut(),
            },
            PJRT_MultiSlice_Config_Destroy: None,
            PJRT_MultiSlice_Config_NumSlices: None,
            PJRT_MultiSlice_Config_SliceId: None,
            PJRT_MultiSlice_Config_NumDevicesPerSlice: None,
            PJRT_MultiSlice_Config_Serialize: None,
        };
        let extension = unsafe {
            MultiSliceExtension::from_c_api(&mut extension_handle.base as *mut _, test_cpu_plugin().api()).unwrap()
        };
        unsafe extern "C" fn is_unique(config: *const ffi::PJRT_MultiSlice_Config) -> bool {
            !config.is_null()
        }

        let table = ffi::PJRT_MultiSlice_Config_FunctionTable {
            struct_size: size_of::<ffi::PJRT_MultiSlice_Config_FunctionTable>(),
            extension_start: std::ptr::null_mut(),
            instance_struct_size: size_of::<ffi::PJRT_MultiSlice_Config>(),
            inc_ref: None,
            dec_ref: None,
            is_unique: Some(is_unique),
        };
        let mut config_handle = ffi::PJRT_MultiSlice_Config { vtable: &table };
        let config_handle = &raw mut config_handle;
        let config = ManuallyDrop::new(unsafe { MultiSliceConfig::from_c_api(config_handle, extension).unwrap() });
        assert_eq!(config.is_unique(), Ok(true));

        let options = LoadOptions { computation_origin: None, multi_slice_config: Some(&*config) };
        let handle = options.to_c_api();
        assert!(handle.computation_origin.is_null());
        assert_eq!(handle.computation_origin_size, 0);
        assert_eq!(handle.multi_slice_config, config_handle);
    }

    #[test]
    fn test_plugin_compile() {
        test_for_each_platform!(|plugin, client, platform| {
            let topology = client.topology().unwrap();
            let program = test_program(false, false);
            let options = test_compilation_options();
            let executable = plugin.compile(&program, &topology, &options);
            match platform {
                TestPlatform::Mps => assert!(executable.is_err()),
                _ => {
                    let executable = executable.unwrap();
                    assert_eq!(executable.name().unwrap(), "main");
                    assert_eq!(executable.replica_count(), Ok(1));
                    assert_eq!(executable.computation_count(), Ok(1));
                    assert_eq!(executable.output_count(), Ok(1));
                    assert_eq!(executable.output_element_types(), Ok(vec![BufferType::I32]));
                    assert_eq!(executable.output_dimensions(), Ok(vec![vec![2, 1]]));
                    let output_memory_kinds = executable.output_memory_kinds();
                    assert_eq!(output_memory_kinds.unwrap(), vec!["device"]);
                    match platform {
                        TestPlatform::Cpu | TestPlatform::Cuda12 | TestPlatform::Cuda13 => {
                            assert_eq!(executable.generated_code_size_in_bytes(), Ok(0));
                        }
                        _ => {
                            assert!(matches!(executable.generated_code_size_in_bytes(), Err(Error::Unavailable { .. })))
                        }
                    }
                    assert!(executable.fingerprint().is_ok());
                    assert!(executable.compilation_options().is_ok());
                    assert!(matches!(executable.optimized_program(), Ok(Program::HloWithConfig { .. })));
                    assert!(executable.memory_statistics().is_ok());
                    match platform {
                        TestPlatform::Cpu => assert!(matches!(
                            executable.cost_analysis(),
                            Err(Error::Unimplemented { message, .. })
                                if message == "GetCostAnalysis is not implemented.",
                        )),
                        TestPlatform::Cuda12 | TestPlatform::Cuda13 => assert!(matches!(
                            executable.cost_analysis(),
                            Err(Error::Unimplemented { message, .. })
                                if message == "GetCostAnalysis is not supported.",
                        )),
                        _ => assert!(executable.cost_analysis().is_err()),
                    }
                    assert!(executable.serialize().is_ok());
                }
            };
        });
    }

    #[test]
    fn test_executable_try_clone() {
        let client = test_cpu_client();
        let loaded = client.compile(&test_program(false, false), &test_compilation_options()).unwrap();
        let executable = Executable::try_from(loaded).unwrap();

        // A plugin predating the function table must be rejected even if the handle happens to contain one.
        let mut table = Box::new(unsafe { std::ptr::read(executable.api().to_c_api()) });
        table.pjrt_api_version.minor_version = 120;
        let api = unsafe { Api::from_c_api(&*table) }.unwrap();
        let alias = ManuallyDrop::new(unsafe { Executable::from_c_api(executable.handle, api).unwrap() });
        assert!(matches!(
            alias.try_clone(),
            Err(Error::MissingFunction { function_name: "PJRT_Executable_FunctionTable::inc_ref", .. }),
        ));

        // Once the loaded executable and original reference are gone, the clone is the only owner.
        let cloned = executable.try_clone().unwrap();
        assert_eq!(cloned.handle, executable.handle);
        drop(executable);
        assert_eq!(cloned.name().unwrap(), "main");
    }

    #[test]
    fn test_loaded_executable_is_owned_by() {
        let client = test_cpu_client();
        let other_client = test_cpu_client();
        let executable = client.compile(&test_program(false, false), &test_compilation_options()).unwrap();
        assert!(executable.is_owned_by(&client));
        assert!(!executable.is_owned_by(&other_client));
    }

    #[test]
    fn test_loaded_executable_delete() {
        test_for_each_platform!(|_plugin, client, _platform| {
            let program = test_program(false, false);
            let options = test_compilation_options();
            let loaded_executable = client.compile(&program, &options).unwrap();
            assert_eq!(loaded_executable.is_deleted(), Ok(false));
            assert!(unsafe { loaded_executable.delete() }.is_ok());
            assert_eq!(loaded_executable.is_deleted(), Ok(true));
        });
    }

    #[test]
    fn test_loaded_executable_execute() {
        test_for_each_platform!(|_plugin, client, _platform| {
            let program = test_program(false, false);
            let options = test_compilation_options();
            let executable = client.compile(&program, &options).unwrap();
            let device = executable.addressable_devices().unwrap()[0].clone();

            // Create the first input tensor: `[7, -1]`.
            let mut lhs_bytes = Vec::with_capacity(8);
            lhs_bytes.extend_from_slice(&7i32.to_ne_bytes());
            lhs_bytes.extend_from_slice(&(-1i32).to_ne_bytes());
            let lhs_bytes = lhs_bytes.as_slice();
            let lhs_buffer = client.buffer(lhs_bytes, BufferType::I32, [2, 1], None, device.clone(), None).unwrap();

            // Create the second input tensor: `[35, -41]`.
            let mut rhs_bytes = Vec::with_capacity(8);
            rhs_bytes.extend_from_slice(&35i32.to_ne_bytes());
            rhs_bytes.extend_from_slice(&(-41i32).to_ne_bytes());
            let rhs_bytes = rhs_bytes.as_slice();
            let rhs_buffer = client.buffer(rhs_bytes, BufferType::I32, [2, 1], None, device.clone(), None).unwrap();

            // Construct the execution device inputs that consist of our two tensors.
            let inputs = ExecutionDeviceInputs {
                inputs: &[
                    ExecutionInput { buffer: Arc::new(lhs_buffer), donatable: false },
                    ExecutionInput { buffer: Arc::new(rhs_buffer), donatable: false },
                ],
                ..Default::default()
            };

            // Execute the test program using our two input tensors.
            let execution = executable.execute(vec![inputs], vec![], 0, None, None, None, None, &[]).unwrap();

            // Wait for the asynchronous execution to complete through its shared fence. Clones observe the
            // recorded completion result without attempting to consume the PJRT events a second time.
            let cloned_fence = execution.fence().clone();
            let mut outputs = execution.block_until_ready().unwrap();
            assert_eq!(outputs.len(), 1);
            let mut outputs = outputs.remove(0);
            assert_eq!(cloned_fence.is_ready(), Ok(true));
            cloned_fence.block_until_ready().unwrap();
            let output = outputs.outputs.remove(0);

            // Copy the contents of the output buffer to the host.
            let output_bytes = output.copy_to_host(None).unwrap().r#await().unwrap();

            // Assert that the output buffer contains the expected value.
            let mut expected_output_bytes = Vec::with_capacity(8);
            expected_output_bytes.extend_from_slice(&42i32.to_ne_bytes());
            expected_output_bytes.extend_from_slice(&(-42i32).to_ne_bytes());
            assert_eq!(output_bytes, expected_output_bytes);
        });
    }

    #[test]
    fn test_loaded_executable_execute_retries_failed_execution_count_queries() {
        let client = test_cpu_client();
        let executable = client.compile(&test_program(false, false), &test_compilation_options()).unwrap();
        let device = executable.addressable_devices().unwrap()[0].clone();
        let bytes = [1i32, 2i32].iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>();
        let buffer = Arc::new(client.buffer(bytes.as_slice(), BufferType::I32, [2, 1], None, device, None).unwrap());
        let inputs = [
            ExecutionInput { buffer: Arc::clone(&buffer), donatable: false },
            ExecutionInput { buffer, donatable: false },
        ];

        // Alias the executable through an API table whose addressable-device query is missing, so that the first
        // execution fails to query its counts. The alias is never dropped because it does not own the handle.
        let mut table = Box::new(unsafe { std::ptr::read(client.api().to_c_api()) });
        table.PJRT_LoadedExecutable_AddressableDevices = None;
        let failing_api = unsafe { crate::Api::from_c_api(&*table) }.unwrap();
        let mut alias = ManuallyDrop::new(LoadedExecutable {
            handle: executable.handle,
            api: failing_api,
            client: executable.client,
            execution_counts: OnceLock::new(),
            owner: PhantomData,
        });
        assert!(matches!(
            alias.execute(vec![ExecutionDeviceInputs::from(&inputs[..])], vec![], 0, None, None, None, None, &[]),
            Err(Error::MissingFunction { .. }),
        ));
        assert_eq!(alias.execution_counts.get(), None);

        // Failed queries are not cached, so a later execution retries them and caches the successful result.
        alias.api = executable.api;
        let execution = alias
            .execute(vec![ExecutionDeviceInputs::from(&inputs[..])], vec![], 0, None, None, None, None, &[])
            .unwrap();
        assert_eq!(execution.block_until_ready().unwrap().len(), 1);
        assert_eq!(alias.execution_counts.get(), Some(&(1, 1)));
        drop(table);
    }

    #[test]
    fn test_loaded_executable_execute_retains_context_until_completion() {
        let client = test_cpu_client();
        let mut table = Box::new(unsafe { std::ptr::read(client.api().to_c_api()) });
        table.PJRT_LoadedExecutable_Execute = Some(submit_controlled_events);
        table.PJRT_ExecuteContext_Destroy = Some(destroy_counted_context);
        let api = unsafe { Api::from_c_api(&*table) }.unwrap();
        let executable = controlled_executable(&client, api, 1, 0);
        let drops = Arc::new(AtomicUsize::new(0));
        let mut completions = control_submission_events(api, 1);
        let execution = executable
            .execute(
                vec![ExecutionDeviceInputs::default()],
                vec![],
                0,
                Some(counted_context(api, &drops)),
                None,
                None,
                None,
                &[],
            )
            .unwrap();
        let fence = execution.fence().clone();
        drop(execution);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(fence.is_ready(), Ok(false));
        completions.remove(0).set(None);
        fence.block_until_ready().unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_loaded_executable_execute_waits_after_output_error() {
        let client = test_cpu_client();
        let mut table = Box::new(unsafe { std::ptr::read(client.api().to_c_api()) });
        table.PJRT_LoadedExecutable_Execute = Some(submit_controlled_events);
        table.PJRT_ExecuteContext_Destroy = Some(destroy_counted_context);
        let api = unsafe { Api::from_c_api(&*table) }.unwrap();
        let executable = controlled_executable(&client, api, 2, 1);
        let drops = Arc::new(AtomicUsize::new(0));
        let mut completions = control_submission_events(api, 2);
        let second = completions.pop().unwrap();
        let first = completions.pop().unwrap();
        let (returned, returned_receiver) = mpsc::channel();
        std::thread::scope(|threads| {
            let worker_drops = Arc::clone(&drops);
            threads.spawn(move || {
                // The null output handles fail conversion only after submission, so `execute` must keep the context
                // alive and stay blocked until both devices complete.
                assert!(matches!(
                    returned_receiver.recv_timeout(Duration::from_millis(100)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ));
                first.set(Some(Error::aborted("first device failed")));
                assert!(matches!(
                    returned_receiver.recv_timeout(Duration::from_millis(100)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ));
                assert_eq!(worker_drops.load(Ordering::SeqCst), 0);
                second.set(None);
                returned_receiver.recv_timeout(Duration::from_secs(5)).unwrap();
                assert_eq!(worker_drops.load(Ordering::SeqCst), 1);
            });
            let result = executable.execute(
                vec![ExecutionDeviceInputs::default(), ExecutionDeviceInputs::default()],
                vec![],
                0,
                Some(counted_context(api, &drops)),
                None,
                None,
                None,
                &[],
            );
            assert!(
                matches!(result, Err(Error::InvalidArgument { message, .. }) if message == "the provided PJRT buffer handle is a null pointer")
            );
            returned.send(()).unwrap();
        });
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_loaded_executable_execute_rejects_unobservable_context() {
        let client = test_cpu_client();
        let mut table = Box::new(unsafe { std::ptr::read(client.api().to_c_api()) });
        table.PJRT_LoadedExecutable_Execute = None;
        table.PJRT_ExecuteContext_Destroy = Some(destroy_counted_context);
        table.PJRT_Event_OnReady = None;
        table.PJRT_Event_Await = None;
        let api = unsafe { Api::from_c_api(&*table) }.unwrap();
        let executable = controlled_executable(&client, api, 1, 0);
        let drops = Arc::new(AtomicUsize::new(0));
        let result = executable.execute(
            vec![ExecutionDeviceInputs::default()],
            vec![],
            0,
            Some(counted_context(api, &drops)),
            None,
            None,
            None,
            &[],
        );
        assert!(matches!(result, Err(Error::MissingFunction { function_name: "PJRT_Event_Await", .. })));
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // Ordinary execution without native owners does not impose this additional completion capability admission.
        let result = executable.execute(vec![ExecutionDeviceInputs::default()], vec![], 0, None, None, None, None, &[]);
        assert!(matches!(result, Err(Error::MissingFunction { function_name: "PJRT_LoadedExecutable_Execute", .. })));

        // A failure before native submission destroys the context before returning.
        table.PJRT_Event_Await = unsafe { (*client.api().to_c_api()).PJRT_Event_Await };
        let result = executable.execute(
            vec![ExecutionDeviceInputs::default()],
            vec![],
            0,
            Some(counted_context(api, &drops)),
            None,
            None,
            None,
            &[],
        );
        assert!(matches!(result, Err(Error::MissingFunction { function_name: "PJRT_LoadedExecutable_Execute", .. })));
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn test_loaded_executable_submit() {
        let client = test_cpu_client();
        let mut table = Box::new(unsafe { std::ptr::read(client.api().to_c_api()) });
        table.PJRT_LoadedExecutable_Execute = Some(submit_controlled_events);
        table.PJRT_ExecuteContext_Destroy = Some(destroy_counted_context);
        let api = unsafe { Api::from_c_api(&*table) }.unwrap();
        let executable = controlled_executable(&client, api, 2, 1);
        let drops = Arc::new(AtomicUsize::new(0));

        // A rejected submission produces no execution and releases the context immediately.
        let rejected = executable.submit(vec![], vec![], 0, Some(counted_context(api, &drops)), None, None, None, &[]);
        assert!(matches!(
            rejected,
            Err(Error::InvalidArgument { message, .. })
                if message == "expected inputs for 2 device(s) but got inputs for 0 device(s)",
        ));
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // The native launch succeeds with null outputs. The conversion and completion failures remain distinct.
        let mut completions = control_submission_events(api, 2);
        completions.pop().unwrap().set(Some(Error::aborted("device failed")));
        completions.pop().unwrap().set(None);
        let execution = executable
            .submit(
                vec![ExecutionDeviceInputs::default(), ExecutionDeviceInputs::default()],
                vec![],
                0,
                Some(counted_context(api, &drops)),
                None,
                None,
                None,
                &[],
            )
            .unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 2);
        assert!(matches!(
            execution.output(),
            Err(Error::InvalidArgument { message, .. })
                if message == "the provided PJRT buffer handle is a null pointer",
        ));
        assert!(matches!(
            execution.fence().is_ready(),
            Err(Error::Aborted { message, .. }) if message == "device failed",
        ));

        // No caller retains the execution or fence. Even with no output handles, the native context must outlive
        // both devices, including the one that completes after its peer fails.
        let executable = controlled_executable(&client, api, 2, 0);
        let mut completions = control_submission_events(api, 2);
        let execution = executable
            .submit(
                vec![ExecutionDeviceInputs::default(), ExecutionDeviceInputs::default()],
                vec![],
                0,
                Some(counted_context(api, &drops)),
                None,
                None,
                None,
                &[],
            )
            .unwrap();
        let (finished, result) = mpsc::channel();
        execution.fence().on_ready(move |outcome| finished.send(outcome).unwrap());
        let outputs = execution.into_output().unwrap();
        assert_eq!(outputs.len(), 2);
        assert!(outputs.iter().all(|device| device.outputs.is_empty()));
        completions.pop().unwrap().set(Some(Error::aborted("device failed")));
        assert_eq!(drops.load(Ordering::SeqCst), 2);
        completions.pop().unwrap().set(None);
        assert!(matches!(
            result.recv_timeout(Duration::from_secs(5)).unwrap(),
            Err(Error::Aborted { message, .. }) if message == "device failed",
        ));
        assert_eq!(drops.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn test_donate_borrowed_device_buffer() {
        let client = test_cpu_client();
        let program = Program::Mlir {
            bytecode: indoc! {"
                module {
                  func.func @main(%input: tensor<4xi32> {tf.aliasing_output = 0 : i64}) -> tensor<4xi32> {
                    %one = stablehlo.constant dense<1> : tensor<4xi32>
                    %result = stablehlo.add %input, %one : tensor<4xi32>
                    return %result : tensor<4xi32>
                  }
                }
            "}
            .as_bytes()
            .to_vec(),
        };
        let executable = client.compile(&program, &test_compilation_options()).unwrap();
        let device = executable.addressable_devices().unwrap()[0].clone();
        for is_mutable in [false, true] {
            let owner = client.buffer(&[0u8; 16], BufferType::I32, [4], None, device.clone(), None).unwrap();
            owner.ready().unwrap().r#await().unwrap();
            let ptr = unsafe { owner.as_ptr() }.unwrap();
            let view = unsafe {
                client.borrowed_on_device_buffer_with_mutability(
                    ptr,
                    move || drop(owner),
                    BufferSpecification::new(BufferType::I32, [4]),
                    device.clone(),
                    None,
                    is_mutable,
                )
            }
            .unwrap();
            let inputs = [ExecutionInput { buffer: Arc::new(view), donatable: true }];
            let outputs = executable
                .execute(vec![ExecutionDeviceInputs::from(inputs.as_slice())], vec![], 0, None, None, None, None, &[])
                .unwrap()
                .block_until_ready()
                .unwrap();
            let output = &outputs[0].outputs[0];
            assert_eq!(unsafe { output.as_ptr() }.unwrap() == ptr, is_mutable);
            assert_eq!(output.copy_to_host(None).unwrap().r#await().unwrap(), 1i32.to_ne_bytes().repeat(4));
        }
    }

    #[test]
    fn test_loaded_executable_execute_with_native_token() {
        let client = test_cpu_client();
        let program = Program::Mlir {
            bytecode: indoc! {"
                module {
                  func.func @main(%token: !stablehlo.token) -> !stablehlo.token {
                    %result = stablehlo.after_all %token : !stablehlo.token
                    return %result : !stablehlo.token
                  }
                }
            "}
            .as_bytes()
            .to_vec(),
        };
        let executable = client.compile(&program, &test_compilation_options()).unwrap();
        let initial_program = Program::Mlir {
            bytecode: indoc! {"
                module {
                  func.func @main() -> !stablehlo.token {
                    %result = stablehlo.after_all : !stablehlo.token
                    return %result : !stablehlo.token
                  }
                }
            "}
            .as_bytes()
            .to_vec(),
        };
        let initial = client.compile(&initial_program, &test_compilation_options()).unwrap();
        let mut initial_outputs = initial
            .execute(vec![ExecutionDeviceInputs::default()], vec![], 0, None, None, None, None, &[])
            .unwrap()
            .block_until_ready()
            .unwrap();
        let token = initial_outputs.remove(0).outputs.remove(0);
        assert_eq!(token.element_type(), Ok(BufferType::Token));
        let inputs = [ExecutionInput { buffer: Arc::new(token), donatable: false }];
        let execution = executable
            .execute(vec![ExecutionDeviceInputs::from(inputs.as_slice())], vec![], 0, None, None, None, None, &[])
            .unwrap();
        let mut outputs = execution.block_until_ready().unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].outputs.len(), 1);
        let token = outputs.remove(0).outputs.remove(0);
        assert_eq!(token.element_type(), Ok(BufferType::Token));
        assert_eq!(token.ready().unwrap().ready(), Ok(true));
        let inputs = [ExecutionInput { buffer: Arc::new(token), donatable: false }];
        let execution = executable
            .execute(vec![ExecutionDeviceInputs::from(inputs.as_slice())], vec![], 0, None, None, None, None, &[])
            .unwrap();
        assert_eq!(execution.block_until_ready().unwrap()[0].outputs[0].element_type(), Ok(BufferType::Token));
    }

    #[test]
    fn test_loaded_executable_execute_with_native_token_pending_predecessor() {
        // Checks that pending native token carriers prevent a successor effect from overtaking its predecessor.
        let (entered_sender, entered_receiver) = mpsc::channel();
        let (release_sender, release_receiver) = mpsc::channel();
        assert!(
            NATIVE_EFFECT_GATE
                .set(NativeEffectGate {
                    entered: entered_sender,
                    release: Mutex::new(release_receiver),
                    invocation: AtomicUsize::new(0),
                })
                .is_ok()
        );

        let client = test_cpu_client();
        eprintln!(
            "native token proof: CPU platform {}, API {:?}",
            client.platform_version().unwrap(),
            test_cpu_plugin().api().version()
        );
        client
            .register_ffi_handler(
                "ryft.test.native_effect_hold",
                client.platform_name().unwrap().as_ref(),
                FfiHandler::from(native_effect as XLA_FFI_Handler),
                FfiHandlerTraits::NONE,
            )
            .unwrap();
        let program = Program::Mlir {
            bytecode: indoc! {r#"
                module {
                  func.func @main(%carrier: !stablehlo.token) -> !stablehlo.token {
                    %effect = stablehlo.custom_call @ryft.test.native_effect_hold(%carrier)
                      {api_version = 4 : i32, backend_config = {}, has_side_effect = true}
                      : (!stablehlo.token) -> !stablehlo.token
                    return %effect : !stablehlo.token
                  }
                }
            "#}
            .as_bytes()
            .to_vec(),
        };
        let executable = client.compile(&program, &test_compilation_options()).unwrap();
        let devices = executable.addressable_devices().unwrap();
        let memory = devices[0].default_memory().unwrap();
        let manager = client
            .host_to_device_transfer_manager(vec![BufferSpecification::new(BufferType::Token, [])], memory)
            .unwrap();
        let initial = manager.retrieve_buffer(0).unwrap();
        assert_eq!(initial.ready().unwrap().ready(), Ok(false));

        // Scoped submitters exercise the real client borrow. Input transfers complete before checking submission
        // timeouts, and the held callback also has a deadline so failure unwinding cannot strand a scoped thread.
        std::thread::scope(|threads| {
            let (first_sender, first_receiver) = mpsc::channel();
            let executable = &executable;
            threads.spawn(move || {
                let inputs = [ExecutionInput { buffer: Arc::new(initial), donatable: false }];
                first_sender
                    .send(executable.execute(
                        vec![ExecutionDeviceInputs::from(inputs.as_slice())],
                        vec![],
                        0,
                        None,
                        None,
                        None,
                        None,
                        &[],
                    ))
                    .unwrap();
            });

            // A pending input gives the CPU a genuine scheduling dependency. Ready-input computations may run
            // inline; the public execution contract does not require every submission to return asynchronously.
            let first = first_receiver.recv_timeout(Duration::from_secs(5));
            manager.transfer_data(0, Arc::new([] as [u8; 0]), 0, true).unwrap().r#await().unwrap();
            let first = first.expect("pending-input submission should return before input readiness").unwrap();
            assert_eq!(entered_receiver.recv_timeout(Duration::from_secs(5)).unwrap(), 0);
            let (mut first_outputs, first_fence) = first.into_parts();
            let carrier = Arc::new(first_outputs.remove(0).outputs.remove(0));
            assert_eq!(carrier.ready().unwrap().ready(), Ok(false));
            assert_eq!(first_fence.is_ready(), Ok(false));

            let (second_sender, second_receiver) = mpsc::channel();
            threads.spawn(move || {
                let inputs = [ExecutionInput { buffer: carrier, donatable: false }];
                second_sender
                    .send(executable.execute(
                        vec![ExecutionDeviceInputs::from(inputs.as_slice())],
                        vec![],
                        0,
                        None,
                        None,
                        None,
                        None,
                        &[],
                    ))
                    .unwrap();
            });
            let second = second_receiver.recv_timeout(Duration::from_secs(5));
            let premature_effect = entered_receiver.recv_timeout(Duration::from_millis(100));
            release_sender.send(()).unwrap();
            let second = second.expect("dependent submission must return before predecessor completion").unwrap();
            assert!(matches!(premature_effect, Err(mpsc::RecvTimeoutError::Timeout)));
            assert_eq!(entered_receiver.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
            first_fence.block_until_ready().unwrap();
            second.fence().block_until_ready().unwrap();
            let output = &second.output()[0].outputs[0];
            assert_eq!(output.element_type().unwrap(), BufferType::Token);
            assert_eq!(output.ready().unwrap().ready(), Ok(true));

            // A failed predecessor must fail its successor without invoking the effect handler.
            let manager = client
                .host_to_device_transfer_manager(vec![BufferSpecification::new(BufferType::Token, [])], memory)
                .unwrap();
            let initial = manager.retrieve_buffer(0).unwrap();
            let (failed_sender, failed_receiver) = mpsc::channel();
            threads.spawn(move || {
                let inputs = [ExecutionInput { buffer: Arc::new(initial), donatable: false }];
                failed_sender
                    .send(executable.execute(
                        vec![ExecutionDeviceInputs::from(inputs.as_slice())],
                        vec![],
                        0,
                        None,
                        None,
                        None,
                        None,
                        &[],
                    ))
                    .unwrap();
            });
            let failed = failed_receiver.recv_timeout(Duration::from_secs(5));
            assert_eq!(manager.set_error(0, Error::aborted("native token predecessor failure")), Ok(()));
            let failed = failed.unwrap().unwrap();
            let failure = failed.fence().block_until_ready();
            assert!(matches!(
                failure,
                Err(Error::Internal { message, .. }) if message.contains("native token predecessor failure"),
            ));
            assert!(matches!(entered_receiver.try_recv(), Err(mpsc::TryRecvError::Empty)));
            assert_eq!(NATIVE_EFFECT_GATE.get().unwrap().invocation.load(Ordering::SeqCst), 2);
        });
    }

    #[test]
    fn test_loaded_executable_drop_pending_effect() {
        const CHILD_ENVIRONMENT: &str = "RYFT_TEST_PENDING_EFFECT_CLIENT_DROP";
        if std::env::var_os(CHILD_ENVIRONMENT).is_none() {
            // Plugin teardown behavior is isolated from the test runner, including native aborts and deadlocks.
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "programs::tests::test_loaded_executable_drop_pending_effect", "--nocapture"])
                .env(CHILD_ENVIRONMENT, "1")
                .spawn()
                .unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(30);
            loop {
                if let Some(status) = child.try_wait().unwrap() {
                    assert!(status.success(), "pending-effect teardown subprocess failed: {status}");
                    return;
                }
                if std::time::Instant::now() >= deadline {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    panic!("pending-effect teardown exceeded its 30-second deadline");
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        let (entered_sender, entered_receiver) = mpsc::channel();
        let (release_sender, release_receiver) = mpsc::channel();
        assert!(
            NATIVE_EFFECT_GATE
                .set(NativeEffectGate {
                    entered: entered_sender,
                    release: Mutex::new(release_receiver),
                    invocation: AtomicUsize::new(0),
                })
                .is_ok()
        );
        let client = test_cpu_client();
        client
            .register_ffi_handler(
                "ryft.test.native_effect_hold",
                client.platform_name().unwrap().as_ref(),
                FfiHandler::from(native_effect as XLA_FFI_Handler),
                FfiHandlerTraits::NONE,
            )
            .unwrap();
        let (dropped_sender, dropped_receiver) = mpsc::channel();
        std::thread::scope(|threads| {
            let fence = {
                let program = Program::Mlir {
                    bytecode: indoc! {r#"
                        module {
                          func.func @main(%carrier: !stablehlo.token) -> !stablehlo.token {
                            %effect = stablehlo.custom_call @ryft.test.native_effect_hold(%carrier)
                              {api_version = 4 : i32, backend_config = {}, has_side_effect = true}
                              : (!stablehlo.token) -> !stablehlo.token
                            return %effect : !stablehlo.token
                          }
                        }
                    "#}
                    .as_bytes()
                    .to_vec(),
                };
                let executable = client.compile(&program, &test_compilation_options()).unwrap();
                let devices = client.addressable_devices().unwrap();
                let memory = devices[0].default_memory().unwrap();
                let manager = client
                    .host_to_device_transfer_manager(vec![BufferSpecification::new(BufferType::Token, [])], memory)
                    .unwrap();
                let inputs =
                    [ExecutionInput { buffer: Arc::new(manager.retrieve_buffer(0).unwrap()), donatable: false }];
                let execution = executable
                    .execute(
                        vec![ExecutionDeviceInputs::from(inputs.as_slice())],
                        vec![],
                        0,
                        None,
                        None,
                        None,
                        None,
                        &[],
                    )
                    .unwrap();
                manager.transfer_data(0, Arc::new([] as [u8; 0]), 0, true).unwrap().r#await().unwrap();
                assert_eq!(entered_receiver.recv_timeout(Duration::from_secs(5)).unwrap(), 0);
                let (outputs, fence) = execution.into_parts();
                assert_eq!(fence.is_ready(), Ok(false));
                drop(outputs);
                fence
            };

            // This worker owns only channels. No client, buffer, or client-borrowing reservation escapes the scope.
            let releaser = threads.spawn(move || {
                let dropped_early = match dropped_receiver.recv_timeout(Duration::from_millis(200)) {
                    Ok(()) => true,
                    Err(mpsc::RecvTimeoutError::Timeout) => false,
                    Err(error) => panic!("client-drop observer disconnected: {error}"),
                };
                release_sender.send(()).unwrap();
                if !dropped_early {
                    dropped_receiver.recv_timeout(Duration::from_secs(5)).unwrap();
                }
                dropped_early
            });

            // Every client-borrowing owner has gone away, but the native callback is still held.
            drop(client);
            dropped_sender.send(()).unwrap();
            let dropped_early = releaser.join().unwrap();
            fence.block_until_ready().unwrap();
            eprintln!("CPU client destruction returned before pending effect release: {dropped_early}");
        });
    }

    #[test]
    fn test_execution_fence_join() {
        let client = test_cpu_client();
        let (first, first_promise) = client.event(()).unwrap();
        let (second, second_promise) = client.event(()).unwrap();
        let joined = ExecutionFence::join([ExecutionFence::new(vec![first]), ExecutionFence::new(vec![second])]);
        let expected = Error::aborted("first execution failed");
        first_promise.set(Some(expected.clone())).unwrap();
        assert_eq!(joined.is_ready(), Ok(false));

        second_promise.set(None).unwrap();
        let error = joined.block_until_ready().unwrap_err();
        assert_eq!(error.code(), expected.code());
        assert_eq!(error.message(), expected.message());
        assert_eq!(ExecutionFence::join([]).is_ready(), Ok(true));
    }

    #[test]
    fn test_execution_fence_new_waits_after_failed_callback_registration() {
        let client = test_cpu_client();
        let mut table = Box::new(unsafe { std::ptr::read(client.api().to_c_api()) });
        table.PJRT_Event_OnReady = None;
        let api = unsafe { crate::Api::from_c_api(&*table) }.unwrap();
        let (event, promise) = api.event(()).unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|threads| {
            let (started, waiting) = mpsc::channel();
            let (sender, completed) = mpsc::channel();
            let owner = DropCounter(Arc::clone(&drops));
            threads.spawn(move || {
                started.send(()).unwrap();
                sender.send(ExecutionFence::with_keepalive(vec![event], Some(Box::new(owner)))).unwrap();
            });
            waiting.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(matches!(completed.recv_timeout(Duration::from_millis(100)), Err(mpsc::RecvTimeoutError::Timeout)));
            assert_eq!(drops.load(Ordering::SeqCst), 0);
            promise.set(Some(Error::aborted("test terminal failure"))).unwrap();
            let fence = completed.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(matches!(fence.block_until_ready(), Err(Error::Aborted { .. })));
            assert_eq!(drops.load(Ordering::SeqCst), 1);
        });
        drop(table);
    }

    #[test]
    fn test_execution_fence_new_missing_await_remains_pending() {
        let client = test_cpu_client();
        let mut table = Box::new(unsafe { std::ptr::read(client.api().to_c_api()) });
        table.PJRT_Event_OnReady = None;
        table.PJRT_Event_Await = None;
        let api = unsafe { crate::Api::from_c_api(&*table) }.unwrap();
        let (event, promise) = api.event(()).unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        let fence = ExecutionFence::with_keepalive(vec![event], Some(Box::new(DropCounter(Arc::clone(&drops)))));
        let completed = Arc::new(AtomicBool::new(false));
        let recorded = Arc::clone(&completed);
        fence.on_ready(move |_| recorded.store(true, Ordering::SeqCst));
        assert_eq!(fence.is_ready(), Ok(false));
        assert!(!completed.load(Ordering::SeqCst));
        promise.set(None).unwrap();

        // Without either observation mechanism, even later native completion cannot complete this fence.
        assert_eq!(fence.is_ready(), Ok(false));
        assert!(!completed.load(Ordering::SeqCst));

        // A failed observation path cannot establish that a native owner is safe to release, even after every public
        // fence disappears. This deliberately pins the tiny test owner, just as a real launch would pin its context.
        drop(fence);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_execution_fence_new_native_unimplemented_is_terminal() {
        let client = test_cpu_client();
        let mut table = Box::new(unsafe { std::ptr::read(client.api().to_c_api()) });
        table.PJRT_Event_OnReady = None;
        let api = unsafe { crate::Api::from_c_api(&*table) }.unwrap();
        let (event, promise) = api.event(()).unwrap();
        promise.set(Some(Error::unimplemented("test terminal failure"))).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        assert!(matches!(
            fence.block_until_ready(),
            Err(Error::Unimplemented { message, .. }) if message == "test terminal failure",
        ));
    }

    #[test]
    fn test_execution_fence_without_events_is_immediately_terminal() {
        // A fence that joins no device events is terminal at construction, so readiness polling and blocking both
        // resolve without any asynchronous notification ever arriving.
        let fence = ExecutionFence::new(Vec::new());
        assert_eq!(fence.is_ready(), Ok(true));
        assert_eq!(fence.block_until_ready(), Ok(()));

        // Registering a callback on an already terminal fence delivers it inline on the calling thread, so the
        // recorded result is observable as soon as `on_ready` returns.
        let delivered = Arc::new(Mutex::new(Vec::new()));
        let recorder = Arc::clone(&delivered);
        fence.on_ready(move |result| recorder.lock().unwrap().push(result));
        assert_eq!(*delivered.lock().unwrap(), vec![Ok(())]);
    }

    #[test]
    fn test_execution_fence_of_completed_events_is_immediately_terminal() {
        // Executions whose events all completed successfully before the fence was created need no shared state.
        let client = test_cpu_client();
        let (event, promise) = client.event(()).unwrap();
        promise.set(None).unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        let fence = ExecutionFence::with_keepalive(vec![event], Some(Box::new(DropCounter(Arc::clone(&drops)))));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(fence.state.is_none());
        assert_eq!(fence.is_ready(), Ok(true));
        assert_eq!(fence.clone().block_until_ready(), Ok(()));
        let delivered = Arc::new(Mutex::new(Vec::new()));
        let recorder = Arc::clone(&delivered);
        fence.on_ready(move |result| recorder.lock().unwrap().push(result));
        assert_eq!(*delivered.lock().unwrap(), vec![Ok(())]);

        // One pending event keeps the whole fence pending, even when the other events already completed.
        let (completed_event, completed_promise) = client.event(()).unwrap();
        let (pending_event, pending_promise) = client.event(()).unwrap();
        completed_promise.set(None).unwrap();
        let fence = ExecutionFence::new(vec![completed_event, pending_event]);
        assert!(fence.state.is_some());
        assert_eq!(fence.is_ready(), Ok(false));
        pending_promise.set(None).unwrap();
        assert_eq!(fence.block_until_ready(), Ok(()));
    }

    #[test]
    fn test_execution_fence_is_ready_during_callback_registration() {
        let client = test_cpu_client();
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        let state = fence.state.as_ref().unwrap();
        let (sender, receiver) = mpsc::channel();
        std::thread::scope(|threads| {
            // Simulate a registrar holding the lock. Both pending and completed probes must make progress.
            let registration = state.lock_completion();
            threads.spawn(|| sender.send(fence.is_ready()).unwrap());
            assert_eq!(receiver.recv_timeout(Duration::from_secs(5)), Ok(Ok(false)));
            drop(registration);

            promise.set(Some(Error::aborted("execution failed"))).unwrap();
            assert!(matches!(fence.block_until_ready(), Err(Error::Aborted { .. })));
            let _registration = state.lock_completion();
            threads.spawn(|| sender.send(fence.is_ready()).unwrap());
            assert!(matches!(
                receiver.recv_timeout(Duration::from_secs(5)),
                Ok(Err(Error::Aborted { message, .. })) if message == "execution failed",
            ));
        });
    }

    #[test]
    fn test_execution_fence_observes_completion_with_a_poisoned_mutex() {
        let client = test_cpu_client();
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);

        poison_mutex(&fence.state.as_ref().unwrap().completion);
        assert_eq!(fence.is_ready(), Ok(false));

        let waiting_fence = fence.clone();
        let (started, waiting) = mpsc::channel();
        let (finished, completed) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            started.send(()).unwrap();
            finished.send(waiting_fence.block_until_ready()).unwrap();
        });
        waiting.recv_timeout(Duration::from_secs(5)).unwrap();
        let before_completion = completed.recv_timeout(Duration::from_millis(100));

        promise.set(None).unwrap();
        assert_eq!(before_completion, Err(mpsc::RecvTimeoutError::Timeout));
        assert_eq!(completed.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));
        waiter.join().unwrap();
        assert_eq!(fence.is_ready(), Ok(true));
    }

    #[test]
    fn test_execution_fence_releases_owners_before_publishing_readiness() {
        struct BlockingCleanup {
            started: mpsc::Sender<()>,
            release: mpsc::Receiver<()>,
        }

        impl Drop for BlockingCleanup {
            fn drop(&mut self) {
                self.started.send(()).unwrap();
                self.release.recv_timeout(Duration::from_secs(5)).unwrap();
            }
        }

        let client = test_cpu_client();
        let (event, promise) = client.event(()).unwrap();
        let (started, started_receiver) = mpsc::channel();
        let (release, release_receiver) = mpsc::channel();
        let fence = ExecutionFence::with_keepalive(
            vec![event],
            Some(Box::new(BlockingCleanup { started, release: release_receiver })),
        );
        let state = fence.state.as_ref().unwrap();
        poison_mutex(&state.keepalive);
        poison_mutex(&state.events);

        std::thread::scope(|threads| {
            threads.spawn(move || promise.set(None).unwrap());
            started_receiver.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(fence.is_ready(), Ok(false));
            let (callback, callback_receiver) = mpsc::channel();
            fence.on_ready(move |result| callback.send(result).unwrap());
            assert_eq!(callback_receiver.try_recv(), Err(mpsc::TryRecvError::Empty));
            release.send(()).unwrap();
            assert_eq!(fence.block_until_ready(), Ok(()));
            assert_eq!(callback_receiver.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));
        });
        assert!(state.events.lock().unwrap_or_else(PoisonError::into_inner).is_empty());
    }

    #[test]
    fn test_execution_fence_records_asynchronous_error() {
        let client = test_cpu_client();
        let expected = Error::aborted("asynchronous execution failed");
        let (event, promise) = client.event(()).unwrap();
        promise.set(Some(expected.clone())).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        let cloned_fence = fence.clone();
        let error = fence.block_until_ready().unwrap_err();
        assert_eq!(error.code(), expected.code());
        assert_eq!(error.message(), expected.message());
        let cloned_error = cloned_fence.block_until_ready().unwrap_err();
        assert_eq!(cloned_error.code(), expected.code());
        assert_eq!(cloned_error.message(), expected.message());
    }

    #[test]
    fn test_execution_fence_waits_across_threads() {
        assert_send_sync::<ExecutionFence>();
        assert_send_sync::<Execution<()>>();
        let client = test_cpu_client();
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        let waiting_fence = fence.clone();
        let waiter = std::thread::spawn(move || waiting_fence.block_until_ready());
        promise.set(None).unwrap();
        waiter.join().unwrap().unwrap();
        assert_eq!(fence.is_ready(), Ok(true));
    }

    #[test]
    fn test_execution_fence_ready() {
        /// Waker that records whether it was woken.
        struct RecordingWaker(AtomicBool);

        impl Wake for RecordingWaker {
            fn wake(self: Arc<Self>) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let client = test_cpu_client();
        let recorder = Arc::new(RecordingWaker(AtomicBool::new(false)));
        let waker = Waker::from(Arc::clone(&recorder));
        let mut context = Context::from_waker(&waker);

        // A pending fence suspends the task instead of blocking it, and completion wakes the task.
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        let mut ready = pin!(fence.ready());
        let first = Arc::new(RecordingWaker(AtomicBool::new(false)));
        let first_waker = Waker::from(Arc::clone(&first));
        assert_eq!(ready.as_mut().poll(&mut Context::from_waker(&first_waker)), Poll::Pending);
        assert_eq!(ready.as_mut().poll(&mut context), Poll::Pending);
        assert!(!recorder.0.load(Ordering::SeqCst));
        promise.set(None).unwrap();
        fence.block_until_ready().unwrap();
        assert!(!first.0.load(Ordering::SeqCst));
        assert!(recorder.0.load(Ordering::SeqCst));
        assert_eq!(ready.as_mut().poll(&mut context), Poll::Ready(Ok(())));

        // A completed fence is ready within one poll, and a failed one returns its error.
        assert_eq!(pin!(ExecutionFence::new(Vec::new()).ready()).poll(&mut context), Poll::Ready(Ok(())));
        let expected = Error::aborted("asynchronous execution failed");
        let (event, promise) = client.event(()).unwrap();
        promise.set(Some(expected.clone())).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        fence.block_until_ready().unwrap_err();
        let Poll::Ready(Err(error)) = pin!(fence.ready()).poll(&mut context) else {
            panic!("expected the failed fence to be ready with its error");
        };
        assert_eq!(error.code(), expected.code());
        assert_eq!(error.message(), expected.message());
    }

    #[test]
    fn test_execution_fence_ready_delivers_callbacks_after_a_replaced_waker_panics() {
        /// Waker whose last owner panics when dropped.
        struct PanickingWaker;

        // `Waker::noop` cannot replace this waker because the test needs its `Drop` implementation to panic.
        #[allow(clippy::manual_noop_waker)]
        impl Wake for PanickingWaker {
            fn wake(self: Arc<Self>) {}
        }

        impl Drop for PanickingWaker {
            fn drop(&mut self) {
                panic!("fixture waker panicked on drop");
            }
        }

        let client = test_cpu_client();
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        let mut ready = pin!(fence.ready());
        let task_waker = Waker::from(Arc::new(PanickingWaker));
        assert_eq!(ready.as_mut().poll(&mut Context::from_waker(&task_waker)), Poll::Pending);

        // Leave the stored waker as the last owner, so replacing it on the next poll runs its destructor.
        drop(task_waker);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ready.as_mut().poll(&mut Context::from_waker(Waker::noop()))
        }));
        assert_eq!(panic.unwrap_err().downcast_ref::<&str>(), Some(&"fixture waker panicked on drop"));

        let (finished, completed) = mpsc::channel();
        fence.on_ready(move |result| finished.send(result).unwrap());
        promise.set(None).unwrap();
        assert_eq!(completed.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));
    }

    #[test]
    fn test_execution_fence_notifies_callbacks_before_and_after_completion() {
        let client = test_cpu_client();
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        let (sender, receiver) = std::sync::mpsc::channel();
        fence.on_ready(move |result| sender.send(result).unwrap());
        promise.set(None).unwrap();
        assert_eq!(receiver.recv_timeout(Duration::from_secs(1)).unwrap(), Ok(()));

        let (sender, receiver) = std::sync::mpsc::channel();
        fence.on_ready(move |result| sender.send(result).unwrap());
        assert_eq!(receiver.recv_timeout(Duration::from_secs(1)).unwrap(), Ok(()));

        let panic = catch_unwind(AssertUnwindSafe(|| fence.on_ready(|_| panic!("fixture inline callback panicked"))));
        assert_eq!(panic.unwrap_err().downcast_ref::<&str>(), Some(&"fixture inline callback panicked"));
    }

    #[test]
    fn test_execution_fence_on_ready_continues_after_queued_callbacks_panic() {
        /// Records the wake attempt before panicking.
        struct PanickingWaker(AtomicBool);

        impl Wake for PanickingWaker {
            fn wake(self: Arc<Self>) {
                self.0.store(true, Ordering::SeqCst);
                panic!("fixture waker panicked");
            }
        }

        /// Custom second panic payload that records whether its destructor runs.
        struct SecondPanicPayload(Arc<AtomicBool>);

        impl Drop for SecondPanicPayload {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        /// Panic payload whose destructor panics with either a string or a custom payload.
        struct PanickingPayload {
            /// Number of initial panic payloads dropped in this test.
            drops: Arc<AtomicUsize>,

            /// Custom payload to panic with, or `None` to panic with a string.
            second_payload: Option<SecondPanicPayload>,
        }

        impl Drop for PanickingPayload {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                if let Some(payload) = self.second_payload.take() {
                    std::panic::panic_any(payload);
                }
                panic!("fixture panic payload panicked on drop");
            }
        }

        let client = test_cpu_client();
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        let wake_attempt = Arc::new(PanickingWaker(AtomicBool::new(false)));
        let task_waker = Waker::from(Arc::clone(&wake_attempt));
        let mut context = Context::from_waker(&task_waker);
        let mut ready = pin!(fence.ready());
        assert_eq!(ready.as_mut().poll(&mut context), Poll::Pending);

        let initial_payload_drops = Arc::new(AtomicUsize::new(0));
        let payload = PanickingPayload { drops: Arc::clone(&initial_payload_drops), second_payload: None };
        fence.on_ready(move |_| std::panic::panic_any(payload));

        let second_payload_dropped = Arc::new(AtomicBool::new(false));
        let payload = PanickingPayload {
            drops: Arc::clone(&initial_payload_drops),
            second_payload: Some(SecondPanicPayload(Arc::clone(&second_payload_dropped))),
        };
        fence.on_ready(move |_| std::panic::panic_any(payload));
        let (finished, completed) = mpsc::channel();
        fence.on_ready(move |result| finished.send(result).unwrap());

        promise.set(None).unwrap();
        assert_eq!(completed.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));
        assert!(wake_attempt.0.load(Ordering::SeqCst));
        assert_eq!(initial_payload_drops.load(Ordering::SeqCst), 2);
        assert!(!second_payload_dropped.load(Ordering::SeqCst));
        assert_eq!(ready.as_mut().poll(&mut context), Poll::Ready(Ok(())));
    }

    #[test]
    fn test_execution_fence_callback_survives_dropping_every_fence_handle() {
        let client = test_cpu_client();
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        let (sender, receiver) = std::sync::mpsc::channel();
        fence.on_ready(move |result| sender.send(result).unwrap());
        drop(fence);

        promise.set(None).unwrap();
        assert_eq!(receiver.recv_timeout(Duration::from_secs(1)).unwrap(), Ok(()));
    }

    #[test]
    fn test_execution_fence_joins_multiple_events_and_preserves_an_error() {
        let client = test_cpu_client();
        let (first_event, first_promise) = client.event(()).unwrap();
        let (second_event, second_promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![first_event, second_event]);
        let (sender, receiver) = std::sync::mpsc::channel();
        fence.on_ready(move |result| sender.send(result).unwrap());

        let expected = Error::aborted("second device failed");
        second_promise.set(Some(expected.clone())).unwrap();
        assert_eq!(fence.is_ready(), Ok(false));
        assert!(matches!(receiver.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)));

        first_promise.set(None).unwrap();
        let callback_error = receiver.recv_timeout(Duration::from_secs(1)).unwrap().unwrap_err();
        assert_eq!(callback_error.code(), expected.code());
        assert_eq!(callback_error.message(), expected.message());
        let readiness_error = fence.is_ready().unwrap_err();
        assert_eq!(readiness_error.code(), expected.code());
        assert_eq!(readiness_error.message(), expected.message());
        let blocking_error = fence.block_until_ready().unwrap_err();
        assert_eq!(blocking_error.code(), expected.code());
        assert_eq!(blocking_error.message(), expected.message());
    }

    #[test]
    fn test_hlo_output_callback_to_c_api() {
        let received = Arc::new(Mutex::new(Vec::new()));
        let received_clone = Arc::clone(&received);
        let callback = HloOutputCallback {
            callback_id: 42,
            operand_count: 2,
            function: Box::new(move |operand: HloOutputOperand<'_>| {
                received_clone.lock().unwrap().push((
                    operand.replica_id,
                    operand.computation_id,
                    operand.operand_index,
                    operand.element_type,
                    operand.dimensions.to_vec(),
                    operand.data.map(|data| data.to_vec()),
                ));
            }),
        };
        let callback_info = unsafe { callback.to_c_api() };
        assert_eq!(callback_info.callback_id, 42);
        assert_eq!(callback_info.num_operands, 2);

        // Invoke the C callback directly, simulating a runtime invocation with data for the first operand and
        // a missing value for the second operand.
        let data = [1i32, 2, 3, 4, 5, 6];
        let dimensions = [2i64, 3];
        unsafe {
            (callback_info.callback)(
                0,
                1,
                data.as_ptr() as *const _,
                dimensions.as_ptr(),
                dimensions.len(),
                crate::buffers::ffi::PJRT_Buffer_Type_S32,
                0,
                callback_info.user_arg,
            );
            (callback_info.callback)(
                0,
                1,
                std::ptr::null(),
                std::ptr::null(),
                0,
                crate::buffers::ffi::PJRT_Buffer_Type_INVALID,
                1,
                callback_info.user_arg,
            );
        }

        let received = received.lock().unwrap();
        assert_eq!(received.len(), 2);
        assert_eq!(received[0].0, 0);
        assert_eq!(received[0].1, 1);
        assert_eq!(received[0].2, 0);
        assert_eq!(received[0].3, BufferType::I32);
        assert_eq!(received[0].4, vec![2, 3]);
        let expected_data = data.iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>();
        assert_eq!(received[0].5, Some(expected_data));
        assert_eq!(received[1].2, 1);
        assert_eq!(received[1].3, BufferType::Invalid);
        assert!(received[1].4.is_empty());
        assert_eq!(received[1].5, None);

        // Free the callback state that `to_c_api` leaked into `user_arg`.
        drop(unsafe { Box::from_raw(callback_info.user_arg as *mut HloOutputCallback) });
    }

    #[test]
    fn test_loaded_executable_execute_validation_errors() {
        let plugin = test_cpu_plugin();
        let client = plugin
            .api()
            .client(ClientOptions::CPU(CpuClientOptions { device_count: Some(2), ..Default::default() }))
            .unwrap();
        let program = test_program(false, false);
        let options = CompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                device_ordinal: -1,
                replica_count: 2,
                partition_count: 1,
                ..Default::default()
            }),
            ..test_compilation_options()
        };
        let executable = client.compile(&program, &options).unwrap();
        let devices = executable.addressable_devices().unwrap();
        assert_eq!(devices.len(), 2);

        // Presence is what handlers check, so even a false value cannot stand in for a missing context.
        for value in [true, false] {
            assert!(matches!(
                executable.execute(
                    vec![],
                    vec![],
                    0,
                    None,
                    None,
                    None,
                    None,
                    &[NamedValue::new(EXECUTION_CONTEXT_OPTION, value)],
                ),
                Err(Error::InvalidArgument { message, .. })
                    if message == format!(
                        "the `{EXECUTION_CONTEXT_OPTION}` execute option requires an execution context",
                    ),
            ));
        }

        // `LoadedExecutable::execute` expects a `Vec` of inputs per device.
        assert!(matches!(
            executable.execute(Vec::new(), vec![], 0, None, None, None, None, &[]),
            Err(Error::InvalidArgument { message, .. })
                if message == "expected inputs for 2 device(s) but got inputs for 0 device(s)",
        ));

        let device_0_inputs: Vec<ExecutionInput> = vec![
            client.buffer(&[0u8; 4], BufferType::I32, [], None, devices[0].clone(), None).unwrap().into(),
            client.buffer(&[0u8; 4], BufferType::I32, [], None, devices[0].clone(), None).unwrap().into(),
        ];

        let device_1_inputs: Vec<ExecutionInput> = vec![
            client.buffer(&[0u8; 4], BufferType::I32, [], None, devices[1].clone(), None).unwrap().into(),
            client.buffer(&[0u8; 4], BufferType::I32, [], None, devices[1].clone(), None).unwrap().into(),
        ];

        // `LoadedExecutable::execute` expects a `Vec` of inputs per device, where each `Vec` contains two inputs.
        let inputs = vec![
            ExecutionDeviceInputs { inputs: &device_0_inputs, ..Default::default() },
            ExecutionDeviceInputs { inputs: &device_1_inputs[..1], ..Default::default() },
        ];
        assert!(matches!(
            executable.execute(inputs, vec![], 0, None, None, None, None, &[]),
            Err(Error::InvalidArgument { message, .. })
                if message == "expected 2 input(s) for each device but got 1 for device 1",
        ));

        // `LoadedExecutable::execute` expects a `Vec` of _send_ callbacks per device, where each `Vec`
        // contains the same number of _send_ callbacks across all devices.
        let inputs = vec![
            ExecutionDeviceInputs {
                inputs: &device_0_inputs,
                send_callbacks: vec![client.send_callback(1, |_, _, _| Ok(()))],
                ..Default::default()
            },
            ExecutionDeviceInputs { inputs: &device_1_inputs, ..Default::default() },
        ];
        assert!(matches!(
            executable.execute(inputs, vec![], 0, None, None, None, None, &[]),
            Err(Error::InvalidArgument { message, .. })
                if message == "expected 1 send callback(s) for each device but got 0 for device 1",
        ));

        // `LoadedExecutable::execute` expects a `Vec` of _receive_ callbacks per device, where each `Vec`
        // contains the same number of _receive_ callbacks across all devices.
        let inputs = vec![
            ExecutionDeviceInputs {
                inputs: &device_0_inputs,
                receive_callbacks: vec![client.receive_callback(1, |_| {})],
                ..Default::default()
            },
            ExecutionDeviceInputs { inputs: &device_1_inputs, ..Default::default() },
        ];
        assert!(matches!(
            executable.execute(inputs, vec![], 0, None, None, None, None, &[]),
            Err(Error::InvalidArgument { message, .. })
                if message == "expected 1 receive callback(s) for each device but got 0 for device 1",
        ));

        // `LoadedExecutable::execute` expects the provided call location to not contain the `nul` byte/character.
        let inputs = vec![
            ExecutionDeviceInputs { inputs: &device_0_inputs, ..Default::default() },
            ExecutionDeviceInputs { inputs: &device_1_inputs, ..Default::default() },
        ];
        assert!(matches!(
            executable.execute(inputs, vec![], 0, None, Some("invalid\0location"), None, None, &[]),
            Err(Error::InvalidArgument { message, .. }) if message == "nul byte found in provided data at position: 7",
        ));

        // `LoadedExecutable::execute` expects a `Vec` of inputs per device, where each `Vec` contains two inputs,
        // and the `donatable` flag for each input at the same index must be the same across all devices.
        let device_1_inputs: Vec<ExecutionInput> = vec![
            ExecutionInput {
                buffer: Arc::new(
                    client.buffer(&[0u8; 4], BufferType::I32, [], None, devices[1].clone(), None).unwrap(),
                ),
                donatable: true,
            },
            client.buffer(&[0u8; 4], BufferType::I32, [], None, devices[1].clone(), None).unwrap().into(),
        ];
        let inputs = vec![
            ExecutionDeviceInputs { inputs: &device_0_inputs, ..Default::default() },
            ExecutionDeviceInputs { inputs: &device_1_inputs, ..Default::default() },
        ];
        assert!(matches!(
            executable.execute(inputs, vec![], 0, None, None, None, None, &[]),
            Err(Error::InvalidArgument { message, .. })
                if message == "input 0 is not marked consistently across all devices as donatable or non-donatable",
        ));
    }

    #[test]
    fn test_loaded_executable_execute_with_send_operation() {
        test_for_each_platform!(|_plugin, client, platform| {
            let program = test_program(true, false);
            let options = test_compilation_options();
            let executable = client.compile(&program, &options);
            match platform {
                TestPlatform::Cpu => {
                    assert!(executable.is_err());
                }
                TestPlatform::Mps => match executable {
                    Err(Error::Internal { message, .. }) => {
                        assert!(message.contains("stablehlo.send"));
                        assert!(message.contains("stablehlo.after_all"));
                    }
                    Err(error) => panic!("expected compilation to fail with an internal error but got {error:?}"),
                    Ok(_) => panic!("expected compilation to reject unsupported operations"),
                },
                _ => {
                    let executable = executable.unwrap();
                    let device = client.addressable_devices().unwrap()[0].clone();

                    // Create the first input tensor: `[7, -1]`.
                    let mut lhs_bytes = Vec::with_capacity(8);
                    lhs_bytes.extend_from_slice(&7i32.to_ne_bytes());
                    lhs_bytes.extend_from_slice(&(-1i32).to_ne_bytes());
                    let lhs_bytes = lhs_bytes.as_slice();
                    let lhs_buffer =
                        client.buffer(lhs_bytes, BufferType::I32, [2, 1], None, device.clone(), None).unwrap();

                    // Create the second input tensor: `[35, -41]`.
                    let mut rhs_bytes = Vec::with_capacity(8);
                    rhs_bytes.extend_from_slice(&35i32.to_ne_bytes());
                    rhs_bytes.extend_from_slice(&(-41i32).to_ne_bytes());
                    let rhs_bytes = rhs_bytes.as_slice();
                    let rhs_buffer =
                        client.buffer(rhs_bytes, BufferType::I32, [2, 1], None, device.clone(), None).unwrap();

                    // Create a _send_ callback that simply records the values it receives.
                    let observed_value = Arc::new(Mutex::new(None));
                    let observed_value_clone = observed_value.clone();
                    let mut collected_bytes = Vec::new();
                    let send_callback = client.send_callback(2, move |chunk, total_size, done| {
                        if collected_bytes.is_empty() && total_size > 0 {
                            collected_bytes.reserve(total_size);
                        }
                        collected_bytes.extend_from_slice(chunk.data());
                        if done && collected_bytes.len() >= 8 {
                            let value = [
                                i32::from_ne_bytes(collected_bytes[0..4].try_into().unwrap()),
                                i32::from_ne_bytes(collected_bytes[4..8].try_into().unwrap()),
                            ];
                            *observed_value_clone.lock().unwrap() = Some(value);
                        }
                        Ok(())
                    });

                    // Construct the execution device inputs that consist of our two tensors and send callback.
                    let inputs = ExecutionDeviceInputs {
                        inputs: &[
                            ExecutionInput { buffer: Arc::new(lhs_buffer), donatable: false },
                            ExecutionInput { buffer: Arc::new(rhs_buffer), donatable: false },
                        ],
                        send_callbacks: vec![send_callback],
                        ..Default::default()
                    };

                    // Execute the test program using our two input tensors.
                    let execution = executable.execute(vec![inputs], vec![], 0, None, None, None, None, &[]).unwrap();

                    // Wait for the asynchronous execution to complete.
                    let mut outputs = execution.block_until_ready().unwrap();
                    assert_eq!(outputs.len(), 1);
                    let mut outputs = outputs.remove(0);
                    let output = outputs.outputs.remove(0);

                    // Copy the contents of the output buffer to the host.
                    let output_bytes = output.copy_to_host(None).unwrap().r#await().unwrap();

                    // Assert that the output buffer contains the expected values.
                    let mut expected_output_bytes = Vec::with_capacity(8);
                    expected_output_bytes.extend_from_slice(&42i32.to_ne_bytes());
                    expected_output_bytes.extend_from_slice(&(-42i32).to_ne_bytes());
                    assert_eq!(output_bytes, expected_output_bytes);

                    // Assert that the _send_ callback observed the expected values.
                    assert_eq!(*observed_value.lock().unwrap(), Some([42i32, -42i32]));
                }
            };
        });
    }

    #[test]
    fn test_loaded_executable_execute_with_receive_operation() {
        test_for_each_platform!(|_plugin, client, platform| {
            let program = test_program(false, true);
            let options = test_compilation_options();
            let executable = client.compile(&program, &options);
            match platform {
                TestPlatform::Cpu => {
                    assert!(executable.is_err());
                }
                TestPlatform::Mps => match executable {
                    Err(Error::Internal { message, .. }) => {
                        assert!(message.contains("stablehlo.recv"));
                        assert!(message.contains("stablehlo.after_all"));
                    }
                    Err(error) => panic!("expected compilation to fail with an internal error but got {error:?}"),
                    Ok(_) => panic!("expected compilation to reject unsupported operations"),
                },
                _ => {
                    let executable = executable.unwrap();
                    let device = client.addressable_devices().unwrap()[0].clone();

                    // Create the input tensor: `[7, -1]`.
                    let mut lhs_bytes = Vec::with_capacity(8);
                    lhs_bytes.extend_from_slice(&7i32.to_ne_bytes());
                    lhs_bytes.extend_from_slice(&(-1i32).to_ne_bytes());
                    let lhs_bytes = lhs_bytes.as_slice();
                    let lhs_buffer =
                        client.buffer(lhs_bytes, BufferType::I32, [2, 1], None, device.clone(), None).unwrap();

                    // Create a _receive_ callback that streams the second input tensor to the device in two chunks.
                    let receive_callback = client.receive_callback(1, move |stream| {
                        let total_byte_count = stream.total_byte_count().unwrap();
                        let granule_byte_count = stream.granule_byte_count().unwrap();
                        assert_eq!(total_byte_count, 8);
                        assert_eq!(total_byte_count % granule_byte_count, 0);

                        // Create the second input tensor: `[35, -41]`.
                        let first_chunk_bytes = 35i32.to_ne_bytes().to_vec();
                        let second_chunk_bytes = (-41i32).to_ne_bytes().to_vec();

                        unsafe extern "C" fn drop_chunk(_: *mut std::ffi::c_void, arg: *mut std::ffi::c_void) {
                            unsafe {
                                drop(Box::from_raw(arg as *mut [u8; 4]));
                            }
                        }

                        let mut first_chunk_bytes = Box::new(first_chunk_bytes);
                        let mut first_chunk = crate::transfers::ffi::PJRT_Chunk {
                            data: first_chunk_bytes.as_mut_ptr().cast(),
                            size: first_chunk_bytes.len(),
                            deleter: Some(drop_chunk),
                            deleter_arg: Box::into_raw(first_chunk_bytes).cast(),
                        };
                        let transfer_complete_event =
                            stream.add_chunk(unsafe { Chunk::from_c_api(&mut first_chunk) }.unwrap());
                        assert!(transfer_complete_event.is_ok());

                        let mut second_chunk_bytes = Box::new(second_chunk_bytes);
                        let mut second_chunk = crate::transfers::ffi::PJRT_Chunk {
                            data: second_chunk_bytes.as_mut_ptr().cast(),
                            size: second_chunk_bytes.len(),
                            deleter: Some(drop_chunk),
                            deleter_arg: Box::into_raw(second_chunk_bytes).cast(),
                        };
                        let transfer_complete =
                            stream.add_chunk(unsafe { Chunk::from_c_api(&mut second_chunk) }.unwrap()).unwrap();
                        transfer_complete.r#await().unwrap();
                    });

                    // Construct the execution device inputs that consist of our input tensor and receive callback.
                    let inputs = ExecutionDeviceInputs {
                        inputs: &[ExecutionInput { buffer: Arc::new(lhs_buffer), donatable: false }],
                        receive_callbacks: vec![receive_callback],
                        ..Default::default()
                    };

                    // Execute the test program using our input tensor.
                    let execution = executable.execute(vec![inputs], vec![], 0, None, None, None, None, &[]).unwrap();

                    // Wait for the asynchronous execution to complete.
                    let mut outputs = execution.block_until_ready().unwrap();
                    assert_eq!(outputs.len(), 1);
                    let mut outputs = outputs.remove(0);
                    let output = outputs.outputs.remove(0);

                    // Copy the contents of the output buffer to the host.
                    let output_bytes = output.copy_to_host(None).unwrap().r#await().unwrap();

                    // Assert that the output buffer contains the expected values.
                    let mut expected_output_bytes = Vec::with_capacity(8);
                    expected_output_bytes.extend_from_slice(&42i32.to_ne_bytes());
                    expected_output_bytes.extend_from_slice(&(-42i32).to_ne_bytes());
                    assert_eq!(output_bytes, expected_output_bytes);
                }
            };
        });
    }

    #[test]
    fn test_loaded_executable_execute_with_send_and_receive_operation() {
        test_for_each_platform!(|_plugin, client, platform| {
            let program = test_program(true, true);
            let options = test_compilation_options();
            let executable = client.compile(&program, &options);
            match platform {
                TestPlatform::Cpu => {
                    assert!(executable.is_err());
                }
                TestPlatform::Mps => match executable {
                    Err(Error::Internal { message, .. }) => {
                        assert!(message.contains("stablehlo.send"));
                        assert!(message.contains("stablehlo.recv"));
                        assert!(message.contains("stablehlo.after_all"));
                    }
                    Err(error) => panic!("expected compilation to fail with an internal error but got {error:?}"),
                    Ok(_) => panic!("expected compilation to reject unsupported operations"),
                },
                _ => {
                    let executable = executable.unwrap();
                    let device = client.addressable_devices().unwrap()[0].clone();

                    // Create the input tensor: `[7, -1]`.
                    let mut lhs_bytes = Vec::with_capacity(8);
                    lhs_bytes.extend_from_slice(&7i32.to_ne_bytes());
                    lhs_bytes.extend_from_slice(&(-1i32).to_ne_bytes());
                    let lhs_bytes = lhs_bytes.as_slice();
                    let lhs_buffer =
                        client.buffer(lhs_bytes, BufferType::I32, [2, 1], None, device.clone(), None).unwrap();

                    // Create a _send_ callback that records the values observed from the device.
                    let observed_value = Arc::new(Mutex::new(None));
                    let observed_value_clone = observed_value.clone();
                    let mut collected_bytes = Vec::new();
                    let send_callback = client.send_callback(2, move |chunk, total_size, done| {
                        if collected_bytes.is_empty() && total_size > 0 {
                            collected_bytes.reserve(total_size);
                        }
                        collected_bytes.extend_from_slice(chunk.data());
                        if done && collected_bytes.len() >= 8 {
                            let value = [
                                i32::from_ne_bytes(collected_bytes[0..4].try_into().unwrap()),
                                i32::from_ne_bytes(collected_bytes[4..8].try_into().unwrap()),
                            ];
                            *observed_value_clone.lock().unwrap() = Some(value);
                        }
                        Ok(())
                    });

                    // Create a _receive_ callback that streams `[35, -41]` to the device in two chunks.
                    let receive_callback = client.receive_callback(1, move |stream| {
                        let total_byte_count = stream.total_byte_count().unwrap();
                        let granule_byte_count = stream.granule_byte_count().unwrap();
                        assert_eq!(total_byte_count, 8);
                        assert_eq!(total_byte_count % granule_byte_count, 0);

                        unsafe extern "C" fn drop_chunk(_: *mut std::ffi::c_void, arg: *mut std::ffi::c_void) {
                            unsafe {
                                drop(Box::from_raw(arg as *mut [u8; 4]));
                            }
                        }

                        let mut first_chunk_bytes = Box::new(35i32.to_ne_bytes());
                        let mut first_chunk = crate::transfers::ffi::PJRT_Chunk {
                            data: first_chunk_bytes.as_mut_ptr().cast(),
                            size: first_chunk_bytes.len(),
                            deleter: Some(drop_chunk),
                            deleter_arg: Box::into_raw(first_chunk_bytes).cast(),
                        };
                        let transfer_complete_event =
                            stream.add_chunk(unsafe { Chunk::from_c_api(&mut first_chunk) }.unwrap());
                        assert!(transfer_complete_event.is_ok());

                        let mut second_chunk_bytes = Box::new((-41i32).to_ne_bytes());
                        let mut second_chunk = crate::transfers::ffi::PJRT_Chunk {
                            data: second_chunk_bytes.as_mut_ptr().cast(),
                            size: second_chunk_bytes.len(),
                            deleter: Some(drop_chunk),
                            deleter_arg: Box::into_raw(second_chunk_bytes).cast(),
                        };
                        let transfer_complete =
                            stream.add_chunk(unsafe { Chunk::from_c_api(&mut second_chunk) }.unwrap()).unwrap();
                        transfer_complete.r#await().unwrap();
                    });

                    // Construct the execution device inputs that consist of our input tensor and callbacks.
                    let inputs = ExecutionDeviceInputs {
                        inputs: &[ExecutionInput { buffer: Arc::new(lhs_buffer), donatable: false }],
                        send_callbacks: vec![send_callback],
                        receive_callbacks: vec![receive_callback],
                    };

                    // Execute the test program.
                    let execution = executable.execute(vec![inputs], vec![], 0, None, None, None, None, &[]).unwrap();

                    // Wait for the asynchronous execution to complete.
                    let mut outputs = execution.block_until_ready().unwrap();
                    assert_eq!(outputs.len(), 1);
                    let mut outputs = outputs.remove(0);
                    let output = outputs.outputs.remove(0);

                    // Copy the contents of the output buffer to the host.
                    let output_bytes = output.copy_to_host(None).unwrap().r#await().unwrap();

                    // Assert that the output buffer contains the expected values.
                    let mut expected_output_bytes = Vec::with_capacity(8);
                    expected_output_bytes.extend_from_slice(&42i32.to_ne_bytes());
                    expected_output_bytes.extend_from_slice(&(-42i32).to_ne_bytes());
                    assert_eq!(output_bytes, expected_output_bytes);

                    // Assert that the _send_ callback observed the expected values.
                    assert_eq!(*observed_value.lock().unwrap(), Some([42i32, -42i32]));
                }
            };
        });
    }
}
