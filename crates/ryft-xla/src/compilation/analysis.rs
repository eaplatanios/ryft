use std::collections::BTreeMap;
use std::fmt::{Display, Formatter};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use ryft_core::{AnalyzableCompilationDomain, ExecutableFunction, Parameterized};
use ryft_pjrt::Value as PjrtValue;

use crate::compilation::CompilationError;
use crate::compilation::programs::CompiledProgram;
use crate::{Error, Session, Type};

/// Typed value of a PJRT cost analysis property that is specific to a plugin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum AnalysisValue {
    /// Boolean property.
    Boolean(bool),

    /// Signed integer property.
    Integer(i64),

    /// Property that holds a list of signed integers.
    IntegerList(Vec<i64>),

    /// Floating-point property.
    #[serde(with = "reversible_f64")]
    Float(f64),

    /// String property.
    String(String),
}

impl From<&PjrtValue> for AnalysisValue {
    #[inline]
    fn from(value: &PjrtValue) -> Self {
        match value {
            PjrtValue::Bool(value) => Self::Boolean(*value),
            PjrtValue::I64(value) => Self::Integer(*value),
            PjrtValue::I64List(value) => Self::IntegerList(value.clone()),
            PjrtValue::F32(value) => Self::Float(*value as f64),
            PjrtValue::String(value) => Self::String(value.clone()),
        }
    }
}

/// Executable and allocator memory statistics reported by PJRT.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryAnalysis {
    /// Bytes occupied by generated code in device memory.
    device_generated_code_size_in_bytes: usize,

    /// Bytes occupied by executable input buffers in device memory.
    device_input_size_in_bytes: usize,

    /// Bytes occupied by executable output buffers in device memory.
    device_output_size_in_bytes: usize,

    /// Device bytes shared by aliased input and output buffers.
    device_alias_size_in_bytes: usize,

    /// Bytes required for temporary buffers in device memory.
    device_temporary_size_in_bytes: usize,

    /// Peak device memory use reported by the backend.
    device_peak_memory_in_bytes: usize,

    /// Total device memory capacity reported by the backend.
    device_total_memory_in_bytes: usize,

    /// Bytes held by the device allocator, including retained memory pools.
    device_total_allocation_bytes: usize,

    /// Number of device allocations without a bounded interval between allocation and deallocation in the backend
    /// schedule.
    device_indefinite_allocations: usize,

    /// Peak device heap use before allocator padding, in bytes.
    device_peak_unpadded_heap_bytes: usize,

    /// Bytes occupied by generated code in host memory.
    host_generated_code_size_in_bytes: usize,

    /// Bytes occupied by executable input buffers in host memory.
    host_input_size_in_bytes: usize,

    /// Bytes occupied by executable output buffers in host memory.
    host_output_size_in_bytes: usize,

    /// Host bytes shared by aliased input and output buffers.
    host_alias_size_in_bytes: usize,

    /// Bytes required for temporary buffers in host memory.
    host_temporary_size_in_bytes: usize,
}

impl MemoryAnalysis {
    /// Returns the bytes occupied by generated code in device memory.
    #[inline]
    pub fn device_generated_code_size_in_bytes(&self) -> usize {
        self.device_generated_code_size_in_bytes
    }

    /// Returns the bytes occupied by executable input buffers in device memory.
    #[inline]
    pub fn device_input_size_in_bytes(&self) -> usize {
        self.device_input_size_in_bytes
    }

    /// Returns the bytes occupied by executable output buffers in device memory.
    #[inline]
    pub fn device_output_size_in_bytes(&self) -> usize {
        self.device_output_size_in_bytes
    }

    /// Returns the device bytes shared by aliased input and output buffers.
    #[inline]
    pub fn device_alias_size_in_bytes(&self) -> usize {
        self.device_alias_size_in_bytes
    }

    /// Returns the bytes required for temporary buffers in device memory.
    #[inline]
    pub fn device_temporary_size_in_bytes(&self) -> usize {
        self.device_temporary_size_in_bytes
    }

    /// Returns the peak device memory use reported by the backend.
    #[inline]
    pub fn device_peak_memory_in_bytes(&self) -> usize {
        self.device_peak_memory_in_bytes
    }

    /// Returns the total device memory capacity reported by the backend.
    #[inline]
    pub fn device_total_memory_in_bytes(&self) -> usize {
        self.device_total_memory_in_bytes
    }

    /// Returns the bytes held by the device allocator, including retained memory pools.
    #[inline]
    pub fn device_total_allocation_bytes(&self) -> usize {
        self.device_total_allocation_bytes
    }

    /// Returns the number of device allocations without a bounded interval between allocation and deallocation in the
    /// backend schedule.
    #[inline]
    pub fn device_indefinite_allocations(&self) -> usize {
        self.device_indefinite_allocations
    }

    /// Returns the peak device heap use before allocator padding, in bytes.
    #[inline]
    pub fn device_peak_unpadded_heap_bytes(&self) -> usize {
        self.device_peak_unpadded_heap_bytes
    }

    /// Returns the bytes occupied by generated code in host memory.
    #[inline]
    pub fn host_generated_code_size_in_bytes(&self) -> usize {
        self.host_generated_code_size_in_bytes
    }

    /// Returns the bytes occupied by executable input buffers in host memory.
    #[inline]
    pub fn host_input_size_in_bytes(&self) -> usize {
        self.host_input_size_in_bytes
    }

    /// Returns the bytes occupied by executable output buffers in host memory.
    #[inline]
    pub fn host_output_size_in_bytes(&self) -> usize {
        self.host_output_size_in_bytes
    }

    /// Returns the host bytes shared by aliased input and output buffers.
    #[inline]
    pub fn host_alias_size_in_bytes(&self) -> usize {
        self.host_alias_size_in_bytes
    }

    /// Returns the bytes required for temporary buffers in host memory.
    #[inline]
    pub fn host_temporary_size_in_bytes(&self) -> usize {
        self.host_temporary_size_in_bytes
    }
}

/// Typed cost, memory, and executable metadata for one compiled XLA program. PJRT plugins expose different property
/// sets. Common properties are normalized into optional fields and every raw property is retained in
/// [`Self::properties`]. Unsupported optional queries remain [`None`].
///
/// [`AnalyzableCompilationDomain::analyze`] on a [`Session`] caches both successful analyses and failures on the
/// corresponding [`CompiledProgram`], so repeated inspection does not issue new backend queries. Optimized compiler
/// representations are inspected separately through [`CompiledProgram::optimized`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompilationAnalysis {
    /// Estimated floating-point operation count from the plugin cost analysis, when available.
    #[serde(with = "reversible_option_f64")]
    floating_point_operations: Option<f64>,

    /// Estimated transcendental operation count from the plugin cost analysis, when available.
    #[serde(with = "reversible_option_f64")]
    transcendental_operations: Option<f64>,

    /// Estimated number of bytes accessed according to the plugin cost analysis, when available.
    #[serde(with = "reversible_option_f64")]
    bytes_accessed: Option<f64>,

    /// Executable memory statistics, when supported by the plugin.
    memory: Option<MemoryAnalysis>,

    /// Size of generated executable code in bytes, when supported by the plugin.
    generated_code_size_in_bytes: Option<usize>,

    /// Number of executable replicas, when supported by the plugin.
    replica_count: Option<usize>,

    /// Number of executable computation partitions, when supported by the plugin.
    partition_count: Option<usize>,

    /// Executable fingerprint provided by the plugin, when supported.
    executable_fingerprint: Option<String>,

    /// Wall-clock duration of the PJRT compilation request, retained across persistent transport when present.
    compilation_duration: Option<Duration>,

    /// All cost analysis properties of the plugin, including those normalized into the fields above.
    properties: BTreeMap<String, AnalysisValue>,
}

impl CompilationAnalysis {
    /// Returns the estimated floating-point operation count from the plugin cost analysis, when available.
    ///
    /// The XLA cost analysis sums an estimate for each operation of the optimized program. An elementwise operation
    /// that is not transcendental (e.g., an addition, a multiplication, or a comparison) adds one unit for each
    /// output element, and [`Self::transcendental_operations`] counts the transcendental ones instead. Contractions
    /// and convolutions add two units (one multiplication and one addition) for each multiplication that they
    /// accumulate. For example, the product of a `4 x 8` matrix with an `8 x 16` matrix adds `2 * 4 * 16 * 8 = 1,024`.
    /// Operations that only move or reinterpret data (e.g., reshapes, slices, and transpositions) add nothing. XLA
    /// cannot estimate operations that are opaque to it, such as custom calls, and its estimate for a program that
    /// contains them is not meaningful. The exact rules belong to the plugin and can change between XLA versions.
    #[inline]
    pub fn floating_point_operations(&self) -> Option<f64> {
        self.floating_point_operations
    }

    /// Returns the estimated transcendental operation count from the plugin cost analysis, when available.
    ///
    /// The XLA cost analysis counts each output element of an elementwise operation once, either here or in
    /// [`Self::floating_point_operations`], and never in both. This count receives the operations that evaluate a
    /// mathematical function instead of basic arithmetic (e.g., exponentials, logarithms, powers, square roots, the
    /// logistic function, and trigonometric and hyperbolic functions), because each of them can cost several
    /// floating-point operations. It also receives one unit for each element that a random number generator produces.
    /// For example, a hyperbolic tangent over an array with 1,024 elements adds 1,024 to this count and nothing to the
    /// floating-point operation count. The exact set of operations belongs to the plugin and can change between XLA
    /// versions.
    #[inline]
    pub fn transcendental_operations(&self) -> Option<f64> {
        self.transcendental_operations
    }

    /// Returns the estimated number of bytes accessed according to the plugin cost analysis, when available.
    ///
    /// The XLA cost analysis sums an estimate for each operation of the optimized program, which by default is the
    /// size in bytes of its inputs plus the size in bytes of its outputs. For example, adding two `f32` arrays with
    /// 1,024 elements each adds `3 * 4,096 = 12,288` bytes. A value that several operations consume is therefore
    /// counted once for each of them, so this estimates memory traffic and not the memory that the executable needs
    /// (refer to [`Self::memory`] for the latter). Some operations refine the default (e.g., a slice counts only the
    /// elements that it reads, and parameters and constants count nothing), and XLA cannot estimate operations that
    /// are opaque to it, such as custom calls. The exact rules belong to the plugin and can change between XLA
    /// versions.
    #[inline]
    pub fn bytes_accessed(&self) -> Option<f64> {
        self.bytes_accessed
    }

    /// Returns the executable memory statistics, when supported by the plugin.
    #[inline]
    pub fn memory(&self) -> Option<&MemoryAnalysis> {
        self.memory.as_ref()
    }

    /// Returns the size of generated executable code in bytes, when supported by the plugin.
    #[inline]
    pub fn generated_code_size_in_bytes(&self) -> Option<usize> {
        self.generated_code_size_in_bytes
    }

    /// Returns the number of executable replicas, when supported by the plugin.
    #[inline]
    pub fn replica_count(&self) -> Option<usize> {
        self.replica_count
    }

    /// Returns the number of executable computation partitions, when supported by the plugin.
    #[inline]
    pub fn partition_count(&self) -> Option<usize> {
        self.partition_count
    }

    /// Returns the executable fingerprint provided by the plugin, when supported.
    #[inline]
    pub fn executable_fingerprint(&self) -> Option<&str> {
        self.executable_fingerprint.as_deref()
    }

    /// Returns the wall-clock duration of the PJRT compilation request, retained across persistent transport when
    /// present.
    #[inline]
    pub fn compilation_duration(&self) -> Option<Duration> {
        self.compilation_duration
    }

    /// Returns the all cost analysis properties of the plugin, including those normalized into the fields above.
    #[inline]
    pub fn properties(&self) -> &BTreeMap<String, AnalysisValue> {
        &self.properties
    }
}

impl Display for CompilationAnalysis {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "XLA compilation analysis [flops={}, bytes accessed={}, generated code={} bytes, replicas={}, \
             partitions={}]",
            self.floating_point_operations
                .map(|value| value.to_string())
                .unwrap_or_else(|| "unsupported".into()),
            self.bytes_accessed.map(|value| value.to_string()).unwrap_or_else(|| "unsupported".into()),
            self.generated_code_size_in_bytes
                .map(|value| value.to_string())
                .unwrap_or_else(|| "unsupported".into()),
            self.replica_count.map(|value| value.to_string()).unwrap_or_else(|| "unsupported".into()),
            self.partition_count.map(|value| value.to_string()).unwrap_or_else(|| "unsupported".into()),
        )
    }
}

impl AnalyzableCompilationDomain for Session {
    type Analysis = CompilationAnalysis;

    #[inline]
    fn analyze<Input: Parameterized<Type>, Output: Parameterized<Type>>(
        &self,
        executable: &ExecutableFunction<Self, Input, Output>,
    ) -> Result<Self::Analysis, Self::Error> {
        let program = executable.compiled_program();
        program.compilation_analysis().get_or_init(|| program.analyze()).clone()
    }
}

impl CompiledProgram {
    /// Queries PJRT analysis without updating the shared analysis cache.
    pub(super) fn analyze(&self) -> Result<CompilationAnalysis, Error> {
        let executable = self.executable().executable()?;
        let properties = match executable.cost_analysis() {
            Ok(properties) => properties
                .iter()
                .map(|(name, value)| (name.clone(), AnalysisValue::from(value)))
                .collect::<BTreeMap<_, _>>(),
            Err(ryft_pjrt::Error::Unimplemented { .. } | ryft_pjrt::Error::Unavailable { .. }) => BTreeMap::new(),
            Err(error) => return Err(error.into()),
        };

        let memory = match executable.memory_statistics() {
            Ok(statistics) => Some(MemoryAnalysis {
                device_generated_code_size_in_bytes: statistics.device_generated_code_size_in_bytes,
                device_input_size_in_bytes: statistics.device_input_size_in_bytes,
                device_output_size_in_bytes: statistics.device_output_size_in_bytes,
                device_alias_size_in_bytes: statistics.device_alias_size_in_bytes,
                device_temporary_size_in_bytes: statistics.device_temporary_size_in_bytes,
                device_peak_memory_in_bytes: statistics.device_peak_memory_in_bytes,
                device_total_memory_in_bytes: statistics.device_total_memory_in_bytes,
                device_total_allocation_bytes: statistics.device_total_allocation_bytes,
                device_indefinite_allocations: statistics.device_indefinite_allocations,
                device_peak_unpadded_heap_bytes: statistics.device_peak_unpadded_heap_bytes,
                host_generated_code_size_in_bytes: statistics.host_generated_code_size_in_bytes,
                host_input_size_in_bytes: statistics.host_input_size_in_bytes,
                host_output_size_in_bytes: statistics.host_output_size_in_bytes,
                host_alias_size_in_bytes: statistics.host_alias_size_in_bytes,
                host_temporary_size_in_bytes: statistics.host_temporary_size_in_bytes,
            }),
            Err(ryft_pjrt::Error::Unimplemented { .. } | ryft_pjrt::Error::Unavailable { .. }) => None,
            Err(error) => return Err(error.into()),
        };

        Ok(CompilationAnalysis {
            floating_point_operations: numeric_analysis_property(&properties, &["flops", "floating_point_operations"])?,
            transcendental_operations: numeric_analysis_property(
                &properties,
                &["transcendentals", "transcendental_operations"],
            )?,
            bytes_accessed: numeric_analysis_property(&properties, &["bytes accessed", "bytes_accessed"])?,
            memory,
            generated_code_size_in_bytes: optional_pjrt_analysis(executable.generated_code_size_in_bytes())?,
            replica_count: optional_pjrt_analysis(executable.replica_count())?,
            partition_count: optional_pjrt_analysis(executable.computation_count())?,
            executable_fingerprint: optional_pjrt_analysis(executable.fingerprint().map(|value| value.into_owned()))?,
            compilation_duration: self.compilation_duration(),
            properties,
        })
    }
}

/// Returns the first named numeric cost property, or `None` if every name is absent. A present property of another
/// type is invalid analysis data.
fn numeric_analysis_property(
    properties: &BTreeMap<String, AnalysisValue>,
    names: &[&str],
) -> Result<Option<f64>, Error> {
    let Some((name, value)) = names.iter().find_map(|name| properties.get(*name).map(|value| (*name, value))) else {
        return Ok(None);
    };
    match value {
        AnalysisValue::Integer(value) => Ok(Some(*value as f64)),
        AnalysisValue::Float(value) => Ok(Some(*value)),
        _ => Err(Error::Compilation(CompilationError::InvalidAnalysis {
            reason: format!("property `{name}` is not numeric"),
        })),
    }
}

/// Maps unsupported or unavailable PJRT queries to `None`, preserving other backend errors.
fn optional_pjrt_analysis<T>(result: Result<T, ryft_pjrt::Error>) -> Result<Option<T>, Error> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(ryft_pjrt::Error::Unimplemented { .. } | ryft_pjrt::Error::Unavailable { .. }) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Reversible `serde` codec for `f64` values that preserves finite JSON numbers while encoding `NaN` and `+-Infinity`
/// as canonical strings instead of lossy JSON `null`.
mod reversible_f64 {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if value.is_finite() {
            value.serialize(serializer)
        } else if value.is_nan() {
            "NaN".serialize(serializer)
        } else if value.is_sign_negative() {
            "-Infinity".serialize(serializer)
        } else {
            "Infinity".serialize(serializer)
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum OwnedEncodedFloat {
            Finite(f64),
            Special(String),
        }

        match OwnedEncodedFloat::deserialize(deserializer)? {
            OwnedEncodedFloat::Finite(value) => Ok(value),
            OwnedEncodedFloat::Special(text) => match text.as_str() {
                "Infinity" | "inf" => Ok(f64::INFINITY),
                "-Infinity" | "-inf" => Ok(f64::NEG_INFINITY),
                "NaN" | "nan" => Ok(f64::NAN),
                _ => Err(serde::de::Error::custom(format!("invalid floating-point analysis value `{text}`"))),
            },
        }
    }
}

/// Reversible `serde` codec for `Option<f64>` fields that distinguishes `None` (i.e., JSON `null`)
/// from non-finite `Some(f64)`.
mod reversible_option_f64 {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize)]
    #[serde(transparent)]
    struct WrappedRef<'o>(#[serde(with = "super::reversible_f64")] &'o f64);

    #[derive(Deserialize)]
    #[serde(transparent)]
    struct WrappedOwned(#[serde(with = "super::reversible_f64")] f64);

    pub(super) fn serialize<S: Serializer>(value: &Option<f64>, serializer: S) -> Result<S::Ok, S::Error> {
        value.as_ref().map(WrappedRef).serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<f64>, D::Error> {
        Ok(Option::<WrappedOwned>::deserialize(deserializer)?.map(|WrappedOwned(value)| value))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType, StagedFunction};

    use crate::compilation::options::CompilationOptions;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{cpu_client, execution_client};
    use crate::{Error, Session, Type};

    use super::*;

    #[test]
    fn test_analysis_value_from() {
        assert_eq!(AnalysisValue::from(&PjrtValue::Bool(true)), AnalysisValue::Boolean(true));
        assert_eq!(AnalysisValue::from(&PjrtValue::I64(-3)), AnalysisValue::Integer(-3));
        assert_eq!(AnalysisValue::from(&PjrtValue::I64List(vec![1, 2])), AnalysisValue::IntegerList(vec![1, 2]));
        assert_eq!(AnalysisValue::from(&PjrtValue::F32(0.5)), AnalysisValue::Float(0.5));
        assert_eq!(
            AnalysisValue::from(&PjrtValue::String("fingerprint".to_string())),
            AnalysisValue::String("fingerprint".to_string()),
        );
    }

    #[test]
    fn test_compilation_analysis_serde_roundtrip() {
        let analysis = CompilationAnalysis {
            floating_point_operations: Some(12.5),
            transcendental_operations: Some(3.0),
            bytes_accessed: Some(64.0),
            memory: Some(MemoryAnalysis {
                device_generated_code_size_in_bytes: 1,
                device_input_size_in_bytes: 2,
                device_output_size_in_bytes: 3,
                device_alias_size_in_bytes: 4,
                device_temporary_size_in_bytes: 5,
                device_peak_memory_in_bytes: 6,
                device_total_memory_in_bytes: 7,
                device_total_allocation_bytes: 8,
                device_indefinite_allocations: 9,
                device_peak_unpadded_heap_bytes: 10,
                host_generated_code_size_in_bytes: 11,
                host_input_size_in_bytes: 12,
                host_output_size_in_bytes: 13,
                host_alias_size_in_bytes: 14,
                host_temporary_size_in_bytes: 15,
            }),
            generated_code_size_in_bytes: Some(64),
            replica_count: Some(1),
            partition_count: Some(2),
            executable_fingerprint: Some("fingerprint".to_string()),
            compilation_duration: Some(Duration::from_millis(25)),
            properties: BTreeMap::from([
                ("boolean".to_string(), AnalysisValue::Boolean(true)),
                ("integer".to_string(), AnalysisValue::Integer(-7)),
                ("integer_list".to_string(), AnalysisValue::IntegerList(vec![1, 2, 3])),
                ("float".to_string(), AnalysisValue::Float(1.5)),
                ("string".to_string(), AnalysisValue::String("ok".to_string())),
            ]),
        };
        let encoded = serde_json::to_vec(&analysis).unwrap();
        let decoded: CompilationAnalysis = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, analysis);

        // Non-finite PJRT cost properties round-trip reversibly across JSON without collapsing `Some(...)` into `None`
        // or failing `AnalysisValue::Float` deserialization.
        let non_finite = CompilationAnalysis {
            floating_point_operations: Some(f64::INFINITY),
            transcendental_operations: Some(f64::NEG_INFINITY),
            bytes_accessed: Some(f64::NAN),
            properties: BTreeMap::from([
                ("inf".to_string(), AnalysisValue::Float(f64::INFINITY)),
                ("neg_inf".to_string(), AnalysisValue::Float(f64::NEG_INFINITY)),
                ("nan".to_string(), AnalysisValue::Float(f64::NAN)),
            ]),
            ..analysis
        };
        let encoded_non_finite = serde_json::to_vec(&non_finite).unwrap();
        let decoded_non_finite: CompilationAnalysis = serde_json::from_slice(&encoded_non_finite).unwrap();
        assert_eq!(decoded_non_finite.floating_point_operations(), Some(f64::INFINITY));
        assert_eq!(decoded_non_finite.transcendental_operations(), Some(f64::NEG_INFINITY));
        assert!(decoded_non_finite.bytes_accessed().is_some_and(f64::is_nan));
        assert_eq!(decoded_non_finite.properties().get("inf"), Some(&AnalysisValue::Float(f64::INFINITY)));
        assert_eq!(decoded_non_finite.properties().get("neg_inf"), Some(&AnalysisValue::Float(f64::NEG_INFINITY)));
        assert!(
            matches!(decoded_non_finite.properties().get("nan"), Some(AnalysisValue::Float(value)) if value.is_nan())
        );

        // `None` (`null`) round-trips distinctly from non-finite `Some(...)` values, and unrecognized strings fail.
        let empty = CompilationAnalysis {
            floating_point_operations: None,
            transcendental_operations: None,
            bytes_accessed: None,
            memory: None,
            generated_code_size_in_bytes: None,
            replica_count: None,
            partition_count: None,
            executable_fingerprint: None,
            compilation_duration: None,
            properties: BTreeMap::new(),
        };
        let encoded_empty = serde_json::to_vec(&empty).unwrap();
        assert_eq!(serde_json::from_slice::<CompilationAnalysis>(&encoded_empty).unwrap(), empty);
        assert!(
            serde_json::from_str::<CompilationAnalysis>(r#"{"floating_point_operations":"invalid"}"#)
                .unwrap_err()
                .to_string()
                .contains("invalid floating-point analysis value `invalid`"),
        );
    }

    #[test]
    fn test_compilation_analysis_display() {
        let analysis = CompilationAnalysis {
            floating_point_operations: Some(12.0),
            transcendental_operations: None,
            bytes_accessed: None,
            memory: None,
            generated_code_size_in_bytes: Some(64),
            replica_count: Some(1),
            partition_count: None,
            executable_fingerprint: None,
            compilation_duration: None,
            properties: BTreeMap::new(),
        };
        assert_eq!(
            analysis.to_string(),
            "XLA compilation analysis [flops=12, bytes accessed=unsupported, generated code=64 bytes, replicas=1, \
             partitions=unsupported]",
        );
    }

    #[test]
    fn test_session_analyze() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let staged = StagedFunction::<Session, Type, Type>::stage(
            |_, _, input| Ok(input.clone() + input),
            Vec::new(),
            ArrayType::new_static(DataType::F32, vec![4]).into(),
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let compiled = staged.lower(&session).unwrap().compile(&session).unwrap();
        let program = compiled.executable().compiled_program();

        // The first analysis queries the backend and retains its result on the compiled program, and later analyses
        // return that retained result.
        assert_eq!(program.compilation_analysis().get(), None);
        let analysis = session.analyze(compiled.executable());
        assert_eq!(analysis, program.analyze());
        assert_eq!(program.compilation_analysis().get(), Some(&analysis));
        assert_eq!(session.analyze(compiled.executable()), analysis);
    }

    #[test]
    fn test_session_analyze_cached_errors() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let staged = StagedFunction::<Session, Type, Type>::stage(
            |_, _, input| Ok(input),
            Vec::new(),
            ArrayType::scalar(DataType::F32).into(),
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let compiled = staged.lower(&session).unwrap().compile(&session).unwrap();
        compiled
            .program()
            .compilation_analysis()
            .set(Err(ryft_pjrt::Error::invalid_argument("analysis query failed").into()))
            .unwrap();

        // Repeated access preserves the runtime's category and diagnostic rather than relabeling cached failures
        // as invalid analysis data or adding another display prefix.
        for _ in 0..2 {
            let error = session.analyze(compiled.executable()).unwrap_err();
            assert!(matches!(
                &error,
                Error::Pjrt(ryft_pjrt::Error::InvalidArgument { message, .. }) if message == "analysis query failed",
            ));
            assert_eq!(error.to_string(), "analysis query failed");
        }
    }

    #[test]
    fn test_compiled_program_analyze() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let staged = StagedFunction::<Session, Type, Type>::stage(
            |_, _, input| Ok(input.clone() + input),
            Vec::new(),
            ArrayType::new_static(DataType::F32, vec![4]).into(),
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let compiled = staged.lower(&session).unwrap().compile(&session).unwrap();
        let program = compiled.executable().compiled_program();
        let analysis = program.analyze().unwrap();

        // The CPU plugin implements no cost analysis, so every cost property is absent.
        assert_eq!(analysis.floating_point_operations(), None);
        assert_eq!(analysis.transcendental_operations(), None);
        assert_eq!(analysis.bytes_accessed(), None);
        assert_eq!(analysis.properties(), &BTreeMap::new());

        // The memory statistics count one `f32` vector with four elements as the input and another one as the output.
        let memory = analysis.memory().unwrap();
        assert_eq!(memory.device_generated_code_size_in_bytes(), 0);
        assert_eq!(memory.device_input_size_in_bytes(), 16);
        assert_eq!(memory.device_output_size_in_bytes(), 16);
        assert_eq!(memory.device_alias_size_in_bytes(), 0);
        assert_eq!(memory.device_temporary_size_in_bytes(), 0);
        assert_eq!(memory.device_peak_memory_in_bytes(), 32);
        assert_eq!(memory.device_total_memory_in_bytes(), 0);
        assert_eq!(memory.device_total_allocation_bytes(), 32);
        assert_eq!(memory.device_indefinite_allocations(), 32);
        assert_eq!(memory.device_peak_unpadded_heap_bytes(), 32);
        assert_eq!(memory.host_generated_code_size_in_bytes(), 0);
        assert_eq!(memory.host_input_size_in_bytes(), 0);
        assert_eq!(memory.host_output_size_in_bytes(), 0);
        assert_eq!(memory.host_alias_size_in_bytes(), 0);
        assert_eq!(memory.host_temporary_size_in_bytes(), 0);

        // The fingerprint is a hash that the plugin chooses, so only its presence is stable.
        assert_eq!(analysis.generated_code_size_in_bytes(), Some(0));
        assert_eq!(analysis.replica_count(), Some(1));
        assert_eq!(analysis.partition_count(), Some(1));
        assert!(analysis.executable_fingerprint().is_some());
        assert_eq!(analysis.compilation_duration(), program.compilation_duration());

        // The query does not update the analysis cache of the program.
        assert_eq!(program.compilation_analysis().get(), None);
    }

    #[test]
    fn test_numeric_analysis_property() {
        let properties = BTreeMap::from([
            ("flops".to_string(), AnalysisValue::Integer(12)),
            ("floating_point_operations".to_string(), AnalysisValue::Integer(7)),
            ("transcendentals".to_string(), AnalysisValue::Float(2.5)),
            ("bytes_accessed".to_string(), AnalysisValue::Boolean(true)),
        ]);
        assert_eq!(numeric_analysis_property(&properties, &["flops"]), Ok(Some(12.0)));
        assert_eq!(numeric_analysis_property(&properties, &["transcendentals"]), Ok(Some(2.5)));
        assert_eq!(numeric_analysis_property(&properties, &["missing"]), Ok(None));

        // The first name that is present wins, and absent names are skipped.
        assert_eq!(numeric_analysis_property(&properties, &["flops", "floating_point_operations"]), Ok(Some(12.0)));
        assert_eq!(numeric_analysis_property(&properties, &["missing", "floating_point_operations"]), Ok(Some(7.0)));

        // A property that is present under a requested name must be numeric.
        assert!(matches!(
            numeric_analysis_property(&properties, &["bytes_accessed"]),
            Err(Error::Compilation(CompilationError::InvalidAnalysis { reason }))
                if reason == "property `bytes_accessed` is not numeric",
        ));
    }

    #[test]
    fn test_optional_pjrt_analysis() {
        assert_eq!(optional_pjrt_analysis(Ok(3usize)), Ok(Some(3)));
        assert_eq!(optional_pjrt_analysis::<usize>(Err(ryft_pjrt::Error::unimplemented("cost"))), Ok(None));
        assert_eq!(optional_pjrt_analysis::<usize>(Err(ryft_pjrt::Error::unavailable("cost"))), Ok(None));
        assert!(matches!(
            optional_pjrt_analysis::<usize>(Err(ryft_pjrt::Error::invalid_argument("cost failed"))),
            Err(Error::Pjrt(ryft_pjrt::Error::InvalidArgument { message, .. })) if message == "cost failed",
        ));
    }
}
