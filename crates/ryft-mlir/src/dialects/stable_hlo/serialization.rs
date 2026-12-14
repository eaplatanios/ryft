//! StableHLO versions and portable artifacts. A StableHLO portable artifact is MLIR bytecode of a module whose
//! StableHLO operations have been converted to the versioned HLO (i.e., vHLO) [`Dialect`](crate::Dialect) of a
//! particular StableHLO version. Consumers built with a compatible StableHLO version can deserialize such an artifact
//! back into StableHLO, which makes artifacts suitable for storage and for exchange between programs that are built
//! against different StableHLO revisions. The guarantees are described in the
//! [official compatibility documentation](https://openxla.org/stablehlo/compatibility).
//!
//! [`Module::serialize_stable_hlo_portable_artifact`] produces an artifact for a target version and
//! [`Context::deserialize_stable_hlo_portable_artifact`] parses one into a [`Module`]. Target versions are strings of
//! the form `major.minor.patch` and are obtained from [`stable_hlo_current_version`], [`stable_hlo_minimum_version`],
//! or [`CompatibilityRequirement::version`].

use ryft_xla_sys::bindings::{
    MlirStablehloCompatibilityRequirement, MlirStablehloCompatibilityRequirement_MAX,
    MlirStablehloCompatibilityRequirement_NONE, MlirStablehloCompatibilityRequirement_WEEK_4,
    MlirStablehloCompatibilityRequirement_WEEK_12, MlirStringCallback, mlirModuleFromOperation, mlirModuleGetOperation,
    mlirOperationClone, stablehloDeserializePortableArtifactNoError, stablehloGetApiVersion,
    stablehloGetCurrentVersion, stablehloGetMinimumVersion, stablehloSerializePortableArtifactFromModule,
    stablehloVersionFromCompatibilityRequirement,
};

use crate::support::{write_to_bytes_callback, write_to_string_callback};
use crate::{Context, Error, LogicalResult, Module, StringRef};

/// Compatibility window that a StableHLO portable artifact must satisfy. Each requirement selects the oldest
/// StableHLO version that a consumer released within that window can still deserialize, as described in the
/// [official compatibility documentation](https://openxla.org/stablehlo/compatibility).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CompatibilityRequirement {
    /// No compatibility requirement, which selects the current StableHLO version.
    None,

    /// Compatibility with consumers released within the last four weeks.
    FourWeeks,

    /// Compatibility with consumers released within the last twelve weeks.
    TwelveWeeks,

    /// The widest compatibility that StableHLO supports, which selects the minimum StableHLO version.
    Maximum,
}

impl CompatibilityRequirement {
    /// Returns the [`MlirStablehloCompatibilityRequirement`] that corresponds to this [`CompatibilityRequirement`] and
    /// which can be passed to functions in the StableHLO C API. This function is marked as unsafe because handling the
    /// MLIR C API representations in Rust is generally not safe and should not be necessary outside of this library.
    /// However, it is still supported via making functions like this one public so that users of this library can
    /// extend it with yet unsupported features that the underlying MLIR C API supports.
    pub unsafe fn to_c_api(self) -> MlirStablehloCompatibilityRequirement {
        match self {
            Self::None => MlirStablehloCompatibilityRequirement_NONE,
            Self::FourWeeks => MlirStablehloCompatibilityRequirement_WEEK_4,
            Self::TwelveWeeks => MlirStablehloCompatibilityRequirement_WEEK_12,
            Self::Maximum => MlirStablehloCompatibilityRequirement_MAX,
        }
    }

    /// Returns the StableHLO version (i.e., a string of the form `major.minor.patch`) that satisfies this
    /// [`CompatibilityRequirement`] and which can be passed to [`Module::serialize_stable_hlo_portable_artifact`].
    pub fn version(self) -> Result<String, Error> {
        read_version(|callback, data| unsafe {
            stablehloVersionFromCompatibilityRequirement(self.to_c_api(), callback, data)
        })
    }
}

/// Returns the version of the StableHLO C API that this library is linked against.
#[inline]
pub fn stable_hlo_api_version() -> i32 {
    unsafe { stablehloGetApiVersion() }
}

/// Returns the current StableHLO version (i.e., a string of the form `major.minor.patch`), which is the newest version
/// that [`Module::serialize_stable_hlo_portable_artifact`] can target.
#[inline]
pub fn stable_hlo_current_version() -> Result<String, Error> {
    read_version(|callback, data| unsafe { stablehloGetCurrentVersion(callback, data) })
}

/// Returns the minimum StableHLO version (i.e., a string of the form `major.minor.patch`), which is the oldest version
/// that [`Module::serialize_stable_hlo_portable_artifact`] can target and that
/// [`Context::deserialize_stable_hlo_portable_artifact`] can read.
#[inline]
pub fn stable_hlo_minimum_version() -> Result<String, Error> {
    read_version(|callback, data| unsafe { stablehloGetMinimumVersion(callback, data) })
}

impl Module<'_, '_> {
    /// Serializes this [`Module`] as a StableHLO portable artifact for the provided StableHLO version. The artifact is
    /// MLIR bytecode in which StableHLO operations are represented in the versioned HLO (i.e., vHLO) dialect of that
    /// version, and it can be read back with [`Context::deserialize_stable_hlo_portable_artifact`]. This module is not
    /// modified, because the conversion runs on a copy of it.
    ///
    /// Refer to the [official StableHLO documentation](https://openxla.org/stablehlo/compatibility) for the
    /// compatibility guarantees of portable artifacts.
    ///
    /// # Parameters
    ///
    ///   - `target_version`: StableHLO version of the artifact (i.e., a string of the form `major.minor.patch`)
    ///     between [`stable_hlo_minimum_version`] and [`stable_hlo_current_version`], inclusive.
    ///   - `allow_other_dialects`: Whether operations, attributes, and types of dialects other than StableHLO and the
    ///     builtin and `func` dialects (e.g., Shardy meshes and shardings) may appear in the artifact. They are
    ///     serialized unchanged, so the artifact makes no compatibility guarantees about them, and a context that
    ///     deserializes it must have those dialects loaded.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if the target version is malformed or outside the supported range, or if the
    /// module cannot be converted to vHLO (e.g., because it contains operations of other dialects while
    /// `allow_other_dialects` is `false`). MLIR also emits diagnostics that describe the failure.
    pub fn serialize_stable_hlo_portable_artifact<V: AsRef<str>>(
        &self,
        target_version: V,
        allow_other_dialects: bool,
    ) -> Result<Vec<u8>, Error> {
        // The native serializer converts the module that it receives to vHLO in place, so we serialize a copy and
        // keep this module unchanged. The copy is a new top-level `builtin.module` operation that the returned
        // `Module` owns and destroys when it is dropped.
        let module = {
            let _guard = self.context().borrow();
            unsafe {
                let operation = mlirOperationClone(mlirModuleGetOperation(self.to_c_api()));
                Module::from_c_api(mlirModuleFromOperation(operation), self.context())?
            }
        };

        // The conversion runs a pass manager over the module and may load dialects into the context, so we hold
        // a mutable borrow of the context for the duration of the call.
        let _guard = self.context().borrow_mut();
        let mut bytes = Vec::new();
        let result = unsafe {
            LogicalResult::from_c_api(stablehloSerializePortableArtifactFromModule(
                module.to_c_api(),
                StringRef::from(target_version.as_ref()).to_c_api(),
                Some(write_to_bytes_callback),
                &mut bytes as *mut _ as *mut std::ffi::c_void,
                allow_other_dialects,
            ))
        };

        if result.is_failure() {
            return Err(Error::invalid_argument(format!(
                "failed to serialize module as a StableHLO portable artifact for version `{}`",
                target_version.as_ref(),
            )));
        }

        Ok(bytes)
    }
}

impl<'t> Context<'t> {
    /// Deserializes a StableHLO portable artifact that was produced by
    /// [`Module::serialize_stable_hlo_portable_artifact`] into a [`Module`] owned by this [`Context`]. The versioned
    /// HLO (i.e., vHLO) operations of the artifact are upgraded to the current StableHLO version and converted back
    /// to StableHLO.
    ///
    /// The native deserializer loads the vHLO dialect, and the conversion back to StableHLO loads the StableHLO and
    /// `func` dialects, so they need not be loaded beforehand. Artifacts that were serialized with other dialects
    /// allowed additionally require those dialects (e.g., Shardy) to be loaded into this context by the caller,
    /// because otherwise their operations cannot be parsed. The bytes are parsed like
    /// [`Context::parse_module_from_bytes`] parses them, so textual vHLO is also accepted and empty bytes produce
    /// an empty module.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ParsingError`] if the bytes are not a valid portable artifact (e.g., because they are
    /// truncated), if the artifact uses a StableHLO version that is not supported, or if it contains operations of
    /// dialects that are not loaded. MLIR also emits diagnostics that describe the failure.
    pub fn deserialize_stable_hlo_portable_artifact<'c, B: AsRef<[u8]>>(
        &'c self,
        artifact: B,
    ) -> Result<Module<'c, 't>, Error> {
        unsafe {
            Module::from_c_api(
                stablehloDeserializePortableArtifactNoError(
                    StringRef::from(artifact.as_ref()).to_c_api(),
                    *self.handle.borrow_mut(),
                ),
                self,
            )
            .map_err(|_| Error::parsing_error("failed to deserialize StableHLO portable artifact"))
        }
    }
}

/// Reads a StableHLO version string that `function` reports through an [`MlirStringCallback`] and its user data.
fn read_version<F: FnOnce(MlirStringCallback, *mut std::ffi::c_void)>(function: F) -> Result<String, Error> {
    // `write_to_string_callback` requires its user data to point to a `(String, Result<(), Utf8Error>)` tuple.
    let mut data: (String, Result<(), std::str::Utf8Error>) = (String::new(), Ok(()));
    function(Some(write_to_string_callback), &mut data as *mut _ as *mut std::ffi::c_void);
    data.1
        .map(|_| data.0)
        .map_err(|_| Error::internal("StableHLO reported a version that is not valid UTF-8"))
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::DialectHandle;

    use super::*;

    /// Parses a StableHLO version string of the form `major.minor.patch` into a tuple that is ordered like the
    /// versions that it represents, panicking if the string is malformed.
    fn parse_version(version: &str) -> (u32, u32, u32) {
        let components = version.split('.').map(|component| component.parse::<u32>().unwrap()).collect::<Vec<_>>();
        assert_eq!(components.len(), 3, "malformed StableHLO version `{version}`");
        (components[0], components[1], components[2])
    }

    #[test]
    fn test_compatibility_requirement_version() {
        // The exact versions change with every StableHLO upgrade, so we only check how they are ordered. Wider
        // compatibility windows select older versions.
        let none = parse_version(&CompatibilityRequirement::None.version().unwrap());
        let four_weeks = parse_version(&CompatibilityRequirement::FourWeeks.version().unwrap());
        let twelve_weeks = parse_version(&CompatibilityRequirement::TwelveWeeks.version().unwrap());
        let maximum = parse_version(&CompatibilityRequirement::Maximum.version().unwrap());
        assert!(maximum <= twelve_weeks);
        assert!(twelve_weeks <= four_weeks);
        assert!(four_weeks <= none);
    }

    #[test]
    fn test_stable_hlo_api_version() {
        assert!(stable_hlo_api_version() > 0);
    }

    #[test]
    fn test_stable_hlo_current_version() {
        let current_version = stable_hlo_current_version().unwrap();
        assert_eq!(CompatibilityRequirement::None.version(), Ok(current_version.clone()));
        assert!(
            parse_version(&CompatibilityRequirement::FourWeeks.version().unwrap()) <= parse_version(&current_version)
        );
    }

    #[test]
    fn test_stable_hlo_minimum_version() {
        let minimum_version = stable_hlo_minimum_version().unwrap();
        assert_eq!(CompatibilityRequirement::Maximum.version(), Ok(minimum_version.clone()));
        assert!(
            parse_version(&minimum_version) <= parse_version(&CompatibilityRequirement::FourWeeks.version().unwrap())
        );
    }

    #[test]
    fn test_module_serialize_stable_hlo_portable_artifact() {
        let context = Context::new();
        context.load_dialect(DialectHandle::func().unwrap()).unwrap();
        context.load_dialect(DialectHandle::stable_hlo().unwrap()).unwrap();
        let source = indoc! {"
            module {
              func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                %1 = stablehlo.negate %0 : tensor<4xf32>
                return %1 : tensor<4xf32>
              }
            }
        "};
        let module = context.parse_module(source).unwrap();

        // Artifacts are MLIR bytecode, and serialization leaves the source module unchanged.
        let current_artifact =
            module.serialize_stable_hlo_portable_artifact(stable_hlo_current_version().unwrap(), false).unwrap();
        assert_eq!(&current_artifact[..4], b"ML\xefR");
        assert_eq!(module.to_string(), source);

        // Artifacts of the current and of the minimum version both reproduce the module in a fresh context.
        let minimum_artifact =
            module.serialize_stable_hlo_portable_artifact(stable_hlo_minimum_version().unwrap(), false).unwrap();
        let context = Context::new();
        let deserialized_module = context.deserialize_stable_hlo_portable_artifact(&current_artifact).unwrap();
        assert!(deserialized_module.verify().unwrap());
        assert_eq!(deserialized_module.to_string(), source);
        let deserialized_module = context.deserialize_stable_hlo_portable_artifact(&minimum_artifact).unwrap();
        assert!(deserialized_module.verify().unwrap());
        assert_eq!(deserialized_module.to_string(), source);
    }

    #[test]
    fn test_module_serialize_stable_hlo_portable_artifact_with_other_dialects() {
        let context = Context::new();
        context.load_dialect(DialectHandle::func().unwrap()).unwrap();
        context.load_dialect(DialectHandle::stable_hlo().unwrap()).unwrap();
        context.load_dialect(DialectHandle::shardy().unwrap()).unwrap();
        let source = indoc! {r#"
            module {
              sdy.mesh @mesh = <["x"=2]>
              func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<4xf32> {
                %0 = stablehlo.negate %arg0 : tensor<4xf32>
                return %0 : tensor<4xf32>
              }
            }
        "#};
        let module = context.parse_module(source).unwrap();
        let current_version = stable_hlo_current_version().unwrap();

        // Shardy operations and attributes are serialized unchanged when other dialects are allowed, and the
        // deserializing context must have the Shardy dialect loaded.
        let artifact = module.serialize_stable_hlo_portable_artifact(&current_version, true).unwrap();
        let context = Context::new();
        context.load_dialect(DialectHandle::shardy().unwrap()).unwrap();
        let deserialized_module = context.deserialize_stable_hlo_portable_artifact(&artifact).unwrap();
        assert!(deserialized_module.verify().unwrap());
        assert_eq!(deserialized_module.to_string(), source);

        // Without that permission, the function that carries the Shardy sharding cannot be converted to vHLO, and the
        // failed conversion leaves the source module unchanged.
        assert!(matches!(
            module.serialize_stable_hlo_portable_artifact(&current_version, false),
            Err(Error::InvalidArgument { message, .. }) if message == format!(
                "failed to serialize module as a StableHLO portable artifact for version `{current_version}`",
            ),
        ));
        assert_eq!(module.to_string(), source);
    }

    #[test]
    fn test_module_serialize_stable_hlo_portable_artifact_with_invalid_target_version() {
        let context = Context::new();
        let module = context.parse_module("module {}").unwrap();
        assert!(matches!(
            module.serialize_stable_hlo_portable_artifact("foo", false),
            Err(Error::InvalidArgument { message, .. })
                if message == "failed to serialize module as a StableHLO portable artifact for version `foo`",
        ));
        assert!(matches!(
            module.serialize_stable_hlo_portable_artifact("999.0.0", false),
            Err(Error::InvalidArgument { message, .. })
                if message == "failed to serialize module as a StableHLO portable artifact for version `999.0.0`",
        ));
    }

    #[test]
    fn test_context_deserialize_stable_hlo_portable_artifact() {
        let context = Context::new();
        context.load_dialect(DialectHandle::func().unwrap()).unwrap();
        context.load_dialect(DialectHandle::stable_hlo().unwrap()).unwrap();
        context.load_dialect(DialectHandle::shardy().unwrap()).unwrap();
        let module = context
            .parse_module(indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.negate %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#})
            .unwrap();
        let artifact =
            module.serialize_stable_hlo_portable_artifact(stable_hlo_current_version().unwrap(), true).unwrap();
        let context = Context::new();

        // Artifacts with operations of dialects that are not loaded cannot be parsed.
        assert!(matches!(
            context.deserialize_stable_hlo_portable_artifact(&artifact),
            Err(Error::ParsingError { message, .. }) if message == "failed to deserialize StableHLO portable artifact",
        ));

        // Garbage and truncated artifacts produce errors.
        context.load_dialect(DialectHandle::shardy().unwrap()).unwrap();
        assert!(matches!(
            context.deserialize_stable_hlo_portable_artifact(b"garbage"),
            Err(Error::ParsingError { message, .. }) if message == "failed to deserialize StableHLO portable artifact",
        ));
        assert!(matches!(
            context.deserialize_stable_hlo_portable_artifact([0, 255, 13, 7]),
            Err(Error::ParsingError { message, .. }) if message == "failed to deserialize StableHLO portable artifact",
        ));
        assert!(matches!(
            context.deserialize_stable_hlo_portable_artifact(&artifact[..artifact.len() / 2]),
            Err(Error::ParsingError { message, .. }) if message == "failed to deserialize StableHLO portable artifact",
        ));
        assert!(matches!(
            context.deserialize_stable_hlo_portable_artifact(&artifact[..artifact.len() - 1]),
            Err(Error::ParsingError { message, .. }) if message == "failed to deserialize StableHLO portable artifact",
        ));

        // Empty bytes are parsed as an empty textual module.
        assert_eq!(context.deserialize_stable_hlo_portable_artifact(b"").unwrap().to_string(), "module {\n}\n");
    }
}
