//! Authenticated artifacts for managed kernel calls. A [`KernelCompilerBinding`](crate::KernelCompilerBinding) can
//! reuse the output of a local compiler through the session's [`DiskCache`]. Only the adapter attributes persist.
//! Each hit rebuilds the call against the current verified signature, including its aliases, layouts, effects, and
//! source locations. The [`KernelCustomCallAdapter`] checks the native payload before lowering continues.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use ryft_core::{CustomCallAttribute, CustomCallBatching, CustomCallInputOutputAlias, CustomCallOperation, DiskCache};
use ryft_kernels::{KERNEL_KEY_VERSION, KernelExtension, VerifiedKernel};

use crate::compilation::authentication::{CacheKey, Purpose};
use crate::compilation::persistence::PersistentEnvelope;
use crate::kernels::{
    CustomCallOperationKernelExtension, KERNEL_PROVENANCE_ATTRIBUTE, KernelCallError, KernelCustomCallAdapter,
    validate_kernel_effects, with_kernel_provenance,
};
use crate::{CustomCallOperationExtension, RuntimeRequirement};

/// A single authenticated cache entry. Only the live binding supplies the handler name and authority to use it.
pub(super) struct KernelArtifact<'o> {
    /// Session storage, shared with the tuning and executable caches.
    disk: &'o DiskCache,

    /// Local credential kept outside the cache directory.
    authentication: &'o CacheKey,

    /// Handler of the current compiler binding.
    target: &'o str,

    /// Exact lookup identity, also covered by the authentication tag.
    key: [u8; 32],
}

impl<'o> KernelArtifact<'o> {
    /// Storage namespace for the first version of the managed artifact format.
    const NAMESPACE: &str = "ryft.kernel.v1";

    /// Separates the JSON attributes from the optional binary image.
    const MAGIC: &[u8; 8] = b"RYFTKER1";

    /// Binds the verified source to its runtime and complete producer configuration, including live execution facts.
    pub(super) fn new<Extension: KernelExtension>(
        disk: &'o DiskCache,
        authentication: &'o CacheKey,
        target: &'o str,
        kernel: &VerifiedKernel<'_, Extension>,
        configuration: &[u8],
        adapter_configuration: &[u8],
    ) -> Result<Self, KernelCallError> {
        let mut digest = Sha256::new();
        digest.update(Self::MAGIC);
        digest.update(KERNEL_KEY_VERSION.to_le_bytes());
        digest.update(RuntimeRequirement::builtin(target).abi_version().to_le_bytes());

        let semantic = kernel.definition().semantic_key()?;
        for bytes in [target.as_bytes(), semantic.as_bytes(), configuration, adapter_configuration] {
            digest.update((bytes.len() as u64).to_le_bytes());
            digest.update(bytes);
        }

        Ok(Self { disk, authentication, target, key: digest.finalize().into() })
    }

    /// Rejects incompatible or unverifiable records before handing any native bytes to the adapter.
    pub(super) fn load<Extension: KernelExtension, Output>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        configuration: &[u8],
        adapter: &impl KernelCustomCallAdapter<Output, Extension>,
        adapter_configuration: &[u8],
    ) -> Option<CustomCallOperation> {
        let bytes = self.disk.get_auxiliary(Self::NAMESPACE, &self.key).ok()??;
        let payload = self.authentication.open(Purpose::Kernel, &self.key, &bytes)?;
        let envelope = PersistentEnvelope::read(Self::MAGIC, payload).ok()??;
        let attributes: Vec<(String, Attribute)> = serde_json::from_slice(envelope.record()).ok()?;
        let mut image = (!envelope.payload().is_empty()).then(|| envelope.payload());
        let logical = kernel.definition().operation();

        let mut call = CustomCallOperation::new(self.target, logical.parameter_output_types().cloned().collect())
            .with_input_layouts(logical.parameter_input_types().map(|input| input.layout().cloned()))
            .with_input_output_aliases(
                logical.aliases().into_iter().map(|(output, input)| CustomCallInputOutputAlias::new(input, output)),
            )
            .ok()?;

        if let Some(effect) = validate_kernel_effects(kernel.effects()).ok()? {
            call = call.with_effect_class(effect);
        }

        for (name, attribute) in attributes {
            let value = match attribute {
                Attribute::String(text) => CustomCallAttribute::String(text.into_owned()),
                Attribute::I64(value) => CustomCallAttribute::I64(value),
                Attribute::Image => CustomCallAttribute::Bytes(image.take()?.to_vec()),
            };
            call = call.with_attribute(name, value);
        }

        if image.is_some() || call.runtime_requirements().ok()? != [RuntimeRequirement::builtin(self.target)] {
            return None;
        }

        call.validate_kernel_identity(kernel, Some((configuration, adapter_configuration))).ok()?;
        let call = with_kernel_provenance(kernel, call).ok()?;
        adapter.accepts_cached_call(kernel, &call).then_some(call)
    }

    /// Returns whether a canonical managed call was persisted. Execution always uses the locally compiled call,
    /// including when the adapter declines caching or the disk rejects a write.
    pub(super) fn store<Extension: KernelExtension, Output>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        adapter: &impl KernelCustomCallAdapter<Output, Extension>,
        call: &CustomCallOperation,
    ) -> bool {
        let logical = kernel.definition().operation();
        if call.target_name() != self.target
            || call.batching() != CustomCallBatching::Rejected
            || call
                .input_layouts()
                .iter()
                .map(Option::as_ref)
                .ne(logical.parameter_input_types().map(|input| input.layout()))
            || !adapter.accepts_cached_call(kernel, call)
        {
            return false;
        }

        let mut attributes = Vec::new();
        let mut image = None;
        for (name, value) in call.attributes() {
            if name == KERNEL_PROVENANCE_ATTRIBUTE {
                continue;
            }
            let attribute = match value {
                CustomCallAttribute::String(text) => Attribute::String(Cow::Borrowed(text)),
                CustomCallAttribute::I64(value) => Attribute::I64(*value),
                CustomCallAttribute::Bytes(bytes) if image.is_none() && !bytes.is_empty() => {
                    image = Some(bytes.as_slice());
                    Attribute::Image
                }
                _ => return false,
            };
            attributes.push((name, attribute));
        }

        let Ok(record) = serde_json::to_vec(&attributes) else { return false };
        let payload = PersistentEnvelope::write(Self::MAGIC, &record, image.unwrap_or_default());
        let bytes = self.authentication.seal(Purpose::Kernel, &self.key, &payload);
        self.disk.put_auxiliary(Self::NAMESPACE, &self.key, &bytes).is_ok()
    }
}

/// The attribute subset needed by the CUDA and ROCm adapters, preserving order without expanding binary code as JSON.
#[derive(Serialize, Deserialize)]
enum Attribute<'o> {
    /// Textual configuration or payload metadata.
    String(Cow<'o, str>),

    /// A schema version.
    I64(i64),

    /// The binary image carried in the envelope's payload.
    Image,
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use crate::ORDERED_IO_RUNTIME_IDENTIFIER;
    use crate::kernels::KernelCustomCall;
    use crate::kernels::tests::{ImageAdapter, definition};

    use super::*;

    #[test]
    fn test_kernel_artifact_load() {
        let directory = tempdir().unwrap();
        let disk = DiskCache::open(directory.path()).unwrap();
        let authentication = CacheKey::for_test();
        let source = definition();
        let kernel = source.verify().unwrap();
        let adapter = ImageAdapter::default();
        let target = ORDERED_IO_RUNTIME_IDENTIFIER;
        let key = adapter.configuration_key().unwrap();
        let entry = KernelArtifact::new(&disk, &authentication, target, &kernel, b"first", &key).unwrap();
        let call = KernelCustomCall::from_output(&kernel, b"first", &(), &adapter).unwrap();
        assert!(entry.store(&kernel, &adapter, call.operation()));
        assert_eq!(entry.load(&kernel, b"first", &adapter, &key).as_ref(), Some(call.operation()));
        assert!(entry.load(&kernel, b"wrong", &adapter, &key).is_none());

        // Recompute the ordinary disk checksum for every substitution. Only the authenticated record binds the
        // complete binary image to the producer and distinguishes it from an executable.
        let mut bytes = disk.get_auxiliary(KernelArtifact::NAMESPACE, &entry.key).unwrap().unwrap();
        let other = KernelArtifact::new(&disk, &authentication, target, &kernel, b"second", &key).unwrap();
        disk.put_auxiliary(KernelArtifact::NAMESPACE, &other.key, &bytes).unwrap();
        assert!(other.load(&kernel, b"second", &adapter, &key).is_none());

        let raw = authentication.open(Purpose::Kernel, &entry.key, &bytes).unwrap().to_vec();
        let executable = authentication.seal(Purpose::Executable, &entry.key, &raw);
        *bytes.last_mut().unwrap() ^= 1;
        for invalid in [raw, executable, bytes] {
            disk.put_auxiliary(KernelArtifact::NAMESPACE, &entry.key, &invalid).unwrap();
            assert!(entry.load(&kernel, b"first", &adapter, &key).is_none());
        }
    }
}
