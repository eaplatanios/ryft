//! Provides functionality for packing read-only kernel inputs into one byte vector for transfer to the device.
//!
//! A [`KernelInputBatch`] fixes the types and order of the inputs. Pack each new set of host values with the same batch
//! and stage its inverse once before the kernel call. The kernel still receives its original typed inputs. The packed
//! vector carries no lengths, type tags or other metadata. For repeated transfers, use [`KernelInputBatch::pack_into`]
//! with a caller-owned buffer or [`KernelInputBatch::try_pack`] with a fixed set of [`KernelInputBuffers`] shared with
//! the transport. When admission can take several attempts, [prepare](KernelInputBatch::prepare_inputs) the arrived
//! inputs once. The borrowed arrays cannot change between validation and copying. When several compatible requests are
//! already available, use a [group](KernelInputBatch::group) to send their prepared inputs in one packet.
//! [Fill vacant lanes](KernelInputGroup::try_pack_partial) with an explicit set of inputs if the kernel knows how to
//! skip inactive requests.

use std::ops::Range;
use std::sync::Arc;

use ryft_core::macros::check_count;
use ryft_core::{
    Array, ArrayAddressing, ArrayType, ConvertElementType, DataType, MAX_DIMENSION_EXTENT, Memory, ProgramError,
    Reshape, Slice, TypeError, Typed,
};

/// The ordered input types and byte ranges of one dense host transfer.
///
/// The ordered types returned by [`Self::input_types`] form the batch's input signature. The batch also records where
/// each input starts and ends in the packed byte vector.
///
/// The encoding concatenates logical row-major array bytes, least significant byte first within each element. It
/// preserves the bits of floating-point values, including NaN payloads and signed zeros. Only an explicitly aligned
/// [group](Self::group) can introduce padding. The sender and receiver must agree on the batch, since the byte count
/// alone cannot identify it.
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, ArrayType, DataType, ProgramError};
/// # use ryft_kernels::KernelInputBatch;
/// # fn example() -> Result<(), ProgramError> {
/// let batch = KernelInputBatch::new(vec![
///     ArrayType::scalar(DataType::U32),
///     ArrayType::new_static(DataType::I16, [2]),
/// ])?;
///
/// let count = Array::scalar(2u32)?;
/// let offsets = Array::vector(vec![7i16, -1])?;
/// let packed = batch.pack(&[&count, &offsets])?;
///
/// assert_eq!(packed.storage_bytes(), &[2, 0, 0, 0, 7, 0, 255, 255]);
/// assert_eq!(batch.unpack(&packed)?, vec![count, offsets]);
/// # Ok(())
/// # }
/// # example().unwrap();
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelInputBatch {
    /// Types in the same order as the host inputs and unpacked values.
    input_types: Arc<[ArrayType]>,

    /// `U8` vector with the aggregate byte count.
    packed_type: ArrayType,

    /// Exclusive byte ranges in the vector, including empty ranges for zero-element arrays.
    ranges: Vec<Range<usize>>,
}

impl KernelInputBatch {
    /// Creates a batch by validating the input types and assigning each input a byte range without padding.
    ///
    /// # Parameters
    ///
    ///   - `types`: Unplaced, statically shaped integer or real floating-point arrays with whole-byte elements. Use
    ///     default memory and no explicit layout or sharding. Scalars, zero-element arrays and an empty list of input
    ///     types are supported.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for unsupported types or metadata, or if any dimension, input size or aggregate size
    /// cannot be represented on the host or by the staged operations.
    #[inline]
    pub fn new(types: Vec<ArrayType>) -> Result<Self, ProgramError> {
        Self::with_alignment(types, 1)
    }

    /// Creates a batch with aligned byte ranges that both host copies and staged slices use.
    ///
    /// # Parameters
    ///
    ///   - `types`: Input types in packing order, subject to the same constraints as [`Self::new`].
    ///   - `alignment`: Required alignment in bytes. Each input starts at the first available byte offset that is a
    ///     multiple of this positive value. Use `1` to pack the inputs without padding.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for unsupported input types or metadata, or if a dimension, input size, aligned
    /// offset or total byte count cannot be represented on the host or by the staged operations.
    fn with_alignment(types: Vec<ArrayType>, alignment: usize) -> Result<Self, ProgramError> {
        let mut ranges = Vec::with_capacity(types.len());
        let mut start = 0usize;

        for (index, input) in types.iter().enumerate() {
            let data_type = input.data_type();
            if !(data_type.is_integer() || data_type.is_floating_point()) || !data_type.bit_width().is_multiple_of(8) {
                return Err(TypeError::invalid(format!(
                    "kernel input batch cannot reinterpret input {index} of element type `{data_type}` as bytes",
                ))
                .into());
            }

            if input.layout().is_some() || input.sharding().is_some() || input.memory() != Memory::Device {
                return Err(TypeError::invalid(format!(
                    "kernel input batch requires default memory and no layout or sharding for input {index}",
                ))
                .into());
            }

            let dimensions = input.static_dimensions().ok_or_else(|| {
                TypeError::invalid(format!("kernel input batch requires a static shape for input {index}"))
            })?;

            // A zero element count can otherwise conceal an unrepresentable extent on another axis.
            if dimensions.iter().any(|&extent| extent > MAX_DIMENSION_EXTENT) {
                return Err(TypeError::invalid(format!(
                    "kernel input batch input {index} exceeds the maximum dimension extent",
                ))
                .into());
            }

            let bytes = ArrayAddressing::new(input.clone())?.logical_byte_len();
            let offset = start
                .checked_next_multiple_of(alignment)
                .ok_or_else(|| TypeError::invalid("kernel input batch byte count exceeds the host array limit"))?;
            let end = offset
                .checked_add(bytes)
                .filter(|&end| end <= isize::MAX as usize)
                .ok_or_else(|| TypeError::invalid("kernel input batch byte count exceeds the host array limit"))?;
            ranges.push(offset..end);
            start = end;
        }

        Ok(Self { input_types: types.into(), packed_type: ArrayType::new_static(DataType::U8, [start]), ranges })
    }

    /// Returns the input types in packing order.
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        &self.input_types
    }

    /// Returns the type of the single byte vector to transfer.
    #[inline]
    pub fn packed_type(&self) -> &ArrayType {
        &self.packed_type
    }

    /// Creates a [`KernelInputGroup`] for `LANES` independent requests. Each request occupies one contiguous range in
    /// the packet and uses this batch's [input types](Self::input_types) in order. The group recomputes the byte
    /// offsets across the packet using `alignment`. Create the group once when specializing the program and reuse it
    /// for each set of prepared requests.
    ///
    /// # Parameters
    ///
    ///   - `alignment`: Align each field's byte offset from the packet base to this power of two. Use `1` for dense
    ///     packing. When a backend can pass a slice directly to a kernel, use its required alignment and transfer to a
    ///     suitably aligned allocation. Padding between fields is zero-filled.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for zero requests, invalid alignment or if the packet or its metadata exceeds the
    /// host allocation limit.
    pub fn group<const LANES: usize>(&self, alignment: usize) -> Result<KernelInputGroup<LANES>, ProgramError> {
        if !alignment.is_power_of_two() {
            return Err(ProgramError::InvalidArgument {
                message: "kernel input group alignment must be a power of two".to_string(),
            });
        }

        if LANES == 0 {
            return Err(ProgramError::InvalidArgument {
                message: "kernel input group size must be positive".to_string(),
            });
        }

        // Check before repeating the fields. A zero-byte packet can still require many type and range entries, and even
        // an empty signature has one result vector per request.
        let limit = isize::MAX as usize / LANES;
        let metadata = size_of::<ArrayType>() + size_of::<Range<usize>>();
        if self.byte_len() > limit || self.input_types.len() > limit / metadata || size_of::<Vec<()>>() > limit {
            return Err(ProgramError::InvalidArgument {
                message: "kernel input group exceeds the host allocation limit".to_string(),
            });
        }

        let count = self.input_types.len() * LANES;
        let mut types = Vec::new();
        types.try_reserve_exact(count).map_err(|_| ProgramError::InvalidArgument {
            message: "could not allocate the kernel input group signature".to_string(),
        })?;

        types.extend(self.input_types.iter().cycle().take(count).cloned());

        Ok(KernelInputGroup {
            input_types: Arc::clone(&self.input_types),
            batch: Self::with_alignment(types, alignment)?,
        })
    }

    /// Copies the inputs into one host vector in the order declared by [`Self::new`].
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Borrowed host arrays matching [`Self::input_types`] exactly.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an incorrect input count or any input whose type or storage size differs from the
    /// corresponding entry of [`Self::input_types`]. All inputs are checked before allocating the result.
    pub fn pack(&self, inputs: &[&Array]) -> Result<Array, ProgramError> {
        self.validate_inputs(inputs)?;

        // Every `U8` bit pattern is valid, so assembling the packet directly avoids a second validation pass.
        let mut packet = Array::uninitialized(self.packed_type.clone())?;
        self.copy_inputs(packet.storage_bytes_mut(), inputs.iter().map(|input| input.storage_bytes()));

        Ok(packet)
    }

    /// Packs the same bytes as [`Self::pack`] into existing storage. All checks precede the first write.
    ///
    /// # Parameters
    ///
    ///   - `destination`: Storage for exactly one packed vector.
    ///   - `inputs`: Borrowed host arrays matching [`Self::input_types`] in order.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] when the destination size, input count, type or storage size is incorrect. On error
    /// the entire destination is unchanged.
    pub fn pack_into(&self, destination: &mut [u8], inputs: &[&Array]) -> Result<(), ProgramError> {
        let expected = self.byte_len();
        if destination.len() != expected {
            return Err(TypeError::invalid(format!(
                "kernel input batch expected {} destination bytes but got {}",
                expected,
                destination.len(),
            ))
            .into());
        }

        self.validate_inputs(inputs)?;
        self.copy_inputs(destination, inputs.iter().map(|input| input.storage_bytes()));

        Ok(())
    }

    /// Packs into the next available slot in round-robin order without waiting or allocating another slot. Returns
    /// `Ok(None)` if every slot is still shared. The transport must retain a strong [`Arc`] until it finishes reading
    /// the bytes, including when the caller cancels the transfer or discards its result.
    ///
    /// # Parameters
    ///
    ///   - `buffers`: Slots created for this batch or another batch with the same types and packet length.
    ///   - `inputs`: Borrowed host arrays matching [`Self::input_types`] in order.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible buffers or any input error of [`Self::pack`], even if all slots are
    /// busy. Errors leave the bytes and the next slot unchanged.
    pub fn try_pack(
        &self,
        buffers: &mut KernelInputBuffers,
        inputs: &[&Array],
    ) -> Result<Option<Arc<[u8]>>, ProgramError> {
        buffers.validate_batch(self)?;
        self.validate_inputs(inputs)?;
        let fields = inputs.iter().map(|input| input.storage_bytes());
        Ok(buffers.try_fill(|destination| self.copy_inputs(destination, fields)))
    }

    /// Checks one set of arrived arrays and borrows their bytes in batch order without copying or allocating. Reuse the
    /// result across admission attempts while these exact inputs remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns the same count, type and storage errors as [`Self::pack`].
    pub fn prepare_inputs<'o, const N: usize>(
        &'o self,
        inputs: [&'o Array; N],
    ) -> Result<KernelPreparedInputs<'o, N>, ProgramError> {
        self.validate_inputs(&inputs)?;
        Ok(KernelPreparedInputs { batch: self, fields: inputs.map(Array::storage_bytes) })
    }

    /// Recovers the typed inputs using ordinary array operations, eagerly or while staging a program.
    ///
    /// Each wider element consumes a trailing axis of bytes in [`ConvertElementType::bitcast_element_type`]. The
    /// bitcast has a zero derivative. No numerical conversion or host readback is required.
    ///
    /// # Parameters
    ///
    ///   - `packed`: A byte vector produced by [`Self::pack`] or a staged value representing that vector.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `packed` does not have exactly [`Self::packed_type`] or the value's domain rejects
    /// a slice, reshape, or bitcast.
    pub fn unpack<V>(&self, packed: &V) -> Result<Vec<V>, ProgramError>
    where
        V: Typed<Type = ArrayType> + Slice + Reshape + ConvertElementType,
    {
        let actual = packed.r#type();
        if actual.as_ref() != &self.packed_type {
            return Err(TypeError::invalid(format!(
                "kernel input batch expected packed type `{}` but got `{}`",
                self.packed_type, actual,
            ))
            .into());
        }

        self.input_types
            .iter()
            .zip(&self.ranges)
            .map(|(input, range)| {
                let data_type = input.data_type();
                let mut dimensions = input.static_dimensions().unwrap();
                let width = data_type.bit_width() / 8;
                if width > 1 {
                    dimensions.push(width);
                }

                let bytes = packed.slice_axis(0, range.start, range.end, 1)?.reshape(dimensions)?;
                if data_type == DataType::U8 { Ok(bytes) } else { bytes.bitcast_element_type(data_type) }
            })
            .collect()
    }

    /// The last range ends at the packet boundary even when the last field is empty.
    fn byte_len(&self) -> usize {
        self.ranges.last().map_or(0, |range| range.end)
    }

    /// The usual case shares the signature with the binder. Independently specialized binders can agree too.
    fn matches_inputs(&self, types: &Arc<[ArrayType]>) -> bool {
        Arc::ptr_eq(&self.input_types, types) || self.input_types() == types.as_ref()
    }

    /// Checks every field independently before touching a destination or advancing the reuse cursor.
    fn validate_inputs(&self, inputs: &[&Array]) -> Result<(), ProgramError> {
        check_count!("input", inputs, self.input_types.len(), ProgramError);

        for (index, (array, expected)) in inputs.iter().zip(self.input_types()).enumerate() {
            let actual = array.r#type();
            if actual.as_ref() != expected {
                return Err(TypeError::invalid(format!(
                    "kernel input batch expected input {index} of type `{expected}` but got `{actual}`",
                ))
                .into());
            }

            if array.storage_bytes().len() != self.ranges[index].len() {
                return Err(TypeError::invalid(format!(
                    "kernel input batch expected {} bytes for input {} but got {}",
                    self.ranges[index].len(),
                    index,
                    array.storage_bytes().len(),
                ))
                .into());
            }
        }

        Ok(())
    }

    /// Copies validated dense input storage into a destination with the exact packed byte count.
    fn copy_inputs<'o>(&self, destination: &mut [u8], inputs: impl Iterator<Item = &'o [u8]>) {
        let mut end = 0;

        for (input, range) in inputs.zip(&self.ranges) {
            destination[end..range.start].fill(0);
            end = range.end;
            destination[range.clone()].copy_from_slice(input);
        }
    }
}

/// One packet for `LANES` requests with the same input batch. Use [`KernelInputBatch::group`] or a generated binder's
/// `group` function to create it. The caller chooses which requests can share one invocation and keeps their keys in
/// the same order through submission and publication. The group never waits for arrivals.
#[derive(Clone, Debug)]
pub struct KernelInputGroup<const LANES: usize> {
    /// The ordered signature of an individual request, shared with the originating batch.
    input_types: Arc<[ArrayType]>,

    /// The repeated signature, including each field's offset within the entire packet.
    batch: KernelInputBatch,
}

impl<const LANES: usize> KernelInputGroup<LANES> {
    /// Returns the complete packet layout for [`KernelInputBuffers::new`] and the staged program's input type.
    #[inline]
    pub fn batch(&self) -> &KernelInputBatch {
        &self.batch
    }

    /// Copies all requests into one free slot, without allocating intermediate packets. Returns `Ok(None)` if all slots
    /// are busy. The transport must retain the handle until it has finished reading the entire packet.
    ///
    /// # Parameters
    ///
    ///   - `buffers`: Slots created for [`Self::batch`].
    ///   - `requests`: Inputs prepared with [`KernelInputBatch::prepare_inputs`] for each individual request.
    ///
    /// # Errors
    ///
    /// Rejects a mismatched buffer or request signature before taking a slot, even if all slots are busy.
    pub fn try_pack<const FIELDS: usize>(
        &self,
        buffers: &mut KernelInputBuffers,
        requests: &[KernelPreparedInputs<'_, FIELDS>; LANES],
    ) -> Result<Option<Arc<[u8]>>, ProgramError> {
        self.try_pack_lanes(buffers, |index| &requests[index])
    }

    /// Packs requests at their assigned lane indices, copying `padding` into every vacant lane. Returns `Ok(None)` if
    /// every slot is busy. As in [`Self::try_pack`], keep the packet alive until the transport finishes reading it.
    ///
    /// The layout is identical to a full group, even when all lanes are vacant. The packet carries no implicit activity
    /// flags. Include an activity field in the batch when needed and ensure the kernel guards any effects of processing
    /// the padding. For example, give an inactive sequence a length of zero and skip its stores.
    ///
    /// # Parameters
    ///
    ///   - `buffers`: Slots created for [`Self::batch`].
    ///   - `requests`: Prepared inputs for each active request and [`None`] for each vacant lane.
    ///   - `padding`: Prepared inputs for one inactive request.
    ///
    /// # Errors
    ///
    /// Rejects incompatible buffers, requests or padding before taking a slot. Padding must match even when every lane
    /// is occupied.
    pub fn try_pack_partial<const FIELDS: usize>(
        &self,
        buffers: &mut KernelInputBuffers,
        requests: &[Option<KernelPreparedInputs<'_, FIELDS>>; LANES],
        padding: &KernelPreparedInputs<'_, FIELDS>,
    ) -> Result<Option<Arc<[u8]>>, ProgramError> {
        if !padding.batch.matches_inputs(&self.input_types) {
            return Err(TypeError::invalid("input group padding has a different batch").into());
        }

        self.try_pack_lanes(buffers, |index| requests[index].as_ref().unwrap_or(padding))
    }

    /// Unpacks the packet eagerly or during staging. Each result contains the fields of the corresponding request in
    /// the original batch order.
    ///
    /// # Errors
    ///
    /// Returns the type or domain errors of [`KernelInputBatch::unpack`] for the complete packet.
    pub fn unpack<V>(&self, packed: &V) -> Result<[Vec<V>; LANES], ProgramError>
    where
        V: Typed<Type = ArrayType> + Slice + Reshape + ConvertElementType,
    {
        let mut fields = self.batch.unpack(packed)?.into_iter();
        Ok(std::array::from_fn(|_| fields.by_ref().take(self.input_types.len()).collect()))
    }

    /// Recovers a fixed number of fields per lane using the given request batch. A generated binder uses this function
    /// to return each lane in its declared batch order without allocating a vector per request. Like [`Self::unpack`],
    /// this includes the fields of all vacant lanes.
    ///
    /// # Parameters
    ///
    ///   - `batch`: Expected signature of one request before grouping.
    ///   - `packed`: Complete byte vector, eagerly or during staging.
    ///
    /// # Errors
    ///
    /// Rejects an incompatible request signature or field count before unpacking. Propagates type and domain errors
    /// from [`KernelInputBatch::unpack`].
    pub fn unpack_fields<const FIELDS: usize, V>(
        &self,
        batch: &KernelInputBatch,
        packed: &V,
    ) -> Result<[[V; FIELDS]; LANES], ProgramError>
    where
        V: Typed<Type = ArrayType> + Slice + Reshape + ConvertElementType,
    {
        if !batch.matches_inputs(&self.input_types) {
            return Err(TypeError::invalid("input group has a different request batch").into());
        }

        check_count!("output", self.input_types, FIELDS, ProgramError);

        let mut fields = self.batch.unpack(packed)?.into_iter();

        // Group construction repeated this signature exactly once per lane.
        Ok(std::array::from_fn(|_| std::array::from_fn(|_| fields.next().unwrap())))
    }

    /// Validate the entire group before reserving a slot, then copy directly into it in lane order.
    fn try_pack_lanes<'o, const FIELDS: usize>(
        &self,
        buffers: &mut KernelInputBuffers,
        request: impl Fn(usize) -> &'o KernelPreparedInputs<'o, FIELDS>,
    ) -> Result<Option<Arc<[u8]>>, ProgramError> {
        buffers.validate_batch(&self.batch)?;

        for index in 0..LANES {
            if !request(index).batch.matches_inputs(&self.input_types) {
                return Err(TypeError::invalid(format!("input group request {index} has a different batch")).into());
            }
        }

        let fields = (0..LANES).flat_map(|index| request(index).fields.iter().copied());
        Ok(buffers.try_fill(|destination| self.batch.copy_inputs(destination, fields)))
    }
}

/// A fixed set of host buffers for asynchronous transfers of a [`KernelInputBatch`].
///
/// [`KernelInputBatch::try_pack`] returns a shared handle to a complete packet. A slot becomes writable again only when
/// [`Arc::get_mut`] succeeds, which requires every other strong and weak handle to be gone. The returned bytes can
/// outlive the set of buffers. Dropping the set releases its own handles without waiting for transfers.
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, ArrayType, DataType, ProgramError};
/// # use ryft_kernels::{KernelInputBatch, KernelInputBuffers};
/// # fn example() -> Result<(), ProgramError> {
/// let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32)])?;
/// let mut buffers = KernelInputBuffers::new(&batch, 1)?;
///
/// let count = Array::scalar(5u32)?;
/// let pending = batch.try_pack(&mut buffers, &[&count])?.unwrap();
///
/// let next = Array::scalar(6u32)?;
/// let inputs = batch.prepare_inputs([&next])?;
/// assert!(inputs.try_pack(&mut buffers)?.is_none());
///
/// drop(pending);
/// assert_eq!(&*inputs.try_pack(&mut buffers)?.unwrap(), &[6, 0, 0, 0]);
/// # Ok(())
/// # }
/// # example().unwrap();
/// ```
#[derive(Debug)]
pub struct KernelInputBuffers {
    /// The ordered types identify the batch even when other signatures occupy the same number of bytes.
    input_types: Arc<[ArrayType]>,

    /// Each slot has its own allocation. An outstanding reader keeps that allocation alive.
    slots: Box<[Arc<[u8]>]>,

    /// Index at which the next search for an exclusively owned slot starts.
    next: usize,
}

impl KernelInputBuffers {
    /// Preallocates one independently shareable byte vector per slot.
    ///
    /// # Parameters
    ///
    ///   - `batch`: Signature and size of the packets that will use these slots.
    ///   - `capacity`: Positive number of packets that can be held simultaneously.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for zero capacity or if the combined packet and handle sizes, including alignment,
    /// exceed the host allocation limit.
    pub fn new(batch: &KernelInputBatch, capacity: usize) -> Result<Self, ProgramError> {
        if capacity == 0 {
            return Err(ProgramError::InvalidArgument {
                message: "kernel input buffer capacity must be positive".to_string(),
            });
        }

        let bytes = batch.byte_len();
        if bytes
            .checked_next_multiple_of(align_of::<Arc<[u8]>>())
            .and_then(|size| size.checked_add(size_of::<Arc<[u8]>>()))
            .and_then(|size| size.checked_mul(capacity))
            .is_none_or(|size| size > isize::MAX as usize)
        {
            return Err(ProgramError::InvalidArgument {
                message: "kernel input buffer capacity exceeds the host allocation limit".to_string(),
            });
        }

        let slots = (0..capacity).map(|_| std::iter::repeat_n(0u8, bytes).collect::<Arc<[u8]>>()).collect();
        Ok(Self { input_types: Arc::clone(&batch.input_types), slots, next: 0 })
    }

    /// Check the slot length in addition to the field types because aligned groups can include padding.
    fn validate_batch(&self, batch: &KernelInputBatch) -> Result<(), ProgramError> {
        if self.slots[0].len() != batch.byte_len() || !batch.matches_inputs(&self.input_types) {
            return Err(TypeError::invalid("kernel input buffers belong to a different input batch").into());
        }
        Ok(())
    }

    /// Selects the next uniquely owned slot only once the entire packet has passed validation.
    fn try_fill(&mut self, fill: impl FnOnce(&mut [u8])) -> Option<Arc<[u8]>> {
        let capacity = self.slots.len();

        for offset in 0..capacity {
            let index = (self.next + offset) % capacity;
            let slot = &mut self.slots[index];
            if let Some(destination) = Arc::get_mut(slot) {
                fill(destination);
                self.next = (index + 1) % capacity;
                return Some(Arc::clone(slot));
            }
        }
        None
    }
}

/// Validated fields of a packet for one request. The borrow ends after the last packing attempt, even when the
/// transport continues reading the independent copy. A new set of arrays requires a new preparation.
///
/// Use [`KernelInputBatch::prepare_inputs`] or the generated batch binder's `prepare_inputs` function. Pass this value
/// to [`KernelPipeline::try_prepare`](crate::pipeline::KernelPipeline::try_prepare) for keyed dispatch.
#[derive(Debug)]
pub struct KernelPreparedInputs<'o, const N: usize> {
    /// Supplies the immutable offsets and the ordered signature checked at preparation.
    batch: &'o KernelInputBatch,

    /// Borrowing each field keeps the validated size and contents fixed.
    fields: [&'o [u8]; N],
}

impl<const N: usize> KernelPreparedInputs<'_, N> {
    /// Copies the validated bytes into a free upload slot. As in [`KernelInputBatch::try_pack`], a busy set of buffers
    /// returns `Ok(None)`. The transport must retain its handle until the last read.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for buffers with a different ordered signature.
    pub fn try_pack(&self, buffers: &mut KernelInputBuffers) -> Result<Option<Arc<[u8]>>, ProgramError> {
        buffers.validate_batch(self.batch)?;
        Ok(buffers.try_fill(|destination| self.batch.copy_inputs(destination, self.fields.iter().copied())))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayIrType, ArrayIrValue, Dimension, DimensionBounds, DimensionVariable, Layout, LogicalMesh, MeshAxis,
        MeshAxisType, ParameterProjection, Sharding, ShardingDimension, StridedLayout, TracingContext, bf16,
    };

    use crate::calls::KernelTracer;
    use crate::operations::KernelOperation;

    use super::*;

    #[test]
    fn test_kernel_input_batch_new() {
        let batch = KernelInputBatch::new(vec![
            ArrayType::scalar(DataType::I8),
            ArrayType::new_static(DataType::U16, [0, 5]),
            ArrayType::new_static(DataType::U32, [2, 3]),
            ArrayType::scalar(DataType::F64),
        ])
        .unwrap();

        assert_eq!(batch.ranges, [0..1, 1..1, 1..25, 25..33]);
        assert_eq!(KernelInputBatch::new(vec![]).unwrap().ranges, Vec::<Range<usize>>::new());
    }

    #[test]
    fn test_kernel_input_batch_new_element_types() {
        for data_type in [
            DataType::Boolean,
            DataType::I4,
            DataType::U2,
            DataType::F6E2M3FN,
            DataType::C64,
            DataType::C128,
            DataType::Zero,
            DataType::Token,
        ] {
            assert_eq!(
                KernelInputBatch::new(vec![ArrayType::scalar(DataType::U8), ArrayType::scalar(data_type)]),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "kernel input batch cannot reinterpret input 1 of element type `{data_type}` as bytes",
                )))),
            );
        }
    }

    #[test]
    fn test_kernel_input_batch_new_metadata() {
        let vector = ArrayType::new_static(DataType::F32, [4]);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();

        for input in [
            vector.clone().with_memory(Memory::Host { pinned: true }),
            vector.clone().with_sharding(sharding).unwrap(),
            vector.with_layout(Layout::Strided(StridedLayout::new(vec![8]))),
        ] {
            assert_eq!(
                KernelInputBatch::new(vec![input]),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel input batch requires default memory and no layout or sharding for input 0",
                ))),
            );
        }

        // The zero axis makes the element count known even though the shape is dynamic.
        let n = DimensionVariable::new("n", DimensionBounds::non_negative(Some(8)).unwrap());
        let input = ArrayType::from_dimensions(DataType::U32, &[Dimension::Static(0), n.into()]);
        assert_eq!(
            KernelInputBatch::new(vec![input]),
            Err(ProgramError::Type(TypeError::invalid("kernel input batch requires a static shape for input 0"))),
        );
    }

    #[test]
    fn test_kernel_input_batch_new_overflow() {
        let huge = ArrayType::new_static(DataType::U64, [MAX_DIMENSION_EXTENT]);
        assert_eq!(KernelInputBatch::new(vec![huge.clone()]), Err(ArrayAddressing::new(huge).unwrap_err()));

        let limit = ArrayType::new_static(DataType::U8, [isize::MAX as usize]);
        assert_eq!(
            KernelInputBatch::new(vec![limit, ArrayType::scalar(DataType::I8)]),
            Err(ProgramError::Type(TypeError::invalid("kernel input batch byte count exceeds the host array limit"))),
        );

        if let Some(extent) = MAX_DIMENSION_EXTENT.checked_add(1) {
            assert_eq!(
                KernelInputBatch::new(vec![ArrayType::new_static(DataType::U8, [extent, 0])]),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel input batch input 0 exceeds the maximum dimension extent",
                ))),
            );
        }
    }

    #[test]
    fn test_kernel_input_batch_input_types() {
        let types = [ArrayType::scalar(DataType::U64), ArrayType::new_static(DataType::BF16, [3, 1])];
        let batch = KernelInputBatch::new(types.to_vec()).unwrap();
        assert_eq!(batch.input_types(), types);
    }

    #[test]
    fn test_kernel_input_batch_packed_type() {
        let batch = KernelInputBatch::new(vec![ArrayType::new_static(DataType::F16, [3, 4])]).unwrap();
        assert_eq!(batch.packed_type(), &ArrayType::new_static(DataType::U8, [24]));
        assert_eq!(KernelInputBatch::new(vec![]).unwrap().packed_type(), &ArrayType::new_static(DataType::U8, [0]));
    }

    #[test]
    fn test_kernel_input_batch_group() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32)]).unwrap();
        assert_eq!(batch.group::<1>(1).unwrap().batch(), &batch);
        assert_eq!(
            batch.group::<0>(1).unwrap_err(),
            ProgramError::InvalidArgument { message: "kernel input group size must be positive".to_string() },
        );
    }

    #[test]
    fn test_kernel_input_batch_group_capacity() {
        let error = ProgramError::InvalidArgument {
            message: "kernel input group exceeds the host allocation limit".to_string(),
        };
        let huge = ArrayType::new_static(DataType::U8, [isize::MAX as usize / 2 + 1]);

        assert_eq!(KernelInputBatch::new(vec![huge]).unwrap().group::<2>(1).unwrap_err(), error);
        let empty = ArrayType::new_static(DataType::F32, [0]);
        let batch = KernelInputBatch::new(vec![empty.clone(), empty]).unwrap();
        assert_eq!(batch.group::<{ usize::MAX }>(1).unwrap_err(), error);
        assert_eq!(KernelInputBatch::new(vec![]).unwrap().group::<{ usize::MAX }>(1).unwrap_err(), error);
    }

    #[test]
    fn test_kernel_input_batch_pack() {
        let batch = KernelInputBatch::new(vec![
            ArrayType::scalar(DataType::I8),
            ArrayType::new_static(DataType::U32, [2]),
            ArrayType::scalar(DataType::BF16),
        ])
        .unwrap();
        let tag = Array::scalar(-2i8).unwrap();
        let indices = Array::vector(vec![0x12345678u32, 9]).unwrap();

        // The `U32` values start at an odd byte offset. Preserve the sign bit of the trailing zero.
        for bits in [0x8000, 0x7fc1] {
            let scalar = Array::scalar(bf16::from_bits(bits)).unwrap();
            let packed = batch.pack(&[&tag, &indices, &scalar]).unwrap();
            let [lo, hi] = bits.to_le_bytes();
            assert_eq!(packed.storage_bytes(), &[254, 120, 86, 52, 18, 9, 0, 0, 0, lo, hi]);
        }
    }

    #[test]
    fn test_kernel_input_batch_pack_mismatch() {
        let scalar = Array::scalar(1u32).unwrap();
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32)]).unwrap();
        assert_eq!(batch.pack(&[]), Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }));
        assert_eq!(batch.pack(&[&scalar, &scalar]), Err(ProgramError::InvalidInputCount { expected: 1, actual: 2 }));

        for other in [Array::scalar(1i32).unwrap(), Array::vector(vec![1u32]).unwrap()] {
            assert_eq!(
                batch.pack(&[&other]),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "kernel input batch expected input 0 of type `u32[]` but got `{}`",
                    other.r#type(),
                )))),
            );
        }
    }

    #[test]
    fn test_kernel_input_batch_pack_storage_size() {
        let scalar = ArrayType::scalar(DataType::U32);
        let batch = KernelInputBatch::new(vec![scalar.clone(), scalar.clone()]).unwrap();

        // The total size is correct but neither field has the required byte count.
        let short = Array::new_unchecked(scalar.clone(), vec![0; 3].into());
        let long = Array::new_unchecked(scalar, vec![0; 5].into());
        assert_eq!(
            batch.pack(&[&short, &long]),
            Err(ProgramError::Type(TypeError::invalid("kernel input batch expected 4 bytes for input 0 but got 3"))),
        );
    }

    #[test]
    fn test_kernel_input_batch_pack_into() {
        let batch = KernelInputBatch::new(vec![
            ArrayType::scalar(DataType::U8),
            ArrayType::scalar(DataType::U32),
            ArrayType::scalar(DataType::BF16),
        ])
        .unwrap();

        let tag = Array::scalar(9u8).unwrap();
        let index = Array::scalar(0x12345678u32).unwrap();
        let mut destination = [255; 9];
        for bits in [0x8000, 0x7fc1] {
            let scalar = Array::scalar(bf16::from_bits(bits)).unwrap();
            let inputs = [&tag, &index, &scalar];
            assert_eq!(batch.pack_into(&mut destination[1..8], &inputs), Ok(()));

            let [low, high] = bits.to_le_bytes();
            assert_eq!(destination, [255, 9, 120, 86, 52, 18, low, high, 255]);
            assert_eq!(&destination[1..8], batch.pack(&inputs).unwrap().storage_bytes());
        }
        assert_eq!(KernelInputBatch::new(vec![]).unwrap().pack_into(&mut [], &[]), Ok(()));
    }

    #[test]
    fn test_kernel_input_batch_pack_into_mismatch() {
        let scalar = ArrayType::scalar(DataType::U32);
        let batch = KernelInputBatch::new(vec![scalar.clone(), scalar.clone()]).unwrap();
        let value = Array::scalar(5u32).unwrap();
        let mut destination = [255; 9];

        for size in [7, 9] {
            assert_eq!(
                batch.pack_into(&mut destination[..size], &[&value, &value]),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "kernel input batch expected 8 destination bytes but got {size}",
                )))),
            );
        }

        // A failure in the last field must leave even the valid first field untouched.
        let wrong = Array::scalar(3i32).unwrap();
        let short = Array::new_unchecked(scalar, vec![0; 3].into());
        assert_eq!(
            batch.pack_into(&mut destination[..8], &[&value]),
            Err(ProgramError::InvalidInputCount { expected: 2, actual: 1 }),
        );
        assert_eq!(
            batch.pack_into(&mut destination[..8], &[&value, &wrong]),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel input batch expected input 1 of type `u32[]` but got `i32[]`",
            ))),
        );
        assert_eq!(
            batch.pack_into(&mut destination[..8], &[&value, &short]),
            Err(ProgramError::Type(TypeError::invalid("kernel input batch expected 4 bytes for input 1 but got 3"))),
        );
        assert_eq!(destination, [255; 9]);
    }

    #[test]
    fn test_kernel_input_batch_try_pack() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32)]).unwrap();
        let mut buffers = KernelInputBuffers::new(&batch, 2).unwrap();
        let one = Array::scalar(1u32).unwrap();
        let two = Array::scalar(2u32).unwrap();
        let first = batch.try_pack(&mut buffers, &[&one]).unwrap().unwrap();
        let second = batch.clone().try_pack(&mut buffers, &[&two]).unwrap().unwrap();
        let addresses = [first.as_ptr(), second.as_ptr()];

        assert_ne!(addresses[0], addresses[1]);
        assert_eq!(&*second, &[2, 0, 0, 0]);
        assert_eq!(batch.try_pack(&mut buffers, &[&one]), Ok(None));

        // Skip the busy first slot, then rotate through both once they are free.
        drop(second);
        let reused = batch.try_pack(&mut buffers, &[&one]).unwrap().unwrap();
        assert_eq!(reused.as_ptr(), addresses[1]);
        assert_eq!(&*reused, &[1, 0, 0, 0]);
        assert_eq!(&*first, &[1, 0, 0, 0]);

        drop(first);
        drop(reused);
        for address in addresses {
            let packet = batch.try_pack(&mut buffers, &[&two]).unwrap().unwrap();
            assert_eq!(packet.as_ptr(), address);
            assert_eq!(&*packet, &[2, 0, 0, 0]);
        }
    }

    #[test]
    fn test_kernel_input_batch_try_pack_delayed_release() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U8)]).unwrap();
        let mut buffers = KernelInputBuffers::new(&batch, 1).unwrap();
        let first = Array::scalar(7u8).unwrap();
        let second = Array::scalar(9u8).unwrap();
        let packet = batch.try_pack(&mut buffers, &[&first]).unwrap().unwrap();
        let address = packet.as_ptr();
        let (release, receiver) = mpsc::channel();
        let retained = Arc::clone(&packet);
        let reader = thread::spawn(move || {
            receiver.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(&*retained, &[7]);
        });
        drop(packet);

        assert_eq!(batch.try_pack(&mut buffers, &[&second]), Ok(None));
        release.send(()).unwrap();
        reader.join().unwrap();

        let packet = batch.try_pack(&mut buffers, &[&second]).unwrap().unwrap();
        assert_eq!(packet.as_ptr(), address);
        drop(buffers);
        assert_eq!(&*packet, &[9]);
    }

    #[test]
    fn test_kernel_input_batch_try_pack_weak_handle() {
        let batch = KernelInputBatch::new(vec![]).unwrap();
        let mut buffers = KernelInputBuffers::new(&batch, 1).unwrap();
        let packet = batch.try_pack(&mut buffers, &[]).unwrap().unwrap();
        let weak = Arc::downgrade(&packet);
        drop(packet);

        assert_eq!(batch.try_pack(&mut buffers, &[]), Ok(None));
        drop(weak);
        assert_eq!(batch.try_pack(&mut buffers, &[]), Ok(Some(Arc::from([]))));
    }

    #[test]
    fn test_kernel_input_batch_try_pack_mismatch() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32)]).unwrap();
        let other = KernelInputBatch::new(vec![ArrayType::scalar(DataType::I32)]).unwrap();
        let mut buffers = KernelInputBuffers::new(&batch, 2).unwrap();
        let value = Array::scalar(7u32).unwrap();
        let wrong = Array::scalar(7i32).unwrap();

        assert_eq!(
            other.try_pack(&mut buffers, &[&wrong]),
            Err(ProgramError::Type(TypeError::invalid("kernel input buffers belong to a different input batch"))),
        );
        assert_eq!(batch.try_pack(&mut buffers, &[]), Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }));
        assert_eq!(buffers.next, 0);
        assert_eq!(&*buffers.slots[0], &[0; 4]);

        let first = batch.try_pack(&mut buffers, &[&value]).unwrap().unwrap();
        let second = batch.try_pack(&mut buffers, &[&value]).unwrap().unwrap();
        let short = Array::new_unchecked(ArrayType::scalar(DataType::U32), vec![0; 3].into());
        assert_eq!(
            batch.try_pack(&mut buffers, &[&short]),
            Err(ProgramError::Type(TypeError::invalid("kernel input batch expected 4 bytes for input 0 but got 3"))),
        );
        assert_eq!(&*first, &[7, 0, 0, 0]);
        assert_eq!(&*second, &[7, 0, 0, 0]);
    }

    #[test]
    fn test_kernel_input_batch_prepare_inputs() {
        let signature = ArrayType::scalar(DataType::U32);
        let batch = KernelInputBatch::new(vec![signature.clone()]).unwrap();
        let value = Array::scalar(17u32).unwrap();
        let inputs = batch.prepare_inputs([&value]).unwrap();
        assert!(std::ptr::eq(inputs.fields[0], value.storage_bytes()));
        assert_eq!(batch.prepare_inputs([]).unwrap_err(), ProgramError::InvalidInputCount { expected: 1, actual: 0 });

        let wrong = Array::scalar(17i32).unwrap();
        assert_eq!(
            batch.prepare_inputs([&wrong]).unwrap_err(),
            ProgramError::Type(TypeError::invalid(
                "kernel input batch expected input 0 of type `u32[]` but got `i32[]`",
            )),
        );

        let short = Array::new_unchecked(signature, vec![0; 3].into());
        assert_eq!(
            batch.prepare_inputs([&short]).unwrap_err(),
            ProgramError::Type(TypeError::invalid("kernel input batch expected 4 bytes for input 0 but got 3")),
        );
    }

    #[test]
    fn test_kernel_input_batch_unpack() {
        let inputs = vec![
            Array::vector(vec![1u8, 3, 5]).unwrap(),
            Array::scalar(-3i8).unwrap(),
            Array::vector(vec![bf16::from_bits(0xff81), bf16::from_bits(0x8000)]).unwrap(),
            Array::matrix(2, 1, vec![i32::MIN, i32::MAX]).unwrap(),
            Array::scalar(f64::from_bits(0xfff8000000000123)).unwrap(),
        ];
        let batch = KernelInputBatch::new(inputs.iter().map(|array| array.r#type().into_owned()).collect()).unwrap();
        let packed = batch.pack(&inputs.iter().collect::<Vec<_>>()).unwrap();

        // Array equality treats NaNs as unequal and both signs of zero as equal. Check the actual encodings.
        let outputs = batch.unpack(&packed).unwrap();
        assert_eq!(outputs.len(), inputs.len());

        for (actual, expected) in outputs.iter().zip(&inputs) {
            assert_eq!(actual.r#type(), expected.r#type());
            assert_eq!(actual.storage_bytes(), expected.storage_bytes());
        }
    }

    #[test]
    fn test_kernel_input_batch_unpack_empty() {
        let empty = Array::vector(Vec::<u8>::new()).unwrap();
        let batch = KernelInputBatch::new(vec![]).unwrap();
        assert_eq!(batch.pack(&[]), Ok(empty.clone()));
        assert_eq!(batch.unpack(&empty), Ok(vec![]));

        let shape = ArrayType::new_static(DataType::U64, [3, 0, 4]);
        let batch = KernelInputBatch::new(vec![shape.clone()]).unwrap();
        assert_eq!(batch.unpack(&empty), Ok(vec![Array::new(shape, vec![]).unwrap()]));
    }

    #[test]
    fn test_kernel_input_batch_unpack_mismatch() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32)]).unwrap();
        for packed in [
            Array::vector(vec![0u8; 3]).unwrap(),
            Array::vector(vec![0u8; 5]).unwrap(),
            Array::vector(vec![0i8; 4]).unwrap(),
            Array::matrix(2, 2, vec![0u8; 4]).unwrap(),
        ] {
            assert_eq!(
                batch.unpack(&packed),
                Err(ProgramError::Type(TypeError::invalid(format!(
                    "kernel input batch expected packed type `u8[4]` but got `{}`",
                    packed.r#type(),
                )))),
            );
        }
    }

    #[test]
    fn test_kernel_input_batch_unpack_staged() {
        let types = vec![
            ArrayType::new_static(DataType::BF16, [2, 8, 128]),
            ArrayType::new_static(DataType::BF16, [2, 8, 128]),
            ArrayType::new_static(DataType::U32, [4]),
            ArrayType::new_static(DataType::U32, [4]),
            ArrayType::new_static(DataType::BF16, [2, 32, 128]),
            ArrayType::new_static(DataType::U32, [2, 2, 2]),
            ArrayType::new_static(DataType::U32, [2, 2]),
        ];

        let batch = KernelInputBatch::new(types.clone()).unwrap();
        let (outputs, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
                let inputs = inputs.project_parameters::<ArrayType>()?;
                Ok(batch.unpack(&inputs[0])?.into_iter().map(|array| array.into_value()).collect::<Vec<_>>())
            },
            vec![ArrayIrType::Array(batch.packed_type().clone())],
        )
        .unwrap();

        assert_eq!(outputs, types.iter().cloned().map(ArrayIrType::Array).collect::<Vec<_>>());
        assert!(program.effects().is_pure());

        // Change all data without retracing. Distinct byte ranges catch swaps between equally shaped fields.
        for seed in [7u8, 191] {
            let arrays = types
                .iter()
                .enumerate()
                .map(|(index, input)| {
                    let size = ArrayAddressing::new(input.clone()).unwrap().storage_byte_len();
                    Array::new(input.clone(), vec![seed + index as u8; size]).unwrap()
                })
                .collect::<Vec<_>>();

            let packed = batch.pack(&arrays.iter().collect::<Vec<_>>()).unwrap();
            let expected = arrays.into_iter().map(ArrayIrValue::Array).collect::<Vec<_>>();
            assert_eq!(program.interpret(vec![ArrayIrValue::Array(packed)]), Ok(expected));
        }
    }

    #[test]
    fn test_kernel_input_group_batch() {
        let tag = ArrayType::scalar(DataType::U8);
        let values = ArrayType::new_static(DataType::U16, [2]);
        let batch = KernelInputBatch::new(vec![tag.clone(), values.clone()]).unwrap();
        let group = batch.group::<2>(1).unwrap();
        assert_eq!(group.batch().input_types(), &[tag.clone(), values.clone(), tag, values]);
        assert_eq!(group.batch().packed_type(), &ArrayType::new_static(DataType::U8, [10]));
    }

    #[test]
    fn test_kernel_input_group_alignment() {
        let batch =
            KernelInputBatch::new(vec![ArrayType::scalar(DataType::U8), ArrayType::scalar(DataType::U16)]).unwrap();
        for alignment in [0, 3] {
            assert_eq!(
                batch.group::<2>(alignment).unwrap_err(),
                ProgramError::InvalidArgument {
                    message: "kernel input group alignment must be a power of two".to_string(),
                },
            );
        }

        assert!(batch.group::<2>(1 << (usize::BITS - 1)).is_err());
        let group = batch.group::<2>(256).unwrap();
        let first = Array::scalar(7u8).unwrap();
        let second = Array::scalar(3u8).unwrap();
        let value = Array::scalar(0x1234u16).unwrap();
        let fields = [&first, &value, &second, &value];
        let packet = group.batch().pack(&fields).unwrap();

        let mut expected = vec![0u8; 770];
        expected[0] = 7;
        expected[256..258].copy_from_slice(&[52, 18]);
        expected[512] = 3;
        expected[768..].copy_from_slice(&[52, 18]);
        assert_eq!(packet.storage_bytes(), expected.as_slice());

        let mut bytes = vec![255; 770];
        group.batch().pack_into(&mut bytes, &fields).unwrap();
        assert_eq!(bytes, expected);

        let requests =
            [batch.prepare_inputs([&first, &value]).unwrap(), batch.prepare_inputs([&second, &value]).unwrap()];
        let dense = batch.group::<2>(1).unwrap();
        let mut buffers = KernelInputBuffers::new(dense.batch(), 1).unwrap();

        assert_eq!(
            group.try_pack(&mut buffers, &requests),
            Err(TypeError::invalid("kernel input buffers belong to a different input batch").into()),
        );

        let mut buffers = KernelInputBuffers::new(group.batch(), 1).unwrap();
        assert_eq!(&*group.try_pack(&mut buffers, &requests).unwrap().unwrap(), expected.as_slice());
        assert_eq!(group.unpack(&packet), Ok([vec![first, value.clone()], vec![second, value]]));
    }

    #[test]
    fn test_kernel_input_group_try_pack() {
        let types = vec![ArrayType::scalar(DataType::U8), ArrayType::scalar(DataType::U16)];
        let batch = KernelInputBatch::new(types.clone()).unwrap();
        let equal = KernelInputBatch::new(types).unwrap();
        let group = batch.group::<2>(1).unwrap();
        let mut buffers = KernelInputBuffers::new(group.batch(), 1).unwrap();
        let tags = [Array::scalar(1u8).unwrap(), Array::scalar(2u8).unwrap()];
        let values = [Array::scalar(0x1234u16).unwrap(), Array::scalar(0x5678u16).unwrap()];
        let requests = [
            batch.prepare_inputs([&tags[0], &values[0]]).unwrap(),
            equal.prepare_inputs([&tags[1], &values[1]]).unwrap(),
        ];
        let packet = group.try_pack(&mut buffers, &requests).unwrap().unwrap();
        let address = packet.as_ptr();
        assert_eq!(&*packet, &[1, 52, 18, 2, 120, 86]);
        assert_eq!(group.try_pack(&mut buffers, &requests), Ok(None));

        drop(packet);
        let [first, second] = requests;
        let reused = group.try_pack(&mut buffers, &[second, first]).unwrap().unwrap();
        assert_eq!(reused.as_ptr(), address);
        assert_eq!(&*reused, &[2, 120, 86, 1, 52, 18]);
    }

    #[test]
    fn test_kernel_input_group_try_pack_mismatch() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32)]).unwrap();
        let other = KernelInputBatch::new(vec![ArrayType::scalar(DataType::I32)]).unwrap();
        let value = Array::scalar(2u32).unwrap();
        let signed = Array::scalar(2i32).unwrap();
        let group = batch.group::<2>(1).unwrap();
        let valid = [batch.prepare_inputs([&value]).unwrap(), batch.prepare_inputs([&value]).unwrap()];
        let invalid = [batch.prepare_inputs([&value]).unwrap(), other.prepare_inputs([&signed]).unwrap()];
        let mut wrong = KernelInputBuffers::new(other.group::<2>(1).unwrap().batch(), 1).unwrap();

        assert_eq!(
            group.try_pack(&mut wrong, &valid),
            Err(ProgramError::Type(TypeError::invalid("kernel input buffers belong to a different input batch"))),
        );

        let mut buffers = KernelInputBuffers::new(group.batch(), 1).unwrap();
        let packet = group.try_pack(&mut buffers, &valid).unwrap().unwrap();
        let error = ProgramError::Type(TypeError::invalid("input group request 1 has a different batch"));
        assert_eq!(group.try_pack(&mut buffers, &invalid), Err(error.clone()));

        drop(packet);
        assert_eq!(group.try_pack(&mut buffers, &invalid), Err(error));
        assert_eq!(&*buffers.slots[0], &[2, 0, 0, 0, 2, 0, 0, 0]);
    }

    #[test]
    fn test_kernel_input_group_try_pack_partial() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U8)]).unwrap();
        let group = batch.group::<3>(4).unwrap();
        let mut buffers = KernelInputBuffers::new(group.batch(), 1).unwrap();
        let first = Array::scalar(1u8).unwrap();
        let second = Array::scalar(2u8).unwrap();
        let inactive = Array::scalar(255u8).unwrap();
        let padding = batch.prepare_inputs([&inactive]).unwrap();
        let lanes =
            [Some(batch.prepare_inputs([&first]).unwrap()), None, Some(batch.prepare_inputs([&second]).unwrap())];
        let packet = group.try_pack_partial(&mut buffers, &lanes, &padding).unwrap().unwrap();
        assert_eq!(&*packet, &[1, 0, 0, 0, 255, 0, 0, 0, 2]);

        // Empty groups use the same slot and overwrite every previously active lane.
        let empty = [None, None, None];
        assert_eq!(group.try_pack_partial(&mut buffers, &empty, &padding), Ok(None));

        let address = packet.as_ptr();
        drop(packet);
        let reused = group.try_pack_partial(&mut buffers, &empty, &padding).unwrap().unwrap();
        assert_eq!(reused.as_ptr(), address);
        assert_eq!(&*reused, &[255, 0, 0, 0, 255, 0, 0, 0, 255]);
    }

    #[test]
    fn test_kernel_input_group_try_pack_partial_mismatch() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U8)]).unwrap();
        let other = KernelInputBatch::new(vec![ArrayType::scalar(DataType::I8)]).unwrap();
        let group = batch.group::<2>(4).unwrap();
        let value = Array::scalar(1u8).unwrap();
        let signed = Array::scalar(1i8).unwrap();
        let padding = batch.prepare_inputs([&value]).unwrap();
        let wrong = other.prepare_inputs([&signed]).unwrap();
        let full = [Some(batch.prepare_inputs([&value]).unwrap()), Some(batch.prepare_inputs([&value]).unwrap())];
        let invalid = [None, Some(other.prepare_inputs([&signed]).unwrap())];
        let mut dense = KernelInputBuffers::new(batch.group::<2>(1).unwrap().batch(), 1).unwrap();

        assert_eq!(
            group.try_pack_partial(&mut dense, &[None, None], &padding),
            Err(TypeError::invalid("kernel input buffers belong to a different input batch").into()),
        );

        let mut buffers = KernelInputBuffers::new(group.batch(), 1).unwrap();
        let packet = group.try_pack_partial(&mut buffers, &full, &padding).unwrap().unwrap();
        assert_eq!(
            group.try_pack_partial(&mut buffers, &full, &wrong),
            Err(TypeError::invalid("input group padding has a different batch").into()),
        );

        let error = ProgramError::Type(TypeError::invalid("input group request 1 has a different batch"));
        assert_eq!(group.try_pack_partial(&mut buffers, &invalid, &padding), Err(error.clone()));
        drop(packet);
        assert_eq!(group.try_pack_partial(&mut buffers, &invalid, &padding), Err(error));
        assert_eq!(&*buffers.slots[0], &[1, 0, 0, 0, 1]);
    }

    #[test]
    fn test_kernel_input_group_unpack() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::F32)]).unwrap();
        let group = batch.group::<2>(1).unwrap();
        let first = Array::scalar(1f32).unwrap();
        let second = Array::scalar(-2f32).unwrap();
        let packet = group.batch().pack(&[&first, &second]).unwrap();
        assert_eq!(group.unpack(&packet), Ok([vec![first], vec![second]]));

        let short = Array::vector(vec![0u8; 4]).unwrap();
        assert_eq!(
            group.unpack(&short),
            Err(ProgramError::Type(TypeError::invalid(
                "kernel input batch expected packed type `u8[8]` but got `u8[4]`",
            ))),
        );
    }

    #[test]
    fn test_kernel_input_group_unpack_empty() {
        let batch = KernelInputBatch::new(vec![]).unwrap();
        let group = batch.group::<2>(1).unwrap();
        let mut buffers = KernelInputBuffers::new(group.batch(), 1).unwrap();
        let requests = [batch.prepare_inputs([]).unwrap(), batch.prepare_inputs([]).unwrap()];
        assert_eq!(group.try_pack(&mut buffers, &requests), Ok(Some(Arc::from([]))));

        let packet = Array::vector(Vec::<u8>::new()).unwrap();
        assert_eq!(group.unpack(&packet), Ok([vec![], vec![]]));

        let batch = KernelInputBatch::new(vec![packet.r#type().into_owned()]).unwrap();
        assert_eq!(batch.group::<2>(1).unwrap().unpack(&packet), Ok([vec![packet.clone()], vec![packet.clone()]]));
    }

    #[test]
    fn test_kernel_input_group_unpack_staged() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::I32)]).unwrap();
        let group = batch.group::<2>(1).unwrap();
        let (outputs, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
                let inputs = inputs.project_parameters::<ArrayType>()?;
                let [first, second] = group.unpack(&inputs[0])?;
                Ok(vec![second[0].clone().into_value(), first[0].clone().into_value()])
            },
            vec![ArrayIrType::Array(group.batch().packed_type().clone())],
        )
        .unwrap();

        assert_eq!(outputs, vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32)); 2]);
        assert!(program.effects().is_pure());

        let first = Array::scalar(-1i32).unwrap();
        let second = Array::scalar(7i32).unwrap();
        let packed = group.batch().pack(&[&first, &second]).unwrap();
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Array(packed)]),
            Ok(vec![ArrayIrValue::Array(second), ArrayIrValue::Array(first)]),
        );
    }

    #[test]
    fn test_kernel_input_group_unpack_fields() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::I16)]).unwrap();
        let equal = KernelInputBatch::new(vec![ArrayType::scalar(DataType::I16)]).unwrap();
        let other = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U16)]).unwrap();
        let group = batch.group::<2>(4).unwrap();
        let first = Array::scalar(-9i16).unwrap();
        let second = Array::scalar(3i16).unwrap();

        let packed = group.batch().pack(&[&first, &second]).unwrap();
        assert_eq!(group.unpack_fields(&equal, &packed), Ok([[first], [second]]));
        assert_eq!(
            group.unpack_fields::<1, _>(&other, &packed),
            Err(TypeError::invalid("input group has a different request batch").into()),
        );
        assert_eq!(
            group.unpack_fields::<2, _>(&batch, &packed),
            Err(ProgramError::InvalidOutputCount { expected: 2, actual: 1 }),
        );

        let empty = KernelInputBatch::new(vec![]).unwrap();
        let packet = empty.pack(&[]).unwrap();
        assert_eq!(empty.group::<2>(1).unwrap().unpack_fields(&empty, &packet), Ok([[], []]));
    }

    #[test]
    fn test_kernel_input_buffers_new() {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32)]).unwrap();
        let buffers = KernelInputBuffers::new(&batch, 3).unwrap();
        assert_eq!(buffers.slots.len(), 3);
        assert_eq!(buffers.next, 0);

        for slot in &buffers.slots {
            assert_eq!(&**slot, &[0; 4]);
            assert_eq!(Arc::strong_count(slot), 1);
        }
    }

    #[test]
    fn test_kernel_input_buffers_new_capacity() {
        let empty = KernelInputBatch::new(vec![]).unwrap();
        assert_eq!(
            KernelInputBuffers::new(&empty, 0).unwrap_err(),
            ProgramError::InvalidArgument { message: "kernel input buffer capacity must be positive".to_string() },
        );

        let error = ProgramError::InvalidArgument {
            message: "kernel input buffer capacity exceeds the host allocation limit".to_string(),
        };
        assert_eq!(KernelInputBuffers::new(&empty, usize::MAX).unwrap_err(), error);

        let huge = ArrayType::new_static(DataType::U8, [isize::MAX as usize / 2 + 1]);
        let batch = KernelInputBatch::new(vec![huge]).unwrap();
        assert_eq!(KernelInputBuffers::new(&batch, 2).unwrap_err(), error);

        let unaligned = isize::MAX as usize - size_of::<Arc<[u8]>>();
        let batch = KernelInputBatch::new(vec![ArrayType::new_static(DataType::U8, [unaligned])]).unwrap();
        assert_eq!(KernelInputBuffers::new(&batch, 1).unwrap_err(), error);
    }

    #[test]
    fn test_kernel_prepared_inputs_try_pack() {
        let types = vec![ArrayType::scalar(DataType::U8), ArrayType::scalar(DataType::U32)];
        let batch = KernelInputBatch::new(types.clone()).unwrap();
        let equal = KernelInputBatch::new(types).unwrap();
        let mut buffers = KernelInputBuffers::new(&equal, 1).unwrap();
        let tag = Array::scalar(9u8).unwrap();
        let index = Array::scalar(0x12345678u32).unwrap();

        let inputs = batch.prepare_inputs([&tag, &index]).unwrap();
        let first = inputs.try_pack(&mut buffers).unwrap().unwrap();
        let address = first.as_ptr();
        assert_eq!(&*first, &[9, 120, 86, 52, 18]);
        assert_eq!(inputs.try_pack(&mut buffers), Ok(None));

        let reversed =
            KernelInputBatch::new(vec![ArrayType::scalar(DataType::U32), ArrayType::scalar(DataType::U8)]).unwrap();
        assert_eq!(
            reversed.prepare_inputs([&index, &tag]).unwrap().try_pack(&mut buffers),
            Err(ProgramError::Type(TypeError::invalid("kernel input buffers belong to a different input batch"))),
        );

        drop(first);
        let retry = inputs.try_pack(&mut buffers).unwrap().unwrap();
        assert_eq!(retry.as_ptr(), address);
        assert_eq!(&*retry, &[9, 120, 86, 52, 18]);
    }
}
