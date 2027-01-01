//! One block reads a complete matrix in groups of four floats, permutes its elements and writes the rounded rows
//! through a packed tensor map. Each lane owns one logical output row.

use ryft_core::{ArrayIrOperation, ArrayOperation, AtomId, DataType, Typed, ValueId};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::epilogue::parameter_window;
use crate::kernels::gpu::lowering::shape;
use crate::kernels::gpu::lowering::stores::PairedStore;
use crate::kernels::gpu::lowering::validation::array_type;
use crate::kernels::gpu::scheduling::single_block::MATRIX_ROWS;

/// Addresses are in `F32` elements relative to the input window. Each row has the same column offsets, so only the row
/// terms require runtime arithmetic.
pub(super) struct PackedStore {
    /// Read-only entry reference.
    source: AtomId,

    /// Write-only entry reference.
    destination: AtomId,

    /// One group of packed output panels.
    store: PairedStore,

    /// Number of logical columns per lane.
    channels: usize,

    /// For each `(divisor, radix, stride)`, add `((row / divisor) % radix) * stride`.
    row_terms: Vec<(usize, usize, usize)>,

    /// Input offset of each consecutive quartet of output columns in the first row.
    columns: Vec<usize>,
}

impl PackedStore {
    /// Requires a direct read, reshape, transpose, reshape, numeric conversion and direct write. The two reshapes
    /// preserve flat positions. Only the transpose changes which element occupies each position, and the verified
    /// permutation is a bijection.
    pub(super) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        channels: usize,
    ) -> Result<Self, Error> {
        let unsupported = |reason: &str| Error::Unsupported {
            operation: "kernel_call",
            reason: format!("a packed store requires {reason}"),
        };

        let program = || unsupported("a read, reshape, transpose, reshape, conversion and write in one chain");

        let entry = kernel.definition().body().entry_region_ref();
        let [read, split, permute, merge, convert, write] = entry.instructions() else {
            return Err(program());
        };

        let (&[source], &[destination, value]) = (read.inputs(), write.inputs()) else {
            return Err(program());
        };

        let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Transpose(transpose))) =
            permute.operation()
        else {
            return Err(program());
        };

        if !matches!(read.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceRead(op))
            if op.transforms().is_empty())
            || !matches!(write.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(op))
                if op.transforms().is_empty())
            || ![split, merge].iter().all(|op| {
                matches!(op.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_))))
            })
            || !matches!(convert.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(op)))
                if !op.bitcast())
            || read.outputs() != split.inputs()
            || split.outputs() != permute.inputs()
            || permute.outputs() != merge.inputs()
            || merge.outputs() != convert.inputs()
            || convert.outputs() != [value]
        {
            return Err(program());
        }

        if !parameter_window(kernel, source, KernelParameterAccess::ReadOnly).is_some_and(|input| {
            let array = input.r#type();
            array.data_type() == DataType::F32
                && input.mapping().block_shape() == [MATRIX_ROWS, channels]
                && matches!(array.static_dimensions().as_deref(), Some([_, pitch]) if *pitch == channels)
        }) {
            return Err(unsupported("a complete read-only F32 window of 128 rows spanning the physical row pitch"));
        }

        let store = PairedStore::new(kernel, ValueId::new(entry.id(), destination), channels)
            .filter(|store| store.groups() == 1 && store.matrix().data_type() == DataType::BF16)
            .ok_or_else(|| unsupported("one complete write-only group of 128 logical BF16 rows"))?;

        // Decode a flat output position from the least significant transposed axis. Each digit contributes its
        // coordinate times that axis's original row-major stride.
        let extents = shape(&array_type(entry, permute.inputs()[0]))?;
        let permutation = transpose.permutation().normalize(extents.len())?;
        let mut strides = vec![1; extents.len()];
        let mut elements = 1;
        for (stride, &extent) in strides.iter_mut().zip(&extents).rev() {
            *stride = elements;
            elements *= extent;
        }

        let digits = permutation
            .into_iter()
            .rev()
            .filter(|&axis| extents[axis] > 1)
            .map(|axis| (extents[axis], strides[axis]))
            .collect::<Vec<_>>();

        let offset = |mut index: usize| {
            let mut result = 0;
            for &(extent, stride) in &digits {
                result += (index % extent) * stride;
                index /= extent;
            }
            result
        };

        // Each row bit proposes one stride. Combine adjacent bits with contiguous strides, then check the proposed
        // decomposition against every element before emitting it.
        let mut row_terms: Vec<(usize, usize, usize)> = Vec::new();
        for bit in 0..MATRIX_ROWS.ilog2() {
            let divisor = 1 << bit;
            let stride = offset(divisor * channels);
            if let Some((_, radix, previous)) = row_terms.last_mut()
                && *previous * *radix == stride
            {
                *radix *= 2;
            } else {
                row_terms.push((divisor, 2, stride));
            }
        }

        let columns = (0..channels).step_by(4).map(offset).collect::<Vec<_>>();
        for row in 0..MATRIX_ROWS {
            let start = row_terms.iter().map(|&(divisor, radix, stride)| row / divisor % radix * stride).sum::<usize>();
            for (column, &relative) in columns.iter().enumerate() {
                let first = row * channels + 4 * column;
                let base = offset(first);
                if !base.is_multiple_of(4) || (1..4).any(|i| offset(first + i) != base + i) {
                    return Err(unsupported("aligned groups of four consecutive F32 elements"));
                }
                if base != start + relative {
                    return Err(unsupported("independent row and column offsets for every input group"));
                }
            }
        }

        Ok(Self { source, destination, store, channels, row_terms, columns })
    }

    /// Returns the entry references in read and write order.
    pub(super) fn references(&self) -> [AtomId; 2] {
        [self.source, self.destination]
    }

    /// Returns the transfer layout for the packed output.
    pub(super) fn store(&self) -> PairedStore {
        self.store
    }

    /// Returns the divisors, radices and strides used to compute the start of a row.
    pub(super) fn row_terms(&self) -> &[(usize, usize, usize)] {
        &self.row_terms
    }

    /// Returns the two input offsets for each eight-element output sector.
    pub(super) fn sectors(&self) -> impl Iterator<Item = (usize, [usize; 2])> {
        (0..self.channels).step_by(8).zip(self.columns.as_chunks::<2>().0.iter().copied())
    }
}

#[cfg(test)]
mod tests {
    use std::mem::replace;

    use pretty_assertions::assert_eq;

    use ryft_core::ArrayType;
    use ryft_kernels::{KernelCompiler, KernelDefinition, KernelSchedule};
    use ryft_macros::kernel;

    use crate::kernels::gpu::{Compiler, Launch, Options, Target};

    use super::*;

    /// Permutes a tile before converting it to the destination element type.
    #[kernel(crate = "ryft_kernels", grid(tile = 2))]
    fn permuted(
        #[input(data_type = F32, rank = 2, block = [128, 128], index = [tile, 0])] input: &Array,
        #[output(data_type = BF16, shape = [128, 256], block = [64, 256], index = [tile, 0])] output: &mut Array,
    ) {
        let cells = input.load().reshape([4, 8, 32, 2, 8]);
        let rows = cells.transpose([0, 2, 3, 1, 4]).reshape([64, 256]);
        output.store(rows as bf16);
    }

    /// Permutes groups of rows and columns with independently chosen extents.
    #[kernel(crate = "ryft_kernels")]
    fn blocked<const COUNT: usize, const ROWS: usize, const WIDTH: usize>(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = BF16, shape = [128, 192])] output: &mut Array,
    ) {
        let cells = input.load().reshape([COUNT, ROWS, WIDTH]);
        let rows = cells.transpose([1, 0, 2]).reshape([128, 192]);
        output.store(rows as bf16);
    }

    /// Verifies the fixture and builds its packed store plan for the requested width.
    fn plan(definition: KernelDefinition, channels: usize) -> Result<PackedStore, Error> {
        PackedStore::new(&definition.verify().unwrap(), channels)
    }

    /// Compare every address to an independent inverse permutation, including both members of each packed row. The seen
    /// set checks that every source element has exactly one owner.
    fn check(plan: PackedStore, expected: impl Fn(usize, usize) -> usize) {
        let mut seen = vec![false; MATRIX_ROWS * plan.channels];
        assert_eq!(plan.store.bytes(), 2 * seen.len());
        assert_eq!(plan.columns.len(), plan.channels / 4);
        for row in 0..MATRIX_ROWS {
            let start = plan.row_terms.iter().map(|&(d, r, s)| row / d % r * s).sum::<usize>();
            for column in 0..plan.channels {
                let base = start + plan.columns[column / 4];
                assert_eq!(base % 4, 0);
                let offset = base + column % 4;
                assert_eq!(offset, expected(row, column));
                assert!(!replace(&mut seen[offset], true));
            }
        }
        assert!(seen.into_iter().all(|visited| visited));
    }

    #[test]
    fn test_packed_store_new() {
        let input = ArrayType::new_static(DataType::F32, [256, 128]);
        let packed = plan(permuted::definition(&input).unwrap(), 128).unwrap();
        assert_eq!(packed.row_terms, [(1, 32, 16), (32, 4, 4096)]);
        check(packed, |row, column| {
            row / 32 * 4096 + column / 8 % 8 * 512 + row % 32 * 16 + column / 64 * 8 + column % 8
        });

        let input = ArrayType::new_static(DataType::F32, [128, 192]);
        let packed = plan(blocked::definition::<48, 128, 4>(&input).unwrap(), 192).unwrap();
        assert_eq!(packed.row_terms, [(1, 128, 4)]);
        check(packed, |row, column| column / 4 * 512 + row * 4 + column % 4);
    }

    #[test]
    fn test_packed_store_new_rejects_incompatible_offsets() {
        let input = ArrayType::new_static(DataType::F32, [256, 256]);
        let error = plan(permuted::definition(&input).unwrap(), 128).err().unwrap();
        assert!(error.to_string().contains("row pitch"));

        let input = ArrayType::new_static(DataType::F32, [128, 192]);
        let error = plan(blocked::definition::<96, 128, 2>(&input).unwrap(), 192).err().unwrap();
        assert!(error.to_string().contains("four consecutive"));
        let error = plan(blocked::definition::<64, 96, 4>(&input).unwrap(), 192).err().unwrap();
        assert!(error.to_string().contains("independent row and column"));
    }

    #[test]
    fn test_packed_store_compile() {
        let input = ArrayType::new_static(DataType::F32, [256, 128]);
        let definition = permuted::definition(&input).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_tma(true).with_packed_store(128);
        let schedule = KernelSchedule::new();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        report.require_applied("packed_store").unwrap();
        report.require_applied("tma").unwrap();
        let output = kernel.compile(&Compiler, &target, &options, &schedule).unwrap();
        assert_eq!(output.shared_memory_bytes(), 32 * 1024);
        for invalid in [
            options.clone().with_tma(false),
            options.clone().with_packed_store(256),
            options.with_launch(Launch::new(64).unwrap()),
        ] {
            assert!(kernel.compile(&Compiler, &target, &invalid, &schedule).is_err());
        }
    }
}
