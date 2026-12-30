//! Typed construction of Tile IR for the cuTile lowering.
//!
//! The [lowering](super::lowering) builds one entry function per Tile IR [`Module`]. The builder appends each operation
//! to the current block, derives the result type from the operand types, and returns the result value. The caller
//! supplies only what the operands do not determine.
//!
//! Tile IR integers carry no sign. An operation whose result depends on the sign takes a [`Signedness`], and `i32`
//! shape arguments, block indices, and dimension values are all signed.
//!
//! Elementwise operations reshape their operands by prepending unit axes and then broadcast them to a common shape. An
//! operand that already has that shape needs neither operation.
//!
//! Control flow nests blocks. Each new block receives the appended operations until the builder closes it and returns
//! it to the operation that owns it.
//!
//! # Passes
//!
//! The builder applies eight passes before emitting the verified module:
//!
//!   1. **Window view selection** replaces a load through element pointers with its alternative load through a view if
//!      an operation rearranges the loaded elements or gives a small tile another layout (e.g., by adding the sums of
//!      its columns). `tileiras` 13.3 can drop the barrier between such a pointer load and a later store to the same
//!      elements. One thread of the block then loads an element that another thread has already replaced. A load
//!      through a view keeps the barrier. Other loads keep their pointers, which are faster for reductions and matrix
//!      products.
//!   2. **Dead code elimination** keeps stores and atomics and whatever they depend on. It removes unused loads,
//!      unused loops and conditions that perform no memory writes, and unused loop-carried values and condition
//!      results.
//!   3. **TMA store restriction** keeps the assembler from copying a tile to a parameter through the Tensor Memory
//!      Accelerator (TMA) if a later load may read that parameter, including a load in the next iteration of a loop.
//!      Such a copy bypasses the first level cache. `tileiras` 13.3 waits for the copy before a load that consumes
//!      its token but does not invalidate that cache, so the load can return the elements from before the store.
//!   4. **Token ordering** then orders the remaining memory operations, which Tile IR orders only through tokens.
//!      A caller supplies no tokens. One pair of tokens orders accesses within a block, conservatively treating all
//!      parameters as potentially aliased. A load waits for the last store or acquire and joins the last operation.
//!      An acquire also orders all subsequent reads of the published data. A store or atomic update waits for the last
//!      operation and becomes both. A loop or a condition that accesses memory carries the token of the last operation
//!      after its other values, followed by the token of the last store when it writes memory.
//!   5. **Multiply-add fusion** contracts an elementwise floating-point product and the sum or difference that alone
//!      uses it. The fused operation rounds once, so even an overflowing intermediate product can yield a finite
//!      result. A matrix product that feeds only the update of a loop carry can accumulate directly into that carry.
//!   6. **Loop-invariant code motion** moves pure, side-effect-free operations of a loop body whose operands are
//!      defined outside of the loop in front of the outermost loop that they do not depend on. Memory loads and
//!      operations with side effects never hoist out of potentially zero-trip loops.
//!   7. **Dead code elimination** runs again and removes the tokens that nothing waits for.
//!   8. **Atomic addition expansion** replaces each strict `F32` addition with a compare-and-swap loop that carries
//!      its memory token and preserves subnormal operands and results. Large tiles retry in independent groups.

use std::collections::{HashMap, HashSet};

use cutile_ir::builder::{OpBuilder, append_op, build_single_block_region};
use cutile_ir::bytecode::{BytecodeVersion, Opcode, write_bytecode_version};
use cutile_ir::capabilities::TargetCapabilities;
use cutile_ir::ir::{
    AtomicRMWMode, Attribute, BlockId, Bounded, ComparisonOrdering, ComparisonPredicate, DYNAMIC, DenseElements, DivBy,
    FuncType, IntegerOverflow, Location, MemoryOrdering, MemoryScope, Module, OptimizationHints, PaddingValue,
    PartitionViewType, PointerAttribute, PointerType, RoundingMode, ScalarType, Signedness, TensorViewType,
    TileElementType, TileType, Type,
};

use ryft_core::{ComparisonDirection, DataType};
use ryft_kernels::KERNEL_CALL_OPERATION_NAME;

use crate::kernels::cutile::Error;

/// Number of threads that `tileiras` gives to every block. Several threads share an element of a tile with fewer
/// elements.
const BLOCK_THREADS: i64 = 128;

/// Associative reduction or scan operator over a tile axis.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Reduction {
    /// Sum of the elements.
    Sum,

    /// Product of the elements.
    Product,

    /// Maximum of the elements, propagating floating-point NaNs.
    Maximum,

    /// Minimum of the elements, propagating floating-point NaNs.
    Minimum,

    /// Bitwise or logical conjunction of the elements.
    And,

    /// Bitwise or logical disjunction of the elements.
    Or,
}

/// Value of a [`Function`], which is a function argument, a block argument, or an operation result.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Value(usize);

/// Operations of one region, which run in order.
#[derive(Clone, Default)]
pub(super) struct Block {
    /// Values that the owning operation passes to the block.
    arguments: Vec<Value>,

    /// Operations of the block, whose last one passes values back to the owning operation in a nested block.
    operations: Vec<Operation>,

    /// Factors of matrix products formed in this block. Explicit multiply-accumulates keep their own accumulator.
    matrix_products: HashMap<Value, [Value; 2]>,
}

impl Block {
    /// Lets a running sum stay in tensor memory across iterations. A scaled sum would have to move back into it.
    /// Match the carry on both sides of the iteration so an invariant bias cannot become an accumulator.
    fn accumulate_matrix_products(&mut self, uses: &[usize]) {
        if self.matrix_products.is_empty() {
            return;
        }

        let Some((continuation, body)) = self.operations.split_last_mut() else { return };
        if continuation.opcode != Opcode::Continue {
            return;
        }

        for operation in body {
            if operation.opcode != Opcode::AddF {
                continue;
            }

            let [left, right] = operation.operands[..] else { unreachable!() };
            for (product, accumulator) in [(left, right), (right, left)] {
                let Some(&[rows, columns]) = self.matrix_products.get(&product) else { continue };
                if uses[product.0] != 1 {
                    continue;
                }

                // The first argument is the loop counter. A conversion, broadcast or reshape would already have
                // separated the product or the carry from this addition.
                let mut carries = self.arguments[1..].iter().zip(&continuation.operands);
                if carries.any(|(&input, &output)| input == accumulator && output == operation.results[0]) {
                    operation.opcode = Opcode::MmaF;
                    operation.attributes.clear();
                    operation.operands = vec![rows, columns, accumulator];
                    break;
                }
            }
        }
    }
}

/// Entry function of a Tile IR module under construction.
pub(super) struct Function {
    /// Type of every value.
    types: Vec<Type>,

    /// Blocks under construction, from the entry block to the innermost nested one, which receives appended operations.
    blocks: Vec<Block>,

    /// Whether ordinary partition stores that no later load can observe may use shared memory for a TMA transfer.
    tma_stores: bool,

    /// Optional cooperating blocks per tile block.
    cluster_size: Option<u32>,

    /// Load of the same elements through a view for the results of loads through element pointers.
    window_views: HashMap<Value, Value>,

    /// Number of operations recorded so far.
    operations: usize,
}

impl Function {
    /// Starts a function with one argument per type in `inputs` and returns it together with its argument values.
    pub(super) fn new(inputs: Vec<Type>) -> (Self, Vec<Value>) {
        let arguments = (0..inputs.len()).map(Value).collect::<Vec<_>>();
        let entry = Block { arguments: arguments.clone(), ..Block::default() };
        let function = Self {
            types: inputs,
            blocks: vec![entry],
            tma_stores: true,
            cluster_size: None,
            window_views: HashMap::new(),
            operations: 0,
        };
        (function, arguments)
    }

    /// Selects the store policy before emitting the body. Publication flags always use a system release.
    pub(super) fn with_tma_stores(mut self, enabled: bool) -> Self {
        self.tma_stores = enabled;
        self
    }

    /// Sets the number of cooperating thread blocks per tile block. With `None`, the compiler chooses the size.
    pub(super) fn with_cluster_size(mut self, size: Option<u32>) -> Self {
        self.cluster_size = size;
        self
    }

    /// Returns the type of `value`.
    pub(super) fn r#type(&self, value: Value) -> &Type {
        &self.types[value.0]
    }

    /// Returns the shape of the tile `value`.
    pub(super) fn shape(&self, value: Value) -> Result<&[i64], Error> {
        Ok(&self.tile_type(value)?.shape)
    }

    /// Appends the assumption that the integer or pointer tile `value` is a multiple of `divisor` and returns the
    /// constrained value.
    pub(super) fn assume_divisible_by(&mut self, value: Value, divisor: u64) -> Result<Value, Error> {
        let r#type = self.r#type(value).without_pointer_attribute();
        if !matches!(
            r#type,
            Type::Tile(TileType { element_type: TileElementType::Scalar(element), .. }) if element.is_integer(),
        ) && !matches!(r#type, Type::Tile(TileType { element_type: TileElementType::Pointer(_), .. }))
        {
            return Err(invalid("divisibility assumptions require an integer or pointer tile"));
        }
        if !divisor.is_power_of_two() || divisor > (1u64 << 62) {
            return Err(invalid("divisibility assumptions require a power-of-two divisor at most `2^62`"));
        }
        Ok(self.assume(value, Attribute::DivBy(DivBy { divisor, every: None, along: None })))
    }

    /// Appends the assumption that the integer tile `value` is not negative and returns the constrained value.
    pub(super) fn assume_non_negative(&mut self, value: Value) -> Result<Value, Error> {
        if !matches!(
            self.r#type(value),
            Type::Tile(TileType { element_type: TileElementType::Scalar(element), .. }) if element.is_integer(),
        ) {
            return Err(invalid("bound assumptions require an integer tile"));
        }
        Ok(self.assume(value, Attribute::Bounded(Bounded { lb: Some(0), ub: None })))
    }

    /// Appends a view of the array at `pointer` whose extents are the runtime values `extents` and whose element
    /// strides are the constants `strides`.
    pub(super) fn tensor_view(&mut self, pointer: Value, extents: &[Value], strides: &[i64]) -> Result<Value, Error> {
        let (shape, element) = self.pointee(pointer)?;
        if !shape.is_empty() {
            return Err(invalid("tensor views require a scalar pointer"));
        }
        if extents.len() != strides.len() {
            return Err(invalid("tensor views require one stride per extent"));
        }

        self.validate_scalar_integers(extents, "tensor views require scalar integer extents of one element type")?;
        if strides.iter().any(|&stride| stride <= 0) {
            return Err(invalid("tensor views require positive strides"));
        }

        let r#type =
            TensorViewType { element_type: element, shape: vec![DYNAMIC; extents.len()], strides: strides.to_vec() };
        let operands = [&[pointer], extents].concat();
        let attributes = vec![("operandSegmentSizes", operand_segments(&[1, extents.len(), 0]))];
        let result = self.preserve_pointer_attribute(pointer, Type::TensorView(r#type));
        Ok(self.append(Opcode::MakeTensorView, operands, vec![result], attributes)[0])
    }

    /// Creates a view with the positive dimensions of a verified static array. The entry still takes every shape
    /// and stride argument, but the view has no dynamic dimension inputs.
    pub(super) fn static_tensor_view(
        &mut self,
        pointer: Value,
        extents: &[i32],
        strides: &[i64],
    ) -> Result<Value, Error> {
        let (shape, element_type) = self.pointee(pointer)?;
        if !shape.is_empty()
            || extents.len() != strides.len()
            || extents.iter().any(|&size| size <= 0)
            || strides.iter().any(|&stride| stride <= 0)
        {
            return Err(invalid("static tensor views require a scalar pointer, positive dimensions and strides"));
        }
        let shape = extents.iter().map(|&size| i64::from(size)).collect();
        let view = TensorViewType { element_type, shape, strides: strides.to_vec() };
        let result = self.preserve_pointer_attribute(pointer, Type::TensorView(view));
        let segments = vec![("operandSegmentSizes", operand_segments(&[1, 0, 0]))];
        Ok(self.append(Opcode::MakeTensorView, vec![pointer], vec![result], segments)[0])
    }

    /// Appends a view of the tensor view `view` as a grid of tiles with shape `tile_shape`. Elements of a tile that lie
    /// outside the array read as `padding`, and reading them without a padding value is undefined.
    pub(super) fn partition_view(
        &mut self,
        view: Value,
        tile_shape: &[i32],
        padding: Option<PaddingValue>,
    ) -> Result<Value, Error> {
        let Type::TensorView(tensor_view) = self.r#type(view).without_pointer_attribute() else {
            return Err(invalid("partition views require a tensor view"));
        };
        if tile_shape.is_empty() || tile_shape.len() != tensor_view.shape.len() {
            return Err(invalid("partition views require one tile extent per array axis"));
        }
        if padding.is_some_and(|padding| padding != PaddingValue::Zero) && !is_float(tensor_view.element_type) {
            return Err(invalid("non-zero partition view padding requires a floating-point element type"));
        }

        let extents = tile_shape.iter().map(|&extent| i64::from(extent)).collect::<Vec<_>>();
        validate_tile_shape(&extents)?;
        let rank = i32::try_from(tile_shape.len()).map_err(|_| invalid("partition view rank overflows `i32`"))?;

        let r#type = PartitionViewType {
            tile_shape: tile_shape.to_vec(),
            tensor_view: tensor_view.clone(),
            dim_map: (0..rank).collect(),
            padding_value: padding,
        };
        let result = self.preserve_pointer_attribute(view, Type::PartitionView(r#type));
        Ok(self.append(Opcode::MakePartitionView, vec![view], vec![result], vec![])[0])
    }

    /// Reads a complete tile. A multicast view represents the sum of immutable `I32` or `U32` inputs. The driver
    /// finishes every upload before launching any consumer, so relaxed system ordering suffices for the sum.
    pub(super) fn load(&mut self, view: Value, indices: &[Value]) -> Result<Value, Error> {
        let tile = self.partition_tile(view, indices)?;
        let operands = [&[view], indices].concat();
        if self.r#type(view).pointer_attribute() == Some(PointerAttribute::Multicast) {
            // Tile IR 13.5 encodes addition as reduction zero. Integer addition has the same low 32 bits for signed and
            // unsigned inputs. A multicast address must never reach an ordinary load.
            let mut attributes = multicast_attributes(indices.len());
            attributes.push(("reduction", Attribute::i32(0)));
            return Ok(self.append(Opcode::MultimemLoadReduceViewTko, operands, vec![tile], attributes)[0]);
        }
        let attributes = vec![("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Weak as i64))];
        Ok(self.append(Opcode::LoadViewTko, operands, vec![tile], attributes)[0])
    }

    /// Stores a complete tile. A multicast view covers one rank's exclusive shard of every replica. The driver waits
    /// for all writers before exposing any result, so stores need no in-kernel publication.
    pub(super) fn store(&mut self, view: Value, indices: &[Value], tile: Value) -> Result<(), Error> {
        if self.partition_tile(view, indices)? != *self.r#type(tile) {
            return Err(invalid("stores require a tile of the partition view"));
        }
        if self.r#type(view).pointer_attribute() == Some(PointerAttribute::Multicast) {
            // Tile IR takes the multicast view before the tile, reversing the order of an ordinary store.
            let operands = [&[view, tile], indices].concat();
            self.append(Opcode::MultimemStoreViewTko, operands, vec![], multicast_attributes(indices.len()));
            return Ok(());
        }

        let attributes = vec![("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Weak as i64))];
        self.append(Opcode::StoreViewTko, [&[tile, view], indices].concat(), vec![], attributes);
        Ok(())
    }

    /// Loads the publication flags of a complete input window. The resulting token also orders later loads.
    pub(super) fn acquire(&mut self, flags: Value, window: &[Value]) -> Result<Value, Error> {
        let tile = self.partition_tile(flags, window)?;
        let attributes = vec![
            ("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Acquire as i64)),
            ("memory_scope", Attribute::i32(MemoryScope::System as i64)),
        ];
        Ok(self.append(Opcode::LoadViewTko, [&[flags], window].concat(), vec![tile], attributes)[0])
    }

    /// Publishes a completed copy to a reader on another device after all preceding memory operations.
    pub(super) fn release(&mut self, flags: Value, chunk: Value) -> Result<(), Error> {
        let ready = self.full(&[1], ScalarType::I32, 1)?;
        if self.partition_tile(flags, &[chunk])? != *self.r#type(ready) {
            return Err(invalid("publication requires one `i32` flag per chunk"));
        }
        let attributes = vec![
            ("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Release as i64)),
            ("memory_scope", Attribute::i32(MemoryScope::System as i64)),
        ];
        self.append(Opcode::StoreViewTko, vec![ready, flags, chunk], vec![], attributes);
        Ok(())
    }

    /// Appends a scalar constant with element type `element` using the low bits of `bits` that the type holds. A
    /// Boolean is true for any non-zero `bits`. Floating-point constants preserve every NaN payload.
    pub(super) fn scalar(&mut self, element: ScalarType, bits: u64) -> Result<Value, Error> {
        self.full(&[], element, bits)
    }

    /// Appends a constant tile of the given shape whose elements all have the value that [`Self::scalar`] encodes. Its
    /// [Tile IR representation][splat] stores one element regardless of the tile shape.
    ///
    /// [splat]: https://github.com/NVIDIA/cuda-tile/blob/v13.3.3/lib/Bytecode/Reader/BytecodeReader.cpp#L701-L751
    pub(super) fn full(&mut self, shape: &[i64], element: ScalarType, bits: u64) -> Result<Value, Error> {
        let width = match element {
            ScalarType::I1 | ScalarType::I8 | ScalarType::F8E4M3FN | ScalarType::F8E5M2 => 1,
            ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => 2,
            ScalarType::I32 | ScalarType::F32 => 4,
            ScalarType::I64 | ScalarType::F64 => 8,
            _ => return Err(invalid("constants require an integer or floating-point element type")),
        };
        validate_tile_shape(shape)?;

        // A true Boolean sets every bit so that the byte also encodes the packed bits of a tile with up to eight lanes.
        // `cutile-ir` prints the stored values according to `shape` and takes the tile shape from the result type.
        let bits = if element == ScalarType::I1 && bits != 0 { u64::MAX } else { bits };
        let r#type = tile(shape, element);
        let value =
            DenseElements { element_type: r#type.clone(), shape: vec![], data: bits.to_le_bytes()[..width].to_vec() };
        let attributes = vec![("value", Attribute::DenseElements(value))];
        Ok(self.append(Opcode::Constant, vec![], vec![r#type], attributes)[0])
    }

    /// Appends the tile of shape `[extent]` that holds `0, 1, .., extent - 1` as integers of type `element`.
    pub(super) fn iota(&mut self, extent: i64, element: ScalarType) -> Result<Value, Error> {
        validate_tile_shape(&[extent])?;
        if !element.is_integer() {
            return Err(invalid("iota requires an integer element type"));
        }

        let width = scalar_bits(element);
        if width < 64 && (extent as u64) > (1u64 << width) {
            return Err(invalid("iota extent exceeds the range of its element type"));
        }
        Ok(self.append(Opcode::Iota, vec![], vec![tile(&[extent], element)], vec![])[0])
    }

    /// Appends the indices of the executing block along the three axes of the launch grid, as signed `i32` scalars.
    pub(super) fn block_index(&mut self) -> [Value; 3] {
        let results = self.append(Opcode::GetTileBlockId, vec![], vec![tile(&[], ScalarType::I32); 3], vec![]);
        [results[0], results[1], results[2]]
    }

    /// Appends a tile with the elements of `value` in the same order and the given shape, or returns `value` when it
    /// already has that shape.
    pub(super) fn reshape(&mut self, value: Value, shape: &[i64]) -> Result<Value, Error> {
        let source = self.tile_type(value)?;
        let target_count = validate_tile_shape(shape)?;
        if source.shape == shape {
            return Ok(value);
        }

        let source_count = validate_tile_shape(&source.shape)?;
        if source_count != target_count {
            return Err(invalid("reshapes preserve the element count"));
        }

        let r#type = Type::Tile(TileType { shape: shape.to_vec(), element_type: source.element_type.clone() });
        let result = self.preserve_pointer_attribute(value, r#type);
        Ok(self.append(Opcode::Reshape, vec![value], vec![result], vec![])[0])
    }

    /// Appends the broadcast of `value` to `shape`, which repeats it along the leading axes that it lacks and along its
    /// axes of extent one, or returns `value` when it already has that shape.
    pub(super) fn broadcast(&mut self, mut value: Value, shape: &[i64]) -> Result<Value, Error> {
        validate_tile_shape(shape)?;
        let source = self.tile_type(value)?;
        if source.shape == shape {
            return Ok(value);
        }

        let missing = shape.len().checked_sub(source.shape.len());
        let Some(missing) = missing.filter(|&missing| {
            source.shape.iter().zip(&shape[missing..]).all(|(source, target)| source == target || *source == 1)
        }) else {
            return Err(invalid("broadcasts require a shape that the operand shape extends to"));
        };

        // Tile IR broadcasts equal-rank operands. Prepending unit axes may already produce the requested shape.
        let element_type = source.element_type.clone();
        if missing > 0 {
            let mut expanded = vec![1; shape.len()];
            expanded[missing..].copy_from_slice(&source.shape);

            value = self.reshape(value, &expanded)?;
            if expanded == shape {
                return Ok(value);
            }
        }
        let r#type = Type::Tile(TileType { shape: shape.to_vec(), element_type });
        let result = self.preserve_pointer_attribute(value, r#type);
        Ok(self.append(Opcode::Broadcast, vec![value], vec![result], vec![])[0])
    }

    /// Appends the tile whose axis `axis` is axis `permutation[axis]` of `value`, or returns `value` when `permutation`
    /// is the identity permutation, including rank-0 and rank-1 tiles.
    pub(super) fn permute(&mut self, value: Value, permutation: &[usize]) -> Result<Value, Error> {
        let source = self.tile_type(value)?;
        if permutation.len() != source.shape.len() {
            return Err(invalid("permutations name every axis once"));
        }
        if permutation.iter().copied().enumerate().all(|(axis, source_axis)| axis == source_axis) {
            return Ok(value);
        }

        let mut seen = vec![false; source.shape.len()];
        for &axis in permutation {
            if axis >= seen.len() || std::mem::replace(&mut seen[axis], true) {
                return Err(invalid("permutations name every axis once"));
            }
        }

        let shape = permutation.iter().map(|&axis| source.shape[axis]).collect();
        let r#type = Type::Tile(TileType { shape, element_type: source.element_type.clone() });
        let permutation = permutation.iter().map(|&axis| axis as i32).collect();
        let attributes = vec![("permutation", Attribute::DenseI32Array(permutation))];
        let result = self.preserve_pointer_attribute(value, r#type);
        Ok(self.append(Opcode::Permute, vec![value], vec![result], attributes)[0])
    }

    /// Appends block number `index` of `value` along `axis`, where each block has `extent` elements along `axis` and
    /// spans the other axes, or returns `value` when one block covers it.
    pub(super) fn extract(&mut self, value: Value, axis: usize, index: i64, extent: i64) -> Result<Value, Error> {
        let (source, element) = self.scalar_tile(value)?;
        let mut shape = source.to_vec();

        let valid = shape
            .get(axis)
            .is_some_and(|&source| extent > 0 && source % extent == 0 && (0..source / extent).contains(&index));
        if !valid {
            return Err(invalid("extractions select one of the equal blocks along an axis"));
        }

        if shape[axis] == extent {
            return Ok(value);
        }

        shape[axis] = extent;

        validate_tile_shape(&shape)?;

        let mut operands = vec![value];
        for other in 0..shape.len() {
            operands.push(self.scalar(ScalarType::I32, if other == axis { index as u64 } else { 0 })?);
        }

        Ok(self.append(Opcode::Extract, operands, vec![tile(&shape, element)], vec![])[0])
    }

    /// Appends the tile that holds the elements of `left` followed by those of `right` along `axis`.
    pub(super) fn concatenate(&mut self, left: Value, right: Value, axis: usize) -> Result<Value, Error> {
        let (left_shape, left_element) = self.scalar_tile(left)?;
        let (right_shape, right_element) = self.scalar_tile(right)?;

        let mut shape = left_shape.to_vec();
        if axis < shape.len() && axis < right_shape.len() {
            shape[axis] = right_shape[axis];
        }

        if left_element != right_element || axis >= shape.len() || shape != right_shape {
            return Err(invalid("concatenations require tiles that differ only in their extent along the axis"));
        }

        shape[axis] += left_shape[axis];
        validate_tile_shape(&shape)?;
        let attributes = vec![("dim", Attribute::i32(axis as i64))];
        Ok(self.append(Opcode::Cat, vec![left, right], vec![tile(&shape, left_element)], attributes)[0])
    }

    /// Appends the reinterpretation of the bits of `value` as elements of type `element`, which must have the width of
    /// the element type of `value`.
    pub(super) fn bitcast(&mut self, value: Value, element: ScalarType) -> Result<Value, Error> {
        let (shape, source) = self.scalar_tile(value)?;
        if scalar_bits(source) != scalar_bits(element) {
            return Err(invalid("bitcasts require matching element bit widths"));
        }
        if source == element {
            return Ok(value);
        }
        Ok(self.append(Opcode::Bitcast, vec![value], vec![tile(shape, element)], vec![])[0])
    }

    /// Appends the conversion of the integer tile `value` to the wider integer element type `element`, extending its
    /// sign bit when `signedness` is [`Signedness::Signed`] and filling with zeros otherwise.
    pub(super) fn extend(&mut self, value: Value, element: ScalarType, signedness: Signedness) -> Result<Value, Error> {
        let (shape, source) = self.scalar_tile(value)?;
        if !source.is_integer() || !element.is_integer() || scalar_bits(source) >= scalar_bits(element) {
            return Err(invalid("integer extensions require a strictly wider integer target type"));
        }
        let attributes = vec![("signedness", signedness_attribute(signedness))];
        Ok(self.append(Opcode::ExtI, vec![value], vec![tile(shape, element)], attributes)[0])
    }

    /// Appends the conversion of the integer tile `value` to the narrower integer element type `element`, which keeps
    /// the low bits.
    pub(super) fn truncate(&mut self, value: Value, element: ScalarType) -> Result<Value, Error> {
        let (shape, source) = self.scalar_tile(value)?;
        if !source.is_integer() || !element.is_integer() || scalar_bits(source) <= scalar_bits(element) {
            return Err(invalid("integer truncations require a strictly narrower integer target type"));
        }
        let attributes = vec![("overflow", Attribute::i32(IntegerOverflow::None as i64))];
        Ok(self.append(Opcode::TruncI, vec![value], vec![tile(shape, element)], attributes)[0])
    }

    /// Appends the conversion of the integer tile `value`, read with `signedness`, to the floating-point element type
    /// `element`, rounding to the nearest value with ties to even.
    pub(super) fn integer_to_float(
        &mut self,
        value: Value,
        element: ScalarType,
        signedness: Signedness,
    ) -> Result<Value, Error> {
        let (shape, source) = self.scalar_tile(value)?;
        if !source.is_integer() || !is_arithmetic_float(element) {
            return Err(invalid("integer-to-float conversions require an integer operand and floating-point target"));
        }

        let attributes = vec![
            ("signedness", signedness_attribute(signedness)),
            ("rounding_mode", Attribute::i32(RoundingMode::NearestEven as i64)),
        ];
        Ok(self.append(Opcode::IToF, vec![value], vec![tile(shape, element)], attributes)[0])
    }

    /// Appends the conversion of the floating-point tile `value` to the integer element type `element`, truncating
    /// toward zero.
    pub(super) fn float_to_integer(
        &mut self,
        value: Value,
        element: ScalarType,
        signedness: Signedness,
    ) -> Result<Value, Error> {
        let (shape, source) = self.scalar_tile(value)?;
        if !is_arithmetic_float(source)
            || !matches!(element, ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64)
        {
            return Err(invalid(
                "float-to-integer conversions require a float and an integer target of at least 8 bits",
            ));
        }

        let attributes = vec![
            ("signedness", signedness_attribute(signedness)),
            ("rounding_mode", Attribute::i32(RoundingMode::NearestIntToZero as i64)),
        ];
        Ok(self.append(Opcode::FToI, vec![value], vec![tile(shape, element)], attributes)[0])
    }

    /// Appends the conversion of the floating-point tile `value` to the floating-point element type `element`, rounding
    /// to the nearest value with ties to even, or returns `value` when `element` matches its type.
    pub(super) fn float_to_float(&mut self, value: Value, element: ScalarType) -> Result<Value, Error> {
        let (shape, source) = self.scalar_tile(value)?;
        if !is_float(source) || !is_float(element) {
            return Err(invalid("float-to-float conversions require floating-point source and target types"));
        }
        if source == element {
            return Ok(value);
        }
        let attributes = vec![("rounding_mode", Attribute::i32(RoundingMode::NearestEven as i64))];
        Ok(self.append(Opcode::FToF, vec![value], vec![tile(shape, element)], attributes)[0])
    }

    /// Appends the elementwise sum of two tiles, which wraps for integers and rounds to nearest for floating-point
    /// numbers.
    pub(super) fn add(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        self.arithmetic(Opcode::AddI, Opcode::AddF, left, right)
    }

    /// Appends the elementwise difference of two tiles, which wraps for integers and rounds to nearest for
    /// floating-point numbers.
    pub(super) fn subtract(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        self.arithmetic(Opcode::SubI, Opcode::SubF, left, right)
    }

    /// Appends the elementwise product of two tiles, which wraps for integers and rounds to nearest for floating-point
    /// numbers.
    pub(super) fn multiply(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        self.arithmetic(Opcode::MulI, Opcode::MulF, left, right)
    }

    /// Appends the elementwise quotient of two floating-point tiles, rounded to the nearest value with ties to even.
    pub(super) fn divide(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        if !is_arithmetic_float(self.scalar_tile(left)?.1) {
            return Err(invalid("true division requires floating-point operands"));
        }
        self.binary(
            Opcode::DivF,
            left,
            right,
            vec![("rounding_mode", Attribute::i32(RoundingMode::NearestEven as i64))],
        )
    }

    /// Appends the elementwise quotient of two integer tiles read with `signedness`, truncated toward zero.
    pub(super) fn integer_divide(&mut self, left: Value, right: Value, signedness: Signedness) -> Result<Value, Error> {
        if !self.scalar_tile(left)?.1.is_integer() {
            return Err(invalid("integer division requires integer operands"));
        }
        let attributes = vec![
            ("signedness", signedness_attribute(signedness)),
            ("rounding", Attribute::i32(RoundingMode::Zero as i64)),
        ];
        self.binary(Opcode::DivI, left, right, attributes)
    }

    /// Appends the elementwise quotient of two signed integer tiles, rounded toward negative infinity.
    pub(super) fn floor_divide(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        if !self.scalar_tile(left)?.1.is_integer() {
            return Err(invalid("floor division requires integer operands"));
        }
        let attributes = vec![
            ("signedness", signedness_attribute(Signedness::Signed)),
            ("rounding", Attribute::i32(RoundingMode::NegativeInf as i64)),
        ];
        self.binary(Opcode::DivI, left, right, attributes)
    }

    /// Appends the elementwise remainder of two signed integer tiles. The remainder has the sign of the dividend.
    pub(super) fn remainder(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        self.integer_remainder(left, right, Signedness::Signed)
    }

    /// Appends the elementwise remainder of two integer tiles read with `signedness`.
    pub(super) fn integer_remainder(
        &mut self,
        left: Value,
        right: Value,
        signedness: Signedness,
    ) -> Result<Value, Error> {
        if !self.scalar_tile(left)?.1.is_integer() {
            return Err(invalid("integer remainder requires integer operands"));
        }
        self.binary(Opcode::RemI, left, right, vec![("signedness", signedness_attribute(signedness))])
    }

    /// Appends the elementwise floating-point remainder of two tiles.
    pub(super) fn float_remainder(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        if !is_arithmetic_float(self.scalar_tile(left)?.1) {
            return Err(invalid("floating-point remainder requires floating-point operands"));
        }
        self.binary(Opcode::RemF, left, right, vec![])
    }

    /// Appends the elementwise negation of a tile, which wraps for integers.
    pub(super) fn negate(&mut self, value: Value) -> Result<Value, Error> {
        let element = self.scalar_tile(value)?.1;
        let r#type = self.r#type(value).clone();
        if is_arithmetic_float(element) {
            Ok(self.append(Opcode::NegF, vec![value], vec![r#type], vec![])[0])
        } else if element.is_integer() {
            let attributes = vec![("overflow", Attribute::i32(IntegerOverflow::None as i64))];
            Ok(self.append(Opcode::NegI, vec![value], vec![r#type], attributes)[0])
        } else {
            Err(invalid("negation requires an integer or floating-point operand"))
        }
    }

    /// Appends the elementwise magnitude of an integer or floating-point tile.
    pub(super) fn abs(&mut self, value: Value) -> Result<Value, Error> {
        let element = self.scalar_tile(value)?.1;
        let r#type = self.r#type(value).clone();
        if is_arithmetic_float(element) {
            Ok(self.append(Opcode::AbsF, vec![value], vec![r#type], vec![])[0])
        } else if element.is_integer() {
            Ok(self.append(Opcode::AbsI, vec![value], vec![r#type], vec![])[0])
        } else {
            Err(invalid("absolute value requires an integer or floating-point operand"))
        }
    }

    /// Appends the elementwise exponential of a floating-point tile at full precision.
    pub(super) fn exp(&mut self, value: Value) -> Result<Value, Error> {
        let attributes = vec![("rounding_mode", Attribute::i32(RoundingMode::Full as i64))];
        self.unary_float(Opcode::Exp, value, attributes)
    }

    /// Appends the elementwise natural logarithm of a floating-point tile.
    pub(super) fn log(&mut self, value: Value) -> Result<Value, Error> {
        self.unary_float(Opcode::Log, value, vec![])
    }

    /// Appends the elementwise square root of a floating-point tile, rounded to the nearest value with ties to even.
    pub(super) fn sqrt(&mut self, value: Value) -> Result<Value, Error> {
        let attributes = vec![("rounding_mode", Attribute::i32(RoundingMode::NearestEven as i64))];
        self.unary_float(Opcode::Sqrt, value, attributes)
    }

    /// Appends the elementwise reciprocal square root of a floating-point tile.
    pub(super) fn rsqrt(&mut self, value: Value) -> Result<Value, Error> {
        self.unary_float(Opcode::Rsqrt, value, vec![])
    }

    /// Appends the elementwise sine of a floating-point tile.
    pub(super) fn sin(&mut self, value: Value) -> Result<Value, Error> {
        self.unary_float(Opcode::Sin, value, vec![])
    }

    /// Appends the elementwise cosine of a floating-point tile.
    pub(super) fn cos(&mut self, value: Value) -> Result<Value, Error> {
        self.unary_float(Opcode::Cos, value, vec![])
    }

    /// Appends the elementwise tangent of a floating-point tile.
    pub(super) fn tan(&mut self, value: Value) -> Result<Value, Error> {
        self.unary_float(Opcode::Tan, value, vec![])
    }

    /// Appends the elementwise hyperbolic tangent of a floating-point tile at full precision.
    pub(super) fn tanh(&mut self, value: Value) -> Result<Value, Error> {
        let attributes = vec![("rounding_mode", Attribute::i32(RoundingMode::Full as i64))];
        self.unary_float(Opcode::TanH, value, attributes)
    }

    /// Appends the elementwise floor of a floating-point tile.
    pub(super) fn floor(&mut self, value: Value) -> Result<Value, Error> {
        self.unary_float(Opcode::Floor, value, vec![])
    }

    /// Appends the elementwise ceiling of a floating-point tile.
    pub(super) fn ceil(&mut self, value: Value) -> Result<Value, Error> {
        self.unary_float(Opcode::Ceil, value, vec![])
    }

    /// Appends the elementwise four-quadrant arctangent of `left` over `right`.
    pub(super) fn atan2(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        if !is_arithmetic_float(self.scalar_tile(left)?.1) {
            return Err(invalid("arctangents require floating-point operands"));
        }
        self.binary(Opcode::Atan2, left, right, vec![])
    }

    /// Appends `left` raised elementwise to the floating-point power `right`.
    pub(super) fn pow(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        if !is_arithmetic_float(self.scalar_tile(left)?.1) {
            return Err(invalid("floating-point powers require floating-point operands"));
        }
        self.binary(Opcode::Pow, left, right, vec![])
    }

    /// Appends the elementwise minimum of two tiles. Integers compare with `signedness`, and the minimum of
    /// floating-point numbers does not propagate NaN.
    pub(super) fn minimum(&mut self, left: Value, right: Value, signedness: Signedness) -> Result<Value, Error> {
        self.extremum(Opcode::MinI, Opcode::MinF, left, right, signedness)
    }

    /// Appends the elementwise maximum of two tiles. Integers compare with `signedness`, and the maximum of
    /// floating-point numbers does not propagate NaN.
    pub(super) fn maximum(&mut self, left: Value, right: Value, signedness: Signedness) -> Result<Value, Error> {
        self.extremum(Opcode::MaxI, Opcode::MaxF, left, right, signedness)
    }

    /// Appends the elementwise conjunction of two integer tiles.
    pub(super) fn and(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        if !self.scalar_tile(left)?.1.is_integer() {
            return Err(invalid("bitwise conjunction requires integer operands"));
        }
        self.binary(Opcode::AndI, left, right, vec![])
    }

    /// Appends the elementwise disjunction of two integer tiles.
    pub(super) fn or(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        if !self.scalar_tile(left)?.1.is_integer() {
            return Err(invalid("bitwise disjunction requires integer operands"));
        }
        self.binary(Opcode::OrI, left, right, vec![])
    }

    /// Appends the elementwise exclusive disjunction of two integer tiles.
    pub(super) fn xor(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        if !self.scalar_tile(left)?.1.is_integer() {
            return Err(invalid("bitwise exclusive disjunction requires integer operands"));
        }
        self.binary(Opcode::XOrI, left, right, vec![])
    }

    /// Appends the integer tile `value` shifted left by `amount`, filling with zeros. Tile IR does not define the
    /// result for amounts of at least the bit width.
    pub(super) fn shift_left(&mut self, value: Value, amount: Value) -> Result<Value, Error> {
        if !self.scalar_tile(value)?.1.is_integer() {
            return Err(invalid("shifts require integer operands"));
        }
        let attributes = vec![("overflow", Attribute::i32(IntegerOverflow::None as i64))];
        self.binary(Opcode::ShLI, value, amount, attributes)
    }

    /// Appends the integer tile `value` shifted right by `amount`, filling with its sign bit when `signedness` is
    /// [`Signedness::Signed`] and with zeros otherwise. Tile IR does not define the result for amounts of at least the
    /// bit width.
    pub(super) fn shift_right(&mut self, value: Value, amount: Value, signedness: Signedness) -> Result<Value, Error> {
        if !self.scalar_tile(value)?.1.is_integer() {
            return Err(invalid("shifts require integer operands"));
        }
        self.binary(Opcode::ShRI, value, amount, vec![("signedness", signedness_attribute(signedness))])
    }

    /// Appends the elementwise comparison of two tiles and returns a Boolean tile of their common shape. Integers
    /// compare with `signedness`. Floating-point numbers compare ordered, so that a comparison with NaN is false,
    /// except for [`ComparisonDirection::NotEqual`], which is unordered and therefore true.
    pub(super) fn compare(
        &mut self,
        direction: ComparisonDirection,
        left: Value,
        right: Value,
        signedness: Signedness,
    ) -> Result<Value, Error> {
        let (left, right) = self.elementwise(left, right)?;
        let (shape, element) = self.scalar_tile(left)?;
        let predicate = match direction {
            ComparisonDirection::Equal => ComparisonPredicate::Equal,
            ComparisonDirection::NotEqual => ComparisonPredicate::NotEqual,
            ComparisonDirection::LessThan => ComparisonPredicate::LessThan,
            ComparisonDirection::LessThanOrEqual => ComparisonPredicate::LessThanOrEqual,
            ComparisonDirection::GreaterThan => ComparisonPredicate::GreaterThan,
            ComparisonDirection::GreaterThanOrEqual => ComparisonPredicate::GreaterThanOrEqual,
        };

        let (opcode, qualifier) = if is_arithmetic_float(element) {
            let ordering = if direction == ComparisonDirection::NotEqual {
                ComparisonOrdering::Unordered
            } else {
                ComparisonOrdering::Ordered
            };
            (Opcode::CmpF, ("comparison_ordering", Attribute::i32(ordering as i64)))
        } else if element.is_integer() {
            (Opcode::CmpI, ("signedness", signedness_attribute(signedness)))
        } else {
            return Err(invalid("comparisons require integer or IEEE/bfloat16 floating-point operands"));
        };

        let attributes = vec![("comparison_predicate", Attribute::i32(predicate as i64)), qualifier];
        Ok(self.append(opcode, vec![left, right], vec![tile(shape, ScalarType::I1)], attributes)[0])
    }

    /// Appends the elementwise choice between two tiles of one element type, taking the element of `on_true` where the
    /// Boolean tile `condition` holds and the element of `on_false` elsewhere.
    pub(super) fn select(&mut self, condition: Value, on_true: Value, on_false: Value) -> Result<Value, Error> {
        let condition_type = self.tile_type(condition)?;
        let true_type = self.tile_type(on_true)?;
        let mut shape = common_shape(&condition_type.shape, &true_type.shape)?;
        let false_type = self.tile_type(on_false)?;
        if shape != false_type.shape {
            shape = common_shape(&shape, &false_type.shape)?;
        }
        if condition_type.element_type != TileElementType::Scalar(ScalarType::I1)
            || false_type.element_type != true_type.element_type
        {
            return Err(invalid("selections require a Boolean condition and choices of one element type"));
        }

        let condition = self.broadcast(condition, &shape)?;
        let on_true = self.broadcast(on_true, &shape)?;
        let on_false = self.broadcast(on_false, &shape)?;
        let r#type = self.r#type(on_true).clone();
        Ok(self.append(Opcode::Select, vec![condition, on_true, on_false], vec![r#type], vec![])[0])
    }

    /// Appends the reduction of `value` along `axis`, which removes that axis. Integers compare with `signedness`.
    pub(super) fn reduce(
        &mut self,
        reduction: Reduction,
        value: Value,
        axis: usize,
        signedness: Signedness,
    ) -> Result<Value, Error> {
        let (shape, element) = self.scalar_tile(value)?;
        if axis >= shape.len() {
            return Err(invalid("reductions require an axis of the operand"));
        }

        let mut shape = shape.to_vec();
        shape.remove(axis);
        let result = Type::Tile(TileType { shape, element_type: TileElementType::Scalar(element) });
        let (identity, body) = self.reduction_region(reduction, element, signedness, 0.0)?;
        let attributes = vec![("dim", Attribute::i32(axis as i64)), ("identities", Attribute::Array(vec![identity]))];
        Ok(self.append_nested(Opcode::Reduce, vec![value], vec![result], attributes, vec![body])[0])
    }

    /// Appends the inclusive scan of `value` along `axis` in forward or `reverse` order, preserving the shape of
    /// `value`.
    pub(super) fn scan(
        &mut self,
        reduction: Reduction,
        value: Value,
        axis: usize,
        reverse: bool,
        signedness: Signedness,
    ) -> Result<Value, Error> {
        let (shape, element) = self.scalar_tile(value)?;
        if axis >= shape.len() {
            return Err(invalid("scans require an axis of the operand"));
        }

        // An inclusive scan may combine its first element with the identity. Adding `-0.0` preserves either zero sign.
        let (identity, body) = self.reduction_region(reduction, element, signedness, -0.0)?;
        let attributes = vec![
            ("dim", Attribute::i32(axis as i64)),
            ("reverse", Attribute::Bool(reverse)),
            ("identities", Attribute::Array(vec![identity])),
        ];
        let result = self.r#type(value).clone();
        Ok(self.append_nested(Opcode::Scan, vec![value], vec![result], attributes, vec![body])[0])
    }

    /// Emits an explicitly fused operation independently of the optional contraction pass.
    pub(super) fn fused_multiply_add(&mut self, left: Value, right: Value, addend: Value) -> Result<Value, Error> {
        let r#type = self.r#type(addend).clone();
        if self.r#type(left) != &r#type
            || self.r#type(right) != &r#type
            || self.scalar_tile(addend)?.1 != ScalarType::F32
        {
            return Err(invalid("fused multiply-add requires three identical F32 tiles"));
        }
        let attributes = vec![("rounding_mode", Attribute::i32(RoundingMode::NearestEven as i64))];
        Ok(self.append(Opcode::Fma, vec![left, right, addend], vec![r#type], attributes)[0])
    }

    /// Appends a matrix product with a zero accumulator that a subsequent loop update may replace.
    pub(super) fn matrix_product(
        &mut self,
        left: Value,
        right: Value,
        shape: &[i64],
        element: ScalarType,
    ) -> Result<Value, Error> {
        let zero = self.full(shape, element, 0)?;
        let product = self.multiply_matrices(left, right, zero)?;
        self.blocks.last_mut().unwrap().matrix_products.insert(product, [left, right]);
        Ok(product)
    }

    /// Appends the sum of the floating-point tile `accumulator` and the matrix product of the floating-point tiles
    /// `left` and `right` (i.e., either rank-2 matrices or rank-3 batched matrices).
    pub(super) fn multiply_matrices(&mut self, left: Value, right: Value, accumulator: Value) -> Result<Value, Error> {
        let (left_shape, left_element) = self.scalar_tile(left)?;
        let (right_shape, right_element) = self.scalar_tile(right)?;
        let (shape, element) = self.scalar_tile(accumulator)?;
        let rank = left_shape.len();
        let valid_shapes = match rank {
            2 => right_shape.len() == 2 && left_shape[1] == right_shape[0] && shape == [left_shape[0], right_shape[1]],
            3 => {
                right_shape.len() == 3
                    && left_shape[0] == right_shape[0]
                    && left_shape[2] == right_shape[1]
                    && shape == [left_shape[0], left_shape[1], right_shape[2]]
            }
            _ => false,
        };

        let valid_elements = left_element == right_element
            && match left_element {
                ScalarType::F8E4M3FN | ScalarType::F8E5M2 | ScalarType::F16 => {
                    matches!(element, ScalarType::F16 | ScalarType::F32)
                }
                ScalarType::BF16 | ScalarType::TF32 | ScalarType::F32 => element == ScalarType::F32,
                ScalarType::F64 => element == ScalarType::F64,
                _ => false,
            };

        if !valid_shapes || !valid_elements {
            return Err(invalid("matrix products require conforming floating-point matrices"));
        }

        let r#type = self.r#type(accumulator).clone();
        Ok(self.append(Opcode::MmaF, vec![left, right, accumulator], vec![r#type], vec![])[0])
    }

    /// Appends the pointers that lie `offsets` elements after `pointer`, one per element of the integer tile `offsets`.
    pub(super) fn offset(&mut self, pointer: Value, offsets: Value) -> Result<Value, Error> {
        let (shape, offset_element) = self.scalar_tile(offsets)?;
        if !offset_element.is_integer() {
            return Err(invalid("pointer offsets require an integer offset tile"));
        }
        self.pointee(pointer)?;
        let shape = shape.to_vec();
        let pointers = self.broadcast(pointer, &shape)?;
        let r#type = self.r#type(pointers).clone();
        Ok(self.append(Opcode::Offset, vec![pointers, offsets], vec![r#type], vec![])[0])
    }

    /// Appends a weakly ordered load of the elements at `pointers` that the Boolean tile `mask` selects. Every other
    /// element of the result is the corresponding element of `padding`.
    pub(super) fn load_pointers(&mut self, pointers: Value, mask: Value, padding: Value) -> Result<Value, Error> {
        let (shape, element) = self.pointee(pointers)?;
        let padding = self.broadcast(padding, &shape)?;
        if *self.r#type(mask) != tile(&shape, ScalarType::I1) || *self.r#type(padding) != tile(&shape, element) {
            return Err(invalid("pointer loads require a mask and a padding tile with the shape of the pointers"));
        }
        let attributes = vec![("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Weak as i64))];
        Ok(self.append(Opcode::LoadPtrTko, vec![pointers, mask, padding], vec![tile(&shape, element)], attributes)[0])
    }

    /// Returns whether the last appended operation is the load of `value` through element pointers.
    pub(super) fn is_pointer_load(&self, value: Value) -> bool {
        let operation = self.blocks.last().unwrap().operations.last();
        operation.is_some_and(|operation| operation.opcode == Opcode::LoadPtrTko && operation.results[0] == value)
    }

    /// Records that `view` has the same elements as `loaded` but loads them through a view instead of element
    /// pointers. The [passes](self#passes) keep only one of the two loads.
    pub(super) fn add_window_view(&mut self, loaded: Value, view: Value) -> Result<(), Error> {
        if self.r#type(loaded) != self.r#type(view) {
            return Err(invalid("a window view requires the type of the pointer load"));
        }
        self.window_views.insert(loaded, view);
        Ok(())
    }

    /// Appends a weakly ordered store of the elements of `value` that the Boolean tile `mask` selects to `pointers`.
    pub(super) fn store_pointers(&mut self, pointers: Value, value: Value, mask: Value) -> Result<(), Error> {
        let (shape, element) = self.pointee(pointers)?;
        let value = self.broadcast(value, &shape)?;
        if *self.r#type(mask) != tile(&shape, ScalarType::I1) || *self.r#type(value) != tile(&shape, element) {
            return Err(invalid("pointer stores require a mask and a value tile with the shape of the pointers"));
        }
        let attributes = vec![("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Weak as i64))];
        self.append(Opcode::StorePtrTko, vec![pointers, value, mask], vec![], attributes);
        Ok(())
    }

    /// Appends a device-scoped atomic addition of `value` to the elements at `pointers` selected by `mask`.
    /// Only a reduction may request relaxed ordering.
    pub(super) fn atomic_add(
        &mut self,
        pointers: Value,
        value: Value,
        mask: Option<Value>,
        ordering: MemoryOrdering,
    ) -> Result<(), Error> {
        let (shape, element) = self.pointee(pointers)?;
        let mode = match element {
            ScalarType::I32 | ScalarType::I64 => AtomicRMWMode::Add,
            ScalarType::F16 | ScalarType::BF16 | ScalarType::F32 | ScalarType::F64 => AtomicRMWMode::AddF,
            _ => {
                return Err(invalid(
                    "atomic additions require 32/64-bit integer or IEEE/bfloat16 floating-point elements",
                ));
            }
        };

        let value = self.broadcast(value, &shape)?;
        if *self.r#type(value) != tile(&shape, element) {
            return Err(invalid("atomic additions require a value tile matching the pointer element type and shape"));
        }

        let mut operands = vec![pointers, value];
        if let Some(mask) = mask {
            let mask = self.broadcast(mask, &shape)?;
            if *self.r#type(mask) != tile(&shape, ScalarType::I1) {
                return Err(invalid("atomic additions require a Boolean mask matching the pointer shape"));
            }
            operands.push(mask);
        }

        let attributes = vec![
            ("memory_ordering_semantics", Attribute::i32(ordering as i64)),
            ("memory_scope", Attribute::i32(MemoryScope::Device as i64)),
            ("mode", Attribute::i32(mode as i64)),
        ];
        self.append(Opcode::AtomicRMW, operands, vec![tile(&shape, element)], attributes);
        Ok(())
    }

    /// Adds a complete `f32` tile to a partition without reading back the previous values.
    pub(super) fn reduce_sum(&mut self, view: Value, indices: &[Value], value: Value) -> Result<(), Error> {
        if self.partition_tile(view, indices)? != *self.r#type(value) || self.scalar_tile(value)?.1 != ScalarType::F32 {
            return Err(invalid("additive reductions require an f32 tile of the partition view"));
        }

        let operands = [&[view], indices, &[value]].concat();
        let attributes = vec![
            ("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Relaxed as i64)),
            ("memory_scope", Attribute::i32(MemoryScope::Device as i64)),
            ("mode", Attribute::i32(AtomicRMWMode::AddF as i64)),
        ];
        self.append(Opcode::AtomicRedViewTko, operands, vec![], attributes);
        Ok(())
    }

    /// Opens a block whose arguments have the types in `arguments` and returns the argument values. The block receives
    /// the appended operations until [`Self::end`] closes it.
    pub(super) fn begin(&mut self, arguments: &[Type]) -> Vec<Value> {
        let arguments = arguments.iter().map(|r#type| self.value(r#type.clone())).collect::<Vec<_>>();
        self.blocks.push(Block { arguments: arguments.clone(), ..Block::default() });
        arguments
    }

    /// Closes the block that the last [`Self::begin`] opened and returns it, so that the enclosing block receives the
    /// appended operations again.
    pub(super) fn end(&mut self) -> Block {
        assert!(self.blocks.len() > 1, "cannot close the entry block");
        self.blocks.pop().unwrap()
    }

    /// Appends the end of one iteration of the innermost loop body, which passes `values` to the next iteration.
    pub(super) fn continue_with(&mut self, values: &[Value]) {
        self.append(Opcode::Continue, values.to_vec(), vec![], vec![]);
    }

    /// Appends the end of a branch of a condition, whose results are `values`.
    pub(super) fn yield_with(&mut self, values: &[Value]) {
        self.append(Opcode::Yield, values.to_vec(), vec![], vec![]);
    }

    /// Appends a loop that runs `body` once for every value of a signed `i32` counter that goes from `start` up to but
    /// excluding `end` in increments of `step`. The arguments of `body` are the counter followed by one value per
    /// element of `initial`. Each receives the corresponding element of `initial` in the first iteration and the value
    /// that `body` continues with afterwards. The results are the values after the last iteration.
    pub(super) fn repeat(
        &mut self,
        start: Value,
        end: Value,
        step: Value,
        initial: &[Value],
        body: Block,
    ) -> Result<Vec<Value>, Error> {
        let index = tile(&[], ScalarType::I32);
        let types = initial.iter().map(|value| self.r#type(*value).clone()).collect::<Vec<_>>();
        if types.iter().any(|r#type| !matches!(r#type, Type::Tile(_))) {
            return Err(invalid("loops require tile carried values"));
        }

        let carried = body.arguments.iter().map(|value| self.r#type(*value).clone()).collect::<Vec<_>>();
        if [start, end, step].iter().any(|value| *self.r#type(*value) != index)
            || carried != [vec![index], types.clone()].concat()
        {
            return Err(invalid("loops require `i32` bounds and a body that takes the counter and the carried values"));
        }

        if !self.terminates(&body, Opcode::Continue, &types) {
            return Err(invalid("loop bodies continue with one value per carried value"));
        }

        let operands = [&[start, end, step], initial].concat();
        Ok(self.append_nested(Opcode::For, operands, types, vec![], vec![body]))
    }

    /// Appends a condition that runs `then` when the Boolean scalar `condition` holds and `otherwise` when it does not.
    /// The results are the values that the executed block yields, which have the types in `results`.
    pub(super) fn branch(
        &mut self,
        condition: Value,
        then: Block,
        otherwise: Block,
        results: &[Type],
    ) -> Result<Vec<Value>, Error> {
        if *self.r#type(condition) != tile(&[], ScalarType::I1) {
            return Err(invalid("conditions require a Boolean scalar"));
        }
        if !then.arguments.is_empty() || !otherwise.arguments.is_empty() {
            return Err(invalid("condition branches take no arguments"));
        }
        if results.iter().any(|r#type| !matches!(r#type, Type::Tile(_))) {
            return Err(invalid("conditions require tile result types"));
        }
        if !self.terminates(&then, Opcode::Yield, results) || !self.terminates(&otherwise, Opcode::Yield, results) {
            return Err(invalid("branches yield one value per result"));
        }

        Ok(self.append_nested(Opcode::If, vec![condition], results.to_vec(), vec![], vec![then, otherwise]))
    }

    /// Applies all frontend passes and yields the verified module with optional entry optimization hints.
    pub(super) fn finish_with_hints(
        mut self,
        symbol: &str,
        worker_warps: Option<u32>,
        occupancy: Option<u32>,
    ) -> Result<Module, Error> {
        if self.blocks.len() != 1 {
            return Err(invalid("unclosed nested block"));
        }

        let mut entry = self.blocks.pop().unwrap();

        self.select_window_views(&mut entry);
        self.eliminate_dead_code(&mut entry);
        self.restrict_tma_stores(&mut entry);
        self.order_memory(&mut entry);
        self.fuse_multiply_add(&mut entry);
        self.hoist_loop_invariants(&mut entry);
        self.eliminate_dead_code(&mut entry);

        // With one top-level update and no other synchronization, the per-address orders can always be
        // merged into a total order. No program observes an intermediate value or orders two additions.
        let isolated = entry
            .operations
            .iter()
            .filter(|operation| operation.writes_memory() || operation.is_acquire() || !operation.blocks.is_empty())
            .count()
            == 1;
        self.expand_atomic_adds(&mut entry, isolated)?;
        self.module(&entry, symbol, worker_warps, occupancy)
    }

    /// Records a value of the given type.
    fn value(&mut self, r#type: Type) -> Value {
        self.types.push(r#type);
        Value(self.types.len() - 1)
    }

    /// Appends an operation without nested blocks to the block under construction and returns its results.
    fn append(
        &mut self,
        opcode: Opcode,
        operands: Vec<Value>,
        results: Vec<Type>,
        attributes: Vec<(&'static str, Attribute)>,
    ) -> Vec<Value> {
        self.append_nested(opcode, operands, results, attributes, vec![])
    }

    /// Appends an operation that owns `blocks` to the block under construction and returns its results.
    fn append_nested(
        &mut self,
        opcode: Opcode,
        operands: Vec<Value>,
        results: Vec<Type>,
        attributes: Vec<(&'static str, Attribute)>,
        blocks: Vec<Block>,
    ) -> Vec<Value> {
        let operation = self.operation(opcode, operands, results, attributes, blocks);
        let results = operation.results.clone();
        self.blocks.last_mut().unwrap().operations.push(operation);
        results
    }

    /// Records an operation with fresh result values of the types in `results`, without appending it to a block.
    fn operation(
        &mut self,
        opcode: Opcode,
        operands: Vec<Value>,
        results: Vec<Type>,
        attributes: Vec<(&'static str, Attribute)>,
        blocks: Vec<Block>,
    ) -> Operation {
        let results = results.into_iter().map(|r#type| self.value(r#type)).collect();
        self.operations += 1;
        Operation { id: self.operations - 1, opcode, operands, results, attributes, blocks }
    }

    /// Appends the assumption that `value` satisfies `predicate` and returns the constrained value.
    fn assume(&mut self, value: Value, predicate: Attribute) -> Value {
        let r#type = self.r#type(value).clone();
        self.append(Opcode::Assume, vec![value], vec![r#type], vec![("predicate", predicate)])[0]
    }

    /// Returns whether `block` ends in `opcode` with operands of the given types.
    fn terminates(&self, block: &Block, opcode: Opcode, types: &[Type]) -> bool {
        block.operations.last().is_some_and(|operation| {
            operation.opcode == opcode
                && operation.operands.len() == types.len()
                && operation.operands.iter().zip(types).all(|(value, r#type)| self.r#type(*value) == r#type)
        })
    }

    /// A pointer or view retains the classification of its base through changes of shape. Loaded data has no pointer
    /// classification, even when it came from the other rank.
    fn preserve_pointer_attribute(&self, base: Value, result: Type) -> Type {
        match self.r#type(base).pointer_attribute() {
            Some(attribute) => result.with_pointer_attribute(attribute),
            None => result,
        }
    }

    /// Returns the tile type of `value`.
    fn tile_type(&self, value: Value) -> Result<&TileType, Error> {
        match self.r#type(value).without_pointer_attribute() {
            Type::Tile(tile) => Ok(tile),
            _ => Err(invalid("expected a tile")),
        }
    }

    /// Returns the shape and element type of `value`, which must be a tile of scalars.
    fn scalar_tile(&self, value: Value) -> Result<(&[i64], ScalarType), Error> {
        match self.r#type(value) {
            Type::Tile(TileType { shape, element_type: TileElementType::Scalar(element) }) => Ok((shape, *element)),
            _ => Err(invalid("expected a tile of scalars")),
        }
    }

    /// Returns the shape of `pointers` and the element type that they point to.
    fn pointee(&self, pointers: Value) -> Result<(Vec<i64>, ScalarType), Error> {
        match self.r#type(pointers).without_pointer_attribute() {
            Type::Tile(TileType { shape, element_type: TileElementType::Pointer(pointer) }) => {
                Ok((shape.clone(), pointer.pointee))
            }
            _ => Err(invalid("expected a tile of pointers")),
        }
    }

    /// Validates that `values` are scalar integer tiles of one element type.
    fn validate_scalar_integers(&self, values: &[Value], message: &str) -> Result<(), Error> {
        let mut expected = None;
        for &value in values {
            let Type::Tile(TileType { shape, element_type: TileElementType::Scalar(element) }) = self.r#type(value)
            else {
                return Err(invalid(message));
            };
            if !shape.is_empty() || !element.is_integer() || expected.is_some_and(|expected| expected != *element) {
                return Err(invalid(message));
            }
            expected = Some(*element);
        }
        Ok(())
    }

    /// Returns the type of the tiles of the partition view `view`, which must take `indices` as its grid indices.
    fn partition_tile(&self, view: Value, indices: &[Value]) -> Result<Type, Error> {
        let Type::PartitionView(partition) = self.r#type(view).without_pointer_attribute() else {
            return Err(invalid("loads and stores require a partition view"));
        };
        if partition.tile_shape.len() != indices.len() {
            return Err(invalid("loads and stores require one grid index per array axis"));
        }

        self.validate_scalar_integers(
            indices,
            "loads and stores require scalar integer grid indices of one element type",
        )?;
        let shape = partition.tile_shape.iter().map(|&extent| extent as i64).collect::<Vec<_>>();
        Ok(tile(&shape, partition.tensor_view.element_type))
    }

    /// Broadcasts the scalar tiles `left` and `right`, which must have one element type, to their common shape.
    fn elementwise(&mut self, left: Value, right: Value) -> Result<(Value, Value), Error> {
        let (left_shape, left_element) = self.scalar_tile(left)?;
        let (right_shape, right_element) = self.scalar_tile(right)?;
        if left_element != right_element {
            return Err(invalid("elementwise operations require operands of one element type"));
        }

        if left_shape == right_shape {
            validate_tile_shape(left_shape)?;
            return Ok((left, right));
        }
        let shape = common_shape(left_shape, right_shape)?;
        Ok((self.broadcast(left, &shape)?, self.broadcast(right, &shape)?))
    }

    /// Appends a unary floating-point operation `opcode` with `attributes` over `value`.
    fn unary_float(
        &mut self,
        opcode: Opcode,
        value: Value,
        attributes: Vec<(&'static str, Attribute)>,
    ) -> Result<Value, Error> {
        if !is_arithmetic_float(self.scalar_tile(value)?.1) {
            return Err(invalid("unary mathematical operations require a floating-point operand"));
        }
        let r#type = self.r#type(value).clone();
        Ok(self.append(opcode, vec![value], vec![r#type], attributes)[0])
    }

    /// Builds the identity attribute and scalar combiner block for a reduction or scan over `element`. A floating-point
    /// sum uses `sum_identity` to distinguish the initial zero of a reduction from the zero that preserves a prefix.
    fn reduction_region(
        &mut self,
        reduction: Reduction,
        element: ScalarType,
        signedness: Signedness,
        sum_identity: f64,
    ) -> Result<(Attribute, Block), Error> {
        let float = is_arithmetic_float(element);
        let width = if element.is_integer() { scalar_bits(element) } else { 0 };

        if !float && width == 0 {
            return Err(invalid("reductions require integer or floating-point elements"));
        }
        if float && matches!(reduction, Reduction::And | Reduction::Or) {
            return Err(invalid("bitwise reductions require integer elements"));
        }
        if element == ScalarType::I1 && matches!(reduction, Reduction::Sum | Reduction::Product) {
            return Err(invalid("Boolean reductions require extremum or logical operators"));
        }

        let identity = match (reduction, float, signedness) {
            (Reduction::Sum, true, _) => Attribute::float(sum_identity, element),
            (Reduction::Product, true, _) => Attribute::float(1.0, element),
            (Reduction::Maximum, true, _) => Attribute::float(f64::NEG_INFINITY, element),
            (Reduction::Minimum, true, _) => Attribute::float(f64::INFINITY, element),
            (Reduction::And | Reduction::Or, true, _) => unreachable!(),
            (Reduction::Sum | Reduction::Or, false, _) | (Reduction::Maximum, false, Signedness::Unsigned) => {
                Attribute::int(0, element)
            }
            (Reduction::Product, false, _) => Attribute::int(1, element),
            (Reduction::And, false, _) | (Reduction::Minimum, false, Signedness::Unsigned) => {
                Attribute::int((u64::MAX >> (64 - width)) as i64, element)
            }

            // The bytecode writer stores the low `width` bits of an integer attribute without sign extension.
            (Reduction::Maximum, false, Signedness::Signed) => Attribute::int((1u64 << (width - 1)) as i64, element),
            (Reduction::Minimum, false, Signedness::Signed) => Attribute::int(i64::MAX >> (64 - width), element),
        };

        let operands = self.begin(&[tile(&[], element), tile(&[], element)]);
        let combined = match reduction {
            Reduction::Sum => self.add(operands[0], operands[1])?,
            Reduction::Product => self.multiply(operands[0], operands[1])?,
            Reduction::Maximum | Reduction::Minimum if float => {
                let opcode = if reduction == Reduction::Maximum { Opcode::MaxF } else { Opcode::MinF };
                self.binary(opcode, operands[0], operands[1], vec![("propagate_nan", Attribute::Bool(true))])?
            }
            Reduction::Maximum => self.maximum(operands[0], operands[1], signedness)?,
            Reduction::Minimum => self.minimum(operands[0], operands[1], signedness)?,
            Reduction::And => self.and(operands[0], operands[1])?,
            Reduction::Or => self.or(operands[0], operands[1])?,
        };
        self.yield_with(&[combined]);
        Ok((identity, self.end()))
    }

    /// Appends `integer` over two integer tiles, without an overflow assumption, or `float` over two floating-point
    /// tiles, rounding to the nearest value with ties to even.
    fn arithmetic(&mut self, integer: Opcode, float: Opcode, left: Value, right: Value) -> Result<Value, Error> {
        let element = self.scalar_tile(left)?.1;
        if is_arithmetic_float(element) {
            self.binary(float, left, right, vec![("rounding_mode", Attribute::i32(RoundingMode::NearestEven as i64))])
        } else if element.is_integer() {
            self.binary(integer, left, right, vec![("overflow", Attribute::i32(IntegerOverflow::None as i64))])
        } else {
            Err(invalid("arithmetic operations require integer or IEEE/bfloat16 floating-point operands"))
        }
    }

    /// Appends `integer` over two integer tiles that compare with `signedness`, or `float` over two floating-point
    /// tiles.
    fn extremum(
        &mut self,
        integer: Opcode,
        float: Opcode,
        left: Value,
        right: Value,
        signedness: Signedness,
    ) -> Result<Value, Error> {
        let element = self.scalar_tile(left)?.1;
        if is_arithmetic_float(element) {
            self.binary(float, left, right, vec![])
        } else if element.is_integer() {
            self.binary(integer, left, right, vec![("signedness", signedness_attribute(signedness))])
        } else {
            Err(invalid("extremum operations require integer or IEEE/bfloat16 floating-point operands"))
        }
    }

    /// Appends `opcode` with the given attributes over `left` and `right` broadcast to their common shape. The result
    /// has the type of the broadcast operands.
    fn binary(
        &mut self,
        opcode: Opcode,
        left: Value,
        right: Value,
        attributes: Vec<(&'static str, Attribute)>,
    ) -> Result<Value, Error> {
        let (left, right) = self.elementwise(left, right)?;
        let r#type = self.r#type(left).clone();
        Ok(self.append(opcode, vec![left, right], vec![r#type], attributes)[0])
    }

    /// Replaces each load through element pointers whose barrier the assembler can drop with its load through a view
    /// from [`Self::add_window_view`]. The elements of a load remain in place through elementwise operations and
    /// through the values that loops and conditions carry. A load uses its view in either of two cases:
    ///
    ///   - An operation rearranges the loaded elements.
    ///   - The tile has fewer elements than the block has threads, and an elementwise operation combines the loaded
    ///     elements with a broadcast or a scan of loaded elements (e.g., with a row sum) or with a matrix product whose
    ///     factors depend on the loaded elements. The threads then load the elements in the layout of the other
    ///     operand.
    fn select_window_views(&self, entry: &mut Block) {
        if self.window_views.is_empty() {
            return;
        }

        let mut graph = Dependencies::new(self.types.len());
        graph.visit(entry, None, None, None);
        let mut uses = LayoutUses::default();
        self.collect_layout_uses(entry, &mut uses);

        // Index and mask tiles that depend on no loaded tile do not constrain the layout of a loaded tile.
        let loaded = graph.reversed().reach(uses.loads);
        let factors = uses.products.iter().map(|(_, factors)| graph.reach(factors.clone())).collect::<Vec<_>>();
        for &(result, dependency) in &uses.in_place {
            graph.edges[result] = dependency.into_iter().collect();
        }

        let rearranged = graph.reach(uses.rearranged);
        let combined =
            graph.undirected(|node| loaded[node] && self.types.get(node).is_some_and(|r#type| elements(r#type) > 1));
        let distributed = combined.reach(uses.distributed.into_iter().filter(|&value| loaded[value]).collect());
        let products = uses.products.iter().map(|&(result, _)| combined.reach(vec![result])).collect::<Vec<_>>();

        let mut views = self.window_views.clone();
        views.retain(|loaded, _| {
            let node = loaded.0;
            let shared = elements(self.r#type(*loaded)) < BLOCK_THREADS
                && (distributed[node]
                    || products.iter().zip(&factors).any(|(product, factor)| product[node] && factor[node]));
            rearranged[node] || shared
        });

        replace_operands(entry, &views);
    }

    /// Adds how the operations of `block` and its nested blocks use the layouts of their operands to `uses`.
    fn collect_layout_uses(&self, block: &Block, uses: &mut LayoutUses) {
        // A tile keeps its layout if only unit axes change.
        let extents = |value: Value| match self.r#type(value) {
            Type::Tile(tile) => tile.shape.iter().copied().filter(|&extent| extent != 1).collect::<Vec<_>>(),
            _ => vec![],
        };

        for operation in &block.operations {
            let operands = || operation.operands.iter().map(|value| value.0);
            let result = operation.results.first().map(|value| value.0);
            match operation.opcode {
                Opcode::Permute | Opcode::Extract | Opcode::Cat | Opcode::Broadcast => {
                    uses.rearranged.extend(operands());
                    uses.in_place.push((result.unwrap(), None));

                    // All threads can share a broadcast of one element without another layout.
                    if operation.opcode == Opcode::Broadcast && elements(self.r#type(operation.operands[0])) > 1 {
                        uses.distributed.push(result.unwrap());
                    }
                }
                Opcode::Reshape if extents(operation.operands[0]) != extents(operation.results[0]) => {
                    uses.rearranged.extend(operands());
                    uses.in_place.push((result.unwrap(), None));
                }
                Opcode::Reduce => uses.in_place.push((result.unwrap(), None)),
                Opcode::Scan => {
                    uses.in_place.push((result.unwrap(), None));
                    uses.distributed.push(result.unwrap());
                }
                Opcode::LoadViewTko | Opcode::LoadPtrTko => {
                    // The last operand of a load through element pointers is its padding.
                    let padding = (operation.opcode == Opcode::LoadPtrTko).then(|| operation.operands[2].0);
                    uses.in_place.push((result.unwrap(), padding));
                    if elements(self.r#type(operation.results[0])) > 1 {
                        uses.loads.push(result.unwrap());
                    }
                }
                Opcode::MmaF => {
                    // The last operand is the accumulator.
                    uses.in_place.push((result.unwrap(), Some(operation.operands[2].0)));
                    uses.products.push((result.unwrap(), operands().take(2).collect()));
                }
                _ => {}
            }

            for nested in &operation.blocks {
                self.collect_layout_uses(nested, uses);
            }
        }
    }

    /// Removes the operations of `entry` that no store or atomic depends on, together with the loop-carried values and
    /// the condition results that nothing uses. A value depends on the operands of its operation and on the loops and
    /// conditions that enclose it, and a loop or a condition depends on what decides whether its blocks run.
    fn eliminate_dead_code(&self, entry: &mut Block) {
        let mut graph = Dependencies::new(self.types.len());
        graph.visit(entry, None, None, None);
        let used = graph.reach(graph.used.clone());
        prune(entry, &used, &graph.controls, &[], &[]);
    }

    /// Hints that ordinary partition stores must not use TMA if the options disable it or if a later load may read
    /// the same parameter. The kind of the load does not matter because the assembler can also read a small tile of
    /// a partition view through the cache. A load of another parameter that shares its memory needs no restriction.
    /// It reads an immutable input, whose value never depends on the stores of the kernel.
    fn restrict_tma_stores(&self, entry: &mut Block) {
        let mut parameters = HashMap::new();
        self.collect_parameters(entry, &mut parameters);
        restrict_tma_stores(entry, !self.tma_stores, &parameters, &mut HashSet::new());
    }

    /// Records the parameter behind every pointer and view that `block` and its nested blocks derive.
    fn collect_parameters(&self, block: &Block, parameters: &mut HashMap<Value, Value>) {
        for operation in &block.operations {
            // The first operand of every operation that derives an address is the pointer or view that it starts from.
            if let (Some(source), Some(&result)) = (operation.operands.first(), operation.results.first())
                && matches!(
                    self.r#type(result).without_pointer_attribute(),
                    Type::TensorView(_)
                        | Type::PartitionView(_)
                        | Type::Tile(TileType { element_type: TileElementType::Pointer(_), .. }),
                )
            {
                parameters.insert(result, parameters.get(source).copied().unwrap_or(*source));
            }

            for nested in &operation.blocks {
                self.collect_parameters(nested, parameters);
            }
        }
    }

    /// Orders the memory operations of `entry` with tokens, starting from one token that the entry block makes.
    fn order_memory(&mut self, entry: &mut Block) {
        let token = self.operation(Opcode::MakeToken, vec![], vec![Type::Token], vec![], vec![]);
        let mut tokens = Tokens { last_operation: token.results[0], last_store: token.results[0] };
        self.order_block(entry, &mut tokens, Access::None, Access::None);
        entry.operations.insert(0, token);
    }

    /// Orders the memory operations of `block` after the operations that `tokens` stands for, and updates `tokens`. A
    /// loop body continues with the tokens that the access `carried` of its loop requires, and a branch yields the
    /// tokens that the access `yielded` of its condition requires.
    fn order_block(&mut self, block: &mut Block, tokens: &mut Tokens, carried: Access, yielded: Access) {
        let slots = |access: Access, tokens: &Tokens| match access {
            Access::None => vec![],
            Access::Load => vec![tokens.last_operation],
            Access::Store => vec![tokens.last_operation, tokens.last_store],
        };
        let assign = |tokens: &mut Tokens, values: &[Value]| {
            if let Some(&last_operation) = values.first() {
                tokens.last_operation = last_operation;
            }
            if let Some(&last_store) = values.get(1) {
                tokens.last_store = last_store;
            }
        };

        let mut operations = Vec::with_capacity(block.operations.len());
        for mut operation in std::mem::take(&mut block.operations) {
            match operation.opcode {
                Opcode::LoadViewTko | Opcode::MultimemLoadReduceViewTko | Opcode::LoadPtrTko => {
                    let groups: &[usize] = if operation.opcode == Opcode::LoadPtrTko {
                        &[1, 1, 1, 1]
                    } else {
                        &[1, operation.operands.len() - 1, 1]
                    };
                    operation.attributes.push(("operandSegmentSizes", operand_segments(groups)));
                    operation.operands.push(tokens.last_store);

                    let token = self.value(Type::Token);
                    operation.results.push(token);

                    if operation.is_acquire() {
                        tokens.last_store = token;
                    }

                    operations.push(operation);

                    let join = self.operation(
                        Opcode::JoinTokens,
                        vec![tokens.last_operation, token],
                        vec![Type::Token],
                        vec![],
                        vec![],
                    );
                    tokens.last_operation = join.results[0];
                    operations.push(join);
                }
                opcode if operation.writes_memory() => {
                    let groups: &[usize] = match opcode {
                        Opcode::StorePtrTko => &[1, 1, 1, 1],
                        Opcode::StoreViewTko | Opcode::MultimemStoreViewTko => &[1, 1, operation.operands.len() - 2, 1],
                        Opcode::AtomicRedViewTko => &[1, operation.operands.len() - 2, 1, 1],
                        Opcode::AtomicRMW => {
                            let mask = usize::from(operation.operands.len() == 3);
                            if mask == 1 { &[1, 1, 1, 1] } else { &[1, 1, 0, 1] }
                        }
                        _ => unreachable!(),
                    };

                    operation.attributes.push(("operandSegmentSizes", operand_segments(groups)));
                    operation.operands.push(tokens.last_operation);
                    let token = self.value(Type::Token);
                    operation.results.push(token);
                    *tokens = Tokens { last_operation: token, last_store: token };
                    operations.push(operation);
                }
                Opcode::For => {
                    let access = access(&operation.blocks[0]);
                    operation.operands.extend(slots(access, tokens));
                    let arguments = slots(access, tokens).iter().map(|_| self.value(Type::Token)).collect::<Vec<_>>();
                    let mut inner = *tokens;
                    assign(&mut inner, &arguments);
                    operation.blocks[0].arguments.extend(arguments);
                    self.order_block(&mut operation.blocks[0], &mut inner, access, Access::None);

                    let results = slots(access, tokens).iter().map(|_| self.value(Type::Token)).collect::<Vec<_>>();
                    assign(tokens, &results);
                    operation.results.extend(results);
                    operations.push(operation);
                }
                Opcode::If => {
                    let access = operation.blocks.iter().map(access).max().unwrap();
                    for branch in &mut operation.blocks {
                        let mut inner = *tokens;
                        self.order_block(branch, &mut inner, carried, access);
                    }

                    let results = slots(access, tokens).iter().map(|_| self.value(Type::Token)).collect::<Vec<_>>();
                    assign(tokens, &results);
                    operation.results.extend(results);
                    operations.push(operation);
                }
                Opcode::Continue => {
                    operation.operands.extend(slots(carried, tokens));
                    operations.push(operation);
                }
                Opcode::Yield => {
                    operation.operands.extend(slots(yielded, tokens));
                    operations.push(operation);
                }
                _ => operations.push(operation),
            }
        }

        block.operations = operations;
    }

    /// Contracts products used only once. Count uses across nested regions before changing any operation. The final
    /// dead code elimination removes the original products and any unused zero accumulators.
    fn fuse_multiply_add(&mut self, entry: &mut Block) {
        let mut products = HashMap::new();
        let mut uses = vec![0; self.types.len()];
        collect_products(entry, &mut products, &mut uses);
        self.apply_fusions(entry, &products, &uses);
    }

    /// Replaces eligible sums and differences in `block` with a fused multiply-add or matrix multiply-accumulate.
    fn apply_fusions(&mut self, block: &mut Block, products: &HashMap<Value, [Value; 2]>, uses: &[usize]) {
        block.accumulate_matrix_products(uses);

        let mut operations = Vec::with_capacity(block.operations.len());
        for mut operation in std::mem::take(&mut block.operations) {
            for nested in &mut operation.blocks {
                self.apply_fusions(nested, products, uses);
            }

            if matches!(operation.opcode, Opcode::AddF | Opcode::SubF) {
                let [left, right] = operation.operands[..] else { unreachable!() };
                for (product, mut accumulator) in [(left, right), (right, left)] {
                    let Some(&[mut first, second]) = products.get(&product) else { continue };
                    if uses[product.0] != 1 {
                        continue;
                    }

                    if operation.opcode == Opcode::SubF {
                        let target = if product == right { &mut first } else { &mut accumulator };
                        let r#type = self.r#type(*target).clone();
                        let negation = self.operation(Opcode::NegF, vec![*target], vec![r#type], vec![], vec![]);
                        *target = negation.results[0];
                        operations.push(negation);
                    }

                    operation.opcode = Opcode::Fma;
                    operation.operands = vec![first, second, accumulator];
                    break;
                }
            }

            operations.push(operation);
        }

        block.operations = operations;
    }

    /// Moves every pure operation of a loop body in `entry` whose operands are defined outside of the loop in front of
    /// the outermost loop that it does not depend on. Operations of the branches of a condition stay in place.
    fn hoist_loop_invariants(&self, entry: &mut Block) {
        let mut depths = HashMap::new();
        for argument in &entry.arguments {
            depths.insert(*argument, 0);
        }
        let mut stack = Vec::new();
        hoist(entry, &mut stack, &mut depths, false);
    }

    /// Expands strict F32 additions after the frontend passes so each update participates in memory ordering
    /// as a single operation. Native global additions can flush subnormal operands and results to zero.
    fn expand_atomic_adds(&mut self, block: &mut Block, isolated: bool) -> Result<(), Error> {
        // Limit the live estimates and the reduction that decides whether the group retries. Tile sizes
        // are powers of two, so a larger tile always splits into complete groups.
        const GROUP_SIZE: i64 = 512;

        for index in (0..block.operations.len()).rev() {
            let operation = &mut block.operations[index];
            for nested in &mut operation.blocks {
                self.expand_atomic_adds(nested, false)?;
            }

            if operation.opcode != Opcode::AtomicRMW
                || self.scalar_tile(operation.operands[1])?.1 != ScalarType::F32
                || !operation
                    .attributes
                    .contains(&("memory_ordering_semantics", Attribute::i32(MemoryOrdering::AcqRel as i64)))
            {
                continue;
            }

            let pointers = operation.operands[0];
            let value = operation.operands[1];
            let token = *operation.operands.last().unwrap();
            let shape = self.shape(value)?.to_vec();
            self.begin(&[]);
            let mask = if operation.operands.len() == 4 {
                operation.operands[2]
            } else {
                self.full(&shape, ScalarType::I1, 1)?
            };

            let count = shape.iter().product::<i64>();
            let ordering = if isolated { MemoryOrdering::Relaxed } else { MemoryOrdering::AcqRel };
            if count > GROUP_SIZE {
                let start = self.scalar(ScalarType::I32, 0)?;
                let end = self.scalar(ScalarType::I32, (count / GROUP_SIZE) as u64)?;
                let step = self.scalar(ScalarType::I32, 1)?;
                let arguments = self.begin(&[tile(&[], ScalarType::I32), Type::Token]);
                let mut group = |source| -> Result<Value, Error> {
                    let flat = self.reshape(source, &[count])?;
                    let mut part = self.tile_type(flat)?.clone();
                    part.shape = vec![GROUP_SIZE];
                    let result = self.preserve_pointer_attribute(flat, Type::Tile(part));
                    Ok(self.append(Opcode::Extract, vec![flat, arguments[0]], vec![result], vec![])[0])
                };

                let (pointers, value, mask) = (group(pointers)?, group(value)?, group(mask)?);
                let (initial, body) = self.atomic_add_loop(pointers, value, mask, arguments[1], ordering)?;
                let next = self.append_nested(Opcode::Loop, initial, vec![Type::Token], vec![], vec![body]);
                self.continue_with(&next);
                operation.opcode = Opcode::For;
                operation.operands = vec![start, end, step, token];
                operation.blocks = vec![self.end()];
            } else {
                let (initial, body) = self.atomic_add_loop(pointers, value, mask, token, ordering)?;
                operation.opcode = Opcode::Loop;
                operation.operands = initial;
                operation.blocks = vec![body];
            }

            // Only the ordering token escapes the update.
            operation.results.remove(0);
            operation.attributes.clear();
            block.operations.splice(index..index, self.blocks.pop().unwrap().operations);
        }
        Ok(())
    }

    /// Builds one compare-and-swap loop. Its initial load may race another addition, so it uses the same
    /// device scope. Only failed lanes retry, using the observed value as their next estimate.
    fn atomic_add_loop(
        &mut self,
        pointers: Value,
        value: Value,
        mask: Value,
        token: Value,
        ordering: MemoryOrdering,
    ) -> Result<(Vec<Value>, Block), Error> {
        let shape = self.shape(value)?.to_vec();
        let zero = self.full(&shape, ScalarType::F32, 0)?;
        let load = self.append(
            Opcode::LoadPtrTko,
            vec![pointers, mask, zero, token],
            vec![tile(&shape, ScalarType::F32), Type::Token],
            vec![
                ("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Relaxed as i64)),
                ("memory_scope", Attribute::i32(MemoryScope::Device as i64)),
                ("operandSegmentSizes", operand_segments(&[1, 1, 1, 1])),
            ],
        );

        let arguments = self.begin(&[tile(&shape, ScalarType::F32), tile(&shape, ScalarType::I1), Type::Token]);
        let expected = arguments[0];
        let active = arguments[1];
        let sum = self.add(expected, value)?;
        let results = self.append(
            Opcode::AtomicCAS,
            vec![pointers, expected, sum, active, arguments[2]],
            vec![tile(&shape, ScalarType::F32), Type::Token],
            vec![
                ("memory_ordering_semantics", Attribute::i32(ordering as i64)),
                ("memory_scope", Attribute::i32(MemoryScope::Device as i64)),
                ("operandSegmentSizes", operand_segments(&[1, 1, 1, 1, 1])),
            ],
        );

        // Compare bits so NaNs and the two signs of zero match the hardware.
        let previous = self.select(active, results[0], expected)?;
        let left = self.bitcast(previous, ScalarType::I32)?;
        let right = self.bitcast(expected, ScalarType::I32)?;
        let retry = self.compare(ComparisonDirection::NotEqual, left, right, Signedness::Unsigned)?;
        let mut any = retry;
        if !shape.is_empty() {
            let flat = self.reshape(retry, &[shape.iter().product()])?;
            any = self.reduce(Reduction::Or, flat, 0, Signedness::Unsigned)?;
        }

        self.begin(&[]);
        self.continue_with(&[previous, retry, results[1]]);
        let again = self.end();
        self.begin(&[]);
        self.yield_with(&[]);
        let done = self.end();
        self.append_nested(Opcode::If, vec![any], vec![], vec![], vec![again, done]);
        self.append(Opcode::Break, vec![results[1]], vec![], vec![]);
        Ok((vec![load[0], mask, load[1]], self.end()))
    }

    /// Returns the verified module whose entry function has the operations of `entry` and is exported as `symbol`.
    fn module(
        &self,
        entry: &Block,
        symbol: &str,
        worker_warps: Option<u32>,
        occupancy: Option<u32>,
    ) -> Result<Module, Error> {
        let inputs = entry.arguments.iter().map(|value| self.types[value.0].clone()).collect::<Vec<_>>();
        let mut module = Module::new("ryft");
        let (region, block, arguments) = build_single_block_region(&mut module, &inputs);
        let mut values = vec![None; self.types.len()];
        for (value, argument) in entry.arguments.iter().zip(arguments) {
            values[value.0] = Some(argument);
        }

        self.emit(&mut module, block, entry, &mut values);
        let (terminator, _) = OpBuilder::new(Opcode::Return, Location::Unknown).build(&mut module);
        append_op(&mut module, block, terminator);

        let mut builder = OpBuilder::new(Opcode::Entry, Location::Unknown)
            .attr("sym_name", Attribute::String(symbol.into()))
            .attr("function_type", Attribute::Type(Type::Func(FuncType { inputs, results: vec![] })))
            .region(region);
        let mut hints = Vec::new();
        if let Some(size) = self.cluster_size {
            hints.push(("num_cta_in_cga".into(), Attribute::i32(i64::from(size))));
        }
        if let Some(warps) = worker_warps {
            hints.push(("num_worker_warps_per_cta".into(), Attribute::i32(i64::from(warps))));
        }
        if let Some(occupancy) = occupancy {
            hints.push(("occupancy".into(), Attribute::i32(i64::from(occupancy))));
        }

        if !hints.is_empty() {
            builder = builder.attr(
                "optimization_hints",
                Attribute::OptimizationHints(OptimizationHints { entries: vec![("default".into(), hints)] }),
            );
        }

        let (entry, _) = builder.build(&mut module);
        module.functions.push(entry);

        module.verify_dominance().map_err(|error| invalid(&error.to_string()))?;
        module.verify_bytecode_indices().map_err(|error| invalid(&error.to_string()))?;
        Ok(module)
    }

    /// Appends the operations of `block` to the Tile IR block `target` of `module`. `values` holds the Tile IR value of
    /// every recorded value that has been emitted.
    fn emit(&self, module: &mut Module, target: BlockId, block: &Block, values: &mut [Option<cutile_ir::ir::Value>]) {
        for operation in &block.operations {
            let mut builder = OpBuilder::new(operation.opcode, Location::Unknown)
                .operands(operation.operands.iter().map(|value| values[value.0].unwrap()))
                .results(operation.results.iter().map(|value| self.types[value.0].clone()));
            for (name, attribute) in &operation.attributes {
                builder = builder.attr(*name, attribute.clone());
            }

            for nested in &operation.blocks {
                let types = nested.arguments.iter().map(|value| self.types[value.0].clone()).collect::<Vec<_>>();
                let (region, nested_block, arguments) = build_single_block_region(module, &types);
                for (value, argument) in nested.arguments.iter().zip(arguments) {
                    values[value.0] = Some(argument);
                }
                self.emit(module, nested_block, nested, values);
                builder = builder.region(region);
            }

            let (id, results) = builder.build(module);
            append_op(module, target, id);
            for (value, result) in operation.results.iter().zip(results) {
                values[value.0] = Some(result);
            }
        }
    }
}

/// Returns the Tile IR element type that stores values of `data_type`, or [`None`] when cuTile arrays cannot hold them.
/// Signed and unsigned integers of one width share an element type.
pub(super) fn element_type(data_type: DataType) -> Option<ScalarType> {
    match data_type {
        DataType::Boolean => Some(ScalarType::I1),
        DataType::I8 => Some(ScalarType::I8),
        DataType::I16 => Some(ScalarType::I16),
        DataType::I32 => Some(ScalarType::I32),
        DataType::I64 => Some(ScalarType::I64),
        DataType::U8 => Some(ScalarType::I8),
        DataType::U16 => Some(ScalarType::I16),
        DataType::U32 => Some(ScalarType::I32),
        DataType::U64 => Some(ScalarType::I64),
        DataType::F8E4M3FN => Some(ScalarType::F8E4M3FN),
        DataType::F8E5M2 => Some(ScalarType::F8E5M2),
        DataType::BF16 => Some(ScalarType::BF16),
        DataType::F16 => Some(ScalarType::F16),
        DataType::F32 => Some(ScalarType::F32),
        DataType::F64 => Some(ScalarType::F64),
        _ => None,
    }
}

/// Returns the logical bit width of `element`, including types narrower than their storage byte.
pub(super) fn scalar_bits(element: ScalarType) -> usize {
    match element {
        ScalarType::I1 => 1,
        ScalarType::I4 | ScalarType::F4E2M1FN => 4,
        _ => element.byte_width() * 8,
    }
}

/// Returns the type of a tile with the given shape whose elements are scalars of type `element`.
pub(super) fn tile(shape: &[i64], element: ScalarType) -> Type {
    Type::Tile(TileType { shape: shape.to_vec(), element_type: TileElementType::Scalar(element) })
}

/// Returns the type of a scalar pointer to elements of type `element`.
pub(super) fn pointer(element: ScalarType) -> Type {
    let pointer = PointerType { pointee: element };
    Type::Tile(TileType { shape: vec![], element_type: TileElementType::Pointer(Box::new(pointer)) })
}

/// Validates `module` against the selected Tile IR version and `architecture` capabilities.
pub(super) fn validate_module(module: &Module, architecture: &str, version: BytecodeVersion) -> Result<(), Error> {
    TargetCapabilities::new(version, architecture)
        .validate_module(module)
        .map_err(|error| Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason: error.to_string() })
}

/// Encodes `module` for the Tile IR version used during validation.
pub(super) fn bytecode(module: &Module, version: BytecodeVersion) -> Result<Vec<u8>, Error> {
    write_bytecode_version(module, version).map_err(|error| invalid(&error.to_string()))
}

/// Returns the shape that two tiles of the shapes `left` and `right` broadcast to, which aligns their trailing axes and
/// requires extents along one axis to be equal unless one of them is one.
pub(super) fn common_shape(left: &[i64], right: &[i64]) -> Result<Vec<i64>, Error> {
    let rank = left.len().max(right.len());
    let mut shape = Vec::with_capacity(rank);
    for axis in 0..rank {
        let left = if axis + left.len() >= rank { left[axis + left.len() - rank] } else { 1 };
        let right = if axis + right.len() >= rank { right[axis + right.len() - rank] } else { 1 };
        if left != right && left != 1 && right != 1 {
            return Err(invalid("elementwise operations require operands of broadcastable shapes"));
        }
        shape.push(if left == 1 { right } else { left });
    }

    Ok(shape)
}

/// Maximum physical elements permitted in one Tile IR tile (i.e., `2^24`).
const MAXIMUM_TILE_ELEMENTS: i64 = 16_777_216;

/// One recorded Tile IR operation.
#[derive(Clone)]
struct Operation {
    /// Identifier that is unique in the function.
    id: usize,

    /// Tile IR operation code.
    opcode: Opcode,

    /// Operand values.
    operands: Vec<Value>,

    /// Result values.
    results: Vec<Value>,

    /// Named attributes.
    attributes: Vec<(&'static str, Attribute)>,

    /// Nested blocks of a loop, a condition, a reduction, or a scan.
    blocks: Vec<Block>,
}

impl Operation {
    /// Writes must survive dead code elimination and order later memory operations, even inside a loop or branch.
    fn writes_memory(&self) -> bool {
        matches!(
            self.opcode,
            Opcode::StoreViewTko
                | Opcode::MultimemStoreViewTko
                | Opcode::StorePtrTko
                | Opcode::AtomicRMW
                | Opcode::AtomicRedViewTko
        )
    }

    /// An acquire orders subsequent reads, including those reached through a loop or condition.
    fn is_acquire(&self) -> bool {
        self.attributes
            .contains(&("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Acquire as i64)))
    }

    /// A release publishes a flag to another device and keeps the lowering of its store.
    fn is_release(&self) -> bool {
        self.attributes
            .contains(&("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Release as i64)))
    }
}

/// Loop that encloses the operations that [`Dependencies::visit`] walks.
#[derive(Copy, Clone)]
struct EnclosingLoop<'o> {
    /// Carried arguments of the loop body.
    carried: &'o [Value],

    /// Results of the loop.
    results: &'o [Value],

    /// Node of the loop.
    node: usize,
}

/// Uses of values that decide how the threads of a block share the elements of a tile. Each value is the node of a
/// [`Dependencies`] graph.
#[derive(Default)]
struct LayoutUses {
    /// Tiles with more than one element that loads return.
    loads: Vec<usize>,

    /// Operands whose elements an operation moves to other positions.
    rearranged: Vec<usize>,

    /// Results whose elements follow a layout of their own, which are broadcasts of more than one element and scans.
    distributed: Vec<usize>,

    /// Results of matrix products with their two factors.
    products: Vec<(usize, Vec<usize>)>,

    /// Results that do not keep the elements of all operands in place, with the operand that they do keep, if any.
    in_place: Vec<(usize, Option<usize>)>,
}

/// Dependency graph of the values of a function. Its nodes are the values of a function followed by one node for every
/// loop, condition, reduction, and scan.
struct Dependencies {
    /// Nodes that each node depends on.
    edges: Vec<Vec<usize>>,

    /// Node of every loop, condition, reduction, and scan, by operation identifier.
    controls: HashMap<usize, usize>,

    /// Nodes that stores and atomics depend on directly.
    used: Vec<usize>,
}

impl Dependencies {
    /// Starts a graph with one node for each of `values` values.
    fn new(values: usize) -> Self {
        Self { edges: vec![Vec::new(); values], controls: HashMap::new(), used: vec![] }
    }

    /// Adds the dependencies of the operations of `block`, which the loop `enclosing` and the operation with the node
    /// `control` enclose, and whose yielded values become `yielded`.
    fn visit(
        &mut self,
        block: &Block,
        enclosing: Option<EnclosingLoop<'_>>,
        yielded: Option<&[Value]>,
        control: Option<usize>,
    ) {
        for operation in &block.operations {
            let node = self.edges.len();
            match operation.opcode {
                Opcode::For => {
                    self.edges
                        .push(control.into_iter().chain(operation.operands[..3].iter().map(|value| value.0)).collect());
                    self.controls.insert(operation.id, node);

                    let carried = &operation.blocks[0].arguments[1..];
                    for ((initial, argument), result) in
                        operation.operands[3..].iter().zip(carried).zip(&operation.results)
                    {
                        self.edges[argument.0] = vec![initial.0, node];

                        // A loop with no iterations returns its initial values.
                        self.edges[result.0] = vec![node, initial.0];
                    }

                    let enclosing = EnclosingLoop { carried, results: &operation.results, node };
                    self.visit(&operation.blocks[0], Some(enclosing), None, Some(node));
                }
                Opcode::Continue => {
                    // A live loop depends on every continuation, including those inside nested conditions.
                    let enclosing = enclosing.unwrap();
                    self.edges[enclosing.node].extend(control);
                    for ((argument, result), next) in
                        enclosing.carried.iter().zip(enclosing.results).zip(&operation.operands)
                    {
                        self.edges[argument.0].push(next.0);
                        self.edges[result.0].push(next.0);
                    }
                }
                Opcode::If => {
                    self.edges.push(control.into_iter().chain([operation.operands[0].0]).collect());
                    self.controls.insert(operation.id, node);
                    for result in &operation.results {
                        self.edges[result.0] = vec![node];
                    }

                    for branch in &operation.blocks {
                        self.visit(branch, enclosing, Some(&operation.results), Some(node));
                    }
                }
                Opcode::Reduce | Opcode::Scan => {
                    self.edges.push(control.into_iter().collect());
                    self.controls.insert(operation.id, node);
                    let (input, result) = (operation.operands[0].0, operation.results[0].0);
                    for argument in &operation.blocks[0].arguments {
                        self.edges[argument.0] = vec![input, result];
                    }

                    self.edges[result] = vec![node, input];
                    self.edges[result].extend(operation.blocks[0].arguments.iter().map(|argument| argument.0));
                    self.visit(&operation.blocks[0], None, Some(&operation.results), Some(node));
                }
                Opcode::Yield => {
                    for (result, value) in yielded.unwrap().iter().zip(&operation.operands) {
                        self.edges[result.0].push(value.0);
                    }
                }
                _ => {
                    let dependencies =
                        operation.operands.iter().map(|value| value.0).chain(control).collect::<Vec<_>>();

                    if operation.writes_memory() {
                        self.used.extend(&dependencies);
                    }
                    for result in &operation.results {
                        self.edges[result.0] = dependencies.clone();
                    }
                }
            }
        }
    }

    /// Returns the graph in which every node depends on the nodes that depend on it here.
    fn reversed(&self) -> Self {
        let mut reversed = Self::new(self.edges.len());
        for (node, dependencies) in self.edges.iter().enumerate() {
            for &dependency in dependencies {
                reversed.edges[dependency].push(node);
            }
        }
        reversed
    }

    /// Returns the graph of the nodes that `keep` selects in which every dependency holds in both directions.
    fn undirected(&self, keep: impl Fn(usize) -> bool) -> Self {
        let mut undirected = Self::new(self.edges.len());
        for (node, dependencies) in self.edges.iter().enumerate().filter(|&(node, _)| keep(node)) {
            for &dependency in dependencies.iter().filter(|&&dependency| keep(dependency)) {
                undirected.edges[node].push(dependency);
                undirected.edges[dependency].push(node);
            }
        }
        undirected
    }

    /// Returns for every node whether one of the nodes in `pending` is or depends on it.
    fn reach(&self, mut pending: Vec<usize>) -> Vec<bool> {
        let mut reached = vec![false; self.edges.len()];
        while let Some(node) = pending.pop() {
            if !std::mem::replace(&mut reached[node], true) {
                pending.extend(self.edges[node].iter().copied().filter(|&dependency| !reached[dependency]));
            }
        }
        reached
    }
}

/// Memory access of an operation or of the operations nested in it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Access {
    /// No access.
    None,

    /// Loads only.
    Load,

    /// At least one store, atomic update or acquire that orders later loads.
    Store,
}

/// Tokens that order the next memory operation.
#[derive(Copy, Clone)]
struct Tokens {
    /// Token that is ready once every memory operation so far has completed.
    last_operation: Value,

    /// Token that is ready once every store, atomic update and acquire so far has completed.
    last_store: Value,
}

/// Whether the operations of a block can move, judged by their kinds alone.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Mobility {
    /// The block holds a memory operation or side effect, so neither it nor any block around it can move.
    Immovable,

    /// The block holds a continuation, so it can only move together with its loop.
    WithLoop,

    /// The block can move.
    Movable,
}

/// Rebuilt block state for one enclosing region during loop-invariant code motion.
struct HoistFrame {
    /// Rebuilt operations retained or hoisted into this block.
    operations: Vec<Operation>,

    /// Whether this block is the body of a `For` loop.
    loop_body: bool,

    /// Smallest outer definition depth referenced by operations retained or placed in this block.
    minimum_depth: usize,
}

/// Returns an attribute holding the number of operands in each operand group of an operation.
fn operand_segments(sizes: &[usize]) -> Attribute {
    Attribute::Array(sizes.iter().map(|&size| Attribute::i32(size as i64)).collect())
}

/// The peer launcher orders all accesses to multicast storage across launches. Each partition has complete tiles.
fn multicast_attributes(rank: usize) -> Vec<(&'static str, Attribute)> {
    vec![
        ("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Relaxed as i64)),
        ("memory_scope", Attribute::i32(MemoryScope::System as i64)),
        ("inbounds", Attribute::dense_bool_array(std::iter::repeat_n(true, rank))),
    ]
}

/// Validates that `shape` consists of positive powers of two whose product fits within [`MAXIMUM_TILE_ELEMENTS`].
fn validate_tile_shape(shape: &[i64]) -> Result<usize, Error> {
    let mut count = 1i64;
    for &extent in shape {
        if extent <= 0 || !(extent as u64).is_power_of_two() {
            return Err(invalid("tile dimensions must be positive powers of two"));
        }
        count = count
            .checked_mul(extent)
            .filter(|&total| total <= MAXIMUM_TILE_ELEMENTS)
            .ok_or_else(|| invalid("tile exceeds 16777216 elements"))?;
    }
    Ok(count as usize)
}

/// Encodes `signedness` as the integer attribute expected by Tile IR operations.
fn signedness_attribute(signedness: Signedness) -> Attribute {
    Attribute::i32(signedness as i64)
}

/// Returns whether `element` supports general Tile IR floating-point arithmetic (i.e., `f16`, `bf16`, `f32`, or `f64`).
fn is_arithmetic_float(element: ScalarType) -> bool {
    matches!(element, ScalarType::F16 | ScalarType::BF16 | ScalarType::F32 | ScalarType::F64)
}

/// Returns whether `element` is a supported floating-point scalar type, including `FP8` and `tf32` storage and
/// conversion types.
fn is_float(element: ScalarType) -> bool {
    matches!(
        element,
        ScalarType::F8E4M3FN
            | ScalarType::F8E5M2
            | ScalarType::F16
            | ScalarType::BF16
            | ScalarType::TF32
            | ScalarType::F32
            | ScalarType::F64,
    )
}

/// Returns the error for a module that violates a Tile IR invariant, which only a defect of the lowering can cause.
fn invalid(message: &str) -> Error {
    Error::Invalid { message: format!("malformed Tile IR: {message}") }
}

/// Returns the number of elements of a tile and zero for every other type.
fn elements(r#type: &Type) -> i64 {
    match r#type {
        Type::Tile(tile) => tile.shape.iter().product(),
        _ => 0,
    }
}

/// Replaces every operand in `block` and its nested blocks that is a key of `replacements` with its value.
fn replace_operands(block: &mut Block, replacements: &HashMap<Value, Value>) {
    for operation in &mut block.operations {
        for operand in &mut operation.operands {
            if let Some(&replacement) = replacements.get(operand) {
                *operand = replacement;
            }
        }

        for nested in &mut operation.blocks {
            replace_operands(nested, replacements);
        }
    }
}

/// Removes the unused operations of `block` given the used nodes of the dependency graph. `carried` and `yielded` state
/// which operands the continuations and the yields of the block keep.
fn prune(block: &mut Block, used: &[bool], controls: &HashMap<usize, usize>, carried: &[bool], yielded: &[bool]) {
    let keep = |values: &mut Vec<Value>, mask: &[bool], offset: usize| {
        let mut index = 0;
        values.retain(|_| {
            index += 1;
            index <= offset || mask.get(index - 1 - offset).copied().unwrap_or(true)
        });
    };

    let mut operations = Vec::with_capacity(block.operations.len());
    for mut operation in std::mem::take(&mut block.operations) {
        match operation.opcode {
            Opcode::For => {
                if !used[controls[&operation.id]] {
                    continue;
                }
                let mask = operation.blocks[0].arguments[1..]
                    .iter()
                    .zip(&operation.results)
                    .map(|(argument, result)| used[argument.0] || used[result.0])
                    .collect::<Vec<_>>();

                keep(&mut operation.operands, &mask, 3);
                keep(&mut operation.results, &mask, 0);
                keep(&mut operation.blocks[0].arguments, &mask, 1);
                prune(&mut operation.blocks[0], used, controls, &mask, &[]);
            }
            Opcode::If => {
                if !used[controls[&operation.id]] {
                    continue;
                }
                let mask = operation.results.iter().map(|result| used[result.0]).collect::<Vec<_>>();
                keep(&mut operation.results, &mask, 0);
                for branch in &mut operation.blocks {
                    prune(branch, used, controls, carried, &mask);
                }
            }
            Opcode::Reduce | Opcode::Scan => {
                if !used[controls[&operation.id]] || !used[operation.results[0].0] {
                    continue;
                }
                prune(&mut operation.blocks[0], used, controls, &[], &[true]);
            }
            Opcode::Continue => keep(&mut operation.operands, carried, 0),
            Opcode::Yield => keep(&mut operation.operands, yielded, 0),
            _ if operation.writes_memory() => {}
            _ => {
                if !operation.results.iter().any(|result| used[result.0]) {
                    continue;
                }
            }
        }
        operations.push(operation);
    }

    block.operations = operations;
}

/// Adds the TMA hint to the ordinary partition stores of `block` if `disabled` holds or if `loaded` contains their
/// parameter. `loaded` starts with the parameters that the operations after `block` load and ends with those that
/// `block` loads as well. `parameters` maps derived pointers and views to their parameters.
fn restrict_tma_stores(
    block: &mut Block,
    disabled: bool,
    parameters: &HashMap<Value, Value>,
    loaded: &mut HashSet<Value>,
) {
    let parameter = |address: Value| parameters.get(&address).copied().unwrap_or(address);
    for operation in block.operations.iter_mut().rev() {
        match operation.opcode {
            Opcode::LoadViewTko | Opcode::LoadPtrTko => {
                loaded.insert(parameter(operation.operands[0]));
            }
            Opcode::StoreViewTko
                if !operation.is_release() && (disabled || loaded.contains(&parameter(operation.operands[1]))) =>
            {
                let hints = vec![("allow_tma".into(), Attribute::Bool(false))];
                operation.attributes.push((
                    "optimization_hints",
                    Attribute::OptimizationHints(OptimizationHints { entries: vec![("default".into(), hints)] }),
                ));
            }
            _ => {
                // The next iteration of a loop runs after every store of the current one.
                if operation.opcode == Opcode::For {
                    collect_loads(&operation.blocks[0], &parameter, loaded);
                }

                // Only one branch of a condition runs, so its stores never precede the loads of the other branch.
                let after = loaded.clone();
                for nested in &mut operation.blocks {
                    let mut inner = after.clone();
                    restrict_tma_stores(nested, disabled, parameters, &mut inner);
                    loaded.extend(inner);
                }
            }
        }
    }
}

/// Adds the parameters that the operations of `block` load to `loaded`, including those of nested blocks.
fn collect_loads(block: &Block, parameter: &impl Fn(Value) -> Value, loaded: &mut HashSet<Value>) {
    for operation in &block.operations {
        if matches!(operation.opcode, Opcode::LoadViewTko | Opcode::LoadPtrTko) {
            loaded.insert(parameter(operation.operands[0]));
        }

        for nested in &operation.blocks {
            collect_loads(nested, parameter, loaded);
        }
    }
}

/// Returns the memory access of the operations of `block`, including the nested ones.
fn access(block: &Block) -> Access {
    block
        .operations
        .iter()
        .map(|operation| match operation.opcode {
            Opcode::LoadViewTko if operation.is_acquire() => Access::Store,
            Opcode::LoadViewTko | Opcode::MultimemLoadReduceViewTko | Opcode::LoadPtrTko => Access::Load,
            _ if operation.writes_memory() => Access::Store,
            _ => operation.blocks.iter().map(access).max().unwrap_or(Access::None),
        })
        .max()
        .unwrap_or(Access::None)
}

/// Records the factors of each elementwise product and counts all uses, including captures in nested blocks.
fn collect_products(block: &Block, products: &mut HashMap<Value, [Value; 2]>, uses: &mut [usize]) {
    for operation in &block.operations {
        if operation.opcode == Opcode::MulF {
            products.insert(operation.results[0], [operation.operands[0], operation.operands[1]]);
        }

        for operand in &operation.operands {
            uses[operand.0] += 1;
        }

        for nested in &operation.blocks {
            collect_products(nested, products, uses);
        }
    }
}

/// Returns whether `opcode` is a side-effect-free value operation eligible for loop-invariant code motion. New
/// operations stay in their loops until they are known to be safe to execute even when the loop has no iterations.
fn is_pure_hoistable_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::AbsF
            | Opcode::AbsI
            | Opcode::AddF
            | Opcode::AddI
            | Opcode::AndI
            | Opcode::Atan2
            | Opcode::Bitcast
            | Opcode::Broadcast
            | Opcode::Cat
            | Opcode::Ceil
            | Opcode::CmpF
            | Opcode::CmpI
            | Opcode::Constant
            | Opcode::Cos
            | Opcode::DivF
            | Opcode::DivI
            | Opcode::Exp
            | Opcode::ExtI
            | Opcode::Extract
            | Opcode::Floor
            | Opcode::Fma
            | Opcode::FToF
            | Opcode::FToI
            | Opcode::GetTileBlockId
            | Opcode::Iota
            | Opcode::IToF
            | Opcode::Log
            | Opcode::MakePartitionView
            | Opcode::MakeTensorView
            | Opcode::MaxF
            | Opcode::MaxI
            | Opcode::MinF
            | Opcode::MinI
            | Opcode::MmaF
            | Opcode::MulF
            | Opcode::MulI
            | Opcode::NegF
            | Opcode::NegI
            | Opcode::Offset
            | Opcode::OrI
            | Opcode::Permute
            | Opcode::Pow
            | Opcode::RemF
            | Opcode::RemI
            | Opcode::Reshape
            | Opcode::Rsqrt
            | Opcode::Select
            | Opcode::ShLI
            | Opcode::ShRI
            | Opcode::Sin
            | Opcode::Sqrt
            | Opcode::SubF
            | Opcode::SubI
            | Opcode::Tan
            | Opcode::TanH
            | Opcode::TruncI
            | Opcode::XOrI,
    )
}

/// Rebuilds `block`, moving pure operations that can leave their loops into the blocks of `stack`, which holds the
/// rebuilt operations of the enclosing blocks, whether each is a loop body, and its minimum outer dependency depth.
/// `depths` holds the nesting depth of the block that defines each value. Returns the mobility of the block and the
/// smallest depth that its operations could move to.
fn hoist(
    block: &mut Block,
    stack: &mut Vec<HoistFrame>,
    depths: &mut HashMap<Value, usize>,
    loop_body: bool,
) -> (Mobility, usize) {
    let depth = stack.len();
    stack.push(HoistFrame { operations: Vec::new(), loop_body, minimum_depth: 0 });
    let mut mobility = Mobility::Movable;

    for mut operation in std::mem::take(&mut block.operations) {
        // Only operations in loop bodies can move outside their enclosing region.
        let mut stays = !loop_body;
        let mut outside_depth = 0;
        let mut depend = |dependency: usize, stays: &mut bool| {
            if dependency >= depth {
                *stays = true;
            } else {
                outside_depth = outside_depth.max(dependency);
            }
        };

        match operation.opcode {
            Opcode::For | Opcode::Reduce | Opcode::Scan => {
                for argument in &operation.blocks[0].arguments {
                    depths.insert(*argument, depth + 1);
                }
                let (body_mobility, body_depth) =
                    hoist(&mut operation.blocks[0], stack, depths, operation.opcode == Opcode::For);
                if body_mobility == Mobility::Immovable {
                    mobility = Mobility::Immovable;
                    stays = true;
                }
                for input in &operation.operands {
                    depend(depths[input], &mut stays);
                }
                depend(body_depth, &mut stays);
            }
            Opcode::If => {
                depend(depths[&operation.operands[0]], &mut stays);
                for branch in &mut operation.blocks {
                    let (branch_mobility, branch_depth) = hoist(branch, stack, depths, false);
                    depend(branch_depth, &mut stays);
                    if branch_mobility != Mobility::Movable {
                        mobility = mobility.min(branch_mobility);
                        stays = true;
                    }
                }
            }
            Opcode::Continue | Opcode::Break | Opcode::Return => {
                mobility = mobility.min(Mobility::WithLoop);
                stays = true;
                for value in &operation.operands {
                    depend(depths[value], &mut stays);
                }
            }
            Opcode::Yield => {
                stays = true;
                for value in &operation.operands {
                    depend(depths[value], &mut stays);
                }
            }
            opcode if is_pure_hoistable_opcode(opcode) => {
                for value in &operation.operands {
                    depend(depths[value], &mut stays);
                }
            }
            _ => {
                mobility = Mobility::Immovable;
                stays = true;
                for value in &operation.operands {
                    depend(depths[value], &mut stays);
                }
            }
        }

        let mut target = depth;
        if !stays {
            while target > outside_depth && stack[target].loop_body {
                target -= 1;
            }
        }

        stack[target].minimum_depth = stack[target].minimum_depth.max(outside_depth);
        for result in &operation.results {
            depths.insert(*result, target);
        }
        stack[target].operations.push(operation);
    }

    let frame = stack.pop().unwrap();
    block.operations = frame.operations;
    (mobility, frame.minimum_depth)
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use super::*;

    /// Returns the operations of the entry function of `module`, without its signature and its `return`.
    fn body(module: &Module) -> String {
        let text = module.to_mlir_text();
        let lines = text.lines().collect::<Vec<_>>();
        let mut body = String::new();
        for line in &lines[2..lines.len() - 3] {
            body.push_str(&line[4..]);
            body.push('\n');
        }
        body
    }

    /// Returns the operations of `function` as they were appended, without applying any pass, after validating the
    /// module against `sm_121`.
    fn appended(mut function: Function) -> String {
        let entry = function.blocks.pop().unwrap();
        let module = function.module(&entry, "kernel", None, None).unwrap();
        validate_module(&module, "sm_121", BytecodeVersion::V13_3).unwrap();
        body(&module)
    }

    /// Applies all frontend passes to `function` and exports its entry function as `"kernel"`.
    fn finish(function: Function) -> Result<Module, Error> {
        function.finish_with_hints("kernel", None, None)
    }

    /// Returns the operations of `function` after its passes and target capability validation.
    fn finished(function: Function) -> String {
        let module = finish(function).unwrap();
        validate_module(&module, "sm_121", BytecodeVersion::V13_3).unwrap();
        body(&module)
    }

    /// Returns whether each partition store of `function` in program order must not use TMA after all passes.
    fn restricted_stores(function: Function) -> Vec<bool> {
        let text = finished(function);
        let stores = text.lines().filter(|line| line.contains("store_view_tko"));
        stores.map(|line| line.contains("allow_tma = false")).collect()
    }

    /// Loads a 4x4 tile through element pointers and stores the result of `update` to another parameter. Returns
    /// whether the load keeps its pointers after all passes although the function also has a view of the same window.
    fn keeps_pointers(update: impl FnOnce(&mut Function, Value) -> Value) -> bool {
        let (mut function, arguments) = pointers();
        let offsets = function.iota(16, ScalarType::I64).unwrap();
        let elements = function.reshape(offsets, &[4, 4]).unwrap();
        let elements = function.offset(arguments[0], elements).unwrap();
        let mask = function.full(&[4, 4], ScalarType::I1, 1).unwrap();
        let padding = function.scalar(ScalarType::F32, 0).unwrap();
        let loaded = function.load_pointers(elements, mask, padding).unwrap();

        let extent = function.scalar(ScalarType::I32, 4).unwrap();
        let window = function.tensor_view(arguments[0], &[extent, extent], &[4, 1]).unwrap();
        let window = function.partition_view(window, &[4, 4], None).unwrap();
        let index = function.scalar(ScalarType::I32, 0).unwrap();
        let view = function.load(window, &[index, index]).unwrap();
        function.add_window_view(loaded, view).unwrap();

        let updated = update(&mut function, loaded);
        let shape = function.shape(updated).unwrap().to_vec();
        let offsets = function.iota(shape.iter().product(), ScalarType::I64).unwrap();
        let elements = function.reshape(offsets, &shape).unwrap();
        let elements = function.offset(arguments[1], elements).unwrap();
        let mask = function.full(&shape, ScalarType::I1, 1).unwrap();
        function.store_pointers(elements, updated, mask).unwrap();

        // The passes keep exactly one of the two loads.
        let text = finished(function);
        let keeps = text.contains(" = load_ptr_tko ");
        assert_ne!(keeps, text.contains(" = load_view_tko "));
        keeps
    }

    /// Returns the diagnostic for malformed Tile IR, failing the test for any other outcome.
    fn failure<T>(result: Result<T, Error>) -> String {
        match result {
            Err(Error::Invalid { message }) => message,
            _ => panic!("expected malformed Tile IR"),
        }
    }

    /// Returns a function over two `f32` pointers followed by one `i32` scalar, together with its arguments.
    fn pointers() -> (Function, Vec<Value>) {
        Function::new(vec![pointer(ScalarType::F32), pointer(ScalarType::F32), tile(&[], ScalarType::I32)])
    }

    /// Returns a function with two rank-1 `f32` partition views of tile shape `(4)`, a runtime grid index and an
    /// additional `i32` parameter. The pass tests can load or store a tile without repeating pointer arithmetic.
    fn views() -> (Function, Value, Value, Value, Value) {
        let view_type = Type::PartitionView(PartitionViewType {
            tile_shape: vec![4],
            tensor_view: TensorViewType { element_type: ScalarType::F32, shape: vec![DYNAMIC], strides: vec![1] },
            dim_map: vec![0],
            padding_value: None,
        });
        let (function, arguments) =
            Function::new(vec![view_type.clone(), view_type, tile(&[], ScalarType::I32), tile(&[], ScalarType::I32)]);
        (function, arguments[0], arguments[1], arguments[2], arguments[3])
    }

    #[test]
    fn test_function_new() {
        let (function, arguments) = Function::new(vec![pointer(ScalarType::F32), tile(&[], ScalarType::I32)]);
        assert_eq!(arguments, vec![Value(0), Value(1)]);
        assert_eq!(function.r#type(arguments[1]), &tile(&[], ScalarType::I32));
        let module = finish(function).unwrap();
        validate_module(&module, "sm_121", BytecodeVersion::V13_3).unwrap();
        assert_eq!(
            module.to_mlir_text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @kernel(%0: tile<ptr<f32>>, %1: tile<i32>) {
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_function_type() {
        let (function, arguments) = Function::new(vec![pointer(ScalarType::F32), tile(&[2, 4], ScalarType::I32)]);
        assert_eq!(function.r#type(arguments[0]), &pointer(ScalarType::F32));
        assert_eq!(function.r#type(arguments[1]), &tile(&[2, 4], ScalarType::I32));
    }

    #[test]
    fn test_function_shape() {
        let (mut function, arguments) = Function::new(vec![pointer(ScalarType::F32), tile(&[2, 4], ScalarType::F32)]);
        let view = function.tensor_view(arguments[0], &[], &[]).unwrap();
        assert_eq!(function.shape(arguments[1]).unwrap(), &[2, 4]);
        assert_eq!(failure(function.shape(view)), "malformed Tile IR: expected a tile");
    }

    #[test]
    fn test_function_assume_divisible_by() {
        let (mut function, arguments) =
            Function::new(vec![tile(&[], ScalarType::I32), pointer(ScalarType::F32), tile(&[4], ScalarType::F32)]);
        let assumed = function.assume_divisible_by(arguments[0], 8).unwrap();
        assert_eq!(function.r#type(assumed), &tile(&[], ScalarType::I32));
        let assumed_pointer = function.assume_divisible_by(arguments[1], 16).unwrap();
        assert_eq!(function.r#type(assumed_pointer), &pointer(ScalarType::F32));

        assert_eq!(
            failure(function.assume_divisible_by(arguments[2], 8)),
            "malformed Tile IR: divisibility assumptions require an integer or pointer tile",
        );
        for divisor in [0, 3, 1 << 63] {
            assert_eq!(
                failure(function.assume_divisible_by(arguments[0], divisor)),
                "malformed Tile IR: divisibility assumptions require a power-of-two divisor at most `2^62`",
            );
        }

        assert_eq!(
            appended(function),
            indoc! {"
                %3 = assume div_by<8>, %0 : tile<i32>
                %4 = assume div_by<16>, %1 : tile<ptr<f32>>
            "},
        );
    }

    #[test]
    fn test_function_assume_non_negative() {
        let (mut function, arguments) =
            Function::new(vec![tile(&[], ScalarType::I32), pointer(ScalarType::F32), tile(&[4], ScalarType::F32)]);
        let assumed = function.assume_non_negative(arguments[0]).unwrap();
        assert_eq!(function.r#type(assumed), &tile(&[], ScalarType::I32));

        for operand in [arguments[1], arguments[2]] {
            assert_eq!(
                failure(function.assume_non_negative(operand)),
                "malformed Tile IR: bound assumptions require an integer tile",
            );
        }

        assert_eq!(
            appended(function),
            indoc! {"
                %3 = assume bounded<0, ?>, %0 : tile<i32>
            "},
        );
    }

    #[test]
    fn test_function_tensor_view() {
        let (mut function, arguments) = Function::new(vec![
            pointer(ScalarType::F32),
            tile(&[], ScalarType::I32),
            tile(&[], ScalarType::I32),
            tile(&[4], ScalarType::F32),
            Type::Tile(TileType {
                shape: vec![4],
                element_type: TileElementType::Pointer(Box::new(PointerType { pointee: ScalarType::F32 })),
            }),
            tile(&[], ScalarType::I64),
            tile(&[4], ScalarType::I32),
            tile(&[], ScalarType::F32),
        ]);
        function.tensor_view(arguments[0], &arguments[1..3], &[8, 1]).unwrap();

        assert_eq!(
            failure(function.tensor_view(arguments[3], &arguments[1..3], &[8, 1])),
            "malformed Tile IR: expected a tile of pointers",
        );
        assert_eq!(
            failure(function.tensor_view(arguments[4], &arguments[1..3], &[8, 1])),
            "malformed Tile IR: tensor views require a scalar pointer",
        );
        assert_eq!(
            failure(function.tensor_view(arguments[0], &arguments[1..3], &[1])),
            "malformed Tile IR: tensor views require one stride per extent",
        );

        for extents in [&[arguments[1], arguments[5]][..], &[arguments[6], arguments[1]], &[arguments[7], arguments[1]]]
        {
            assert_eq!(
                failure(function.tensor_view(arguments[0], extents, &[8, 1])),
                "malformed Tile IR: tensor views require scalar integer extents of one element type",
            );
        }

        for stride in [0, -1] {
            assert_eq!(
                failure(function.tensor_view(arguments[0], &arguments[1..3], &[8, stride])),
                "malformed Tile IR: tensor views require positive strides",
            );
        }

        assert_eq!(
            appended(function),
            indoc! {"
                %8 = make_tensor_view %0, shape = [%1, %2], strides = [8, 1] : \
                    tile<i32> -> tensor_view<?x?xf32, strides=[8,1]>
            "},
        );
    }

    #[test]
    fn test_function_partition_view() {
        let (mut function, arguments) = pointers();
        let view = function.tensor_view(arguments[0], &arguments[2..], &[1]).unwrap();
        let scalar_view = function.tensor_view(arguments[0], &[], &[]).unwrap();
        function.partition_view(view, &[4], None).unwrap();
        function.partition_view(view, &[2], Some(PaddingValue::Zero)).unwrap();

        assert_eq!(
            failure(function.partition_view(arguments[0], &[4], None)),
            "malformed Tile IR: partition views require a tensor view",
        );
        assert_eq!(
            failure(function.partition_view(scalar_view, &[], None)),
            "malformed Tile IR: partition views require one tile extent per array axis",
        );
        assert_eq!(
            failure(function.partition_view(view, &[3], None)),
            "malformed Tile IR: tile dimensions must be positive powers of two",
        );
        assert_eq!(
            failure(function.partition_view(view, &[4, 4], None)),
            "malformed Tile IR: partition views require one tile extent per array axis",
        );

        assert_eq!(
            appended(function),
            indoc! {"
                %3 = make_tensor_view %0, shape = [%2], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                %4 = make_tensor_view %0, shape = [], strides = [] : tensor_view<xf32, strides=[]>
                %5 = make_partition_view %3 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                %6 = make_partition_view %3 : \
                    partition_view<tile=(2), padding_value = zero, tensor_view<?xf32, strides=[1]>>
            "},
        );

        let (mut integer_function, integer_arguments) =
            Function::new(vec![pointer(ScalarType::I32), tile(&[], ScalarType::I32)]);
        let integer_view = integer_function.tensor_view(integer_arguments[0], &integer_arguments[1..], &[1]).unwrap();
        assert_eq!(
            failure(integer_function.partition_view(integer_view, &[4], Some(PaddingValue::NegZero))),
            "malformed Tile IR: non-zero partition view padding requires a floating-point element type",
        );
    }

    #[test]
    fn test_function_load() {
        let (mut function, arguments) = pointers();
        let view = function.tensor_view(arguments[0], &arguments[2..], &[1]).unwrap();
        let partition = function.partition_view(view, &[4], None).unwrap();
        let index = function.scalar(ScalarType::I32, 0).unwrap();
        let loaded = function.load(partition, &[index]).unwrap();
        assert_eq!(function.r#type(loaded), &tile(&[4], ScalarType::F32));
        function.store(partition, &[index], loaded).unwrap();

        let view_2d = function.tensor_view(arguments[0], &[arguments[2], arguments[2]], &[4, 1]).unwrap();
        let partition_2d = function.partition_view(view_2d, &[1, 4], None).unwrap();
        let wide_index = function.scalar(ScalarType::I64, 0).unwrap();
        let float_index = function.scalar(ScalarType::F32, 0).unwrap();
        let vector_index = function.full(&[4], ScalarType::I32, 0).unwrap();

        assert_eq!(
            failure(function.load(view, &[index])),
            "malformed Tile IR: loads and stores require a partition view",
        );
        assert_eq!(
            failure(function.load(partition, &[index, index])),
            "malformed Tile IR: loads and stores require one grid index per array axis",
        );

        for (target_partition, indices) in
            [(partition, &[float_index][..]), (partition, &[vector_index]), (partition_2d, &[index, wide_index])]
        {
            assert_eq!(
                failure(function.load(target_partition, indices)),
                "malformed Tile IR: loads and stores require scalar integer grid indices of one element type",
            );
        }

        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = make_tensor_view %0, shape = [%2], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                %5 = make_partition_view %4 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                %6 = constant <i32: 0> : tile<i32>
                %7, %8 = load_view_tko weak %5[%6] token = %3 : \
                    partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<4xf32>, token
                %9 = join_tokens %3, %8 : token
                %10 = store_view_tko weak %7, %5[%6] token = %9 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_store() {
        let (mut function, arguments) = pointers();
        let view = function.tensor_view(arguments[0], &arguments[2..], &[1]).unwrap();
        let partition = function.partition_view(view, &[4], None).unwrap();
        let index = function.scalar(ScalarType::I32, 0).unwrap();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        function.store(partition, &[index], value).unwrap();

        let view_2d = function.tensor_view(arguments[0], &[arguments[2], arguments[2]], &[4, 1]).unwrap();
        let partition_2d = function.partition_view(view_2d, &[1, 4], None).unwrap();
        let value_2d = function.full(&[1, 4], ScalarType::F32, 0).unwrap();
        let wide_index = function.scalar(ScalarType::I64, 0).unwrap();
        let float_index = function.scalar(ScalarType::F32, 0).unwrap();
        let vector_index = function.full(&[4], ScalarType::I32, 0).unwrap();

        assert_eq!(
            failure(function.store(partition, &[index], index)),
            "malformed Tile IR: stores require a tile of the partition view",
        );
        assert_eq!(
            failure(function.store(view, &[index], value)),
            "malformed Tile IR: loads and stores require a partition view",
        );
        assert_eq!(
            failure(function.store(partition, &[index, index], value)),
            "malformed Tile IR: loads and stores require one grid index per array axis",
        );

        for (target_partition, indices, stored) in [
            (partition, &[float_index][..], value),
            (partition, &[vector_index], value),
            (partition_2d, &[index, wide_index], value_2d),
        ] {
            assert_eq!(
                failure(function.store(target_partition, indices, stored)),
                "malformed Tile IR: loads and stores require scalar integer grid indices of one element type",
            );
        }

        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = make_tensor_view %0, shape = [%2], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                %5 = make_partition_view %4 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                %6 = constant <i32: 0> : tile<i32>
                %7 = constant <f32: 0.0> : tile<4xf32>
                %8 = store_view_tko weak %7, %5[%6] token = %3 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_scalar() {
        let (mut function, _) = Function::new(vec![]);
        function.scalar(ScalarType::I1, 1).unwrap();
        function.scalar(ScalarType::I1, 0).unwrap();
        function.scalar(ScalarType::I8, 0xff).unwrap();
        function.scalar(ScalarType::I16, 0x1234).unwrap();
        function.scalar(ScalarType::I32, -2i64 as u64).unwrap();
        function.scalar(ScalarType::I64, 4_000_000_003).unwrap();
        function.scalar(ScalarType::F16, 0x3c00).unwrap();
        function.scalar(ScalarType::BF16, 0x3f80).unwrap();
        function.scalar(ScalarType::F32, f32::NEG_INFINITY.to_bits() as u64).unwrap();
        function.scalar(ScalarType::F64, 2.5f64.to_bits()).unwrap();

        assert_eq!(
            failure(function.scalar(ScalarType::I4, 0)),
            "malformed Tile IR: constants require an integer or floating-point element type",
        );

        assert_eq!(
            appended(function),
            indoc! {"
                %0 = constant <i1: 1> : tile<i1>
                %1 = constant <i1: 0> : tile<i1>
                %2 = constant <i8: -1> : tile<i8>
                %3 = constant <i16: 4660> : tile<i16>
                %4 = constant <i32: -2> : tile<i32>
                %5 = constant <i64: 4000000003> : tile<i64>
                %6 = constant <f16: 1.0> : tile<f16>
                %7 = constant <bf16: 1.0> : tile<bf16>
                %8 = constant <f32: -inf> : tile<f32>
                %9 = constant <f64: 2.5> : tile<f64>
            "},
        );
    }

    #[test]
    fn test_function_full() {
        let (mut function, _) = Function::new(vec![]);
        for (element, bits, data) in [
            (ScalarType::I1, 1, vec![0xff]),
            (ScalarType::F32, 0x7fc0_1234, vec![0x34, 0x12, 0xc0, 0x7f]),
            (ScalarType::F64, (-0.0f64).to_bits(), vec![0, 0, 0, 0, 0, 0, 0, 0x80]),
        ] {
            let value = function.full(&[2, 4], element, bits).unwrap();
            assert_eq!(function.shape(value).unwrap(), &[2, 4]);

            let operation = function.blocks[0].operations.last().unwrap();
            let expected = DenseElements { element_type: tile(&[2, 4], element), shape: vec![], data };
            assert_eq!(operation.attributes, [("value", Attribute::DenseElements(expected))]);
        }

        assert_eq!(
            failure(function.full(&[3], ScalarType::F32, 0)),
            "malformed Tile IR: tile dimensions must be positive powers of two",
        );
        assert_eq!(
            failure(function.full(&[1 << 20, 32], ScalarType::F32, 0)),
            "malformed Tile IR: tile exceeds 16777216 elements",
        );

        assert_eq!(
            appended(function),
            indoc! {"
                %0 = constant <i1: 1> : tile<2x4xi1>
                %1 = constant <f32: nan> : tile<2x4xf32>
                %2 = constant <f64: -0.0> : tile<2x4xf64>
            "},
        );
    }

    #[test]
    fn test_function_iota() {
        let (mut function, _) = Function::new(vec![]);
        function.iota(4, ScalarType::I64).unwrap();
        function.iota(8, ScalarType::I32).unwrap();

        for extent in [0, -4, 3] {
            assert_eq!(
                failure(function.iota(extent, ScalarType::I32)),
                "malformed Tile IR: tile dimensions must be positive powers of two",
            );
        }
        assert_eq!(
            failure(function.iota(1 << 25, ScalarType::I32)),
            "malformed Tile IR: tile exceeds 16777216 elements",
        );
        assert_eq!(
            failure(function.iota(4, ScalarType::F32)),
            "malformed Tile IR: iota requires an integer element type",
        );

        for (extent, element) in [(4, ScalarType::I1), (512, ScalarType::I8)] {
            assert_eq!(
                failure(function.iota(extent, element)),
                "malformed Tile IR: iota extent exceeds the range of its element type",
            );
        }

        assert_eq!(
            appended(function),
            indoc! {"
                %0 = iota : tile<4xi64>
                %1 = iota : tile<8xi32>
            "},
        );
    }

    #[test]
    fn test_function_block_index() {
        let (mut function, _) = Function::new(vec![]);
        function.block_index();
        assert_eq!(
            appended(function),
            indoc! {"
                %0, %1, %2 = get_tile_block_id : tile<i32>
            "},
        );
    }

    #[test]
    fn test_function_reshape() {
        let (mut function, arguments) = Function::new(vec![tile(&[2, 4], ScalarType::F32)]);
        assert_eq!(function.reshape(arguments[0], &[2, 4]).unwrap(), arguments[0]);
        function.reshape(arguments[0], &[8]).unwrap();
        function.reshape(arguments[0], &[1, 2, 4]).unwrap();

        assert_eq!(
            failure(function.reshape(arguments[0], &[4])),
            "malformed Tile IR: reshapes preserve the element count",
        );
        assert_eq!(
            failure(function.reshape(arguments[0], &[-2, -4])),
            "malformed Tile IR: tile dimensions must be positive powers of two",
        );

        assert_eq!(
            appended(function),
            indoc! {"
                %1 = reshape %0 : tile<2x4xf32> -> tile<8xf32>
                %2 = reshape %0 : tile<2x4xf32> -> tile<1x2x4xf32>
            "},
        );
    }

    #[test]
    fn test_function_broadcast() {
        let (mut function, arguments) = Function::new(vec![tile(&[], ScalarType::F32), tile(&[1, 4], ScalarType::F32)]);

        // Only a new leading axis needs a reshape. Growing an axis of extent one needs a broadcast.
        assert_eq!(function.broadcast(arguments[1], &[1, 4]).unwrap(), arguments[1]);
        function.broadcast(arguments[0], &[1]).unwrap();
        function.broadcast(arguments[0], &[2, 4]).unwrap();
        function.broadcast(arguments[1], &[2, 4]).unwrap();

        assert_eq!(
            failure(function.broadcast(arguments[1], &[4])),
            "malformed Tile IR: broadcasts require a shape that the operand shape extends to",
        );
        assert_eq!(
            failure(function.broadcast(arguments[1], &[2, 8])),
            "malformed Tile IR: broadcasts require a shape that the operand shape extends to",
        );

        assert_eq!(
            appended(function),
            indoc! {"
                %2 = reshape %0 : tile<f32> -> tile<1xf32>
                %3 = reshape %0 : tile<f32> -> tile<1x1xf32>
                %4 = broadcast %3 : tile<1x1xf32> -> tile<2x4xf32>
                %5 = broadcast %1 : tile<1x4xf32> -> tile<2x4xf32>
            "},
        );
    }

    #[test]
    fn test_function_permute() {
        let (mut function, arguments) = Function::new(vec![
            tile(&[], ScalarType::F32),
            tile(&[4], ScalarType::F32),
            tile(&[2, 4, 8], ScalarType::F32),
        ]);

        // Identity permutations return the original value at every rank.
        assert_eq!(function.permute(arguments[0], &[]).unwrap(), arguments[0]);
        assert_eq!(function.permute(arguments[1], &[0]).unwrap(), arguments[1]);
        assert_eq!(function.permute(arguments[2], &[0, 1, 2]).unwrap(), arguments[2]);

        let permuted = function.permute(arguments[2], &[2, 0, 1]).unwrap();
        assert_eq!(function.shape(permuted).unwrap(), &[8, 2, 4]);

        for permutation in [&[0, 1][..], &[0, 1, 1], &[0, 1, 3]] {
            assert_eq!(
                failure(function.permute(arguments[2], permutation)),
                "malformed Tile IR: permutations name every axis once",
            );
        }

        assert_eq!(
            appended(function),
            indoc! {"
                %3 = permute %2 [2, 0, 1] : tile<2x4x8xf32> -> tile<8x2x4xf32>
            "},
        );
    }

    #[test]
    fn test_function_extract() {
        let (mut function, arguments) = Function::new(vec![tile(&[4, 8], ScalarType::F32)]);
        assert_eq!(function.extract(arguments[0], 1, 0, 8).unwrap(), arguments[0]);
        function.extract(arguments[0], 1, 3, 2).unwrap();
        for (axis, index, extent) in [(2, 0, 1), (1, 0, 0), (1, 0, 3), (1, -1, 2), (1, 4, 2)] {
            assert_eq!(
                failure(function.extract(arguments[0], axis, index, extent)),
                "malformed Tile IR: extractions select one of the equal blocks along an axis",
            );
        }
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = constant <i32: 0> : tile<i32>
                %2 = constant <i32: 3> : tile<i32>
                %3 = extract %0[%1, %2] : tile<4x8xf32> -> tile<4x2xf32>
            "},
        );
    }

    #[test]
    fn test_function_concatenate() {
        let (mut function, arguments) = Function::new(vec![
            tile(&[2, 4], ScalarType::F32),
            tile(&[2, 4], ScalarType::F32),
            tile(&[2, 2], ScalarType::F32),
            tile(&[2, 4], ScalarType::I32),
        ]);
        function.concatenate(arguments[0], arguments[1], 1).unwrap();
        for (right, axis) in [(arguments[1], 2), (arguments[2], 0), (arguments[3], 0)] {
            assert_eq!(
                failure(function.concatenate(arguments[0], right, axis)),
                "malformed Tile IR: concatenations require tiles that differ only in their extent along the axis",
            );
        }
        assert_eq!(
            failure(function.concatenate(arguments[0], arguments[2], 1)),
            "malformed Tile IR: tile dimensions must be positive powers of two",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %4 = cat %0, %1 dim = 1 : tile<2x4xf32>, tile<2x4xf32> -> tile<2x8xf32>
            "},
        );
    }

    #[test]
    fn test_function_bitcast() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32)]);
        assert_eq!(function.bitcast(arguments[0], ScalarType::I32).unwrap(), arguments[0]);
        function.bitcast(arguments[0], ScalarType::F32).unwrap();
        assert_eq!(
            failure(function.bitcast(arguments[0], ScalarType::F64)),
            "malformed Tile IR: bitcasts require matching element bit widths",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = bitcast %0 : tile<4xi32> -> tile<4xf32>
            "},
        );
    }

    #[test]
    fn test_function_extend() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[], ScalarType::I1)]);
        function.extend(arguments[0], ScalarType::I64, Signedness::Signed).unwrap();
        function.extend(arguments[1], ScalarType::I32, Signedness::Unsigned).unwrap();
        assert_eq!(
            failure(function.extend(arguments[0], ScalarType::I16, Signedness::Signed)),
            "malformed Tile IR: integer extensions require a strictly wider integer target type",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = exti %0 signed : tile<4xi32> -> tile<4xi64>
                %3 = exti %1 unsigned : tile<i1> -> tile<i32>
            "},
        );
    }

    #[test]
    fn test_function_truncate() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I64)]);
        function.truncate(arguments[0], ScalarType::I32).unwrap();
        assert_eq!(
            failure(function.truncate(arguments[0], ScalarType::I64)),
            "malformed Tile IR: integer truncations require a strictly narrower integer target type",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = trunci %0 : tile<4xi64> -> tile<4xi32>
            "},
        );
    }

    #[test]
    fn test_function_integer_to_float() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I64)]);
        function.integer_to_float(arguments[0], ScalarType::F32, Signedness::Signed).unwrap();
        function.integer_to_float(arguments[0], ScalarType::F64, Signedness::Unsigned).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = itof %0 signed : tile<4xi64> -> tile<4xf32>
                %2 = itof %0 unsigned : tile<4xi64> -> tile<4xf64>
            "},
        );
    }

    #[test]
    fn test_function_float_to_integer() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32), tile(&[4], ScalarType::I32)]);
        function.float_to_integer(arguments[0], ScalarType::I32, Signedness::Signed).unwrap();
        function.float_to_integer(arguments[0], ScalarType::I64, Signedness::Unsigned).unwrap();
        assert_eq!(
            failure(function.float_to_integer(arguments[1], ScalarType::I32, Signedness::Signed)),
            "malformed Tile IR: float-to-integer conversions require a float and an integer target of at least 8 bits",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = ftoi %0 signed : tile<4xf32> -> tile<4xi32>
                %3 = ftoi %0 unsigned : tile<4xf32> -> tile<4xi64>
            "},
        );
    }

    #[test]
    fn test_function_float_to_float() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F16), tile(&[4], ScalarType::F32)]);
        assert_eq!(function.float_to_float(arguments[0], ScalarType::F16).unwrap(), arguments[0]);
        function.float_to_float(arguments[0], ScalarType::F32).unwrap();
        function.float_to_float(arguments[1], ScalarType::TF32).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = ftof %0 : tile<4xf16> -> tile<4xf32>
                %3 = ftof %1 : tile<4xf32> -> tile<4xtf32>
            "},
        );
    }

    #[test]
    fn test_function_add() {
        let (mut function, arguments) = Function::new(vec![
            tile(&[4], ScalarType::I64),
            tile(&[], ScalarType::I64),
            tile(&[2, 1], ScalarType::F32),
            tile(&[1, 4], ScalarType::F32),
            tile(&[8], ScalarType::F32),
        ]);
        function.add(arguments[1], arguments[0]).unwrap();
        function.add(arguments[2], arguments[3]).unwrap();

        assert_eq!(
            failure(function.add(arguments[0], arguments[3])),
            "malformed Tile IR: elementwise operations require operands of one element type",
        );
        assert_eq!(
            failure(function.add(arguments[3], arguments[4])),
            "malformed Tile IR: elementwise operations require operands of broadcastable shapes",
        );

        assert_eq!(
            appended(function),
            indoc! {"
                %5 = reshape %1 : tile<i64> -> tile<1xi64>
                %6 = broadcast %5 : tile<1xi64> -> tile<4xi64>
                %7 = addi %6, %0 : tile<4xi64>
                %8 = broadcast %2 : tile<2x1xf32> -> tile<2x4xf32>
                %9 = broadcast %3 : tile<1x4xf32> -> tile<2x4xf32>
                %10 = addf %8, %9 : tile<2x4xf32>
            "},
        );
    }

    #[test]
    fn test_function_subtract() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F64)]);
        function.subtract(arguments[0], arguments[0]).unwrap();
        function.subtract(arguments[1], arguments[1]).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = subi %0, %0 : tile<4xi32>
                %3 = subf %1, %1 : tile<4xf64>
            "},
        );
    }

    #[test]
    fn test_function_multiply() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F64)]);
        function.multiply(arguments[0], arguments[0]).unwrap();
        function.multiply(arguments[1], arguments[1]).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = muli %0, %0 : tile<4xi32>
                %3 = mulf %1, %1 : tile<4xf64>
            "},
        );
    }

    #[test]
    fn test_function_divide() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::BF16)]);
        function.divide(arguments[1], arguments[1]).unwrap();
        assert_eq!(
            failure(function.divide(arguments[0], arguments[0])),
            "malformed Tile IR: true division requires floating-point operands",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = divf %1, %1 : tile<4xbf16>
            "},
        );
    }

    #[test]
    fn test_function_integer_divide() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32)]);
        function.integer_divide(arguments[0], arguments[0], Signedness::Signed).unwrap();
        function.integer_divide(arguments[0], arguments[0], Signedness::Unsigned).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = divi %0, %0 signed : tile<4xi32>
                %2 = divi %0, %0 unsigned : tile<4xi32>
            "},
        );
    }

    #[test]
    fn test_function_floor_divide() {
        let (mut function, arguments) = Function::new(vec![tile(&[], ScalarType::I64)]);
        function.floor_divide(arguments[0], arguments[0]).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = divi %0, %0 signed rounding negative_inf : tile<i64>
            "},
        );
    }

    #[test]
    fn test_function_remainder() {
        let (mut function, arguments) = Function::new(vec![tile(&[], ScalarType::I64), tile(&[4], ScalarType::F32)]);
        function.remainder(arguments[0], arguments[0]).unwrap();
        assert_eq!(
            failure(function.remainder(arguments[1], arguments[1])),
            "malformed Tile IR: integer remainder requires integer operands",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = remi %0, %0 signed : tile<i64>
            "},
        );
    }

    #[test]
    fn test_function_integer_remainder() {
        let (mut function, arguments) = Function::new(vec![tile(&[], ScalarType::I64), tile(&[4], ScalarType::F32)]);
        function.integer_remainder(arguments[0], arguments[0], Signedness::Signed).unwrap();
        function.integer_remainder(arguments[0], arguments[0], Signedness::Unsigned).unwrap();
        assert_eq!(
            failure(function.integer_remainder(arguments[1], arguments[1], Signedness::Signed)),
            "malformed Tile IR: integer remainder requires integer operands",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = remi %0, %0 signed : tile<i64>
                %3 = remi %0, %0 unsigned : tile<i64>
            "},
        );
    }

    #[test]
    fn test_function_float_remainder() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        function.float_remainder(arguments[1], arguments[1]).unwrap();
        assert_eq!(
            failure(function.float_remainder(arguments[0], arguments[0])),
            "malformed Tile IR: floating-point remainder requires floating-point operands",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = remf %1, %1 : tile<4xf32>
            "},
        );
    }

    #[test]
    fn test_function_negate() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        function.negate(arguments[0]).unwrap();
        function.negate(arguments[1]).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = negi %0 {overflow = 0} : tile<4xi32>
                %3 = negf %1 : tile<4xf32>
            "},
        );
    }

    #[test]
    fn test_function_abs() {
        let (mut function, arguments) = Function::new(vec![
            tile(&[4], ScalarType::I32),
            tile(&[4], ScalarType::F32),
            tile(&[4], ScalarType::F8E4M3FN),
        ]);
        function.abs(arguments[0]).unwrap();
        function.abs(arguments[1]).unwrap();
        assert_eq!(
            failure(function.abs(arguments[2])),
            "malformed Tile IR: absolute value requires an integer or floating-point operand",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %3 = absi %0 : tile<4xi32>
                %4 = absf %1 : tile<4xf32>
            "},
        );
    }

    #[test]
    fn test_function_exp() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32)]);
        function.exp(arguments[0]).unwrap();
        assert_eq!(appended(function), "%1 = exp %0 {rounding_mode = 5} : tile<4xf32>\n");
    }

    #[test]
    fn test_function_log() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32)]);
        function.log(arguments[0]).unwrap();
        assert_eq!(appended(function), "%1 = log %0 : tile<4xf32>\n");
    }

    #[test]
    fn test_function_sqrt() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32)]);
        function.sqrt(arguments[0]).unwrap();
        assert_eq!(appended(function), "%1 = sqrt %0 : tile<4xf32>\n");
    }

    #[test]
    fn test_function_rsqrt() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32)]);
        function.rsqrt(arguments[0]).unwrap();
        assert_eq!(appended(function), "%1 = rsqrt %0 : tile<4xf32>\n");
    }

    #[test]
    fn test_function_sin() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32)]);
        function.sin(arguments[0]).unwrap();
        assert_eq!(appended(function), "%1 = sin %0 : tile<4xf32>\n");
    }

    #[test]
    fn test_function_cos() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32)]);
        function.cos(arguments[0]).unwrap();
        assert_eq!(appended(function), "%1 = cos %0 : tile<4xf32>\n");
    }

    #[test]
    fn test_function_tan() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32)]);
        function.tan(arguments[0]).unwrap();
        assert_eq!(appended(function), "%1 = tan %0 : tile<4xf32>\n");
    }

    #[test]
    fn test_function_tanh() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32)]);
        function.tanh(arguments[0]).unwrap();
        assert_eq!(appended(function), "%1 = tanh %0 {rounding_mode = 5} : tile<4xf32>\n");
    }

    #[test]
    fn test_function_floor() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32)]);
        function.floor(arguments[0]).unwrap();
        assert_eq!(appended(function), "%1 = floor %0 : tile<4xf32>\n");
    }

    #[test]
    fn test_function_ceil() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32)]);
        function.ceil(arguments[0]).unwrap();
        assert_eq!(appended(function), "%1 = ceil %0 : tile<4xf32>\n");
    }

    #[test]
    fn test_function_atan2() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        function.atan2(arguments[1], arguments[1]).unwrap();
        assert_eq!(
            failure(function.atan2(arguments[0], arguments[0])),
            "malformed Tile IR: arctangents require floating-point operands",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = atan2 %1, %1 : tile<4xf32>
            "},
        );
    }

    #[test]
    fn test_function_pow() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        function.pow(arguments[1], arguments[1]).unwrap();
        assert_eq!(
            failure(function.pow(arguments[0], arguments[0])),
            "malformed Tile IR: floating-point powers require floating-point operands",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = pow %1, %1 : tile<4xf32>
            "},
        );
    }

    #[test]
    fn test_function_minimum() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        function.minimum(arguments[0], arguments[0], Signedness::Signed).unwrap();
        function.minimum(arguments[0], arguments[0], Signedness::Unsigned).unwrap();
        function.minimum(arguments[1], arguments[1], Signedness::Signed).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = mini %0, %0 signed : tile<4xi32>
                %3 = mini %0, %0 unsigned : tile<4xi32>
                %4 = minf %1, %1 : tile<4xf32>
            "},
        );
    }

    #[test]
    fn test_function_maximum() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        function.maximum(arguments[0], arguments[0], Signedness::Signed).unwrap();
        function.maximum(arguments[0], arguments[0], Signedness::Unsigned).unwrap();
        function.maximum(arguments[1], arguments[1], Signedness::Signed).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = maxi %0, %0 signed : tile<4xi32>
                %3 = maxi %0, %0 unsigned : tile<4xi32>
                %4 = maxf %1, %1 : tile<4xf32>
            "},
        );
    }

    #[test]
    fn test_function_and() {
        let (mut function, arguments) =
            Function::new(vec![tile(&[4, 1], ScalarType::I1), tile(&[1, 8], ScalarType::I1)]);
        function.and(arguments[0], arguments[1]).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = broadcast %0 : tile<4x1xi1> -> tile<4x8xi1>
                %3 = broadcast %1 : tile<1x8xi1> -> tile<4x8xi1>
                %4 = andi %2, %3 : tile<4x8xi1>
            "},
        );
    }

    #[test]
    fn test_function_or() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I1)]);
        function.or(arguments[0], arguments[0]).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = ori %0, %0 : tile<4xi1>
            "},
        );
    }

    #[test]
    fn test_function_xor() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I1)]);
        function.xor(arguments[0], arguments[0]).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = xori %0, %0 : tile<4xi1>
            "},
        );
    }

    #[test]
    fn test_function_shift_left() {
        let (mut function, arguments) =
            Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        function.shift_left(arguments[0], arguments[1]).unwrap();
        assert_eq!(
            failure(function.shift_left(arguments[2], arguments[2])),
            "malformed Tile IR: shifts require integer operands",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %3 = shli %0, %1 : tile<4xi32>
            "},
        );
    }

    #[test]
    fn test_function_shift_right() {
        let (mut function, arguments) =
            Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        for signedness in [Signedness::Signed, Signedness::Unsigned] {
            function.shift_right(arguments[0], arguments[1], signedness).unwrap();
            assert_eq!(
                failure(function.shift_right(arguments[2], arguments[2], signedness)),
                "malformed Tile IR: shifts require integer operands",
            );
        }
        assert_eq!(
            appended(function),
            indoc! {"
                %3 = shri %0, %1 signed : tile<4xi32>
                %4 = shri %0, %1 unsigned : tile<4xi32>
            "},
        );
    }

    #[test]
    fn test_function_compare() {
        let (mut function, arguments) =
            Function::new(vec![tile(&[4], ScalarType::I64), tile(&[], ScalarType::I64), tile(&[4], ScalarType::F32)]);
        function
            .compare(ComparisonDirection::LessThan, arguments[0], arguments[1], Signedness::Signed)
            .unwrap();
        function
            .compare(ComparisonDirection::GreaterThanOrEqual, arguments[0], arguments[0], Signedness::Unsigned)
            .unwrap();

        for direction in [
            ComparisonDirection::Equal,
            ComparisonDirection::NotEqual,
            ComparisonDirection::LessThanOrEqual,
            ComparisonDirection::GreaterThan,
        ] {
            let result = function.compare(direction, arguments[2], arguments[2], Signedness::Signed).unwrap();
            assert_eq!(function.r#type(result), &tile(&[4], ScalarType::I1));
        }

        assert_eq!(
            appended(function),
            indoc! {"
                %3 = reshape %1 : tile<i64> -> tile<1xi64>
                %4 = broadcast %3 : tile<1xi64> -> tile<4xi64>
                %5 = cmpi less_than %0, %4, signed : tile<4xi64> -> tile<4xi1>
                %6 = cmpi greater_than_or_equal %0, %0, unsigned : tile<4xi64> -> tile<4xi1>
                %7 = cmpf equal ordered %2, %2 : tile<4xf32> -> tile<4xi1>
                %8 = cmpf not_equal unordered %2, %2 : tile<4xf32> -> tile<4xi1>
                %9 = cmpf less_than_or_equal ordered %2, %2 : tile<4xf32> -> tile<4xi1>
                %10 = cmpf greater_than ordered %2, %2 : tile<4xf32> -> tile<4xi1>
            "},
        );
    }

    #[test]
    fn test_function_select() {
        let (mut function, arguments) = Function::new(vec![
            tile(&[4, 1], ScalarType::I1),
            tile(&[1, 8], ScalarType::F32),
            tile(&[], ScalarType::F32),
            tile(&[], ScalarType::I32),
        ]);
        function.select(arguments[0], arguments[1], arguments[2]).unwrap();

        for [condition, on_true, on_false] in [[1, 1, 1], [0, 1, 3]] {
            assert_eq!(
                failure(function.select(arguments[condition], arguments[on_true], arguments[on_false])),
                "malformed Tile IR: selections require a Boolean condition and choices of one element type",
            );
        }

        assert_eq!(
            appended(function),
            indoc! {"
                %4 = broadcast %0 : tile<4x1xi1> -> tile<4x8xi1>
                %5 = broadcast %1 : tile<1x8xf32> -> tile<4x8xf32>
                %6 = reshape %2 : tile<f32> -> tile<1x1xf32>
                %7 = broadcast %6 : tile<1x1xf32> -> tile<4x8xf32>
                %8 = select %4, %5, %7 : tile<4x8xi1>, tile<4x8xf32>
            "},
        );
    }

    #[test]
    fn test_function_reduce() {
        let (mut function, arguments) = Function::new(vec![
            tile(&[2, 4], ScalarType::F32),
            tile(&[2, 4], ScalarType::I32),
            tile(&[4], ScalarType::I1),
            tile(&[4], ScalarType::I8),
        ]);
        let sum = function.reduce(Reduction::Sum, arguments[0], 1, Signedness::Signed).unwrap();
        assert_eq!(function.shape(sum).unwrap(), &[2]);

        function.reduce(Reduction::Product, arguments[0], 0, Signedness::Signed).unwrap();
        function.reduce(Reduction::Maximum, arguments[1], 0, Signedness::Signed).unwrap();
        function.reduce(Reduction::And, arguments[2], 0, Signedness::Unsigned).unwrap();
        function.reduce(Reduction::Maximum, arguments[2], 0, Signedness::Signed).unwrap();
        function.reduce(Reduction::Minimum, arguments[2], 0, Signedness::Signed).unwrap();
        function.reduce(Reduction::Minimum, arguments[3], 0, Signedness::Signed).unwrap();

        assert_eq!(
            failure(function.reduce(Reduction::Sum, arguments[0], 2, Signedness::Signed)),
            "malformed Tile IR: reductions require an axis of the operand",
        );
        for reduction in [Reduction::And, Reduction::Or] {
            assert_eq!(
                failure(function.reduce(reduction, arguments[0], 0, Signedness::Unsigned)),
                "malformed Tile IR: bitwise reductions require integer elements",
            );
        }

        assert_eq!(
            failure(function.reduce(Reduction::Sum, arguments[2], 0, Signedness::Unsigned)),
            "malformed Tile IR: Boolean reductions require extremum or logical operators",
        );

        let module = {
            let entry = function.blocks.pop().unwrap();
            function.module(&entry, "kernel", None, None).unwrap()
        };
        validate_module(&module, "sm_121", BytecodeVersion::V13_3).unwrap();
        bytecode(&module, BytecodeVersion::V13_3).unwrap();
        assert_eq!(
            body(&module),
            indoc! {"
                %7 = reduce %0 dim=1 identities=[0] : tile<2x4xf32> -> tile<2xf32> {
                ^bb0(%4: tile<f32>, %5: tile<f32>):
                  %6 = addf %4, %5 : tile<f32>
                  yield %6 : tile<f32>
                }
                %11 = reduce %0 dim=0 identities=[1] : tile<2x4xf32> -> tile<4xf32> {
                ^bb0(%8: tile<f32>, %9: tile<f32>):
                  %10 = mulf %8, %9 : tile<f32>
                  yield %10 : tile<f32>
                }
                %15 = reduce %1 dim=0 identities=[2147483648] : tile<2x4xi32> -> tile<4xi32> {
                ^bb0(%12: tile<i32>, %13: tile<i32>):
                  %14 = maxi %12, %13 signed : tile<i32>
                  yield %14 : tile<i32>
                }
                %19 = reduce %2 dim=0 identities=[1] : tile<4xi1> -> tile<i1> {
                ^bb0(%16: tile<i1>, %17: tile<i1>):
                  %18 = andi %16, %17 : tile<i1>
                  yield %18 : tile<i1>
                }
                %23 = reduce %2 dim=0 identities=[1] : tile<4xi1> -> tile<i1> {
                ^bb0(%20: tile<i1>, %21: tile<i1>):
                  %22 = maxi %20, %21 signed : tile<i1>
                  yield %22 : tile<i1>
                }
                %27 = reduce %2 dim=0 identities=[0] : tile<4xi1> -> tile<i1> {
                ^bb0(%24: tile<i1>, %25: tile<i1>):
                  %26 = mini %24, %25 signed : tile<i1>
                  yield %26 : tile<i1>
                }
                %31 = reduce %3 dim=0 identities=[127] : tile<4xi8> -> tile<i8> {
                ^bb0(%28: tile<i8>, %29: tile<i8>):
                  %30 = mini %28, %29 signed : tile<i8>
                  yield %30 : tile<i8>
                }
            "},
        );
    }

    #[test]
    fn test_function_scan() {
        let (mut function, arguments) = Function::new(vec![tile(&[2, 4], ScalarType::F32), tile(&[4], ScalarType::I1)]);
        let forward = function.scan(Reduction::Sum, arguments[0], 1, false, Signedness::Signed).unwrap();
        assert_eq!(function.shape(forward).unwrap(), &[2, 4]);
        let reversed = function.scan(Reduction::Or, arguments[1], 0, true, Signedness::Unsigned).unwrap();
        assert_eq!(function.shape(reversed).unwrap(), &[4]);

        assert_eq!(
            failure(function.scan(Reduction::Sum, arguments[0], 2, false, Signedness::Signed)),
            "malformed Tile IR: scans require an axis of the operand",
        );
        assert_eq!(
            failure(function.scan(Reduction::Or, arguments[0], 0, true, Signedness::Unsigned)),
            "malformed Tile IR: bitwise reductions require integer elements",
        );

        let module = {
            let entry = function.blocks.pop().unwrap();
            function.module(&entry, "kernel", None, None).unwrap()
        };
        validate_module(&module, "sm_121", BytecodeVersion::V13_3).unwrap();
        bytecode(&module, BytecodeVersion::V13_3).unwrap();
        assert_eq!(
            body(&module),
            indoc! {"
                %5 = scan %0 dim=1 reverse=false identities=[-0] : tile<2x4xf32> -> tile<2x4xf32> {
                ^bb0(%2: tile<f32>, %3: tile<f32>):
                  %4 = addf %2, %3 : tile<f32>
                  yield %4 : tile<f32>
                }
                %9 = scan %1 dim=0 reverse=true identities=[0] : tile<4xi1> -> tile<4xi1> {
                ^bb0(%6: tile<i1>, %7: tile<i1>):
                  %8 = ori %6, %7 : tile<i1>
                  yield %8 : tile<i1>
                }
            "},
        );
    }

    #[test]
    fn test_function_multiply_matrices() {
        let (mut function, arguments) = Function::new(vec![
            tile(&[16, 16], ScalarType::F16),
            tile(&[16, 16], ScalarType::F16),
            tile(&[16, 16], ScalarType::F32),
            tile(&[2, 16, 16], ScalarType::BF16),
            tile(&[2, 16, 16], ScalarType::F32),
        ]);
        function.multiply_matrices(arguments[0], arguments[1], arguments[2]).unwrap();
        function.multiply_matrices(arguments[3], arguments[3], arguments[4]).unwrap();
        assert_eq!(
            failure(function.multiply_matrices(arguments[2], arguments[2], arguments[0])),
            "malformed Tile IR: matrix products require conforming floating-point matrices",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %5 = mmaf %0, %1, %2 : tile<16x16xf16>, tile<16x16xf16>, tile<16x16xf32>
                %6 = mmaf %3, %3, %4 : tile<2x16x16xbf16>, tile<2x16x16xbf16>, tile<2x16x16xf32>
            "},
        );
    }

    #[test]
    fn test_function_offset() {
        let (mut function, arguments) = pointers();
        let offsets = function.iota(4, ScalarType::I64).unwrap();
        function.offset(arguments[0], offsets).unwrap();
        assert_eq!(failure(function.offset(arguments[2], offsets)), "malformed Tile IR: expected a tile of pointers");
        assert_eq!(
            appended(function),
            indoc! {"
                %3 = iota : tile<4xi64>
                %4 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %5 = broadcast %4 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %6 = offset %5, %3 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
            "},
        );
    }

    #[test]
    fn test_function_load_pointers() {
        let (mut function, arguments) = pointers();
        let offsets = function.iota(4, ScalarType::I64).unwrap();
        let pointers = function.offset(arguments[0], offsets).unwrap();
        let mask = function.full(&[4], ScalarType::I1, 1).unwrap();
        let padding = function.scalar(ScalarType::F32, 0).unwrap();
        let loaded = function.load_pointers(pointers, mask, padding).unwrap();

        assert_eq!(function.r#type(loaded), &tile(&[4], ScalarType::F32));
        assert_eq!(
            failure(function.load_pointers(pointers, mask, offsets)),
            "malformed Tile IR: pointer loads require a mask and a padding tile with the shape of the pointers",
        );

        function.store_pointers(pointers, loaded, mask).unwrap();
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = iota : tile<4xi64>
                %5 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %6 = broadcast %5 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %7 = offset %6, %4 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %8 = constant <i1: 1> : tile<4xi1>
                %9 = constant <f32: 0.0> : tile<f32>
                %10 = reshape %9 : tile<f32> -> tile<1xf32>
                %11 = broadcast %10 : tile<1xf32> -> tile<4xf32>
                %12, %13 = load_ptr_tko weak %7, %8, %11 token=%3 : \
                    tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                %14 = join_tokens %3, %13 : token
                %15 = store_ptr_tko weak %7, %12, %8 token=%14 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_is_pointer_load() {
        let (mut function, arguments) = pointers();
        let mask = function.full(&[1], ScalarType::I1, 1).unwrap();
        let padding = function.scalar(ScalarType::F32, 0).unwrap();
        let elements = function.reshape(arguments[0], &[1]).unwrap();
        assert!(!function.is_pointer_load(elements));

        let loaded = function.load_pointers(elements, mask, padding).unwrap();
        assert!(function.is_pointer_load(loaded));
        assert!(!function.is_pointer_load(padding));

        // Only the last operation of the innermost block counts.
        function.begin(&[]);
        assert!(!function.is_pointer_load(loaded));
    }

    #[test]
    fn test_function_add_window_view() {
        let (mut function, source, _, index, _) = views();
        let loaded = function.load(source, &[index]).unwrap();
        let view = function.load(source, &[index]).unwrap();
        assert!(function.add_window_view(loaded, view).is_ok());
        assert_eq!(function.window_views, HashMap::from([(loaded, view)]));
        assert_eq!(
            failure(function.add_window_view(loaded, index)),
            "malformed Tile IR: a window view requires the type of the pointer load",
        );
    }

    #[test]
    fn test_function_store_pointers() {
        let (mut function, arguments) = pointers();
        let offsets = function.iota(4, ScalarType::I64).unwrap();
        let pointers = function.offset(arguments[0], offsets).unwrap();
        let mask = function.full(&[4], ScalarType::I1, 1).unwrap();
        let value = function.scalar(ScalarType::F32, 0).unwrap();
        function.store_pointers(pointers, value, mask).unwrap();

        assert_eq!(
            failure(function.store_pointers(pointers, offsets, mask)),
            "malformed Tile IR: pointer stores require a mask and a value tile with the shape of the pointers",
        );
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = iota : tile<4xi64>
                %5 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %6 = broadcast %5 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %7 = offset %6, %4 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %8 = constant <i1: 1> : tile<4xi1>
                %9 = constant <f32: 0.0> : tile<f32>
                %10 = reshape %9 : tile<f32> -> tile<1xf32>
                %11 = broadcast %10 : tile<1xf32> -> tile<4xf32>
                %12 = store_ptr_tko weak %7, %11, %8 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_atomic_add() {
        let (mut function, arguments) =
            Function::new(vec![pointer(ScalarType::F64), pointer(ScalarType::I32), pointer(ScalarType::I8)]);
        let offsets = function.iota(4, ScalarType::I64).unwrap();
        let float_pointers = function.offset(arguments[0], offsets).unwrap();
        let integer_pointers = function.offset(arguments[1], offsets).unwrap();
        let float_value = function.scalar(ScalarType::F64, 1.0f64.to_bits()).unwrap();
        let integer_value = function.scalar(ScalarType::I32, 2).unwrap();
        let mask = function.full(&[4], ScalarType::I1, 1).unwrap();

        // Atomic updates must survive dead code elimination and remain ordered even when their results are unused.
        function.atomic_add(float_pointers, float_value, None, MemoryOrdering::AcqRel).unwrap();
        function.atomic_add(float_pointers, float_value, Some(mask), MemoryOrdering::AcqRel).unwrap();
        function.atomic_add(integer_pointers, integer_value, None, MemoryOrdering::AcqRel).unwrap();

        assert_eq!(
            failure(function.atomic_add(arguments[2], integer_value, None, MemoryOrdering::AcqRel)),
            "malformed Tile IR: atomic additions require 32/64-bit integer or IEEE/bfloat16 floating-point elements",
        );
        assert_eq!(
            failure(function.atomic_add(float_pointers, integer_value, None, MemoryOrdering::AcqRel)),
            "malformed Tile IR: atomic additions require a value tile matching the pointer element type and shape",
        );
        assert_eq!(
            failure(function.atomic_add(float_pointers, float_value, Some(float_value), MemoryOrdering::AcqRel)),
            "malformed Tile IR: atomic additions require a Boolean mask matching the pointer shape",
        );

        let module = finish(function).unwrap();
        validate_module(&module, "sm_121", BytecodeVersion::V13_3).unwrap();
        bytecode(&module, BytecodeVersion::V13_3).unwrap();
        assert_eq!(
            body(&module),
            indoc! {"
                %3 = make_token : token
                %4 = iota : tile<4xi64>
                %5 = reshape %0 : tile<ptr<f64>> -> tile<1xptr<f64>>
                %6 = broadcast %5 : tile<1xptr<f64>> -> tile<4xptr<f64>>
                %7 = offset %6, %4 : tile<4xptr<f64>>, tile<4xi64> -> tile<4xptr<f64>>
                %8 = reshape %1 : tile<ptr<i32>> -> tile<1xptr<i32>>
                %9 = broadcast %8 : tile<1xptr<i32>> -> tile<4xptr<i32>>
                %10 = offset %9, %4 : tile<4xptr<i32>>, tile<4xi64> -> tile<4xptr<i32>>
                %11 = constant <f64: 1.0> : tile<f64>
                %12 = constant <i32: 2> : tile<i32>
                %13 = constant <i1: 1> : tile<4xi1>
                %14 = reshape %11 : tile<f64> -> tile<1xf64>
                %15 = broadcast %14 : tile<1xf64> -> tile<4xf64>
                %16, %17 = atomic_rmw_tko acq_rel device %7, %15, %3 {mode = 4} : \
                    tile<4xptr<f64>>, tile<4xf64>, token -> tile<4xf64>, token
                %18 = reshape %11 : tile<f64> -> tile<1xf64>
                %19 = broadcast %18 : tile<1xf64> -> tile<4xf64>
                %20, %21 = atomic_rmw_tko acq_rel device %7, %19, %13, %17 {mode = 4} : \
                    tile<4xptr<f64>>, tile<4xf64>, tile<4xi1>, token -> tile<4xf64>, token
                %22 = reshape %12 : tile<i32> -> tile<1xi32>
                %23 = broadcast %22 : tile<1xi32> -> tile<4xi32>
                %24, %25 = atomic_rmw_tko acq_rel device %10, %23, %21 {mode = 3} : \
                    tile<4xptr<i32>>, tile<4xi32>, token -> tile<4xi32>, token
            "},
        );
    }

    #[test]
    fn test_function_atomic_add_groups() {
        let (mut function, arguments) = Function::new(vec![pointer(ScalarType::F32)]);
        let offsets = function.iota(1024, ScalarType::I64).unwrap();
        let pointers = function.offset(arguments[0], offsets).unwrap();
        let values = function.full(&[1024], ScalarType::F32, 0).unwrap();
        function.atomic_add(pointers, values, None, MemoryOrdering::AcqRel).unwrap();

        // Each group uses the same index for its pointers, values and mask. Only the token escapes the group.
        let mut entry = function.blocks.pop().unwrap();
        function.order_memory(&mut entry);
        function.expand_atomic_adds(&mut entry, true).unwrap();
        let group = entry.operations.last().unwrap();
        assert_eq!(group.opcode, Opcode::For);
        assert_eq!(group.results.len(), 1);
        assert_eq!(function.r#type(group.results[0]), &Type::Token);

        let body = &group.blocks[0];
        let [pointers, values, mask, _, load, retry, next] = body.operations.as_slice() else { unreachable!() };
        assert_eq!([pointers.opcode, values.opcode, mask.opcode], [Opcode::Extract; 3]);
        assert_eq!([pointers.operands[1], values.operands[1], mask.operands[1]], [body.arguments[0]; 3]);
        assert_eq!(function.shape(pointers.results[0]).unwrap(), [512]);
        assert_eq!(load.operands[3], body.arguments[1]);
        assert_eq!(retry.opcode, Opcode::Loop);
        assert_eq!(retry.operands, [load.results[0], mask.results[0], load.results[1]]);
        assert_eq!(next.operands, retry.results);
    }

    #[test]
    fn test_function_reduce_sum() {
        let (mut function, view, _, index, _) = views();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        assert_eq!(
            failure(function.reduce_sum(view, &[index], index)),
            "malformed Tile IR: additive reductions require an f32 tile of the partition view",
        );

        // The Tile IR printer omits the operands of a view reduction. Check the token chain directly.
        function.reduce_sum(view, &[index], value).unwrap();
        function.reduce_sum(view, &[index], value).unwrap();
        let mut entry = function.blocks.pop().unwrap();
        function.order_memory(&mut entry);
        let [start, .., first, second] = entry.operations.as_slice() else { unreachable!() };
        assert_eq!(first.opcode, Opcode::AtomicRedViewTko);
        assert_eq!(first.operands, [view, index, value, start.results[0]]);
        assert_eq!(second.operands, [view, index, value, first.results[0]]);
        assert_eq!(
            first.attributes,
            [
                ("memory_ordering_semantics", Attribute::i32(MemoryOrdering::Relaxed as i64)),
                ("memory_scope", Attribute::i32(MemoryScope::Device as i64)),
                ("mode", Attribute::i32(AtomicRMWMode::AddF as i64)),
                ("operandSegmentSizes", operand_segments(&[1, 1, 1, 1])),
            ]
        );
    }

    #[test]
    fn test_function_repeat() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F32), tile(&[], ScalarType::I64)]);
        let start = function.scalar(ScalarType::I32, 0).unwrap();
        let end = function.scalar(ScalarType::I32, 3).unwrap();
        let step = function.scalar(ScalarType::I32, 1).unwrap();

        let body = function.begin(&[tile(&[], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        let doubled = function.add(body[1], body[1]).unwrap();
        function.continue_with(&[doubled]);
        let body = function.end();
        let results = function.repeat(start, end, step, &arguments[..1], body.clone()).unwrap();
        assert_eq!(function.r#type(results[0]), &tile(&[4], ScalarType::F32));

        assert_eq!(
            failure(function.repeat(arguments[1], end, step, &arguments[..1], body.clone())),
            "malformed Tile IR: loops require `i32` bounds and a body that takes the counter and the carried values",
        );
        assert_eq!(
            failure(function.repeat(start, end, step, &arguments[1..], body.clone())),
            "malformed Tile IR: loops require `i32` bounds and a body that takes the counter and the carried values",
        );

        function.begin(&[tile(&[], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        function.continue_with(&[]);
        let body = function.end();
        assert_eq!(
            failure(function.repeat(start, end, step, &arguments[..1], body)),
            "malformed Tile IR: loop bodies continue with one value per carried value",
        );

        assert_eq!(
            appended(function),
            indoc! {"
                %2 = constant <i32: 0> : tile<i32>
                %3 = constant <i32: 3> : tile<i32>
                %4 = constant <i32: 1> : tile<i32>
                %8 = for %5 in (%2 to %3, step %4) : tile<i32> iter_values(%6 = %0) -> (tile<4xf32>) {
                  %7 = addf %6, %6 : tile<4xf32>
                  continue %7 : tile<4xf32>
                }
            "},
        );

        let (mut view_loop, view_argument, _, index, _) = views();
        let view_type = view_loop.r#type(view_argument).clone();
        let view_body = view_loop.begin(&[tile(&[], ScalarType::I32), view_type]);
        view_loop.continue_with(&[view_body[1]]);
        let view_body = view_loop.end();
        assert_eq!(
            failure(view_loop.repeat(index, index, index, &[view_argument], view_body)),
            "malformed Tile IR: loops require tile carried values",
        );
    }

    #[test]
    fn test_function_branch() {
        let (mut function, arguments) = Function::new(vec![tile(&[], ScalarType::I1), tile(&[4], ScalarType::F32)]);
        function.begin(&[]);
        let negated = function.negate(arguments[1]).unwrap();
        function.yield_with(&[negated]);
        let then = function.end();

        function.begin(&[]);
        function.yield_with(&[arguments[1]]);
        let otherwise = function.end();

        let types = [tile(&[4], ScalarType::F32)];
        let results = function.branch(arguments[0], then.clone(), otherwise.clone(), &types).unwrap();
        assert_eq!(function.r#type(results[0]), &types[0]);

        assert_eq!(
            failure(function.branch(arguments[1], then.clone(), otherwise.clone(), &types)),
            "malformed Tile IR: conditions require a Boolean scalar",
        );
        assert_eq!(
            failure(function.branch(arguments[0], then.clone(), otherwise.clone(), &[])),
            "malformed Tile IR: branches yield one value per result",
        );

        function.begin(&[tile(&[4], ScalarType::F32)]);
        function.yield_with(&[arguments[1]]);
        let parameterized_then = function.end();
        assert_eq!(
            failure(function.branch(arguments[0], parameterized_then, otherwise.clone(), &types)),
            "malformed Tile IR: condition branches take no arguments",
        );
        assert_eq!(
            failure(function.branch(arguments[0], then, otherwise, &[Type::Token])),
            "malformed Tile IR: conditions require tile result types",
        );

        assert_eq!(
            appended(function),
            indoc! {"
                %3 = if %0 -> (tile<4xf32>) {
                  %2 = negf %1 : tile<4xf32>
                  yield %2 : tile<4xf32>
                } else {
                  yield %1 : tile<4xf32>
                }
            "},
        );
    }

    #[test]
    fn test_function_finish_with_hints() {
        let (mut function, source, target, index, _) = views();
        let loaded = function.load(source, &[index]).unwrap();
        function.store(target, &[index], loaded).unwrap();
        let module = finish(function).unwrap();
        validate_module(&module, "sm_121", BytecodeVersion::V13_3).unwrap();
        assert_eq!(
            module.to_mlir_text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @kernel(\
                    %0: partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, \
                    %1: partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, \
                    %2: tile<i32>, \
                    %3: tile<i32>\
                  ) {
                    %4 = make_token : token
                    %5, %6 = load_view_tko weak %0[%2] token = %4 : \
                        partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<4xf32>, token
                    %7 = join_tokens %4, %6 : token
                    %8 = store_view_tko weak %5, %1[%2] token = %7 : \
                        tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );

        let (function, _) = Function::new(vec![]);
        let module = function.finish_with_hints("kernel", Some(8), Some(2)).unwrap();
        validate_module(&module, "sm_121", BytecodeVersion::V13_3).unwrap();
        bytecode(&module, BytecodeVersion::V13_3).unwrap();
        assert_eq!(
            module.to_mlir_text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @kernel() optimization_hints = \
                      #cuda_tile.optimization_hints<default = {num_worker_warps_per_cta = 8, occupancy = 2}> {
                    return
                  }
                }
            "},
        );

        let (mut unclosed, _) = Function::new(vec![]);
        unclosed.begin(&[]);
        assert_eq!(failure(finish(unclosed)), "malformed Tile IR: unclosed nested block");
    }

    #[test]
    fn test_function_unary_float() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32)]);
        assert_eq!(
            failure(function.unary_float(Opcode::Log, arguments[0], vec![])),
            "malformed Tile IR: unary mathematical operations require a floating-point operand",
        );
    }

    #[test]
    fn test_function_select_window_views() {
        // These operations keep every loaded element in place or compute new elements.
        assert!(keeps_pointers(|_, loaded| loaded));
        assert!(keeps_pointers(|function, loaded| function.add(loaded, loaded).unwrap()));
        assert!(keeps_pointers(|function, loaded| function.reshape(loaded, &[4, 1, 4]).unwrap()));
        assert!(keeps_pointers(|function, loaded| {
            let sum = function.reduce(Reduction::Sum, loaded, 1, Signedness::Signed).unwrap();
            let sum = function.reshape(sum, &[4, 1]).unwrap();
            function.broadcast(sum, &[4, 4]).unwrap()
        }));
        assert!(keeps_pointers(|function, loaded| {
            let sums = function.scan(Reduction::Sum, loaded, 1, false, Signedness::Signed).unwrap();
            function.permute(sums, &[1, 0]).unwrap()
        }));
        assert!(keeps_pointers(|function, loaded| {
            let accumulator = function.full(&[4, 4], ScalarType::F32, 0).unwrap();
            let product = function.multiply_matrices(loaded, loaded, accumulator).unwrap();
            function.permute(product, &[1, 0]).unwrap()
        }));

        // These operations move loaded elements, including the elements of the accumulator of a matrix product.
        assert!(!keeps_pointers(|function, loaded| function.permute(loaded, &[1, 0]).unwrap()));
        assert!(!keeps_pointers(|function, loaded| function.reshape(loaded, &[2, 8]).unwrap()));
        assert!(!keeps_pointers(|function, loaded| function.concatenate(loaded, loaded, 0).unwrap()));
        assert!(!keeps_pointers(|function, loaded| {
            let column = function.extract(loaded, 1, 0, 1).unwrap();
            function.broadcast(column, &[4, 4]).unwrap()
        }));
        assert!(!keeps_pointers(|function, loaded| {
            let negated = function.negate(loaded).unwrap();
            function.permute(negated, &[1, 0]).unwrap()
        }));
        assert!(!keeps_pointers(|function, loaded| {
            let factor = function.full(&[4, 4], ScalarType::F32, 0).unwrap();
            let product = function.multiply_matrices(factor, factor, loaded).unwrap();
            function.permute(product, &[1, 0]).unwrap()
        }));
    }

    #[test]
    fn test_function_select_window_views_shared_elements() {
        // Broadcasts of single elements or constants and products without a loaded factor leave the layout of the
        // loaded tile alone.
        assert!(keeps_pointers(|function, loaded| {
            let sums = function.reduce(Reduction::Sum, loaded, 1, Signedness::Signed).unwrap();
            let sum = function.reduce(Reduction::Sum, sums, 0, Signedness::Signed).unwrap();
            let sum = function.reshape(sum, &[1, 1]).unwrap();
            let sum = function.broadcast(sum, &[4, 4]).unwrap();
            function.add(loaded, sum).unwrap()
        }));
        assert!(keeps_pointers(|function, loaded| {
            let row = function.full(&[1, 4], ScalarType::F32, 0).unwrap();
            let rows = function.broadcast(row, &[4, 4]).unwrap();
            function.add(loaded, rows).unwrap()
        }));
        assert!(keeps_pointers(|function, loaded| {
            let factor = function.full(&[4, 4], ScalarType::F32, 0).unwrap();
            let product = function.multiply_matrices(factor, factor, loaded).unwrap();
            function.add(loaded, product).unwrap()
        }));

        // The sums of the columns, the scan and the product give the loaded tile the layout of the other operand.
        assert!(!keeps_pointers(|function, loaded| {
            let sums = function.reduce(Reduction::Sum, loaded, 0, Signedness::Signed).unwrap();
            let sums = function.reshape(sums, &[1, 4]).unwrap();
            let sums = function.broadcast(sums, &[4, 4]).unwrap();
            let negated = function.negate(loaded).unwrap();
            function.add(negated, sums).unwrap()
        }));
        assert!(!keeps_pointers(|function, loaded| {
            let sums = function.scan(Reduction::Sum, loaded, 1, false, Signedness::Signed).unwrap();
            function.add(loaded, sums).unwrap()
        }));
        assert!(!keeps_pointers(|function, loaded| {
            let zero = function.full(&[4, 4], ScalarType::F32, 0).unwrap();
            let product = function.multiply_matrices(zero, loaded, zero).unwrap();
            let product = function.multiply_matrices(zero, product, zero).unwrap();
            function.add(loaded, product).unwrap()
        }));
    }

    #[test]
    fn test_function_select_window_views_control_flow() {
        // The second iteration of the loop permutes the tile that the first iteration carries over.
        assert!(!keeps_pointers(|function, loaded| {
            let [start, end, step] = [0, 2, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());
            let carried = [tile(&[4, 4], ScalarType::F32), tile(&[4, 4], ScalarType::F32)];
            let zero = function.full(&[4, 4], ScalarType::F32, 0).unwrap();
            let arguments = function.begin(&[&[tile(&[], ScalarType::I32)], &carried[..]].concat());
            let permuted = function.permute(arguments[1], &[1, 0]).unwrap();
            function.continue_with(&[loaded, permuted]);
            let body = function.end();
            function.repeat(start, end, step, &[zero, zero], body).unwrap()[1]
        }));

        // Only one branch of the condition returns the loaded tile. The operation after the condition permutes it.
        assert!(!keeps_pointers(|function, loaded| {
            let zero = function.full(&[4, 4], ScalarType::F32, 0).unwrap();
            let condition = function.scalar(ScalarType::I1, 1).unwrap();
            let [then, otherwise] = [loaded, zero].map(|value| {
                function.begin(&[]);
                function.yield_with(&[value]);
                function.end()
            });
            let selected = function.branch(condition, then, otherwise, &[tile(&[4, 4], ScalarType::F32)]).unwrap()[0];
            function.permute(selected, &[1, 0]).unwrap()
        }));
    }

    #[test]
    fn test_function_eliminate_dead_code() {
        // Unused loads and loops that perform no writes are eliminated, leaving no load token to join before the store.
        let (mut function, source, target, index, _) = views();
        function.load(source, &[index]).unwrap();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        let [start, end, step] = [0, 3, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());

        let body = function.begin(&[tile(&[], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        let loaded = function.load(source, &[index]).unwrap();
        let sum = function.add(body[1], loaded).unwrap();
        function.continue_with(&[sum]);
        let body = function.end();
        function.repeat(start, end, step, &[value], body).unwrap();
        function.store(target, &[index], value).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 0.0> : tile<4xf32>
                %6 = store_view_tko weak %5, %1[%2] token = %4 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_eliminate_dead_code_carried_values() {
        // The loop carries three values, and the unused third carried value is pruned from the loop signature.
        let (mut function, _, target, index, _) = views();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        let [start, end, step] = [0, 3, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());
        let types = [
            tile(&[], ScalarType::I32),
            tile(&[4], ScalarType::F32),
            tile(&[4], ScalarType::F32),
            tile(&[4], ScalarType::F32),
        ];

        let body = function.begin(&types);
        let sum = function.add(body[1], body[2]).unwrap();
        let unused = function.add(body[3], body[3]).unwrap();
        function.continue_with(&[sum, body[2], unused]);
        let body = function.end();
        let results = function.repeat(start, end, step, &[value, value, value], body).unwrap();
        function.store(target, &[index], results[0]).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 0.0> : tile<4xf32>
                %6 = constant <i32: 0> : tile<i32>
                %7 = constant <i32: 3> : tile<i32>
                %8 = constant <i32: 1> : tile<i32>
                %13, %14 = for %9 in (%6 to %7, step %8) : \
                    tile<i32> iter_values(%10 = %5, %11 = %5) -> (tile<4xf32>, tile<4xf32>) {
                  %12 = addf %10, %11 : tile<4xf32>
                  continue %12, %11 : tile<4xf32>, tile<4xf32>
                }
                %15 = store_view_tko weak %13, %1[%2] token = %4 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_eliminate_dead_code_condition_results() {
        // Only the second condition result is used, so the unused first result and its computation are pruned.
        let (mut function, _, target, index, scalar) = views();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        let zero = function.scalar(ScalarType::I32, 0).unwrap();
        let condition = function.compare(ComparisonDirection::LessThan, scalar, zero, Signedness::Signed).unwrap();

        function.begin(&[]);
        let negated = function.negate(value).unwrap();
        let doubled = function.add(value, value).unwrap();
        function.yield_with(&[negated, doubled]);
        let then = function.end();

        function.begin(&[]);
        function.yield_with(&[value, value]);
        let otherwise = function.end();

        let types = [tile(&[4], ScalarType::F32), tile(&[4], ScalarType::F32)];
        let results = function.branch(condition, then, otherwise, &types).unwrap();
        function.store(target, &[index], results[1]).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 0.0> : tile<4xf32>
                %6 = constant <i32: 0> : tile<i32>
                %7 = cmpi less_than %3, %6, signed : tile<i32> -> tile<i1>
                %9 = if %7 -> (tile<4xf32>) {
                  %8 = addf %5, %5 : tile<4xf32>
                  yield %8 : tile<4xf32>
                } else {
                  yield %5 : tile<4xf32>
                }
                %10 = store_view_tko weak %9, %1[%2] token = %4 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_restrict_tma_stores() {
        // Only the first store precedes a load of the same parameter. A load of the other parameter does not matter.
        let (mut function, source, target, index, _) = views();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        function.store(source, &[index], value).unwrap();
        let loaded = function.load(source, &[index]).unwrap();
        function.store(source, &[index], loaded).unwrap();
        let loaded = function.load(target, &[index]).unwrap();
        function.store(target, &[index], loaded).unwrap();
        assert_eq!(restricted_stores(function), [true, false, false]);

        // The options restrict every ordinary store and keep the lowering of a publication flag.
        let mut inputs = vec![pointer(ScalarType::F32), pointer(ScalarType::I32)];
        inputs.push(tile(&[], ScalarType::I32));
        let (function, arguments) = Function::new(inputs);
        let mut function = function.with_tma_stores(false);
        let [output, flags] = [0, 1].map(|parameter| {
            let view = function.tensor_view(arguments[parameter], &[arguments[2]], &[1]).unwrap();
            function.partition_view(view, &[1], None).unwrap()
        });
        let value = function.full(&[1], ScalarType::F32, 0).unwrap();
        function.store(output, &[arguments[2]], value).unwrap();
        function.release(flags, arguments[2]).unwrap();
        assert_eq!(restricted_stores(function), [true, false]);
    }

    #[test]
    fn test_function_restrict_tma_stores_pointers() {
        // The pointer load reaches the parameter of the first store through an assumption, a broadcast and an offset.
        let (mut function, arguments) = pointers();
        let [first, second, extent] = arguments[..] else { unreachable!() };
        let [output, other] = [first, second].map(|pointer| {
            let view = function.tensor_view(pointer, &[extent], &[1]).unwrap();
            function.partition_view(view, &[4], None).unwrap()
        });
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        function.store(output, &[extent], value).unwrap();
        function.store(other, &[extent], value).unwrap();

        let base = function.assume_divisible_by(first, 16).unwrap();
        let offsets = function.iota(4, ScalarType::I64).unwrap();
        let elements = function.offset(base, offsets).unwrap();
        let mask = function.full(&[4], ScalarType::I1, 1).unwrap();
        let padding = function.scalar(ScalarType::F32, 0).unwrap();
        let loaded = function.load_pointers(elements, mask, padding).unwrap();
        function.store(other, &[extent], loaded).unwrap();
        assert_eq!(restricted_stores(function), [true, false, false]);

        // Atomic updates bypass the cache, and dead code elimination removes a load without uses.
        let (mut function, arguments) = pointers();
        let view = function.tensor_view(arguments[0], &[arguments[2]], &[1]).unwrap();
        let output = function.partition_view(view, &[4], None).unwrap();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        function.store(output, &[arguments[2]], value).unwrap();
        function.reduce_sum(output, &[arguments[2]], value).unwrap();
        function.load(output, &[arguments[2]]).unwrap();
        assert_eq!(restricted_stores(function), [false]);
    }

    #[test]
    fn test_function_restrict_tma_stores_loop() {
        // The next iteration loads the first parameter after the store of the current one. The load in the nested loop
        // also follows a store later in the outer body, while nothing reads the second parameter.
        for nested in [false, true] {
            let (mut function, source, target, index, _) = views();
            let [start, end, step] = [0, 3, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());
            function.begin(&[tile(&[], ScalarType::I32)]);
            if nested {
                function.begin(&[tile(&[], ScalarType::I32)]);
            }
            let loaded = function.load(source, &[index]).unwrap();
            function.store(target, &[index], loaded).unwrap();
            if nested {
                function.continue_with(&[]);
                let body = function.end();
                function.repeat(start, end, step, &[], body).unwrap();
            }
            let value = function.full(&[4], ScalarType::F32, 0).unwrap();
            function.store(source, &[index], value).unwrap();
            function.continue_with(&[]);
            let body = function.end();
            function.repeat(start, end, step, &[], body).unwrap();
            assert_eq!(restricted_stores(function), [false, true]);
        }
    }

    #[test]
    fn test_function_restrict_tma_stores_condition() {
        // A load in the other branch never follows the store, unlike a load after the condition.
        for after in [false, true] {
            let (mut function, source, target, index, scalar) = views();
            let value = function.full(&[4], ScalarType::F32, 0).unwrap();
            let zero = function.scalar(ScalarType::I32, 0).unwrap();
            let condition = function.compare(ComparisonDirection::LessThan, scalar, zero, Signedness::Signed).unwrap();

            function.begin(&[]);
            function.store(source, &[index], value).unwrap();
            function.yield_with(&[]);
            let then = function.end();

            function.begin(&[]);
            let loaded = function.load(source, &[index]).unwrap();
            function.store(target, &[index], loaded).unwrap();
            function.yield_with(&[]);
            let otherwise = function.end();

            function.branch(condition, then, otherwise, &[]).unwrap();
            if after {
                let loaded = function.load(source, &[index]).unwrap();
                function.store(target, &[index], loaded).unwrap();
            }
            assert_eq!(restricted_stores(function), if after { vec![true, false, false] } else { vec![false, false] });
        }
    }

    #[test]
    fn test_function_order_memory() {
        // Two loads wait on the preceding store without serializing against one another, and the final store waits on
        // both loads.
        let (mut function, source, target, index, _) = views();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        function.store(source, &[index], value).unwrap();
        let source_value = function.load(source, &[index]).unwrap();
        let target_value = function.load(target, &[index]).unwrap();
        let sum = function.add(source_value, target_value).unwrap();
        function.store(target, &[index], sum).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 0.0> : tile<4xf32>
                %6 = store_view_tko weak %5, %0[%2] token = %4 \
                    optimization_hints = #cuda_tile.optimization_hints<default = {allow_tma = false}> : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                %7, %8 = load_view_tko weak %0[%2] token = %6 : \
                    partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<4xf32>, token
                %9 = join_tokens %6, %8 : token
                %10, %11 = load_view_tko weak %1[%2] token = %6 : \
                    partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<4xf32>, token
                %12 = join_tokens %9, %11 : token
                %13 = addf %7, %10 : tile<4xf32>
                %14 = store_view_tko weak %13, %1[%2] token = %12 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_order_memory_loop() {
        // A loop that loads and stores carries both the token of the last operation and the token of the last store.
        let (mut function, source, target, index, _) = views();
        let [start, end, step] = [0, 3, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());

        let counter = function.begin(&[tile(&[], ScalarType::I32)])[0];
        let loaded = function.load(source, &[index]).unwrap();
        let counter = function.integer_to_float(counter, ScalarType::F32, Signedness::Signed).unwrap();
        let sum = function.add(loaded, counter).unwrap();
        function.store(source, &[index], sum).unwrap();
        function.continue_with(&[]);
        let body = function.end();
        function.repeat(start, end, step, &[], body).unwrap();
        let loaded = function.load(source, &[index]).unwrap();
        function.store(target, &[index], loaded).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <i32: 0> : tile<i32>
                %6 = constant <i32: 3> : tile<i32>
                %7 = constant <i32: 1> : tile<i32>
                %19, %20 = for %8 in (%5 to %6, step %7) : \
                    tile<i32> iter_values(%9 = %4, %10 = %4) -> (token, token) {
                  %11, %12 = load_view_tko weak %0[%2] token = %10 : \
                      partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<4xf32>, token
                  %13 = join_tokens %9, %12 : token
                  %14 = itof %8 signed : tile<i32> -> tile<f32>
                  %15 = reshape %14 : tile<f32> -> tile<1xf32>
                  %16 = broadcast %15 : tile<1xf32> -> tile<4xf32>
                  %17 = addf %11, %16 : tile<4xf32>
                  %18 = store_view_tko weak %17, %0[%2] token = %13 \
                      optimization_hints = #cuda_tile.optimization_hints<default = {allow_tma = false}> : \
                      tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                  continue %18, %18 : token, token
                }
                %21, %22 = load_view_tko weak %0[%2] token = %20 : \
                    partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<4xf32>, token
                %23 = join_tokens %19, %22 : token
                %24 = store_view_tko weak %21, %1[%2] token = %23 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_order_memory_loading_loop() {
        // A read-only loop carries just the last operation token. Its loads must stay inside the loop since the runtime
        // bound can be zero.
        let (mut function, source, target, index, end_bound) = views();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        function.store(source, &[index], value).unwrap();
        let [start, step] = [0, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());

        let body = function.begin(&[tile(&[], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        let counter = function.integer_to_float(body[0], ScalarType::F32, Signedness::Signed).unwrap();
        let loaded = function.load(source, &[index]).unwrap();
        let scaled = function.multiply(loaded, counter).unwrap();
        let sum = function.add(body[1], scaled).unwrap();
        function.continue_with(&[sum]);
        let body = function.end();
        let results = function.repeat(start, end_bound, step, &[value], body).unwrap();
        function.store(target, &[index], results[0]).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 0.0> : tile<4xf32>
                %6 = store_view_tko weak %5, %0[%2] token = %4 \
                    optimization_hints = #cuda_tile.optimization_hints<default = {allow_tma = false}> : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                %7 = constant <i32: 0> : tile<i32>
                %8 = constant <i32: 1> : tile<i32>
                %19, %20 = for %9 in (%7 to %3, step %8) : \
                    tile<i32> iter_values(%10 = %5, %11 = %6) -> (tile<4xf32>, token) {
                  %12 = itof %9 signed : tile<i32> -> tile<f32>
                  %13, %14 = load_view_tko weak %0[%2] token = %6 : \
                      partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<4xf32>, token
                  %15 = join_tokens %11, %14 : token
                  %16 = reshape %12 : tile<f32> -> tile<1xf32>
                  %17 = broadcast %16 : tile<1xf32> -> tile<4xf32>
                  %18 = fma %13, %17, %10 : tile<4xf32>
                  continue %18, %15 : tile<4xf32>, token
                }
                %21 = store_view_tko weak %19, %1[%2] token = %20 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_order_memory_condition() {
        // When only one branch stores, both branches yield both tokens so subsequent loads wait on the conditional
        // store.
        let (mut function, source, target, index, scalar) = views();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        let zero = function.scalar(ScalarType::I32, 0).unwrap();
        let condition = function.compare(ComparisonDirection::LessThan, scalar, zero, Signedness::Signed).unwrap();

        function.begin(&[]);
        function.store(source, &[index], value).unwrap();
        function.yield_with(&[]);
        let then = function.end();

        function.begin(&[]);
        function.yield_with(&[]);
        let otherwise = function.end();

        function.branch(condition, then, otherwise, &[]).unwrap();
        let loaded = function.load(source, &[index]).unwrap();
        function.store(target, &[index], loaded).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 0.0> : tile<4xf32>
                %6 = constant <i32: 0> : tile<i32>
                %7 = cmpi less_than %3, %6, signed : tile<i32> -> tile<i1>
                %9, %10 = if %7 -> (token, token) {
                  %8 = store_view_tko weak %5, %0[%2] token = %4 \
                      optimization_hints = #cuda_tile.optimization_hints<default = {allow_tma = false}> : \
                      tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                  yield %8, %8 : token, token
                } else {
                  yield %4, %4 : token, token
                }
                %11, %12 = load_view_tko weak %0[%2] token = %10 : \
                    partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<4xf32>, token
                %13 = join_tokens %9, %12 : token
                %14 = store_view_tko weak %11, %1[%2] token = %13 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_fuse_multiply_add() {
        // A single rounding keeps the sum finite even though the product alone would overflow.
        let [left, right, accumulator] = [f32::MAX, 2.0, -f32::MAX];
        assert_eq!(left * right + accumulator, f32::INFINITY);
        assert_eq!(left.mul_add(right, accumulator), f32::MAX);

        let (mut function, _, target, index, _) = views();
        let [left, right, accumulator] = [left, right, accumulator]
            .map(|value| function.full(&[4], ScalarType::F32, value.to_bits() as u64).unwrap());

        // Give each sum and difference its own product so that all four operand orders qualify for fusion.
        let product = function.multiply(left, right).unwrap();
        let sum = function.add(product, accumulator).unwrap();
        let product = function.multiply(left, right).unwrap();
        let reversed_sum = function.add(accumulator, product).unwrap();
        let product = function.multiply(left, right).unwrap();
        let difference = function.subtract(product, accumulator).unwrap();
        let product = function.multiply(left, right).unwrap();
        let reversed_difference = function.subtract(accumulator, product).unwrap();
        for value in [sum, reversed_sum, difference, reversed_difference] {
            function.store(target, &[index], value).unwrap();
        }

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 340282346638528860000000000000000000000.0> : tile<4xf32>
                %6 = constant <f32: 2.0> : tile<4xf32>
                %7 = constant <f32: -340282346638528860000000000000000000000.0> : tile<4xf32>
                %8 = fma %5, %6, %7 : tile<4xf32>
                %9 = fma %5, %6, %7 : tile<4xf32>
                %10 = negf %7 : tile<4xf32>
                %11 = fma %5, %6, %10 : tile<4xf32>
                %12 = negf %5 : tile<4xf32>
                %13 = fma %12, %6, %7 : tile<4xf32>
                %14 = store_view_tko weak %8, %1[%2] token = %4 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                %15 = store_view_tko weak %9, %1[%2] token = %14 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                %16 = store_view_tko weak %11, %1[%2] token = %15 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                %17 = store_view_tko weak %13, %1[%2] token = %16 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_fuse_multiply_add_shared_products() {
        let (mut function, _, target, index, _) = views();
        let [left, right, factor] =
            [1.0f32, 2.0, 3.0].map(|value| function.full(&[4], ScalarType::F32, value.to_bits() as u64).unwrap());

        // Storing the product keeps its separate rounding. A single-use product on the right can still fuse.
        let shared = function.multiply(left, right).unwrap();
        let unfused_sum = function.add(shared, left).unwrap();
        function.store(target, &[index], shared).unwrap();
        let product = function.multiply(right, factor).unwrap();
        let fused_sum = function.add(shared, product).unwrap();
        let product = function.multiply(right, factor).unwrap();
        let fused_difference = function.subtract(shared, product).unwrap();

        // Both uses in one sum count, and integer arithmetic never contracts.
        let product = function.multiply(left, right).unwrap();
        let doubled = function.add(product, product).unwrap();
        let integers = function.full(&[4], ScalarType::I32, 3).unwrap();
        let product = function.multiply(integers, integers).unwrap();
        let sum = function.add(product, integers).unwrap();
        let converted_sum = function.integer_to_float(sum, ScalarType::F32, Signedness::Signed).unwrap();
        for value in [unfused_sum, fused_sum, fused_difference, doubled, converted_sum] {
            function.store(target, &[index], value).unwrap();
        }

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 1.0> : tile<4xf32>
                %6 = constant <f32: 2.0> : tile<4xf32>
                %7 = constant <f32: 3.0> : tile<4xf32>
                %8 = mulf %5, %6 : tile<4xf32>
                %9 = addf %8, %5 : tile<4xf32>
                %10 = store_view_tko weak %8, %1[%2] token = %4 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                %11 = fma %6, %7, %8 : tile<4xf32>
                %12 = negf %6 : tile<4xf32>
                %13 = fma %12, %7, %8 : tile<4xf32>
                %14 = mulf %5, %6 : tile<4xf32>
                %15 = addf %14, %14 : tile<4xf32>
                %16 = constant <i32: 3> : tile<4xi32>
                %17 = muli %16, %16 : tile<4xi32>
                %18 = addi %17, %16 : tile<4xi32>
                %19 = itof %18 signed : tile<4xi32> -> tile<4xf32>
                %20 = store_view_tko weak %9, %1[%2] token = %10 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                %21 = store_view_tko weak %11, %1[%2] token = %20 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                %22 = store_view_tko weak %13, %1[%2] token = %21 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                %23 = store_view_tko weak %15, %1[%2] token = %22 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                %24 = store_view_tko weak %19, %1[%2] token = %23 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_fuse_multiply_add_matrix_products() {
        let (mut function, _, target, index, _) = views();
        let zero = function.full(&[2, 2], ScalarType::F32, 0).unwrap();
        let factor = function.full(&[2, 2], ScalarType::BF16, 0x3f80).unwrap();
        let [start, end, step] = [0, 3, 1].map(|value| function.scalar(ScalarType::I32, value).unwrap());
        let matrix = tile(&[2, 2], ScalarType::F32);
        let arguments = function.begin(&[tile(&[], ScalarType::I32), matrix.clone(), matrix.clone(), matrix]);

        // The shared product must round separately even though both sums update their own carry.
        let shared = function.matrix_product(factor, factor, &[2, 2], ScalarType::F32).unwrap();
        let first = function.add(arguments[1], shared).unwrap();
        let second = function.add(shared, arguments[2]).unwrap();

        // An explicit multiply-accumulate keeps its addend, even when its only use is a loop update.
        let explicit = function.multiply_matrices(factor, factor, arguments[1]).unwrap();
        let third = function.add(arguments[3], explicit).unwrap();
        function.continue_with(&[first, second, third]);
        let body = function.end();

        let sums = function.repeat(start, end, step, &[zero; 3], body).unwrap();
        let total = function.add(sums[0], sums[1]).unwrap();
        let total = function.add(total, sums[2]).unwrap();
        let result = function.reshape(total, &[4]).unwrap();
        function.store(target, &[index], result).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 0.0> : tile<2x2xf32>
                %6 = constant <bf16: 1.0> : tile<2x2xbf16>
                %7 = constant <i32: 0> : tile<i32>
                %8 = constant <i32: 3> : tile<i32>
                %9 = constant <i32: 1> : tile<i32>
                %10 = constant <f32: 0.0> : tile<2x2xf32>
                %11 = mmaf %6, %6, %10 : tile<2x2xbf16>, tile<2x2xbf16>, tile<2x2xf32>
                %20, %21, %22 = for %12 in (%7 to %8, step %9) : tile<i32> iter_values(%13 = %5, %14 = %5, %15 = %5) \
                    -> (tile<2x2xf32>, tile<2x2xf32>, tile<2x2xf32>) {
                  %16 = addf %13, %11 : tile<2x2xf32>
                  %17 = addf %11, %14 : tile<2x2xf32>
                  %18 = mmaf %6, %6, %13 : tile<2x2xbf16>, tile<2x2xbf16>, tile<2x2xf32>
                  %19 = addf %15, %18 : tile<2x2xf32>
                  continue %16, %17, %19 : tile<2x2xf32>, tile<2x2xf32>, tile<2x2xf32>
                }
                %23 = addf %20, %21 : tile<2x2xf32>
                %24 = addf %23, %22 : tile<2x2xf32>
                %25 = reshape %24 : tile<2x2xf32> -> tile<4xf32>
                %26 = store_view_tko weak %25, %1[%2] token = %4 : tile<4xf32>, partition_view<tile=(4), \
                    tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_function_hoist_loop_invariants() {
        // Constants and pure operations independent of all loops move ahead of the outer loop, pure operations
        // depending on the outer counter move ahead of the inner loop, and operations inside condition branches
        // stay in place.
        let (mut function, _, target, index, _) = views();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        let [start, end, step] = [0, 3, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());

        let outer = function.begin(&[tile(&[], ScalarType::I32)])[0];
        let inner = function.begin(&[tile(&[], ScalarType::I32)])[0];
        let exponential = function.exp(value).unwrap();
        let scale = function.integer_to_float(outer, ScalarType::F32, Signedness::Signed).unwrap();
        let scaled = function.multiply(exponential, scale).unwrap();
        let zero = function.scalar(ScalarType::I32, 0).unwrap();
        let first_iteration = function.compare(ComparisonDirection::Equal, inner, zero, Signedness::Signed).unwrap();

        function.begin(&[]);
        let negated = function.negate(value).unwrap();
        function.yield_with(&[negated]);
        let then = function.end();

        function.begin(&[]);
        function.yield_with(&[scaled]);
        let otherwise = function.end();

        let chosen = function.branch(first_iteration, then, otherwise, &[tile(&[4], ScalarType::F32)]).unwrap();
        function.store(target, &[index], chosen[0]).unwrap();
        function.continue_with(&[]);
        let body = function.end();
        function.repeat(start, end, step, &[], body).unwrap();

        function.continue_with(&[]);
        let body = function.end();
        function.repeat(start, end, step, &[], body).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 0.0> : tile<4xf32>
                %6 = constant <i32: 0> : tile<i32>
                %7 = constant <i32: 3> : tile<i32>
                %8 = constant <i32: 1> : tile<i32>
                %9 = exp %5 {rounding_mode = 5} : tile<4xf32>
                %10 = constant <i32: 0> : tile<i32>
                %24 = for %11 in (%6 to %7, step %8) : tile<i32> iter_values(%12 = %4) -> (token) {
                  %13 = itof %11 signed : tile<i32> -> tile<f32>
                  %14 = reshape %13 : tile<f32> -> tile<1xf32>
                  %15 = broadcast %14 : tile<1xf32> -> tile<4xf32>
                  %16 = mulf %9, %15 : tile<4xf32>
                  %23 = for %17 in (%6 to %7, step %8) : tile<i32> iter_values(%18 = %12) -> (token) {
                    %19 = cmpi equal %17, %10, signed : tile<i32> -> tile<i1>
                    %21 = if %19 -> (tile<4xf32>) {
                      %20 = negf %5 : tile<4xf32>
                      yield %20 : tile<4xf32>
                    } else {
                      yield %16 : tile<4xf32>
                    }
                    %22 = store_view_tko weak %21, %1[%2] token = %18 : \
                        tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    continue %22 : token
                  }
                  continue %23 : token
                }
            "},
        );
    }

    #[test]
    fn test_function_hoist_loop_invariants_assume() {
        // The assumptions hold only when the loop executes at least once.
        let (mut function, _, target, index, value) = views();
        let [start, step] = [0, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());

        function.begin(&[tile(&[], ScalarType::I32)]);
        let non_negative = function.assume_non_negative(value).unwrap();
        let divisible = function.assume_divisible_by(non_negative, 4).unwrap();
        let converted = function.integer_to_float(divisible, ScalarType::F32, Signedness::Signed).unwrap();
        let broadcast = function.broadcast(converted, &[4]).unwrap();
        function.store(target, &[index], broadcast).unwrap();
        function.continue_with(&[]);
        let body = function.end();
        function.repeat(start, value, step, &[], body).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <i32: 0> : tile<i32>
                %6 = constant <i32: 1> : tile<i32>
                %15 = for %7 in (%5 to %3, step %6) : tile<i32> iter_values(%8 = %4) -> (token) {
                  %9 = assume bounded<0, ?>, %3 : tile<i32>
                  %10 = assume div_by<4>, %9 : tile<i32>
                  %11 = itof %10 signed : tile<i32> -> tile<f32>
                  %12 = reshape %11 : tile<f32> -> tile<1xf32>
                  %13 = broadcast %12 : tile<1xf32> -> tile<4xf32>
                  %14 = store_view_tko weak %13, %1[%2] token = %8 : \
                      tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                  continue %14 : token
                }
            "},
        );
    }

    #[test]
    fn test_function_hoist_loop_invariants_dependent_bounds_and_nested_if() {
        // An inner loop whose `end` bound depends on the outer loop's induction variable must stay inside the outer
        // loop to preserve SSA dominance.
        let (mut function, _, target, index, _) = views();
        let initial = function.full(&[4], ScalarType::F32, 0).unwrap();
        let one = function.full(&[4], ScalarType::F32, 1.0f32.to_bits() as u64).unwrap();
        let [start, end, step] = [0, 4, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());

        let outer_arguments = function.begin(&[tile(&[], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        let inner_arguments = function.begin(&[tile(&[], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        let next_inner = function.add(inner_arguments[1], one).unwrap();
        function.continue_with(&[next_inner]);
        let inner_body = function.end();
        let inner_results = function.repeat(start, outer_arguments[0], step, &[initial], inner_body).unwrap();

        let next_outer = function.add(outer_arguments[1], inner_results[0]).unwrap();
        function.continue_with(&[next_outer]);
        let outer_body = function.end();
        let outer_results = function.repeat(start, end, step, &[initial], outer_body).unwrap();
        function.store(target, &[index], outer_results[0]).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <f32: 0.0> : tile<4xf32>
                %6 = constant <f32: 1.0> : tile<4xf32>
                %7 = constant <i32: 0> : tile<i32>
                %8 = constant <i32: 4> : tile<i32>
                %9 = constant <i32: 1> : tile<i32>
                %17 = for %10 in (%7 to %8, step %9) : tile<i32> iter_values(%11 = %5) -> (tile<4xf32>) {
                  %15 = for %12 in (%7 to %10, step %9) : tile<i32> iter_values(%13 = %5) -> (tile<4xf32>) {
                    %14 = addf %13, %6 : tile<4xf32>
                    continue %14 : tile<4xf32>
                  }
                  %16 = addf %11, %15 : tile<4xf32>
                  continue %16 : tile<4xf32>
                }
                %18 = store_view_tko weak %17, %1[%2] token = %4 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );

        // An operation that uses the outer loop counter can move from the inner loop into its enclosing branch. That
        // dependency keeps the branch inside the outer loop.
        let (mut function, _, target, index, flag) = views();
        let zero = function.scalar(ScalarType::I32, 0).unwrap();
        let condition = function.compare(ComparisonDirection::NotEqual, flag, zero, Signedness::Signed).unwrap();
        let initial = function.full(&[4], ScalarType::F32, 0).unwrap();
        let [start, end, step] = [0, 3, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());

        let outer = function.begin(&[tile(&[], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        function.begin(&[]);
        let inner = function.begin(&[tile(&[], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        let outer_float = function.integer_to_float(outer[0], ScalarType::F32, Signedness::Signed).unwrap();
        let accumulator = function.add(inner[1], outer_float).unwrap();
        function.continue_with(&[accumulator]);
        let inner_body = function.end();
        let inner_results = function.repeat(start, end, step, &[initial], inner_body).unwrap();
        function.yield_with(&[inner_results[0]]);
        let then_branch = function.end();

        function.begin(&[]);
        function.yield_with(&[initial]);
        let else_branch = function.end();

        let branched = function.branch(condition, then_branch, else_branch, &[tile(&[4], ScalarType::F32)]).unwrap();
        let sum = function.add(outer[1], branched[0]).unwrap();
        function.continue_with(&[sum]);
        let outer_body = function.end();
        let outer_results = function.repeat(start, end, step, &[initial], outer_body).unwrap();
        function.store(target, &[index], outer_results[0]).unwrap();

        assert_eq!(
            finished(function),
            indoc! {"
                %4 = make_token : token
                %5 = constant <i32: 0> : tile<i32>
                %6 = cmpi not_equal %3, %5, signed : tile<i32> -> tile<i1>
                %7 = constant <f32: 0.0> : tile<4xf32>
                %8 = constant <i32: 0> : tile<i32>
                %9 = constant <i32: 3> : tile<i32>
                %10 = constant <i32: 1> : tile<i32>
                %22 = for %11 in (%8 to %9, step %10) : tile<i32> iter_values(%12 = %7) -> (tile<4xf32>) {
                  %20 = if %6 -> (tile<4xf32>) {
                    %13 = itof %11 signed : tile<i32> -> tile<f32>
                    %14 = reshape %13 : tile<f32> -> tile<1xf32>
                    %15 = broadcast %14 : tile<1xf32> -> tile<4xf32>
                    %19 = for %16 in (%8 to %9, step %10) : tile<i32> iter_values(%17 = %7) -> (tile<4xf32>) {
                      %18 = addf %17, %15 : tile<4xf32>
                      continue %18 : tile<4xf32>
                    }
                    yield %19 : tile<4xf32>
                  } else {
                    yield %7 : tile<4xf32>
                  }
                  %21 = addf %12, %20 : tile<4xf32>
                  continue %21 : tile<4xf32>
                }
                %23 = store_view_tko weak %22, %1[%2] token = %4 : \
                    tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
            "},
        );
    }

    #[test]
    fn test_element_type() {
        for (data_type, expected) in [
            (DataType::Boolean, Some(ScalarType::I1)),
            (DataType::I8, Some(ScalarType::I8)),
            (DataType::I16, Some(ScalarType::I16)),
            (DataType::I32, Some(ScalarType::I32)),
            (DataType::I64, Some(ScalarType::I64)),
            (DataType::U8, Some(ScalarType::I8)),
            (DataType::U16, Some(ScalarType::I16)),
            (DataType::U32, Some(ScalarType::I32)),
            (DataType::U64, Some(ScalarType::I64)),
            (DataType::F4E2M1FN, None),
            (DataType::F8E4M3FN, Some(ScalarType::F8E4M3FN)),
            (DataType::F8E5M2, Some(ScalarType::F8E5M2)),
            (DataType::BF16, Some(ScalarType::BF16)),
            (DataType::F16, Some(ScalarType::F16)),
            (DataType::F32, Some(ScalarType::F32)),
            (DataType::F64, Some(ScalarType::F64)),
        ] {
            assert_eq!(element_type(data_type), expected);
        }
    }

    #[test]
    fn test_scalar_bits() {
        assert_eq!(scalar_bits(ScalarType::I1), 1);
        assert_eq!(scalar_bits(ScalarType::I4), 4);
        assert_eq!(scalar_bits(ScalarType::I32), 32);
        assert_eq!(scalar_bits(ScalarType::TF32), 32);
        assert_eq!(scalar_bits(ScalarType::F8E4M3FN), 8);
        assert_eq!(scalar_bits(ScalarType::F4E2M1FN), 4);
    }

    #[test]
    fn test_tile() {
        let expected = TileType { shape: vec![2, 4], element_type: TileElementType::Scalar(ScalarType::F32) };
        assert_eq!(tile(&[2, 4], ScalarType::F32), Type::Tile(expected));
    }

    #[test]
    fn test_pointer() {
        let pointee = Box::new(PointerType { pointee: ScalarType::F32 });
        let expected = TileType { shape: vec![], element_type: TileElementType::Pointer(pointee) };
        assert_eq!(pointer(ScalarType::F32), Type::Tile(expected));
    }

    #[test]
    fn test_validate_module() {
        let (mut function, _) = Function::new(vec![tile(&[4], ScalarType::F8E4M3FN)]);
        function.float_to_float(Value(0), ScalarType::F16).unwrap();
        let entry = function.blocks.pop().unwrap();
        let module = function.module(&entry, "kernel", None, None).unwrap();
        validate_module(&module, "sm_90", BytecodeVersion::V13_3).unwrap();
        assert!(matches!(
            validate_module(&module, "sm_80", BytecodeVersion::V13_3),
            Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason }) if reason.contains("sm_90"),
        ));
    }

    #[test]
    fn test_bytecode() {
        let module = || {
            let (mut function, source, target, index, _) = views();
            let loaded = function.load(source, &[index]).unwrap();
            function.store(target, &[index], loaded).unwrap();
            finish(function).unwrap()
        };
        let encoded = bytecode(&module(), BytecodeVersion::V13_3).unwrap();
        assert_eq!(&encoded[..8], b"\x7fTileIR\0");
        assert_eq!(&encoded[8..12], &[13, 3, 0, 0]);
        assert_eq!(encoded, bytecode(&module(), BytecodeVersion::V13_3).unwrap());
    }

    #[test]
    fn test_common_shape() {
        assert_eq!(common_shape(&[], &[]).unwrap(), Vec::<i64>::new());
        assert_eq!(common_shape(&[], &[4]).unwrap(), vec![4]);
        assert_eq!(common_shape(&[4, 1], &[8]).unwrap(), vec![4, 8]);
        assert_eq!(common_shape(&[2, 1, 4], &[3, 1]).unwrap(), vec![2, 3, 4]);
        assert_eq!(
            failure(common_shape(&[4], &[8])),
            "malformed Tile IR: elementwise operations require operands of broadcastable shapes",
        );
    }

    #[test]
    fn test_signedness_attribute() {
        assert_eq!(signedness_attribute(Signedness::Unsigned), Attribute::i32(0));
        assert_eq!(signedness_attribute(Signedness::Signed), Attribute::i32(1));
    }
}
