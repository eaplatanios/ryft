//! Typed construction of Tile IR for the cuTile lowering.
//!
//! [`Function`] records the entry function of one Tile IR module. Each of its functions appends one operation to the
//! block under construction, derives the result type from the operand types, and returns the result value, so that a
//! caller states only what the operands do not determine. The attribute encodings are the ones that the cuTile
//! Python frontend writes for the same operations, because the lowering is qualified against the machine code that
//! `tileiras` generates for the output of that frontend.
//!
//! Tile IR integers carry no sign. An operation whose result depends on the sign takes a [`Signedness`], and I32
//! shape arguments, block indices, and dimension values are all signed.
//!
//! Elementwise operations broadcast their operands to one shape the way the frontend does, with a reshape that
//! prepends unit axes followed by a broadcast, and they emit neither when an operand already has that shape.
//!
//! Control flow nests blocks. [`Function::begin`] opens a block, which then receives the appended operations until
//! [`Function::end`] closes it and returns it for the operation that owns it.
//!
//! # Passes
//!
//! `tileiras` generates different code for modules that differ only in operations that it removes or merges itself,
//! so [`Function::finish`] applies the passes of the frontend that decide what reaches it, in the order of the
//! frontend.
//!
//!   1. **Dead code elimination** keeps stores and whatever they depend on. It removes unused loads, unused loops and
//!      conditions that store nothing, and unused loop-carried values and condition results.
//!   2. **Token ordering** then orders the remaining memory operations, which Tile IR orders only through tokens. A
//!      caller therefore states no ordering. All parameters may alias one another, so one pair of tokens orders
//!      every access. A load waits for the last store and is then joined into the token of the last
//!      operation, and a store waits for the last operation and becomes both. A loop or a condition that accesses
//!      memory carries the token of the last operation after its other values, followed by the token of the last
//!      store when it stores.
//!   3. **Multiply-add fusion** replaces a floating-point sum or difference with a product that has no other use by
//!      one fused operation.
//!   4. **Loop-invariant code motion** moves the pure operations of a loop body whose operands are defined outside of
//!      the loop in front of the loop.
//!   5. Dead code elimination runs again and removes the tokens that nothing waits for.
//!
//! The frontend also splits a loop whose body is one condition on its induction variable. The lowering never
//! compares an induction variable directly, so that pass has nothing to do here.

use std::collections::{HashMap, HashSet};

use cutile_ir::builder::{OpBuilder, append_op, build_single_block_region};
use cutile_ir::bytecode::{BytecodeVersion, Opcode, write_bytecode_version};
use cutile_ir::ir::{
    Attribute, BlockId, Bounded, DYNAMIC, DenseElements, DivBy, FuncType, Location, Module, PaddingValue,
    PartitionViewType, PointerType, ScalarType, TensorViewType, TileElementType, TileType, Type,
};
use ryft_core::{ComparisonDirection, DataType};

use crate::kernels::cutile::Error;

// TODO(eaplatanios): Review this module.

/// Interpretation of the operands of an integer operation whose result depends on their sign.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Signedness {
    /// Operands are unsigned integers.
    Unsigned,

    /// Operands are two's complement signed integers.
    Signed,
}

impl Signedness {
    /// Returns the Tile IR attribute that selects this interpretation.
    fn attribute(self) -> Attribute {
        Attribute::i32(match self {
            Self::Unsigned => 0,
            Self::Signed => 1,
        })
    }
}

/// Reduction of a tile along one axis.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Reduction {
    /// Sum of the elements.
    Sum,

    /// Maximum of the elements.
    Maximum,

    /// Minimum of the elements.
    Minimum,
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
}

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

    /// Nested blocks of a loop, a condition, or a reduction.
    blocks: Vec<Block>,
}

/// Memory access of an operation or of the operations nested in it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Access {
    /// No access.
    None,

    /// Loads only.
    Load,

    /// At least one store.
    Store,
}

/// Tokens that order the next memory operation.
#[derive(Copy, Clone)]
struct Tokens {
    /// Token that is ready once every memory operation so far has completed.
    last_operation: Value,

    /// Token that is ready once every store so far has completed.
    last_store: Value,
}

/// Entry function of a Tile IR module under construction.
pub(super) struct Function {
    /// Type of every value.
    types: Vec<Type>,

    /// Blocks under construction, from the entry block to the innermost nested one, which receives appended
    /// operations.
    blocks: Vec<Block>,

    /// Number of operations recorded so far.
    operations: usize,
}

impl Function {
    /// Starts a function with one argument per type in `inputs` and returns it together with its argument values.
    pub(super) fn new(inputs: Vec<Type>) -> (Self, Vec<Value>) {
        let arguments = (0..inputs.len()).map(Value).collect::<Vec<_>>();
        let entry = Block { arguments: arguments.clone(), operations: vec![] };
        (Self { types: inputs, blocks: vec![entry], operations: 0 }, arguments)
    }

    /// Appends the assumption that the integer `value` is a multiple of `divisor` and returns the constrained value.
    pub(super) fn assume_divisible_by(&mut self, value: Value, divisor: u64) -> Value {
        self.assume(value, Attribute::DivBy(DivBy { divisor, every: None, along: None }))
    }

    /// Appends the assumption that the integer `value` is not negative and returns the constrained value.
    pub(super) fn assume_non_negative(&mut self, value: Value) -> Value {
        self.assume(value, Attribute::Bounded(Bounded { lb: Some(0), ub: None }))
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
        let r#type =
            TensorViewType { element_type: element, shape: vec![DYNAMIC; extents.len()], strides: strides.to_vec() };
        let operands = [&[pointer], extents].concat();
        let attributes = vec![("operandSegmentSizes", operand_segments(&[1, extents.len(), 0]))];
        Ok(self.append(Opcode::MakeTensorView, operands, vec![Type::TensorView(r#type)], attributes)[0])
    }

    /// Appends a view of the tensor view `view` as a grid of tiles with shape `tile_shape`. Elements of a tile that
    /// lie outside the array read as `padding`, and reading them without a padding value is undefined.
    pub(super) fn partition_view(
        &mut self,
        view: Value,
        tile_shape: &[i32],
        padding: Option<PaddingValue>,
    ) -> Result<Value, Error> {
        let Type::TensorView(tensor_view) = self.r#type(view) else {
            return Err(invalid("partition views require a tensor view"));
        };
        if tile_shape.len() != tensor_view.shape.len() {
            return Err(invalid("partition views require one tile extent per array axis"));
        }
        let r#type = PartitionViewType {
            tile_shape: tile_shape.to_vec(),
            tensor_view: tensor_view.clone(),
            dim_map: (0..tile_shape.len() as i32).collect(),
            padding_value: padding,
        };
        Ok(self.append(Opcode::MakePartitionView, vec![view], vec![Type::PartitionView(r#type)], vec![])[0])
    }

    /// Appends a weakly ordered load of the tile at grid position `indices` of the partition view `view`.
    pub(super) fn load(&mut self, view: Value, indices: &[Value]) -> Result<Value, Error> {
        let tile = self.partition_tile(view, indices.len())?;
        let attributes = vec![("memory_ordering_semantics", Attribute::i32(0))];
        Ok(self.append(Opcode::LoadViewTko, [&[view], indices].concat(), vec![tile], attributes)[0])
    }

    /// Appends a weakly ordered store of `tile` at grid position `indices` of the partition view `view`.
    pub(super) fn store(&mut self, view: Value, indices: &[Value], tile: Value) -> Result<(), Error> {
        if self.partition_tile(view, indices.len())? != *self.r#type(tile) {
            return Err(invalid("stores require a tile of the partition view"));
        }
        let attributes = vec![("memory_ordering_semantics", Attribute::i32(0))];
        self.append(Opcode::StoreViewTko, [&[tile, view], indices].concat(), vec![], attributes);
        Ok(())
    }

    /// Appends a scalar constant with element type `element` whose value has the low bits of `bits` that the type
    /// holds. A floating-point constant takes the bits of its encoding, which preserves every NaN payload.
    pub(super) fn scalar(&mut self, element: ScalarType, bits: u64) -> Result<Value, Error> {
        self.full(&[], element, bits)
    }

    /// Appends a constant tile of the given shape whose elements all have the value that [`Self::scalar`] encodes.
    pub(super) fn full(&mut self, shape: &[i64], element: ScalarType, bits: u64) -> Result<Value, Error> {
        let width = match element {
            ScalarType::I1 | ScalarType::I8 => 1,
            ScalarType::I16 | ScalarType::F16 | ScalarType::BF16 => 2,
            ScalarType::I32 | ScalarType::F32 => 4,
            ScalarType::I64 | ScalarType::F64 => 8,
            _ => return Err(invalid("constants require an integer or floating-point element type")),
        };
        // The frontend encodes a true Boolean with all bits set.
        let bits = if element == ScalarType::I1 && bits != 0 { u64::MAX } else { bits };
        let count = shape.iter().product::<i64>() as usize;
        let r#type = tile(shape, element);
        let value = DenseElements {
            element_type: r#type.clone(),
            shape: shape.to_vec(),
            data: bits.to_le_bytes()[..width].repeat(count),
        };
        let attributes = vec![("value", Attribute::DenseElements(value))];
        Ok(self.append(Opcode::Constant, vec![], vec![r#type], attributes)[0])
    }

    /// Appends the tile of shape `[extent]` that holds `0, 1, .., extent - 1` as integers of type `element`.
    pub(super) fn iota(&mut self, extent: i64, element: ScalarType) -> Value {
        self.append(Opcode::Iota, vec![], vec![tile(&[extent], element)], vec![])[0]
    }

    /// Appends the indices of the executing block along the three axes of the launch grid, as signed I32 scalars.
    pub(super) fn block_index(&mut self) -> [Value; 3] {
        let results = self.append(Opcode::GetTileBlockId, vec![], vec![tile(&[], ScalarType::I32); 3], vec![]);
        [results[0], results[1], results[2]]
    }

    /// Appends a tile with the elements of `value` in the same order and the given shape, or returns `value` when it
    /// already has that shape.
    pub(super) fn reshape(&mut self, value: Value, shape: &[i64]) -> Result<Value, Error> {
        let source = self.tile_type(value)?.clone();
        if source.shape == shape {
            return Ok(value);
        }
        if source.shape.iter().product::<i64>() != shape.iter().product::<i64>() {
            return Err(invalid("reshapes preserve the element count"));
        }
        let r#type = Type::Tile(TileType { shape: shape.to_vec(), element_type: source.element_type });
        Ok(self.append(Opcode::Reshape, vec![value], vec![r#type], vec![])[0])
    }

    /// Appends the broadcast of `value` to `shape`, which repeats it along the leading axes that it lacks and along
    /// its axes of extent one, or returns `value` when it already has that shape.
    pub(super) fn broadcast(&mut self, value: Value, shape: &[i64]) -> Result<Value, Error> {
        let source = self.tile_type(value)?.clone();
        let missing = shape.len().checked_sub(source.shape.len());
        let Some(missing) = missing.filter(|&missing| {
            source.shape.iter().zip(&shape[missing..]).all(|(source, target)| source == target || *source == 1)
        }) else {
            return Err(invalid("broadcasts require a shape that the operand shape extends to"));
        };
        let expanded = [vec![1; missing], source.shape].concat();
        let value = self.reshape(value, &expanded)?;
        if expanded == shape {
            return Ok(value);
        }
        let r#type = Type::Tile(TileType { shape: shape.to_vec(), element_type: source.element_type });
        Ok(self.append(Opcode::Broadcast, vec![value], vec![r#type], vec![])[0])
    }

    /// Appends the tile whose axis `axis` is axis `permutation[axis]` of `value`.
    pub(super) fn permute(&mut self, value: Value, permutation: &[usize]) -> Result<Value, Error> {
        let source = self.tile_type(value)?.clone();
        let mut seen = vec![false; source.shape.len()];
        for &axis in permutation {
            if axis >= seen.len() || std::mem::replace(&mut seen[axis], true) {
                return Err(invalid("permutations name every axis once"));
            }
        }
        if permutation.len() != seen.len() {
            return Err(invalid("permutations name every axis once"));
        }
        let shape = permutation.iter().map(|&axis| source.shape[axis]).collect();
        let r#type = Type::Tile(TileType { shape, element_type: source.element_type });
        let permutation = permutation.iter().map(|&axis| axis as i32).collect();
        let attributes = vec![("permutation", Attribute::DenseI32Array(permutation))];
        Ok(self.append(Opcode::Permute, vec![value], vec![r#type], attributes)[0])
    }

    /// Appends the reinterpretation of the bits of `value` as elements of type `element`, which must have the width
    /// of the element type of `value`.
    pub(super) fn bitcast(&mut self, value: Value, element: ScalarType) -> Result<Value, Error> {
        let (shape, _) = self.scalar_tile(value)?;
        Ok(self.append(Opcode::Bitcast, vec![value], vec![tile(&shape, element)], vec![])[0])
    }

    /// Appends the conversion of the integer tile `value` to the wider integer element type `element`, extending
    /// its sign bit when `signedness` is [`Signedness::Signed`] and filling with zeros otherwise.
    pub(super) fn extend(&mut self, value: Value, element: ScalarType, signedness: Signedness) -> Result<Value, Error> {
        let (shape, _) = self.scalar_tile(value)?;
        let attributes = vec![("signedness", signedness.attribute())];
        Ok(self.append(Opcode::ExtI, vec![value], vec![tile(&shape, element)], attributes)[0])
    }

    /// Appends the conversion of the integer tile `value` to the narrower integer element type `element`, which
    /// keeps the low bits.
    pub(super) fn truncate(&mut self, value: Value, element: ScalarType) -> Result<Value, Error> {
        let (shape, _) = self.scalar_tile(value)?;
        let attributes = vec![("overflow", Attribute::i32(0))];
        Ok(self.append(Opcode::TruncI, vec![value], vec![tile(&shape, element)], attributes)[0])
    }

    /// Appends the conversion of the integer tile `value`, read with `signedness`, to the floating-point element
    /// type `element`, rounding to the nearest value with ties to even.
    pub(super) fn integer_to_float(
        &mut self,
        value: Value,
        element: ScalarType,
        signedness: Signedness,
    ) -> Result<Value, Error> {
        let (shape, _) = self.scalar_tile(value)?;
        let attributes = vec![("signedness", signedness.attribute()), ("rounding_mode", Attribute::i32(0))];
        Ok(self.append(Opcode::IToF, vec![value], vec![tile(&shape, element)], attributes)[0])
    }

    /// Appends the conversion of the floating-point tile `value` to the floating-point element type `element`,
    /// rounding to the nearest value with ties to even.
    pub(super) fn float_to_float(&mut self, value: Value, element: ScalarType) -> Result<Value, Error> {
        let (shape, _) = self.scalar_tile(value)?;
        let attributes = vec![("rounding_mode", Attribute::i32(0))];
        Ok(self.append(Opcode::FToF, vec![value], vec![tile(&shape, element)], attributes)[0])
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

    /// Appends the elementwise product of two tiles, which wraps for integers and rounds to nearest for
    /// floating-point numbers.
    pub(super) fn multiply(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        self.arithmetic(Opcode::MulI, Opcode::MulF, left, right)
    }

    /// Appends the elementwise quotient of two floating-point tiles, rounded to the nearest value with ties to even.
    pub(super) fn divide(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        if !is_float(self.scalar_tile(left)?.1) {
            return Err(invalid("true division requires floating-point operands"));
        }
        self.binary(Opcode::DivF, left, right, vec![("rounding_mode", Attribute::i32(0))])
    }

    /// Appends the elementwise quotient of two signed integer tiles, rounded toward negative infinity.
    pub(super) fn floor_divide(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        let attributes = vec![("signedness", Signedness::Signed.attribute()), ("rounding", Attribute::i32(2))];
        self.binary(Opcode::DivI, left, right, attributes)
    }

    /// Appends the elementwise remainder of two signed integer tiles. The remainder has the sign of the dividend,
    /// as in C.
    pub(super) fn remainder(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        self.binary(Opcode::RemI, left, right, vec![("signedness", Signedness::Signed.attribute())])
    }

    /// Appends the elementwise negation of a tile, which wraps for integers.
    pub(super) fn negate(&mut self, value: Value) -> Result<Value, Error> {
        let r#type = self.r#type(value).clone();
        if is_float(self.scalar_tile(value)?.1) {
            Ok(self.append(Opcode::NegF, vec![value], vec![r#type], vec![])[0])
        } else {
            Ok(self.append(Opcode::NegI, vec![value], vec![r#type], vec![("overflow", Attribute::i32(0))])[0])
        }
    }

    /// Appends the elementwise exponential of a floating-point tile at full precision.
    pub(super) fn exp(&mut self, value: Value) -> Result<Value, Error> {
        if !is_float(self.scalar_tile(value)?.1) {
            return Err(invalid("exponentials require a floating-point operand"));
        }
        let r#type = self.r#type(value).clone();
        Ok(self.append(Opcode::Exp, vec![value], vec![r#type], vec![("rounding_mode", Attribute::i32(5))])[0])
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
        self.binary(Opcode::AndI, left, right, vec![])
    }

    /// Appends the elementwise disjunction of two integer tiles.
    pub(super) fn or(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        self.binary(Opcode::OrI, left, right, vec![])
    }

    /// Appends the elementwise exclusive disjunction of two integer tiles.
    pub(super) fn xor(&mut self, left: Value, right: Value) -> Result<Value, Error> {
        self.binary(Opcode::XOrI, left, right, vec![])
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
        let [left, right] = self.elementwise([left, right])?;
        let (shape, element) = self.scalar_tile(left)?;
        let predicate = match direction {
            ComparisonDirection::Equal => 0,
            ComparisonDirection::NotEqual => 1,
            ComparisonDirection::LessThan => 2,
            ComparisonDirection::LessThanOrEqual => 3,
            ComparisonDirection::GreaterThan => 4,
            ComparisonDirection::GreaterThanOrEqual => 5,
        };
        let (opcode, qualifier) = if is_float(element) {
            let ordered = direction != ComparisonDirection::NotEqual;
            (Opcode::CmpF, ("comparison_ordering", Attribute::i32(ordered as i64)))
        } else {
            (Opcode::CmpI, ("signedness", signedness.attribute()))
        };
        let attributes = vec![("comparison_predicate", Attribute::i32(predicate)), qualifier];
        Ok(self.append(opcode, vec![left, right], vec![tile(&shape, ScalarType::I1)], attributes)[0])
    }

    /// Appends the elementwise choice between two tiles of one element type, taking the element of `on_true` where
    /// the Boolean tile `condition` holds and the element of `on_false` elsewhere.
    pub(super) fn select(&mut self, condition: Value, on_true: Value, on_false: Value) -> Result<Value, Error> {
        let mut shape = Vec::new();
        for value in [condition, on_true, on_false] {
            shape = common_shape(&shape, &self.tile_type(value)?.shape)?;
        }
        let element = self.tile_type(on_true)?.element_type.clone();
        if self.tile_type(condition)?.element_type != TileElementType::Scalar(ScalarType::I1)
            || self.tile_type(on_false)?.element_type != element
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
    /// An empty reduction yields zero for a sum and the smallest or the largest value of the element type for a
    /// maximum or a minimum.
    pub(super) fn reduce(
        &mut self,
        reduction: Reduction,
        value: Value,
        axis: usize,
        signedness: Signedness,
    ) -> Result<Value, Error> {
        let (mut shape, element) = self.scalar_tile(value)?;
        if axis >= shape.len() {
            return Err(invalid("reductions require an axis of the operand"));
        }
        shape.remove(axis);
        let width = match element {
            ScalarType::I32 => 32,
            ScalarType::I64 => 64,
            _ => 0,
        };
        let identity = match (reduction, is_float(element), signedness) {
            (_, false, _) if width == 0 => {
                return Err(invalid("reductions require I32, I64, or floating-point elements"));
            }
            (Reduction::Sum, true, _) => Attribute::float(0.0, element),
            (Reduction::Maximum, true, _) => Attribute::float(f64::NEG_INFINITY, element),
            (Reduction::Minimum, true, _) => Attribute::float(f64::INFINITY, element),
            (Reduction::Sum, false, _) | (Reduction::Maximum, false, Signedness::Unsigned) => {
                Attribute::int(0, element)
            }
            // The bytecode holds the bits of an integer attribute without sign extension beyond its width.
            (Reduction::Maximum, false, Signedness::Signed) => Attribute::int((1u64 << (width - 1)) as i64, element),
            (Reduction::Minimum, false, Signedness::Signed) => Attribute::int(i64::MAX >> (64 - width), element),
            (Reduction::Minimum, false, Signedness::Unsigned) => {
                Attribute::int((u64::MAX >> (64 - width)) as i64, element)
            }
        };
        let operands = self.begin(&[tile(&[], element), tile(&[], element)]);
        let combined = match reduction {
            Reduction::Sum => self.add(operands[0], operands[1])?,
            Reduction::Maximum => self.maximum(operands[0], operands[1], signedness)?,
            Reduction::Minimum => self.minimum(operands[0], operands[1], signedness)?,
        };
        self.yield_with(&[combined]);
        let body = self.end();
        let attributes = vec![("dim", Attribute::i32(axis as i64)), ("identities", Attribute::Array(vec![identity]))];
        Ok(self.append_nested(Opcode::Reduce, vec![value], vec![tile(&shape, element)], attributes, vec![body])[0])
    }

    /// Appends the sum of the floating-point tile `accumulator` and the matrix product of the floating-point tiles
    /// `left` and `right`.
    pub(super) fn multiply_matrices(&mut self, left: Value, right: Value, accumulator: Value) -> Result<Value, Error> {
        let (left_shape, left_element) = self.scalar_tile(left)?;
        let (right_shape, right_element) = self.scalar_tile(right)?;
        let (shape, element) = self.scalar_tile(accumulator)?;
        if left_shape.len() != 2
            || right_shape.len() != 2
            || left_shape[1] != right_shape[0]
            || shape != [left_shape[0], right_shape[1]]
            || left_element != right_element
            || !is_float(left_element)
            || !is_float(element)
        {
            return Err(invalid("matrix products require conforming floating-point matrices"));
        }
        let r#type = self.r#type(accumulator).clone();
        Ok(self.append(Opcode::MmaF, vec![left, right, accumulator], vec![r#type], vec![])[0])
    }

    /// Appends the pointers that lie `offsets` elements after `pointer`, one per element of the integer tile
    /// `offsets`.
    pub(super) fn offset(&mut self, pointer: Value, offsets: Value) -> Result<Value, Error> {
        let (shape, _) = self.scalar_tile(offsets)?;
        let pointers = self.broadcast(pointer, &shape)?;
        self.pointee(pointers)?;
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
        let attributes = vec![("memory_ordering_semantics", Attribute::i32(0))];
        Ok(self.append(Opcode::LoadPtrTko, vec![pointers, mask, padding], vec![tile(&shape, element)], attributes)[0])
    }

    /// Appends a weakly ordered store of the elements of `value` that the Boolean tile `mask` selects to `pointers`.
    pub(super) fn store_pointers(&mut self, pointers: Value, value: Value, mask: Value) -> Result<(), Error> {
        let (shape, element) = self.pointee(pointers)?;
        let value = self.broadcast(value, &shape)?;
        if *self.r#type(mask) != tile(&shape, ScalarType::I1) || *self.r#type(value) != tile(&shape, element) {
            return Err(invalid("pointer stores require a mask and a value tile with the shape of the pointers"));
        }
        let attributes = vec![("memory_ordering_semantics", Attribute::i32(0))];
        self.append(Opcode::StorePtrTko, vec![pointers, value, mask], vec![], attributes);
        Ok(())
    }

    /// Opens a block whose arguments have the types in `arguments` and returns the argument values. The block
    /// receives the appended operations until [`Self::end`] closes it.
    pub(super) fn begin(&mut self, arguments: &[Type]) -> Vec<Value> {
        let arguments = arguments.iter().map(|r#type| self.value(r#type.clone())).collect::<Vec<_>>();
        self.blocks.push(Block { arguments: arguments.clone(), operations: vec![] });
        arguments
    }

    /// Closes the block that the last [`Self::begin`] opened and returns it, so that the enclosing block receives
    /// the appended operations again.
    pub(super) fn end(&mut self) -> Block {
        debug_assert!(self.blocks.len() > 1);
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

    /// Appends a loop that runs `body` once for every value of a signed I32 counter that goes from `start` up to
    /// but excluding `end` in increments of `step`. The arguments of `body` are the counter followed by one value
    /// per element of `initial`. Each receives the corresponding element of `initial` in the first iteration and
    /// the value that `body` continues with afterwards. The results are the values after the last iteration.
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
        let carried = body.arguments.iter().map(|value| self.r#type(*value).clone()).collect::<Vec<_>>();
        if [start, end, step].iter().any(|value| *self.r#type(*value) != index)
            || carried != [vec![index], types.clone()].concat()
        {
            return Err(invalid("loops require I32 bounds and a body that takes the counter and the carried values"));
        }
        if !self.terminates(&body, Opcode::Continue, &types) {
            return Err(invalid("loop bodies continue with one value per carried value"));
        }
        let operands = [&[start, end, step], initial].concat();
        Ok(self.append_nested(Opcode::For, operands, types, vec![], vec![body]))
    }

    /// Appends a condition that runs `then` when the Boolean scalar `condition` holds and `otherwise` when it does
    /// not. The results are the values that the executed block yields, which have the types in `results`.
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
        if !self.terminates(&then, Opcode::Yield, results) || !self.terminates(&otherwise, Opcode::Yield, results) {
            return Err(invalid("branches yield one value per result"));
        }
        Ok(self.append_nested(Opcode::If, vec![condition], results.to_vec(), vec![], vec![then, otherwise]))
    }

    /// Returns the type of `value`.
    pub(super) fn r#type(&self, value: Value) -> &Type {
        &self.types[value.0]
    }

    /// Returns the shape of the tile `value`.
    pub(super) fn shape(&self, value: Value) -> Result<&[i64], Error> {
        Ok(&self.tile_type(value)?.shape)
    }

    /// Applies the passes of the frontend and yields the verified module, whose entry function is exported as
    /// `symbol`.
    pub(super) fn finish(mut self, symbol: &str) -> Result<Module, Error> {
        debug_assert_eq!(self.blocks.len(), 1);
        let mut entry = self.blocks.pop().unwrap();
        self.eliminate_dead_code(&mut entry);
        self.order_memory(&mut entry);
        self.fuse_multiply_add(&mut entry);
        self.hoist_loop_invariants(&mut entry);
        self.eliminate_dead_code(&mut entry);
        self.module(&entry, symbol)
    }

    /// Returns the verified module whose entry function has the operations of `entry` and is exported as `symbol`.
    fn module(&self, entry: &Block, symbol: &str) -> Result<Module, Error> {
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
        let (entry, _) = OpBuilder::new(Opcode::Entry, Location::Unknown)
            .attr("sym_name", Attribute::String(symbol.into()))
            .attr("function_type", Attribute::Type(Type::Func(FuncType { inputs, results: vec![] })))
            .region(region)
            .build(&mut module);
        module.functions.push(entry);
        module.verify_dominance().map_err(|error| invalid(&error.to_string()))?;
        module.verify_bytecode_indices().map_err(|error| invalid(&error.to_string()))?;
        Ok(module)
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

    /// Appends the assumption that the integer `value` satisfies `predicate` and returns the constrained value.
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

    /// Returns the tile type of `value`.
    fn tile_type(&self, value: Value) -> Result<&TileType, Error> {
        match self.r#type(value) {
            Type::Tile(tile) => Ok(tile),
            _ => Err(invalid("expected a tile")),
        }
    }

    /// Returns the shape and element type of `value`, which must be a tile of scalars.
    fn scalar_tile(&self, value: Value) -> Result<(Vec<i64>, ScalarType), Error> {
        match self.r#type(value) {
            Type::Tile(TileType { shape, element_type: TileElementType::Scalar(element) }) => {
                Ok((shape.clone(), *element))
            }
            _ => Err(invalid("expected a tile of scalars")),
        }
    }

    /// Returns the shape of `pointers` and the element type that they point to.
    fn pointee(&self, pointers: Value) -> Result<(Vec<i64>, ScalarType), Error> {
        match self.r#type(pointers) {
            Type::Tile(TileType { shape, element_type: TileElementType::Pointer(pointer) }) => {
                Ok((shape.clone(), pointer.pointee))
            }
            _ => Err(invalid("expected a tile of pointers")),
        }
    }

    /// Returns the type of the tiles of the partition view `view`, which must take `rank` grid indices.
    fn partition_tile(&self, view: Value, rank: usize) -> Result<Type, Error> {
        let Type::PartitionView(partition) = self.r#type(view) else {
            return Err(invalid("loads and stores require a partition view"));
        };
        if partition.tile_shape.len() != rank {
            return Err(invalid("loads and stores require one grid index per array axis"));
        }
        let shape = partition.tile_shape.iter().map(|&extent| extent as i64).collect::<Vec<_>>();
        Ok(tile(&shape, partition.tensor_view.element_type))
    }

    /// Broadcasts the scalar tiles `values`, which must have one element type, to their common shape.
    fn elementwise<const N: usize>(&mut self, mut values: [Value; N]) -> Result<[Value; N], Error> {
        let element = self.scalar_tile(values[0])?.1;
        let mut shape = Vec::new();
        for value in values {
            let (operand, operand_element) = self.scalar_tile(value)?;
            if operand_element != element {
                return Err(invalid("elementwise operations require operands of one element type"));
            }
            shape = common_shape(&shape, &operand)?;
        }
        for value in &mut values {
            *value = self.broadcast(*value, &shape)?;
        }
        Ok(values)
    }

    /// Appends `integer` over two integer tiles, without an overflow assumption, or `float` over two floating-point
    /// tiles, rounding to the nearest value with ties to even.
    fn arithmetic(&mut self, integer: Opcode, float: Opcode, left: Value, right: Value) -> Result<Value, Error> {
        if is_float(self.scalar_tile(left)?.1) {
            self.binary(float, left, right, vec![("rounding_mode", Attribute::i32(0))])
        } else {
            self.binary(integer, left, right, vec![("overflow", Attribute::i32(0))])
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
        if is_float(self.scalar_tile(left)?.1) {
            self.binary(float, left, right, vec![])
        } else {
            self.binary(integer, left, right, vec![("signedness", signedness.attribute())])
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
        let [left, right] = self.elementwise([left, right])?;
        let r#type = self.r#type(left).clone();
        Ok(self.append(opcode, vec![left, right], vec![r#type], attributes)[0])
    }

    /// Removes the operations of `entry` that no store depends on, together with the loop-carried values and the
    /// condition results that nothing uses. A value depends on the operands of its operation and on the loops and
    /// conditions that enclose it, and a loop or a condition depends on what decides whether its blocks run.
    fn eliminate_dead_code(&self, entry: &mut Block) {
        let mut graph =
            Dependencies { edges: vec![Vec::new(); self.types.len()], controls: HashMap::new(), used: vec![] };
        graph.visit(entry, None, None, None);
        let mut used = vec![false; graph.edges.len()];
        let mut pending = graph.used.clone();
        while let Some(node) = pending.pop() {
            if !std::mem::replace(&mut used[node], true) {
                pending.extend(graph.edges[node].iter().copied().filter(|&dependency| !used[dependency]));
            }
        }
        prune(entry, &used, &graph.controls, &[], &[]);
    }

    /// Orders the memory operations of `entry` with tokens, starting from one token that the entry block makes.
    fn order_memory(&mut self, entry: &mut Block) {
        let token = self.operation(Opcode::MakeToken, vec![], vec![Type::Token], vec![], vec![]);
        let mut tokens = Tokens { last_operation: token.results[0], last_store: token.results[0] };
        self.order_block(entry, &mut tokens, Access::None, Access::None);
        entry.operations.insert(0, token);
    }

    /// Orders the memory operations of `block` after the operations that `tokens` stands for, and updates `tokens`.
    /// A loop body continues with the tokens that the access `carried` of its loop requires, and a branch yields
    /// the tokens that the access `yielded` of its condition requires.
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
                Opcode::LoadViewTko | Opcode::LoadPtrTko => {
                    let groups: &[usize] = if operation.opcode == Opcode::LoadPtrTko {
                        &[1, 1, 1, 1]
                    } else {
                        &[1, operation.operands.len() - 1, 1]
                    };
                    operation.attributes.push(("operandSegmentSizes", operand_segments(groups)));
                    operation.operands.push(tokens.last_store);
                    let token = self.value(Type::Token);
                    operation.results.push(token);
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
                Opcode::StoreViewTko | Opcode::StorePtrTko => {
                    let groups: &[usize] = if operation.opcode == Opcode::StorePtrTko {
                        &[1, 1, 1, 1]
                    } else {
                        &[1, 1, operation.operands.len() - 2, 1]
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

    /// Replaces every floating-point sum or difference in `entry` that has a product as an operand by one fused
    /// multiply-add, when nothing else uses the product. The fused operation takes the place of the sum or the
    /// difference, and a difference first negates what it subtracts.
    fn fuse_multiply_add(&mut self, entry: &mut Block) {
        let mut products = HashMap::new();
        let mut users = HashMap::<Value, Vec<usize>>::new();
        let mut candidates = Vec::new();
        collect_fusions(entry, &mut products, &mut users, &mut candidates);
        let mut removed = HashSet::new();
        let mut fused = HashMap::new();
        for (sum, subtraction, left, right) in candidates {
            let Some((product, accumulator, product_on_right)) = (match (products.get(&left), products.get(&right)) {
                (Some(product), _) => Some((*product, right, false)),
                (None, Some(product)) => Some((*product, left, true)),
                (None, None) => None,
            }) else {
                continue;
            };
            let (product_id, product_value, factors) = product;
            if removed.contains(&product_id)
                || users[&product_value].iter().any(|user| *user != sum)
                || accumulator == product_value
            {
                continue;
            }
            removed.insert(product_id);
            fused.insert(sum, (factors, accumulator, subtraction, product_on_right));
        }
        self.apply_fusions(entry, &removed, &fused);
    }

    /// Removes the products in `removed` from `block` and replaces the sums and differences in `fused`.
    fn apply_fusions(
        &mut self,
        block: &mut Block,
        removed: &HashSet<usize>,
        fused: &HashMap<usize, ([Value; 2], Value, bool, bool)>,
    ) {
        let mut operations = Vec::with_capacity(block.operations.len());
        for mut operation in std::mem::take(&mut block.operations) {
            for nested in &mut operation.blocks {
                self.apply_fusions(nested, removed, fused);
            }
            if removed.contains(&operation.id) {
                continue;
            }
            let Some(&([mut left, right], mut accumulator, subtraction, product_on_right)) = fused.get(&operation.id)
            else {
                operations.push(operation);
                continue;
            };
            if subtraction {
                let target = if product_on_right { &mut left } else { &mut accumulator };
                let r#type = self.r#type(*target).clone();
                let negation = self.operation(Opcode::NegF, vec![*target], vec![r#type], vec![], vec![]);
                *target = negation.results[0];
                operations.push(negation);
            }
            operation.opcode = Opcode::Fma;
            operation.operands = vec![left, right, accumulator];
            operations.push(operation);
        }
        block.operations = operations;
    }

    /// Moves every pure operation of a loop body in `entry` whose operands are defined outside of the loop in front
    /// of the outermost loop that it does not depend on. Operations of the branches of a condition stay in place.
    fn hoist_loop_invariants(&self, entry: &mut Block) {
        let mut depths = HashMap::new();
        for argument in &entry.arguments {
            depths.insert(*argument, 0);
        }
        let mut stack = Vec::new();
        hoist(entry, &mut stack, &mut depths, false);
    }

    /// Appends the operations of `block` to the Tile IR block `target` of `module`. `values` holds the Tile IR
    /// value of every recorded value that has been emitted.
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

/// Dependency graph of dead code elimination. Its nodes are the values of a function followed by one node for
/// every loop, condition, and reduction.
struct Dependencies {
    /// Nodes that each node depends on.
    edges: Vec<Vec<usize>>,

    /// Node of every loop, condition, and reduction, by operation identifier.
    controls: HashMap<usize, usize>,

    /// Nodes that stores depend on directly.
    used: Vec<usize>,
}

impl Dependencies {
    /// Adds the dependencies of the operations of `block`, which the loop `enclosing` and the operation with the
    /// node `control` enclose, and whose yielded values become `yielded`.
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
                        // A loop can run no iteration, which makes its initial values its results.
                        self.edges[result.0] = vec![node, initial.0];
                    }
                    let enclosing = EnclosingLoop { carried, results: &operation.results, node };
                    self.visit(&operation.blocks[0], Some(enclosing), None, Some(node));
                }
                Opcode::Continue => {
                    // A loop that stays keeps every continuation, no matter how deeply it is nested.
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
                Opcode::Reduce => {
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
                    if matches!(operation.opcode, Opcode::StoreViewTko | Opcode::StorePtrTko) {
                        self.used.extend(&dependencies);
                    }
                    for result in &operation.results {
                        self.edges[result.0] = dependencies.clone();
                    }
                }
            }
        }
    }
}

/// Removes the unused operations of `block` given the used nodes of the dependency graph. `carried` and `yielded`
/// state which operands the continuations and the yields of the block keep.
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
            Opcode::Reduce => {
                if !used[controls[&operation.id]] || !used[operation.results[0].0] {
                    continue;
                }
                prune(&mut operation.blocks[0], used, controls, &[], &[true]);
            }
            Opcode::Continue => keep(&mut operation.operands, carried, 0),
            Opcode::Yield => keep(&mut operation.operands, yielded, 0),
            Opcode::StoreViewTko | Opcode::StorePtrTko => {}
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

/// Returns the memory access of the operations of `block`, including the nested ones.
fn access(block: &Block) -> Access {
    let access = |operation: &Operation| match operation.opcode {
        Opcode::LoadViewTko | Opcode::LoadPtrTko => Access::Load,
        Opcode::StoreViewTko | Opcode::StorePtrTko => Access::Store,
        _ => operation.blocks.iter().map(self::access).max().unwrap_or(Access::None),
    };
    block.operations.iter().map(access).max().unwrap_or(Access::None)
}

/// Collects what multiply-add fusion needs from `block`. `products` receives the identifier, the result, and the
/// factors of every floating-point product by result, `users` the identifiers of the operations that use each
/// value, and `candidates` the identifier, whether it subtracts, and the operands of every floating-point sum and
/// difference in program order.
fn collect_fusions(
    block: &Block,
    products: &mut HashMap<Value, (usize, Value, [Value; 2])>,
    users: &mut HashMap<Value, Vec<usize>>,
    candidates: &mut Vec<(usize, bool, Value, Value)>,
) {
    for operation in &block.operations {
        match operation.opcode {
            Opcode::MulF => {
                let factors = [operation.operands[0], operation.operands[1]];
                products.insert(operation.results[0], (operation.id, operation.results[0], factors));
            }
            Opcode::AddF | Opcode::SubF => {
                let subtraction = operation.opcode == Opcode::SubF;
                candidates.push((operation.id, subtraction, operation.operands[0], operation.operands[1]));
            }
            _ => {}
        }
        for operand in &operation.operands {
            users.entry(*operand).or_default().push(operation.id);
        }
        for nested in &operation.blocks {
            collect_fusions(nested, products, users, candidates);
        }
    }
}

/// Whether the operations of a block can move, judged by their kinds alone.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Mobility {
    /// The block holds a store, so neither it nor any block around it can move.
    Immovable,

    /// The block holds a continuation, so it can only move together with its loop.
    WithLoop,

    /// The block can move.
    Movable,
}

/// Rebuilds `block`, moving the operations that can leave their loops into the blocks of `stack`, which holds the
/// rebuilt operations of the enclosing blocks and whether each is a loop body. `depths` holds the nesting depth of
/// the block that defines each value. Returns the mobility of the block and the smallest depth that its operations
/// could move to.
fn hoist(
    block: &mut Block,
    stack: &mut Vec<(Vec<Operation>, bool)>,
    depths: &mut HashMap<Value, usize>,
    loop_body: bool,
) -> (Mobility, usize) {
    let depth = stack.len();
    stack.push((Vec::new(), loop_body));
    let mut mobility = Mobility::Movable;
    let mut minimum_depth = 0;
    for mut operation in std::mem::take(&mut block.operations) {
        // Operations only leave loops, not the branches of conditions.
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
            Opcode::For | Opcode::Reduce => {
                for argument in &operation.blocks[0].arguments {
                    depths.insert(*argument, depth + 1);
                }
                let (body_mobility, body_depth) = hoist(&mut operation.blocks[0], stack, depths, true);
                if body_mobility == Mobility::Immovable {
                    mobility = Mobility::Immovable;
                    stays = true;
                }
                let inputs =
                    if operation.opcode == Opcode::For { &operation.operands[3..] } else { &operation.operands[..] };
                for input in inputs {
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
            Opcode::StoreViewTko | Opcode::StorePtrTko => {
                mobility = Mobility::Immovable;
                stays = true;
            }
            Opcode::Continue => {
                mobility = mobility.min(Mobility::WithLoop);
                stays = true;
            }
            Opcode::Yield => {
                stays = true;
                for value in &operation.operands {
                    depend(depths[value], &mut stays);
                }
            }
            _ => {
                for value in &operation.operands {
                    depend(depths[value], &mut stays);
                }
            }
        }
        let mut target = depth;
        if stays {
            minimum_depth = minimum_depth.max(outside_depth);
        } else {
            while target > outside_depth && stack[target].1 {
                target -= 1;
            }
        }
        for result in &operation.results {
            depths.insert(*result, target);
        }
        stack[target].0.push(operation);
    }
    block.operations = stack.pop().unwrap().0;
    (mobility, minimum_depth)
}

/// Returns the Tile IR element type that stores values of `data_type`, or `None` when cuTile arrays cannot hold
/// them. Signed and unsigned integers of one width share an element type.
pub(super) fn element_type(data_type: DataType) -> Option<ScalarType> {
    match data_type {
        DataType::Boolean => Some(ScalarType::I1),
        DataType::I32 | DataType::U32 => Some(ScalarType::I32),
        DataType::I64 | DataType::U64 => Some(ScalarType::I64),
        DataType::F16 => Some(ScalarType::F16),
        DataType::BF16 => Some(ScalarType::BF16),
        DataType::F32 => Some(ScalarType::F32),
        DataType::F64 => Some(ScalarType::F64),
        _ => None,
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

/// Encodes `module` as Tile IR bytecode of the version that the pinned `tileiras` consumes.
pub(super) fn bytecode(module: &Module) -> Result<Vec<u8>, Error> {
    write_bytecode_version(module, BytecodeVersion::V13_3).map_err(|error| invalid(&error.to_string()))
}

/// Returns the shape that two tiles of the shapes `left` and `right` broadcast to, which aligns their trailing axes
/// and requires extents along one axis to be equal unless one of them is one.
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

/// Returns whether `element` is a floating-point type.
fn is_float(element: ScalarType) -> bool {
    matches!(element, ScalarType::F16 | ScalarType::BF16 | ScalarType::F32 | ScalarType::F64)
}

/// Returns an attribute holding the number of operands in each operand group of an operation.
fn operand_segments(sizes: &[usize]) -> Attribute {
    Attribute::Array(sizes.iter().map(|&size| Attribute::i32(size as i64)).collect())
}

/// Returns the error for a module that violates a Tile IR invariant, which only a defect of the lowering can cause.
fn invalid(message: &str) -> Error {
    Error::Invalid { message: format!("malformed Tile IR: {message}") }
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

    /// Returns the operations of `function` as they were appended, without applying any pass.
    fn appended(mut function: Function) -> String {
        let entry = function.blocks.pop().unwrap();
        body(&function.module(&entry, "kernel").unwrap())
    }

    /// Returns the operations of `function` after its passes.
    fn finished(function: Function) -> String {
        body(&function.finish("kernel").unwrap())
    }

    /// Returns the message of the failure of `result`.
    fn failure<T>(result: Result<T, Error>) -> String {
        match result {
            Err(Error::Invalid { message }) => message,
            _ => panic!("expected a malformed module"),
        }
    }

    /// Returns a function over two F32 pointers followed by one I32 scalar, together with its arguments.
    fn pointers() -> (Function, Vec<Value>) {
        Function::new(vec![pointer(ScalarType::F32), pointer(ScalarType::F32), tile(&[], ScalarType::I32)])
    }

    /// Appends a store of `value`, which must be a tile of four F32 elements, to the four elements at `pointer`.
    fn keep(function: &mut Function, pointer: Value, value: Value) {
        let offsets = function.iota(4, ScalarType::I64);
        let pointers = function.offset(pointer, offsets).unwrap();
        let mask = function.full(&[4], ScalarType::I1, 1).unwrap();
        function.store_pointers(pointers, value, mask).unwrap();
    }

    /// Appends a load of the four F32 elements at `pointer`.
    fn fetch(function: &mut Function, pointer: Value) -> Value {
        let offsets = function.iota(4, ScalarType::I64);
        let pointers = function.offset(pointer, offsets).unwrap();
        let mask = function.full(&[4], ScalarType::I1, 1).unwrap();
        let padding = function.scalar(ScalarType::F32, 0).unwrap();
        function.load_pointers(pointers, mask, padding).unwrap()
    }

    #[test]
    fn test_signedness_attribute() {
        assert_eq!(Signedness::Unsigned.attribute(), Attribute::i32(0));
        assert_eq!(Signedness::Signed.attribute(), Attribute::i32(1));
    }

    #[test]
    fn test_function_new() {
        let (function, arguments) = Function::new(vec![pointer(ScalarType::F32), tile(&[], ScalarType::I32)]);
        assert_eq!(arguments, vec![Value(0), Value(1)]);
        assert_eq!(function.r#type(arguments[1]), &tile(&[], ScalarType::I32));
        assert_eq!(
            function.finish("kernel").unwrap().to_mlir_text(),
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
    fn test_function_assume_divisible_by() {
        let (mut function, arguments) = Function::new(vec![tile(&[], ScalarType::I32)]);
        let assumed = function.assume_divisible_by(arguments[0], 8);
        assert_eq!(function.r#type(assumed), &tile(&[], ScalarType::I32));
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = assume div_by<8>, %0 : tile<i32>
            "},
        );
    }

    #[test]
    fn test_function_assume_non_negative() {
        let (mut function, arguments) = Function::new(vec![tile(&[], ScalarType::I32)]);
        function.assume_non_negative(arguments[0]);
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = assume bounded<0, ?>, %0 : tile<i32>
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
        ]);
        function.tensor_view(arguments[0], &arguments[1..3], &[8, 1]).unwrap();
        assert_eq!(
            failure(function.tensor_view(arguments[3], &arguments[1..3], &[8, 1])),
            "malformed Tile IR: expected a tile of pointers",
        );
        assert_eq!(
            failure(function.tensor_view(arguments[0], &arguments[1..3], &[1])),
            "malformed Tile IR: tensor views require one stride per extent",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %4 = make_tensor_view %0, shape = [%1, %2], strides = [8, 1] : \
                    tile<i32> -> tensor_view<?x?xf32, strides=[8,1]>
            "},
        );
    }

    #[test]
    fn test_function_partition_view() {
        let (mut function, arguments) = pointers();
        let view = function.tensor_view(arguments[0], &arguments[2..], &[1]).unwrap();
        function.partition_view(view, &[4], None).unwrap();
        function.partition_view(view, &[2], Some(PaddingValue::Zero)).unwrap();
        assert_eq!(
            failure(function.partition_view(arguments[0], &[4], None)),
            "malformed Tile IR: partition views require a tensor view",
        );
        assert_eq!(
            failure(function.partition_view(view, &[4, 4], None)),
            "malformed Tile IR: partition views require one tile extent per array axis",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %3 = make_tensor_view %0, shape = [%2], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                %4 = make_partition_view %3 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                %5 = make_partition_view %3 : \
                    partition_view<tile=(2), padding_value = zero, tensor_view<?xf32, strides=[1]>>
            "},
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
        assert_eq!(
            failure(function.load(view, &[index])),
            "malformed Tile IR: loads and stores require a partition view",
        );
        assert_eq!(
            failure(function.load(partition, &[index, index])),
            "malformed Tile IR: loads and stores require one grid index per array axis",
        );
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
        assert_eq!(
            failure(function.store(partition, &[index], index)),
            "malformed Tile IR: stores require a tile of the partition view",
        );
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
                %2 = constant <i32: -2> : tile<i32>
                %3 = constant <i64: 4000000003> : tile<i64>
                %4 = constant <f16: 1.0> : tile<f16>
                %5 = constant <bf16: 1.0> : tile<bf16>
                %6 = constant <f32: -inf> : tile<f32>
                %7 = constant <f64: 2.5> : tile<f64>
            "},
        );
    }

    #[test]
    fn test_function_full() {
        let (mut function, _) = Function::new(vec![]);
        let value = function.full(&[2, 4], ScalarType::F32, 1.5f32.to_bits() as u64).unwrap();
        assert_eq!(function.shape(value).unwrap(), &[2, 4]);
        function.full(&[4], ScalarType::I1, 1).unwrap();
        // One element encodes every element of the tile, and a true Boolean has all bits set.
        let mut entry = function.blocks.pop().unwrap();
        let data = entry.operations.iter().map(|operation| match &operation.attributes[0].1 {
            Attribute::DenseElements(elements) => elements.data.clone(),
            _ => unreachable!(),
        });
        assert_eq!(data.collect::<Vec<_>>(), vec![1.5f32.to_le_bytes().repeat(8), vec![0xff; 4]]);
        entry.operations.truncate(2);
        function.blocks.push(entry);
        assert_eq!(
            appended(function),
            indoc! {"
                %0 = constant <f32: 1.5> : tile<2x4xf32>
                %1 = constant <i1: 1> : tile<4xi1>
            "},
        );
    }

    #[test]
    fn test_function_iota() {
        let (mut function, _) = Function::new(vec![]);
        function.iota(4, ScalarType::I64);
        function.iota(8, ScalarType::I32);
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
        // A broadcast to the shape of the operand appends nothing, a new leading axis needs a reshape, and an axis
        // of extent one that grows needs a broadcast.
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
        let (mut function, arguments) = Function::new(vec![tile(&[2, 4, 8], ScalarType::F32)]);
        let permuted = function.permute(arguments[0], &[2, 0, 1]).unwrap();
        assert_eq!(function.shape(permuted).unwrap(), &[8, 2, 4]);
        for permutation in [&[0, 1][..], &[0, 1, 1], &[0, 1, 3]] {
            assert_eq!(
                failure(function.permute(arguments[0], permutation)),
                "malformed Tile IR: permutations name every axis once",
            );
        }
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = permute %0 [2, 0, 1] : tile<2x4x8xf32> -> tile<8x2x4xf32>
            "},
        );
    }

    #[test]
    fn test_function_bitcast() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32)]);
        function.bitcast(arguments[0], ScalarType::F32).unwrap();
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
    fn test_function_float_to_float() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::F16)]);
        function.float_to_float(arguments[0], ScalarType::F32).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = ftof %0 : tile<4xf16> -> tile<4xf32>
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
            tile(&[3], ScalarType::F32),
        ]);
        // The first operand is broadcast completely before the second one.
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
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F16)]);
        function.divide(arguments[1], arguments[1]).unwrap();
        assert_eq!(
            failure(function.divide(arguments[0], arguments[0])),
            "malformed Tile IR: true division requires floating-point operands",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = divf %1, %1 : tile<4xf16>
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
        let (mut function, arguments) = Function::new(vec![tile(&[], ScalarType::I64)]);
        function.remainder(arguments[0], arguments[0]).unwrap();
        assert_eq!(
            appended(function),
            indoc! {"
                %1 = remi %0, %0 signed : tile<i64>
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
    fn test_function_exp() {
        let (mut function, arguments) = Function::new(vec![tile(&[4], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        function.exp(arguments[1]).unwrap();
        assert_eq!(
            failure(function.exp(arguments[0])),
            "malformed Tile IR: exponentials require a floating-point operand",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %2 = exp %1 {rounding_mode = 5} : tile<4xf32>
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
    fn test_function_compare() {
        let (mut function, arguments) =
            Function::new(vec![tile(&[4], ScalarType::I64), tile(&[], ScalarType::I64), tile(&[4], ScalarType::F32)]);
        function
            .compare(ComparisonDirection::LessThan, arguments[0], arguments[1], Signedness::Signed)
            .unwrap();
        function
            .compare(ComparisonDirection::GreaterThanOrEqual, arguments[0], arguments[0], Signedness::Unsigned)
            .unwrap();
        // Floating-point comparisons are ordered, except for the inequality that detects NaN.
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
        // The condition is broadcast first, then the value where it holds, and then the other value.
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
            tile(&[4], ScalarType::F64),
            tile(&[4], ScalarType::I64),
            tile(&[4], ScalarType::I1),
        ]);
        let sum = function.reduce(Reduction::Sum, arguments[0], 1, Signedness::Signed).unwrap();
        assert_eq!(function.shape(sum).unwrap(), &[2]);
        function.reduce(Reduction::Maximum, arguments[1], 0, Signedness::Signed).unwrap();
        function.reduce(Reduction::Maximum, arguments[1], 0, Signedness::Unsigned).unwrap();
        function.reduce(Reduction::Minimum, arguments[2], 0, Signedness::Signed).unwrap();
        function.reduce(Reduction::Minimum, arguments[3], 0, Signedness::Signed).unwrap();
        function.reduce(Reduction::Minimum, arguments[3], 0, Signedness::Unsigned).unwrap();
        function.reduce(Reduction::Maximum, arguments[0], 0, Signedness::Signed).unwrap();
        function.reduce(Reduction::Maximum, arguments[3], 0, Signedness::Signed).unwrap();
        assert_eq!(
            failure(function.reduce(Reduction::Sum, arguments[0], 2, Signedness::Signed)),
            "malformed Tile IR: reductions require an axis of the operand",
        );
        assert_eq!(
            failure(function.reduce(Reduction::Sum, arguments[4], 0, Signedness::Signed)),
            "malformed Tile IR: reductions require I32, I64, or floating-point elements",
        );
        assert_eq!(
            appended(function),
            indoc! {"
                %8 = reduce %0 dim=1 identities=[0] : tile<2x4xf32> -> tile<2xf32> {
                ^bb0(%5: tile<f32>, %6: tile<f32>):
                  %7 = addf %5, %6 : tile<f32>
                  yield %7 : tile<f32>
                }
                %12 = reduce %1 dim=0 identities=[2147483648] : tile<2x4xi32> -> tile<4xi32> {
                ^bb0(%9: tile<i32>, %10: tile<i32>):
                  %11 = maxi %9, %10 signed : tile<i32>
                  yield %11 : tile<i32>
                }
                %16 = reduce %1 dim=0 identities=[0] : tile<2x4xi32> -> tile<4xi32> {
                ^bb0(%13: tile<i32>, %14: tile<i32>):
                  %15 = maxi %13, %14 unsigned : tile<i32>
                  yield %15 : tile<i32>
                }
                %20 = reduce %2 dim=0 identities=[inf] : tile<4xf64> -> tile<f64> {
                ^bb0(%17: tile<f64>, %18: tile<f64>):
                  %19 = minf %17, %18 : tile<f64>
                  yield %19 : tile<f64>
                }
                %24 = reduce %3 dim=0 identities=[9223372036854775807] : tile<4xi64> -> tile<i64> {
                ^bb0(%21: tile<i64>, %22: tile<i64>):
                  %23 = mini %21, %22 signed : tile<i64>
                  yield %23 : tile<i64>
                }
                %28 = reduce %3 dim=0 identities=[-1] : tile<4xi64> -> tile<i64> {
                ^bb0(%25: tile<i64>, %26: tile<i64>):
                  %27 = mini %25, %26 unsigned : tile<i64>
                  yield %27 : tile<i64>
                }
                %32 = reduce %0 dim=0 identities=[-inf] : tile<2x4xf32> -> tile<4xf32> {
                ^bb0(%29: tile<f32>, %30: tile<f32>):
                  %31 = maxf %29, %30 : tile<f32>
                  yield %31 : tile<f32>
                }
                %36 = reduce %3 dim=0 identities=[-9223372036854775808] : tile<4xi64> -> tile<i64> {
                ^bb0(%33: tile<i64>, %34: tile<i64>):
                  %35 = maxi %33, %34 signed : tile<i64>
                  yield %35 : tile<i64>
                }
            "},
        );
    }

    #[test]
    fn test_function_multiply_matrices() {
        let (mut function, arguments) = Function::new(vec![
            tile(&[2, 4], ScalarType::F16),
            tile(&[4, 8], ScalarType::F16),
            tile(&[2, 8], ScalarType::F32),
            tile(&[2, 4], ScalarType::F32),
        ]);
        function.multiply_matrices(arguments[0], arguments[1], arguments[2]).unwrap();
        for [left, right, accumulator] in [[0, 0, 2], [0, 1, 3], [3, 1, 2]] {
            assert_eq!(
                failure(function.multiply_matrices(arguments[left], arguments[right], arguments[accumulator])),
                "malformed Tile IR: matrix products require conforming floating-point matrices",
            );
        }
        assert_eq!(
            appended(function),
            indoc! {"
                %4 = mmaf %0, %1, %2 : tile<2x4xf16>, tile<4x8xf16>, tile<2x8xf32>
            "},
        );
    }

    #[test]
    fn test_function_offset() {
        let (mut function, arguments) = pointers();
        let offsets = function.iota(4, ScalarType::I64);
        function.offset(arguments[0], offsets).unwrap();
        assert_eq!(failure(function.offset(arguments[2], offsets)), "malformed Tile IR: expected a tile of pointers");
        assert_eq!(
            appended(function),
            indoc! {"
                %3 = iota : tile<4xi64>
                %4 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %5 = broadcast %4 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %6 = offset %5, %3 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %7 = reshape %2 : tile<i32> -> tile<1xi32>
                %8 = broadcast %7 : tile<1xi32> -> tile<4xi32>
            "},
        );
    }

    #[test]
    fn test_function_load_pointers() {
        let (mut function, arguments) = pointers();
        let offsets = function.iota(4, ScalarType::I64);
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
    fn test_function_store_pointers() {
        let (mut function, arguments) = pointers();
        let offsets = function.iota(4, ScalarType::I64);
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
            "malformed Tile IR: loops require I32 bounds and a body that takes the counter and the carried values",
        );
        assert_eq!(
            failure(function.repeat(start, end, step, &arguments[1..], body.clone())),
            "malformed Tile IR: loops require I32 bounds and a body that takes the counter and the carried values",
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
            failure(function.branch(arguments[0], then, otherwise, &[])),
            "malformed Tile IR: branches yield one value per result",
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
    fn test_function_finish() {
        // The load waits for the token of the entry block, and the store waits for the load.
        let (mut function, arguments) = pointers();
        let loaded = fetch(&mut function, arguments[0]);
        keep(&mut function, arguments[1], loaded);
        assert_eq!(
            function.finish("kernel").unwrap().to_mlir_text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @kernel(%0: tile<ptr<f32>>, %1: tile<ptr<f32>>, %2: tile<i32>) {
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
                    %15 = iota : tile<4xi64>
                    %16 = reshape %1 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %17 = broadcast %16 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %18 = offset %17, %15 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %19 = constant <i1: 1> : tile<4xi1>
                    %20 = store_ptr_tko weak %18, %12, %19 token=%14 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_function_eliminate_dead_code() {
        // Nothing depends on the first load and on the loop, which stores nothing. Without them, no memory
        // operation precedes the store, so no token of a load is joined.
        let (mut function, arguments) = pointers();
        fetch(&mut function, arguments[0]);
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        let [start, end, step] = [0, 3, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());
        let body = function.begin(&[tile(&[], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        let loaded = fetch(&mut function, arguments[0]);
        let sum = function.add(body[1], loaded).unwrap();
        function.continue_with(&[sum]);
        let body = function.end();
        function.repeat(start, end, step, &[value], body).unwrap();
        keep(&mut function, arguments[1], value);
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = constant <f32: 0.0> : tile<4xf32>
                %5 = iota : tile<4xi64>
                %6 = reshape %1 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %7 = broadcast %6 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %8 = offset %7, %5 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %9 = constant <i1: 1> : tile<4xi1>
                %10 = store_ptr_tko weak %8, %4, %9 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_eliminate_dead_code_carried_values() {
        // The loop carries three values. The store after the loop uses the first one, the body uses the second one
        // to compute the first one, and nothing uses the third one, which is removed from the loop.
        let (mut function, arguments) = pointers();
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
        keep(&mut function, arguments[1], results[0]);
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = constant <f32: 0.0> : tile<4xf32>
                %5 = constant <i32: 0> : tile<i32>
                %6 = constant <i32: 3> : tile<i32>
                %7 = constant <i32: 1> : tile<i32>
                %12, %13 = for %8 in (%5 to %6, step %7) : \
                    tile<i32> iter_values(%9 = %4, %10 = %4) -> (tile<4xf32>, tile<4xf32>) {
                  %11 = addf %9, %10 : tile<4xf32>
                  continue %11, %10 : tile<4xf32>, tile<4xf32>
                }
                %14 = iota : tile<4xi64>
                %15 = reshape %1 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %16 = broadcast %15 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %17 = offset %16, %14 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %18 = constant <i1: 1> : tile<4xi1>
                %19 = store_ptr_tko weak %17, %12, %18 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_eliminate_dead_code_condition_results() {
        // Only the second result of the condition is used, so each branch yields only its second value, and the
        // negation that computed the first one is removed.
        let (mut function, arguments) = pointers();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        let zero = function.scalar(ScalarType::I32, 0).unwrap();
        let condition =
            function.compare(ComparisonDirection::LessThan, arguments[2], zero, Signedness::Signed).unwrap();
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
        keep(&mut function, arguments[1], results[1]);
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = constant <f32: 0.0> : tile<4xf32>
                %5 = constant <i32: 0> : tile<i32>
                %6 = cmpi less_than %2, %5, signed : tile<i32> -> tile<i1>
                %8 = if %6 -> (tile<4xf32>) {
                  %7 = addf %4, %4 : tile<4xf32>
                  yield %7 : tile<4xf32>
                } else {
                  yield %4 : tile<4xf32>
                }
                %9 = iota : tile<4xi64>
                %10 = reshape %1 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %11 = broadcast %10 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %12 = offset %11, %9 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %13 = constant <i1: 1> : tile<4xi1>
                %14 = store_ptr_tko weak %12, %8, %13 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_order_memory() {
        // The two loads wait for the store before them and not for one another, and the last store waits for
        // both loads.
        let (mut function, arguments) = pointers();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        keep(&mut function, arguments[0], value);
        let first = fetch(&mut function, arguments[0]);
        let second = fetch(&mut function, arguments[1]);
        let sum = function.add(first, second).unwrap();
        keep(&mut function, arguments[1], sum);
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = constant <f32: 0.0> : tile<4xf32>
                %5 = iota : tile<4xi64>
                %6 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %7 = broadcast %6 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %8 = offset %7, %5 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %9 = constant <i1: 1> : tile<4xi1>
                %10 = store_ptr_tko weak %8, %4, %9 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                %11 = iota : tile<4xi64>
                %12 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %13 = broadcast %12 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %14 = offset %13, %11 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %15 = constant <i1: 1> : tile<4xi1>
                %16 = constant <f32: 0.0> : tile<f32>
                %17 = reshape %16 : tile<f32> -> tile<1xf32>
                %18 = broadcast %17 : tile<1xf32> -> tile<4xf32>
                %19, %20 = load_ptr_tko weak %14, %15, %18 token=%10 : \
                    tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                %21 = join_tokens %10, %20 : token
                %22 = iota : tile<4xi64>
                %23 = reshape %1 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %24 = broadcast %23 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %25 = offset %24, %22 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %26 = constant <i1: 1> : tile<4xi1>
                %27 = constant <f32: 0.0> : tile<f32>
                %28 = reshape %27 : tile<f32> -> tile<1xf32>
                %29 = broadcast %28 : tile<1xf32> -> tile<4xf32>
                %30, %31 = load_ptr_tko weak %25, %26, %29 token=%10 : \
                    tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                %32 = join_tokens %21, %31 : token
                %33 = addf %19, %30 : tile<4xf32>
                %34 = iota : tile<4xi64>
                %35 = reshape %1 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %36 = broadcast %35 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %37 = offset %36, %34 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %38 = constant <i1: 1> : tile<4xi1>
                %39 = store_ptr_tko weak %37, %33, %38 token=%32 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_order_memory_loop() {
        // A loop that loads and stores carries the token of the last operation and the token of the last store,
        // and the load after the loop waits for the last store of the loop.
        let (mut function, arguments) = pointers();
        let [start, end, step] = [0, 3, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());
        let counter = function.begin(&[tile(&[], ScalarType::I32)])[0];
        let loaded = fetch(&mut function, arguments[0]);
        let counter = function.integer_to_float(counter, ScalarType::F32, Signedness::Signed).unwrap();
        let sum = function.add(loaded, counter).unwrap();
        keep(&mut function, arguments[0], sum);
        function.continue_with(&[]);
        let body = function.end();
        function.repeat(start, end, step, &[], body).unwrap();
        let loaded = fetch(&mut function, arguments[0]);
        keep(&mut function, arguments[1], loaded);
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = constant <i32: 0> : tile<i32>
                %5 = constant <i32: 3> : tile<i32>
                %6 = constant <i32: 1> : tile<i32>
                %7 = iota : tile<4xi64>
                %8 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %9 = broadcast %8 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %10 = offset %9, %7 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %11 = constant <i1: 1> : tile<4xi1>
                %12 = constant <f32: 0.0> : tile<f32>
                %13 = reshape %12 : tile<f32> -> tile<1xf32>
                %14 = broadcast %13 : tile<1xf32> -> tile<4xf32>
                %15 = iota : tile<4xi64>
                %16 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %17 = broadcast %16 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %18 = offset %17, %15 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %19 = constant <i1: 1> : tile<4xi1>
                %31, %32 = for %20 in (%4 to %5, step %6) : \
                    tile<i32> iter_values(%21 = %3, %22 = %3) -> (token, token) {
                  %23, %24 = load_ptr_tko weak %10, %11, %14 token=%22 : \
                      tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                  %25 = join_tokens %21, %24 : token
                  %26 = itof %20 signed : tile<i32> -> tile<f32>
                  %27 = reshape %26 : tile<f32> -> tile<1xf32>
                  %28 = broadcast %27 : tile<1xf32> -> tile<4xf32>
                  %29 = addf %23, %28 : tile<4xf32>
                  %30 = store_ptr_tko weak %18, %29, %19 token=%25 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                  continue %30, %30 : token, token
                }
                %33 = iota : tile<4xi64>
                %34 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %35 = broadcast %34 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %36 = offset %35, %33 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %37 = constant <i1: 1> : tile<4xi1>
                %38 = constant <f32: 0.0> : tile<f32>
                %39 = reshape %38 : tile<f32> -> tile<1xf32>
                %40 = broadcast %39 : tile<1xf32> -> tile<4xf32>
                %41, %42 = load_ptr_tko weak %36, %37, %40 token=%32 : \
                    tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                %43 = join_tokens %31, %42 : token
                %44 = iota : tile<4xi64>
                %45 = reshape %1 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %46 = broadcast %45 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %47 = offset %46, %44 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %48 = constant <i1: 1> : tile<4xi1>
                %49 = store_ptr_tko weak %47, %41, %48 token=%43 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_order_memory_loading_loop() {
        // A loop that only loads carries the token of the last operation alone, and its loads wait for the last
        // store before the loop.
        let (mut function, arguments) = pointers();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        keep(&mut function, arguments[0], value);
        let [start, end, step] = [0, 3, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());
        let body = function.begin(&[tile(&[], ScalarType::I32), tile(&[4], ScalarType::F32)]);
        let counter = function.integer_to_float(body[0], ScalarType::F32, Signedness::Signed).unwrap();
        let loaded = fetch(&mut function, arguments[0]);
        let scaled = function.multiply(loaded, counter).unwrap();
        let sum = function.add(body[1], scaled).unwrap();
        function.continue_with(&[sum]);
        let body = function.end();
        let results = function.repeat(start, end, step, &[value], body).unwrap();
        keep(&mut function, arguments[1], results[0]);
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = constant <f32: 0.0> : tile<4xf32>
                %5 = iota : tile<4xi64>
                %6 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %7 = broadcast %6 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %8 = offset %7, %5 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %9 = constant <i1: 1> : tile<4xi1>
                %10 = store_ptr_tko weak %8, %4, %9 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                %11 = constant <i32: 0> : tile<i32>
                %12 = constant <i32: 3> : tile<i32>
                %13 = constant <i32: 1> : tile<i32>
                %14 = iota : tile<4xi64>
                %15 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %16 = broadcast %15 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %17 = offset %16, %14 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %18 = constant <i1: 1> : tile<4xi1>
                %19 = constant <f32: 0.0> : tile<f32>
                %20 = reshape %19 : tile<f32> -> tile<1xf32>
                %21 = broadcast %20 : tile<1xf32> -> tile<4xf32>
                %22, %23 = load_ptr_tko weak %17, %18, %21 token=%10 : \
                    tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                %32, %33 = for %24 in (%11 to %12, step %13) : \
                    tile<i32> iter_values(%25 = %4, %26 = %10) -> (tile<4xf32>, token) {
                  %27 = itof %24 signed : tile<i32> -> tile<f32>
                  %28 = join_tokens %26, %23 : token
                  %29 = reshape %27 : tile<f32> -> tile<1xf32>
                  %30 = broadcast %29 : tile<1xf32> -> tile<4xf32>
                  %31 = fma %22, %30, %25 : tile<4xf32>
                  continue %31, %28 : tile<4xf32>, token
                }
                %34 = iota : tile<4xi64>
                %35 = reshape %1 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %36 = broadcast %35 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %37 = offset %36, %34 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %38 = constant <i1: 1> : tile<4xi1>
                %39 = store_ptr_tko weak %37, %32, %38 token=%33 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_order_memory_condition() {
        // Only one branch stores. The condition still yields the tokens of both branches, and the other branch
        // yields the tokens that it started with. The load after the condition waits for the last store.
        let (mut function, arguments) = pointers();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        let zero = function.scalar(ScalarType::I32, 0).unwrap();
        let condition =
            function.compare(ComparisonDirection::LessThan, arguments[2], zero, Signedness::Signed).unwrap();
        function.begin(&[]);
        keep(&mut function, arguments[0], value);
        function.yield_with(&[]);
        let then = function.end();
        function.begin(&[]);
        function.yield_with(&[]);
        let otherwise = function.end();
        function.branch(condition, then, otherwise, &[]).unwrap();
        let loaded = fetch(&mut function, arguments[0]);
        keep(&mut function, arguments[1], loaded);
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = constant <f32: 0.0> : tile<4xf32>
                %5 = constant <i32: 0> : tile<i32>
                %6 = cmpi less_than %2, %5, signed : tile<i32> -> tile<i1>
                %13, %14 = if %6 -> (token, token) {
                  %7 = iota : tile<4xi64>
                  %8 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                  %9 = broadcast %8 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                  %10 = offset %9, %7 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                  %11 = constant <i1: 1> : tile<4xi1>
                  %12 = store_ptr_tko weak %10, %4, %11 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                  yield %12, %12 : token, token
                } else {
                  yield %3, %3 : token, token
                }
                %15 = iota : tile<4xi64>
                %16 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %17 = broadcast %16 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %18 = offset %17, %15 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %19 = constant <i1: 1> : tile<4xi1>
                %20 = constant <f32: 0.0> : tile<f32>
                %21 = reshape %20 : tile<f32> -> tile<1xf32>
                %22 = broadcast %21 : tile<1xf32> -> tile<4xf32>
                %23, %24 = load_ptr_tko weak %18, %19, %22 token=%14 : \
                    tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                %25 = join_tokens %13, %24 : token
                %26 = iota : tile<4xi64>
                %27 = reshape %1 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %28 = broadcast %27 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %29 = offset %28, %26 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %30 = constant <i1: 1> : tile<4xi1>
                %31 = store_ptr_tko weak %29, %23, %30 token=%25 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_fuse_multiply_add() {
        // A product that only one sum or difference uses is fused into it, on either side. A difference negates
        // what it subtracts.
        let (mut function, arguments) = pointers();
        let [a, b, c] =
            [1.0f32, 2.0, 3.0].map(|value| function.full(&[4], ScalarType::F32, value.to_bits() as u64).unwrap());
        let product = function.multiply(a, b).unwrap();
        let first = function.add(product, c).unwrap();
        let product = function.multiply(a, b).unwrap();
        let second = function.add(c, product).unwrap();
        let product = function.multiply(a, b).unwrap();
        let third = function.subtract(product, c).unwrap();
        let product = function.multiply(a, b).unwrap();
        let fourth = function.subtract(c, product).unwrap();
        for value in [first, second, third, fourth] {
            keep(&mut function, arguments[0], value);
        }
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = constant <f32: 1.0> : tile<4xf32>
                %5 = constant <f32: 2.0> : tile<4xf32>
                %6 = constant <f32: 3.0> : tile<4xf32>
                %7 = fma %4, %5, %6 : tile<4xf32>
                %8 = fma %4, %5, %6 : tile<4xf32>
                %9 = negf %6 : tile<4xf32>
                %10 = fma %4, %5, %9 : tile<4xf32>
                %11 = negf %4 : tile<4xf32>
                %12 = fma %11, %5, %6 : tile<4xf32>
                %13 = iota : tile<4xi64>
                %14 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %15 = broadcast %14 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %16 = offset %15, %13 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %17 = constant <i1: 1> : tile<4xi1>
                %18 = store_ptr_tko weak %16, %7, %17 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                %19 = iota : tile<4xi64>
                %20 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %21 = broadcast %20 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %22 = offset %21, %19 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %23 = constant <i1: 1> : tile<4xi1>
                %24 = store_ptr_tko weak %22, %8, %23 token=%18 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                %25 = iota : tile<4xi64>
                %26 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %27 = broadcast %26 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %28 = offset %27, %25 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %29 = constant <i1: 1> : tile<4xi1>
                %30 = store_ptr_tko weak %28, %10, %29 token=%24 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                %31 = iota : tile<4xi64>
                %32 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %33 = broadcast %32 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %34 = offset %33, %31 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %35 = constant <i1: 1> : tile<4xi1>
                %36 = store_ptr_tko weak %34, %12, %35 token=%30 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_fuse_multiply_add_shared_products() {
        // A product with another use stays, and so does a product that is added to itself. Integer products are
        // never fused.
        let (mut function, arguments) = pointers();
        let [a, b] = [1.0f32, 2.0].map(|value| function.full(&[4], ScalarType::F32, value.to_bits() as u64).unwrap());
        let shared = function.multiply(a, b).unwrap();
        let first = function.add(shared, a).unwrap();
        keep(&mut function, arguments[0], shared);
        let squared = function.multiply(a, b).unwrap();
        let second = function.add(squared, squared).unwrap();
        let integers = function.full(&[4], ScalarType::I32, 3).unwrap();
        let product = function.multiply(integers, integers).unwrap();
        let sum = function.add(product, integers).unwrap();
        let third = function.integer_to_float(sum, ScalarType::F32, Signedness::Signed).unwrap();
        for value in [first, second, third] {
            keep(&mut function, arguments[0], value);
        }
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = constant <f32: 1.0> : tile<4xf32>
                %5 = constant <f32: 2.0> : tile<4xf32>
                %6 = mulf %4, %5 : tile<4xf32>
                %7 = addf %6, %4 : tile<4xf32>
                %8 = iota : tile<4xi64>
                %9 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %10 = broadcast %9 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %11 = offset %10, %8 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %12 = constant <i1: 1> : tile<4xi1>
                %13 = store_ptr_tko weak %11, %6, %12 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                %14 = mulf %4, %5 : tile<4xf32>
                %15 = addf %14, %14 : tile<4xf32>
                %16 = constant <i32: 3> : tile<4xi32>
                %17 = muli %16, %16 : tile<4xi32>
                %18 = addi %17, %16 : tile<4xi32>
                %19 = itof %18 signed : tile<4xi32> -> tile<4xf32>
                %20 = iota : tile<4xi64>
                %21 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %22 = broadcast %21 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %23 = offset %22, %20 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %24 = constant <i1: 1> : tile<4xi1>
                %25 = store_ptr_tko weak %23, %7, %24 token=%13 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                %26 = iota : tile<4xi64>
                %27 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %28 = broadcast %27 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %29 = offset %28, %26 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %30 = constant <i1: 1> : tile<4xi1>
                %31 = store_ptr_tko weak %29, %15, %30 token=%25 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                %32 = iota : tile<4xi64>
                %33 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %34 = broadcast %33 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %35 = offset %34, %32 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %36 = constant <i1: 1> : tile<4xi1>
                %37 = store_ptr_tko weak %35, %19, %36 token=%31 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
            "},
        );
    }

    #[test]
    fn test_function_hoist_loop_invariants() {
        // The constants and the exponential depend on nothing that the loops define, so they move in front of the
        // outer loop. The scaling by the outer counter moves in front of the inner loop. The negation stays in its
        // branch, although it depends on nothing that the loops define.
        let (mut function, arguments) = pointers();
        let value = function.full(&[4], ScalarType::F32, 0).unwrap();
        let [start, end, step] = [0, 3, 1].map(|bound| function.scalar(ScalarType::I32, bound).unwrap());
        let outer = function.begin(&[tile(&[], ScalarType::I32)])[0];
        let inner = function.begin(&[tile(&[], ScalarType::I32)])[0];
        let exponential = function.exp(value).unwrap();
        let scale = function.integer_to_float(outer, ScalarType::F32, Signedness::Signed).unwrap();
        let scaled = function.multiply(exponential, scale).unwrap();
        let zero = function.scalar(ScalarType::I32, 0).unwrap();
        let first = function.compare(ComparisonDirection::Equal, inner, zero, Signedness::Signed).unwrap();
        function.begin(&[]);
        let negated = function.negate(value).unwrap();
        function.yield_with(&[negated]);
        let then = function.end();
        function.begin(&[]);
        function.yield_with(&[scaled]);
        let otherwise = function.end();
        let chosen = function.branch(first, then, otherwise, &[tile(&[4], ScalarType::F32)]).unwrap();
        keep(&mut function, arguments[0], chosen[0]);
        function.continue_with(&[]);
        let body = function.end();
        function.repeat(start, end, step, &[], body).unwrap();
        function.continue_with(&[]);
        let body = function.end();
        function.repeat(start, end, step, &[], body).unwrap();
        assert_eq!(
            finished(function),
            indoc! {"
                %3 = make_token : token
                %4 = constant <f32: 0.0> : tile<4xf32>
                %5 = constant <i32: 0> : tile<i32>
                %6 = constant <i32: 3> : tile<i32>
                %7 = constant <i32: 1> : tile<i32>
                %8 = exp %4 {rounding_mode = 5} : tile<4xf32>
                %9 = constant <i32: 0> : tile<i32>
                %10 = iota : tile<4xi64>
                %11 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                %12 = broadcast %11 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                %13 = offset %12, %10 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                %14 = constant <i1: 1> : tile<4xi1>
                %28 = for %15 in (%5 to %6, step %7) : tile<i32> iter_values(%16 = %3) -> (token) {
                  %17 = itof %15 signed : tile<i32> -> tile<f32>
                  %18 = reshape %17 : tile<f32> -> tile<1xf32>
                  %19 = broadcast %18 : tile<1xf32> -> tile<4xf32>
                  %20 = mulf %8, %19 : tile<4xf32>
                  %27 = for %21 in (%5 to %6, step %7) : tile<i32> iter_values(%22 = %16) -> (token) {
                    %23 = cmpi equal %21, %9, signed : tile<i32> -> tile<i1>
                    %25 = if %23 -> (tile<4xf32>) {
                      %24 = negf %4 : tile<4xf32>
                      yield %24 : tile<4xf32>
                    } else {
                      yield %20 : tile<4xf32>
                    }
                    %26 = store_ptr_tko weak %13, %25, %14 token=%22 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    continue %26 : token
                  }
                  continue %27 : token
                }
            "},
        );
    }

    #[test]
    fn test_element_type() {
        assert_eq!(element_type(DataType::Boolean), Some(ScalarType::I1));
        assert_eq!(element_type(DataType::I32), Some(ScalarType::I32));
        assert_eq!(element_type(DataType::U32), Some(ScalarType::I32));
        assert_eq!(element_type(DataType::I64), Some(ScalarType::I64));
        assert_eq!(element_type(DataType::U64), Some(ScalarType::I64));
        assert_eq!(element_type(DataType::F16), Some(ScalarType::F16));
        assert_eq!(element_type(DataType::BF16), Some(ScalarType::BF16));
        assert_eq!(element_type(DataType::F32), Some(ScalarType::F32));
        assert_eq!(element_type(DataType::F64), Some(ScalarType::F64));
        assert_eq!(element_type(DataType::I8), None);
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
    fn test_bytecode() {
        let module = || {
            let (mut function, arguments) = pointers();
            let loaded = fetch(&mut function, arguments[0]);
            keep(&mut function, arguments[1], loaded);
            function.finish("kernel").unwrap()
        };
        let encoded = bytecode(&module()).unwrap();
        assert_eq!(&encoded[..8], &[0x7f, b'T', b'i', b'l', b'e', b'I', b'R', 0x00]);
        assert_eq!(encoded, bytecode(&module()).unwrap());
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
}
