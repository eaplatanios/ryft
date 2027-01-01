//! Elementwise formulas of portable kernels, recorded as PTX instructions.

use std::collections::BTreeSet;
use std::f32::consts::{LN_2, LOG2_E};

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayType, Atom, AtomId, DataType,
    Instruction, InstructionId, Operation, Region, RegionId, Typed,
};
use ryft_kernels::{
    KernelCompilationError, KernelExtension, KernelInstructionLocation, KernelOperation, KernelProducers,
    VerifiedKernel,
};

use super::errors::Error;
use super::types::{Float, Pair, Rounding, Subnormals};
use super::values::Value;

/// Changes to the rounding of a formula that the caller of [`Elementwise::extract`] accepts.
///
/// By default, only rewrites that keep every result for finite inputs apply. They fold constants, and they remove
/// multiplications and divisions by one and conversions that do not round. The sum of an infinite constant and an
/// input becomes that constant, and the difference of an input from itself becomes zero. For an input that is infinite
/// or not a number, both would be different.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ElementwiseArithmetic {
    /// Whether exponentials and natural logarithms use the base two.
    base_two: bool,

    /// Whether factors from the change of the base are part of a fused multiply-add.
    fused_sums: bool,

    /// Whether reciprocals are approximate.
    approximate_reciprocals: bool,
}

impl ElementwiseArithmetic {
    /// Computes `exp(x)` as `2^(x * log2(e))` and `ln(x)` as `log2(x) * ln(2)`. Both are errors without this setting,
    /// because the hardware only provides the functions with base two. They treat subnormal inputs and results as zero.
    ///
    /// A constant factor of `x` in an exponential is multiplied by `log2(e)` during extraction, so the exponent is
    /// rounded once instead of twice.
    pub fn with_base_two(mut self) -> Self {
        self.base_two = true;
        self
    }

    /// Combines the factors of [`Self::with_base_two`] with sums. The exponential `exp(x - y)` becomes
    /// `2^fma(x, log2(e), -(y * log2(e)))`, and `x + ln(y)` becomes `fma(x, log2(e), log2(y)) * ln(2)`.
    ///
    /// The factor of an exponential also combines with a constant factor of `y`. If the definition reads `y` in base
    /// two and multiplies it by `ln(2)`, both factors cancel. The exponential `exp((x - y) * c)` with a constant `c`
    /// becomes `exp(x * c - y * c)` first, if the magnitude of `c` is at most one. A constant factor of `x` in
    /// `x + ln(y)` is multiplied by `log2(e)` during extraction.
    pub fn with_fused_sums(mut self) -> Self {
        self.fused_sums = true;
        self
    }

    /// Computes `1 / x` with [`Value::reciprocal`], whose result can differ in the last place. It treats subnormal
    /// numbers as zero. A reciprocal is an error without this setting.
    pub fn with_approximate_reciprocals(mut self) -> Self {
        self.approximate_reciprocals = true;
        self
    }
}

/// Meaning of a value at which a formula starts.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ElementwiseSource {
    /// Finite number that changes from element to element. The schedule supplies it in `f32`.
    Input,

    /// Number that all elements under consideration share.
    Number(f32),

    /// Truth value that all elements under consideration share. A caller extracts one formula for each value of a mask.
    Condition(bool),
}

/// Element type with which [`Elementwise::evaluate`] records a formula, either `f32` or a [`Pair`] of `f32`.
pub trait ElementwiseWidth: Float {
    /// Returns a constant with the same number in each element.
    fn splat(value: f32) -> Self;

    /// Applies an operation to each element.
    fn map<'k>(value: Value<'k, Self>, operation: impl Fn(Value<'k, f32>) -> Value<'k, f32>) -> Value<'k, Self>;
}

impl ElementwiseWidth for f32 {
    fn splat(value: f32) -> Self {
        value
    }

    fn map<'k>(value: Value<'k, Self>, operation: impl Fn(Value<'k, f32>) -> Value<'k, f32>) -> Value<'k, Self> {
        operation(value)
    }
}

impl ElementwiseWidth for Pair<f32> {
    fn splat(value: f32) -> Self {
        Self::new(value, value)
    }

    #[track_caller]
    fn map<'k>(value: Value<'k, Self>, operation: impl Fn(Value<'k, f32>) -> Value<'k, f32>) -> Value<'k, Self> {
        let [first, second] = value.unpack();
        operation(first).pair(operation(second))
    }
}

/// Formula of a verified kernel that computes each element of its result from one element of each source.
///
/// A [`KernelDefinition`](ryft_kernels::KernelDefinition) says what a kernel computes, for example as the result of
/// automatic differentiation. A PTX kernel decides where and when. An author who wants both writes a schedule that
/// takes its formulas as a parameter and reads them from the verified definition with [`Self::extract`].
/// The operations, constants and rounding points of the instructions are then the ones of the definition.
///
/// ```text
///  definition                                      PTX kernel
///  %3 = dot %1 %2      ──▶ source 0
///  %5 = tile_load ...  ──▶ source 1
///  %6 = sub %3 %5      ─┐                evaluate   sub.rn.f32x2 %rd4, %rd2, %rd3;
///  %7 = mul %3 %6      ─┴▶ Elementwise ───────────▶ mul.rn.f32x2 %rd5, %rd2, %rd4;
/// ```
///
/// Everything else in a definition, such as its products, windows and loops, stays with the author, who has to match
/// it against the schedule. [`Self::instructions`] helps to find work that neither side covers.
///
/// Two formulas are equal if they record the same instructions. Their definitions can differ.
#[derive(Clone, Debug)]
pub struct Elementwise {
    /// Computation of one element.
    expression: Expression,

    /// Result of [`Self::axes`] for each source.
    axes: Vec<Vec<Option<usize>>>,

    /// Instructions of the definition that the formula replaces.
    instructions: BTreeSet<InstructionId>,
}

impl PartialEq for Elementwise {
    fn eq(&self, other: &Self) -> bool {
        self.expression == other.expression && self.axes == other.axes
    }
}

impl Elementwise {
    /// Extracts the computation of `output` from `sources`, which belong to the same region.
    ///
    /// The formula can contain `f32` arithmetic, exponentials, logarithms, reciprocals, selections by an
    /// [`ElementwiseSource::Condition`] and conversions that do not round. Broadcasts and reshapes can only add or
    /// remove dimensions of extent one. Every other operation that `output` depends on must be a source. So must an
    /// operation whose attributes differ from their default, such as the [`Accuracy`](ryft_core::Accuracy) of an
    /// exponential.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCompilationError::Unsupported`] with the location of the first instruction that a formula cannot
    /// contain.
    pub fn extract<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        region: RegionId,
        sources: &[(AtomId, ElementwiseSource)],
        output: AtomId,
        arithmetic: ElementwiseArithmetic,
    ) -> Result<Self, KernelCompilationError<Error>> {
        let (Ok(body), Some(producers)) = (kernel.definition().body().region(region), kernel.producers(region)) else {
            return Err(unsupported("region", format!("{region}"), "a region of the kernel"));
        };

        let mut extraction = Extraction {
            region: body,
            id: region,
            producers,
            sources,
            arithmetic,
            axes: vec![None; sources.len()],
            instructions: BTreeSet::new(),
        };

        let rank = extraction.shape(output).map_or(0, |shape| shape.len());
        let expression = extraction.expression(output, &(0..rank).map(Some).collect::<Vec<_>>())?;
        let axes = extraction.axes.into_iter().map(Option::unwrap_or_default).collect();
        Ok(Self { expression, axes, instructions: extraction.instructions })
    }

    /// Returns the instructions of the definition that this formula replaces.
    pub fn instructions(&self) -> impl Iterator<Item = InstructionId> + '_ {
        self.instructions.iter().copied()
    }

    /// Returns the dimension of the result that each dimension of a source follows. A statistic with the shape
    /// `[1, rows]` that belongs to a result with the shape `[keys, rows]` has the axes `[None, Some(1)]`. The slice is
    /// empty for a scalar and for a source that the formula does not use.
    pub fn axes(&self, source: usize) -> &[Option<usize>] {
        &self.axes[source]
    }

    /// Returns the result if it is the same number for all inputs.
    pub fn constant(&self) -> Option<f32> {
        match self.expression {
            Expression::Constant(value) => Some(value),
            _ => None,
        }
    }

    /// Returns the source whose elements are the result, if the formula does not change them.
    pub fn identity(&self) -> Option<usize> {
        match self.expression {
            Expression::Input(source) => Some(source),
            _ => None,
        }
    }

    /// Returns the two factors and whether their product is negated, if the formula is a product of two sources.
    /// This allows a schedule to fuse the product with an addition.
    pub fn product(&self) -> Option<(usize, usize, bool)> {
        let (product, negated) = self.expression.without_sign();
        let Expression::Multiply(first, second) = product else { return None };
        match (first.without_sign(), second.without_sign()) {
            ((Expression::Input(first), first_negated), (Expression::Input(second), second_negated)) => {
                Some((*first, *second, negated ^ first_negated ^ second_negated))
            }
            _ => None,
        }
    }

    /// Returns the formula of the exponent, if this formula is a power of two. This allows a schedule to compute the
    /// power in another way.
    pub fn exponent(&self) -> Option<Self> {
        let Expression::PowerOfTwo(exponent) = &self.expression else { return None };
        Some(Self { expression: (**exponent).clone(), ..self.clone() })
    }

    /// Returns `a` and `b` if this formula is a fused `x * a + b`, where `x` is the source at position `source`,
    /// `a` is a constant and `b` does not depend on `x`. The [exponent](Self::exponent) of `exp(x - y)` has this form.
    ///
    /// If the other sources have one element for each row, a schedule can compute `b` once for a row in `f32` and pack
    /// it into pairs afterwards. The assembler can then use one register for both elements of a pair.
    pub fn slope_and_offset(&self, source: usize) -> Option<(f32, Self)> {
        let Expression::MultiplyAdd(first, second, third) = &self.expression else { return None };
        let Expression::Constant(slope) = **second else { return None };
        let is_line = **first == Expression::Input(source) && !third.depends(source);
        is_line.then(|| (slope, Self { expression: (**third).clone(), ..self.clone() }))
    }

    /// Records the formula for the elements in `inputs`, which has the order of the sources and is not empty.
    /// The formula ignores values of sources other than [`ElementwiseSource::Input`]. Every operation rounds to the
    /// nearest value, with ties to even.
    #[track_caller]
    pub fn evaluate<'k, T: ElementwiseWidth>(&self, inputs: &[Value<'k, T>]) -> Value<'k, T> {
        self.expression.evaluate(inputs)
    }
}

/// Computation of one element. The constructors apply the rewrites that keep every result.
#[derive(Clone, Debug, PartialEq)]
enum Expression {
    /// Element of the source with this position.
    Input(usize),

    /// Number that is known during extraction.
    Constant(f32),

    /// Truth value that is known during extraction. It only selects between numbers and never remains in a formula.
    Condition(bool),

    /// Number with the opposite sign.
    Negate(Box<Self>),

    /// Rounded sum.
    Add(Box<Self>, Box<Self>),

    /// Rounded difference.
    Subtract(Box<Self>, Box<Self>),

    /// Rounded product.
    Multiply(Box<Self>, Box<Self>),

    /// Product of the first two numbers plus the third one, which rounds once.
    MultiplyAdd(Box<Self>, Box<Self>, Box<Self>),

    /// Power of two.
    PowerOfTwo(Box<Self>),

    /// Logarithm with base two.
    Logarithm(Box<Self>),

    /// Approximate reciprocal.
    Reciprocal(Box<Self>),
}

impl Expression {
    /// Returns the number with the opposite sign.
    fn negate(self) -> Self {
        match self {
            Self::Constant(value) => Self::Constant(-value),
            Self::Negate(value) => *value,
            value => Self::Negate(Box::new(value)),
        }
    }

    /// Returns the sum of two numbers. The sum of an infinity and an input is the infinity.
    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Constant(first), Self::Constant(second)) => Self::Constant(first + second),
            (Self::Constant(value), other) | (other, Self::Constant(value))
                if value.is_infinite() && other.is_finite() =>
            {
                Self::Constant(value)
            }
            (first, second) => Self::Add(Box::new(first), Box::new(second)),
        }
    }

    /// Returns the sum of two numbers. A natural logarithm is added in base two, as
    /// [`ElementwiseArithmetic::with_fused_sums`] describes.
    fn add_logarithm(self, other: Self) -> Self {
        match (self, other) {
            (Self::Multiply(logarithm, factor), value) | (value, Self::Multiply(logarithm, factor))
                if matches!(*logarithm, Self::Logarithm(_)) && *factor == Self::Constant(LN_2) =>
            {
                let sum = match value.scale(LOG2_E) {
                    Self::Multiply(value, factor) => Self::MultiplyAdd(value, factor, logarithm),
                    value => value.add(*logarithm),
                };

                Self::Multiply(Box::new(sum), factor)
            }
            (first, second) => first.add(second),
        }
    }

    /// Returns the difference of two numbers. An input is finite, so its difference from itself is zero.
    fn subtract(self, other: Self) -> Self {
        match (self, other) {
            (Self::Constant(first), Self::Constant(second)) => Self::Constant(first - second),
            (Self::Constant(value), other) if value.is_infinite() && other.is_finite() => Self::Constant(value),
            (other, Self::Constant(value)) if value.is_infinite() && other.is_finite() => Self::Constant(-value),
            (Self::Input(first), Self::Input(second)) if first == second => Self::Constant(0.0),
            (first, second) => Self::Subtract(Box::new(first), Box::new(second)),
        }
    }

    /// Returns the product of two numbers.
    fn multiply(self, other: Self) -> Self {
        match (self, other) {
            (Self::Constant(first), Self::Constant(second)) => Self::Constant(first * second),
            (Self::Constant(1.0), other) | (other, Self::Constant(1.0)) => other,
            (first, second) => Self::Multiply(Box::new(first), Box::new(second)),
        }
    }

    /// Returns `2^(self * log2(e))`. See [`ElementwiseArithmetic::with_fused_sums`] for `is_fused`.
    fn exponential(self, is_fused: bool) -> Self {
        // A product with a larger factor could overflow although the difference does not.
        let value = match self {
            Self::Multiply(first, second) if is_fused => match (*first, *second) {
                (Self::Subtract(first, second), Self::Constant(factor))
                | (Self::Constant(factor), Self::Subtract(first, second))
                    if factor.abs() <= 1.0 =>
                {
                    Self::Subtract(Box::new(first.scale(factor)), Box::new(second.scale(factor)))
                }
                (first, second) => first.multiply(second),
            },
            value => value,
        };

        let exponent = match value {
            Self::Subtract(first, second) if is_fused => {
                let second = second.scale(LOG2_E).negate();
                match *first {
                    Self::Constant(first) => Self::Constant(first * LOG2_E).add(second),
                    first => match first.scale(LOG2_E) {
                        Self::Multiply(first, factor) => Self::MultiplyAdd(first, factor, Box::new(second)),
                        first => first.add(second),
                    },
                }
            }
            value => value.scale(LOG2_E),
        };

        match exponent {
            Self::Constant(value) => Self::Constant(value.exp2()),
            value => Self::PowerOfTwo(Box::new(value)),
        }
    }

    /// Multiplies the number by a constant. An existing constant factor is multiplied first.
    fn scale(self, factor: f32) -> Self {
        match self {
            Self::Multiply(first, second) => match (*first, *second) {
                (value, Self::Constant(existing)) | (Self::Constant(existing), value) => {
                    value.multiply(Self::Constant(existing * factor))
                }
                (first, second) => first.multiply(second).multiply(Self::Constant(factor)),
            },
            value => value.multiply(Self::Constant(factor)),
        }
    }

    /// Returns whether this is an input, its negation or its product with a constant up to one, which are finite.
    /// The product of an input with a larger constant can overflow. Its difference from an infinity is then not always
    /// this infinity, so [`Self::add`] and [`Self::subtract`] must not simplify it.
    fn is_finite(&self) -> bool {
        match self.without_sign().0 {
            Self::Input(_) => true,
            Self::Multiply(first, second) => match (&**first, &**second) {
                (value, Self::Constant(factor)) | (Self::Constant(factor), value) => {
                    factor.abs() <= 1.0 && value.is_finite()
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Returns the number without its outer negation, and whether it has one.
    fn without_sign(&self) -> (&Self, bool) {
        match self {
            Self::Negate(value) => (value, true),
            value => (value, false),
        }
    }

    /// Returns whether the value of this expression can change with a source.
    fn depends(&self, source: usize) -> bool {
        match self {
            Self::Input(input) => *input == source,
            Self::Constant(_) | Self::Condition(_) => false,
            Self::Negate(value) | Self::PowerOfTwo(value) | Self::Logarithm(value) | Self::Reciprocal(value) => {
                value.depends(source)
            }
            Self::Add(first, second) | Self::Subtract(first, second) | Self::Multiply(first, second) => {
                first.depends(source) || second.depends(source)
            }
            Self::MultiplyAdd(first, second, third) => [first, second, third].iter().any(|value| value.depends(source)),
        }
    }

    /// Records the computation.
    #[track_caller]
    fn evaluate<'k, T: ElementwiseWidth>(&self, inputs: &[Value<'k, T>]) -> Value<'k, T> {
        match self {
            Self::Input(source) => inputs[*source],
            Self::Constant(value) => inputs[0].kernel().value(T::splat(*value)),
            Self::Condition(_) => unreachable!("a condition never remains in a formula"),
            Self::Negate(value) => -value.evaluate(inputs),
            Self::Add(first, second) => {
                first.evaluate(inputs).add_rounded(second.evaluate(inputs), Rounding::NearestEven)
            }
            Self::Subtract(first, second) => {
                first.evaluate(inputs).sub_rounded(second.evaluate(inputs), Rounding::NearestEven)
            }
            Self::Multiply(first, second) => {
                first.evaluate(inputs).mul_rounded(second.evaluate(inputs), Rounding::NearestEven)
            }
            Self::MultiplyAdd(first, second, third) => {
                first.evaluate(inputs).mul_add(second.evaluate(inputs), third.evaluate(inputs))
            }
            Self::PowerOfTwo(value) => T::map(value.evaluate(inputs), |value| value.exp2(Subnormals::Flush)),
            Self::Logarithm(value) => T::map(value.evaluate(inputs), |value| value.log2(Subnormals::Flush)),
            Self::Reciprocal(value) => T::map(value.evaluate(inputs), |value| value.reciprocal(Subnormals::Flush)),
        }
    }
}

/// State of [`Elementwise::extract`].
struct Extraction<'o, Extension: KernelExtension> {
    /// Region that contains the formula.
    region: &'o Region<ArrayIrValue<Array>, KernelOperation<Extension>>,

    /// Identity of the region.
    id: RegionId,

    /// Producers of the values of the region.
    producers: KernelProducers,

    /// Values at which the formula starts.
    sources: &'o [(AtomId, ElementwiseSource)],

    /// Accepted changes of the rounding.
    arithmetic: ElementwiseArithmetic,

    /// Axes of the sources that the formula has reached so far.
    axes: Vec<Option<Vec<Option<usize>>>>,

    /// Instructions that the formula has reached so far.
    instructions: BTreeSet<InstructionId>,
}

impl<Extension: KernelExtension> Extraction<'_, Extension> {
    /// Returns the computation of `atom`. The entries of `axes` are the dimensions of the result that the dimensions
    /// of `atom` follow.
    fn expression(
        &mut self,
        atom: AtomId,
        axes: &[Option<usize>],
    ) -> Result<Expression, KernelCompilationError<Error>> {
        if let Some(index) = self.sources.iter().position(|(source, _)| *source == atom) {
            // Reading the same source along different axes would combine different elements of it.
            if self.axes[index].get_or_insert_with(|| axes.to_vec()) != axes {
                return Err(unsupported("source", format!("%{}", atom.index()), "the same axes for each use"));
            }

            return Ok(match self.sources[index].1 {
                ElementwiseSource::Input => Expression::Input(index),
                ElementwiseSource::Number(value) => Expression::Constant(value),
                ElementwiseSource::Condition(value) => Expression::Condition(value),
            });
        }

        let region = self.region;
        if let Some(Atom::Constant(value)) = region.atoms().get(atom.index()) {
            return number(value).ok_or_else(|| unsupported("constant", format!("{value}"), "a single `f32` number"));
        }

        let Some(index) = self.producers.get(atom) else {
            return Err(unsupported("input", format!("%{}", atom.index()), "a source for this input of the region"));
        };

        let (id, instruction) = (InstructionId::new(self.id, index), &region.instructions()[index]);
        let first_visit = self.instructions.insert(id);
        let expression = self.operation(id, instruction, axes)?;

        // Each use of a formula records its instructions again. No caller needs shared intermediate results, whose
        // repeated expansion could also take exponential time.
        if !first_visit && !matches!(expression, Expression::Constant(_)) {
            return Err(self.unsupported(id, instruction, "a single use of each intermediate result"));
        }

        Ok(expression)
    }

    /// Returns the computation of the only output of an instruction.
    fn operation(
        &mut self,
        id: InstructionId,
        instruction: &Instruction<KernelOperation<Extension>>,
        axes: &[Option<usize>],
    ) -> Result<Expression, KernelCompilationError<Error>> {
        let inputs = instruction.inputs();
        let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
            return Err(self.unsupported(id, instruction, "a source for its result"));
        };

        Ok(match operation {
            ArrayOperation::Constant(constant) => number(&ArrayIrValue::Array(constant.value().clone()))
                .ok_or_else(|| self.unsupported(id, instruction, "a single `f32` number"))?,
            ArrayOperation::Broadcast(broadcast) => {
                let shape = self.shape(inputs[0]).unwrap_or_default();
                let outputs = self.shape(instruction.outputs()[0]).unwrap_or_default();
                let follows = broadcast.output_axes().iter().zip(shape);
                let axes = follows.map(|(&axis, extent)| axes[axis].filter(|_| extent == outputs[axis]));
                self.expression(inputs[0], &axes.collect::<Vec<_>>())?
            }
            ArrayOperation::Reshape(reshape) if reshape.output_sharding().is_none() => {
                let axes = self
                    .reshaped_axes(inputs[0], instruction.outputs()[0], axes)
                    .ok_or_else(|| self.unsupported(id, instruction, "a reshape of dimensions of extent one"))?;
                self.expression(inputs[0], &axes)?
            }
            ArrayOperation::ConvertElementType(conversion) if !conversion.bitcast() => {
                let value = self.operand(instruction, 0, axes)?;
                let exact = match (self.data_type(inputs[0]), conversion.data_type()) {
                    (Some(DataType::BF16 | DataType::F32), DataType::F32) => true,
                    (Some(DataType::F32), DataType::BF16) => {
                        // The elements of a `bf16` source are still exact after a conversion to `f32` and a change of
                        // sign.
                        match value.without_sign().0 {
                            Expression::Input(source) => {
                                self.data_type(self.sources[*source].0) == Some(DataType::BF16)
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                };

                if !exact {
                    return Err(self.unsupported(id, instruction, "a conversion that does not round"));
                }

                value
            }
            ArrayOperation::Select(operation) if is_default(operation) => match self.operand(instruction, 0, axes)? {
                Expression::Condition(true) => self.operand(instruction, 1, axes)?,
                Expression::Condition(false) => self.operand(instruction, 2, axes)?,
                _ => return Err(self.unsupported(id, instruction, "a selection by a known condition")),
            },
            ArrayOperation::Neg(operation) if is_default(operation) => self.number(id, instruction, 0, axes)?.negate(),
            ArrayOperation::Add(operation) if is_default(operation) => {
                let (first, second) = (self.number(id, instruction, 0, axes)?, self.number(id, instruction, 1, axes)?);
                if self.arithmetic.fused_sums { first.add_logarithm(second) } else { first.add(second) }
            }
            ArrayOperation::Sub(operation) if is_default(operation) => {
                self.number(id, instruction, 0, axes)?.subtract(self.number(id, instruction, 1, axes)?)
            }
            ArrayOperation::Mul(operation) if is_default(operation) => {
                self.number(id, instruction, 0, axes)?.multiply(self.number(id, instruction, 1, axes)?)
            }
            ArrayOperation::Div(operation) if is_default(operation) => {
                match (self.number(id, instruction, 0, axes)?, self.number(id, instruction, 1, axes)?) {
                    (Expression::Constant(first), Expression::Constant(second)) => Expression::Constant(first / second),
                    (value, Expression::Constant(1.0)) => value,
                    (Expression::Constant(1.0), value) if self.arithmetic.approximate_reciprocals => {
                        Expression::Reciprocal(Box::new(value))
                    }
                    _ => return Err(self.unsupported(id, instruction, "a division of constants or by one")),
                }
            }
            ArrayOperation::Exp(operation) if self.arithmetic.base_two && is_default(operation) => {
                self.number(id, instruction, 0, axes)?.exponential(self.arithmetic.fused_sums)
            }
            ArrayOperation::Log(operation) if self.arithmetic.base_two && is_default(operation) => {
                let logarithm = Expression::Logarithm(Box::new(self.number(id, instruction, 0, axes)?));
                logarithm.multiply(Expression::Constant(LN_2))
            }
            ArrayOperation::Exp(_) | ArrayOperation::Log(_) => {
                let capability = "exponentials and logarithms with base two and the default accuracy";
                return Err(self.unsupported(id, instruction, capability));
            }
            _ => return Err(self.unsupported(id, instruction, "an elementwise operation")),
        })
    }

    /// Returns an operand in `f32` arithmetic. Operations on other types would round differently.
    fn number(
        &mut self,
        id: InstructionId,
        instruction: &Instruction<KernelOperation<Extension>>,
        position: usize,
        axes: &[Option<usize>],
    ) -> Result<Expression, KernelCompilationError<Error>> {
        if self.data_type(instruction.outputs()[0]) != Some(DataType::F32) {
            return Err(self.unsupported(id, instruction, "arithmetic in `f32`"));
        }

        self.operand(instruction, position, axes)
    }

    /// Returns an operand whose shape matches the result of the instruction, or is broadcast to it along dimensions of
    /// extent one and missing leading dimensions.
    fn operand(
        &mut self,
        instruction: &Instruction<KernelOperation<Extension>>,
        position: usize,
        axes: &[Option<usize>],
    ) -> Result<Expression, KernelCompilationError<Error>> {
        let input = instruction.inputs()[position];
        let shape = self.shape(input).unwrap_or_default();
        let outputs = self.shape(instruction.outputs()[0]).unwrap_or_default();
        let missing = outputs.len() - shape.len();
        let follows = shape.iter().zip(&outputs[missing..]).zip(&axes[missing..]);
        let axes = follows.map(|((extent, output), axis)| axis.filter(|_| extent == output)).collect::<Vec<_>>();
        self.expression(input, &axes)
    }

    /// Returns the axes of the input of a reshape, or [`None`] if the reshape moves elements between dimensions.
    fn reshaped_axes(&self, input: AtomId, output: AtomId, axes: &[Option<usize>]) -> Option<Vec<Option<usize>>> {
        let (inputs, outputs) = (self.shape(input)?, self.shape(output)?);
        let mut remaining = outputs.iter().zip(axes).filter(|(extent, _)| **extent != 1);
        let axes = inputs
            .iter()
            .map(|extent| match extent {
                1 => Some(None),
                extent => remaining.next().filter(|(output, _)| *output == extent).map(|(_, axis)| *axis),
            })
            .collect::<Option<Vec<_>>>()?;
        remaining.next().is_none().then_some(axes)
    }

    /// Returns the type of an array.
    fn array_type(&self, atom: AtomId) -> Option<ArrayType> {
        self.region.atoms().get(atom.index())?.r#type().as_array_type().ok().cloned()
    }

    /// Returns the element type of an array.
    fn data_type(&self, atom: AtomId) -> Option<DataType> {
        self.array_type(atom).map(|r#type| r#type.data_type())
    }

    /// Returns the extents of an array with a static shape.
    fn shape(&self, atom: AtomId) -> Option<Vec<usize>> {
        self.array_type(atom)?.static_dimensions()
    }

    /// Returns an error about an instruction.
    fn unsupported(
        &self,
        id: InstructionId,
        instruction: &Instruction<KernelOperation<Extension>>,
        capability: &str,
    ) -> KernelCompilationError<Error> {
        KernelCompilationError::Unsupported {
            owner: "ptx".into(),
            operation: instruction.operation().name(),
            requested: "elementwise formula".into(),
            capability: capability.into(),
            location: Some(Box::new(KernelInstructionLocation::new(id, instruction.provenance().clone()))),
            source: None,
        }
    }
}

/// Returns an error that does not belong to an instruction.
fn unsupported(operation: &'static str, requested: String, capability: &str) -> KernelCompilationError<Error> {
    KernelCompilationError::unsupported("ptx", operation, requested, capability)
}

/// Returns whether all attributes of an operation have their default values.
fn is_default<O: Default + PartialEq>(operation: &O) -> bool {
    *operation == O::default()
}

/// Returns the number in an `f32` array with one element.
fn number(value: &ArrayIrValue<Array>) -> Option<Expression> {
    let ArrayIrValue::Array(array) = value else { return None };
    match array.elements::<f32>().ok()?[..] {
        [value] => Some(Expression::Constant(value)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Accuracy, AddOperation, BroadcastOperation, ConvertElementTypeOperation, DivOperation, ExpOperation,
        LogOperation, MulOperation, NegOperation, Placeholder, ProgramBuilder, ReferenceReadOperation,
        ReferenceWriteOperation, ReshapeOperation, SelectOperation, SubOperation,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess, NoKernelExtension,
    };

    use super::*;
    use crate::kernels::ptx::tests::instructions;

    /// Records the body of a definition with a matrix, a statistic of its columns, a `bf16` matrix and a mask.
    struct Body {
        /// Builder of the entry region.
        builder: ProgramBuilder<ArrayIrValue<Array>, KernelOperation>,

        /// Values of the parameters, with the types `f32[4, 2]`, `f32[1, 2]`, `bf16[4, 2]` and `bool[4, 2]`.
        inputs: [AtomId; 4],
    }

    impl Body {
        /// Records an operation with one result.
        fn apply(&mut self, operation: impl Into<ArrayOperation<Array>>, inputs: &[AtomId]) -> AtomId {
            let operation = ArrayIrOperation::from(operation.into());
            self.builder.add_instruction(operation, vec![], inputs.to_vec(), None).unwrap()[0]
        }

        /// Returns a constant.
        fn number(&mut self, value: f32) -> AtomId {
            self.builder.add_constant(ArrayIrValue::Array(Array::scalar(value).unwrap()))
        }
    }

    /// Extracts the value that `body` returns. The mask has the value `mask`.
    fn extract(
        body: impl FnOnce(&mut Body) -> AtomId,
        mask: bool,
        arithmetic: ElementwiseArithmetic,
    ) -> Result<Elementwise, KernelCompilationError<Error>> {
        let types =
            [(DataType::F32, [4, 2]), (DataType::F32, [1, 2]), (DataType::BF16, [4, 2]), (DataType::Boolean, [4, 2])];
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let mut parameters = types
            .map(|(data_type, shape)| {
                let r#type = ArrayType::new_static(data_type, shape);
                KernelParameter::whole_array(r#type, KernelParameterAccess::ReadOnly).unwrap()
            })
            .to_vec();
        let references =
            parameters.iter().map(|parameter| builder.add_input(parameter.body_type())).collect::<Vec<_>>();
        let inputs = [0, 1, 2, 3].map(|index| {
            builder
                .add_instruction(ReferenceReadOperation::new(), vec![], vec![references[index]], None)
                .unwrap()[0]
        });

        let mut state = Body { builder, inputs };
        let output = body(&mut state);
        let mut builder = state.builder;
        let r#type = builder.atoms()[output.index()].r#type().as_array_type().unwrap().clone();
        parameters.push(KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap());
        let target = builder.add_input(parameters[4].body_type());
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![target, output], None).unwrap();

        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();
        let body = builder.build(vec![], vec![Placeholder; 5], vec![]).unwrap();
        let definition = KernelDefinition::<NoKernelExtension>::new(call, body).unwrap();

        // Building the program can renumber its values.
        let instructions = definition.body().entry_region().instructions();
        let meanings = [
            ElementwiseSource::Input,
            ElementwiseSource::Input,
            ElementwiseSource::Input,
            ElementwiseSource::Condition(mask),
        ];
        let sources = instructions.iter().zip(meanings).map(|(read, meaning)| (read.outputs()[0], meaning));
        let (sources, output) = (sources.collect::<Vec<_>>(), instructions.last().unwrap().inputs()[1]);
        let region = definition.body().entry();
        Elementwise::extract(&definition.verify().unwrap(), region, &sources, output, arithmetic)
    }

    /// Returns the capability that a failed extraction reports.
    fn missing(body: impl FnOnce(&mut Body) -> AtomId, arithmetic: ElementwiseArithmetic) -> (&'static str, String) {
        match extract(body, true, arithmetic).unwrap_err() {
            KernelCompilationError::Unsupported { operation, capability, .. } => (operation, capability),
            error => panic!("expected an unsupported operation, got {error}"),
        }
    }

    /// Records `exp(matrix - select(mask, statistic * ln(2), infinity))`.
    fn masked_exponential(body: &mut Body) -> AtomId {
        let [matrix, statistic, _, mask] = body.inputs;
        let factor = body.number(LN_2);
        let (one, zero) = (body.number(1.0), body.number(0.0));
        let shift = body.apply(MulOperation::new(), &[statistic, factor]);
        let infinity = body.apply(DivOperation::new(), &[one, zero]);
        let shift = body.apply(SelectOperation::new(), &[mask, shift, infinity]);
        let difference = body.apply(SubOperation::new(), &[matrix, shift]);
        body.apply(ExpOperation::new(), &[difference])
    }

    #[test]
    fn test_elementwise_extract() {
        // Each view of the statistic keeps its column axis.
        let formula = extract(
            |body| {
                let [matrix, statistic, ..] = body.inputs;
                let columns = body.apply(ReshapeOperation::new([1, 2], [2]), &[statistic]);
                let output = ArrayType::new_static(DataType::F32, [4, 2]);
                let columns = body.apply(BroadcastOperation::new(output, vec![1]), &[columns]);
                let sum = body.apply(AddOperation::new(), &[matrix, columns]);
                body.apply(MulOperation::new(), &[matrix, sum])
            },
            true,
            ElementwiseArithmetic::default(),
        )
        .unwrap();
        assert_eq!(formula.axes(0), [Some(0), Some(1)]);
        assert_eq!(formula.axes(1), [None, Some(1)]);
        assert_eq!(formula.axes(2), []);
        assert_eq!(formula.instructions().map(InstructionId::index).collect::<Vec<_>>(), [4, 5, 6, 7]);

        // The broadcast of an addition gives the same formula.
        let direct = |body: &mut Body| {
            let [matrix, statistic, ..] = body.inputs;
            let sum = body.apply(AddOperation::new(), &[matrix, statistic]);
            body.apply(MulOperation::new(), &[matrix, sum])
        };
        assert_eq!(extract(direct, true, ElementwiseArithmetic::default()).unwrap(), formula);

        // The order of the operands matters, because it determines the instructions.
        let exchanged = |body: &mut Body| {
            let [matrix, statistic, ..] = body.inputs;
            let sum = body.apply(AddOperation::new(), &[statistic, matrix]);
            body.apply(MulOperation::new(), &[matrix, sum])
        };
        assert_ne!(extract(exchanged, true, ElementwiseArithmetic::default()).unwrap(), formula);
    }

    #[test]
    fn test_elementwise_extract_unsupported() {
        let default = ElementwiseArithmetic::default();
        assert_eq!(
            missing(masked_exponential, default),
            ("exp", "exponentials and logarithms with base two and the default accuracy".to_string()),
        );
        let base_two = default.with_base_two();
        let capability = "exponentials and logarithms with base two and the default accuracy".to_string();
        let exponential = ExpOperation::new().with_accuracy(Accuracy::Highest);
        assert_eq!(missing(|body| body.apply(exponential, &[body.inputs[0]]), base_two), ("exp", capability.clone()));
        let logarithm = LogOperation::new().with_accuracy(Accuracy::Highest);
        assert_eq!(missing(|body| body.apply(logarithm, &[body.inputs[0]]), base_two), ("log", capability));
        assert_eq!(
            missing(|body| body.apply(DivOperation::new(), &[body.inputs[0], body.inputs[1]]), default),
            ("div", "a division of constants or by one".to_string()),
        );
        assert_eq!(
            missing(|body| body.apply(MulOperation::new(), &[body.inputs[2]; 2]), default),
            ("mul", "arithmetic in `f32`".to_string()),
        );
        assert_eq!(
            missing(
                |body| body.apply(ConvertElementTypeOperation::new(DataType::BF16, false), &[body.inputs[0]]),
                default
            ),
            ("convert_element_type", "a conversion that does not round".to_string()),
        );
        assert_eq!(
            missing(|body| body.apply(ReshapeOperation::new([4, 2], [2, 4]), &[body.inputs[0]]), default),
            ("reshape", "a reshape of dimensions of extent one".to_string()),
        );
        assert_eq!(
            missing(
                |body| {
                    let sum = body.apply(AddOperation::new(), &[body.inputs[0]; 2]);
                    body.apply(MulOperation::new(), &[sum; 2])
                },
                default,
            ),
            ("add", "a single use of each intermediate result".to_string()),
        );

        // The second use of the statistic transposes it.
        assert_eq!(
            missing(
                |body| {
                    let output = ArrayType::new_static(DataType::F32, [2, 2]);
                    let columns = body.apply(ReshapeOperation::new([1, 2], [2]), &[body.inputs[1]]);
                    let rows = body.apply(BroadcastOperation::new(output.clone(), vec![0]), &[columns]);
                    let columns = body.apply(BroadcastOperation::new(output, vec![1]), &[columns]);
                    body.apply(MulOperation::new(), &[rows, columns])
                },
                default,
            ),
            ("source", "the same axes for each use".to_string()),
        );
    }

    #[test]
    fn test_elementwise_constant() {
        // A hidden element has an infinite shift.
        let base_two = ElementwiseArithmetic::default().with_base_two();
        assert_eq!(extract(masked_exponential, false, base_two).unwrap().constant(), Some(0.0));
        assert_eq!(extract(masked_exponential, true, base_two).unwrap().constant(), None);

        // An input is finite, so it cancels.
        let difference = |body: &mut Body| body.apply(SubOperation::new(), &[body.inputs[0]; 2]);
        assert_eq!(extract(difference, true, ElementwiseArithmetic::default()).unwrap().constant(), Some(0.0));
    }

    #[test]
    fn test_elementwise_identity() {
        let formula = extract(
            |body| {
                let one = body.number(1.0);
                let value = body.apply(ConvertElementTypeOperation::new(DataType::F32, false), &[body.inputs[2]]);
                let value = body.apply(DivOperation::new(), &[value, one]);
                body.apply(ConvertElementTypeOperation::new(DataType::BF16, false), &[value])
            },
            true,
            ElementwiseArithmetic::default(),
        );
        assert_eq!(formula.unwrap().identity(), Some(2));
    }

    #[test]
    fn test_elementwise_product() {
        let product = |body: &mut Body| {
            let value = body.apply(ConvertElementTypeOperation::new(DataType::F32, false), &[body.inputs[2]]);
            let value = body.apply(NegOperation::new(), &[value]);
            body.apply(MulOperation::new(), &[value, body.inputs[0]])
        };
        let formula = extract(product, true, ElementwiseArithmetic::default()).unwrap();
        assert_eq!(formula.product(), Some((2, 0, true)));

        let negated = |body: &mut Body| {
            let value = product(body);
            body.apply(NegOperation::new(), &[value])
        };
        assert_eq!(extract(negated, true, ElementwiseArithmetic::default()).unwrap().product(), Some((2, 0, false)));

        let sum = |body: &mut Body| body.apply(AddOperation::new(), &[body.inputs[0]; 2]);
        assert_eq!(extract(sum, true, ElementwiseArithmetic::default()).unwrap().product(), None);
    }

    #[test]
    fn test_elementwise_exponent() {
        let difference = |body: &mut Body| body.apply(SubOperation::new(), &[body.inputs[0], body.inputs[1]]);
        let exponential = |body: &mut Body| {
            let difference = difference(body);
            body.apply(ExpOperation::new(), &[difference])
        };
        let scaled = |body: &mut Body| {
            let (difference, factor) = (difference(body), body.number(LOG2_E));
            body.apply(MulOperation::new(), &[difference, factor])
        };
        let base_two = ElementwiseArithmetic::default().with_base_two();
        let exponent = extract(scaled, true, base_two).unwrap();
        assert_eq!(extract(exponential, true, base_two).unwrap().exponent(), Some(exponent.clone()));
        assert_eq!(exponent.exponent(), None);
    }

    #[test]
    fn test_elementwise_slope_and_offset() {
        let exponential = |arithmetic: ElementwiseArithmetic| {
            let exponential = |body: &mut Body| {
                let difference = body.apply(SubOperation::new(), &[body.inputs[0], body.inputs[1]]);
                body.apply(ExpOperation::new(), &[difference])
            };
            extract(exponential, true, arithmetic).unwrap().exponent().unwrap()
        };
        let base_two = ElementwiseArithmetic::default().with_base_two();
        let exponent = exponential(base_two.with_fused_sums());
        let offset = |body: &mut Body| {
            let factor = body.number(LOG2_E);
            let product = body.apply(MulOperation::new(), &[body.inputs[1], factor]);
            body.apply(NegOperation::new(), &[product])
        };
        let (slope, actual) = exponent.slope_and_offset(0).unwrap();
        assert_eq!(slope, LOG2_E);
        assert_eq!(actual.expression, extract(offset, true, base_two).unwrap().expression);

        // The second source is in the offset, and the last formula rounds the difference first.
        assert_eq!(exponent.slope_and_offset(1), None);
        assert_eq!(exponential(base_two).slope_and_offset(0), None);

        // A scale of the scores goes into the slope, and a hidden score has a probability of zero.
        let scaled = |body: &mut Body, normalizer| {
            let scale = body.number(0.125);
            let score = body.apply(MulOperation::new(), &[body.inputs[0], scale]);
            let difference = body.apply(SubOperation::new(), &[score, normalizer]);
            body.apply(ExpOperation::new(), &[difference])
        };
        let arithmetic = base_two.with_fused_sums();
        let visible = extract(|body: &mut Body| scaled(body, body.inputs[1]), true, arithmetic).unwrap();
        let (slope, _) = visible.exponent().unwrap().slope_and_offset(0).unwrap();
        assert_eq!(slope, 0.125 * LOG2_E);

        // The scale can also belong to the difference, unless a product with it could overflow.
        let scaled_difference = |scale| {
            let exponential = |body: &mut Body| {
                let difference = body.apply(SubOperation::new(), &[body.inputs[0], body.inputs[1]]);
                let scale = body.number(scale);
                let product = body.apply(MulOperation::new(), &[scale, difference]);
                body.apply(ExpOperation::new(), &[product])
            };
            extract(exponential, true, arithmetic).unwrap()
        };
        let (slope, offset) = scaled_difference(0.125).exponent().unwrap().slope_and_offset(0).unwrap();
        assert_eq!(slope, 0.125 * LOG2_E);
        let expected = Expression::Input(1).multiply(Expression::Constant(0.125 * LOG2_E)).negate();
        assert_eq!(offset.expression, expected);
        assert_eq!(scaled_difference(2.0).exponent().unwrap().slope_and_offset(0), None);

        let hidden = |body: &mut Body| {
            let infinity = body.number(f32::INFINITY);
            scaled(body, infinity)
        };
        assert_eq!(extract(hidden, true, arithmetic).unwrap().expression, Expression::Constant(0.0));
    }

    #[test]
    fn test_elementwise_evaluate() {
        let fused = ElementwiseArithmetic::default().with_base_two().with_fused_sums();
        let probability = extract(masked_exponential, true, fused).unwrap();
        let formula = extract(
            |body| {
                let [matrix, statistic, ..] = body.inputs;
                let two = body.number(2.0);
                let scaled = body.apply(MulOperation::new(), &[matrix, two]);
                body.apply(SubOperation::new(), &[scaled, statistic])
            },
            true,
            ElementwiseArithmetic::default(),
        )
        .unwrap();

        // The factor of the statistic cancels `log2(e)` exactly.
        let ptx = instructions(|_, data, sink| {
            let [first, second, ..] = data.cast::<f32>().load_vector::<4>();
            sink.keep((probability.evaluate(&[first, second]), formula.evaluate(&[first, second])));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v4.b32 {%r1, %r2, %r3, %r4}, [%rd2];
                neg.f32 %r5, %r2;
                fma.rn.f32 %r6, %r1, 0f3fb8aa3b, %r5;
                ex2.approx.ftz.f32 %r7, %r6;
                mul.rn.f32 %r8, %r1, 0f40000000;
                sub.rn.f32 %r9, %r8, %r2;
            "},
        );

        let ptx = instructions(|_, data, sink| {
            let [first, second] = data.cast::<Pair<f32>>().load_vector::<2>();
            sink.keep((probability.evaluate(&[first, second]), formula.evaluate(&[first, second])));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b64 {%rd3, %rd4}, [%rd2];
                mov.b64 {%r1, %r2}, %rd4;
                neg.f32 %r3, %r1;
                neg.f32 %r4, %r2;
                mov.b64 %rd5, {%r3, %r4};
                mov.b64 %rd6, 0x3fb8aa3b3fb8aa3b;
                fma.rn.f32x2 %rd7, %rd3, %rd6, %rd5;
                mov.b64 {%r5, %r6}, %rd7;
                ex2.approx.ftz.f32 %r7, %r5;
                ex2.approx.ftz.f32 %r8, %r6;
                mov.b64 %rd8, {%r7, %r8};
                mov.b64 %rd9, 0x4000000040000000;
                mul.rn.f32x2 %rd10, %rd3, %rd9;
                sub.rn.f32x2 %rd11, %rd10, %rd4;
            "},
        );

        // Without fused sums, the difference is rounded before it is scaled.
        let approximate = ElementwiseArithmetic::default().with_base_two().with_approximate_reciprocals();
        let formula = extract(
            |body| {
                let [matrix, statistic, ..] = body.inputs;
                let difference = body.apply(SubOperation::new(), &[matrix, statistic]);
                body.apply(ExpOperation::new(), &[difference])
            },
            true,
            approximate,
        )
        .unwrap();
        let logarithm = extract(|body| body.apply(LogOperation::new(), &[body.inputs[1]]), true, approximate).unwrap();
        let reciprocal = |body: &mut Body| {
            let one = body.number(1.0);
            body.apply(DivOperation::new(), &[one, body.inputs[1]])
        };
        let reciprocal = extract(reciprocal, true, approximate).unwrap();
        let ptx = instructions(|_, data, sink| {
            let inputs = data.cast::<f32>().load_vector::<2>();
            sink.keep((formula.evaluate(&inputs), logarithm.evaluate(&inputs), reciprocal.evaluate(&inputs)));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                sub.rn.f32 %r3, %r1, %r2;
                mul.rn.f32 %r4, %r3, 0f3fb8aa3b;
                ex2.approx.ftz.f32 %r5, %r4;
                lg2.approx.ftz.f32 %r6, %r2;
                mul.rn.f32 %r7, %r6, 0f3f317218;
                rcp.approx.ftz.f32 %r8, %r2;
            "},
        );

        // The logarithm can be the first or the second term.
        let sum = |is_first: bool| {
            let sum = |body: &mut Body| {
                let [value, statistic, ..] = body.inputs;
                let logarithm = body.apply(LogOperation::new(), &[statistic]);
                let terms = if is_first { [logarithm, value] } else { [value, logarithm] };
                body.apply(AddOperation::new(), &terms)
            };
            extract(sum, true, fused).unwrap()
        };
        assert_eq!(sum(true), sum(false));
        let ptx = instructions(|_, data, sink| {
            sink.keep(sum(true).evaluate(&data.cast::<f32>().load_vector::<2>()));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                lg2.approx.ftz.f32 %r3, %r2;
                fma.rn.f32 %r4, %r1, 0f3fb8aa3b, %r3;
                mul.rn.f32 %r5, %r4, 0f3f317218;
            "},
        );

        // A constant factor of the value joins the one of the base, so the multiply-add stays one instruction.
        let scaled = |body: &mut Body| {
            let factor = body.number(0.125);
            let value = body.apply(MulOperation::new(), &[body.inputs[0], factor]);
            let logarithm = body.apply(LogOperation::new(), &[body.inputs[1]]);
            body.apply(AddOperation::new(), &[value, logarithm])
        };
        let logarithm = Expression::Logarithm(Box::new(Expression::Input(1)));
        let factor = Expression::Constant(0.125 * LOG2_E);
        let sum = Expression::MultiplyAdd(Box::new(Expression::Input(0)), Box::new(factor), Box::new(logarithm));
        let expected = Expression::Multiply(Box::new(sum), Box::new(Expression::Constant(LN_2)));
        assert_eq!(extract(scaled, true, fused).unwrap().expression, expected);
    }
}
