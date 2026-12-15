//! Portable kernels for computations that a compiler can recognize in an ordinary program. The compiler must check the
//! original computation, including its effects, precision and outputs, before proposing a [`KernelPattern`]. The
//! resulting [`KernelDefinition`] needs the same verification and numerical qualification as any other candidate.

use serde::{Deserialize, Serialize};

use ryft_core::{ArrayType, DataType, Dimension, Memory, TypeError, bf16};
use ryft_macros::kernel;

use crate::calls::{KernelDefinition, KernelError};

/// A computation that can be expressed as an independent kernel. Both products use default dot precision, accumulate
/// in `F32` and return one `F32[M, N]` array. Each program computes a complete `32 × 64` output tile in one dot.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KernelPattern {
    /// Multiplies `BF16[M, K]` by `BF16[K, N]`.
    MatrixProduct,

    /// Multiplies `BF16[M, K]` queries by the transpose of `BF16[N, K]` keys, then multiplies the result by a rank-0
    /// `F32` scale.
    ScaledScores,
}

impl KernelPattern {
    /// Checks the inputs and output size without tracing the kernel. The scale, when present, is the last input.
    /// The output `[M, N]` must have a positive multiple of 32 rows and a positive multiple of 64 columns.
    /// The contraction extent `K` must be 16, 32, 64 or 128.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError`] if the inputs do not match the signature, have dynamic shapes, explicit layout, sharding
    /// or nondefault memory, or if an array exceeds the host array size limit.
    pub fn validate_inputs(self, inputs: &[ArrayType]) -> Result<(), KernelError> {
        let (left, right) = match (self, inputs) {
            (Self::MatrixProduct, [left, right]) => (left, right),
            (Self::ScaledScores, [queries, keys, scale]) => {
                if scale.data_type() != DataType::F32 || scale.rank() != 0 {
                    return Err(TypeError::invalid("scaled scores require a scalar `F32` scale").into());
                }
                (queries, keys)
            }
            (Self::MatrixProduct, _) => return Err(TypeError::invalid("matrix product requires two inputs").into()),
            (Self::ScaledScores, _) => return Err(TypeError::invalid("scaled scores require three inputs").into()),
        };

        if inputs
            .iter()
            .any(|input| input.layout().is_some() || input.sharding().is_some() || input.memory() != Memory::Device)
        {
            return Err(TypeError::invalid("kernel outlining requires default memory and no layout or sharding").into());
        }

        if left.data_type() != DataType::BF16 || right.data_type() != DataType::BF16 {
            return Err(TypeError::invalid("kernel outlining requires two `BF16` matrices").into());
        }

        let (
            [Dimension::Static(rows), Dimension::Static(depth)],
            [Dimension::Static(first), Dimension::Static(second)],
        ) = (left.shape().dimensions(), right.shape().dimensions())
        else {
            return Err(TypeError::invalid("kernel outlining requires two static matrices").into());
        };

        let (contraction, columns) = match self {
            Self::MatrixProduct => (first, second),
            Self::ScaledScores => (second, first),
        };

        if depth != contraction || !matches!(depth, 16 | 32 | 64 | 128) {
            return Err(
                TypeError::invalid("both contraction extents must be equal and one of 16, 32, 64 or 128").into()
            );
        }

        if *rows == 0 || *columns == 0 || !rows.is_multiple_of(32) || !columns.is_multiple_of(64) {
            return Err(TypeError::invalid("outlined output must consist of nonempty complete 32 × 64 tiles").into());
        }

        for (height, width, bytes) in
            [(rows, depth, size_of::<bf16>()), (depth, columns, size_of::<bf16>()), (rows, columns, size_of::<f32>())]
        {
            if height.checked_mul(*width).is_none_or(|count| count > isize::MAX as usize / bytes) {
                return Err(TypeError::invalid("outlined array exceeds the host array size limit").into());
            }
        }

        Ok(())
    }

    /// Traces the kernel for the given input types in operand order.
    ///
    /// # Errors
    ///
    /// Returns [`KernelError`] if [`Self::validate_inputs`] rejects the inputs or tracing the kernel fails.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use ryft_core::{ArrayType, DataType};
    /// # use ryft_kernels::{KernelError, KernelPattern};
    /// # fn example() -> Result<(), KernelError> {
    /// let queries = ArrayType::new_static(DataType::BF16, [64, 32]);
    /// let keys = ArrayType::new_static(DataType::BF16, [128, 32]);
    /// let scale = ArrayType::scalar(DataType::F32);
    /// let scores = KernelPattern::ScaledScores.definition(&[queries, keys, scale])?;
    /// assert_eq!(scores.operation().grid().static_extents(), Some(vec![2, 2]));
    /// # Ok(())
    /// # }
    /// # example().unwrap();
    /// ```
    pub fn definition(self, inputs: &[ArrayType]) -> Result<KernelDefinition, KernelError> {
        self.validate_inputs(inputs)?;
        match self {
            Self::MatrixProduct => matrix_product::definition(&inputs[0], &inputs[1]),
            Self::ScaledScores => scaled_scores::definition(&inputs[0], &inputs[1], &inputs[2]),
        }
    }
}

/// Reads one complete contraction window from each matrix for every output tile. Both kernels use 32 rows so the
/// default Triton lowering on SM100 can emit a dot without architecture-specific tensor memory instructions.
#[kernel(crate = "crate", grid(row = left.shape()[0] / 32, column = right.shape()[1] / 64))]
fn matrix_product(
    #[input(data_type = BF16, rank = 2, block = [32, left.shape()[1]], index = [row, 0])] left: &Array,
    #[input(data_type = BF16, rank = 2, block = [right.shape()[0], 64], index = [0, column])] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], block = [32, 64], index = [row, column])]
    output: &mut Array,
) {
    output.store(left.load().dot::<f32>(right.load()));
}

/// Transposes only the current key tile and applies the scale after accumulation.
#[kernel(crate = "crate", grid(row = queries.shape()[0] / 32, column = keys.shape()[0] / 64))]
fn scaled_scores(
    #[input(data_type = BF16, rank = 2, block = [32, queries.shape()[1]], index = [row, 0])] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [64, keys.shape()[1]], index = [column, 0])] keys: &Array,
    #[input(data_type = F32, rank = 0)] scale: &Array,
    #[output(data_type = F32, shape = [queries.shape()[0], keys.shape()[0]], block = [32, 64], index = [row, column])]
    output: &mut Array,
) {
    output.store(queries.load().dot::<f32>(keys.load().transpose([1, 0])) * scale.load());
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, DimensionBounds, DimensionVariable, Layout, LogicalMesh, MeshAxis, MeshAxisType, Sharding,
        StridedLayout, Typed,
    };

    use super::KernelPattern::{MatrixProduct, ScaledScores};
    use super::*;

    #[test]
    fn test_kernel_pattern_validate_inputs() {
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let scale = ArrayType::scalar(DataType::F32);
        let inputs = [matrix.clone(), matrix.clone(), scale];
        assert_eq!(MatrixProduct.validate_inputs(&inputs[..2]), Ok(()));
        assert_eq!(ScaledScores.validate_inputs(&inputs), Ok(()));
        assert_eq!(
            MatrixProduct.validate_inputs(&inputs),
            Err(TypeError::invalid("matrix product requires two inputs").into()),
        );
        assert_eq!(
            ScaledScores.validate_inputs(&inputs[..2]),
            Err(TypeError::invalid("scaled scores require three inputs").into()),
        );
        for scale in [ArrayType::new_static(DataType::F32, [1]), ArrayType::scalar(DataType::BF16)] {
            assert_eq!(
                ScaledScores.validate_inputs(&[matrix.clone(), matrix.clone(), scale]),
                Err(TypeError::invalid("scaled scores require a scalar `F32` scale").into()),
            );
        }
        assert_eq!(
            MatrixProduct.validate_inputs(&[matrix.clone(), matrix.with_data_type(DataType::F16)]),
            Err(TypeError::invalid("kernel outlining requires two `BF16` matrices").into()),
        );
    }

    #[test]
    fn test_kernel_pattern_validate_inputs_shapes() {
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let rows = DimensionVariable::new("rows", DimensionBounds::unbounded());
        let dynamic = ArrayType::from_dimensions(DataType::BF16, &[Dimension::from(rows), Dimension::Static(64)]);
        assert_eq!(
            MatrixProduct.validate_inputs(&[dynamic, matrix.clone()]),
            Err(TypeError::invalid("kernel outlining requires two static matrices").into()),
        );
        let wide = ArrayType::new_static(DataType::BF16, [128, isize::MAX as usize / 256 + 1]);
        let short = ArrayType::new_static(DataType::BF16, [32, 128]);
        assert_eq!(
            MatrixProduct.validate_inputs(&[short, wide]),
            Err(TypeError::invalid("outlined array exceeds the host array size limit").into()),
        );
        for shape in [[0, 64], [65, 64]] {
            let left = ArrayType::new_static(DataType::BF16, shape);
            assert_eq!(
                MatrixProduct.validate_inputs(&[left, matrix.clone()]),
                Err(TypeError::invalid("outlined output must consist of nonempty complete 32 × 64 tiles").into()),
            );
        }
        let contraction = TypeError::invalid("both contraction extents must be equal and one of 16, 32, 64 or 128");
        for (left, right) in [(0, 0), (8, 8), (48, 48), (256, 256), (64, 32)] {
            let queries = ArrayType::new_static(DataType::BF16, [64, left]);
            let keys = ArrayType::new_static(DataType::BF16, [64, right]);
            assert_eq!(
                ScaledScores.validate_inputs(&[queries, keys, ArrayType::scalar(DataType::F32)]),
                Err(contraction.clone().into()),
            );
        }
        for rows in [usize::MAX / 256 + 1, usize::MAX / 64 + 1] {
            let left = ArrayType::new_static(DataType::BF16, [rows, 64]);
            assert_eq!(
                MatrixProduct.validate_inputs(&[left, matrix.clone()]),
                Err(TypeError::invalid("outlined array exceeds the host array size limit").into()),
            );
        }
    }

    #[test]
    fn test_kernel_pattern_validate_inputs_placement() {
        let left = ArrayType::new_static(DataType::BF16, [64, 64]);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        for right in [
            left.clone().with_memory(Memory::Host { pinned: true }),
            left.clone().with_layout(Layout::Strided(StridedLayout::new(vec![128, 2]))),
            left.clone().with_sharding(Sharding::replicated(mesh, 2)).unwrap(),
        ] {
            assert_eq!(
                MatrixProduct.validate_inputs(&[left.clone(), right]),
                Err(TypeError::invalid("kernel outlining requires default memory and no layout or sharding").into()),
            );
        }
    }

    #[test]
    fn test_kernel_pattern_definition() {
        // The unit term survives F32 accumulation even where BF16 would round it away. Cross a tile boundary
        // on both axes and use different row and column values to detect an accidental transpose.
        let mut queries = vec![bf16::from_f32(0.0); 128 * 16];
        let mut keys = queries.clone();
        let mut columns = queries.clone();
        for index in 0..128 {
            queries[index * 16] = bf16::from_f32((index + 1) as f32);
            queries[index * 16 + 1] = bf16::from_f32(1.0);
            keys[index * 16] = bf16::from_f32((index + 2) as f32);
            keys[index * 16 + 1] = bf16::from_f32(1.0);
            columns[index] = keys[index * 16];
            columns[index + 128] = keys[index * 16 + 1];
        }
        let left = Array::matrix(128, 16, queries).unwrap();
        let right = Array::matrix(16, 128, columns).unwrap();
        let expected =
            (0..128 * 128).map(|index| ((index / 128 + 1) * (index % 128 + 2) + 1) as f32).collect::<Vec<_>>();
        let inputs = [left.clone(), right];
        let product = MatrixProduct.definition(&inputs.each_ref().map(|input| input.r#type().into_owned())).unwrap();
        assert_eq!(product.operation().grid().static_extents(), Some(vec![4, 2]));
        assert_eq!(product.interpret(inputs.into(), 8), Ok(vec![Array::matrix(128, 128, expected.clone()).unwrap()]));

        let inputs = [left, Array::matrix(128, 16, keys).unwrap(), Array::scalar(-0.5f32).unwrap()];
        let scores = ScaledScores.definition(&inputs.each_ref().map(|input| input.r#type().into_owned())).unwrap();
        let scaled = expected.into_iter().map(|value| value * -0.5).collect();
        assert_eq!(scores.operation().grid().static_extents(), Some(vec![4, 2]));
        assert_eq!(scores.interpret(inputs.into(), 8), Ok(vec![Array::matrix(128, 128, scaled).unwrap()]));
    }

    #[test]
    fn test_kernel_pattern_definition_semantic_key() {
        for depth in [16, 32, 64, 128] {
            let left = ArrayType::new_static(DataType::BF16, [32, depth]);
            let right = ArrayType::new_static(DataType::BF16, [depth, 128]);
            let keys = ArrayType::new_static(DataType::BF16, [128, depth]);
            let scale = ArrayType::scalar(DataType::F32);
            let cases = [(MatrixProduct, vec![left.clone(), right]), (ScaledScores, vec![left, keys, scale])];
            for (pattern, inputs) in cases {
                let definition = pattern.definition(&inputs).unwrap();
                definition.verify().unwrap();
                let (decoded, restored): (KernelPattern, KernelDefinition) =
                    serde_json::from_slice(&serde_json::to_vec(&(pattern, &definition)).unwrap()).unwrap();
                assert_eq!(decoded, pattern);
                let key = definition.semantic_key().unwrap();
                assert_eq!(restored.semantic_key().unwrap(), key);
                assert_eq!(decoded.definition(&inputs).unwrap().semantic_key().unwrap(), key);

                // Execute the restored body at every legal depth, including the smallest supported row count.
                let left = Array::matrix(32, depth, vec![bf16::ONE; 32 * depth]).unwrap();
                let data = vec![bf16::from_f32(0.5); 128 * depth];
                let (arguments, factor) = match pattern {
                    MatrixProduct => (vec![left, Array::matrix(depth, 128, data).unwrap()], 0.5),
                    ScaledScores => {
                        (vec![left, Array::matrix(128, depth, data).unwrap(), Array::scalar(0.25f32).unwrap()], 0.125)
                    }
                };
                let expected = Array::matrix(32, 128, vec![factor * depth as f32; 32 * 128]).unwrap();
                assert_eq!(restored.interpret(arguments, 2), Ok(vec![expected]));
            }
        }
    }
}
