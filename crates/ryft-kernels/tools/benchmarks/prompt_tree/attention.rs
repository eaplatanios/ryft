//! Compile the same masked products with different schedules and visit encodings.

use ryft::xla::ArrayCompilationTracer as Tracer;
use ryft::{ConvertElementType, DataType, Mul, ProgramError, Reduce, ReductionKind, Reshape, Transpose};

use super::{
    Backend, Case, HEADS, Pass, absolute_global, absolute_local, cutile_global, cutile_local, mosaic_global,
    mosaic_local,
};

impl Case {
    pub(super) fn attention(&self, pass: Pass, inputs: &[Tracer]) -> Result<Vec<Tracer>, ProgramError> {
        macro_rules! call {
            // Specialize each kernel for its local and global visit widths. Mosaic needs 32 columns globally.
            ($kernel:ident, $local:literal, $global:literal, $($arg:expr),+ $(,)?) => {
                match (self.backend, self.size) {
                    (Backend::Mosaic, 256) => mosaic_local::$kernel::<$local, 256, _>($($arg),+),
                    (Backend::Mosaic, 512) => mosaic_global::$kernel::<32, 512, _>($($arg),+),
                    (Backend::CuTile, 256) => cutile_local::$kernel::<$local, 256, _>($($arg),+),
                    (Backend::CuTile, 512) => cutile_global::$kernel::<$global, 512, _>($($arg),+),
                    (Backend::Absolute, 256) => absolute_local::$kernel::<$local, 256, _>($($arg),+),
                    (Backend::Absolute, 512) => absolute_global::$kernel::<$global, 512, _>($($arg),+),
                    _ => unreachable!(),
                }
            };
        }

        let [
            queries,
            keys,
            values,
            cotangents,
            ends,
            tiles,
            counts,
            query_tiles,
            query_counts,
            key_tiles,
            key_counts,
            value_tiles,
            value_counts,
            saved @ ..,
        ] = inputs
        else {
            unreachable!()
        };
        let Case { tokens, groups, size, .. } = *self;
        let query = queries.reshape([tokens, HEADS * size])?;
        let key = keys.reshape([tokens, groups * size])?;
        let value = values.reshape([tokens, groups * size])?;
        let cotangent = cotangents.reshape([tokens, HEADS * size])?;
        let end_rows = ends.reshape([1, tokens])?;

        let (output, maxima, normalizers) = if matches!(pass, Pass::Forward | Pass::Joint | Pass::Export) {
            let (output, maxima, normalizers) =
                call!(forward, 64, 32, &query, &key, &value, &end_rows, tiles, counts,)?;
            let output = output.reshape([tokens, HEADS, size])?;
            if pass == Pass::Forward {
                return Ok(vec![output, maxima, normalizers]);
            }
            (output, maxima, normalizers)
        } else {
            (saved[0].clone(), saved[1].clone(), saved[2].clone())
        };

        // Only the individual gradients get a precomputed correction. Backward starts with the three forward results.
        let projection = if matches!(pass, Pass::Backward | Pass::Joint | Pass::Export) {
            cotangents
                .convert_element_type(DataType::F32)?
                .mul(&output.convert_element_type(DataType::F32)?)?
                .reduce(&[2], ReductionKind::Sum)?
                .transpose([1, 0])?
        } else {
            saved[3].clone()
        };

        let mut outputs = Vec::new();
        if matches!(pass, Pass::Joint | Pass::Export) {
            outputs.push(output);
        }

        let all = matches!(pass, Pass::Backward | Pass::Joint | Pass::Export);
        if all || pass == Pass::Dq {
            let gradient = call!(
                query_gradients,
                32,
                16,
                &query,
                &key,
                &value,
                &cotangent,
                &maxima,
                &normalizers,
                &projection,
                &end_rows,
                query_tiles,
                query_counts,
            )?;
            outputs.push(gradient.reshape([tokens, HEADS, size])?);
        }

        if all || pass == Pass::Dk {
            let gradient = call!(
                key_gradients,
                32,
                16,
                &query,
                &key,
                &value,
                &cotangent,
                &maxima,
                &normalizers,
                &projection,
                ends,
                key_tiles,
                key_counts,
            )?;
            outputs.push(self.sum_heads(&gradient)?);
        }

        if all || pass == Pass::Dv {
            let gradient = call!(
                value_gradients,
                64,
                32,
                &query,
                &key,
                &cotangent,
                &maxima,
                &normalizers,
                ends,
                value_tiles,
                value_counts,
            )?;
            outputs.push(self.sum_heads(&gradient)?);
        }

        if pass == Pass::Export {
            outputs.extend([maxima, normalizers, projection]);
        }
        Ok(outputs)
    }

    fn sum_heads(&self, input: &Tracer) -> Result<Tracer, ProgramError> {
        input
            .reshape([self.tokens, self.groups, HEADS / self.groups, self.size])?
            .convert_element_type(DataType::F32)?
            .reduce(&[2], ReductionKind::Sum)?
            .convert_element_type(DataType::BF16)
    }
}
