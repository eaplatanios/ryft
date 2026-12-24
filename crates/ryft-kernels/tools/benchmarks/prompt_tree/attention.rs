//! Compile the same masked products with different schedules and visit encodings.

use ryft::xla::ArrayCompilationTracer as Tracer;
use ryft::{ConvertElementType, DataType, Mul, ProgramError, Reduce, ReductionKind, Reshape, Transpose};

use super::{Backend, Case, HEADS, Pass, cutile_global, cutile_local, fused, mosaic_global, mosaic_local};

impl Case {
    pub(super) fn attention(&self, pass: Pass, inputs: &[Tracer]) -> Result<Vec<Tracer>, ProgramError> {
        macro_rules! call {
            // The two score gradients specify their pipeline depth on each loop.
            ($kernel:ident, $local:literal $(=> $local_stages:literal)?, $global:literal $(=> $global_stages:literal)?,
             $cutile:literal, $($arg:expr),+ $(,)?) => {
                match (self.backend, self.size) {
                    (Backend::Mosaic | Backend::Fused, 256) => {
                        mosaic_local::$kernel::<u8, $local, 256, $($local_stages,)? _>($($arg),+)
                    }
                    (Backend::Mosaic | Backend::Fused, 512) => {
                        mosaic_global::$kernel::<u32, $global, 512, $($global_stages,)? _>($($arg),+)
                    }
                    (Backend::CuTile, 256) => cutile_local::$kernel::<u8, $local, 256, _>($($arg),+),
                    (Backend::CuTile, 512) => cutile_global::$kernel::<u8, $cutile, 512, _>($($arg),+),
                    (Backend::Absolute, 256) => cutile_local::$kernel::<u32, $local, 256, _>($($arg),+),
                    (Backend::Absolute, 512) => cutile_global::$kernel::<u32, $cutile, 512, _>($($arg),+),
                    _ => unreachable!(),
                }
            };
        }

        let [queries, keys, values, cotangents, ends, tiles, counts, rest @ ..] = inputs else { unreachable!() };
        let (backward, saved) = rest.split_at(if self.backend == Backend::Fused { 0 } else { 6 });
        let Case { tokens, groups, size, .. } = *self;
        let query = queries.reshape([tokens, HEADS * size])?;
        let key = keys.reshape([tokens, groups * size])?;
        let value = values.reshape([tokens, groups * size])?;
        let cotangent = cotangents.reshape([tokens, HEADS * size])?;
        let end_rows = ends.reshape([1, tokens])?;

        let (output, maxima, normalizers) = if matches!(pass, Pass::Forward | Pass::Joint | Pass::Export) {
            let (output, maxima, normalizers) =
                call!(forward, 64, 64, 32, &query, &key, &value, &end_rows, tiles, counts,)?;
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

        if self.backend == Backend::Fused {
            let gradients =
                if size == 256 { fused::backward::<256, 2, Tracer> } else { fused::backward::<512, 8, Tracer> };
            let (dq, dk, dv) = gradients(&query, &key, &value, &cotangent, &maxima, &normalizers, &projection, ends)?;
            outputs.push(dq.reshape([tokens, HEADS, size])?);
            outputs.push(dk.reshape([tokens, groups, size])?);
            outputs.push(dv.reshape([tokens, groups, size])?);
            return Ok(outputs);
        }

        let [query_tiles, query_counts, key_tiles, key_counts, value_tiles, value_counts] = backward else {
            unreachable!()
        };
        let all = matches!(pass, Pass::Backward | Pass::Joint | Pass::Export);
        if all || pass == Pass::Dq {
            let gradient = call!(
                query_gradients,
                32 => 4,
                16 => 2,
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
                32 => 4,
                16 => 2,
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
