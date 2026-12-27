//! Generate a branching test case or load the full tree. All host copies and checks run outside the timed calls.

use std::iter::successors;
use std::time::Instant;
use std::{env, fs, thread};

use ryft::xla::{Array as XlaArray, Session, Value};
use ryft::{Array, ArrayType, ConvertElementType, DataType, Typed, bf16};

use super::{Backend, Case, HEADS, Pass, Result};

const INPUTS: [&str; 13] = [
    "q",
    "k",
    "v",
    "dy",
    "ends",
    "forward_tiles",
    "forward_counts",
    "dq_tiles",
    "dq_counts",
    "dk_tiles",
    "dk_counts",
    "dv_tiles",
    "dv_counts",
];
const OUTPUTS: [&str; 7] = ["o", "dq", "dk", "dv", "max", "norm", "projection"];

impl Case {
    pub(super) fn inputs(&self, session: &Session, export: bool) -> Result<Vec<Value>> {
        let mut inputs = Vec::new();
        let upload = |ty: ArrayType, bytes: &[u8]| -> Result<Value> {
            Ok(Value::Array(XlaArray::from_host_buffer(session, ty, None, None, bytes)?))
        };
        let seed = env::var("TREE_SEED").unwrap_or_else(|_| "1".into()).parse::<u32>()?;
        for (index, heads) in [HEADS, self.groups, self.groups, HEADS].into_iter().enumerate() {
            let ty = ArrayType::new_static(DataType::BF16, [self.tokens, heads, self.size]);
            let bytes = if export {
                let mut state = seed.wrapping_add(index as u32);
                let mut bytes = Vec::with_capacity(self.tokens * heads * self.size * 2);
                for _ in 0..self.tokens * heads * self.size {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    let element = bf16::from_f32((state >> 16) as f32 / 262144.0 - 0.125);
                    bytes.extend_from_slice(&element.to_le_bytes());
                }
                bytes
            } else {
                fs::read(self.directory.join(format!("{}.bin", INPUTS[index])))?
            };
            inputs.push(upload(ty, &bytes)?);
        }

        let ends = if self.tokens == 2048 {
            let mut ends = (1..=self.tokens as u32).collect::<Vec<_>>();
            for token in (0..self.tokens).rev() {
                if let Some(parent) = parent(token) {
                    ends[parent] = ends[parent].max(ends[token]);
                }
            }
            ends
        } else {
            let bytes = fs::read(env::var("TREE_ENDS")?)?;
            if bytes.len() != self.tokens * 4 {
                return Err("invalid subtree end file size".into());
            }
            bytes.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect()
        };
        if ends.iter().enumerate().any(|(i, &end)| end as usize <= i || end as usize > self.tokens) {
            return Err("invalid subtree end".into());
        }
        let end_array = Array::vector(ends.clone())?;
        inputs.push(upload(end_array.r#type().into_owned(), end_array.storage_bytes())?);
        let width = self.width();
        let gradient = self.gradient_width();
        let tables: &[(usize, bool)] = if self.backend == Backend::Fused {
            &[(width, true)]
        } else {
            &[(width, true), (gradient, true), (gradient, false), (width, false)]
        };
        for &(width, query_major) in tables {
            for array in self.visits(&ends, width, query_major)? {
                inputs.push(upload(array.r#type().into_owned(), array.storage_bytes())?);
            }
        }
        if !export {
            if fs::read(self.directory.join("ends.bin"))? != end_array.storage_bytes() {
                return Err("different tree from the control".into());
            }
            for name in ["o", "max", "norm", "projection"] {
                let ty = if name == "o" {
                    ArrayType::new_static(DataType::BF16, [self.tokens, HEADS, self.size])
                } else {
                    ArrayType::new_static(DataType::F32, [HEADS, self.tokens])
                };
                inputs.push(upload(ty, &fs::read(self.directory.join(format!("{name}.bin")))?)?);
            }
        }
        Ok(inputs)
    }

    pub(super) fn check(
        &self,
        pass: Pass,
        inputs: &[Value],
        outputs: &[Value],
        mut first_query: Option<&mut Vec<u8>>,
    ) -> Result<()> {
        let names: &[&str] = match pass {
            Pass::Export => &OUTPUTS,
            Pass::Forward => &["o", "max", "norm"],
            Pass::Dq => &["dq"],
            Pass::Dk => &["dk"],
            Pass::Dv => &["dv"],
            Pass::Backward => &OUTPUTS[1..4],
            Pass::Joint => &OUTPUTS[..4],
        };
        assert_eq!(names.len(), outputs.len());
        if self.tokens == 2048 {
            self.reference(inputs, outputs, names)?;
        }
        if pass == Pass::Export {
            return self.export(inputs, outputs);
        }

        for (&name, actual) in names.iter().zip(outputs) {
            let expected = fs::read(self.directory.join(format!("{name}.bin")))?;
            let actual = actual.as_array().unwrap();
            let heads = if matches!(name, "dk" | "dv") { self.groups } else { HEADS };
            if matches!(name, "max" | "norm") {
                assert_eq!(actual.data_type(), DataType::F32);
                assert_eq!(actual.shape().dimensions(), [HEADS, self.tokens]);
            } else {
                assert_eq!(actual.data_type(), DataType::BF16);
                assert_eq!(actual.shape().dimensions(), [self.tokens, heads, self.size]);
            }
            let bytes = actual.copy_to_host_bytes()?;
            assert_eq!(bytes.len(), expected.len());
            let relative = if actual.data_type() == DataType::BF16 {
                relative_error::<2>(&bytes, &expected, |bits| bf16::from_le_bytes(bits).to_f32() as f64)
            } else {
                relative_error::<4>(&bytes, &expected, |bits| f32::from_le_bytes(bits) as f64)
            };
            println!("pass={pass:?} {name} relative_l2={relative:.7}");
            assert!(relative < 0.01);

            // Reduction order can change the last bits of a query gradient. Compare each repeated
            // check to the first one as well as to the independent control, outside the measured calls.
            if name == "dq"
                && let Some(first) = first_query.take()
            {
                if first.is_empty() {
                    *first = bytes;
                } else {
                    let mut changed = 0usize;
                    let mut maximum = 0f32;
                    for (&a, &b) in bytes.as_chunks::<2>().0.iter().zip(first.as_chunks::<2>().0) {
                        if a != b {
                            changed += 1;
                            let difference = bf16::from_le_bytes(a).to_f32() - bf16::from_le_bytes(b).to_f32();
                            maximum = maximum.max(difference.abs());
                        }
                    }
                    println!("pass={pass:?} dq changed={changed} maximum_absolute_difference={maximum}");
                }
            }
        }
        Ok(())
    }

    fn visits(&self, ends: &[u32], width: usize, query_major: bool) -> Result<[Array; 2]> {
        let start = Instant::now();
        let height = if self.size == 512 && !self.backend.is_mosaic() { 64 } else { 128 };
        let rows = self.tokens / height;
        let columns = self.tokens / width;

        // Avoid unrolling every 256-tile window of a long global sequence on Mosaic.
        let absolute = self.backend == Backend::Absolute || (self.backend.is_mosaic() && self.size == 512);
        let capacity = if absolute { columns } else { 256 };
        let windows = columns.div_ceil(capacity);
        let mut slots = vec![0u32; rows * windows * capacity];
        let mut counts = vec![0u32; rows * windows];

        for row in 0..rows {
            for column in 0..columns {
                let output = row * height..(row + 1) * height;
                let input = column * width..(column + 1) * width;
                let (queries, keys) = if query_major { (output, input) } else { (input, output) };
                if keys.start >= queries.end
                    || !ends[keys.start..keys.end.min(queries.end)].iter().any(|&end| end as usize > queries.start)
                {
                    continue;
                }
                let window = row * windows + column / capacity;
                slots[window * capacity + counts[window] as usize] = (column % capacity) as u32;
                counts[window] += 1;
            }
        }

        let visits = counts.iter().sum::<u32>();
        let tiles = Array::matrix(rows, windows * capacity, slots)?;
        let tiles = if absolute { tiles } else { tiles.convert_element_type(DataType::U8)? };
        let counts = Array::matrix(rows, windows, counts)?;
        println!("height={height} width={width} query_major={query_major} visits={visits} build={:?}", start.elapsed());
        Ok([tiles, counts])
    }

    fn export(&self, inputs: &[Value], outputs: &[Value]) -> Result<()> {
        fs::create_dir(&self.directory)?;
        let mut manifest = Vec::new();
        for (name, array) in INPUTS.into_iter().chain(OUTPUTS).zip(inputs.iter().chain(outputs)) {
            let array = array.as_array().unwrap();
            let shape = array.shape();
            let shape = shape.dimensions();
            let dtype = match array.data_type() {
                DataType::BF16 => "bf16",
                DataType::U32 => "u32",
                DataType::U8 => "u8",
                DataType::F32 => "f32",
                _ => unreachable!(),
            };
            let bytes = array.copy_to_host_bytes()?;
            if OUTPUTS.contains(&name) {
                check_finite(array.data_type(), &bytes);
            }
            fs::write(self.directory.join(format!("{name}.bin")), bytes)?;
            manifest.push(format!(r#""{name}":{{"file":"{name}.bin","dtype":"{dtype}","shape":{shape:?}}}"#));
        }
        fs::write(self.directory.join("manifest.json"), format!("{{{}}}", manifest.join(",")))?;
        Ok(())
    }

    /// Checks all channels of the output and gradients using the ancestor path of each query, independently of
    /// tile selection, the subtree mask, the running softmax and the saved statistics.
    fn reference(&self, inputs: &[Value], outputs: &[Value], names: &[&str]) -> Result<()> {
        let Case { size, tokens, groups, .. } = *self;
        let members = HEADS / groups;
        let queries = inputs[0].as_array().unwrap().copy_to_host()?.elements::<bf16>()?;
        let keys = inputs[1].as_array().unwrap().copy_to_host()?.elements::<bf16>()?;
        let values = inputs[2].as_array().unwrap().copy_to_host()?.elements::<bf16>()?;
        let cotangents = inputs[3].as_array().unwrap().copy_to_host()?.elements::<bf16>()?;
        let mut output = vec![0f64; queries.len()];
        let mut query_gradient = vec![0f64; queries.len()];
        let mut key_gradient = vec![0f64; keys.len()];
        let mut value_gradient = vec![0f64; values.len()];

        for token in 0..tokens {
            for head in 0..HEADS {
                let start = (token * HEADS + head) * size;
                let scores = successors(Some(token), |&key| parent(key))
                    .map(|key| {
                        let offset = (key * groups + head / members) * size;
                        let score =
                            (0..size).map(|i| queries[start + i].to_f64() * keys[offset + i].to_f64()).sum::<f64>();
                        let gradient = (0..size)
                            .map(|i| cotangents[start + i].to_f64() * values[offset + i].to_f64())
                            .sum::<f64>();
                        (offset, score, gradient)
                    })
                    .collect::<Vec<_>>();
                let maximum = scores.iter().map(|&(_, score, _)| score).fold(f64::NEG_INFINITY, f64::max);
                let sum = scores.iter().map(|&(_, score, _)| (score - maximum).exp()).sum::<f64>();
                let correction =
                    scores.iter().map(|&(_, score, gradient)| (score - maximum).exp() * gradient / sum).sum::<f64>();
                for (offset, score, gradient) in scores {
                    let weight = (score - maximum).exp() / sum;
                    let derivative = weight * (gradient - correction);
                    for i in 0..size {
                        output[start + i] += weight * values[offset + i].to_f64();
                        query_gradient[start + i] += derivative * keys[offset + i].to_f64();
                        key_gradient[offset + i] += derivative * queries[start + i].to_f64();
                        value_gradient[offset + i] += weight * cotangents[start + i].to_f64();
                    }
                }
            }
        }

        for (name, expected) in OUTPUTS.into_iter().zip([output, query_gradient, key_gradient, value_gradient]) {
            if let Some(index) = names.iter().position(|&candidate| candidate == name) {
                check_metrics(&outputs[index].as_array().unwrap().copy_to_host()?, &expected, name)?;
            }
        }
        Ok(())
    }
}

/// Branch twice per 64 tokens and end with padding that sees only itself.
fn parent(token: usize) -> Option<usize> {
    match token % 64 {
        0 => None,
        _ if token >= 1984 => None,
        24 => Some(token - 17),
        48 => Some(token - 45),
        _ => Some(token - 1),
    }
}

fn check_finite(dtype: DataType, bytes: &[u8]) {
    let finite = match dtype {
        DataType::BF16 => bytes.as_chunks::<2>().0.iter().all(|&v| bf16::from_le_bytes(v).is_finite()),
        DataType::F32 => bytes.as_chunks::<4>().0.iter().all(|&v| f32::from_le_bytes(v).is_finite()),
        _ => unreachable!(),
    };
    assert!(finite);
}

/// Split multi-gigabyte readbacks across the benchmark's eight host cores. Combine partial sums in chunk order.
fn relative_error<const N: usize>(
    actual: &[u8],
    expected: &[u8],
    decode: impl Fn([u8; N]) -> f64 + Copy + Send,
) -> f64 {
    let actual = actual.as_chunks::<N>().0;
    let expected = expected.as_chunks::<N>().0;
    let chunk = actual.len().div_ceil(8).max(1 << 20);
    let (error, norm) = thread::scope(|scope| {
        let mut workers = Vec::new();
        for (actual, expected) in actual.chunks(chunk).zip(expected.chunks(chunk)) {
            workers.push(scope.spawn(move || {
                let mut error = 0.0;
                let mut norm = 0.0;
                for (&a, &b) in actual.iter().zip(expected) {
                    let b = decode(b);
                    let difference = decode(a) - b;
                    error += difference * difference;
                    norm += b * b;
                }
                (error, norm)
            }));
        }
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .fold((0.0, 0.0), |(e, n), (a, b)| (e + a, n + b))
    });
    if norm == 0.0 { error.sqrt() } else { (error / norm).sqrt() }
}

/// Bounds the relative error of the entire tensor, including small entries near zero.
fn check_metrics(actual: &Array, expected: &[f64], name: &str) -> Result<()> {
    let actual = actual.elements::<bf16>()?;
    assert_eq!(actual.len(), expected.len());
    let error = actual.iter().zip(expected).map(|(a, &b)| (a.to_f64() - b).powi(2)).sum::<f64>();
    let norm = expected.iter().map(|value| value * value).sum::<f64>();
    let relative = (error / norm).sqrt();
    println!("{name} relative L2 error against the reference = {relative:.6}");
    assert!(relative < 0.01);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn test_visit_order_across_windows() {
        let case = Case { directory: PathBuf::new(), backend: Backend::CuTile, tokens: 8320, groups: 16, size: 256 };
        let ends = vec![case.tokens as u32; case.tokens];
        let absolute = Case { backend: Backend::Absolute, directory: PathBuf::new(), ..case };
        for query_major in [true, false] {
            let [tiles, counts] = case.visits(&ends, 32, query_major).unwrap();
            let [indices, lengths] = absolute.visits(&ends, 32, query_major).unwrap();
            let counts = counts.elements::<u32>().unwrap();
            let lengths = lengths.elements::<u32>().unwrap();
            let indices = indices.elements::<u32>().unwrap();

            // Every token is on one chain. The row on one end sees the full first window and four more tiles.
            let row = if query_major { 64 } else { 0 };
            assert_eq!(&counts[2 * row..2 * row + 2], &[256, 4]);
            assert_eq!(lengths[row], 260);
            for (row, &length) in lengths.iter().enumerate() {
                let mut visits = Vec::new();
                for window in [2 * row, 2 * row + 1] {
                    let start = window * 256;
                    let slots = &tiles.storage_bytes()[start..start + counts[window] as usize];
                    visits.extend(slots.iter().map(|&slot| (window % 2) as u32 * 256 + u32::from(slot)));
                }
                assert_eq!(visits, &indices[row * 260..row * 260 + length as usize]);
            }
        }
    }
}
