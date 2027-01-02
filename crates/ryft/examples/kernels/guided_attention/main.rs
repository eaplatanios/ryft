//! Guide a causal grouped-query attention loop and its pullback on B200.
//!
//! This example adapts the Blackwell schedule from FlashAttention-4 (FA4), specifically
//! `flash_attn/cute/flash_fwd_sm100.py` and `flash_attn/cute/flash_bwd_sm100.py`. A forward block processes two groups
//! of 128 query rows. It can multiply the first 96 weights by their values while packing the remaining 32 weights. The
//! store warp releases each shared output panel once the transfer has read it and drains global writes before the block
//! exits. A backward pair of blocks owns 256 keys, overlaps the next two projections with the current gradient products
//! and reuses tensor memory for dQ. A final kernel reads the accumulated `F32` stripes, restores token order and writes
//! `BF16` dQ.
//!
//! The large kernels target `BF16`, unit score scale, 32 query heads sharing eight key/value heads and 128 channels.
//! Inputs are dense and lengths are tile multiples. The score products and incoming cotangents must be finite. Both
//! programs accumulate in `F32`. The running shift changes only after an increase of more than eight binary exponents.
//! The value product rounds weights to `BF16`. The row sum and score derivative use `F32` weights. The backward pass
//! uses a rounded output and a saved log normalizer. Automatic differentiation applies to the tile operations and
//! normalization. The example supplies packing and accumulation.
//!
//! Run the same two-token case with hand-written products and a generated pullback. Then compile both for each large
//! input shape. The executable runs numerical checks in the CPU interpreter. The optional B200 test runs both programs
//! with fixed registers. It checks every output and gradient against an exact causal average and its derivatives. At 2K
//! it also runs the standard arithmetic with a second role assignment. At all three lengths it runs reciprocal
//! normalization, mixed forward exponentials, fused backward differences and an ordered sum of the denominator
//! cotangents. The quotient pullback gives one `F32` contribution per channel. Each group of eight adds in order, then
//! adjacent groups combine in pairs. XLA chooses the instructions that implement this tree. At 8K, packing has its own
//! kernel so the reduction reads contiguous channels. It transposes pairs of neighboring heads after summing the
//! contributions for each token.
//!
//! - [The program](program) owns masks, packing, traversal, precision and gradient layouts.
//! - [The bindings](bindings) name the products using their inputs and consumers.
//! - [The schedules](schedule) order these products, including the two projections issued early.
//! - [The placement](placement) assigns the work to warps and controls register transfers.
//!
//! Follow the first update through the shared schedules. A row warp publishes 96 weights and a correction warp releases
//! the numerator. The first matrix instruction replaces the entire zero numerator. The remaining five instructions of
//! that prefix and the two instructions for the tail accumulate. This assumes a finite first scale and permits a change
//! in the sign of zero. Backward uses the same first-visit rule for dK and dV.
//!
//! The two row inputs have separate completions. All row warps join before a single thread releases the corresponding
//! completion in that block. The second publication can still read the first input. The next tile writes a different
//! buffer, so reusing the completion cannot overwrite data that is still live.
//!
//! After the last exchange, the row warps wait for the final dV update, stage it in the retired K and V panels, then do
//! the same for dK. The dQ reduction reads its own transposed copy of K and can finish concurrently. Both blocks join
//! before retiring the barriers and releasing tensor memory.
//!
//! Each row warp uses a separate 64-thread handoff to the correction warp that reads its factors. The producer
//! continues computing weights after arriving. Only the corresponding consumer waits. All producers and consumers still
//! contribute to the prefix completion.
//!
//! The forward copy issuer requests another grid point after staging its inputs. Each role advances as soon as its own
//! tile is ready to retire. After a successful claim, the copy warp waits for each slot only as it needs it. Before
//! replacing the query panels, it also waits for the last projection that used them. The last claim drains the ring. A
//! new query tile always starts with an empty numerator.
//!
//! Omit `with_continuous_inputs()` to drain after each tile. To join all roles between tiles, also omit
//! `with_independent_progress()` and its report check below. To leave scheduling to the compiler, pass `None` for
//! placement to each schedule function and omit the checks for explicit choices.
//!
//! Backward masks both score fragments together before fetching their shifts. The
//! [schedule](ryft::mosaic::kernels::gpu::scheduling::Schedule::with_projection_mask) requires finite scores and shifts
//! even on hidden lanes. Each scaled shift must also be finite. Keeping the original selection in the program lets the
//! saved-output pullback reuse the probabilities.
//!
//! Pass `--base-two` after the exponential option to compile backward with a base-two shift. Multiply the forward log
//! normalizer by `log₂(e)` in `F32` before packing it for this variant. The device test shows this conversion. The
//! small CPU case retains natural units.
//!
//! Direct division is the default. Give `--reciprocal` first to multiply by one rounded reciprocal per row instead.
//! This can change both the output and gradients. The log normalizer uses the original row sum.
//!
//! Add `--fused` after any reciprocal option for the paired base-two conversion used by the reference. A row
//! exponential of a difference scales the second operand first, then uses a fused multiply-add for the first operand.
//! See [the policy](Exponential::FusedDifferences) for the rounding and range restrictions. The CPU interpreter uses
//! the original exponentials.
//!
//! Alternatively, pass `--mixed` in place of `--fused`. The backward pass keeps fused differences. The forward pass
//! estimates `2^x` with a cubic on the fractional part of x for eight pairs per 128 columns. Keep unmasked scaled
//! scores and shifts finite and the base-two differences in the normal output range with room for rounding. The cubic
//! can change `BF16` rounding, the saved output and gradients. See [the approximation](CubicExp2) for its accuracy
//! limits. With this option the first pair of the row sum starts with the rescaled denominator. Every new tile adds its
//! weights to that pair and the other three partial sums. The final tree of adds therefore rounds differently from
//! adding the previous denominator last. This option also
//! [combines the logarithm and shift](Options::with_fused_log_add) in base two. The row sum must be positive and
//! normal. Rounding near cancellation can change the saved log normalizer and therefore the gradients.
//!
//! The default uses fixed registers. Pass `--uniform` to compile uniform changes per warpgroup. Pass `--warp-104` or
//! `--warp-24` to compare two experimental backward requests. Both keep the forward limits uniform within each group. A
//! generated request does not establish a physical allocation.
//! [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/#miscellaneous-instructions-setmaxnreg) requires every
//! warp in a warpgroup to execute the same register change. The 24-register request observed on backward warp 15 in FA4
//! violates that requirement. Running the corresponding variant would have undefined behavior. The executable only
//! compiles these variants. The device test never requests register changes.
//!
//! ```sh
//! cargo run -p ryft --features mosaic --example kernels_guided_attention
//! cargo run -p ryft --features mosaic --example kernels_guided_attention -- --uniform
//! cargo run -p ryft --features mosaic --example kernels_guided_attention -- --reciprocal --fused --uniform
//! cargo run -p ryft --features mosaic --example kernels_guided_attention -- --reciprocal --mixed
//! cargo test -p ryft --features mosaic,cuda-13 --example kernels_guided_attention -- --ignored
//! ```

use std::env::args;
use std::error::Error;

use ryft::kernels::KernelCompiler;
use ryft::mosaic::kernels::gpu::{Compiler, CubicExp2, Exponential, Mma, Options, Target};

use placement::{Registers, backward_layout, forward_layout};
use program::{Backward, definitions, example, normalized_definitions, scaled_definitions, unpack_definition};
use schedule::{backward_schedule, forward_schedule, unpack_schedule};

mod bindings;
mod placement;
mod program;
mod schedule;

/// Selects the forward column pairs for cubic evaluation and the backward fused differences.
fn mixed_exponentials() -> Result<(Exponential, Exponential), Box<dyn Error>> {
    // The causal SM100 configuration selects the last four columns of each 16-column group in the two middle 32-column
    // fragments. Each bit denotes one adjacent pair.
    let columns = [44, 46, 60, 62, 76, 78, 92, 94];
    let pairs = columns.into_iter().fold(0u64, |mask, column| mask | (1u64 << (column / 2)));
    let cubic = CubicExp2::new(
        [1.0, f32::from_bits(0x3f31_f519), f32::from_bits(0x3e69_06a4), f32::from_bits(0x3d9d_f09d)],
        pairs,
    )?;
    Ok((Exponential::Mixed(cubic), Exponential::FusedDifferences))
}

/// Checks the small example and compiles the requested layouts for all three sequence lengths.
fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = args().skip(1).peekable();
    let reciprocal = arguments.next_if(|argument| argument == "--reciprocal").is_some();
    let (forward_exponential, backward_exponential) = if arguments.next_if(|argument| argument == "--mixed").is_some() {
        mixed_exponentials()?
    } else if arguments.next_if(|argument| argument == "--fused").is_some() {
        (Exponential::FusedDifferences, Exponential::FusedDifferences)
    } else {
        (Exponential::Approximate, Exponential::Approximate)
    };
    let base_two = arguments.next_if(|argument| argument == "--base-two").is_some();
    let backward_exponential = if base_two { Exponential::BaseTwoDifferences } else { backward_exponential };
    let registers = match (arguments.next().as_deref(), arguments.next()) {
        (None, None) => Registers::Fixed,
        (Some("--uniform"), None) => Registers::Uniform,
        (Some("--warp-104"), None) => Registers::Warp104,
        (Some("--warp-24"), None) => Registers::Warp24,
        _ => {
            return Err(
                "expected [--reciprocal] [--fused | --mixed] [--base-two] [--uniform | --warp-104 | --warp-24]".into(),
            );
        }
    };
    let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
    // Both backward programs write the same stripes. Compile their shared final store once per length.
    for tokens in [2048, 8192, 32768] {
        let unpack = unpack_definition(tokens)?;
        let unpack = unpack.verify_with_limit(32768)?;
        let (options, schedule) = unpack_schedule(&unpack, &target)?;
        let store = unpack.compile(&Compiler, &target, &options, &schedule)?;
        println!("{tokens} tokens, dQ store {:?}, {} shared bytes.", store.launch(), store.shared_memory_bytes());
    }
    for implementation in [Backward::Explicit, Backward::Derived] {
        let example = if reciprocal { example::<1> } else { example::<0> };
        let define = match (reciprocal, base_two) {
            (false, false) => definitions,
            (true, false) => normalized_definitions::<1>,
            (false, true) => scaled_definitions::<0, 1>,
            (true, true) => scaled_definitions::<1, 1>,
        };
        let [output, dq, dk, dv] = example(implementation)?;
        println!("{implementation:?} CPU output\n{output}\ndQ\n{dq}\ndK\n{dk}\ndV\n{dv}");
        for tokens in [2048, 8192, 32768] {
            let (forward, backward) = define(tokens, implementation)?;
            let forward = forward.verify_with_limit(0)?;
            let backward = backward.verify_with_limit(0)?;

            // Precision is independent of scheduling. Both forms of the example opt in to approximate exponentials.
            // Only the forward pass opts in to reassociated sums.
            let options = Options::default().with_mma(Mma::Tmem);
            // SAFETY: Both layouts are used solely for host compilation. No executable is launched.
            let (left, right) = unsafe { (forward_layout(registers)?, backward_layout(registers)?) };
            let mixed = matches!(forward_exponential, Exponential::Mixed(_));
            let forward_options = options
                .clone()
                .with_exponential(forward_exponential)
                .with_reassociated_rows(true)
                .with_fused_log_add(mixed);
            let (settings, schedule) = forward_schedule(&forward, forward_options, Some(left))?;
            let report = Compiler.report(&forward, &target, &settings, &schedule);
            report.require_applied("independent_progress")?;
            if mixed {
                report.require_applied("mixed_exp2")?;
                report.require_applied("fused_log_add")?;
            }
            let forward = forward.compile(&Compiler, &target, &settings, &schedule)?;
            let (settings, schedule) =
                backward_schedule(&backward, options.with_exponential(backward_exponential), Some(right))?;
            if base_two {
                Compiler.report(&backward, &target, &settings, &schedule).require_applied("base_two_shift")?;
            }
            let backward = backward.compile(&Compiler, &target, &settings, &schedule)?;
            println!(
                "{tokens} tokens, {registers:?} registers. Forward {:?}, {} shared bytes. Backward \
                 {:?}, {} shared bytes.",
                forward.launch(),
                forward.shared_memory_bytes(),
                backward.launch(),
                backward.shared_memory_bytes(),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{LN_2, LOG2_E};

    use ryft::kernels::{KernelCompiler, KernelSetting};
    use ryft::mlir::{Context, Operation, Type, Value, WalkOrder, WalkResult};
    use ryft::mosaic::kernels::gpu::scheduling::WarpLayout;
    use ryft::{
        Add, Array, ArrayMemberType, OneLike, ProgramError, Reshape, Slice, Transpose, Typed, differentiate_at,
    };

    use super::placement::{BackwardRole, ForwardRole};
    use super::program::{channel_quotients, normalized_definitions, scaled_definitions};
    use super::*;

    /// Returns the Blackwell target with the per-block shared memory available on B200.
    pub(super) fn target() -> Result<Target, Box<dyn Error>> {
        Ok(Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?)
    }

    /// Sum eight consecutive `F32` channel contributions in order, then combine adjacent pairs of partial sums. This is the
    /// addition tree for sixteen lanes with XOR distances 1, 2, 4 and 8.
    pub(super) fn ordered_channel_totals<V>(contributions: &V, tokens: usize, heads: usize) -> Result<V, ProgramError>
    where
        V: Typed<Type: ArrayMemberType> + Add + Reshape + Slice + Transpose,
    {
        let chunks = contributions.reshape([tokens, heads, 16, 8])?;
        let mut partials = chunks.index_axis(3, 0, false)?;
        for channel in 1..8 {
            partials = partials.add(&chunks.index_axis(3, channel, false)?)?;
        }
        for width in [16, 8, 4, 2] {
            partials = partials.slice_axis(2, 0, width, 2)?.add(&partials.slice_axis(2, 1, width, 2)?)?;
        }
        partials.reshape([tokens, heads])?.transpose([1, 0])
    }

    /// Move the row groups, their consumers and the single-warp issuers together. Both the host and hardware tests use this
    /// alternative to exercise launches derived from role assignments.
    pub(super) fn alternative_layouts() -> Result<(WarpLayout<ForwardRole>, WarpLayout<BackwardRole>), Box<dyn Error>> {
        let forward_layout = WarpLayout::new(|roles| {
            roles.assign_warpgroups(ForwardRole::Rescale, 0..1)?;
            roles.assign_warpgroups(ForwardRole::Softmax(0), 1..2)?;
            roles.assign_warpgroups(ForwardRole::Softmax(1), 2..3)?;
            roles.assign(ForwardRole::ObserveClaim, 12..13)?;
            roles.assign(ForwardRole::Multiply, 13..14)?;
            roles.assign(ForwardRole::WriteOutput, 14..15)?;
            roles.assign(ForwardRole::StageKeysAndValues, 15..16)
        })?;
        let backward_layout = WarpLayout::new(|roles| {
            roles.assign_warpgroups(BackwardRole::ScoreGradient(0), 0..1)?;
            roles.assign_warpgroups(BackwardRole::ScoreGradient(1), 1..2)?;
            roles.assign_warpgroups(BackwardRole::AccumulateQueries, 2..3)?;
            roles.assign(BackwardRole::StageQueriesAndSeeds, 12..13)?;
            roles.assign(BackwardRole::Multiply, 13..14)?;
            roles.assign(BackwardRole::NotifyLeader, 14..15)?;
            roles.assign(BackwardRole::Reserve, 15..16)
        })?;
        Ok((forward_layout, backward_layout))
    }

    #[test]
    fn test_ordered_channel_totals() -> Result<(), Box<dyn Error>> {
        // The first head loses each half-ulp in the serial fold. The second head combines the same two terms in adjacent
        // lanes before adding them to one.
        let half = f32::EPSILON / 2.;
        let mut values = vec![0f32; 2 * 2 * 128];
        values[..4].copy_from_slice(&[1., 0., half, half]);
        values[128] = 1.;
        values[128 + 16] = half;
        values[128 + 24] = half;
        values[256 + 127] = 4.;
        values[384..].fill(1.);
        let rows = Array::matrix(2, 256, values)?;
        let divisor = rows.one_like()?;
        let (output, pullback) = differentiate_at((rows, divisor)).vjp(|(x, y)| channel_quotients(&x, &y))?;
        let (_, contributions) = pullback.apply_materialized(output.one_like()?)?;
        let totals = ordered_channel_totals(&contributions, 2, 2)?;
        // The quotient supplies negative contributions. Head-major order interleaves the tokens.
        assert_eq!(totals.elements::<f32>()?, [-1., -4., -(1. + f32::EPSILON), -128.]);
        Ok(())
    }

    #[test]
    fn test_fused_differences() -> Result<(), Box<dyn Error>> {
        let target = target()?;
        let mut reference = None;
        for implementation in [Backward::Explicit, Backward::Derived] {
            let (forward, backward) = normalized_definitions::<1>(2048, implementation)?;
            let forward = forward.verify_with_limit(0)?;
            let backward = backward.verify_with_limit(0)?;
            // SAFETY: These layouts are used exclusively for host compilation.
            let (left, right) = unsafe { (forward_layout(Registers::Uniform)?, backward_layout(Registers::Uniform)?) };
            let settings = Options::default().with_mma(Mma::Tmem).with_exponential(Exponential::FusedDifferences);
            let (options, schedule) =
                forward_schedule(&forward, settings.clone().with_reassociated_rows(true), Some(left))?;
            Compiler.report(&forward, &target, &options, &schedule).require_applied("fused_differences")?;
            let (options, schedule) = backward_schedule(
                &backward,
                settings.with_native_grid([256, 1, 1]).with_grid_order([2, 1, 0]),
                Some(right),
            )?;
            assert_eq!(options.native_grid(), Some([256, 1, 1]));
            assert_eq!(options.grid_order(), Some([2, 1, 0].as_slice()));
            let report = Compiler.report(&backward, &target, &options, &schedule);
            report.require_applied("native_grid")?;
            report.require_applied("fused_differences")?;
            let compiled = backward.compile(&Compiler, &target, &options, &schedule)?;
            if let Some(expected) = &reference {
                assert!(compiled.module() == expected, "different paired exponential lowering");
            }
            reference = Some(compiled.module().to_vec());
        }
        Ok(())
    }

    #[test]
    fn test_mixed_exponentials() -> Result<(), Box<dyn Error>> {
        let (forward_exponential, backward_exponential) = mixed_exponentials()?;
        let Exponential::Mixed(cubic) = forward_exponential else {
            return Err("expected mixed forward exponentials".into());
        };
        for column in (0..128).step_by(2) {
            let selected = cubic.pairs() & (1u64 << (column / 2)) != 0;
            assert_eq!(selected, (32..96).contains(&column) && column % 16 >= 12, "column {column}");
        }
        assert_eq!(backward_exponential, Exponential::FusedDifferences);
        let target = target()?;
        let mut reference = None;
        for implementation in [Backward::Explicit, Backward::Derived] {
            let (forward, backward) = normalized_definitions::<1>(2048, implementation)?;
            let forward = forward.verify_with_limit(0)?;
            let backward = backward.verify_with_limit(0)?;
            // SAFETY: Fixed registers, host compilation only.
            let (left, right) = unsafe { (forward_layout(Registers::Fixed)?, backward_layout(Registers::Fixed)?) };
            let options = Options::default().with_mma(Mma::Tmem);
            let settings = options
                .clone()
                .with_exponential(forward_exponential)
                .with_reassociated_rows(true)
                .with_fused_log_add(true);
            let (settings, schedule) = forward_schedule(&forward, settings, Some(left))?;
            let ordered = settings.clone().with_reassociated_rows(false);
            assert!(Compiler.admit(&forward, &target, &ordered, &schedule).is_err());
            let report = Compiler.report(&forward, &target, &settings, &schedule);
            let Some(KernelSetting::Applied(order)) = report.settings().get("product_order") else {
                panic!("expected an applied forward order")
            };
            assert!(order.contains("seeded row sum"), "{order}");
            report.require_applied("mixed_exp2")?;
            report.require_applied("fused_log_add")?;
            let forward = forward.compile(&Compiler, &target, &settings, &schedule)?;
            let (settings, schedule) =
                backward_schedule(&backward, options.with_exponential(backward_exponential), Some(right))?;
            let report = Compiler.report(&backward, &target, &settings, &schedule);
            report.require_applied("fused_differences")?;
            assert!(!report.settings().contains_key("mixed_exp2"));
            assert!(!settings.fused_log_add());
            let backward = backward.compile(&Compiler, &target, &settings, &schedule)?;
            let modules = [forward.module().to_vec(), backward.module().to_vec()];
            if let Some(expected) = &reference {
                assert!(&modules == expected, "different lowering for the derived program");
            }
            reference = Some(modules);
        }
        Ok(())
    }

    #[test]
    fn test_mixed_exponential_rounding() -> Result<(), Box<dyn Error>> {
        let (Exponential::Mixed(cubic), _) = mixed_exponentials()? else {
            return Err("expected mixed forward exponentials".into());
        };
        let [c0, c1, c2, c3] = cubic.coefficients().map(f32::from_bits);
        // Model one lane of the PTX on the host. At this bias the `F32` spacing is one. Correct a nearest-rounded addition
        // that overshot z to emulate downward rounding.
        let evaluate = |z: f32| {
            let z = z.max(-127.0);
            let bias = 12582912.0f32;
            let near = bias + z;
            let whole = if near - bias > z { near.next_down() } else { near };
            let t = z - (whole - bias);
            let value = c3.mul_add(t, c2).mul_add(t, c1).mul_add(t, c0);
            f32::from_bits(value.to_bits().wrapping_add(whole.to_bits() << 23))
        };

        // The half-integer rounds down even for negative arguments. At 7/32 the last bit changes if the cubic uses separate
        // multiplies and additions.
        assert_eq!(evaluate(-0.5).to_bits(), 0x3f35_015c);
        assert_eq!(evaluate(7.0 / 32.0).to_bits(), 0x3f94_f615);
        for exponent in -126..=127 {
            assert_eq!(evaluate(exponent as f32), 2f32.powi(exponent));
        }
        // Outside the normal range exponent adjustment does not provide gradual underflow.
        assert_eq!(evaluate(-128.0), 0.0);
        assert_eq!(evaluate(-127.0), 0.0);
        assert_eq!(evaluate(-126.5).to_bits(), 0x0035_015c);
        assert_eq!(evaluate(-126.0), f32::MIN_POSITIVE);
        assert!(evaluate(128.0).is_infinite());

        // A sampled bound for this polynomial on the normal range. Test all steps in the fractional interval at several
        // exponent scales against the `F64` exponential.
        for exponent in [-126.0f32, -1.0, 0.0, 8.0, 126.0] {
            for step in 0..65536 {
                let z = exponent + step as f32 / 65536.0;
                let relative = (f64::from(evaluate(z)) / f64::from(z).exp2() - 1.0).abs();
                assert!(relative < 9e-5, "relative error {relative} at {z}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_mixed_exponential_split() -> Result<(), Box<dyn Error>> {
        // Select the pair immediately before the 96-column split, the one after it and the last pair. A tail indexed
        // relative to its own start would miss the latter two.
        let (Exponential::Mixed(cubic), _) = mixed_exponentials()? else {
            return Err("expected mixed forward exponentials".into());
        };
        let mask = (1u64 << 47) | (1u64 << 48) | (1u64 << 63);
        let sparse = CubicExp2::new(cubic.coefficients().map(f32::from_bits), mask)?;
        let options = Options::default()
            .with_mma(Mma::Tmem)
            .with_exponential(Exponential::Mixed(sparse))
            .with_reassociated_rows(true);
        let (forward, _) = definitions(2048, Backward::Derived)?;
        let forward = forward.verify_with_limit(0)?;
        // SAFETY: Fixed registers and host compilation only.
        let layout = unsafe { forward_layout(Registers::Fixed)? };
        let (options, schedule) = forward_schedule(&forward, options, Some(layout))?;
        let target = target()?;
        Compiler.report(&forward, &target, &options, &schedule).require_applied("mixed_exp2")?;
        let context = Context::new();
        let module = Compiler.module(&context, &forward, &target, &options, &schedule)?;
        assert!(module.verify()?);

        // Each argument pair has one packed FMA. Only selected pairs have the inline polynomial immediately downstream.
        // Inspect host IR before any device compilation.
        let mut sites = Vec::new();
        module.as_operation()?.walk(WalkOrder::PreOrder, |op| {
            if op.name().as_str() == Ok("llvm.inline_asm") {
                let assembly = op.string_attribute("asm_string").unwrap().string().to_string();
                if assembly == "fma.rn.f32x2 $0, $1, $2, $3;" || assembly.contains("add.rm.f32x2") {
                    sites.push(assembly);
                }
            }
            WalkResult::Advance
        });
        let mut pairs = 0;
        let mut selected = Vec::new();
        for assembly in sites {
            if assembly.starts_with("fma.") {
                pairs += 1;
            } else {
                assert!(assembly.contains("0x4b4000004b400000"));
                assert_eq!(assembly.matches("0fC2FE0000").count(), 2);
                assert_eq!(assembly.matches("fma.rn.f32x2").count(), 3);
                assert_eq!(assembly.matches("shl.b32").count(), 2);
                for bits in cubic.coefficients() {
                    assert!(assembly.contains(&format!("0x{bits:08x}{bits:08x}")));
                }
                selected.push(pairs - 1);
            }
        }

        // The path without a mask comes first and the one with a mask repeats its exponentials.
        assert_eq!(pairs, 2 * 64);
        assert_eq!(selected, [47, 48, 63, 64 + 47, 64 + 48, 64 + 63]);

        Ok(())
    }

    #[test]
    fn test_row_reciprocal() -> Result<(), Box<dyn Error>> {
        let context = Context::new();
        let target = target()?;
        // SAFETY: No register redistribution or execution.
        let layout = unsafe { forward_layout(Registers::Fixed)? };
        for tokens in [2048, 8192, 32768] {
            let (direct, _) = definitions(tokens, Backward::Derived)?;
            let (reciprocal, _) = normalized_definitions::<1>(tokens, Backward::Derived)?;
            for (definition, expected) in [(direct, [0, 18]), (reciprocal, [2, 0])] {
                let kernel = definition.verify_with_limit(0)?;
                let options = Options::default()
                    .with_mma(Mma::Tmem)
                    .with_exponential(Exponential::Approximate)
                    .with_reassociated_rows(true);
                let (settings, schedule) = forward_schedule(&kernel, options, Some(layout.clone()))?;
                let module = Compiler.module(&context, &kernel, &target, &settings, &schedule)?;
                assert!(module.verify()?);
                let mut divisions = [0; 2];
                module.as_operation()?.walk(WalkOrder::PreOrder, |op| {
                    if op.name().as_str() == Ok("arith.divf") {
                        let scalar = op.result(0).unwrap().r#type().unwrap() == context.float32_type().as_ref();
                        divisions[usize::from(!scalar)] += 1;
                    }
                    WalkResult::Advance
                });
                // Each of two row groups has eight active strips and one empty-loop strip. In the alternate program the
                // reciprocal dominates both branches.
                eprintln!("{tokens} scalar={} vector={}", divisions[0], divisions[1]);
                assert_eq!(divisions, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn test_base_two_shift() -> Result<(), Box<dyn Error>> {
        // The shift survives an exact base conversion mathematically, but the rounded round trip moves this input by one
        // ULP. Only the explicit policy may drop those multiplications.
        let shift = 13.0f32;
        assert_eq!((shift * LN_2 * LOG2_E).to_bits(), shift.to_bits() + 1);
        let target = target()?;
        let context = Context::new();
        for implementation in [Backward::Explicit, Backward::Derived] {
            for supplied in [false, true] {
                let build = if supplied { scaled_definitions::<1, 1> } else { scaled_definitions::<1, 0> };
                let (_, backward) = build(2048, implementation)?;
                let backward = backward.verify_with_limit(0)?;
                let mut counts = Vec::new();
                for exp in [Exponential::FusedDifferences, Exponential::BaseTwoDifferences] {
                    let settings = Options::default().with_mma(Mma::Tmem).with_exponential(exp);
                    // SAFETY: The fixed layout does not request register redistribution.
                    let layout = unsafe { backward_layout(Registers::Fixed)? };
                    let (options, schedule) = backward_schedule(&backward, settings, Some(layout))?;
                    let report = Compiler.report(&backward, &target, &options, &schedule);
                    let enabled = supplied && exp == Exponential::BaseTwoDifferences;
                    assert_eq!(report.require_applied("base_two_shift").is_ok(), enabled);
                    let module = Compiler.module(&context, &backward, &target, &options, &schedule)?;
                    assert!(module.verify()?);
                    let mut products = 0;
                    module.as_operation()?.walk(WalkOrder::PreOrder, |op| {
                        if op.name().as_str() == Ok("arith.mulf") {
                            products += 1;
                        }
                        WalkResult::Advance
                    });
                    counts.push(products);
                }

                // Two 32-column fragments, each scaled in pairs, on the paths with and without a mask.
                assert_eq!(counts[0] - counts[1], if supplied { 2 * 32 } else { 0 });
            }
        }

        Ok(())
    }
}
