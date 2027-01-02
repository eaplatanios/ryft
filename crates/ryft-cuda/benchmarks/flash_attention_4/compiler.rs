//! Compilation of the portable definitions with the schedules of the PTX kernels.
//!
//! [`Formulas`] selects where the elementwise formulas come from. The schedules are the same for all of them:
//!
//! ```text
//!                 ┌─ handwritten ──▶ formulas of FlashAttention-4 ─────────────────────────┐
//! FORMULAS ───────┼─ explicit ─────▶ definition with handwritten cotangents ─┐             ├──▶ schedule ──▶ Program
//!                 └─ derived ──────▶ definition with derived cotangents ─────┴▶ bindings ──┘
//! ```
//!
//! [`Formulas::lower`] is the caller. It chooses the definitions and passes them to [`Workload::lower`]. The latter
//! checks and schedules the whole pass without an assembler. Inspect [`LoweredPass::programs`] and assemble those
//! same programs with [`LoweredPass::assemble`]. Individual stages use the same
//! [`Options::lower`](ryft::cuda::kernels::ptx::attention::Options::lower) and reject unsupported definitions.
//!
//! The suffix `+exact` of a definition turns off the approximation that [`Exponentials`] describes.
//!
//! The [target](Workload::target) of the workload selects the schedule. Both forms of a definition exist for B200 and
//! for DGX Spark, and both GPUs share the forward functions that get differentiated.
//!
//! What is derived is the gradient of one tile and the pullback of the final division: the products and their operands,
//! the formulas, the signs and the points at which values are rounded. The bindings check that the schedule has the
//! same order of tiles and the same layout as the definition.

use std::error::Error;
use std::fmt::{Display, Formatter};
use std::str::FromStr;

use ryft::cuda::kernels::ptx::attention::{Exponentials, LoweredPass, Workload};

use super::definitions::{self, Derivation};

/// Suffix of the names of [`Formulas`] with [`Exponentials::Hardware`].
const EXACT_SUFFIX: &str = "+exact";

/// Origin of the formulas of the kernels.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Formulas {
    /// Formulas of FlashAttention-4, written directly with [`ryft::cuda::kernels::ptx`].
    Handwritten,

    /// Portable definitions.
    Definitions {
        /// Source of the cotangents.
        derivation: Derivation,

        /// Implementation of the exponentials of the forward pass.
        exponentials: Exponentials,
    },
}

impl Formulas {
    /// Chooses the benchmark's formulas before handing the three verified definitions to the schedules.
    ///
    /// # Errors
    ///
    /// Returns the errors of deriving, verifying or lowering any stage.
    pub(super) fn lower(self, workload: Workload) -> Result<LoweredPass, Box<dyn Error>> {
        let Self::Definitions { derivation, exponentials } = self else { return Ok(workload.handwritten()?) };
        let sequence = workload.single_sequence();
        let forward = definitions::forward(&sequence)?;
        let statistics = definitions::statistics(&sequence, derivation)?;
        let backward = definitions::backward(&sequence, derivation)?;
        Ok(workload.lower(forward.verify()?, statistics.verify()?, backward.verify()?, exponentials)?)
    }
}

impl Display for Formulas {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let Self::Definitions { derivation, exponentials } = self else { return formatter.write_str("handwritten") };
        formatter.write_str(match derivation {
            Derivation::Explicit => "explicit",
            Derivation::Derived => "derived",
        })?;

        match exponentials {
            Exponentials::Hardware => formatter.write_str(EXACT_SUFFIX),
            Exponentials::Polynomial => Ok(()),
        }
    }
}

impl FromStr for Formulas {
    type Err = Box<dyn Error>;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        let (origin, exponentials) = match name.strip_suffix(EXACT_SUFFIX) {
            Some(origin) => (origin, Exponentials::Hardware),
            None => (name, Exponentials::Polynomial),
        };

        let derivation = match origin {
            "handwritten" if name == origin => return Ok(Self::Handwritten),
            "explicit" => Derivation::Explicit,
            "derived" => Derivation::Derived,
            _ => {
                let names = "`handwritten`, or `explicit` or `derived` with an optional suffix `+exact`";
                return Err(format!("`FORMULAS` must be {names}, got `{name}`").into());
            }
        };

        Ok(Self::Definitions { derivation, exponentials })
    }
}

#[cfg(test)]
#[allow(dead_code, unused_imports)]
mod tests {
    use ryft::cuda::kernels::ptx::attention::{Compiler, Kernel, LOWERING_SHA256, Options};
    use ryft::cuda::kernels::ptx::{Assembler, PTX_LANGUAGE_SHA256, Target};
    use ryft::kernels::{
        KERNEL_ANALYSIS_SHA256, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelDefinition,
        KernelSchedule, KernelSetting,
    };

    use super::*;

    impl Formulas {
        /// Returns one of the three caller-supplied definitions and its compilation options. The forward definition
        /// does not depend on the derivation. The statistics and backward definitions must agree on the cotangents.
        fn definition(
            self,
            kernel: Kernel,
            workload: &Workload,
        ) -> Result<Option<(KernelDefinition, Options)>, Box<dyn Error>> {
            let Self::Definitions { derivation, exponentials } = self else { return Ok(None) };
            let sequence = workload.single_sequence();
            let definition = match kernel {
                Kernel::Forward => definitions::forward(&sequence)?,
                Kernel::Preprocess => definitions::statistics(&sequence, derivation)?,
                Kernel::Backward => definitions::backward(&sequence, derivation)?,
                Kernel::Zero | Kernel::PostprocessQuery | Kernel::PostprocessKeyValue => return Ok(None),
            };

            Ok(Some((definition, Options::new(kernel, *workload, exponentials))))
        }
    }

    /// Returns the PTX of a kernel with the formulas of the given name.
    fn ptx(kernel: Kernel, workload: &Workload, formulas: &str) -> String {
        let formulas = formulas.parse::<Formulas>().unwrap();
        let program = match formulas.definition(kernel, workload).unwrap() {
            Some((definition, options)) => options.lower(definition.verify().unwrap(), workload.target()).unwrap(),
            None => kernel.verify(workload).unwrap(),
        };
        program.emit(None).unwrap().text().to_string()
    }

    /// Returns the sorted constants of a program, except for zero, one and negative infinity. The handwritten formulas
    /// use those to treat rows without visible keys, which do not exist here.
    fn constants(ptx: &str) -> Vec<&str> {
        let words = ptx.split([' ', ',', ';']);
        let is_special = |word: &str| matches!(word, "0f00000000" | "0f3f800000" | "0fff800000");
        let mut constants = words.filter(|word| word.starts_with("0f") || word.starts_with("0x")).collect::<Vec<_>>();
        constants.retain(|word| !is_special(word));
        constants.sort_unstable();
        constants
    }

    #[test]
    fn test_formulas_definition() {
        let workload = Workload::for_target(Target::Sm100a, 256, 32, 8, 128).unwrap();
        let key = |formulas: &str, kernel| {
            let definition = formulas.parse::<Formulas>().unwrap().definition(kernel, &workload).unwrap();
            definition.map(|(definition, _)| definition.semantic_key().unwrap())
        };
        assert_eq!(key("handwritten", Kernel::Backward), None);
        assert_eq!(key("derived", Kernel::Zero), None);

        // The semantic key distinguishes the sources of the cotangents, so the configuration key does not have to.
        for kernel in [Kernel::Preprocess, Kernel::Backward] {
            assert_ne!(key("explicit", kernel), key("derived", kernel));
        }
        assert_eq!(key("explicit", Kernel::Forward), key("derived+exact", Kernel::Forward));
    }

    #[test]
    fn test_formulas_from_str() {
        assert_eq!("handwritten".parse::<Formulas>().unwrap(), Formulas::Handwritten);
        let (derivation, exponentials) = (Derivation::Derived, Exponentials::Polynomial);
        let formulas = Formulas::Definitions { derivation, exponentials };
        assert_eq!("derived".parse::<Formulas>().unwrap(), formulas);
        for name in ["handwritten", "explicit", "derived", "explicit+exact", "derived+exact"] {
            assert_eq!(name.parse::<Formulas>().unwrap().to_string(), name);
        }

        // The polynomial has no suffix, and the handwritten formulas always contain it.
        for name in ["automatic", "derived+polynomial", "handwritten+exact"] {
            assert_eq!(
                name.parse::<Formulas>().unwrap_err().to_string(),
                format!(
                    "`FORMULAS` must be `handwritten`, or `explicit` or `derived` with an optional suffix \
                    `+exact`, got `{name}`",
                ),
            );
        }
    }

    #[test]
    fn test_formulas_lower() {
        // Every supported workload must lower the whole pass, including its accumulator conversions.
        let workloads = [(256, 2, 1), (512, 1, 2), (768, 2, 1), (768, 8, 2), (1024, 4, 1)];
        let workloads = workloads.map(|(tokens, heads, pack_factor)| {
            Workload::for_target(Target::Sm100a, tokens, 4 * heads, heads, 128)
                .unwrap()
                .with_pack_factor(pack_factor)
                .unwrap()
        });
        let registers = [(64, 1), (192, 2), (768, 8)];
        let registers = registers
            .map(|(tokens, heads)| Workload::for_target(Target::Sm121, tokens, 4 * heads, heads, 128).unwrap());

        for workload in workloads.into_iter().chain(registers) {
            for formulas in ["explicit", "derived", "derived+exact"].map(|name| name.parse::<Formulas>().unwrap()) {
                let pass = formulas.lower(workload).unwrap();
                let stages = pass.programs().map(|(kernel, _)| kernel).collect::<Vec<_>>();
                assert_eq!(stages, Kernel::all(&workload), "{workload:?}, {formulas}");
            }
        }
    }

    #[test]
    fn test_options_lower_with_lengths() {
        for (tokens, heads, sequences, pack_factor) in [(256, 2, 1, 4), (512, 1, 3, 2), (768, 2, 2, 1), (1024, 8, 4, 4)]
        {
            let workload = Workload::for_target(Target::Sm100a, tokens, 4 * heads, heads, 128)
                .unwrap()
                .with_lengths(sequences)
                .unwrap();
            let workload = workload.with_pack_factor(pack_factor).unwrap();
            for formulas in ["explicit", "derived"].map(|name| name.parse::<Formulas>().unwrap()) {
                for kernel in [Kernel::Forward, Kernel::Preprocess, Kernel::Backward] {
                    let (definition, options) = formulas.definition(kernel, &workload).unwrap().unwrap();
                    let result = options.lower(definition.verify().unwrap(), Target::Sm100a);
                    assert!(result.is_ok(), "{:?}, {:?}, {}, {:?}", kernel, workload, formulas, result.err());

                    // The definition for a causal mask does not know the length.
                    let causal = Workload::for_target(Target::Sm100a, tokens, 4 * heads, heads, 128).unwrap();
                    let (definition, _) = formulas.definition(kernel, &causal).unwrap().unwrap();
                    assert!(matches!(
                        options.lower(definition.verify().unwrap(), Target::Sm100a),
                        Err(KernelCompilationError::Unsupported { operation: "parameters", capability, .. })
                            if capability == "the length of the sequence behind the arrays",
                    ));
                }
            }
        }
    }

    #[test]
    fn test_options_lower_registers() {
        let workload = Workload::for_target(Target::Sm121, 2048, 32, 8, 128).unwrap();

        // A thread computes 32 of the 16 x 64 probabilities of its warp, and one factor for each of its two rows.
        // The schedule approximates none of them, so the suffix does not matter.
        let [default, exact] = ["derived", "derived+exact"].map(|formulas| ptx(Kernel::Forward, &workload, formulas));
        assert_eq!(default, exact);
        assert_eq!(exact.matches("ex2.approx.ftz.f32").count(), 32 + 2);
        assert_eq!(constants(&ptx(Kernel::Forward, &workload, "handwritten")), constants(&default));

        // Differentiation finds the same products and formulas as the handwritten cotangents.
        for kernel in [Kernel::Preprocess, Kernel::Backward] {
            let [explicit, derived] = ["explicit", "derived"].map(|formulas| ptx(kernel, &workload, formulas));
            assert_eq!(explicit, derived);
        }
    }

    #[test]
    fn test_options_lower_forward() {
        let workloads =
            [256, 2048, 8192, 32768].map(|tokens| Workload::for_target(Target::Sm100a, tokens, 32, 8, 128).unwrap());
        for workload in workloads.into_iter().chain([workloads[1].with_lengths(2).unwrap()]) {
            let [handwritten, hardware, polynomial] =
                ["handwritten", "derived+exact", "derived"].map(|formulas| ptx(Kernel::Forward, &workload, formulas));

            // Both softmax programs have 128 exponentials for a row, and the factor of the sums needs one more.
            let count =
                |instruction| [&handwritten, &hardware, &polynomial].map(|ptx| ptx.matches(instruction).count());
            assert_eq!(count("ex2.approx.ftz.f32"), [225, 257, 225]);

            // The handwritten formulas also treat rows without visible keys, which do not exist here. The remaining
            // arithmetic has another order, but it uses the same constants.
            let [fused, _, matching] = count("fma.rn.f32x2");
            assert_eq!(fused, matching);
            assert_eq!(constants(&handwritten), constants(&polynomial));
        }
    }

    #[test]
    fn test_options_lower_backward() {
        for tokens in [256, 2048, 8192, 32768] {
            let workload = Workload::for_target(Target::Sm100a, tokens, 32, 8, 128).unwrap();
            let [handwritten, explicit, derived] =
                ["handwritten", "explicit", "derived"].map(|formulas| ptx(Kernel::Backward, &workload, formulas));

            // The derived cotangents simplify to the explicit ones, so the same instructions come out.
            assert!(explicit == derived, "the kernels for {tokens} tokens differ");

            // FlashAttention-4 subtracts the sum of a row, while the definitions add the negated sum. The factors of a
            // product can also have another order.
            let handwritten = handwritten.replace("sub.rn.f32x2", "add.rn.f32x2");
            let [handwritten, derived] = [&handwritten, &derived].map(|ptx| {
                let instructions = ptx.lines().map(|line| {
                    let mut words = line.split([' ', ',', ';']).collect::<Vec<_>>();
                    words.sort_unstable();
                    words
                });
                instructions.collect::<Vec<_>>()
            });
            assert!(handwritten == derived, "the instructions for {tokens} tokens differ");
        }
    }

    #[test]
    fn test_options_lower_statistics() {
        for tokens in [256, 2048, 8192, 32768] {
            let workload = Workload::for_target(Target::Sm100a, tokens, 32, 8, 128).unwrap();
            let [explicit, derived] =
                ["explicit", "derived"].map(|formulas| ptx(Kernel::Preprocess, &workload, formulas));
            assert!(explicit == derived, "the kernels for {tokens} tokens differ");
            assert_eq!(derived.matches("neg.bf16").count(), 64);
            assert_eq!(derived.matches("fma.rn.f32.bf16").count(), 64);
        }
    }

    #[test]
    fn test_compiler_report() {
        let formulas = "derived".parse::<Formulas>().unwrap();
        let assembler = Assembler::new("/missing/ptxas");
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(0);
        for (target, expected) in [
            (Target::Sm100a, KernelSetting::Applied("Polynomial".to_string())),
            (Target::Sm121, KernelSetting::Ignored("Polynomial".to_string())),
        ] {
            let workload = Workload::for_target(target, 256, 32, 8, 128).unwrap();
            let (definition, options) = formulas.definition(Kernel::Forward, &workload).unwrap().unwrap();
            let kernel = definition.verify().unwrap();
            let report = Compiler::new(&assembler).report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["exponentials"], expected);
            assert_eq!(report.settings()["maximum_scratch_bytes"], KernelSetting::Ignored("0".to_string()));
        }
    }

    #[test]
    fn test_compiler_admit() {
        let assembler = Assembler::new("/missing/ptxas");
        let compiler = Compiler::new(&assembler);
        let workload = Workload::for_target(Target::Sm100a, 256, 32, 8, 128).unwrap();
        let (definition, options) =
            "derived".parse::<Formulas>().unwrap().definition(Kernel::Forward, &workload).unwrap().unwrap();
        let admit = |options: Options| {
            let kernel = definition.verify().unwrap();
            compiler.admit(&kernel, &Target::Sm100a, &options, &KernelSchedule::new()).unwrap_err()
        };

        // Definitions that the schedule does not implement are rejected before the assembler is used.
        for (options, subject, missing) in [
            (
                Options::new(Kernel::Zero, workload, Exponentials::Polynomial),
                "kernel",
                "a schedule of Zero for definitions",
            ),
            (Options::new(Kernel::Backward, workload, Exponentials::Polynomial), "grid", "the extents [8, 2, 1]"),
            (
                Options::new(
                    Kernel::Forward,
                    Workload::for_target(Target::Sm100a, 512, 32, 8, 128).unwrap(),
                    Exponentials::Polynomial,
                ),
                "grid",
                "the extents [8, 4, 2]",
            ),
        ] {
            let message = "kernel compiler `ptx attention` cannot implement";
            let expected = format!("{message} `{subject}` contract `definition`: missing {missing}");
            assert_eq!(admit(options).to_string(), expected);
        }

        let error = admit(options);
        assert!(matches!(error, KernelCompilationError::Unavailable { .. }), "{error}");
        assert!(error.to_string().contains("`/missing/ptxas` is unavailable"), "{error}");
    }

    #[test]
    #[ignore = "requires ptxas"]
    fn test_compiler_compile() {
        let assembler = Assembler::from_env();
        let compiler = Compiler::new(&assembler);
        let compile = |tokens, formulas: &str, kernel| {
            let workload = Workload::for_target(Target::Sm100a, tokens, 32, 8, 128).unwrap();
            let formulas = formulas.parse::<Formulas>().unwrap();
            let (definition, options) = formulas.definition(kernel, &workload).unwrap().unwrap();
            let (target, schedule) = (Target::Sm100a, KernelSchedule::new());
            let definition = definition.verify().unwrap();
            compiler.admit(&definition, &target, &options, &schedule).unwrap();
            let image = compiler.compile(&definition, &target, &options, &schedule).unwrap();
            let key = compiler.configuration_key(&target, &options, &schedule).unwrap();
            (String::from_utf8(key).unwrap(), image.digest().to_string())
        };

        let (key, image) = compile(256, "derived", Kernel::Forward);
        let version = assembler.identity().unwrap().version();
        let digests = [LOWERING_SHA256, KERNEL_ANALYSIS_SHA256, PTX_LANGUAGE_SHA256];
        let settings = ["sm_100a", "kernel: Forward", "tokens: 256", "exponentials: Polynomial", version];
        for part in digests.into_iter().chain(settings) {
            assert!(key.contains(part), "`{key}` does not contain `{part}`");
        }
        assert_eq!(compile(256, "explicit", Kernel::Forward), (key.clone(), image.clone()));
        for (tokens, formulas) in [(256, "derived+exact"), (512, "derived")] {
            let (other_key, other_image) = compile(tokens, formulas, Kernel::Forward);
            assert_ne!(other_key, key);
            assert_ne!(other_image, image);
        }
        assert_eq!(compile(256, "explicit", Kernel::Backward), compile(256, "derived", Kernel::Backward));
    }
}
