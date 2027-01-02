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
//! same programs with [`LoweredPass::assemble`]. [`Compiler`] also implements [`KernelCompiler`] for an individual
//! definition. Both paths use [`Options::lower`] and reject unsupported definitions without a fallback.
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

use ryft::cuda::kernels::ptx::{
    self, AssembledKernel, Assembler, PTX_LANGUAGE_SHA256, Program, Target, VerifiedProgram,
};
#[cfg(test)]
use ryft::kernels::KernelDefinition;
use ryft::kernels::{
    KERNEL_ANALYSIS_SHA256, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelCompilerReport,
    KernelSchedule, KernelSetting, VerifiedKernel,
};
use ryft_macros::sources_sha256;

use super::bindings::{BackwardBindings, ConversionBindings, Exponentials, ForwardBindings, StatisticsBindings};
use super::dataflow::{Result, mismatch};
use super::definitions::{self, Derivation};
use super::graph::{Kernel, LoweredPass};
use super::postprocess::{self, KEY_ARRAYS, QUERY_ARRAYS};
use super::workload::{ProductMemory, Workload};
use super::{backward, backward_registers, forward, forward_registers, preprocess};

/// Suffix of the names of [`Formulas`] with [`Exponentials::Hardware`].
const EXACT_SUFFIX: &str = "+exact";

/// Hexadecimal SHA-256 digest of the production Rust tokens that turn a definition into a [`Program`]. The definitions
/// themselves are only here because they fix the order of the parameters.
const LOWERING_SHA256: &str = sources_sha256!(
    rust,
    include_str!("compiler.rs"),
    include_str!("bindings/mod.rs"),
    include_str!("bindings/forward.rs"),
    include_str!("bindings/statistics.rs"),
    include_str!("bindings/backward.rs"),
    include_str!("bindings/conversion.rs"),
    include_str!("dataflow.rs"),
    include_str!("definitions.rs"),
    include_str!("forward.rs"),
    include_str!("preprocess.rs"),
    include_str!("backward.rs"),
    include_str!("forward_registers.rs"),
    include_str!("backward_registers.rs"),
    include_str!("postprocess.rs"),
    include_str!("workload.rs"),
    include_str!("graph.rs"),
);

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
    /// Chooses the example's formulas before handing the three verified definitions to the schedules.
    ///
    /// # Errors
    ///
    /// Returns the errors of deriving, verifying or lowering any stage.
    pub(super) fn lower(self, workload: Workload) -> std::result::Result<LoweredPass, Box<dyn Error>> {
        let Self::Definitions { derivation, exponentials } = self else { return Ok(workload.handwritten()?) };
        let sequence = workload.single_sequence();
        let forward = definitions::forward(&sequence)?;
        let statistics = definitions::statistics(&sequence, derivation)?;
        let backward = definitions::backward(&sequence, derivation)?;
        Ok(workload.lower(forward.verify()?, statistics.verify()?, backward.verify()?, exponentials)?)
    }

    /// Returns the portable definition of a kernel and the options that compile it, or [`None`] for a kernel that is
    /// written directly with [`ryft::cuda::kernels::ptx`]. The definitions of the forward pass and of the conversions
    /// do not depend on the [`Derivation`]. The results of the row statistics only fit to the backward kernel with the
    /// same formulas.
    ///
    /// # Errors
    ///
    /// Returns an error if the derivation fails.
    #[cfg(test)]
    fn definition(
        self,
        kernel: Kernel,
        workload: &Workload,
    ) -> std::result::Result<Option<(KernelDefinition, Options)>, Box<dyn Error>> {
        let Self::Definitions { derivation, exponentials } = self else { return Ok(None) };
        let sequence = workload.single_sequence();
        let definition = match kernel {
            Kernel::Forward => definitions::forward(&sequence)?,
            Kernel::Preprocess => definitions::statistics(&sequence, derivation)?,
            Kernel::Backward => definitions::backward(&sequence, derivation)?,
            Kernel::PostprocessQuery => definitions::conversion(&sequence, QUERY_ARRAYS)?,
            Kernel::PostprocessKeyValue => definitions::conversion(&sequence, KEY_ARRAYS)?,
            Kernel::Zero => return Ok(None),
        };

        Ok(Some((definition, Options { kernel, workload: *workload, exponentials })))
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

    fn from_str(name: &str) -> std::result::Result<Self, Self::Err> {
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

/// Schedule for a definition and the choices that the definition leaves open.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Options {
    /// Kernel whose schedule the definition has to match.
    kernel: Kernel,

    /// Workload of the schedule.
    workload: Workload,

    /// Implementation of the exponentials of the forward pass.
    exponentials: Exponentials,
}

impl Options {
    /// Selects the schedule of one stage of the pass.
    pub(super) fn new(kernel: Kernel, workload: Workload, exponentials: Exponentials) -> Self {
        Self { kernel, workload, exponentials }
    }

    /// Matches a definition with the schedule, and traces and checks the PTX kernel. This needs no assembler.
    ///
    /// The definition describes one sequence, and the kernel computes it for each sequence of the workload.
    /// All sequences have the same schedule. Only the positions of their arrays differ, which the host tests of
    /// [`Workload`] and of the coordinate functions in [`forward`] and [`backward`] cover.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCompilationError::Unsupported`] with the first part of the definition that the schedule does not
    /// implement.
    pub(super) fn lower(&self, definition: VerifiedKernel<'_>, target: Target) -> Result<VerifiedProgram> {
        let (workload, sequence) = (&self.workload, &self.workload.single_sequence());
        let program: std::result::Result<Program, ptx::Error> = match self.kernel {
            Kernel::Forward => {
                let bindings = ForwardBindings::new(definition, sequence, self.exponentials)?;
                match workload.product_memory() {
                    ProductMemory::TensorMemory => forward::schedule(workload, &bindings),
                    ProductMemory::Registers => forward_registers::schedule(workload, &bindings),
                }
            }
            Kernel::Preprocess => preprocess::schedule(workload, &StatisticsBindings::new(definition, sequence)?),
            Kernel::Backward => {
                let bindings = BackwardBindings::new(definition, sequence)?;
                match workload.product_memory() {
                    ProductMemory::TensorMemory => backward::schedule(workload, &bindings),
                    ProductMemory::Registers => backward_registers::schedule(workload, &bindings),
                }
            }
            Kernel::PostprocessQuery | Kernel::PostprocessKeyValue => {
                let is_query = self.kernel == Kernel::PostprocessQuery;
                let arrays = if is_query { QUERY_ARRAYS } else { KEY_ARRAYS };
                postprocess::schedule(workload, arrays, &ConversionBindings::new(definition, sequence, arrays)?)
            }
            Kernel::Zero => return Err(mismatch("kernel", "a schedule of Zero for definitions")),
        };

        program.and_then(|program| program.verify(target)).map_err(compilation_error)
    }
}

/// Compiler for the portable definitions of the pass.
pub(super) struct Compiler<'o> {
    /// Assembler of the images.
    assembler: &'o Assembler,
}

impl<'o> Compiler<'o> {
    /// Creates a compiler.
    pub(super) fn new(assembler: &'o Assembler) -> Self {
        Self { assembler }
    }

    /// Assembles an already checked program with the grid of its stage.
    pub(super) fn assemble(
        &self,
        program: &VerifiedProgram,
        kernel: Kernel,
        workload: &Workload,
    ) -> Result<AssembledKernel> {
        self.assembler.assemble(program, kernel.grid(workload)).map_err(compilation_error)
    }
}

impl KernelCompilerConfiguration for Compiler<'_> {
    type Target = Target;
    type Options = Options;
    type Error = ptx::Error;

    // The source of the cotangents is not part of this key. It only determines the definition, whose semantic key
    // callers combine with this one. The digests identify the code that lowers the definition.
    fn configuration_key(&self, target: &Target, options: &Options, schedule: &KernelSchedule) -> Result<Vec<u8>> {
        let assembler = self.assembler.identity().map_err(compilation_error)?;
        let (version, sha256) = (assembler.version(), assembler.sha256());
        let lowering = [LOWERING_SHA256, KERNEL_ANALYSIS_SHA256, PTX_LANGUAGE_SHA256].join(" ");
        let key = format!("ptx attention {lowering}, {target}, {options:?}, {schedule:?}, ptxas {version} {sha256}");
        Ok(key.into_bytes())
    }
}

impl KernelCompiler for Compiler<'_> {
    type Output = AssembledKernel;

    // The schedules are fixed, so they ignore all hints. Only the forward pass has a choice of exponentials.
    fn report(
        &self,
        kernel: &VerifiedKernel<'_>,
        _target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> KernelCompilerReport {
        let setting = if options.kernel == Kernel::Forward { KernelSetting::Applied } else { KernelSetting::Ignored };
        KernelCompilerReport::new(*schedule, KernelSchedule::new())
            .with_ignored_loop_pipelines(kernel)
            .with_setting("exponentials", setting(format!("{:?}", options.exponentials)))
    }

    fn admit(
        &self,
        kernel: &VerifiedKernel<'_>,
        target: &Target,
        options: &Options,
        _schedule: &KernelSchedule,
    ) -> Result<()> {
        let program = options.lower(*kernel, *target)?;
        let assembler = self.assembler.identity().map_err(compilation_error)?;
        program.emit(Some(assembler.latest_ptx_version())).map_err(compilation_error)?;
        Ok(())
    }

    // Lowering and assembly repeat every check of the admission.
    fn compile(
        &self,
        kernel: &VerifiedKernel<'_>,
        target: &Target,
        options: &Options,
        _schedule: &KernelSchedule,
    ) -> Result<AssembledKernel> {
        let program = options.lower(*kernel, *target)?;
        self.assemble(&program, options.kernel, &options.workload)
    }
}

/// Classifies an error of [`ryft::cuda::kernels::ptx`] or of its assembler.
fn compilation_error(error: ptx::Error) -> KernelCompilationError<ptx::Error> {
    match error {
        ptx::Error::Unavailable { .. } => KernelCompilationError::Unavailable { message: error.to_string() },
        ptx::Error::UnsupportedVersion { message } => KernelCompilationError::Incompatible { message },
        error => KernelCompilationError::Compiler(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let workload = Workload::new(256, 32, 8, 128).unwrap();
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
    fn test_options_lower() {
        // The bindings accept the definitions for every kind of workload that the PTX kernels support.
        let workloads = [(256, 2, 1), (512, 1, 2), (768, 2, 1), (768, 8, 2), (1024, 4, 1)];
        let workloads = workloads.map(|(tokens, heads, pack_factor)| {
            Workload::new(tokens, 4 * heads, heads, 128).unwrap().with_pack_factor(pack_factor).unwrap()
        });
        let registers = [(64, 1), (192, 2), (768, 8)];
        let registers = registers
            .map(|(tokens, heads)| Workload::for_target(Target::Sm121, tokens, 4 * heads, heads, 128).unwrap());

        for workload in workloads.into_iter().chain(registers) {
            for formulas in ["explicit", "derived", "derived+exact"].map(|name| name.parse::<Formulas>().unwrap()) {
                for kernel in Kernel::all(&workload).iter().copied().filter(|kernel| *kernel != Kernel::Zero) {
                    let (definition, options) = formulas.definition(kernel, &workload).unwrap().unwrap();
                    let result = options.lower(definition.verify().unwrap(), workload.target());
                    assert!(result.is_ok(), "{:?}, {}, {:?}", workload, formulas, result.err());
                }
            }
        }
    }

    #[test]
    fn test_options_lower_with_lengths() {
        for (tokens, heads, sequences, pack_factor) in [(256, 2, 1, 4), (512, 1, 3, 2), (768, 2, 2, 1), (1024, 8, 4, 4)]
        {
            let workload = Workload::new(tokens, 4 * heads, heads, 128).unwrap().with_lengths(sequences).unwrap();
            let workload = workload.with_pack_factor(pack_factor).unwrap();
            for formulas in ["explicit", "derived"].map(|name| name.parse::<Formulas>().unwrap()) {
                for kernel in Kernel::all(&workload).iter().copied().filter(|kernel| *kernel != Kernel::Zero) {
                    let (definition, options) = formulas.definition(kernel, &workload).unwrap().unwrap();
                    let result = options.lower(definition.verify().unwrap(), Target::Sm100a);
                    assert!(result.is_ok(), "{:?}, {:?}, {}, {:?}", kernel, workload, formulas, result.err());

                    // The definition for a causal mask does not know the length.
                    let causal = Workload::new(tokens, 4 * heads, heads, 128).unwrap();
                    let (definition, _) = formulas.definition(kernel, &causal).unwrap().unwrap();
                    let error = options.lower(definition.verify().unwrap(), Target::Sm100a).err().unwrap();
                    assert!(error.to_string().contains("the length of the sequence behind the arrays"), "{error}");
                }
            }
        }
    }

    #[test]
    fn test_options_lower_large() {
        // The verifier rejects a grid with more than 10,000 points unless it recognizes the tiling of each array.
        // These grids have 16,384 points, and the stride of the row heads in the accumulator depends on the number of
        // tokens.
        let workloads = [(8192, 64, 2), (32768, 16, 1), (65536, 8, 1)].map(|(tokens, heads, pack_factor)| {
            Workload::new(tokens, 4 * heads, heads, 128).unwrap().with_pack_factor(pack_factor).unwrap()
        });
        let registers = Workload::for_target(Target::Sm121, 8192, 256, 64, 128).unwrap();
        for workload in workloads.into_iter().chain([registers]) {
            let [handwritten, derived] =
                ["handwritten", "derived"].map(|formulas| ptx(Kernel::PostprocessQuery, &workload, formulas));
            assert!(handwritten == derived, "the kernels for {workload:?} differ");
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
        let workloads = [256, 2048, 8192, 32768].map(|tokens| Workload::new(tokens, 32, 8, 128).unwrap());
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
            let workload = Workload::new(tokens, 32, 8, 128).unwrap();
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
            let workload = Workload::new(tokens, 32, 8, 128).unwrap();
            let [explicit, derived] =
                ["explicit", "derived"].map(|formulas| ptx(Kernel::Preprocess, &workload, formulas));
            assert!(explicit == derived, "the kernels for {tokens} tokens differ");
            assert_eq!(derived.matches("neg.bf16").count(), 64);
            assert_eq!(derived.matches("fma.rn.f32.bf16").count(), 64);
        }
    }

    #[test]
    fn test_options_lower_conversions() {
        for (tokens, pack_factor) in [2048, 8192, 32768].into_iter().flat_map(|tokens| [(tokens, 1), (tokens, 2)]) {
            let workload = Workload::new(tokens, 32, 8, 128).unwrap().with_pack_factor(pack_factor).unwrap();
            for kernel in [Kernel::PostprocessQuery, Kernel::PostprocessKeyValue] {
                let [handwritten, derived] = ["handwritten", "derived"].map(|name| ptx(kernel, &workload, name));
                assert!(handwritten == derived, "{kernel:?} differs for {tokens} tokens");
                assert_eq!(derived.matches("cvt.rn.bf16x2.f32").count(), 64);
            }
        }
    }

    #[test]
    fn test_compiler_report() {
        let workload = Workload::new(256, 32, 8, 128).unwrap();
        let formulas = "derived".parse::<Formulas>().unwrap();
        let (definition, options) = formulas.definition(Kernel::Forward, &workload).unwrap().unwrap();
        let assembler = Assembler::new("/missing/ptxas");
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(0);
        let kernel = definition.verify().unwrap();
        let report = Compiler::new(&assembler).report(&kernel, &Target::Sm100a, &options, &schedule);
        assert_eq!(report.settings()["exponentials"], KernelSetting::Applied("Polynomial".to_string()));
        assert_eq!(report.settings()["maximum_scratch_bytes"], KernelSetting::Ignored("0".to_string()));
    }

    #[test]
    fn test_compiler_admit() {
        let assembler = Assembler::new("/missing/ptxas");
        let compiler = Compiler::new(&assembler);
        let workload = Workload::new(256, 32, 8, 128).unwrap();
        let (definition, options) =
            "derived".parse::<Formulas>().unwrap().definition(Kernel::Forward, &workload).unwrap().unwrap();
        let admit = |options: Options| {
            let kernel = definition.verify().unwrap();
            compiler.admit(&kernel, &Target::Sm100a, &options, &KernelSchedule::new()).unwrap_err()
        };

        // Definitions that the schedule does not implement are rejected before the assembler is used.
        for (options, subject, missing) in [
            (Options { kernel: Kernel::Zero, ..options }, "kernel", "a schedule of Zero for definitions"),
            (Options { kernel: Kernel::Backward, ..options }, "grid", "the extents [8, 2, 1]"),
            (Options { workload: Workload::new(512, 32, 8, 128).unwrap(), ..options }, "grid", "the extents [8, 4, 2]"),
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
            let workload = Workload::new(tokens, 32, 8, 128).unwrap();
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
