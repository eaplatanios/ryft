//! Lowering and assembly of one stage of attention. [`Workload::lower`] uses the same [`Options::lower`] as the
//! [`KernelCompiler`] implementation and keeps the programs of every stage for inspection.

use ryft_kernels::{
    KERNEL_ANALYSIS_SHA256, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelCompilerReport,
    KernelSchedule, KernelSetting, VerifiedKernel,
};
use ryft_macros::sources_sha256;

use crate::kernels::ptx::PTX_LANGUAGE_SHA256;
use crate::kernels::ptx::assembler::{AssembledKernel, Assembler};
use crate::kernels::ptx::attention::bindings::{
    BackwardBindings, ConversionBindings, Exponentials, ForwardBindings, StatisticsBindings,
};
use crate::kernels::ptx::attention::dataflow::{Result, mismatch};
use crate::kernels::ptx::attention::graph::Kernel;
use crate::kernels::ptx::attention::postprocess::{self, KEY_ARRAYS, QUERY_ARRAYS};
use crate::kernels::ptx::attention::workload::{ProductMemory, Workload};
use crate::kernels::ptx::attention::{backward, backward_registers, forward, forward_registers, preprocess};
use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::programs::Program;
use crate::kernels::ptx::targets::Target;
use crate::kernels::ptx::verification::VerifiedProgram;

/// Hexadecimal SHA-256 digest of the production Rust tokens of the attention schedules, their matching rules, parameter
/// roles and conversion kernels. The compiler combines this digest with [`KERNEL_ANALYSIS_SHA256`] and
/// [`PTX_LANGUAGE_SHA256`]. The caller's portable definition has its own semantic key.
pub const LOWERING_SHA256: &str = sources_sha256!(
    rust,
    include_str!("mod.rs"),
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

/// Schedule for a definition and the choices that the definition leaves open.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// Kernel whose schedule the definition has to match.
    kernel: Kernel,

    /// Workload of the schedule.
    workload: Workload,

    /// Implementation of the exponentials of the forward pass.
    exponentials: Exponentials,
}

impl Options {
    /// Selects the schedule of one stage of the pass. Only [`Kernel::Forward`] on B200 uses `exponentials`. The
    /// [`Kernel::Zero`] stage has no portable definition and is supplied by [`Workload::lower`].
    pub fn new(kernel: Kernel, workload: Workload, exponentials: Exponentials) -> Self {
        Self { kernel, workload, exponentials }
    }

    /// Matches a definition with the schedule, and traces and checks the PTX kernel. This needs no assembler.
    ///
    /// The definition describes one sequence, and the kernel computes it for each sequence of the workload. All
    /// sequences have the same schedule. Only the positions of their arrays differ. The compiler's `target` must match
    /// [`Workload::target`], which selects the schedule and determines the expected tile shapes.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCompilationError::Incompatible`] for a different target, [`KernelCompilationError::Unsupported`]
    /// for an absent stage or the first part of the definition that the schedule does not implement, or the error of
    /// tracing or verifying the PTX program.
    pub fn lower(&self, definition: VerifiedKernel<'_>, target: Target) -> Result<VerifiedProgram> {
        self.validate_target(target)?;
        let (workload, sequence) = (&self.workload, &self.workload.single_sequence());
        let program: std::result::Result<Program, Error> = match self.kernel {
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

    /// Checks the selected schedule before matching a definition or consulting the assembler.
    fn validate_target(&self, target: Target) -> Result<()> {
        if target != self.workload.target() {
            return Err(KernelCompilationError::Incompatible {
                message: format!("the attention workload requires `{}`, got `{}`", self.workload.target(), target),
            });
        }

        if !Kernel::all(&self.workload).contains(&self.kernel) {
            return Err(mismatch("kernel", format!("a schedule of {:?} for `{}`", self.kernel, target)));
        }

        Ok(())
    }
}

/// Compiler for the portable definitions of the pass.
pub struct Compiler<'o> {
    /// Assembler of the images.
    assembler: &'o Assembler,
}

impl<'o> Compiler<'o> {
    /// Borrows the assembler that identifies and builds the images of admitted definitions.
    pub fn new(assembler: &'o Assembler) -> Self {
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
    type Error = Error;

    // The source of the cotangents is not part of this key. It only determines the definition, whose semantic key
    // callers combine with this one. The digests identify the code that lowers the definition.
    fn configuration_key(&self, target: &Target, options: &Options, schedule: &KernelSchedule) -> Result<Vec<u8>> {
        options.validate_target(*target)?;
        let assembler = self.assembler.identity().map_err(compilation_error)?;
        let (version, sha256) = (assembler.version(), assembler.sha256());
        let lowering = [LOWERING_SHA256, KERNEL_ANALYSIS_SHA256, PTX_LANGUAGE_SHA256].join(" ");
        let key = format!("ptx attention {lowering}, {target}, {options:?}, {schedule:?}, ptxas {version} {sha256}");
        Ok(key.into_bytes())
    }
}

impl KernelCompiler for Compiler<'_> {
    type Output = AssembledKernel;

    // The schedules are fixed, so they ignore all hints. Only the B200 forward pass has a choice of exponentials.
    fn report(
        &self,
        kernel: &VerifiedKernel<'_>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> KernelCompilerReport {
        let applied = options.kernel == Kernel::Forward && *target == Target::Sm100a;
        let setting = if applied { KernelSetting::Applied } else { KernelSetting::Ignored };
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

/// Classifies an error of [`crate::kernels::ptx`] or of its assembler.
fn compilation_error(error: Error) -> KernelCompilationError<Error> {
    match error {
        Error::Unavailable { .. } => KernelCompilationError::Unavailable { message: error.to_string() },
        Error::UnsupportedVersion { message } => KernelCompilationError::Incompatible { message },
        error => KernelCompilationError::Compiler(error),
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::attention::definitions;

    #[cfg(unix)]
    use crate::kernels::processes::tests::{directory, script};

    use super::*;

    /// Returns the PTX of the portable conversion of an accumulator.
    fn conversion(kernel: Kernel, workload: Workload) -> String {
        let arrays = if kernel == Kernel::PostprocessQuery { QUERY_ARRAYS } else { KEY_ARRAYS };
        let definition = definitions::conversion(&workload.single_sequence(), arrays).unwrap();
        let options = Options::new(kernel, workload, Exponentials::Polynomial);
        let program = options.lower(definition.verify().unwrap(), workload.target()).unwrap();
        program.emit(None).unwrap().text().to_string()
    }

    #[test]
    fn test_options_new() {
        let workload = Workload::new(256, 32, 8, 128).unwrap();
        let options = Options::new(Kernel::Backward, workload, Exponentials::Hardware);
        assert_eq!(options.kernel, Kernel::Backward);
        assert_eq!(options.workload, workload);
        assert_eq!(options.exponentials, Exponentials::Hardware);
    }

    #[test]
    fn test_options_lower() {
        let workload = Workload::new(256, 32, 8, 128).unwrap();
        let definition = definitions::conversion(&workload, QUERY_ARRAYS).unwrap();
        let verified = definition.verify().unwrap();
        let options = Options::new(Kernel::PostprocessQuery, workload, Exponentials::Polynomial);
        assert_eq!(options.lower(verified, Target::Sm100a).unwrap().target(), Target::Sm100a);
        assert!(matches!(
            options.lower(verified, Target::Sm121),
            Err(KernelCompilationError::Incompatible { message })
                if message == "the attention workload requires `sm_100a`, got `sm_121`",
        ));

        let spark = Workload::for_target(Target::Sm121, 256, 32, 8, 128).unwrap();
        let options = Options::new(Kernel::PostprocessKeyValue, spark, Exponentials::Polynomial);
        assert!(matches!(
            options.lower(verified, Target::Sm121),
            Err(KernelCompilationError::Unsupported { operation: "kernel", capability, .. })
                if capability == "a schedule of PostprocessKeyValue for `sm_121`",
        ));
    }

    #[test]
    fn test_options_lower_conversions() {
        for (tokens, pack_factor) in [2048, 8192, 32768].into_iter().flat_map(|tokens| [(tokens, 1), (tokens, 2)]) {
            let workload = Workload::new(tokens, 32, 8, 128).unwrap().with_pack_factor(pack_factor).unwrap();
            for kernel in [Kernel::PostprocessQuery, Kernel::PostprocessKeyValue] {
                let handwritten = kernel.verify(&workload).unwrap().emit(None).unwrap();
                let lowered = conversion(kernel, workload);
                assert!(handwritten.text() == lowered, "{kernel:?} differs for {tokens} tokens");
                assert_eq!(lowered.matches("cvt.rn.bf16x2.f32").count(), 64);
            }
        }
    }

    #[test]
    fn test_options_lower_conversions_with_lengths() {
        for (tokens, heads, sequences, pack_factor) in [(256, 2, 1, 4), (512, 1, 3, 2), (768, 2, 2, 1), (1024, 8, 4, 4)]
        {
            let causal = Workload::new(tokens, 4 * heads, heads, 128).unwrap();
            let workload = causal.with_lengths(sequences).unwrap().with_pack_factor(pack_factor).unwrap();
            for (kernel, arrays) in
                [(Kernel::PostprocessQuery, QUERY_ARRAYS), (Kernel::PostprocessKeyValue, KEY_ARRAYS)]
            {
                let options = Options::new(kernel, workload, Exponentials::Polynomial);
                let definition = definitions::conversion(&workload.single_sequence(), arrays).unwrap();
                options.lower(definition.verify().unwrap(), workload.target()).unwrap();

                // The definition for a causal mask does not know the length.
                let definition = definitions::conversion(&causal, arrays).unwrap();
                assert!(matches!(
                    options.lower(definition.verify().unwrap(), workload.target()),
                    Err(KernelCompilationError::Unsupported { operation: "parameters", capability, .. })
                        if capability == "the length of the sequence behind the arrays",
                ));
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
            let kernel = Kernel::PostprocessQuery;
            let handwritten = kernel.verify(&workload).unwrap().emit(None).unwrap();
            assert!(handwritten.text() == conversion(kernel, workload), "the kernels for {workload:?} differ");
        }
    }

    #[test]
    fn test_compiler_new() {
        let assembler = Assembler::new("/missing/ptxas");
        let compiler = Compiler::new(&assembler);
        assert!(std::ptr::eq(compiler.assembler, &assembler));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_configuration_key() {
        // The version probe does not need a GPU or a working assembler. Binaries with the same version may differ.
        let (_guard, directory) = directory();
        let tool = |name: &str| {
            let path = directory.join(name);
            script(
                &path,
                &format!(
                    "# {name}\ncase \"$*\" in\n\
                     --version) echo 'Cuda compilation tools, release 13.4, V13.4.92' ;;\n\
                     --list-version) echo '1.0, 8.6, 8.7' ;;\n\
                     *) exit 1 ;;\nesac",
                ),
            );

            Assembler::new(path)
        };

        let assembler = tool("first");
        let compiler = Compiler::new(&assembler);
        let options = Options::new(Kernel::Forward, Workload::new(256, 32, 8, 128).unwrap(), Exponentials::Polynomial);
        let schedule = KernelSchedule::new();
        let key = compiler.configuration_key(&Target::Sm100a, &options, &schedule).unwrap();
        let identity = assembler.identity().unwrap();
        let text = std::str::from_utf8(&key).unwrap();

        for digest in [LOWERING_SHA256, KERNEL_ANALYSIS_SHA256, PTX_LANGUAGE_SHA256, identity.sha256()] {
            assert!(text.contains(digest), "missing digest {digest} in {text}");
        }

        assert!(text.contains(identity.version()));
        assert_eq!(compiler.configuration_key(&Target::Sm100a, &options, &schedule).unwrap(), key);

        // Every other choice has a key of its own.
        let other = Options { exponentials: Exponentials::Hardware, ..options };
        assert_ne!(compiler.configuration_key(&Target::Sm100a, &other, &schedule).unwrap(), key);
        let other = schedule.with_maximum_scratch_bytes(0);
        assert_ne!(compiler.configuration_key(&Target::Sm100a, &options, &other).unwrap(), key);
        let other = tool("second");
        assert_ne!(Compiler::new(&other).configuration_key(&Target::Sm100a, &options, &schedule).unwrap(), key);
    }

    #[test]
    fn test_compiler_configuration_key_incompatible_target() {
        let assembler = Assembler::new("/missing/ptxas");
        let compiler = Compiler::new(&assembler);
        let options = Options::new(Kernel::Forward, Workload::new(256, 32, 8, 128).unwrap(), Exponentials::Polynomial);
        assert!(matches!(
            compiler.configuration_key(&Target::Sm121, &options, &KernelSchedule::new()),
            Err(KernelCompilationError::Incompatible { message })
                if message == "the attention workload requires `sm_100a`, got `sm_121`",
        ));
    }
}
