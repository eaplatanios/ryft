//! Compare prompt-tree attention on resident inputs. Only Mosaic can run with the default command buffers.

use std::env;
use std::error::Error;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Instant;

use ryft::cuda::kernels::cutile;
use ryft::cuda::xla::{CuTileCustomCallAdapter, runtime_provider};
use ryft::kernels::KernelSchedule;
use ryft::mosaic::kernels::gpu::{Compiler, Exponential, Launch, Mma, Options, Target};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::pjrt::{Device, Value as PjrtValue};
use ryft::xla::{CompilationOptions, KernelCompilerBinding, Platform, RuntimeExtensions, Session, Type, Value};
use ryft::{ArrayType, ParameterProjection, StagedFunction, Typed};

// The fused kernel imports the same reverse mask for both layers.
use self::mosaic_local as kernels;

mod attention;
mod data;

// The kernel macro generates a separate argument for each matrix, row statistic and visit table.
#[allow(clippy::too_many_arguments)]
mod cutile_global;
#[allow(clippy::too_many_arguments)]
mod cutile_local;
#[allow(clippy::too_many_arguments)]
mod fused;
#[allow(clippy::too_many_arguments)]
mod mosaic_global;
#[allow(clippy::too_many_arguments)]
mod mosaic_local;

const HEADS: usize = 32;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Backend {
    Mosaic,
    Fused,
    CuTile,
    Absolute,
}

impl Backend {
    fn is_mosaic(self) -> bool {
        matches!(self, Self::Mosaic | Self::Fused)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Pass {
    Export,
    Forward,
    Dq,
    Dk,
    Dv,
    Backward,
    Joint,
}

const PASSES: [Pass; 6] = [Pass::Forward, Pass::Dq, Pass::Dk, Pass::Dv, Pass::Backward, Pass::Joint];

struct Case {
    directory: PathBuf,
    backend: Backend,
    tokens: usize,
    groups: usize,
    size: usize,
}

impl Case {
    fn width(&self) -> usize {
        if self.size == 256 || self.backend.is_mosaic() { 64 } else { 32 }
    }

    fn gradient_width(&self) -> usize {
        if self.size == 256 { 32 } else { 16 }
    }

    fn binding(&self, device: &Device<'_>) -> Result<KernelCompilerBinding> {
        let schedule = KernelSchedule::new();
        if self.backend.is_mosaic() {
            let mut target = Target::new(10, 0)?;
            if let Some(PjrtValue::I64(bytes)) = device.attributes()?.get("shared_memory_per_block_optin")
                && *bytes > 0
            {
                target = target.with_maximum_shared_memory_bytes(usize::try_from(*bytes)?)?;
            }

            let stages = if self.size == 256 { 3 } else { 2 };
            let binding = KernelCompilerBinding::new(
                Compiler,
                target.clone(),
                Options::default()
                    .with_launch(Launch::new(192)?)
                    .with_mma(Mma::Tmem)
                    .with_exponential(Exponential::Approximate),
                schedule.with_pipeline_stages(NonZeroUsize::new(stages).unwrap()),
                MosaicGpuCustomCallAdapter,
                1024,
            )?;
            match (self.backend, self.size) {
                (Backend::Fused, 256) => fused::with_backward::<256, 2>(binding, target, self.tokens, HEADS),
                (Backend::Fused, 512) => fused::with_backward::<512, 8>(binding, target, self.tokens, HEADS),
                _ => Ok(binding),
            }
        } else {
            Ok(KernelCompilerBinding::new(
                cutile::Compiler::new(PathBuf::from(env::var("RYFT_CUTILE_TILEIRAS")?)),
                cutile::Target::new(10, 0)?,
                cutile::Options::default()
                    .with_worker_warps(Some(8))?
                    .with_clamped_indices(self.backend == Backend::Absolute),
                schedule,
                CuTileCustomCallAdapter,
                1024,
            )?)
        }
    }

    fn run(&self, session: &Session, pass: Pass, inputs: &[Value], binding: KernelCompilerBinding) -> Result<()> {
        let calls = env::var("TREE_CALLS").unwrap_or_else(|_| "7".into()).parse::<usize>()?;
        let queued = env::var("TREE_QUEUED").unwrap_or_else(|_| "4".into()).parse::<usize>()?;
        let repeats = if matches!(pass, Pass::Backward | Pass::Joint | Pass::Dq) {
            env::var("TREE_REPEATS").unwrap_or_else(|_| "1".into()).parse::<NonZeroUsize>()?.get()
        } else {
            1
        };
        if queued == 1 {
            return Err("TREE_QUEUED must be zero or at least two".into());
        }

        let options = CompilationOptions::new(session.mesh([])?).with_kernel_compiler_binding(binding);
        let types = inputs.iter().map(|value| value.r#type().into_owned()).collect();
        let start = Instant::now();
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, inputs| {
                let inputs = inputs.project_parameters::<ArrayType>()?;
                let outputs = self.attention(pass, &inputs)?;
                Ok(outputs.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            types,
            options,
        )?;
        let compiled = staged.lower(session)?.compile(session)?;
        let compilation = start.elapsed();
        let memory = compiled.program().executable().executable()?.memory_statistics()?;
        println!("pass={pass:?} compile={compilation:?} memory={memory:?}");
        let program = compiled.into_executable();

        // One execution fence covers all outputs. Retain the entire batch until the last invocation has completed.
        let batch = |depth: usize| -> Result<_> {
            let start = Instant::now();
            let pending = (0..depth).map(|_| program.execute_async(session, inputs.to_vec())).collect::<Vec<_>>();
            let mut outputs = Vec::with_capacity(depth);
            for call in pending {
                outputs.push(call.r#await()?);
            }
            Ok((outputs, start.elapsed().as_secs_f64() * 1000.0 / depth as f64))
        };

        let mut first_query = Vec::new();
        for _ in 0..repeats {
            self.check(pass, inputs, &batch(1)?.0[0], (repeats > 1).then_some(&mut first_query))?;
        }
        if pass == Pass::Export || calls == 0 {
            return Ok(());
        }

        for depth in [1, queued] {
            if depth == 0 {
                continue;
            }
            batch(depth)?;
            let mut times = Vec::with_capacity(calls);
            for sample in 0..calls {
                let (outputs, duration) = batch(depth)?;
                times.push(duration);
                if sample + 1 == calls {
                    self.check(pass, inputs, outputs.last().unwrap(), None)?;
                }
            }
            times.sort_by(f64::total_cmp);
            println!("pass={pass:?} depth={depth} ms={times:.5?}");
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let backend = match env::var("TREE_BACKEND")?.as_str() {
        "mosaic" => Backend::Mosaic,
        "fused" => Backend::Fused,
        "cutile" => Backend::CuTile,
        "absolute" => Backend::Absolute,
        _ => return Err("unknown backend".into()),
    };
    let command_buffers = match env::var("XLA_FLAGS")?.as_str() {
        "--xla_gpu_enable_command_buffer=" => "disabled",
        "" if backend.is_mosaic() => "default",
        _ => return Err("disable command buffers with XLA_FLAGS=--xla_gpu_enable_command_buffer=".into()),
    };
    let (size, groups) = match env::var("TREE_LAYER")?.as_str() {
        "local" => (256, 16),
        "global" => (512, 4),
        _ => return Err("unknown layer".into()),
    };
    let tokens = if env::var_os("TREE_SMALL").is_some() { 2048 } else { 60032 };
    let directory = PathBuf::from(env::var("TREE_CASE")?);
    let case = Case { backend, tokens, size, groups, directory };
    let available: &[Pass] = if backend == Backend::Fused { &[Pass::Backward, Pass::Joint] } else { &PASSES };
    let passes = match env::var("TREE_PASS")?.as_str() {
        "export" if backend == Backend::CuTile => vec![Pass::Export],
        "all" => available.to_vec(),
        "reverse" => available.iter().copied().rev().collect(),
        name => {
            let pass = available.iter().copied().find(|p| format!("{p:?}").eq_ignore_ascii_case(name));
            vec![pass.ok_or("invalid pass for the selected backend")?]
        }
    };

    let mut builder = Session::builder().platform(Platform::Cuda);
    if !backend.is_mosaic() {
        // SAFETY: Only verified local kernels with their matching buffer ABIs run on this client. Inputs and the
        // CUDA context stay alive through completion of every invocation. Command buffers are disabled above.
        let provider = unsafe { runtime_provider() };
        builder = builder.runtime_extensions(RuntimeExtensions::new().with_provider(provider)?);
    }
    let session = builder.build()?;
    let devices = session.client().addressable_devices()?;
    let [device] = devices.as_slice() else {
        return Err("expose exactly one B200".into());
    };
    if !device.kind()?.contains("B200") {
        return Err("this benchmark targets a B200".into());
    }
    println!("backend={backend:?} tokens={tokens} size={size} groups={groups} device={:?}", device.kind()?);
    println!("command_buffers={command_buffers}");
    let inputs = case.inputs(&session, passes[0] == Pass::Export)?;
    for input in &inputs {
        input.as_array().unwrap().block_until_ready()?;
    }
    for pass in passes {
        case.run(&session, pass, &inputs, case.binding(device)?)?;
    }
    println!("device_memory={:?}", device.memory_statistics()?);
    Ok(())
}
