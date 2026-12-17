//! Supervised training of the Inkling 2 text decoder on the XLA backend.
//!
//! An [`Inkling2Trainer`] keeps an [`Inkling2Decoder`] and its [`AdamW`] state on one device. A single compiled
//! step computes the weighted mean cross entropy of an [`Inkling2Batch`], differentiates it by reverse mode and
//! applies the optimizer updates. The router selection biases remain fixed even when the optimizer applies weight
//! decay. Only the loss comes back to the host. A batch with no supervision leaves all training state unchanged.
//!
//! The expert projections, which hold almost all parameters, are computed either at the floating-point compute data
//! type of the decoder or in the block-scaled formats of the Inkling 2 releases with their mixed precision backward
//! pass, as [`Inkling2ExpertPrecision`] selects. The parameters themselves are always `f32` master values.
//!
//! The first step compiles the program for the shapes of its batch, so its duration is dominated by compilation.
//! Later steps with the same batch shapes reuse the compiled program. [`Inkling2Trainer::step`] reports the two
//! separately through [`Inkling2StepReport`].
//!
//! # Checkpoints
//!
//! Use [`Inkling2Trainer::checkpoint_context`] to create a [`Context`] for your array format and pass it to
//! [`Checkpointer::new`]. [`Inkling2Trainer::save`] offers the current step, parameters, optimizer state, seed and
//! precision settings to the checkpointer. Its policies decide whether to save the step and which checkpoints to keep.
//! [`Inkling2Trainer::load`] restores the saved seed and checks the precision settings. The caller supplies the same
//! optimizer hyperparameters and resumes the data stream. An [`XlaArrayHandler`] transfers one array at a time, so
//! the entire state need not fit in host memory.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use ryft_checkpoints::{
    ArrayFormat, CheckpointError, Checkpointer, Context, ParameterHandler, ParameterizedHandler, SaveOptions,
    XlaArrayHandler,
};
use ryft_core::{
    Array as HostArray, ArrayType, DataType, Differentiate, MeshAxis, MeshAxisType, Parameter, Parameterized,
    ParameterizedFamily, ProgramError, ProjectedContext, Random, RandomAlgorithm, Typed, Value, ZeroLike,
};
use ryft_macros::Parameterized as ParameterizedDerive;
use ryft_models::{
    BlockScaledExpertProjector, BlockScaledProjections, DecoderInputs, Inkling2Configuration,
    Inkling2ConfigurationError, Inkling2Decoder, Targets,
};
use ryft_optimizers::{AdamW, AdamWState, Optimizer, OptimizerError, UpdateArguments, apply_updates};
use ryft_xla::{Array, ArrayCompilationTracer, CompilationOptions, Error as XlaError, Session, jit};
use serde_json::json;
use thiserror::Error;

// TODO(eaplatanios): Review this module.

/// Error returned by the Inkling 2 training experiment.
#[derive(Debug, Error)]
pub enum Inkling2TrainingError {
    #[error(transparent)]
    Xla(#[from] XlaError),

    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),

    #[error(transparent)]
    Optimizer(#[from] OptimizerError),

    #[error(transparent)]
    Configuration(#[from] Inkling2ConfigurationError),

    #[error("the trainer has no parameters because an earlier step failed")]
    MissingState,

    #[error("invalid Inkling 2 training batch: {message}")]
    InvalidBatch { message: String },
}

/// Numerical precision of the expert projections of a training run.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Inkling2ExpertPrecision {
    /// Expert projections are floating-point contractions at the compute data type of the decoder, with ordinary
    /// gradients (refer to [`ryft_models::FloatingExpertProjector`]).
    Floating,

    /// Expert projections follow the mixed precision recipe of the Inkling 2 models. The forward pass contracts `NVFP4`
    /// values in the leading layers and `MXFP8` values in the remaining ones, and the backward pass contracts `MXFP8`
    /// values that are quantized again with stochastic rounding (refer to [`BlockScaledExpertProjector`]). The number
    /// of tokens, the hidden size and the expert size must all be multiples of 32, and the backend must support
    /// the narrow element types of both formats.
    BlockScaled,
}

/// One training batch of the Inkling 2 decoder, which pairs the inputs of the decoder with the next token labels and
/// the supervision weights of every position.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2Batch<P: Parameter> {
    /// Inputs of the decoder.
    inputs: DecoderInputs<P>,

    /// Next token labels and supervision weights, aligned with the decoder inputs.
    targets: Targets<P>,
}

impl<P: Parameter> Inkling2Batch<P> {
    /// Creates a training batch, e.g., from the result of [`DecoderInputs::pack`].
    #[inline]
    pub fn new(inputs: DecoderInputs<P>, targets: Targets<P>) -> Self {
        Self { inputs, targets }
    }

    /// Returns the inputs of the decoder.
    #[inline]
    pub fn inputs(&self) -> &DecoderInputs<P> {
        &self.inputs
    }

    /// Returns the next token labels and supervision weights.
    #[inline]
    pub fn targets(&self) -> &Targets<P> {
        &self.targets
    }
}

impl Inkling2Batch<HostArray> {
    /// Creates a batch of `batch_size` sequences of `sequence_length` reproducible pseudo-random tokens, each of
    /// which is one document. Every position except the last one of a sequence is supervised with the token that
    /// follows it, so a model can only lower the loss of this batch by memorizing it, which is what a smoke test of a
    /// training step needs.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2TrainingError::InvalidBatch`] if the batch would be empty or would have no supervised
    /// position, or if its dimensions exceed the limits of the decoder.
    pub fn synthetic(
        configuration: &Inkling2Configuration,
        batch_size: usize,
        sequence_length: usize,
        seed: u64,
    ) -> Result<Self, Inkling2TrainingError> {
        if batch_size == 0 || sequence_length < 2 {
            return Err(Inkling2TrainingError::InvalidBatch {
                message: format!(
                    "a synthetic batch needs at least one sequence of at least two tokens but got {batch_size} \
                     sequences of {sequence_length} tokens",
                ),
            });
        }

        if sequence_length > configuration.maximum_sequence_length()
            || batch_size.checked_mul(sequence_length).is_none_or(|count| count > i32::MAX as usize)
        {
            return Err(Inkling2TrainingError::InvalidBatch {
                message: format!("synthetic batch of shape [{batch_size}, {sequence_length}] exceeds decoder limits"),
            });
        }

        // Tokens come from a SplitMix64 generator, reduced to the usable vocabulary.
        let mut state = seed;
        let mut next_token = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut output = state;
            output = (output ^ (output >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            output = (output ^ (output >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((output ^ (output >> 31)) % configuration.usable_vocabulary_size() as u64) as i32
        };
        let count = batch_size * sequence_length;
        let tokens = (0..count).map(|_| next_token()).collect::<Vec<_>>();
        let positions = (0..count).map(|index| (index % sequence_length) as i32).collect::<Vec<_>>();
        let labels = (0..count)
            .map(|index| if (index + 1) % sequence_length == 0 { 0 } else { tokens[index + 1] })
            .collect::<Vec<_>>();
        let weights = (0..count)
            .map(|index| if (index + 1) % sequence_length == 0 { 0.0f32 } else { 1.0 })
            .collect::<Vec<_>>();
        let shape = [batch_size, sequence_length];
        let integers = |values: &[i32]| HostArray::from_elements(ArrayType::new_static(DataType::I32, shape), values);
        Ok(Self {
            inputs: DecoderInputs::new(
                integers(&tokens)?,
                integers(&positions)?,
                integers(&vec![0; count])?,
                HostArray::from_elements(ArrayType::new_static(DataType::Boolean, shape), &vec![true; count])?,
            ),
            targets: Targets::new(
                integers(&labels)?,
                HostArray::from_elements(ArrayType::new_static(DataType::F32, shape), &weights)?,
            ),
        })
    }

    /// Checks the batch before donating any device buffers and returns whether the batch contains supervision.
    fn validate(
        &self,
        configuration: &Inkling2Configuration,
        expert_precision: Inkling2ExpertPrecision,
    ) -> Result<bool, Inkling2TrainingError> {
        let vocabulary = configuration.usable_vocabulary_size();
        let (batch, length) = self.inputs.validate_documents(vocabulary)?;
        self.targets.validate_labels(&self.inputs, vocabulary)?;
        let weights = self.targets.weights().elements::<f32>()?;
        if length > configuration.maximum_sequence_length() {
            return Err(Inkling2TrainingError::InvalidBatch {
                message: format!("sequence length {length} exceeds the context of the decoder"),
            });
        }

        let supervised = weights.iter().any(|&weight| weight > 0.0);
        if supervised
            && expert_precision == Inkling2ExpertPrecision::BlockScaled
            && !(batch * length).is_multiple_of(32)
        {
            return Err(Inkling2TrainingError::InvalidBatch {
                message: "block-scaled expert projections require a multiple of 32 tokens".to_string(),
            });
        }
        Ok(supervised)
    }
}

/// Measurements of one training step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Inkling2StepReport {
    /// Loss of the batch before the update of the step.
    loss: f32,

    /// Wall-clock duration of the step in seconds, from handing the batch to the device until the loss is read
    /// back, which waits for the whole step to finish.
    seconds: f64,

    /// Whether the step compiled its program (i.e., whether it was the first step for the shapes of its batch).
    compiled: bool,
}

impl Inkling2StepReport {
    /// Returns the loss of the batch before the update of the step.
    #[inline]
    pub fn loss(&self) -> f32 {
        self.loss
    }

    /// Returns the wall-clock duration of the step in seconds, which includes reading the loss back.
    #[inline]
    pub fn seconds(&self) -> f64 {
        self.seconds
    }

    /// Returns whether the dispatcher requested a new compilation for this batch shape.
    #[inline]
    pub fn compiled(&self) -> bool {
        self.compiled
    }
}

/// State of the [`AdamW`] optimizer of an [`Inkling2Trainer`]. The statistics mirror the decoder's structure, so their
/// paths follow those of the corresponding parameters (e.g., `$.adam.first_moments.embedding`).
pub type Inkling2OptimizerState<P> = AdamWState<P, Inkling2Decoder<P>>;

/// Inputs of the compiled training step, which end with the random generator state of the step.
type StepInputs<P> = (Inkling2Decoder<P>, Inkling2OptimizerState<P>, Inkling2Batch<P>, P);

/// Outputs of the compiled training step.
type StepOutputs<P> = (P, Inkling2Decoder<P>, Inkling2OptimizerState<P>);

/// Training state that a checkpoint of an [`Inkling2Trainer`] holds, which consists of the parameters of the decoder
/// and the state of the optimizer. The number of steps that the trainer has run is the step of the checkpoint.
pub type Inkling2TrainingState<P> = (Inkling2Decoder<P>, Inkling2OptimizerState<P>);

/// Supervised training run of an Inkling 2 decoder on one device of an XLA [`Session`]. Refer to the
/// [module documentation](self) for what a step does.
pub struct Inkling2Trainer<'o> {
    /// Session that executes the training step.
    session: &'o Session,

    /// Handler that moves arrays between the host and the single device mesh on which the parameters live.
    array_handler: XlaArrayHandler,

    /// Decoder settings for checking the inputs of each step before donation.
    configuration: Inkling2Configuration,

    /// Numerical recipe used by the compiled step.
    expert_precision: Inkling2ExpertPrecision,

    /// Compiled training step and whether it needed a new specialization.
    step: Box<dyn 'o + Fn(StepInputs<Array>) -> Result<(StepOutputs<Array>, bool), XlaError>>,

    /// Parameters of the decoder and state of the optimizer, which are [`None`] only while a step is running or
    /// after a step failed.
    state: Option<Inkling2TrainingState<Array>>,

    /// Seed of the random generator states of the steps.
    seed: u64,

    /// Number of steps that this trainer has run.
    step_count: usize,
}

impl<'o> Inkling2Trainer<'o> {
    /// Creates a trainer that moves `decoder` to the first device of `session` and trains it with `optimizer`.
    ///
    /// # Parameters
    ///
    ///   - `session`: XLA session whose platform executes the training step.
    ///   - `configuration`: Configuration of the decoder.
    ///   - `decoder`: Initial parameters of the decoder on the host, uploaded one at a time.
    ///   - `optimizer`: Optimizer that turns gradients into updates.
    ///   - `expert_precision`: Numerical precision of the expert projections.
    ///   - `seed`: Seed of the random generator states of the steps, which seed stochastic rounding.
    ///
    /// # Errors
    ///
    /// Returns an [`Inkling2TrainingError`] if the configuration, decoder or precision settings are incompatible,
    /// a parameter cannot be uploaded or the optimizer cannot initialize its state.
    pub fn new(
        session: &'o Session,
        configuration: Inkling2Configuration,
        decoder: Inkling2Decoder<HostArray>,
        optimizer: AdamW<f64>,
        expert_precision: Inkling2ExpertPrecision,
        seed: u64,
    ) -> Result<Self, Inkling2TrainingError> {
        if expert_precision == Inkling2ExpertPrecision::BlockScaled
            && (!configuration.hidden_size().is_multiple_of(32) || !configuration.expert_size().is_multiple_of(32))
        {
            return Err(Inkling2ConfigurationError::Invalid {
                message: "block-scaled training requires hidden and expert sizes divisible by 32".to_string(),
            }
            .into());
        }
        configuration.bind(&decoder)?;
        if decoder.parameters().any(|parameter| parameter.r#type().data_type() != DataType::F32) {
            return Err(ProgramError::InvalidArgument {
                message: "Inkling 2 training requires f32 master parameters".to_string(),
            }
            .into());
        }

        let mesh = session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto).map_err(XlaError::from)?])?;
        let array_handler = XlaArrayHandler::new(session, mesh.clone());

        // The optimizer state is initialized on the host and uploaded with the parameters, so that constructing a
        // trainer executes nothing on the device.
        let optimizer_state: Inkling2OptimizerState<HostArray> = optimizer.initialize(&decoder)?;
        let optimizer_state = upload(&array_handler, optimizer_state)?;
        let decoder = upload(&array_handler, decoder)?;

        // The outputs replace the parameters and optimizer state. Request donation so the step can reuse any
        // device buffers it owns exclusively.
        let donation = (
            decoder.parameter_structure().map_parameters(|_| true).map_err(XlaError::from)?,
            optimizer_state.parameter_structure().map_parameters(|_| true).map_err(XlaError::from)?,
            Inkling2Batch::new(DecoderInputs::new(false, false, false, false), Targets::new(false, false)),
            false,
        );

        let settings = configuration.clone();
        let projections = BlockScaledProjections::<ProjectedContext<Session, ArrayType>>::new()?;
        let dispatcher = jit::<(), StepInputs<ArrayType>, StepOutputs<ArrayType>, _>(
            move |(), (decoder, optimizer_state, batch, random_state): StepInputs<ArrayCompilationTracer>| {
                let domain = batch.targets.labels().domain();
                let (loss, gradients) =
                    domain.differentiate_at(decoder.clone()).with_captures((batch, random_state)).value_and_gradient(
                        |decoder, (batch, random_state): (Inkling2Batch<_>, _)| match expert_precision {
                            Inkling2ExpertPrecision::Floating => {
                                configuration.bind(&decoder)?.loss(&batch.inputs, &batch.targets)
                            }
                            Inkling2ExpertPrecision::BlockScaled => {
                                let projector = BlockScaledExpertProjector::new(
                                    &projections,
                                    configuration.nvfp4_layer_count(),
                                    configuration.compute_type(),
                                    random_state,
                                );
                                decoder.bind(&configuration, projector)?.loss(&batch.inputs, &batch.targets)
                            }
                        },
                    )?;

                // Selection biases have no gradient but weight decay could still move them. Mask the final update
                // so that the optimizer's own decay mask continues to apply to every trainable leaf.
                let (mut updates, optimizer_state) = optimizer
                    .update(gradients, optimizer_state, &decoder, &UpdateArguments::new())
                    .map_err(training_step_error)?;
                for (path, update) in updates.named_parameters_mut() {
                    if !Inkling2Configuration::is_trainable_parameter(&path) {
                        *update = update.zero_like()?;
                    }
                }
                let decoder = apply_updates(decoder, updates).map_err(training_step_error)?;
                Ok((loss, decoder, optimizer_state))
            },
            session,
            CompilationOptions::new(mesh.clone()).with_donation_flags(donation),
        );
        Ok(Self {
            session,
            array_handler,
            configuration: settings,
            expert_precision,
            step: Box::new(move |inputs| {
                let requests = dispatcher.statistics().compilation_requests;
                let outputs = dispatcher.execute((), inputs)?;
                Ok((outputs, dispatcher.statistics().compilation_requests != requests))
            }),
            state: Some((decoder, optimizer_state)),
            seed,
            step_count: 0,
        })
    }

    /// Returns the session that executes the training step.
    #[inline]
    pub fn session(&self) -> &'o Session {
        self.session
    }

    /// Returns the number of steps that this trainer has run.
    #[inline]
    pub fn step_count(&self) -> usize {
        self.step_count
    }

    /// Returns the current device parameters, or [`None`] after a failure following buffer donation.
    /// Validation and upload errors preserve the state.
    #[inline]
    pub fn decoder(&self) -> Option<&Inkling2Decoder<Array>> {
        self.state.as_ref().map(|(decoder, _)| decoder)
    }

    /// Returns a [`Context`] that saves and restores training state on the trainer's device mesh. Its
    /// [`ParameterizedHandler`] pairs a clone of the trainer's [`XlaArrayHandler`] with `array_format`. Use this
    /// context to create the [`Checkpointer`] for [`Self::save`] and [`Self::load`].
    #[inline]
    pub fn checkpoint_context(
        &self,
        array_format: Arc<dyn ArrayFormat>,
    ) -> Context<ParameterizedHandler<XlaArrayHandler>> {
        Context::new(ParameterizedHandler::new(self.array_handler.clone(), array_format))
    }

    /// Saves the training state as the checkpoint of the current step through `checkpointer`, whose policies decide
    /// whether the step is saved and which older checkpoints are kept. The arrays are read back from the device one at
    /// a time, and only when the step is saved. Returns whether the step was saved.
    ///
    /// # Parameters
    ///
    ///   - `checkpointer`: Checkpointer of this training run, created with [`Self::checkpoint_context`].
    ///   - `loss`: Loss to record as the `loss` metric of the checkpoint, if any (e.g., that of the latest step).
    ///
    /// # Errors
    ///
    /// Returns an [`Inkling2TrainingError`] if the trainer has no parameters because an earlier step failed, or if
    /// the checkpoint cannot be saved.
    pub fn save(
        &self,
        checkpointer: &mut Checkpointer<ParameterizedHandler<XlaArrayHandler>>,
        loss: Option<f32>,
    ) -> Result<bool, Inkling2TrainingError> {
        let state = self.state.as_ref().ok_or(Inkling2TrainingError::MissingState)?;
        let options = match loss {
            Some(loss) => SaveOptions::new().with_metrics(BTreeMap::from([("loss".to_string(), f64::from(loss))])),
            None => SaveOptions::new(),
        };
        let options =
            options.with_custom_metadata(json!({ "seed": self.seed, "precision": self.precision_metadata() }));
        Ok(checkpointer.save(self.step_count as u64, state, &options)?)
    }

    /// Replaces the training state of this trainer with the checkpoint of `step` of `checkpointer`, or with its latest
    /// checkpoint when `step` is [`None`], and continues counting steps from that step, so that the following steps
    /// draw the random generator states that they drew when they first ran. The arrays are loaded directly into device
    /// buffers, one at a time. Returns the step of the loaded checkpoint. Block-scaled checkpoints must record
    /// the per-step rounding key scheme to ensure that resumed updates draw the same random values.
    ///
    /// # Errors
    ///
    /// Returns an [`Inkling2TrainingError`] if the trainer has no parameters to take the structure and array types of
    /// the state from, because an earlier step failed, or if the checkpoint does not exist or does not hold a state of
    /// that structure, a seed and matching precision settings. The caller must supply the same optimizer settings.
    pub fn load(
        &mut self,
        checkpointer: &mut Checkpointer<ParameterizedHandler<XlaArrayHandler>>,
        step: Option<u64>,
    ) -> Result<u64, Inkling2TrainingError> {
        let state = self.state.as_ref().ok_or(Inkling2TrainingError::MissingState)?;
        checkpointer.wait()?;
        let checkpoint = match step {
            Some(step) => checkpointer.checkpoints().iter().find(|checkpoint| checkpoint.step() == step),
            None => checkpointer.latest(),
        }
        .ok_or_else(|| CheckpointError::MissingCheckpoint {
            message: match step {
                Some(step) => format!("missing step {step} in `{}`", checkpointer.directory()),
                None => format!("`{}` holds no checkpoint", checkpointer.directory()),
            },
        })?;
        let step = checkpoint.step();
        let metadata = checkpoint.custom_metadata();
        let seed = metadata["seed"].as_u64().ok_or_else(|| CheckpointError::InvalidManifest {
            message: "the Inkling 2 checkpoint lacks a valid training seed".to_string(),
        })?;
        if metadata["precision"] != self.precision_metadata() {
            return Err(CheckpointError::ManifestMismatch {
                message: "the checkpoint and trainer use different Inkling 2 precision settings".to_string(),
            }
            .into());
        }

        let structure = state
            .clone()
            .map_parameters(|array| ArrayType::new(array.data_type(), array.shape().into()))
            .map_err(CheckpointError::from)?;
        self.state = Some(checkpointer.load(Some(step), structure)?);
        self.seed = seed;
        self.step_count = step as usize;
        Ok(step)
    }

    /// Runs one training step on `batch` and returns its [`Inkling2StepReport`]. The reported duration covers
    /// uploading the batch, executing the step, and reading back the loss, which waits for the step to finish.
    /// The loss is the weighted mean across all positions. A batch with zero total weight returns zero loss
    /// and duration and leaves the parameters, optimizer state and step count unchanged.
    ///
    /// # Errors
    ///
    /// Returns an [`Inkling2TrainingError`] if the batch is invalid, if upload, compilation or execution fails,
    /// or if an earlier step failed.
    pub fn step(&mut self, batch: &Inkling2Batch<HostArray>) -> Result<Inkling2StepReport, Inkling2TrainingError> {
        if self.state.is_none() {
            return Err(Inkling2TrainingError::MissingState);
        }
        if !batch.validate(&self.configuration, self.expert_precision)? {
            return Ok(Inkling2StepReport { loss: 0.0, seconds: 0.0, compiled: false });
        }

        let start = Instant::now();
        let batch = upload(&self.array_handler, batch.clone())?;
        let random_state = upload(&self.array_handler, step_random_state(self.seed, self.step_count)?)?;
        let (decoder, optimizer_state) = self.state.take().ok_or(Inkling2TrainingError::MissingState)?;
        let ((loss, decoder, optimizer_state), compiled) =
            (self.step)((decoder, optimizer_state, batch, random_state))?;
        let loss = loss.copy_to_host_bytes()?;
        let seconds = start.elapsed().as_secs_f64();
        let loss = f32::from_ne_bytes(loss.as_slice().try_into().map_err(|_| Inkling2TrainingError::InvalidBatch {
            message: "the training step did not return a rank-0 `f32` loss".to_string(),
        })?);
        self.state = Some((decoder, optimizer_state));
        self.step_count += 1;
        Ok(Inkling2StepReport { loss, seconds, compiled })
    }

    /// Numerical settings required to replay a saved step. The optimizer hyperparameters remain caller-owned.
    fn precision_metadata(&self) -> serde_json::Value {
        let mut settings = json!({
            "compute_type": self.configuration.compute_type().to_string(),
            "experts": match self.expert_precision {
                Inkling2ExpertPrecision::Floating => "floating",
                Inkling2ExpertPrecision::BlockScaled => "block_scaled",
            },
            "nvfp4_layer_count": self.configuration.nvfp4_layer_count(),
        });

        // An older checkpoint that used overlapping counters cannot reproduce the same rounding on resume.
        if self.expert_precision == Inkling2ExpertPrecision::BlockScaled {
            settings["rounding"] = json!("threefry_step_key");
        }
        settings
    }
}

/// Splits a fresh key for each step. The expert projector uses the child counter for visits and projections.
/// Using the step number directly as that counter would reuse the second projection's key on the next step.
fn step_random_state(seed: u64, step: usize) -> Result<HostArray, ProgramError> {
    let parent = HostArray::from_elements(RandomAlgorithm::ThreeFry.state_type(), &[seed, step as u64])?;
    Ok(parent.split_rng_key(1)?.1.remove(0))
}

/// Uploads the arrays of `structure` to the device mesh of `array_handler`, one at a time.
fn upload<T: Parameterized<HostArray>>(
    array_handler: &XlaArrayHandler,
    structure: T,
) -> Result<T::To<Array>, CheckpointError>
where
    T::Family: ParameterizedFamily<Array>,
{
    structure.try_map_named_parameters(|path, array| array_handler.deserialize(path, array))
}

/// Converts an optimizer error that occurred while tracing the training step into an XLA error.
fn training_step_error(error: OptimizerError) -> XlaError {
    XlaError::from(ProgramError::InvalidArgument { message: error.to_string() })
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_xla::Platform;

    #[cfg(feature = "safetensors")]
    use ryft_checkpoints::{CheckpointerOptions, FixedIntervalPolicy, LatestN, SafetensorsFormat};

    use super::*;

    /// Returns a configuration with 8 layers and a loop over layers `2..6`, which is small enough to compile quickly.
    fn test_configuration() -> Inkling2Configuration {
        let json = r#"{"text_config": {
            "hidden_size": 32, "num_hidden_layers": 8, "vocab_size": 64, "unpadded_vocab_size": 60,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2, "swa_head_dim": 8, "d_rel": 4, "rel_extent": 6, "sliding_window_size": 4,
            "local_layer_ids": [0, 2, 4, 6], "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-06, "qk_l2_clip_threshold": 2.5, "rel_l2_clip_threshold": 1.5,
            "sconv_kernel_size": 4, "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 2,
            "n_routed_experts": 4, "num_experts_per_tok": 2, "intermediate_size": 32, "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0, "route_scale": 8.0,
            "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 2, "gate_rank": 8}
        }}"#;
        Inkling2Configuration::from_json(json)
            .unwrap()
            .with_nvfp4_layer_count(6)
            .with_compute_type(DataType::F32)
    }

    /// Trains the test decoder for `steps` steps on one synthetic batch and returns the reports of the steps.
    fn train(expert_precision: Inkling2ExpertPrecision, steps: usize) -> Vec<Inkling2StepReport> {
        let configuration = test_configuration();
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let decoder = Inkling2Decoder::random(&configuration, 1).unwrap();
        let batch = Inkling2Batch::synthetic(&configuration, 1, 32, 2).unwrap();
        let optimizer = AdamW::new(3e-3).with_weight_decay(0.1).unwrap();
        let mut trainer =
            Inkling2Trainer::new(&session, configuration, decoder, optimizer, expert_precision, 3).unwrap();

        // The selection biases have no gradient and must stay fixed even under weight decay.
        let biases = |decoder: &Inkling2Decoder<Array>| {
            decoder
                .named_parameters()
                .filter(|(path, _)| !Inkling2Configuration::is_trainable_parameter(path))
                .map(|(_, value)| value.copy_to_host_bytes().unwrap())
                .collect::<Vec<_>>()
        };
        let initial = biases(trainer.decoder().unwrap());
        assert_eq!(initial.len(), 8);
        let reports = (0..steps).map(|_| trainer.step(&batch).unwrap()).collect::<Vec<_>>();
        assert_eq!(trainer.step_count(), steps);
        assert_eq!(biases(trainer.decoder().unwrap()), initial);
        reports
    }

    #[test]
    fn test_inkling_2_batch_new() {
        let batch = Inkling2Batch::new(DecoderInputs::new(1, 2, 3, 4), Targets::new(5, 6));
        assert_eq!(batch.inputs(), &DecoderInputs::new(1, 2, 3, 4));
        assert_eq!(batch.targets(), &Targets::new(5, 6));
    }

    #[test]
    fn test_inkling_2_batch_synthetic() {
        let configuration = test_configuration();
        let batch = Inkling2Batch::synthetic(&configuration, 2, 3, 7).unwrap();
        let tokens = batch.inputs().tokens().elements::<i32>().unwrap();
        assert_eq!(tokens.len(), 6);
        assert!(tokens.iter().all(|&token| (0..60).contains(&token)));
        assert_eq!(batch.inputs().positions().elements::<i32>().unwrap(), vec![0, 1, 2, 0, 1, 2]);
        assert_eq!(batch.inputs().segments().elements::<i32>().unwrap(), vec![0; 6]);
        assert_eq!(batch.inputs().valid().elements::<bool>().unwrap(), vec![true; 6]);

        // Every position is supervised with the token that follows it, except the last position of a sequence.
        assert_eq!(
            batch.targets().labels().elements::<i32>().unwrap(),
            vec![tokens[1], tokens[2], 0, tokens[4], tokens[5], 0]
        );
        assert_eq!(batch.targets().weights().elements::<f32>().unwrap(), vec![1.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
        assert_eq!(batch, Inkling2Batch::synthetic(&configuration, 2, 3, 7).unwrap());

        assert!(matches!(
            Inkling2Batch::synthetic(&configuration, 1, 1, 0),
            Err(Inkling2TrainingError::InvalidBatch { message })
                if message == "a synthetic batch needs at least one sequence of at least two tokens but got 1 \
                               sequences of 1 tokens",
        ));
    }

    #[test]
    fn test_inkling_2_batch_validate() {
        let configuration = test_configuration();
        let inputs = DecoderInputs::new(
            HostArray::matrix(1, 3, vec![0i32, 1, -1]).unwrap(),
            HostArray::matrix(1, 3, vec![0i32, 1, 0]).unwrap(),
            HostArray::matrix(1, 3, vec![1i32, 1, 2]).unwrap(),
            HostArray::matrix(1, 3, vec![true, true, false]).unwrap(),
        );
        let batch = |weights| {
            let targets = Targets::new(
                HostArray::matrix(1, 3, vec![1i32, -1, 0]).unwrap(),
                HostArray::matrix(1, 3, weights).unwrap(),
            );
            Inkling2Batch::new(inputs.clone(), targets)
        };

        let valid = batch(vec![0.25f32, 0.0, 0.0]);
        assert!(valid.validate(&configuration, Inkling2ExpertPrecision::Floating).unwrap());
        assert!(valid.validate(&configuration, Inkling2ExpertPrecision::BlockScaled).is_err());
        let padding = batch(vec![0.25, 0.0, 0.5]);
        assert!(padding.validate(&configuration, Inkling2ExpertPrecision::Floating).is_err());
    }

    #[test]
    fn test_inkling_2_trainer_step() {
        // The first step compiles the training step and the following ones reuse it, and training on one batch
        // lowers its loss.
        let reports = train(Inkling2ExpertPrecision::Floating, 8);
        assert_eq!(reports.iter().map(Inkling2StepReport::compiled).collect::<Vec<_>>()[..2], [true, false]);
        assert!(reports.iter().all(|report| report.loss().is_finite() && report.seconds() > 0.0));
        assert!(reports[7].loss() < reports[0].loss(), "{} is not below {}", reports[7].loss(), reports[0].loss());
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_inkling_2_trainer_save() {
        // Restoring the seed and step count must reproduce stochastic rounding along with the optimizer state.
        // The second loss after restoring depends on the random draws of the first resumed update.
        let configuration = test_configuration();
        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let decoder = Inkling2Decoder::random(&configuration, 1).unwrap();
        let batch = Inkling2Batch::synthetic(&configuration, 1, 32, 2).unwrap();
        let optimizer = AdamW::new(3e-3).with_weight_decay(0.0).unwrap();
        let mut trainer =
            Inkling2Trainer::new(&session, configuration, decoder, optimizer, Inkling2ExpertPrecision::BlockScaled, 3)
                .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new()
            .with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap())
            .with_preservation_policy(LatestN::new(1));
        let context = trainer.checkpoint_context(Arc::new(SafetensorsFormat));
        let mut checkpointer = Checkpointer::new(directory.path(), context, options).unwrap();

        // Steps that are not on the interval are not saved, and only the latest checkpoint is kept.
        let mut losses = Vec::new();
        for _ in 0..4 {
            let report = trainer.step(&batch).unwrap();
            losses.push(report.loss());
            let saved = trainer.save(&mut checkpointer, Some(report.loss())).unwrap();
            assert_eq!(saved, trainer.step_count().is_multiple_of(2));
        }
        assert_eq!(checkpointer.checkpoints().iter().map(|checkpoint| checkpoint.step()).collect::<Vec<_>>(), vec![4]);
        assert_eq!(checkpointer.latest().unwrap().metric("loss"), Some(f64::from(losses[3])));
        let continued = (0..2).map(|_| trainer.step(&batch).unwrap().loss()).collect::<Vec<_>>();
        assert_eq!(trainer.step_count(), 6);

        // Changing the precision recipe would silently change the resumed training trajectory.
        trainer.expert_precision = Inkling2ExpertPrecision::Floating;
        assert!(matches!(
            trainer.load(&mut checkpointer, None),
            Err(Inkling2TrainingError::Checkpoint(CheckpointError::ManifestMismatch { .. })),
        ));
        assert_eq!(trainer.step_count(), 6);
        trainer.expert_precision = Inkling2ExpertPrecision::BlockScaled;
        trainer.seed = 123;
        assert_eq!(trainer.load(&mut checkpointer, None).unwrap(), 4);
        assert_eq!(trainer.seed, 3);

        // Neither an invalid batch nor one without supervision should advance AdamW or donate the state.
        let mut skipped = batch.clone();
        skipped.targets =
            Targets::new(batch.targets.labels().clone(), HostArray::matrix(1, 32, vec![-1f32; 32]).unwrap());
        assert!(trainer.step(&skipped).is_err());
        skipped.targets =
            Targets::new(batch.targets.labels().clone(), HostArray::matrix(1, 32, vec![0f32; 32]).unwrap());
        let report = trainer.step(&skipped).unwrap();
        assert_eq!(report, Inkling2StepReport { loss: 0.0, seconds: 0.0, compiled: false });
        assert_eq!(trainer.step_count(), 4);
        let repeated = (0..2).map(|_| trainer.step(&batch).unwrap().loss()).collect::<Vec<_>>();
        assert_eq!(repeated, continued);

        // A step without a checkpoint cannot be loaded.
        assert!(matches!(
            trainer.load(&mut checkpointer, Some(2)),
            Err(Inkling2TrainingError::Checkpoint(CheckpointError::MissingCheckpoint { .. })),
        ));
    }

    #[test]
    fn test_inkling_2_trainer_step_block_scaled() {
        // The mixed precision recipe trains as well, and it starts from a different loss because its forward pass
        // quantizes the expert projections.
        let reports = train(Inkling2ExpertPrecision::BlockScaled, 8);
        assert!(reports.iter().all(|report| report.loss().is_finite()));
        assert!(reports[7].loss() < reports[0].loss(), "{} is not below {}", reports[7].loss(), reports[0].loss());
        assert_ne!(reports[0].loss(), train(Inkling2ExpertPrecision::Floating, 1)[0].loss());
    }

    #[test]
    fn test_step_random_state() {
        let first = step_random_state(3, 0).unwrap();
        let next = step_random_state(3, 1).unwrap();
        assert_eq!(step_random_state(3, 1), Ok(next.clone()));

        // The next step starts a distinct stream even after the previous step made both projections.
        let (_, previous) = first.split_rng_key(2).unwrap();
        let (_, current) = next.split_rng_key(2).unwrap();
        assert_ne!(previous[1], current[0]);
    }
}
