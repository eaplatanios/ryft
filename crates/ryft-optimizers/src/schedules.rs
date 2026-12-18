//! Choose a learning rate for each update with a [`Schedule`]. Pass a fixed `f64` to an optimizer such as
//! [`AdamW`](crate::AdamW) to keep the same rate throughout training. To change it as training progresses, pass a
//! schedule in the same position. Constructors check the configuration before training begins.
//!
//! The optimizer state holds the count. For example, [`ScaleBySchedule`](crate::ScaleBySchedule) calls
//! [`Schedule::value`] at count `0` for the first update, multiplies the updates by that value and advances the count.
//! The built-in schedules use array operations, so a compiled training step can leave the count on the device.
//!
//! # Choosing a Schedule
//!
//! Suppose you want to start at zero and reach the full rate after 100 updates. A [`LinearSchedule`] with 100
//! transition steps reaches the target at count `100` and holds it there. Use [`PolynomialSchedule`] to change how
//! quickly the rate approaches the target. If the rate should then fall, [`WarmupCosineDecaySchedule`] and
//! [`WarmupExponentialDecaySchedule`] combine the warmup and decay often used to train transformers. The cosine
//! schedule takes a total duration including warmup. The exponential schedule takes the number of steps per
//! multiplication after warmup.
//!
//! You can also join the warmup to a [`CosineDecaySchedule`] or [`ExponentialDecaySchedule`] yourself. At the boundary,
//! [`JoinedSchedule`] starts the second schedule at its own count `0`. For repeated warmups and decays,
//! [`SgdrSchedule`] follows the restart strategy of [Loshchilov and Hutter (2017)](https://arxiv.org/abs/1608.03983).
//!
//! For changes at specific counts, [`PiecewiseConstantSchedule`] applies a multiplier at each boundary.
//! [`PiecewiseInterpolateSchedule`] interpolates between the resulting values. [`LinearOneCycleSchedule`] and
//! [`CosineOneCycleSchedule`] choose those boundaries and multipliers from a peak rate and a cycle length, following
//! [Smith and Topin (2017)](https://arxiv.org/abs/1708.07120).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use ryft_core::{Add, ComparisonDirection, DataType, Div, Mul, Sub};

use crate::{OptimizerError, OptimizerValue, convert_to, validate_finite, validate_positive};

// TODO(eaplatanios): Review this module.

/// Computes a hyperparameter from the number of updates already applied. The first update uses count `0`. Calling
/// [`Self::value`] leaves the count unchanged. The optimizer owns and advances it.
///
/// Built-in schedules use integer arithmetic for phase boundaries and offsets when given an integer count. Continuous
/// curves return `f32`, so large elapsed counts can give the same result on consecutive steps. Evaluation uses array
/// operations without reading the count back to the host.
///
/// An `f64` implements a constant schedule if it remains finite after conversion to `f32`.
///
/// # Examples
///
/// Custom schedules can convert the count before applying a continuous formula.
///
/// ```
/// use ryft_core::{Add, Array, DataType, Div};
/// use ryft_optimizers::{OptimizerError, OptimizerValue, Schedule};
///
/// struct ReciprocalSchedule;
///
/// impl Schedule for ReciprocalSchedule {
///     fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
///         let count = count.convert_element_type(DataType::F32)?;
///         let one = count.fill_like(1f32)?;
///         Ok(Div::div(&one, &Add::add(&one, &count)?)?)
///     }
/// }
///
/// let count = Array::scalar(3i32)?;
/// let rate = ReciprocalSchedule.value(&count)?;
/// assert_eq!(rate, Array::scalar(0.25f32)?);
/// # Ok::<(), OptimizerError>(())
/// ```
pub trait Schedule {
    /// Returns the hyperparameter at `count` as a rank-0 `f32` array.
    ///
    /// Pass a rank-0 integer array, typically the `i32` count from optimizer state. Implementations also accept
    /// rank-0 `f32` counts for continuous evaluation. [`JoinedSchedule`] passes each child a count with the input
    /// data type.
    ///
    /// # Errors
    ///
    /// Returns an [`OptimizerError`] if the configuration is invalid or an array operation fails.
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError>;
}

impl<Sc: Schedule> Schedule for &Sc {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        (*self).value(count)
    }
}

impl Schedule for f64 {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        validate_finite_f32("constant", *self)?;
        Ok(convert_to(count, DataType::F32)?.fill_like(*self)?)
    }
}

/// A [`Schedule`] that changes by a fixed amount per step between two values. For a gradual learning rate warmup as in
/// [Goyal et al. (2017)](https://arxiv.org/abs/1706.02677), set the end value to the desired learning rate.
///
/// The schedule holds the initial value `η₀` through count `b`, then takes `T` steps to reach the end value `ηₑ`. It
/// holds `ηₑ` from `b + T` onward. At update count `t`, `τ` counts the steps elapsed in the transition.
///
/// ```text
/// τ    = clip(t − b, 0, T)
/// η(t) = η₀ · (1 − τ / T) + ηₑ · τ / T
/// ```
///
/// The transition starts at `b = 0` by default. With [`Self::with_transition_begin`] set to `2` and `T = 4`, counts
/// `0`, `1` and `2` all use `η₀`. Count `4` gives the midpoint and count `6` gives `ηₑ`. This is the closed form of
/// [`PolynomialSchedule`] with power `1`.
///
/// # References
///
///   - Goyal et al. (2017). [Accurate, Large Minibatch SGD: Training ImageNet in 1
///     Hour](https://arxiv.org/abs/1706.02677).
#[derive(Clone, Debug, PartialEq)]
pub struct LinearSchedule {
    /// Value through `transition_begin`, inclusive.
    initial_value: f64,

    /// Value at `transition_begin + transition_steps` and later counts.
    end_value: f64,

    /// Positive number of steps between the two endpoints.
    transition_steps: usize,

    /// Count at which interpolation starts.
    transition_begin: usize,
}

impl LinearSchedule {
    /// Interpolates from `initial_value` at count `0` to `end_value` at count `transition_steps`. Use
    /// [`Self::with_transition_begin`] to delay the transition.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if either endpoint fails to stay finite in `f32` or
    /// `transition_steps` is zero.
    pub fn new(initial_value: f64, end_value: f64, transition_steps: usize) -> Result<Self, OptimizerError> {
        validate_finite_f32("initial_value", initial_value)?;
        validate_finite_f32("end_value", end_value)?;
        validate_positive_steps("transition_steps", transition_steps)?;
        Ok(Self { initial_value, end_value, transition_steps, transition_begin: 0 })
    }

    /// Delays the transition until count `transition_begin`. The value at that count is still the initial value.
    #[inline]
    pub fn with_transition_begin(mut self, transition_begin: usize) -> Self {
        self.transition_begin = transition_begin;
        self
    }

    /// Returns the value held through the start of the transition.
    #[inline]
    pub fn initial_value(&self) -> f64 {
        self.initial_value
    }

    /// Returns the value held once the transition ends.
    #[inline]
    pub fn end_value(&self) -> f64 {
        self.end_value
    }

    /// Returns the duration of the transition, excluding the initial delay.
    #[inline]
    pub fn transition_steps(&self) -> usize {
        self.transition_steps
    }

    /// Returns the count at which the transition starts, or `0` if no delay was set.
    #[inline]
    pub fn transition_begin(&self) -> usize {
        self.transition_begin
    }
}

impl Schedule for LinearSchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        PolynomialSchedule {
            initial_value: self.initial_value,
            end_value: self.end_value,
            power: 1.0,
            transition_steps: self.transition_steps,
            transition_begin: self.transition_begin,
        }
        .value(count)
    }
}

/// A [`Schedule`] that follows half a cosine period from `η₀` to `α · η₀` over `T` steps without restarts. The default
/// exponent `p = 1` gives the cosine annealing curve of [Loshchilov and Hutter
/// (2017)](https://arxiv.org/abs/1608.03983).
///
/// The formula caps the update count `t` at `T` so the value stays at `α · η₀` after the decay ends.
///
/// ```text
/// τ    = min(t, T)
/// η(t) = η₀ · ((1 − α) · (½ · (1 + cos(π · τ / T)))ᵖ + α)
/// ```
///
/// By default `α = 0`, so the schedule ends at zero. Set [`Self::with_alpha`] to `0.25` to retain a quarter of the
/// initial value. With `η₀ = 2` and `T = 10`, this gives `1.25` at count `5` and `0.5` at count `10`. Increasing `p`
/// with [`Self::with_exponent`] moves intermediate values closer to the end value without moving either endpoint.
///
/// # References
///
///   - Loshchilov and Hutter (2017). [SGDR: Stochastic Gradient Descent with Warm
///     Restarts](https://arxiv.org/abs/1608.03983).
#[derive(Clone, Debug, PartialEq)]
pub struct CosineDecaySchedule {
    /// Value at count `0`.
    initial_value: f64,

    /// Positive number of steps to reach the end value.
    decay_steps: usize,

    /// Multiplier of the initial value at the end of the decay.
    alpha: f64,

    /// Power applied to the cosine factor before interpolation.
    exponent: f64,
}

impl CosineDecaySchedule {
    /// Decays `initial_value` to zero over `decay_steps` steps with exponent `1`. To end at a fraction of the initial
    /// value, set [`Self::with_alpha`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `initial_value` fails to stay finite in `f32` or
    /// `decay_steps` is zero.
    pub fn new(initial_value: f64, decay_steps: usize) -> Result<Self, OptimizerError> {
        validate_finite_f32("initial_value", initial_value)?;
        validate_positive_steps("decay_steps", decay_steps)?;
        Ok(Self { initial_value, decay_steps, alpha: 0.0, exponent: 1.0 })
    }

    /// Sets the end value to `alpha` times the initial value. The default is `0`. Values outside `[0, 1]` are allowed.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `alpha` is nonfinite or the derived end value fails to
    /// stay finite in `f32`.
    pub fn with_alpha(mut self, alpha: f64) -> Result<Self, OptimizerError> {
        validate_finite("alpha", alpha)?;
        validate_finite_f32("alpha * initial_value", alpha * self.initial_value)?;
        self.alpha = alpha;
        Ok(self)
    }

    /// Raises the cosine factor to `exponent` before interpolating between endpoints. Values above `1` bring the curve
    /// closer to the end value earlier. The default is `1`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless `exponent` stays finite and positive in `f32`.
    pub fn with_exponent(mut self, exponent: f64) -> Result<Self, OptimizerError> {
        validate_positive_f32("exponent", exponent)?;
        self.exponent = exponent;
        Ok(self)
    }

    /// Returns the value at count `0`.
    #[inline]
    pub fn initial_value(&self) -> f64 {
        self.initial_value
    }

    /// Returns the count at which the schedule reaches its end value.
    #[inline]
    pub fn decay_steps(&self) -> usize {
        self.decay_steps
    }

    /// Returns the factor that multiplies the initial value to give the end value.
    #[inline]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Returns the power applied to the cosine factor.
    #[inline]
    pub fn exponent(&self) -> f64 {
        self.exponent
    }
}

impl Schedule for CosineDecaySchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        cosine_decay(count, self.decay_steps, self.exponent, self.initial_value, self.alpha * self.initial_value)
    }
}

/// A [`Schedule`] that warms up linearly to a peak and follows a cosine curve to a fixed end value. It combines the
/// warmup of [Goyal et al. (2017)](https://arxiv.org/abs/1706.02677) with the annealing of [Loshchilov and Hutter
/// (2017)](https://arxiv.org/abs/1608.03983).
///
/// The total duration `decay_steps` includes the warmup. For example, with four warmup steps and `decay_steps = 14`,
/// the schedule reaches the peak at count `4`, takes ten steps to decay and holds its end value from count `14` onward.
/// A zero-length warmup starts directly at the peak.
///
/// For update count `t`, the [`LinearSchedule`] warmup runs from `η₀` to `ηₚ` over `W` steps. The remaining `D =
/// decay_steps − W` steps use the factor `f(t)` of [`CosineDecaySchedule`] with exponent `p`.
///
/// ```text
/// f(t) = (½ · (1 + cos(π · min(t − W, D) / D)))ᵖ
/// η(t) = η₀ + (ηₚ − η₀) · t / W           if t < W
/// η(t) = ηₚ · f(t) + ηₑ · (1 − f(t))      if t ≥ W
/// ```
///
/// The end value `ηₑ` defaults to zero. [`Self::with_end_value`] sets it directly, so even a zero peak can lead to a
/// nonzero end value. [`Self::with_exponent`] changes the default exponent of `1`.
///
/// # References
///
///   - Goyal et al. (2017). [Accurate, Large Minibatch SGD: Training ImageNet in 1
///     Hour](https://arxiv.org/abs/1706.02677).
///   - Loshchilov and Hutter (2017). [SGDR: Stochastic Gradient Descent with Warm
///     Restarts](https://arxiv.org/abs/1608.03983).
#[derive(Clone, Debug, PartialEq)]
pub struct WarmupCosineDecaySchedule {
    /// Starting value when the warmup has at least one step.
    initial_value: f64,

    /// Value shared by the end of the warmup and the start of the decay.
    peak_value: f64,

    /// Number of steps from the initial value to the peak.
    warmup_steps: usize,

    /// Total duration, including the warmup and at least one decay step.
    decay_steps: usize,

    /// Value held once the decay ends.
    end_value: f64,

    /// Power applied to the cosine factor during decay.
    exponent: f64,
}

impl WarmupCosineDecaySchedule {
    /// Warms up to `peak_value` and decays to zero with exponent `1`. Use [`Self::with_end_value`] to choose another
    /// endpoint.
    ///
    /// # Parameters
    ///
    ///   - `initial_value`: Starting value. A zero-length warmup skips this value.
    ///   - `peak_value`: Value at count `warmup_steps`.
    ///   - `warmup_steps`: Number of linear steps. Use `0` to start at the peak.
    ///   - `decay_steps`: Total duration, including the warmup.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if either value fails to stay finite in `f32` or
    /// `decay_steps` is less than or equal to `warmup_steps`.
    pub fn new(
        initial_value: f64,
        peak_value: f64,
        warmup_steps: usize,
        decay_steps: usize,
    ) -> Result<Self, OptimizerError> {
        validate_finite_f32("initial_value", initial_value)?;
        validate_finite_f32("peak_value", peak_value)?;
        if decay_steps <= warmup_steps {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "`decay_steps` must be greater than `warmup_steps` but got `{decay_steps}` and `{warmup_steps}`",
                ),
            });
        }
        Ok(Self { initial_value, peak_value, warmup_steps, decay_steps, end_value: 0.0, exponent: 1.0 })
    }

    /// Sets the value to hold from count `decay_steps` onward. The default is zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `end_value` fails to stay finite in `f32`.
    pub fn with_end_value(mut self, end_value: f64) -> Result<Self, OptimizerError> {
        validate_finite_f32("end_value", end_value)?;
        self.end_value = end_value;
        Ok(self)
    }

    /// Sets the exponent of the cosine factor, as in [`CosineDecaySchedule::with_exponent`]. The linear warmup stays
    /// unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless `exponent` stays finite and positive in `f32`.
    pub fn with_exponent(mut self, exponent: f64) -> Result<Self, OptimizerError> {
        validate_positive_f32("exponent", exponent)?;
        self.exponent = exponent;
        Ok(self)
    }

    /// Returns the configured starting value, which the schedule skips when the warmup has zero steps.
    #[inline]
    pub fn initial_value(&self) -> f64 {
        self.initial_value
    }

    /// Returns the value at the start of the cosine decay.
    #[inline]
    pub fn peak_value(&self) -> f64 {
        self.peak_value
    }

    /// Returns the number of steps in the linear warmup.
    #[inline]
    pub fn warmup_steps(&self) -> usize {
        self.warmup_steps
    }

    /// Returns the total duration, including the warmup.
    #[inline]
    pub fn decay_steps(&self) -> usize {
        self.decay_steps
    }

    /// Returns the value held once the decay ends.
    #[inline]
    pub fn end_value(&self) -> f64 {
        self.end_value
    }

    /// Returns the power applied to the cosine factor during decay.
    #[inline]
    pub fn exponent(&self) -> f64 {
        self.exponent
    }
}

impl Schedule for WarmupCosineDecaySchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        if self.warmup_steps == 0 {
            return cosine_decay(count, self.decay_steps, self.exponent, self.peak_value, self.end_value);
        }

        let warmup = LinearSchedule {
            initial_value: self.initial_value,
            end_value: self.peak_value,
            transition_steps: self.warmup_steps,
            transition_begin: 0,
        };

        let elapsed = elapsed_steps(count, self.warmup_steps)?;
        let decay = cosine_decay(
            &elapsed,
            self.decay_steps - self.warmup_steps,
            self.exponent,
            self.peak_value,
            self.end_value,
        )?;

        let after_warmup = reached_boundary(count, self.warmup_steps)?;
        Ok(after_warmup.select(&decay, &warmup.value(count)?)?)
    }
}

/// A [`Schedule`] that raises the fraction of the transition remaining to a power `p`. A power of `1` gives
/// [`LinearSchedule`]. With `p = 2`, only a quarter of the distance to the end value remains halfway through the
/// transition.
///
/// The schedule holds the initial value `η₀` through count `b`. It reaches the end value `ηₑ` at count `b + T` and
/// stays there. For update count `t`, `τ` counts elapsed steps in the transition and `f(t)` weights the initial value.
/// The default start is `b = 0`. Set [`Self::with_transition_begin`] to delay it.
///
/// ```text
/// τ    = clip(t − b, 0, T)
/// f(t) = (1 − τ / T)ᵖ
/// η(t) = η₀ · f(t) + ηₑ · (1 − f(t))
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct PolynomialSchedule {
    /// Value through `transition_begin`, inclusive.
    initial_value: f64,

    /// Value at `transition_begin + transition_steps` and later counts.
    end_value: f64,

    /// Power applied to the fraction of the transition remaining.
    power: f64,

    /// Positive number of steps between the two endpoints.
    transition_steps: usize,

    /// Count at which interpolation starts.
    transition_begin: usize,
}

impl PolynomialSchedule {
    /// Creates a polynomial transition starting at count `0`. Use [`Self::with_transition_begin`] to delay it.
    ///
    /// # Parameters
    ///
    ///   - `initial_value`: Value at the start of the transition.
    ///   - `end_value`: Value held once the transition ends.
    ///   - `power`: Exponent applied to the fraction remaining. Larger powers move the value toward the endpoint
    ///     sooner.
    ///   - `transition_steps`: Number of steps between the two endpoints.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if either endpoint fails to stay finite in `f32`, `power`
    /// fails to stay positive and finite in `f32`, or `transition_steps` is zero.
    pub fn new(
        initial_value: f64,
        end_value: f64,
        power: f64,
        transition_steps: usize,
    ) -> Result<Self, OptimizerError> {
        validate_finite_f32("initial_value", initial_value)?;
        validate_finite_f32("end_value", end_value)?;
        validate_positive_f32("power", power)?;
        validate_positive_steps("transition_steps", transition_steps)?;
        Ok(Self { initial_value, end_value, power, transition_steps, transition_begin: 0 })
    }

    /// Delays the transition until count `transition_begin`. The value at that count is still the initial value.
    #[inline]
    pub fn with_transition_begin(mut self, transition_begin: usize) -> Self {
        self.transition_begin = transition_begin;
        self
    }

    /// Returns the value held through the start of the transition.
    #[inline]
    pub fn initial_value(&self) -> f64 {
        self.initial_value
    }

    /// Returns the value held once the transition ends.
    #[inline]
    pub fn end_value(&self) -> f64 {
        self.end_value
    }

    /// Returns the power applied to the fraction of the transition remaining.
    #[inline]
    pub fn power(&self) -> f64 {
        self.power
    }

    /// Returns the duration of the transition, excluding the initial delay.
    #[inline]
    pub fn transition_steps(&self) -> usize {
        self.transition_steps
    }

    /// Returns the count at which the transition starts, or `0` if no delay was set.
    #[inline]
    pub fn transition_begin(&self) -> usize {
        self.transition_begin
    }
}

impl Schedule for PolynomialSchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        let elapsed = elapsed_steps(count, self.transition_begin)?;
        let progress = transition_fraction(&elapsed, self.transition_steps)?;
        if self.power == 1.0 {
            return weighted_sum(&progress, self.end_value, self.initial_value);
        }

        let remaining = Sub::sub(&progress.fill_like(1f32)?, &progress)?.pow(&progress.fill_like(self.power)?)?;
        weighted_sum(&remaining, self.initial_value, self.end_value)
    }
}

/// A [`Schedule`] that multiplies the initial value `η₀` by a factor `r` every `T` steps. For example, `r = 0.5` halves
/// the rate each interval. A factor above `1` increases the magnitude.
///
/// By default the schedule starts at count `b = 0`, changes continuously and has no bound.
/// [`Self::with_transition_begin`] sets `b`. The formula uses the update count `t` to compute the unbounded value
/// directly.
///
/// ```text
/// η(t) = η₀                     if t ≤ b
/// η(t) = η₀ · r^((t − b) / T)   if t > b
/// ```
///
/// With [`Self::with_staircase`] enabled, the exponent rounds down to `⌊(t − b) / T⌋` after the delay. The first change
/// then occurs at count `b + T`.
///
/// [`Self::with_end_value`] applies a bound `ηₑ` even during the delay. The result is `max(η(t), ηₑ)` for `r < 1` and
/// `min(η(t), ηₑ)` otherwise.
///
/// The power and product use scalar `f64` arithmetic before conversion to the `f32` result.
#[derive(Clone, Debug, PartialEq)]
pub struct ExponentialDecaySchedule {
    /// Starting value before applying any bound.
    initial_value: f64,

    /// Positive number of steps per multiplication by the decay rate.
    transition_steps: usize,

    /// Positive multiplier per transition interval.
    decay_rate: f64,

    /// Count at which the exponential starts.
    transition_begin: usize,

    /// Whether to use only complete intervals in the exponent.
    staircase: bool,

    /// Optional lower bound for rates below `1` or upper bound for rates of `1` and above.
    end_value: Option<f64>,
}

impl ExponentialDecaySchedule {
    /// Starts a continuous exponential at count `0` with no bound.
    ///
    /// # Parameters
    ///
    ///   - `initial_value`: Value at count `0`.
    ///   - `transition_steps`: Number of steps in one interval.
    ///   - `decay_rate`: Multiplier per interval. Rates below `1` shrink the magnitude and rates above `1` increase it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `initial_value` fails to stay finite in `f32`,
    /// `transition_steps` is zero or `decay_rate` fails to stay positive and finite in `f32`.
    pub fn new(initial_value: f64, transition_steps: usize, decay_rate: f64) -> Result<Self, OptimizerError> {
        Self::from_initial_value("initial_value", initial_value, transition_steps, decay_rate)
    }

    fn from_initial_value(
        name: &str,
        initial_value: f64,
        transition_steps: usize,
        decay_rate: f64,
    ) -> Result<Self, OptimizerError> {
        validate_finite_f32(name, initial_value)?;
        validate_positive_f32("decay_rate", decay_rate)?;
        validate_positive_steps("transition_steps", transition_steps)?;
        Ok(Self { initial_value, transition_steps, decay_rate, transition_begin: 0, staircase: false, end_value: None })
    }

    /// Starts counting elapsed steps at `transition_begin`. The exponent stays zero through that count.
    #[inline]
    pub fn with_transition_begin(mut self, transition_begin: usize) -> Self {
        self.transition_begin = transition_begin;
        self
    }

    /// Uses only complete intervals when `staircase` is `true`. The default `false` allows fractional exponents.
    #[inline]
    pub fn with_staircase(mut self, staircase: bool) -> Self {
        self.staircase = staircase;
        self
    }

    /// Bounds the result at every count. For a decay rate below `1`, `end_value` is a lower bound. For rates of `1` or
    /// more it is an upper bound.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `end_value` fails to stay finite in `f32`.
    pub fn with_end_value(mut self, end_value: f64) -> Result<Self, OptimizerError> {
        validate_finite_f32("end_value", end_value)?;
        self.end_value = Some(end_value);
        Ok(self)
    }

    /// Returns the configured starting value before applying any bound.
    #[inline]
    pub fn initial_value(&self) -> f64 {
        self.initial_value
    }

    /// Returns the number of steps per multiplication by the decay rate.
    #[inline]
    pub fn transition_steps(&self) -> usize {
        self.transition_steps
    }

    /// Returns the multiplier for each interval of [`Self::transition_steps`] steps.
    #[inline]
    pub fn decay_rate(&self) -> f64 {
        self.decay_rate
    }

    /// Returns the count from which the schedule measures elapsed steps.
    #[inline]
    pub fn transition_begin(&self) -> usize {
        self.transition_begin
    }

    /// Returns whether only complete intervals contribute to the exponent.
    #[inline]
    pub fn staircase(&self) -> bool {
        self.staircase
    }

    /// Returns the bound on the result, or [`None`] for an unbounded exponential.
    #[inline]
    pub fn end_value(&self) -> Option<f64> {
        self.end_value
    }
}

impl Schedule for ExponentialDecaySchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        let value = if self.initial_value == 0.0 || self.decay_rate == 1.0 {
            convert_to(count, DataType::F32)?.fill_like(self.initial_value)?
        } else {
            let elapsed = elapsed_steps(count, self.transition_begin)?;
            let exponent = step_intervals(&elapsed, self.transition_steps, self.staircase)?;

            // Split the power so neither factor can overflow or underflow before multiplication by a nonzero initial
            // value when the final result fits in `f32`, even if the initial value is subnormal in `f64`.
            let half = Mul::mul(&exponent, &exponent.fill_like(0.5f64)?)?;
            let factor = exponent.fill_like(self.decay_rate)?.pow(&half)?;
            let scaled = Mul::mul(&exponent.fill_like(self.initial_value)?, &factor)?;
            convert_to(&Mul::mul(&scaled, &factor)?, DataType::F32)?
        };

        match self.end_value {
            None => Ok(value),
            Some(end_value) if self.decay_rate < 1.0 => Ok(value.maximum(&value.fill_like(end_value)?)?),
            Some(end_value) => Ok(value.minimum(&value.fill_like(end_value)?)?),
        }
    }
}

/// A [`Schedule`] that changes in jumps at the specified update counts. Start with `η₀`. At each boundary `bᵢ`,
/// multiply the previous value by `sᵢ`. The product at count `t` includes a boundary at `t` itself.
/// Scales accumulate in `f64` before the result is converted to `f32`.
///
/// ```text
/// η(t) = η₀ · ∏ { sᵢ : bᵢ ≤ t }
/// ```
///
/// For example, starting at `1` with scales `0.5` at count `2` and `0.1` at count `4` gives `0.5` at count `2` and
/// `0.05` at count `4`. Use [`PiecewiseInterpolateSchedule`] to move gradually between the same values.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseConstantSchedule {
    /// Starting value before any boundary takes effect.
    initial_value: f64,

    /// Finite, nonnegative multipliers keyed by the first count at which each applies.
    boundaries_and_scales: BTreeMap<usize, f64>,
}

impl PiecewiseConstantSchedule {
    /// Multiplies `initial_value` by the scales in `boundaries_and_scales` in ascending count order. An empty map keeps
    /// the value constant. A boundary at count `0` scales the first update.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if any scale is negative or nonfinite, or if the
    /// starting value or any scaled endpoint fails to stay finite in `f32`.
    pub fn new(initial_value: f64, boundaries_and_scales: BTreeMap<usize, f64>) -> Result<Self, OptimizerError> {
        validate_finite_f32("initial_value", initial_value)?;
        validate_scales(initial_value, &boundaries_and_scales)?;
        Ok(Self { initial_value, boundaries_and_scales })
    }

    /// Returns the starting value before applying any scale at count `0`.
    #[inline]
    pub fn initial_value(&self) -> f64 {
        self.initial_value
    }

    /// Returns the multipliers keyed by update count.
    #[inline]
    pub fn boundaries_and_scales(&self) -> &BTreeMap<usize, f64> {
        &self.boundaries_and_scales
    }
}

impl Schedule for PiecewiseConstantSchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        let step = convert_to(count, DataType::F32)?;
        let mut value = step.fill_like(self.initial_value)?;
        for (boundary, endpoint) in scaled_endpoints(self.initial_value, &self.boundaries_and_scales) {
            value = reached_boundary(count, boundary)?.select(&step.fill_like(endpoint)?, &value)?;
        }
        Ok(value)
    }
}

/// How [`PiecewiseInterpolateSchedule`] moves from `start` to `end` as the elapsed fraction `f` goes from `0` to `1`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Interpolation {
    /// Changes at a constant rate, giving `start + (end − start) · f`.
    Linear,

    /// Follows half a cosine period with zero slope at both ends, giving `end + (start − end) · (cos(π · f) + 1) / 2`.
    Cosine,
}

/// A [`Schedule`] that interpolates between the values a [`PiecewiseConstantSchedule`] reaches at its boundaries.
/// Starting at `1` with multipliers `0.5` at count `2` and `0.1` at count `4`, the second interval runs from `0.5` to
/// `0.05`. Interpolation uses those accumulated values.
///
/// Let `v₀ = η₀` be the initial value and `0 = b₀ ≤ b₁ < … < bₙ` the boundaries. The schedule computes each endpoint
/// `vᵢ = vᵢ₋₁ · sᵢ` using the scale `sᵢ` at boundary `bᵢ`. Scales accumulate in `f64` before the endpoints are
/// converted to `f32`. At update count `t`, `fᵢ(t)` measures the fraction of the current interval elapsed.
///
/// ```text
/// fᵢ(t) = (t − bᵢ) / max(bᵢ₊₁ − bᵢ, 1)
/// η(t)  = vᵢ + (vᵢ₊₁ − vᵢ) · fᵢ(t)                        if bᵢ ≤ t < bᵢ₊₁, with linear interpolation
/// η(t)  = vᵢ₊₁ + (vᵢ − vᵢ₊₁) · (cos(π · fᵢ(t)) + 1) / 2   if bᵢ ≤ t < bᵢ₊₁, with cosine interpolation
/// η(t)  = vₙ                                              if t ≥ bₙ
/// ```
///
/// [`Interpolation::Linear`] gives the straight segments of [`LinearOneCycleSchedule`]. [`Interpolation::Cosine`] gives
/// [`CosineOneCycleSchedule`] zero slope at each boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseInterpolateSchedule {
    /// Curve connecting consecutive boundary values.
    interpolation: Interpolation,

    /// Starting value before any scale at count `0`.
    initial_value: f64,

    /// Finite, nonnegative multipliers keyed by boundary count.
    boundaries_and_scales: BTreeMap<usize, f64>,
}

impl PiecewiseInterpolateSchedule {
    /// Interpolates between successive scaled values. An empty map keeps the value constant.
    ///
    /// # Parameters
    ///
    ///   - `interpolation`: [`Interpolation`] rule for each interval.
    ///   - `initial_value`: Starting value before any scale at count `0`.
    ///   - `boundaries_and_scales`: Multipliers keyed by update count. A boundary at count `0` scales the first value
    ///     immediately.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if any scale is negative or nonfinite, or if the
    /// starting value or any scaled endpoint fails to stay finite in `f32`.
    pub fn new(
        interpolation: Interpolation,
        initial_value: f64,
        boundaries_and_scales: BTreeMap<usize, f64>,
    ) -> Result<Self, OptimizerError> {
        validate_finite_f32("initial_value", initial_value)?;
        validate_scales(initial_value, &boundaries_and_scales)?;
        Ok(Self { interpolation, initial_value, boundaries_and_scales })
    }

    /// Returns the [`Interpolation`] rule used between consecutive boundary values.
    #[inline]
    pub fn interpolation(&self) -> Interpolation {
        self.interpolation
    }

    /// Returns the starting value before applying any scale at count `0`.
    #[inline]
    pub fn initial_value(&self) -> f64 {
        self.initial_value
    }

    /// Returns the multipliers keyed by boundary count.
    #[inline]
    pub fn boundaries_and_scales(&self) -> &BTreeMap<usize, f64> {
        &self.boundaries_and_scales
    }
}

impl Schedule for PiecewiseInterpolateSchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        interpolate(
            count,
            self.interpolation,
            self.initial_value,
            scaled_endpoints(self.initial_value, &self.boundaries_and_scales),
        )
    }
}

/// A three-phase [`Schedule`] based on the one-cycle policy of [Smith and Topin
/// (2017)](https://arxiv.org/abs/1708.07120). The value rises linearly to the peak, returns to its starting value and
/// falls to the final value. It stays there after the cycle.
///
/// For a cycle of `T` steps with peak `ηₚ`, the fraction `s` locates the peak and `f` locates the return to the
/// starting value. Divide the peak by `d` to get the starting value and divide that by `D` to get the final value.
///
/// ```text
/// η(0)       = ηₚ / d
/// η(⌊s · T⌋) = ηₚ
/// η(⌊f · T⌋) = ηₚ / d
/// η(T)       = ηₚ / (d · D)
/// ```
///
/// The defaults are `s = 0.3`, `f = 0.85`, `d = 25` and `D = 1e4`. For a ten-step cycle, the peak falls at count `3`
/// and the final descent begins at count `8`. Every phase must last at least one step. Use
/// [`Self::with_start_fraction`] or [`Self::with_final_fraction`] to move one boundary, or [`Self::with_fractions`] to
/// move both together.
///
/// [`Self::with_division_factor`] changes `d` and [`Self::with_final_division_factor`] changes `D`. The schedule uses
/// the same linear interpolation as [`PiecewiseInterpolateSchedule`] between its computed endpoints.
///
/// # References
///
///   - Smith and Topin (2017). [Super-Convergence: Very Fast Training of Neural Networks Using Large Learning
///     Rates](https://arxiv.org/abs/1708.07120).
#[derive(Clone, Debug, PartialEq)]
pub struct LinearOneCycleSchedule {
    /// Duration of the entire cycle in steps.
    transition_steps: usize,

    /// Target value at the end of the rising phase.
    peak_value: f64,

    /// Fraction of the full cycle at which the peak occurs.
    start_fraction: f64,

    /// Fraction of the full cycle at which the value returns to its starting level.
    final_fraction: f64,

    /// Positive, finite divisor that converts the peak to the starting value.
    division_factor: f64,

    /// Positive, finite divisor that converts the starting value to the final value.
    final_division_factor: f64,
}

impl LinearOneCycleSchedule {
    /// Runs one linear cycle over `transition_steps` steps. The default boundaries are at 30% and 85% of the cycle,
    /// rounded down. The cycle starts at `peak_value / 25` and ends at one ten-thousandth of that starting value.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `peak_value` fails to stay finite in `f32`
    /// or `transition_steps` is below `4`, which leaves the default rising phase empty.
    pub fn new(transition_steps: usize, peak_value: f64) -> Result<Self, OptimizerError> {
        validate_positive_steps("transition_steps", transition_steps)?;
        validate_finite_f32("peak_value", peak_value)?;
        Self {
            transition_steps,
            peak_value,
            start_fraction: 0.3,
            final_fraction: 0.85,
            division_factor: 25.0,
            final_division_factor: 1e4,
        }
        .validate_phases()
    }

    /// Moves the peak to `start_fraction` of the full cycle, rounded down to a whole step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless the peak count falls strictly between zero and the start
    /// of the final descent.
    pub fn with_start_fraction(mut self, start_fraction: f64) -> Result<Self, OptimizerError> {
        self.start_fraction = start_fraction;
        self.validate_phases()
    }

    /// Moves the start of the final descent to `final_fraction` of the full cycle, rounded down to a whole step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless the new count falls strictly between the peak and the
    /// end of the cycle.
    pub fn with_final_fraction(mut self, final_fraction: f64) -> Result<Self, OptimizerError> {
        self.final_fraction = final_fraction;
        self.validate_phases()
    }

    /// Sets the peak and the start of the final descent together. Use this to move a boundary past the old position of
    /// the other boundary. For example, `with_fractions(0.1, 0.2)` on a ten-step cycle places both boundaries before
    /// the default peak at count `3`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless both fractions give distinct, increasing counts strictly
    /// inside the cycle after rounding down.
    pub fn with_fractions(mut self, start_fraction: f64, final_fraction: f64) -> Result<Self, OptimizerError> {
        self.start_fraction = start_fraction;
        self.final_fraction = final_fraction;
        self.validate_phases()
    }

    /// Sets the starting value to the peak divided by `division_factor`. This also changes the final value. The default
    /// divisor is `25`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless `division_factor` is positive and finite and
    /// the resulting start and end values stay finite in `f32`.
    pub fn with_division_factor(mut self, division_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("division_factor", division_factor)?;
        validate_cycle_values(self.peak_value, division_factor, self.final_division_factor)?;
        self.division_factor = division_factor;
        Ok(self)
    }

    /// Sets the final value to the starting value divided by `final_division_factor`. The default divisor is `1e4`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless `final_division_factor` is positive and
    /// finite and the resulting end value stays finite in `f32`.
    pub fn with_final_division_factor(mut self, final_division_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("final_division_factor", final_division_factor)?;
        validate_cycle_values(self.peak_value, self.division_factor, final_division_factor)?;
        self.final_division_factor = final_division_factor;
        Ok(self)
    }

    /// Returns the duration of the full cycle in steps.
    #[inline]
    pub fn transition_steps(&self) -> usize {
        self.transition_steps
    }

    /// Returns the configured peak at the end of the rising phase.
    #[inline]
    pub fn peak_value(&self) -> f64 {
        self.peak_value
    }

    /// Returns the fraction of the full cycle at which the peak occurs.
    #[inline]
    pub fn start_fraction(&self) -> f64 {
        self.start_fraction
    }

    /// Returns the fraction of the full cycle at which the final descent begins.
    #[inline]
    pub fn final_fraction(&self) -> f64 {
        self.final_fraction
    }

    /// Returns the divisor used to compute the starting value from the peak.
    #[inline]
    pub fn division_factor(&self) -> f64 {
        self.division_factor
    }

    /// Returns the divisor used to compute the final value from the starting value.
    #[inline]
    pub fn final_division_factor(&self) -> f64 {
        self.final_division_factor
    }

    /// Checks that rounding both boundaries to whole steps leaves three nonempty phases.
    fn validate_phases(self) -> Result<Self, OptimizerError> {
        let steps = self.transition_steps;
        let start = phase_step("start_fraction", self.start_fraction, steps)?;
        let final_descent = phase_step("final_fraction", self.final_fraction, steps)?;
        if start == 0 || final_descent <= start || final_descent >= steps {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "`start_fraction` ({}) and `final_fraction` ({}) must give increasing steps within `(0, {steps})` \
                     but gave `{start}` and `{final_descent}`",
                    self.start_fraction, self.final_fraction,
                ),
            });
        }
        Ok(self)
    }
}

impl Schedule for LinearOneCycleSchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        let steps = self.transition_steps as f64;
        let initial_value = self.peak_value / self.division_factor;
        interpolate(
            count,
            Interpolation::Linear,
            initial_value,
            [
                ((self.start_fraction * steps) as usize, self.peak_value),
                ((self.final_fraction * steps) as usize, initial_value),
                (self.transition_steps, initial_value / self.final_division_factor),
            ],
        )
    }
}

/// A two-phase [`Schedule`] based on the one-cycle policy of [Smith and Topin
/// (2017)](https://arxiv.org/abs/1708.07120). It follows half a cosine period up to a peak and another half period down
/// to the final value, which it then holds.
///
/// For a cycle of `T` steps, the peak `ηₚ` occurs at fraction `s` of the cycle, rounded down to a whole step. Divide
/// the peak by `d` to get the starting value and divide that by `D` to get the final value.
///
/// ```text
/// η(0)       = ηₚ / d
/// η(⌊s · T⌋) = ηₚ
/// η(T)       = ηₚ / (d · D)
/// ```
///
/// For a phase from `t₀` to `t₁`, the elapsed fraction at count `t` is `φ = (t − t₀) / (t₁ − t₀)` and the value is
/// `η(t₁) + (η(t₀) − η(t₁)) · (cos(π · φ) + 1) / 2`. This uses the same cosine interpolation as
/// [`PiecewiseInterpolateSchedule`] between its computed endpoints.
///
/// [`Self::with_start_fraction`] changes the default `s = 0.3`. Both phases must span at least one step.
/// [`Self::with_division_factor`] and [`Self::with_final_division_factor`] change the defaults `d = 25` and `D = 1e4`.
///
/// # References
///
///   - Smith and Topin (2017). [Super-Convergence: Very Fast Training of Neural Networks Using Large Learning
///     Rates](https://arxiv.org/abs/1708.07120).
#[derive(Clone, Debug, PartialEq)]
pub struct CosineOneCycleSchedule {
    /// Duration of the entire cycle in steps.
    transition_steps: usize,

    /// Target value at the end of the rising phase.
    peak_value: f64,

    /// Fraction of the full cycle at which the peak occurs.
    start_fraction: f64,

    /// Positive, finite divisor that converts the peak to the starting value.
    division_factor: f64,

    /// Positive, finite divisor that converts the starting value to the final value.
    final_division_factor: f64,
}

impl CosineOneCycleSchedule {
    /// Runs one cosine cycle over `transition_steps` steps. The peak falls at 30% of the cycle, rounded down. The cycle
    /// starts at `peak_value / 25` and ends at one ten-thousandth of that starting value.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `peak_value` fails to stay finite in `f32`
    /// or `transition_steps` is below `4`, which leaves the default rising phase empty.
    pub fn new(transition_steps: usize, peak_value: f64) -> Result<Self, OptimizerError> {
        validate_positive_steps("transition_steps", transition_steps)?;
        validate_finite_f32("peak_value", peak_value)?;
        let start_fraction = 0.3;
        validate_peak_step(start_fraction, transition_steps)?;
        Ok(Self { transition_steps, peak_value, start_fraction, division_factor: 25.0, final_division_factor: 1e4 })
    }

    /// Moves the peak to `start_fraction` of the full cycle, rounded down to a whole step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless the peak count falls strictly inside the cycle after
    /// rounding down.
    pub fn with_start_fraction(mut self, start_fraction: f64) -> Result<Self, OptimizerError> {
        validate_peak_step(start_fraction, self.transition_steps)?;
        self.start_fraction = start_fraction;
        Ok(self)
    }

    /// Sets the starting value to the peak divided by `division_factor`. This also changes the final value. The default
    /// divisor is `25`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless `division_factor` is positive and finite and
    /// the resulting start and end values stay finite in `f32`.
    pub fn with_division_factor(mut self, division_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("division_factor", division_factor)?;
        validate_cycle_values(self.peak_value, division_factor, self.final_division_factor)?;
        self.division_factor = division_factor;
        Ok(self)
    }

    /// Sets the final value to the starting value divided by `final_division_factor`. The default divisor is `1e4`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless `final_division_factor` is positive and
    /// finite and the resulting end value stays finite in `f32`.
    pub fn with_final_division_factor(mut self, final_division_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("final_division_factor", final_division_factor)?;
        validate_cycle_values(self.peak_value, self.division_factor, final_division_factor)?;
        self.final_division_factor = final_division_factor;
        Ok(self)
    }

    /// Returns the duration of the full cycle in steps.
    #[inline]
    pub fn transition_steps(&self) -> usize {
        self.transition_steps
    }

    /// Returns the configured peak at the end of the rising phase.
    #[inline]
    pub fn peak_value(&self) -> f64 {
        self.peak_value
    }

    /// Returns the fraction of the full cycle at which the peak occurs.
    #[inline]
    pub fn start_fraction(&self) -> f64 {
        self.start_fraction
    }

    /// Returns the divisor used to compute the starting value from the peak.
    #[inline]
    pub fn division_factor(&self) -> f64 {
        self.division_factor
    }

    /// Returns the divisor used to compute the final value from the starting value.
    #[inline]
    pub fn final_division_factor(&self) -> f64 {
        self.final_division_factor
    }
}

impl Schedule for CosineOneCycleSchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        let initial_value = self.peak_value / self.division_factor;
        interpolate(
            count,
            Interpolation::Cosine,
            initial_value,
            [
                ((self.start_fraction * self.transition_steps as f64) as usize, self.peak_value),
                (self.transition_steps, initial_value / self.final_division_factor),
            ],
        )
    }
}

/// A [`Schedule`] that warms up linearly to a peak and then multiplies the value by a fixed factor at regular
/// intervals. The linear warmup follows [Goyal et al. (2017)](https://arxiv.org/abs/1706.02677).
///
/// The schedule uses [`JoinedSchedule`] to switch from [`LinearSchedule`] to [`ExponentialDecaySchedule`] at count `W`.
/// The exponential starts with its own count of zero, so [`Self::with_transition_begin`] adds a delay `b` after the
/// warmup. For example, with `W = 2` and `b = 1`, counts `2` and `3` both use the peak. With `T = 2` and a decay rate
/// of `0.5`, the rate starts falling at count `4` and reaches half the peak at count `5`.
///
/// For update count `t`, the initial value `η₀` reaches the peak `ηₚ` over `W` steps. Each subsequent interval of `T`
/// steps after the delay multiplies the value by `r`.
///
/// ```text
/// η(t) = η₀ + (ηₚ − η₀) · t / W     if t < W
/// η(t) = ηₚ                         if W ≤ t ≤ W + b
/// η(t) = ηₚ · r^((t − W − b) / T)   if t > W + b
/// ```
///
/// The defaults are `b = 0`, continuous decay and no bound. [`Self::with_staircase`] rounds the exponent down to a
/// whole number. [`Self::with_end_value`] bounds only the exponential part, including the delay.
///
/// # References
///
///   - Goyal et al. (2017). [Accurate, Large Minibatch SGD: Training ImageNet in 1
///     Hour](https://arxiv.org/abs/1706.02677).
#[derive(Clone, Debug, PartialEq)]
pub struct WarmupExponentialDecaySchedule {
    /// Starting value when the warmup has at least one step.
    initial_value: f64,

    /// Number of steps from the initial value to the peak.
    warmup_steps: usize,

    /// Exponential schedule starting at the peak when the warmup ends.
    decay: ExponentialDecaySchedule,
}

impl WarmupExponentialDecaySchedule {
    /// Starts the exponential at the end of the warmup with no delay, no bound and a continuous exponent.
    ///
    /// # Parameters
    ///
    ///   - `initial_value`: Starting value. A zero-length warmup skips this value.
    ///   - `peak_value`: Starting value of the exponential.
    ///   - `warmup_steps`: Number of linear steps. Use `0` to start at the peak.
    ///   - `transition_steps`: Number of steps per exponential interval, excluding the warmup.
    ///   - `decay_rate`: Multiplier per interval.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `initial_value` or `peak_value` fails to stay finite
    /// in `f32`, `transition_steps` is zero or `decay_rate` fails to stay positive and finite in `f32`. See
    /// [`ExponentialDecaySchedule::new`].
    pub fn new(
        initial_value: f64,
        peak_value: f64,
        warmup_steps: usize,
        transition_steps: usize,
        decay_rate: f64,
    ) -> Result<Self, OptimizerError> {
        validate_finite_f32("initial_value", initial_value)?;
        let decay =
            ExponentialDecaySchedule::from_initial_value("peak_value", peak_value, transition_steps, decay_rate)?;
        Ok(Self { initial_value, warmup_steps, decay })
    }

    /// Delays the exponential by `transition_begin` steps after warmup. Its exponent stays zero through count
    /// `warmup_steps + transition_begin`.
    #[inline]
    pub fn with_transition_begin(mut self, transition_begin: usize) -> Self {
        self.decay = self.decay.with_transition_begin(transition_begin);
        self
    }

    /// Uses only complete exponential intervals when `staircase` is `true`. The warmup stays linear.
    #[inline]
    pub fn with_staircase(mut self, staircase: bool) -> Self {
        self.decay = self.decay.with_staircase(staircase);
        self
    }

    /// Applies [`ExponentialDecaySchedule::with_end_value`] from the end of the warmup onward. The bound is a minimum
    /// for decay rates below `1` and a maximum otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `end_value` fails to stay finite in `f32`.
    pub fn with_end_value(mut self, end_value: f64) -> Result<Self, OptimizerError> {
        self.decay = self.decay.with_end_value(end_value)?;
        Ok(self)
    }

    /// Returns the configured starting value, which the schedule skips when the warmup has zero steps.
    #[inline]
    pub fn initial_value(&self) -> f64 {
        self.initial_value
    }

    /// Returns the number of steps in the linear warmup.
    #[inline]
    pub fn warmup_steps(&self) -> usize {
        self.warmup_steps
    }

    /// Returns the [`ExponentialDecaySchedule`] that starts at the peak with local count `0`.
    #[inline]
    pub fn decay(&self) -> &ExponentialDecaySchedule {
        &self.decay
    }
}

impl Schedule for WarmupExponentialDecaySchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        if self.warmup_steps == 0 {
            return self.decay.value(count);
        }

        let warmup = LinearSchedule {
            initial_value: self.initial_value,
            end_value: self.decay.initial_value,
            transition_steps: self.warmup_steps,
            transition_begin: 0,
        };
        JoinedSchedule::new(warmup, self.warmup_steps, &self.decay).value(count)
    }
}

/// A [`Schedule`] that restarts cosine annealing at the end of each cycle, following [Loshchilov and Hutter
/// (2017)](https://arxiv.org/abs/1608.03983). Supply one [`WarmupCosineDecaySchedule`] per cycle. Each can have its own
/// warmup, peak, duration and end value.
///
/// In a sequence of `n` cycles, cycle `Sⱼ` lasts `Dⱼ` steps, including its warmup. Its starting count `Bⱼ` is the sum
/// of all earlier durations, with `B₀ = 0`. At global count `t`, that cycle uses local count `t − Bⱼ`.
///
/// ```text
/// Bⱼ   = D₀ + … + Dⱼ₋₁
/// η(t) = Sⱼ(t − Bⱼ)       if Bⱼ ≤ t < Bⱼ₊₁ and j < n − 1
/// η(t) = Sₙ₋₁(t − Bₙ₋₁)   if t ≥ Bₙ₋₁
/// ```
///
/// As with nested [`JoinedSchedule`] values, a boundary belongs to the new cycle. For cycles lasting four and five
/// steps, the first supplies counts `0` through `3`. The second starts at count `4` with local count `0` and holds its
/// end value from count `9` onward. Only the final cycle supplies its endpoint to the optimizer.
///
/// # References
///
///   - Loshchilov and Hutter (2017). [SGDR: Stochastic Gradient Descent with Warm
///     Restarts](https://arxiv.org/abs/1608.03983).
#[derive(Clone, Debug, PartialEq)]
pub struct SgdrSchedule {
    /// Nonempty sequence of cycles in execution order.
    cycles: Vec<WarmupCosineDecaySchedule>,
}

impl SgdrSchedule {
    /// Runs `cycles` in order, restarting the local count at zero for each cycle.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `cycles` is empty or the sum of their durations exceeds
    /// `usize::MAX`.
    pub fn new(cycles: Vec<WarmupCosineDecaySchedule>) -> Result<Self, OptimizerError> {
        if cycles.is_empty() {
            return Err(OptimizerError::InvalidConfiguration {
                message: "`cycles` must contain at least one schedule".to_string(),
            });
        }

        // Check the total once so evaluation can add each duration without risking overflow.
        let mut duration = 0usize;
        for cycle in &cycles {
            duration = duration.checked_add(cycle.decay_steps).ok_or_else(|| OptimizerError::InvalidConfiguration {
                message: "the total duration of the cycles exceeds `usize::MAX`".to_string(),
            })?;
        }
        Ok(Self { cycles })
    }

    /// Returns the cycles in execution order.
    #[inline]
    pub fn cycles(&self) -> &[WarmupCosineDecaySchedule] {
        &self.cycles
    }
}

impl Schedule for SgdrSchedule {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        let mut value = self.cycles[0].value(count)?;
        let mut boundary = 0usize;
        for (previous, cycle) in self.cycles.iter().zip(&self.cycles[1..]) {
            boundary += previous.decay_steps;
            value = join(count, value, boundary, cycle)?;
        }
        Ok(value)
    }
}

/// A [`Schedule`] that switches from `A` to `B` at count `b`. The first schedule receives the global count `t`. The
/// second starts at local count `0` on the boundary.
///
/// ```text
/// η(t) = A(t)       if t < b
/// η(t) = B(t − b)   if t ≥ b
/// ```
///
/// Use [`Self::then`] to add another phase of any schedule type. For example, consider a warmup, a decay and a constant
/// rate. `JoinedSchedule::new(warmup, 100, decay).then(1000, 1e-5)` uses `warmup` for counts `0` through `99`, then
/// `decay` for counts `100` through `999`. The decay sees local counts `0` through `899`. The constant `1e-5` takes
/// effect at global count `1000`.
///
/// Both schedules run on every call so the selection can stay on the device. Before the boundary, the second schedule
/// receives count `0` and its result is discarded. Errors from either schedule still propagate.
#[derive(Clone, Debug, PartialEq)]
pub struct JoinedSchedule<A, B> {
    /// Schedule whose result is selected before the boundary.
    first: A,

    /// Global count at which the second schedule starts.
    boundary: usize,

    /// Schedule whose result is selected from the boundary onward.
    second: B,
}

impl<A: Schedule, B: Schedule> JoinedSchedule<A, B> {
    /// Uses `first` before `boundary` and starts `second` at local count `0` on the boundary. A boundary of `0` selects
    /// `second` from the first update.
    #[inline]
    pub fn new(first: A, boundary: usize, second: B) -> Self {
        Self { first, boundary, second }
    }

    /// Starts `next` at the global count `boundary`, measured from the beginning of the entire [`JoinedSchedule`]. A
    /// boundary at or before the previous one can replace the previous phase entirely.
    #[inline]
    pub fn then<N: Schedule>(self, boundary: usize, next: N) -> JoinedSchedule<Self, N> {
        JoinedSchedule::new(self, boundary, next)
    }

    /// Returns the schedule selected before the boundary.
    #[inline]
    pub fn first(&self) -> &A {
        &self.first
    }

    /// Returns the first count at which the second schedule supplies the result.
    #[inline]
    pub fn boundary(&self) -> usize {
        self.boundary
    }

    /// Returns the schedule that starts at local count `0` on the boundary.
    #[inline]
    pub fn second(&self) -> &B {
        &self.second
    }
}

impl<A: Schedule, B: Schedule> Schedule for JoinedSchedule<A, B> {
    fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        join(count, self.first.value(count)?, self.boundary, &self.second)
    }
}

/// Computes `weight · first + (1 − weight) · second`. Weight the endpoints separately because subtracting them in `f32`
/// can erase the smaller endpoint.
fn weighted_sum<P: OptimizerValue>(weight: &P, first: f64, second: f64) -> Result<P, OptimizerError> {
    let weighted = Mul::mul(&weight.fill_like(first)?, weight)?;
    if second == 0.0 {
        return Ok(weighted);
    }

    let complement = Sub::sub(&weight.fill_like(1f64)?, weight)?;
    Ok(Add::add(&weighted, &Mul::mul(&weight.fill_like(second)?, &complement)?)?)
}

/// Interpolates directly between the endpoints with a cosine raised to `exponent`. This avoids dividing by the initial
/// value, so a zero peak can still reach a nonzero end value.
fn cosine_decay<P: OptimizerValue>(
    elapsed: &P,
    decay_steps: usize,
    exponent: f64,
    initial_value: f64,
    end_value: f64,
) -> Result<P, OptimizerError> {
    let fraction = transition_fraction(elapsed, decay_steps)?;
    let angle = Mul::mul(&fraction.fill_like(PI)?, &fraction)?;
    let one = fraction.fill_like(1f32)?;
    let cosine = Mul::mul(&fraction.fill_like(0.5f32)?, &Add::add(&one, &angle.cos()?)?)?;
    let factor = if exponent == 1.0 { cosine } else { cosine.pow(&fraction.fill_like(exponent)?)? };
    weighted_sum(&factor, initial_value, end_value)
}

/// Interpolates between supplied endpoints in boundary order. The one-cycle schedules can pass fixed endpoints
/// without allocating a map or table.
fn interpolate<P: OptimizerValue>(
    count: &P,
    interpolation: Interpolation,
    initial_value: f64,
    endpoints: impl IntoIterator<Item = (usize, f64)>,
) -> Result<P, OptimizerError> {
    let step = &convert_to(count, DataType::F32)?;
    let mut begin = 0usize;
    let mut start = initial_value;
    let mut value = step.fill_like(initial_value)?;
    for (boundary, end) in endpoints {
        // A boundary at zero scales the starting value immediately and leaves no interval to interpolate.
        if boundary > begin {
            let elapsed = elapsed_steps(count, begin)?;
            let duration = boundary - begin;
            let interpolated = match interpolation {
                Interpolation::Linear => weighted_sum(&transition_fraction(&elapsed, duration)?, end, start)?,
                Interpolation::Cosine => cosine_decay(&elapsed, duration, 1.0, start, end)?,
            };
            value = reached_boundary(count, begin)?.select(&interpolated, &value)?;
        }

        begin = boundary;
        start = end;
    }

    Ok(reached_boundary(count, begin)?.select(&step.fill_like(start)?, &value)?)
}

/// Selects `next` from `boundary` onward, evaluating both schedules with nonnegative local counts.
fn join<P: OptimizerValue, Sc: Schedule>(count: &P, value: P, boundary: usize, next: &Sc) -> Result<P, OptimizerError> {
    let elapsed = elapsed_steps(count, boundary)?;
    Ok(reached_boundary(count, boundary)?.select(&next.value(&elapsed)?, &value)?)
}

/// Computes the fraction elapsed in a continuous transition, capped at both endpoints.
fn transition_fraction<P: OptimizerValue>(elapsed: &P, duration: usize) -> Result<P, OptimizerError> {
    let elapsed = convert_to(elapsed, DataType::F32)?;
    let duration = elapsed.fill_like(duration as f64)?;
    let elapsed = elapsed.maximum(&elapsed.fill_like(0f32)?)?.minimum(&duration)?;
    Ok(Div::div(&elapsed, &duration)?)
}

/// Computes the number of elapsed intervals in `f64`. For integer counts, divide before conversion to keep staircase
/// transitions at exact whole-step boundaries.
fn step_intervals<P: OptimizerValue>(elapsed: &P, duration: usize, staircase: bool) -> Result<P, OptimizerError> {
    if staircase && elapsed.r#type().data_type().is_integer() {
        let Some(duration) = step_boundary(elapsed, duration)? else {
            return Ok(convert_to(elapsed, DataType::F64)?.fill_like(0f64)?);
        };
        return Ok(convert_to(&Div::div(elapsed, &duration)?, DataType::F64)?);
    }

    let elapsed = convert_to(elapsed, DataType::F64)?;
    let intervals = Div::div(&elapsed, &elapsed.fill_like(duration as f64)?)?;
    if staircase { Ok(intervals.floor()?) } else { Ok(intervals) }
}

/// Returns whether the count has reached a boundary, including a boundary at zero.
fn reached_boundary<P: OptimizerValue>(count: &P, boundary: usize) -> Result<P, OptimizerError> {
    match step_boundary(count, boundary)? {
        Some(boundary) => Ok(count.compare(&boundary, ComparisonDirection::GreaterThanOrEqual)?),
        None => Ok(count.compare(count, ComparisonDirection::LessThan)?),
    }
}

/// Returns the nonnegative offset from a boundary. Clamp before subtraction so negative counts cannot underflow.
fn elapsed_steps<P: OptimizerValue>(count: &P, boundary: usize) -> Result<P, OptimizerError> {
    match step_boundary(count, boundary)? {
        Some(boundary) => Ok(Sub::sub(&count.maximum(&boundary)?, &boundary)?),
        None => Ok(count.fill_like(0i32)?),
    }
}

/// Represents a host boundary in the count's type, or returns `None` when an integer count cannot reach it.
fn step_boundary<P: OptimizerValue>(count: &P, boundary: usize) -> Result<Option<P>, OptimizerError> {
    let data_type = count.r#type().data_type();
    if data_type.is_integer() {
        let value_bits = data_type.bit_width() - usize::from(data_type.is_signed());
        if boundary as u128 >= 1u128 << value_bits {
            return Ok(None);
        }
        Ok(Some(count.fill_like(boundary as u64)?))
    } else {
        Ok(Some(count.fill_like(boundary as f64)?))
    }
}

/// Checks a value stored in the public `f32` result while preserving the argument name and original value.
fn validate_finite_f32(name: &str, value: f64) -> Result<(), OptimizerError> {
    validate_finite(name, value)?;
    if !(value as f32).is_finite() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be finite in `f32` but got `{value}`"),
        });
    }
    Ok(())
}

/// Rejects a base or exponent that becomes zero, negative or nonfinite at the `f32` precision used for evaluation.
fn validate_positive_f32(name: &str, value: f64) -> Result<(), OptimizerError> {
    let narrowed = value as f32;
    if !narrowed.is_finite() || narrowed <= 0.0 {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be positive and finite in `f32` but got `{value}`"),
        });
    }
    Ok(())
}

/// Rejects a zero duration before it can appear in a denominator.
fn validate_positive_steps(name: &str, steps: usize) -> Result<(), OptimizerError> {
    if steps == 0 {
        return Err(OptimizerError::InvalidConfiguration { message: format!("`{name}` must be positive but got `0`") });
    }
    Ok(())
}

/// Accumulates static multipliers before narrowing each endpoint to the result data type.
fn scaled_endpoints(
    initial_value: f64,
    boundaries_and_scales: &BTreeMap<usize, f64>,
) -> impl Iterator<Item = (usize, f64)> + '_ {
    boundaries_and_scales.iter().scan(initial_value, |value, (&boundary, &scale)| {
        *value *= scale;
        Some((boundary, *value))
    })
}

/// Checks the multipliers and the values they produce in boundary order.
fn validate_scales(initial_value: f64, boundaries_and_scales: &BTreeMap<usize, f64>) -> Result<(), OptimizerError> {
    for ((boundary, endpoint), &scale) in
        scaled_endpoints(initial_value, boundaries_and_scales).zip(boundaries_and_scales.values())
    {
        if !scale.is_finite() || scale < 0.0 {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "the scale at boundary `{boundary}` must be finite and non-negative but got `{scale}`",
                ),
            });
        }
        if !(endpoint as f32).is_finite() {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("the value at boundary `{boundary}` must be finite in `f32` but got `{endpoint}`"),
            });
        }
    }
    Ok(())
}

/// Checks the two endpoints derived from a one-cycle peak and its divisors.
fn validate_cycle_values(peak: f64, division: f64, final_division: f64) -> Result<(), OptimizerError> {
    let initial = peak / division;
    validate_finite_f32("peak_value / division_factor", initial)?;
    validate_finite_f32("peak_value / division_factor / final_division_factor", initial / final_division)
}

/// Checks the fractional input before rounding the phase boundary down to a whole step.
fn phase_step(name: &str, fraction: f64, steps: usize) -> Result<usize, OptimizerError> {
    if !(0.0..=1.0).contains(&fraction) {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be in `[0, 1]` but got `{fraction}`"),
        });
    }
    Ok((fraction * steps as f64) as usize)
}

/// Checks the two-phase cycle's peak, which must fall strictly between the start and end.
fn validate_peak_step(fraction: f64, steps: usize) -> Result<(), OptimizerError> {
    let step = phase_step("start_fraction", fraction, steps)?;
    if step == 0 || step >= steps {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!(
                "`start_fraction` (`{fraction}`) must give a step strictly within `(0, {steps})` but gave `{step}`",
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayType, ProgramError, Typed, differentiate_at, trace};

    use crate::tests::assert_parity;

    use super::*;

    /// Evaluates `schedule` at one count and checks the rank-0 `f32` result before reading its value.
    fn value_at<Sc: Schedule>(schedule: &Sc, count: i32) -> f32 {
        let value = schedule.value(&Array::scalar(count).unwrap()).unwrap();
        assert_eq!(value.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
        value.elements::<f32>().unwrap()[0]
    }

    /// Evaluates `schedule` at each requested count in order.
    fn values_at<Sc: Schedule>(schedule: &Sc, steps: impl IntoIterator<Item = i32>) -> Vec<f32> {
        steps.into_iter().map(|step| value_at(schedule, step)).collect()
    }

    #[test]
    fn test_f64_schedule_value() {
        // Optax 9ecde04b: `optax.constant_schedule(0.5)`.
        assert_eq!(values_at(&0.5f64, [0, 1, 100]), [0.5, 0.5, 0.5]);

        let count = Array::scalar(0i32).unwrap();
        assert!(matches!(
            f64::NAN.value(&count),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`constant` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_linear_schedule_new() {
        let schedule = LinearSchedule::new(1.0, 0.25, 4).unwrap();
        assert_eq!(schedule.initial_value(), 1.0);
        assert_eq!(schedule.end_value(), 0.25);
        assert_eq!(schedule.transition_steps(), 4);
        assert_eq!(schedule.transition_begin(), 0);
    }

    #[test]
    fn test_linear_schedule_new_invalid_configuration() {
        assert!(matches!(
            LinearSchedule::new(f64::NAN, 0.0, 4),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`initial_value` must be finite but got `NaN`",
        ));
        assert!(matches!(
            LinearSchedule::new(1.0, 1e40, 4),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == format!("`end_value` must be finite in `f32` but got `{}`", 1e40),
        ));
        assert!(matches!(
            LinearSchedule::new(1.0, 0.0, 0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`transition_steps` must be positive but got `0`",
        ));
    }

    #[test]
    fn test_linear_schedule_with_transition_begin() {
        let schedule = LinearSchedule::new(1.0, 0.25, 4).unwrap().with_transition_begin(2);
        assert_eq!(schedule.transition_begin(), 2);
    }

    #[test]
    fn test_linear_schedule_value() {
        // Optax 9ecde04b: `optax.linear_schedule(1.0, 0.25, 4, transition_begin=2)`.
        let schedule = LinearSchedule::new(1.0, 0.25, 4).unwrap().with_transition_begin(2);
        assert_eq!(values_at(&schedule, [0, 2, 4, 6, 8]), [1.0, 1.0, 0.625, 0.25, 0.25]);

        // Subtracting `1` from `1e-8` rounds to `-1` in `f32`. Reconstructing the start from that difference would give
        // zero.
        let warmup = LinearSchedule::new(1e-8, 1.0, 10).unwrap();
        assert_eq!(value_at(&warmup, 0), 1e-8);
    }

    #[test]
    fn test_linear_schedule_value_large_transition_begin() {
        let begin = (1 << 24) + 1;
        let schedule = LinearSchedule::new(1.0, 0.0, 2).unwrap().with_transition_begin(begin as usize);
        assert_eq!(values_at(&schedule, [begin - 1, begin, begin + 1, begin + 2]), [1.0, 1.0, 0.5, 0.0]);
    }

    #[test]
    fn test_cosine_decay_schedule_new() {
        let schedule = CosineDecaySchedule::new(2.0, 10).unwrap();
        assert_eq!(schedule.initial_value(), 2.0);
        assert_eq!(schedule.decay_steps(), 10);
        assert_eq!(schedule.alpha(), 0.0);

        assert!(matches!(
            CosineDecaySchedule::new(f64::INFINITY, 10),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`initial_value` must be finite but got `inf`",
        ));
        assert!(matches!(
            CosineDecaySchedule::new(2.0, 0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decay_steps` must be positive but got `0`",
        ));
    }

    #[test]
    fn test_cosine_decay_schedule_with_alpha() {
        assert_eq!(CosineDecaySchedule::new(2.0, 10).unwrap().with_alpha(0.25).unwrap().alpha(), 0.25);

        assert!(matches!(
            CosineDecaySchedule::new(2.0, 10).unwrap().with_alpha(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`alpha` must be finite but got `NaN`",
        ));
        assert!(matches!(
            CosineDecaySchedule::new(2.0, 10).unwrap().with_alpha(f64::from(f32::MAX)),
            Err(OptimizerError::InvalidConfiguration { message }) if message.contains("`alpha * initial_value`"),
        ));
    }

    #[test]
    fn test_cosine_decay_schedule_with_exponent() {
        let schedule = CosineDecaySchedule::new(2.0, 10).unwrap();
        assert_eq!(schedule.exponent(), 1.0);
        assert_eq!(schedule.clone().with_exponent(2.0).unwrap().exponent(), 2.0);

        assert!(matches!(
            schedule.clone().with_exponent(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`exponent` must be positive and finite in `f32` but got `0`",
        ));
        assert!(matches!(
            schedule.with_exponent(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`exponent` must be positive and finite in `f32` but got `inf`",
        ));
    }

    #[test]
    fn test_cosine_decay_schedule_value() {
        let schedule = CosineDecaySchedule::new(2.0, 10).unwrap().with_alpha(0.25).unwrap();
        assert_eq!(value_at(&schedule, 0), 2.0);
        assert!((value_at(&schedule, 5) - 1.25).abs() <= f32::EPSILON);
        assert_eq!(value_at(&schedule, 10), 0.5);
        assert_eq!(value_at(&schedule, 20), 0.5);
    }

    #[test]
    fn test_cosine_decay_schedule_value_reference_points() {
        // Optax 9ecde04b: `optax.cosine_decay_schedule(1.0, 5, alpha=0.1)`.
        const COSINE_DECAY: [f32; 8] = [1.0, 0.9140576, 0.68905765, 0.41094232, 0.18594232, 0.1, 0.1, 0.1];
        assert_parity(
            &[values_at(&CosineDecaySchedule::new(1.0, 5).unwrap().with_alpha(0.1).unwrap(), 0..8)],
            &[COSINE_DECAY],
        );

        // Optax 9ecde04b: `optax.cosine_decay_schedule(1.0, 5, alpha=0.1, exponent=2.0)`.
        const COSINE_DECAY_EXPONENT: [f32; 8] = [1.0, 0.836322, 0.4855432, 0.20742792, 0.10820676, 0.1, 0.1, 0.1];
        assert_parity(
            &[values_at(
                &CosineDecaySchedule::new(1.0, 5).unwrap().with_alpha(0.1).unwrap().with_exponent(2.0).unwrap(),
                0..8,
            )],
            &[COSINE_DECAY_EXPONENT],
        );
    }

    #[test]
    fn test_warmup_cosine_decay_schedule_new() {
        let schedule = WarmupCosineDecaySchedule::new(0.0, 1.0, 4, 14).unwrap();
        assert_eq!(schedule.initial_value(), 0.0);
        assert_eq!(schedule.peak_value(), 1.0);
        assert_eq!(schedule.warmup_steps(), 4);
        assert_eq!(schedule.decay_steps(), 14);
        assert_eq!(schedule.end_value(), 0.0);

        assert!(matches!(
            WarmupCosineDecaySchedule::new(0.0, f64::NAN, 4, 14),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`peak_value` must be finite but got `NaN`",
        ));
        assert!(matches!(
            WarmupCosineDecaySchedule::new(0.0, 1.0, 4, 4),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decay_steps` must be greater than `warmup_steps` but got `4` and `4`",
        ));
    }

    #[test]
    fn test_warmup_cosine_decay_schedule_with_end_value() {
        let schedule = WarmupCosineDecaySchedule::new(0.0, 1.0, 4, 14).unwrap().with_end_value(0.5).unwrap();
        assert_eq!(schedule.end_value(), 0.5);

        assert!(matches!(
            WarmupCosineDecaySchedule::new(0.0, 1.0, 4, 14).unwrap().with_end_value(f64::NEG_INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`end_value` must be finite but got `-inf`",
        ));
    }

    #[test]
    fn test_warmup_cosine_decay_schedule_with_exponent() {
        let schedule = WarmupCosineDecaySchedule::new(0.0, 2.0, 4, 14).unwrap().with_exponent(2.0).unwrap();
        assert_eq!(schedule.exponent(), 2.0);

        assert!(matches!(
            schedule.with_exponent(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`exponent` must be positive and finite in `f32` but got `NaN`",
        ));
    }

    #[test]
    fn test_warmup_cosine_decay_schedule_value() {
        // Four warmup steps leave ten decay steps, so the midpoint of the decay is count `9`.
        let schedule = WarmupCosineDecaySchedule::new(0.0, 2.0, 4, 14).unwrap().with_end_value(0.5).unwrap();
        assert_eq!(values_at(&schedule, [0, 1, 3, 4]), [0.0, 0.5, 1.5, 2.0]);
        assert!((value_at(&schedule, 9) - 1.25).abs() <= f32::EPSILON);
        assert_eq!(value_at(&schedule, 14), 0.5);
        assert_eq!(value_at(&schedule, 100), 0.5);
    }

    #[test]
    fn test_warmup_cosine_decay_schedule_value_without_warmup() {
        // With no warmup the peak is the starting value. A relative end value would require dividing by that zero peak.
        let schedule = WarmupCosineDecaySchedule::new(2.0, 0.0, 0, 2).unwrap().with_end_value(0.1).unwrap();
        assert_eq!(value_at(&schedule, 0), 0.0);
        assert!((value_at(&schedule, 1) - 0.05).abs() <= f32::EPSILON);
        assert_eq!(value_at(&schedule, 2), 0.1);
    }

    #[test]
    fn test_warmup_cosine_decay_schedule_value_reference_points() {
        // Optax 9ecde04b: `optax.warmup_cosine_decay_schedule(0.1, 1.0, 3, 8)`.
        const WARMUP_COSINE_DECAY: [f32; 11] =
            [0.100000024, 0.40000004, 0.70000005, 1.0, 0.9045085, 0.6545085, 0.34549147, 0.09549147, 0.0, 0.0, 0.0];
        assert_parity(
            &[values_at(&WarmupCosineDecaySchedule::new(0.1, 1.0, 3, 8).unwrap(), 0..11)],
            &[WARMUP_COSINE_DECAY],
        );

        // Optax 9ecde04b: `optax.warmup_cosine_decay_schedule(0.1, 1.0, 3, 8, end_value=0.05, exponent=1.5)`.
        const WARMUP_COSINE_DECAY_EXPONENT: [f32; 11] =
            [0.100000024, 0.40000004, 0.70000005, 1.0, 0.8672267, 0.55303305, 0.24292104, 0.07803306, 0.05, 0.05, 0.05];
        assert_parity(
            &[values_at(
                &WarmupCosineDecaySchedule::new(0.1, 1.0, 3, 8)
                    .unwrap()
                    .with_end_value(0.05)
                    .unwrap()
                    .with_exponent(1.5)
                    .unwrap(),
                0..11,
            )],
            &[WARMUP_COSINE_DECAY_EXPONENT],
        );
    }

    #[test]
    fn test_polynomial_schedule_new() {
        let schedule = PolynomialSchedule::new(1.0, 0.0, 2.0, 4).unwrap();
        assert_eq!(schedule.initial_value(), 1.0);
        assert_eq!(schedule.end_value(), 0.0);
        assert_eq!(schedule.power(), 2.0);
        assert_eq!(schedule.transition_steps(), 4);
        assert_eq!(schedule.transition_begin(), 0);

        assert!(matches!(
            PolynomialSchedule::new(1.0, 0.0, -1.0, 4),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`power` must be positive and finite in `f32` but got `-1`",
        ));
        assert!(matches!(
            PolynomialSchedule::new(1.0, 0.0, 1e-50, 4),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == format!("`power` must be positive and finite in `f32` but got `{}`", 1e-50),
        ));
        assert!(matches!(
            PolynomialSchedule::new(1.0, 0.0, 2.0, 0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`transition_steps` must be positive but got `0`",
        ));
    }

    #[test]
    fn test_polynomial_schedule_with_transition_begin() {
        let schedule = PolynomialSchedule::new(1.0, 0.0, 2.0, 4).unwrap().with_transition_begin(1);
        assert_eq!(schedule.transition_begin(), 1);
    }

    #[test]
    fn test_polynomial_schedule_value() {
        // The delay leaves a fraction `1 − (t − 1) / 4` of the transition at count `t`. Squaring it gives `0.75² =
        // 0.5625` at count `2` and `0.5² = 0.25` at count `3`.
        let schedule = PolynomialSchedule::new(1.0, 0.0, 2.0, 4).unwrap().with_transition_begin(1);
        assert_eq!(values_at(&schedule, [0, 1, 2, 3, 5, 9]), [1.0, 1.0, 0.5625, 0.25, 0.0, 0.0]);
    }

    #[test]
    fn test_polynomial_schedule_value_reference_points() {
        // Optax 9ecde04b: `optax.polynomial_schedule(1.0, 0.1, 2.0, 4, transition_begin=1)`.
        const POLYNOMIAL: [f32; 8] = [1.0, 1.0, 0.60625, 0.325, 0.15625, 0.1, 0.1, 0.1];
        assert_parity(
            &[values_at(&PolynomialSchedule::new(1.0, 0.1, 2.0, 4).unwrap().with_transition_begin(1), 0..8)],
            &[POLYNOMIAL],
        );
    }

    #[test]
    fn test_exponential_decay_schedule_new() {
        let schedule = ExponentialDecaySchedule::new(2.0, 2, 0.5).unwrap();
        assert_eq!(schedule.initial_value(), 2.0);
        assert_eq!(schedule.transition_steps(), 2);
        assert_eq!(schedule.decay_rate(), 0.5);
        assert_eq!(schedule.transition_begin(), 0);
        assert!(!schedule.staircase());
        assert_eq!(schedule.end_value(), None);

        assert!(matches!(
            ExponentialDecaySchedule::new(2.0, 2, 0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decay_rate` must be positive and finite in `f32` but got `0`",
        ));
        assert!(matches!(
            ExponentialDecaySchedule::new(1.0, 2, -0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decay_rate` must be positive and finite in `f32` but got `-0.5`",
        ));
        assert!(matches!(
            ExponentialDecaySchedule::new(1.0, 2, 1e40),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == format!("`decay_rate` must be positive and finite in `f32` but got `{}`", 1e40),
        ));
        assert!(matches!(
            ExponentialDecaySchedule::new(2.0, 0, 0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`transition_steps` must be positive but got `0`",
        ));
    }

    #[test]
    fn test_exponential_decay_schedule_with_transition_begin() {
        assert_eq!(ExponentialDecaySchedule::new(2.0, 2, 0.5).unwrap().with_transition_begin(3).transition_begin(), 3);
    }

    #[test]
    fn test_exponential_decay_schedule_with_staircase() {
        assert!(ExponentialDecaySchedule::new(2.0, 2, 0.5).unwrap().with_staircase(true).staircase());
    }

    #[test]
    fn test_exponential_decay_schedule_with_end_value() {
        let schedule = ExponentialDecaySchedule::new(2.0, 2, 0.5).unwrap().with_end_value(0.75).unwrap();
        assert_eq!(schedule.end_value(), Some(0.75));

        assert!(matches!(
            schedule.with_end_value(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`end_value` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_exponential_decay_schedule_value() {
        // After the first step the exponent is `(t − 1) / 2`. At counts `2` and `3` the values are `2 · 0.5^0.5` and `2
        // · 0.5 = 1`.
        let schedule = ExponentialDecaySchedule::new(2.0, 2, 0.5).unwrap().with_transition_begin(1);
        assert_eq!(values_at(&schedule, 0..4), [2.0, 2.0, 2.0 * 0.5f32.powf(0.5), 1.0]);

        // Rounding the exponent down keeps the value at `2` through count `2` and at `1` through count `4`.
        let staircase = schedule.clone().with_staircase(true);
        assert_eq!(value_at(&staircase, 2), 2.0);
        assert_eq!(value_at(&staircase, 4), 1.0);

        // The lower bound replaces `2 · 0.5² = 0.5` with `0.75` at count `5`.
        let bounded = schedule.with_end_value(0.75).unwrap();
        assert_eq!(value_at(&bounded, 3), 1.0);
        assert_eq!(value_at(&bounded, 5), 0.75);

        // With growth the upper bound replaces `1 · 2² = 4` with `3` at count `2`.
        let growing = ExponentialDecaySchedule::new(1.0, 1, 2.0).unwrap().with_end_value(3.0).unwrap();
        assert_eq!(value_at(&growing, 1), 2.0);
        assert_eq!(value_at(&growing, 2), 3.0);

        // A zero start stays zero even when `2¹²⁸` would overflow in `f32`.
        let zero = ExponentialDecaySchedule::new(0.0, 1, 2.0).unwrap();
        assert_eq!(value_at(&zero, 128), 0.0);
    }

    #[test]
    fn test_exponential_decay_schedule_value_extreme_powers() {
        let growing = ExponentialDecaySchedule::new(-1e-10, 1, 2.0).unwrap();
        let expected = (-1e-10 * 2f64.powi(130)) as f32;
        assert!((value_at(&growing, 130) / expected - 1.0).abs() < 1e-5);

        let decaying = ExponentialDecaySchedule::new(1e30, 1, 0.5).unwrap();
        let expected = (1e30 * 0.5f64.powi(170)) as f32;
        assert!((value_at(&decaying, 170) / expected - 1.0).abs() < 1e-5);

        let rate = 0.99999999f64;
        let slow = ExponentialDecaySchedule::new(1.0, 1, rate).unwrap();
        assert!((value_at(&slow, 13_000_000) - rate.powi(13_000_000) as f32).abs() < 1e-7);

        let slow_from_max = ExponentialDecaySchedule::new(f64::from(f32::MAX), 1, rate).unwrap();
        assert_eq!(value_at(&slow_from_max, 1), (f64::from(f32::MAX) * rate) as f32);

        let near_max = ExponentialDecaySchedule::new(f64::from(f32::MAX) / 2.0, 1, 2.0).unwrap();
        assert_eq!(values_at(&near_max, 0..3), [f32::MAX / 2.0, f32::MAX, f32::INFINITY]);

        let wide_power = ExponentialDecaySchedule::new(f64::from(f32::MAX) * 2f64.powi(-130), 1, 2.0).unwrap();
        assert_eq!(value_at(&wide_power, 130), f32::MAX);

        let tiny = ExponentialDecaySchedule::new(f64::from_bits(1), 1, 2.0).unwrap();
        assert_eq!(value_at(&tiny, 1074), 1.0);
    }

    #[test]
    fn test_exponential_decay_schedule_value_large_staircase_boundary() {
        let boundary = (1 << 24) + 3;
        let schedule = ExponentialDecaySchedule::new(1.0, boundary as usize, 0.5).unwrap().with_staircase(true);
        assert_eq!(values_at(&schedule, [boundary - 1, boundary, boundary + 1]), [1.0, 0.5, 0.5]);
    }

    #[test]
    fn test_exponential_decay_schedule_value_reference_points() {
        // Optax 9ecde04b: `optax.exponential_decay(1.0, 2, 0.5, transition_begin=1)`.
        const EXPONENTIAL_DECAY: [f32; 10] =
            [1.0, 1.0, 0.70710677, 0.5, 0.35355338, 0.25, 0.17677669, 0.125, 0.088388346, 0.0625];
        assert_parity(
            &[values_at(&ExponentialDecaySchedule::new(1.0, 2, 0.5).unwrap().with_transition_begin(1), 0..10)],
            &[EXPONENTIAL_DECAY],
        );

        // Optax 9ecde04b: `optax.exponential_decay(1.0, 2, 0.5, transition_begin=1, staircase=True, end_value=0.2)`.
        const EXPONENTIAL_DECAY_STAIRCASE: [f32; 10] = [1.0, 1.0, 1.0, 0.5, 0.5, 0.25, 0.25, 0.2, 0.2, 0.2];
        assert_parity(
            &[values_at(
                &ExponentialDecaySchedule::new(1.0, 2, 0.5)
                    .unwrap()
                    .with_transition_begin(1)
                    .with_staircase(true)
                    .with_end_value(0.2)
                    .unwrap(),
                0..10,
            )],
            &[EXPONENTIAL_DECAY_STAIRCASE],
        );

        // Optax 9ecde04b: `optax.exponential_decay(1.0, 2, 1.5, end_value=2.0)`.
        const EXPONENTIAL_GROWTH: [f32; 10] = [1.0, 1.2247449, 1.5, 1.8371173, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
        assert_parity(
            &[values_at(&ExponentialDecaySchedule::new(1.0, 2, 1.5).unwrap().with_end_value(2.0).unwrap(), 0..10)],
            &[EXPONENTIAL_GROWTH],
        );
    }

    #[test]
    fn test_piecewise_constant_schedule_new() {
        let boundaries_and_scales = BTreeMap::from([(2, 0.5), (4, 0.1)]);
        let schedule = PiecewiseConstantSchedule::new(1.0, boundaries_and_scales.clone()).unwrap();
        assert_eq!(schedule.initial_value(), 1.0);
        assert_eq!(schedule.boundaries_and_scales(), &boundaries_and_scales);

        assert!(matches!(
            PiecewiseConstantSchedule::new(1.0, BTreeMap::from([(2, -0.5)])),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "the scale at boundary `2` must be finite and non-negative but got `-0.5`",
        ));
    }

    #[test]
    fn test_piecewise_constant_schedule_value() {
        // The multipliers accumulate. Count `2` gives `1 · 0.5` and count `4` gives `1 · 0.5 · 0.1`.
        let schedule = PiecewiseConstantSchedule::new(1.0, BTreeMap::from([(2, 0.5), (4, 0.1)])).unwrap();
        assert_eq!(values_at(&schedule, [0, 1, 2, 3, 4, 100]), [1.0, 1.0, 0.5, 0.5, 0.1f32 * 0.5, 0.1f32 * 0.5]);

        assert_eq!(value_at(&PiecewiseConstantSchedule::new(3.0, BTreeMap::new()).unwrap(), 7), 3.0);
    }

    #[test]
    fn test_piecewise_constant_schedule_value_large_boundary() {
        let boundary = (1 << 24) + 1;
        let schedule = PiecewiseConstantSchedule::new(1.0, BTreeMap::from([(boundary as usize, 0.5)])).unwrap();
        assert_eq!(values_at(&schedule, [boundary - 1, boundary]), [1.0, 0.5]);
    }

    #[test]
    fn test_piecewise_constant_schedule_value_reference_points() {
        let boundaries_and_scales = BTreeMap::from([(2, 0.5), (5, 0.1), (7, 3.0)]);

        // Optax 9ecde04b: `optax.piecewise_constant_schedule(1.0, {2: 0.5, 5: 0.1, 7: 3.0})`.
        const PIECEWISE_CONSTANT: [f32; 10] = [1.0, 1.0, 0.5, 0.5, 0.5, 0.05, 0.05, 0.15, 0.15, 0.15];
        assert_parity(
            &[values_at(&PiecewiseConstantSchedule::new(1.0, boundaries_and_scales).unwrap(), 0..10)],
            &[PIECEWISE_CONSTANT],
        );
    }

    #[test]
    fn test_piecewise_interpolate_schedule_new() {
        let boundaries_and_scales = BTreeMap::from([(4, 0.1)]);
        let schedule =
            PiecewiseInterpolateSchedule::new(Interpolation::Cosine, 1.0, boundaries_and_scales.clone()).unwrap();
        assert_eq!(schedule.interpolation(), Interpolation::Cosine);
        assert_eq!(schedule.initial_value(), 1.0);
        assert_eq!(schedule.boundaries_and_scales(), &boundaries_and_scales);

        assert!(matches!(
            PiecewiseInterpolateSchedule::new(Interpolation::Linear, 1.0, BTreeMap::from([(4, f64::NAN)])),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "the scale at boundary `4` must be finite and non-negative but got `NaN`",
        ));
    }

    #[test]
    fn test_piecewise_interpolate_schedule_value() {
        // The endpoints are `1`, `0.1` and `0.1 · 0.01`. Linear interpolation gives the midpoints `0.55` at count `2`
        // and `0.0505` at count `6`.
        let boundaries_and_scales = BTreeMap::from([(4, 0.1), (8, 0.01)]);
        let schedule =
            PiecewiseInterpolateSchedule::new(Interpolation::Linear, 1.0, boundaries_and_scales.clone()).unwrap();
        assert_eq!(value_at(&schedule, 0), 1.0);
        assert_eq!(value_at(&schedule, 2), 0.55);
        assert_eq!(value_at(&schedule, 4), 0.1);
        assert_eq!(value_at(&schedule, 6), 0.0505);
        assert_eq!(value_at(&schedule, 8), 0.001);
        assert_eq!(value_at(&schedule, 10), 0.001);

        // The cosine weight on the starting value is `(1 + √0.5) / 2` at a quarter of the interval and `0.5` halfway
        // through.
        let schedule = PiecewiseInterpolateSchedule::new(Interpolation::Cosine, 1.0, boundaries_and_scales).unwrap();
        assert_eq!(value_at(&schedule, 0), 1.0);
        assert!((value_at(&schedule, 1) - (0.55 + 0.45 * 0.5f32.sqrt())).abs() <= f32::EPSILON);
        assert!((value_at(&schedule, 6) - 0.0505).abs() <= f32::EPSILON);
        assert_eq!(value_at(&schedule, 9), 0.001);

        // The first scale applies at count zero, so interpolation starts at `2` even though the configured value is
        // `4`.
        let schedule =
            PiecewiseInterpolateSchedule::new(Interpolation::Linear, 4.0, BTreeMap::from([(0, 0.5), (2, 2.0)]))
                .unwrap();
        assert_eq!(values_at(&schedule, 0..3), [2.0, 3.0, 4.0]);

        let constant = PiecewiseInterpolateSchedule::new(Interpolation::Linear, 3.0, BTreeMap::new()).unwrap();
        assert_eq!(value_at(&constant, 7), 3.0);
    }

    #[test]
    fn test_piecewise_interpolate_schedule_value_large_boundary() {
        let boundary = (1 << 24) + 1;
        let scales = BTreeMap::from([(boundary as usize, 1.0), (boundary as usize + 2, 0.0)]);
        let schedule = PiecewiseInterpolateSchedule::new(Interpolation::Linear, 1.0, scales).unwrap();
        assert_eq!(values_at(&schedule, [boundary - 1, boundary, boundary + 1, boundary + 2]), [1.0, 1.0, 0.5, 0.0]);
    }

    #[test]
    fn test_piecewise_interpolate_schedule_value_wide_scales() {
        let scales = BTreeMap::from([(0, 1e40), (2, 1e-40)]);
        let schedule = PiecewiseInterpolateSchedule::new(Interpolation::Linear, 1e-40, scales).unwrap();
        assert_eq!(value_at(&schedule, 0), 1.0);
        assert_eq!(value_at(&schedule, 2), 1e-40);

        assert!(matches!(
            PiecewiseInterpolateSchedule::new(Interpolation::Linear, 1e30, BTreeMap::from([(2, 1e10)])),
            Err(OptimizerError::InvalidConfiguration { message })
                if message.starts_with("the value at boundary `2` must be finite in `f32`"),
        ));
    }

    #[test]
    fn test_piecewise_interpolate_schedule_value_reference_points() {
        let boundaries_and_scales = BTreeMap::from([(2, 0.5), (5, 0.1), (7, 3.0)]);

        // Optax 9ecde04b: `optax.piecewise_interpolate_schedule('linear', 1.0, {2: 0.5, 5: 0.1, 7: 3.0})`.
        const PIECEWISE_LINEAR: [f32; 10] = [1.0, 0.75, 0.5, 0.35, 0.19999999, 0.05, 0.10000001, 0.15, 0.15, 0.15];
        assert_parity(
            &[values_at(
                &PiecewiseInterpolateSchedule::new(Interpolation::Linear, 1.0, boundaries_and_scales.clone()).unwrap(),
                0..10,
            )],
            &[PIECEWISE_LINEAR],
        );

        // Optax 9ecde04b: `optax.piecewise_interpolate_schedule('cosine', 1.0, {2: 0.5, 5: 0.1, 7: 3.0})`.
        const PIECEWISE_COSINE: [f32; 10] =
            [1.0, 0.75, 0.5, 0.3875, 0.16249998, 0.049999997, 0.10000001, 0.15, 0.15, 0.15];
        assert_parity(
            &[values_at(
                &PiecewiseInterpolateSchedule::new(Interpolation::Cosine, 1.0, boundaries_and_scales).unwrap(),
                0..10,
            )],
            &[PIECEWISE_COSINE],
        );
    }

    #[test]
    fn test_linear_one_cycle_schedule_new() {
        let schedule = LinearOneCycleSchedule::new(10, 1.0).unwrap();
        assert_eq!(schedule.transition_steps(), 10);
        assert_eq!(schedule.peak_value(), 1.0);
        assert_eq!(schedule.start_fraction(), 0.3);
        assert_eq!(schedule.final_fraction(), 0.85);
        assert_eq!(schedule.division_factor(), 25.0);
        assert_eq!(schedule.final_division_factor(), 1e4);

        assert!(matches!(
            LinearOneCycleSchedule::new(0, 1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`transition_steps` must be positive but got `0`",
        ));
        assert!(matches!(
            LinearOneCycleSchedule::new(3, 1.0),
            Err(OptimizerError::InvalidConfiguration { message }) if message.ends_with("but gave `0` and `2`"),
        ));
    }

    #[test]
    fn test_linear_one_cycle_schedule_with_start_fraction() {
        let schedule = LinearOneCycleSchedule::new(10, 1.0).unwrap().with_start_fraction(0.2).unwrap();
        assert_eq!(schedule.start_fraction(), 0.2);

        assert!(matches!(
            schedule.with_start_fraction(1.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`start_fraction` must be in `[0, 1]` but got `1.5`",
        ));
    }

    #[test]
    fn test_linear_one_cycle_schedule_with_final_fraction() {
        let schedule = LinearOneCycleSchedule::new(10, 1.0).unwrap().with_final_fraction(0.6).unwrap();
        assert_eq!(schedule.final_fraction(), 0.6);

        assert!(matches!(
            schedule.with_final_fraction(0.2),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`start_fraction` (0.3) and `final_fraction` (0.2) must give increasing steps within \
                               `(0, 10)` but gave `3` and `2`",
        ));
    }

    #[test]
    fn test_linear_one_cycle_schedule_with_fractions() {
        // Both new boundaries precede the default peak at count `3`, so moving the second boundary alone would fail.
        let schedule = LinearOneCycleSchedule::new(10, 1.0).unwrap().with_fractions(0.1, 0.2).unwrap();
        assert_eq!(values_at(&schedule, 0..3), [0.04, 1.0, 0.04]);

        // The distinct fractions `0.3` and `0.35` both round down to count `3` in a ten-step cycle.
        assert!(matches!(
            schedule.with_fractions(0.3, 0.35),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`start_fraction` (0.3) and `final_fraction` (0.35) must give increasing steps within \
                               `(0, 10)` but gave `3` and `3`",
        ));

        let steps = 1usize << 25;
        let peak = 1usize << 24;
        let schedule = LinearOneCycleSchedule::new(steps, 1.0)
            .unwrap()
            .with_fractions(0.5, (peak + 1) as f64 / steps as f64)
            .unwrap();
        assert_eq!(values_at(&schedule, [peak as i32, peak as i32 + 1]), [1.0, 0.04]);
    }

    #[test]
    fn test_linear_one_cycle_schedule_with_division_factor() {
        let schedule = LinearOneCycleSchedule::new(10, 1.0).unwrap().with_division_factor(10.0).unwrap();
        assert_eq!(schedule.division_factor(), 10.0);

        assert!(matches!(
            schedule.with_division_factor(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`division_factor` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_linear_one_cycle_schedule_with_final_division_factor() {
        let schedule = LinearOneCycleSchedule::new(10, 1.0).unwrap().with_final_division_factor(100.0).unwrap();
        assert_eq!(schedule.final_division_factor(), 100.0);
    }

    #[test]
    fn test_linear_one_cycle_schedule_value() {
        let schedule = LinearOneCycleSchedule::new(10, 1.0).unwrap();
        assert_eq!(values_at(&schedule, [0, 3, 8, 10, 12]), [0.04, 1.0, 0.04, 4e-6, 4e-6]);
        assert!((value_at(&schedule, 4) - 0.808).abs() < f32::EPSILON);
        assert!((value_at(&schedule, 9) - 0.020002).abs() < f32::EPSILON);
    }

    #[test]
    fn test_linear_one_cycle_schedule_value_reference_points() {
        // Optax 9ecde04b: `optax.linear_onecycle_schedule(10, 1.0)`.
        const LINEAR_ONE_CYCLE: [f32; 13] =
            [0.04, 0.35999998, 0.68, 1.0, 0.80799997, 0.616, 0.42399997, 0.232, 0.04, 0.020002, 4.0e-6, 4.0e-6, 4.0e-6];
        assert_parity(&[values_at(&LinearOneCycleSchedule::new(10, 1.0).unwrap(), 0..13)], &[LINEAR_ONE_CYCLE]);

        // Optax 9ecde04b: `optax.linear_onecycle_schedule(10, 1.0, pct_start=0.2, pct_final=0.7, div_factor=10.0,
        // final_div_factor=100.0)`.
        const LINEAR_ONE_CYCLE_CUSTOM: [f32; 13] =
            [0.1, 0.55, 1.0, 0.82, 0.64, 0.45999998, 0.28000003, 0.1, 0.067, 0.034, 0.001, 0.001, 0.001];
        assert_parity(
            &[values_at(
                &LinearOneCycleSchedule::new(10, 1.0)
                    .unwrap()
                    .with_start_fraction(0.2)
                    .unwrap()
                    .with_final_fraction(0.7)
                    .unwrap()
                    .with_division_factor(10.0)
                    .unwrap()
                    .with_final_division_factor(100.0)
                    .unwrap(),
                0..13,
            )],
            &[LINEAR_ONE_CYCLE_CUSTOM],
        );
    }

    #[test]
    fn test_cosine_one_cycle_schedule_new() {
        let schedule = CosineOneCycleSchedule::new(10, 1.0).unwrap();
        assert_eq!(schedule.transition_steps(), 10);
        assert_eq!(schedule.peak_value(), 1.0);
        assert_eq!(schedule.start_fraction(), 0.3);
        assert_eq!(schedule.division_factor(), 25.0);
        assert_eq!(schedule.final_division_factor(), 1e4);

        assert!(matches!(
            CosineOneCycleSchedule::new(3, 1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`start_fraction` (`0.3`) must give a step strictly within `(0, 3)` but gave `0`",
        ));
    }

    #[test]
    fn test_cosine_one_cycle_schedule_with_start_fraction() {
        let schedule = CosineOneCycleSchedule::new(10, 1.0).unwrap().with_start_fraction(0.5).unwrap();
        assert_eq!(schedule.start_fraction(), 0.5);

        assert!(matches!(
            schedule.with_start_fraction(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`start_fraction` (`1`) must give a step strictly within `(0, 10)` but gave `10`",
        ));
    }

    #[test]
    fn test_cosine_one_cycle_schedule_with_division_factor() {
        let schedule = CosineOneCycleSchedule::new(10, 1.0).unwrap().with_division_factor(5.0).unwrap();
        assert_eq!(schedule.division_factor(), 5.0);
    }

    #[test]
    fn test_cosine_one_cycle_schedule_with_final_division_factor() {
        let schedule = CosineOneCycleSchedule::new(10, 1.0).unwrap().with_final_division_factor(2.0).unwrap();
        assert_eq!(schedule.final_division_factor(), 2.0);

        assert!(matches!(
            schedule.with_final_division_factor(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`final_division_factor` must be positive and finite but got `inf`",
        ));
        assert!(matches!(
            CosineOneCycleSchedule::new(10, 1.0).unwrap().with_final_division_factor(1e-40),
            Err(OptimizerError::InvalidConfiguration { message })
                if message.contains("`peak_value / division_factor / final_division_factor` must be finite in `f32`"),
        ));
    }

    #[test]
    fn test_cosine_one_cycle_schedule_value() {
        // The peak splits the cycle evenly. The first five steps take the value from `0.2` to `1`, the next five to
        // `0.1`.
        let schedule = CosineOneCycleSchedule::new(10, 1.0)
            .unwrap()
            .with_start_fraction(0.5)
            .unwrap()
            .with_division_factor(5.0)
            .unwrap()
            .with_final_division_factor(2.0)
            .unwrap();
        assert_eq!(value_at(&schedule, 0), 0.2);
        assert!((value_at(&schedule, 1) - (0.6 - 0.4 * (PI as f32 / 5.0).cos())).abs() <= f32::EPSILON);
        assert_eq!(value_at(&schedule, 5), 1.0);
        assert!((value_at(&schedule, 7) - (0.55 + 0.45 * (2.0 * PI as f32 / 5.0).cos())).abs() <= f32::EPSILON);
        assert_eq!(value_at(&schedule, 10), 0.1);
    }

    #[test]
    fn test_cosine_one_cycle_schedule_value_reference_points() {
        // Optax 9ecde04b: `optax.cosine_onecycle_schedule(10, 1.0)`.
        const COSINE_ONE_CYCLE: [f32; 13] = [
            0.04000002, 0.28000003, 0.76000005, 1.0, 0.9504846, 0.81174564, 0.61126196, 0.3887419, 0.18825826,
            0.04951935, 4.0e-6, 4.0e-6, 4.0e-6,
        ];

        assert_parity(&[values_at(&CosineOneCycleSchedule::new(10, 1.0).unwrap(), 0..13)], &[COSINE_ONE_CYCLE]);

        // Optax 9ecde04b: `optax.cosine_onecycle_schedule(10, 1.0, pct_start=0.4, div_factor=5.0,
        // final_div_factor=50.0)`.
        const COSINE_ONE_CYCLE_CUSTOM: [f32; 13] = [
            0.19999999,
            0.31715727,
            0.6,
            0.8828427,
            1.0,
            0.93328065,
            0.751,
            0.502,
            0.25299996,
            0.070719354,
            0.004,
            0.004,
            0.004,
        ];

        assert_parity(
            &[values_at(
                &CosineOneCycleSchedule::new(10, 1.0)
                    .unwrap()
                    .with_start_fraction(0.4)
                    .unwrap()
                    .with_division_factor(5.0)
                    .unwrap()
                    .with_final_division_factor(50.0)
                    .unwrap(),
                0..13,
            )],
            &[COSINE_ONE_CYCLE_CUSTOM],
        );
    }

    #[test]
    fn test_warmup_exponential_decay_schedule_new() {
        let schedule = WarmupExponentialDecaySchedule::new(0.0, 1.0, 2, 1, 0.5).unwrap();
        assert_eq!(schedule.initial_value(), 0.0);
        assert_eq!(schedule.warmup_steps(), 2);
        assert_eq!(schedule.decay(), &ExponentialDecaySchedule::new(1.0, 1, 0.5).unwrap());

        assert!(matches!(
            WarmupExponentialDecaySchedule::new(f64::NAN, 1.0, 2, 1, 0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`initial_value` must be finite but got `NaN`",
        ));
        assert!(matches!(
            WarmupExponentialDecaySchedule::new(0.0, f64::NAN, 2, 1, 0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`peak_value` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_warmup_exponential_decay_schedule_with_transition_begin() {
        let schedule = WarmupExponentialDecaySchedule::new(0.0, 1.0, 2, 1, 0.5).unwrap().with_transition_begin(1);
        assert_eq!(schedule.decay().transition_begin(), 1);
        assert_eq!(values_at(&schedule, 1..5), [0.5, 1.0, 1.0, 0.5]);
    }

    #[test]
    fn test_warmup_exponential_decay_schedule_with_staircase() {
        let schedule = WarmupExponentialDecaySchedule::new(0.0, 1.0, 2, 2, 0.5).unwrap().with_staircase(true);
        assert!(schedule.decay().staircase());
        assert_eq!(values_at(&schedule, 2..6), [1.0, 1.0, 0.5, 0.5]);
    }

    #[test]
    fn test_warmup_exponential_decay_schedule_with_end_value() {
        let schedule = WarmupExponentialDecaySchedule::new(0.0, 1.0, 2, 1, 0.5).unwrap().with_end_value(0.25).unwrap();
        assert_eq!(schedule.decay().end_value(), Some(0.25));
        assert_eq!(values_at(&schedule, 2..6), [1.0, 0.5, 0.25, 0.25]);
    }

    #[test]
    fn test_warmup_exponential_decay_schedule_value() {
        // Count `2` is local count zero for the exponential. The first halving comes at count `3`.
        let schedule = WarmupExponentialDecaySchedule::new(0.0, 1.0, 2, 1, 0.5).unwrap();
        assert_eq!(values_at(&schedule, 0..5), [0.0, 0.5, 1.0, 0.5, 0.25]);

        assert_eq!(value_at(&WarmupExponentialDecaySchedule::new(0.0, 1.0, 0, 1, 0.5).unwrap(), 1), 0.5);
    }

    #[test]
    fn test_warmup_exponential_decay_schedule_value_reference_points() {
        // Optax 9ecde04b: `optax.warmup_exponential_decay_schedule(0.1, 1.0, 3, 2, 0.5)`.
        const WARMUP_EXPONENTIAL_DECAY: [f32; 13] = [
            0.100000024,
            0.40000004,
            0.70000005,
            1.0,
            0.70710677,
            0.5,
            0.35355338,
            0.25,
            0.17677669,
            0.125,
            0.088388346,
            0.0625,
            0.044194173,
        ];

        assert_parity(
            &[values_at(&WarmupExponentialDecaySchedule::new(0.1, 1.0, 3, 2, 0.5).unwrap(), 0..13)],
            &[WARMUP_EXPONENTIAL_DECAY],
        );

        // Optax 9ecde04b: `optax.warmup_exponential_decay_schedule(0.1, 1.0, 3, 2, 0.5, transition_begin=1,
        // staircase=True, end_value=0.2)`.
        const WARMUP_EXPONENTIAL_DECAY_STAIRCASE: [f32; 13] =
            [0.100000024, 0.40000004, 0.70000005, 1.0, 1.0, 1.0, 0.5, 0.5, 0.25, 0.25, 0.2, 0.2, 0.2];
        assert_parity(
            &[values_at(
                &WarmupExponentialDecaySchedule::new(0.1, 1.0, 3, 2, 0.5)
                    .unwrap()
                    .with_transition_begin(1)
                    .with_staircase(true)
                    .with_end_value(0.2)
                    .unwrap(),
                0..13,
            )],
            &[WARMUP_EXPONENTIAL_DECAY_STAIRCASE],
        );
    }

    #[test]
    fn test_sgdr_schedule_new() {
        let cycle = WarmupCosineDecaySchedule::new(0.0, 1.0, 0, 2).unwrap();
        assert_eq!(SgdrSchedule::new(vec![cycle.clone()]).unwrap().cycles(), &[cycle]);

        assert!(matches!(
            SgdrSchedule::new(Vec::new()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`cycles` must contain at least one schedule",
        ));

        let longest = WarmupCosineDecaySchedule::new(0.0, 1.0, 0, usize::MAX).unwrap();
        let single = WarmupCosineDecaySchedule::new(0.0, 1.0, 0, 1).unwrap();
        assert!(matches!(
            SgdrSchedule::new(vec![longest, single.clone(), single]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "the total duration of the cycles exceeds `usize::MAX`",
        ));
    }

    #[test]
    fn test_sgdr_schedule_value() {
        // The second cycle starts at count `2` with its own peak of `0.5`, replacing the first cycle at its endpoint.
        let schedule = SgdrSchedule::new(vec![
            WarmupCosineDecaySchedule::new(0.0, 1.0, 0, 2).unwrap(),
            WarmupCosineDecaySchedule::new(0.0, 0.5, 0, 2).unwrap(),
        ])
        .unwrap();
        let half_decay = 0.5f32 * (1.0 + (PI as f32 * 1.0 / 2.0).cos());
        assert_eq!(values_at(&schedule, [0, 1, 2, 3, 5]), [1.0, half_decay, 0.5, 0.5 * half_decay, 0.0]);
    }

    #[test]
    fn test_sgdr_schedule_value_large_restart_boundary() {
        let boundary = (1 << 24) + 1;
        let schedule = SgdrSchedule::new(vec![
            WarmupCosineDecaySchedule::new(1.0, 1.0, 0, boundary as usize).unwrap().with_end_value(1.0).unwrap(),
            WarmupCosineDecaySchedule::new(0.0, 2.0, 2, 3).unwrap(),
        ])
        .unwrap();
        assert_eq!(values_at(&schedule, [boundary - 1, boundary, boundary + 1, boundary + 2]), [1.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn test_sgdr_schedule_value_reference_points() {
        let cycles = vec![
            WarmupCosineDecaySchedule::new(0.0, 1.0, 1, 4).unwrap(),
            WarmupCosineDecaySchedule::new(0.1, 0.5, 2, 5).unwrap().with_end_value(0.05).unwrap(),
        ];

        // Optax 9ecde04b: `optax.sgdr_schedule([{'init_value': 0.0, 'peak_value': 1.0, 'warmup_steps': 1,
        // 'decay_steps': 4}, {'init_value': 0.1, 'peak_value': 0.5, 'warmup_steps': 2, 'decay_steps': 5, 'end_value':
        // 0.05}])`.
        const SGDR: [f32; 12] =
            [0.0, 1.0, 0.75, 0.24999997, 0.099999994, 0.3, 0.5, 0.3875, 0.16249998, 0.05, 0.05, 0.05];
        assert_parity(&[values_at(&SgdrSchedule::new(cycles).unwrap(), 0..12)], &[SGDR]);
    }

    #[test]
    fn test_joined_schedule_new() {
        let schedule = JoinedSchedule::new(1.0f64, 2, 0.5f64);
        assert_eq!(schedule.first(), &1.0);
        assert_eq!(schedule.boundary(), 2);
        assert_eq!(schedule.second(), &0.5);
    }

    #[test]
    fn test_joined_schedule_then() {
        // The last schedule starts at global count `4` and reaches local count `2` at global count `6`.
        let schedule = JoinedSchedule::new(LinearSchedule::new(0.0, 1.0, 2).unwrap(), 2, 0.5f64)
            .then(4, LinearSchedule::new(0.25, 0.0, 4).unwrap());
        assert_eq!(schedule.boundary(), 4);
        assert_eq!(values_at(&schedule, [0, 1, 2, 3, 4, 6]), [0.0, 0.5, 0.5, 0.5, 0.25, 0.125]);

        let overlapping = JoinedSchedule::new(1.0, 2, 2.0).then(0, 3.0);
        assert_eq!(values_at(&overlapping, [0, 1, 2]), [3.0, 3.0, 3.0]);
    }

    #[test]
    fn test_joined_schedule_value() {
        /// A schedule whose derivative stays finite for every nonnegative count.
        struct SquareRootSchedule;

        impl Schedule for SquareRootSchedule {
            fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
                let count = convert_to(count, DataType::F32)?;
                Ok(Add::add(&count, &count.fill_like(1f32)?)?.sqrt()?)
            }
        }

        // Without the clamp, the inactive branch would evaluate `sqrt(-1)` and make the constant branch gradient NaN.
        let schedule = JoinedSchedule::new(0.5f64, 2, SquareRootSchedule);
        let (value, derivative) = differentiate_at(Array::scalar(0f32).unwrap())
            .value_and_gradient(|step| Ok(schedule.value(&step).unwrap()))
            .unwrap();
        assert_eq!(value, Array::scalar(0.5f32).unwrap());
        assert_eq!(derivative, Array::scalar(0f32).unwrap());
        assert_eq!(value_at(&schedule, 2), 1.0);
    }

    #[test]
    fn test_joined_schedule_value_large_boundary() {
        let boundary = (1 << 24) + 1;
        let schedule = JoinedSchedule::new(1.0, boundary as usize, LinearSchedule::new(2.0, 4.0, 2).unwrap());
        assert_eq!(values_at(&schedule, [boundary - 1, boundary, boundary + 1]), [1.0, 2.0, 3.0]);

        let unreachable = JoinedSchedule::new(1.0, usize::MAX, 2.0);
        assert_eq!(value_at(&unreachable, i32::MAX), 1.0);
        assert_eq!(
            unreachable.value(&Array::scalar(usize::MAX as u64).unwrap()).unwrap(),
            Array::scalar(2f32).unwrap()
        );

        let (_, program) = trace(
            |count| {
                schedule.value(&count).map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
            },
            Array::scalar(0i32).unwrap(),
        )
        .unwrap();
        assert_eq!(program.interpret(Array::scalar(boundary + 1).unwrap()).unwrap(), Array::scalar(3f32).unwrap());
    }

    #[test]
    fn test_joined_schedule_value_reference_points() {
        // Optax 9ecde04b: `optax.join_schedules([optax.linear_schedule(0.0, 1.0, 3), optax.cosine_decay_schedule(1.0,
        // 4), optax.constant_schedule(0.01)], [3, 7])`.
        const JOINED: [f32; 10] =
            [0.0, 0.33333337, 0.6666667, 1.0, 0.8535534, 0.49999997, 0.14644662, 0.01, 0.01, 0.01];
        assert_parity(
            &[values_at(
                &JoinedSchedule::new(
                    LinearSchedule::new(0.0, 1.0, 3).unwrap(),
                    3,
                    CosineDecaySchedule::new(1.0, 4).unwrap(),
                )
                .then(7, 0.01f64),
                0..10,
            )],
            &[JOINED],
        );
    }
}
