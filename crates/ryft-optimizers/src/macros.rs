//! Shared builder methods and tests for optimizer configurations.

// TODO(eaplatanios): Review this module.

/// Shares Adam's moment settings across [`Adam`](crate::Adam), [`AdamW`](crate::AdamW) and [`Lamb`](crate::Lamb).
macro_rules! adam_builders {
    // Forward each setting through the field that owns the moments, preserving the other optimizer defaults.
    ($field:ident) => {
        /// Sets the decay of the moving average of gradients. A larger `beta1` gives older gradients more influence.
        ///
        /// # Errors
        ///
        /// Returns [`OptimizerError::InvalidConfiguration`] if `beta1` is not in `[0, 1)`.
        pub fn with_beta1(mut self, beta1: f64) -> Result<Self, $crate::OptimizerError> {
            self.$field = self.$field.with_beta1(beta1)?;
            Ok(self)
        }

        /// Sets the decay of the moving average of squared gradients. A larger `beta2` retains the influence of large
        /// gradients for longer.
        ///
        /// # Errors
        ///
        /// Returns [`OptimizerError::InvalidConfiguration`] if `beta2` is not in `[0, 1)`.
        pub fn with_beta2(mut self, beta2: f64) -> Result<Self, $crate::OptimizerError> {
            self.$field = self.$field.with_beta2(beta2)?;
            Ok(self)
        }

        /// Adds `epsilon` to the denominator after taking the square root. A positive value prevents division by zero.
        ///
        /// # Errors
        ///
        /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
        pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, $crate::OptimizerError> {
            self.$field = self.$field.with_epsilon(epsilon)?;
            Ok(self)
        }

        /// Adds `epsilon_root` before taking the square root. A positive value keeps the derivative of the square root
        /// finite at a zero second moment.
        ///
        /// # Errors
        ///
        /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
        pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, $crate::OptimizerError> {
            self.$field = self.$field.with_epsilon_root(epsilon_root)?;
            Ok(self)
        }

        /// Stores first moments in `data_type` between steps. By default, `f64` parameters use `f64` storage and
        /// others use `f32`. The second moments and the precision of the current calculation stay unchanged.
        ///
        /// # Errors
        ///
        /// Returns [`OptimizerError::InvalidConfiguration`] if `data_type` is not a signed floating-point data type.
        pub fn with_first_moment_data_type(
            mut self,
            data_type: ryft_core::DataType,
        ) -> Result<Self, $crate::OptimizerError> {
            self.$field = self.$field.with_first_moment_data_type(data_type)?;
            Ok(self)
        }

        /// Enables Nesterov momentum when `nesterov` is `true`.
        #[inline]
        pub fn with_nesterov(mut self, nesterov: bool) -> Self {
            self.$field = self.$field.with_nesterov(nesterov);
            self
        }
    };
}

pub(crate) use adam_builders;

/// Generates one test per builder, each with a fresh copy of the initial configuration.
#[cfg(test)]
macro_rules! check_optimizer_builders {
    // Run each named assertion on a fresh optimizer so a previous setting cannot mask a missing assignment.
    (let $optimizer:ident = $new:expr; $($test:ident => $check:expr;)+) => {
        $(
            #[test]
            fn $test() {
                let $optimizer = $new;
                $check;
            }
        )+
    };
}

#[cfg(test)]
pub(crate) use check_optimizer_builders;
