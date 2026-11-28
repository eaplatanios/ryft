use std::collections::HashMap;
use std::fmt::Debug;
use std::rc::Rc;

use ryft_mlir::ValueRef;

use crate::Error;
use crate::lowering::contexts::LoweringRuleContext;

/// Lowering of the instructions of one operation that replaces the lowering of their operation family for one module.
/// A rule sees an instruction through a [`LoweringRuleContext`], so it applies to the instructions of every program
/// that the module lowers, whatever their operation family is, including the bodies of the private functions of th
/// module. Refer to [`ProgramLoweringOptions::with_lowering_rule`](crate::ProgramLoweringOptions::with_lowering_rule)
/// for more information.
pub trait LoweringRule {
    /// Lowers the instruction of `context` to one or more StableHLO operations emitted into its block, and returns
    /// one MLIR value per output.
    fn lower<'b, 'c: 'b, 't: 'c>(
        &self,
        context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error>;
}

/// [`LoweringRule`]s of one module, by the name of the operation whose instructions they lower.
#[derive(Clone, Default)]
pub(super) struct LoweringRules(Rc<HashMap<String, Rc<dyn LoweringRule>>>);

impl LoweringRules {
    /// Returns these rules with `rule` lowering the instructions of the operation named `operation_name`, in place
    /// of any rule that they held for that operation.
    pub(super) fn with_rule(mut self, operation_name: String, rule: Rc<dyn LoweringRule>) -> Self {
        Rc::make_mut(&mut self.0).insert(operation_name, rule);
        self
    }

    /// Returns the rule that lowers the instructions of the operation named `operation_name`, if any.
    #[inline]
    pub(super) fn get(&self, operation_name: &str) -> Option<&Rc<dyn LoweringRule>> {
        if self.0.is_empty() { None } else { self.0.get(operation_name) }
    }
}

impl Debug for LoweringRules {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut operation_names = self.0.keys().collect::<Vec<_>>();
        operation_names.sort();
        formatter.debug_set().entries(operation_names).finish()
    }
}
