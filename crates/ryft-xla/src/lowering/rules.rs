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

#[cfg(test)]
pub(crate) mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::NEG_OPERATION_NAME;

    use crate::lowering::programs::{ProgramLoweringExtension, ProgramLoweringOptions};
    use crate::lowering::tests::{neg_branch, test_vector_type, unproject_plain_program};

    use super::*;

    /// [`LoweringRule`] that lowers every instruction as its operation family lowers it.
    pub(crate) struct DefaultLoweringRule;

    impl LoweringRule for DefaultLoweringRule {
        fn lower<'b, 'c: 'b, 't: 'c>(
            &self,
            context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            context.lower_default()
        }
    }

    /// [`LoweringRule`] that lowers every instruction to nothing and returns its inputs as its outputs.
    struct IdentityLoweringRule;

    impl LoweringRule for IdentityLoweringRule {
        fn lower<'b, 'c: 'b, 't: 'c>(
            &self,
            context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            Ok(context.input_values().to_vec())
        }
    }

    #[test]
    fn test_lowering_rule_lower() {
        let program = unproject_plain_program(neg_branch(test_vector_type(3)));
        let lowered = indoc! {"
            module {
              func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
                %0 = stablehlo.negate %arg0 : tensor<3xf32>
                return %0 : tensor<3xf32>
              }
            }
        "};
        assert_eq!(program.to_rendered_mlir("main", &ProgramLoweringOptions::new()).unwrap(), lowered);

        // A rule that defers to the operation family changes nothing, and a rule for another operation is not used.
        let options = ProgramLoweringOptions::new().with_lowering_rule(NEG_OPERATION_NAME, DefaultLoweringRule);
        assert_eq!(program.to_rendered_mlir("main", &options).unwrap(), lowered);
        let options = ProgramLoweringOptions::new().with_lowering_rule("add", IdentityLoweringRule);
        assert_eq!(program.to_rendered_mlir("main", &options).unwrap(), lowered);

        // A rule replaces the lowering of the instructions of its operation.
        let options = ProgramLoweringOptions::new().with_lowering_rule(NEG_OPERATION_NAME, IdentityLoweringRule);
        assert_eq!(
            program.to_rendered_mlir("main", &options).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
                    return %arg0 : tensor<3xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_rules_with_rule() {
        let rules = LoweringRules::default();
        assert!(rules.get("add").is_none());
        let first: Rc<dyn LoweringRule> = Rc::new(DefaultLoweringRule);
        let second: Rc<dyn LoweringRule> = Rc::new(IdentityLoweringRule);

        // A later rule for an operation replaces the earlier one, and clones made before it keep theirs.
        let with_first = rules.clone().with_rule("add".to_string(), Rc::clone(&first));
        let with_second = with_first.clone().with_rule("add".to_string(), Rc::clone(&second));
        assert!(rules.get("add").is_none());
        assert!(Rc::ptr_eq(with_first.get("add").unwrap(), &first));
        assert!(Rc::ptr_eq(with_second.get("add").unwrap(), &second));
    }

    #[test]
    fn test_lowering_rules_get() {
        let rule: Rc<dyn LoweringRule> = Rc::new(DefaultLoweringRule);
        let rules = LoweringRules::default().with_rule("add".to_string(), Rc::clone(&rule));
        assert!(Rc::ptr_eq(rules.get("add").unwrap(), &rule));
        assert!(rules.get("mul").is_none());
        assert!(LoweringRules::default().get("add").is_none());
    }

    #[test]
    fn test_lowering_rules_debug() {
        let rules = LoweringRules::default()
            .with_rule("mul".to_string(), Rc::new(DefaultLoweringRule))
            .with_rule("add".to_string(), Rc::new(IdentityLoweringRule));
        assert_eq!(format!("{rules:?}"), r#"{"add", "mul"}"#);
        assert_eq!(format!("{:?}", LoweringRules::default()), "{}");
    }
}
