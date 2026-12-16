use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

use ryft_core::CompositeKey;
use ryft_mlir::ValueRef;

use crate::lowering::contexts::LoweringRuleContext;
use crate::operations::attention;
use crate::{Error, Type};

/// Whether and how a [`LoweringRule`] that is registered for a named composite replaces one of its calls,
/// which [`LoweringRule::replacement`] returns.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CompositeReplacement {
    /// The rule does not replace the call, which lowers its body.
    None,

    /// The rule replaces the call, and the body of the call is an equivalent substitute, so a caller that cannot use
    /// the rule (e.g., eager execution of a call whose inputs refine the types at which it was staged) may run the
    /// body instead.
    Optional,

    /// The rule replaces the call, and the body of the call must not be substituted for it, because the call
    /// explicitly requests the backend implementation.
    Required,
}

/// Lowering of some instructions that replaces the lowering of their operation family. A rule is registered either
/// for the instructions of one operation, by its name, or for the calls of one named composite, by the name of its
/// definition. A rule sees an instruction through a [`LoweringRuleContext`], so it applies to the instructions of
/// every program that the module lowers, including private functions over other operation families. Refer to
/// [`LoweringOptions::with_lowering_rule`](crate::LoweringOptions::with_lowering_rule) and to
/// [`LoweringOptions::with_named_composite_lowering_rule`](crate::LoweringOptions::with_named_composite_lowering_rule)
/// for more information.
pub trait LoweringRule: Send + Sync {
    /// Lowers the instruction of `context` to one or more StableHLO operations emitted into its block, and returns
    /// one MLIR value per output.
    fn lower<'b, 'c: 'b, 't: 'c>(
        &self,
        context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error>;

    /// Returns whether and how this rule replaces a call of the named composite `key` with the provided input and
    /// output types when lowering for `target_platform`. Only rules that are registered for a named composite are
    /// asked. A call that its rule does not replace (i.e., [`CompositeReplacement::None`]) lowers its body, so
    /// declining emits nothing. The default replaces every call with [`CompositeReplacement::Optional`].
    ///
    /// The answer, including an error, must depend on the arguments alone, because analyses ask it before anything is
    /// lowered (e.g., to skip the body of a replaced call) and the lowering of the call asks it again. A rule must
    /// check the version and the attributes of `key` and the boundary that it supports and return
    /// [`CompositeReplacement::None`] for every other call, because its name alone does not fix them.
    ///
    /// # Errors
    ///
    /// Returns the error that the call reports when it requires an implementation that is unavailable for it (e.g.,
    /// when it explicitly requests a backend implementation that does not support its boundary or target platform),
    /// which must never silently fall back to its body.
    fn replacement(
        &self,
        key: &CompositeKey,
        input_types: &[Type],
        output_types: &[Type],
        target_platform: Option<&str>,
    ) -> Result<CompositeReplacement, Error> {
        let _ = (key, input_types, output_types, target_platform);
        Ok(CompositeReplacement::Optional)
    }
}

/// [`LoweringRule`]s of one module or of one session, by the name of the operation whose instructions they lower and
/// by the name of the named composite whose calls they replace.
#[derive(Clone)]
pub struct LoweringRules {
    /// Rules by the name of the operation whose instructions they lower.
    operations: Arc<HashMap<String, Arc<dyn LoweringRule>>>,

    /// Rules by the name of the named composite whose calls they replace.
    named_composites: Arc<HashMap<String, Arc<dyn LoweringRule>>>,

    /// Identity of the rules for named composites, which is zero for the built-in ones and unique for every set
    /// that a registration creates. Analyses that are retained by target (i.e., [`Self::target_key`]) depend on
    /// which calls these rules replace, so two sets of rules never share a retained analysis.
    named_composites_identity: u64,
}

impl LoweringRules {
    /// Returns rules without any rule, not even the built-in ones of [`Self::default`].
    #[inline]
    pub(crate) fn empty() -> Self {
        Self { operations: Arc::default(), named_composites: Arc::default(), named_composites_identity: 0 }
    }

    /// Returns the built-in rules, which are those of [`Self::default`].
    #[inline]
    pub(crate) fn builtin() -> &'static Self {
        static BUILTIN: LazyLock<LoweringRules> =
            LazyLock::new(|| attention::register_lowering_rules(LoweringRules::empty()));
        &BUILTIN
    }

    /// Returns these rules with `rule` lowering the instructions of the operation named `operation_name`, in place
    /// of any rule that they held for that operation.
    #[inline]
    pub(crate) fn with_rule(mut self, operation_name: String, rule: Arc<dyn LoweringRule>) -> Self {
        Arc::make_mut(&mut self.operations).insert(operation_name, rule);
        self
    }

    /// Returns these rules with `rule` replacing the calls of the named composite whose definition is named `name`
    /// (i.e., [`CompositeKey::name`]), in place of any rule that they held for that named composite.
    #[inline]
    pub(crate) fn with_named_composite_rule(mut self, name: String, rule: Arc<dyn LoweringRule>) -> Self {
        static NEXT_IDENTITY: AtomicU64 = AtomicU64::new(1);
        Arc::make_mut(&mut self.named_composites).insert(name, rule);
        self.named_composites_identity = NEXT_IDENTITY.fetch_add(1, Ordering::Relaxed);
        self
    }

    /// Returns these rules with `rule` as a built-in rule for the named composite whose definition is named `name`.
    /// Built-in rules are the same in every process, so they keep the identity of the built-in set.
    #[inline]
    pub(crate) fn with_builtin_named_composite_rule(mut self, name: &str, rule: Arc<dyn LoweringRule>) -> Self {
        Arc::make_mut(&mut self.named_composites).insert(name.to_string(), rule);
        self
    }

    /// Only built-in lowering can guarantee that a rule does not inject another native custom call into a module.
    #[inline]
    pub(crate) fn is_builtin(&self) -> bool {
        let builtin = Self::builtin();
        Arc::ptr_eq(&self.operations, &builtin.operations)
            && Arc::ptr_eq(&self.named_composites, &builtin.named_composites)
    }

    /// Returns the rule that lowers the instructions of the operation named `operation_name`, if any.
    #[inline]
    pub(crate) fn get(&self, operation_name: &str) -> Option<&Arc<dyn LoweringRule>> {
        if self.operations.is_empty() { None } else { self.operations.get(operation_name) }
    }

    /// Returns the rule that is registered for the named composite `key`, if any, whether or not it replaces a
    /// particular call (refer to [`Self::replacing_named_composite_rule`]).
    #[inline]
    pub(crate) fn named_composite_rule(&self, key: &CompositeKey) -> Option<&Arc<dyn LoweringRule>> {
        self.named_composites.get(key.name())
    }

    /// Returns whether and how the rule that is registered for the named composite `key` replaces a call with the
    /// provided input and output types when lowering for `target_platform`, which is [`CompositeReplacement::None`]
    /// when no rule is registered for it. Returns the error of [`LoweringRule::replacement`] when the call requires
    /// an implementation that is unavailable for it.
    #[inline]
    pub(crate) fn named_composite_replacement(
        &self,
        key: &CompositeKey,
        input_types: &[Type],
        output_types: &[Type],
        target_platform: Option<&str>,
    ) -> Result<CompositeReplacement, Error> {
        match self.named_composite_rule(key) {
            Some(rule) => rule.replacement(key, input_types, output_types, target_platform),
            None => Ok(CompositeReplacement::None),
        }
    }

    /// Returns the rule that replaces a call of the named composite `key` with the provided input and output types
    /// when lowering for `target_platform`, or [`None`] when the call lowers its body. Returns the error of
    /// [`LoweringRule::replacement`] when the call requires an implementation that is unavailable for it.
    #[inline]
    pub(crate) fn replacing_named_composite_rule(
        &self,
        key: &CompositeKey,
        input_types: &[Type],
        output_types: &[Type],
        target_platform: Option<&str>,
    ) -> Result<Option<&Arc<dyn LoweringRule>>, Error> {
        let Some(rule) = self.named_composite_rule(key) else {
            return Ok(None);
        };
        match rule.replacement(key, input_types, output_types, target_platform)? {
            CompositeReplacement::None => Ok(None),
            CompositeReplacement::Optional | CompositeReplacement::Required => Ok(Some(rule)),
        }
    }

    /// Returns the key under which analyses of a program that depend on what lowering for `target_platform` emits
    /// under these rules are retained (e.g., [`RegionPlacementRequests`](ryft_core::RegionPlacementRequests)). It is
    /// `target_platform` for the built-in rules, and it also names the identity of every other set of rules.
    #[inline]
    pub(crate) fn target_key<'a>(&self, target_platform: &'a str) -> Cow<'a, str> {
        match self.named_composites_identity {
            0 => Cow::Borrowed(target_platform),
            identity => Cow::Owned(format!("{target_platform}#{identity}")),
        }
    }
}

impl Default for LoweringRules {
    /// Returns the built-in rules, which replace the calls of the named composites that this backend implements.
    #[inline]
    fn default() -> Self {
        Self::builtin().clone()
    }
}

impl Debug for LoweringRules {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut operation_names = self.operations.keys().collect::<Vec<_>>();
        operation_names.sort();
        formatter.debug_set().entries(operation_names).finish()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::any::TypeId;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ADD_OPERATION_NAME, ArrayType, DataType, LogicalMesh, MUL_OPERATION_NAME, MeshAxis, MeshAxisType,
        NEG_OPERATION_NAME, Placeholder, ProgramBuilder, TAG_OPERATION_NAME, TagOperation,
    };
    use ryft_mlir::dialects::stable_hlo;
    use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue};

    use crate::lowering::LoweringError;
    use crate::lowering::operations::tests::{
        ExtendedOperation, SquareOperation, TwiceOperation, twice_plus_input_program,
    };
    use crate::lowering::programs::{LoweringOptions, ProgramLoweringExtension};
    use crate::lowering::tests::{neg_branch, test_vector_type, unproject_plain_program};
    use crate::operations::composites::tests::SquareLoweringRule;
    use crate::{Constant, Operation, RuntimeRequirement};

    use super::*;

    /// Returns the built-in rules plus the named square rules used by the CPU and CUDA lowering tests. Clones share
    /// a rule set identity dedicated to these tests so their retained analyses use a separate cache key.
    pub(crate) fn test_lowering_rules() -> LoweringRules {
        static RULES: LazyLock<LoweringRules> = LazyLock::new(|| {
            LoweringRules::default()
                .with_named_composite_rule(
                    "ryft.tests.xla_named_square".to_string(),
                    Arc::new(SquareLoweringRule { platform: "cuda" }),
                )
                .with_named_composite_rule(
                    "ryft.tests.xla_cpu_named_square".to_string(),
                    Arc::new(SquareLoweringRule { platform: "cpu" }),
                )
        });
        RULES.clone()
    }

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
    pub(crate) struct IdentityLoweringRule;

    impl LoweringRule for IdentityLoweringRule {
        fn lower<'b, 'c: 'b, 't: 'c>(
            &self,
            context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            Ok(context.input_values().to_vec())
        }
    }

    /// [`LoweringRule`] that lowers every instruction to a `stablehlo.subtract` of its two inputs.
    struct SubtractLoweringRule;

    impl LoweringRule for SubtractLoweringRule {
        fn lower<'b, 'c: 'b, 't: 'c>(
            &self,
            context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            let inputs = context.input_values();
            let subtract = stable_hlo::subtract(inputs[0], inputs[1], context.location())?;
            let subtract = context.block().append_operation(subtract)?;
            Ok(vec![subtract.result(0).unwrap().as_ref()])
        }
    }

    /// [`LoweringRule`] for a named composite that declines the calls of version 1, replaces those of version 2
    /// optionally and those of version 3 as required, and reports that an implementation of every other version is
    /// unavailable.
    struct VersionedLoweringRule;

    impl LoweringRule for VersionedLoweringRule {
        fn lower<'b, 'c: 'b, 't: 'c>(
            &self,
            context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            Ok(context.input_values().to_vec())
        }

        fn replacement(
            &self,
            key: &CompositeKey,
            input_types: &[Type],
            output_types: &[Type],
            target_platform: Option<&str>,
        ) -> Result<CompositeReplacement, Error> {
            let _ = (input_types, output_types, target_platform);
            match key.version() {
                1 => Ok(CompositeReplacement::None),
                2 => Ok(CompositeReplacement::Optional),
                3 => Ok(CompositeReplacement::Required),
                version => Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: key.name().to_string(),
                    reason: format!("version {version} is unavailable"),
                })),
            }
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
        assert_eq!(program.to_rendered_mlir("main", &LoweringOptions::new()).unwrap(), lowered);

        // A rule that defers to the operation family changes nothing, and a rule for another operation is not used.
        let options = LoweringOptions::new().with_lowering_rule(NEG_OPERATION_NAME, DefaultLoweringRule);
        assert_eq!(program.to_rendered_mlir("main", &options).unwrap(), lowered);
        let options = LoweringOptions::new().with_lowering_rule("add", IdentityLoweringRule);
        assert_eq!(program.to_rendered_mlir("main", &options).unwrap(), lowered);

        // A rule replaces the lowering of the instructions of its operation.
        let options = LoweringOptions::new().with_lowering_rule(NEG_OPERATION_NAME, IdentityLoweringRule);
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
    fn test_lowering_rule_lower_in_downstream_operation_families() {
        // The rule lowers the instruction of the operation that it is registered for, which a nested family of the
        // downstream family holds here, and no other instruction, including the `stablehlo.add` that `twice` emits.
        let options = LoweringOptions::new().with_lowering_rule(ADD_OPERATION_NAME, SubtractLoweringRule);
        assert_eq!(
            twice_plus_input_program().to_rendered_mlir("main", &options).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<3xf32>
                    %1 = stablehlo.subtract %0, %arg0 : tensor<3xf32>
                    return %1 : tensor<3xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_rule_lower_wraps_the_lowering_of_the_operation_family() {
        /// [`LoweringRule`] that negates what the operation family lowers a [`TwiceOperation`] to, and that leaves
        /// the instructions of every other operation as their family lowers them.
        struct NegateTwiceLoweringRule;

        impl LoweringRule for NegateTwiceLoweringRule {
            fn lower<'b, 'c: 'b, 't: 'c>(
                &self,
                context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
            ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
                let outputs = context.lower_default()?;
                if context.operation().project_payload(TypeId::of::<TwiceOperation>()).is_none() {
                    return Ok(outputs);
                }
                let negate = stable_hlo::negate(outputs[0], context.location())?;
                let negate = context.block().append_operation(negate)?;
                Ok(vec![negate.result(0)?.as_ref()])
            }
        }

        // The rule emits what the family lowers the instruction to and then adds to it, for the payload that it
        // recognizes. Registered for another operation as well, it leaves the instructions of that operation alone.
        let options = LoweringOptions::new()
            .with_lowering_rule("twice", NegateTwiceLoweringRule)
            .with_lowering_rule(ADD_OPERATION_NAME, NegateTwiceLoweringRule);
        assert_eq!(
            twice_plus_input_program().to_rendered_mlir("main", &options).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<3xf32>
                    %1 = stablehlo.negate %0 : tensor<3xf32>
                    %2 = stablehlo.add %1, %arg0 : tensor<3xf32>
                    return %2 : tensor<3xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_rule_lower_declares_module_requirements() {
        /// [`LoweringRule`] that lowers a tag to its input, and that declares a runtime requirement named after the
        /// key of the tag and the mesh that it holds as requirements of the module.
        struct TaggedRuntimeLoweringRule(LogicalMesh);

        impl LoweringRule for TaggedRuntimeLoweringRule {
            fn lower<'b, 'c: 'b, 't: 'c>(
                &self,
                context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
            ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
                let context: &dyn LoweringRuleContext<'b, 'c, 't> = context;
                let key = TagOperation::<Type>::key_of(context.operation()).unwrap();
                context.add_runtime_requirement(RuntimeRequirement::new(key, 1)?)?;
                context.require_mesh(&self.0)?;
                assert!(std::ptr::eq(context.mlir_context(), context.block().context()));
                Ok(context.input_values().to_vec())
            }
        }

        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mut builder = ProgramBuilder::<Constant, ExtendedOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let tag = ExtendedOperation::Xla(Box::new(Operation::from(TagOperation::<ArrayType>::new("downstream.tag"))));
        let output = builder.add_instruction(tag, Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let rule = TaggedRuntimeLoweringRule(mesh.clone());
        let module = program
            .to_mlir("main", &LoweringOptions::new().with_lowering_rule(TAG_OPERATION_NAME, rule))
            .unwrap();
        assert_eq!(module.mesh(), Some(&mesh));
        let (stable_hlo, _, requirements) = module.into_parts();
        assert_eq!(requirements.as_ref(), &[RuntimeRequirement::new("downstream.tag", 1).unwrap()]);
        assert_eq!(
            stable_hlo,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
                    return %arg0 : tensor<f32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_lowering_rule_lower_applies_inside_private_functions() {
        // The decomposition of `square` is a program over the operations of this backend, which the module lowers as
        // a private function. The rule lowers its multiplication, although the lowered program is over another family.
        let mut builder = ProgramBuilder::<Constant, ExtendedOperation>::new();
        let input = builder.add_input(test_vector_type(3).into());
        let square = ExtendedOperation::Square(SquareOperation);
        let output = builder.add_instruction(square, Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let options = LoweringOptions::new().with_lowering_rule(MUL_OPERATION_NAME, SubtractLoweringRule);
        assert_eq!(
            program.to_rendered_mlir("main", &options).unwrap(),
            indoc! {r#"
                module {
                  func.func private @downstream.square(%arg0: tensor<3xf32>) -> tensor<3xf32> {
                    %0 = stablehlo.subtract %arg0, %arg0 : tensor<3xf32>
                    return %0 : tensor<3xf32>
                  }
                  func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
                    %0 = stablehlo.composite "downstream.square" %arg0 {decomposition = @downstream.square, version = 1 : i32} : (tensor<3xf32>) -> tensor<3xf32>
                    return %0 : tensor<3xf32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_lowering_rule_replacement() {
        // The default replaces every call, and its body may be substituted for it.
        let key = CompositeKey::new("ryft.tests.rules_named".to_string(), 1);
        let input_types = [Type::from(test_vector_type(3))];
        assert!(matches!(
            DefaultLoweringRule.replacement(&key, &input_types, &input_types, Some("cpu")),
            Ok(CompositeReplacement::Optional),
        ));
        assert!(matches!(DefaultLoweringRule.replacement(&key, &[], &[], None), Ok(CompositeReplacement::Optional)));
    }

    #[test]
    fn test_lowering_rules_builtin() {
        let builtin = LoweringRules::builtin();
        let test_rules = test_lowering_rules();
        assert!(LoweringRules::default().is_builtin());
        assert!(!test_rules.is_builtin());
        for (name, platform) in [("ryft.tests.xla_named_square", "cuda"), ("ryft.tests.xla_cpu_named_square", "cpu")] {
            let key = CompositeKey::new(name, 1);
            assert!(builtin.named_composite_rule(&key).is_none());
            assert!(test_rules.named_composite_rule(&key).is_some());
            assert_ne!(builtin.target_key(platform), test_rules.target_key(platform));
            assert_eq!(test_lowering_rules().target_key(platform), test_rules.target_key(platform));
        }
    }

    #[test]
    fn test_lowering_rules_with_rule() {
        let rules = LoweringRules::default();
        assert!(rules.get("add").is_none());
        let first: Arc<dyn LoweringRule> = Arc::new(DefaultLoweringRule);
        let second: Arc<dyn LoweringRule> = Arc::new(IdentityLoweringRule);

        // A later rule for an operation replaces the earlier one, and clones made before it keep theirs.
        let with_first = rules.clone().with_rule("add".to_string(), Arc::clone(&first));
        assert!(!with_first.is_builtin());
        let with_second = with_first.clone().with_rule("add".to_string(), Arc::clone(&second));
        assert!(rules.get("add").is_none());
        assert!(Arc::ptr_eq(with_first.get("add").unwrap(), &first));
        assert!(Arc::ptr_eq(with_second.get("add").unwrap(), &second));
    }

    #[test]
    fn test_lowering_rules_get() {
        let rule: Arc<dyn LoweringRule> = Arc::new(DefaultLoweringRule);
        let rules = LoweringRules::default().with_rule("add".to_string(), Arc::clone(&rule));
        assert!(Arc::ptr_eq(rules.get("add").unwrap(), &rule));
        assert!(rules.get("mul").is_none());
        assert!(LoweringRules::default().get("add").is_none());
    }

    #[test]
    fn test_lowering_rules_with_named_composite_rule() {
        let key = CompositeKey::new("ryft.tests.rules_named".to_string(), 1);
        let rules = LoweringRules::empty();
        assert!(rules.named_composite_rule(&key).is_none());
        assert!(rules.replacing_named_composite_rule(&key, &[], &[], None).unwrap().is_none());

        // A rule is found by the name of its named composite, and it replaces every call unless it declines some.
        let rule: Arc<dyn LoweringRule> = Arc::new(DefaultLoweringRule);
        let first = rules.clone().with_named_composite_rule("ryft.tests.rules_named".to_string(), Arc::clone(&rule));
        assert!(Arc::ptr_eq(first.named_composite_rule(&key).unwrap(), &rule));
        assert!(Arc::ptr_eq(
            first.replacing_named_composite_rule(&key, &[], &[], Some("cpu")).unwrap().unwrap(),
            &rule,
        ));
        assert!(first.named_composite_rule(&CompositeKey::new("ryft.tests.rules_other".to_string(), 1)).is_none());
        assert!(rules.named_composite_rule(&key).is_none());
    }

    #[test]
    fn test_lowering_rules_named_composite_replacement() {
        let rules = LoweringRules::empty()
            .with_named_composite_rule("ryft.tests.rules_versioned".to_string(), Arc::new(VersionedLoweringRule));
        let replacement = |name: &'static str, version: u32| {
            rules.named_composite_replacement(&CompositeKey::new(name, version), &[], &[], None)
        };

        // The registered rule decides each call, and a named composite without a rule lowers its body.
        assert!(matches!(replacement("ryft.tests.rules_versioned", 1), Ok(CompositeReplacement::None)));
        assert!(matches!(replacement("ryft.tests.rules_versioned", 2), Ok(CompositeReplacement::Optional)));
        assert!(matches!(replacement("ryft.tests.rules_versioned", 3), Ok(CompositeReplacement::Required)));
        assert!(matches!(
            replacement("ryft.tests.rules_versioned", 4),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "ryft.tests.rules_versioned" && reason == "version 4 is unavailable",
        ));
        assert!(matches!(replacement("ryft.tests.rules_other", 2), Ok(CompositeReplacement::None)));
    }

    #[test]
    fn test_lowering_rules_replacing_named_composite_rule() {
        let rule: Arc<dyn LoweringRule> = Arc::new(VersionedLoweringRule);
        let rules = LoweringRules::empty()
            .with_named_composite_rule("ryft.tests.rules_versioned".to_string(), Arc::clone(&rule));
        let replacing = |name: &'static str, version: u32| {
            rules.replacing_named_composite_rule(&CompositeKey::new(name, version), &[], &[], None)
        };

        // Both optional and required replacements use the rule, a declined call and a named composite without a rule
        // use none, and an unavailable implementation reports its error.
        assert!(replacing("ryft.tests.rules_versioned", 1).unwrap().is_none());
        assert!(Arc::ptr_eq(replacing("ryft.tests.rules_versioned", 2).unwrap().unwrap(), &rule));
        assert!(Arc::ptr_eq(replacing("ryft.tests.rules_versioned", 3).unwrap().unwrap(), &rule));
        assert!(matches!(
            replacing("ryft.tests.rules_versioned", 4),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "ryft.tests.rules_versioned" && reason == "version 4 is unavailable",
        ));
        assert!(replacing("ryft.tests.rules_other", 2).unwrap().is_none());
    }

    #[test]
    fn test_lowering_rules_target_key() {
        // The built-in rules retain analyses by the platform alone, and every registration names a set of its own, so
        // that no two sets of rules share an analysis that depends on which calls they replace.
        let rule: Arc<dyn LoweringRule> = Arc::new(DefaultLoweringRule);
        assert_eq!(LoweringRules::empty().target_key("cpu"), "cpu");
        assert_eq!(LoweringRules::default().target_key("cuda"), "cuda");
        let first = LoweringRules::default().with_named_composite_rule("first".to_string(), Arc::clone(&rule));
        let second = first.clone().with_named_composite_rule("second".to_string(), Arc::clone(&rule));
        assert!(first.target_key("cpu").starts_with("cpu#"));
        assert_ne!(first.target_key("cpu"), second.target_key("cpu"));
        assert_eq!(first.clone().target_key("cpu"), first.target_key("cpu"));

        // A rule for an operation does not change which named composite calls are replaced.
        let with_operation_rule = first.clone().with_rule("add".to_string(), rule);
        assert_eq!(with_operation_rule.target_key("cpu"), first.target_key("cpu"));
    }

    #[test]
    fn test_lowering_rules_debug() {
        let rules = LoweringRules::default()
            .with_rule("mul".to_string(), Arc::new(DefaultLoweringRule))
            .with_rule("add".to_string(), Arc::new(IdentityLoweringRule));
        assert_eq!(format!("{rules:?}"), r#"{"add", "mul"}"#);
        assert_eq!(format!("{:?}", LoweringRules::default()), "{}");
    }
}
