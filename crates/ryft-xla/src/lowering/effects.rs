use ryft_core::{EffectClass, EffectClasses};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, BlockRef, LocationRef, Operation, Value, ValueRef};

use crate::Error;

/// Per-class StableHLO tokens owned by one lowering scope. Ordered assertions and ordered I/O intentionally use
/// independent chains. This preserves program order within each observable class without introducing an ordering
/// relationship between unrelated classes. Unordered I/O has no token slot. Region input guards are the exception,
/// because input validation must precede every operation in the invoked region, so their lowering joins the assertion
/// chain into the ordered I/O chain.
#[derive(Copy, Clone, Default)]
pub(crate) struct EffectTokens<'b, 'c: 'b, 't: 'c> {
    /// Current ordered assertion token, created lazily by the first runtime assertion in this scope.
    ordered_assertion: Option<ValueRef<'b, 'c, 't>>,

    /// Current ordered I/O token, created lazily by the first ordered I/O operation in this scope.
    ordered_io: Option<ValueRef<'b, 'c, 't>>,
}

impl<'b, 'c: 'b, 't: 'c> EffectTokens<'b, 'c, 't> {
    /// Returns the current token for `effect_class`. Both ordered I/O classes share the ordered I/O slot, because they
    /// form one ordering domain on any given device and differ only in whether that order also spans devices.
    #[inline]
    pub(crate) fn get(&self, effect_class: EffectClass) -> Option<ValueRef<'b, 'c, 't>> {
        match effect_class {
            EffectClass::OrderedState => unreachable!("ordered state effects must be discharged before XLA lowering"),
            EffectClass::OrderedAssertion => self.ordered_assertion,
            EffectClass::OrderedIo | EffectClass::DeviceOrderedIo => self.ordered_io,
            EffectClass::UnorderedIo => None,
        }
    }

    /// Returns the current token for `effect_class`, starting its chain with a zero-operand `stablehlo.after_all` in
    /// `block` if this scope has no token for that class yet. Nested computations thread the active chains to preserve
    /// ordering within the execution. The public function omits the final tokens from its results because the custom
    /// calls themselves are marked as having side effects.
    pub(crate) fn get_or_create(
        &mut self,
        effect_class: EffectClass,
        block: &mut BlockRef<'b, 'c, 't>,
        location: LocationRef<'c, 't>,
    ) -> Result<ValueRef<'b, 'c, 't>, Error> {
        if let Some(token) = self.get(effect_class) {
            return Ok(token);
        }
        let created = block.append_operation(stable_hlo::after_all::<ValueRef, _>(&[], location)?)?;
        let created = created.result(0).unwrap().as_ref();
        self.set(effect_class, created);
        Ok(created)
    }

    /// Returns the current ordered assertion token, created lazily by the first runtime assertion in this scope.
    #[inline]
    pub(crate) fn ordered_assertion(&self) -> Option<ValueRef<'b, 'c, 't>> {
        self.ordered_assertion
    }

    /// Replaces the current token for one ordered effect class.
    #[inline]
    pub(crate) fn set(&mut self, effect_class: EffectClass, token: ValueRef<'b, 'c, 't>) {
        match effect_class {
            EffectClass::OrderedState => unreachable!("ordered state effects must be discharged before XLA lowering"),
            EffectClass::OrderedAssertion => self.ordered_assertion = Some(token),
            EffectClass::OrderedIo | EffectClass::DeviceOrderedIo => self.ordered_io = Some(token),
            EffectClass::UnorderedIo => panic!("unordered effects do not have token slots"),
        }
    }
}

/// Provides support for XLA lowering of the ordered effect classes in an [`EffectClasses`] set.
pub(crate) trait EffectClassesExtension {
    /// Returns the effect classes with StableHLO token slots, in canonical argument and result order. Both ordered I/O
    /// classes share the [`EffectClass::OrderedIo`] slot. Threading the assertion slot also threads that I/O slot,
    /// because a region input guard joins its assertion token into the I/O chain. [`EffectClass::OrderedState`] has
    /// no slot because XLA lowering rejects unresolved state at module entry.
    fn threaded_token_classes(self) -> impl Iterator<Item = EffectClass>;
}

impl EffectClassesExtension for EffectClasses {
    fn threaded_token_classes(self) -> impl Iterator<Item = EffectClass> {
        // A new effect class gets no token slot until explicitly listed here. The exhaustive matches in
        // `EffectTokens::get` and `EffectTokens::set` require an explicit slot decision for each new class.
        let ordered_io = self.contains(EffectClass::OrderedIo)
            || self.contains(EffectClass::DeviceOrderedIo)
            || self.contains(EffectClass::OrderedAssertion);
        self.contains(EffectClass::OrderedAssertion)
            .then_some(EffectClass::OrderedAssertion)
            .into_iter()
            .chain(ordered_io.then_some(EffectClass::OrderedIo))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_effect_classes_threaded_token_classes() {
        let classes = |effects: EffectClasses| effects.threaded_token_classes().collect::<Vec<_>>();
        let ordered_io = EffectClasses::single(EffectClass::OrderedIo);

        // Unordered I/O and ordered state have no token slot, the latter because lowering rejects unresolved state.
        assert_eq!(classes(EffectClasses::NONE), vec![]);
        assert_eq!(classes(EffectClasses::single(EffectClass::UnorderedIo)), vec![]);
        assert_eq!(classes(EffectClasses::single(EffectClass::OrderedState)), vec![]);

        // Both ordered I/O classes share the ordered I/O slot.
        assert_eq!(classes(ordered_io), vec![EffectClass::OrderedIo]);
        assert_eq!(classes(EffectClasses::single(EffectClass::DeviceOrderedIo)), vec![EffectClass::OrderedIo]);
        assert_eq!(
            classes(ordered_io.union(EffectClasses::single(EffectClass::DeviceOrderedIo))),
            vec![EffectClass::OrderedIo],
        );

        // The assertion token precedes the ordered I/O token, and threading it also threads the ordered I/O slot.
        assert_eq!(
            classes(EffectClasses::single(EffectClass::OrderedAssertion)),
            vec![EffectClass::OrderedAssertion, EffectClass::OrderedIo],
        );
        assert_eq!(
            classes(ordered_io.union(EffectClasses::single(EffectClass::OrderedAssertion))),
            vec![EffectClass::OrderedAssertion, EffectClass::OrderedIo],
        );
    }
}
