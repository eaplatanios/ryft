//! Data dependencies shared by schedule authors and the compiler. An instruction index identifies a producer
//! within one region. Its inputs can depend on the loop that attached the region, so traversals stay local.

use ryft_core::{ArrayIrOperation, ArrayOperation, AtomId, Instruction};
use ryft_kernels::{KernelExtension, KernelOperation};

/// Indexes each output of a verified region, including both outputs of a quantization. Inputs and constants
/// have no producer. The index borrows no program data and does not depend on the choice of GPU operation.
#[derive(Debug)]
pub(crate) struct Producers(Vec<Option<usize>>);

impl Producers {
    /// Builds the index once, in instruction order.
    pub(crate) fn new<Extension: KernelExtension>(
        atoms: usize,
        instructions: &[Instruction<KernelOperation<Extension>>],
    ) -> Self {
        let mut producers = vec![None; atoms];
        for (index, instruction) in instructions.iter().enumerate() {
            for output in instruction.outputs() {
                producers[output.index()] = Some(index);
            }
        }
        Self(producers)
    }

    /// Returns the instruction that defines `value` in this region.
    pub(crate) fn get(&self, value: AtomId) -> Option<usize> {
        self.0[value.index()]
    }

    /// Finds the addition that updates a loop input and the value added to it. A product schedule must still
    /// check that this value comes from a product it can issue.
    pub(crate) fn addition<Extension: KernelExtension>(
        &self,
        instructions: &[Instruction<KernelOperation<Extension>>],
        input: AtomId,
        output: AtomId,
    ) -> Option<(usize, AtomId)> {
        let index = self.get(output)?;
        let add = &instructions[index];
        let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))) = add.operation() else {
            return None;
        };

        match add.inputs() {
            [left, right] if *left == input => Some((index, *right)),
            [left, right] if *right == input => Some((index, *left)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::gpu::tests::projection_definition;

    use super::*;

    #[test]
    fn test_producers_get() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let region = definition.body().entry_region_ref();
        let producers = Producers::new(region.atoms().len(), region.instructions());
        let positions = region
            .instructions()
            .iter()
            .enumerate()
            .flat_map(|(index, instruction)| instruction.outputs().iter().map(move |&output| (output, index)))
            .collect::<Vec<_>>();
        assert!(!positions.is_empty());
        for (output, index) in positions {
            assert_eq!(producers.get(output), Some(index));
        }

        // Parameters enter the region without an instruction.
        assert!(!region.input_ids().is_empty());
        for &input in region.input_ids() {
            assert_eq!(producers.get(input), None);
        }
    }

    #[test]
    fn test_producers_addition() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let body = definition.body();
        let step = body
            .entry_region_ref()
            .instructions()
            .iter()
            .find(|instruction| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .unwrap();
        let region = body.region_ref(step.regions()[1]).unwrap();
        let instructions = region.instructions();
        let producers = Producers::new(region.atoms().len(), instructions);

        // Each carry that an addition updates reports that addition and the value added to the old carry.
        let mut additions = 0;
        for (&input, &output) in region.input_ids().iter().zip(region.output_ids()) {
            let Some((index, contribution)) = producers.addition(instructions, input, output) else { continue };
            additions += 1;
            assert_eq!(producers.get(output), Some(index));
            assert!(matches!(
                instructions[index].operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))),
            ));
            let inputs = instructions[index].inputs();
            assert!(inputs == [input, contribution] || inputs == [contribution, input]);

            // The addition does not update a value that it does not read.
            assert_eq!(producers.addition(instructions, output, output), None);
        }
        assert_eq!(additions, 2);

        // An output of another kind of instruction is not an update.
        let product = instructions
            .iter()
            .find(|instruction| {
                matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))),
                )
            })
            .unwrap();
        assert_eq!(producers.addition(instructions, product.inputs()[0], product.outputs()[0]), None);
    }
}
