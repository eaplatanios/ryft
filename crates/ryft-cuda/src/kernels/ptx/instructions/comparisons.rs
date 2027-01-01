//! Comparisons that produce predicates and selection between two values.

use crate::kernels::ptx::instructions::{InputKind, InstructionFamily, Operand, Operation};
use crate::kernels::ptx::types::{Element, ElementType, Ordered, RegisterClass};
use crate::kernels::ptx::values::{IntoValue, Predicate, Value};

/// Relation between two values.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Relation {
    /// Equal values.
    Equal,

    /// Different values, which includes any comparison with NaN.
    NotEqual,

    /// The first value is smaller.
    LessThan,

    /// The first value is smaller or equal.
    LessThanOrEqual,

    /// The first value is larger.
    GreaterThan,

    /// The first value is larger or equal.
    GreaterThanOrEqual,
}

/// Comparison or selection.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ComparisonOperation {
    /// Predicate that holds if two values of the element type are related.
    Compare(Relation, ElementType),

    /// First value if the predicate in third position holds and otherwise the second value.
    Select(RegisterClass),
}

impl InstructionFamily for ComparisonOperation {
    fn inputs(&self) -> Vec<InputKind> {
        match self {
            Self::Compare(_, r#type @ (ElementType::F16 | ElementType::BF16)) => {
                vec![InputKind::Register(r#type.register_class()); 2]
            }
            Self::Compare(_, r#type) => vec![InputKind::Value(r#type.register_class()); 2],
            Self::Select(class) => {
                vec![InputKind::Value(*class), InputKind::Value(*class), InputKind::Register(RegisterClass::Predicate)]
            }
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        vec![match self {
            Self::Compare(_, _) => RegisterClass::Predicate,
            Self::Select(class) => *class,
        }]
    }

    fn mnemonic(&self) -> String {
        match self {
            Self::Compare(relation, r#type) => {
                let relation = match relation {
                    Relation::Equal => "eq",
                    Relation::NotEqual if r#type.is_integer() => "ne",
                    Relation::NotEqual => "neu",
                    Relation::LessThan => "lt",
                    Relation::LessThanOrEqual => "le",
                    Relation::GreaterThan => "gt",
                    Relation::GreaterThanOrEqual => "ge",
                };
                format!("setp.{relation}.{type}")
            }
            Self::Select(class) => format!("selp.{}", class.name()),
        }
    }
}

impl<'k, T: Ordered> Value<'k, T> {
    /// Returns whether both values are equal. NaN differs from every value.
    #[track_caller]
    pub fn equal(self, other: impl IntoValue<'k, T>) -> Predicate<'k> {
        self.compare(Relation::Equal, other.into_value(self.kernel()))
    }

    /// Returns whether the values differ, which holds for any comparison with NaN.
    #[track_caller]
    pub fn not_equal(self, other: impl IntoValue<'k, T>) -> Predicate<'k> {
        self.compare(Relation::NotEqual, other.into_value(self.kernel()))
    }

    /// Returns whether this value is smaller than `other`.
    #[track_caller]
    pub fn less_than(self, other: impl IntoValue<'k, T>) -> Predicate<'k> {
        self.compare(Relation::LessThan, other.into_value(self.kernel()))
    }

    /// Returns whether this value is smaller than or equal to `other`.
    #[track_caller]
    pub fn less_than_or_equal(self, other: impl IntoValue<'k, T>) -> Predicate<'k> {
        self.compare(Relation::LessThanOrEqual, other.into_value(self.kernel()))
    }

    /// Returns whether this value is larger than `other`.
    #[track_caller]
    pub fn greater_than(self, other: impl IntoValue<'k, T>) -> Predicate<'k> {
        self.compare(Relation::GreaterThan, other.into_value(self.kernel()))
    }

    /// Returns whether this value is larger than or equal to `other`.
    #[track_caller]
    pub fn greater_than_or_equal(self, other: impl IntoValue<'k, T>) -> Predicate<'k> {
        self.compare(Relation::GreaterThanOrEqual, other.into_value(self.kernel()))
    }

    /// Records one comparison.
    #[track_caller]
    fn compare(self, relation: Relation, other: Self) -> Predicate<'k> {
        let operation = ComparisonOperation::Compare(relation, T::TYPE);
        self.kernel()
            .record_predicate(Operation::Comparison(operation), vec![self.operand(), other.operand()])
    }
}

impl<'k> Predicate<'k> {
    /// Returns `accepted` if this predicate holds and `rejected` otherwise. Both values are computed in either case.
    /// Use [`KernelBuilder::when_else`](crate::kernels::ptx::KernelBuilder::when_else) to skip work.
    #[track_caller]
    pub fn select<T: Element>(self, accepted: impl IntoValue<'k, T>, rejected: impl IntoValue<'k, T>) -> Value<'k, T> {
        let kernel = self.kernel();
        let (accepted, rejected) = (accepted.into_value(kernel).operand(), rejected.into_value(kernel).operand());

        // PTX selects on a predicate register, so a complement exchanges the two sides instead.
        let (first, second, predicate) = match self.operand() {
            Operand::Predicate { register, negated: true } => {
                (rejected, accepted, Operand::Predicate { register, negated: false })
            }
            predicate => (accepted, rejected, predicate),
        };
        let operation = ComparisonOperation::Select(T::TYPE.register_class());
        kernel.record_value(Operation::Comparison(operation), vec![first, second, predicate])
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::instructions;
    use crate::kernels::ptx::types::BF16;

    #[test]
    fn test_comparison_operation_print() {
        let ptx = instructions(|_, data, sink| {
            let [a, b] = data.load_vector();
            let c = data.cast::<f32>().load();
            let d = data.cast::<BF16>().load();
            sink.keep((a.equal(b), a.not_equal(1), a.less_than(b), a.less_than_or_equal(b)));
            sink.keep((a.reinterpret::<i32>().greater_than(-1), a.greater_than_or_equal(b)));
            sink.keep((c.equal(1.0), c.not_equal(0.0), d.less_than(BF16::from_bits(0x3f80))));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                ld.global.b32 %r3, [%rd2];
                ld.global.b16 %rs1, [%rd2];
                setp.eq.u32 %p1, %r1, %r2;
                setp.ne.u32 %p2, %r1, 1;
                setp.lt.u32 %p3, %r1, %r2;
                setp.le.u32 %p4, %r1, %r2;
                setp.gt.s32 %p5, %r1, -1;
                setp.ge.u32 %p6, %r1, %r2;
                setp.eq.f32 %p7, %r3, 0f3f800000;
                setp.neu.f32 %p8, %r3, 0f00000000;
                mov.b16 %rs2, 0x3f80;
                setp.lt.bf16 %p9, %rs1, %rs2;
            "},
        );
    }

    #[test]
    fn test_predicate_select() {
        let ptx = instructions(|k, data, sink| {
            let [a, b] = data.load_vector();
            let predicate = a.less_than(b);
            sink.keep((predicate.select(a, 7), predicate.select(1.0f32, 2.0), predicate.select(1u64, 2)));

            // A complement exchanges the sides, and known predicates still need a register.
            sink.keep(((!predicate).select(a, 7), k.predicate(true).select(a, b)));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                setp.lt.u32 %p1, %r1, %r2;
                selp.b32 %r3, %r1, 7, %p1;
                selp.b32 %r4, 0f3f800000, 0f40000000, %p1;
                selp.b64 %rd3, 1, 2, %p1;
                selp.b32 %r5, 7, %r1, %p1;
                mov.pred %p2, 1;
                selp.b32 %r6, %r1, %r2, %p2;
            "},
        );
    }
}
