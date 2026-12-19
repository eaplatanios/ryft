use std::borrow::Cow;
use std::marker::PhantomData;
use std::ops::{Add, Mul};

use ryft::{
    DataType, Parameter, ParameterError, ParameterParameterizedFamily, ParameterPath, Parameterized, Placeholder,
    Typed, VecParameterizedFamily,
};

/// Helper for asserting that a [`Parameterized`] type has a specific [`Parameterized::ParameterStructure`] type.
fn assert_parameter_structure_type<P: Parameter, T: Parameterized<P, ParameterStructure = S>, S>() {}

#[test]
fn test_simple_struct() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct Struct<P: Parameter> {
        p_0: P,
        p_1: P,
        np_0: (usize, usize),
        np_1: u64,
    }

    let np_0 = (4usize, 2usize);
    let np_1 = 42u64;
    let mut value = Struct { p_0: 4usize, p_1: 2usize, np_0, np_1 };
    let structure = Struct { p_0: Placeholder, p_1: Placeholder, np_0, np_1 };
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 2, paths: None });

    assert_parameter_structure_type::<usize, Struct<usize>, Struct<Placeholder>>();
    assert_eq!(value.parameter_count(), 2);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4usize, &2usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 4usize, &mut 2usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![4usize, 2usize]);
    assert_eq!(Struct::from_parameters(structure.clone(), Vec::<usize>::new()), missing_parameters_error);
    assert_eq!(
        Struct::from_parameters(structure.clone(), vec![4i64, 2i64]),
        Ok(Struct { p_0: 4i64, p_1: 2i64, np_0, np_1 }),
    );
    assert_eq!(Struct::from_parameters(structure, [0usize; 10]), Err(ParameterError::UnusedParameters { paths: None }));

    value.parameters_mut().for_each(|parameter| *parameter *= 2);
    assert_eq!(value, Struct { p_0: 8usize, p_1: 4usize, np_0, np_1 })
}

#[test]
fn test_simple_struct_with_i_and_p_generics() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct Struct<I, P: Parameter> {
        input: I,
        values: Vec<P>,
    }

    let value = Struct { input: "metadata", values: vec![1_i32, 2_i32] };
    let structure = value.parameter_structure();
    let reparameterized = Struct::from_parameters(structure, [3_i64, 4_i64]).unwrap();
    assert_eq!(reparameterized, Struct { input: "metadata", values: vec![3_i64, 4_i64] });
}

#[test]
fn test_struct_with_parameterized_generics() {
    #[derive(Clone, Debug, PartialEq, Eq, Parameterized)]
    struct State<P: Parameter, S: Parameterized<P>, I, M>
    where
        I: ryft::Parameterized<P>,
    {
        count: P,
        moments: Vec<S>,
        inner: (I, M),
    }

    // The metadata has the same type as a leaf but no `Parameterized<P>` bound.
    let state = State { count: 1i32, moments: vec![(2i32, 3i32)], inner: ([4i32], 5i32) };
    let structure = state.parameter_structure();
    assert_eq!(
        structure,
        State { count: Placeholder, moments: vec![(Placeholder, Placeholder)], inner: ([Placeholder], 5i32) },
    );
    let mapped = state.map_parameters(i64::from).unwrap();
    assert_eq!(mapped, State { count: 1i64, moments: vec![(2i64, 3i64)], inner: ([4i64], 5i32) });
    assert_eq!(mapped.parameter_structure(), structure);
}

#[test]
fn test_struct_with_generic_family() {
    #[derive(Clone, Debug, PartialEq, Eq, Parameterized)]
    struct Moment<P: Parameter>(P);

    #[derive(Clone, Debug, PartialEq, Eq, Parameterized)]
    struct State<P: Parameter, S: Parameterized<P, Family = F>, F> {
        count: P,
        moment: S,
    }

    let state = State { count: 1i32, moment: Moment(2i32) };
    let mapped: State<i64, Moment<i64>, Moment<Placeholder>> = state.map_parameters(i64::from).unwrap();
    assert_eq!(mapped, State { count: 1i64, moment: Moment(2i64) });
}

#[test]
fn test_struct_with_concrete_and_inferred_families() {
    #[derive(Clone, Debug, PartialEq, Eq, Parameterized)]
    struct State<P: Parameter, S, I: Parameterized<P>>
    where
        S: ryft::Parameterized<P, Family = VecParameterizedFamily<ParameterParameterizedFamily>>,
    {
        count: P,
        values: S,
        inner: I,
    }

    let state = State { count: 1i32, values: vec![2i32, 3], inner: [4i32] };
    let structure = state.parameter_structure();
    assert_eq!(structure, State { count: Placeholder, values: vec![Placeholder, Placeholder], inner: [Placeholder] });
    let rebuilt = State::from_parameters(structure, [5i64, 6, 7, 8]);
    assert_eq!(rebuilt, Ok(State { count: 5i64, values: vec![6i64, 7], inner: [8i64] }));
}

#[test]
fn test_nested_structure_with_inherent_methods() {
    #[derive(Clone, Parameterized)]
    struct Inner<P: Parameter, S: Parameterized<P>>(P, S);

    // Traversal must always use the trait, even when an accessor has the same name and return type.
    #[allow(dead_code)]
    impl<P: Parameter, S: Parameterized<P>> Inner<P, S> {
        fn parameter_count(&self) -> usize {
            0
        }

        fn paths(&self) -> Vec<ParameterPath> {
            Vec::new()
        }

        fn parameter_structure(&self) {}
    }

    #[derive(Clone, Parameterized)]
    struct Outer<P: Parameter, S: Parameterized<P>>(Inner<P, S>);

    let value = Outer(Inner(1i32, vec![2i32]));
    assert_eq!(value.parameter_count(), 2);
    assert_eq!(value.paths().len(), 5);
    assert_eq!(value.map_parameters(i64::from).unwrap().into_parameters().collect::<Vec<_>>(), [1i64, 2]);
}

#[test]
fn test_struct_with_parameterized_marker() {
    #[derive(Clone, Debug, PartialEq, Eq, Parameterized)]
    struct Trace<P: Parameter, S: Parameterized<P>> {
        trace: S,
        leaf: PhantomData<fn() -> P>,
    }

    let value = Trace::<i32, _> { trace: vec![1i32], leaf: PhantomData };
    let trace = ParameterPath::root().field("trace");
    assert_eq!(value.paths(), [ParameterPath::root(), trace.clone(), trace.index(0)]);
    assert_eq!(value.map_parameters(i64::from).unwrap(), Trace::<i64, _> { trace: vec![1i64], leaf: PhantomData });
}

#[test]
fn test_tuple_struct() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    #[ryft(crate = "ryft")]
    struct TupleStruct<P: Parameter>(P, P, (usize, usize), u64);

    let np_0 = (4usize, 2usize);
    let np_1 = 42u64;
    let mut value = TupleStruct(4usize, 2usize, np_0, np_1);
    let structure = TupleStruct(Placeholder, Placeholder, np_0, np_1);
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 2, paths: None });

    assert_parameter_structure_type::<usize, TupleStruct<usize>, TupleStruct<Placeholder>>();
    assert_eq!(value.parameter_count(), 2);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4usize, &2usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 4usize, &mut 2usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![4usize, 2usize]);
    assert_eq!(TupleStruct::from_parameters(structure.clone(), Vec::<usize>::new()), missing_parameters_error);
    assert_eq!(
        TupleStruct::from_parameters(structure.clone(), vec![4i64, 2i64]),
        Ok(TupleStruct(4i64, 2i64, np_0, np_1)),
    );
    assert_eq!(
        TupleStruct::from_parameters(structure, [0usize; 10]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );
}

#[test]
fn test_struct_with_nested_tuples_and_options() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct StructWithNestedTuples<P: Parameter> {
        p_0: P,
        p_1: (usize, (i32, P, i64, P)),
        np_0: (usize, usize),
        np_1: u64,
    }

    let np_0 = (4usize, 2usize);
    let np_1 = 42u64;
    let mut value = StructWithNestedTuples { p_0: 4usize, p_1: (0usize, (-1i32, 2usize, -42i64, 0usize)), np_0, np_1 };
    let structure = StructWithNestedTuples {
        p_0: Placeholder,
        p_1: (0usize, (-1i32, Placeholder, -42i64, Placeholder)),
        np_0,
        np_1,
    };
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 3, paths: None });

    assert_eq!(value.parameter_count(), 3);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4usize, &2usize, &0usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 4usize, &mut 2usize, &mut 0usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![4usize, 2usize, 0usize]);
    assert_eq!(
        StructWithNestedTuples::from_parameters(structure.clone(), Vec::<usize>::new()),
        missing_parameters_error,
    );
    assert_eq!(
        StructWithNestedTuples::from_parameters(structure.clone(), vec![4i64, 2i64, 0i64]),
        Ok(StructWithNestedTuples { p_0: 4i64, p_1: (0usize, (-1i32, 2i64, -42i64, 0i64)), np_0, np_1 }),
    );
    assert_eq!(
        StructWithNestedTuples::from_parameters(structure, [0usize; 10]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );

    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct StructWithNestedOption<P: Parameter> {
        p_0: Option<(usize, (i32, P, i64, P))>,
        np_0: (usize, usize),
        np_1: u64,
    }

    let mut value = StructWithNestedOption { p_0: Some((0usize, (-1i32, 2usize, -42i64, 0usize))), np_0, np_1 };
    let structure =
        StructWithNestedOption { p_0: Some((0usize, (-1i32, Placeholder, -42i64, Placeholder))), np_0, np_1 };
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 2, paths: None });

    assert_eq!(value.parameter_count(), 2);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&2usize, &0usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 2usize, &mut 0usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![2usize, 0usize]);
    assert_eq!(
        value.paths(),
        vec![
            ParameterPath::root(),
            ParameterPath::root().field("p_0"),
            ParameterPath::root().field("p_0").tuple_index(0),
            ParameterPath::root().field("p_0").tuple_index(0).tuple_index(1),
            ParameterPath::root().field("p_0").tuple_index(0).tuple_index(1).tuple_index(1),
            ParameterPath::root().field("p_0").tuple_index(0).tuple_index(1).tuple_index(3),
        ],
    );
    assert_eq!(
        StructWithNestedOption::from_parameters(structure.clone(), Vec::<usize>::new()),
        missing_parameters_error,
    );
    assert_eq!(
        StructWithNestedOption::from_parameters(structure.clone(), vec![4i64, 2i64]),
        Ok(StructWithNestedOption { p_0: Some((0usize, (-1i32, 4i64, -42i64, 2i64))), np_0, np_1 }),
    );
    assert_eq!(
        StructWithNestedOption::from_parameters(structure, [0usize; 10]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );

    let value = StructWithNestedOption::<usize> { p_0: None, np_0, np_1 };
    let structure = StructWithNestedOption::<Placeholder> { p_0: None, np_0, np_1 };
    assert_eq!(value.parameter_count(), 0);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), Vec::<&usize>::new());
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), Vec::<usize>::new());
    assert_eq!(value.paths(), vec![ParameterPath::root(), ParameterPath::root().field("p_0")]);
    assert_eq!(
        StructWithNestedOption::from_parameters(structure.clone(), Vec::<i64>::new()),
        Ok(StructWithNestedOption::<i64> { p_0: None, np_0, np_1 }),
    );
    assert_eq!(
        StructWithNestedOption::from_parameters(structure, [0usize; 10]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );

    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct StructWithOptionalParameter<P: Parameter> {
        required: P,
        optional: Option<P>,
    }

    let mut value = StructWithOptionalParameter { required: 2usize, optional: Some(4usize) };
    let structure = StructWithOptionalParameter { required: Placeholder, optional: Some(Placeholder) };
    assert_eq!(value.parameter_count(), 2);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&2usize, &4usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 2usize, &mut 4usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![2usize, 4usize]);
    assert_eq!(value.named_parameters().map(|(_, value)| *value).collect::<Vec<_>>(), vec![2usize, 4usize]);
    assert_eq!(value.named_parameters_mut().map(|(_, value)| *value).collect::<Vec<_>>(), vec![2usize, 4usize],);
    assert_eq!(value.clone().into_named_parameters().map(|(_, value)| value).collect::<Vec<_>>(), vec![2usize, 4usize],);
    assert_eq!(
        value.paths(),
        vec![
            ParameterPath::root(),
            ParameterPath::root().field("required"),
            ParameterPath::root().field("optional"),
            ParameterPath::root().field("optional").tuple_index(0)
        ],
    );
    assert_eq!(
        StructWithOptionalParameter::from_parameters(structure, vec![3i64, 5i64]),
        Ok(StructWithOptionalParameter { required: 3i64, optional: Some(5i64) }),
    );

    let value = StructWithOptionalParameter { required: 2usize, optional: None };
    let structure = StructWithOptionalParameter { required: Placeholder, optional: None };
    assert_eq!(value.parameter_count(), 1);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&2usize]);
    assert_eq!(value.named_parameters().map(|(_, value)| *value).collect::<Vec<_>>(), vec![2usize]);
    assert_eq!(
        value.paths(),
        vec![ParameterPath::root(), ParameterPath::root().field("required"), ParameterPath::root().field("optional")]
    );
    assert_eq!(
        StructWithOptionalParameter::from_parameters(structure, vec![3i64]),
        Ok(StructWithOptionalParameter { required: 3i64, optional: None }),
    );
}

#[test]
fn test_struct_with_nested_struct() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct Struct<P: Parameter + Clone> {
        p_0: P,
        p_1: P,
        np_0: (usize, usize),
        np_1: u64,
    }

    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct StructWithNestedStruct<P: Parameter>
    where
        P: Clone,
    {
        p_0: P,
        p_1: (usize, (i32, P, i64, Struct<P>)),
        np_0: (usize, usize),
        np_1: u64,
    }

    let np_0 = (4usize, 2usize);
    let np_1 = 42u64;
    let mut value = StructWithNestedStruct {
        p_0: 4usize,
        p_1: (0usize, (-1i32, 2usize, -42i64, Struct { p_0: 4usize, p_1: 2usize, np_0, np_1 })),
        np_0,
        np_1,
    };
    let structure = StructWithNestedStruct {
        p_0: Placeholder,
        p_1: (0usize, (-1i32, Placeholder, -42i64, Struct { p_0: Placeholder, p_1: Placeholder, np_0, np_1 })),
        np_0,
        np_1,
    };
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 4, paths: None });

    assert_eq!(value.parameter_count(), 4);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4usize, &2usize, &4usize, &2usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 4usize, &mut 2usize, &mut 4usize, &mut 2usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![4usize, 2usize, 4usize, 2usize]);
    assert_eq!(
        StructWithNestedStruct::from_parameters(structure.clone(), Vec::<usize>::new()),
        missing_parameters_error,
    );
    assert_eq!(
        StructWithNestedStruct::from_parameters(structure.clone(), vec![-4i64, -2i64, 4i64, 2i64]),
        Ok(StructWithNestedStruct {
            p_0: -4i64,
            p_1: (0usize, (-1i32, -2i64, -42i64, Struct { p_0: 4i64, p_1: 2i64, np_0, np_1 })),
            np_0,
            np_1,
        })
    );
    assert_eq!(
        StructWithNestedStruct::from_parameters(structure, [0usize; 10]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );
}

#[test]
fn test_empty_struct() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct EmptyStruct<P: Parameter> {
        _p: PhantomData<P>,
    }

    let mut value = EmptyStruct { _p: PhantomData::<usize> };
    let structure = EmptyStruct { _p: PhantomData::<Placeholder> };

    assert_eq!(value.parameter_count(), 0);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), Vec::<&usize>::new());
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), Vec::<&mut usize>::new());
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), Vec::<usize>::new());
    assert_eq!(value.paths(), vec![ParameterPath::root(), ParameterPath::root().field("_p")]);
    assert_eq!(
        EmptyStruct::from_parameters(structure.clone(), Vec::<i64>::new()),
        Ok(EmptyStruct { _p: PhantomData::<i64> }),
    );
    assert_eq!(
        EmptyStruct::from_parameters(structure, vec![4i64, 2i64]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );
}

#[test]
fn test_non_empty_struct_with_no_parameters() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct NonEmptyStruct<P: Parameter> {
        np_0: (usize, usize),
        np_1: u64,
        _p: PhantomData<P>,
    }

    let np_0 = (4usize, 2usize);
    let np_1 = 42u64;
    let mut value = NonEmptyStruct { np_0, np_1, _p: PhantomData::<usize> };
    let structure = NonEmptyStruct { np_0, np_1, _p: PhantomData::<Placeholder> };

    assert_eq!(value.parameter_count(), 0);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), Vec::<&usize>::new());
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), Vec::<&mut usize>::new());
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), Vec::<usize>::new());
    assert_eq!(value.paths(), vec![ParameterPath::root(), ParameterPath::root().field("_p")]);
    assert_eq!(
        NonEmptyStruct::from_parameters(structure.clone(), Vec::<i64>::new()),
        Ok(NonEmptyStruct { np_0, np_1, _p: PhantomData::<i64> }),
    );
    assert_eq!(
        NonEmptyStruct::from_parameters(structure, vec![4usize, 2usize]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );
}

#[test]
fn test_struct_with_empty_containers() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct StructWithEmptyContainers<P: Parameter> {
        p_0: P,
        p_1: Vec<P>,
        p_2: (usize, Vec<P>),
        p_3: Option<Vec<P>>,
        np_0: u64,
    }

    // The node paths include the paths of all containers, including the containers without leaves.
    let value = StructWithEmptyContainers { p_0: 1usize, p_1: vec![2], p_2: (3, vec![4]), p_3: Some(vec![5]), np_0: 6 };
    assert_eq!(
        value.parameter_paths().map(|path| path.to_string()).collect::<Vec<_>>(),
        vec!["$.p_0", "$.p_1[0]", "$.p_2.1[0]", "$.p_3.0[0]"],
    );
    assert_eq!(
        value.paths(),
        vec![
            ParameterPath::root(),
            ParameterPath::root().field("p_0"),
            ParameterPath::root().field("p_1"),
            ParameterPath::root().field("p_1").index(0),
            ParameterPath::root().field("p_2"),
            ParameterPath::root().field("p_2").tuple_index(1),
            ParameterPath::root().field("p_2").tuple_index(1).index(0),
            ParameterPath::root().field("p_3"),
            ParameterPath::root().field("p_3").tuple_index(0),
            ParameterPath::root().field("p_3").tuple_index(0).index(0),
        ],
    );
    let value = StructWithEmptyContainers { p_0: 1usize, p_1: vec![], p_2: (3, vec![]), p_3: Some(vec![]), np_0: 6 };
    assert_eq!(
        value.paths(),
        vec![
            ParameterPath::root(),
            ParameterPath::root().field("p_0"),
            ParameterPath::root().field("p_1"),
            ParameterPath::root().field("p_2"),
            ParameterPath::root().field("p_2").tuple_index(1),
            ParameterPath::root().field("p_3"),
            ParameterPath::root().field("p_3").tuple_index(0),
        ],
    );
    let value = StructWithEmptyContainers { p_0: 1usize, p_1: vec![], p_2: (3, vec![]), p_3: None, np_0: 6 };
    assert_eq!(
        value.paths(),
        vec![
            ParameterPath::root(),
            ParameterPath::root().field("p_0"),
            ParameterPath::root().field("p_1"),
            ParameterPath::root().field("p_2"),
            ParameterPath::root().field("p_2").tuple_index(1),
            ParameterPath::root().field("p_3"),
        ],
    );

    // Prefix leaves may cover containers without leaves, and prefix leaves below a container without children are
    // unused.
    let structure = value.parameter_structure();
    assert_eq!(
        StructWithEmptyContainers::from_broadcasted_named_parameters(
            structure.clone(),
            vec![
                (ParameterPath::root().field("p_0"), 10i64),
                (ParameterPath::root().field("p_1"), 11i64),
                (ParameterPath::root().field("p_2"), 12i64),
                (ParameterPath::root().field("p_3"), 13i64),
            ],
        ),
        Ok(StructWithEmptyContainers { p_0: 10i64, p_1: vec![], p_2: (3, vec![]), p_3: None, np_0: 6 }),
    );
    assert_eq!(
        StructWithEmptyContainers::from_broadcasted_named_parameters(
            structure,
            vec![(ParameterPath::root(), 10i64), (ParameterPath::root().field("p_1").index(0), 11i64)],
        ),
        Err(ParameterError::UnusedParameters { paths: Some(vec!["$.p_1[0]".to_string()]) }),
    );
}

#[test]
#[allow(non_snake_case, reason = "The raw lifetime and the parameter type deliberately share the name `P`.")]
fn test_struct_with_lifetime() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct Struct1<'p, V: Parameter> {
        x: V,
        y: (&'p str, usize),
    }

    let mut value = Struct1 { x: 4usize, y: ("hey there", 42usize) };
    let structure = Struct1 { x: Placeholder, y: ("hey there", 42usize) };
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 1, paths: None });

    assert_eq!(value.parameter_count(), 1);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 4usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![4usize]);
    assert_eq!(Struct1::from_parameters(structure.clone(), Vec::<usize>::new()), missing_parameters_error);
    assert_eq!(
        Struct1::from_parameters(structure.clone(), vec![4i64]),
        Ok(Struct1 { x: 4i64, y: ("hey there", 42usize) }),
    );
    assert_eq!(
        Struct1::from_parameters(structure, [0usize; 10]),
        Err(ParameterError::UnusedParameters { paths: None })
    );

    // A lifetime whose raw spelling names it like the parameter type is not that type.
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct Labeled<'r#P, P: Parameter> {
        label: &'r#P str,
        value: P,
    }

    let value = Labeled { label: "label", value: 4usize };
    let structure = Labeled { label: "label", value: Placeholder };
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4usize]);
    assert_eq!(Labeled::from_parameters(structure, vec![2i64]), Ok(Labeled { label: "label", value: 2i64 }));

    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct Struct2<'p, V: Parameter> {
        x: V,
        y: (&'p str, V),
    }

    let mut value = Struct2 { x: 4usize, y: ("hey there", 42usize) };
    let structure = Struct2 { x: Placeholder, y: ("hey there", Placeholder) };
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 2, paths: None });

    assert_eq!(value.parameter_count(), 2);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4usize, &42usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 4usize, &mut 42usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![4usize, 42usize]);
    assert_eq!(Struct2::from_parameters(structure.clone(), Vec::<usize>::new()), missing_parameters_error);
    assert_eq!(
        Struct2::from_parameters(structure.clone(), vec![4i64, 2i64]),
        Ok(Struct2 { x: 4i64, y: ("hey there", 2i64) }),
    );
    assert_eq!(
        Struct2::from_parameters(structure, [0usize; 10]),
        Err(ParameterError::UnusedParameters { paths: None })
    );
}

#[test]
fn test_simple_enum() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    enum Enum<P: Parameter> {
        Unit,
        Empty(),
        Parameter0(P),
        Parameter1 { field_0: (usize, P, usize), field_1: usize },
        NonParameter(usize, usize),
    }

    let structure = Enum::<Placeholder>::Unit;
    assert_eq!(structure.parameter_count(), 0);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), Vec::<&Placeholder>::new());
    assert_eq!(structure.paths(), vec![ParameterPath::root(), ParameterPath::root().variant("Unit")]);
    assert_eq!(Enum::from_parameters(structure.clone(), Vec::new()), Ok(structure));

    let structure = Enum::<Placeholder>::Empty();
    assert_eq!(structure.parameter_count(), 0);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), Vec::<&Placeholder>::new());
    assert_eq!(structure.paths(), vec![ParameterPath::root(), ParameterPath::root().variant("Empty")]);
    assert_eq!(Enum::from_parameters(structure.clone(), Vec::new()), Ok(structure));

    let structure = Enum::Parameter0(Placeholder);
    assert_eq!(structure.parameter_count(), 1);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), vec![&Placeholder]);
    assert_eq!(
        structure.paths(),
        vec![
            ParameterPath::root(),
            ParameterPath::root().variant("Parameter0"),
            ParameterPath::root().variant("Parameter0").tuple_index(0)
        ],
    );
    assert_eq!(Enum::from_parameters(structure.clone(), vec![42usize]), Ok(Enum::Parameter0(42usize)));

    let mut value = Enum::Parameter1 { field_0: (0usize, -42i64, 4usize), field_1: 2usize };
    let structure = Enum::Parameter1 { field_0: (0usize, Placeholder, 4usize), field_1: 2usize };
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 1, paths: None });
    let unused_parameters_error = Err(ParameterError::UnusedParameters { paths: None });

    assert_parameter_structure_type::<usize, Enum<usize>, Enum<Placeholder>>();
    assert_eq!(value.parameter_count(), 1);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&-42i64]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut -42i64]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![-42i64]);
    assert_eq!(
        value.paths(),
        vec![
            ParameterPath::root(),
            ParameterPath::root().variant("Parameter1"),
            ParameterPath::root().variant("Parameter1").field("field_0"),
            ParameterPath::root().variant("Parameter1").field("field_0").tuple_index(1),
        ],
    );
    assert_eq!(Enum::from_parameters(structure.clone(), Vec::<usize>::new()), missing_parameters_error);
    assert_eq!(
        Enum::from_parameters(structure.clone(), vec![42usize]),
        Ok(Enum::Parameter1 { field_0: (0usize, 42usize, 4usize), field_1: 2usize }),
    );
    assert_eq!(Enum::from_parameters(structure, [0usize; 10]), unused_parameters_error);

    let structure = Enum::<Placeholder>::NonParameter(4usize, 2usize);
    assert_eq!(structure.parameter_count(), 0);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), Vec::<&Placeholder>::new());
    assert_eq!(structure.paths(), vec![ParameterPath::root(), ParameterPath::root().variant("NonParameter")]);

    // A prefix may cover a variant without parameter fields.
    assert_eq!(
        Enum::from_broadcasted_named_parameters(
            structure.clone(),
            vec![(ParameterPath::root().variant("NonParameter"), 42usize)],
        ),
        Ok(Enum::NonParameter(4usize, 2usize)),
    );
    assert_eq!(Enum::from_parameters(structure.clone(), Vec::new()), Ok(structure));
}

#[test]
fn test_enum_with_parameterized_generic() {
    #[derive(Clone, Debug, PartialEq, Eq, Parameterized)]
    enum Choice<P: Parameter, S: Parameterized<P>, M> {
        Leaf(P),
        Nested { parameters: ((S,), M) },
    }

    // Only the nested structure contributes leaves. The iterator does not depend on the metadata type `M`.
    let mut value = Choice::<i32, _, _>::Nested { parameters: ((vec![1i32, 2],), "tag") };
    *value.parameters_mut().next().unwrap() = 3;
    let mapped = value.map_parameters(i64::from).unwrap();
    assert_eq!(mapped, Choice::<i64, _, _>::Nested { parameters: ((vec![3i64, 2],), "tag") });
    assert_eq!(Choice::<i32, Vec<i32>, ()>::Leaf(4).into_parameters().collect::<Vec<_>>(), [4]);
}

#[test]
fn test_empty_enum() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    enum EmptyEnum<P: Parameter> {
        Phantom(PhantomData<P>),
    }

    let mut value = EmptyEnum::Phantom(PhantomData::<usize>);
    let structure = EmptyEnum::Phantom(PhantomData::<Placeholder>);

    assert_eq!(value.parameter_count(), 0);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), Vec::<&usize>::new());
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), Vec::<&mut usize>::new());
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), Vec::<usize>::new());
    assert_eq!(
        value.paths(),
        vec![
            ParameterPath::root(),
            ParameterPath::root().variant("Phantom"),
            ParameterPath::root().variant("Phantom").tuple_index(0)
        ],
    );
    assert_eq!(
        EmptyEnum::from_parameters(structure.clone(), Vec::<i64>::new()),
        Ok(EmptyEnum::Phantom(PhantomData::<i64>)),
    );
    assert_eq!(
        EmptyEnum::from_parameters(structure, vec![0usize, 1usize]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );
}

#[test]
fn test_enum_with_lifetime() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    enum Enum<'p, V: Parameter> {
        X(V),
        Y(&'p str, usize),
    }

    let mut value = Enum::X(42usize);
    let structure = Enum::X(Placeholder);

    assert_eq!(value.parameter_count(), 1);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&42usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 42usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![42usize]);
    assert_eq!(Enum::from_parameters(structure.clone(), vec![42i32]), Ok(Enum::X(42i32)));
    assert_eq!(Enum::from_parameters(structure, [0usize; 10]), Err(ParameterError::UnusedParameters { paths: None }));

    let mut value = Enum::Y("hey there", 42usize);
    let structure = Enum::Y("hey there", 42usize);

    assert_eq!(value.parameter_count(), 0);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), Vec::<&usize>::new());
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), Vec::<&mut usize>::new());
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), Vec::<usize>::new());
    assert_eq!(Enum::from_parameters(structure.clone(), Vec::<usize>::new()), Ok(value));
    assert_eq!(Enum::from_parameters(structure, [0usize; 10]), Err(ParameterError::UnusedParameters { paths: None }));
}

#[test]
fn test_complex_type() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct Struct<P: Parameter> {
        p_0: P,
        p_1: P,
        np_0: (usize, usize),
        np_1: u64,
        _phantom_data: PhantomData<P>,
    }

    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct StructWithNestedStruct<P: Parameter> {
        p_0: P,
        p_1: (usize, (i32, P, i64, Struct<P>)),
        np_0: (usize, usize),
        np_1: u64,
    }

    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    #[ryft(crate = "ryft")]
    enum Enum<P: Parameter> {
        Nada,
        NadaUnit(),
        Parameter(P),
        ParameterTuple(P, P),
        Stuff { stuff: Vec<P>, more_stuff: (StructWithNestedStruct<P>, P) },
        StructWithNestedStruct(StructWithNestedStruct<P>, usize),
        Irrelevant(i64),
    }

    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct StructWithEnum<P: Parameter>(Enum<P>);

    let structure = StructWithEnum::<Placeholder>(Enum::Nada);
    assert_eq!(structure.parameter_count(), 0);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), Vec::<&Placeholder>::new());
    assert_eq!(StructWithEnum::from_parameters(structure.clone(), Vec::new()), Ok(structure));

    let structure = StructWithEnum::<Placeholder>(Enum::NadaUnit());
    assert_eq!(structure.parameter_count(), 0);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), Vec::<&Placeholder>::new());
    assert_eq!(StructWithEnum::from_parameters(structure.clone(), Vec::new()), Ok(structure));

    let structure = StructWithEnum(Enum::Parameter(Placeholder));
    assert_eq!(structure.parameter_count(), 1);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), vec![&Placeholder]);
    assert_eq!(
        StructWithEnum::from_parameters(structure.clone(), vec![42usize]),
        Ok(StructWithEnum(Enum::Parameter(42usize))),
    );

    let structure = StructWithEnum(Enum::ParameterTuple(Placeholder, Placeholder));
    assert_eq!(structure.parameter_count(), 2);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), vec![&Placeholder, &Placeholder]);
    assert_eq!(
        StructWithEnum::from_parameters(structure.clone(), vec![4usize, 2usize]),
        Ok(StructWithEnum(Enum::ParameterTuple(4usize, 2usize))),
    );

    let simple_struct_structure = Struct {
        p_0: Placeholder,
        p_1: Placeholder,
        np_0: (2usize, 1usize),
        np_1: 4u64,
        _phantom_data: PhantomData::<Placeholder>,
    };

    let nested_struct_structure = StructWithNestedStruct {
        p_0: Placeholder,
        p_1: (42usize, (-2i32, Placeholder, 4i64, simple_struct_structure.clone())),
        np_0: (4usize, 2usize),
        np_1: 64u64,
    };

    let structure = StructWithEnum::<Placeholder>(Enum::Stuff {
        stuff: vec![],
        more_stuff: (nested_struct_structure.clone(), Placeholder),
    });

    assert_eq!(structure.parameter_count(), 5);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), vec![&Placeholder; 5]);
    assert_eq!(
        StructWithEnum::from_parameters(structure.clone(), vec![0i32, 1i32, -42i32, -2i32, 0i32]),
        Ok(StructWithEnum(Enum::Stuff {
            stuff: vec![],
            more_stuff: (
                StructWithNestedStruct {
                    p_0: 0i32,
                    p_1: (
                        42usize,
                        (
                            -2i32,
                            1i32,
                            4i64,
                            Struct {
                                p_0: -42i32,
                                p_1: -2i32,
                                np_0: (2usize, 1usize),
                                np_1: 4u64,
                                _phantom_data: PhantomData::<i32>,
                            }
                        )
                    ),
                    np_0: (4usize, 2usize),
                    np_1: 64u64,
                },
                0i32,
            ),
        })),
    );

    let structure = StructWithEnum::<Placeholder>(Enum::Stuff {
        stuff: vec![Placeholder, Placeholder, Placeholder],
        more_stuff: (nested_struct_structure.clone(), Placeholder),
    });

    assert_eq!(structure.parameter_count(), 8);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), vec![&Placeholder; 8]);
    assert_eq!(
        StructWithEnum::from_parameters(structure.clone(), vec![-1i32, -2i32, -3i32, 0i32, 1i32, -42i32, -2i32, 0i32]),
        Ok(StructWithEnum(Enum::Stuff {
            stuff: vec![-1i32, -2i32, -3i32],
            more_stuff: (
                StructWithNestedStruct {
                    p_0: 0i32,
                    p_1: (
                        42usize,
                        (
                            -2i32,
                            1i32,
                            4i64,
                            Struct {
                                p_0: -42i32,
                                p_1: -2i32,
                                np_0: (2usize, 1usize),
                                np_1: 4u64,
                                _phantom_data: PhantomData::<i32>,
                            }
                        )
                    ),
                    np_0: (4usize, 2usize),
                    np_1: 64u64,
                },
                0i32,
            ),
        })),
    );

    let structure = StructWithEnum::<Placeholder>(Enum::StructWithNestedStruct(nested_struct_structure, 42usize));
    assert_eq!(structure.parameter_count(), 4);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), vec![&Placeholder; 4]);
    assert_eq!(
        StructWithEnum::from_parameters(structure.clone(), vec![0i32, 1i32, -42i32, -2i32]),
        Ok(StructWithEnum(Enum::StructWithNestedStruct(
            StructWithNestedStruct {
                p_0: 0i32,
                p_1: (
                    42usize,
                    (
                        -2i32,
                        1i32,
                        4i64,
                        Struct {
                            p_0: -42i32,
                            p_1: -2i32,
                            np_0: (2usize, 1usize),
                            np_1: 4u64,
                            _phantom_data: PhantomData::<i32>,
                        }
                    )
                ),
                np_0: (4usize, 2usize),
                np_1: 64u64,
            },
            42usize
        ))),
    );

    let structure = StructWithEnum::<Placeholder>(Enum::Irrelevant(42i64));
    assert_eq!(structure.parameter_count(), 0);
    assert_eq!(structure.parameter_structure(), structure);
    assert_eq!(structure.parameters().collect::<Vec<_>>(), Vec::<&Placeholder>::new());
    assert_eq!(StructWithEnum::from_parameters(structure.clone(), Vec::new()), Ok(structure));
}

#[test]
fn test_nested_vec() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct VecWrapper<P: Parameter>(Vec<P>);

    let mut value = VecWrapper(vec![4usize, 2usize]);
    let structure = VecWrapper(vec![Placeholder, Placeholder]);
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 2, paths: None });

    assert_eq!(value.parameter_count(), 2);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4usize, &2usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 4usize, &mut 2usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![4usize, 2usize]);
    assert_eq!(VecWrapper::from_parameters(structure.clone(), Vec::<usize>::new()), missing_parameters_error);
    assert_eq!(VecWrapper::from_parameters(structure.clone(), vec![4i64, 2i64]), Ok(VecWrapper(vec![4i64, 2i64])));
    assert_eq!(
        VecWrapper::from_parameters(structure, [0usize; 10]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );

    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct MultiVecWrapper<P: Parameter>(Vec<P>, usize, (Vec<P>, Vec<Vec<P>>));

    let mut value = MultiVecWrapper(vec![4usize, 2usize], 0usize, (Vec::new(), vec![vec![42usize]]));
    let structure = MultiVecWrapper(vec![Placeholder, Placeholder], 0usize, (Vec::new(), vec![vec![Placeholder]]));
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 3, paths: None });

    assert_eq!(value.parameter_count(), 3);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4usize, &2usize, &42usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 4usize, &mut 2usize, &mut 42usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![4usize, 2usize, 42usize]);
    assert_eq!(MultiVecWrapper::from_parameters(structure.clone(), Vec::<usize>::new()), missing_parameters_error);
    assert_eq!(
        MultiVecWrapper::from_parameters(structure.clone(), vec![4i64, 2i64, 42i64]),
        Ok(MultiVecWrapper(vec![4i64, 2i64], 0usize, (Vec::new(), vec![vec![42i64]]))),
    );
    assert_eq!(
        MultiVecWrapper::from_parameters(structure, [0usize; 10]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );

    value.parameters_mut().for_each(|parameter| *parameter *= 2);
    assert_eq!(value, MultiVecWrapper(vec![8usize, 4usize], 0usize, (Vec::new(), vec![vec![84usize]])));
}

#[test]
fn test_nested_vec_of_tuples() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct NestedVecOfTuples<P: Parameter>(Vec<(P, P)>, usize, (Vec<P>, Vec<(Vec<P>, P)>));

    let mut value = NestedVecOfTuples(vec![(4i8, 2i8), (2i8, 1i8)], 0usize, (Vec::new(), vec![(vec![42i8], 0i8)]));
    let structure = NestedVecOfTuples(
        vec![(Placeholder, Placeholder), (Placeholder, Placeholder)],
        0usize,
        (Vec::new(), vec![(vec![Placeholder], Placeholder)]),
    );
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 6, paths: None });

    assert_eq!(value.parameter_count(), 6);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4i8, &2i8, &2i8, &1i8, &42i8, &0i8]);
    assert_eq!(
        value.parameters_mut().collect::<Vec<_>>(),
        vec![&mut 4i8, &mut 2i8, &mut 2i8, &mut 1i8, &mut 42i8, &mut 0i8]
    );
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![4i8, 2i8, 2i8, 1i8, 42i8, 0i8]);
    assert_eq!(NestedVecOfTuples::from_parameters(structure.clone(), Vec::<usize>::new()), missing_parameters_error);
    assert_eq!(
        NestedVecOfTuples::from_parameters(structure.clone(), vec![4i64, 2i64, 2i64, 1i64, 42i64, 0i64]),
        Ok(NestedVecOfTuples(vec![(4i64, 2i64), (2i64, 1i64)], 0usize, (Vec::new(), vec![(vec![42i64], 0i64)]))),
    );
    assert_eq!(
        NestedVecOfTuples::from_parameters(structure, [0usize; 10]),
        Err(ParameterError::UnusedParameters { paths: None }),
    );

    value.parameters_mut().for_each(|parameter| *parameter *= 2);
    assert_eq!(value, NestedVecOfTuples(vec![(8i8, 4i8), (4i8, 2i8)], 0usize, (Vec::new(), vec![(vec![84i8], 0i8)])));
}

#[test]
fn test_generics() {
    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct Struct<P: Parameter, V> {
        p_0: P,
        p_1: P,
        np_0: (V, V),
        np_1: u64,
    }

    let np_0 = (4usize, 2usize);
    let np_1 = 42u64;
    let mut value = Struct { p_0: 4usize, p_1: 2usize, np_0, np_1 };
    let structure = Struct { p_0: Placeholder, p_1: Placeholder, np_0, np_1 };
    let missing_parameters_error = Err(ParameterError::MissingParameters { expected_count: 2, paths: None });

    assert_eq!(value.parameter_count(), 2);
    assert_eq!(value.parameter_structure(), structure);
    assert_eq!(value.parameters().collect::<Vec<_>>(), vec![&4usize, &2usize]);
    assert_eq!(value.parameters_mut().collect::<Vec<_>>(), vec![&mut 4usize, &mut 2usize]);
    assert_eq!(value.clone().into_parameters().collect::<Vec<_>>(), vec![4usize, 2usize]);
    assert_eq!(Struct::from_parameters(structure.clone(), Vec::<usize>::new()), missing_parameters_error);
    assert_eq!(
        Struct::from_parameters(structure.clone(), vec![4i64, 2i64]),
        Ok(Struct { p_0: 4i64, p_1: 2i64, np_0, np_1 }),
    );
    assert_eq!(Struct::from_parameters(structure, [0usize; 10]), Err(ParameterError::UnusedParameters { paths: None }));

    value.parameters_mut().for_each(|parameter| *parameter *= 2);
    assert_eq!(value, Struct { p_0: 8usize, p_1: 4usize, np_0, np_1 })
}

#[allow(dead_code, non_snake_case, non_upper_case_globals, unused_macros)]
#[test]
fn test_scope_that_shadows_standard_library_names() {
    // The generated code resolves the standard library names that it uses independently of the scope of the derived
    // type, so these local items, which shadow the prelude, do not affect it.
    struct Vec;

    struct Option;

    struct Result;

    struct Iterator;

    const None: () = ();

    fn Some() {}

    fn Ok() {}

    macro_rules! vec {
        ($($tokens:tt)*) => {
            compile_error!("the shadowing `vec` macro was used")
        };
    }

    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    struct Wrapper<P: Parameter> {
        value: P,
        maybe: ::std::option::Option<P>,
        tag: u64,
    }

    #[derive(Parameterized, Debug, Clone, PartialEq, Eq)]
    enum Choice<P: Parameter> {
        Empty,
        Value(P),
    }

    let value = Wrapper { value: 1i32, maybe: ::std::option::Option::None, tag: 7 };
    assert_eq!(
        value.paths(),
        [ParameterPath::root(), ParameterPath::root().field("value"), ParameterPath::root().field("maybe")]
    );
    assert_eq!(
        Wrapper::from_parameters(value.parameter_structure(), [2i64]),
        ::std::result::Result::Ok(Wrapper { value: 2i64, maybe: ::std::option::Option::None, tag: 7 }),
    );
    let value = Wrapper { value: 1i32, maybe: ::std::option::Option::Some(2i32), tag: 7 };
    assert_eq!(
        value.paths(),
        [
            ParameterPath::root(),
            ParameterPath::root().field("value"),
            ParameterPath::root().field("maybe"),
            ParameterPath::root().field("maybe").tuple_index(0)
        ],
    );
    assert_eq!(value.parameters().copied().collect::<::std::vec::Vec<_>>(), [1, 2]);

    assert_eq!(Choice::<i32>::Empty.paths(), [ParameterPath::root(), ParameterPath::root().variant("Empty")]);
    assert_eq!(
        Choice::Value(3i32).paths(),
        [
            ParameterPath::root(),
            ParameterPath::root().variant("Value"),
            ParameterPath::root().variant("Value").tuple_index(0)
        ],
    );
    assert_eq!(
        Choice::from_parameters(Choice::Value(Placeholder), [4i32]),
        ::std::result::Result::Ok(Choice::Value(4i32)),
    );
    assert_eq!(Choice::Value(3i32).parameters().copied().collect::<::std::vec::Vec<_>>(), [3]);
}

#[test]
fn test_parameter_types() {
    // A derived structure can borrow leaves that have no Clone implementation.
    #[derive(Parameter)]
    struct Weight(DataType);

    impl Typed for Weight {
        type Type = DataType;

        fn r#type(&self) -> Cow<'_, DataType> {
            Cow::Borrowed(&self.0)
        }
    }

    #[derive(Parameterized, Clone, Debug, PartialEq)]
    struct Layer<P: Parameter> {
        weights: Vec<P>,
        name: String,
    }

    let layer = Layer { weights: vec![Weight(DataType::BF16), Weight(DataType::F32)], name: "input".to_string() };
    assert_eq!(
        layer.parameter_types(),
        Ok(Layer { weights: vec![DataType::BF16, DataType::F32], name: "input".to_string() }),
    );
    assert_eq!(layer.weights[0].0, DataType::BF16);
}

#[test]
fn test_map_parameters() {
    // This test implements a toy forward-differentiation approach to test `Parameterized::map_parameters`.

    #[derive(Parameter, Parameterized, Debug, Clone, PartialEq, Eq)]
    struct ValueWithTangent<P: Parameter> {
        primal: P,
        tangent: P,
    }

    impl<P: Parameter + Add<Output = P>> std::ops::Add for ValueWithTangent<P> {
        type Output = ValueWithTangent<P>;

        fn add(self, rhs: ValueWithTangent<P>) -> Self::Output {
            ValueWithTangent { primal: self.primal + rhs.primal, tangent: self.tangent + rhs.tangent }
        }
    }

    impl<P: Clone + Parameter + Add<Output = P> + Mul<Output = P>> std::ops::Mul for ValueWithTangent<P> {
        type Output = ValueWithTangent<P>;

        fn mul(self, rhs: ValueWithTangent<P>) -> Self::Output {
            ValueWithTangent {
                primal: self.primal.clone() * rhs.primal.clone(),
                tangent: self.primal * rhs.tangent + self.tangent * rhs.primal,
            }
        }
    }

    #[derive(Parameterized, Clone)]
    struct Linear<P: Parameter> {
        weights: P,
        bias: P,
    }

    impl<P: Clone + Parameter + Add<Output = P> + Mul<Output = P>> Linear<P> {
        fn call(&self, x: P) -> P {
            self.weights.clone() * x + self.bias.clone()
        }
    }

    #[allow(clippy::upper_case_acronyms)]
    #[derive(Parameterized, Clone)]
    struct MLP<P: Parameter, const N: usize> {
        layers: [Linear<P>; N],
    }

    impl<P: Clone + Parameter + Add<Output = P> + Mul<Output = P>, const N: usize> MLP<P, N> {
        fn call(&self, x: P) -> P {
            self.layers.iter().fold(x, |result, layer| layer.call(result))
        }
    }

    fn f<T: Clone + Add<Output = T> + Mul<Output = T>>(x: T, y: T) -> T {
        x.clone() + (x.clone() * x * y)
    }

    // We will go a little weird and compute a second derivative which means we need two layers
    // of `ValueWithTangent` wrapping.
    let x = ValueWithTangent { primal: 1f64, tangent: 1f64 };
    let x = ValueWithTangent { primal: x.clone(), tangent: x };
    let linear1 = Linear { weights: 4f64, bias: 2f64 };
    let linear2 = Linear { weights: -1f64, bias: -2f64 };
    let mlp = MLP { layers: [linear1, linear2] };
    let mlp = mlp.map_parameters(|p| ValueWithTangent { primal: p, tangent: 1f64 }).unwrap();
    let mlp = mlp.map_parameters(|p| ValueWithTangent { primal: p.clone(), tangent: p }).unwrap();

    assert_eq!(
        mlp.call(x.clone()),
        ValueWithTangent {
            primal: ValueWithTangent { primal: -8.0, tangent: 1.0 },
            tangent: ValueWithTangent { primal: -18.0, tangent: 0.0 },
        },
    );

    assert_eq!(
        f(x.clone(), x),
        ValueWithTangent {
            primal: ValueWithTangent { primal: 2.0, tangent: 4.0 },
            tangent: ValueWithTangent { primal: 4.0, tangent: 10.0 },
        },
    );
}

#[test]
fn test_errors() {
    let test_cases = trybuild::TestCases::new();
    test_cases.compile_fail("tests/parameters/error_attributes.rs");
    test_cases.compile_fail("tests/parameters/error_enums.rs");
    test_cases.compile_fail("tests/parameters/error_no_parameters.rs");
    test_cases.compile_fail("tests/parameters/error_references.rs");
    test_cases.compile_fail("tests/parameters/error_self.rs");
    test_cases.compile_fail("tests/parameters/error_structs.rs");
    test_cases.compile_fail("tests/parameters/error_tuples.rs");
    test_cases.compile_fail("tests/parameters/error_unions.rs");
}
