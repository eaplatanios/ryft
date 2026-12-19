use pretty_assertions::assert_eq;

use ryft::checkpoints::{CheckpointableLoads, Context};
use ryft::{Array, Checkpointable, Parameter, Parameterized};

#[test]
fn test_checkpointable_parameterized_fields() {
    #[derive(Clone, Parameterized)]
    struct Model<P: Parameter> {
        weights: Vec<P>,
        bias: P,
    }

    #[derive(Checkpointable)]
    struct State<P: Parameter> {
        #[checkpoint(name = "model")]
        network: Model<P>,
        #[checkpoint(json)]
        step: u64,
    }

    fn check_request(request: impl 'static + Send + CheckpointableLoads<Output = State<Array>>) {
        drop(request);
    }

    let context = Context::default();
    let state = State {
        network: Model { weights: vec![Array::scalar(4f32).unwrap()], bias: Array::scalar(1f32).unwrap() },
        step: 12,
    };
    assert_eq!(state.checkpointables(&context).names().collect::<Vec<_>>(), ["model", "step"]);
    let request = State::checkpoint_loads(&context, state.network.parameter_types().unwrap());
    drop(state.into_checkpointables(&context));
    drop(context);
    check_request(request);
}

#[test]
fn test_checkpointable_renamed_facade() {
    use ryft as library;

    #[derive(library::Checkpointable)]
    #[ryft(crate = "library")]
    struct State<__RyftHandler, const N: usize>
    where
        __RyftHandler: Clone,
    {
        params: [__RyftHandler; N],
        #[checkpoint(json)]
        r#type: String,
    }

    let state = State { params: [Array::scalar(1u8).unwrap()], r#type: "test".to_string() };
    let context = Context::default();
    assert_eq!(state.checkpointables(&context).names().collect::<Vec<_>>(), ["params", "type"]);
    let request = State::<Array, 1>::checkpoint_loads(&context, state.params.parameter_types().unwrap());
    drop(request);
}

#[test]
fn test_errors() {
    let test_cases = trybuild::TestCases::new();
    test_cases.compile_fail("tests/checkpoints/error_fields.rs");
    test_cases.compile_fail("tests/checkpoints/error_structs.rs");
}
