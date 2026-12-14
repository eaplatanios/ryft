//! Separates the host costs of one resident invocation from the interval occupied by its device kernels.
//! Readbacks bracket a group of calls so the CUDA trace can be matched to the same order without inserting
//! a device event or a host callback between individual kernel launches.

use std::sync::mpsc;
use std::time::{Duration, Instant};
use std::{env, thread};

use pretty_assertions::assert_eq;
use ryft_core::{Add, ArrayType, Typed, ValueProjection};
use ryft_xla::{Array, Value};

use super::execution::{Backend, Program, run};
use super::megakernel::{compile, implementations};
use super::qualification::compare_attention;

/// Rotate both the forward and reversed order. Every program occurs twice in each position in ten rounds.
fn order(round: usize) -> [usize; 5] {
    let mut order = [0, 1, 4, 2, 3].map(|index| (index + round) % 5);
    if round % 10 >= 5 {
        order.reverse();
    }
    order
}

#[test]
fn test_order() {
    let mut positions = [[0; 5]; 5];
    let mut pairs = [[0; 5]; 5];
    for round in 0..10 {
        let indices = order(round);
        for (slot, index) in indices.into_iter().enumerate() {
            positions[slot][index] += 1;
        }
        for pair in indices.windows(2) {
            pairs[pair[0]][pair[1]] += 1;
        }
    }
    assert_eq!(positions, [[2; 5]; 5]);
    for (index, counts) in pairs.iter_mut().enumerate() {
        assert_eq!(counts[index], 0);
        counts[index] = 2;
    }
    assert_eq!(pairs, [[2; 5]; 5]);
}

/// All timestamps are relative to one monotonic origin per case. Callback notification may race the waiter.
/// Joining its observer is outside the interval, including when the callback happens after the host wakes up.
fn measure(program: &Program, inputs: &[Array], origin: Instant) -> ([u128; 8], bool) {
    let (sender, receiver) = mpsc::sync_channel(1);
    let caller = thread::current().id();
    let start = origin.elapsed();
    let handles = inputs.to_vec();
    let prepared = origin.elapsed();
    let execution = program.submit(handles);
    let submitted = origin.elapsed();
    let outputs = execution.into_output().unwrap();
    let [Value::Array(output)] = &outputs[..] else { panic!("expected a single array") };
    let fence = output.execution_fence().expect("CUDA output without a completion fence");
    fence.on_ready(move |result| {
        let callback = origin.elapsed();
        let _ = sender.send((callback, caller == thread::current().id(), result));
    });
    let registered = origin.elapsed();
    fence.block_until_ready().unwrap();
    let woke = origin.elapsed();
    output.block_until_ready().unwrap();
    let ready = origin.elapsed();
    drop(outputs);
    let released = origin.elapsed();
    let (callback, inline, result) = receiver.recv_timeout(Duration::from_secs(10)).unwrap();
    result.unwrap();
    let times = [start, prepared, submitted, registered, callback, woke, ready, released];
    (times.map(|time| time.as_nanos()), inline)
}

#[test]
fn test_timeline_on_cuda() {
    let Ok(direction) = env::var("RYFT_KERNEL_TIMELINE") else { return };
    let mut backends = [Backend::Triton, Backend::CuTile, Backend::Mosaic];
    match direction.as_str() {
        "forward" => (),
        "reverse" => backends.reverse(),
        _ => panic!("expected forward or reverse"),
    }
    let mut launched = false;
    for backend in backends {
        run(backend, |runner| {
            for size in [16, 64] {
                let cases = implementations(size);
                let mut programs = compile(runner, &cases);
                // A small elementwise operation keeps the output shape and allocation size fixed.
                let double = runner
                    .compile_program("double", &cases[0], None, |inputs| {
                        let query = <_ as ValueProjection<ArrayType>>::into_projected(inputs[0].clone())?;
                        Ok(vec![query.add(&query)?.into_value()])
                    })
                    .unwrap();
                programs.push(("double", double));
                for sample in &cases[2].samples[..2] {
                    let lengths = sample.inputs[4].elements::<u32>().unwrap();
                    let inputs = programs.iter().map(|(_, program)| program.upload(sample)).collect::<Vec<_>>();
                    let doubled = sample.inputs[0].add(&sample.inputs[0]).unwrap();
                    let validate = || {
                        for ((name, program), inputs) in programs.iter().zip(&inputs) {
                            let (outputs, _) = program.invoke(inputs);
                            let [output] = &outputs[..] else { panic!("expected one output") };
                            let expected = if *name == "double" { &doubled } else { &sample.expected[0] };
                            assert_eq!(output.r#type().static_dimensions(), expected.r#type().static_dimensions());
                            assert_eq!(output.data_type(), expected.r#type().data_type());
                            compare_attention(name, &output.copy_to_host_bytes().unwrap(), expected);
                        }
                    };
                    validate();
                    let mut observations = Vec::with_capacity(350);
                    let origin = Instant::now();
                    for round in 0..70 {
                        for index in order(round) {
                            let (name, program) = &programs[index];
                            let (times, inline) = measure(program, &inputs[index], origin);
                            observations.push((round, name, times, inline));
                        }
                    }
                    validate();
                    for (round, name, times, inline) in observations {
                        eprintln!("timeline_ns {backend:?} {size} {lengths:?} {round} {name} {times:?} {inline}");
                    }
                    launched = true;
                }
            }
        });
    }
    assert!(launched, "enable at least one CUDA 13 adapter for the timeline");
}
