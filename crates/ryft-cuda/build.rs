//! Compiles the C++ exception guard of the `transformer-engine` feature. Other feature sets need no native code.

/// Builds the guard only when the runtime that needs it is enabled.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/xla/transformer_engine.cpp");
    println!("cargo::rerun-if-changed=src/xla/transformer_engine_test.cpp");

    // Keep the throwing test function in a separate object so only the tests link it.
    #[cfg(feature = "transformer-engine")]
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .files(["src/xla/transformer_engine.cpp", "src/xla/transformer_engine_test.cpp"])
        .compile("ryft_transformer_engine");
}
