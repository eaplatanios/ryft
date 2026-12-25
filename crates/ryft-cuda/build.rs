//! Compiles the C++ exception guard of the `transformer-engine` feature. Other feature sets need no native code.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/xla/transformer_engine.cpp");

    #[cfg(feature = "transformer-engine")]
    cc::Build::new().cpp(true).std("c++17").file("src/xla/transformer_engine.cpp").compile("ryft_transformer_engine");
}
