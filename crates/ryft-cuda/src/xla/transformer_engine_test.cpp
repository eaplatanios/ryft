// Exercises the exception guard without loading Transformer Engine or a CUDA driver.

#include <stdexcept>

extern "C" void ryft_transformer_engine_test_call(bool fail) {
  if (fail) throw std::runtime_error("test failure");
}
