// Guard for the C API of Transformer Engine, which reports errors by throwing C++ exceptions. A Rust caller cannot
// catch them, so every call into the library runs inside `ryft_transformer_engine_guard`.

#include <cstddef>
#include <cstring>
#include <exception>

namespace {

void copy(const char *text, char *message, std::size_t capacity) noexcept {
  if (capacity == 0) return;
  std::strncpy(message, text, capacity - 1);
  message[capacity - 1] = '\0';
}

}  // namespace

extern "C" {

// Calls `call(data)` and returns zero. If the call throws, copies the description of the exception to the `capacity`
// bytes at `message` as a NUL-terminated string and returns one.
int ryft_transformer_engine_guard(void (*call)(void *), void *data, char *message, std::size_t capacity) noexcept {
  try {
    call(data);
    return 0;
  } catch (const std::exception &error) {
    copy(error.what(), message, capacity);
  } catch (...) {
    copy("an exception that does not derive from `std::exception`", message, capacity);
  }
  return 1;
}

}  // extern "C"
