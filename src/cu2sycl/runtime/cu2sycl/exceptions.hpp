// cu2sycl/exceptions.hpp — the runtime's error handling with and without C++
// exceptions.  Projects built with -fno-exceptions (common in CUDA code bases)
// cannot compile try / catch / throw, so the runtime spells them as macros:
//
//   CU2SYCL_TRY { ... } CU2SYCL_CATCH(const sycl::exception &e) { ... } CU2SYCL_CATCH_ALL { ... }
//   CU2SYCL_THROW(sycl::exception(...));
//
// With exceptions these are try / catch / throw.  Without them the try block
// runs unconditionally, each handler is a branch that is never taken (its
// variable still names an object, so handlers compile unchanged), and a throw
// reports and aborts, as an uncaught exception would.
#pragma once

#include <cstdio>
#include <cstdlib>

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
#define CU2SYCL_EXCEPTIONS 1
#define CU2SYCL_TRY try
#define CU2SYCL_CATCH(...) catch (__VA_ARGS__)
#define CU2SYCL_CATCH_ALL catch (...)
#define CU2SYCL_THROW(...) throw __VA_ARGS__
#else
#define CU2SYCL_EXCEPTIONS 0
namespace cu2sycl {
namespace detail {
/// Stands in for the exception object of a handler that never runs.
struct no_exception {
  template <class T>
  operator T &() const {
    alignas(T) static unsigned char storage[sizeof(T)];
    return *reinterpret_cast<T *>(storage);
  }
};
[[noreturn]] inline void fatal_throw(const char *what, const char *file, int line) {
  std::fprintf(stderr, "cu2sycl: %s:%d: fatal error (exceptions are disabled): %s\n", file, line, what);
  std::abort();
}
}  // namespace detail
}  // namespace cu2sycl
#define CU2SYCL_TRY if (true)
#define CU2SYCL_CATCH(...) else if (false) for (__VA_ARGS__ = ::cu2sycl::detail::no_exception{}; false;)
#define CU2SYCL_CATCH_ALL else if (false)
#define CU2SYCL_THROW(...) ::cu2sycl::detail::fatal_throw(#__VA_ARGS__, __FILE__, __LINE__)
#endif
