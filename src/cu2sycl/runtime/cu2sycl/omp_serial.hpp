// cu2sycl/omp_serial.hpp — the OpenMP runtime API for one thread.
//
// Translated sources include it in place of <omp.h> when the compiler has no
// OpenMP headers (DPC++'s open-source clang ships no OpenMP runtime).  Without
// -fopenmp the `#pragma omp` lines are ignored and the code runs serially;
// these functions give the matching answers (one thread, thread 0) and a
// wall clock, so host code that calls them still compiles and runs.
#pragma once
#include <chrono>

#ifndef _OPENMP
typedef struct { int dummy; } omp_lock_t;
typedef struct { int dummy; } omp_nest_lock_t;
typedef enum { omp_sched_static = 1, omp_sched_dynamic = 2, omp_sched_guided = 3, omp_sched_auto = 4 } omp_sched_t;

inline int omp_get_thread_num() { return 0; }
inline int omp_get_num_threads() { return 1; }
inline int omp_get_max_threads() { return 1; }
inline int omp_get_num_procs() { return 1; }
inline int omp_get_thread_limit() { return 1; }
inline int omp_in_parallel() { return 0; }
inline int omp_get_level() { return 0; }
inline int omp_get_active_level() { return 0; }
inline int omp_get_dynamic() { return 0; }
inline int omp_get_nested() { return 0; }
inline int omp_get_max_active_levels() { return 1; }
inline int omp_get_num_devices() { return 0; }
inline int omp_get_default_device() { return 0; }
inline int omp_is_initial_device() { return 1; }
inline int omp_get_initial_device() { return 0; }
inline void omp_set_num_threads(int) {}
inline void omp_set_dynamic(int) {}
inline void omp_set_nested(int) {}
inline void omp_set_max_active_levels(int) {}
inline void omp_set_default_device(int) {}
inline void omp_set_schedule(omp_sched_t, int) {}
inline void omp_get_schedule(omp_sched_t *k, int *c) {
  if (k) *k = omp_sched_static;
  if (c) *c = 0;
}
inline double omp_get_wtime() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline double omp_get_wtick() { return 1e-9; }
inline void omp_init_lock(omp_lock_t *) {}
inline void omp_destroy_lock(omp_lock_t *) {}
inline void omp_set_lock(omp_lock_t *) {}
inline void omp_unset_lock(omp_lock_t *) {}
inline int omp_test_lock(omp_lock_t *) { return 1; }
inline void omp_init_nest_lock(omp_nest_lock_t *) {}
inline void omp_destroy_nest_lock(omp_nest_lock_t *) {}
inline void omp_set_nest_lock(omp_nest_lock_t *) {}
inline void omp_unset_nest_lock(omp_nest_lock_t *) {}
inline int omp_test_nest_lock(omp_nest_lock_t *) { return 1; }
#endif
