# Nightly changelog

Development on the `nightly` branch: small, tested changes pushed as they land. `main` is the stable
branch. Each entry: date, commit, what changed, test status.

## 2026-11-19 — libSGM integration-test timeout: diagnosis (no code change yet)

- libSGM (development-set repository) builds with SYCL. Its own gtest suite on an L4, each test suite
  run alone with a 90 s limit: 48 tests pass, none fail; `CostAggregationTest` (all cases) and
  `IntegrationTest.RandomU8` do not finish (the integration test calls cost aggregation).
- The GPU sits at 100 % while they hang, so the hang is in device code, not on the host.
- Likely cause: the path-aggregation kernels shuffle within 16-lane groups using partial masks
  (`__shfl_up_sync(mask, ...)`, `mask = group bits << group offset`), and the two groups of a warp can
  take different paths. A translation that shuffles across the whole 32-lane sub-group (full mask)
  then waits for lanes that never arrive. Next: honour the partial mask in `__shfl_*_sync` on NVPTX.
