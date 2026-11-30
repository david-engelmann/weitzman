# Changelog

All notable changes to `weitzman` are documented in this file.

## [Unreleased]

### Added
- Phase 1 correctness hardening (brief §5, gates G1–G4):
  `crates/weitzman/tests/phase1_oracles.rs` (10 tests) verifies the
  reservation price against its defining equation
  E[max(V - sigma, 0)] = c exactly for discrete supports (500 random
  instances), in closed form for uniforms (300), and by independent
  quadrature for normal (60) and beta (60, sin²-substituted Simpson
  to smooth the endpoint singularities); evaluates the scheduler's
  policy exactly over the full outcome tree and matches it against
  a brute-force dynamic program for optimal play on 120 random
  instances with n <= 4 boxes; and fuzzes `from_bytes` with 10,000
  mutations that must never panic. Test counts: **13 Rust** (3 unit
  + 10 integration), **11 Python**.

## [0.1.0] - 2026-11-27

### Added
- Exact Martin Weitzman (1979) Pandora's Box reservation-price solver (`CandidateBox.{discrete, uniform, normal, beta}`) using Cody rational `erfc`, Lanczos `ln_gamma`, and Lentz continued-fraction `betainc`.
- Adaptive sequential & parallel batch search scheduler (`PandoraScheduler`, `next_action`, `next_batch`, `record_outcome`, `evaluate_episodes`) with DAG prerequisite precedence constraints and `pickle` binary snapshots.
- Pure-Rust `#![forbid(unsafe_code)]` core crate (`wasm32-unknown-unknown` compatible) + `PyO3` `abi3-py39` bindings, PEP 561 `.pyi` stubs, and 5,000-episode Best-of-8 benchmark (`benchmarks/bench_best_of_n.py`).
