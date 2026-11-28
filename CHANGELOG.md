# Changelog

All notable changes to `weitzman` are documented in this file.

## [0.1.0] - 2026-11-27

### Added
- Exact Martin Weitzman (1979) Pandora's Box reservation-price solver (`CandidateBox.{discrete, uniform, normal, beta}`) using Cody rational `erfc`, Lanczos `ln_gamma`, and Lentz continued-fraction `betainc`.
- Adaptive sequential & parallel batch search scheduler (`PandoraScheduler`, `next_action`, `next_batch`, `record_outcome`, `evaluate_episodes`) with DAG prerequisite precedence constraints and `pickle` binary snapshots.
- Pure-Rust `#![forbid(unsafe_code)]` core crate (`wasm32-unknown-unknown` compatible) + `PyO3` `abi3-py39` bindings, PEP 561 `.pyi` stubs, and 5,000-episode Best-of-8 benchmark (`benchmarks/bench_best_of_n.py`).
