# Changelog

All notable changes to `weitzman` are documented in this file.

## Unreleased

- Suite hygiene: added `deny.toml`, set crate `homepage` to `https://david-engelmann.github.io/scalepan/`, linked `cambist v1.0.0` + live WASM playground and the `scalepan` empirical report site, and decoupled `macos` from blocking GitHub Release creation in `release.yml`.

## [0.4.3] - 2026-12-10

### Changed
- Updated `README.md` (`Did It Actually Work`) and `assets/money-shot.svg` with strong-baseline `scalepan` v0.5 margins, multi-seed spreads, and honest verdicts.
- Removed the redundant `package.homepage` key from `crates/weitzman/Cargo.toml` to eliminate the Cargo manifest warning.

## [Unreleased]

### Fixed
- Bounded `PandoraScheduler::from_bytes` box, discrete-support, and prerequisite pre-allocations by remaining wire bytes with corrupt-header regression tests.

### Changed
- Launch-readiness packaging & polish: `crates/weitzman/LICENSE` for clean `.crate` archives, Python package `__version__`, live CI badge in `README.md`, automated GitHub Release artifact upload in `release.yml`, `wasm32`-safe `usize::try_from` length decoding in `from_bytes`.
- Upgraded `weitzman-py` Python bindings from `pyo3 0.24` to `pyo3 0.30.1` (`abi3-py39`), added `docs/` API reference and index, and refreshed `assets/demo.svg` via `docs/demo/capture.py`.

### Added
- Phase 1 correctness hardening (brief §5, gates G1-G4):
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

## [0.4.2] - 2026-12-09

### Documentation
- Added one-line `pip install weitzman` and `cargo add weitzman` install commands to the top of the `README.md` quickstart, `docs/README.md`, and `docs.rs` crate docs.

## [0.4.1] - 2026-12-08

### Fixed
- Switched relative `README.md` asset and documentation links to canonical GitHub URLs so images and links render on `crates.io` and PyPI.

### Changed
- Added `homepage` metadata to `crates/weitzman/Cargo.toml` and updated `Cargo.lock` (`serde` / `serde_core` `1.0.230`).

## [0.4.0] - 2026-11-30

### Added
- Empirical-Bayes conjugate prior updates for repeated tool routing
  across episodes: `RewardDistribution::updated`,
  `CandidateBox::update_prior`, and
  `PandoraScheduler::update_prior(box_id, observations,
  prior_strength) -> BoxReservation`, which recomputes the box's
  reservation price and re-sorts the probe order. Posteriors stay in
  family: Beta-Bernoulli on normalized outcomes
  (`alpha += sum(y)`, `beta += sum(1 - y)`; the prior's strength is
  intrinsic, so `prior_strength` is ignored), Normal-Normal with the
  prior weighted as `prior_strength` pseudo-observations
  (`mean' = (k*mean + sum(x)) / (k + n)`,
  `std_dev' = std_dev * sqrt(k / (k + n))`; the `sqrt(k / (k + n))`
  form is what makes sequential updates compose exactly when the
  caller passes the accumulated strength), and Dirichlet-multinomial
  for discrete supports (total prior concentration `prior_strength`,
  observations counted to their nearest atom). `Uniform` refuses:
  the family has no conjugate posterior. Updates on a box already
  opened in the current episode are refused (`AlreadyOpened`) so a
  running episode's policy semantics stay those of its starting
  priors; apply updates between episodes, after `reset()`.
- Oracles (`crates/weitzman/tests/phase2_update_prior.rs`, 6 tests):
  every family's posterior checked against its closed form exactly;
  batch and sequential updates compose for Normal and Discrete;
  out-of-support Beta observations, non-finite observations, and
  invalid strengths refused; scheduler updates reorder the probe
  order and respect the episode boundary; a seeded 300-episode
  two-tool simulation (an overhyped N(8, 1) tool that truly pays
  N(2, 1) against an honest N(5, 1)) shows learning beating static
  priors by a wide margin. Benchmark gains a learning leg on a
  three-tool scenario with the same miscalibration pattern at bench
  scale: static 72.081 vs learned 73.063 mean net utility over 300
  episodes, the miscalibrated tool demoted to last in the learned
  reservation order; the main Best-of-8 line is unchanged
  (84.286 mean net, 60.49% compute saved). Test counts: **19 Rust**
  (3 unit + 16 integration, plus 1 doc test), **14 Python**.

## [0.1.0] - 2026-11-27

### Added
- Exact Martin Weitzman (1979) Pandora's Box reservation-price solver (`CandidateBox.{discrete, uniform, normal, beta}`) using Cody rational `erfc`, Lanczos `ln_gamma`, and Lentz continued-fraction `betainc`.
- Adaptive sequential & parallel batch search scheduler (`PandoraScheduler`, `next_action`, `next_batch`, `record_outcome`, `evaluate_episodes`) with DAG prerequisite precedence constraints and `pickle` binary snapshots.
- Pure-Rust `#![forbid(unsafe_code)]` core crate (`wasm32-unknown-unknown` compatible) + `PyO3` `abi3-py39` bindings, PEP 561 `.pyi` stubs, and 5,000-episode Best-of-8 benchmark (`benchmarks/bench_best_of_n.py`).
