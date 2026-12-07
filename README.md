<div align="center">

![weitzman, Pandora's Box optimal sequential search](./assets/banner.jpg)

# weitzman

weitzman decides which candidate model, tool, or reasoning branch to try next and when to stop, by computing each candidate's Weitzman reservation price from its cost and value prior and probing in descending order until the best value seen beats every remaining price.

[![CI](https://github.com/david-engelmann/weitzman/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/weitzman/actions/workflows/ci.yml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/weitzman/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](./LICENSE)

</div>

---

## 30-second run

From a clone, with a Rust toolchain installed:

```bash
cargo run -p weitzman --example quickstart
```

Output:

```text
frontier_reasoner    sigma= 88.09  E[V]= 82.70  cost= 6.00
specialist_tool      sigma= 84.80  E[V]= 78.00  cost= 1.80
fast_coder           sigma= 82.80  E[V]= 62.50  cost= 0.50
After observing 98.0 -> Stop
```

Each line is a candidate with its reservation price `sigma`, prior mean `E[V]`, and cost to try. The scheduler opens the highest `sigma` first. Once it observes 98.0, no remaining candidate's `sigma` exceeds that value, so it stops without paying for the other two. The gap in `sigma` is much smaller than the gap in mean, since `sigma` also prices in cost and spread. `fast_coder` trails `frontier_reasoner` by 20.20 in mean but only 5.29 in `sigma`.

![weitzman quickstart, captured from a real run](./assets/quickstart-demo.svg)

Prerequisites and parallel batches:

```bash
cargo run -p weitzman --example batch
```

```text
unit_tests   sigma= 93.68  cost=0.50  after=["draft_patch"]
draft_patch  sigma= 82.00  cost=1.00  after=[]
big_model    sigma= 79.70  cost=5.00  after=[]
small_model  sigma= 79.60  cost=0.40  after=[]
batch of up to 3 -> ["draft_patch", "big_model", "small_model"]
after draft_patch=74.0 -> Probe ["unit_tests"]
probe spend so far: 1.00
```

`unit_tests` has the highest price but waits for `draft_patch`, its prerequisite.

![weitzman Best-of-8 benchmark results](./assets/money-shot.svg)

![weitzman benchmark, captured from a real run](./assets/demo.svg)

---

## Scope

| Surface | What it does | Entry point |
| :--- | :--- | :--- |
| Reservation prices | Solves `E[max(V - sigma, 0)] = cost` for discrete, uniform, normal, and scaled Beta priors | `CandidateBox::reservation_price` |
| Sequential policy | Recommends the next box to open or the stop, given what has been observed | `PandoraScheduler::next_action` |
| Prerequisites | Respects an acyclic "open A before B" graph and rejects cycles at construction | `CandidateBox` `prerequisite_ids` |
| Parallel batches | Recommends up to `max_parallel` boxes at once, dropping slots whose marginal gain does not cover their cost | `PandoraScheduler::next_batch` |
| Across-episode learning | Folds realized outcomes into a box's prior between episodes with the exact conjugate update for Beta, Normal, and Discrete priors | `PandoraScheduler::update_prior` |
| Offline evaluation | Replays outcome rows against open-everything and cheapest-first baselines | `PandoraScheduler::evaluate_episodes` |
| Snapshots | Binary save and load of the scheduler and its live search state | `to_bytes`, `from_bytes` |
| Python bindings | The same API as a PyO3 extension module | `crates/weitzman-py` |

| Out of scope | Notes |
| :--- | :--- |
| Learning the priors | Callers supply each box's distribution |
| Correlated boxes | Reservation prices assume each box's value is independent of the others |
| Running the candidates | The scheduler recommends, the caller opens boxes and reports values with `record_outcome` |
| Network, async, or unsafe code | The core crate forbids `unsafe` |

The single-box reservation-price rule is optimal for independent boxes without prerequisites. With prerequisites the scheduler follows the same descending order over the boxes that are currently unlocked, and the batch rule is a heuristic.

---

## Installation

The `weitzman` crate and Python package are not published to crates.io or PyPI yet; install from GitHub.

### Rust (from git, zero Python dependencies)

```bash
cargo add weitzman --git https://github.com/david-engelmann/weitzman
```

### Python (build from a clone)

```bash
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/weitzman-py/Cargo.toml
```

---

## Python

```python
import weitzman

boxes = [
    weitzman.CandidateBox.beta("fast_coder", cost=0.50, alpha=5.0, beta=3.0, scale=100.0),
    weitzman.CandidateBox.discrete("frontier_reasoner", cost=6.00, values=[20.0, 75.0, 99.0], probs=[0.10, 0.35, 0.55]),
]
sched = weitzman.PandoraScheduler(boxes, outside_option=40.0)
step = sched.next_action()
sched.record_outcome(step.probe_ids[0], 98.0)
assert sched.next_action().action == "stop"
```

Building the extension is covered in [docs/python-and-benchmark.md](./docs/python-and-benchmark.md).

---

## Benchmark

5,000 seeded Best-of-8 routing episodes. Reproduce with `./.venv/bin/python benchmarks/bench_best_of_n.py` after the Python setup. The runtime lines the script also prints are omitted below.

```text
weitzman Best-of-8 Sequential Search Benchmark (N = 5000 episodes, 8 candidates)
Top reservation order: symbolic_verifier_synth(90.9) -> frontier_reasoner(81.4) -> mid_coder_sonnet(80.1) -> specialist_prover(76.1) ...
------------------------------------------------------------------------------------
Policy                       Avg Probes    Total Compute   Mean Net Utility
------------------------------------------------------------------------------------
weitzman (Pandora Box)             1.81          41284.2             84.286
Fixed Best-of-8                    8.00         104500.0             72.681
Cheapest-First (>=88)              6.65          67690.9             79.597
------------------------------------------------------------------------------------
Compute saved vs Fixed Best-of-8: 60.49%

Across-episode learning leg (300 episodes, one miscalibrated prior)
Static priors mean net utility:  72.081
Learned priors mean net utility: 73.063
Learned reservation order: mid_coder(72.9) -> cheap_shot(56.2) -> overhyped_model(55.5)
```

<!-- bench-provenance:start -->
> **Library time:** 2.21 ms (final run) · median wall **1296.4 ms** over 5 runs · AMD EPYC 9D25 (shared VM) · rustc 1.91.1 · Python 3.12.3 · measured at parent 3ede325 · [raw results](./benchmarks/results/latest.json)
<!-- bench-provenance:end -->

The cross-library comparison in [scalepan](https://github.com/david-engelmann/scalepan) runs this crate on a different episode family and reports the result there.

---

## The Agent Economics Suite

Each library implements one mechanism for one decision an autonomous agent system makes repeatedly.

| Library | Mechanism |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Costly state verification, Bellman cascades, and spot-audit scheduling |
| [`wald`](https://github.com/david-engelmann/wald) | Anytime-valid betting e-processes, confidence sequences, and drift detectors |
| [`brierbook`](https://github.com/david-engelmann/brierbook) | Correlation-discounted judge markets, calibration reports, and Bayesian Truth Serum |
| [`kantor`](https://github.com/david-engelmann/kantor) | Shadow-priced, dependency-closed context compilation and submodular overlap discounting |
| [`deror`](https://github.com/david-engelmann/deror) | Non-monetary karma clearinghouse, matching, advance locks, and deadlock netting |
| [`pigou`](https://github.com/david-engelmann/pigou) | Multi-resource congestion tolls, per-tenant budget caps, and queue admission pricing |
| **`weitzman`** *(this repo)* | Pandora's Box reservation prices, conjugate prior updates, and sequential search |
| [`harsanyi`](https://github.com/david-engelmann/harsanyi) | Counterfactual DAG Shapley credit attribution, Owen sampling, and step pruning |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Second-score procurement auctions, optimal reserve scores, VCG, and escrows |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Rational-inattention channel frontier compression and persuasion auditing |
| [`walras`](https://github.com/david-engelmann/walras) | Fisher, CES, and Arrow-Debreu general equilibrium clearing with KKT certificates |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmarks comparing each mechanism against strong baselines |

---
## Documentation

- [docs/README.md](./docs/README.md) is the index.
- [docs/design.md](./docs/design.md) explains the problem, the mechanism, and the measured results, with the commands that reproduce each number.
- [docs/reservation-prices.md](./docs/reservation-prices.md) covers the four priors, how `sigma` is solved, and input rules.
- [docs/scheduler.md](./docs/scheduler.md) covers the stopping rule, prerequisites, batches, offline evaluation, and snapshots.
- [docs/learning.md](./docs/learning.md) covers carrying realized outcomes into priors between episodes.
- [docs/python-and-benchmark.md](./docs/python-and-benchmark.md) covers the Python setup, how to reproduce the benchmark, and how to regenerate the demo images.
- [examples/README.md](./examples/README.md) lists every runnable Rust and Python example with its output.
- [CHANGELOG.md](./CHANGELOG.md), [CONTRIBUTING.md](./CONTRIBUTING.md), and [SECURITY.md](./SECURITY.md).

---

## License

MIT. Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
