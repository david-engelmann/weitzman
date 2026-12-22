<div align="center">

![weitzman, sequential model and tool routing](https://raw.githubusercontent.com/david-engelmann/weitzman/main/assets/banner.jpg)

# weitzman

**Order model and tool calls and stop early using Weitzman's Pandora's Box reservation prices**

[![CI](https://github.com/david-engelmann/weitzman/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/weitzman/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/weitzman?style=flat-square&color=F59E0B)](https://crates.io/crates/weitzman)
[![docs.rs](https://img.shields.io/docsrs/weitzman?style=flat-square)](https://docs.rs/weitzman)
[![PyPI](https://img.shields.io/pypi/v/weitzman?style=flat-square&color=3776AB)](https://pypi.org/project/weitzman/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](https://github.com/david-engelmann/weitzman/blob/main/crates/weitzman-py/pyproject.toml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](https://github.com/david-engelmann/weitzman/blob/main/crates/weitzman/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](https://github.com/david-engelmann/weitzman/blob/main/LICENSE)

[**The Problem**](#the-problem) · [**Did It Work?**](#did-it-actually-work) · [**Quickstart**](#30-second-quickstart) · [**Docs**](#install--docs)

</div>

---

## The Problem

Running Best-of-8 across expensive reasoning models, provers, and draft models spends 8x the compute even when your 2nd call already nailed the answer.

`weitzman` scores each candidate tool by combining its cost and upside variance into one priority number (`sigma`, its "reservation price"). It calls the top scorer first and stops immediately if the best answer seen so far already beats the next uncalled tool's priority score.

## Did It Actually Work?

**Verdict: Tie against simple cheapest-first (`+0.17` mean net utility across R2's 5 alternate seeds, range `-32.09` to `+21.47`, sign pattern `++-+-`). Role: reference / teaching implementation of Weitzman's Pandora's Box reservation rule.**

![weitzman honest tie against cheapest-first](https://raw.githubusercontent.com/david-engelmann/weitzman/main/assets/money-shot.svg)

In the pre-registered [`scalepan` v0.5 audit](https://github.com/david-engelmann/scalepan/blob/main/docs/results.md) (confirming the Q4/R2/S4 downgrade across overlapping distributions, 300 episodes/seed):

| Search Policy | Mean Net Utility (R2 Alt 5 Seeds) | Margin (`weitzman` - Baseline) | Sign Pattern | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **`weitzman` (Pandora score)** | 25,823.4 | **`+0.17`** (`-32.09` to `+21.47`) | `++-+-` | **Tie** |
| **Cheapest-first** *(strongest simple baseline)* | 25,823.2 | baseline (indistinguishable) | baseline | **Tie** |

**Assumptions & when it separates:**
- **Seed-dependent tie on overlapping rewards:** Across the base seed plus `R2` (`20261129` `+32.5`, and alternates `+20.6`, `+5.5`, `-14.6`, `+21.5`, `-32.1`) and at `1,500` episodes (`S4`: `seed 20261203` stays negative `-4.0`), Pandora's reservation index is statistically indistinguishable from running the cheapest model first and stopping at a threshold.
- **Scenario dependence:** Pandora scheduling separates mainly when candidate reward variances and probe costs diverge sharply (`fast_draft` vs expensive deep prover with mismatched stops, e.g. `+96.5` / `+137.6` under cost-regime shifts in `R2`), where plain cheapest-first thresholds become suboptimal.

## 30-Second Quickstart

```sh
pip install weitzman   # Python 3.9+ (prebuilt wheels)
cargo add weitzman   # Rust
```

**Rust:**

```sh
git clone https://github.com/david-engelmann/weitzman
cd weitzman
cargo run -q -p weitzman --example quickstart
```

Output:

```text
frontier_reasoner    sigma= 88.09  E[V]= 82.70  cost= 6.00
specialist_tool      sigma= 84.80  E[V]= 78.00  cost= 1.80
fast_coder           sigma= 82.80  E[V]= 62.50  cost= 0.50
After observing 98.0 -> Stop
```

**Python:**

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

<details>
<summary>Terminal session recording</summary>

![weitzman live terminal session](https://raw.githubusercontent.com/david-engelmann/weitzman/main/assets/demo.svg)

</details>

## Install & Docs

**Rust** (`crates/weitzman`):

```sh
cargo add weitzman
```

Or in `Cargo.toml`:

```toml
[dependencies]
weitzman = "0.4"
```

**Python 3.9+** (`crates/weitzman-py`):

```sh
pip install weitzman
```

Prebuilt wheels for Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `aarch64`), and Windows (`x64`) are also attached to [GitHub Releases](https://github.com/david-engelmann/weitzman/releases/latest). Or build from source:

```sh
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/weitzman-py/Cargo.toml
```

**Documentation:**
- [Design overview](https://github.com/david-engelmann/weitzman/blob/main/docs/design.md): How reservation prices unify cost, upside, and stopping
- [Reservation price math](https://github.com/david-engelmann/weitzman/blob/main/docs/reservation-prices.md): Exact solvers for Beta, Normal, Discrete, and Uniform priors
- [Scheduler & online learning](https://github.com/david-engelmann/weitzman/blob/main/docs/scheduler.md): Updating tool priors across repeated tasks
- [Benchmark JSON](https://github.com/david-engelmann/weitzman/blob/main/benchmarks/results/latest.json): 5,000-episode Best-of-8 and prior-learning numbers

## The Agent Economics Suite

| Library | What it does |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Decide when to trust, verify, or block agent actions using tiered verification thresholds and spot audits |
| [`wald`](https://github.com/david-engelmann/wald) | Early stopping for AI evals and drift monitors using anytime-valid sequential e-processes |
| [`brierbook`](https://github.com/david-engelmann/brierbook) | Aggregate AI judge scores using Brier scoring, correlation discounting, and Bayesian Truth Serum |
| [`kantor`](https://github.com/david-engelmann/kantor) | Pack high-value chunks into an LLM context budget using shadow pricing, dependency closure, and deduplication |
| [`deror`](https://github.com/david-engelmann/deror) | Schedule shared locks across AI agents using karma credits, stable matching, and deadlock cycle netting |
| [`pigou`](https://github.com/david-engelmann/pigou) | Prevent 429 retry storms across AI agent fleets using priority admission and dynamic congestion pricing |
| **`weitzman`** *(this repo)* | Order model and tool calls and stop early using Weitzman's Pandora's Box reservation prices |
| [`harsanyi`](https://github.com/david-engelmann/harsanyi) | Attribute credit and prune deadweight steps in multi-agent DAGs using Shapley values |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Pick the best agent bid and verify delivery using truthful VCG auctions and refundable deposits |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Compress agent telemetry and audit misleading summaries using rational inattention and Bayesian persuasion |
| [`walras`](https://github.com/david-engelmann/walras) | Allocate shared GPU, token, and review budgets across agent teams using Fisher market equilibrium |
| [`cambist`](https://github.com/david-engelmann/cambist) | Unified v1.0.0 umbrella crate (`cargo add cambist`, `pip install cambist`), 6-stage `ClearingFloor`, and [live WASM playground](https://david-engelmann.github.io/cambist/) |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmark suite and [static empirical report site](https://david-engelmann.github.io/scalepan/) comparing agent-economics libraries against strong simple baselines on shared random streams |

## License

MIT. Copyright (c) 2026 David Engelmann. See [LICENSE](https://github.com/david-engelmann/weitzman/blob/main/LICENSE).
