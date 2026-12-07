<div align="center">

![weitzman, Pandora's Box optimal sequential search](./assets/banner.jpg)

# weitzman

**Order candidate models and tools using a single priority score, and stop searching the moment you already have an answer good enough to beat trying another.**

[![CI](https://github.com/david-engelmann/weitzman/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/weitzman/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](./crates/weitzman-py/pyproject.toml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/weitzman/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](./LICENSE)

[**The Problem**](#the-problem) · [**Did It Work?**](#did-it-actually-work) · [**Quickstart**](#30-second-quickstart) · [**Docs**](#install--docs)

</div>

---

## The Problem

Running Best-of-8 across expensive reasoning models, provers, and draft models spends 8x the compute even when your 2nd call already nailed the answer.

`weitzman` scores each candidate tool by combining its cost and upside variance into one priority number (`sigma`, its "reservation price"). It calls the top scorer first and stops immediately if the best answer seen so far already beats the next uncalled tool's priority score.

## Did It Actually Work?

**Beats running all 8 every time (-60.5% compute), but read the honest `scalepan` downgrade: it ties simple cheapest-first when options overlap.**

![weitzman compute savings and honest caveat](./assets/money-shot.svg)

| Search Policy (5,000 Best-of-8 episodes) | Avg Calls | Total Compute | Mean Net Quality |
| :--- | :--- | :--- | :--- |
| **`weitzman` (Pandora score)** | **1.81** | **41,284 (-60.5%)** | **84.29** |
| Cheapest-First (`>= 88`) | 6.65 | 67,691 | 79.60 |
| Fixed Best-of-8 (run all) | 8.00 | 104,500 | 72.68 |

**When it helps vs. when it does not (`scalepan` Q4/R2/S4 Downgrade):**
- **Where it helps:** When candidate tools have **sharply different costs and quality spreads** (like a `$0.50` drafter vs a `$6.00` reasoner vs a symbolic verifier above), knowing both cost and upside variance saves huge compute vs Best-of-8.
- **Honest downgrade (`scalepan` R2/S4):** When reward distributions overlap closely (`scalepan` Q4 300- and 1,500-episode tests), `weitzman` **tied simple cheapest-first** (winning base seed by +32.5, flipping negative `-14.6` and `-32.1` on 2 of 5 alternate seeds). Use cheapest-first unless your tools differ widely in variance.

## 30-Second Quickstart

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

![weitzman live terminal session](./assets/demo.svg)

</details>

## Install & Docs

**Rust** (`crates/weitzman`):

```toml
[dependencies]
weitzman = { git = "https://github.com/david-engelmann/weitzman" }
```

**Python 3.9+** (`crates/weitzman-py`):

```sh
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/weitzman-py/Cargo.toml
```

**Documentation:**
- [Design overview](./docs/design.md): How reservation prices unify cost, upside, and stopping
- [Reservation price math](./docs/reservation-prices.md): Exact solvers for Beta, Normal, Discrete, and Uniform priors
- [Scheduler & online learning](./docs/scheduler.md): Updating tool priors across repeated tasks
- [Benchmark JSON](./benchmarks/results/latest.json): 5,000-episode Best-of-8 and prior-learning numbers

## The Agent Economics Suite

| Library | What it does |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Route each agent action to the cheapest check that pays for itself |
| [`wald`](https://github.com/david-engelmann/wald) | Stop eval runs early without inflating false alarms |
| [`brierbook`](https://github.com/david-engelmann/brierbook) | Combine multiple AI judges while down-weighting correlated clones |
| [`kantor`](https://github.com/david-engelmann/kantor) | Pack the highest-value context into a token budget while cutting duplicates and broken deps |
| [`deror`](https://github.com/david-engelmann/deror) | Share scarce locks across agents without starvation or circular deadlocks |
| [`pigou`](https://github.com/david-engelmann/pigou) | Prioritize high-value agent requests during traffic spikes to stop 429 retry storms |
| **`weitzman`** *(this repo)* | Order expensive model/tool calls and stop once you have a good-enough answer |
| [`harsanyi`](https://github.com/david-engelmann/harsanyi) | Measure which workflow steps actually earn their cost and prune deadweight |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Pick subagent contractors using second-score auctions and anti-shirking escrows |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Compress noisy telemetry into compact signals and audit framing bias |
| [`walras`](https://github.com/david-engelmann/walras) | Balance shared GPU, context, and reviewer budgets across competing agent teams |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmark suite showing where each library beats simple baselines and where it does not |

## License

MIT. Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
