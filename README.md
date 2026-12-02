<div align="center">

![weitzman — Pandora's Box Optimal Sequential Search](./assets/banner.jpg)

# weitzman

**Pandora's Box optimal sequential search, exact reservation prices, and adaptive Best-of-N probing for multi-agent tool and reasoning routing.**

[![Crates.io](https://img.shields.io/crates/v/weitzman.svg?style=flat-square&logo=rust)](https://crates.io/crates/weitzman)
[![PyPI](https://img.shields.io/pypi/v/weitzman.svg?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/weitzman/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/weitzman/)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/weitzman/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](./LICENSE)

</div>

---

## Why `weitzman` Exists

Fixed `Best-of-8` code generation burns $8\times$ tokens even when candidate #1 already solved the task cleanly, while naive `cheapest-first` routing wastes Sequential budget probing low-ceiling tools before ever consulting high-upside verifiers or reasoners.

Named after **Martin L. Weitzman** (1979), `weitzman` computes exact **reservation prices** $\sigma_i$ across Beta, Gaussian, Uniform, and Empirical/Discrete priors (`E[max(V_i - sigma_i, 0)] = c_i`), probes in optimal descending $\sigma_i$ order (respecting DAG prerequisites), stops the instant $v^* \ge \max_i \sigma_i$, and prunes redundant parallel batch slots (`next_batch`).

![weitzman Best-of-8 money shot](./assets/money-shot.svg)

---

## Live Terminal Session

![weitzman live terminal session](./assets/demo.svg)

---

## Installation

### Python (`PyPI` — prebuilt `abi3` wheels)

```bash
pip install weitzman
# or with uv:
uv add weitzman
```

### Rust (`crates.io` — zero Python dependencies)

```bash
cargo add weitzman
```

---

## Quickstart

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

---

## Benchmark: 5,000 Best-of-8 Routing Episodes

Reproduce locally with `./.venv/bin/python benchmarks/bench_best_of_n.py`:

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
> **Library time:** 2.21 ms (final run) · median wall **1296.4 ms** over 5 runs · AMD EPYC 9D25 (Muse VM, shared) · rustc 1.91.1 · Python 3.12.3 · measured at parent 3ede325 · [raw results](./benchmarks/results/latest.json)
<!-- bench-provenance:end -->

## Across-Episode Learning (0.4.0)

`PandoraScheduler.update_prior(box_id, observations, prior_strength)` carries realized episode outcomes into a box's prior for the next episode's routing, using the exact conjugate posterior of each family: Beta–Bernoulli on normalized outcomes for `Beta` boxes, Normal–Normal with the prior weighted as `prior_strength` pseudo-observations for `Normal` boxes, and Dirichlet–multinomial (observations counted to their nearest support atom) for `Discrete` boxes. Sequential updates compose exactly when the caller passes the accumulated strength. `Uniform` boxes refuse the update — the family has no conjugate posterior, and an endpoint-only rule would discard the interior evidence. Updates are refused mid-episode for opened boxes; apply them between episodes, after `reset()`.

The benchmark's learning leg makes one tool lie about itself (advertised N(74, 13.5), truly N(45, 13.5)) next to two honest tools: over 300 episodes the learned scheduler demotes the liar to last in the reservation order and lifts mean net utility from 72.081 (static priors) to 73.063. The gain is deliberately reported at its real size — the miscalibrated probe is cheap, so the prize for catching it is bounded — and the Rust oracle suite pins the same effect at a wider margin on a two-tool scenario, plus the closed-form posterior of every family.

---

## The Agent Economics Suite

| Library | Mechanism | Production Problem Solved |
| :--- | :--- | :--- |
| [**`chow`**](https://github.com/david-engelmann/chow) | Costly State Verification & Bellman Cascades | Routes noisy inspection tiers & Stackelberg spot audits (`-75.0%` cost vs. static cutoff). |
| [**`wald`**](https://github.com/david-engelmann/wald) | Anytime-Valid Betting E-Processes & A/B | Sequential evals, drift detectors & `e-BH` FDR (`-63.6%` samples, valid $\alpha \le 5\%$). |
| [**`brierbook`**](https://github.com/david-engelmann/brierbook) | Cholesky Correlation LMSR & Truth Serum | Discounts correlated LLM judge clones + small-$N$ RBTS (`82.2%` vs. `63.0%` majority vote). |
| [**`kantor`**](https://github.com/david-engelmann/kantor) | Picard Min-Cut & Shadow-Price Context Compiler | Exact DAG ancestor closures with KV-cache & spam pricing (`100.3%` util @ `19.0%` cost). |
| [**`deror`**](https://github.com/david-engelmann/deror) | Karma Clearinghouse, Bundles & Cycle Netting | Non-monetary Gale-Shapley / Walrasian locks & deadlock swaps (`1.0 ep` p99, `0` lockouts). |
| [**`pigou`**](https://github.com/david-engelmann/pigou) | EIP-1559 Congestion Tolls & Naor Admission | Multi-resource token base-fees & queue tolls (`0` HTTP 429 storms, live `kantor` $\lambda_t$). |
| **`weitzman`** *(this repo)* | Pandora's Box Optimal Sequential Search | Exact reservation-price Best-of-$N$ & DAG probing (`>55%` compute saved vs. fixed Best-of-$N$). |
| [**`harsanyi`**](https://github.com/david-engelmann/harsanyi) | Counterfactual DAG Shapley & Agent Pruning | Order-ideal Harsanyi attribution, synergy matrices & deadweight subagent pruning. |
| [**`vickrey`**](https://github.com/david-engelmann/vickrey) | Second-Score Auctions, VCG & Escrows | Multi-attribute subagent procurement & Holmström–Laffont anti-shirking bonds. |
| [**`kamenica`**](https://github.com/david-engelmann/kamenica) | Rational Inattention & Persuasion Auditing | Blahut–Arimoto telemetry compression & selective-disclosure sycophancy detection. |
| [**`walras`**](https://github.com/david-engelmann/walras) | Fisher DRF & Arrow–Debreu General Equilibrium | Multi-resource Eisenberg–Gale / Leontief DRF shadow prices & 11-crate full-stack clearing. |

---

## License

MIT License — Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
