# Design: which candidate to try next, and when to stop

This page is the short version of why weitzman exists and what it measures. Every number below comes from a command on this page, run from a clone.

## The problem

An agent often has several ways to attempt a task. It can call a cheap model or an expensive one, run a heuristic, look up a cached answer, or invoke a specialist tool. Each attempt costs something, and its result is uncertain until it is tried. Two simple policies are common. Best-of-N tries every candidate and keeps the best result, which pays for every attempt even when the first one was already good enough. Cheapest-first tries candidates in order of cost until a result clears a fixed bar, which ignores how much each candidate might be worth.

## Why it matters now

Routing between models and tools has become a routine part of agent systems, and each extra attempt costs tokens, latency, or money. The question of which attempt to make next, and when to stop, comes up on every task, so a policy that answers it well pays off on every task.

## The mechanism

This is Weitzman's Pandora's Box problem. Each candidate is a box with an opening cost `c` and a prior over the value `V` inside. Each box gets a reservation price `sigma` that solves `E[max(V - sigma, 0)] = c`, the value at which the expected gain from opening the box exactly pays for opening it. The optimal policy, when the priors are right and boxes are opened one at a time, is to open boxes in descending order of `sigma` and stop as soon as the best value seen so far is at least the highest `sigma` among the boxes still closed.

`sigma` is not the mean. A wider prior raises it, because a box that might be very good is worth opening for its upside, and a higher cost lowers it. weitzman solves `sigma` exactly for discrete, uniform, Gaussian, and Beta priors, schedules prerequisites and parallel batches, replays recorded episodes to compare policies offline, and can update a box's prior from observed outcomes between episodes. [reservation-prices.md](./reservation-prices.md) and [scheduler.md](./scheduler.md) have the details.

## Measured results

### One decision

```bash
cargo run -p weitzman --example quickstart
```

```text
frontier_reasoner    sigma= 88.09  E[V]= 82.70  cost= 6.00
specialist_tool      sigma= 84.80  E[V]= 78.00  cost= 1.80
fast_coder           sigma= 82.80  E[V]= 62.50  cost= 0.50
After observing 98.0 -> Stop
```

The scheduler opens `frontier_reasoner` first because its `sigma` is highest. It observes 98.0, which beats every remaining `sigma`, so it stops without paying for the other two candidates.

### What moves a reservation price

```bash
cargo run -p weitzman --example option_value
```

```text
mean 70, cost 1.00, varying std_dev
  std_dev=  2.0  sigma= 69.62
  std_dev=  5.0  sigma= 72.46
  std_dev= 10.0  sigma= 79.02
  std_dev= 20.0  sigma= 95.11
mean 70, std_dev 10, varying cost
  cost=  0.10  sigma= 89.38
  cost=  1.00  sigma= 79.02
  cost=  4.00  sigma= 69.98
  cost= 10.00  sigma= 61.01
ranking by sigma, not by mean
  cheap_uncertain  E[V]= 68.00  cost= 0.50  sigma= 89.64
  pricey_steady    E[V]= 78.00  cost= 6.00  sigma= 72.13
```

With the mean fixed at 70, raising the standard deviation from 2 to 20 moves `sigma` from 69.62 to 95.11. With the prior fixed, raising the cost from 0.10 to 10.00 moves it from 89.38 down to 61.01. A cheap, uncertain box with a mean of 68 ranks above an expensive, steady box with a mean of 78.

### The benchmark

```bash
./.venv/bin/python benchmarks/bench_best_of_n.py
```

This needs the Python extension built first, as described in [python-and-benchmark.md](./python-and-benchmark.md). The script also prints timing lines, which vary from run to run and are left out here.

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

The first table replays 5,000 seeded episodes over 8 candidates. Net utility is the best value found minus the total cost spent. The Pandora scheduler opens 1.81 candidates per episode on average, spends 60.49 percent less than trying all 8, and has the highest mean net utility of the three policies, 84.286 against 72.681 for trying all 8 and 79.597 for cheapest-first with a bar of 88.

The second part runs 300 episodes in which one candidate's prior is wrong. `overhyped_model` advertises a mean of 74 but pays 45. With priors frozen, the mean net utility is 72.081. Updating each probed box's prior after every episode raises it to 73.063, and the learned order moves `overhyped_model` to last.

## Limits

- In the benchmark above, each episode's values are drawn from the same priors the scheduler is given. That is the setting in which the reservation-price rule is optimal, so it is the most favorable case for it.
- The pre-registered comparison in [scalepan](https://github.com/david-engelmann/scalepan) runs this crate on a different episode family against the same two baselines. There the Pandora scheduler and cheapest-first were indistinguishable at every scale tested, and scalepan's README reports that result.
- The optimality result covers independent boxes opened one at a time. Ordering under prerequisites applies the same rule to the boxes currently unlocked, and `next_batch` adds parallel probes with an estimated marginal-gain check. Both are principled rules, not proven optima.

## Where to go next

- [reservation-prices.md](./reservation-prices.md) for the four priors and how `sigma` is solved.
- [scheduler.md](./scheduler.md) for prerequisites, batches, offline evaluation, and snapshots.
- [learning.md](./learning.md) for carrying outcomes into priors.
- [../examples/README.md](../examples/README.md) for every runnable example with its output.
