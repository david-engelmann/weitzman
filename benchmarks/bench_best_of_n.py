"""Benchmark: 5,000 Best-of-N coding & tool-routing episodes across 8 heterogeneous candidates.

Compares:
  1. `weitzman` (Pandora's Box reservation-price adaptive search)
  2. Fixed Best-of-8 (unconditionally runs all 8 candidates and picks the highest score)
  3. Naive Cheapest-First (`cutoff >= 88.0`)
"""

from __future__ import annotations

import math
import time

import weitzman


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def u01(seed: int) -> float:
    u = (splitmix64(seed) >> 11) / float(1 << 53)
    return min(max(u, 1e-12), 1.0 - 1e-12)


def box_muller(s1: int, s2: int) -> float:
    return math.sqrt(-2.0 * math.log(u01(s1))) * math.cos(2.0 * math.pi * u01(s2))


def sample_gamma_int_or_half(alpha: float, seed_base: int) -> float:
    # Deterministic Marsaglia-Tsang Gamma sampler for alpha >= 1
    d = alpha - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    attempt = 0
    while True:
        s = seed_base + attempt * 17
        attempt += 1
        x = box_muller(s, s + 3)
        v = 1.0 + c * x
        if v <= 0.0:
            continue
        v3 = v * v * v
        u = u01(s + 7)
        if u < 1.0 - 0.0331 * (x * x) * (x * x):
            return d * v3
        if math.log(u) < 0.5 * x * x + d * (1.0 - v3 + math.log(v3)):
            return d * v3


def sample_beta(a: float, b: float, seed_base: int) -> float:
    ga = sample_gamma_int_or_half(a, seed_base)
    gb = sample_gamma_int_or_half(b, seed_base + 503)
    return ga / (ga + gb)


def run_benchmark() -> None:
    t_wall0 = time.perf_counter()
    # 8 heterogeneous candidate branches/models (costs in normalized compute units, scores in [0, 100])
    boxes = [
        weitzman.CandidateBox.uniform("regex_heuristic", cost=0.35, low=15.0, high=68.0),
        weitzman.CandidateBox.uniform("cached_snippet", cost=0.55, low=20.0, high=74.0),
        weitzman.CandidateBox.beta("small_drafter_a", cost=0.90, alpha=4.0, beta=3.0, scale=92.0),
        weitzman.CandidateBox.beta("small_drafter_b", cost=1.10, alpha=4.5, beta=3.0, scale=94.0),
        weitzman.CandidateBox.discrete(
            "symbolic_verifier_synth",
            cost=2.60,
            values=[0.0, 60.0, 99.0],
            probs=[0.52, 0.16, 0.32],
        ),
        weitzman.CandidateBox.beta("mid_coder_sonnet", cost=3.20, alpha=8.0, beta=2.2, scale=98.0),
        weitzman.CandidateBox.normal("specialist_prover", cost=4.40, mean=74.0, std_dev=13.5),
        weitzman.CandidateBox.beta("frontier_reasoner", cost=7.80, alpha=13.0, beta=1.8, scale=100.0),
    ]

    n_episodes = 5_000
    outcomes: list[list[float]] = []
    disc_vals = [0.0, 60.0, 99.0]
    disc_cums = [0.52, 0.68, 1.0]

    for ep in range(n_episodes):
        sb = ep * 10_000 + 41
        v0 = 15.0 + 53.0 * u01(sb + 1)
        v1 = 20.0 + 54.0 * u01(sb + 2)
        v2 = 92.0 * sample_beta(4.0, 3.0, sb + 100)
        v3 = 94.0 * sample_beta(4.5, 3.0, sb + 1_200)
        ud = u01(sb + 3)
        v4 = disc_vals[0] if ud < disc_cums[0] else (disc_vals[1] if ud < disc_cums[1] else disc_vals[2])
        v5 = 98.0 * sample_beta(8.0, 2.2, sb + 2_400)
        v6 = 74.0 + 13.5 * box_muller(sb + 4, sb + 5)
        v7 = 100.0 * sample_beta(13.0, 1.8, sb + 3_600)
        outcomes.append([v0, v1, v2, v3, v4, v5, v6, v7])

    t0 = time.perf_counter()
    sched = weitzman.PandoraScheduler(boxes, outside_option=30.0)
    rep = sched.evaluate_episodes(outcomes, cheapest_stop_threshold=88.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    cost_saving_vs_all = 100.0 * (1.0 - rep.weitzman_total_cost / rep.best_of_all_total_cost)
    order_str = " -> ".join(f"{r.id}({r.reservation_price:.1f})" for r in sched.reservations()[:4])
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    print(
        f"weitzman Best-of-8 Sequential Search Benchmark (N = {n_episodes} episodes, 8 candidates)\n"
        f"Top reservation order: {order_str} ...\n"
        f"Runtime: {elapsed_ms:.2f} ms\n"
        f"Wall time: {wall_ms:.2f} ms (incl. baselines & data generation)\n"
        f"------------------------------------------------------------------------------------\n"
        f"{'Policy':<26} {'Avg Probes':>12} {'Total Compute':>16} {'Mean Net Utility':>18}\n"
        f"------------------------------------------------------------------------------------\n"
        f"{'weitzman (Pandora Box)':<26} {rep.weitzman_avg_probes:>12.2f} {rep.weitzman_total_cost:>16.1f} {rep.weitzman_net_utility / n_episodes:>18.3f}\n"
        f"{'Fixed Best-of-8':<26} {rep.best_of_all_avg_probes:>12.2f} {rep.best_of_all_total_cost:>16.1f} {rep.best_of_all_net_utility / n_episodes:>18.3f}\n"
        f"{'Cheapest-First (>=88)':<26} {rep.cheapest_first_avg_probes:>12.2f} {rep.cheapest_first_total_cost:>16.1f} {rep.cheapest_first_net_utility / n_episodes:>18.3f}\n"
        f"------------------------------------------------------------------------------------\n"
        f"Compute saved vs Fixed Best-of-8: {cost_saving_vs_all:.2f}%"
    )


if __name__ == "__main__":
    run_benchmark()
