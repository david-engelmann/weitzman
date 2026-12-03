"""The reservation-price identity, offline policy evaluation, and a mid-search snapshot.

The Python port of the Rust offline_and_snapshots example.
"""

from __future__ import annotations

import json

import weitzman


def main() -> None:
    boxes = [
        weitzman.CandidateBox.uniform("cheap_draft", cost=0.50, low=40.0, high=80.0),
        weitzman.CandidateBox.normal("strong_model", cost=4.00, mean=75.0, std_dev=12.0),
        weitzman.CandidateBox.discrete("long_shot", cost=1.00, values=[10.0, 95.0], probs=[0.80, 0.20]),
    ]
    for box in boxes:
        sigma = box.reservation_price()
        print(f"{box.id:<13} sigma={sigma:6.2f}  E[max(V - sigma, 0)]={box.expected_excess(sigma):.4f}  cost={box.cost:.2f}")

    sched = weitzman.PandoraScheduler(boxes)
    outcomes = [
        [55.0, 82.0, 10.0],
        [78.0, 70.0, 95.0],
        [42.0, 90.0, 10.0],
        [66.0, 61.0, 10.0],
    ]
    report = sched.evaluate_episodes(outcomes, cheapest_stop_threshold=75.0)
    print(f"episodes={report.episodes}")
    print(
        f"weitzman        net={report.weitzman_net_utility:7.2f}  "
        f"avg_probes={report.weitzman_avg_probes:.2f}  spend={report.weitzman_total_cost:.2f}"
    )
    print(
        f"open every box  net={report.best_of_all_net_utility:7.2f}  "
        f"avg_probes={report.best_of_all_avg_probes:.2f}  spend={report.best_of_all_total_cost:.2f}"
    )
    print(
        f"cheapest-first  net={report.cheapest_first_net_utility:7.2f}  "
        f"avg_probes={report.cheapest_first_avg_probes:.2f}  spend={report.cheapest_first_total_cost:.2f}"
    )

    first = sched.next_action()
    sched.record_outcome(first.probe_ids[0], 10.0)
    data = sched.to_bytes()
    restored = weitzman.PandoraScheduler.from_bytes(data)
    print(
        f"opened {first.probe_ids[0]} -> 10.0, current_best={sched.current_best}, "
        f"spend={sched.total_probe_spend:.2f}"
    )
    a, r = sched.next_action(), restored.next_action()
    same = (a.action, a.probe_ids, a.commit_id) == (r.action, r.probe_ids, r.commit_id)
    print(f"snapshot of {len(data)} bytes; restored next step matches = {same}")
    print(f"next step: {a.action.capitalize()} {json.dumps(a.probe_ids)}")


if __name__ == "__main__":
    main()
