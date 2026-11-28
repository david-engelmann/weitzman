"""Minimal quickstart for weitzman Pandora's Box adaptive sequential search."""

from __future__ import annotations

import weitzman


def main() -> None:
    boxes = [
        weitzman.CandidateBox.beta("fast_coder", cost=0.50, alpha=5.0, beta=3.0, scale=100.0),
        weitzman.CandidateBox.discrete(
            "frontier_reasoner",
            cost=6.00,
            values=[20.0, 75.0, 99.0],
            probs=[0.10, 0.35, 0.55],
        ),
        weitzman.CandidateBox.normal("specialist_tool", cost=1.80, mean=78.0, std_dev=11.0),
    ]
    sched = weitzman.PandoraScheduler(boxes, outside_option=40.0)
    for r in sched.reservations():
        print(f"{r.id:<20} sigma={r.reservation_price:6.2f}  cost={r.probe_cost:5.2f}")

    step = sched.next_action()
    assert step.action == "probe"
    sched.record_outcome(step.probe_ids[0], 98.0)
    print(f"After observing 98.0 -> action={sched.next_action().action}")


if __name__ == "__main__":
    main()
