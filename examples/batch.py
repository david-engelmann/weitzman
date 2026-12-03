"""Prerequisite-aware search and parallel batch probing, the Python port of the Rust batch example.

unit_tests can only be opened after draft_patch, and next_batch keeps a
second parallel slot only when its marginal gain over the slots already
chosen covers its cost.
"""

from __future__ import annotations

import json

import weitzman


def main() -> None:
    boxes = [
        weitzman.CandidateBox.normal("draft_patch", cost=1.00, mean=70.0, std_dev=12.0),
        weitzman.CandidateBox.uniform(
            "unit_tests", cost=0.50, low=60.0, high=100.0, prerequisite_ids=["draft_patch"]
        ),
        weitzman.CandidateBox.beta("big_model", cost=5.00, alpha=8.0, beta=2.0, scale=100.0),
        weitzman.CandidateBox.normal("small_model", cost=0.40, mean=66.0, std_dev=10.0),
    ]
    sched = weitzman.PandoraScheduler(boxes)
    for r in sched.reservations():
        print(
            f"{r.id:<12} sigma={r.reservation_price:6.2f}  cost={r.probe_cost:4.2f}  "
            f"after={json.dumps(r.prerequisite_ids)}"
        )

    batch = sched.next_batch(3)
    print(f"batch of up to 3 -> {json.dumps(batch.probe_ids)}")

    sched.record_outcome("draft_patch", 74.0)
    step = sched.next_action()
    print(f"after draft_patch=74.0 -> {step.action.capitalize()} {json.dumps(step.probe_ids)}")
    print(f"probe spend so far: {sched.total_probe_spend:.2f}")


if __name__ == "__main__":
    main()
