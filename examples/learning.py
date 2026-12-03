"""Carry realized outcomes into a box's prior between episodes, the Python port of the Rust learning example.

One tool advertises a high mean but delivers much less. After an episode,
update_prior folds the observed rewards into its Normal prior and the probe
order changes for the next episode.
"""

from __future__ import annotations

import weitzman


def print_order(label: str, sched: weitzman.PandoraScheduler) -> None:
    print(label)
    for r in sched.reservations():
        print(f"  {r.id:<16} sigma={r.reservation_price:6.2f}  E[V]={r.expected_gross_value:6.2f}")


def main() -> None:
    boxes = [
        weitzman.CandidateBox.normal("overhyped_model", cost=1.0, mean=74.0, std_dev=13.5),
        weitzman.CandidateBox.normal("mid_coder", cost=2.0, mean=70.0, std_dev=8.0),
    ]
    sched = weitzman.PandoraScheduler(boxes, outside_option=30.0)
    print_order("Advertised priors", sched)

    # Realized rewards seen for the overhyped tool in earlier episodes.
    observed = [44.0, 47.5, 41.0, 49.0, 45.5]
    sched.reset()
    updated = sched.update_prior("overhyped_model", observed, prior_strength=4.0)
    print(f"Updated overhyped_model: sigma={updated.reservation_price:.2f}  E[V]={updated.expected_gross_value:.2f}")
    print_order("Learned priors", sched)


if __name__ == "__main__":
    main()
