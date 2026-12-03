"""How spread and cost move a reservation price.

The Python port of the Rust option_value example.
"""

from __future__ import annotations

import weitzman


def main() -> None:
    print("mean 70, cost 1.00, varying std_dev")
    for sd in [2.0, 5.0, 10.0, 20.0]:
        b = weitzman.CandidateBox.normal("box", cost=1.00, mean=70.0, std_dev=sd)
        print(f"  std_dev={sd:>5.1f}  sigma={b.reservation_price():>6.2f}")

    print("mean 70, std_dev 10, varying cost")
    for cost in [0.10, 1.00, 4.00, 10.00]:
        b = weitzman.CandidateBox.normal("box", cost=cost, mean=70.0, std_dev=10.0)
        print(f"  cost={cost:>6.2f}  sigma={b.reservation_price():>6.2f}")

    cheap = weitzman.CandidateBox.normal("cheap_uncertain", cost=0.50, mean=68.0, std_dev=15.0)
    pricey = weitzman.CandidateBox.normal("pricey_steady", cost=6.00, mean=78.0, std_dev=4.0)
    print("ranking by sigma, not by mean")
    for b in [cheap, pricey]:
        print(
            f"  {b.id:<16} E[V]={b.expected_gross_value():>6.2f}  "
            f"cost={b.cost:>5.2f}  sigma={b.reservation_price():>6.2f}"
        )


if __name__ == "__main__":
    main()
