//! How spread and cost move a reservation price.
//!
//! A reservation price `sigma` solves `E[max(V - sigma, 0)] = cost`. Holding
//! the mean fixed, a wider prior raises `sigma`, because a box that might
//! turn out very good is worth opening for its upside. Holding the prior
//! fixed, a higher cost lowers `sigma`. This example prints both sweeps for a
//! Gaussian prior with mean 70, then shows a cheap, uncertain box outranking
//! a more expensive one with a higher mean.
//!
//! Run with `cargo run -p weitzman --example option_value`.

use weitzman::{CandidateBox, WeitzmanError};

fn main() -> Result<(), WeitzmanError> {
    println!("mean 70, cost 1.00, varying std_dev");
    for sd in [2.0, 5.0, 10.0, 20.0] {
        let b = CandidateBox::normal("box", 1.00, 70.0, sd, vec![])?;
        println!("  std_dev={sd:>5.1}  sigma={:>6.2}", b.reservation_price());
    }

    println!("mean 70, std_dev 10, varying cost");
    for cost in [0.10, 1.00, 4.00, 10.00] {
        let b = CandidateBox::normal("box", cost, 70.0, 10.0, vec![])?;
        println!("  cost={cost:>6.2}  sigma={:>6.2}", b.reservation_price());
    }

    let cheap = CandidateBox::normal("cheap_uncertain", 0.50, 68.0, 15.0, vec![])?;
    let pricey = CandidateBox::normal("pricey_steady", 6.00, 78.0, 4.0, vec![])?;
    println!("ranking by sigma, not by mean");
    for b in [&cheap, &pricey] {
        println!(
            "  {:<16} E[V]={:>6.2}  cost={:>5.2}  sigma={:>6.2}",
            b.id,
            b.expected_gross_value(),
            b.cost,
            b.reservation_price()
        );
    }
    Ok(())
}
