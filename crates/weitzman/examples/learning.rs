//! Carry realized outcomes into a box's prior between episodes.
//!
//! One tool advertises a high mean but delivers much less. After an
//! episode, `update_prior` folds the observed rewards into its Normal
//! prior and the probe order changes for the next episode.

use weitzman::{CandidateBox, PandoraScheduler};

fn print_order(label: &str, sched: &PandoraScheduler) {
    println!("{label}");
    for r in sched.reservations() {
        println!(
            "  {:<16} sigma={:>6.2}  E[V]={:>6.2}",
            r.id, r.reservation_price, r.expected_gross_value
        );
    }
}

fn main() -> Result<(), weitzman::WeitzmanError> {
    let boxes = vec![
        CandidateBox::normal("overhyped_model", 1.0, 74.0, 13.5, vec![])?,
        CandidateBox::normal("mid_coder", 2.0, 70.0, 8.0, vec![])?,
    ];
    let mut sched = PandoraScheduler::new(boxes, Some(30.0))?;
    print_order("Advertised priors", &sched);

    // Realized rewards seen for the overhyped tool in earlier episodes.
    let observed = [44.0, 47.5, 41.0, 49.0, 45.5];
    sched.reset();
    let updated = sched.update_prior("overhyped_model", &observed, 4.0)?;
    println!(
        "Updated overhyped_model: sigma={:.2}  E[V]={:.2}",
        updated.reservation_price, updated.expected_gross_value
    );
    print_order("Learned priors", &sched);
    Ok(())
}
