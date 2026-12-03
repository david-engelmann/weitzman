//! Prerequisite-aware search and parallel batch probing.
//!
//! `unit_tests` can only be opened after `draft_patch`, and `next_batch`
//! keeps a second parallel slot only when its marginal gain over the slots
//! already chosen covers its cost.
//!
//! Run with `cargo run -p weitzman --example batch`.

use weitzman::{CandidateBox, PandoraScheduler};

fn main() -> Result<(), weitzman::WeitzmanError> {
    let boxes = vec![
        CandidateBox::normal("draft_patch", 1.00, 70.0, 12.0, vec![])?,
        CandidateBox::uniform(
            "unit_tests",
            0.50,
            60.0,
            100.0,
            vec!["draft_patch".to_owned()],
        )?,
        CandidateBox::beta("big_model", 5.00, 8.0, 2.0, 100.0, 0.0, vec![])?,
        CandidateBox::normal("small_model", 0.40, 66.0, 10.0, vec![])?,
    ];
    let mut sched = PandoraScheduler::new(boxes, None)?;
    for r in sched.reservations() {
        println!(
            "{:<12} sigma={:>6.2}  cost={:>4.2}  after={:?}",
            r.id, r.reservation_price, r.probe_cost, r.prerequisite_ids
        );
    }

    let batch = sched.next_batch(3)?;
    println!("batch of up to 3 -> {:?}", batch.probe_ids);

    sched.record_outcome("draft_patch", 74.0)?;
    let step = sched.next_action();
    println!(
        "after draft_patch=74.0 -> {:?} {:?}",
        step.action, step.probe_ids
    );
    println!("probe spend so far: {:.2}", sched.total_probe_spend());
    Ok(())
}
