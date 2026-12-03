//! The reservation-price identity, offline policy evaluation, and saving
//! and restoring a scheduler mid-search.
//!
//! A box's reservation price `sigma` is the threshold where the expected
//! excess `E[max(V - sigma, 0)]` equals its cost. `evaluate_episodes`
//! replays rows of realized outcomes under the reservation-price policy,
//! opening every box, and cheapest-first with a fixed stop threshold. A
//! byte snapshot taken mid-search restores a scheduler that recommends the
//! same next step.
//!
//! Run with `cargo run -p weitzman --example offline_and_snapshots`.

use weitzman::{CandidateBox, PandoraScheduler};

fn main() -> Result<(), weitzman::WeitzmanError> {
    let boxes = vec![
        CandidateBox::uniform("cheap_draft", 0.50, 40.0, 80.0, vec![])?,
        CandidateBox::normal("strong_model", 4.00, 75.0, 12.0, vec![])?,
        CandidateBox::discrete(
            "long_shot",
            1.00,
            vec![10.0, 95.0],
            vec![0.80, 0.20],
            vec![],
        )?,
    ];

    for b in &boxes {
        let sigma = b.reservation_price();
        println!(
            "{:<13} sigma={:>6.2}  E[max(V - sigma, 0)]={:.4}  cost={:.2}",
            b.id,
            sigma,
            b.expected_excess(sigma),
            b.cost
        );
    }

    let mut sched = PandoraScheduler::new(boxes, None)?;

    let outcomes = vec![
        vec![55.0, 82.0, 10.0],
        vec![78.0, 70.0, 95.0],
        vec![42.0, 90.0, 10.0],
        vec![66.0, 61.0, 10.0],
    ];
    let report = sched.evaluate_episodes(&outcomes, 75.0)?;
    println!("episodes={}", report.episodes);
    println!(
        "weitzman        net={:>7.2}  avg_probes={:.2}  spend={:.2}",
        report.weitzman_net_utility, report.weitzman_avg_probes, report.weitzman_total_cost
    );
    println!(
        "open every box  net={:>7.2}  avg_probes={:.2}  spend={:.2}",
        report.best_of_all_net_utility,
        report.best_of_all_avg_probes,
        report.best_of_all_total_cost
    );
    println!(
        "cheapest-first  net={:>7.2}  avg_probes={:.2}  spend={:.2}",
        report.cheapest_first_net_utility,
        report.cheapest_first_avg_probes,
        report.cheapest_first_total_cost
    );

    let first = sched.next_action();
    sched.record_outcome(&first.probe_ids[0], 10.0)?;
    let bytes = sched.to_bytes();
    let restored = PandoraScheduler::from_bytes(&bytes)?;
    println!(
        "opened {} -> 10.0, current_best={:?}, spend={:.2}",
        first.probe_ids[0],
        sched.current_best(),
        sched.total_probe_spend()
    );
    println!(
        "snapshot of {} bytes; restored next step matches = {}",
        bytes.len(),
        restored.next_action() == sched.next_action()
    );
    println!(
        "next step: {:?} {:?}",
        sched.next_action().action,
        sched.next_action().probe_ids
    );
    Ok(())
}
