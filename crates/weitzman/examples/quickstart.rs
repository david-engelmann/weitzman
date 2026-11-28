use weitzman::{CandidateBox, PandoraScheduler, SearchAction};

fn main() -> Result<(), weitzman::WeitzmanError> {
    let boxes = vec![
        CandidateBox::beta("fast_coder", 0.50, 5.0, 3.0, 100.0, 0.0, vec![])?,
        CandidateBox::discrete(
            "frontier_reasoner",
            6.00,
            vec![20.0, 75.0, 99.0],
            vec![0.10, 0.35, 0.55],
            vec![],
        )?,
        CandidateBox::normal("specialist_tool", 1.80, 78.0, 11.0, vec![])?,
    ];

    let mut sched = PandoraScheduler::new(boxes, Some(40.0))?;
    for r in sched.reservations() {
        println!(
            "{:<20} sigma={:>6.2}  E[V]={:>6.2}  cost={:>5.2}",
            r.id, r.reservation_price, r.expected_gross_value, r.probe_cost
        );
    }

    let step = sched.next_action();
    assert_eq!(step.action, SearchAction::Probe);
    sched.record_outcome(&step.probe_ids[0], 98.0)?;
    println!("After observing 98.0 -> {:?}", sched.next_action().action);
    Ok(())
}
