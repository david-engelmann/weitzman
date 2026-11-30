//! Phase 2 v0.4.0 oracles for `weitzman`: the empirical-Bayes
//! conjugate `update_prior`. Each family's posterior is checked
//! against its closed form exactly, batch and sequential updates are
//! checked to compose, the Uniform refusal is pinned, and a seeded
//! two-tool routing simulation shows across-episode learning beating
//! the static-prior policy on net utility.

use weitzman::{CandidateBox, PandoraScheduler, RewardDistribution, SearchAction, WeitzmanError};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Standard normal via Box-Muller.
    fn normal(&mut self, mean: f64, std: f64) -> f64 {
        let u1 = self.unit().max(1e-300);
        let u2 = self.unit();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        mean + std * z
    }
}

#[test]
fn beta_update_is_exact_conjugacy() {
    let d = RewardDistribution::Beta {
        alpha: 2.0,
        beta: 3.0,
        scale: 10.0,
        shift: 0.0,
    };
    // y = [1.0, 0.0, 0.5]: alpha += 1.5, beta += 1.5.
    let out = d.updated("b", &[10.0, 0.0, 5.0], 999.0).unwrap();
    assert_eq!(
        out,
        RewardDistribution::Beta {
            alpha: 3.5,
            beta: 4.5,
            scale: 10.0,
            shift: 0.0
        }
    );
    // Out-of-support observations are refused, not clamped.
    assert!(matches!(
        d.updated("b", &[10.5], 1.0),
        Err(WeitzmanError::InvalidRealizedValue { .. })
    ));
}

#[test]
fn normal_update_matches_closed_form_and_composes() {
    let d = RewardDistribution::Normal {
        mean: 0.0,
        std_dev: 2.0,
    };
    let batch = d.updated("n", &[1.0, 3.0], 4.0).unwrap();
    let RewardDistribution::Normal { mean, std_dev } = batch else {
        panic!("family changed");
    };
    assert!((mean - 2.0 / 3.0).abs() <= 1e-15);
    assert!((std_dev - 2.0 * (4.0_f64 / 6.0).sqrt()).abs() <= 1e-15);
    // Sequential: [1] at k=4, then [3] at the accumulated k=5, equals batch.
    let step1 = d.updated("n", &[1.0], 4.0).unwrap();
    let step2 = step1.updated("n", &[3.0], 5.0).unwrap();
    assert_eq!(batch, step2);
    // A Normal prior must declare a positive effective sample size.
    assert!(matches!(
        d.updated("n", &[1.0], 0.0),
        Err(WeitzmanError::InvalidDistribution { .. })
    ));
}

#[test]
fn discrete_update_is_dirichlet_multinomial() {
    let d = RewardDistribution::Discrete {
        values: vec![0.0, 10.0],
        probs: vec![0.5, 0.5],
    };
    // Nearest-atom counts: 9 -> 10, 11 -> 10, 0 -> 0, so c = [1, 2];
    // posterior = (10 * p + c) / 13 = [6/13, 7/13].
    let out = d.updated("d", &[9.0, 11.0, 0.0], 10.0).unwrap();
    let RewardDistribution::Discrete { probs, .. } = &out else {
        panic!("family changed");
    };
    assert!((probs[0] - 6.0 / 13.0).abs() <= 1e-15);
    assert!((probs[1] - 7.0 / 13.0).abs() <= 1e-15);
    // Sequential composition with accumulated strength.
    let step1 = d.updated("d", &[9.0, 11.0], 10.0).unwrap();
    let step2 = step1.updated("d", &[0.0], 12.0).unwrap();
    assert_eq!(out, step2);
    // Empty observations return the prior unchanged.
    assert_eq!(d.updated("d", &[], 10.0).unwrap(), d);
}

#[test]
fn uniform_has_no_conjugate_update() {
    let d = RewardDistribution::Uniform {
        low: 0.0,
        high: 1.0,
    };
    assert!(matches!(
        d.updated("u", &[0.5], 10.0),
        Err(WeitzmanError::InvalidDistribution { .. })
    ));
    // Invalid strength and non-finite observations are refused everywhere.
    let n = RewardDistribution::Normal {
        mean: 0.0,
        std_dev: 1.0,
    };
    assert!(n.updated("n", &[1.0], -1.0).is_err());
    assert!(matches!(
        n.updated("n", &[f64::NAN], 1.0),
        Err(WeitzmanError::InvalidRealizedValue { .. })
    ));
}

#[test]
fn scheduler_update_reorders_and_respects_episode_boundary() {
    let boxes = vec![
        CandidateBox::normal("flashy", 1.0, 8.0, 1.0, vec![]).unwrap(),
        CandidateBox::normal("steady", 1.0, 5.0, 1.0, vec![]).unwrap(),
    ];
    let mut sched = PandoraScheduler::new(boxes, Some(0.0)).unwrap();
    assert_eq!(sched.reservations()[0].id, "flashy");
    let sigma_flashy_before = sched.reservations()[0].reservation_price;
    // A bad episode for flashy: five draws far below its prior mean.
    let rec = sched
        .update_prior("flashy", &[1.0, 2.0, 1.5, 2.5, 1.0], 5.0)
        .unwrap();
    assert!(rec.reservation_price < sigma_flashy_before);
    assert_eq!(sched.reservations()[0].id, "steady");
    // Mid-episode updates are refused once the box is opened.
    let step = sched.next_action();
    assert_eq!(step.action, SearchAction::Probe);
    let opened_id = step.probe_ids[0].clone();
    sched.record_outcome(&opened_id, 4.0).unwrap();
    assert!(matches!(
        sched.update_prior(&opened_id, &[4.0], 10.0),
        Err(WeitzmanError::AlreadyOpened(_))
    ));
    assert!(matches!(
        sched.update_prior("nope", &[1.0], 1.0),
        Err(WeitzmanError::UnknownBoxId(_))
    ));
}

/// Run one Pandora episode against pre-drawn outcomes, returning the
/// net utility and the per-box observations actually made.
fn run_episode(
    sched: &mut PandoraScheduler,
    outcome: &dyn Fn(&str) -> f64,
) -> (f64, Vec<(String, f64)>) {
    let mut observed = Vec::new();
    loop {
        let step = sched.next_action();
        match step.action {
            SearchAction::Stop => {
                let best = sched.current_best().unwrap_or(0.0);
                return (best - sched.total_probe_spend(), observed);
            }
            SearchAction::Probe => {
                for id in &step.probe_ids {
                    let v = outcome(id);
                    sched.record_outcome(id, v).unwrap();
                    observed.push((id.clone(), v));
                }
            }
        }
    }
}

#[test]
fn across_episode_learning_beats_static_priors() {
    // "flashy" advertises N(8, 1) but truly pays N(2, 1); "steady"
    // advertises and truly pays N(5, 1). A static scheduler wastes a
    // probe on flashy nearly every episode; the learner demotes it.
    let episodes = 300;
    let mut rng = SplitMix64(0x1EA2_1116);
    let truth = |rng: &mut SplitMix64, id: &str| -> f64 {
        if id == "flashy" {
            rng.normal(2.0, 1.0)
        } else {
            rng.normal(5.0, 1.0)
        }
    };
    let make_boxes = || {
        vec![
            CandidateBox::normal("flashy", 1.0, 8.0, 1.0, vec![]).unwrap(),
            CandidateBox::normal("steady", 1.0, 5.0, 1.0, vec![]).unwrap(),
        ]
    };

    let mut static_total = 0.0;
    for _ in 0..episodes {
        let draws: Vec<(String, f64)> = ["flashy", "steady"]
            .iter()
            .map(|id| (id.to_string(), truth(&mut rng, id)))
            .collect();
        let mut sched = PandoraScheduler::new(make_boxes(), Some(0.0)).unwrap();
        let (net, _) = run_episode(&mut sched, &|id: &str| {
            draws.iter().find(|(d, _)| d == id).unwrap().1
        });
        static_total += net;
    }

    let mut learn_total = 0.0;
    let mut sched = PandoraScheduler::new(make_boxes(), Some(0.0)).unwrap();
    let mut strength = std::collections::BTreeMap::from([
        ("flashy".to_string(), 5.0_f64),
        ("steady".to_string(), 5.0_f64),
    ]);
    for _ in 0..episodes {
        let draws: Vec<(String, f64)> = ["flashy", "steady"]
            .iter()
            .map(|id| (id.to_string(), truth(&mut rng, id)))
            .collect();
        let (net, observed) = run_episode(&mut sched, &|id: &str| {
            draws.iter().find(|(d, _)| d == id).unwrap().1
        });
        learn_total += net;
        // Between episodes: reset clears the opened flags (retaining
        // learned reservations), then the conjugate updates apply.
        sched.reset();
        for id in ["flashy", "steady"] {
            let obs: Vec<f64> = observed
                .iter()
                .filter(|(o, _)| o == id)
                .map(|(_, v)| *v)
                .collect();
            if !obs.is_empty() {
                let k = strength[id];
                sched.update_prior(id, &obs, k).unwrap();
                strength.insert(id.to_string(), k + obs.len() as f64);
            }
        }
    }

    assert!(
        learn_total > static_total + 50.0,
        "learning {learn_total:.1} should beat static {static_total:.1} by a wide margin"
    );
}
