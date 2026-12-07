//! Phase 1 correctness hardening (brief §5, gates G1–G4) for `weitzman`.
//!
//! Oracles: the Weitzman reservation price sigma solves
//! E[max(V - sigma, 0)] = c — verified exactly for discrete supports,
//! in closed form for uniforms, and by independent Simpson quadrature
//! for normal and beta distributions. The scheduler's policy is
//! evaluated exactly over the full outcome tree and matched against
//! a brute-force dynamic program (optimal policy) for n <= 4 boxes.
//! Plus a 10,000-mutation `from_bytes` fuzz that must never panic.

use std::collections::BTreeMap;
use weitzman::{CandidateBox, PandoraScheduler, SearchAction};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

#[allow(clippy::excessive_precision)] // Lanczos coefficients are quoted at full precision
fn ln_gamma(z: f64) -> f64 {
    // Lanczos approximation (g = 7, 9 coefficients), ~1e-15 relative.
    const C: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * z).sin().ln()
            - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut x = C[0];
    for (i, &c) in C.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn simpson_excess(pdf: impl Fn(f64) -> f64, lo: f64, hi: f64, sigma: f64, n: usize) -> f64 {
    let n = if n.is_multiple_of(2) { n } else { n + 1 };
    let h = (hi - lo) / n as f64;
    let mut sum = 0.0;
    for i in 0..=n {
        let x = lo + i as f64 * h;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * (x - sigma).max(0.0) * pdf(x);
    }
    sum * h / 3.0
}

#[test]
fn sigma_solves_excess_equation_for_discrete_supports() {
    let mut rng = SplitMix64(0xAE55_0001);
    for _ in 0..500 {
        let k = 2 + rng.below(4);
        let mut values: Vec<f64> = (0..k).map(|_| rng.range(-5.0, 30.0)).collect();
        values.sort_by(|a, b| a.total_cmp(b));
        let mut probs: Vec<f64> = (0..k).map(|_| 0.1 + rng.unit()).collect();
        let tot: f64 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= tot);
        let cost = rng.range(0.01, 3.0);
        let b = CandidateBox::discrete("b", cost, values.clone(), probs.clone(), vec![]).unwrap();
        let sigma = b.reservation_price();
        let excess: f64 = values
            .iter()
            .zip(&probs)
            .map(|(v, p)| (v - sigma).max(0.0) * p)
            .sum();
        // Interior solutions solve the equation exactly; boundary
        // solutions (sigma at/above the top support point when cost is
        // tiny) satisfy it to the mass of the top atom.
        assert!(
            (excess - cost).abs() <= 1e-7,
            "sigma {sigma}: excess {excess} vs cost {cost}"
        );
        assert!((b.expected_excess(sigma) - excess).abs() <= 1e-9);
    }
}

#[test]
fn sigma_uniform_closed_form() {
    let mut rng = SplitMix64(0xAE55_0002);
    for _ in 0..300 {
        let low = rng.range(-5.0, 10.0);
        let high = low + rng.range(0.5, 30.0);
        let width = high - low;
        let cost = rng.range(0.001, 0.4 * width);
        let b = CandidateBox::uniform("u", cost, low, high, vec![]).unwrap();
        let sigma = b.reservation_price();
        // E[(V-s)+] = (high-s)^2 / (2*width) for s in [low, high];
        // below low it is E[V] - s.
        let expected = if cost <= width / 2.0 {
            high - (2.0 * cost * width).sqrt()
        } else {
            0.5 * (low + high) - cost
        };
        assert!(
            (sigma - expected).abs() <= 1e-7 * width.max(1.0),
            "sigma {sigma} vs closed form {expected}"
        );
    }
}

#[test]
fn sigma_normal_matches_quadrature() {
    let mut rng = SplitMix64(0xAE55_0003);
    for _ in 0..60 {
        let mean = rng.range(-5.0, 20.0);
        let sd = rng.range(0.3, 6.0);
        let cost = rng.range(0.01, 2.0);
        let b = CandidateBox::normal("n", cost, mean, sd, vec![]).unwrap();
        let sigma = b.reservation_price();
        let pdf = |x: f64| {
            let z = (x - mean) / sd;
            (-0.5 * z * z).exp() / (sd * (2.0 * std::f64::consts::PI).sqrt())
        };
        let excess = simpson_excess(pdf, mean - 12.0 * sd, mean + 12.0 * sd, sigma, 24_000);
        assert!(
            (excess - cost).abs() <= 1e-5,
            "sigma {sigma}: quadrature excess {excess} vs cost {cost}"
        );
    }
}

#[test]
fn sigma_beta_matches_quadrature() {
    let mut rng = SplitMix64(0xAE55_0004);
    for _ in 0..60 {
        let alpha = rng.range(0.6, 5.0);
        let beta_p = rng.range(0.6, 5.0);
        let scale = rng.range(2.0, 25.0);
        let shift = rng.range(-3.0, 5.0);
        let cost = rng.range(0.01, 1.5);
        let b = CandidateBox::beta("b", cost, alpha, beta_p, scale, shift, vec![]).unwrap();
        let sigma = b.reservation_price();
        // Quadrature under the substitution t = sin^2(theta), which
        // smooths the beta density's endpoint singularities:
        // E[(V-s)+] = scale * int (t - tau)+ * f(t) * 2 sin cos d-theta.
        let ln_b = ln_gamma(alpha) + ln_gamma(beta_p) - ln_gamma(alpha + beta_p);
        let tau = (sigma - shift) / scale;
        let n = 8_000usize;
        let hi = std::f64::consts::FRAC_PI_2;
        let h = hi / n as f64;
        let mut sum = 0.0;
        for i in 0..=n {
            let theta = i as f64 * h;
            let (s, c) = (theta.sin(), theta.cos());
            let t = s * s;
            let w = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let integrand = if t <= tau || t == 0.0 || t == 1.0 {
                0.0
            } else {
                let ln_f = (alpha - 1.0) * t.ln() + (beta_p - 1.0) * (1.0 - t).ln() - ln_b;
                (t - tau) * ln_f.exp() * 2.0 * s * c
            };
            sum += w * integrand;
        }
        let excess = scale * sum * h / 3.0;
        assert!(
            (excess - cost).abs() <= 1e-5,
            "sigma {sigma}: quadrature excess {excess} vs cost {cost}"
        );
    }
}

// ---- Exact policy evaluation vs brute-force DP ---------------------

struct DiscBox {
    id: String,
    cost: f64,
    values: Vec<f64>,
    probs: Vec<f64>,
}

fn dp_optimal(
    boxes: &[DiscBox],
    outside: f64,
    mask: usize,
    observed: &[Option<usize>],
    memo: &mut BTreeMap<(usize, Vec<Option<usize>>), f64>,
) -> f64 {
    let key = (mask, observed.to_vec());
    if let Some(&v) = memo.get(&key) {
        return v;
    }
    let best_observed = observed
        .iter()
        .enumerate()
        .filter_map(|(i, o)| o.map(|vi| boxes[i].values[vi]))
        .fold(outside, f64::max);
    let mut best = best_observed; // stop now
    for i in 0..boxes.len() {
        if (mask >> i) & 1 == 1 {
            continue;
        }
        let mut ev = -boxes[i].cost;
        for (vi, &p) in boxes[i].probs.iter().enumerate() {
            let mut next = observed.to_vec();
            next[i] = Some(vi);
            ev += p * dp_optimal(boxes, outside, mask | (1 << i), &next, memo);
        }
        best = best.max(ev);
    }
    memo.insert(key, best);
    best
}

fn engine_policy_value(boxes: &[DiscBox], outside: Option<f64>, path: &[(usize, usize)]) -> f64 {
    // Replay the path into a fresh scheduler and follow its policy.
    let cboxes: Vec<CandidateBox> = boxes
        .iter()
        .map(|b| {
            CandidateBox::discrete(
                b.id.clone(),
                b.cost,
                b.values.clone(),
                b.probs.clone(),
                vec![],
            )
            .unwrap()
        })
        .collect();
    let mut sched = PandoraScheduler::new(cboxes, outside).unwrap();
    let mut opened = vec![false; boxes.len()];
    for &(i, vi) in path {
        sched
            .record_outcome(&boxes[i].id, boxes[i].values[vi])
            .unwrap();
        opened[i] = true;
    }
    let step = sched.next_action();
    match step.action {
        SearchAction::Stop => step.current_best.unwrap_or(0.0),
        SearchAction::Probe => {
            let id = &step.probe_ids[0];
            let i = boxes.iter().position(|b| &b.id == id).unwrap();
            let mut ev = -boxes[i].cost;
            for (vi, &p) in boxes[i].probs.iter().enumerate() {
                let mut next_path = path.to_vec();
                next_path.push((i, vi));
                ev += p * engine_policy_value(boxes, outside, &next_path);
            }
            ev
        }
    }
}

#[test]
fn pandora_policy_matches_exact_dp_for_small_instances() {
    let mut rng = SplitMix64(0xAE55_0005);
    for case in 0..120 {
        let n = 2 + rng.below(3); // 2..=4 boxes
        let mut boxes = Vec::new();
        for i in 0..n {
            let k = 2 + rng.below(2); // 2..=3 support points
            let mut values: Vec<f64> = (0..k).map(|_| rng.range(0.0, 25.0)).collect();
            values.sort_by(|a, b| a.total_cmp(b));
            let mut probs: Vec<f64> = (0..k).map(|_| 0.1 + rng.unit()).collect();
            let tot: f64 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= tot);
            boxes.push(DiscBox {
                id: format!("box{i}"),
                cost: rng.range(0.1, 3.0),
                values,
                probs,
            });
        }
        let outside = if case % 3 == 0 {
            Some(rng.range(0.0, 8.0))
        } else {
            None
        };
        let mut memo = BTreeMap::new();
        let optimal = dp_optimal(
            &boxes,
            outside.unwrap_or(f64::NEG_INFINITY),
            0,
            &vec![None; n],
            &mut memo,
        );
        let engine = engine_policy_value(&boxes, outside, &[]);
        assert!(
            (engine - optimal).abs() <= 1e-9,
            "case {case}: engine policy value {engine} vs DP optimal {optimal}"
        );
    }
}

#[test]
fn reservations_sorted_descending_and_consistent() {
    let boxes = vec![
        CandidateBox::uniform("a", 1.0, 0.0, 10.0, vec![]).unwrap(),
        CandidateBox::uniform("b", 0.5, 0.0, 30.0, vec![]).unwrap(),
        CandidateBox::normal("c", 2.0, 12.0, 3.0, vec![]).unwrap(),
    ];
    let sched = PandoraScheduler::new(boxes.clone(), None).unwrap();
    let res = sched.reservations();
    assert!(res
        .windows(2)
        .all(|w| w[0].reservation_price >= w[1].reservation_price));
    for r in &res {
        let b = boxes.iter().find(|b| b.id == r.id).unwrap();
        assert!((r.reservation_price - b.reservation_price()).abs() <= 1e-12);
        assert!((r.expected_gross_value - b.expected_gross_value()).abs() <= 1e-12);
    }
    // First probe targets the highest reservation price.
    let step = sched.next_action();
    assert_eq!(step.action, SearchAction::Probe);
    assert_eq!(step.probe_ids, vec![res[0].id.clone()]);
}

#[test]
fn prerequisites_gate_probing_and_stop_commits_best() {
    let boxes = vec![
        CandidateBox::discrete("cheap", 0.5, vec![1.0, 2.0], vec![0.5, 0.5], vec![]).unwrap(),
        CandidateBox::discrete(
            "gated",
            0.5,
            vec![50.0, 60.0],
            vec![0.5, 0.5],
            vec!["cheap".to_string()],
        )
        .unwrap(),
    ];
    let mut sched = PandoraScheduler::new(boxes, None).unwrap();
    // The gated box has the higher sigma but must not be probed first.
    let step = sched.next_action();
    assert_eq!(step.probe_ids, vec!["cheap".to_string()]);
    assert!(sched.record_outcome("gated", 55.0).is_err());
    sched.record_outcome("cheap", 2.0).unwrap();
    let step = sched.next_action();
    assert_eq!(step.action, SearchAction::Probe);
    assert_eq!(step.probe_ids, vec!["gated".to_string()]);
    sched.record_outcome("gated", 50.0).unwrap();
    let step = sched.next_action();
    assert_eq!(step.action, SearchAction::Stop);
    assert_eq!(step.commit_id.as_deref(), Some("gated"));
    assert_eq!(step.current_best, Some(50.0));
    assert!((sched.total_probe_spend() - 1.0).abs() <= 1e-12);
    // Reset restores the initial state.
    sched.reset();
    assert_eq!(sched.total_probe_spend(), 0.0);
    assert_eq!(sched.current_best(), None);
}

#[test]
fn from_bytes_mutation_fuzz_never_panics() {
    let mut rng = SplitMix64(0xAE55_0006);
    let sched = PandoraScheduler::new(
        vec![
            CandidateBox::uniform("a", 1.0, 0.0, 10.0, vec![]).unwrap(),
            CandidateBox::normal("b", 0.5, 5.0, 2.0, vec!["a".to_string()]).unwrap(),
        ],
        Some(1.5),
    )
    .unwrap();
    let original = sched.to_bytes();
    assert!(PandoraScheduler::from_bytes(&original).is_ok());
    for _ in 0..10_000 {
        let mut mutated = original.clone();
        match rng.below(3) {
            0 => {
                let pos = rng.below(mutated.len());
                mutated[pos] ^= 1u8 << rng.below(8);
            }
            1 => {
                let cut = rng.below(mutated.len());
                mutated.truncate(cut);
            }
            _ => {
                let pos = rng.below(mutated.len());
                mutated[pos] = rng.next_u64() as u8;
            }
        }
        let _ = PandoraScheduler::from_bytes(&mutated);
    }
    for len in 0..48 {
        let junk: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        let _ = PandoraScheduler::from_bytes(&junk);
    }
}

#[test]
fn validation_errors_are_structured() {
    assert!(CandidateBox::discrete("", 1.0, vec![1.0], vec![1.0], vec![]).is_err());
    assert!(CandidateBox::discrete("a", 0.0, vec![1.0], vec![1.0], vec![]).is_err());
    assert!(CandidateBox::discrete("a", 1.0, vec![1.0], vec![0.5], vec![]).is_err());
    assert!(CandidateBox::discrete("a", 1.0, vec![1.0, 2.0], vec![1.0], vec![]).is_err());
    assert!(CandidateBox::uniform("a", 1.0, 5.0, 5.0, vec![]).is_err());
    assert!(CandidateBox::normal("a", 1.0, 0.0, 0.0, vec![]).is_err());
    assert!(CandidateBox::beta("a", 1.0, 0.0, 1.0, 1.0, 0.0, vec![]).is_err());
    assert!(PandoraScheduler::new(vec![], None).is_err());
    let dup = vec![
        CandidateBox::uniform("a", 1.0, 0.0, 1.0, vec![]).unwrap(),
        CandidateBox::uniform("a", 1.0, 0.0, 1.0, vec![]).unwrap(),
    ];
    assert!(PandoraScheduler::new(dup, None).is_err());
    let cyclic = vec![
        CandidateBox::uniform("a", 1.0, 0.0, 1.0, vec!["b".to_string()]).unwrap(),
        CandidateBox::uniform("b", 1.0, 0.0, 1.0, vec!["a".to_string()]).unwrap(),
    ];
    assert!(PandoraScheduler::new(cyclic, None).is_err());
    let missing =
        vec![CandidateBox::uniform("a", 1.0, 0.0, 1.0, vec!["ghost".to_string()]).unwrap()];
    assert!(PandoraScheduler::new(missing, None).is_err());
    let mut sched = PandoraScheduler::new(
        vec![CandidateBox::uniform("a", 1.0, 0.0, 1.0, vec![]).unwrap()],
        None,
    )
    .unwrap();
    assert!(sched.next_batch(0).is_err());
    assert!(sched.record_outcome("ghost", 1.0).is_err());
    sched.record_outcome("a", 0.5).unwrap();
    assert!(sched.record_outcome("a", 0.5).is_err());
}

#[test]
fn snapshot_roundtrip_preserves_policy() {
    let boxes = vec![
        CandidateBox::uniform("a", 1.0, 0.0, 10.0, vec![]).unwrap(),
        CandidateBox::beta("b", 0.5, 2.0, 3.0, 20.0, 0.0, vec!["a".to_string()]).unwrap(),
    ];
    let sched = PandoraScheduler::new(boxes, Some(2.0)).unwrap();
    let restored = PandoraScheduler::from_bytes(&sched.to_bytes()).unwrap();
    assert_eq!(restored.to_bytes(), sched.to_bytes());
    assert_eq!(restored.next_action(), sched.next_action());
    assert_eq!(restored.reservations(), sched.reservations());
}

#[test]
fn snapshot_rejects_inflated_box_and_support_headers() {
    let mut bad_boxes = Vec::from(*b"WZ01");
    bad_boxes.push(0); // outside_option = None
    bad_boxes.extend_from_slice(&10_000_u64.to_le_bytes());
    assert!(matches!(
        PandoraScheduler::from_bytes(&bad_boxes),
        Err(weitzman::WeitzmanError::CorruptedSnapshot(_))
    ));

    let mut bad_support = Vec::from(*b"WZ01");
    bad_support.push(0);
    bad_support.extend_from_slice(&1_u64.to_le_bytes()); // count = 1
    bad_support.extend_from_slice(&1_u64.to_le_bytes()); // id len = 1
    bad_support.push(b'a');
    bad_support.extend_from_slice(&1.0_f64.to_le_bytes()); // cost
    bad_support.push(0); // tag = Discrete
    bad_support.extend_from_slice(&1_000_000_u64.to_le_bytes()); // k = 1_000_000
    assert!(matches!(
        PandoraScheduler::from_bytes(&bad_support),
        Err(weitzman::WeitzmanError::CorruptedSnapshot(_))
    ));
}
