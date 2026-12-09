#![forbid(unsafe_code)]
#![warn(missing_docs)]
//! Martin Weitzman's (1979) Pandora's Box optimal sequential search, exact reservation prices,
//! marginal-aware parallel batch probing, and DAG-precedence-constrained adaptive Best-of-N.
//!
//! Given $M$ unopened candidate boxes (reasoning branches, coding models, or retrieval tools) each
//! with inspection cost $c_i > 0$ and reward distribution $F_i$, `weitzman` solves each box's exact
//! reservation price `sigma_i` satisfying `E[max(V_i - sigma_i, 0)] = c_i` and executes
//! the provably optimal adaptive policy: open `argmax_i sigma_i` iff `max_i sigma_i > v*`.
//!
//! # Install
//!
//! ```sh
//! cargo add weitzman
//! ```
//!
//! Python bindings are available via `pip install weitzman` (`import weitzman`).
//!
//! # Quickstart
//!
//! ```rust
//! use weitzman::{CandidateBox, PandoraScheduler, SearchAction};
//!
//! let boxes = vec![
//!     CandidateBox::beta("fast_haiku", 0.40, 6.0, 3.0, 100.0, 0.0, vec![]).unwrap(),
//!     CandidateBox::beta("deep_reasoner", 4.50, 14.0, 2.0, 100.0, 0.0, vec![]).unwrap(),
//!     CandidateBox::uniform("symbolic_solver", 1.20, 40.0, 98.0, vec![]).unwrap(),
//! ];
//! let mut sched = PandoraScheduler::new(boxes, Some(50.0)).unwrap();
//! let step = sched.next_action();
//! assert_eq!(step.action, SearchAction::Probe);
//! sched.record_outcome(&step.probe_ids[0], 96.5).unwrap();
//! assert_eq!(sched.next_action().action, SearchAction::Stop);
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

const SNAP_WEITZMAN: &[u8; 4] = b"WZ01";
const TIE_EPS: f64 = 1e-12;
const PROB_TOL: f64 = 1e-7;
const ROOT_ITERS: usize = 80;
const SQRT_2: f64 = std::f64::consts::SQRT_2;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Errors returned by `weitzman` distribution constructors and search schedulers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum WeitzmanError {
    /// The scheduler was given no boxes.
    #[error("scheduler requires at least one candidate box")]
    EmptyBoxes,
    /// A box id is empty or only whitespace.
    #[error("box id must be non-empty")]
    EmptyBoxId,
    /// Two boxes share the same id.
    #[error("duplicate box id: '{0}'")]
    DuplicateBoxId(String),
    /// An id passed to the scheduler does not match any box.
    #[error("unknown box id: '{0}'")]
    UnknownBoxId(String),
    /// A box lists a prerequisite id that does not match any box.
    #[error("unknown prerequisite id '{prereq}' on box '{box_id}'")]
    UnknownPrerequisite {
        /// Id of the box that lists the prerequisite.
        box_id: String,
        /// The prerequisite id that matches no box.
        prereq: String,
    },
    /// The prerequisite graph has a cycle.
    #[error("prerequisite graph contains a cycle involving '{0}'")]
    CyclicPrerequisites(String),
    /// An outcome was recorded for a box that is already open.
    #[error("box '{0}' has already been opened")]
    AlreadyOpened(String),
    /// An outcome was recorded for a box whose prerequisite is still closed.
    #[error("box '{box_id}' cannot be opened before prerequisite '{prereq}'")]
    UnsatisfiedPrerequisite {
        /// Id of the box that was recorded.
        box_id: String,
        /// The prerequisite that is still closed.
        prereq: String,
    },
    /// A probe cost is not finite and strictly positive.
    #[error("invalid probe cost for '{id}': {value} (must be finite and > 0)")]
    InvalidCost {
        /// Id of the box.
        id: String,
        /// The rejected cost.
        value: f64,
    },
    /// The outside option is not finite.
    #[error("invalid outside_option: {0} (must be finite)")]
    InvalidOutsideOption(f64),
    /// A realized value is not finite.
    #[error("invalid realized value for '{id}': {value} (must be finite)")]
    InvalidRealizedValue {
        /// Id of the box.
        id: String,
        /// The rejected value.
        value: f64,
    },
    /// Distribution parameters are invalid, with the reason given.
    #[error("invalid distribution parameters for '{id}': {reason}")]
    InvalidDistribution {
        /// Id of the box.
        id: String,
        /// Which parameter rule was broken.
        reason: &'static str,
    },
    /// A batch was requested with `max_parallel` of zero.
    #[error("invalid max_parallel: {0} (must be >= 1)")]
    InvalidMaxParallel(usize),
    /// An outcome row has a different number of columns than there are boxes.
    #[error(
        "simulation matrix shape mismatch: expected {expected_cols} columns, got {actual_cols}"
    )]
    MatrixDimensionMismatch {
        /// Number of boxes in the scheduler.
        expected_cols: usize,
        /// Number of columns in the offending row.
        actual_cols: usize,
    },
    /// A binary snapshot could not be decoded, with the reason given.
    #[error("corrupted binary state snapshot: {0}")]
    CorruptedSnapshot(&'static str),
}

#[derive(Debug, Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    fn total(self) -> f64 {
        self.sum + self.comp
    }
}

/// Supported parametric and non-parametric reward distributions $F_i$ for a [`CandidateBox`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RewardDistribution {
    /// Exact finite discrete / empirical support `{(values[k], probs[k])}`.
    Discrete {
        /// Support points, non-empty and finite.
        values: Vec<f64>,
        /// Probability of each support point, same length as `values`, each finite and at least 0, summing to 1.
        probs: Vec<f64>,
    },
    /// Continuous Uniform distribution on `[low, high]`.
    Uniform {
        /// Lower bound, finite.
        low: f64,
        /// Upper bound, finite and greater than `low`.
        high: f64,
    },
    /// Gaussian distribution `N(mean, std_dev^2)`.
    Normal {
        /// Mean, finite.
        mean: f64,
        /// Standard deviation, finite and greater than 0.
        std_dev: f64,
    },
    /// Scaled and shifted Beta distribution `shift + scale * Beta(alpha, beta)`.
    Beta {
        /// First Beta shape parameter, finite and greater than 0.
        alpha: f64,
        /// Second Beta shape parameter, finite and greater than 0.
        beta: f64,
        /// Width of the support, `shift` to `shift + scale`.
        scale: f64,
        /// Lower end of the support.
        shift: f64,
    },
}

impl RewardDistribution {
    /// Empirical-Bayes conjugate update of this prior with realized
    /// reward `observations` from previous episodes, for repeated tool
    /// routing: the posterior stays in the same family.
    ///
    /// - `Beta`: exact Beta-Bernoulli conjugacy on the normalized
    ///   outcome `y = (v - shift) / scale`: `alpha += sum(y)`,
    ///   `beta += sum(1 - y)`. The prior's strength is intrinsic
    ///   (`alpha + beta`), so `prior_strength` is ignored. Observations
    ///   outside `[shift, shift + scale]` are refused.
    /// - `Normal`: exact Normal-Normal conjugacy under a known
    ///   observation noise, with the prior weighted as `prior_strength`
    ///   pseudo-observations (its effective sample size, must be > 0):
    ///   `mean' = (k * mean + sum(x)) / (k + n)` and
    ///   `std_dev' = std_dev * sqrt(k / (k + n))`. Sequential updates
    ///   compose exactly when the caller passes the accumulated
    ///   strength `k + n` of the previous update.
    /// - `Discrete`: Dirichlet-multinomial conjugacy with total prior
    ///   concentration `prior_strength` spread as `prior_strength *
    ///   probs`; each observation is counted toward its nearest support
    ///   atom, and the posterior is the Dirichlet mean
    ///   `(k * p_j + c_j) / (k + n)`. Like the Normal update, sequential
    ///   updates compose exactly when the caller passes the accumulated
    ///   strength `k + n` of the previous update.
    /// - `Uniform`: no conjugate update exists; returns
    ///   `InvalidDistribution`. (Endpoint-only updates would discard
    ///   the interior evidence and are not a posterior.)
    ///
    /// An empty `observations` slice returns the prior unchanged.
    pub fn updated(
        &self,
        id: &str,
        observations: &[f64],
        prior_strength: f64,
    ) -> Result<Self, WeitzmanError> {
        if !prior_strength.is_finite() || prior_strength < 0.0 {
            return Err(WeitzmanError::InvalidDistribution {
                id: id.to_owned(),
                reason: "prior_strength must be finite and >= 0",
            });
        }
        for &v in observations {
            if !v.is_finite() {
                return Err(WeitzmanError::InvalidRealizedValue {
                    id: id.to_owned(),
                    value: v,
                });
            }
        }
        if observations.is_empty() {
            return Ok(self.clone());
        }
        let n = observations.len() as f64;
        match *self {
            RewardDistribution::Beta {
                alpha,
                beta,
                scale,
                shift,
            } => {
                let mut a = alpha;
                let mut b = beta;
                for &v in observations {
                    let y = (v - shift) / scale;
                    if !(0.0..=1.0).contains(&y) {
                        return Err(WeitzmanError::InvalidRealizedValue {
                            id: id.to_owned(),
                            value: v,
                        });
                    }
                    a += y;
                    b += 1.0 - y;
                }
                Ok(RewardDistribution::Beta {
                    alpha: a,
                    beta: b,
                    scale,
                    shift,
                })
            }
            RewardDistribution::Normal { mean, std_dev } => {
                let k = prior_strength;
                if k <= 0.0 {
                    return Err(WeitzmanError::InvalidDistribution {
                        id: id.to_owned(),
                        reason: "normal prior update requires prior_strength > 0",
                    });
                }
                let sum: f64 = observations.iter().sum();
                let denom = k + n;
                Ok(RewardDistribution::Normal {
                    mean: (k * mean + sum) / denom,
                    std_dev: std_dev * (k / denom).sqrt(),
                })
            }
            RewardDistribution::Discrete {
                ref values,
                ref probs,
            } => {
                let k = prior_strength;
                let mut counts = vec![0.0_f64; values.len()];
                for &v in observations {
                    let mut best = 0usize;
                    let mut best_d = f64::INFINITY;
                    for (j, &atom) in values.iter().enumerate() {
                        let d = (v - atom).abs();
                        if d < best_d {
                            best_d = d;
                            best = j;
                        }
                    }
                    counts[best] += 1.0;
                }
                let denom = k + n;
                let new_probs: Vec<f64> = probs
                    .iter()
                    .zip(counts.iter())
                    .map(|(&p, &c)| (k * p + c) / denom)
                    .collect();
                Ok(RewardDistribution::Discrete {
                    values: values.clone(),
                    probs: new_probs,
                })
            }
            RewardDistribution::Uniform { .. } => Err(WeitzmanError::InvalidDistribution {
                id: id.to_owned(),
                reason: "uniform family has no conjugate prior update",
            }),
        }
    }
}

/// Unopened candidate alternative (model, reasoning branch, or tool) with probe cost and prior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateBox {
    /// Unique, non-empty identifier.
    pub id: String,
    /// Cost paid to open the box, finite and greater than 0.
    pub cost: f64,
    /// Prior over the value revealed when the box is opened.
    pub distribution: RewardDistribution,
    /// Ids of boxes that must be open before this one can be opened.
    pub prerequisite_ids: Vec<String>,
}

impl CandidateBox {
    fn validate_common(id: &str, cost: f64) -> Result<(), WeitzmanError> {
        if id.trim().is_empty() {
            return Err(WeitzmanError::EmptyBoxId);
        }
        if !cost.is_finite() || cost <= 0.0 {
            return Err(WeitzmanError::InvalidCost {
                id: id.to_owned(),
                value: cost,
            });
        }
        Ok(())
    }

    /// Construct a box with an exact discrete/empirical reward distribution.
    pub fn discrete(
        id: impl Into<String>,
        cost: f64,
        values: Vec<f64>,
        probs: Vec<f64>,
        prerequisite_ids: Vec<String>,
    ) -> Result<Self, WeitzmanError> {
        let id = id.into();
        Self::validate_common(&id, cost)?;
        if values.is_empty() || values.len() != probs.len() {
            return Err(WeitzmanError::InvalidDistribution {
                id,
                reason: "discrete values and probs must be non-empty and equal length",
            });
        }
        let mut p_sum = NeumaierSum::default();
        for (&v, &p) in values.iter().zip(probs.iter()) {
            if !v.is_finite() {
                return Err(WeitzmanError::InvalidDistribution {
                    id,
                    reason: "discrete support values must be finite",
                });
            }
            if !p.is_finite() || p < 0.0 {
                return Err(WeitzmanError::InvalidDistribution {
                    id,
                    reason: "discrete probabilities must be finite and >= 0",
                });
            }
            p_sum.add(p);
        }
        let total_p = p_sum.total();
        if (total_p - 1.0).abs() > PROB_TOL {
            return Err(WeitzmanError::InvalidDistribution {
                id,
                reason: "discrete probabilities must sum to 1.0",
            });
        }
        let norm_probs: Vec<f64> = probs.into_iter().map(|p| p / total_p).collect();
        Ok(Self {
            id,
            cost,
            distribution: RewardDistribution::Discrete {
                values,
                probs: norm_probs,
            },
            prerequisite_ids,
        })
    }

    /// Construct a box with a continuous Uniform`[low, high]` reward distribution.
    pub fn uniform(
        id: impl Into<String>,
        cost: f64,
        low: f64,
        high: f64,
        prerequisite_ids: Vec<String>,
    ) -> Result<Self, WeitzmanError> {
        let id = id.into();
        Self::validate_common(&id, cost)?;
        if !low.is_finite() || !high.is_finite() || low >= high {
            return Err(WeitzmanError::InvalidDistribution {
                id,
                reason: "uniform bounds must be finite with low < high",
            });
        }
        Ok(Self {
            id,
            cost,
            distribution: RewardDistribution::Uniform { low, high },
            prerequisite_ids,
        })
    }

    /// Construct a box with a Gaussian `N(mean, std_dev^2)` reward distribution.
    pub fn normal(
        id: impl Into<String>,
        cost: f64,
        mean: f64,
        std_dev: f64,
        prerequisite_ids: Vec<String>,
    ) -> Result<Self, WeitzmanError> {
        let id = id.into();
        Self::validate_common(&id, cost)?;
        if !mean.is_finite() || !std_dev.is_finite() || std_dev <= 0.0 {
            return Err(WeitzmanError::InvalidDistribution {
                id,
                reason: "normal mean must be finite and std_dev must be finite and > 0",
            });
        }
        Ok(Self {
            id,
            cost,
            distribution: RewardDistribution::Normal { mean, std_dev },
            prerequisite_ids,
        })
    }

    /// Construct a box with a shifted/scaled Beta distribution `shift + scale * Beta(alpha, beta)`.
    pub fn beta(
        id: impl Into<String>,
        cost: f64,
        alpha: f64,
        beta: f64,
        scale: f64,
        shift: f64,
        prerequisite_ids: Vec<String>,
    ) -> Result<Self, WeitzmanError> {
        let id = id.into();
        Self::validate_common(&id, cost)?;
        if !alpha.is_finite()
            || !beta.is_finite()
            || !scale.is_finite()
            || !shift.is_finite()
            || alpha <= 0.0
            || beta <= 0.0
            || scale <= 0.0
        {
            return Err(WeitzmanError::InvalidDistribution {
                id,
                reason: "beta requires alpha > 0, beta > 0, scale > 0, and finite shift",
            });
        }
        Ok(Self {
            id,
            cost,
            distribution: RewardDistribution::Beta {
                alpha,
                beta,
                scale,
                shift,
            },
            prerequisite_ids,
        })
    }

    fn revalidate(&self) -> Result<(), WeitzmanError> {
        match &self.distribution {
            RewardDistribution::Discrete { values, probs } => {
                Self::discrete(&self.id, self.cost, values.clone(), probs.clone(), vec![])?;
            }
            RewardDistribution::Uniform { low, high } => {
                Self::uniform(&self.id, self.cost, *low, *high, vec![])?;
            }
            RewardDistribution::Normal { mean, std_dev } => {
                Self::normal(&self.id, self.cost, *mean, *std_dev, vec![])?;
            }
            RewardDistribution::Beta {
                alpha,
                beta,
                scale,
                shift,
            } => {
                Self::beta(&self.id, self.cost, *alpha, *beta, *scale, *shift, vec![])?;
            }
        }
        Ok(())
    }

    /// Expected gross reward `E[V_i]` before deducting probe cost.
    #[must_use]
    pub fn expected_gross_value(&self) -> f64 {
        match &self.distribution {
            RewardDistribution::Discrete { values, probs } => {
                let mut acc = NeumaierSum::default();
                for (&v, &p) in values.iter().zip(probs.iter()) {
                    acc.add(v * p);
                }
                acc.total()
            }
            RewardDistribution::Uniform { low, high } => 0.5 * (low + high),
            RewardDistribution::Normal { mean, .. } => *mean,
            RewardDistribution::Beta {
                alpha,
                beta,
                scale,
                shift,
            } => shift + scale * (alpha / (alpha + beta)),
        }
    }

    /// Expected excess lift `E[max(V_i - threshold, 0)]` above `threshold`.
    #[must_use]
    pub fn expected_excess(&self, threshold: f64) -> f64 {
        expected_excess_dist(&self.distribution, threshold)
    }

    /// Exact Weitzman reservation price `sigma_i` solving `E[max(V_i - sigma_i, 0)] = c_i`.
    ///
    /// `sigma` is not the mean. With the mean held fixed, a wider prior raises it, because
    /// the upside is worth paying to see, and a higher cost lowers it. A cheap, uncertain box
    /// can therefore outrank an expensive one with a higher mean. `examples/option_value.rs`
    /// prints both effects.
    #[must_use]
    pub fn reservation_price(&self) -> f64 {
        solve_reservation_price(&self.distribution, self.cost)
    }

    /// Apply the empirical-Bayes conjugate prior update (see
    /// [`RewardDistribution::updated`]) to this box's distribution in
    /// place, carrying learned episode evidence into the next episode's
    /// routing. The reservation price is derived from the distribution
    /// on demand, so it reflects the posterior immediately.
    pub fn update_prior(
        &mut self,
        observations: &[f64],
        prior_strength: f64,
    ) -> Result<(), WeitzmanError> {
        self.distribution = self
            .distribution
            .updated(&self.id, observations, prior_strength)?;
        Ok(())
    }
}

/// Precomputed reservation metadata for a [`CandidateBox`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxReservation {
    /// Box identifier.
    pub id: String,
    /// Reservation price `sigma_i`.
    pub reservation_price: f64,
    /// Prior mean `E[V_i]`.
    pub expected_gross_value: f64,
    /// Cost to open the box.
    pub probe_cost: f64,
    /// Ids of boxes that must be opened first.
    pub prerequisite_ids: Vec<String>,
}

/// Optimal decision type emitted by [`PandoraScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SearchAction {
    /// Open the recommended candidate box(es).
    Probe,
    /// Stop searching immediately and commit to `commit_id` (or `"outside_option"`).
    Stop,
}

impl SearchAction {
    /// Lowercase name of the action, `"probe"` or `"stop"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Probe => "probe",
            Self::Stop => "stop",
        }
    }
}

/// Step recommendation returned by [`PandoraScheduler::next_action`] or [`PandoraScheduler::next_batch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchStep {
    /// Whether to open boxes or stop.
    pub action: SearchAction,
    /// Boxes to open now. Empty when the action is `Stop`.
    pub probe_ids: Vec<String>,
    /// Id holding the best value so far, `"outside_option"` if that is still best, or none.
    pub commit_id: Option<String>,
    /// Best value observed so far, including the outside option.
    pub current_best: Option<f64>,
    /// Highest reservation price among boxes that can be opened now, or none if no box can be opened.
    pub top_reservation: Option<f64>,
}

/// Summary report comparing adaptive Weitzman search against fixed Best-of-N and naive baselines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetBenchmarkReport {
    /// Number of outcome rows evaluated.
    pub episodes: usize,
    /// Sum over episodes of best value minus probe spend under the reservation-price policy.
    pub weitzman_net_utility: f64,
    /// Mean boxes opened per episode under the reservation-price policy.
    pub weitzman_avg_probes: f64,
    /// Total probe spend under the reservation-price policy.
    pub weitzman_total_cost: f64,
    /// Sum over episodes of best value minus probe spend when every box is opened.
    pub best_of_all_net_utility: f64,
    /// Boxes opened per episode when every box is opened.
    pub best_of_all_avg_probes: f64,
    /// Total probe spend when every box is opened.
    pub best_of_all_total_cost: f64,
    /// Sum over episodes of best value minus probe spend under cheapest-first with a fixed stop threshold.
    pub cheapest_first_net_utility: f64,
    /// Mean boxes opened per episode under cheapest-first.
    pub cheapest_first_avg_probes: f64,
    /// Total probe spend under cheapest-first.
    pub cheapest_first_total_cost: f64,
}

/// Stateful Weitzman Pandora's Box sequential and parallel batch search scheduler.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PandoraScheduler {
    boxes: Vec<CandidateBox>,
    box_index: BTreeMap<String, usize>,
    prereq_indices: Vec<Vec<usize>>,
    reservations: Vec<f64>,
    sorted_order: Vec<usize>,
    outside_option: Option<f64>,
    opened: Vec<bool>,
    observed_values: Vec<Option<f64>>,
    best_value: Option<f64>,
    best_id: Option<String>,
    total_probe_spend: f64,
}

impl PandoraScheduler {
    /// Construct and validate a [`PandoraScheduler`], solving all reservation prices $\sigma_i$
    /// and checking prerequisite DAG acyclicity.
    ///
    /// `outside_option` is a value already in hand before any box is opened, such as a
    /// fallback answer. It starts as the best value, so the search stops at once if it beats
    /// every `sigma`, and it is restored by [`PandoraScheduler::reset`]. Boxes with equal
    /// `sigma` are ordered by lower cost first, then by their position in `boxes`.
    ///
    /// # Errors
    ///
    /// Returns [`WeitzmanError::EmptyBoxes`] for an empty `boxes`,
    /// [`WeitzmanError::InvalidOutsideOption`] for a non-finite `outside_option`,
    /// [`WeitzmanError::DuplicateBoxId`] when two boxes share an id,
    /// [`WeitzmanError::UnknownPrerequisite`] when a prerequisite names no box, and
    /// [`WeitzmanError::CyclicPrerequisites`] when the prerequisites form a cycle. A box
    /// that fails its own constructor's checks returns that constructor's error.
    pub fn new(
        boxes: Vec<CandidateBox>,
        outside_option: Option<f64>,
    ) -> Result<Self, WeitzmanError> {
        if boxes.is_empty() {
            return Err(WeitzmanError::EmptyBoxes);
        }
        if let Some(v0) = outside_option {
            if !v0.is_finite() {
                return Err(WeitzmanError::InvalidOutsideOption(v0));
            }
        }

        let mut box_index = BTreeMap::new();
        for (i, b) in boxes.iter().enumerate() {
            b.revalidate()?;
            if box_index.insert(b.id.clone(), i).is_some() {
                return Err(WeitzmanError::DuplicateBoxId(b.id.clone()));
            }
        }

        let n = boxes.len();
        let mut prereq_indices = vec![Vec::new(); n];
        for (i, b) in boxes.iter().enumerate() {
            for pre in &b.prerequisite_ids {
                let Some(&p_idx) = box_index.get(pre) else {
                    return Err(WeitzmanError::UnknownPrerequisite {
                        box_id: b.id.clone(),
                        prereq: pre.clone(),
                    });
                };
                if p_idx == i {
                    return Err(WeitzmanError::CyclicPrerequisites(b.id.clone()));
                }
                prereq_indices[i].push(p_idx);
            }
        }

        // 3-color DFS cycle check on prerequisite graph
        let mut color = vec![0u8; n];
        for start in 0..n {
            if color[start] == 0 {
                Self::dfs_acyclic(start, &prereq_indices, &boxes, &mut color)?;
            }
        }

        let reservations: Vec<f64> = boxes.iter().map(CandidateBox::reservation_price).collect();
        let mut sorted_order: Vec<usize> = (0..n).collect();
        sorted_order.sort_by(|&a, &b| {
            reservations[b]
                .total_cmp(&reservations[a])
                .then_with(|| boxes[a].cost.total_cmp(&boxes[b].cost))
                .then_with(|| a.cmp(&b))
        });

        let best_id = outside_option.map(|_| "outside_option".to_owned());
        Ok(Self {
            boxes,
            box_index,
            prereq_indices,
            reservations,
            sorted_order,
            outside_option,
            opened: vec![false; n],
            observed_values: vec![None; n],
            best_value: outside_option,
            best_id,
            total_probe_spend: 0.0,
        })
    }

    fn dfs_acyclic(
        u: usize,
        prereqs: &[Vec<usize>],
        boxes: &[CandidateBox],
        color: &mut [u8],
    ) -> Result<(), WeitzmanError> {
        color[u] = 1;
        for &p in &prereqs[u] {
            if color[p] == 1 {
                return Err(WeitzmanError::CyclicPrerequisites(boxes[u].id.clone()));
            }
            if color[p] == 0 {
                Self::dfs_acyclic(p, prereqs, boxes, color)?;
            }
        }
        color[u] = 2;
        Ok(())
    }

    /// Return all candidate boxes ordered descending by reservation price $\sigma_i$.
    #[must_use]
    pub fn reservations(&self) -> Vec<BoxReservation> {
        self.sorted_order
            .iter()
            .map(|&i| BoxReservation {
                id: self.boxes[i].id.clone(),
                reservation_price: self.reservations[i],
                expected_gross_value: self.boxes[i].expected_gross_value(),
                probe_cost: self.boxes[i].cost,
                prerequisite_ids: self.boxes[i].prerequisite_ids.clone(),
            })
            .collect()
    }

    /// Total cost of the boxes opened since construction or the last [`Self::reset`].
    #[must_use]
    pub const fn total_probe_spend(&self) -> f64 {
        self.total_probe_spend
    }

    /// Best value observed so far, starting from the outside option if one was given.
    #[must_use]
    pub const fn current_best(&self) -> Option<f64> {
        self.best_value
    }

    #[inline]
    fn is_unlocked(&self, idx: usize) -> bool {
        !self.opened[idx] && self.prereq_indices[idx].iter().all(|&p| self.opened[p])
    }

    /// Recommend the optimal single next probe or stopping commitment.
    #[must_use]
    pub fn next_action(&self) -> SearchStep {
        let mut best_cand: Option<usize> = None;
        for &idx in &self.sorted_order {
            if self.is_unlocked(idx) {
                best_cand = Some(idx);
                break;
            }
        }

        let Some(cand_idx) = best_cand else {
            return SearchStep {
                action: SearchAction::Stop,
                probe_ids: Vec::new(),
                commit_id: self.best_id.clone(),
                current_best: self.best_value,
                top_reservation: None,
            };
        };

        let top_sigma = self.reservations[cand_idx];
        if let Some(v_star) = self.best_value {
            if top_sigma <= v_star + TIE_EPS {
                return SearchStep {
                    action: SearchAction::Stop,
                    probe_ids: Vec::new(),
                    commit_id: self.best_id.clone(),
                    current_best: self.best_value,
                    top_reservation: Some(top_sigma),
                };
            }
        }

        SearchStep {
            action: SearchAction::Probe,
            probe_ids: vec![self.boxes[cand_idx].id.clone()],
            commit_id: self.best_id.clone(),
            current_best: self.best_value,
            top_reservation: Some(top_sigma),
        }
    }

    /// Recommend up to `max_parallel` simultaneous probes, pruning redundant parallel slots whose
    /// marginal expected improvement over already-selected batch mates fails to cover `cost`.
    pub fn next_batch(&self, max_parallel: usize) -> Result<SearchStep, WeitzmanError> {
        if max_parallel == 0 {
            return Err(WeitzmanError::InvalidMaxParallel(0));
        }
        let first = self.next_action();
        if first.action == SearchAction::Stop {
            return Ok(first);
        }

        let mut selected_indices: Vec<usize> = Vec::with_capacity(max_parallel);
        // Effective baseline threshold rises as strong parallel boxes are queued into the batch:
        // we track an effective batch floor `effective_floor = max(v_star, E[max_{j in batch} V_j])`
        // via 16-quantile Gauss/uniform Monte-Carlo-free quantile integration over [0, 1].
        let quantiles: [f64; 16] = [
            0.03125, 0.09375, 0.15625, 0.21875, 0.28125, 0.34375, 0.40625, 0.46875, 0.53125,
            0.59375, 0.65625, 0.71875, 0.78125, 0.84375, 0.90625, 0.96875,
        ];
        // Maintain distribution of running batch max via exact 16-point independent CDF convolution
        // on candidate quantiles; specifically, for independent boxes in a batch, E[max(M, V_i) - M]
        // = integral_{v*}^infty P(M <= t) * (1 - F_i(t)) dt!
        for &idx in &self.sorted_order {
            if selected_indices.len() >= max_parallel {
                break;
            }
            if !self.is_unlocked(idx) {
                continue;
            }
            let sigma = self.reservations[idx];
            if let Some(v_star) = self.best_value {
                if sigma <= v_star + TIE_EPS {
                    break;
                }
            }

            if selected_indices.is_empty() {
                selected_indices.push(idx);
            } else {
                let marginal_gain = self.marginal_parallel_gain(&selected_indices, idx, &quantiles);
                if marginal_gain > self.boxes[idx].cost + TIE_EPS {
                    selected_indices.push(idx);
                }
            }
        }

        let probe_ids = selected_indices
            .iter()
            .map(|&i| self.boxes[i].id.clone())
            .collect();
        Ok(SearchStep {
            action: SearchAction::Probe,
            probe_ids,
            commit_id: self.best_id.clone(),
            current_best: self.best_value,
            top_reservation: first.top_reservation,
        })
    }

    fn marginal_parallel_gain(
        &self,
        batch: &[usize],
        cand_idx: usize,
        quantiles: &[f64; 16],
    ) -> f64 {
        // Evaluate E_V_cand [ E_M [ max(M, V_cand) - M ] ] where M = max(v_star, max_{j in batch} V_j).
        // For any fixed realization v of V_cand, if v <= v_star the lift is 0; otherwise
        // max(M, v) - M = integral_{v_star}^v P(max_{j in batch} V_j <= t) dt, integrated by 8-point midpoint rule!
        let floor = self.best_value.unwrap_or(f64::NEG_INFINITY);
        let cand_dist = &self.boxes[cand_idx].distribution;
        let mut total_lift = 0.0_f64;

        for &q in quantiles {
            let v = dist_quantile(cand_dist, q);
            let eff_floor = if floor.is_finite() {
                floor
            } else {
                batch
                    .iter()
                    .map(|&b_idx| dist_quantile(&self.boxes[b_idx].distribution, 1e-4))
                    .fold(v, f64::min)
            };
            if v <= eff_floor {
                continue;
            }
            let steps = 12usize;
            let dt = (v - eff_floor) / (steps as f64);
            let mut integral = 0.0_f64;
            for s in 0..steps {
                let t = eff_floor + ((s as f64) + 0.5) * dt;
                let mut cdf_prod = 1.0_f64;
                for &b_idx in batch {
                    cdf_prod *= dist_cdf(&self.boxes[b_idx].distribution, t);
                }
                integral += cdf_prod * dt;
            }
            total_lift += integral;
        }
        total_lift / (quantiles.len() as f64)
    }

    /// Record the realized value observed upon opening `box_id`.
    pub fn record_outcome(
        &mut self,
        box_id: &str,
        realized_value: f64,
    ) -> Result<(), WeitzmanError> {
        let Some(&idx) = self.box_index.get(box_id) else {
            return Err(WeitzmanError::UnknownBoxId(box_id.to_owned()));
        };
        if !realized_value.is_finite() {
            return Err(WeitzmanError::InvalidRealizedValue {
                id: box_id.to_owned(),
                value: realized_value,
            });
        }
        if self.opened[idx] {
            return Err(WeitzmanError::AlreadyOpened(box_id.to_owned()));
        }
        for &p in &self.prereq_indices[idx] {
            if !self.opened[p] {
                return Err(WeitzmanError::UnsatisfiedPrerequisite {
                    box_id: box_id.to_owned(),
                    prereq: self.boxes[p].id.clone(),
                });
            }
        }

        self.opened[idx] = true;
        self.observed_values[idx] = Some(realized_value);
        self.total_probe_spend += self.boxes[idx].cost;
        match self.best_value {
            None => {
                self.best_value = Some(realized_value);
                self.best_id = Some(self.boxes[idx].id.clone());
            }
            Some(prev) if realized_value > prev => {
                self.best_value = Some(realized_value);
                self.best_id = Some(self.boxes[idx].id.clone());
            }
            _ => {}
        }
        Ok(())
    }

    /// Carry episode evidence into the prior of an unopened box for
    /// the next episode's routing: applies the conjugate update (see
    /// [`RewardDistribution::updated`]), recomputes the box's
    /// reservation price, and re-sorts the probe order. Returns the
    /// updated reservation record. Refused for a box already opened in
    /// the current episode; update between episodes (after
    /// [`PandoraScheduler::reset`] or on a fresh scheduler), never
    /// mid-episode, so the running episode's policy semantics stay
    /// those of the priors it started with.
    pub fn update_prior(
        &mut self,
        box_id: &str,
        observations: &[f64],
        prior_strength: f64,
    ) -> Result<BoxReservation, WeitzmanError> {
        let Some(&idx) = self.box_index.get(box_id) else {
            return Err(WeitzmanError::UnknownBoxId(box_id.to_owned()));
        };
        if self.opened[idx] {
            return Err(WeitzmanError::AlreadyOpened(box_id.to_owned()));
        }
        self.boxes[idx].update_prior(observations, prior_strength)?;
        self.boxes[idx].revalidate()?;
        self.reservations[idx] = self.boxes[idx].reservation_price();
        let reservations = &self.reservations;
        let boxes = &self.boxes;
        self.sorted_order.sort_by(|&a, &b| {
            reservations[b]
                .total_cmp(&reservations[a])
                .then_with(|| boxes[a].cost.total_cmp(&boxes[b].cost))
                .then_with(|| a.cmp(&b))
        });
        Ok(BoxReservation {
            id: self.boxes[idx].id.clone(),
            reservation_price: self.reservations[idx],
            expected_gross_value: self.boxes[idx].expected_gross_value(),
            probe_cost: self.boxes[idx].cost,
            prerequisite_ids: self.boxes[idx].prerequisite_ids.clone(),
        })
    }

    /// Reset all opened-box observations while retaining precomputed reservation prices.
    pub fn reset(&mut self) {
        self.opened.fill(false);
        self.observed_values.fill(None);
        self.best_value = self.outside_option;
        self.best_id = self.outside_option.map(|_| "outside_option".to_owned());
        self.total_probe_spend = 0.0;
    }

    /// Evaluate `weitzman` adaptive policy across `episodes` rows of realized box outcomes
    /// (`outcomes.len() == episodes`, each row having `boxes.len()` columns) vs. fixed Best-of-All
    /// and cheapest-first stopping at the top reservation threshold.
    pub fn evaluate_episodes(
        &self,
        outcomes: &[Vec<f64>],
        cheapest_stop_threshold: f64,
    ) -> Result<FleetBenchmarkReport, WeitzmanError> {
        let m = self.boxes.len();
        let episodes = outcomes.len();
        if episodes == 0 {
            return Ok(FleetBenchmarkReport {
                episodes: 0,
                weitzman_net_utility: 0.0,
                weitzman_avg_probes: 0.0,
                weitzman_total_cost: 0.0,
                best_of_all_net_utility: 0.0,
                best_of_all_avg_probes: 0.0,
                best_of_all_total_cost: 0.0,
                cheapest_first_net_utility: 0.0,
                cheapest_first_avg_probes: 0.0,
                cheapest_first_total_cost: 0.0,
            });
        }

        let mut cost_order: Vec<usize> = (0..m).collect();
        cost_order.sort_by(|&a, &b| {
            self.boxes[a]
                .cost
                .total_cmp(&self.boxes[b].cost)
                .then_with(|| a.cmp(&b))
        });

        let mut wz_net = NeumaierSum::default();
        let mut wz_cost = NeumaierSum::default();
        let mut wz_probes = 0usize;

        let mut all_net = NeumaierSum::default();
        let mut all_cost = NeumaierSum::default();
        let all_probes = episodes * m;

        let mut ch_net = NeumaierSum::default();
        let mut ch_cost = NeumaierSum::default();
        let mut ch_probes = 0usize;

        let mut opened = vec![false; m];

        for row in outcomes {
            if row.len() != m {
                return Err(WeitzmanError::MatrixDimensionMismatch {
                    expected_cols: m,
                    actual_cols: row.len(),
                });
            }
            for (k, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(WeitzmanError::InvalidRealizedValue {
                        id: self.boxes[k].id.clone(),
                        value: v,
                    });
                }
            }

            // 1. Weitzman optimal adaptive search (supports prerequisites)
            opened.fill(false);
            let mut best_wz = self.outside_option;
            let mut ep_wz_cost = 0.0_f64;
            loop {
                let mut next_cand = None;
                for &idx in &self.sorted_order {
                    if !opened[idx] && self.prereq_indices[idx].iter().all(|&p| opened[p]) {
                        next_cand = Some(idx);
                        break;
                    }
                }
                let Some(idx) = next_cand else {
                    break;
                };
                if let Some(v_star) = best_wz {
                    if self.reservations[idx] <= v_star + TIE_EPS {
                        break;
                    }
                }
                opened[idx] = true;
                wz_probes += 1;
                ep_wz_cost += self.boxes[idx].cost;
                let rv = row[idx];
                best_wz = Some(best_wz.map_or(rv, |b| b.max(rv)));
            }
            wz_cost.add(ep_wz_cost);
            wz_net.add(best_wz.unwrap_or(0.0) - ep_wz_cost);

            // 2. Fixed Best-of-All
            let mut best_all = self.outside_option;
            let mut ep_all_cost = 0.0_f64;
            for (idx, &rv) in row.iter().enumerate().take(m) {
                ep_all_cost += self.boxes[idx].cost;
                best_all = Some(best_all.map_or(rv, |b| b.max(rv)));
            }
            all_cost.add(ep_all_cost);
            all_net.add(best_all.unwrap_or(0.0) - ep_all_cost);

            // 3. Naive Cheapest-First with fixed cutoff
            opened.fill(false);
            let mut best_ch = self.outside_option;
            let mut ep_ch_cost = 0.0_f64;
            while !opened.iter().all(|&o| o) {
                if let Some(v_star) = best_ch {
                    if v_star >= cheapest_stop_threshold {
                        break;
                    }
                }
                let mut progressed = false;
                for &idx in &cost_order {
                    if !opened[idx] && self.prereq_indices[idx].iter().all(|&p| opened[p]) {
                        opened[idx] = true;
                        ch_probes += 1;
                        ep_ch_cost += self.boxes[idx].cost;
                        let rv = row[idx];
                        best_ch = Some(best_ch.map_or(rv, |b| b.max(rv)));
                        progressed = true;
                        break;
                    }
                }
                if !progressed {
                    break;
                }
            }
            ch_cost.add(ep_ch_cost);
            ch_net.add(best_ch.unwrap_or(0.0) - ep_ch_cost);
        }

        let ep_f = episodes as f64;
        Ok(FleetBenchmarkReport {
            episodes,
            weitzman_net_utility: wz_net.total(),
            weitzman_avg_probes: (wz_probes as f64) / ep_f,
            weitzman_total_cost: wz_cost.total(),
            best_of_all_net_utility: all_net.total(),
            best_of_all_avg_probes: (all_probes as f64) / ep_f,
            best_of_all_total_cost: all_cost.total(),
            cheapest_first_net_utility: ch_net.total(),
            cheapest_first_avg_probes: (ch_probes as f64) / ep_f,
            cheapest_first_total_cost: ch_cost.total(),
        })
    }

    /// Serialize scheduler configuration and live search state to deterministic bytes.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(SNAP_WEITZMAN);
        write_opt_f64(&mut buf, self.outside_option);
        write_u64(&mut buf, self.boxes.len() as u64);
        for b in &self.boxes {
            write_str(&mut buf, &b.id);
            write_f64(&mut buf, b.cost);
            match &b.distribution {
                RewardDistribution::Discrete { values, probs } => {
                    buf.push(0);
                    write_u64(&mut buf, values.len() as u64);
                    for (&v, &p) in values.iter().zip(probs.iter()) {
                        write_f64(&mut buf, v);
                        write_f64(&mut buf, p);
                    }
                }
                RewardDistribution::Uniform { low, high } => {
                    buf.push(1);
                    write_f64(&mut buf, *low);
                    write_f64(&mut buf, *high);
                }
                RewardDistribution::Normal { mean, std_dev } => {
                    buf.push(2);
                    write_f64(&mut buf, *mean);
                    write_f64(&mut buf, *std_dev);
                }
                RewardDistribution::Beta {
                    alpha,
                    beta,
                    scale,
                    shift,
                } => {
                    buf.push(3);
                    write_f64(&mut buf, *alpha);
                    write_f64(&mut buf, *beta);
                    write_f64(&mut buf, *scale);
                    write_f64(&mut buf, *shift);
                }
            }
            write_u64(&mut buf, b.prerequisite_ids.len() as u64);
            for pre in &b.prerequisite_ids {
                write_str(&mut buf, pre);
            }
        }
        for i in 0..self.boxes.len() {
            buf.push(u8::from(self.opened[i]));
            write_opt_f64(&mut buf, self.observed_values[i]);
        }
        write_opt_f64(&mut buf, self.best_value);
        match &self.best_id {
            None => buf.push(0),
            Some(s) => {
                buf.push(1);
                write_str(&mut buf, s);
            }
        }
        write_f64(&mut buf, self.total_probe_spend);
        buf
    }

    /// Restore a [`PandoraScheduler`] from bytes produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WeitzmanError> {
        let mut cur = 0usize;
        if bytes.len() < 4 || &bytes[0..4] != SNAP_WEITZMAN {
            return Err(WeitzmanError::CorruptedSnapshot("invalid magic header"));
        }
        cur += 4;
        let outside_option = read_opt_f64(bytes, &mut cur)?;
        let count = usize::try_from(read_u64(bytes, &mut cur)?)
            .map_err(|_| WeitzmanError::CorruptedSnapshot("box count overflow"))?;
        if count == 0 || count > 10_000 {
            return Err(WeitzmanError::CorruptedSnapshot("invalid box count"));
        }
        if count.saturating_mul(16) > bytes.len().saturating_sub(cur) {
            return Err(WeitzmanError::CorruptedSnapshot(
                "box count exceeds remaining bytes",
            ));
        }

        let mut boxes = Vec::with_capacity(count);
        for _ in 0..count {
            let id = read_str(bytes, &mut cur)?;
            let cost = read_f64(bytes, &mut cur)?;
            let tag = read_u8(bytes, &mut cur)?;
            let dist_kind = match tag {
                0 => {
                    let k = usize::try_from(read_u64(bytes, &mut cur)?).map_err(|_| {
                        WeitzmanError::CorruptedSnapshot("discrete support overflow")
                    })?;
                    if k == 0 || k > 1_000_000 {
                        return Err(WeitzmanError::CorruptedSnapshot("invalid discrete support"));
                    }
                    if k.saturating_mul(16) > bytes.len().saturating_sub(cur) {
                        return Err(WeitzmanError::CorruptedSnapshot(
                            "support size exceeds remaining bytes",
                        ));
                    }
                    let mut vals = Vec::with_capacity(k);
                    let mut probs = Vec::with_capacity(k);
                    for _ in 0..k {
                        vals.push(read_f64(bytes, &mut cur)?);
                        probs.push(read_f64(bytes, &mut cur)?);
                    }
                    RewardDistribution::Discrete {
                        values: vals,
                        probs,
                    }
                }
                1 => RewardDistribution::Uniform {
                    low: read_f64(bytes, &mut cur)?,
                    high: read_f64(bytes, &mut cur)?,
                },
                2 => RewardDistribution::Normal {
                    mean: read_f64(bytes, &mut cur)?,
                    std_dev: read_f64(bytes, &mut cur)?,
                },
                3 => RewardDistribution::Beta {
                    alpha: read_f64(bytes, &mut cur)?,
                    beta: read_f64(bytes, &mut cur)?,
                    scale: read_f64(bytes, &mut cur)?,
                    shift: read_f64(bytes, &mut cur)?,
                },
                _ => return Err(WeitzmanError::CorruptedSnapshot("unknown distribution tag")),
            };
            let n_pre = usize::try_from(read_u64(bytes, &mut cur)?)
                .map_err(|_| WeitzmanError::CorruptedSnapshot("prerequisite count overflow"))?;
            if n_pre > 10_000 {
                return Err(WeitzmanError::CorruptedSnapshot(
                    "invalid prerequisite count",
                ));
            }
            if n_pre.saturating_mul(8) > bytes.len().saturating_sub(cur) {
                return Err(WeitzmanError::CorruptedSnapshot(
                    "prerequisite count exceeds remaining bytes",
                ));
            }
            let mut prereqs = Vec::with_capacity(n_pre);
            for _ in 0..n_pre {
                prereqs.push(read_str(bytes, &mut cur)?);
            }
            boxes.push(CandidateBox {
                id,
                cost,
                distribution: dist_kind,
                prerequisite_ids: prereqs,
            });
        }

        let mut sched = Self::new(boxes, outside_option)?;
        for i in 0..count {
            let op = read_u8(bytes, &mut cur)? != 0;
            let obs = read_opt_f64(bytes, &mut cur)?;
            sched.opened[i] = op;
            sched.observed_values[i] = obs;
        }
        sched.best_value = read_opt_f64(bytes, &mut cur)?;
        let has_best_id = read_u8(bytes, &mut cur)?;
        sched.best_id = if has_best_id == 0 {
            None
        } else {
            Some(read_str(bytes, &mut cur)?)
        };
        sched.total_probe_spend = read_f64(bytes, &mut cur)?;
        if cur != bytes.len() {
            return Err(WeitzmanError::CorruptedSnapshot("trailing bytes"));
        }
        Ok(sched)
    }
}

// ---------------------------------------------------------------------------
// Exact Special Functions & Reservation Price Solvers
// ---------------------------------------------------------------------------

#[inline]
fn std_normal_pdf(z: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// High-precision complementary error function `erfc(x)` (Cody 1969 rational Chebyshev approximations,
/// accurate to ~1e-15 across all real inputs without underflow artifacts).
#[allow(clippy::excessive_precision)]
fn erfc_cody(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 0.46875 {
        let y = ax * ax;
        let p = [
            3.161_123_743_870_565_6,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_02e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        let q = [
            2.360_129_095_234_412e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_170_6e3,
        ];
        let num = (((p[4] * y + p[0]) * y + p[1]) * y + p[2]) * y + p[3];
        let den = (((y + q[0]) * y + q[1]) * y + q[2]) * y + q[3];
        let erf_val = x * num / den;
        1.0 - erf_val
    } else if ax <= 4.0 {
        let p = [
            5.641_884_969_886_701e-1,
            8.883_149_794_388_376,
            6.611_919_063_714_162e1,
            2.986_351_381_974_001_3e2,
            8.819_522_212_417_691e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_2e3,
            2.153_115_354_744_038_5e-8,
        ];
        let q = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125e2,
            5.371_811_018_620_099e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_5e3,
        ];
        let mut num = p[8];
        for &coeff in p[..8].iter() {
            num = num * ax + coeff;
        }
        let mut den = 1.0_f64;
        for &coeff in &q {
            den = den * ax + coeff;
        }
        let res = (-ax * ax).exp() * (num / den);
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    } else {
        let y = 1.0 / (ax * ax);
        let p = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_227_7e-2,
            6.587_491_615_298_378e-4,
            1.631_538_713_730_209_8e-2,
        ];
        let q = [
            2.568_520_192_289_822,
            1.872_952_849_923_460_4,
            5.279_051_029_514_284e-1,
            6.051_834_131_244_132e-2,
            2.335_204_976_268_692e-3,
        ];
        let num = ((((p[5] * y + p[4]) * y + p[3]) * y + p[2]) * y + p[1]) * y + p[0];
        let den = ((((y + q[4]) * y + q[3]) * y + q[2]) * y + q[1]) * y + q[0];
        let del = y * num / den;
        let res = (-ax * ax).exp() * ((1.0 / std::f64::consts::PI.sqrt()) - del) / ax;
        let clamped = res.max(0.0);
        if x < 0.0 {
            2.0 - clamped
        } else {
            clamped
        }
    }
}

#[inline]
fn std_normal_sf(z: f64) -> f64 {
    0.5 * erfc_cody(z / SQRT_2)
}

#[inline]
fn std_normal_cdf(z: f64) -> f64 {
    0.5 * erfc_cody(-z / SQRT_2)
}

#[inline]
fn std_normal_unit_loss(z: f64) -> f64 {
    if z > 8.0 {
        // Asymptotic Mill's ratio avoids catastrophic cancellation in phi(z) - z*(1 - Phi(z))
        let z2 = z * z;
        std_normal_pdf(z) / z2 * (1.0 - 3.0 / z2 + 15.0 / (z2 * z2))
    } else {
        (std_normal_pdf(z) - z * std_normal_sf(z)).max(0.0)
    }
}

/// Lanczos `ln Gamma(z)` approximation accurate to < 2e-15 for `z > 0`.
#[allow(clippy::excessive_precision)]
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_9,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let sin_pi_z = (std::f64::consts::PI * z).sin();
        return std::f64::consts::PI.ln() - sin_pi_z.abs().ln() - ln_gamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS[1..].iter().enumerate() {
        x += c / (zm1 + (i as f64) + 1.0);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 3e-15;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete Beta function $I_x(a, b) = P(\text{Beta}(a, b) \le x)$.
fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

fn expected_excess_dist(dist: &RewardDistribution, tau: f64) -> f64 {
    match dist {
        RewardDistribution::Discrete { values, probs } => {
            let mut acc = NeumaierSum::default();
            for (&v, &p) in values.iter().zip(probs.iter()) {
                if v > tau {
                    acc.add(p * (v - tau));
                }
            }
            acc.total()
        }
        RewardDistribution::Uniform { low, high } => {
            if tau <= *low {
                0.5 * (low + high) - tau
            } else if tau >= *high {
                0.0
            } else {
                let diff = high - tau;
                (diff * diff) / (2.0 * (high - low))
            }
        }
        RewardDistribution::Normal { mean, std_dev } => {
            let z = (tau - mean) / std_dev;
            std_dev * std_normal_unit_loss(z)
        }
        RewardDistribution::Beta {
            alpha,
            beta,
            scale,
            shift,
        } => {
            let u = (tau - shift) / scale;
            if u <= 0.0 {
                shift + scale * (alpha / (alpha + beta)) - tau
            } else if u >= 1.0 {
                0.0
            } else {
                let mean_tail = (alpha / (alpha + beta)) * (1.0 - betainc(*alpha + 1.0, *beta, u));
                let sf = 1.0 - betainc(*alpha, *beta, u);
                scale * (mean_tail - u * sf).max(0.0)
            }
        }
    }
}

fn solve_reservation_price(dist: &RewardDistribution, cost: f64) -> f64 {
    match dist {
        RewardDistribution::Discrete { values, probs } => {
            let mut pairs: Vec<(f64, f64)> =
                values.iter().copied().zip(probs.iter().copied()).collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut p_tail = NeumaierSum::default();
            let mut s_tail = NeumaierSum::default();
            for i in (0..pairs.len()).rev() {
                p_tail.add(pairs[i].1);
                s_tail.add(pairs[i].1 * pairs[i].0);
                let pt = p_tail.total();
                if pt <= 0.0 {
                    continue;
                }
                let st = s_tail.total();
                if i == 0 {
                    return (st - cost) / pt;
                }
                let prev_v = pairs[i - 1].0;
                if st - prev_v * pt >= cost - 1e-15 {
                    return (st - cost) / pt;
                }
            }
            pairs[0].0 - cost
        }
        RewardDistribution::Uniform { low, high } => {
            let span = high - low;
            if cost >= 0.5 * span {
                0.5 * (low + high) - cost
            } else {
                high - (2.0 * span * cost).sqrt()
            }
        }
        RewardDistribution::Normal { mean, std_dev } => {
            let target = cost / std_dev;
            // Unit loss L(z) = phi(z) - z * sf(z) = target; L(0) = 1/sqrt(2pi) ~= 0.3989
            // Bracket z cleanly: for z <= 0, L(z) >= -z; so z >= -target.
            let mut lo = (-target - 1.0).min(-10.0);
            let mut hi = 12.0_f64;
            while std_normal_unit_loss(hi) > target {
                hi *= 2.0;
            }
            let mut z = if target > INV_SQRT_2PI { -target } else { 0.5 };
            for _ in 0..ROOT_ITERS {
                let val = std_normal_unit_loss(z) - target;
                if val.abs() < 1e-15 {
                    break;
                }
                if val > 0.0 {
                    lo = z;
                } else {
                    hi = z;
                }
                let sf = std_normal_sf(z);
                if sf > 1e-14 {
                    let next_z = z + val / sf;
                    z = if next_z > lo && next_z < hi {
                        next_z
                    } else {
                        0.5 * (lo + hi)
                    };
                } else {
                    z = 0.5 * (lo + hi);
                }
            }
            mean + std_dev * z
        }
        RewardDistribution::Beta {
            alpha,
            beta,
            scale,
            shift,
        } => {
            let c_unit = cost / scale;
            let mean_unit = alpha / (alpha + beta);
            if c_unit >= mean_unit {
                // Excess at u = 0 is mean_unit; for u <= 0, excess is mean_unit - u = c_unit => u = mean_unit - c_unit
                return shift + scale * (mean_unit - c_unit);
            }
            let mut lo = 0.0_f64;
            let mut hi = 1.0_f64;
            let mut u = 0.5_f64;
            for _ in 0..ROOT_ITERS {
                let sf = 1.0 - betainc(*alpha, *beta, u);
                let mean_tail = mean_unit * (1.0 - betainc(*alpha + 1.0, *beta, u));
                let g = (mean_tail - u * sf).max(0.0) - c_unit;
                if g.abs() < 1e-15 || (hi - lo) < 1e-15 {
                    break;
                }
                if g > 0.0 {
                    lo = u;
                } else {
                    hi = u;
                }
                if sf > 1e-13 {
                    let cand = u + g / sf;
                    u = if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    };
                } else {
                    u = 0.5 * (lo + hi);
                }
            }
            shift + scale * u
        }
    }
}

fn dist_cdf(dist: &RewardDistribution, x: f64) -> f64 {
    match dist {
        RewardDistribution::Discrete { values, probs } => {
            let mut s = 0.0_f64;
            for (&v, &p) in values.iter().zip(probs.iter()) {
                if v <= x {
                    s += p;
                }
            }
            s.clamp(0.0, 1.0)
        }
        RewardDistribution::Uniform { low, high } => ((x - low) / (high - low)).clamp(0.0, 1.0),
        RewardDistribution::Normal { mean, std_dev } => std_normal_cdf((x - mean) / std_dev),
        RewardDistribution::Beta {
            alpha,
            beta,
            scale,
            shift,
        } => betainc(*alpha, *beta, (x - shift) / scale),
    }
}

fn dist_quantile(dist: &RewardDistribution, q: f64) -> f64 {
    let q = q.clamp(1e-6, 1.0 - 1e-6);
    match dist {
        RewardDistribution::Discrete { values, probs } => {
            let mut pairs: Vec<(f64, f64)> =
                values.iter().copied().zip(probs.iter().copied()).collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut cum = 0.0_f64;
            for (v, p) in &pairs {
                cum += p;
                if cum >= q {
                    return *v;
                }
            }
            pairs.last().map_or(0.0, |x| x.0)
        }
        RewardDistribution::Uniform { low, high } => low + q * (high - low),
        RewardDistribution::Normal { mean, std_dev } => {
            let mut lo = -8.0_f64;
            let mut hi = 8.0_f64;
            for _ in 0..44 {
                let mid = 0.5 * (lo + hi);
                if std_normal_cdf(mid) < q {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            mean + std_dev * 0.5 * (lo + hi)
        }
        RewardDistribution::Beta {
            alpha,
            beta,
            scale,
            shift,
        } => {
            let mut lo = 0.0_f64;
            let mut hi = 1.0_f64;
            for _ in 0..44 {
                let mid = 0.5 * (lo + hi);
                if betainc(*alpha, *beta, mid) < q {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            shift + scale * 0.5 * (lo + hi)
        }
    }
}

#[inline]
fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_opt_f64(buf: &mut Vec<u8>, v: Option<f64>) {
    match v {
        None => buf.push(0),
        Some(x) => {
            buf.push(1);
            write_f64(buf, x);
        }
    }
}

#[inline]
fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

#[inline]
fn read_u8(bytes: &[u8], cur: &mut usize) -> Result<u8, WeitzmanError> {
    if *cur >= bytes.len() {
        return Err(WeitzmanError::CorruptedSnapshot(
            "unexpected EOF reading u8",
        ));
    }
    let b = bytes[*cur];
    *cur += 1;
    Ok(b)
}

#[inline]
fn read_u64(bytes: &[u8], cur: &mut usize) -> Result<u64, WeitzmanError> {
    if *cur + 8 > bytes.len() {
        return Err(WeitzmanError::CorruptedSnapshot(
            "unexpected EOF reading u64",
        ));
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&bytes[*cur..*cur + 8]);
    *cur += 8;
    Ok(u64::from_le_bytes(arr))
}

#[inline]
fn read_f64(bytes: &[u8], cur: &mut usize) -> Result<f64, WeitzmanError> {
    if *cur + 8 > bytes.len() {
        return Err(WeitzmanError::CorruptedSnapshot(
            "unexpected EOF reading f64",
        ));
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&bytes[*cur..*cur + 8]);
    *cur += 8;
    Ok(f64::from_le_bytes(arr))
}

#[inline]
fn read_opt_f64(bytes: &[u8], cur: &mut usize) -> Result<Option<f64>, WeitzmanError> {
    match read_u8(bytes, cur)? {
        0 => Ok(None),
        1 => Ok(Some(read_f64(bytes, cur)?)),
        _ => Err(WeitzmanError::CorruptedSnapshot("invalid option tag")),
    }
}

#[inline]
fn read_str(bytes: &[u8], cur: &mut usize) -> Result<String, WeitzmanError> {
    let len = read_u64(bytes, cur)? as usize;
    if len > 1_000_000 || *cur + len > bytes.len() {
        return Err(WeitzmanError::CorruptedSnapshot("invalid string length"));
    }
    let s = std::str::from_utf8(&bytes[*cur..*cur + len])
        .map_err(|_| WeitzmanError::CorruptedSnapshot("invalid UTF-8 string"))?
        .to_owned();
    *cur += len;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_reservation_defining_equation_across_all_distributions() {
        let boxes = vec![
            CandidateBox::discrete(
                "disc",
                2.4,
                vec![10.0, 25.0, 90.0],
                vec![0.5, 0.3, 0.2],
                vec![],
            )
            .unwrap(),
            CandidateBox::uniform("unif", 3.5, 20.0, 80.0, vec![]).unwrap(),
            CandidateBox::normal("norm", 1.8, 65.0, 12.0, vec![]).unwrap(),
            CandidateBox::beta("beta", 4.2, 2.5, 1.3, 100.0, 10.0, vec![]).unwrap(),
            CandidateBox::beta("beta_u_shaped", 3.0, 0.35, 0.45, 100.0, 0.0, vec![]).unwrap(),
        ];

        for b in &boxes {
            let sigma = b.reservation_price();
            let excess = b.expected_excess(sigma);
            assert!(
                (excess - b.cost).abs() < 1e-11,
                "box {} failed E[max(V - sigma, 0)] = c: got {excess} vs {}",
                b.id,
                b.cost
            );
        }
    }

    #[test]
    fn weitzman_dominates_all_other_policies_on_exact_2box_expectation() {
        // Classic Weitzman paradox: Box A is safe cheap (mean 50, Uniform[45,55], c=1);
        // Box B is high-variance risky (0 with p=0.8, 120 with p=0.2, E[V]=24, c=10 => sigma_B = 120 - 10/0.2 = 70 > sigma_A = 55 - sqrt(20) = 50.528!).
        // Even though Box B is 10x more expensive AND has lower mean (24 < 50), Weitzman proves probing B FIRST is strictly optimal!
        let box_a = CandidateBox::uniform("safe_a", 1.0, 45.0, 55.0, vec![]).unwrap();
        let box_b =
            CandidateBox::discrete("moonshot_b", 10.0, vec![0.0, 120.0], vec![0.8, 0.2], vec![])
                .unwrap();

        let sched = PandoraScheduler::new(vec![box_a, box_b], None).unwrap();
        let res = sched.reservations();
        assert_eq!(res[0].id, "moonshot_b");
        assert!((res[0].reservation_price - 70.0).abs() < 1e-12);

        // Exact expected utility probing B first:
        // - With p = 0.2, B yields 120 (> sigma_A = 50.53), STOP! Utility = 120 - 10 = 110.
        // - With p = 0.8, B yields 0 (< sigma_A), probe A (mean 50, cost 1): Utility = 50 - 10 - 1 = 39.
        // Total E[U_{B->A}] = 0.2 * 110 + 0.8 * 39 = 22 + 31.2 = 53.2!
        // Probing A first: A yields v in [45, 55], ALWAYS < sigma_B = 70, so you ALWAYS probe B anyway!
        // E[U_{A->B}] = -1 - 10 + 0.2*120 + 0.8*50 = -11 + 24 + 40 = 53.0 < 53.2!
        let mut outcomes = Vec::new();
        for i in 0..1000 {
            let va = 45.0 + 10.0 * ((i as f64 + 0.5) / 1000.0);
            for &(vb, mult) in &[(0.0, 4usize), (120.0, 1usize)] {
                for _ in 0..mult {
                    outcomes.push(vec![va, vb]);
                }
            }
        }
        let rep = sched.evaluate_episodes(&outcomes, 70.0).unwrap();
        let n = outcomes.len() as f64;
        assert!(((rep.weitzman_net_utility / n) - 53.2).abs() < 1e-9);
        assert!(rep.weitzman_net_utility > rep.cheapest_first_net_utility + 900.0);
    }

    #[test]
    fn dag_prerequisites_and_snapshot_roundtrip() {
        let b1 = CandidateBox::uniform("plan", 1.0, 10.0, 30.0, vec![]).unwrap();
        let b2 = CandidateBox::uniform("execute", 2.0, 40.0, 95.0, vec!["plan".into()]).unwrap();
        let mut sched = PandoraScheduler::new(vec![b1, b2], None).unwrap();

        // Even though `execute` has much higher reservation price than `plan`, `plan` must unlock it first!
        let s1 = sched.next_action();
        assert_eq!(s1.probe_ids, vec!["plan"]);
        assert!(sched.record_outcome("execute", 80.0).is_err());

        sched.record_outcome("plan", 22.0).unwrap();
        let snap = sched.to_bytes();
        let mut restored = PandoraScheduler::from_bytes(&snap).unwrap();
        assert_eq!(sched, restored);

        let s2 = restored.next_action();
        assert_eq!(s2.probe_ids, vec!["execute"]);
        restored.record_outcome("execute", 88.0).unwrap();
        assert_eq!(restored.next_action().action, SearchAction::Stop);
    }
}
