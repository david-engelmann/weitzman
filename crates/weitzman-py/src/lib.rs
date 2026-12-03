#![warn(missing_docs)]
//! Python bindings for the `weitzman` crate, built with PyO3 and imported as the `weitzman` package.
//!
//! Each class here wraps the core type of the same name and forwards to it; see the `weitzman`
//! crate documentation for the math and the parameter rules.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};

use ::weitzman as core;

fn to_py_err(err: core::WeitzmanError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Python `CandidateBox`: an unopened candidate with a probe cost and a prior over its reward,
/// wrapping `weitzman::CandidateBox`.
#[pyclass(module = "weitzman._weitzman", frozen, from_py_object)]
#[derive(Clone)]
pub struct CandidateBox {
    pub(crate) inner: core::CandidateBox,
}

#[pymethods]
impl CandidateBox {
    #[staticmethod]
    #[pyo3(signature = (id, cost, values, probs, prerequisite_ids=None))]
    fn discrete(
        id: String,
        cost: f64,
        values: Vec<f64>,
        probs: Vec<f64>,
        prerequisite_ids: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let inner = core::CandidateBox::discrete(
            id,
            cost,
            values,
            probs,
            prerequisite_ids.unwrap_or_default(),
        )
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (id, cost, low, high, prerequisite_ids=None))]
    fn uniform(
        id: String,
        cost: f64,
        low: f64,
        high: f64,
        prerequisite_ids: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let inner =
            core::CandidateBox::uniform(id, cost, low, high, prerequisite_ids.unwrap_or_default())
                .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (id, cost, mean, std_dev, prerequisite_ids=None))]
    fn normal(
        id: String,
        cost: f64,
        mean: f64,
        std_dev: f64,
        prerequisite_ids: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let inner = core::CandidateBox::normal(
            id,
            cost,
            mean,
            std_dev,
            prerequisite_ids.unwrap_or_default(),
        )
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (id, cost, alpha, beta, scale=1.0, shift=0.0, prerequisite_ids=None))]
    fn beta(
        id: String,
        cost: f64,
        alpha: f64,
        beta: f64,
        scale: f64,
        shift: f64,
        prerequisite_ids: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let inner = core::CandidateBox::beta(
            id,
            cost,
            alpha,
            beta,
            scale,
            shift,
            prerequisite_ids.unwrap_or_default(),
        )
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    fn cost(&self) -> f64 {
        self.inner.cost
    }

    #[getter]
    fn prerequisite_ids(&self) -> Vec<String> {
        self.inner.prerequisite_ids.clone()
    }

    fn expected_gross_value(&self) -> f64 {
        self.inner.expected_gross_value()
    }

    fn expected_excess(&self, threshold: f64) -> f64 {
        self.inner.expected_excess(threshold)
    }

    fn reservation_price(&self) -> f64 {
        self.inner.reservation_price()
    }

    /// Return a NEW box whose prior is the empirical-Bayes conjugate
    /// posterior after `observations` (this box is frozen and stays
    /// unchanged). See the core `RewardDistribution::updated` docs for
    /// the per-family conjugacy and the `prior_strength` semantics.
    #[pyo3(signature = (observations, prior_strength=25.0))]
    fn update_prior(&self, observations: Vec<f64>, prior_strength: f64) -> PyResult<Self> {
        let mut inner = self.inner.clone();
        inner
            .update_prior(&observations, prior_strength)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "CandidateBox(id={:?}, cost={}, reservation_price={:.4})",
            self.inner.id,
            self.inner.cost,
            self.inner.reservation_price()
        )
    }
}

/// Python `BoxReservation`: the reservation price and probe cost computed for one candidate,
/// wrapping `weitzman::BoxReservation`.
#[pyclass(module = "weitzman._weitzman", frozen, from_py_object)]
#[derive(Clone)]
pub struct BoxReservation {
    inner: core::BoxReservation,
}

#[pymethods]
impl BoxReservation {
    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    fn reservation_price(&self) -> f64 {
        self.inner.reservation_price
    }

    #[getter]
    fn expected_gross_value(&self) -> f64 {
        self.inner.expected_gross_value
    }

    #[getter]
    fn probe_cost(&self) -> f64 {
        self.inner.probe_cost
    }

    #[getter]
    fn prerequisite_ids(&self) -> Vec<String> {
        self.inner.prerequisite_ids.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "BoxReservation(id={:?}, reservation_price={:.4}, expected_gross_value={:.4}, probe_cost={})",
            self.inner.id,
            self.inner.reservation_price,
            self.inner.expected_gross_value,
            self.inner.probe_cost
        )
    }
}

/// Python `SearchStep`: the scheduler's next recommendation, either probe or stop, wrapping
/// `weitzman::SearchStep`.
#[pyclass(module = "weitzman._weitzman", frozen, from_py_object)]
#[derive(Clone)]
pub struct SearchStep {
    inner: core::SearchStep,
}

#[pymethods]
impl SearchStep {
    #[getter]
    fn action(&self) -> &'static str {
        self.inner.action.as_str()
    }

    #[getter]
    fn probe_ids(&self) -> Vec<String> {
        self.inner.probe_ids.clone()
    }

    #[getter]
    fn commit_id(&self) -> Option<&str> {
        self.inner.commit_id.as_deref()
    }

    #[getter]
    fn current_best(&self) -> Option<f64> {
        self.inner.current_best
    }

    #[getter]
    fn top_reservation(&self) -> Option<f64> {
        self.inner.top_reservation
    }

    fn __repr__(&self) -> String {
        format!(
            "SearchStep(action={:?}, probe_ids={:?}, commit_id={:?}, current_best={:?})",
            self.action(),
            self.inner.probe_ids,
            self.inner.commit_id,
            self.inner.current_best
        )
    }
}

/// Python `FleetBenchmarkReport`: offline evaluation of Weitzman search against open-every-box
/// and cheapest-first baselines, wrapping `weitzman::FleetBenchmarkReport`.
#[pyclass(module = "weitzman._weitzman", frozen, from_py_object)]
#[derive(Clone)]
pub struct FleetBenchmarkReport {
    inner: core::FleetBenchmarkReport,
}

#[pymethods]
impl FleetBenchmarkReport {
    #[getter]
    fn episodes(&self) -> usize {
        self.inner.episodes
    }

    #[getter]
    fn weitzman_net_utility(&self) -> f64 {
        self.inner.weitzman_net_utility
    }

    #[getter]
    fn weitzman_avg_probes(&self) -> f64 {
        self.inner.weitzman_avg_probes
    }

    #[getter]
    fn weitzman_total_cost(&self) -> f64 {
        self.inner.weitzman_total_cost
    }

    #[getter]
    fn best_of_all_net_utility(&self) -> f64 {
        self.inner.best_of_all_net_utility
    }

    #[getter]
    fn best_of_all_avg_probes(&self) -> f64 {
        self.inner.best_of_all_avg_probes
    }

    #[getter]
    fn best_of_all_total_cost(&self) -> f64 {
        self.inner.best_of_all_total_cost
    }

    #[getter]
    fn cheapest_first_net_utility(&self) -> f64 {
        self.inner.cheapest_first_net_utility
    }

    #[getter]
    fn cheapest_first_avg_probes(&self) -> f64 {
        self.inner.cheapest_first_avg_probes
    }

    #[getter]
    fn cheapest_first_total_cost(&self) -> f64 {
        self.inner.cheapest_first_total_cost
    }

    fn __repr__(&self) -> String {
        format!(
            "FleetBenchmarkReport(episodes={}, weitzman_net_utility={:.2}, weitzman_avg_probes={:.3})",
            self.inner.episodes, self.inner.weitzman_net_utility, self.inner.weitzman_avg_probes
        )
    }
}

/// Python `PandoraScheduler`: the stateful sequential and batch search scheduler, wrapping
/// `weitzman::PandoraScheduler`.
#[pyclass(module = "weitzman._weitzman")]
pub struct PandoraScheduler {
    inner: core::PandoraScheduler,
}

#[pymethods]
impl PandoraScheduler {
    #[new]
    #[pyo3(signature = (boxes, outside_option=None))]
    fn new(boxes: Vec<CandidateBox>, outside_option: Option<f64>) -> PyResult<Self> {
        let core_boxes = boxes.into_iter().map(|b| b.inner).collect();
        let inner = core::PandoraScheduler::new(core_boxes, outside_option).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn total_probe_spend(&self) -> f64 {
        self.inner.total_probe_spend()
    }

    #[getter]
    fn current_best(&self) -> Option<f64> {
        self.inner.current_best()
    }

    fn reservations(&self) -> Vec<BoxReservation> {
        self.inner
            .reservations()
            .into_iter()
            .map(|inner| BoxReservation { inner })
            .collect()
    }

    fn next_action(&self) -> SearchStep {
        SearchStep {
            inner: self.inner.next_action(),
        }
    }

    fn next_batch(&self, max_parallel: usize) -> PyResult<SearchStep> {
        let step = self.inner.next_batch(max_parallel).map_err(to_py_err)?;
        Ok(SearchStep { inner: step })
    }

    fn record_outcome(&mut self, box_id: &str, realized_value: f64) -> PyResult<()> {
        self.inner
            .record_outcome(box_id, realized_value)
            .map_err(to_py_err)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Apply the conjugate prior update to an unopened box between
    /// episodes; returns the updated reservation record.
    #[pyo3(signature = (box_id, observations, prior_strength=25.0))]
    fn update_prior(
        &mut self,
        box_id: &str,
        observations: Vec<f64>,
        prior_strength: f64,
    ) -> PyResult<BoxReservation> {
        let inner = self
            .inner
            .update_prior(box_id, &observations, prior_strength)
            .map_err(to_py_err)?;
        Ok(BoxReservation { inner })
    }

    #[pyo3(signature = (outcomes, cheapest_stop_threshold=85.0))]
    fn evaluate_episodes(
        &self,
        py: Python<'_>,
        outcomes: Vec<Vec<f64>>,
        cheapest_stop_threshold: f64,
    ) -> PyResult<FleetBenchmarkReport> {
        let rep = py
            .detach(|| {
                self.inner
                    .evaluate_episodes(&outcomes, cheapest_stop_threshold)
            })
            .map_err(to_py_err)?;
        Ok(FleetBenchmarkReport { inner: rep })
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(bytes: &[u8]) -> PyResult<Self> {
        let inner = core::PandoraScheduler::from_bytes(bytes).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let cls = py.get_type::<Self>();
        let from_bytes = cls.getattr("from_bytes")?;
        let payload = PyBytes::new(py, &self.inner.to_bytes());
        Ok((from_bytes, PyTuple::new(py, [payload.into_any()])?))
    }

    fn __repr__(&self) -> String {
        format!(
            "PandoraScheduler(current_best={:?}, total_probe_spend={:.4})",
            self.inner.current_best(),
            self.inner.total_probe_spend()
        )
    }
}

#[pymodule]
fn _weitzman(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CandidateBox>()?;
    m.add_class::<BoxReservation>()?;
    m.add_class::<SearchStep>()?;
    m.add_class::<FleetBenchmarkReport>()?;
    m.add_class::<PandoraScheduler>()?;
    Ok(())
}
