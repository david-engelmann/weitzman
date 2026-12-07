"""Tests for weitzman Pandora's Box reservation prices, DAG precedence, and batch probing."""

from __future__ import annotations

import math
import pickle

import pytest

import weitzman


def test_exact_reservation_prices_across_distributions() -> None:
    boxes = [
        weitzman.CandidateBox.discrete("disc", 2.4, [10.0, 25.0, 90.0], [0.5, 0.3, 0.2]),
        weitzman.CandidateBox.uniform("unif", 3.5, 20.0, 80.0),
        weitzman.CandidateBox.normal("norm", 1.8, 65.0, 12.0),
        weitzman.CandidateBox.beta("beta", 4.2, 2.5, 1.3, scale=100.0, shift=10.0),
    ]
    for b in boxes:
        sigma = b.reservation_price()
        excess = b.expected_excess(sigma)
        assert math.isclose(excess, b.cost, rel_tol=0.0, abs_tol=1e-11)


def test_weitzman_moonshot_paradox_and_optimal_stopping() -> None:
    # Safe cheap box A: Uniform[45, 55], cost=1 -> sigma = 55 - sqrt(20) = 50.527864
    # Risky costly box B: 0 w.p. 0.8, 120 w.p. 0.2, cost=10 -> sigma = 120 - 10/0.2 = 70.0
    box_a = weitzman.CandidateBox.uniform("safe_a", 1.0, 45.0, 55.0)
    box_b = weitzman.CandidateBox.discrete("moonshot_b", 10.0, [0.0, 120.0], [0.8, 0.2])

    sched = weitzman.PandoraScheduler([box_a, box_b])
    res = sched.reservations()
    assert [r.id for r in res] == ["moonshot_b", "safe_a"]
    assert math.isclose(res[0].reservation_price, 70.0, abs_tol=1e-12)

    s1 = sched.next_action()
    assert s1.action == "probe" and s1.probe_ids == ["moonshot_b"]
    sched.record_outcome("moonshot_b", 120.0)
    s2 = sched.next_action()
    assert s2.action == "stop" and s2.commit_id == "moonshot_b"


def test_parallel_batch_prunes_redundant_clones_and_dag_prereqs() -> None:
    # 5 identical Uniform[0, 100] boxes with cost 12.0: opening all 5 simultaneously wastes spend!
    clones = [weitzman.CandidateBox.uniform(f"c_{i}", 12.0, 0.0, 100.0) for i in range(5)]
    sched = weitzman.PandoraScheduler(clones)
    batch = sched.next_batch(max_parallel=5)
    assert batch.action == "probe"
    assert 1 <= len(batch.probe_ids) < 5

    # DAG prerequisites
    p1 = weitzman.CandidateBox.uniform("retrieve", 0.5, 10.0, 40.0)
    p2 = weitzman.CandidateBox.uniform(
        "synthesize", 1.5, 50.0, 100.0, prerequisite_ids=["retrieve"]
    )
    dag = weitzman.PandoraScheduler([p1, p2])
    assert dag.next_action().probe_ids == ["retrieve"]
    with pytest.raises(ValueError, match="prerequisite"):
        dag.record_outcome("synthesize", 90.0)
    dag.record_outcome("retrieve", 25.0)

    restored = pickle.loads(pickle.dumps(dag))
    assert restored.next_action().probe_ids == ["synthesize"]


def test_validation_rejects_cycles_and_bad_inputs() -> None:
    with pytest.raises(ValueError):
        weitzman.CandidateBox.discrete("x", 1.0, [1.0, 2.0], [0.3, 0.3])
    with pytest.raises(ValueError):
        weitzman.CandidateBox.normal("x", -1.0, 0.0, 1.0)
    a = weitzman.CandidateBox.uniform("a", 1.0, 0.0, 10.0, prerequisite_ids=["b"])
    b = weitzman.CandidateBox.uniform("b", 1.0, 0.0, 10.0, prerequisite_ids=["a"])
    with pytest.raises(ValueError, match="cycle"):
        weitzman.PandoraScheduler([a, b])


def test_sigma_uniform_closed_form() -> None:
    box = weitzman.CandidateBox.uniform("u", cost=2.0, low=0.0, high=20.0)
    # sigma = high - sqrt(2 * c * width) = 20 - sqrt(80)
    assert math.isclose(box.reservation_price(), 20.0 - math.sqrt(80.0), abs_tol=1e-9)
    assert math.isclose(box.expected_excess(box.reservation_price()), 2.0, abs_tol=1e-9)


def test_sigma_discrete_exact() -> None:
    box = weitzman.CandidateBox.discrete(
        "d", cost=1.5, values=[0.0, 10.0, 20.0], probs=[0.25, 0.5, 0.25]
    )
    sigma = box.reservation_price()
    excess = sum(max(v - sigma, 0.0) * p for v, p in zip([0.0, 10.0, 20.0], [0.25, 0.5, 0.25]))
    assert math.isclose(excess, 1.5, abs_tol=1e-9)
    assert math.isclose(box.expected_gross_value(), 10.0, abs_tol=1e-12)


def test_expected_gross_values() -> None:
    assert math.isclose(
        weitzman.CandidateBox.uniform("u", cost=1.0, low=2.0, high=8.0).expected_gross_value(),
        5.0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        weitzman.CandidateBox.normal("n", cost=1.0, mean=7.5, std_dev=2.0).expected_gross_value(),
        7.5,
        abs_tol=1e-12,
    )
    beta = weitzman.CandidateBox.beta("b", cost=1.0, alpha=2.0, beta=3.0, scale=10.0, shift=1.0)
    assert math.isclose(beta.expected_gross_value(), 1.0 + 10.0 * 0.4, abs_tol=1e-12)


def test_reservations_sorted_descending() -> None:
    boxes = [
        weitzman.CandidateBox.uniform("a", cost=1.0, low=0.0, high=10.0),
        weitzman.CandidateBox.uniform("b", cost=0.5, low=0.0, high=30.0),
        weitzman.CandidateBox.normal("c", cost=2.0, mean=12.0, std_dev=3.0),
    ]
    sched = weitzman.PandoraScheduler(boxes)
    res = sched.reservations()
    sigmas = [r.reservation_price for r in res]
    assert sigmas == sorted(sigmas, reverse=True)
    step = sched.next_action()
    assert step.action == "probe"
    assert step.probe_ids == [res[0].id]


def test_stop_commits_outside_option_when_all_sigmas_below() -> None:
    boxes = [weitzman.CandidateBox.uniform("a", cost=5.0, low=0.0, high=6.0)]
    sched = weitzman.PandoraScheduler(boxes, outside_option=100.0)
    step = sched.next_action()
    assert step.action == "stop"
    assert step.commit_id == "outside_option"
    assert step.current_best == 100.0


def test_record_outcome_errors_and_reset() -> None:
    sched = weitzman.PandoraScheduler(
        [weitzman.CandidateBox.uniform("a", cost=1.0, low=0.0, high=10.0)]
    )
    with pytest.raises(ValueError):
        sched.record_outcome("ghost", 1.0)
    sched.record_outcome("a", 4.0)
    with pytest.raises(ValueError):
        sched.record_outcome("a", 4.0)
    assert sched.current_best == 4.0
    assert math.isclose(sched.total_probe_spend, 1.0, abs_tol=1e-12)
    sched.reset()
    assert sched.current_best is None
    assert sched.total_probe_spend == 0.0


def test_snapshot_roundtrip() -> None:
    sched = weitzman.PandoraScheduler(
        [
            weitzman.CandidateBox.uniform("a", cost=1.0, low=0.0, high=10.0),
            weitzman.CandidateBox.normal(
                "b", cost=0.5, mean=5.0, std_dev=2.0, prerequisite_ids=["a"]
            ),
        ],
        outside_option=1.5,
    )
    restored = weitzman.PandoraScheduler.from_bytes(sched.to_bytes())
    assert restored.to_bytes() == sched.to_bytes()
    assert restored.next_action().probe_ids == sched.next_action().probe_ids
    with pytest.raises(ValueError):
        weitzman.PandoraScheduler.from_bytes(b"junk")


def test_update_prior_normal_exact_and_functional() -> None:
    box = weitzman.CandidateBox.normal("tool", cost=1.0, mean=0.0, std_dev=2.0)
    sigma_before = box.reservation_price()
    updated = box.update_prior([1.0, 3.0], prior_strength=4.0)
    # The frozen original is unchanged; the copy carries the posterior:
    # mean (4*0 + 4)/6 = 2/3 pulls the reservation price up.
    assert box.reservation_price() == sigma_before
    assert updated.expected_gross_value() == pytest.approx(2.0 / 3.0)
    assert updated.reservation_price() > sigma_before


def test_update_prior_scheduler_reorders_and_guards_episode() -> None:
    boxes = [
        weitzman.CandidateBox.normal("flashy", cost=1.0, mean=8.0, std_dev=1.0),
        weitzman.CandidateBox.normal("steady", cost=1.0, mean=5.0, std_dev=1.0),
    ]
    sched = weitzman.PandoraScheduler(boxes, outside_option=0.0)
    assert sched.reservations()[0].id == "flashy"
    rec = sched.update_prior("flashy", [1.0, 2.0, 1.5, 2.5, 1.0], prior_strength=5.0)
    assert rec.id == "flashy"
    assert sched.reservations()[0].id == "steady"
    step = sched.next_action()
    assert step.action == "probe"
    sched.record_outcome(step.probe_ids[0], 4.0)
    with pytest.raises(ValueError):
        sched.update_prior(step.probe_ids[0], [4.0], prior_strength=10.0)


def test_update_prior_uniform_refused_and_beta_exact() -> None:
    uni = weitzman.CandidateBox.uniform("u", cost=1.0, low=0.0, high=10.0)
    with pytest.raises(ValueError):
        uni.update_prior([5.0], prior_strength=10.0)
    beta = weitzman.CandidateBox.beta("b", cost=1.0, alpha=2.0, beta=3.0, scale=10.0)
    out = beta.update_prior([10.0, 0.0, 5.0], prior_strength=999.0)
    # y = [1, 0, 0.5]: alpha 2 -> 3.5, beta 3 -> 4.5; mean = 10 * 3.5/8.
    assert out.expected_gross_value() == pytest.approx(10.0 * 3.5 / 8.0)

def test_version() -> None:
    import weitzman
    assert isinstance(weitzman.__version__, str)
    assert weitzman.__version__ == "0.4.0"
