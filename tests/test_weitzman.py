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
