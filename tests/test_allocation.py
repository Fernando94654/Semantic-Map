"""M3: Mondrian calibration, per-kind routing and the budgeted VLM allocation. No models needed."""

import itertools
import random

import pytest

from core import allocation
from core.config import SemanticMapConfig
from core.graph import SemanticGraph
from tests.fakes import BagOfWordsEncoder, CountingVLM, ScriptedParser, toy_snapshot

# --- knapsack ---


def brute_force(gains, costs, budget):
    """Best total gain over every subset, the reference the DP must match."""
    best = 0.0
    for r in range(len(gains) + 1):
        for subset in itertools.combinations(range(len(gains)), r):
            if sum(costs[i] for i in subset) <= budget:
                best = max(best, sum(max(gains[i], 0) for i in subset))
    return best


@pytest.mark.parametrize("seed", range(30))
def test_knapsack_is_optimal_on_random_cases(seed):
    rng = random.Random(seed)
    n = rng.randint(0, 9)
    gains = [round(rng.uniform(-0.2, 0.5), 3) for _ in range(n)]
    costs = [rng.choice([2, 3, 6, 9]) for _ in range(n)]
    budget = rng.randint(0, 30)
    chosen = allocation.knapsack(gains, costs, budget)
    assert sum(costs[i] for i in chosen) <= budget
    assert all(gains[i] > 0 for i in chosen)
    assert sum(gains[i] for i in chosen) == pytest.approx(brute_force(gains, costs, budget))


def test_knapsack_prefers_two_cheap_wins_over_one_expensive():
    assert allocation.knapsack([0.3, 0.2, 0.2], [9, 3, 3], 9) == [1, 2]


def test_knapsack_with_no_budget_takes_nothing():
    assert allocation.knapsack([0.5, 0.5], [2, 2], 0) == []


def test_knapsack_is_deterministic():
    gains, costs = [0.1] * 6, [3] * 6
    assert len({tuple(allocation.knapsack(gains, costs, 9)) for _ in range(20)}) == 1


@pytest.mark.parametrize("shown, cells", [(0, 0), (1, 1), (2, 2), (3, 3), (4, 6), (6, 6), (7, 9), (9, 9)])
def test_grid_cost_is_the_grid_area(shown, cells):
    assert allocation.grid_tiles(shown) == cells


def test_gain_by_kind_is_vlm_minus_clip_accuracy():
    rows = [{"kind": "object", "clip_right": 0, "vlm_right": 1}, {"kind": "object", "clip_right": 1, "vlm_right": 1},
            {"kind": "room", "clip_right": 1, "vlm_right": 0}]
    assert allocation.gain_by_kind(rows) == {"object": 0.5, "room": -1.0}


# --- graph with fake models ---

LABELS = ["red_can", "blue_can", "red_mug", "black_mug", "white_mug", "apple", "banana"]
PARSES = {
    "a mug": {"target": "mug"},
    "a can": {"target": "can"},
    "a mug in the kitchen": {"target": "mug", "room": "kitchen"},
    "a fruit": {"target": "fruit apple banana"},
}


def graph_with(vlm=None, **config):
    graph = SemanticGraph.from_snapshot(
        toy_snapshot(LABELS), config=SemanticMapConfig(**config), encoder=BagOfWordsEncoder(),
        llm=ScriptedParser(PARSES), vlm=vlm,
    )
    # Keep every candidate whose fused score is at least -1: ties of 2 to 3 objects.
    graph.config.set_method, graph.config.conformal_cutoff = "threshold", 1.0
    return graph


def test_mondrian_fits_one_cutoff_per_kind_with_enough_commands():
    graph = graph_with(mondrian=True, set_method="threshold", min_kind_calibration=5)
    mug = {o.id for o in graph.objects.values() if o.label == "white_mug"}
    can = {o.id for o in graph.objects.values() if o.label == "blue_can"}
    room = {o.id for o in graph.objects.values() if o.label == "black_mug"}
    graph.calibrate([("a mug", mug)] * 6 + [("a can", can)] * 6 + [("a mug in the kitchen", room)] * 3)
    assert set(graph.config.conformal_cutoffs) == {"object"}  # "room" has only 3: pooled
    assert graph._cutoff("room") == graph.config.conformal_cutoff


def test_without_mondrian_there_are_no_kind_cutoffs():
    graph = graph_with(set_method="threshold")
    graph.calibrate([("a mug", {"obj_003"})] * 20)
    assert graph.config.conformal_cutoffs == {}


def test_a_kind_the_vlm_does_not_help_is_answered_by_clip():
    vlm = CountingVLM("2")
    graph = graph_with(vlm, vlm_gain={"object": 0.2, "room": -0.3})
    room = graph.answer("a mug in the kitchen")
    assert room.status == "found" and not room.vlm_used and vlm.calls == 0
    assert graph.answer("a mug").vlm_used and vlm.calls == 1


def test_without_fitted_gains_every_kind_escalates_as_in_m1():
    vlm = CountingVLM("1")
    graph = graph_with(vlm)
    assert graph.answer("a mug in the kitchen").vlm_used


def test_no_budget_escalates_every_candidate():
    vlm = CountingVLM("1")
    graph = graph_with(vlm)
    answers = graph.answer_batch(["a mug", "a can", "a fruit"])
    assert [a.vlm_used for a in answers] == [True, True, True] and vlm.calls == 3


def test_zero_budget_answers_everything_with_clip():
    vlm = CountingVLM("1")
    graph = graph_with(vlm)
    answers = graph.answer_batch(["a mug", "a can", "a fruit"], budget=0)
    assert vlm.calls == 0 and all(a.status == "found" and not a.vlm_used for a in answers)


def test_budget_goes_to_the_kind_with_the_largest_gain_and_is_respected():
    vlm = CountingVLM("1")
    graph = graph_with(vlm, vlm_gain={"object": 0.1, "room": 0.4})
    texts = ["a mug", "a mug in the kitchen", "a can"]
    costs = [graph.escalation_cost(t) for t in texts]
    answers = graph.answer_batch(texts, budget=costs[1])
    assert [a.vlm_used for a in answers] == [False, True, False]
    assert sum(c for c, a in zip(costs, answers) if a.vlm_used) <= costs[1]


def test_batch_decisions_are_deterministic():
    graph = graph_with(CountingVLM("1"), vlm_gain={"object": 0.1, "room": 0.4})
    texts = ["a mug", "a mug in the kitchen", "a can", "a fruit"]
    runs = {tuple((a.status, a.vlm_used, tuple(m.obj.id for m in a.matches))
                  for a in graph.answer_batch(texts, budget=6)) for _ in range(10)}
    assert len(runs) == 1


def test_allocate_matches_what_answer_batch_escalates():
    vlm = CountingVLM("1")
    graph = graph_with(vlm, vlm_gain={"object": 0.1, "room": 0.4})
    texts = ["a mug", "a mug in the kitchen", "a can", "a fruit"]
    chosen = graph.allocate(texts, budget=6)
    assert vlm.calls == 0
    answers = graph.answer_batch(texts, budget=6)
    assert [i for i, a in enumerate(answers) if a.vlm_used] == chosen