"""M3 budget replay in the report, on hand-made logged picks. No models needed."""

import pytest

pytest.importorskip("matplotlib")

from eval.report import _budget_curve  # noqa: E402


def row(i, kind, clip_right, vlm_right, cells=3, set_size=3):
    return {"repeat": 0, "kind": kind, "set_size": set_size, "cells": cells, "right": ["ok"],
            "clip_pick": "ok" if clip_right else "bad", "vlm_pick": "ok" if vlm_right else "bad"}


ROWS = [row(0, "object", False, True), row(1, "room", True, False), row(2, "object", False, True, cells=9),
        row(3, "object", True, True, set_size=1, cells=0)]
SETTING = [{"repeat": 0, "escalate_above": 1, "vlm_gain": {"object": 0.4, "room": -0.2}}]


def test_no_budget_is_clip_and_full_budget_escalates_the_helpful_kinds():
    curve = {b["share"]: b for b in _budget_curve(ROWS, SETTING)}
    assert curve[0.0]["knapsack"] == 0.5          # CLIP right on rows 1 and 3
    assert curve[1.0]["knapsack"] == 1.0          # VLM fixes rows 0 and 2; room is never escalated
    assert curve[1.0]["cells"] == 12


def test_knapsack_beats_first_come_first_served_on_this_batch():
    for b in _budget_curve(ROWS, SETTING):
        assert b["knapsack"] >= b["fifo"]