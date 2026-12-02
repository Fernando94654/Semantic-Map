"""Who gets the VLM when there is not enough of it for everyone. Pure Python.

The cascade escalates a command to the VLM when CLIP's calibrated set is too
large to trust. Under a budget (a batch of commands sharing a fixed amount of
VLM work), escalating is a 0/1 knapsack: every escalatable command has a cost
(the image it sends) and an expected gain (how much more often the VLM is right
than CLIP on commands of its kind), and the budget caps the total cost.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence


def grid_tiles(shown: int, columns: int = 3) -> int:
    """Cells in the numbered grid the VLM receives for `shown` crops.

    The grid is `columns` wide and as tall as needed, and the VLM's image
    tokens grow with its area, so cells are the cost unit: 2 crops cost 2,
    4 to 6 cost 6, 7 to 9 cost 9.
    """
    if shown <= 0:
        return 0
    width = min(shown, columns)
    return width * math.ceil(shown / width)


def knapsack(gains: Sequence[float], costs: Sequence[int], budget: int) -> list[int]:
    """Indices that maximize the total gain with total cost <= budget. Exact.

    Dynamic programming over the integer budget: O(n * budget) time and
    O(n * budget) Boolean entries for the choice table. Items with no positive
    gain are never taken. On equal totals the current item is skipped, giving
    a deterministic answer for the same item order.
    """
    if budget < 0:
        raise ValueError("budget must be non-negative")
    best = [0.0] * (budget + 1)
    took = []
    for gain, cost in zip(gains, costs):
        row = [False] * (budget + 1)
        if gain > 0 and cost <= budget:
            for b in range(budget, cost - 1, -1):
                candidate = best[b - cost] + gain
                if candidate > best[b] + 1e-12:
                    best[b], row[b] = candidate, True
        took.append(row)
    chosen, b = [], budget
    for i in range(len(took) - 1, -1, -1):
        if took[i][b]:
            chosen.append(i)
            b -= costs[i]
    return sorted(chosen)


def gain_by_kind(rows: Iterable[dict]) -> dict[str, float]:
    """Accuracy the VLM adds over CLIP's top pick, per command kind.

    Each row is one calibration command whose set would be escalated, with
    its parsed "kind" and whether CLIP's pick ("clip_right") and the VLM's
    pick ("vlm_right") were correct. Fitted on calibration commands only.
    """
    hits = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        tally = hits[r["kind"]]
        tally[0] += 1
        tally[1] += bool(r["clip_right"])
        tally[2] += bool(r["vlm_right"])
    return {kind: (vlm - clip) / n for kind, (n, clip, vlm) in sorted(hits.items())}
