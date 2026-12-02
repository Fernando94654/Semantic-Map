"""Classical retrieval baseline: lexical ranking plus exact 2D KD-tree search."""

from __future__ import annotations

import math

from scipy.spatial import cKDTree

from core.types import ObjectInstance, ParsedQuery, Snapshot, Surface
from eval.m4_data import normalize


def _xy(node: ObjectInstance | Surface) -> tuple[float, float]:
    point = node.position if isinstance(node, ObjectInstance) else node.pose
    return point.x, point.y


def _lexical(query: str, phrase: str) -> tuple[bool, float]:
    words, fields = set(query.split()), set(phrase.split())
    return query == phrase, 2 * len(words & fields) / (len(words) + len(fields))


class ClassicalSearch:
    def __init__(self, snapshot: Snapshot, near_m: float) -> None:
        self.objects = sorted(snapshot.objects.values(), key=lambda obj: obj.id)
        self.tree = cKDTree([_xy(obj) for obj in self.objects]) if self.objects else None
        self.near_m = near_m
        self.surfaces = {f"{s.area}/{s.name}": s for room in snapshot.rooms.values() for s in room.surfaces.values()}
        self.fields = {
            obj.id: tuple(filter(None, (normalize(obj.label), normalize(obj.category or ""))))
            for obj in self.objects
        }
        self.fields.update({key: (normalize(s.name),) for key, s in self.surfaces.items()})

    def near(self, point: tuple[float, float]) -> set[str]:
        if self.tree is None:
            return set()
        # Leave room for roundoff in squared distances, then run the same inclusive test as the scan.
        indices = self.tree.query_ball_point(point, self.near_m + 4 * math.ulp(self.near_m))
        x, y = point
        found = set()
        for i in indices:
            obj = self.objects[i]
            if math.hypot(obj.position.x - x, obj.position.y - y) <= self.near_m:
                found.add(obj.id)
        return found

    def _rank(self, text: str, keys) -> list[str]:
        query = normalize(text)
        if not query:
            return []
        scored = [(oid, max((_lexical(query, f) for f in self.fields[oid]), default=(False, 0.0))) for oid in keys]
        return [oid for oid, (_, overlap) in sorted(scored, key=lambda row: (-row[1][0], -row[1][1], row[0]))
                if overlap]

    def select(self, parsed: ParsedQuery) -> tuple[str, list[str]]:
        excluded = [set(normalize(text).split()) for text in parsed.exclude if normalize(text)]
        eligible = {
            obj.id: obj for obj in self.objects if parsed.room in ("", obj.area)
            and not any(tokens <= set(field.split()) for tokens in excluded for field in self.fields[obj.id])
        }
        anchor_id = ""
        if parsed.anchor:
            surfaces = [key for key, s in self.surfaces.items() if parsed.room in ("", s.area)]
            anchors = self._rank(parsed.anchor, [*surfaces, *eligible])
            if not anchors:
                return "", []
            anchor_id = anchors[0]
            anchor = self.surfaces.get(anchor_id) or eligible[anchor_id]
            on_surface = {
                oid for oid, obj in eligible.items() if f"{obj.area}/{obj.sublocation}" == anchor_id
            }
            nearby = set() if isinstance(anchor, Surface) and parsed.relation == "on" else self.near(_xy(anchor))
            related = on_surface | nearby
            eligible = {oid: obj for oid, obj in eligible.items() if oid != anchor_id and oid in related}
        return anchor_id, self._rank(parsed.target, eligible) if parsed.target else sorted(eligible)
