"""SemanticGraph: all the logic, with no ROS and no I/O.

Two ways in: `from_snapshot` loads a graph that was already built, `load_layout`
plus `observe` builds it online. Not thread-safe on purpose — the ROS adapter
serializes access with a single mutually-exclusive callback group.
"""

from __future__ import annotations

import math
from dataclasses import astuple, dataclass
from typing import Any, Optional

import numpy as np

from core import allocation, conformal
from core.config import SemanticMapConfig
from core.serialize import rooms_from_layout
from core.types import (
    Answer,
    Discrepancy,
    Observation,
    ObjectInstance,
    ObjectMatch,
    ParsedQuery,
    PointLocation,
    QueryDecision,
    Room,
    Snapshot,
    StaleSurface,
    Surface,
    SurfaceType,
)
from ports import LLM, VLM, ClipEncoder, Clock

PARSE_PROMPT = """Split a household robot command into the object it asks for and where to look.
Every value must be in English: translate the command first if it is in another language.
- target: the object wanted, with its attributes. Empty if it is only described by its location. If the command describes a need or a use instead of naming an object, write the concrete object that best fits it.
- anchor: the object or piece of furniture it is located relative to. Never a room. Empty if none.
- relation: "on" or "next_to" when there is an anchor, otherwise empty.
- room: one of {rooms} when the command names a room, otherwise empty.
- exclude: what the object must not be, each as the target plus the excluded attribute. Empty list if nothing is excluded.

"bring me the red drink in the kitchen" -> target "red drink", anchor "", relation "", room "kitchen", exclude []
"lo que está al lado de la cama" -> target "", anchor "bed", relation "next_to", room "", exclude []
"dame la taza que está sobre la mesa de la sala" -> target "cup", anchor "table", relation "on", room "living_room", exclude []
"tráeme una lata que no sea roja" -> target "can", anchor "", relation "", room "", exclude ["red can"]
"algo para cuando llueve" -> target "umbrella", anchor "", relation "", room "", exclude []

Command: {text}"""

PARSE_SCHEMA = {
    "type": "object",
    "properties": {
        "target": {"type": "string"},
        "anchor": {"type": "string"},
        "relation": {"type": "string", "enum": ["", "on", "next_to"]},
        "room": {"type": "string"},
        "exclude": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["target", "anchor", "relation", "room", "exclude"],
}

VERIFY_PROMPT = """The image is a grid of {n} photos, each with its number in a yellow box at its top-left corner.
A person tells a robot: "{text}".
Answer the number of the photo that best matches the object the person wants, or "" if none could match."""


@dataclass
class _Plan:
    parsed: ParsedQuery
    anchor: str
    ranked: list[ObjectMatch]
    kept: list[ObjectMatch]
    final: Optional[Answer] = None


class SemanticGraph:
    """A three-layer map of the house: rooms, furniture, and the objects on them."""

    def __init__(
        self,
        config: Optional[SemanticMapConfig] = None,
        encoder: Optional[ClipEncoder] = None,
        llm: Optional[LLM] = None,
        clock: Optional[Clock] = None,
        vlm: Optional[VLM] = None,
    ) -> None:
        self.config = config or SemanticMapConfig()
        self.encoder = encoder
        self.llm = llm
        self.clock = clock
        self.vlm = vlm

        self.rooms: dict[str, Room] = {}
        self.objects: dict[str, ObjectInstance] = {}
        self.map_name: str = ""
        self.t_capture: float = 0.0
        self._text_vectors: dict[str, Any] = {}
        # Same command, same parse: clear it to measure LLM variability.
        self.parse_cache: dict[str, ParsedQuery] = {}

    # --- construction ---

    @classmethod
    def from_snapshot(cls, snapshot: Snapshot, **adapters: Any) -> "SemanticGraph":
        """Load a captured graph, embedding whatever the snapshot left empty."""
        graph = cls(**adapters)
        if graph.encoder and snapshot.embedding_dim not in (0, graph.encoder.dim):
            raise ValueError(
                f"snapshot embeddings are {snapshot.embedding_dim}-d, "
                f"the encoder is {graph.encoder.dim}-d"
            )
        graph.rooms, graph.objects = snapshot.rooms, snapshot.objects
        graph.map_name, graph.t_capture = snapshot.map_name, snapshot.t_capture
        graph._embed_missing()
        return graph

    def snapshot(self) -> Snapshot:
        """The graph as it stands now, captured at the clock's time. Shares state, no copy."""
        dims = {len(o.embedding) for o in self.objects.values() if o.embedding is not None}
        if self.encoder is not None:
            dims.add(self.encoder.dim)
        if len(dims) > 1:
            raise ValueError(f"objects carry embeddings of mixed sizes {sorted(dims)}")
        return Snapshot(
            rooms=self.rooms,
            objects=self.objects,
            t_capture=self._now(),
            map_name=self.map_name,
            embedding_dim=dims.pop() if dims else 0,
        )

    def load_layout(self, areas: dict[str, Any], meta: Optional[dict[str, Any]] = None) -> None:
        """Load the fixed layer from a raw areas.json dict."""
        self.rooms = rooms_from_layout(areas, self.config, meta)

    # --- online input ---

    def observe(self, obs: Observation) -> Optional[str]:
        """Fuse one detection. Returns the instance id, or None if gated out."""
        if obs.confidence < self.config.confidence_min:
            return None
        obj = next((o for o in self.objects.values() if self._same(o, obs)), None)
        if obj is None:
            obj = ObjectInstance(
                id=f"obj_{len(self.objects) + 1:03d}",
                label=obs.label,
                position=obs.position,
                first_seen=obs.stamp,
                observation_count=0,
            )
            self.objects[obj.id] = obj
        where = self.area_for_point(*astuple(obs.position))
        obj.position, obj.area, obj.sublocation = obs.position, where.area, where.sublocation
        obj.category = obs.category or obj.category
        obj.confidence, obj.last_seen = obs.confidence, obs.stamp
        obj.embedding = obs.embedding if obs.embedding is not None else self._embed(obs.label)
        obj.observation_count += 1
        return obj.id

    def mark_scanned(self, area: str, sublocation: str) -> None:
        """Record that the robot just looked at this surface from close enough."""
        self.rooms[area].surfaces[sublocation].last_scanned = self._now()

    # --- geometry ---

    def area_for_point(self, x: float, y: float, z: float = 0.0) -> PointLocation:
        """Resolve a point to a room and its nearest surface.

        Returns an empty area when the point falls outside every polygon:
        admitting it is unknown beats naming the wrong room.
        """
        room = next((r for r in self.rooms.values() if _inside(r.polygon, x, y)), None)
        if room is None:
            return PointLocation()
        where = PointLocation(area=room.name, in_house=True)
        # Something lying on the floor belongs to a floor surface, never to furniture.
        on_floor = z < self.config.height_by_type[SurfaceType.FLOOR.value]
        for surface in room.surfaces.values():
            distance = math.hypot(surface.pose.x - x, surface.pose.y - y)
            if (
                distance < min(where.distance_m, self.config.max_sublocation_distance_m)
                and (surface.type is SurfaceType.FLOOR) == on_floor
            ):
                where.sublocation, where.distance_m = surface.name, distance
        return where

    # --- queries ---

    def objects_at(self, area: str, sublocation: str = "") -> list[ObjectInstance]:
        return [
            o
            for o in self.objects.values()
            if o.area == area and sublocation in ("", o.sublocation)
        ]

    def misplaced(self) -> list[Discrepancy]:
        """Objects whose category does not match the surface they were found on."""
        found = []
        for o in self.objects.values():
            expected = self.config.category_to_furniture.get(o.category)
            if expected and [o.area, o.sublocation] != expected:
                found.append(Discrepancy(o.id, o.label, o.area, o.sublocation, *expected))
        return found

    def stale(self, older_than_s: Optional[float] = None) -> list[StaleSurface]:
        """Surfaces not looked at recently, oldest first; never seen comes first."""
        limit = self.config.stale_after_s if older_than_s is None else older_than_s
        now = self._now()
        ages = [
            StaleSurface(
                s.area, s.name, s.last_scanned,
                math.inf if s.last_scanned is None else now - s.last_scanned,
            )
            for s in self._surfaces()
        ]
        return sorted((s for s in ages if s.age_s > limit), key=lambda s: -s.age_s)

    def find(self, query: str, k: Optional[int] = None) -> list[ObjectMatch]:
        """Retrieve objects by free text; without an encoder, by exact label or category."""
        ranked = self._rank_objects(query, list(self.objects.values()))
        return [ObjectMatch(o, score) for o, score in ranked[: k or self.config.top_k]]

    # --- commands: parse is the slow LLM call, select is pure ---

    def parse(self, text: str) -> ParsedQuery:
        """Split a command into target, anchor, relation, room and exclusions."""
        if self.llm is None:
            return ParsedQuery(target=text)
        if text in self.parse_cache:
            return self.parse_cache[text]
        rooms = sorted(r.name for r in self.rooms.values() if r.polygon)
        answer = self.llm.complete_json(PARSE_PROMPT.format(rooms=rooms, text=text), PARSE_SCHEMA)
        parsed = ParsedQuery(
            **{k: answer.get(k, "") for k in PARSE_SCHEMA["properties"] if k != "exclude"},
            exclude=[e.strip() for e in answer.get("exclude", []) if e.strip()],
        )
        if parsed.room not in rooms:
            parsed.room = ""
        self.parse_cache[text] = parsed
        return parsed

    def select(
        self, parsed: ParsedQuery, k: Optional[int] = None, gated: bool = True
    ) -> list[ObjectMatch]:
        """Resolve a parsed command to objects.

        Room and relation are settled by geometry. The anchor is matched by
        name; the target by appearance and name together. Objects that match
        an exclusion are dropped before ranking. Ungated, no target match is
        dropped for a low image similarity.
        """
        return self._select(parsed, k, gated)[0]

    def _select(
        self, parsed: ParsedQuery, k: Optional[int], gated: bool
    ) -> tuple[list[ObjectMatch], str]:
        excluded = self._excluded(parsed)
        anchor_id = ""
        objects = [
            o for o in self.objects.values()
            if parsed.room in ("", o.area) and o.id not in excluded
        ]
        if parsed.anchor:
            surfaces = [s for s in self._surfaces() if parsed.room in ("", s.area)]
            anchors = self._rank(parsed.anchor, surfaces + objects)
            if not anchors:
                return [], ""
            anchor = anchors[0][0]
            anchor_id = _node_id(anchor)
            objects = [
                o for o in objects if o is not anchor and self._related(o, anchor, parsed.relation)
            ]
        if not parsed.target:
            return [ObjectMatch(o, 1.0) for o in sorted(objects, key=lambda obj: obj.id)], anchor_id
        ranked = self._rank_objects(parsed.target, objects, gated)
        return [ObjectMatch(o, score) for o, score in ranked[: k or self.config.top_k]], anchor_id

    def resolve(self, text: str) -> list[ObjectMatch]:
        return self.select(self.parse(text))

    # --- cascade: CLIP narrows to a calibrated set, the VLM only breaks ties ---

    def answer(self, text: str) -> Answer:
        """Resolve a command to one object, candidates to ask about, or nothing."""
        return self.answer_batch([text])[0]

    def answer_batch(
        self, texts: list[str], budget: Optional[int] = None, *,
        budget_share: Optional[float] = None, trace: Optional[list[QueryDecision]] = None,
    ) -> list[Answer]:
        """Resolve several commands that share one VLM budget.

        Every command is parsed and narrowed to its calibrated set first. Those
        whose set is too large to trust, and whose kind the VLM helps, are the
        escalation candidates. With no budget all of them go to the VLM. With a
        budget, measured in grid cells (core.allocation.grid_tiles), an exact
        0/1 knapsack picks the ones with the largest expected gain that fit; the
        rest are answered by CLIP's top match. A budget share instead caps the
        batch at that fraction of eligible grid cells, rounded down. An optional
        trace records the actual decisions before any verifier is called.
        """
        plans = [self._plan(text) for text in texts]
        cells, chosen = self._schedule(plans, budget, budget_share)
        if trace is not None:
            trace.extend(self._decisions(plans, cells, chosen))
        answers = []
        for i, (text, plan) in enumerate(zip(texts, plans)):
            if plan.final is not None:
                answers.append(plan.final)
            elif i not in chosen:
                answers.append(Answer("found", plan.kept[:1]))
            else:
                picked = self.verify(text, plan.kept[: self.config.max_candidates])
                answers.append(Answer("found", [picked], True) if picked else Answer("ask", plan.kept, True))
        return answers

    def explain_batch(
        self, texts: list[str], budget: Optional[int] = None, *, budget_share: Optional[float] = None
    ) -> list[QueryDecision]:
        """Run the production planner and scheduler without calling the verifier."""
        plans = [self._plan(text) for text in texts]
        return self._decisions(plans, *self._schedule(plans, budget, budget_share))

    def allocate(self, texts: list[str], budget: Optional[int] = None) -> list[int]:
        """Indices of the commands that would get the VLM under the budget. Calls no VLM."""
        return sorted(self._schedule([self._plan(text) for text in texts], budget)[1])

    def escalation_cost(self, text: str) -> int:
        """Grid cells the VLM would receive for this command, 0 when it is not escalated."""
        return self._eligible_cells(self._plan(text))

    def candidates(self, parsed: ParsedQuery) -> list[ObjectMatch]:
        """The conformal set: ranked matches the calibrated cutoff keeps, or the top one.

        Ungated, so the cutoff alone decides and every right object has a finite
        score. With Mondrian calibration the cutoff is the one of the command's kind.
        """
        ranked = self.select(parsed, len(self.objects), gated=False)
        return self._keep(ranked, parsed.kind)

    def _keep(self, ranked: list[ObjectMatch], kind: str) -> list[ObjectMatch]:
        cutoff = self._cutoff(kind)
        if cutoff is None:
            return ranked[:1]
        return [m for m, value in zip(ranked, self._conformity(ranked)) if value <= cutoff]

    def verify(self, text: str, kept: list[ObjectMatch]) -> Optional[ObjectMatch]:
        """Ask the VLM which crop the command means; None when it picks none."""
        numbers = [str(i) for i in range(1, len(kept) + 1)]
        schema = {
            "type": "object",
            "properties": {"image": {"type": "string", "enum": numbers + [""]}},
            "required": ["image"],
        }
        prompt = VERIFY_PROMPT.format(n=len(kept), text=text)
        chosen = self.vlm.complete_json(prompt, schema, [m.obj.crop for m in kept]).get("image")
        return kept[int(chosen) - 1] if chosen in numbers else None

    def calibrate(self, commands: list[tuple[str, set[str]]]) -> float:
        """Fit the candidate-set cutoff on commands paired with the ids of their right objects.

        Always fits the pooled cutoff. With `mondrian`, also one cutoff per
        command kind that has at least `min_kind_calibration` commands; smaller
        kinds fall back to the pooled one. Returns the pooled cutoff.
        """
        by_kind: dict[str, list[float]] = {}
        nonconformity = []
        for text, right in commands:
            parsed = self.parse(text)
            ranked = self.select(parsed, len(self.objects), gated=False)
            values = [v for m, v in zip(ranked, self._conformity(ranked)) if m.obj.id in right]
            value = min(values, default=math.inf)
            nonconformity.append(value)
            by_kind.setdefault(parsed.kind, []).append(value)
        self.config.conformal_cutoff = conformal.quantile(nonconformity, self.config.alpha)
        self.config.conformal_cutoffs = {
            kind: conformal.quantile(values, self.config.alpha)
            for kind, values in sorted(by_kind.items())
            if self.config.mondrian and len(values) >= self.config.min_kind_calibration
        }
        return self.config.conformal_cutoff

    # --- internals ---

    def _plan(self, text: str) -> _Plan:
        """Parse and narrow one command; the Answer is set when no VLM decision is left."""
        parsed = self.parse(text)
        ranked, anchor = self._select(parsed, len(self.objects), gated=False)
        if not parsed.target:
            return _Plan(parsed, anchor, ranked, ranked, Answer("list", ranked))
        kept = self._keep(ranked, parsed.kind)
        return _Plan(parsed, anchor, ranked, kept, None if kept else Answer("not_found"))

    def _eligible_cells(self, plan: _Plan) -> int:
        if plan.final is None and self._escalates(plan.parsed, plan.kept):
            return self._cost(plan.kept)
        return 0

    def _schedule(
        self, plans: list[_Plan], budget: Optional[int], budget_share: Optional[float] = None
    ) -> tuple[list[int], set[int]]:
        cells = [self._eligible_cells(plan) for plan in plans]
        waiting = [i for i, cost in enumerate(cells) if cost]
        if budget_share is not None:
            if budget is not None or not 0 <= budget_share <= 1:
                raise ValueError("use either an absolute budget or a budget share in [0, 1]")
            budget = math.floor(budget_share * sum(cells))
        if budget is None:
            return cells, set(waiting)
        budget = min(budget, sum(cells))
        gains = [self._gain(plans[i].parsed) for i in waiting]
        costs = [cells[i] for i in waiting]
        return cells, {waiting[j] for j in allocation.knapsack(gains, costs, budget)}

    def _decisions(self, plans: list[_Plan], cells: list[int], chosen: set[int]) -> list[QueryDecision]:
        return [
            QueryDecision(
                anchor=plan.anchor,
                ranked=tuple(match.obj.id for match in plan.ranked),
                candidates=tuple(match.obj.id for match in plan.kept),
                crops=tuple(match.obj.id for match in plan.kept[:self.config.max_candidates]) if i in chosen else (),
                eligible_cells=cells[i],
                escalated=i in chosen,
            )
            for i, plan in enumerate(plans)
        ]

    def _escalates(self, parsed: ParsedQuery, kept: list[ObjectMatch]) -> bool:
        """A set too large to trust, a VLM to ask, and a kind the VLM helps."""
        if self.vlm is None or len(kept) <= self.config.escalate_above:
            return False
        return self._gain(parsed) > 0

    def _gain(self, parsed: ParsedQuery) -> float:
        """Expected accuracy gain of escalating; 1 when no gains were fitted (M1 behavior)."""
        return self.config.vlm_gain.get(parsed.kind, 1.0) if self.config.vlm_gain else 1.0

    def _cost(self, kept: list[ObjectMatch]) -> int:
        shown = min(len(kept), self.config.max_candidates)
        return allocation.grid_tiles(shown, self.config.grid_columns)

    def _cutoff(self, kind: str) -> Optional[float]:
        if self.config.mondrian and kind in self.config.conformal_cutoffs:
            return self.config.conformal_cutoffs[kind]
        return self.config.conformal_cutoff

    def _now(self) -> float:
        return self.clock.now() if self.clock is not None else self.t_capture

    def _surfaces(self) -> list[Surface]:
        return [s for room in self.rooms.values() for s in room.surfaces.values()]

    def _embed(self, name: str):
        """CLIP text vector of a name or query, computed once."""
        if self.encoder is None:
            return None
        if name not in self._text_vectors:
            caption = self.config.query_template.format(name.replace("_", " "))
            self._text_vectors[name] = self.encoder.encode_text(caption)
        return self._text_vectors[name]

    def _embed_missing(self) -> None:
        """Objects that arrive without an embedding get one from their label."""
        for obj in self.objects.values():
            if obj.embedding is None:
                obj.embedding = self._embed(obj.label)

    def _rank(self, text: str, nodes: list) -> list[tuple[Any, float]]:
        """Score surfaces or objects against a text by name, best first."""
        if self.encoder is None:
            wanted = text.lower().replace(" ", "_")
            matches = [
                (n, 1.0) for n in nodes if wanted in (_name(n), getattr(n, "category", None))
            ]
            return sorted(matches, key=lambda pair: _node_id(pair[0]))
        query = self._embed(text)
        scored = [(n, float(self._embed(_name(n)) @ query)) for n in nodes]
        scored = [pair for pair in scored if pair[1] >= self.config.sim_min]
        return sorted(scored, key=lambda pair: (-pair[1], _node_id(pair[0])))

    def _fused(self, text: str) -> tuple[list[ObjectInstance], np.ndarray, np.ndarray]:
        """Every object, its image similarity to the text, and its fused score.

        Image and name similarities live on different scales, so each is
        z-scored over every object in the graph before they are mixed. The
        name similarity is the better of the label and the category, so a
        broad word ("food") reaches the objects of that category.
        """
        query = self._embed(text)
        everything = sorted(self.objects.values(), key=lambda obj: obj.id)
        image = np.array([o.embedding @ query for o in everything])
        name = np.array([self._name_similarity(o, query) for o in everything])
        weight = self.config.name_weight
        return everything, image, (1 - weight) * _z(image) + weight * _z(name)

    def _name_similarity(self, obj: ObjectInstance, query: np.ndarray) -> float:
        """Text similarity of the query to the object's label or, if closer, its category."""
        names = [obj.label] + ([obj.category] if obj.category else [])
        return max(float(self._embed(n) @ query) for n in names)

    def _excluded(self, parsed: ParsedQuery) -> set[str]:
        """Ids of the objects that match something the command excludes.

        Contrastive test: the exclusion repeats the target with the excluded
        attribute ("can" against "red can"). An object is excluded when it
        stands out more for the excluded description than for the target,
        both as z-scores over the whole graph, so a red can rises when "red"
        is added and a blue can falls. Ties, as in a graph too small for
        z-scores to separate anything, go to the raw image similarity. With no
        target, an exclusion drops every object it matches on appearance.
        Without an encoder, it drops objects whose label or category is the
        excluded text.
        """
        if not parsed.exclude:
            return set()
        if self.encoder is None:
            return {n.id for text in parsed.exclude for n, _ in self._rank(text, list(self.objects.values()))}
        excluded: set[str] = set()
        if parsed.target:
            everything, target_image, target = self._fused(parsed.target)
        for text in parsed.exclude:
            everything, image, score = self._fused(text)
            if parsed.target:
                hit = (score > target) | ((score == target) & (image > target_image))
            else:
                hit = image >= self.config.sim_min
            excluded |= {o.id for o, h in zip(everything, hit) if h}
        return excluded

    def _rank_objects(
        self, text: str, objects: list, gated: bool = True
    ) -> list[tuple[Any, float]]:
        """Score objects by appearance and name together, best first.

        Only the image similarity decides whether an object is a match at
        all, when gated.
        """
        if self.encoder is None:
            return self._rank(text, objects)
        everything, image, fused = self._fused(text)
        wanted = {o.id for o in objects}
        scored = [
            (o, float(score))
            for o, similarity, score in zip(everything, image, fused)
            if o.id in wanted and (not gated or similarity >= self.config.sim_min)
        ]
        return sorted(scored, key=lambda pair: (-pair[1], pair[0].id))

    def _conformity(self, ranked: list[ObjectMatch]) -> np.ndarray:
        """Per-candidate value; the set keeps candidates at or below the cutoff."""
        scores = np.array([m.score for m in ranked])
        if self.config.set_method == "aps" and len(scores):
            return conformal.mass_before(scores, self.config.aps_temperature)
        return -scores

    def _related(self, obj: ObjectInstance, anchor: Any, relation: str) -> bool:
        """True when the object is on the anchor surface or, unless "on", near the anchor."""
        if isinstance(anchor, Surface):
            if (obj.area, obj.sublocation) == (anchor.area, anchor.name):
                return True
            if relation == "on":
                return False
            x, y = anchor.pose.x, anchor.pose.y
        else:
            x, y = anchor.position.x, anchor.position.y
        return math.hypot(obj.position.x - x, obj.position.y - y) <= self.config.near_m

    def _same(self, obj: ObjectInstance, obs: Observation) -> bool:
        """True when a detection is another view of an instance already in the graph."""
        if math.dist(astuple(obj.position), astuple(obs.position)) > self.config.merge_dist_m:
            return False
        if obj.embedding is None or obs.embedding is None:
            return obj.label == obs.label
        return float(obj.embedding @ obs.embedding) >= self.config.merge_sim_min


def _z(values: np.ndarray) -> np.ndarray:
    """Standard scores; a flat signal contributes nothing."""
    return (values - values.mean()) / (values.std() or 1.0)


def _name(node: Any) -> str:
    """Objects have a label, surfaces a name."""
    return node.label if isinstance(node, ObjectInstance) else node.name


def _node_id(node: Surface | ObjectInstance) -> str:
    return f"{node.area}/{node.name}" if isinstance(node, Surface) else node.id


def _inside(polygon: list[tuple[float, float]], x: float, y: float) -> bool:
    """Ray casting point-in-polygon."""
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside
