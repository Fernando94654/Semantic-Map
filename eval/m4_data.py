"""Fixed RoboCup queries and nested photo-backed inventory workloads."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
from dataclasses import replace
from pathlib import Path

from adapters.files import load_snapshot
from core.config import SemanticMapConfig
from core.types import ParsedQuery, Point, Pose, Room, Snapshot, Surface, SurfaceType

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MOCK_SNAPSHOT = DATA / "mock_snapshot.json"
QUERIES_PATH = DATA / "queries.json"
REFERENCES_PATH = DATA / "m4_references.json"
SIZES = (60, 180, 360)
SEED = 2026


def digest(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", folded.encode("ascii", "ignore").decode()))


def workload(size: int, path: Path = MOCK_SNAPSHOT, *, with_embeddings: bool = True) -> tuple[Snapshot, dict[str, str]]:
    """Expand the base snapshot with a nested prefix of the same stockroom inventory."""
    base = load_snapshot(path, SemanticMapConfig(), with_embeddings=with_embeddings)
    originals = sorted(base.objects)
    if size < len(originals) or size > SIZES[-1]:
        raise ValueError(f"size must be between {len(originals)} and {SIZES[-1]}")
    sources = {oid: oid for oid in originals}
    # Preserve a unique referent for commands like "the can next to the Pepsi".
    anchors = {ref.get("anchor") for ref in json.loads(REFERENCES_PATH.read_text()).values()}
    stock_catalog = [oid for oid in originals if oid not in anchors]
    # The competition layout is bounded above by x=6.1 m. Added shelves start at x=20 m.
    if size > len(originals):
        for section in range(6):
            x = 20.0 + 12 * section
            room = Room(f"stockroom_{section + 1}", [(x, 0), (x + 10, 0), (x + 10, 8), (x, 8)])
            for shelf in range(5):
                name = f"inventory_rack_{shelf + 1}"
                pose = Pose(x + 4.5, 1 + 1.4 * shelf, 1.1, 0, 0, 0, 1)
                room.surfaces[name] = Surface(name, room.name, pose, SurfaceType.SHELF, 1.1)
            base.rooms[room.name] = room
    rng = random.Random(SEED)
    order: list[str] = []
    for index in range(size - len(originals)):
        if index % len(stock_catalog) == 0:
            order = rng.sample(stock_catalog, len(stock_catalog))
        source = base.objects[order[index % len(stock_catalog)]]
        section, slot = divmod(index, 50)
        shelf, lane = divmod(slot, 10)
        x = 20.0 + 12 * section
        oid = f"stock_{index + 1:04d}"
        base.objects[oid] = replace(
            source, id=oid, area=f"stockroom_{section + 1}", sublocation=f"inventory_rack_{shelf + 1}",
            position=Point(x + 1 + 0.78 * lane, 1 + 1.4 * shelf + rng.uniform(-0.1, 0.1), 1.1),
        )
        sources[oid] = source.id
    return base, sources


def references(base: Snapshot) -> list[dict]:
    """Validate the reviewed ID and geometry annotations against the original map."""
    queries = json.loads(QUERIES_PATH.read_text())
    gold = json.loads(REFERENCES_PATH.read_text())
    if {q["group"] for q in queries} != set(gold):
        raise ValueError("references must cover every query group")
    result = []
    for query in queries:
        ref = gold[query["group"]]
        if {base.objects[oid].label for oid in ref["ids"]} != set(query["answers"]):
            raise ValueError(f"label and ID references disagree for {query['group']}")
        for oid in ref["ids"]:
            obj = base.objects[oid]
            anchor = ref.get("anchor", "")
            if ref.get("room", obj.area) != obj.area:
                raise ValueError(f"{oid} is outside the reference room")
            if ref.get("relation") == "on" and f"{obj.area}/{obj.sublocation}" != anchor:
                raise ValueError(f"{oid} is off the reference surface")
            if ref.get("relation") == "next_to":
                point = base.objects[anchor].position
                distance = math.hypot(obj.position.x - point.x, obj.position.y - point.y)
                if oid == anchor or distance > SemanticMapConfig().near_m:
                    raise ValueError(f"{oid} is outside the reference radius")
        result.append({**query, "reference": ref})
    return result


def valid_ids(query: dict, sources: dict[str, str]) -> set[str]:
    ref = query["reference"]
    base_ids = set(ref["ids"])
    if ref.get("room") or ref.get("anchor"):
        return base_ids
    return {oid for oid, source in sources.items() if source in base_ids}


def parser_fields(parsed: ParsedQuery, ref: dict, snapshot: Snapshot) -> dict[str, bool]:
    anchor = ref.get("anchor", "")
    if "/" in anchor:
        anchor = anchor.split("/", 1)[1]
    elif anchor:
        anchor = snapshot.objects[anchor].label
    return {
        "target": normalize(parsed.target) in {normalize(t) for t in ref["target"]},
        "room": normalize(parsed.room) == normalize(ref.get("room", "")),
        "anchor": normalize(parsed.anchor) == normalize(anchor),
        "relation": parsed.relation == ref.get("relation", ""),
        "exclude": {normalize(e) for e in parsed.exclude} == {normalize(e) for e in ref.get("exclude", [])},
    }
