"""Small stand-ins for CLIP, the parser and the VLM, so M3 logic runs with no models."""

from __future__ import annotations

import numpy as np

from core.types import ObjectInstance, Point, Room, Snapshot

# One axis per word the fake encoder understands; every other word is ignored.
WORDS = ("red", "blue", "black", "white", "can", "mug", "fruit", "apple", "banana")


class BagOfWordsEncoder:
    """Text vector = normalized count of known words. Deterministic and tiny."""

    dim = len(WORDS)

    def encode_text(self, text: str) -> np.ndarray:
        tokens = text.lower().replace("_", " ").split()
        vector = np.array([float(w in tokens) for w in WORDS])
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector


class ScriptedParser:
    """Returns a fixed parse per command, like a perfectly deterministic LLM."""

    def __init__(self, parses: dict[str, dict]) -> None:
        self.parses, self.calls = parses, 0

    def complete_json(self, prompt, schema, images=()):
        self.calls += 1
        command = prompt.rsplit("Command: ", 1)[1].strip()
        parse = {"target": "", "anchor": "", "relation": "", "room": "", "exclude": []}
        parse.update(self.parses.get(command, {"target": command}))
        return parse


class CountingVLM:
    """Always picks the photo at a fixed position and counts its calls."""

    def __init__(self, image: str = "1") -> None:
        self.image, self.calls, self.shown = image, 0, []

    def complete_json(self, prompt, schema, images=()):
        self.calls += 1
        self.shown.append(list(images))
        return {"image": self.image}


def toy_snapshot(labels: list[str], room: str = "kitchen") -> Snapshot:
    """One square room with the given objects spread along a line, embedded by label."""
    encoder = BagOfWordsEncoder()
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    objects = {}
    for i, label in enumerate(labels):
        oid = f"obj_{i + 1:03d}"
        objects[oid] = ObjectInstance(
            id=oid, label=label, position=Point(1.0 + 2.0 * i, 5.0, 0.8), area=room,
            embedding=encoder.encode_text(label), crop=f"{label}.jpg",
        )
    return Snapshot(rooms={room: Room(room, square)}, objects=objects, embedding_dim=encoder.dim)