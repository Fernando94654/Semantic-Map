"""Calibration and deployment of a frozen cascade configuration."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import requests

from adapters.llm import OllamaLLM
from core.allocation import gain_by_kind
from core.config import SemanticMapConfig
from core.graph import SemanticGraph
from core.serialize import snapshot_to_dict
from eval.m4_data import DATA, digest, file_digest, valid_ids, workload

PARSER = "qwen3:8b"
VERIFIER = "qwen2.5vl:7b"
CLIP_MODEL = "ViT-B/32"
CLIP_WEIGHTS = Path.home() / ".cache" / "clip" / "ViT-B-32.pt"
BASE_URL = "http://localhost:11434"
MODEL_OPTIONS = {
    "parser": {"context": 8192, "max_output": 384},
    "full": {"context": 16384, "max_output": 384},
    "verifier": {"context": 8192, "max_output": 64},
}
SAMPLING = {"temperature": 0.0, "seed": 0}


def model_info(base_url: str, tags: list[str]) -> dict:
    response = requests.get(f"{base_url}/api/tags", timeout=10)
    response.raise_for_status()
    models = {model["name"]: model for model in response.json()["models"]}
    missing = set(tags) - models.keys()
    if missing:
        raise RuntimeError(f"pull the required Ollama models: {', '.join(sorted(missing))}")
    return {tag: {"digest": models[tag]["digest"], "details": models[tag]["details"]} for tag in sorted(set(tags))}


def make_client(tag: str, role: str, base_url: str) -> OllamaLLM:
    return OllamaLLM(tag, base_url=base_url, **SAMPLING, **MODEL_OPTIONS[role])


def require_images(snapshot) -> None:
    for obj in snapshot.objects.values():
        if (not obj.crop or obj.embedding is None or obj.embedding.shape != (512,)
                or not np.isfinite(obj.embedding).all()):
            raise ValueError(f"{obj.id} needs a crop and a finite 512-dimensional CLIP image embedding")


def workload_fingerprint(snapshot, sources: dict[str, str]) -> str:
    canonical = {oid: replace(snapshot.objects[oid], embedding=None) for oid in sorted(snapshot.objects)}
    data = snapshot_to_dict(replace(snapshot, objects=canonical))
    return digest({"snapshot": data, "sources": sources})


def image_fingerprints(snapshot) -> dict:
    require_images(snapshot)
    return {
        "embeddings": file_digest(DATA / "embeddings.npz"),
        "crops": {obj.id: file_digest(Path(obj.crop)) for obj in snapshot.objects.values()},
    }


def tune(rows: list[dict]) -> int:
    """Largest threshold attaining the best calibration accuracy."""
    largest = max((row["size"] for row in rows), default=1)
    return max(range(1, max(1, largest) + 1), key=lambda cutoff: (
        sum(row["clip_right"] if row["size"] <= cutoff else row["vlm_right"] for row in rows), cutoff,
    ))


def fit(graph: SemanticGraph, queries: list[dict], sources: dict[str, str]) -> list[dict]:
    truth = {query["text"]: valid_ids(query, sources) for query in queries}
    graph.calibrate(list(truth.items()))
    rows = []
    for query in queries:
        text = query["text"]
        parsed = graph.parse(text)
        kept = graph.candidates(parsed) if parsed.target else []
        shown = kept[:graph.config.max_candidates]
        chosen = graph.verify(text, shown) if len(shown) > 1 else None
        rows.append({
            "group": query["group"], "lang": query["lang"], "kind": parsed.kind, "size": len(kept),
            "clip_right": bool(kept and kept[0].obj.id in truth[text]),
            "vlm_right": bool(chosen and chosen.obj.id in truth[text]),
        })
    graph.config.escalate_above = tune(rows)
    if graph.config.mondrian:
        graph.config.vlm_gain = gain_by_kind(row for row in rows if row["size"] > graph.config.escalate_above)
    return rows


def config_dict(config: SemanticMapConfig) -> dict:
    data = asdict(config)
    if data["conformal_cutoff"] == math.inf:
        data["conformal_cutoff"] = "inf"
    data["conformal_cutoffs"] = {
        kind: "inf" if value == math.inf else value for kind, value in config.conformal_cutoffs.items()
    }
    return data


def profile_config(profile: dict) -> SemanticMapConfig:
    data = dict(profile["config"])
    if data["conformal_cutoff"] == "inf":
        data["conformal_cutoff"] = math.inf
    data["conformal_cutoffs"] = {
        kind: float(value) for kind, value in data["conformal_cutoffs"].items()
    }
    return SemanticMapConfig.from_dict(data)


def build_encoder(device: str):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from adapters.clip_encoder import ClipEncoder

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return ClipEncoder(CLIP_MODEL, device=device)


def load_profile_graph(path: Path, base_url: str) -> SemanticGraph:
    profile = json.loads(path.read_text())
    snapshot, sources = workload(profile["size"])
    originals = {oid: obj for oid, obj in snapshot.objects.items() if oid == sources[oid]}
    original_snapshot = replace(snapshot, objects=originals)
    if (workload_fingerprint(snapshot, sources) != profile["workload"]
            or image_fingerprints(original_snapshot) != profile["images"]
            or file_digest(CLIP_WEIGHTS) != profile["clip_weights"]):
        raise ValueError("profile does not match the map, CLIP weights, or image inputs")
    parser, verifier = profile["parser"], profile["verifier"]
    if model_info(base_url, [parser, verifier]) != profile["models"]:
        raise ValueError("profile does not match the server model digests")
    return SemanticGraph.from_snapshot(
        snapshot, config=profile_config(profile), encoder=build_encoder(profile["clip_device"]),
        llm=make_client(parser, "parser", base_url), vlm=make_client(verifier, "verifier", base_url),
    )
