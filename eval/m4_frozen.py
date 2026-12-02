"""Replay real CLIP planner decisions with reference parses and no Ollama."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path
from statistics import median

from core.config import SemanticMapConfig
from core.graph import SemanticGraph
from core.types import ParsedQuery
from eval.m4 import by_batch, cpu_name, replay_decisions, save
from eval.m4_data import QUERIES_PATH, REFERENCES_PATH, SIZES, file_digest, references, valid_ids, workload
from eval.m4_profile import CLIP_MODEL, CLIP_WEIGHTS, build_encoder, config_dict, workload_fingerprint
from scripts.embed_images import embed_images


class NoInference:
    def complete_json(self, *_args, **_kwargs):
        raise AssertionError("the frozen CLIP experiment must make no Ollama calls")


def fixed_parse(query: dict, snapshot) -> ParsedQuery:
    ref = query["reference"]
    anchor = ref.get("anchor", "")
    if "/" in anchor:
        anchor = anchor.split("/", 1)[1]
    elif anchor:
        anchor = snapshot.objects[anchor].label
    return ParsedQuery(target=ref["target"][0], room=ref.get("room", ""), anchor=anchor,
                       relation=ref.get("relation", ""), exclude=ref.get("exclude", []))


def experiment() -> dict:
    import torch

    torch.set_num_threads(4)
    encoder = build_encoder("cpu")
    images = embed_images(encoder)
    queries = references(workload(SIZES[0], with_embeddings=False)[0])
    calibration = [q for q in queries if q["split"] == "calibration"]
    test = [q for q in queries if q["split"] == "test"]
    data = {
        "host_cpu": cpu_name(), "os": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "threads": torch.get_num_threads(), "clip": CLIP_MODEL,
        "weights_sha256": file_digest(CLIP_WEIGHTS),
        "input_sha256": {path.name: file_digest(path) for path in (QUERIES_PATH, REFERENCES_PATH)},
        "calibration_queries": len(calibration), "test_queries": len(test), "records": [],
        "input_tokens": 0, "output_tokens": 0,
    }
    for size in SIZES:
        snapshot, sources = workload(size, with_embeddings=False)
        for oid, source in sources.items():
            snapshot.objects[oid].embedding = images[source]
        config = SemanticMapConfig(mondrian=True)
        model_guard = NoInference()
        graph = SemanticGraph.from_snapshot(snapshot, config=config, encoder=encoder, llm=model_guard, vlm=model_guard)
        graph.parse_cache = {q["text"]: fixed_parse(q, snapshot) for q in queries}
        graph.calibrate([(q["text"], valid_ids(q, sources)) for q in calibration])
        batches = by_batch([q["text"] for q in test])
        result = replay_decisions(graph, snapshot, batches)
        data["records"].append({
            "size": size, "workload": workload_fingerprint(snapshot, sources), "config": config_dict(config), **result,
        })
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/m4-offline"))
    args = parser.parse_args()
    data = experiment()
    save(args.output / "frozen.json", data)
    lines = [
        "# M4 frozen CLIP planner replay", "",
        f"Ran five fresh planning passes on {data['host_cpu']}, {data['os']}, Python {data['python']} and "
        f"Torch {data['torch']}. CLIP {data['clip']} ran on CPU with {data['threads']} Torch threads. "
        f"The test used {data['test_queries']} fixed reference parses at each size.", "",
        "| Objects | Anchor | Ranking | Candidate set | Crop order | Schedule | Classical | Replay median s |",
        "| ---: | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    for row in data["records"]:
        values = " | ".join("Identical" if same else "Varied" for same in row["same"].values())
        seconds = median(run["seconds"] for run in row["runs"])
        lines.append(f"| {row['size']} | {values} | {seconds:.3f} |")
    lines.extend([
        "", "The replay used real image and text embeddings and the production 50% budget planner. "
        "Reference parses and cached text vectors were held fixed. Cutoffs were fitted on the calibration split, "
        "with unit gains for this experiment because no verifier was called. No language-model token "
        "usage or response variability is inferred from these measurements.", "", "[Raw decision hashes](frozen.json)", "",
    ])
    (args.output / "frozen.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
