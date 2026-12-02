"""M4 live benchmark. Run with python -m eval.m4 run --output results/m4."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import psutil
import requests

from core.config import SemanticMapConfig
from core.graph import SemanticGraph
from core.types import ParsedQuery
from eval.m4_classical import ClassicalSearch
from eval.m4_data import (
    MOCK_SNAPSHOT, QUERIES_PATH, REFERENCES_PATH, ROOT, SEED, SIZES,
    digest, file_digest, parser_fields, references, valid_ids, workload,
)
from eval.m4_profile import (
    BASE_URL, CLIP_MODEL, CLIP_WEIGHTS, MODEL_OPTIONS, PARSER, SAMPLING, VERIFIER,
    build_encoder, config_dict, fit, image_fingerprints, make_client, model_info, profile_config, workload_fingerprint,
)

METHODS = ("full", "classical", "clip", "pooled", "final", "budget")
SIZE_BATCH = 12
BUDGET_SHARE = 0.5
COMPLETENESS_MIN = 0.80
THRESHOLDS = ROOT / "eval" / "thresholds.json"
REPEATS = 5
FULL_PROMPT = """A household robot knows the objects below. Each object row gives ID, label, category,
room, surface, and x/y position in metres. Furniture rows give room/surface and x/y.
Resolve the command in English or Spanish.
For next-to use an inclusive 1-metre radius. Return a matching object ID or an empty string.

{objects}

Command: {text}"""


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(partial, path)


def read(path: Path):
    return json.loads(path.read_text())


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True, timeout=20).strip()


def memory_gpu(index: str) -> float:
    return float(command("nvidia-smi", "-i", index, "--query-gpu=memory.used", "--format=csv,noheader,nounits"))


class Memory:
    """Sample absolute process-tree RSS and device-wide memory during each worker."""

    def __init__(self, server_pid: int, gpu: str) -> None:
        self.process = psutil.Process()
        self.server = psutil.Process(server_pid)
        self.gpu = gpu
        self.peaks = {"python_mib": 0.0, "ollama_rss_mib": 0.0, "gpu_mib": 0.0}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.error: Exception | None = None

    def sample(self) -> None:
        listener = self.server
        total = listener.memory_info().rss
        for child in listener.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        now = {"python_mib": self.process.memory_info().rss / 2**20,
               "ollama_rss_mib": total / 2**20, "gpu_mib": memory_gpu(self.gpu)}
        for field, value in now.items():
            self.peaks[field] = max(self.peaks[field], value)

    def _loop(self) -> None:
        try:
            while not self.stop.wait(0.2):
                self.sample()
        except Exception as error:
            self.error = error

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        if exc_type is None:
            if self.error:
                raise RuntimeError("memory sampler failed") from self.error
            self.sample()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run", help="calibrate, benchmark and report")
    run.add_argument("--output", type=Path, default=Path("results/m4"))
    run.add_argument("--base-url", default=BASE_URL)
    run.add_argument("--parser", default=PARSER)
    run.add_argument("--verifier", default=VERIFIER)
    run.add_argument("--clip-device", choices=("cuda", "cpu"), default="cuda")
    run.add_argument("--gpu-index", default="0")
    run.add_argument("--ollama-pid", type=int, required=True, help="native server PID or Docker container's host PID")
    run.add_argument("--repeats", type=int, default=REPEATS)
    run.add_argument("--smoke", action="store_true", help="one repeat at 60 objects with a small calibration and test split")
    report = sub.add_parser("report", help="rebuild a report from existing raw records")
    report.add_argument("output", type=Path)
    worker = sub.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("output", type=Path)
    worker.add_argument("size", type=int)
    worker.add_argument("method", choices=(*METHODS, "profile", "frozen", "verifier"))
    worker.add_argument("repeat", type=int)
    return parser.parse_args()


def by_batch(items: list) -> list[list]:
    return [items[i:i + SIZE_BATCH] for i in range(0, len(items), SIZE_BATCH)]


def smoke_queries(queries: list[dict]) -> list[dict]:
    groups = {}
    for query in queries:
        groups.setdefault(query["type"], query["group"])
    return [query for query in queries if query["group"] == groups[query["type"]]]


def full_payload(snapshot) -> tuple[str, dict]:
    objects = sorted(snapshot.objects.values(), key=lambda obj: obj.id)
    lines = [
        f"{o.id}|{o.label}|{o.category or ''}|{o.area}|{o.sublocation}|{o.position.x:.4f},{o.position.y:.4f}"
        for o in objects
    ]
    lines.extend(
        f"Furniture {room.name}/{s.name}|{s.pose.x:.4f},{s.pose.y:.4f}"
        for room in sorted(snapshot.rooms.values(), key=lambda r: r.name)
        for s in sorted(room.surfaces.values(), key=lambda surface: surface.name)
    )
    schema = {"type": "object", "properties": {"id": {"type": "string", "enum": ["", *(o.id for o in objects)]}},
              "required": ["id"]}
    return "\n".join(lines), schema


def unload(manifest: dict) -> None:
    for model in manifest["models"]:
        response = requests.post(f"{manifest['base_url']}/api/generate", timeout=30,
                                 json={"model": model, "keep_alive": 0})
        response.raise_for_status()


def warm(client) -> None:
    client.complete_json("Say ok.", {"type": "object", "properties": {"ok": {"type": "string"}}, "required": ["ok"]})
    client.usage.clear()


def server_status(url: str) -> list[dict]:
    response = requests.get(f"{url}/api/ps", timeout=10)
    response.raise_for_status()
    return response.json()["models"]


def preflight(manifest: dict, size: int, queries: list[dict]) -> dict:
    """Probe the longest command plus the full map and verify reported context headroom."""
    snapshot, _ = workload(size, with_embeddings=False)
    lines, schema = full_payload(snapshot)
    text = max((query["text"] for query in queries), key=lambda s: len(s.encode()))
    client = make_client(manifest["parser"], "full", manifest["base_url"])
    client.complete_json(FULL_PROMPT.format(objects=lines, text=text), schema)
    measured = client.usage[-1]["prompt_eval_count"]
    loaded = server_status(manifest["base_url"])
    active = next((entry for entry in loaded if entry.get("name") == manifest["parser"]), {})
    available = min(client.context, active.get("context_length") or client.context)
    # Headroom includes output and a margin for another command's tokenization.
    if not measured or measured + client.max_output + 256 >= available or client.last_done_reason == "length":
        raise RuntimeError(f"full-graph preflight failed at {size} objects ({measured} tokens, context {available})")
    return {"objects": size, "prompt_tokens": measured, "context": available,
            "server_context_reported": active.get("context_length")}


def environment(args, config: dict) -> dict:
    state = command("git", "status", "--porcelain", "--untracked-files=no")
    # Hash source contents as well as HEAD so experiments from an uncommitted checkout can be resumed safely.
    files = {*command("git", "ls-files", "-co", "--exclude-standard").splitlines()}
    code = {name: file_digest(ROOT / name) for name in sorted(files)
            if (name.endswith(".py") or name == "requirements.txt") and (ROOT / name).is_file()}
    hardware = command("nvidia-smi", "-i", args.gpu_index, "--query-gpu=name,driver_version,memory.total",
                       "--format=csv,noheader")
    server = psutil.Process(args.ollama_pid)
    if "ollama" not in server.name().casefold():
        raise ValueError(f"PID {args.ollama_pid} is {server.name()}, expected the Ollama server")
    connection = requests.get(f"{args.base_url}/api/version", timeout=10)
    connection.raise_for_status()
    return {
        **config, "host": platform.node(), "os": platform.platform(), "cpu": cpu_name(),
        "logical_cpus": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
        "gpu_index": args.gpu_index, "gpu_driver_and_memory": hardware,
        "server_pid": args.ollama_pid, "base_url": args.base_url, "ollama": connection.json()["version"],
        "python": sys.version, "packages": command(sys.executable, "-m", "pip", "freeze", "--all").splitlines(),
        "commit": command("git", "rev-parse", "HEAD"), "tracked_changes": state,
        "implementation_hash": digest(code),
        "models": model_info(args.base_url, [args.parser, args.verifier]),
        "parser": args.parser, "verifier": args.verifier,
        "clip": CLIP_MODEL, "clip_weights": file_digest(CLIP_WEIGHTS), "clip_device": args.clip_device,
        "sampling": {**SAMPLING, "think": False, "stream": False, "roles": MODEL_OPTIONS},
        "clip_determinism": {"torch_deterministic_algorithms": True, "cudnn_benchmark": False,
                             "cublas_workspace": os.getenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")},
        "cost": {"local_inference_provider_usd": 0, "energy_usd": None},
        "inputs": {path.name: file_digest(path) for path in (MOCK_SNAPSHOT, QUERIES_PATH, REFERENCES_PATH, THRESHOLDS)},
        "thresholds": read(THRESHOLDS), "candidate_completeness_min": COMPLETENESS_MIN,
    }


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    if sys.platform == "darwin":
        try:
            probe = subprocess.run(["system_profiler", "SPHardwareDataType", "-detailLevel", "mini"],
                                   capture_output=True, text=True, timeout=20, check=True)
        except (OSError, subprocess.SubprocessError):
            return platform.machine()
        for line in probe.stdout.splitlines():
            if line.strip().startswith(("Chip:", "Processor Name:")):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def block_path(output: Path, size: int, method: str, repeat: int) -> Path:
    return output / "blocks" / f"{size}-{method}-{repeat}.json"


def spawn(output: Path, size: int, method: str, repeat: int, manifest: dict) -> None:
    path = block_path(output, size, method, repeat)
    if path.exists():
        block = read(path)
        if block["run"] != digest(manifest):
            raise RuntimeError(f"configuration mismatch in {path}")
        if method == "profile":
            for name, suffix in (("pooled", "-pooled"), ("final", "")):
                profile_path = output / "profiles" / f"{size}{suffix}.json"
                profile = block["result"][name]["profile"]
                if not profile_path.exists():
                    save(profile_path, profile)
                elif read(profile_path) != profile:
                    raise RuntimeError(f"calibration profile disagrees with its checkpoint: {profile_path}")
        return
    print(f"{size} objects, {method}, repeat {repeat + 1}", flush=True)
    subprocess.run([sys.executable, "-m", "eval.m4", "worker", str(output), str(size), method, str(repeat)], check=True)


def run(args) -> None:
    if args.repeats < 2 and not args.smoke:
        raise ValueError("use at least two repeats, or --smoke")
    base, _ = workload(SIZES[0])
    queries = references(base)
    sizes = (SIZES[0],) if args.smoke else SIZES
    calibration = [q for q in queries if q["split"] == "calibration"]
    test = [q for q in queries if q["split"] == "test"]
    if args.smoke:
        calibration, test = smoke_queries(calibration), smoke_queries(test)
    manifest = environment(args, {
        "suite": "smoke" if args.smoke else "M4 live", "sizes": sizes, "repeats": 1 if args.smoke else args.repeats,
        "methods": METHODS, "batch_size": SIZE_BATCH, "budget_share": BUDGET_SHARE, "workload_seed": SEED,
        "calibration": calibration, "test": test, "images": image_fingerprints(base),
        "workloads": {str(size): workload_fingerprint(*workload(size, with_embeddings=False)) for size in sizes},
    })
    run_path = args.output / "manifest.json"
    if run_path.exists():
        prior = read(run_path)
        if digest({k: v for k, v in prior.items() if k != "preflight"}) != digest(manifest):
            raise RuntimeError(f"{run_path} belongs to a different run. Use another output directory.")
        manifest = prior
    else:
        unload(manifest)
        manifest["preflight"] = [preflight(manifest, size, test) for size in sizes]
        save(run_path, manifest)
    for offset, size in enumerate(sizes):
        spawn(args.output, size, "profile", 0, manifest)
        for repeat in range(manifest["repeats"]):
            rotation = (offset + repeat) % len(METHODS)
            for method in METHODS[rotation:] + METHODS[:rotation]:
                spawn(args.output, size, method, repeat, manifest)
        spawn(args.output, size, "frozen", 0, manifest)
        spawn(args.output, size, "verifier", 0, manifest)
    from eval.m4_report import generate_report
    generate_report(args.output)


def check_runner(manifest: dict) -> None:
    if len(server_status(manifest["base_url"])) > 1:
        raise RuntimeError("configure the dedicated Ollama with OLLAMA_MAX_LOADED_MODELS=1")


def new_graph(snapshot, config, manifest: dict, *, encoder=None, verifier=True) -> SemanticGraph:
    url = manifest["base_url"]
    return SemanticGraph.from_snapshot(
        snapshot, config=config, encoder=encoder, llm=make_client(manifest["parser"], "parser", url),
        vlm=make_client(manifest["verifier"], "verifier", url) if verifier else None,
    )


def calibrate(output: Path, size: int, manifest: dict, snapshot, sources) -> dict:
    encoder = build_encoder(manifest["clip_device"])
    rows = {}
    for method, mondrian in (("pooled", False), ("final", True)):
        point = manifest["thresholds"]["operating_point"]
        config = SemanticMapConfig(alpha=point["alpha"], set_method=point["set_method"], mondrian=mondrian)
        graph = new_graph(snapshot, config, manifest, encoder=encoder)
        start = time.perf_counter()
        trace = fit(graph, manifest["calibration"], sources)
        check_runner(manifest)
        profile = {
            "size": size, "config": config_dict(config), "workload": manifest["workloads"][str(size)],
            **{key: manifest[key] for key in ("models", "images", "clip_weights", "clip_device", "parser", "verifier")},
        }
        save(output / "profiles" / f"{size}{'-pooled' if method == 'pooled' else ''}.json", profile)
        rows[method] = {"seconds": time.perf_counter() - start, "trace": trace, "profile": profile}
    return rows


def usage_delta(client, start: int) -> dict:
    used = client.usage[start:] if client else []
    return {"input": sum(u["prompt_eval_count"] for u in used),
            "cached_input": sum(u["prompt_eval_cached_count"] for u in used),
            "output": sum(u["eval_count"] for u in used), "calls": len(used)}


def score(query, sources, snapshot, status, picked, candidates, parsed: ParsedQuery | None, decision) -> dict:
    valid = valid_ids(query, sources)
    relevant = {sources[oid] for oid in candidates if oid in valid}
    cardinality = len(query["reference"]["ids"])
    return {
        "text": query["text"], "group": query["group"], "lang": query["lang"], "type": query["type"],
        "status": status, "picked": picked, "valid": sorted(valid), "candidates": candidates,
        "correct": (status == "found" and picked in valid) or (status == "not_found" and not valid),
        "coverage": bool(relevant), "completeness": len(relevant) / cardinality if cardinality > 1 else None,
        "parsed": asdict(parsed) if parsed else None, "parsed_kind": parsed.kind if parsed else None,
        "parser_fields": parser_fields(parsed, query["reference"], snapshot) if parsed else None,
        "decision": decision,
    }


def run_block(output: Path, method: str, size: int, manifest: dict, snapshot, sources) -> dict:
    setup = time.perf_counter()
    config = SemanticMapConfig()
    if method in ("pooled", "final", "budget"):
        config = profile_config(read(output / "profiles" / f"{size}{'-pooled' if method == 'pooled' else ''}.json"))
    encoder = build_encoder(manifest["clip_device"]) if method in ("clip", "pooled", "final", "budget") else None
    graph = new_graph(snapshot, config, manifest, encoder=encoder, verifier=method in ("pooled", "final", "budget"))
    classical = ClassicalSearch(snapshot, config.near_m) if method == "classical" else None
    full = make_client(manifest["parser"], "full", manifest["base_url"]) if method == "full" else None
    payload = full_payload(snapshot) if full else None
    warm(full or graph.llm)
    setup_seconds = time.perf_counter() - setup
    batches = []
    with Memory(manifest["server_pid"], manifest["gpu_index"]) as monitor:
        for queries in by_batch(manifest["test"]):
            texts = [q["text"] for q in queries]
            parser_client = full or graph.llm
            input_start = len(parser_client.usage)
            verifier_start = len(graph.vlm.usage) if graph.vlm else 0
            start = time.perf_counter()
            if method in ("pooled", "final", "budget"):
                trace = []
                answers = graph.answer_batch(texts, budget_share=BUDGET_SHARE if method == "budget" else None, trace=trace)
                outcomes = [(ans.status, ans.matches[0].obj.id if ans.status == "found" else "",
                             decision.candidates, graph.parse_cache[text]) for ans, decision, text in zip(answers, trace, texts)]
                decisions = [asdict(decision) for decision in trace]
            elif full is not None:
                lines, schema = payload
                outcomes = []
                for text in texts:
                    picked = full.complete_json(FULL_PROMPT.format(objects=lines, text=text), schema)["id"]
                    if (full.last_done_reason == "length" or (picked and picked not in snapshot.objects)
                            or full.usage[-1]["prompt_eval_count"] + full.max_output >= full.context):
                        raise RuntimeError("full-graph model exhausted the output cap or returned an invalid ID")
                    outcomes.append(("found" if picked else "not_found", picked, [picked] if picked else [], None))
                decisions = [None] * len(texts)
            else:
                outcomes, decisions = [], []
                for text in texts:
                    parsed = graph.parse(text)
                    if classical:
                        anchor, ranked = classical.select(parsed)
                        decisions.append({"anchor": anchor, "ranked": ranked})
                        candidates = ranked[:config.top_k] if parsed.target else ranked
                    else:
                        ranked = graph.select(parsed)
                        candidates = [match.obj.id for match in ranked]
                        decisions.append(None)
                    status = ("found" if candidates else "not_found") if parsed.target else "list"
                    outcomes.append((status, candidates[0] if status == "found" else "", candidates, parsed))
            seconds = time.perf_counter() - start
            cells = None
            if method in ("pooled", "final", "budget"):
                demand = sum(decision.eligible_cells for decision in trace)
                spent = sum(decision.eligible_cells for decision in trace if decision.escalated)
                capacity = demand // 2 if method == "budget" else demand
                if spent > capacity:
                    raise AssertionError(f"verifier schedule uses {spent} grid cells against a cap of {capacity}")
                cells = {"eligible": demand, "used": spent, "capacity": capacity}
            records = [score(query, sources, snapshot, *outcome, decision)
                       for query, outcome, decision in zip(queries, outcomes, decisions, strict=True)]
            batches.append({"seconds": seconds, "parser_or_full": usage_delta(parser_client, input_start),
                            "verifier": usage_delta(graph.vlm, verifier_start), "grid_cells": cells, "records": records})
    check_runner(manifest)
    return {"setup_seconds": setup_seconds, "peak_memory_mib": monitor.peaks, "batches": batches}


def final_rows(output: Path, size: int) -> list[list[dict]]:
    return [batch["records"] for batch in read(block_path(output, size, "final", 0))["result"]["batches"]]


def frozen_check(output: Path, size: int, manifest: dict, snapshot) -> dict:
    profile = read(output / "profiles" / f"{size}.json")
    graph = new_graph(snapshot, profile_config(profile), manifest, encoder=build_encoder(manifest["clip_device"]))
    graph.parse_cache = {row["text"]: ParsedQuery(**row["parsed"]) for batch in final_rows(output, size) for row in batch}
    texts = [[q["text"] for q in queries] for queries in by_batch(manifest["test"])]
    replay = replay_decisions(graph, snapshot, texts)
    if graph.llm.usage or graph.vlm.usage:
        raise AssertionError("a frozen replay called a model")
    return replay


def replay_decisions(graph: SemanticGraph, snapshot, texts: list[list[str]]) -> dict:
    if any(text not in graph.parse_cache for batch in texts for text in batch):
        raise ValueError("every command must have a frozen parse before replay")
    classical = ClassicalSearch(snapshot, graph.config.near_m)
    fields = ("anchor", "ranked", "candidates", "crops", "schedule", "classical")

    def decide() -> dict:
        rows = [decision for batch in texts for decision in graph.explain_batch(batch, budget_share=BUDGET_SHARE)]
        return {
            "anchor": [d.anchor for d in rows], "ranked": [d.ranked for d in rows],
            "candidates": [d.candidates for d in rows], "crops": [d.crops for d in rows],
            "schedule": [(d.eligible_cells, d.escalated) for d in rows],
            "classical": [classical.select(graph.parse(text)) for batch in texts for text in batch],
        }

    # Fill the CLIP text cache before replay and check it stays frozen throughout all five passes.
    decide()
    vector_count = len(graph._text_vectors)
    runs = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        decisions = decide()
        runs.append({"seconds": time.perf_counter() - start, "hashes": {key: digest(decisions[key]) for key in fields}})
    if len(graph._text_vectors) != vector_count:
        raise AssertionError("determinism replay requested a new text embedding")
    return {"runs": runs, "same": {key: len({r["hashes"][key] for r in runs}) == 1 for key in fields}}


def verifier_check(output: Path, size: int, manifest: dict, snapshot) -> dict:
    graph = new_graph(snapshot, profile_config(read(output / "profiles" / f"{size}.json")), manifest)
    rows = sorted((row for batch in final_rows(output, size) for row in batch), key=lambda row: (row["group"], row["lang"]))
    sample = [r for r in rows if r["decision"]["crops"]]
    if not sample:
        sample = [r for r in rows if r["parsed"]["target"] and len(r["candidates"]) > 1]
    from core.types import ObjectMatch
    results = []
    for row in sample[:12]:
        ids = row["decision"]["crops"] or row["candidates"][:graph.config.max_candidates]
        matches = [ObjectMatch(snapshot.objects[oid], 0.0) for oid in ids]
        responses = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            match = graph.verify(row["text"], matches)
            responses.append({"id": match.obj.id if match else "", "seconds": time.perf_counter() - start,
                              "usage": graph.vlm.usage[-1]})
        results.append({"text": row["text"], "crops": ids, "routed_on_first_repeat": bool(row["decision"]["crops"]),
                        "responses": responses})
    return {"samples": results}


def worker(args) -> None:
    manifest = read(args.output / "manifest.json")
    if model_info(manifest["base_url"], list(manifest["models"])) != manifest["models"]:
        raise RuntimeError("Ollama model metadata changed since preflight")
    uses_clip = args.method not in ("full", "classical", "verifier")
    snapshot, sources = workload(args.size, with_embeddings=uses_clip)
    if workload_fingerprint(snapshot, sources) != manifest["workloads"][str(args.size)]:
        raise RuntimeError("workload changed since preflight")
    unload(manifest)
    if args.method == "profile":
        result = calibrate(args.output, args.size, manifest, snapshot, sources)
    elif args.method == "frozen":
        result = frozen_check(args.output, args.size, manifest, snapshot)
    elif args.method == "verifier":
        result = verifier_check(args.output, args.size, manifest, snapshot)
    else:
        result = run_block(args.output, args.method, args.size, manifest, snapshot, sources)
    save(block_path(args.output, args.size, args.method, args.repeat), {"run": digest(manifest), "result": result})


def main() -> None:
    args = parse_args()
    if args.action == "worker":
        worker(args)
    elif args.action == "run":
        run(args)
    else:
        from eval.m4_report import generate_report
        generate_report(args.output)


if __name__ == "__main__":
    main()
