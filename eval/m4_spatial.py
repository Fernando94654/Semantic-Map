"""Run the model-free exact spatial radius experiment on the M4 workloads."""

from __future__ import annotations

import argparse
import math
import platform
import time
from pathlib import Path
from statistics import median

import numpy as np
import psutil
import scipy

from core.config import SemanticMapConfig
from eval.m4 import cpu_name, save
from eval.m4_classical import ClassicalSearch
from eval.m4_data import SEED, SIZES, references, workload
from eval.m4_profile import workload_fingerprint

REPEATS = 5
LOOPS = 100


def anchor_points(queries, snapshot):
    points = []
    for query in queries:
        anchor = query["reference"].get("anchor")
        if not anchor:
            continue
        if "/" in anchor:
            room, surface = anchor.split("/")
            location = snapshot.rooms[room].surfaces[surface].pose
        else:
            location = snapshot.objects[anchor].position
        points.append((location.x, location.y))
    return points


def measure(function, points):
    start = time.perf_counter()
    for _ in range(LOOPS):
        for point in points:
            function(point)
    return (time.perf_counter() - start) / (LOOPS * len(points))


def experiment():
    process = psutil.Process()
    queries = [q for q in references(workload(SIZES[0], with_embeddings=False)[0]) if q["split"] == "test"]
    data = {
        "suite": "model-free spatial radius component", "sizes": SIZES, "seed": SEED, "repeats": REPEATS,
        "loops": LOOPS, "os": platform.platform(), "cpu": cpu_name(), "cpus": psutil.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total, "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "records": [],
        "model": None, "tokens_in": 0, "tokens_out": 0, "provider_cost_usd": 0,
    }
    radius = SemanticMapConfig().near_m
    for size in SIZES:
        snapshot, sources = workload(size, with_embeddings=False)
        points = anchor_points(queries, snapshot)
        objects = [(oid, obj.position.x, obj.position.y) for oid, obj in snapshot.objects.items()]

        def scan(point):
            x, y = point
            return {oid for oid, ox, oy in objects if math.hypot(ox - x, oy - y) <= radius}

        oracle = [scan(point) for point in points]
        for repeat in range(REPEATS):
            before = process.memory_info().rss
            start = time.perf_counter()
            index = ClassicalSearch(snapshot, radius)
            build = time.perf_counter() - start
            found = [index.near(point) for point in points]
            same = oracle == found
            if not same:
                raise AssertionError("KD-tree returned different IDs from the brute-force reference")
            methods = [("brute", scan), ("tree", index.near)]
            times = {method: measure(call, points) for method, call in methods[::1 if repeat % 2 == 0 else -1]}
            data["records"].append({
                "size": size, "repeat": repeat, "input": workload_fingerprint(snapshot, sources),
                "anchor_queries": len(points), "matches_oracle": same, "build_seconds": build,
                "index_rss_change_bytes": process.memory_info().rss - before,
                "seconds_per_query": times,
            })
            del index
    return data


def report(output, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    brute, tree = [], []
    for size in data["sizes"]:
        records = [row for row in data["records"] if row["size"] == size]
        b = [1e6 * row["seconds_per_query"]["brute"] for row in records]
        t = [1e6 * row["seconds_per_query"]["tree"] for row in records]
        brute.append(median(b))
        tree.append(median(t))
        build_ms = 1e3 * median(row["build_seconds"] for row in records)
        rows.append(f"| {size} | {median(b):.2f} ({min(b):.2f}–{max(b):.2f})"
                    f" | {median(t):.2f} ({min(t):.2f}–{max(t):.2f}) | {build_ms:.3f}"
                    f" | {median(b) / median(t):.2f}× | {1e6 / median(t):,.0f} | 100% |")
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.plot(data["sizes"], brute, "o-", label="Brute-force scan")
    axis.plot(data["sizes"], tree, "s-", label="KD-tree")
    axis.set(xlabel="Objects", ylabel="Median microseconds per radius query", xticks=data["sizes"])
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(output / "spatial.png", dpi=150)
    plt.close(fig)
    (output / "spatial.md").write_text("\n".join([
        "# M4 spatial component measurements", "",
        f"Measured on {data['cpu']} with {data['ram_bytes'] / 2**30:.0f} GiB RAM, {data['os']}, "
        f"Python {data['python']}, NumPy {data['numpy']} and SciPy {data['scipy']}.",
        f"Each of {data['repeats']} repeats ran {data['records'][0]['anchor_queries']} held-out bilingual "
        f"spatial anchors {data['loops']} times. The test uses an inclusive one-metre radius for every anchor. "
        "This isolates radius lookup from anchor resolution and language-model inference.", "",
        "| Objects | Scan µs (range) | Tree µs (range) | Tree setup ms | Speedup | Tree queries/s | Exact ID-set agreement |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |", *rows, "",
        "![Radius query latency](spatial.png)", "",
        "All radius results met the exact ID-set agreement target against brute force on every repeat. "
        "Tree setup includes lexical metadata. The raw file records process RSS changes, which can be zero "
        "or affected by allocator reuse. This run made no model calls and used zero model tokens. "
        "End-to-end accuracy, resource thresholds and model variability require the NVIDIA run described in the README.", "",
        "[Raw measurements](spatial.json)", "",
    ]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/m4-offline"))
    args = parser.parse_args()
    data = experiment()
    save(args.output / "spatial.json", data)
    report(args.output, data)


if __name__ == "__main__":
    main()
