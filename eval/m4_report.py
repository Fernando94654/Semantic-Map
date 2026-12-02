"""Report live metrics from a complete M4 run directory."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import fmean, median, stdev

from eval.m4 import block_path, read
from eval.m4_data import digest

NAMES = {
    "full": "Full graph", "classical": "KD-tree + lexical", "clip": "CLIP only",
    "pooled": "Pooled cascade", "final": "Final cascade", "budget": "Final at 50% budget",
}


def mean(values):
    values = list(values)
    return fmean(values) if values else None


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def agreement(rows, group, output):
    groups = defaultdict(list)
    for row in rows:
        groups[group(row)].append(output(row))
    return mean(max(Counter(values).values()) / len(values) for values in groups.values() if len(values) > 1)


def outcome(row):
    return (row["status"], row["picked"], tuple(row["candidates"]) if row["status"] in ("ask", "list") else ())


def p90(values):
    return sorted(values)[math.ceil(0.9 * len(values)) - 1]


def summarize(blocks):
    repeats = [[{**row, "repeat": i} for batch in block["batches"] for row in batch["records"]]
               for i, block in enumerate(blocks)]
    rows = [row for repeat in repeats for row in repeat]
    batches = [batch for block in blocks for batch in block["batches"]]
    counts = len(rows)
    latencies = [batch["seconds"] for batch in batches]
    accuracy = [mean(row["correct"] for row in repeat) for repeat in repeats]
    rates = [len(rows) / sum(b["seconds"] for b in block["batches"]) for rows, block in zip(repeats, blocks)]
    return {
        "rows": rows, "accuracy": mean(accuracy), "accuracy_sd": stdev(accuracy) if len(accuracy) > 1 else None,
        "throughput_sd": stdev(rates) if len(rates) > 1 else None,
        "coverage": mean(r["coverage"] for r in rows),
        "completeness": mean(r["completeness"] for r in rows if r["completeness"] is not None),
        "agreement": agreement(rows, lambda r: r["text"], outcome),
        "bilingual": agreement(rows, lambda r: (r["group"], r["repeat"]), outcome),
        "parse_agreement": agreement([r for r in rows if r["parsed"]], lambda r: r["text"], lambda r: digest(r["parsed"])),
        "latency_p50": median(latencies), "latency_p90": p90(latencies),
        "throughput": counts / sum(latencies), "setup": mean(b["setup_seconds"] for b in blocks),
        "memory": {key: max(b["peak_memory_mib"][key] for b in blocks) for key in blocks[0]["peak_memory_mib"]},
        "parser_calls": sum(b["parser_or_full"]["calls"] for b in batches) / counts,
        "vlm_calls": sum(b["verifier"]["calls"] for b in batches) / counts,
        **{key: sum(b[role][key] for b in batches for role in ("parser_or_full", "verifier")) / counts
           for key in ("input", "cached_input", "output")},
    }


def threshold_checks(manifest, summaries, frozen):
    m, b, d = (summaries[key] for key in ("final", "clip", "pooled"))
    q, c, r = (manifest["thresholds"][key] for key in ("quality", "consistency", "resources"))
    types = sorted({row["type"] for row in m["rows"]})
    by_type = lambda method, label: mean(row["correct"] for row in method["rows"] if row["type"] == label)
    weakest = min((100 * (by_type(m, label) - by_type(b, label)), label) for label in types)
    rows = []

    def check(name, actual, threshold, fmt=pct, upper=False):
        passed = None if actual is None else (actual <= threshold if upper else actual >= threshold)
        rows.append([name, ("≤ " if upper else "≥ ") + fmt(threshold), fmt(actual),
                     "Unavailable" if passed is None else "Pass" if passed else "Fail"])

    points = lambda value: f"{value:+.2f} pp"
    check("Accuracy vs CLIP", 100 * (m["accuracy"] - b["accuracy"]), q["accuracy_over_clip_min_points"], points)
    check("Coverage", m["coverage"], q["coverage_min"])
    check("Multi-answer completeness", m["completeness"], manifest["candidate_completeness_min"])
    check(f"Worst query type vs CLIP ({weakest[1]})", weakest[0], -q["kind_accuracy_below_clip_max_points"], points)
    check("Live repeat agreement", m["agreement"], c["repeat_agreement_min"])
    check("Bilingual agreement", m["bilingual"], c["paraphrase_agreement_min"])
    check("Fresh parser agreement", m["parse_agreement"], c["parse_agreement_min"])
    for label, keys in (("Selection determinism", ("anchor", "ranked", "candidates", "classical")),
                        ("Allocation determinism", ("schedule", "crops"))):
        same = all(frozen["same"][key] for key in keys)
        rows.append([label, "Identical", "Identical" if same else "Varied", "Pass" if same else "Fail"])
    numeric = lambda value: f"{value:.2f}"
    check("VLM calls per query", m["vlm_calls"], d["vlm_calls"] * r["vlm_calls_per_command_max_vs_m1_cascade"], numeric, True)
    check("Tokens per query", m["input"] + m["output"],
          (d["input"] + d["output"]) * r["tokens_per_command_max_vs_m1_cascade"], numeric, True)
    check("Peak GPU GiB", m["memory"]["gpu_mib"] / 1024, r["peak_vram_gib_max"], numeric, True)
    return rows


def budget_replay(blocks, profile, share):
    from core.allocation import knapsack

    result = {"Knapsack": [], "First-come-first-served": []}
    gain_by_kind = profile["config"]["vlm_gain"]
    for block in blocks:
        for batch in block["batches"]:
            rows = batch["records"]
            eligible = [r for r in rows if r["decision"]["eligible_cells"]]
            costs = [r["decision"]["eligible_cells"] for r in eligible]
            gains = [gain_by_kind.get(r["parsed_kind"], 1.0) for r in eligible]
            capacity = math.floor(sum(costs) * share)
            knapsack_ids = knapsack(gains, costs, capacity)
            fifo, left = [], capacity
            for index, cost in enumerate(costs):
                if cost <= left:
                    fifo.append(index)
                    left -= cost
            for rule, chosen in zip(result, (knapsack_ids, fifo)):
                escalated = {eligible[i]["text"] for i in chosen}
                correct = sum(
                    r["correct"] if r["text"] in escalated or not r["decision"]["eligible_cells"]
                    else r["candidates"][0] in r["valid"] for r in rows
                )
                result[rule].append((correct, len(rows), sum(costs[i] for i in chosen), capacity))
    return [[rule, pct(sum(r[0] for r in rows) / sum(r[1] for r in rows)),
             sum(r[2] for r in rows), sum(r[3] for r in rows)] for rule, rows in result.items()]


def table(lines, columns, rows):
    lines.extend(["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"])
    lines.extend("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |" for row in rows)
    lines.append("")


def generate_report(output):
    manifest = read(output / "manifest.json")
    sha = digest(manifest)

    def block(size, method, repeat=0):
        path = block_path(output, size, method, repeat)
        data = read(path)
        if data["run"] != sha:
            raise ValueError(f"{path} does not match manifest")
        return data["result"]

    lines = ["# M4 benchmark results", "",
             f"Suite **{manifest['suite']}**, {manifest['repeats']} live repeats, "
             f"{len(manifest['test'])} held-out commands and {len(manifest['calibration'])} calibration commands per size.",
             "", f"Host **{manifest['host']}**, {manifest['cpu']}, {manifest['ram_bytes'] / 2**30:.1f} GiB RAM.",
             f"GPU, driver and capacity **{manifest['gpu_driver_and_memory']}**.",
             f"OS **{manifest['os']}**, Ollama **{manifest['ollama']}**, Python **{manifest['python'].split()[0]}**.",
             f"Commit `{manifest['commit']}`, source fingerprint `{manifest['implementation_hash']}`.",
             "", f"Parser **{manifest['parser']}**, verifier **{manifest['verifier']}**, "
             f"CLIP **{manifest['clip']}** on {manifest['clip_device']}. Temperature 0, seed 0, thinking disabled.",
             "Full model digests, context settings, input hashes and package versions are in [manifest.json](manifest.json).",
             "The local inference provider fee is USD 0. Energy cost was unmeasured.", ""]
    plots = defaultdict(dict)
    for size in manifest["sizes"]:
        raw = {method: [block(size, method, repeat) for repeat in range(manifest["repeats"])]
               for method in manifest["methods"]}
        expected = [q["text"] for q in manifest["test"]]
        for method, blocks in raw.items():
            for repeat in blocks:
                observed = [row["text"] for batch in repeat["batches"] for row in batch["records"]]
                if observed != expected:
                    raise ValueError(f"incomplete or misordered test records for {size}, {method}")
        summaries = {method: summarize(blocks) for method, blocks in raw.items()}
        frozen = block(size, "frozen")
        verifier = block(size, "verifier")
        profile = block(size, "profile")
        for method, metrics in summaries.items():
            plots[method][size] = {key: metrics[key] for key in
                                   ("accuracy", "coverage", "completeness", "input", "output", "latency_p50", "throughput")}
            plots[method][size]["gpu"] = metrics["memory"]["gpu_mib"] / 1024
        lines.extend([f"## {size} objects", "",
                      f"Calibration took {profile['final']['seconds']:.1f} s for the final profile and "
                      f"{profile['pooled']['seconds']:.1f} s for the pooled control.", ""])
        table(lines, ["Method", "Accuracy", "SD (pp)", "Coverage", "Completeness", "Agreement", "Bilingual"],
              [[NAMES[key], pct(s["accuracy"]), "—" if s["accuracy_sd"] is None else f"{s['accuracy_sd'] * 100:.2f}",
                pct(s["coverage"]), pct(s["completeness"]), pct(s["agreement"]), pct(s["bilingual"])]
               for key, s in summaries.items()])
        table(lines, ["Method", "Input tok/q", "Output tok/q", "Parser or LLM/q", "VLM/q", "Batch p50 s", "p90 s",
                      "q/s", "q/s SD", "Speedup vs full", "Python MiB", "Ollama MiB", "GPU MiB"],
              [[NAMES[key], f"{s['input']:.1f}", f"{s['output']:.1f}", f"{s['parser_calls']:.3f}", f"{s['vlm_calls']:.3f}",
                f"{s['latency_p50']:.3f}", f"{s['latency_p90']:.3f}", f"{s['throughput']:.2f}",
                "—" if s["throughput_sd"] is None else f"{s['throughput_sd']:.2f}",
                f"{summaries['full']['latency_p50'] / s['latency_p50']:.2f}×",
                *(f"{s['memory'][field]:.1f}" for field in ("python_mib", "ollama_rss_mib", "gpu_mib"))]
               for key, s in summaries.items()])
        strata = sorted({(q["type"], q["lang"]) for q in manifest["test"]})
        table(lines, ["Type", "Language", *(NAMES[key] for key in summaries)],
              [[kind, lang, *(pct(mean(r["correct"] for r in summaries[key]["rows"]
                                       if r["type"] == kind and r["lang"] == lang)) for key in summaries)]
               for kind, lang in strata])
        parses = summaries["final"]["rows"]
        refs = {q["group"]: q["reference"] for q in manifest["test"]}
        table(lines, ["Parser field", "Correct", "Correct when required"],
              [[field, pct(mean(r["parser_fields"][field] for r in parses)),
                pct(mean(r["parser_fields"][field] for r in parses
                         if refs[r["group"]].get(field)))]
               for field in ("target", "room", "anchor", "relation", "exclude")])
        samples = verifier["samples"]
        fixed_agreement = mean(Counter(r["id"] for r in s["responses"]).most_common(1)[0][1] / len(s["responses"])
                               for s in samples)
        lines.extend([f"Identical verifier-payload agreement **{pct(fixed_agreement)}** across {len(samples)} payloads.",
                      "Frozen decision agreement " + ", ".join(f"{key} {'identical' if value else 'varied'}"
                                                                for key, value in frozen["same"].items()) + ".", ""])
        cells = [batch["grid_cells"] for repeat in raw["budget"] for batch in repeat["batches"]]
        taken, allowed = (sum(c[key] for c in cells) for key in ("used", "capacity"))
        lines.extend([f"The live budgeted run used **{taken} of {allowed} grid cells** across all batches and repeats.", ""])
        table(lines, ["Budget policy (matched verifier replay)", "Accuracy", "Cells used", "Cells available"],
              budget_replay(raw["final"], profile["final"]["profile"], manifest["budget_share"]))
        table(lines, ["Final cascade threshold", "Target", "Measured", "Outcome"],
              threshold_checks(manifest, summaries, frozen))
    figures(output, plots)
    lines.extend(["## Scaling plots", "", "![Quality and resource use by object count](scaling.png)", "",
                  "## Interpretation and limitations", "",
                  "- Candidates mean the IDs each method retained or offered. Full-graph prompting retains only its pick. "
                  "Lexical and CLIP-only retrieval retain up to five for object requests. Coverage counts any valid ID. "
                  "Completeness counts distinct acceptable source objects on multi-answer requests.",
                  "- Timing includes the required model calls and inference setup incurred within a batch. "
                  "Model warm-up, graph construction and calibration are outside timed batches. "
                  "RSS is sampled every 200 ms plus sampler boundaries. The Ollama process-tree sum can count shared pages twice.",
                  "- Agreement is the modal share with identical status and picked ID, including offered IDs for list or ask. "
                  "The English and Spanish variants share an intent group. Compare consistency alongside reference accuracy.",
                  "- The indoor layout is fixed and its objects use Wikimedia photos. Added inventory reuses those crops, "
                  "so scaling changes candidate count and ambiguity while preserving the original visual domain.",
                  "- Conformal rank guarantees require exchangeability and eligible reference objects at the scoring stage. "
                  "Grouped paraphrases, global normalization changes, filtering, and crop truncation limit interpretation. "
                  "Verifier agreement is measured with frozen payloads. Budget replay conditions on the recorded verifier responses.", ""])
    (output / "report.md").write_text("\n".join(lines))


def figures(output, plots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    panels = [("accuracy", "Accuracy"), ("completeness", "Candidate completeness"),
              ("input", "Input tokens / query"), ("latency_p50", "Median batch latency (s)"),
              ("throughput", "Queries / second"), ("gpu", "Peak GPU memory (GiB)")]
    for axis, (key, title) in zip(axes.flat, panels):
        for method, sizes in plots.items():
            axis.plot(list(sizes), [s[key] for s in sizes.values()], marker="o", label=NAMES[method])
        axis.set(title=title, xlabel="Objects", xticks=list(next(iter(plots.values()))))
        axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7)
    fig.savefig(output / "scaling.png", dpi=150)
    plt.close(fig)
