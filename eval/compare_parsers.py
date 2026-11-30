"""Compare two parsers run through the same benchmark, by command type and language.

    python -m eval.run                                   # results/<host>_qwen3-8b.json
    python -m eval.run --parser qwen3:4b-instruct-2507   # results/<host>_qwen3-4b-instruct-2507.json
    python -m eval.compare_parsers results/<host>_qwen3-8b.json results/<host>_qwen3-4b-instruct-2507.json

The first file is the reference parser, the second the candidate that would
replace it. Both must come from the same host, so latencies are comparable.
Accuracy is end to end (parse, select and the M3 cascade); latency is the
parser alone, from the command to its JSON, before CLIP. The candidate passes
when it loses at most `parser_swap.accuracy_drop_max_points` of
eval/thresholds.json, in total and on every command type.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from eval.report import _accuracy, _fmt, _parse_agreement, _pct, _quantile, _table, mean

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    paths = [Path(p).resolve() for p in sys.argv[1:]]
    runs = [json.loads(p.read_text()) for p in paths]
    hosts = {r["environment"]["host"] for r in runs}
    if len(hosts) > 1:
        print(f"warning: different hosts {sorted(hosts)}, latencies are not comparable")
    thresholds = runs[0]["environment"].get("thresholds") or json.loads((ROOT / "eval" / "thresholds.json").read_text())
    names = [r["environment"]["parser"] for r in runs]
    m = [_rows(r, "main", "M", thresholds) for r in runs]
    parses = [_rows(r, "parse") for r in runs]
    types = sorted({x["type"] for x in m[0]})

    def cell(rows, **where):
        return [x for x in rows if all(x[k] == v for k, v in where.items())]

    lines = [f"# Parser comparison: {names[0]} (reference) against {names[1]}", ""]
    lines += _table(
        "End-to-end accuracy of the M3 cascade, by command type and language",
        ["type", "lang", "n", *names, "difference (points)"],
        [[t, lang, len(cell(m[0], type=t, lang=lang)),
          *[_pct(_accuracy(cell(rows, type=t, lang=lang))) for rows in m],
          f"{100 * (_accuracy(cell(m[1], type=t, lang=lang)) - _accuracy(cell(m[0], type=t, lang=lang))):+.1f}"]
         for t in types for lang in ("en", "es")]
        + [["all", "all", len(m[0]), *[_pct(_accuracy(rows)) for rows in m],
            f"{100 * (_accuracy(m[1]) - _accuracy(m[0])):+.1f}"]],
    )
    lines += _table(
        "Parser cost (command to JSON, before CLIP)",
        ["parser", "p50 (s)", "p90 (s)", "tokens out", "parse agreement", "model digest"],
        [[name, _fmt(_quantile([x["seconds"] for x in rows], 0.5), 3), _fmt(_quantile([x["seconds"] for x in rows], 0.9), 3),
          _fmt(mean(x["tokens_out"] for x in rows), 1),
          _pct(_parse_agreement({(x["repeat"], x["text"]): x for x in rows})),
          run["environment"]["models"].get(name, "-")]
         for name, rows, run in zip(names, parses, runs)],
    )
    limit = thresholds["parser_swap"]["accuracy_drop_max_points"]
    drops = {t: 100 * (_accuracy(cell(m[0], type=t)) - _accuracy(cell(m[1], type=t))) for t in types}
    drops["all"] = 100 * (_accuracy(m[0]) - _accuracy(m[1]))
    worst = max(drops, key=drops.get)
    verdict = "yes" if drops[worst] <= limit else "NO"
    lines += [f"Swap threshold: at most {limit} points lost in total and per type. "
              f"Largest loss: {drops[worst]:+.1f} points ({worst}). Candidate passes: {verdict}.", ""]
    out = paths[0].parent / "parsers.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"-> {out}")


def _rows(run: dict, experiment: str, method: str | None = None, thresholds: dict | None = None) -> list[dict]:
    rows = [r for r in run["records"] if r["experiment"] == experiment and r.get("method") == method]
    if thresholds is not None:
        point = thresholds["operating_point"]
        rows = [r for r in rows if r.get("alpha") == point["alpha"] and r.get("set_method") == point["set_method"]]
    return rows


if __name__ == "__main__":
    main()