"""M4 references, comparator, actual scheduler trace, and result aggregation."""

from __future__ import annotations

import math
import pytest

from core.graph import SemanticGraph
from core.types import ParsedQuery, Point, Pose, Surface, SurfaceType
from eval.m4 import run_block, score
from eval.m4_classical import ClassicalSearch
from eval.m4_data import parser_fields, references, valid_ids, workload
from eval.m4_profile import config_dict, profile_config, workload_fingerprint
from eval.m4_report import budget_replay, summarize, threshold_checks
from tests.fakes import BagOfWordsEncoder, CountingVLM, ScriptedParser, toy_snapshot


def test_workload_and_gold_are_nested_and_location_aware():
    base, original = workload(60)
    medium, prefix = workload(180)
    largest, sources = workload(360)
    assert len(base.objects) == 60 and len(medium.objects) == 180 and len(largest.objects) == 360
    assert prefix == {oid: sources[oid] for oid in prefix}
    assert workload_fingerprint(medium, prefix) == workload_fingerprint(*workload(180))
    assert all(largest.objects[oid].position == obj.position for oid, obj in base.objects.items())
    assert all(largest.objects[oid].crop == base.objects[src].crop for oid, src in sources.items())
    queries = references(base)
    assert sum(q["split"] == "test" for q in queries) == 114
    counts = {oid: list(sources.values()).count(oid) for oid in original}
    by_group = {}
    for query in queries:
        by_group.setdefault(query["group"], set()).add(query["split"])
        right = valid_ids(query, sources)
        expected = valid_ids(query, original)
        if query["reference"].get("anchor") or query["reference"].get("room"):
            assert right == expected
            anchor = query["reference"].get("anchor")
            if anchor in original:
                assert counts[anchor] == 1
        else:
            assert {sources[oid] for oid in right} == expected and len(right) == sum(counts[oid] for oid in expected)
    assert all(len(splits) == 1 for splits in by_group.values())


def test_kdtree_equals_inclusive_scan_at_boundary_and_uses_surface_membership():
    snapshot = toy_snapshot(["red_mug", "blue_mug", "bowl", "mug", "mug"])
    room = snapshot.rooms["kitchen"]
    room.surfaces["table"] = Surface("table", "kitchen", Pose(0, 0, 0, 0, 0, 0, 1), SurfaceType.SURFACE, 0.75)
    one, two, three, four, five = snapshot.objects.values()
    one.position, two.position, three.position = Point(-1, 0), Point(1, 0), Point(math.nextafter(1., math.inf), 0)
    four.position, five.position, four.sublocation = Point(2, 0), Point(3, 0), "table"
    index = ClassicalSearch(snapshot, 1)
    assert index.near((0, 0)) == {one.id, two.id}
    assert index.select(ParsedQuery(target="mug", anchor="table", relation="on")) == ("kitchen/table", [four.id])
    assert index.select(ParsedQuery(target="mug", anchor="table", relation="next_to", exclude=["red mug"])) == (
        "kitchen/table", [four.id, two.id],
    )
    assert index.select(ParsedQuery(target="spoon")) == ("", [])
    assert index.select(ParsedQuery(target="mug", anchor="nowhere")) == ("", [])
    assert index.select(ParsedQuery(target="mug"))[1][:2] == [four.id, five.id]


def test_frozen_decisions_match_live_trace_under_budget():
    snapshot = toy_snapshot(["blue_can", "red_can", "red_can"])
    parser = ScriptedParser({"a": {"target": "can"}, "b": {"target": "can"}})
    vlm = CountingVLM()
    graph = SemanticGraph.from_snapshot(snapshot, encoder=BagOfWordsEncoder(), llm=parser, vlm=vlm)
    graph.config.conformal_cutoff = math.inf
    graph.config.escalate_above = 1
    texts = ["a", "b"]
    expected = graph.explain_batch(texts, budget_share=0.5)
    assert [row.escalated for row in expected] == [True, False]
    items = list(snapshot.objects.items())
    snapshot.objects.clear()
    snapshot.objects.update(reversed(items))
    assert all(graph.explain_batch(texts, budget_share=0.5) == expected for _ in range(5))
    assert parser.calls == 2 and vlm.calls == 0
    trace = []
    answers = graph.answer_batch(texts, budget_share=0.5, trace=trace)
    assert trace == expected and [answer.vlm_used for answer in answers] == [True, False]
    assert vlm.calls == 1 and len(trace[0].crops) == 3
    assert profile_config({"config": config_dict(graph.config)}).conformal_cutoff == math.inf
    with pytest.raises(ValueError):
        graph.explain_batch(texts, budget=3, budget_share=0.5)


def test_parser_and_candidate_completeness_ignore_equivalent_copies():
    snapshot, sources = workload(360)
    query = next(q for q in references(snapshot) if q["group"] == "abstract_00")
    original = query["reference"]["ids"][0]
    candidates = [oid for oid, src in sources.items() if src == original]
    parsed = ParsedQuery(target="beverage")
    assert all(parser_fields(parsed, query["reference"], snapshot).values())
    result = score(query, sources, snapshot, "found", candidates[-1], candidates, parsed, None)
    assert result["correct"] and result["coverage"]
    assert result["completeness"] == 1 / len(query["reference"]["ids"])


def test_worker_aggregation_uses_live_path_and_charges_model_calls(monkeypatch, tmp_path):
    from eval import m4

    snapshot, sources = workload(60)
    query = next(q for q in references(snapshot) if q["group"] == "attribute_00")

    class Client(ScriptedParser):
        def __init__(self):
            super().__init__({query["text"]: {"target": "coca cola"}})
            self.usage = []

        def complete_json(self, prompt, schema, images=()):
            self.usage.append({"prompt_eval_count": 15, "eval_count": 3, "prompt_eval_cached_count": 0})
            return super().complete_json(prompt, schema, images)

    class Monitor:
        def __init__(self, pid, gpu):
            self.peaks = {"python_mib": 80, "ollama_rss_mib": 300, "gpu_mib": 100}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(m4, "Memory", Monitor)
    monkeypatch.setattr(m4, "make_client", lambda *args: Client())
    monkeypatch.setattr(m4, "warm", lambda *_: None)
    monkeypatch.setattr(m4, "check_runner", lambda *_: None)
    data = run_block(tmp_path, "classical", 60, {"parser": "fixture", "base_url": "", "test": [query],
                                                "server_pid": 1, "gpu_index": "0"}, snapshot, sources)
    summary = summarize([data, data])
    assert summary["input"] == 15 and summary["output"] == 3
    assert summary["accuracy"] == summary["agreement"] == summary["parse_agreement"] == 1


def test_thresholds_and_budget_replay():
    from eval.m4 import THRESHOLDS, read

    row = {"text": "a", "type": "room", "parsed_kind": "room",
           "decision": {"eligible_cells": 3}, "correct": True, "candidates": ["x", "y"], "valid": ["y"]}
    second = {**row, "text": "b", "parsed_kind": "object"}
    manifest = {"thresholds": read(THRESHOLDS), "candidate_completeness_min": 0.8}
    summary = {"rows": [row], "accuracy": 1, "coverage": 1, "completeness": 0.5, "agreement": 1,
               "bilingual": 1, "parse_agreement": 1, "input": 10, "output": 2, "vlm_calls": 0,
               "memory": {"gpu_mib": 1024}}
    keys = ("anchor", "ranked", "candidates", "classical", "crops", "schedule")
    checks = threshold_checks(manifest, {k: summary for k in ("final", "clip", "pooled")},
                              {"same": {k: True for k in keys}})
    assert [r[-1] for r in checks if r[0] == "Multi-answer completeness"] == ["Fail"]
    replay = budget_replay([{"batches": [{"records": [row, second]}]}],
                           {"config": {"vlm_gain": {"room": 0.1, "object": 0.5}}}, 0.5)
    assert [r[-2:] for r in replay] == [[3, 3], [3, 3]]


def test_report_rebuilds_from_saved_fixture_matrix(tmp_path):
    from eval.m4 import METHODS, THRESHOLDS, block_path, read, save
    from eval.m4_data import digest
    from eval.m4_report import generate_report

    snapshot, sources = workload(60)
    query = next(q for q in references(snapshot) if q["group"] == "abstract_01")
    candidates = tuple(query["reference"]["ids"])
    record = score(query, sources, snapshot, "found", candidates[0], candidates, ParsedQuery(target="food"),
                   {"eligible_cells": 3})
    manifest = {
        "suite": "fixture", "repeats": 2, "test": [query], "calibration": [], "host": "test",
        "cpu": "test", "ram_bytes": 2**30, "gpu_driver_and_memory": "test", "os": "test",
        "ollama": "test", "python": "3.12", "commit": "test", "implementation_hash": "test",
        "parser": "test", "verifier": "test", "clip": "test", "clip_device": "cpu",
        "sizes": [60], "methods": METHODS, "thresholds": read(THRESHOLDS),
        "candidate_completeness_min": 0.8, "budget_share": 0.5,
    }
    save(tmp_path / "manifest.json", manifest)

    def fixture(method, result, repeat=0):
        save(block_path(tmp_path, 60, method, repeat), {"run": digest(manifest), "result": result})

    usage = {"calls": 1, "input": 14, "cached_input": 0, "output": 4}
    measurement = {
        "setup_seconds": 0.1, "peak_memory_mib": {"python_mib": 80, "ollama_rss_mib": 300, "gpu_mib": 500},
        "batches": [{"seconds": 0.3, "parser_or_full": usage, "verifier": usage,
                     "grid_cells": {"used": 0, "capacity": 1}, "records": [record]}],
    }
    for method in METHODS:
        for repeat in range(2):
            fixture(method, measurement, repeat)
    fitted = {"seconds": 0.1, "profile": {"config": {"vlm_gain": {"object": 0.25}}}}
    fixture("profile", {"pooled": fitted, "final": fitted})
    fixture("frozen", {"same": dict.fromkeys(("anchor", "ranked", "candidates", "classical", "schedule", "crops"), True)})
    fixture("verifier", {"samples": []})

    generate_report(tmp_path)
    assert "KD-tree + lexical" in (tmp_path / "report.md").read_text()
    assert "Multi-answer completeness | ≥ 80.0% | 100.0% | Pass" in (tmp_path / "report.md").read_text()
    assert (tmp_path / "scaling.png").stat().st_size > 1000
