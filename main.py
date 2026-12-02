"""Run a command against the mock map or load a calibrated M4 profile."""

from __future__ import annotations

import argparse
from pathlib import Path

from adapters.files import load_snapshot
from adapters.llm import OllamaLLM
from core.config import SemanticMapConfig
from core.graph import SemanticGraph
from eval.m4_data import MOCK_SNAPSHOT
from eval.m4_profile import BASE_URL, load_profile_graph


def build_graph(path: Path = MOCK_SNAPSHOT, base_url: str = BASE_URL) -> SemanticGraph:
    from adapters.clip_encoder import ClipEncoder

    config = SemanticMapConfig()
    return SemanticGraph.from_snapshot(
        load_snapshot(path, config), config=config, encoder=ClipEncoder(), llm=OllamaLLM(base_url=base_url)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--budget-cells", type=int)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("query", nargs="+")
    args = parser.parse_args()
    if args.budget_cells is not None and (args.profile is None or args.budget_cells < 0):
        parser.error("--budget-cells requires --profile and a nonnegative cell count")
    if args.profile:
        graph = load_profile_graph(args.profile, args.base_url)
        for query, answer in zip(args.query, graph.answer_batch(args.query, budget=args.budget_cells)):
            print(f"{query}\n  {answer.status} (VLM used: {answer.vlm_used})")
            for match in answer.matches:
                obj = match.obj
                print(f"  {obj.id}  {obj.label}  {obj.area}/{obj.sublocation}")
    else:
        graph = build_graph(base_url=args.base_url)
        for query in args.query:
            parsed = graph.parse(query)
            print(f"{query}\n  {parsed}")
            for match in graph.select(parsed):
                obj = match.obj
                print(f"  {match.score:.2f}  {obj.id}  {obj.label}  {obj.area}/{obj.sublocation}")


if __name__ == "__main__":
    main()
