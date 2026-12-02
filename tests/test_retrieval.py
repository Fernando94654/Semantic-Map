"""Retrieval with real CLIP over the photos, and command resolution with Ollama.

Skipped when CLIP or the Ollama server is missing.
"""

import json

import pytest
import requests

from core.graph import SemanticGraph
from core.types import ParsedQuery

pytest.importorskip("clip")

from adapters.clip_encoder import ClipEncoder  # noqa: E402
from adapters.llm import OllamaLLM  # noqa: E402
from main import MOCK_SNAPSHOT  # noqa: E402
from scripts.embed_images import embed_images  # noqa: E402

QUERIES = json.loads((MOCK_SNAPSHOT.parent / "queries.json").read_text())
# Bare object descriptions, without the command around them.
ATTRIBUTES = {q["text"].removeprefix("bring me the "): q["answers"] for q in QUERIES
              if q["type"] == "attribute" and q["text"].startswith("bring me")}


@pytest.fixture(scope="module")
def encoder():
    return ClipEncoder()


@pytest.fixture(scope="module")
def image_vectors(encoder):
    return embed_images(encoder)


@pytest.fixture(scope="module")
def llm():
    llm = OllamaLLM()
    try:
        models = requests.get(f"{llm.base_url}/api/tags", timeout=2).json()["models"]
    except requests.RequestException:
        pytest.skip("Ollama is not running")
    if llm.model not in {m["name"] for m in models}:
        pytest.skip(f"{llm.model} is not pulled")
    return llm


@pytest.fixture
def graph(snapshot, config, encoder, image_vectors):
    """The mock graph with every object embedded from its photo."""
    for object_id, vector in image_vectors.items():
        snapshot.objects[object_id].embedding = vector
    return SemanticGraph.from_snapshot(snapshot, config=config, encoder=encoder)


def labels(matches):
    return [m.obj.label for m in matches]


@pytest.mark.parametrize(
    "query, expected",
    [
        ("blue can", "pepsi"),
        ("white cup", "cup"),
        ("black mug", "mug"),
        ("orange fruit", "orange"),
        ("banana", "banana"),
        ("milk", "milk"),
        ("cereal box", "cereal"),
    ],
)
def test_find(graph, query, expected):
    assert graph.find(query)[0].obj.label == expected


def top1_accuracy(graph, name_weight):
    graph.config.name_weight = name_weight
    hits = {query: graph.find(query, 1) for query in ATTRIBUTES}
    return sum(bool(h) and h[0].obj.label in ATTRIBUTES[q] for q, h in hits.items())


def test_mixing_name_and_appearance_beats_either_alone(graph):
    mixed = top1_accuracy(graph, 0.5)
    assert mixed >= top1_accuracy(graph, 0.0) and mixed >= top1_accuracy(graph, 1.0)


@pytest.mark.xfail(reason="the name pulls 'a drink' towards the cup, and the milk carton fails sim_min")
def test_find_a_drink(graph):
    drinks = {"coca_cola", "pepsi", "milk", "orange_juice", "water_bottle"}
    assert graph.find("a drink")[0].obj.label in drinks


@pytest.mark.xfail(reason="the red mug outscores the coke can: the ambiguity the VLM stage resolves")
def test_find_red_can(graph):
    assert graph.find("red can")[0].obj.label == "coca_cola"


@pytest.mark.xfail(reason="with 60 photos the frying pan clears sim_min for an unrelated query")
def test_unrelated_query_finds_nothing(graph):
    assert graph.find("elephant") == []


def test_room_restricts_candidates(graph):
    matches = graph.select(ParsedQuery(target="drink", room="kitchen"))
    assert matches and all(m.obj.area == "kitchen" for m in matches)


def test_surface_anchor_returns_what_is_on_it(graph):
    matches = graph.select(ParsedQuery(anchor="bed", relation="next_to"))
    assert set(labels(matches)) == {"banana", "book", "pen"}


def test_object_anchor_is_matched_by_name(graph):
    matches = graph.select(ParsedQuery(anchor="coca cola", relation="next_to"))
    fridge = {o.label for o in graph.objects_at("kitchen", "refrigerator")}
    assert set(labels(matches)) == fridge - {"coca_cola"}


def test_anchor_then_target(graph):
    matches = graph.select(ParsedQuery(target="fruit", anchor="counter", relation="on"))
    # Every fruit on the counter, by category too, before anything else on it.
    assert set(labels(matches)[:4]) == {"orange", "apple", "green_apple", "pear"}


def test_parse_extracts_room_in_english(graph, llm):
    graph.llm = llm
    parsed = graph.parse("tráeme la bebida de la cocina")
    assert parsed.room == "kitchen" and parsed.anchor == ""


def test_resolve_relational_command(graph, llm):
    graph.llm = llm
    assert set(labels(graph.resolve("lo que está junto a la cama"))) == {"banana", "book", "pen"}



@pytest.mark.parametrize("command", ["bring me a can that is not red", "tráeme una lata que no sea roja"])
def test_parse_puts_a_negation_in_exclude(graph, llm, command):
    graph.llm = llm
    parsed = graph.parse(command)
    assert parsed.kind == "negation" and "red" in " ".join(parsed.exclude)
    assert "red" not in parsed.target


def test_a_can_that_is_not_red_is_not_the_coke(graph, llm):
    graph.llm = llm
    assert "coca_cola" not in labels(graph.resolve("bring me a can that is not red")[:1])
