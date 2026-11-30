"""M3: negated commands keep what they exclude out of the answer. No models needed."""

from core.config import SemanticMapConfig
from core.graph import PARSE_SCHEMA, SemanticGraph
from core.types import ParsedQuery
from tests.fakes import BagOfWordsEncoder, ScriptedParser, toy_snapshot

CANS = ["red_can", "blue_can", "red_mug", "black_mug", "white_mug"]


def graph_of(labels, llm=None):
    return SemanticGraph.from_snapshot(
        toy_snapshot(labels), config=SemanticMapConfig(), encoder=BagOfWordsEncoder(), llm=llm
    )


def labels(matches):
    return [m.obj.label for m in matches]


def test_schema_requires_an_exclusion_list():
    assert "exclude" in PARSE_SCHEMA["required"]
    assert PARSE_SCHEMA["properties"]["exclude"]["type"] == "array"


def test_kind_is_read_from_the_parse():
    assert ParsedQuery(target="can", exclude=["red can"]).kind == "negation"
    assert ParsedQuery(target="mug", anchor="table", relation="on").kind == "spatial"
    assert ParsedQuery(target="mug", room="kitchen").kind == "room"
    assert ParsedQuery(target="red can").kind == "object"


def test_without_exclusion_the_red_can_can_win():
    graph = graph_of(CANS)
    assert "red_can" in labels(graph.select(ParsedQuery(target="can")))


def test_a_can_that_is_not_red_is_the_blue_one():
    graph = graph_of(CANS)
    assert labels(graph.select(ParsedQuery(target="can", exclude=["red can"]))) == ["blue_can"]


def test_a_mug_that_is_not_black_keeps_the_other_mugs():
    graph = graph_of(CANS)
    found = labels(graph.select(ParsedQuery(target="mug", exclude=["black mug"])))
    assert "black_mug" not in found and {"red_mug", "white_mug"} <= set(found)


def test_exclusion_also_shrinks_the_conformal_set():
    graph = graph_of(CANS)
    graph.config.set_method, graph.config.conformal_cutoff = "threshold", float("inf")
    kept = labels(graph.candidates(ParsedQuery(target="can", exclude=["red can"])))
    assert "red_can" not in kept


def test_excluding_everything_finds_nothing():
    graph = graph_of(["red_can"])
    assert graph.select(ParsedQuery(target="can", exclude=["red can"])) == []


def test_parse_keeps_the_exclusion_and_drops_blanks():
    llm = ScriptedParser({"bring me a can that is not red": {"target": "can", "exclude": ["red can", " "]}})
    graph = graph_of(CANS, llm)
    assert graph.parse("bring me a can that is not red") == ParsedQuery(target="can", exclude=["red can"])


def test_without_an_encoder_exclusion_matches_labels(graph):
    cola = ParsedQuery(target="", exclude=["coca_cola"])
    assert "coca_cola" not in labels(graph.select(cola))