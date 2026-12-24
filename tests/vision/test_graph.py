"""Running a bundle's nodes, from the feeds to the graph's outputs."""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from custom_components.imou_vd1_local.vision.bundle import Bundle, Node, load_bundle
from custom_components.imou_vd1_local.vision.graph import run_graph
from custom_components.imou_vd1_local.vision.ops import OPS

FIXTURE_TINY = Path(__file__).parent / "fixtures" / "tiny"

# The tiny graph takes each pixel minus its lower right neighbour, then drops
# what is negative: 9-3, 8-4, 2-5 and 3-6.
INPUT = np.array([[[[9, 8, 1], [2, 3, 4], [7, 5, 6]]]], dtype=np.float32)
EXPECTED = [[[[6, 4], [0, 0]]]]


def _array(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def _node(op: str, inputs: list[str | None], *outputs: str) -> Node:
    return Node(op, inputs, list(outputs), {})


def _bundle(
    *nodes: Node,
    outputs: tuple[str, ...] = ("output",),
    weights: dict[str, np.ndarray] | None = None,
    meta: dict[str, Any] | None = None,
) -> Bundle:
    return Bundle(
        list(nodes),
        weights or {},
        ["input"],
        list(outputs),
        {"opset": 13} if meta is None else meta,
    )


def test_the_tiny_graph_produces_its_known_output():
    out = run_graph(load_bundle(FIXTURE_TINY), {"input": INPUT})
    assert list(out) == ["output"]
    assert_allclose(out["output"], EXPECTED, atol=1e-6)


def test_nodes_run_in_the_order_the_bundle_lists_them_not_by_name():
    bundle = _bundle(
        _node("Sub", ["input", "ten"], "z"),
        _node("Mul", ["z", "ten"], "a"),
        _node("Relu", ["a"], "output"),
        weights={"ten": _array(10)},
    )
    out = run_graph(bundle, {"input": _array(12, 7)})
    assert_allclose(out["output"], [20, 0])


def test_an_unknown_operator_names_itself_in_the_error():
    bundle = _bundle(_node("NotAnOp", ["input"], "output"))
    with pytest.raises(ValueError, match="unknown operator 'NotAnOp'"):
        run_graph(bundle, {"input": INPUT})


def test_a_missing_feed_is_refused_by_name():
    # The whole message: without this check a node would complain about
    # "input" too, and matching the name alone could not tell them apart.
    with pytest.raises(ValueError, match="no feed for graph input 'input'"):
        run_graph(load_bundle(FIXTURE_TINY), {})


def test_a_feed_cannot_take_the_place_of_a_weight():
    bundle = _bundle(
        _node("Add", ["input", "w"], "output"), weights={"w": _array(1)}
    )
    out = run_graph(bundle, {"input": _array(2), "w": _array(100)})
    assert_allclose(out["output"], [3])


def test_a_node_reading_what_is_not_there_yet_says_so_by_name():
    bundle = _bundle(
        _node("Relu", ["later"], "output"),
        _node("Relu", ["input"], "later"),
    )
    with pytest.raises(ValueError, match="Relu node reads 'later'"):
        run_graph(bundle, {"input": INPUT})


def test_a_feed_that_is_null_is_refused_by_name():
    # Passed on, it would read as an optional input the model left out.
    bundle = _bundle(
        _node("Clip", ["zero", "input"], "output"), weights={"zero": _array(0)}
    )
    with pytest.raises(ValueError, match="'input'"):
        run_graph(bundle, {"input": None})


def test_an_omitted_input_keeps_its_place():
    # Clip's inputs are x, low, high. With the gap closed up, the 4 would be
    # read as the lower bound and give [4, 4, 9].
    bundle = _bundle(
        _node("Clip", ["input", None, "high"], "output"),
        weights={"high": _array(4)},
    )
    out = run_graph(bundle, {"input": _array(-5, 1, 9)})
    assert_allclose(out["output"], [-5, 1, 4])


@pytest.mark.parametrize(
    ("meta", "found"),
    [({}, "None"), ({"opset": 12}, "12"), ({"opset": "13"}, "'13'")],
)
def test_a_bundle_below_opset_13_or_without_one_is_refused(meta, found):
    bundle = _bundle(_node("Relu", ["input"], "output"), meta=meta)
    with pytest.raises(ValueError, match=f"found {found}$"):
        run_graph(bundle, {"input": INPUT})


def test_an_opset_above_13_is_run():
    bundle = _bundle(_node("Relu", ["input"], "output"), meta={"opset": 17})
    out = run_graph(bundle, {"input": _array(-1, 2)})
    assert_allclose(out["output"], [0, 2])


def test_a_graph_output_nothing_produces_is_refused_by_name():
    bundle = _bundle(
        _node("Relu", ["input"], "renamed"), outputs=("renamed", "output")
    )
    with pytest.raises(ValueError, match="graph output 'output'"):
        run_graph(bundle, {"input": INPUT})


def test_a_graph_output_may_be_a_weight_or_a_feed():
    # Each is read by a node too, so letting go of what is read for the last
    # time must still spare it.
    bundle = _bundle(
        _node("Add", ["input", "w"], "sum"),
        outputs=("input", "w", "sum"),
        weights={"w": _array(1)},
    )
    out = run_graph(bundle, {"input": _array(2)})
    assert_allclose(out["input"], [2])
    assert_allclose(out["w"], [1])
    assert_allclose(out["sum"], [3])


def test_a_graph_output_that_a_later_node_reads_is_still_returned():
    bundle = _bundle(
        _node("Add", ["input", "input"], "double"),
        _node("Add", ["double", "input"], "triple"),
        outputs=("double", "triple"),
    )
    out = run_graph(bundle, {"input": _array(5)})
    assert_allclose(out["double"], [10])
    assert_allclose(out["triple"], [15])


def test_an_intermediate_two_nodes_read_outlasts_the_first_of_them():
    bundle = _bundle(
        _node("Add", ["input", "input"], "h"),
        _node("Relu", ["h"], "first"),
        _node("Add", ["first", "h"], "output"),
    )
    out = run_graph(bundle, {"input": _array(3)})
    assert_allclose(out["output"], [12])


def test_an_operator_with_fewer_results_than_the_node_declares_is_refused():
    node = Node(
        "MaxPool", ["input"], ["output", "indices"], {"kernel_shape": [2, 2]}
    )
    with pytest.raises(
        ValueError,
        match=r"MaxPool node \['output', 'indices'\] declares 2 output\(s\) "
        "but the operator returned 1",
    ):
        run_graph(_bundle(node), {"input": INPUT})


def _two_results(x: np.ndarray, *, attrs: dict) -> tuple[np.ndarray, np.ndarray]:
    return x + 1, x - 1


def test_each_of_several_results_goes_to_its_own_name(monkeypatch):
    monkeypatch.setitem(OPS, "Two", _two_results)
    bundle = _bundle(
        _node("Two", ["input"], "more", "less"), outputs=("more", "less")
    )
    out = run_graph(bundle, {"input": _array(5)})
    assert_allclose(out["more"], [6])
    assert_allclose(out["less"], [4])


def test_an_operator_with_more_results_than_the_node_declares_is_refused(
    monkeypatch,
):
    monkeypatch.setitem(OPS, "Two", _two_results)
    bundle = _bundle(_node("Two", ["input"], "output"))
    with pytest.raises(ValueError, match=r"declares 1 output\(s\).*returned 2"):
        run_graph(bundle, {"input": INPUT})


def test_an_intermediate_is_released_once_nothing_needs_it(monkeypatch):
    # Looked at from inside later nodes: once run_graph has returned, its
    # locals are gone and everything looks released whatever it did. Only weak
    # references are kept here, so that the test holds nothing alive itself.
    made: list[weakref.ref] = []
    alive: list[list[bool]] = []

    def watched(*inputs: np.ndarray, attrs: dict) -> np.ndarray:
        alive.append([ref() is not None for ref in made])
        result = inputs[0] + 1
        made.append(weakref.ref(result))
        return result

    monkeypatch.setitem(OPS, "Watched", watched)
    bundle = _bundle(
        _node("Watched", ["input"], "large"),
        _node("Watched", ["input"], "never_read"),
        _node("Watched", ["large"], "small"),
        _node("Watched", ["small"], "next"),
        _node("Watched", ["next"], "output"),
    )
    out = run_graph(bundle, {"input": np.zeros(1000, dtype=np.float32)})

    # One row per node, one entry per array made before it: large, never_read,
    # small, next.
    assert alive == [
        [],
        [True],
        # never_read is already gone: nothing was ever going to ask for it.
        [True, False],
        [False, False, True],
        [False, False, False, True],
    ]
    assert_allclose(out["output"], np.full(1000, 4))
