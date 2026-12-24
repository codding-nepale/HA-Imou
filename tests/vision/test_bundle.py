"""The bundle a converted model is read from."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.bundle import load_bundle

FIXTURE_TINY = Path(__file__).parent / "fixtures" / "tiny"


def _write_bundle(directory: Path, **changes: Any) -> None:
    """A sound one-node bundle, with whatever a test wants wrong in it."""
    graph = {
        "format": 1,
        "inputs": ["input"],
        "outputs": ["output"],
        "meta": {},
        "nodes": [
            {"op": "Relu", "inputs": ["input"], "outputs": ["output"], "attrs": {}}
        ],
        **changes,
    }
    (directory / "graph.json").write_text(json.dumps(graph))
    np.savez(directory / "weights.npz")


def test_a_bundle_carries_its_nodes_weights_and_names():
    bundle = load_bundle(FIXTURE_TINY)
    assert [n.op for n in bundle.nodes] == ["Conv", "Relu"]
    assert bundle.inputs == ["input"] and bundle.outputs == ["output"]
    assert bundle.weights["w0"].dtype == np.float32


def test_a_node_keeps_its_wiring_and_attributes():
    conv = load_bundle(FIXTURE_TINY).nodes[0]
    assert conv.inputs == ["input", "w0"] and conv.outputs == ["h0"]
    assert conv.attrs == {"strides": [1, 1], "pads": [0, 0, 0, 0], "group": 1}


def test_the_meta_comes_through_as_it_was_written(tmp_path):
    meta = {"score_threshold": 0.5, "points": [[1.5, 2.0]], "not_yet_known": "x"}
    _write_bundle(tmp_path, meta=meta)
    assert load_bundle(tmp_path).meta == meta


def test_a_bundle_of_an_unknown_format_is_refused(tmp_path):
    _write_bundle(tmp_path, format=99)
    with pytest.raises(ValueError, match="format"):
        load_bundle(tmp_path)


def test_a_node_naming_a_weight_that_is_absent_is_refused(tmp_path):
    _write_bundle(
        tmp_path,
        nodes=[
            {
                "op": "Conv",
                "inputs": ["input", "w_missing"],
                "outputs": ["output"],
                "attrs": {},
            }
        ],
    )
    with pytest.raises(ValueError, match="w_missing"):
        load_bundle(tmp_path)


def test_a_null_input_is_an_omitted_one_and_keeps_its_place(tmp_path):
    inputs = ["input", None, "input"]
    _write_bundle(
        tmp_path,
        nodes=[{"op": "Clip", "inputs": inputs, "outputs": ["output"], "attrs": {}}],
    )
    assert load_bundle(tmp_path).nodes[0].inputs == ["input", None, "input"]


def test_a_node_reading_what_a_later_node_makes_is_refused(tmp_path):
    _write_bundle(
        tmp_path,
        nodes=[
            {"op": "Relu", "inputs": ["h0"], "outputs": ["output"], "attrs": {}},
            {"op": "Relu", "inputs": ["input"], "outputs": ["h0"], "attrs": {}},
        ],
    )
    with pytest.raises(ValueError, match="h0"):
        load_bundle(tmp_path)
