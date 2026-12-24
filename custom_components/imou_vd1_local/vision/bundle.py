"""A converted model: a graph of nodes and the tensors they work with.

Models are not read as ONNX at run time. They are converted ahead of time
into a directory holding ``graph.json``, which describes the nodes, and
``weights.npz``, which holds the tensors, so that reading one asks for
nothing beyond numpy and the standard library.

``meta`` is where a model's operating parameters travel: the detector's
input size and score threshold, the five reference points SFace's faces
are aligned to, the scale each liveness model crops at. The code that runs
a model reads them from there instead of holding numbers of its own, so
the conversion tool must write them. Which keys exist differs from one
model to the next, so loading checks none of them: the mapping is handed on
as it was written.

One key is required of every bundle all the same. ``meta["opset"]`` is the
ONNX opset whose meaning the nodes follow, an int of at least 13, without
which the graph is refused when it is run: before 13 some operators read the
same attributes differently. A model exported at an older one has its nodes
rewritten by the conversion tool.

In a node's ``inputs``, ``null`` stands for an optional input the model left
out, and holds its place so that those after it keep theirs. One in the slot
of an input the operator cannot do without is refused when the graph is run,
as is an attribute whose value is ``null``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

BUNDLE_FORMAT = 1


@dataclass
class Node:
    """One operator, and the names of what it reads and what it makes.

    An optional input the model left out is ``None``, holding its place so
    that those after it are not read as something else.
    """

    op: str
    inputs: list[str | None]
    outputs: list[str]
    attrs: dict[str, Any]


@dataclass
class Bundle:
    """A whole model, its nodes in the order they are to be run."""

    nodes: list[Node]
    weights: dict[str, np.ndarray]
    inputs: list[str]
    outputs: list[str]
    meta: dict[str, Any]


def load_bundle(directory: Path) -> Bundle:
    """Read the bundle in ``directory``, refusing one that cannot be run."""
    graph = json.loads((directory / "graph.json").read_text(encoding="utf-8"))
    # Looked at before anything else: another format may not even have the
    # keys read below.
    if graph.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"unknown bundle format: {graph.get('format')!r}")

    # Pickled objects would run code of the file's choosing, and these files
    # come from elsewhere.
    with np.load(directory / "weights.npz", allow_pickle=False) as archive:
        weights = {name: archive[name] for name in archive.files}

    nodes = [
        Node(node["op"], node["inputs"], node["outputs"], node["attrs"])
        for node in graph["nodes"]
    ]
    # A conversion that lost a tensor or misordered the nodes is said here,
    # by name, rather than surfacing as a KeyError half way through a frame.
    available = {*graph["inputs"], *weights}
    for node in nodes:
        for name in node.inputs:
            if name is not None and name not in available:
                raise ValueError(
                    f"{node.op} node reads {name!r}, which is not a graph "
                    "input, a weight or an earlier node's output"
                )
        available.update(node.outputs)

    return Bundle(nodes, weights, graph["inputs"], graph["outputs"], graph["meta"])
