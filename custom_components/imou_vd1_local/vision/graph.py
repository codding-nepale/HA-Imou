"""Running a converted model's graph, one node after another."""

from __future__ import annotations

import numpy as np

from .bundle import Bundle
from .ops import OPS

# The ONNX opset the operators are written against. It has to be checked for
# the model as a whole: before 13, Softmax gave the same ``axis`` key another
# meaning, which no look at a node's attributes can tell apart.
MIN_OPSET = 13


def run_graph(
    bundle: Bundle, feeds: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Run ``bundle`` on ``feeds`` and return the graph's outputs by name.

    Nodes run in the order the bundle lists them, which the conversion has
    sorted. Each tensor made on the way is let go after the last node that
    reads it: these models would otherwise hold tens of megabytes of
    activations until the end of the run.
    """
    opset = bundle.meta.get("opset")
    if not isinstance(opset, int) or opset < MIN_OPSET:
        raise ValueError(
            f"the bundle must name an opset of at least {MIN_OPSET}, found {opset!r}"
        )
    for name in bundle.inputs:
        # None would reach an operator as an input the model left out.
        if feeds.get(name) is None:
            raise ValueError(f"no feed for graph input {name!r}")

    # Only the declared inputs are taken from the feeds, so that a stray one
    # cannot stand in for a weight.
    values = {**bundle.weights, **{name: feeds[name] for name in bundle.inputs}}
    last_read = {
        name: index
        for index, node in enumerate(bundle.nodes)
        for name in node.inputs
    }

    for index, node in enumerate(bundle.nodes):
        if node.op not in OPS:
            raise ValueError(f"unknown operator {node.op!r}")
        for name in node.inputs:
            if name is not None and name not in values:
                raise ValueError(
                    f"{node.op} node reads {name!r}, which nothing has made yet"
                )

        # An omitted input is passed as None rather than skipped, since an
        # operator tells its inputs apart by position.
        result = OPS[node.op](
            *(None if name is None else values[name] for name in node.inputs),
            attrs=node.attrs,
        )
        results = result if isinstance(result, tuple) else (result,)
        # The operators cannot see this. Left alone, a MaxPool that declares
        # its indices too would hand one tensor to the wrong name.
        if len(results) != len(node.outputs):
            raise ValueError(
                f"{node.op} node {node.outputs} declares {len(node.outputs)} "
                f"output(s) but the operator returned {len(results)}"
            )
        values.update(zip(node.outputs, results))
        # Otherwise these would keep a tensor alive into the next node.
        del result, results

        # What this node was the last to read, or made for nobody to read.
        for name in (*node.inputs, *node.outputs):
            if name not in bundle.outputs and last_read.get(name, index) <= index:
                values.pop(name, None)

    for name in bundle.outputs:
        if name not in values:
            raise ValueError(f"graph output {name!r} was not made by any node")
    return {name: values[name] for name in bundle.outputs}
