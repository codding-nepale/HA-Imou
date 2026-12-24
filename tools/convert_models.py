"""Make the model bundles the integration runs, from the models' own files.

This is run by hand, elsewhere: it needs ``onnx``, ``onnxruntime`` and, for
the liveness models, ``torch``, none of which the integration ships or can
install. See ``tools/README.md``.

Every file it reads from the network is pinned by SHA-256, and every
operating parameter it writes into a bundle's ``meta`` is read from the
model's own source, so that none is typed in from memory.

The graph shaping imports none of those packages, so that the test suite can
feed it graphs built by hand.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import math
import pickle
import re
import sys
import types
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

_VISION = (
    Path(__file__).resolve().parent.parent
    / "custom_components"
    / "imou_vd1_local"
    / "vision"
)


def _vision(module: str) -> Any:
    """A module of the engine, without the integration around it.

    Importing it the usual way runs the integration's ``__init__``, which
    wants Home Assistant, and the machine converting models has none.
    """
    if "_imou_vision" not in sys.modules:
        package = types.ModuleType("_imou_vision")
        package.__path__ = [str(_VISION)]
        sys.modules["_imou_vision"] = package
    return importlib.import_module(f"_imou_vision.{module}")


# The engine's own, so that what is written and what is read cannot differ.
_bundle = _vision("bundle")
_graph = _vision("graph")
Node = _bundle.Node
OPS = _vision("ops").OPS
MIN_OPSET: int = _graph.MIN_OPSET


class ConversionError(Exception):
    """A model that cannot be converted into something that would run right."""


# -- the graph --------------------------------------------------------------


@dataclass
class Converted:
    """A graph in the bundle's own terms, ready to be written."""

    nodes: list[Any]
    weights: dict[str, np.ndarray]
    inputs: list[str]
    outputs: list[str]
    opset: int


def convert_graph(
    graph: Any,
    opset: int,
    *,
    to_array: Callable[[Any], np.ndarray],
    attribute_value: Callable[[Any], Any],
    shapes: dict[str, list[int]],
) -> Converted:
    """Turn an ONNX graph of ``opset`` into one the engine can run.

    ``shapes`` holds what is known of each tensor's size, which only the
    resolving of ``auto_pad`` needs. Whatever cannot be carried over faithfully
    raises ``ConversionError`` and names it.
    """
    nodes, weights, inputs, outputs = _read(graph, to_array, attribute_value)
    nodes = _sorted(nodes, {*inputs, *weights})
    nodes = _modernise(nodes, weights, outputs, opset)
    _resolve_auto_pad(nodes, weights, shapes)
    nodes = _fold_batch_norms(nodes, weights, outputs)
    _refuse_what_cannot_run(nodes)
    # What the nodes now follow: older forms have been rewritten above.
    return Converted(nodes, weights, inputs, outputs, max(opset, MIN_OPSET))


def _read(
    graph: Any,
    to_array: Callable[[Any], np.ndarray],
    attribute_value: Callable[[Any], Any],
) -> tuple[list[Any], dict[str, np.ndarray], list[str], list[str]]:
    weights = {tensor.name: to_array(tensor) for tensor in graph.initializer}
    nodes = []
    for node in graph.node:
        attrs = {a.name: attribute_value(a) for a in node.attribute}
        attrs = {
            key: value.decode() if isinstance(value, bytes) else value
            for key, value in attrs.items()
        }
        op = node.op_type
        if node.domain not in ("", "ai.onnx"):
            # The same name in another domain is another operator.
            op = f"{node.domain}.{op}"
        # ONNX writes an omitted input as "". It keeps its slot here: an
        # operator tells its inputs apart by where they stand.
        inputs = [name or None for name in node.input]
        outputs = list(node.output)
        while outputs and not outputs[-1]:
            outputs.pop()
        if op == "Constant":
            (key, value), = attrs.items()
            if key == "value":
                weights[outputs[0]] = to_array(value)
            elif key in ("value_int", "value_ints"):
                weights[outputs[0]] = np.array(value, dtype=np.int64)
            elif key in ("value_float", "value_floats"):
                weights[outputs[0]] = np.array(value, dtype=np.float32)
            else:
                raise ConversionError(f"Constant holding a {key}")
            continue
        nodes.append(Node(op, inputs, outputs, attrs))
    # Older exports list the initializers as inputs as well.
    inputs = [i.name for i in graph.input if i.name not in weights]
    return nodes, weights, inputs, [o.name for o in graph.output]


def _sorted(nodes: list[Any], available: set[str]) -> list[Any]:
    """``nodes`` so that each comes after those it reads from.

    ``run_graph`` runs them as listed. Those that could run at the same time
    keep the order they came in.
    """
    ordered: list[Any] = []
    waiting = list(nodes)
    available = set(available)
    while waiting:
        later = []
        for node in waiting:
            if all(n is None or n in available for n in node.inputs):
                ordered.append(node)
                available.update(node.outputs)
            else:
                later.append(node)
        if len(later) == len(waiting):
            raise ConversionError(
                "the graph cannot be ordered: a cycle, or an input that "
                f"nothing makes, around {later[0].op} {later[0].outputs}"
            )
        waiting = later
    return ordered


def _modernise(
    nodes: list[Any],
    weights: dict[str, np.ndarray],
    outputs: list[str],
    opset: int,
) -> list[Any]:
    """Rewrite what older opsets said differently, or refuse it by name."""
    kept: list[Any] = []
    renamed: dict[str, str] = {}

    def constant(node: Any, slot: str, value: Any, dtype: type) -> str:
        name = f"{node.outputs[0]}/{slot}"
        weights[name] = np.array(value, dtype=dtype)
        return name

    for node in nodes:
        node.inputs = [renamed.get(n, n) for n in node.inputs]
        if node.op == "Dropout":
            _take_out_dropout(node, weights, outputs, kept, renamed)
            continue
        if node.op == "Softmax" and opset < 13:
            # It used to flatten everything from ``axis`` on, which only for
            # the last axis comes to the same as today's.
            axis = node.attrs.get("axis", 1)
            if axis != -1:
                raise ConversionError(
                    f"Softmax of opset {opset} over axis {axis}"
                )
        elif node.op == "Clip" and {"min", "max"} & node.attrs.keys():
            bounds = [
                None
                if key not in node.attrs
                else constant(node, key, node.attrs.pop(key), np.float32)
                for key in ("min", "max")
            ]
            node.inputs = [node.inputs[0], *bounds]
        elif node.op == "Pad" and "pads" in node.attrs:
            pads = constant(node, "pads", node.attrs.pop("pads"), np.int64)
            value = None
            if "value" in node.attrs:
                value = constant(
                    node, "value", node.attrs.pop("value"), np.float32
                )
            node.inputs = [node.inputs[0], pads, value]
        elif node.op == "Slice" and "starts" in node.attrs:
            node.inputs = [node.inputs[0]] + [
                None
                if key not in node.attrs
                else constant(node, key, node.attrs.pop(key), np.int64)
                for key in ("starts", "ends", "axes")
            ]
        elif node.op == "BatchNormalization":
            if not node.attrs.pop("spatial", 1):
                raise ConversionError(
                    "BatchNormalization that is not spatial (spatial=0)"
                )
            node.attrs.pop("is_test", None)
        kept.append(node)
    return kept


def _take_out_dropout(
    node: Any,
    weights: dict[str, np.ndarray],
    outputs: list[str],
    kept: list[Any],
    renamed: dict[str, str],
) -> None:
    """Join what a Dropout stood between: at inference it changes nothing."""
    training = node.inputs[2] if len(node.inputs) > 2 else None
    if training is not None and (
        training not in weights or bool(weights[training])
    ):
        raise ConversionError("Dropout left in training mode")
    if len(node.outputs) > 1:
        raise ConversionError("Dropout whose mask is read")
    source, result = node.inputs[0], node.outputs[0]
    if result not in outputs:
        renamed[result] = source
        return
    # The graph is asked for this name, so whoever made the input takes it.
    maker = next((n for n in kept if source in n.outputs), None)
    if maker is None or any(source in n.inputs for n in kept) or (
        source in outputs
    ):
        raise ConversionError("Dropout at an output that cannot be joined")
    maker.outputs[maker.outputs.index(source)] = result


def _resolve_auto_pad(
    nodes: list[Any],
    weights: dict[str, np.ndarray],
    shapes: dict[str, list[int]],
) -> None:
    """Write out the pads that ``auto_pad`` leaves to the input's size."""
    for node in nodes:
        if node.op not in ("Conv", "MaxPool", "AveragePool"):
            continue
        mode = node.attrs.pop("auto_pad", "NOTSET")
        if mode == "NOTSET":
            continue
        if mode == "VALID":
            node.attrs["pads"] = [0, 0, 0, 0]
            continue
        if mode not in ("SAME_UPPER", "SAME_LOWER"):
            raise ConversionError(f"{node.op}: auto_pad {mode!r}")
        shape = shapes.get(node.inputs[0])
        if shape is None or len(shape) != 4:
            raise ConversionError(
                f"{node.op}: {mode} needs the shape of {node.inputs[0]!r}, "
                "which is not known"
            )
        kernel = node.attrs.get("kernel_shape")
        if kernel is None:
            kernel = list(weights[node.inputs[1]].shape[2:])
        strides = node.attrs.get("strides", [1, 1])
        dilations = node.attrs.get("dilations", [1, 1])
        before, after = [], []
        for size, side, stride, dilation in zip(
            shape[2:], kernel, strides, dilations
        ):
            total = max(
                (math.ceil(size / stride) - 1) * stride
                + (side - 1) * dilation
                + 1
                - size,
                0,
            )
            # The odd one goes after for UPPER, before for LOWER.
            first = total // 2 if mode == "SAME_UPPER" else total - total // 2
            before.append(first)
            after.append(total - first)
        node.attrs["pads"] = before + after


def _fold_batch_norms(
    nodes: list[Any], weights: dict[str, np.ndarray], outputs: list[str]
) -> list[Any]:
    """Work each BatchNormalization into the Conv that feeds it alone.

    At inference it is one scale and one shift per channel, which the
    convolution's own weights and bias can carry.
    """
    readers = Counter(name for node in nodes for name in node.inputs)
    makers = {name: node for node in nodes for name in node.outputs}
    kept: list[Any] = []
    spent: set[str] = set()
    for node in nodes:
        conv = makers.get(node.inputs[0]) if node.inputs else None
        if not (
            node.op == "BatchNormalization"
            and conv is not None
            and conv.op == "Conv"
            and readers[node.inputs[0]] == 1
            and node.inputs[0] not in outputs
            and len(node.outputs) == 1
            and not node.attrs.get("training_mode", 0)
            and all(name in weights for name in node.inputs[1:])
            and all(n is None or n in weights for n in conv.inputs[1:])
        ):
            kept.append(node)
            continue
        scale, shift, mean, var = (
            weights[name].astype(np.float64) for name in node.inputs[1:]
        )
        factor = scale / np.sqrt(var + node.attrs.get("epsilon", 1e-5))
        kernel = weights[conv.inputs[1]]
        bias_name = conv.inputs[2] if len(conv.inputs) > 2 else None
        bias = 0.0 if bias_name is None else weights[bias_name]
        # New names: a tensor shared with another node must stay as it was.
        folded = [
            f"{node.outputs[0]}/folded_weight",
            f"{node.outputs[0]}/folded_bias",
        ]
        weights[folded[0]] = (kernel * factor[:, None, None, None]).astype(
            np.float32
        )
        weights[folded[1]] = ((bias - mean) * factor + shift).astype(np.float32)
        spent.update(n for n in (*conv.inputs[1:], *node.inputs[1:]) if n)
        conv.inputs = [conv.inputs[0], *folded]
        conv.outputs = node.outputs

    for name in spent - {n for node in kept for n in node.inputs}:
        del weights[name]
    return kept


def _refuse_what_cannot_run(nodes: list[Any]) -> None:
    """Say at once everything the engine lacks for this graph."""
    problems = []
    unknown = sorted({node.op for node in nodes if node.op not in OPS})
    if unknown:
        problems.append(f"unsupported operators: {', '.join(unknown)}")
    for node in nodes:
        if node.op not in ("MaxPool", "AveragePool"):
            continue
        if node.attrs.get("ceil_mode", 0):
            problems.append(f"{node.op} with ceil_mode=1")
        axes = len(node.attrs.get("kernel_shape", (0, 0)))
        if axes != 2:
            problems.append(f"{node.op} over {axes} axes")
        if len(node.outputs) > 1:
            problems.append(f"{node.op}'s Indices output")
    if problems:
        raise ConversionError("; ".join(dict.fromkeys(problems)))


def refuse_final_softmax(converted: Converted) -> None:
    """A liveness model must answer before the softmax, not after.

    ``alive.py`` applies one of its own, and a second raises nothing: it only
    presses every answer towards one third.
    """
    for node in converted.nodes:
        if node.op == "Softmax" and set(node.outputs) & set(converted.outputs):
            raise ConversionError(
                "the model ends in a Softmax, and alive.py applies its own"
            )


# -- meta, read from the models' own sources --------------------------------


def _find(pattern: str, source: str, what: str) -> re.Match[str]:
    match = re.search(pattern, source)
    if match is None:
        raise ConversionError(f"{what} is not where it was in the source")
    return match


def _fixed_size(shape: list[Any]) -> list[int]:
    """``[width, height]`` of an image input ``[n, channels, h, w]``."""
    if len(shape) != 4 or not all(type(s) is int and s > 0 for s in shape):
        raise ConversionError(f"the model has no fixed input shape: {shape}")
    return [shape[3], shape[2]]


def yunet_meta(
    input_shape: list[Any], face_hpp: str, face_detect_cpp: str
) -> dict[str, Any]:
    """YuNet's parameters, as OpenCV's ``FaceDetectorYN`` has them."""
    thresholds = {
        key: float(
            _find(rf"float {key} = ([\d.]+)f", face_hpp, key).group(1)
        )
        for key in ("score_threshold", "nms_threshold")
    }
    strides = _find(r"strides\(\{([^}]*)\}\)", face_detect_cpp, "strides")
    calls = set(re.findall(r"blobFromImage\((.*?)\);", face_detect_cpp))
    # With nothing but the image, OpenCV neither scales, shifts nor swaps.
    if calls != {"pad_image"}:
        raise ConversionError(
            f"OpenCV no longer feeds YuNet raw pixels: {sorted(calls)}"
        )
    return {
        "size": _fixed_size(input_shape),
        "strides": [int(s) for s in strides.group(1).split(",")],
        **thresholds,
        "color_order": "bgr",
    }


def sface_meta(
    input_shape: list[Any], face_recognize_cpp: str
) -> dict[str, Any]:
    """SFace's parameters, as OpenCV's ``FaceRecognizerSF`` has them."""
    # Scale 1 and no mean: the model does its own, in its first two nodes.
    blob = _find(
        r"blobFromImage\(_aligned_img, 1, Size\(\d+, \d+\), "
        r"Scalar\(0, 0, 0\), (true|false), false\)",
        face_recognize_cpp,
        "the call that feeds SFace raw pixels",
    )
    table = _find(
        r"float dst\[5\]\[2\] = \{(.*?)\};",
        face_recognize_cpp,
        "reference_points",
    )
    points = [float(v) for v in re.findall(r"([\d.]+)f", table.group(1))]
    if len(points) != 10:
        raise ConversionError(f"reference_points: {len(points)} numbers")
    return {
        # Already in the order of Face.landmarks: the first is the eye on
        # the picture's left, which is the person's right.
        "reference_points": [points[i : i + 2] for i in range(0, 10, 2)],
        "size": _fixed_size(input_shape),
        # blobFromImage's swapRB, on a frame that is in OpenCV's order.
        "color_order": "rgb" if blob.group(1) == "true" else "bgr",
    }


def liveness_meta(
    filename: str, test_py: str, functional_py: str
) -> dict[str, Any]:
    """A MiniFASNet's parameters, from its file's name and its repository."""
    # As upstream's parse_model_name: "<scale>[_..]_<h>x<w>_<type>.pth".
    parts = filename.split("_")
    height, width = (int(side) for side in parts[-2].split("x"))
    real = _find(
        r"if label == (\d+):\s*\n\s*print\(\"Image '\{\}' is Real Face",
        test_py,
        "real_class",
    )
    # Upstream's own ToTensor, which no longer divides by 255.
    _find(
        r"img = torch\.from_numpy\(pic\.transpose\(\(2, 0, 1\)\)\)\n"
        r"(?:\s*#.*\n)*\s*return img\.float\(\)\n",
        functional_py,
        "the ToTensor that feeds raw pixels",
    )
    return {
        "size": [width, height],
        "crop_scale": float(parts[0]),
        # test.py reads with cv2.imread and converts nothing.
        "color_order": "bgr",
        "real_class": int(real.group(1)),
    }


# -- writing ----------------------------------------------------------------

_FILES = ("graph.json", "weights.npz", "model.onnx")


def write_bundle(
    directory: Path, converted: Converted, meta: dict[str, Any]
) -> None:
    """Write ``graph.json`` and ``weights.npz``, the same bytes every time."""
    directory.mkdir(parents=True, exist_ok=True)
    graph = {
        "format": _bundle.BUNDLE_FORMAT,
        "inputs": converted.inputs,
        "outputs": converted.outputs,
        "meta": {**meta, "opset": int(converted.opset)},
        "nodes": [
            {
                "op": node.op,
                "inputs": node.inputs,
                "outputs": node.outputs,
                "attrs": node.attrs,
            }
            for node in converted.nodes
        ],
    }
    (directory / "graph.json").write_text(
        json.dumps(graph, indent=1) + "\n", encoding="utf-8"
    )
    # The entries carry no time of day, so that the digests recorded in
    # const.py come out the same at every conversion.
    np.savez(
        directory / "weights.npz", allow_pickle=False, **converted.weights
    )


def digests(directory: Path) -> dict[str, dict[str, Any]]:
    """The SHA-256 and size of each of a bundle's files that is there."""
    found = {}
    for filename in _FILES:
        path = directory / filename
        if path.is_file():
            data = path.read_bytes()
            found[filename] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
    return found


def const_snippet(manifest: dict[str, dict[str, dict[str, Any]]]) -> str:
    """The manifest as the ``_RECORDED`` table of ``const.py``."""
    lines = ["_RECORDED: dict[str, dict[str, BundleFile]] = {"]
    for name, files in manifest.items():
        lines.append(f'    "{name}": {{')
        for filename, record in files.items():
            lines += [
                f'        "{filename}": BundleFile(',
                f'            sha256="{record["sha256"]}",',
                f"            size={record['size']},",
                "        ),",
            ]
        lines.append("    },")
    lines.append("}")
    return "\n".join(lines)


# -- what is read from the network ------------------------------------------


@dataclass(frozen=True)
class Source:
    """A file, at a commit or a tag, and what it must be."""

    url: str
    sha256: str


_ZOO = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
)
_OPENCV = (
    "https://raw.githubusercontent.com/opencv/opencv/4.13.0/modules/objdetect/"
)
_SFAS = (
    "https://raw.githubusercontent.com/minivision-ai/Silent-Face-Anti-Spoofing/"
    "b6d5f04ad78778917853b25c778acef6d5626d15/"
)

SOURCES: dict[str, Source] = {
    "yunet": Source(
        _ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "sface": Source(
        _ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
    "face.hpp": Source(
        _OPENCV + "include/opencv2/objdetect/face.hpp",
        "bd6e4500bbfc52b6bd9ceac2f3ba634c1cd918fabbe134bae929aab979bbebdb",
    ),
    "face_detect.cpp": Source(
        _OPENCV + "src/face_detect.cpp",
        "03d1a0c8e9580b2eeb78e42b02aa15564e0e387281c73b93467740dce0ee685d",
    ),
    "face_recognize.cpp": Source(
        _OPENCV + "src/face_recognize.cpp",
        "92bb8b201f2f84c19e5be93495a0c6069f9b32deb78d7c8c3ba24e53e0b3e53e",
    ),
    "MiniFASNet.py": Source(
        _SFAS + "src/model_lib/MiniFASNet.py",
        "e498c4ec5e1ddfaba62b941a126c19d65aa564999f3309661fe43ee8bf38acd7",
    ),
    "test.py": Source(
        _SFAS + "test.py",
        "a6a6f053ac899b22607e7e9220742ce882aa4474e0395eebd5a502f3956b233b",
    ),
    "functional.py": Source(
        _SFAS + "src/data_io/functional.py",
        "8f779a775e01485800368e8a11104c49c8ba602629927e19ea223b74ff946898",
    ),
    "liveness_v2": Source(
        _SFAS + "resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth",
        "a5eb02e1843f19b5386b953cc4c9f011c3f985d0ee2bb9819eea9a142099bec0",
    ),
    "liveness_v1se": Source(
        _SFAS + "resources/anti_spoof_models/4_0_0_80x80_MiniFASNetV1SE.pth",
        "84ee1d37d96894d5e82de5a57df044ef80a58be2b218b5ed7cdfd875ec2f5990",
    ),
}

MODEL_NAMES = ("yunet", "sface", "liveness_v2", "liveness_v1se")


def _filename(source: Source) -> str:
    return source.url.rsplit("/", 1)[-1]


def fetch(source: Source, cache: Path) -> bytes:
    """The content of ``source``, downloaded once and checked at every use.

    The bytes that were checked are what is handed on: reading the file again
    would leave room for another to be put in its place, and some of these
    are run.
    """
    # A directory per file: what is downloaded sits beside nothing else.
    path = cache / source.sha256 / _filename(source)
    if path.is_file():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(source.url) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != source.sha256:
        raise ConversionError(f"{source.url}: digest does not match the pin")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


# All that a MiniFASNet checkpoint, a plain state dict, has to name.
_CHECKPOINT_GLOBALS = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
}


class _Restricted(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _CHECKPOINT_GLOBALS:
            raise pickle.UnpicklingError(
                f"the checkpoint asks for {module}.{name}"
            )
        return super().find_class(module, name)


def restricted_unpickler(file: BinaryIO, **options: Any) -> pickle.Unpickler:
    """An unpickler that runs nothing a state dict has no use for.

    These checkpoints predate torch's zip format, which its ``weights_only``
    loading refuses, and unpickling them freely would run whatever they say.
    """
    return _Restricted(file, **options)


# -- what needs onnx, onnxruntime and torch ---------------------------------


def export_liveness(
    filename: str,
    checkpoint: bytes,
    definitions: bytes,
    size: list[int],
    to: Path,
) -> None:
    """Export a MiniFASNet checkpoint to ``to``, as ONNX, without a softmax."""
    import torch

    module = types.ModuleType("_minifasnet")
    # Run from the bytes whose digest was checked, not through sys.path,
    # which would make every file beside them importable.
    exec(  # noqa: S102
        compile(definitions, "MiniFASNet.py", "exec"), module.__dict__
    )
    # The file is "<...>_<type>.pth", and the last convolution is as large as
    # what is left of the image by then (upstream's get_kernel).
    build = getattr(module, Path(filename).stem.split("_")[-1])
    width, height = size
    model = build(conv6_kernel=((height + 15) // 16, (width + 15) // 16))
    pickles = types.SimpleNamespace(
        __name__="restricted",
        Unpickler=_Restricted,
        load=lambda file, **options: _Restricted(file, **options).load(),
    )
    state = torch.load(
        io.BytesIO(checkpoint),
        map_location="cpu",
        weights_only=False,
        pickle_module=pickles,
    )
    model.load_state_dict(
        {key.removeprefix("module."): value for key, value in state.items()}
    )
    model.eval()
    torch.onnx.export(
        model,
        torch.zeros(1, 3, height, width),
        str(to),
        opset_version=MIN_OPSET,
        input_names=["input"],
        output_names=["logits"],
        # The newer exporter writes this machine's paths into the file.
        dynamo=False,
    )


def _load_onnx(path: Path) -> tuple[Any, int, dict[str, list[Any]]]:
    """The model, its opset, and every shape that can be told in advance."""
    import onnx

    model = onnx.load(str(path))
    opset = next(
        o.version for o in model.opset_import if o.domain in ("", "ai.onnx")
    )
    graph = onnx.shape_inference.infer_shapes(model).graph
    shapes = {
        value.name: [
            d.dim_value if d.HasField("dim_value") else d.dim_param
            for d in value.type.tensor_type.shape.dim
        ]
        for value in (*graph.input, *graph.value_info, *graph.output)
    }
    return model, opset, shapes


def verify(directory: Path, input_shape: list[int]) -> float:
    """Run the bundle and its ``model.onnx`` on the same noise and compare.

    A tensor mixed up by the conversion raises nothing on its own. Returns
    the largest difference between the two.
    """
    import onnxruntime

    bundle = _bundle.load_bundle(directory)
    noise = np.random.default_rng(0).integers(0, 256, input_shape)
    feeds = {bundle.inputs[0]: noise.astype(np.float32)}
    ours = _graph.run_graph(bundle, feeds)
    options = onnxruntime.SessionOptions()
    # Errors only: SFace's export alone raises a warning per initializer.
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession(
        str(directory / "model.onnx"),
        options,
        providers=["CPUExecutionProvider"],
    )
    theirs = dict(zip(bundle.outputs, session.run(bundle.outputs, feeds)))
    largest = 0.0
    for name, expected in theirs.items():
        if ours[name].shape != expected.shape or not np.allclose(
            ours[name], expected, rtol=1e-3, atol=1e-3
        ):
            raise ConversionError(f"output {name!r} differs from onnxruntime's")
        largest = max(largest, float(np.abs(ours[name] - expected).max()))
    return largest


def convert_model(name: str, out: Path, cache: Path) -> None:
    """Write the bundle ``name`` under ``out``, or raise and leave none."""
    directory = out / name
    staging = out / f".{name}"
    # An earlier run's bundle goes first: left there after a failure, it
    # would be listed in the manifest as this run's.
    _discard(directory)
    _discard(staging)
    staging.mkdir(parents=True)
    try:
        _convert_into(name, staging, cache)
        staging.rename(directory)
    finally:
        _discard(staging)


def _discard(directory: Path) -> None:
    """Remove a bundle's directory, touching no file but a bundle's own."""
    if directory.is_dir():
        for filename in _FILES:
            (directory / filename).unlink(missing_ok=True)
        directory.rmdir()


def _convert_into(name: str, staging: Path, cache: Path) -> None:
    from onnx import helper, numpy_helper

    def text(key: str) -> str:
        return fetch(SOURCES[key], cache).decode("utf-8")

    original = fetch(SOURCES[name], cache)
    liveness = name.startswith("liveness")
    if liveness:
        filename = _filename(SOURCES[name])
        meta = liveness_meta(filename, text("test.py"), text("functional.py"))
        export_liveness(
            filename,
            original,
            fetch(SOURCES["MiniFASNet.py"], cache),
            meta["size"],
            staging / "model.onnx",
        )
    else:
        (staging / "model.onnx").write_bytes(original)

    model, opset, shapes = _load_onnx(staging / "model.onnx")
    graph = model.graph
    used = Counter(node.op_type for node in graph.node)
    print(f"{name}: opset {opset}, operators {dict(sorted(used.items()))}")
    converted = convert_graph(
        graph,
        opset,
        to_array=numpy_helper.to_array,
        attribute_value=helper.get_attribute_value,
        shapes=shapes,
    )
    input_shape = shapes[converted.inputs[0]]
    if liveness:
        refuse_final_softmax(converted)
    elif name == "yunet":
        meta = yunet_meta(
            input_shape, text("face.hpp"), text("face_detect.cpp")
        )
    else:
        meta = sface_meta(input_shape, text("face_recognize.cpp"))
    write_bundle(staging, converted, meta)
    difference = verify(staging, input_shape)
    bundled = Counter(node.op for node in converted.nodes)
    print(f"{name}: bundle operators {dict(sorted(bundled.items()))}")
    print(f"{name}: largest difference from onnxruntime {difference:.2g}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="*", help=", ".join(MODEL_NAMES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        help="where downloads are kept (default: <out>/.sources)",
    )
    args = parser.parse_args(argv)
    unknown = set(args.models) - set(MODEL_NAMES)
    if unknown:
        parser.error(f"unknown model: {', '.join(sorted(unknown))}")

    failed = []
    for name in args.models or MODEL_NAMES:
        try:
            convert_model(name, args.out, args.cache or args.out / ".sources")
        except ConversionError as error:
            print(f"{name}: NOT CONVERTED: {error}", file=sys.stderr)
            failed.append(name)

    # Over everything there, so that converting one model keeps the others.
    manifest = {
        name: digests(args.out / name)
        for name in MODEL_NAMES
        if (args.out / name / "graph.json").is_file()
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(const_snippet(manifest))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
