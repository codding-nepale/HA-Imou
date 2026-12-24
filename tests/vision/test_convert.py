"""The conversion tool's graph shaping, on hand-built ONNX-like structures.

The tool itself runs elsewhere, with ``onnx`` installed. Nothing here may
import it: what is tested is what the tool does to a graph once it has one.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import sys
import zipfile
from types import SimpleNamespace as NS

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.bundle import load_bundle
from custom_components.imou_vd1_local.vision.graph import run_graph
from tools import convert_models as convert

# -- hand-built graphs ------------------------------------------------------


def _node(op, inputs, outputs, domain="", **attrs):
    return NS(
        op_type=op,
        domain=domain,
        input=list(inputs),
        output=list(outputs),
        attribute=[NS(name=key, value=value) for key, value in attrs.items()],
    )


def _graph(nodes, weights=None, inputs=("x",), outputs=("y",)):
    weights = weights or {}
    return NS(
        node=list(nodes),
        initializer=[NS(name=k, array=v) for k, v in weights.items()],
        input=[NS(name=name) for name in inputs],
        output=[NS(name=name) for name in outputs],
    )


def _convert(graph, opset=13, shapes=None):
    return convert.convert_graph(
        graph,
        opset,
        to_array=lambda tensor: tensor.array,
        attribute_value=lambda attribute: attribute.value,
        shapes=shapes or {},
    )


def _run(converted, tmp_path, x):
    convert.write_bundle(tmp_path, converted, {"opset": converted.opset})
    bundle = load_bundle(tmp_path)
    return run_graph(bundle, {bundle.inputs[0]: x})[bundle.outputs[0]]


def _floats(*values):
    return np.array(values, dtype=np.float32)


# -- reading and ordering ---------------------------------------------------


def test_nodes_come_out_topologically_sorted():
    graph = _graph(
        [
            _node("Relu", ["b"], ["y"]),
            _node("Add", ["a", "x"], ["b"]),
            _node("Relu", ["x"], ["a"]),
        ]
    )

    converted = _convert(graph)

    assert [node.outputs[0] for node in converted.nodes] == ["a", "b", "y"]


def test_a_graph_that_goes_round_in_a_circle_is_refused():
    graph = _graph(
        [_node("Add", ["x", "b"], ["y"]), _node("Relu", ["y"], ["b"])]
    )

    with pytest.raises(convert.ConversionError, match="cannot be ordered"):
        _convert(graph)


def test_every_initializer_lands_in_the_weights_mapping():
    graph = _graph(
        [
            _node("Constant", [], ["c"], value=NS(array=_floats(3))),
            _node("Add", ["x", "w"], ["a"]),
            _node("Add", ["a", "c"], ["y"]),
        ],
        weights={"w": _floats(1, 2), "unread": _floats(5)},
        # Older exports list their initializers among the inputs too.
        inputs=("x", "w"),
    )

    converted = _convert(graph)

    assert set(converted.weights) == {"w", "unread", "c"}
    np.testing.assert_array_equal(converted.weights["c"], _floats(3))
    assert converted.inputs == ["x"]
    assert [node.op for node in converted.nodes] == ["Add", "Add"]


def test_an_unsupported_operator_is_named_rather_than_skipped():
    graph = _graph(
        [
            _node("LRN", ["x"], ["a"]),
            _node("Relu", ["a"], ["b"], domain="com.example"),
            _node("NonZero", ["b"], ["y"]),
        ],
    )

    with pytest.raises(convert.ConversionError) as error:
        _convert(graph)

    assert "unsupported operators: LRN, NonZero, com.example.Relu" in str(
        error.value
    )


def test_an_omitted_input_is_written_as_null_and_keeps_its_place(tmp_path):
    graph = _graph(
        [_node("Clip", ["x", "", "high"], ["y"])],
        weights={"high": np.float32(2)},
    )

    converted = _convert(graph)

    assert converted.nodes[0].inputs == ["x", None, "high"]
    # Had the empty slot been dropped, 2 would now be the lower bound.
    np.testing.assert_array_equal(
        _run(converted, tmp_path, _floats(-5, 5)), _floats(-5, 2)
    )
    written = json.loads((tmp_path / "graph.json").read_text())
    assert written["nodes"][0]["inputs"] == ["x", None, "high"]


def test_the_empty_roi_of_an_old_resize_is_written_and_run(tmp_path):
    # As YuNet has it: an initializer of no values in the slot ahead of the
    # scales, which has to come back from weights.npz still empty.
    graph = _graph(
        [
            _node(
                "Resize",
                ["x", "roi", "scales"],
                ["y"],
                mode=b"nearest",
                coordinate_transformation_mode=b"asymmetric",
                nearest_mode=b"floor",
                cubic_coeff_a=-0.75,
            )
        ],
        weights={"roi": _floats(), "scales": _floats(1, 1, 1, 2)},
    )

    converted = _convert(graph, opset=11)

    np.testing.assert_array_equal(
        _run(converted, tmp_path, _floats(3, 4).reshape(1, 1, 1, 2)),
        _floats(3, 3, 4, 4).reshape(1, 1, 1, 4),
    )


# -- auto_pad ---------------------------------------------------------------


def _pool(auto_pad, **attrs):
    return _graph(
        [
            _node(
                "MaxPool",
                ["x"],
                ["y"],
                auto_pad=auto_pad,
                kernel_shape=[3, 3],
                strides=[2, 2],
                **attrs,
            )
        ]
    )


def test_an_auto_pad_of_notset_is_dropped():
    converted = _convert(_pool(b"NOTSET"))

    assert "auto_pad" not in converted.nodes[0].attrs
    assert "pads" not in converted.nodes[0].attrs


# Height 6 needs one row of padding and width 5 two columns: the two SAME
# forms differ only in where the odd row goes.
@pytest.mark.parametrize(
    ("auto_pad", "pads"),
    [
        (b"SAME_UPPER", [0, 1, 1, 1]),
        (b"SAME_LOWER", [1, 1, 0, 1]),
        (b"VALID", [0, 0, 0, 0]),
    ],
)
def test_auto_pad_becomes_explicit_pads(auto_pad, pads):
    converted = _convert(_pool(auto_pad), shapes={"x": [1, 1, 6, 5]})

    assert converted.nodes[0].attrs["pads"] == pads
    assert "auto_pad" not in converted.nodes[0].attrs


def test_same_padding_of_a_convolution_counts_its_dilated_kernel():
    graph = _graph(
        [_node("Conv", ["x", "w"], ["y"], auto_pad=b"SAME_UPPER",
               dilations=[2, 1])],
        weights={"w": np.ones((1, 1, 3, 3), np.float32)},
    )

    converted = _convert(graph, shapes={"x": [1, 1, 6, 5]})

    # A 3 x 3 kernel dilated twice downwards spans 5 rows and 3 columns.
    assert converted.nodes[0].attrs["pads"] == [2, 1, 2, 1]


def test_same_padding_without_a_known_input_size_is_refused():
    with pytest.raises(convert.ConversionError, match="shape of 'x'"):
        _convert(_pool(b"SAME_UPPER"))


# -- folding BatchNormalization ---------------------------------------------


def _conv_bn(*, bias=True, extra=(), outputs=("y",)):
    weights = {
        "w": np.arange(1, 9, dtype=np.float32).reshape(2, 1, 2, 2),
        "scale": _floats(2, 3),
        "shift": _floats(5, -7),
        "mean": _floats(1, 4),
        "var": _floats(0.5, 2),
    }
    inputs = ["x", "w"]
    if bias:
        weights["b"] = _floats(10, -20)
        inputs.append("b")
    return _graph(
        [
            _node("Conv", inputs, ["c"]),
            # So large an epsilon that leaving it out would show.
            _node(
                "BatchNormalization",
                ["c", "scale", "shift", "mean", "var"],
                ["y"],
                epsilon=0.5,
            ),
            *extra,
        ],
        weights=weights,
        outputs=outputs,
    )


def _expected(x, bias):
    patches = np.lib.stride_tricks.sliding_window_view(x[0, 0], (2, 2))
    kernels = np.arange(1, 9, dtype=np.float64).reshape(2, 2, 2)
    out = np.einsum("yxij,cij->cyx", patches, kernels)
    if bias:
        out += np.array([10, -20]).reshape(2, 1, 1)
    out -= np.array([1, 4]).reshape(2, 1, 1)
    out *= (np.array([2, 3]) / np.sqrt(np.array([0.5, 2]) + 0.5)).reshape(
        2, 1, 1
    )
    return out + np.array([5, -7]).reshape(2, 1, 1)


@pytest.mark.parametrize("bias", [True, False])
def test_a_batch_normalization_is_folded_into_its_convolution(tmp_path, bias):
    x = np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3)

    converted = _convert(_conv_bn(bias=bias))

    assert [node.op for node in converted.nodes] == ["Conv"]
    assert converted.nodes[0].outputs == ["y"]
    # What only the fold used is gone; nothing else is carried twice.
    assert len(converted.weights) == 2
    np.testing.assert_allclose(
        _run(converted, tmp_path, x)[0], _expected(x, bias), rtol=1e-5
    )


def test_a_convolution_somebody_else_reads_is_left_alone():
    graph = _conv_bn(extra=[_node("Relu", ["c"], ["z"])], outputs=("y", "z"))

    converted = _convert(graph)

    assert [node.op for node in converted.nodes] == [
        "Conv",
        "BatchNormalization",
        "Relu",
    ]


def test_a_convolution_that_is_itself_an_output_is_left_alone():
    converted = _convert(_conv_bn(outputs=("y", "c")))

    assert [node.op for node in converted.nodes] == [
        "Conv",
        "BatchNormalization",
    ]


# -- older attribute forms --------------------------------------------------


def test_an_old_clip_has_its_bounds_made_inputs(tmp_path):
    converted = _convert(
        _graph([_node("Clip", ["x"], ["y"], min=-1.0, max=2.0)]), opset=10
    )

    assert converted.nodes[0].attrs == {}
    assert converted.opset == 13
    np.testing.assert_array_equal(
        _run(converted, tmp_path, _floats(-5, 0, 5)), _floats(-1, 0, 2)
    )


def test_an_old_pad_has_its_pads_and_value_made_inputs(tmp_path):
    converted = _convert(
        _graph(
            [_node("Pad", ["x"], ["y"], pads=[1, 2], value=9.0,
                   mode=b"constant")]
        ),
        opset=10,
    )

    assert converted.nodes[0].attrs == {"mode": "constant"}
    np.testing.assert_array_equal(
        _run(converted, tmp_path, _floats(4)), _floats(9, 4, 9, 9)
    )


def test_an_old_slice_has_its_bounds_made_inputs(tmp_path):
    converted = _convert(
        _graph([_node("Slice", ["x"], ["y"], starts=[1], ends=[3], axes=[1])]),
        opset=9,
    )

    x = np.arange(8, dtype=np.float32).reshape(2, 4)
    np.testing.assert_array_equal(
        _run(converted, tmp_path, x), _floats([1, 2], [5, 6])
    )


def test_a_dropout_is_taken_out_of_the_graph():
    graph = _graph(
        [
            _node("Relu", ["x"], ["a"]),
            _node("Dropout", ["a"], ["d"], ratio=0.4),
            _node("Relu", ["d"], ["y"]),
        ]
    )

    converted = _convert(graph, opset=11)

    assert [node.op for node in converted.nodes] == ["Relu", "Relu"]
    assert converted.nodes[1].inputs == ["a"]


def test_a_dropout_that_ends_the_graph_hands_its_name_back():
    graph = _graph(
        [_node("Relu", ["x"], ["a"]), _node("Dropout", ["a"], ["y"])]
    )

    converted = _convert(graph, opset=11)

    assert [node.outputs for node in converted.nodes] == [["y"]]


def test_a_dropout_left_in_training_mode_is_refused():
    graph = _graph(
        [_node("Dropout", ["x", "", "training"], ["y"])],
        weights={"training": np.array(True)},
    )

    with pytest.raises(convert.ConversionError, match="training mode"):
        _convert(graph)


def test_an_old_softmax_over_anything_but_the_last_axis_is_refused():
    graph = _graph([_node("Softmax", ["x"], ["y"], axis=1)])

    with pytest.raises(convert.ConversionError, match="Softmax of opset 11"):
        _convert(graph, opset=11)
    assert _convert(graph, opset=13).nodes[0].attrs == {"axis": 1}


def test_an_old_batch_normalization_that_is_not_spatial_is_refused():
    graph = _graph(
        [_node("BatchNormalization", list("xsbmv"), ["y"], spatial=0)],
        weights={name: _floats(1) for name in "sbmv"},
    )

    with pytest.raises(convert.ConversionError, match="spatial"):
        _convert(graph, opset=8)


@pytest.mark.parametrize(
    ("node", "said"),
    [
        (
            _node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], ceil_mode=1),
            "MaxPool with ceil_mode=1",
        ),
        (
            _node("AveragePool", ["x"], ["y"], kernel_shape=[2, 2, 2]),
            "AveragePool over 3 axes",
        ),
        (
            _node("MaxPool", ["x"], ["y", "where"], kernel_shape=[2, 2]),
            "MaxPool's Indices",
        ),
    ],
)
def test_a_pooling_the_engine_cannot_do_is_named(node, said):
    with pytest.raises(convert.ConversionError, match=said):
        _convert(_graph([node]))


# -- meta, from the models' own sources -------------------------------------

# Lines copied from the pinned sources the tool reads.
FACE_HPP = """
    CV_WRAP static Ptr<FaceDetectorYN> create(CV_WRAP_FILE_PATH const String& model,
                                              float score_threshold = 0.9f,
                                              float nms_threshold = 0.3f,
"""
FACE_DETECT = """
                       :divisor(32),
                       strides({8, 16, 32})
            input_blob = dnn::blobFromImage(pad_image);
            input_blob = dnn::blobFromImage(pad_image);
"""
FACE_RECOGNIZE = """
        Mat inputBolb = dnn::blobFromImage(_aligned_img, 1, Size(112, 112), Scalar(0, 0, 0), true, false);
        float dst[5][2] = { {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, {56.0252f, 71.7366f}, {41.5493f, 92.3655f}, {70.7299f, 92.2041f} };
"""
TEST_PY = """
    label = np.argmax(prediction)
    value = prediction[0][label]/2
    if label == 1:
        print("Image '{}' is Real Face. Score: {:.2f}.".format(image_name, value))
"""
FUNCTIONAL = """
        img = torch.from_numpy(pic.transpose((2, 0, 1)))
        # backward compatibility
        # return img.float().div(255)  modify by zkx
        return img.float()
"""


def test_the_reference_points_and_crop_scale_reach_the_meta(tmp_path):
    sface = convert.sface_meta([1, 3, 112, 112], FACE_RECOGNIZE)
    liveness = convert.liveness_meta(
        "4_0_0_80x80_MiniFASNetV1SE.pth", TEST_PY, FUNCTIONAL
    )

    assert sface == {
        # Right eye, left eye, nose, right and left mouth corners, the
        # person's own: the order of Face.landmarks.
        "reference_points": [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        "size": [112, 112],
        "color_order": "rgb",
    }
    assert liveness == {
        "size": [80, 80],
        "crop_scale": 4.0,
        "color_order": "bgr",
        "real_class": 1,
    }
    assert type(liveness["real_class"]) is int
    converted = _convert(_graph([_node("Relu", ["x"], ["y"])]), opset=11)
    convert.write_bundle(tmp_path, converted, sface)
    meta = load_bundle(tmp_path).meta
    assert meta["reference_points"] == sface["reference_points"]
    assert type(meta["opset"]) is int and meta["opset"] == 13


def test_a_liveness_size_is_read_as_height_by_width():
    meta = convert.liveness_meta(
        "2.7_80x60_MiniFASNetV2.pth", TEST_PY, FUNCTIONAL
    )

    assert meta["size"] == [60, 80]
    assert meta["crop_scale"] == 2.7


def test_the_detector_meta_is_read_from_opencv():
    meta = convert.yunet_meta([1, 3, 320, 640], FACE_HPP, FACE_DETECT)

    assert meta == {
        "size": [640, 320],
        "strides": [8, 16, 32],
        "score_threshold": 0.9,
        "nms_threshold": 0.3,
        "color_order": "bgr",
    }


def test_a_model_of_no_fixed_size_is_refused():
    with pytest.raises(convert.ConversionError, match="fixed input shape"):
        convert.yunet_meta([1, 3, "height", "width"], FACE_HPP, FACE_DETECT)


@pytest.mark.parametrize(
    "call",
    [
        "blobFromImage(_aligned_img, 1.0 / 128, Size(112, 112), Scalar(0, 0, 0), true, false)",
        "blobFromImage(_aligned_img, 1, Size(112, 112), Scalar(127, 127, 127), true, false)",
    ],
    ids=["scaled", "mean taken off"],
)
def test_pixels_that_are_no_longer_fed_raw_are_refused(call):
    source = FACE_RECOGNIZE.replace(
        "blobFromImage(_aligned_img, 1, Size(112, 112), Scalar(0, 0, 0), true, false)",
        call,
    )

    with pytest.raises(convert.ConversionError, match="raw pixels"):
        convert.sface_meta([1, 3, 112, 112], source)


def test_liveness_pixels_divided_by_255_are_refused():
    source = FUNCTIONAL.replace(
        "        return img.float()\n", "        return img.float().div(255)\n"
    )

    with pytest.raises(convert.ConversionError, match="raw pixels"):
        convert.liveness_meta("2.7_80x80_MiniFASNetV2.pth", TEST_PY, source)


def test_a_source_that_no_longer_says_what_was_read_is_refused():
    with pytest.raises(convert.ConversionError, match="score_threshold"):
        convert.yunet_meta([1, 3, 640, 640], "", FACE_DETECT)


@pytest.mark.parametrize(
    "source",
    [
        "blobFromImage(pad_image, 1.0 / 128);",
        "blobFromImage(pad_image); blobFromImage(pad_image, 1, Size(), 127);",
        "",
    ],
    ids=["scaled", "one call of two", "no call at all"],
)
def test_detector_pixels_that_are_no_longer_fed_raw_are_refused(source):
    changed = "strides({8, 16, 32})\n" + source

    with pytest.raises(convert.ConversionError, match="raw pixels"):
        convert.yunet_meta([1, 3, 640, 640], FACE_HPP, changed)


def test_a_liveness_graph_ending_in_a_softmax_is_refused():
    graph = _graph(
        [_node("Relu", ["x"], ["a"]), _node("Softmax", ["a"], ["y"])]
    )

    with pytest.raises(convert.ConversionError, match="applies its own"):
        convert.refuse_final_softmax(_convert(graph))


# -- writing, and what is fetched -------------------------------------------


def test_the_same_model_is_written_to_the_same_bytes(tmp_path):
    converted = _convert(
        _graph([_node("Add", ["x", "/w"], ["y"])], {"/w": np.float32(1)})
    )

    convert.write_bundle(tmp_path, converted, {})

    with zipfile.ZipFile(tmp_path / "weights.npz") as archive:
        # A date of the day would give a new digest at every conversion.
        assert [i.date_time for i in archive.infolist()] == [
            (1980, 1, 1, 0, 0, 0)
        ]
    assert load_bundle(tmp_path).weights["/w"].shape == ()


def test_the_manifest_records_each_files_digest_and_size(tmp_path):
    (tmp_path / "graph.json").write_bytes(b"abc")

    recorded = convert.digests(tmp_path)

    assert recorded == {
        "graph.json": {"sha256": hashlib.sha256(b"abc").hexdigest(), "size": 3}
    }
    assert (
        f'BundleFile(\n            sha256="{hashlib.sha256(b"abc").hexdigest()}"'
        in convert.const_snippet({"yunet": recorded})
    )


def test_a_download_that_is_not_what_was_pinned_is_not_kept(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        convert.urllib.request, "urlopen", lambda url: io.BytesIO(b"other")
    )
    source = convert.Source("https://example.invalid/f.py", "0" * 64)

    with pytest.raises(convert.ConversionError, match="digest"):
        convert.fetch(source, tmp_path)

    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


def test_what_was_checked_is_what_is_handed_on(tmp_path, monkeypatch):
    monkeypatch.setattr(
        convert.urllib.request, "urlopen", lambda url: io.BytesIO(b"pinned")
    )
    source = convert.Source(
        "https://example.invalid/f.py", hashlib.sha256(b"pinned").hexdigest()
    )
    assert convert.fetch(source, tmp_path) == b"pinned"

    # A kept file is checked again: swapped, it is not handed on.
    (tmp_path / source.sha256 / "f.py").write_bytes(b"swapped")
    with pytest.raises(convert.ConversionError, match="digest"):
        convert.fetch(source, tmp_path)


class _Runs:
    def __reduce__(self):
        return (print, ("a checkpoint ran this",))


def test_a_checkpoint_may_not_run_code_of_its_choosing(capsys):
    unpickler = convert.restricted_unpickler(io.BytesIO(pickle.dumps(_Runs())))

    with pytest.raises(pickle.UnpicklingError, match="print"):
        unpickler.load()

    assert capsys.readouterr().out == ""


# -- the command line, with what it cannot import stood in for -----------------


def test_a_failed_conversion_leaves_no_bundle_an_earlier_one_included(
    tmp_path, monkeypatch
):
    onnx = NS(helper=None, numpy_helper=None)
    monkeypatch.setitem(sys.modules, "onnx", onnx)
    monkeypatch.setattr(convert, "fetch", lambda *_: b"model")

    def refuse(path):
        raise convert.ConversionError("no")

    monkeypatch.setattr(convert, "_load_onnx", refuse)
    out = tmp_path / "out"
    (out / "sface").mkdir(parents=True)
    (out / "sface" / "graph.json").write_text("from an earlier run")

    with pytest.raises(convert.ConversionError, match="^no$"):
        convert.convert_model("sface", out, tmp_path / "cache")

    assert list(out.iterdir()) == []


def test_a_model_that_fails_is_said_and_the_others_are_recorded(
    tmp_path, monkeypatch, capsys
):
    def one(name, out, cache):
        if name == "yunet":
            raise convert.ConversionError("unsupported operators: Resize")
        (out / name).mkdir(parents=True)
        (out / name / "graph.json").write_bytes(b"abc")

    monkeypatch.setattr(convert, "convert_model", one)

    status = convert.main(["--out", str(tmp_path)])

    assert status == 1
    assert "yunet: NOT CONVERTED: unsupported" in capsys.readouterr().err
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert list(manifest) == ["sface", "liveness_v2", "liveness_v1se"]


def _onnxruntime_answering(value):
    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, names, feeds):
            return [np.full((1, 2), value, np.float32)]

    return NS(SessionOptions=NS, InferenceSession=Session)


def test_a_bundle_that_answers_unlike_its_model_is_refused(
    tmp_path, monkeypatch
):
    converted = _convert(
        _graph([_node("Mul", ["x", "zero"], ["y"])], {"zero": _floats(0)})
    )
    convert.write_bundle(tmp_path, converted, {})

    monkeypatch.setitem(sys.modules, "onnxruntime", _onnxruntime_answering(0))
    assert convert.verify(tmp_path, [1, 2]) == 0

    monkeypatch.setitem(sys.modules, "onnxruntime", _onnxruntime_answering(1))
    with pytest.raises(convert.ConversionError, match="differs"):
        convert.verify(tmp_path, [1, 2])
