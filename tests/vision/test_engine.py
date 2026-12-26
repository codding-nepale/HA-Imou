"""The one door to a model: numpy, or onnxruntime when it happens to be there.

onnxruntime cannot be installed where these tests run, so every test about it
puts a stand-in in ``sys.modules``, which monkeypatch takes out again.
"""

from __future__ import annotations

import importlib
import json
import logging
import shutil
import sys
import types
from importlib.abc import MetaPathFinder
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from custom_components.imou_vd1_local import vision
from custom_components.imou_vd1_local.vision import engine as engine_module
from custom_components.imou_vd1_local.vision.engine import Engine

FIXTURE_TINY = Path(__file__).parent / "fixtures" / "tiny"

INPUT = np.array([[[[9, 8, 1], [2, 3, 4], [7, 5, 6]]]], dtype=np.float32)
EXPECTED = [[[[6, 4], [0, 0]]]]

# Nothing the tiny graph could compute, so that it can only have come from
# the stand-in.
FROM_THE_STUB = np.full((1, 1, 2, 2), 42, dtype=np.float32)


class _Options:
    """onnxruntime's SessionOptions, with its own defaults: every core."""

    intra_op_num_threads = 0
    inter_op_num_threads = 0


class _Stub:
    """An ``onnxruntime`` that remembers what was asked of it."""

    def __init__(
        self,
        open_error: Exception | None = None,
        run_error: Exception | None = None,
    ) -> None:
        self.opened: list[tuple[str, _Options, list[str]]] = []
        self.ran: list[tuple[list[str], dict[str, np.ndarray]]] = []
        # Read at each run, so that a test can let a later one succeed.
        self.run_error = run_error
        self.module: Any = types.ModuleType("onnxruntime")
        self.module.SessionOptions = _Options
        stub = self

        class InferenceSession:
            def __init__(
                self, path: str, sess_options: _Options, providers: list[str]
            ) -> None:
                stub.opened.append((path, sess_options, providers))
                if open_error is not None:
                    raise open_error

            def run(
                self, output_names: list[str], feeds: dict[str, np.ndarray]
            ) -> list[np.ndarray]:
                stub.ran.append((output_names, feeds))
                if stub.run_error is not None:
                    raise stub.run_error
                return [FROM_THE_STUB]

        self.module.InferenceSession = InferenceSession


def _install(
    monkeypatch: pytest.MonkeyPatch,
    open_error: Exception | None = None,
    run_error: Exception | None = None,
) -> _Stub:
    stub = _Stub(open_error, run_error)
    monkeypatch.setitem(sys.modules, "onnxruntime", stub.module)
    return stub


@pytest.fixture
def dir_with_onnx(tmp_path: Path) -> Path:
    """The tiny bundle with a model.onnx beside it, which only a stub reads."""
    directory = tmp_path / "tiny"
    shutil.copytree(FIXTURE_TINY, directory)
    (directory / "model.onnx").write_bytes(b"not really a model")
    return directory


def test_without_onnxruntime_the_numpy_engine_is_used(monkeypatch, dir_with_onnx):
    # None is how sys.modules says an import must fail, whatever is installed.
    # The model.onnx is there so that the import is really attempted.
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    engine = Engine.open(dir_with_onnx)
    assert engine.backend == "numpy"
    assert_allclose(engine.run({"input": INPUT})["output"], EXPECTED, atol=1e-6)


def test_onnxruntime_is_used_when_importable_and_the_file_is_there(
    monkeypatch, dir_with_onnx
):
    stub = _install(monkeypatch)
    engine = Engine.open(dir_with_onnx)
    assert engine.backend == "onnxruntime"
    assert [path for path, _, _ in stub.opened] == [str(dir_with_onnx / "model.onnx")]

    out = engine.run({"input": INPUT})

    assert list(out) == ["output"]
    assert out["output"] is FROM_THE_STUB
    assert stub.ran[0][0] == ["output"]


def test_onnxruntime_is_held_to_one_thread_on_the_cpu(monkeypatch, dir_with_onnx):
    stub = _install(monkeypatch)
    Engine.open(dir_with_onnx)
    _, options, providers = stub.opened[0]
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1
    assert providers == ["CPUExecutionProvider"]


def test_a_stray_feed_is_not_handed_to_onnxruntime(monkeypatch, dir_with_onnx):
    # The numpy path ignores it, where a session would refuse the whole run.
    stub = _install(monkeypatch)
    Engine.open(dir_with_onnx).run({"input": INPUT, "stray": INPUT})
    assert list(stub.ran[0][1]) == ["input"]


def test_onnxruntime_present_without_the_onnx_file_falls_back_quietly(
    monkeypatch, caplog
):
    stub = _install(monkeypatch)
    caplog.set_level(logging.DEBUG, logger=engine_module.__name__)
    assert Engine.open(FIXTURE_TINY).backend == "numpy"
    assert stub.opened == []
    assert caplog.records == []


def test_an_onnxruntime_that_fails_to_open_falls_back_rather_than_raising(
    monkeypatch, caplog, dir_with_onnx
):
    # Not an ImportError or an OSError: its own errors derive from Exception.
    stub = _install(monkeypatch, open_error=RuntimeError("unreadable model"))
    caplog.set_level(logging.DEBUG, logger=engine_module.__name__)

    engine = Engine.open(dir_with_onnx)

    assert len(stub.opened) == 1
    assert engine.backend == "numpy"
    assert_allclose(engine.run({"input": INPUT})["output"], EXPECTED, atol=1e-6)
    (record,) = caplog.records
    assert record.levelno == logging.DEBUG
    assert "unreadable model" in caplog.text


def test_a_session_that_fails_to_run_hands_the_call_to_numpy(
    monkeypatch, caplog, dir_with_onnx
):
    stub = _install(monkeypatch, run_error=RuntimeError("illegal instruction"))
    engine = Engine.open(dir_with_onnx)
    assert engine.backend == "onnxruntime"

    out = engine.run({"input": INPUT})

    assert len(stub.ran) == 1
    assert_allclose(out["output"], EXPECTED, atol=1e-6)
    assert engine.backend == "numpy"
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "illegal instruction" in caplog.text


def test_a_session_that_failed_to_run_is_not_tried_again(
    monkeypatch, dir_with_onnx
):
    stub = _install(monkeypatch, run_error=RuntimeError("illegal instruction"))
    engine = Engine.open(dir_with_onnx)
    engine.run({"input": INPUT})

    out = engine.run({"input": INPUT})

    assert len(stub.ran) == 1
    assert_allclose(out["output"], EXPECTED, atol=1e-6)


def test_feeds_that_numpy_refuses_too_do_not_cost_the_fast_path(
    monkeypatch, caplog, dir_with_onnx
):
    stub = _install(monkeypatch, run_error=RuntimeError("missing input"))
    engine = Engine.open(dir_with_onnx)

    # numpy's own words, not the session's: they say what the caller did.
    with pytest.raises(ValueError, match="no feed for graph input 'input'"):
        engine.run({})

    assert len(stub.ran) == 1
    assert engine.backend == "onnxruntime"
    assert not [r for r in caplog.records if r.levelno > logging.DEBUG]

    stub.run_error = None
    assert engine.run({"input": INPUT})["output"] is FROM_THE_STUB


def test_the_module_does_not_import_onnxruntime_at_import_time(monkeypatch):
    asked: list[str] = []

    class Refuse(MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] == "onnxruntime":
                # Noted as well as refused: a guarded import at the top of
                # the file would swallow the refusal.
                asked.append(fullname)
                raise ImportError("onnxruntime was asked for")
            return None

    # Both are forgotten so that the import below runs the file again and
    # searches for what it asks for; monkeypatch puts them back.
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.delitem(sys.modules, engine_module.__name__)
    monkeypatch.setattr(vision, "engine", engine_module)
    monkeypatch.setattr(sys, "meta_path", [Refuse(), *sys.meta_path])

    fresh = importlib.import_module(engine_module.__name__)

    assert fresh is not engine_module
    assert asked == []


def test_an_engine_hands_on_what_the_bundle_says_about_its_model():
    engine = Engine.open(FIXTURE_TINY)
    graph = json.loads((FIXTURE_TINY / "graph.json").read_text(encoding="utf-8"))
    assert engine.meta == graph["meta"]
    assert engine.inputs == graph["inputs"]


def test_a_numpy_only_engine_shares_the_bundle_and_drops_the_session(
    monkeypatch, dir_with_onnx
):
    # Asking one caller to run on numpy must not take onnxruntime away from
    # everybody else holding the same engine.
    stub = _install(monkeypatch)
    engine = Engine.open(dir_with_onnx)
    assert engine.backend == "onnxruntime"

    plain = engine.numpy_only()

    assert plain is not engine
    assert plain.backend == "numpy"
    assert plain.meta is engine.meta  # the same bundle, not a second read
    assert plain.inputs == engine.inputs
    assert_allclose(plain.run({"input": INPUT})["output"], EXPECTED, atol=1e-6)
    assert stub.ran == []  # the session was never asked
    assert engine.backend == "onnxruntime"  # and the original still has it


def test_a_numpy_only_engine_of_a_numpy_engine_is_itself_already(
    monkeypatch, dir_with_onnx
):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    engine = Engine.open(dir_with_onnx)
    assert engine.numpy_only() is engine
