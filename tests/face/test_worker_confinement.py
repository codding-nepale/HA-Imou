"""The worker is confined before numpy arrives, or it is not confined at all.

Every behavioural test here runs in an interpreter of its own: this one has
numpy loaded already, and confine() changes the affinity and the environment
of whatever process calls it.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

COMPONENT = Path(__file__).parents[2] / "custom_components" / "imou_vd1_local"
WORKER = COMPONENT / "face" / "worker.py"

# Loads worker.py by its path, as a spawned script is: going through the
# package would import Home Assistant, and numpy with it.
LOAD = f"""
import importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("worker", {str(WORKER)!r})
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
"""


def _run(code: str, **environment: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", LOAD + code],
        env={**os.environ, **environment},
        capture_output=True,
        text=True,
        timeout=60,
    )


def _report(code: str, **environment: str) -> dict:
    done = _run(code, **environment)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_confine_sets_both_thread_caps_before_numpy_is_importable():
    seen = _report(
        """
early = "numpy" in sys.modules
returned = worker.confine()
print(json.dumps({
    "early": early,
    "late": "numpy" in sys.modules,
    "openblas": os.environ.get("OPENBLAS_NUM_THREADS"),
    "omp": os.environ.get("OMP_NUM_THREADS"),
    "returned": returned,
}))
""",
        OPENBLAS_NUM_THREADS="8",
        OMP_NUM_THREADS="8",
    )

    assert seen["early"] is False
    assert seen["late"] is False
    assert seen["openblas"] == "1"
    assert seen["omp"] == "1"
    assert seen["returned"]["OPENBLAS_NUM_THREADS"] == "1"
    assert seen["returned"]["OMP_NUM_THREADS"] == "1"


@pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity"), reason="no affinity on this platform"
)
def test_confine_pins_the_process_to_one_core():
    seen = _report(
        """
returned = worker.confine()
print(json.dumps({
    "cores": sorted(os.sched_getaffinity(0)),
    "returned": returned,
}))
"""
    )

    assert len(seen["cores"]) == 1
    assert seen["returned"]["affinity"] == str(seen["cores"][0])


@pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity"), reason="no affinity on this platform"
)
def test_confine_pins_to_a_core_it_is_allowed_to_use():
    allowed = max(os.sched_getaffinity(0))
    seen = _report(
        f"""
os.sched_setaffinity(0, {{{allowed}}})
worker.confine()
print(json.dumps({{"cores": sorted(os.sched_getaffinity(0))}}))
"""
    )

    assert seen["cores"] == [allowed]


@pytest.mark.skipif(os.name != "posix", reason="no resource limits here")
def test_confine_forbids_core_dumps():
    seen = _report(
        """
import resource
hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
resource.setrlimit(resource.RLIMIT_CORE, (hard, hard))
returned = worker.confine()
print(json.dumps({
    "limit": resource.getrlimit(resource.RLIMIT_CORE),
    "returned": returned,
}))
"""
    )

    assert seen["limit"] == [0, 0]
    assert seen["returned"]["core_dumps"] == "off"


def test_the_module_imports_numpy_nowhere_above_confine():
    tree = ast.parse(WORKER.read_text(encoding="utf-8"))
    main = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    first = main.body[1] if ast.get_docstring(main) else main.body[0]
    assert "confine()" in ast.unparse(first), "main() must confine() first"

    inside_main = set(ast.walk(main))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = ["." * node.level + (node.module or "")]
        else:
            continue
        if all(name.split(".")[0] in sys.stdlib_module_names for name in names):
            continue
        assert node in inside_main and node.lineno > first.lineno, (
            f"line {node.lineno} imports {names} before the process is confined"
        )


@pytest.mark.parametrize(
    "broken",
    [
        "del os.sched_setaffinity",
        "def refuse(*_): raise PermissionError('not permitted')\n"
        "os.sched_setaffinity = refuse",
    ],
)
def test_confine_says_what_it_could_not_do(broken):
    seen = _report(f"{broken}\nprint(json.dumps(worker.confine()))")

    assert seen["affinity"].startswith("not pinned: ")
    assert seen["OPENBLAS_NUM_THREADS"] == "1"
    assert seen["OMP_NUM_THREADS"] == "1"


def test_main_brings_in_the_engine_confined_and_without_home_assistant():
    seen = _report(
        """
confine, at_confine = worker.confine, []
def spy():
    at_confine.append("numpy" in sys.modules)
    return confine()
worker.confine = spy
code = worker.main([])
import select
print(json.dumps({
    "code": code,
    "at_confine": at_confine,
    "engine": "vision.engine" in sys.modules,
    "homeassistant": [m for m in sys.modules if m.startswith("homeassistant")],
    "first_path": sys.path[0],
    "last_path": sys.path[-1],
    "select": getattr(select, "__file__", None) or "built-in",
}))
"""
    )

    assert seen["code"] == 0
    assert seen["at_confine"] == [False]
    assert seen["engine"] is True
    assert seen["homeassistant"] == []
    # Appended, never put in front: select.py there is the select platform.
    assert seen["last_path"] == str(COMPONENT)
    assert seen["first_path"] != str(COMPONENT)
    assert not seen["select"].startswith(str(COMPONENT))


def test_main_refuses_a_vision_from_somewhere_else(tmp_path):
    impostor = tmp_path / "vision"
    impostor.mkdir()
    (impostor / "__init__.py").write_text("")
    (impostor / "engine.py").write_text("class Engine: pass\n")

    done = _run(f"sys.path.insert(0, {str(tmp_path)!r})\nworker.main([])")

    assert done.returncode != 0
    assert "vision was imported from" in done.stderr
