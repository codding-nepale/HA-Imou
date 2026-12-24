"""Fetching a model's bundle, and refusing one that is not what was recorded.

Every request is answered by ``aioclient_mock``; nothing here reaches the
network. The bodies are a few bytes long, and what is recorded for them is
their real size and digest, so that each test is refused for the one reason
it names and no other.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
import tempfile
from pathlib import Path

import pytest
from aiohttp import ClientError

from custom_components.imou_vd1_local import const
from custom_components.imou_vd1_local.const import MODELS, BundleFile, ModelSource
from custom_components.imou_vd1_local.vision import fetch
from custom_components.imou_vd1_local.vision.errors import (
    VisionDownloadError,
    VisionError,
)
from custom_components.imou_vd1_local.vision.fetch import async_fetch_model

BASE = "https://models.example/tiny-v1"
GRAPH = b'{"format": 1}'
WEIGHTS = b"tensors, or near enough"
BODIES = {"graph.json": GRAPH, "weights.npz": WEIGHTS}
ONNX = b"the model as it was published"


def _recorded(body: bytes) -> BundleFile:
    return BundleFile(sha256=hashlib.sha256(body).hexdigest(), size=len(body))


def _source(url: str = BASE, **files: BundleFile) -> ModelSource:
    return ModelSource(
        url, files or {name: _recorded(body) for name, body in BODIES.items()}
    )


def _with_onnx(recorded: BundleFile | None = None) -> ModelSource:
    """The small model, which may also come with its original ONNX file."""
    return ModelSource(
        BASE,
        {name: _recorded(body) for name, body in BODIES.items()},
        {"model.onnx": recorded or _recorded(ONNX)},
    )


def _serve(aioclient_mock, filename: str, body: bytes, **options) -> None:
    """Answer for one file, declaring its length as a real server would."""
    options.setdefault("headers", {"Content-Length": str(len(body))})
    aioclient_mock.get(f"{BASE}/{filename}", content=body, **options)


def _serve_all(aioclient_mock) -> None:
    for filename, body in BODIES.items():
        _serve(aioclient_mock, filename, body)


def _on_disk(root: Path) -> list[str]:
    """Everything under the models' directory, hidden entries included."""
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


@pytest.fixture(autouse=True)
def root(hass, tmp_path, monkeypatch) -> Path:
    """A config directory of the test's own, and a small model to fetch.

    The test harness's config directory is shared and outlives a test, so a
    model left there by one would be found present by the next.
    """
    monkeypatch.setattr(hass.config, "config_dir", str(tmp_path))
    monkeypatch.setitem(MODELS, "tiny", _source())
    return tmp_path / const.DOMAIN / "models"


async def test_a_sound_bundle_is_downloaded_into_the_config_directory(
    hass, aioclient_mock, root
):
    _serve_all(aioclient_mock)

    directory = await async_fetch_model(hass, "tiny")

    assert directory == root / "tiny"
    assert _on_disk(root) == ["tiny", "tiny/graph.json", "tiny/weights.npz"]
    assert (directory / "weights.npz").read_bytes() == WEIGHTS


async def test_a_model_already_present_is_not_fetched_again(hass, aioclient_mock):
    _serve_all(aioclient_mock)
    first = await async_fetch_model(hass, "tiny")
    aioclient_mock.clear_requests()

    assert await async_fetch_model(hass, "tiny") == first
    assert aioclient_mock.call_count == 0


@pytest.mark.parametrize(
    "spoil",
    [
        # The same length, so that only the digest can tell.
        lambda d: (d / "weights.npz").write_bytes(WEIGHTS.upper()),
        lambda d: (d / "weights.npz").write_bytes(WEIGHTS[:-1]),
        lambda d: (d / "weights.npz").unlink(),
        # Not a file this model records: nothing has vouched for it.
        lambda d: (d / "model.onnx").write_bytes(b"from somewhere else"),
    ],
    ids=["altered", "cut short", "missing", "one file too many"],
)
async def test_a_bundle_that_no_longer_matches_is_fetched_afresh(
    hass, aioclient_mock, root, spoil
):
    _serve_all(aioclient_mock)
    directory = await async_fetch_model(hass, "tiny")
    spoil(directory)

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 4
    assert _on_disk(root) == ["tiny", "tiny/graph.json", "tiny/weights.npz"]
    assert (directory / "weights.npz").read_bytes() == WEIGHTS


async def test_a_bundle_carrying_its_onnx_model_is_kept(
    hass, aioclient_mock, root, monkeypatch
):
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)
    directory = await async_fetch_model(hass, "tiny")
    assert (directory / "model.onnx").read_bytes() == ONNX
    aioclient_mock.clear_requests()

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 0
    assert (directory / "model.onnx").read_bytes() == ONNX


async def test_an_onnx_model_that_does_not_match_is_refused(
    hass, aioclient_mock, root, monkeypatch
):
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX.upper())

    with pytest.raises(VisionDownloadError, match="tiny/model.onnx: digest"):
        await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == []


async def test_an_onnx_model_altered_on_disk_is_not_trusted(
    hass, aioclient_mock, monkeypatch
):
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)
    directory = await async_fetch_model(hass, "tiny")
    (directory / "model.onnx").write_bytes(ONNX.upper())

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 6
    assert (directory / "model.onnx").read_bytes() == ONNX


@pytest.mark.parametrize("status", [404, 410])
async def test_an_optional_file_that_is_not_published_is_done_without(
    hass, aioclient_mock, root, monkeypatch, status
):
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", b"not found", status=status)

    await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == ["tiny", "tiny/graph.json", "tiny/weights.npz"]
    aioclient_mock.clear_requests()
    await async_fetch_model(hass, "tiny")
    assert aioclient_mock.call_count == 0


async def test_an_optional_file_that_fails_otherwise_fails_the_bundle(
    hass, aioclient_mock, root, monkeypatch
):
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", b"broken", status=500)

    with pytest.raises(VisionDownloadError, match="500"):
        await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == []


@pytest.mark.parametrize("status", [404, 410])
async def test_a_required_file_that_is_not_published_fails_the_bundle(
    hass, aioclient_mock, root, status
):
    _serve(aioclient_mock, "graph.json", GRAPH, status=status)
    _serve(aioclient_mock, "weights.npz", WEIGHTS)

    with pytest.raises(VisionDownloadError, match=str(status)):
        await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == []


async def test_an_optional_file_with_nothing_recorded_is_left_alone(
    hass, aioclient_mock, root, monkeypatch
):
    monkeypatch.setitem(
        MODELS, "tiny", _with_onnx(BundleFile(sha256="", size=0))
    )
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 2
    assert _on_disk(root) == ["tiny", "tiny/graph.json", "tiny/weights.npz"]


@pytest.mark.parametrize(
    "half",
    [BundleFile(sha256="", size=13), BundleFile(sha256="0" * 64, size=0)],
    ids=["no digest", "no size"],
)
async def test_an_optional_file_half_recorded_is_refused(
    hass, aioclient_mock, monkeypatch, half
):
    monkeypatch.setitem(MODELS, "tiny", _with_onnx(half))

    with pytest.raises(VisionDownloadError, match="model.onnx: .*not recorded"):
        await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 0


async def test_a_file_whose_digest_is_wrong_is_refused_and_removed(
    hass, aioclient_mock, root
):
    _serve(aioclient_mock, "graph.json", GRAPH)
    # Declared and delivered at the recorded length: only the bytes differ.
    _serve(aioclient_mock, "weights.npz", WEIGHTS.upper())

    with pytest.raises(VisionDownloadError, match="tiny/weights.npz: digest"):
        await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == []


@pytest.mark.parametrize(
    ("body", "headers", "reason"),
    [
        (WEIGHTS, {}, "no declared length"),
        (WEIGHTS, {"Content-Length": "9999999999"}, "declares"),
        (WEIGHTS[:-1], {"Content-Length": str(len(WEIGHTS))}, "truncated"),
        (WEIGHTS + b"!", {"Content-Length": str(len(WEIGHTS))}, "longer"),
    ],
    ids=["undeclared", "declared too long", "truncated", "longer than declared"],
)
async def test_a_body_of_the_wrong_length_is_refused(
    hass, aioclient_mock, root, body, headers, reason
):
    _serve(aioclient_mock, "graph.json", GRAPH)
    _serve(aioclient_mock, "weights.npz", body, headers=headers)

    with pytest.raises(VisionDownloadError, match=reason):
        await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == []


async def test_nothing_past_the_recorded_size_reaches_the_disk(
    hass, aioclient_mock, monkeypatch
):
    flood = WEIGHTS * 20_000
    _serve(aioclient_mock, "graph.json", GRAPH)
    _serve(
        aioclient_mock,
        "weights.npz",
        flood,
        headers={"Content-Length": str(len(WEIGHTS))},
    )
    written: list[int] = []
    remove = shutil.rmtree

    def measure_then_remove(path, **options) -> None:
        written.extend(f.stat().st_size for f in Path(path).rglob("weights.npz"))
        remove(path, **options)

    monkeypatch.setattr(fetch.shutil, "rmtree", measure_then_remove)

    with pytest.raises(VisionDownloadError, match="longer"):
        await async_fetch_model(hass, "tiny")

    assert written and max(written) <= len(WEIGHTS)


async def test_a_reply_that_is_not_a_200_is_refused(hass, aioclient_mock, root):
    # The right bytes, so that only the status speaks against them.
    _serve(aioclient_mock, "graph.json", GRAPH, status=206)

    with pytest.raises(VisionDownloadError, match="206"):
        await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == []


async def test_a_url_that_is_not_https_is_refused(
    hass, aioclient_mock, root, monkeypatch
):
    url = "http://models.example/tiny-v1"
    monkeypatch.setitem(MODELS, "tiny", _source(url))
    # Everything would succeed, were the request made.
    for filename, body in BODIES.items():
        aioclient_mock.get(
            f"{url}/{filename}",
            content=body,
            headers={"Content-Length": str(len(body))},
        )

    with pytest.raises(VisionDownloadError, match="HTTPS"):
        await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 0
    assert _on_disk(root) == []


async def test_a_redirect_is_followed_as_long_as_it_stays_on_https(
    hass, aioclient_mock
):
    elsewhere = "https://assets.example/blob"
    aioclient_mock.get(
        f"{BASE}/graph.json", status=302, headers={"Location": elsewhere}
    )
    aioclient_mock.get(
        elsewhere, content=GRAPH, headers={"Content-Length": str(len(GRAPH))}
    )
    _serve(aioclient_mock, "weights.npz", WEIGHTS)

    directory = await async_fetch_model(hass, "tiny")

    assert (directory / "graph.json").read_bytes() == GRAPH


async def test_a_redirect_off_https_is_refused_before_it_is_followed(
    hass, aioclient_mock, root
):
    plain = "http://assets.example/blob"
    aioclient_mock.get(f"{BASE}/graph.json", status=302, headers={"Location": plain})
    aioclient_mock.get(
        plain, content=GRAPH, headers={"Content-Length": str(len(GRAPH))}
    )
    _serve(aioclient_mock, "weights.npz", WEIGHTS)

    with pytest.raises(VisionDownloadError, match="HTTPS"):
        await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 1
    assert _on_disk(root) == []


async def test_redirects_that_never_end_are_given_up_on(hass, aioclient_mock):
    aioclient_mock.get(
        f"{BASE}/graph.json",
        status=302,
        headers={"Location": f"{BASE}/graph.json"},
    )

    with pytest.raises(VisionDownloadError, match="redirects"):
        await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 6


async def test_a_redirect_to_a_garbled_address_is_a_failed_download(
    hass, aioclient_mock, root
):
    aioclient_mock.get(
        f"{BASE}/graph.json", status=302, headers={"Location": "https://["}
    )

    with pytest.raises(VisionDownloadError, match="garbled redirect"):
        await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == []


async def test_a_redirect_to_a_host_that_cannot_be_encoded_is_a_failed_download(
    hass, aioclient_mock, root
):
    elsewhere = "https://assets.example/blob"

    # The mock stands where aiohttp would encode the host name, and fail.
    async def unencodable(method, url, data):
        raise UnicodeError("label empty or too long")

    aioclient_mock.get(
        f"{BASE}/graph.json", status=302, headers={"Location": elsewhere}
    )
    aioclient_mock.get(elsewhere, side_effect=unencodable)

    with pytest.raises(VisionDownloadError, match=r"download failed \(UnicodeError\)"):
        await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == []


async def test_a_model_recorded_without_its_onnx_file_is_fetched_without_it(
    hass, aioclient_mock, root, monkeypatch
):
    recorded = {name: _recorded(body) for name, body in BODIES.items()}
    source = const._model_source("tiny", recorded)
    monkeypatch.setitem(MODELS, "tiny", ModelSource(BASE, source.files, source.optional))
    _serve_all(aioclient_mock)

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 2
    assert _on_disk(root) == ["tiny", "tiny/graph.json", "tiny/weights.npz"]


@pytest.mark.parametrize(
    "failure",
    [
        ClientError("gone"),
        TimeoutError(),
        RuntimeError("a bug"),
        # A bug's own ValueError must not pass for a failed download.
        ValueError("a bug"),
        asyncio.CancelledError(),
    ],
    ids=["network", "timeout", "unforeseen", "value", "cancelled"],
)
async def test_a_refused_download_leaves_no_half_written_directory(
    hass, aioclient_mock, root, failure
):
    seen: list[str] = []

    async def fail(method, url, data):
        # What had been written by the time the second file was asked for.
        seen.extend(_on_disk(root))
        raise failure

    _serve(aioclient_mock, "graph.json", GRAPH)
    aioclient_mock.get(f"{BASE}/weights.npz", side_effect=fail)
    # A network's failure is this module's to name; the rest are not.
    expected = (
        VisionDownloadError
        if isinstance(failure, (ClientError, TimeoutError))
        else type(failure)
    )

    with pytest.raises(expected):
        await async_fetch_model(hass, "tiny")

    assert any(path.endswith("graph.json") for path in seen)
    assert _on_disk(root) == []


async def test_what_an_interrupted_run_left_behind_is_swept_away(
    hass, aioclient_mock, root
):
    # As a power cut would: nothing got to run its cleanup.
    root.mkdir(parents=True)
    # Named by the same call that names the real thing.
    abandoned = Path(tempfile.mkdtemp(prefix=".tiny.", dir=root))
    (abandoned / "weights.npz").write_bytes(b"half")
    _serve_all(aioclient_mock)

    await async_fetch_model(hass, "tiny")

    assert not abandoned.exists()


async def test_the_sweep_leaves_another_models_download_alone(
    hass, aioclient_mock, root
):
    root.mkdir(parents=True)
    # In flight for a model whose name merely begins the same way.
    other = Path(tempfile.mkdtemp(prefix=".tiny.x.", dir=root))
    _serve_all(aioclient_mock)

    await async_fetch_model(hass, "tiny")

    assert other.exists()


async def test_two_callers_at_once_download_once(hass, aioclient_mock):
    _serve_all(aioclient_mock)

    first, second = await asyncio.gather(
        async_fetch_model(hass, "tiny"), async_fetch_model(hass, "tiny")
    )

    assert first == second
    assert aioclient_mock.call_count == 2


@pytest.mark.parametrize(
    "filename", ["../escaped", "/tmp/escaped", "a/b", "..", ".", ""]
)
async def test_a_file_name_that_is_a_path_is_refused(
    hass, aioclient_mock, root, monkeypatch, filename
):
    monkeypatch.setitem(
        MODELS, "tiny", ModelSource(BASE, {filename: _recorded(GRAPH)})
    )

    with pytest.raises(VisionDownloadError, match="not a plain name"):
        await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 0
    assert not root.exists()


@pytest.mark.parametrize("filename", ["../escaped", "/tmp/escaped", ".."])
async def test_an_optional_file_name_that_is_a_path_is_refused(
    hass, aioclient_mock, monkeypatch, filename
):
    monkeypatch.setitem(
        MODELS,
        "tiny",
        ModelSource(
            BASE, {"graph.json": _recorded(GRAPH)}, {filename: _recorded(ONNX)}
        ),
    )

    with pytest.raises(VisionDownloadError, match="not a plain name"):
        await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 0


@pytest.mark.parametrize(
    "name", ["../escaped", "/tmp/escaped", "..", ".tiny.abcdefgh"]
)
async def test_a_model_name_that_is_a_path_is_refused(
    hass, aioclient_mock, root, monkeypatch, name
):
    monkeypatch.setitem(MODELS, name, _source())

    with pytest.raises(VisionDownloadError, match="not a plain name"):
        await async_fetch_model(hass, name)

    assert aioclient_mock.call_count == 0


async def test_a_model_nobody_listed_is_refused(hass, aioclient_mock):
    with pytest.raises(VisionDownloadError, match="unknown model"):
        await async_fetch_model(hass, "buffalo")


@pytest.mark.parametrize(
    "unrecorded",
    [BundleFile(sha256="", size=13), BundleFile(sha256="0" * 64, size=0)],
    ids=["no digest", "no size"],
)
async def test_a_file_with_nothing_recorded_is_never_asked_for(
    hass, aioclient_mock, monkeypatch, unrecorded
):
    monkeypatch.setitem(
        MODELS, "tiny", ModelSource(BASE, {"graph.json": unrecorded})
    )
    _serve(aioclient_mock, "graph.json", GRAPH)

    with pytest.raises(VisionDownloadError, match="not recorded"):
        await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 0


def test_every_model_the_engine_needs_is_listed_over_https():
    listed = {name: source for name, source in MODELS.items() if name != "tiny"}
    assert set(listed) == {"yunet", "sface", "liveness_v2", "liveness_v1se"}
    for name, source in listed.items():
        assert source.url.startswith("https://"), name
        assert {"graph.json", "weights.npz"} <= set(source.files), name
        # Without it here a fetched bundle could never reach onnxruntime.
        assert "model.onnx" in source.optional, name
        for recorded in (*source.files.values(), *source.optional.values()):
            # Blank until the conversion tool fills it in, and never a
            # string that only looks like a digest.
            assert re.fullmatch(r"|[0-9a-f]{64}", recorded.sha256), name


def test_a_download_error_is_a_vision_error():
    assert issubclass(VisionDownloadError, VisionError)
