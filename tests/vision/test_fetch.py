"""Fetching a model's bundle, and refusing one that is not what was recorded.

Every request is answered by ``aioclient_mock``; nothing here reaches the
network. The bodies are a few bytes long, and what is recorded for them is
their real size and digest, so that each test is refused for the one reason
it names and no other.
"""

from __future__ import annotations

import asyncio
import builtins
import hashlib
import logging
import re
import shutil
import sys
import tempfile
import threading
import types
from importlib.util import find_spec
from pathlib import Path

import pytest
from aiohttp import ClientError

from custom_components.imou_vd1_local import const, supervisor
from custom_components.imou_vd1_local.const import MODELS, BundleFile, ModelSource
from custom_components.imou_vd1_local.vision import engine, fetch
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

# The root of this repository, where the published bundles live.
REPOSITORY = Path(__file__).resolve().parents[2]

# Every status a server may answer with that is not a 200 and not one of the
# redirects fetch.py follows. 404 and 410 say "not published", which an
# optional file is allowed to meet; the rest say nothing of the kind, and 429
# in particular is how GitHub answers a caller it is rate-limiting.
NOT_A_BODY = (201, 202, 204, 206, 400, 401, 403, 405, 418, 429, 500, 502, 503)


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


def _one_byte_changed(body: bytes, where: int) -> bytes:
    """``body`` with the byte at ``where`` turned over, and as long as it was.

    Nothing but the digest can tell this from the real thing.
    """
    where %= len(body)
    return body[:where] + bytes([body[where] ^ 0xFF]) + body[where + 1 :]


# Captured before any fixture puts something else there, so that the tests
# about the look-up itself get the real one.
REAL_RUNS_ONNX = fetch._runs_onnx


@pytest.fixture(autouse=True)
def with_onnxruntime(monkeypatch) -> None:
    """Say onnxruntime is installed, which is what most of these assume.

    It genuinely is not, where these tests run: it publishes no wheel for
    this interpreter. The shared fixtures also give every test a
    Supervisor, which asks for the file on its own, so this is belt and
    braces -- but a test that takes the Supervisor away still gets the
    answer it expects rather than one that depends on this machine.
    """
    monkeypatch.setattr(fetch, "_runs_onnx", lambda: True)


def _without_a_supervisor(monkeypatch) -> None:
    """Home Assistant Container or Core: no add-on to open the file either.

    The shared fixtures make every test run on the owner's own kind of
    installation, which has a Supervisor. A test about the file Core alone
    cannot open has to say so, or the add-on answers for it.
    """
    monkeypatch.setattr(supervisor, "is_hassio", lambda hass: False)


def _without_onnxruntime(monkeypatch) -> None:
    """A machine the optional file would never be opened on.

    Neither here nor anywhere else it could reach: no onnxruntime in this
    process, and no Supervisor to run it in a container of its own.
    """
    monkeypatch.setattr(fetch, "_runs_onnx", lambda: False)
    _without_a_supervisor(monkeypatch)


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
    hass, aioclient_mock, root, monkeypatch, caplog, status
):
    """The bundle is still built -- and the gap is said out loud.

    Something is recorded for this file, so a server that does not have it
    is a fault in the publishing. The bundle comes out short of it and is
    asked for again at the next set-up, which is waste rather than damage;
    the warning is what keeps it from being silent waste.
    """
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", b"not found", status=status)

    await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == ["tiny", "tiny/graph.json", "tiny/weights.npz"]
    # A warning, and not a debug line: the harness captures both, so saying
    # only that the words appear somewhere would not notice it being
    # quietened to where no owner ever reads it.
    warned = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "recorded, but the server does not have it" in record.getMessage()
    ]
    assert len(warned) == 1
    assert "tiny/model.onnx" in warned[0].getMessage()
    assert str(status) in warned[0].getMessage()


@pytest.mark.parametrize("status", [404, 410])
async def test_an_unpublished_optional_file_is_asked_for_again_next_time(
    hass, aioclient_mock, monkeypatch, status
):
    """Because onnxruntime is here, so that file is one this machine wants."""
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", b"not found", status=status)
    await async_fetch_model(hass, "tiny")
    aioclient_mock.clear_requests()
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", b"not found", status=status)

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 3


@pytest.mark.parametrize("status", [404, 410])
async def test_without_onnxruntime_an_unpublished_file_settles_at_once(
    hass, aioclient_mock, monkeypatch, status
):
    """Its twin: a file this machine never wanted leaves nothing outstanding."""
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _without_onnxruntime(monkeypatch)
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", b"not found", status=status)
    await async_fetch_model(hass, "tiny")
    aioclient_mock.clear_requests()

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 0


@pytest.mark.parametrize("status", NOT_A_BODY)
async def test_an_optional_file_that_fails_otherwise_fails_the_bundle(
    hass, aioclient_mock, root, monkeypatch, status
):
    # Only 404 and 410 mean "there is no such file". Everything else is the
    # server failing to answer, and a rate-limited 429 is not an invitation
    # to go on without the model onnxruntime would have run.
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", b"broken", status=status)

    with pytest.raises(VisionDownloadError, match=str(status)):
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


@pytest.mark.parametrize(
    "where", [0, 1, 7, -1], ids=["first", "second", "middle", "last"]
)
@pytest.mark.parametrize("spoiled", ["graph.json", "weights.npz", "model.onnx"])
async def test_a_file_whose_digest_is_wrong_is_refused_and_removed(
    hass, aioclient_mock, root, monkeypatch, spoiled, where
):
    """Whichever file was altered, and wherever in it.

    One byte anywhere is enough, and the optional file is no exception: a
    ``model.onnx`` nobody vouched for is what onnxruntime would then run.
    """
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    for filename, body in {**BODIES, "model.onnx": ONNX}.items():
        # Delivered and declared at the recorded length, since
        # ``_one_byte_changed`` keeps it: only the bytes differ.
        if filename == spoiled:
            body = _one_byte_changed(body, where)
        _serve(aioclient_mock, filename, body)

    with pytest.raises(
        VisionDownloadError, match=f"tiny/{re.escape(spoiled)}: digest"
    ):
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


@pytest.mark.parametrize(
    "declared",
    ["", " ", "abc", "-23", "+23", "023", " 23", "23 ", "22", "24", "0", "2300"],
)
async def test_a_declared_length_that_is_not_the_recorded_one_is_refused(
    hass, aioclient_mock, root, declared
):
    """Off by one, padded, signed or nonsense: none of it is the number.

    The body is the real one, so nothing but the declaration speaks against
    it, and a length merely spelled differently is still not what was
    recorded.
    """
    _serve(aioclient_mock, "graph.json", GRAPH)
    _serve(
        aioclient_mock,
        "weights.npz",
        WEIGHTS,
        headers={"Content-Length": declared},
    )

    with pytest.raises(VisionDownloadError, match="declares"):
        await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == []


async def test_every_request_asks_for_the_file_and_not_a_compressed_form(
    hass, aioclient_mock
):
    """A compressed reply declares its own length, not the file's.

    raw.githubusercontent.com really does gzip what it can when a caller lets
    it, so the declared length is worth comparing only while this is sent.
    """
    _serve_all(aioclient_mock)

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.mock_calls
    for _method, _url, _data, headers in aioclient_mock.mock_calls:
        assert headers["Accept-Encoding"] == "identity"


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


@pytest.mark.parametrize("status", NOT_A_BODY)
async def test_a_reply_that_is_not_a_200_is_refused(
    hass, aioclient_mock, root, status
):
    # The right bytes, so that only the status speaks against them. A 206 in
    # particular carries a part of the file and would hash to nothing good.
    _serve(aioclient_mock, "graph.json", GRAPH, status=status)

    with pytest.raises(VisionDownloadError, match=str(status)):
        await async_fetch_model(hass, "tiny")

    assert _on_disk(root) == []


@pytest.mark.parametrize(
    "url",
    [
        "http://models.example/tiny-v1",
        "ftp://models.example/tiny-v1",
        "file:///var/tmp/tiny-v1",
    ],
)
async def test_a_url_that_is_not_https_is_refused(
    hass, aioclient_mock, root, monkeypatch, url
):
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


@pytest.mark.parametrize("status", fetch._REDIRECTS)
async def test_a_redirect_is_followed_as_long_as_it_stays_on_https(
    hass, aioclient_mock, status
):
    elsewhere = "https://assets.example/blob"
    aioclient_mock.get(
        f"{BASE}/graph.json", status=status, headers={"Location": elsewhere}
    )
    aioclient_mock.get(
        elsewhere, content=GRAPH, headers={"Content-Length": str(len(GRAPH))}
    )
    _serve(aioclient_mock, "weights.npz", WEIGHTS)

    directory = await async_fetch_model(hass, "tiny")

    assert (directory / "graph.json").read_bytes() == GRAPH


@pytest.mark.parametrize("status", fetch._REDIRECTS)
@pytest.mark.parametrize(
    "elsewhere",
    [
        "http://assets.example/blob",
        "ftp://assets.example/blob",
        "file:///etc/passwd",
        "data:text/plain,nothing",
    ],
)
async def test_a_redirect_off_https_is_refused_before_it_is_followed(
    hass, aioclient_mock, root, elsewhere, status
):
    aioclient_mock.get(
        f"{BASE}/graph.json", status=status, headers={"Location": elsewhere}
    )
    aioclient_mock.get(
        elsewhere, content=GRAPH, headers={"Content-Length": str(len(GRAPH))}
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


def _listed() -> dict[str, ModelSource]:
    """The real models, without whatever a test put beside them."""
    return {name: source for name, source in MODELS.items() if name != "tiny"}


def test_every_model_the_engine_needs_is_listed_over_https():
    listed = _listed()
    assert set(listed) == {"yunet", "sface", "liveness_v2", "liveness_v1se"}
    for name, source in listed.items():
        assert source.url.startswith("https://"), name
        assert {"graph.json", "weights.npz"} <= set(source.files), name
        # Without it here a fetched bundle could never reach onnxruntime.
        assert "model.onnx" in source.optional, name


def test_every_published_file_is_recorded_and_none_is_left_blank():
    """The bundles are published now, so nothing may still be blank.

    A blank digest was how this record said "not published yet", and fetch.py
    goes on refusing one -- loudly, by name. What this guards is the record
    slipping back to blank while the files stay up, which would turn every
    installation's recognition off again without a word.
    """
    for name, source in _listed().items():
        for filename, recorded in (*source.files.items(), *source.optional.items()):
            assert re.fullmatch(r"[0-9a-f]{64}", recorded.sha256), (name, filename)
            assert recorded.size > 0, (name, filename)


def test_nothing_in_the_record_is_left_unfetched():
    """A file added to ``_RECORDED`` is one the fetch really asks for.

    ``_model_source`` names the files itself, so one recorded but not named
    there would be hashed by nobody and downloaded by nobody.
    """
    for name, recorded in const._RECORDED.items():
        source = MODELS[name]
        assert set(recorded) == set(source.files) | set(source.optional), name


# A reference that cannot move: the tag cut for one set of weights, or the
# commit itself. Anything else serves whatever it holds on the day.
PINNED_REF = r"models-\d+|[0-9a-f]{40}"


def test_the_weights_are_fetched_from_a_reference_that_cannot_move():
    """A branch would let the weights change under an installation.

    The digests would then stop matching and every download would be refused
    by name, which is the safety net; pinning the reference is the plan.
    """
    for name, source in _listed().items():
        host, _, path = source.url.removeprefix("https://").partition("/")
        assert host == "raw.githubusercontent.com", name
        _owner, _repo, ref, *directories = path.split("/")
        assert re.fullmatch(PINNED_REF, ref), (name, ref)
        # Each bundle under a directory of its own: were two to share one,
        # a file name alone would decide which model's weights were loaded.
        assert directories[-1] == name, (name, directories)
    # One tag for all four, so that they can only ever be published together.
    assert len({source.url.rsplit("/", 1)[0] for source in _listed().values()}) == 1


@pytest.mark.parametrize(
    "moving",
    [
        "main",
        "master",
        "HEAD",
        "develop",
        "gh-pages",
        "latest",
        "models",
        "models-latest",
        "refs/heads/main",
        "v1.0.0",
    ],
)
def test_the_pinning_check_would_catch_a_reference_that_moves(moving):
    """What the check above is able to catch, said in its own terms.

    ``v1.0.0`` is in here not because a tag moves but because a tag shaped
    like a version is what HACS reads as one of the integration's.
    """
    assert not re.fullmatch(PINNED_REF, moving)


def test_the_bundles_in_this_repository_are_the_ones_recorded():
    """What the tag serves is, file by file, what ``const.py`` records.

    Published bytes that did not match would be refused by every
    installation, and nothing short of hashing them here would say so before
    the tag was cut.
    """
    checked = 0
    for name, source in _listed().items():
        for filename, expected in (*source.files.items(), *source.optional.items()):
            path = REPOSITORY / "models" / name / filename
            assert path.is_file(), f"models/{name}/{filename} is not here"
            data = path.read_bytes()
            assert len(data) == expected.size, f"{name}/{filename}"
            assert hashlib.sha256(data).hexdigest() == expected.sha256, (
                f"{name}/{filename}"
            )
            checked += 1
    # Four bundles of three files. Without this a record gone empty, or a
    # loop that read nothing, would pass for a repository that matched.
    assert checked == 12


def test_every_published_bundle_carries_the_licence_it_is_redistributed_under():
    """The licences ask to travel with the weights, so they sit beside them.

    They are not fetched: an installation downloads only the files recorded
    for it, and a name that is not recorded is never asked for.
    """
    for name, source in _listed().items():
        licence = REPOSITORY / "models" / name / "LICENSE"
        assert licence.is_file(), name
        assert licence.stat().st_size > 0, name
        assert "LICENSE" not in {*source.files, *source.optional}, name


# -- whether this machine asks for the file onnxruntime would open ----------


def test_the_file_an_installation_may_skip_is_the_one_the_engine_opens():
    """One name, in one place: fetch skips exactly what engine opens."""
    assert fetch.ONNX_FILE == engine.ONNX_FILE
    for name, source in _listed().items():
        assert set(source.optional) == {engine.ONNX_FILE}, name


@pytest.mark.parametrize("runs_onnx", [True, False])
def test_what_is_asked_for_is_the_record_less_at_most_the_onnx_model(runs_onnx):
    """Skipped by policy, never by accident.

    The one file a machine may decide against is ``model.onnx``, and only
    when onnxruntime is not there to open it. Every other recorded file is
    asked for whatever the policy says, and nothing is invented.
    """
    for name, source in _listed().items():
        wanted = fetch._wanted(source, runs_onnx=runs_onnx)
        recorded = {**source.files, **source.optional}
        assert set(recorded) - set(wanted) == (
            set() if runs_onnx else {engine.ONNX_FILE}
        ), name
        assert set(source.files) <= set(wanted), name
        assert set(wanted) <= set(recorded), name
        # The record travels with the name: a file is asked for at the size
        # and digest recorded for it, never at another's.
        for filename, expected in wanted.items():
            assert expected == recorded[filename], (name, filename)


def test_an_optional_file_with_nothing_recorded_is_skipped_either_way():
    """A blank record is how a model says it publishes no onnx at all."""
    source = ModelSource(
        BASE,
        {"graph.json": _recorded(GRAPH)},
        {"model.onnx": BundleFile(sha256="", size=0)},
    )
    for runs_onnx in (True, False):
        assert set(fetch._wanted(source, runs_onnx=runs_onnx)) == {"graph.json"}


def test_onnxruntime_is_found_when_a_spec_comes_back(monkeypatch):
    monkeypatch.setattr(
        fetch, "find_spec", lambda name: types.SimpleNamespace(name=name)
    )
    assert REAL_RUNS_ONNX() is True


def test_onnxruntime_is_not_found_when_no_spec_comes_back(monkeypatch):
    monkeypatch.setattr(fetch, "find_spec", lambda name: None)
    assert REAL_RUNS_ONNX() is False


@pytest.mark.parametrize(
    "blew_up",
    [
        ImportError("half removed"),
        ModuleNotFoundError("no parent"),
        ValueError("__spec__ is None"),
        AttributeError("no loader"),
        TypeError("a path entry of its own"),
        RuntimeError("a finder that threw"),
        OSError("the disk said no"),
        RecursionError("a path hook that loops"),
    ],
)
def test_a_look_up_that_cannot_answer_says_no_onnxruntime(monkeypatch, blew_up):
    """Any failure is a "no", because numpy runs the model either way.

    Being wrong here costs bytes that were not downloaded. Being wrong the
    other way would hand the engine a file nothing had checked for it.
    """

    def raise_it(name: str):
        raise blew_up

    monkeypatch.setattr(fetch, "find_spec", raise_it)
    assert REAL_RUNS_ONNX() is False


def test_the_look_up_is_the_real_one_on_this_machine():
    """No wheel exists for this interpreter, so it must answer no.

    Without this every test above could be passing against a stub while the
    real look-up was broken.
    """
    assert REAL_RUNS_ONNX() is False
    assert find_spec("onnxruntime") is None


async def test_looking_for_onnxruntime_does_not_import_it(
    hass, aioclient_mock, monkeypatch
):
    """Importing it would load a native library on every fetch."""
    monkeypatch.setattr(fetch, "_runs_onnx", REAL_RUNS_ONNX)
    imported = builtins.__import__

    def refuse(name, *arguments, **options):
        if name == "onnxruntime" or name.startswith("onnxruntime."):
            raise AssertionError("onnxruntime was imported")
        return imported(name, *arguments, **options)

    monkeypatch.setattr(builtins, "__import__", refuse)
    _serve_all(aioclient_mock)

    await async_fetch_model(hass, "tiny")

    assert "onnxruntime" not in sys.modules


async def test_the_look_up_is_not_made_on_the_event_loop(
    hass, aioclient_mock, monkeypatch
):
    """``find_spec`` reads the filesystem, which the loop may not do."""
    ran_on: list[int] = []

    def note() -> bool:
        ran_on.append(threading.get_ident())
        return REAL_RUNS_ONNX()

    # Where there is a Supervisor the question never arises: the add-on
    # opens the file, and nothing is looked for on this disk at all.
    _without_a_supervisor(monkeypatch)
    monkeypatch.setattr(fetch, "_runs_onnx", note)
    _serve_all(aioclient_mock)
    loop = threading.get_ident()

    await async_fetch_model(hass, "tiny")

    assert ran_on
    assert loop not in ran_on


async def test_without_onnxruntime_the_onnx_model_is_never_asked_for(
    hass, aioclient_mock, root, monkeypatch
):
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _without_onnxruntime(monkeypatch)
    # It would be served, and would match, were it asked for at all.
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 2
    assert _on_disk(root) == ["tiny", "tiny/graph.json", "tiny/weights.npz"]


async def test_the_add_ons_machine_fetches_the_onnx_core_cannot_open(
    hass, aioclient_mock, root, monkeypatch
):
    """Where a Supervisor exists, the models are opened in the add-on.

    ``find_spec`` answers for Home Assistant's own process, and on Home
    Assistant OS that answer is always no: onnxruntime publishes no musl
    wheel, and Core could not install one if it did. The process that opens
    these models there is the add-on's, a Debian container where it is
    installed. Asking Core alone would leave the bundle onnx-less on
    exactly the installations built to run it, and the add-on would buy
    nothing at all.
    """
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    # Only the first half of ``_without_onnxruntime``: this process cannot
    # open it, and the Supervisor the shared fixtures give every test can.
    monkeypatch.setattr(fetch, "_runs_onnx", lambda: False)
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)

    directory = await async_fetch_model(hass, "tiny")

    assert (directory / "model.onnx").read_bytes() == ONNX
    assert aioclient_mock.call_count == 3
    assert _on_disk(root) == [
        "tiny",
        "tiny/graph.json",
        "tiny/model.onnx",
        "tiny/weights.npz",
    ]


async def test_gaining_a_supervisor_brings_the_onnx_model_down(
    hass, aioclient_mock, monkeypatch
):
    """The Supervisor is looked for afresh too, and never remembered.

    Its twin for onnxruntime is above. An installation migrated from
    Container to Home Assistant OS keeps its config directory, and the
    bundle in it is missing the one file the add-on needs; the next set-up
    sees that and fetches the whole bundle again.
    """
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    monkeypatch.setattr(fetch, "_runs_onnx", lambda: False)
    there = {"supervisor": False}
    monkeypatch.setattr(supervisor, "is_hassio", lambda hass_: there["supervisor"])
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)
    directory = await async_fetch_model(hass, "tiny")
    assert not (directory / "model.onnx").exists()
    aioclient_mock.clear_requests()
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)

    there["supervisor"] = True
    await async_fetch_model(hass, "tiny")

    assert (directory / "model.onnx").read_bytes() == ONNX
    assert aioclient_mock.call_count == 3


async def test_without_onnxruntime_the_bundle_is_not_fetched_again(
    hass, aioclient_mock, monkeypatch
):
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _without_onnxruntime(monkeypatch)
    _serve_all(aioclient_mock)
    await async_fetch_model(hass, "tiny")
    aioclient_mock.clear_requests()

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 0


async def test_gaining_onnxruntime_brings_the_onnx_model_down(
    hass, aioclient_mock, root, monkeypatch
):
    """The answer picked for the machine that installs onnxruntime later.

    The look-up is made afresh on every call, so the next set-up sees the
    file is wanted and missing, and fetches the whole bundle again -- never
    patching one file into a directory that is already published.
    """
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    here = {"onnxruntime": False}
    _without_a_supervisor(monkeypatch)
    monkeypatch.setattr(fetch, "_runs_onnx", lambda: here["onnxruntime"])
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)
    directory = await async_fetch_model(hass, "tiny")
    assert not (directory / "model.onnx").exists()
    aioclient_mock.clear_requests()
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)

    here["onnxruntime"] = True
    await async_fetch_model(hass, "tiny")

    assert (directory / "model.onnx").read_bytes() == ONNX
    assert aioclient_mock.call_count == 3
    assert _on_disk(root) == [
        "tiny",
        "tiny/graph.json",
        "tiny/model.onnx",
        "tiny/weights.npz",
    ]


async def test_losing_onnxruntime_leaves_a_sound_bundle_alone(
    hass, aioclient_mock, root, monkeypatch
):
    """Its twin: the file stays, is still checked, and nothing is fetched.

    An onnx on the disk of a machine that can no longer open it is not a
    corrupt bundle.
    """
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)
    directory = await async_fetch_model(hass, "tiny")
    aioclient_mock.clear_requests()

    _without_onnxruntime(monkeypatch)
    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == 0
    assert (directory / "model.onnx").read_bytes() == ONNX


@pytest.mark.parametrize("runs_onnx", [True, False])
@pytest.mark.parametrize("spoiled", ["graph.json", "weights.npz", "model.onnx"])
async def test_a_file_on_disk_that_does_not_match_is_refetched_either_way(
    hass, aioclient_mock, root, monkeypatch, spoiled, runs_onnx
):
    """What is on the disk is read whether this machine asked for it or not.

    An onnx fetched before onnxruntime was removed is still hashed, so a
    damaged one is still thrown out -- and thrown out, not kept, since the
    machine no longer asks for it.
    """
    monkeypatch.setitem(MODELS, "tiny", _with_onnx())
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)
    directory = await async_fetch_model(hass, "tiny")
    body = {**BODIES, "model.onnx": ONNX}[spoiled]
    (directory / spoiled).write_bytes(_one_byte_changed(body, 0))
    aioclient_mock.clear_requests()
    _serve_all(aioclient_mock)
    _serve(aioclient_mock, "model.onnx", ONNX)
    _without_a_supervisor(monkeypatch)
    monkeypatch.setattr(fetch, "_runs_onnx", lambda: runs_onnx)

    await async_fetch_model(hass, "tiny")

    assert aioclient_mock.call_count == (3 if runs_onnx else 2)
    expected = ["tiny", "tiny/graph.json", "tiny/weights.npz"]
    if runs_onnx:
        expected.insert(2, "tiny/model.onnx")
    assert _on_disk(root) == expected


def test_a_download_error_is_a_vision_error():
    assert issubclass(VisionDownloadError, VisionError)
