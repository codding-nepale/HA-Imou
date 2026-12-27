"""Fetching a model's bundle, and refusing one that is not what was recorded.

The bundles are published in this repository, under ``models/``, but they are
not installed with the integration: they are downloaded on first use into
Home Assistant's config directory. What arrives is handed to numpy and, where
it can be, to onnxruntime, so nothing is trusted that does not match the size
and SHA-256 recorded for it in ``MODELS``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import shutil
import tempfile
from functools import partial
from importlib.util import find_spec
from pathlib import Path

from aiohttp import ClientError, ClientTimeout
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from yarl import URL

from ..const import (
    DOMAIN,
    MODEL_DOWNLOAD_TIMEOUT,
    MODEL_MAX_REDIRECTS,
    MODELS,
    BundleFile,
    ModelSource,
)
# The one file an installation may decide against is the one the engine opens;
# taking the name from there is what keeps the two from ever drifting apart.
from .engine import ONNX_FILE
from .errors import VisionDownloadError

_LOGGER = logging.getLogger(__name__)

_CHUNK = 64 * 1024
_REDIRECTS = (301, 302, 303, 307, 308)
# How a server says that it does not have a file, now or any more.
_NOT_PUBLISHED = (404, 410)
_LOCKS = f"{DOMAIN}_model_locks"


async def async_fetch_model(hass: HomeAssistant, name: str) -> Path:
    """Return the directory of the verified bundle ``name``.

    It is downloaded only if it is not there, or no longer matches what is
    recorded -- as after an update that records a newer model. The files are
    gathered in a directory of their own and moved into place in one step,
    once every one of them has matched.

    Every call reads and hashes the whole bundle, tens of megabytes for the
    largest: call it once when a model is set up, not for each frame.

    Who will open ``model.onnx`` is looked up afresh every call and never
    remembered, so that a machine which gains onnxruntime -- or a Supervisor
    -- afterwards fetches the file it skipped the next time a model is set up.
    """
    source = MODELS.get(name)
    if source is None:
        raise VisionDownloadError(f"unknown model: {name!r}")
    _check_source(name, source)
    wanted = _wanted(source, runs_onnx=await _asks_for_onnx(hass))

    root = Path(hass.config.path(DOMAIN, "models"))
    directory = root / name
    # Two callers at once would otherwise both download, and then race to
    # move their copy into place.
    locks: dict[str, asyncio.Lock] = hass.data.setdefault(_LOCKS, {})
    async with locks.setdefault(name, asyncio.Lock()):
        if await hass.async_add_executor_job(
            _is_verified, directory, source, wanted
        ):
            return directory
        try:
            await _async_replace(hass, directory, source, wanted)
        # A full disk and a dropped connection are alike to the caller. So is
        # a redirect to a host name that cannot be encoded, which aiohttp
        # raises as a UnicodeError of its own: the server chooses that name.
        except (ClientError, OSError, UnicodeError) as error:
            raise VisionDownloadError(
                f"{name}: download failed ({type(error).__name__})"
            ) from error
    return directory


def _check_source(name: str, source: ModelSource) -> None:
    """Refuse, before anything is touched, an entry that cannot be trusted."""
    for part in (name, *source.files, *source.optional):
        # Joined to a path, ``..`` or a leading slash would lead anywhere.
        if part in ("", "..") or Path(part).name != part:
            raise VisionDownloadError(f"{part!r} is not a plain name")
    # A leading dot is how a download in progress is told from a model.
    if name.startswith("."):
        raise VisionDownloadError(f"{name!r} is not a plain name")
    wanted = {**source.files, **_published(source)}
    for filename, expected in wanted.items():
        if not re.fullmatch("[0-9a-f]{64}", expected.sha256) or expected.size < 1:
            raise VisionDownloadError(
                f"{name}/{filename}: its size and digest are not recorded"
            )


def _published(source: ModelSource) -> dict[str, BundleFile]:
    """The optional files there is something recorded about.

    One left wholly blank cannot be checked, so it is neither asked for nor
    accepted. One half filled in is a mistake, and is left to be refused.
    """
    return {
        filename: expected
        for filename, expected in source.optional.items()
        if expected.sha256 or expected.size
    }


async def _asks_for_onnx(hass: HomeAssistant) -> bool:
    """Whether anything on this machine will open ``model.onnx``.

    Two processes may, and only one of them is this one. Where there is a
    Supervisor the models are opened in the add-on, a Debian container where
    onnxruntime installs normally and runs the detector some twenty times
    faster; ``find_spec`` cannot see into it, and on Home Assistant OS it
    always answers no for Core -- onnxruntime publishes no musl wheel.
    Asking Core alone would skip the file on exactly the installations built
    to use it, and the add-on would then fall back to numpy, buying nothing.

    So the Supervisor is asked first, and cheaply: ``faces_possible`` is a
    set lookup against ``hass.config.components``, no filesystem, nothing to
    hand an executor. Only where there is none does it cost a thread.

    An installation with a Supervisor that never installs the add-on pays
    the file's bytes for nothing. That is the side to be wrong on: the other
    is a model that cannot be opened by the only thing meant to open it.
    """
    # Imported here, not above: ``supervisor`` is what holds the integration's
    # one Supervisor import, and this module is also read by tools that have
    # no Home Assistant to speak to.
    from ..supervisor import faces_possible

    if faces_possible(hass):
        return True
    return await hass.async_add_executor_job(_runs_onnx)


def _runs_onnx() -> bool:
    """Whether onnxruntime is installed here -- without importing it.

    ``find_spec`` searches the filesystem, which may not be done on the event
    loop: every caller hands this to an executor.

    Anything it raises is a "no". A distribution half removed, a path hook of
    its own, a namespace package where a module was expected: none of them is
    an onnxruntime that could open a model, and the numpy engine runs every
    model either way. The cost of answering "no" wrongly is bytes not
    downloaded, never a model that will not run.
    """
    try:
        return find_spec("onnxruntime") is not None
    except Exception:
        _LOGGER.debug("onnxruntime could not be looked for", exc_info=True)
        return False


def _wanted(source: ModelSource, *, runs_onnx: bool) -> dict[str, BundleFile]:
    """Of everything recorded for ``source``, what this machine asks for.

    ``model.onnx`` is the single file a machine may decide against: only
    onnxruntime opens it, and where that cannot be imported nothing ever
    would. Skipping it is about half a bundle's bytes left on the server.

    It is a decision and not an omission, and the difference is kept sharp:
    the file stays in the record, one that arrives wrong is still refused,
    and one an earlier fetch left on the disk is still read and still
    checked. The choosing is done among the optional files alone, so that a
    required file can never be dropped by it, whatever it comes to be called.
    """
    optional = {
        filename: expected
        for filename, expected in _published(source).items()
        if runs_onnx or filename != ONNX_FILE
    }
    return {**source.files, **optional}


def _is_verified(
    directory: Path, source: ModelSource, wanted: dict[str, BundleFile]
) -> bool:
    """Whether ``directory`` holds everything asked for, and no unrecorded file.

    Read again each time rather than taken on trust: the record changes with
    an update, a disk can damage a file, and the engine would open a
    ``model.onnx`` that had simply been left lying there.

    Everything found is read, not only what was asked for. So a ``model.onnx``
    fetched before onnxruntime was uninstalled is kept and checked rather than
    counted against the bundle -- losing onnxruntime does not make a sound
    bundle a broken one -- while asking for one that is not there does leave
    the bundle incomplete, which is how gaining onnxruntime fetches it.
    """
    try:
        present = {path.name for path in directory.iterdir()}
        recorded = {**source.files, **_published(source)}
        if not set(wanted) <= present <= set(recorded):
            return False
        for filename in present:
            expected = recorded[filename]
            path = directory / filename
            if path.stat().st_size != expected.size:
                return False
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected.sha256:
                    return False
    except OSError:
        return False
    return True


async def _async_replace(
    hass: HomeAssistant,
    directory: Path,
    source: ModelSource,
    wanted: dict[str, BundleFile],
) -> None:
    """Download the bundle beside ``directory``, then move it there.

    The whole of ``wanted`` is fetched, never the one file that is missing:
    a bundle is published in one step and never patched in place, so a
    machine that has just gained onnxruntime downloads all of it again.
    """
    staging = await hass.async_add_executor_job(_make_staging, directory)
    try:
        for filename, expected in wanted.items():
            await _async_download(
                hass,
                URL(source.url) / filename,
                staging / "new" / filename,
                expected,
                f"{directory.name}/{filename}",
                optional=filename not in source.files,
            )
        await hass.async_add_executor_job(_publish, staging, directory)
    # Whatever happened, a cancellation included.
    finally:
        await hass.async_add_executor_job(
            partial(shutil.rmtree, staging, ignore_errors=True)
        )


def _make_staging(directory: Path) -> Path:
    """A fresh place to download into, on the same filesystem as ``directory``.

    Its leading dot keeps it from ever being taken for a model. One left over
    from a run that was killed outright is cleared first, since nothing else
    ever would and the largest model is tens of megabytes.
    """
    root, prefix = directory.parent, f".{directory.name}."
    root.mkdir(parents=True, exist_ok=True)
    # Only what ``mkdtemp`` would have named: ``.tiny.x.`` followed by its
    # suffix also begins with ``.tiny.``, and is another model's download.
    abandoned = re.compile(re.escape(prefix) + "[a-z0-9_]{8}")
    for leftover in root.iterdir():
        if abandoned.fullmatch(leftover.name):
            shutil.rmtree(leftover, ignore_errors=True)
    staging = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    (staging / "new").mkdir()
    return staging


def _publish(staging: Path, directory: Path) -> None:
    """Move the finished download into place, setting aside what was there."""
    if directory.exists():
        directory.rename(staging / "old")
    (staging / "new").rename(directory)


async def _async_download(
    hass: HomeAssistant,
    url: URL,
    path: Path,
    expected: BundleFile,
    label: str,
    *,
    optional: bool,
) -> None:
    """Write what ``url`` serves to ``path``, if it is what was recorded.

    An ``optional`` file the server does not have is not an error: nothing is
    written.

    Redirects are followed by hand: left to itself the session would follow
    one to plain HTTP without a word. Errors name the file by ``label`` and
    not by address, which after a redirect can carry a signature.
    """
    session = async_get_clientsession(hass)
    for _ in range(MODEL_MAX_REDIRECTS + 1):
        if url.scheme != "https":
            raise VisionDownloadError(f"{label}: refusing a URL that is not HTTPS")
        async with session.get(
            url,
            allow_redirects=False,
            # A compressed reply would declare a length that is not the file's.
            headers={"Accept-Encoding": "identity"},
            timeout=ClientTimeout(total=MODEL_DOWNLOAD_TIMEOUT),
        ) as response:
            if response.status in _REDIRECTS:
                try:
                    url = url.join(URL(response.headers.get("Location", "")))
                except ValueError as error:
                    raise VisionDownloadError(f"{label}: garbled redirect") from error
                continue
            if optional and response.status in _NOT_PUBLISHED:
                # Asked for only because something is recorded for it, so
                # the server not having it is a fault in the publishing and
                # not a state to pass over in silence: the bundle will come
                # out short of it, and be fetched again at the next set-up.
                _LOGGER.warning(
                    "%s: recorded, but the server does not have it (HTTP %s)",
                    label,
                    response.status,
                )
                return
            if response.status != 200:
                raise VisionDownloadError(f"{label}: HTTP status {response.status}")
            declared = response.headers.get("Content-Length")
            if declared is None:
                raise VisionDownloadError(f"{label}: no declared length")
            if declared != str(expected.size):
                raise VisionDownloadError(
                    f"{label}: declares {declared!r} bytes, not {expected.size}"
                )

            digest = hashlib.sha256()
            received = 0
            file = await hass.async_add_executor_job(path.open, "xb")
            try:
                async for chunk in response.content.iter_chunked(_CHUNK):
                    received += len(chunk)
                    # Before the write, so that no more than was recorded
                    # ever lands on the disk, whatever was declared.
                    if received > expected.size:
                        raise VisionDownloadError(f"{label}: longer than recorded")
                    digest.update(chunk)
                    await hass.async_add_executor_job(file.write, chunk)
            finally:
                await hass.async_add_executor_job(file.close)

        if received != expected.size:
            raise VisionDownloadError(f"{label}: truncated at {received} bytes")
        if digest.hexdigest() != expected.sha256:
            raise VisionDownloadError(f"{label}: digest does not match")
        return
    raise VisionDownloadError(f"{label}: too many redirects")
