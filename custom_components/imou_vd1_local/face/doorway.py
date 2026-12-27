"""The socket the add-on calls, opened before anything heavy is loaded.

**Why this is not simply the worker's job.** The worker owns this socket
once it exists, and makes one itself if it finds none. But the worker is
``client.py``, which imports numpy, and the whole point of the face
feature's lazy imports is that an installation which never recognises a
face never pays for the engine. Making a worker at set-up just to get a
socket would load numpy on every start of every Home Assistant that has a
Supervisor, for nothing.

So the socket is made here, where the standard library is all there is,
and the worker takes it over when something finally asks for a face. One
socket either way; the difference is only when it exists.

**And when it exists matters.** The add-on starts before Home Assistant --
``startup: services`` -- and calls every half second until something
answers. Made at the first look instead, this would not exist until
somebody stood at the door, so a freshly installed add-on would say
"waiting for Home Assistant to listen" in its log for hours and nobody
could tell that from a fault.
"""

from __future__ import annotations

import contextlib
import logging
import socket
from pathlib import Path

from homeassistant.core import HomeAssistant

from ..const import DOMAIN

_LOGGER = logging.getLogger(__name__)

#: Where the one open socket waits for a worker to take it over.
DATA = f"{DOMAIN}_face_doorway"

#: How many of the add-on's calls the kernel holds. The worker uses the
#: same number when it makes its own; they are the same socket as far as
#: the add-on is concerned, and a difference between them would be a
#: difference nobody chose.
QUEUED = 4


def wait(hass: HomeAssistant, path: Path) -> None:
    """Listen at ``path`` for the add-on, if nothing is listening yet.

    Quiet about every way it can fail. Not having this costs the first
    visitor of the day a couple of seconds, and an owner the comfort of
    seeing the add-on connect; it costs nobody a verdict, because the
    worker makes its own socket when it finds none here.
    """
    if hass.data.get(DATA) is not None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not answering(path):
            # Ours, from a Home Assistant that is no longer running.
            path.unlink()
        listening = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listening.bind(str(path))
            # Set rather than asked for at creation, because the umask has
            # a say there. It keeps out another user; what keeps out
            # another add-on is that this directory is mapped read-only
            # into every one of them.
            path.chmod(0o600)
            listening.listen(QUEUED)
            listening.setblocking(False)
        except BaseException:
            listening.close()
            raise
    except OSError as error:
        _LOGGER.debug("the face add-on cannot be waited for at %s: %s", path, error)
        return
    hass.data[DATA] = (path, listening)
    _LOGGER.debug("waiting for the face add-on to call at %s", path)


def taken(hass: HomeAssistant, path: Path) -> socket.socket | None:
    """The socket waiting at ``path``, handed over for good.

    Removed from ``hass.data`` as it is handed over, so that whoever takes
    it is the only one who may close it -- and so that a worker closing is
    not a door that has quietly stopped listening for ever.
    """
    waiting = hass.data.get(DATA)
    if waiting is None or waiting[0] != path:
        return None
    del hass.data[DATA]
    return waiting[1]


def close(hass: HomeAssistant) -> None:
    """Stop waiting, and leave no name behind.

    Does nothing once a worker has taken the socket over: that one closes
    it with the worker, in ``client.py``.
    """
    waiting = hass.data.pop(DATA, None)
    if waiting is None:
        return
    path, listening = waiting
    listening.close()
    with contextlib.suppress(OSError):
        path.unlink()


def answering(path: Path) -> bool:
    """Whether something is listening at ``path`` right now.

    Asked before a name left behind by a Home Assistant that is no longer
    running is removed, so that a second door in *this* Home Assistant is
    never mistaken for one.
    """
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.5)
        probe.connect(str(path))
    except OSError:
        return False
    finally:
        probe.close()
    return True
