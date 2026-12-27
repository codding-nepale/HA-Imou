"""Proving, to each other, that the two ends of the add-on's socket are ours.

**Why there is anything to prove.** The kernel cannot say who is on the
other end: across two containers ``SO_PEERCRED`` gives a pid from another
namespace and a uid that is root on both sides. And what is on the other
end is handed the frames of somebody's doorstep, while what it replies
becomes a verdict about who is standing at the door.

**Where this sits, which matters more than the handshake does.** Home
Assistant listens inside its own configuration directory and the add-on
calls. That directory is mapped into the add-on **read-only**, and a
read-only mount is the right shape for exactly this: a process may connect
to a unix socket through one, and may not unlink a file, create one, or
bind its own. So no add-on can take Home Assistant's place and relay -- and
a handshake alone would not have stopped one that could, since it could
have passed the handshake between the two real ends and read everything
after it.

It began in ``/share``, which is the only directory the Supervisor mounts
read-write into both containers, and which is the same ``/share`` for every
add-on the owner installed, all of them root. That was the hole; moving the
rendezvous closed it, and left this add-on with no writable mapping at all.

**What the handshake adds on top.** The configuration directory is mapped
by more than one kind of add-on, and this says which of them is Home
Assistant. The secret is a file in that directory, 0600, written by Home
Assistant and never by anybody else.

An add-on that maps the configuration directory can read this secret.
Nothing here can prevent that, and nothing needs to: the same mapping gives
it ``secrets.yaml`` and ``.storage``, so it already holds Home Assistant's
own credentials and can do anything the owner can. What it still cannot do
is interpose -- the kernel refuses it that.

**One file, two containers, no second version.** The add-on loads this
module from the integration by path, the way it runs the worker, rather than
carrying a copy. Two implementations of a handshake drift, and the day they
drift the door falls back to numpy and nobody knows why. So this module
imports nothing of Home Assistant's, nothing relative, and nothing that
needs installing -- it must stay loadable, on its own, by a container that
has only the standard library.

**The exchange**, fresh in both directions so that neither side can be
replayed from a recording of an earlier one:

===============  =======================================================
Core to add-on   ``MAGIC`` (8) then a nonce of its own (32)
add-on to Core   its own nonce (32), then ``HMAC(secret, "addon" + both)``
Core to add-on   ``HMAC(secret, "core" + both)``
===============  =======================================================

The secret itself never crosses. The two macs are built over the same two
nonces with a different word in front, so neither answer can be turned round
and used as the other.
"""

from __future__ import annotations

import hmac
import os
import secrets
from hashlib import sha256
from pathlib import Path

#: Said first, so that an add-on from before this existed -- or a stranger
#: that bound the path -- is told apart from a secret that does not match.
MAGIC = b"VD1FACE1"

#: Sizes, fixed, so that every read is for a known number of bytes and the
#: handshake needs no framing of its own.
NONCE = 32
MAC = sha256().digest_size

#: Where the secret lives, under the domain's own folder in Home Assistant's
#: configuration directory: ``<config>/imou_vd1_local/face.secret``. The
#: add-on sees the same file at ``/homeassistant/imou_vd1_local/face.secret``.
SECRET_NAME = "face.secret"

#: Shorter than this is not a secret, and is refused rather than used. A
#: file truncated by a full disk would otherwise be a weak key nobody saw.
SHORTEST = 32


class Unproven(Exception):
    """The other end of this socket did not prove it was ours.

    ``ended_early`` tells the two reasons apart, and they are not alike.
    A stream that stopped is almost always a container restarting, and
    costs nothing but this exchange. An answer that was given and did not
    match is something holding a connection it should not have, and is
    worth saying loudly.
    """

    def __init__(self, said: str, *, ended_early: bool = False) -> None:
        super().__init__(said)
        self.ended_early = ended_early


def secret_at(folder: str | os.PathLike[str]) -> bytes:
    """The secret in ``folder``, written first if it is not there yet.

    Home Assistant's side calls this; the add-on only ever reads, because it
    maps the configuration directory read-only. An add-on started before the
    integration has ever asked for a worker therefore finds no file, says so
    in its log, and works the moment Home Assistant has written one.

    Written through a temporary name in the same directory and moved into
    place, so that a reader never sees a half-written secret, and created
    with its mode rather than chmod-ed afterwards, so that it is never
    readable by anybody else even for an instant.
    """
    directory = Path(folder)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / SECRET_NAME
    try:
        return read_secret(path)
    except Unproven:
        pass
    fresh = secrets.token_bytes(SHORTEST)
    beside = directory / f".{SECRET_NAME}.{os.getpid()}"
    try:
        opened = os.open(beside, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with open(opened, "wb") as writing:
            writing.write(fresh)
        os.replace(beside, path)
    except BaseException:
        beside.unlink(missing_ok=True)
        raise
    return fresh


def read_secret(path: str | os.PathLike[str]) -> bytes:
    """The secret at ``path``, or ``Unproven`` saying why there is none."""
    try:
        held = Path(path).read_bytes()
    except OSError as error:
        raise Unproven(f"no secret at {path} ({type(error).__name__})") from error
    if len(held) < SHORTEST:
        raise Unproven(f"the secret at {path} is too short to be one")
    return held


def _mac(secret: bytes, who: bytes, asked: bytes, answered: bytes) -> bytes:
    """What ``who`` has to say over the two nonces to be believed."""
    return hmac.new(secret, who + b":" + asked + answered, sha256).digest()


async def offer(read_exactly, write, secret: bytes) -> None:
    """Home Assistant's side: challenge, check the answer, answer in turn.

    ``read_exactly`` returns exactly the number of bytes asked for or
    raises; ``write`` takes bytes and may be a coroutine function or not.
    Both are plain callables on purpose: one side of this socket is an
    asyncio stream and the other a raw socket, and this module has no
    business knowing which.
    """
    asked = secrets.token_bytes(NONCE)
    await _put(write, MAGIC + asked)
    said = await _get(read_exactly, NONCE + MAC)
    answered, theirs = said[:NONCE], said[NONCE:]
    if not hmac.compare_digest(theirs, _mac(secret, b"addon", asked, answered)):
        raise Unproven("what is on the other end of this is not the add-on")
    await _put(write, _mac(secret, b"core", asked, answered))


async def answer(read_exactly, write, secret: bytes) -> None:
    """The add-on's side: be challenged, answer, and challenge back.

    The caller is proved before a worker is started, so an impostor costs a
    closed connection rather than four models and 250 MB.
    """
    said = await _get(read_exactly, len(MAGIC) + NONCE)
    if not hmac.compare_digest(said[: len(MAGIC)], MAGIC):
        raise Unproven("the caller did not say what it was")
    asked = said[len(MAGIC) :]
    answered = secrets.token_bytes(NONCE)
    await _put(write, answered + _mac(secret, b"addon", asked, answered))
    theirs = await _get(read_exactly, MAC)
    if not hmac.compare_digest(theirs, _mac(secret, b"core", asked, answered)):
        raise Unproven("the caller is not this Home Assistant")


async def _get(read_exactly, how_many: int) -> bytes:
    """``how_many`` bytes, or ``Unproven``: a short read is not an answer."""
    try:
        said = await read_exactly(how_many)
    except Exception as error:
        raise Unproven(
            f"the exchange ended early ({type(error).__name__})",
            ended_early=True,
        ) from error
    if len(said) != how_many:
        raise Unproven("the exchange ended early", ended_early=True)
    return said


async def _put(write, data: bytes) -> None:
    """Writes, whether the other end's ``write`` waits or not."""
    try:
        sent = write(data)
        if sent is not None:
            await sent
    except Exception as error:
        raise Unproven(
            f"the exchange could not go on ({type(error).__name__})",
            ended_early=True,
        ) from error
