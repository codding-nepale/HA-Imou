"""What crosses the socket between Home Assistant and the face worker.

A message is four bytes giving the header's length, big end first, the
header as JSON, then the bytes of each array the header describes, in order.
Nothing else is ever read off the wire: the worker is the less trusted of the
two sides, and nothing it sends is turned into anything but numbers, text and
arrays of numbers.

A header is believed only as far as it agrees with itself and with what
arrives. A message that does not is refused whole, with ``ProtocolError``,
and nothing is padded to make it fit.

Both sides import this, so it imports neither, and nothing of Home
Assistant. It does import numpy: the worker must be confined first.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import struct
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

# How long the rest of a message may take once its first byte is in. It is
# bytes over a local socket, with no engine work inside it.
FRAME_TIMEOUT = 10.0

# Ceilings on what a header may ask a reader to hold, far above a few
# seconds of frames at a working width.
MAX_HEADER = 1 << 20
MAX_PAYLOAD = 1 << 28

# The two questions this protocol carries. The kind is read first, and an
# unknown one is refused before any model is opened or any frame looked at:
# a request nobody wrote must not fall through to the one that judges.
VERDICT = "verdict"
SCORES = "scores"
#: Detection alone, over a run of frames, with every face's box sent back
#: for drawing. Not a judgement: nothing is named, nothing is called
#: living, and nothing is refused for having two people in it. A debug
#: view's whole job is to show what the detector saw, and at this door
#: what it usually sees is more than one person.
BOXES = "boxes"

# The largest face a reading may claim, in the pixels of the frame it was
# found in. Far above any picture this camera makes, and finite, which is
# the point: the sizes are taken a median of, and a median of two numbers
# near the top of a float is infinity.
MAX_FACE = 1 << 16

# How many eye spacings a reply may carry: one a kept frame. A take is
# capped at 150 frames on the asking side, and this is comfortably above
# that and finite -- the point of the ceiling is that the list is read
# into memory whole before anything looks at it.
MOST_SPACINGS = 512

_DTYPES = frozenset({"|u1", "<u2", "<f4", "<f8"})
_ARRAYS = "_arrays"
_LENGTH = struct.Struct(">I")
_NAMES = ("live", "spoof", "undetermined")


class ProtocolError(Exception):
    """A message that cannot be trusted, or one that never arrived."""


class Closed(ProtocolError):
    """The other side hung up between two messages: nothing was cut short."""


def pack(header: dict, frames: Sequence[np.ndarray]) -> bytes:
    """One message. Refuses here whatever ``unpack`` would refuse there."""
    return b"".join(
        [_opening(header, frames), *(one.tobytes() for one in frames)]
    )


def _opening(header: dict, frames: Sequence[np.ndarray]) -> bytes:
    """A message up to its first array: the length, then the header."""
    if _ARRAYS in header:
        raise ProtocolError(f"{_ARRAYS} is the protocol's own key")
    specs = [
        {"dtype": one.dtype.str, "shape": list(one.shape), "nbytes": one.nbytes}
        for one in frames
    ]
    _check_specs(specs)
    try:
        encoded = json.dumps(
            {**header, _ARRAYS: specs}, allow_nan=False, default=_plain
        ).encode()
    except (TypeError, ValueError) as error:
        raise ProtocolError(f"the header cannot be written: {error}") from error
    if len(encoded) > MAX_HEADER:
        raise ProtocolError(f"a header of more than {MAX_HEADER} bytes")
    return _LENGTH.pack(len(encoded)) + encoded


async def unpack(
    reader: asyncio.StreamReader,
    *,
    timeout: float = FRAME_TIMEOUT,
    max_payload: int = MAX_PAYLOAD,
    max_header: int = MAX_HEADER,
) -> tuple[dict, list[np.ndarray]]:
    """The next message of ``reader``. The arrays are read-only.

    Waiting for a message to begin has no limit here, since an idle
    connection is not a fault: whoever expects an answer bounds that wait.
    Once it has begun, all of it must arrive within ``timeout`` seconds.
    Arrays of more than ``max_payload`` bytes in all, or a header of more
    than ``max_header``, are refused unread. A stream that ends before a
    message begins raises ``Closed``.
    """
    try:
        first = await reader.read(1)
        if not first:
            raise Closed("the connection closed")
        async with asyncio.timeout(timeout):
            return await _rest(reader, first, max_payload, max_header)
    except TimeoutError as error:
        raise ProtocolError(f"a message stalled for {timeout} s") from error
    except asyncio.IncompleteReadError as error:
        raise ProtocolError("the stream ended inside a message") from error
    except OSError as error:
        raise ProtocolError(f"the connection failed: {error}") from error


async def _rest(
    reader: asyncio.StreamReader,
    first: bytes,
    max_payload: int,
    max_header: int,
) -> tuple[dict, list[np.ndarray]]:
    (length,) = _LENGTH.unpack(first + await reader.readexactly(_LENGTH.size - 1))
    if length > max_header:
        raise ProtocolError(f"a header of more than {max_header} bytes")
    encoded = await reader.readexactly(length)
    try:
        header = json.loads(
            encoded.decode(), parse_constant=_finite, parse_float=_finite
        )
    except (ValueError, RecursionError) as error:
        raise ProtocolError(f"the header is not JSON: {error}") from error
    if not isinstance(header, dict):
        raise ProtocolError("the header is not a table")
    specs = header.pop(_ARRAYS, None)
    _check_specs(specs, max_payload)
    frames = []
    for spec in specs:
        body = await reader.readexactly(spec["nbytes"])
        frames.append(
            np.frombuffer(body, dtype=spec["dtype"]).reshape(spec["shape"])
        )
    return header, frames


def _check_specs(specs: Any, max_payload: int = MAX_PAYLOAD) -> None:
    """Every array is checked before the first byte of any of them is read."""
    if not isinstance(specs, list):
        raise ProtocolError("the header does not list its arrays")
    total = 0
    for spec in specs:
        if not isinstance(spec, dict):
            raise ProtocolError(f"not the description of an array: {spec!r:.80}")
        dtype, shape, nbytes = (
            spec.get("dtype"),
            spec.get("shape"),
            spec.get("nbytes"),
        )
        if not isinstance(dtype, str) or dtype not in _DTYPES:
            raise ProtocolError(f"an array of {dtype!r:.80} is not carried")
        if not (
            isinstance(shape, list)
            and 1 <= len(shape) <= 4
            and all(
                type(side) is int and 0 < side <= MAX_PAYLOAD for side in shape
            )
        ):
            raise ProtocolError(f"not the shape of an array: {shape!r:.80}")
        size = math.prod(shape) * np.dtype(dtype).itemsize
        if type(nbytes) is not int or nbytes != size:
            raise ProtocolError(
                f"shape {shape} of {dtype} is {size} bytes, not {nbytes!r:.80}"
            )
        total += size
        if total > max_payload:
            raise ProtocolError(f"arrays of more than {max_payload} bytes")


def _plain(value: Any) -> Any:
    """A numpy number as the Python one JSON knows."""
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    raise TypeError(f"{type(value).__name__} does not cross the wire")


def _finite(written: str) -> float:
    """Refuses ``NaN``, ``Infinity``, and a figure too large to be a float."""
    value = float(written)
    if not math.isfinite(value):
        raise ValueError(f"{written:.40} is not a finite number")
    return value


def request(light: str, bars: Any, detect: dict | None = None) -> dict:
    """The header of a question, with the bars the worker is to judge by.

    The worker cannot load them itself, so all of ``Thresholds`` goes, and
    it builds one from ``header["bars"]``: a bar left out fails there.

    ``detect`` is what the detector was measured to need at *this* door --
    a threshold and an input size, either of which may be ``None`` for the
    bundle's own. Both keys always travel, even when nothing was measured:
    the worker reads one shape, and "nobody measured this" is an answer a
    measurement gives too.
    """
    return {
        "kind": VERDICT,
        "light": light,
        "bars": dataclasses.asdict(bars),
        "detect": {
            "threshold": None if detect is None else detect.get("threshold"),
            "size": None if detect is None else detect.get("size"),
        },
    }


def boxes_request(detect: dict | None = None) -> dict:
    """The header of a look: every face of every frame, and no verdict.

    The same ``detect`` shape a verdict carries, for the same reason --
    a drawing that used another threshold than the door does would be a
    picture of a different machine.
    """
    return {
        "kind": BOXES,
        "detect": {
            "threshold": None if detect is None else detect.get("threshold"),
            "size": None if detect is None else detect.get("size"),
        },
    }


def scores_request(sizes: Sequence[int]) -> dict:
    """The header of a calibration: detection only, and nothing judged.

    The sizes are a request, not an instruction. The worker holds its own
    list of the ones it will run and refuses anything outside it, so a
    number off the wire never reaches a model's input shape.
    """
    return {"kind": SCORES, "sizes": [int(side) for side in sizes]}


#: The longest identity vector this will carry. SFace's is 128 numbers;
#: the bound is here so that a reply cannot be made large by claiming a
#: longer one, and is checked against the model's own length by whoever
#: compares it.
LONGEST_VECTOR = 1024

#: How many reads of the one face a verdict may carry. The worker asks
#: for five where the engine is fast enough to pay for them; this is the
#: ceiling a reply is held to, so that a worker cannot make one large by
#: claiming more. Eight vectors of 128 numbers is about twenty kilobytes
#: of JSON against a reply header capped at sixty-four.
MOST_READS = 8
#: How many faces one frame may be described with. A doorstep holds one
#: or two people.
MOST_FACES = 6


def boxes_from_header(data: Any) -> tuple[list, list]:
    """Every face of every frame, and a vector each, or ``ProtocolError``.

    One list a frame, oldest first; each row is ``x, y, width, height``
    in the pixels of the frame that was sent, the detector's own score,
    how live that face looked by itself -- ``-1`` where that could not
    be said, which is not the same as looking fake -- and which way it
    was turned, in degrees, ``0`` being square to the camera and
    positive the face's own left.

    **The turn rides in the row and not beside it**, like everything
    else that describes one face: two lists that have to be read
    together are two answers waiting to disagree.

    The vectors come back beside the boxes, one a face and in the same
    order, so that the integration can say who somebody is. An empty one
    is a face no vector could be taken from. They are compared and go no
    further: not onto the bus, not into a log, not drawn.

    Every number is checked. This becomes a rectangle drawn over a
    picture of somebody's doorstep with a name written beside it, and the
    worker is the less trusted of the two sides.
    """
    if not isinstance(data, dict):
        raise ProtocolError(f"not what was seen: {data!r:.200}")
    frames = data.get("boxes")
    if not isinstance(frames, list) or len(frames) > MOST_SPACINGS:
        raise ProtocolError(f"not boxes for a run: {frames!r:.80}")
    said = data.get("vectors")
    if said is None:
        said = [[] for _ in frames]
    if not isinstance(said, list) or len(said) != len(frames):
        raise ProtocolError(f"not a vector for every frame: {said!r:.80}")
    out, vectors = [], []
    for one, mine in zip(frames, said, strict=True):
        rows = _rows(one or [], 7, "a box")
        for row in rows:
            if not 0.0 <= row[4] <= 1.0:
                raise ProtocolError(f"not a score: {row[4]!r:.40}")
            # ``-1`` exactly, and nothing else below zero: an answer that
            # could not be given, told apart from one that was.
            if not (0.0 <= row[5] <= 1.0 or row[5] == -1.0):
                raise ProtocolError(f"not a liveness: {row[5]!r:.40}")
            # A quarter turn each way is as far as two eyes and a nose
            # can be seen at all, and the reading saturates well before
            # it; anything outside is a worker talking nonsense.
            if not -90.0 <= row[6] <= 90.0:
                raise ProtocolError(f"not a turn: {row[6]!r:.40}")
            # The same bound the other reply puts on a box, for the same
            # reason: these become rectangles drawn over a picture, and a
            # corner a thousand screens away is not one.
            if any(abs(one) > MAX_FACE for one in row[:4]):
                raise ProtocolError(f"not a box: {row!r:.80}")
        out.append([tuple(row) for row in rows])
        vectors.append(_vectors(mine, len(rows)))
    return out, vectors


def _vectors(data: Any, faces: int) -> list[list[float]]:
    """One vector a face, each empty or a row of finite numbers."""
    if not isinstance(data, list) or len(data) > MOST_FACES:
        raise ProtocolError(f"not vectors for the faces: {data!r:.80}")
    if data and len(data) != faces:
        raise ProtocolError(f"{faces} vectors are needed: {data!r:.80}")
    out = []
    for vector in data:
        if not isinstance(vector, list) or len(vector) > LONGEST_VECTOR:
            raise ProtocolError(f"not a vector: {vector!r:.80}")
        if not all(_number(one) for one in vector):
            raise ProtocolError(f"not a vector: {vector!r:.80}")
        out.append([float(one) for one in vector])
    return out


def seen_from_header(data: Any) -> dict:
    """What the worker says it saw, or ``ProtocolError``.

    Boxes and landmarks so the debug camera can draw them, and the
    identity vector of the one face a run was about -- ``None`` when
    there was not exactly one, because a name put to the wrong one of two
    is worse than no name.

    **Every number is checked.** This is the reply that becomes a drawing
    and a comparison against the people who live here, and the worker is
    the less trusted of the two sides.
    """
    if not isinstance(data, dict):
        raise ProtocolError(f"not what was seen: {data!r:.200}")
    # Absent is not malformed. A run that found nobody describes nothing,
    # and so does a worker asked a question it had nothing to show for --
    # whatever *is* there is still checked number by number.
    boxes = _rows(data.get("boxes") or [], 4, "a box")
    marks = data.get("landmarks") or []
    if not isinstance(marks, list) or len(marks) != len(boxes):
        raise ProtocolError(f"not landmarks for every box: {marks!r:.80}")
    kept_marks = [_rows(one, 2, "a landmark", most=5, exactly=5) for one in marks]
    vector = data.get("vector")
    if vector is not None:
        if (
            not isinstance(vector, list)
            or not 1 <= len(vector) <= LONGEST_VECTOR
            or not all(_number(one) for one in vector)
        ):
            raise ProtocolError(f"not an identity vector: {vector!r:.80}")
        vector = [float(one) for one in vector]
    # **Every read of that one face**, the frame that showed it largest
    # first, so the two naming bars can be put the question they were
    # measured on: one read against one enrolled photograph, several
    # times over. An absence is not a malformed reply -- a worker that
    # only ever sent the one read is this integration's own, one version
    # back -- and then the one read it did send stands alone.
    reads = data.get("vectors")
    if reads is None:
        reads = [] if vector is None else [vector]
    elif not isinstance(reads, list) or len(reads) > MOST_READS:
        raise ProtocolError(f"not the reads of a face: {reads!r:.80}")
    else:
        for one in reads:
            if (
                not isinstance(one, list)
                or not 1 <= len(one) <= LONGEST_VECTOR
                or not all(_number(each) for each in one)
            ):
                raise ProtocolError(f"not an identity vector: {one!r:.80}")
        reads = [[float(each) for each in one] for one in reads]
    when = data.get("at")
    # A number, and nothing more than that. The run's clock counts from
    # its own first frame, and this integration's ffmpeg clocks **can go
    # backwards** -- a reconnect, a stream discontinuity -- which puts a
    # later frame before the first one and makes this negative. Refusing
    # a negative here would throw away the whole reply, liveness and all,
    # and stop the worker, on a run where nothing was wrong but a clock.
    # Whoever reads this to seek into a recording checks it against that
    # recording, which is the only place the range is known.
    if when is not None and not _number(when):
        raise ProtocolError(f"not a time: {when!r:.80}")
    # One a kept frame, because a distance read off a single frame wobbles
    # by 4.9 % at the median and 72 % at worst, and a running median over
    # seven brings that to 0.1 % and 20 %. The spacing of every frame is
    # therefore what travels, not the one the name came off.
    spacings = data.get("spacings") or []
    if (
        not isinstance(spacings, list)
        or len(spacings) > MOST_SPACINGS
        or not all(
            _number(one) and 0.0 <= one <= MAX_FACE for one in spacings
        )
    ):
        raise ProtocolError(f"not eye spacings: {spacings!r:.80}")
    # Absent is not vouched. The two sides ship together, so an absence
    # here is a worker that did not answer the question rather than an
    # older one that never heard it -- and the one thing neither of those
    # is, is a pass.
    vouched = data.get("vouched", False)
    if not isinstance(vouched, bool):
        raise ProtocolError(f"not a vouch: {vouched!r:.80}")
    # How many of the reads the liveness layer judged. They come first.
    # Absent is every read judged, which is what a reply meant before
    # any read came from outside the judged frames -- and the safe
    # reading either way, since an unjudged read may never be what
    # carries a name to certainty.
    seen_judged = data.get("judged")
    if seen_judged is None:
        seen_judged = len(reads)
    elif type(seen_judged) is not int or not 0 <= seen_judged <= len(reads):
        raise ProtocolError(f"not a count of judged reads: {seen_judged!r:.80}")
    return {
        "boxes": boxes,
        "landmarks": kept_marks,
        "vector": vector,
        "vectors": reads,
        "judged": seen_judged,
        "vouched": vouched,
        "at": None if when is None else float(when),
        "spacings": [float(one) for one in spacings],
    }


def _rows(
    data: Any,
    width: int,
    what: str,
    most: int = MOST_FACES,
    exactly: int = 0,
) -> list[list[float]]:
    """A list of rows of ``width`` finite numbers, or ``ProtocolError``.

    **Exactly ``width``, and no leniency about it.** A reply that stops
    short was briefly padded here, against a worker a version behind --
    and there is no such worker. The add-on runs the integration's own
    ``worker.py`` by path out of the configuration directory
    (``listen.py``), and when there is no add-on the integration spawns
    that same file (``client.SCRIPT``). The two sides are one file, so a
    short row is not an old friend: it is the less trusted side of this
    socket saying something this one does not understand, and the right
    answer to that is no.
    """
    if not isinstance(data, list) or len(data) > most:
        raise ProtocolError(f"not a list of {what}: {data!r:.80}")
    if exactly and len(data) != exactly:
        raise ProtocolError(f"{exactly} of {what} are needed: {data!r:.80}")
    rows = []
    for row in data:
        if (
            not isinstance(row, list)
            or len(row) != width
            or not all(_number(one) for one in row)
        ):
            raise ProtocolError(f"not {what}: {row!r:.80}")
        rows.append([float(one) for one in row])
    return rows


def readings_from_header(
    data: Any,
) -> dict[int, list[tuple[float, float, float]]]:
    """The scores a worker sent, by input size, or ``ProtocolError``.

    Each reading is a score, the face's larger side **in the source
    frame**, and how far apart its two eyes were in that same frame. A
    frame where nothing was found reads ``(0.0, 0.0, 0.0)``, which is
    evidence as much as any other: the phase it belongs to gives it
    meaning.
    """
    if not isinstance(data, dict) or not data:
        raise ProtocolError(f"not a set of scores: {data!r:.200}")
    found: dict[int, list[tuple[float, float, float]]] = {}
    for key, rows in data.items():
        # Four conditions, and each one is load-bearing. `isdigit` alone is
        # not enough: "²" and "①" pass it and `int()` then raises
        # ValueError, which is not a ProtocolError and would leave this
        # function by a door it does not control -- the very fault this
        # check was added for, missed on the first attempt. So the key must
        # also be short, because Python refuses to read an integer of more
        # than a few thousand digits and raises the same way; ASCII and
        # decimal, so `int` can read it at all; and identical to the number
        # written back out, so that "0320" cannot quietly become a second
        # "320" and overwrite the first.
        if not (
            isinstance(key, str)
            and len(key) <= 5
            and key.isascii()
            and key.isdecimal()
            and key == str(int(key))
        ):
            raise ProtocolError(f"not an input size: {key!r:.80}")
        if not isinstance(rows, list):
            raise ProtocolError(f"not a list of readings: {rows!r:.80}")
        kept: list[tuple[float, float, float]] = []
        for row in rows:
            if not (
                isinstance(row, list)
                and len(row) == 3
                and all(_number(one) for one in row)
                and 0.0 <= row[0] <= 1.0
                # Bounded at both ends: an unbounded size reaches a median,
                # and a median of two enormous ones is infinity, which is
                # not a number any evidence should carry. The eye spacing
                # is bounded by the same ceiling and for the same reason --
                # it is divided by, which makes it worse, not better.
                and 0.0 <= row[1] <= MAX_FACE
                and 0.0 <= row[2] <= MAX_FACE
            ):
                raise ProtocolError(f"not a reading: {row!r:.80}")
            kept.append((float(row[0]), float(row[1]), float(row[2])))
        found[int(key)] = kept
    return found


#: The engines a worker may have judged with, and the only two words this
#: will carry. ``vision/engine.py`` names them, and the same two names are
#: all ``Engine.backend`` can ever be.
#:
#: **An allowlist rather than a free string**, like every other field here.
#: This one becomes a condition on the bus and a word written into the
#: recorder's database for as long as the owner keeps their history, and
#: the worker -- which under an add-on is another container entirely -- is
#: the less trusted of the two sides.
ENGINES = ("numpy", "onnxruntime")


def engine_from_header(data: Any) -> str | None:
    """Which engine judged a run, or ``None`` where nothing said.

    **Absent is unknown, and unknown is not an engine.** A worker that
    named none gets no name put on its verdict: a run labelled with the
    engine it probably ran on cannot be told from one labelled with a
    measurement, and the whole point of carrying this is that a verdict
    from a slower engine on fewer frames is not the same evidence.
    """
    if data is None:
        return None
    if data not in ENGINES:
        raise ProtocolError(f"not an engine this runs on: {data!r:.80}")
    return str(data)


def verdict_to_header(verdict: Any) -> dict:
    """A ``Verdict`` as header values, field by field."""
    return {
        field.name: getattr(verdict, field.name)
        for field in dataclasses.fields(verdict)
    }


def verdict_from_header(data: Any, kind: type) -> Any:
    """The ``Verdict`` that ``data`` describes, or ``ProtocolError``.

    ``kind`` is the caller's ``Verdict`` class: the two sides import
    ``vision`` under different names.
    """
    try:
        verdict = kind(**data)
    except TypeError as error:
        # The error names an unknown key in full, however long it was sent.
        raise ProtocolError(f"not a verdict: {error!s:.200}") from error
    signals, words = verdict.signals, verdict.words
    if not (
        verdict.name in _NAMES
        and _number(verdict.score)
        and 0 <= verdict.score <= 1
        and isinstance(verdict.why, str)
        and isinstance(signals, dict)
        and all(one is None or _number(one) for one in signals.values())
        and isinstance(words, dict)
        and all(isinstance(one, str) for one in words.values())
        and isinstance(verdict.conditions, dict)
        and all(
            one is None or isinstance(one, (str, bool)) or _number(one)
            for one in verdict.conditions.values()
        )
        and type(verdict.frames) is int
        and _number(verdict.seconds)
    ):
        raise ProtocolError(f"not a verdict: {data!r:.200}")
    return verdict


def _number(value: Any) -> bool:
    # Compared, not converted: JSON carries integers no float can hold.
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


class Connection:
    """The asking end of one connection, carrying one request at a time.

    The codec itself says nothing of which question an answer belongs to; the
    order does, and ``client.py`` checks it by an id in the header. So a
    second ``ask`` waits for the first, and after any exchange that did not
    finish the connection is closed and never used again, lest a late answer
    be taken for the next one.
    """

    def __init__(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._turn = asyncio.Lock()
        self._spoiled = False

    async def ask(
        self,
        header: dict,
        frames: Sequence[np.ndarray] = (),
        *,
        timeout: float,
        max_header: int = MAX_HEADER,
    ) -> tuple[dict, list[np.ndarray]]:
        """Sends a request and gives back its answer.

        An answer carries no arrays, and one that announces any is refused:
        the other side does not get to fill this one's memory.

        ``timeout`` bounds this exchange, not the wait for a turn.

        The frames are sent from where they are, one at a time, so they must
        not be changed until this returns.
        """
        opening = _opening(header, frames)
        async with self._turn:
            if self._spoiled:
                raise ProtocolError("this connection is spoiled")
            try:
                async with asyncio.timeout(timeout):
                    self._writer.write(opening)
                    for frame in frames:
                        # Its own bytes, not a copy, unless it is not
                        # contiguous. Draining between two keeps what waits
                        # to be sent to one frame, and lets the loop run.
                        whole = np.ascontiguousarray(frame)
                        self._writer.write(whole.reshape(-1).view(np.uint8).data)
                        await self._writer.drain()
                    await self._writer.drain()
                    return await unpack(
                        self._reader, max_payload=0, max_header=max_header
                    )
            except BaseException as error:
                self._spoiled = True
                self._writer.close()
                if isinstance(error, (TimeoutError, OSError)):
                    raise ProtocolError(f"no answer: {error!r}") from error
                raise
