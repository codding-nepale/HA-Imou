"""Whether a photograph is good enough to enrol somebody from.

A bad enrolment sample does more harm than no sample at all. It does not
merely make that person harder to recognise: it drags their stored vector
toward the middle of face-space, where everybody's vectors lie closer
together, and that manufactures confusions between people who look nothing
alike. So a photograph offered here is measured first, against the portrait
standard the design names (ISO/IEC 19794-5, the one behind passport
photographs), and what fails is said by name so that a better one can be
taken.

**This is biometric data.** Nothing in this module logs a frame, a crop, a
vector or any part of one, and nothing here reaches the network. The pixels
arrive, are measured, and are handed back to the caller who stores them on
this machine.

What the gate can and cannot do, plainly:

- **With no models it checks nothing, and says so.** The weights are
  downloaded on first use and nothing is published under their URLs yet, so
  "the models are not installed" is not an edge case: it is what every
  installation answers today. The verdict then carries ``checked=False`` and
  a reason, and refuses the photograph rather than storing an unchecked face.
- **Liveness is not judged here.** A file is a picture by definition, and a
  single-frame liveness model asked whether a photograph is a photograph can
  only say yes. Standing at the door, which the design specifies, is the
  only way that check means anything. So enrolment from a file trusts the
  administrator who uploaded it, and the page says so.
- **Pitch is not measured.** Five landmarks do not carry how far a head is
  tipped up or down with any reliability, and a guard that fires at the
  wrong moment is worse than one that is absent and said to be absent. Yaw
  and roll are measured; the page asks for a level, forward-facing head
  before the photograph is chosen.
- **A face half burnt out and half in shadow can still show a fair mean.**
  ``even`` catches the common form of that -- lit from one side -- and the
  eye and mouth checks catch a flat region where detail is wanted. A
  contrast measure of its own is not here, and is owed.

Every bar below is **provisional**. They separate this suite's synthetic
portraits with margin, which is not the same as being right for a face at a
door; the calibration the design calls for is what replaces them. They are
constants in one place, and ``GATE_VERSION`` is stored beside every
measurement so that a sample taken under one set of bars can be told from a
sample taken under the next.
"""

from __future__ import annotations

import io
import logging
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .vision.detect import Face
from .vision.embed import similarity
from .vision.wrapper import resize

_LOGGER = logging.getLogger(__name__)

# Bumped whenever a bar below moves, and stored with every measurement: a
# sample measured under older bars can then be told apart rather than
# silently compared with one measured under these.
GATE_VERSION = 1

# What the picture itself has to be before anything looks for a face in it.
# The ceiling is for what a browser other than ours may send: decoding
# twenty megapixels is already some sixty megabytes of Home Assistant's own
# memory, and the header is read for the size before a pixel is decoded.
MAX_PIXELS = 20_000_000
# What is kept, and what is measured: the same array, so that the photograph
# on the disk is the one the numbers below were taken from.
MAX_SIDE = 1600
# Which decoders a browser's payload is allowed to reach. The same three the
# page offers in its file picker, named again here because a picker is a
# hint and this is the check. Left open, ``Image.open`` picks from every
# decoder Pillow was built with -- forty-odd formats, most of them older and
# far less walked than these three. We cannot patch those decoders: Pillow is
# pinned by Home Assistant core and the pin is not ours to move, with known
# advisories open against the version this runs on. Narrowing what can be
# reached is the only lever this repository has, so it is pulled.
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")

# SFace takes a 112-wide crop. Below that the crop is upscaled into it and
# the detail is invented rather than measured.
MIN_FACE_WIDTH = 112
# A picture narrower than one face cannot hold one.
MIN_PICTURE_SIDE = MIN_FACE_WIDTH

# How far the nose may sit from the midpoint between the eyes, as a share of
# the distance between them. A head turned away slides it toward one eye.
MAX_TURN = 0.20
# How far the eye line may lean from the horizontal, in degrees.
MAX_TILT = 15.0
# Variance of the Laplacian over a 112-wide crop, divided by the variance of
# the crop itself so that a dim photograph is not called a blurred one.
MIN_SHARPNESS = 0.12
# The mean level of the face, from 0 to 255. Outside this band the face is
# either sunk into the black or washed into the white.
LIT_BAND = (45.0, 200.0)
# |left - right| over left + right, across the face. Lit from one side is
# the commonest cause of a vector that matches nobody, its owner included.
MAX_SIDEDNESS = 0.08
# Detail in the eye and mouth regions, as a share of the detail over the
# whole face. Dark glasses flatten the first, a mask the second. Reported as
# a suspicion, never as a verdict: there is no permissively licensed model
# that says "this person is wearing sunglasses", and a heuristic presented
# as certainty is how a feature starts lying.
MIN_EYE_DETAIL = 0.35
MIN_MOUTH_DETAIL = 0.30
# Two SFace vectors of one person, at OpenCV's own published operating point
# for this model. Not a number invented here.
SAME_PERSON = 0.363

# Nothing below this many pixels across can be measured at all.
_SMALLEST_PATCH = 3


class PictureError(ValueError):
    """What arrived cannot be read as a photograph. ``why`` says how."""

    def __init__(self, why: str) -> None:
        super().__init__(why)
        self.why = why


@dataclass(frozen=True)
class Check:
    """One requirement, and what this photograph measured against it.

    ``value`` is ``None`` when the measure could not be taken at all, which
    is not the same as taking it and finding it wanting: a guard that cannot
    see has to say so in the same breath as its verdict, or its silence
    reads as approval.
    """

    name: str
    ok: bool
    value: float | None
    bar: float | tuple[float, float]


@dataclass(frozen=True)
class Verdict:
    """What the gate made of a photograph.

    ``checked`` is the gate's reading of its own ability to guard: false
    means nothing was measured, and ``why`` says what stopped it.
    """

    checked: bool
    why: str | None
    checks: tuple[Check, ...]

    @property
    def failed(self) -> tuple[str, ...]:
        return tuple(check.name for check in self.checks if not check.ok)

    @property
    def unmeasured(self) -> tuple[str, ...]:
        return tuple(check.name for check in self.checks if check.value is None)

    @property
    def accepted(self) -> bool:
        return self.checked and bool(self.checks) and not self.failed

    def measured(self) -> dict[str, Any]:
        """The readings, for storing beside the photograph."""
        return {
            check.name: {"value": check.value, "bar": check.bar}
            for check in self.checks
        }


@dataclass(frozen=True)
class Models:
    """The two models the gate needs. Either may be a stand-in in a test."""

    detector: Any
    embedder: Any


@dataclass(frozen=True)
class Portrait:
    """A verdict, and -- only if it was accepted -- what to keep."""

    verdict: Verdict
    image: np.ndarray | None
    embedding: np.ndarray | None


def _refused(why: str) -> Portrait:
    return Portrait(Verdict(checked=False, why=why, checks=()), None, None)


def read_image(data: bytes) -> np.ndarray:
    """``data`` as a ``(height, width, 3)`` ``uint8`` frame, channels in BGR.

    Only the three formats in ``ALLOWED_FORMATS`` are even offered to a
    decoder; anything else raises before a byte of it is interpreted, and is
    reported as what it is -- not a picture, as far as this is concerned.

    The size is read from the header and refused before anything is decoded,
    so a few hundred bytes claiming a hundred megapixels cost nothing. What
    comes back is re-encoded pixels and not the bytes that arrived: whatever
    else was in the file -- a second format behind the first, where the
    photograph was taken, who took it -- does not survive the trip.
    """
    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)
    except Image.DecompressionBombError as error:
        raise PictureError("too_large") from error
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as error:
        raise PictureError("not_an_image") from error
    width, height = image.size
    if width * height > MAX_PIXELS:
        raise PictureError("too_large")
    if min(width, height) < MIN_PICTURE_SIDE:
        raise PictureError("too_small")
    fit = min(1.0, MAX_SIDE / max(width, height))
    try:
        image = image.convert("RGB")
        if fit < 1.0:
            image = image.resize(
                (max(1, round(width * fit)), max(1, round(height * fit))),
                Image.LANCZOS,
            )
        frame = np.asarray(image, dtype=np.uint8)
    except Image.DecompressionBombError as error:
        raise PictureError("too_large") from error
    except (OSError, ValueError) as error:
        # A truncated file opens and only fails when it is read.
        raise PictureError("not_an_image") from error
    if frame.ndim != 3 or frame.shape[2] != 3 or 0 in frame.shape:
        raise PictureError("not_an_image")
    return np.ascontiguousarray(frame[..., ::-1])


def judge(
    data: bytes,
    models: Models | None,
    known: Sequence[np.ndarray] = (),
    must_match: Any = None,
) -> Portrait:
    """Measure the photograph in ``data``, against ``known`` if there are any.

    ``models`` is ``None`` when they are not installed, which is answered as
    a refusal with a reason and never as a pass. Nothing is handed back to
    keep unless every check was met.

    ``must_match`` is for a face fetched a second time: a frame the
    engine judged, pulled out of the recording again at full size. The
    seek that fetches it is not the decode that judged it, so this asks
    the only question that matters about the difference -- is this the
    same face? Without it, a seek landing a moment out, or on a clip
    whose clock does not start at zero, would enrol somebody the run
    never said a word about, with the run's liveness attached to them.
    """
    if models is None:
        return _refused("no_models")
    try:
        frame = read_image(data)
    except PictureError as error:
        return _refused(error.why)
    try:
        faces = models.detector.faces(frame)
        if len(faces) != 1:
            return Portrait(
                Verdict(
                    checked=True,
                    why=None,
                    # With no single face there is nothing to measure, and a
                    # page listing ten more faults would be inventing them.
                    checks=(Check("one_face", False, float(len(faces)), 1.0),),
                ),
                None,
                None,
            )
        face = faces[0]
        checks = [Check("one_face", True, 1.0, 1.0), *measure(frame, face)]
        vector = _unit_vector(models.embedder.vector(frame, face))
        if len(known):
            closest = max(float(similarity(vector, each)) for each in known)
            checks.append(
                Check("agrees", closest >= SAME_PERSON, closest, SAME_PERSON)
            )
        if must_match is not None:
            same = float(similarity(vector, _unit_vector(must_match)))
            checks.append(
                Check("same_sighting", same >= SAME_PERSON, same, SAME_PERSON)
            )
    # Wide on purpose. A model that cannot be run is this machine's problem
    # and not the photograph's, and it must reach the page as "the check
    # could not be made" rather than as a traceback in a log nobody reads.
    # Nothing of the picture is in the message, and nothing of it is logged.
    except Exception:
        _LOGGER.debug("the face models could not judge a photograph", exc_info=True)
        return _refused("engine_failed")
    verdict = Verdict(checked=True, why=None, checks=tuple(checks))
    if not verdict.accepted:
        return Portrait(verdict, None, None)
    return Portrait(verdict, frame, vector)


def _unit_vector(vector: Any) -> np.ndarray:
    """What the identity model said, if it can be used as an identity at all.

    Checked here and not only where two vectors are compared: the first
    photograph of a person has nothing to compare against, and a vector that
    is not one would be stored as that person's identity without a word.
    The tolerance is ``embed.similarity``'s own, so that what is kept here
    is exactly what it will accept later.
    """
    vector = np.asarray(vector)
    if (
        vector.ndim != 1
        or vector.size == 0
        or not np.isfinite(vector).all()
        or abs(float(np.linalg.norm(vector)) - 1.0) > 1e-4
    ):
        raise ValueError("the identity model did not answer with a unit vector")
    return vector


def measure(frame: np.ndarray, face: Face) -> list[Check]:
    """Every reading the gate takes of one face in one frame.

    Pure: a frame and a face in, numbers out, no model and no state. A
    reading that cannot be taken comes back as ``value=None``.
    """
    height, width = frame.shape[:2]
    x, y, box_width, box_height = face.box
    checks = [_inside(width, height, face.box), _big_enough(box_width)]

    crop = _crop(frame, face.box)
    grey = None if crop is None else _grey(crop)
    checks.extend(_from_landmarks(face.landmarks))
    checks.append(_sharp(crop))
    checks.extend(_light(grey))
    checks.extend(_covered(frame, face))
    return checks


# -- the readings --------------------------------------------------------------


def _inside(width: int, height: int, box: tuple[int, int, int, int]) -> Check:
    """How much of the face box lies inside the picture, from 0 to 1.

    A face running off the edge cannot be judged and cannot be aligned: what
    is missing reads to the identity model as black, which is the same black
    whoever the person is.
    """
    x, y, box_width, box_height = box
    area = max(box_width, 0) * max(box_height, 0)
    if area <= 0:
        return Check("in_frame", False, None, 1.0)
    across = max(0, min(x + box_width, width) - max(x, 0))
    down = max(0, min(y + box_height, height) - max(y, 0))
    share = (across * down) / area
    return Check("in_frame", share >= 1.0, share, 1.0)


def _big_enough(box_width: int) -> Check:
    value = float(box_width)
    return Check("size", value >= MIN_FACE_WIDTH, value, float(MIN_FACE_WIDTH))


def _from_landmarks(landmarks: np.ndarray) -> list[Check]:
    """Facing the camera, and upright, from the five points.

    Both are measured against the distance between the eyes, so a face with
    no distance between them -- which a broken detection gives -- is a
    measure that cannot be taken rather than a division by nothing.
    """
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return [Check("turn", False, None, MAX_TURN), Check("tilt", False, None, MAX_TILT)]
    span = points[1] - points[0]
    gap = float(np.hypot(*span))
    if gap < 1.0:
        return [Check("turn", False, None, MAX_TURN), Check("tilt", False, None, MAX_TILT)]
    middle = (points[0] + points[1]) / 2
    along = span / gap
    turn = abs(float(np.dot(points[2] - middle, along))) / gap
    # The acute angle, so that eyes read in the other order are not a face
    # lying at 180 degrees.
    tilt = abs(math.degrees(math.atan2(float(span[1]), abs(float(span[0])))))
    return [
        Check("turn", turn <= MAX_TURN, turn, MAX_TURN),
        Check("tilt", tilt <= MAX_TILT, tilt, MAX_TILT),
    ]


def _sharp(crop: np.ndarray | None) -> Check:
    """Variance of the Laplacian, at a fixed size and against the contrast.

    At a fixed size because a big face and a small one are both allowed to
    be sharp; against the crop's own variance because a blurred face is a
    smoothed face, and smoothing is what makes everybody look alike -- while
    a dim face is only dim.
    """
    if crop is None or min(crop.shape[:2]) < _SMALLEST_PATCH:
        return Check("sharp", False, None, MIN_SHARPNESS)
    grey = _grey(resize(crop, MIN_FACE_WIDTH, MIN_FACE_WIDTH))
    laplacian = (
        4 * grey[1:-1, 1:-1]
        - grey[:-2, 1:-1]
        - grey[2:, 1:-1]
        - grey[1:-1, :-2]
        - grey[1:-1, 2:]
    )
    value = float(np.var(laplacian) / (np.var(grey) + 1.0))
    return Check("sharp", value >= MIN_SHARPNESS, value, MIN_SHARPNESS)


def _light(grey: np.ndarray | None) -> list[Check]:
    """How much light there is on the face, and whether it is on all of it."""
    low, high = LIT_BAND
    if grey is None or grey.size == 0:
        return [
            Check("lit", False, None, LIT_BAND),
            Check("even", False, None, MAX_SIDEDNESS),
        ]
    level = float(np.mean(grey))
    checks = [Check("lit", low <= level <= high, level, LIT_BAND)]
    half = grey.shape[1] // 2
    if half < 1:
        return [*checks, Check("even", False, None, MAX_SIDEDNESS)]
    left = float(np.mean(grey[:, :half]))
    right = float(np.mean(grey[:, -half:]))
    total = left + right
    if total <= 0:
        # Both halves black: nothing to compare, and `lit` has said so.
        return [*checks, Check("even", False, None, MAX_SIDEDNESS)]
    sidedness = abs(left - right) / total
    checks.append(
        Check("even", sidedness <= MAX_SIDEDNESS, sidedness, MAX_SIDEDNESS)
    )
    return checks


def _covered(frame: np.ndarray, face: Face) -> list[Check]:
    """Detail where the eyes and the mouth are, against the face's own.

    Dark glasses flatten the eye region and a mask flattens the mouth; both
    leave far less variation there than skin and features do. This is the
    accessory check the design calls a suspicion rather than a verdict, and
    the page words it that way.
    """
    points = np.asarray(face.landmarks, dtype=np.float64)
    whole = _crop(frame, face.box)
    if (
        points.shape != (5, 2)
        or not np.isfinite(points).all()
        or whole is None
        or whole.size == 0
    ):
        return [
            Check("eyes", False, None, MIN_EYE_DETAIL),
            Check("mouth", False, None, MIN_MOUTH_DETAIL),
        ]
    gap = float(np.hypot(*(points[1] - points[0])))
    spread = float(np.std(_grey(whole)))
    if gap < 1.0 or spread <= 0:
        return [
            Check("eyes", False, None, MIN_EYE_DETAIL),
            Check("mouth", False, None, MIN_MOUTH_DETAIL),
        ]

    def detail(centre: np.ndarray, radius: float) -> float | None:
        patch = _crop(
            frame,
            (
                int(round(centre[0] - radius)),
                int(round(centre[1] - radius)),
                int(round(radius * 2)),
                int(round(radius * 2)),
            ),
        )
        if patch is None or min(patch.shape[:2]) < _SMALLEST_PATCH:
            return None
        return float(np.std(_grey(patch))) / spread

    eyes = [detail(points[index], gap * 0.22) for index in (0, 1)]
    mouth = detail((points[3] + points[4]) / 2, gap * 0.30)
    seen = [each for each in eyes if each is not None]
    least = min(seen) if seen else None
    return [
        Check(
            "eyes",
            least is not None and least >= MIN_EYE_DETAIL,
            least,
            MIN_EYE_DETAIL,
        ),
        Check(
            "mouth",
            mouth is not None and mouth >= MIN_MOUTH_DETAIL,
            mouth,
            MIN_MOUTH_DETAIL,
        ),
    ]


# -- pixels --------------------------------------------------------------------


def _crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """The part of ``box`` that is really in the frame, or None if none is."""
    height, width = frame.shape[:2]
    x, y, box_width, box_height = box
    left, top = max(0, int(x)), max(0, int(y))
    right = min(width, int(x) + int(box_width))
    bottom = min(height, int(y) + int(box_height))
    if right <= left or bottom <= top:
        return None
    return frame[top:bottom, left:right]


def _grey(frame: np.ndarray) -> np.ndarray:
    """Luma, from a frame whose channels are in blue, green, red order."""
    pixels = np.asarray(frame, dtype=np.float32)
    return (
        pixels[..., 0] * 0.114 + pixels[..., 1] * 0.587 + pixels[..., 2] * 0.299
    )
