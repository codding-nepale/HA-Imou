"""Turning a face into a vector, with SFace.

SFace only knows faces that are upright and framed as those it was trained
on. So the face is first carried there, by the similarity transform (a turn,
one scale for both axes and a shift) that best takes its five landmarks onto
the model's reference points. An affine transform would fit them more closely
by stretching and shearing the face into another one. This follows OpenCV's
own ``FaceRecognizerSF``, down to the black it reads beyond the frame.

Nothing raises on a slightly wrong alignment: it only makes people look a
little more alike, or a little less like themselves. So everything about the
model is read from the bundle's ``meta``: ``size``, the crop's
``[width, height]``; ``reference_points``, five ``[x, y]`` in that crop, in
the order of ``Face.landmarks``; and ``color_order`` (``"bgr"`` or
``"rgb"``). The pixels go in as they are, from 0 to 255.
"""

from __future__ import annotations

import numpy as np

from .detect import Face, _check, _setting
from .engine import Engine

# How far from 1 the length of a normalised vector may be. Rounding to single
# precision leaves it within about a millionth.
_UNIT_TOLERANCE = 1e-4


class Embedder:
    """SFace: one vector per face, close for two pictures of one person."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._width, self._height = _setting(engine, "size")
        self._reference = np.array(
            _setting(engine, "reference_points"), dtype=np.float64
        )
        if not _spread_out(self._reference):
            raise ValueError(
                "the bundle's reference_points must be five finite (x, y), "
                "not all one point"
            )
        self._color_order = _setting(engine, "color_order")
        if self._color_order not in ("bgr", "rgb"):
            raise ValueError(
                "the bundle's color_order must be 'bgr' or 'rgb', not "
                f"{self._color_order!r}"
            )

    def vector(self, frame: np.ndarray, face: Face) -> np.ndarray:
        """``face`` of ``frame`` as a ``float32`` vector of length 1."""
        _check(frame)
        crop = self._aligned(frame, face.landmarks)
        if self._color_order == "rgb":
            crop = crop[..., ::-1]
        blob = crop.transpose(2, 0, 1)[None].astype(np.float32)
        outputs = list(self._engine.run({self._engine.inputs[0]: blob}).values())
        if len(outputs) != 1 or outputs[0].ndim != 2 or len(outputs[0]) != 1:
            raise ValueError(
                "the model did not answer with one vector: is this SFace?"
            )
        # Double precision, in which no square of a single overflows or
        # comes to nothing.
        vector = outputs[0][0].astype(np.float64)
        length = np.linalg.norm(vector)
        # A vector of zeros has no direction, and dividing by its length
        # gives one that compares with nothing as it should.
        if not (np.isfinite(length) and length > 0):
            raise ValueError(
                "the model gave a degenerate vector: all zeros, or not finite"
            )
        return (vector / length).astype(np.float32)

    def _aligned(self, frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """The crop of ``frame`` that puts ``landmarks`` on the reference.

        It is always the model's size: what it takes from outside the frame
        is black. The face's box plays no part.
        """
        points = np.asarray(landmarks, dtype=np.float64)
        if not _spread_out(points):
            raise ValueError(
                "the face's landmarks must be five finite (x, y), not all one "
                "point"
            )
        from_mean = points.mean(axis=0)
        to_mean = self._reference.mean(axis=0)
        source = points - from_mean
        target = self._reference - to_mean
        # Least squares over [[a, -b], [b, a]], which can turn and scale but
        # neither mirror nor shear.
        spread = np.sum(source**2)
        a = np.sum(source * target) / spread
        b = np.sum(
            source[:, 0] * target[:, 1] - source[:, 1] * target[:, 0]
        ) / spread
        squared = a * a + b * b
        if not squared > 0:
            raise ValueError(
                "the face's landmarks bear no likeness to the reference points"
            )

        # Backwards, from each pixel of the crop to where it is in the frame,
        # so that none is left unfilled.
        rows, cols = np.indices((self._height, self._width))
        u = cols - to_mean[0]
        v = rows - to_mean[1]
        x = (a * u + b * v) / squared + from_mean[0]
        y = (a * v - b * u) / squared + from_mean[1]

        height, width = frame.shape[:2]
        # Anything further out is as black as this, and fits in an integer.
        x = np.clip(x, -1, width)
        y = np.clip(y, -1, height)
        left = np.floor(x).astype(int)
        top = np.floor(y).astype(int)
        crop = np.zeros((self._height, self._width, 3))
        seen = False
        # Bilinear: the four pixels around each point, by how near they are.
        for down in (0, 1):
            for across in (0, 1):
                col = left + across
                row = top + down
                share = (1 - np.abs(x - col)) * (1 - np.abs(y - row))
                inside = (
                    (col >= 0) & (col < width) & (row >= 0) & (row < height)
                )
                crop[inside] += frame[row[inside], col[inside]] * share[
                    inside, None
                ]
                seen = seen or bool(np.any(share[inside] > 0))
        # Such a crop is the same black whoever the face, and two of them
        # would be a perfect match.
        if not seen:
            raise ValueError("the face's crop lies wholly outside the frame")
        return crop


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """The cosine of the angle between two of ``Embedder``'s vectors.

    From -1 to 1, and 1 for the same direction. Both must have length 1: the
    product of any others is a number, but no cosine, and would be read
    against thresholds that mean one.
    """
    for vector in (a, b):
        # Written so that a NaN length, which no comparison holds for, fails.
        if vector.ndim != 1 or not (
            abs(np.linalg.norm(vector) - 1) <= _UNIT_TOLERANCE
        ):
            raise ValueError("a vector to compare must be 1-D and normalised")
    if a.size != b.size:
        raise ValueError(f"vectors of different length: {a.size} and {b.size}")
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def _spread_out(points: np.ndarray) -> bool:
    """Whether these are five points that a transform can be fitted to."""
    return (
        points.shape == (5, 2)
        and bool(np.isfinite(points).all())
        and bool(np.ptp(points, axis=0).any())
    )
