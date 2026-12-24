"""Whether the camera looked at a living person, with MiniFASNet.

This is the single-frame half of the answer: what one picture gives away, the
edge of a sheet or of a screen, the grain of a print. Several models judge it,
each from its own amount of what surrounds the face, and the score is the mean
of what they say. One that cannot answer stops the score altogether: a mean
over those left would look just like the real one and be trusted as much.

The cropping is that of the models' own repository (Silent-Face-Anti-Spoofing,
``CropImage``): the face's box grown about its centre, cut down to what the
frame has room for, and moved back inside it where it runs off. The models
were trained on such crops and have never been shown a black border.

Their answers are one value per class, before any softmax, on pixels from 0 to
255. Everything else is read from each bundle's ``meta``: ``size``, the
network's ``[width, height]``; ``crop_scale``, how many times the face's box
the crop is; ``color_order`` (``"bgr"`` or ``"rgb"``); and ``real_class``,
which of the classes is a living face.
"""

from __future__ import annotations

import math

import numpy as np

from .detect import Face
from .engine import Engine
from .errors import VisionError
from .ops import OPS
from .wrapper import check_frame, color_order, resize, setting


class Liveness:
    """An ensemble of MiniFASNet models, under the names given."""

    def __init__(self, engines: dict[str, Engine]) -> None:
        if not engines:
            raise ValueError("a liveness ensemble of no models judges nothing")
        self._models = tuple(
            _Model(name, engine) for name, engine in engines.items()
        )

    def score(self, frame: np.ndarray, face: Face) -> float:
        """How likely ``face`` of ``frame`` is a living one, from 0 to 1.

        The mean of the probability each model gives its real class. Raises
        ``VisionError`` if any of them fails to give one.
        """
        check_frame(frame)
        _check_box(frame, face.box)
        probabilities = [
            model.real(frame, face.box) for model in self._models
        ]
        return sum(probabilities) / len(probabilities)


class _Model:
    """One network of the ensemble, and what its bundle says of it."""

    def __init__(self, name: str, engine: Engine) -> None:
        self._name = name
        self._engine = engine
        try:
            size = setting(engine, "size")
            # Types are asked for exactly: True is an int to Python, and a
            # string of digits would pass for a number after conversion.
            if not (
                type(size) in (list, tuple)
                and len(size) == 2
                and all(type(side) is int and side > 0 for side in size)
            ):
                raise ValueError(
                    "the bundle's size must be two positive whole numbers, "
                    f"not {size!r}"
                )
            self._width, self._height = size
            self._scale = setting(engine, "crop_scale")
            # A NaN holds for no comparison, so it is refused here too.
            if not (
                type(self._scale) in (int, float)
                and 0 < self._scale < math.inf
            ):
                raise ValueError(
                    "the bundle's crop_scale must be a positive number, not "
                    f"{self._scale!r}"
                )
            self._color_order = color_order(engine)
            self._real = setting(engine, "real_class")
            # A negative index would read a class from the other end, and
            # True is an int to Python: neither raises on its own.
            if type(self._real) is not int or self._real < 0:
                raise ValueError(
                    "the bundle's real_class must be the index of a class, "
                    f"not {self._real!r}"
                )
        except ValueError as error:
            raise ValueError(f"liveness model {name!r}: {error}") from None

    def real(
        self, frame: np.ndarray, box: tuple[int, int, int, int]
    ) -> float:
        """The probability this model gives that the face is a living one."""
        try:
            blob = self._blob(frame, box)
            outputs = list(
                self._engine.run({self._engine.inputs[0]: blob}).values()
            )
            if (
                len(outputs) != 1
                or outputs[0].ndim != 2
                or len(outputs[0]) != 1
                # The softmax of a single value is 1 whatever the value:
                # such a model would call every photograph alive.
                or outputs[0].shape[1] < 2
                or outputs[0].shape[1] <= self._real
            ):
                raise ValueError(
                    "the answer is not one row of classes: is this MiniFASNet?"
                )
            # Before the softmax, which turns an endless value into a NaN, or
            # an endlessly low one into a plain zero.
            if not np.isfinite(outputs[0]).all():
                raise ValueError("the answer is not finite")
            probabilities = OPS["Softmax"](outputs[0], attrs={"axis": 1})
        # Whatever went wrong, the score cannot be had without this model.
        except Exception as error:
            raise VisionError(
                f"liveness model {self._name!r} gave no verdict: {error}"
            ) from error
        return float(probabilities[0, self._real])

    def _blob(
        self, frame: np.ndarray, box: tuple[int, int, int, int]
    ) -> np.ndarray:
        """The crop of ``frame`` about ``box``, as the network's input."""
        left, top, right, bottom = _crop_box(frame, box, self._scale)
        crop = frame[top : bottom + 1, left : right + 1]
        if self._color_order == "rgb":
            crop = crop[..., ::-1]
        resized = resize(crop, self._width, self._height)
        return np.ascontiguousarray(
            resized.transpose(2, 0, 1)[None], dtype=np.float32
        )


def _check_box(frame: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Refuse a box with no face of this frame in it.

    It may run off the frame, but not miss it: the crop would be moved back
    inside, and whatever else stands there would be judged in the face's name.
    """
    x, y, width, height = box
    if not (np.isfinite(box).all() and width > 0 and height > 0):
        raise ValueError(f"the face's box must have a size, not be {box}")
    rows, cols = frame.shape[:2]
    if not (x < cols and y < rows and x + width > 0 and y + height > 0):
        raise ValueError(f"the face's box {box} lies wholly outside the frame")


def _crop_box(
    frame: np.ndarray, box: tuple[int, int, int, int], scale: float
) -> tuple[int, int, int, int]:
    """``(left, top, right, bottom)`` of the crop, the last two included.

    ``CropImage._get_new_box``, step for step, roundings and all.
    """
    rows, cols = frame.shape[:2]
    x, y, width, height = box
    scale = min((rows - 1) / height, (cols - 1) / width, scale)
    new_width, new_height = width * scale, height * scale
    # Moved, not clipped, so that the crop keeps its size and shape.
    left = min(max(x + width / 2 - new_width / 2, 0), cols - 1 - new_width)
    top = min(max(y + height / 2 - new_height / 2, 0), rows - 1 - new_height)
    return (
        int(left),
        int(top),
        int(left + new_width),
        int(top + new_height),
    )
