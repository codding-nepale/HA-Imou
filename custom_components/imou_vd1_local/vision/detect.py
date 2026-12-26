"""Finding the faces in a frame, with YuNet.

A frame is ``(height, width, 3)``, ``uint8``, its channels in blue, green,
red order. Nothing here can tell if they arrive the other way round, so
whoever takes frames from the stream has to ask for them so. The order the
model wants is another matter, and the bundle's to say: a wrong one raises
nothing and only makes every answer a little worse.

YuNet has no anchor shapes. Its priors are the cells of one grid per stride,
and for each cell it says how sure it is (``cls`` and ``obj``), where the
face is relative to the cell (``bbox``) and where five points of it are
(``kps``), all counted in strides. The decoding follows OpenCV's own
``FaceDetectorYN``.

What may change with the model is read from the bundle's ``meta``:
``color_order`` (``"bgr"`` or ``"rgb"``), ``strides``, ``nms_threshold`` and
``score_threshold``. The network's input size is there too, under ``size`` as
``[width, height]``, for the caller to hand to ``Detector``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engine import Engine
from .wrapper import check_frame, color_order, resize, setting
from .wrapper import size as bundle_size


@dataclass(frozen=True, eq=False)
class Face:
    """A face, in the pixels of the frame it was found in.

    ``box`` is ``(x, y, width, height)`` as the network saw it: it may run
    off the frame. ``landmarks`` is ``(5, 2)``, each row an ``(x, y)``: right
    eye, left eye, nose, right mouth corner, left mouth corner, right and
    left being the person's own.
    """

    box: tuple[int, int, int, int]
    score: float
    landmarks: np.ndarray


class Detector:
    """YuNet, run at ``size``, which is ``(width, height)``."""

    def __init__(self, engine: Engine, size: tuple[int, int]) -> None:
        self._width, self._height = size
        # YuNet is fully convolutional and its bundle knows no spatial size:
        # all twelve reshapes are `[1, -1, k]`, and neither `graph.json` nor
        # `weights.npz` names one. Only the meta does, and the meta was
        # written for a benchmark rather than a door -- measured at one, 320
        # costs a quarter of 640 and still hands the recogniser the same
        # face, because the crop comes from the full-size frame.
        #
        # So another size is allowed, on numpy. A session whose input shape
        # is fixed would refuse it, and the way `Engine.run` finds that out
        # is by the session failing once and being given up **for good** --
        # taking onnxruntime from every other caller of that engine, over a
        # size only this one asked for.
        stated = bundle_size(engine)
        self._engine = engine if tuple(size) == stated else engine.numpy_only()
        self._color_order = color_order(engine)
        self._strides = tuple(setting(engine, "strides"))
        self._nms_threshold = float(setting(engine, "nms_threshold"))
        if any(side % stride for side in size for stride in self._strides):
            raise ValueError(
                f"input size {tuple(size)} is not a multiple of every stride "
                f"in {self._strides}"
            )
        # One (column, row, stride) per prior, in the order the network
        # answers in: stride after stride, each grid row by row.
        grids = []
        for stride in self._strides:
            rows, cols = np.indices(
                (self._height // stride, self._width // stride)
            )
            grids.append(
                np.stack(
                    [cols.ravel(), rows.ravel(), np.full(cols.size, stride)],
                    axis=1,
                )
            )
        self._priors = np.concatenate(grids).astype(np.float32)

    def faces(
        self, frame: np.ndarray, threshold: float | None = None
    ) -> list[Face]:
        """The faces in ``frame``, the largest first.

        A face is kept from ``threshold`` up, or from the bundle's own
        ``score_threshold`` when none is given. Faces of one size come the
        surest first.
        """
        check_frame(frame)
        if threshold is None:
            threshold = float(setting(self._engine, "score_threshold"))
        blob, scale, offset = self._letterbox(frame)
        outputs = self._engine.run({self._engine.inputs[0]: blob})

        cls = self._head(outputs, "cls", 1)[:, 0]
        obj = self._head(outputs, "obj", 1)[:, 0]
        # Looked at before the threshold, which a NaN fails in silence: a model
        # answering nothing else would pass for a doorstep with nobody on it.
        # And before the clip, which makes an infinity look like certainty.
        if not (np.isfinite(cls).all() and np.isfinite(obj).all()):
            raise ValueError("the model gave a score that is not finite")
        scores = np.sqrt(np.clip(cls, 0, 1) * np.clip(obj, 0, 1))
        found = np.flatnonzero(scores >= threshold)

        cells = self._priors[found, :2]
        strides = self._priors[found, 2:]
        bbox = self._head(outputs, "bbox", 4)[found]
        centres = (cells + bbox[:, :2]) * strides
        # An overflow is an infinity, which is refused by name just below.
        with np.errstate(over="ignore"):
            sizes = np.exp(bbox[:, 2:]) * strides
        # Two corners each, the form in which both overlap and the way back
        # into the frame are simplest.
        corners = np.concatenate(
            [centres - sizes / 2, centres + sizes / 2], axis=1
        )
        points = self._head(outputs, "kps", 10)[found].reshape(-1, 5, 2)
        points = (points + cells[:, None]) * strides[:, None]
        # No overlap with a NaN box compares true, so one kept would hide
        # every face after it. It takes a broken model or executor to make
        # one, which is to be heard of, not worked around.
        if not (np.isfinite(corners).all() and np.isfinite(points).all()):
            raise ValueError(
                "the model gave a box or landmark that is not finite"
            )

        kept = _suppress(corners, scores[found], self._nms_threshold)

        # Out of the letterbox: first off the padding, then up to size.
        corners = (corners[kept].reshape(-1, 2, 2) - offset) / scale
        corners = np.rint(corners).astype(int)
        points = ((points[kept] - offset) / scale).astype(np.float32)
        faces = [
            Face(
                box=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                score=float(score),
                landmarks=landmarks,
            )
            for ((x1, y1), (x2, y2)), score, landmarks in zip(
                corners, scores[found][kept], points
            )
        ]
        # A stable sort: equals stay in suppression's order, surest first.
        faces.sort(key=lambda face: face.box[2] * face.box[3], reverse=True)
        return faces

    def _letterbox(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``frame`` as the network's input, and how it was placed there.

        It is shrunk or grown to fit without changing its shape, and centred
        on black. A point of the frame lands at ``point * scale + offset``,
        both of them ``(x, y)``.
        """
        height, width = frame.shape[:2]
        fit = min(self._width / width, self._height / height)
        new_width = max(1, round(width * fit))
        new_height = max(1, round(height * fit))
        if self._color_order == "rgb":
            frame = frame[..., ::-1]
        left = (self._width - new_width) // 2
        top = (self._height - new_height) // 2
        blob = np.zeros((1, 3, self._height, self._width), dtype=np.float32)
        blob[0, :, top : top + new_height, left : left + new_width] = resize(
            frame, new_width, new_height
        ).transpose(2, 0, 1)
        # Per axis, since rounding to whole pixels bends the fit a little.
        scale = np.array([new_width / width, new_height / height])
        return blob, scale, np.array([left, top])

    def _head(
        self, outputs: dict[str, np.ndarray], head: str, width: int
    ) -> np.ndarray:
        """One head's answers over every stride, a row per prior."""
        parts = []
        for stride in self._strides:
            name = f"{head}_{stride}"
            cells = (self._height // stride) * (self._width // stride)
            if name not in outputs or outputs[name].size != cells * width:
                raise ValueError(
                    f"the model has no output {name!r} of {cells} x {width} "
                    "values: is this YuNet, at this input size?"
                )
            parts.append(outputs[name].reshape(cells, width))
        return np.concatenate(parts)


def _suppress(
    corners: np.ndarray, scores: np.ndarray, limit: float
) -> list[int]:
    """Which detections are left when each face keeps only its surest.

    Going from the surest down, a box sharing more than ``limit`` of its
    union with one already kept is the same face seen again.
    """
    areas = np.prod(corners[:, 2:] - corners[:, :2], axis=1)
    kept: list[int] = []
    for index in np.argsort(-scores, kind="stable"):
        low = np.maximum(corners[index, :2], corners[kept, :2])
        high = np.minimum(corners[index, 2:], corners[kept, 2:])
        shared = np.prod(np.clip(high - low, 0, None), axis=1)
        if np.all(shared <= limit * (areas[index] + areas[kept] - shared)):
            kept.append(int(index))
    return kept
