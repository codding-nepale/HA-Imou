"""What the wrappers around the models have in common.

Each of them reads its settings from a bundle's ``meta``, takes a frame and
feeds it to a network. Done once here, the three cannot come to differ.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .engine import Engine


def setting(engine: Engine, key: str) -> Any:
    """What the model's bundle says under ``key``: there is no default."""
    try:
        return engine.meta[key]
    except KeyError:
        raise ValueError(f"the bundle's meta has no {key!r}") from None


def size(engine: Engine) -> tuple[int, int]:
    """The network's input, as ``(width, height)``.

    Two sides read the wrong way round go unnoticed for a square model, so the
    order is said here, once.
    """
    stated = setting(engine, "size")
    # Types are asked for exactly: True is an int to Python, and a string of
    # digits would pass for a number after conversion.
    if not (
        type(stated) in (list, tuple)
        and len(stated) == 2
        and all(type(side) is int and side > 0 for side in stated)
    ):
        raise ValueError(
            "the bundle's size must be two positive whole numbers, "
            f"not {stated!r}"
        )
    width, height = stated
    return width, height


def color_order(engine: Engine) -> str:
    """The order the model wants its channels in, ``"bgr"`` or ``"rgb"``.

    A wrong one raises nothing and only makes every answer a little worse, so
    anything else in its place is refused rather than read as either.
    """
    order = setting(engine, "color_order")
    if order not in ("bgr", "rgb"):
        raise ValueError(
            f"the bundle's color_order must be 'bgr' or 'rgb', not {order!r}"
        )
    return order


def check_frame(frame: np.ndarray) -> None:
    """Refuse anything that is not a ``(height, width, 3)`` ``uint8`` frame."""
    shape = getattr(frame, "shape", None)
    if shape is None or len(shape) != 3 or shape[2] != 3 or 0 in shape:
        raise ValueError(f"frame shape must be (height, width, 3), not {shape}")
    if frame.dtype != np.uint8:
        raise ValueError(f"frame dtype must be uint8, not {frame.dtype}")


def resize(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """``frame`` at another size, by bilinear interpolation, in ``float32``."""

    def along(image: np.ndarray, axis: int, length: int) -> np.ndarray:
        old = image.shape[axis]
        # Where each new pixel's centre falls among the old pixels' centres.
        at = (np.arange(length, dtype=np.float32) + 0.5) * (old / length) - 0.5
        at = np.clip(at, 0, old - 1)
        low = at.astype(int)
        high = np.minimum(low + 1, old - 1)
        share = (at - low).astype(np.float32)
        share = share.reshape([-1 if i == axis else 1 for i in range(3)])
        first = image.take(low, axis).astype(np.float32)
        return first + (image.take(high, axis) - first) * share

    return along(along(frame, 0, height), 1, width)
