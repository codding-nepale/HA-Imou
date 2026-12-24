"""What the three wrappers read from a bundle in common."""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.imou_vd1_local.vision.detect import Detector
from custom_components.imou_vd1_local.vision.embed import Embedder
from custom_components.imou_vd1_local.vision.wrapper import size


class _Engine:
    def __init__(self, **meta: Any) -> None:
        self.meta = meta


@pytest.mark.parametrize("stated", [[96, 64], (96, 64)])
def test_a_size_is_read_as_width_then_height(stated):
    assert size(_Engine(size=stated)) == (96, 64)


@pytest.mark.parametrize(
    "stated",
    [80, None, "80", [80], [80, 80, 3], [0, 80], [80, -1], [80.0, 80], [80, True]],
)
def test_a_size_that_is_not_two_positive_whole_numbers_is_refused(stated):
    with pytest.raises(ValueError, match="size must be two positive"):
        size(_Engine(size=stated))


def test_a_bundle_with_no_size_is_refused_by_name():
    with pytest.raises(ValueError, match="meta has no 'size'"):
        size(_Engine())


def test_the_embedder_refuses_a_size_that_means_nothing():
    # A bare unpacking would take these two without a word.
    with pytest.raises(ValueError, match="size must be two positive"):
        Embedder(_Engine(size=[112.0, 112.0]))


def test_the_detector_refuses_a_size_that_means_nothing():
    # Equal to the size asked for, so the cross-check alone lets it pass.
    with pytest.raises(ValueError, match="size must be two positive"):
        Detector(_Engine(size=[96.0, 64.0]), (96, 64))
