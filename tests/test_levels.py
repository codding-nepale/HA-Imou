"""Lifting the veil a corridor light lays over the picture, in the pipelines.

The exposure layer decides what to do; this renders that decision into the two
ffmpeg pipelines that already transcode, so most of what follows is about the
argument lists they produce. Three tests are not argument-shaped: one pushes
real pixels through the filter string and reads the black point back, one
checks that ffmpeg and ``vision.exposure.correct`` agree on those pixels, and
one times a sharp event through the pipeline to prove nothing is held back.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from custom_components.imou_vd1_local.hls import VD1HlsSession, _hls_args
from custom_components.imou_vd1_local.levels import levels_filter, track
from custom_components.imou_vd1_local.local_stream import VD1Stream
from custom_components.imou_vd1_local.vision.exposure import (
    NOTHING,
    Stretch,
    correct,
    follow,
    look,
)
from tests.vision import frames

FFMPEG = shutil.which("ffmpeg")
# The owner's own corridor when it is on this machine. Those frames are
# pictures of where he lives and are not in the repository, so the bench
# falls back to one made to carry the same measured statistics.
# ``tests/vision/frames.py`` is where that choice is made, once.
CORRIDOR = str(frames.CORRIDOR)


def stretch(
    floor=(90.0, 110.0, 126.0),
    ceiling=(255.0, 255.0, 255.0),
    strength=1.0,
    gamma=1.0,
):
    """A decision in the exposure layer's own order: blue first, in counts."""
    return Stretch(
        floor=floor,
        ceiling=ceiling,
        strength=strength,
        gamma=gamma,
        why="under test",
    )


def vf_of(args):
    """The one -vf the arguments carry, or None.

    Two would be a bug rather than two filters: ffmpeg keeps the last and
    drops the first without a word.
    """
    found = [args[i + 1] for i, a in enumerate(args) if a == "-vf"]
    assert len(found) <= 1, f"-vf given {len(found)} times: {args}"
    return found[0] if found else None


def expression(chain, channel):
    return chain.split(f"{channel}='", 1)[1].split("'", 1)[0]


def corridor_frames():
    """The veiled stills of the bench, blue first as the vision layer keeps them.

    The three stills and not the two snapshots: a snapshot is a JPEG the
    camera denoised and this file pushes real pixels through ffmpeg, where
    what is being read back is what the filter did to them.
    """
    return [
        frames.path(name)
        for name in frames.STILLS
        if frames.path(name).is_file()
    ]


def corridor(name):
    return frames.load(name).copy()


def through_ffmpeg(frame, chain, tmp_path):
    """``frame`` (blue first, as the vision layer holds it) through ffmpeg."""
    from PIL import Image

    source = tmp_path / "in.png"
    out = tmp_path / "out.png"
    Image.fromarray(frame[:, :, ::-1]).save(source)
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
         "-vf", chain, "-frames:v", "1", str(out)],
        check=True, timeout=60,
    )
    return np.asarray(Image.open(out).convert("RGB"))[:, :, ::-1]


# -- rendering a decision ------------------------------------------------------


def test_a_decision_to_lift_becomes_a_lookup_on_every_channel():
    chain = levels_filter(stretch())
    assert chain.startswith("lutrgb=")
    assert "r='" in chain and "g='" in chain and "b='" in chain


def test_a_decision_that_changes_nothing_asks_for_no_filter_at_all():
    # Not an identity filter: a pass that does nothing still costs an
    # encoder the colour conversion it needs to do nothing with.
    assert levels_filter(NOTHING) is None


def test_the_red_channel_is_read_from_the_end_the_vision_layer_keeps_it_at():
    # The exposure layer counts blue first; ffmpeg names red first. Getting
    # this the wrong way round swaps the cast instead of removing it.
    chain = levels_filter(stretch(floor=(90.0, 110.0, 126.0)))
    assert "126" in expression(chain, "r")
    assert "90" in expression(chain, "b")


def test_a_channel_with_no_room_left_in_it_is_passed_straight_through():
    chain = levels_filter(stretch(floor=(90.0, 110.0, 200.0), ceiling=(255.0, 255.0, 200.0)))
    assert expression(chain, "r") == "val"


def test_a_decision_that_is_not_a_decision_asks_for_nothing():
    assert levels_filter(None) is None
    assert levels_filter(SimpleNamespace()) is None
    assert levels_filter(stretch(floor=(float("nan"), 110.0, 126.0))) is None
    # Fewer channels than ffmpeg will be told about: it would reach the
    # filter graph as a half-written option and take the live view with it.
    assert levels_filter(stretch(floor=(90.0, 110.0))) is None
    assert levels_filter(stretch(ceiling=(255.0, 255.0))) is None


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg is not installed")
def test_what_ffmpeg_is_told_and_what_the_vision_layer_does_agree(tmp_path):
    """One correction, two engines. They have to land on the same pixels.

    The exposure layer promises that the numbers it hands ffmpeg and the
    numbers it applies itself are the same correction. Nothing but this
    would notice them drifting apart.
    """
    rng = np.random.default_rng(3)
    frame = rng.integers(60, 250, (64, 96, 3), dtype=np.uint8)
    decision = stretch(floor=(90.0, 110.0, 126.0))
    here = correct(frame, decision)
    there = through_ffmpeg(frame, levels_filter(decision), tmp_path)
    assert np.abs(here.astype(int) - there.astype(int)).max() <= 1


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on this machine")
@pytest.mark.parametrize("gamma", [0.55, 0.72, 0.9, 1.0])
def test_the_curve_that_puts_the_light_back_reaches_ffmpeg_too(gamma, tmp_path):
    """The decision is a stretch **and** a curve, and the live view needs both.

    Taking a veil off is subtraction, so the stretch alone leaves the picture
    darker than it found it -- on the owner's own frames the shadows fell
    from 96 counts to 32, which is what he saw and said was wrong. The curve
    is what puts them back without moving either end of the scale. A filter
    that carries the stretch and drops the curve hands the live view exactly
    the picture that was rejected, while the stills get the corrected one.

    Only a test that puts both through the same pixels can notice that: the
    filter string looks perfectly reasonable without the curve in it.
    """
    rng = np.random.default_rng(11)
    frame = rng.integers(20, 250, (64, 96, 3), dtype=np.uint8)
    decision = stretch(floor=(90.0, 110.0, 126.0), gamma=gamma)
    here = correct(frame, decision)
    there = through_ffmpeg(frame, levels_filter(decision), tmp_path)
    assert np.abs(here.astype(int) - there.astype(int)).max() <= 1


# -- the pipelines that already transcode --------------------------------------


def test_the_assistant_encoder_carries_the_correction_beside_its_scale(tmp_path):
    chain = levels_filter(stretch())
    assert vf_of(_hls_args(tmp_path, chain)) == f"scale=1280:720,{chain}"


def test_the_assistant_encoder_is_exactly_as_it_was_without_a_correction(tmp_path):
    assert vf_of(_hls_args(tmp_path, None)) == "scale=1280:720"


def test_the_software_encoder_carries_the_correction_beside_its_scale():
    chain = levels_filter(stretch())
    with patch("os.path.exists", return_value=False):
        args = VD1Stream._ffmpeg_args("h264", "1920:1080", chain)
    assert vf_of(args) == f"scale=1920:1080,{chain}"


def test_the_software_encoder_carries_the_correction_at_native_size():
    chain = levels_filter(stretch())
    with patch("os.path.exists", return_value=False):
        assert vf_of(VD1Stream._ffmpeg_args("h264", None, chain)) == chain


def test_the_software_encoder_is_exactly_as_it_was_without_a_correction():
    with patch("os.path.exists", return_value=False):
        assert vf_of(VD1Stream._ffmpeg_args("h264", "1920:1080", None)) == (
            "scale=1920:1080"
        )
        assert vf_of(VD1Stream._ffmpeg_args("h264", None, None)) is None


def test_the_raw_passthrough_never_carries_a_correction():
    args = VD1Stream._ffmpeg_args("copy", "1920:1080", levels_filter(stretch()))
    assert vf_of(args) is None
    assert "lutrgb" not in " ".join(args)


def test_the_hardware_encoder_leaves_the_correction_out():
    with patch("os.path.exists", return_value=True):
        args = VD1Stream._ffmpeg_args("h264", "1920:1080", levels_filter(stretch()))
    assert vf_of(args) == "scale_vaapi=1920:1080"
    assert "lutrgb" not in " ".join(args)


# -- how the correction reaches those two call sites ----------------------------


def a_stream():
    return VD1Stream(
        None, host_getter=None, password_getter=None, waker=None,
        cooldown=1, wake_gate=None,
    )


def test_a_stream_carries_no_correction_until_a_frame_has_been_read():
    assert a_stream().levels is None


def test_a_stream_opens_its_encoder_with_the_correction_it_was_given():
    live = a_stream()
    live.set_levels("lutrgb=r='val*1':g='val':b='val'")
    with patch("os.path.exists", return_value=False):
        assert "lutrgb=r='val*1':g='val':b='val'" in vf_of(live.encoder_args())


def test_an_assistant_session_opens_its_encoder_with_the_stream_s_correction(tmp_path):
    live = a_stream()
    live.set_levels("lutrgb=r='val*1':g='val':b='val'")
    session = VD1HlsSession(live)
    assert "lutrgb=r='val*1':g='val':b='val'" in vf_of(session.encoder_args(tmp_path))


# -- reading a still and keeping the estimate ----------------------------------


@pytest.mark.skipif(not corridor_frames(), reason="the corridor bench is not here")
def test_a_veiled_still_produces_a_correction_for_the_next_encoder():
    held, chain = track(corridor("heavy-veil"), None, 0.0)
    assert chain is not None and chain.startswith("lutrgb=")
    assert held is not None


def test_a_still_that_needs_nothing_leaves_the_encoders_alone():
    rng = np.random.default_rng(5)
    good = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    _held, chain = track(good, None, 0.0)
    assert chain is None


@pytest.mark.skipif(not corridor_frames(), reason="the corridor bench is not here")
def test_the_estimate_is_carried_from_one_still_to_the_next():
    first, _ = track(corridor("heavy-veil"), None, 0.0)
    second, _ = track(corridor("veiled-with-figure"), first, 15.0)
    assert second.at == 15.0
    assert second is not first


def test_a_still_that_cannot_be_read_changes_nothing_at_all():
    assert track(np.zeros((4,), dtype=np.uint8), None, 0.0) is None
    assert track(None, None, 0.0) is None


# -- the setting that pays for it ----------------------------------------------


def test_the_veil_correction_is_off_until_it_is_chosen():
    from custom_components.imou_vd1_local.store import DEFAULT_SETTINGS

    assert DEFAULT_SETTINGS["steady_light"] is False


def test_the_panel_takes_the_setting_as_a_switch_and_nothing_else():
    from custom_components.imou_vd1_local.panel import _BOOLEANS, _invalid

    assert "steady_light" in _BOOLEANS
    assert _invalid({"steady_light": True}) is None
    assert _invalid({"steady_light": "yes"}) == "steady_light must be true or false"


def test_the_page_offers_the_setting_and_names_it_in_both_languages():
    """A setting with no label shows the owner its key, in English, in French."""
    page = (
        Path(__file__).parents[1]
        / "custom_components/imou_vd1_local/frontend/panel.js"
    ).read_text(encoding="utf-8")
    assert '{ name: "steady_light", selector: { boolean: {} } }' in page
    # The page looks a setting's wording up as set_<name>, and the wording
    # lives in the integration's own translation files: named anything else,
    # or filed in neither language, the owner is shown the key itself where
    # the label should be.
    words = {
        language: json.loads(
            (
                Path(__file__).parents[1]
                / f"custom_components/imou_vd1_local/translations/{language}.json"
            ).read_text(encoding="utf-8")
        )["panel"]
        for language in ("en", "fr")
    }
    for language, said in words.items():
        assert said["set_steady_light"], language
        assert said["set_steady_light_hint"], language
    # The cost is the reason it is a setting at all, so the hints have to
    # say it rather than leave the owner to discover it on a hot machine.
    english = words["en"]["set_steady_light_hint"]
    french = words["fr"]["set_steady_light_hint"]
    assert "processor" in english
    assert "processeur" in french
    # The French file is a translation; English leaking into it is the
    # failure, and it leaks a word at a time.
    assert not any(f" {word} " in french for word in ("the", "and", "for", "more"))


# -- the one path that must stay raw -------------------------------------------


@pytest.fixture
def camera_module(monkeypatch):
    """The camera module, which reaches for turbojpeg that is absent here."""
    jpeg = types.ModuleType("turbojpeg")
    jpeg.TurboJPEG = object
    monkeypatch.setitem(sys.modules, "turbojpeg", jpeg)
    from custom_components.imou_vd1_local import camera

    return camera


async def test_the_correction_reaches_the_encoders_only_once_it_is_chosen(
    hass, camera_module
):
    """The setting is what pays for it, so the setting is what decides.

    And switching it off has to put the encoders back where they were, not
    leave the last correction standing for as long as the integration runs.
    """
    live = SimpleNamespace(levels="lutrgb=left over", set_levels=None)
    live.set_levels = lambda value: setattr(live, "levels", value)
    read = []
    camera = SimpleNamespace(
        hass=hass,
        _runtime=SimpleNamespace(stream=live),
        _levels_held="an estimate",
        _read_levels=read.append,
        coordinator=SimpleNamespace(config_entry=SimpleNamespace(entry_id="e1")),
    )
    settings = {"steady_light": False}
    recorder = SimpleNamespace(store=SimpleNamespace(settings=lambda _id: settings))

    with patch.object(camera_module, "async_recorder_for", return_value=recorder):
        await camera_module.VD1Camera._async_follow_light(camera, b"jpeg")
        assert live.levels is None and camera._levels_held is None and read == []

        settings["steady_light"] = True
        await camera_module.VD1Camera._async_follow_light(camera, b"jpeg")
    assert read == [b"jpeg"]


def test_the_frame_the_vision_layer_reads_carries_no_correction(camera_module):
    """The still grabber hands the liveness layer the pixels as they came.

    It reads colour changes of a count or two from one frame to the next. A
    stretch in front of it would rescale exactly the signal it measures, and
    a correction that moves with the light would fabricate one.
    """
    VD1Camera = camera_module.VD1Camera

    with patch("subprocess.run") as run:
        run.return_value = SimpleNamespace(stdout=b"jpeg")
        VD1Camera._grab_frame("http://127.0.0.1/stream?tap=1")
    args = run.call_args[0][0]
    assert vf_of(args) is None
    assert not any("lutrgb" in a or "colorlevels" in a for a in args)


# -- real pixels ---------------------------------------------------------------


def measured(frame):
    luma = 0.299 * frame[..., 2] + 0.587 * frame[..., 1] + 0.114 * frame[..., 0]
    return {
        "black": float(np.percentile(luma, 1)),
        "spread": float(luma.std()),
        "lost": float((frame.max(axis=2) >= 254).mean()),
    }


def shadows_of(frame):
    """How bright the dark tenth of a picture is, in counts.

    The one reading that tells a veil being lifted from a picture being
    dimmed. Contrast rises either way, which is how the second got as far
    as the owner's screen before anybody noticed.
    """
    return float(np.percentile(frame.mean(axis=2), 10))


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg is not installed")
@pytest.mark.skipif(not corridor_frames(), reason="the corridor bench is not here")
def test_the_veil_comes_off_the_corridor_without_losing_more_to_white(tmp_path):
    """The owner's own three frames, through the string ffmpeg is really given."""
    from PIL import Image

    gains = []
    for path in corridor_frames():
        frame = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
        _held, chain = track(frame, None, 0.0)
        if chain is None:
            continue  # a frame that needs nothing: the dead zone, not a pass
        lifted = through_ffmpeg(frame, chain, tmp_path)
        before, after = measured(frame), measured(lifted)
        assert after["black"] < before["black"]
        assert after["spread"] > before["spread"]
        # The far door is already gone; the point is not to lose any more.
        assert after["lost"] <= before["lost"] + 0.005
        # And the shadows must not fall as far as the stretch alone takes
        # them. A correction judged on contrast is satisfied by crushing
        # them -- which is what the stretch without its curve did, taking
        # the walls of the veiled frame from 96 counts to 32. The owner saw
        # that and called it wrong while two numbers of three improved, so
        # the curve is checked here through ffmpeg rather than trusted.
        decision = follow(None, look(frame), 0.0)[1]
        if decision.gamma == 1.0:
            continue  # nothing to put back on this frame
        flat = through_ffmpeg(
            frame, levels_filter(replace(decision, gamma=1.0)), tmp_path
        )
        assert shadows_of(lifted) > shadows_of(flat) + 5.0, (
            "the curve that puts the mid-tones back did not reach ffmpeg: "
            f"{shadows_of(lifted):.1f} against {shadows_of(flat):.1f}"
        )
        gains.append((before["black"], after["spread"] / before["spread"]))
    assert gains, "no frame on the bench carried a veil to lift"
    # The worst-veiled frame is the one this exists for, and a correction
    # that merely nudged it would pass every assertion above. Measured on
    # the owner's own three: 1.08, 1.19 and 1.29 times the contrast it found.
    # The bar was 1.4 when the filter was a stretch and nothing else; the
    # curve gives some of that spread back as brightness on purpose, and a
    # bar left where it was would have been met only by dropping the curve.
    worst = max(gains)[1]
    assert worst > 1.25, f"the most veiled frame gained only {worst:.2f} in contrast"


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg is not installed")
def test_the_correction_holds_no_frame_back(tmp_path):
    """A door viewer may not lag, so the filter may read only frames it has seen.

    ``deflicker`` spreads the minuterie's step beautifully and costs exactly
    its window in delay, because it cannot scale a frame until it has seen
    the ones after it: measured here at +0.33 s for a five-frame window and
    +1.01 s for fifteen, at fifteen frames a second. A second between the
    bell and the face is not a trade this camera can make.

    When the first frame comes out is the probe, not when a bright one does:
    a filter that redistributes brightness moves the brightest frame about,
    and a test that watched for it would be reading its own subject.
    """
    clip = tmp_path / "paced.mkv"
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=s=160x120:r=15:d=4", "-c:v", "ffv1", str(clip)],
        check=True, timeout=120,
    )

    def first_frame_out(vf):
        # -re paces the input at its own frame rate, so the wall clock here
        # is the one the viewer would be watching.
        command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-re", "-i", str(clip)]
        command += ["-vf", f"{vf},scale=32:32" if vf else "scale=32:32"]
        command += ["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE)
        started = time.monotonic()
        proc.stdout.read(32 * 32)
        out = time.monotonic() - started
        proc.stdout.close()
        proc.kill()
        proc.wait()
        return out

    plain = min(first_frame_out(None) for _ in range(2))
    corrected = min(first_frame_out(levels_filter(stretch())) for _ in range(2))
    assert corrected - plain < 0.15, (
        f"the correction held the picture back by {corrected - plain:.3f} s"
    )
