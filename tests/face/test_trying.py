"""The whole recogniser, run again over a clip.

The engine, the decode and the models are stood in for. What is measured
here is that a clip gets the **same** answer the door would -- the same
gate on a name, the same outcome -- and that a file never quietly claims
more than a file can.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from custom_components.imou_vd1_local.const import DOMAIN
from custom_components.imou_vd1_local.face import asking, naming, trying
from custom_components.imou_vd1_local.face.client import Sighting
from custom_components.imou_vd1_local.vision.verdict import Verdict

CLIP = Path("/clips/2026-12-24/17-18-15.mp4")


def _coro(call):
    async def wrapped(*args, **options):
        return call(*args, **options)

    return wrapped


def verdict_of(name: str = "live", **conditions) -> Verdict:
    return Verdict(
        name=name,
        score=0.9,
        why="what the engine made of it",
        signals={"pulse": 0.8},
        words={"pulse": "a pulse was read"},
        conditions={"crowded": 0, **conditions},
        frames=20,
        seconds=8.0,
    )


def seen(
    name: str = "live",
    at: float | None = 1.75,
    vouched: bool = True,
    **conditions,
) -> Sighting:
    return Sighting(
        verdict=verdict_of(name, **conditions),
        boxes=((10.0, 20.0, 80.0, 100.0),),
        landmarks=((((0.0, 0.0),) * 5),),
        vector=(1.0, 0.0),
        vouched=vouched,
        at=at,
    )


@pytest.fixture(autouse=True)
def let_sightings_go(hass):
    """What unloading the door does, for a test that walked away.

    A held sighting owns a timer that will drop it on time. A test that
    holds one and ends without taking it would leave that timer running,
    which is what Home Assistant's own harness complains about -- and
    what a real unload does something about.
    """
    yield
    from custom_components.imou_vd1_local.face import sightings

    sightings.forget(hass)


@pytest.fixture
def clip(hass, monkeypatch, tmp_path):
    """A door, an engine and a decode, none of them real."""
    entry = SimpleNamespace(entry_id="entry-1")
    runtime = SimpleNamespace(coordinator=SimpleNamespace(device_id="DEV1"))
    hass.data[DOMAIN] = {entry.entry_id: runtime}

    made = SimpleNamespace(
        entry=entry, answer=seen(), named=(None, 0.0), frames=12,
        decode_fails=None, asked=[], stills=[], still_fails=None,
        swept=[], sweep_fails=None, windows=[], window_fails=None, dense=90,
        spacing=0.25,
    )

    class Worker:
        async def ask(self, frames, times, light, bars, detect=None):
            made.asked.append((len(frames), light, detect))
            return made.answer

        async def score(self, frames, sizes=()):
            made.swept.append((len(frames), tuple(sizes)))
            if made.sweep_fails is not None:
                raise made.sweep_fails
            # The face grows as somebody walks up: largest at the end.
            return {
                320: [
                    SimpleNamespace(score=0.9, face_px=10.0 + at, eyes_px=5.0)
                    for at in range(len(frames))
                ]
            }

    asking.shared(hass).worker = Worker()

    class ReplayError(Exception):
        pass

    async def still_at(path, when):
        made.stills.append((path, when))
        if made.still_fails is not None:
            raise made.still_fails
        return b"\xff\xd8a-full-size-frame"

    async def window_of(path, start, seconds, most=150):
        made.windows.append((path, round(start, 3), seconds, most))
        if made.window_fails is not None:
            raise made.window_fails
        return (
            [np.zeros((8, 8, 3), np.uint8) for _ in range(made.dense)],
            [start + at / 12.6 for at in range(made.dense)],
        )

    # The real one carries a width; a stand-in that drops it is a
    # stand-in that cannot fail the day a caller passes one.
    async def frames_of(path, most, seconds, width=640):
        if made.decode_fails is not None:
            raise made.decode_fails
        return (
            [np.zeros((8, 8, 3), np.uint8) for _ in range(made.frames)],
            [at * made.spacing for at in range(made.frames)],
        )

    class Bars:
        daylight = 0.025

        @staticmethod
        def load(path):
            return Bars()

    fake = {
        ".replay": SimpleNamespace(
            frames_of=frames_of,
            window_of=window_of,
            still_at=still_at,
            ReplayError=ReplayError,
            spread=lambda times: f"{len(times)} pictures",
        ),
        "..vision.fetch": SimpleNamespace(
            async_fetch_model=_coro(lambda hass_, name: tmp_path / name)
        ),
        "..vision.conditions": SimpleNamespace(
            light_of=lambda frames, bar: "daylight"
        ),
        "..vision.verdict": SimpleNamespace(Thresholds=Bars),
        ".naming": naming,
        ".client": SimpleNamespace(Worker=lambda hass_: Worker()),
    }
    real_import = asking._import

    async def fake_import(hass_, name):
        if name in fake:
            return fake[name]
        return await real_import(hass_, name)

    monkeypatch.setattr(asking, "_import", fake_import)
    monkeypatch.setattr(asking, "who", _coro(lambda *args: made.named))
    monkeypatch.setattr(asking, "called", _coro(lambda hass_, who_: "Maman"))
    monkeypatch.setattr(asking, "_measured_at", _coro(lambda *args: None))
    monkeypatch.setattr(trying, "_drawn", _coro(lambda *args: "a-drawn-picture"))
    made.ReplayError = ReplayError
    return made


async def test_a_clip_is_judged_by_the_very_engine_the_door_uses(hass, clip):
    got = await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    # It really asked the worker -- with the dense window, which is what
    # the engine is given now rather than the spread used to find it.
    assert clip.asked and clip.asked[0][0] == clip.dense
    assert got["name"] == "live"
    assert got["signals"] == {"pulse": 0.8}
    assert got["frames"] == clip.dense
    assert got["picture"] == "a-drawn-picture"


async def test_a_known_face_in_a_clip_is_named(hass, clip):
    clip.named = (naming.Named("maman", 0.95, certain=True), 0.95)

    got = await trying.on_clip(hass, clip.entry, CLIP)

    assert got["outcome"] == naming.KNOWN_LIVE
    assert got["person"] == "maman" and got["certain"] is True
    assert got["maybe_person"] is None


async def test_a_photograph_of_a_known_face_in_a_clip_is_not_named(hass, clip):
    """The same gate as the door, because it is the same gate.

    A clip that said "person: maman, certain: true" about a photograph
    would teach its owner that the liveness layer is noise.
    """
    clip.named = (naming.Named("maman", 0.95, certain=True), 0.95)
    clip.answer = seen(name="spoof")

    got = await trying.on_clip(hass, clip.entry, CLIP)

    assert got["outcome"] == naming.KNOWN_SPOOF
    assert got["person"] is None and got["certain"] is False
    assert got["maybe_person"] == "maman"


async def test_a_stranger_is_not_named_and_the_best_score_is_still_shown(
    hass, clip
):
    clip.named = (None, 0.42)

    got = await trying.on_clip(hass, clip.entry, CLIP)

    assert got["outcome"] == naming.STRANGER_LIVE
    assert got["person"] is None and got["maybe_person"] is None
    assert got["resembles"] == 0.42


async def test_every_answer_from_a_file_carries_what_a_file_cannot_say(
    hass, clip
):
    """Said every time, not once in the documentation.

    The one thing nobody must conclude from a clip is that the liveness
    layer is broken: a recording flattens the colour changes a pulse is
    read from, and undetermined here can still be live at the door.
    """
    got = await trying.on_clip(hass, clip.entry, CLIP)

    assert got["caveat"] == trying.CAVEAT
    assert "pulse" in got["caveat"]


async def test_a_clip_that_cannot_be_read_says_so(hass, clip):
    clip.decode_fails = clip.ReplayError("the clip held no pictures")

    with pytest.raises(trying.TryError, match="held no pictures"):
        await trying.on_clip(hass, clip.entry, CLIP)


async def test_a_run_the_engine_refused_is_not_dressed_up_as_an_answer(
    hass, clip
):
    clip.answer = seen(name="undetermined", refused=True)

    with pytest.raises(trying.TryError):
        await trying.on_clip(hass, clip.entry, CLIP)


async def test_an_entry_that_is_not_set_up_is_refused_before_anything_runs(
    hass, clip
):
    hass.data[DOMAIN] = {}

    with pytest.raises(trying.TryError, match="not set up"):
        await trying.on_clip(hass, clip.entry, CLIP)

    assert clip.asked == []


# -- keeping the face, so it can be given a name ----------------------------


async def test_the_face_a_clip_showed_is_held_so_it_can_be_named(hass, clip):
    """And held at the clip's own size, not the engine's narrow copy.

    Measured on a real arrival: at the width the engine reads a clip at,
    the face is 15 to 93 px and **not one frame of twenty-three** reaches
    the 112 px a sample has to have. At the file's own size, twenty-two
    of twenty-five do. The pixels were always there; this goes back for
    the one frame that matters.
    """
    from custom_components.imou_vd1_local.face import sightings

    got = await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    # Asked for at the moment the vector was read, not at the end.
    assert clip.stills == [(CLIP, 1.75)]
    held = sightings.take(hass, got["sighting"], clip.entry.entry_id)
    assert held is not None and held.image == b"\xff\xd8a-full-size-frame"
    assert held.outcome == got["outcome"]


async def test_a_clip_with_nobody_in_it_holds_nothing(hass, clip):
    clip.answer = seen("live", at=None)
    clip.answer = Sighting(
        verdict=clip.answer.verdict, boxes=(), landmarks=(), vector=None, at=None
    )

    got = await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    assert got["sighting"] is None
    assert clip.stills == []


async def test_a_frame_that_cannot_be_fetched_costs_only_the_offer(hass, clip):
    """The answer is the answer. Going back for a nicer picture is extra.

    A clip whose single frame will not come back out of ffmpeg still has
    a verdict, a name and a drawing; all that is lost is the offer to
    keep the face.
    """
    clip.still_fails = clip.ReplayError("that moment is past the end")

    got = await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    assert got["sighting"] is None
    assert got["outcome"] and got["picture"] == "a-drawn-picture"


async def test_the_answer_says_how_big_the_face_it_named_from_was(hass, clip):
    """Because the score was taken off an enlarged crop, and that is a fact
    about the score.

    Measured over a real arrival: at the width the engine reads a clip
    at, the face is 15 to 93 px and the recogniser aligns to 112, so not
    one frame of a real visit is handed the size it wants. What that
    costs is small -- the vector moves by 0.021 on the frame production
    names from -- but it is not nothing, and somebody reading a score is
    entitled to know which lens it came off.
    """
    got = await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    # The named box is (10, 20, 80, 100): the larger side of it.
    assert got["face_px"] == 100


async def test_a_clip_with_no_face_claims_no_size(hass, clip):
    clip.answer = Sighting(
        verdict=clip.answer.verdict, boxes=(), landmarks=(), vector=None, at=None
    )

    got = await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    assert got["face_px"] is None


async def test_a_name_nothing_vouched_for_is_not_offered_to_be_kept(hass, clip):
    """The warning stands; the sample does not.

    The run still says who it resembles -- that is the one thing an
    attack in progress tells you -- but the frame the name came off is a
    frame the spoof model would not vouch for, and keeping it as
    somebody's face would compare every later visit against it.
    """
    clip.answer = seen("live", vouched=False)
    clip.named = (naming.Named("maman", 0.95, certain=True), 0.95)

    got = await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    # The frame is still held -- the page is entitled to be told why it
    # cannot be kept, rather than to find the offer quietly missing --
    # and naming anybody from it is refused, in the same words as a run
    # that bound no identity at all.
    from custom_components.imou_vd1_local.face import sightings

    held = sightings.take(hass, got["sighting"], clip.entry.entry_id)
    assert held is not None and held.vector is None
    assert sightings.refusal(held) == "unbound"
    # Still said to resemble her -- that is the whole point of keeping
    # the name -- and not called a living person.
    assert got["outcome"] == naming.KNOWN_UNSURE
    assert got["maybe_person"] == "maman" and got["person"] is None
    assert got["certain"] is False


# -- a window at the clip's own rate, not a flick-book of the whole clip ------


async def test_the_window_is_read_where_the_face_was_largest(hass, clip):
    """What the door itself reads, rather than a sample of a recording.

    A run is taken as somebody arrives, so the biggest face belongs at
    the end of the window. Spreading frames across a clip puts them
    further apart than any temporal measure can read, so the tool built
    to show what the liveness layer makes of a face showed nothing of it.
    """
    from custom_components.imou_vd1_local.const import (
        FACE_LOOK_SECONDS,
        FACE_MAX_FRAMES,
    )

    # Twelve frames two and a half seconds apart: a spread across a
    # thirty-second clip, which is exactly what cannot be measured.
    clip.spacing = 2.5

    await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    # Swept first, over the spread, for nothing but where the face is.
    assert clip.swept == [(clip.frames, ())]
    # The face grows to the last of the twelve, at 27.5 s, and the window
    # ends there because a run is taken as somebody arrives.
    [(path, start, seconds, most)] = clip.windows
    assert path == CLIP and seconds == FACE_LOOK_SECONDS
    assert most == FACE_MAX_FRAMES
    assert start == round(27.5 - FACE_LOOK_SECONDS, 3)
    # And the engine judged the dense window, not the spread.
    assert clip.asked == [(clip.dense, "daylight", None)]


async def test_a_clip_nothing_was_found_in_is_judged_over_the_spread(hass, clip):
    """There is no moment to centre on, and the answer is "nobody"."""

    class Nothing:
        async def ask(self, frames, times, light, bars, detect=None):
            clip.asked.append((len(frames), light, detect))
            return clip.answer

        async def score(self, frames, sizes=()):
            clip.swept.append((len(frames), tuple(sizes)))
            return {320: [
                SimpleNamespace(score=0.0, face_px=0.0, eyes_px=0.0)
                for _ in frames
            ]}

    asking.shared(hass).worker = Nothing()

    await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    assert clip.windows == []
    assert clip.asked == [(clip.frames, "daylight", None)]


async def test_a_sweep_that_failed_still_gives_an_answer(hass, clip):
    """Going back for a denser window is extra. The answer is not."""
    clip.sweep_fails = RuntimeError("the models went away")

    got = await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    assert clip.windows == []
    assert clip.asked == [(clip.frames, "daylight", None)]
    assert got["outcome"]


async def test_a_big_box_nobody_believed_does_not_take_the_window(hass, clip):
    """The sweep detects at the worker's calibration floor -- 0.05, which
    is right for a pass whose job is to measure where a threshold
    belongs. Taking the largest box it returns without looking at the
    score beside it lets a doorframe that scored 0.11 outgrow a face.

    It did, at one real door: the window landed on 21.1 to 28.7 s of a
    clip whose visitor was in frame from 3.1 s, and the run came back
    "not one of 36 frames carried a single face" -- true of those 36, and
    nothing to do with the detector.
    """
    from custom_components.imou_vd1_local.const import FACE_LOOK_SECONDS

    clip.spacing = 2.5

    class Junk:
        async def ask(self, frames, times, light, bars, detect=None):
            clip.asked.append((len(frames), light, detect))
            return clip.answer

        async def score(self, frames, sizes=()):
            clip.swept.append((len(frames), tuple(sizes)))
            rows = []
            for at in range(frames if isinstance(frames, int) else len(frames)):
                if at == 8:
                    # A real face, believed, and not the biggest thing here.
                    rows.append(SimpleNamespace(score=0.84, face_px=94.0, eyes_px=9.0))
                else:
                    # A radiator the floor was willing to mention.
                    rows.append(SimpleNamespace(score=0.11, face_px=300.0, eyes_px=0.0))
            return {320: rows}

    asking.shared(hass).worker = Junk()

    await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    [(_path, start, _seconds, _most)] = clip.windows
    # The believed face is at 20.0 s and the radiator's biggest at 27.5:
    # a window that followed the radiator would start at 19.8.
    assert start == round(8 * clip.spacing - FACE_LOOK_SECONDS, 3), (
        "the window followed a box nobody believed"
    )


async def test_a_sweep_that_believed_nothing_opens_on_its_surest_box(hass, clip):
    """Nothing over the door's bar is not nothing at all.

    The sweep reads 1.6 frames a second, so a far or dim arrival can
    clear 0.7 at no moment it happens to look at. Falling back to the
    spread then throws the clip away -- those frames are 0.625 s apart
    against a widest_step of 0.2 and the judge refuses them before a
    measure is taken. Measured on one door's own recordings on 28
    December 2026: three clips of five came back "nobody" over exactly
    48 frames, which is the spread.

    So the window still opens, on the **surest** box rather than the
    biggest -- which is what keeps a doorframe out of it.
    """
    from custom_components.imou_vd1_local.const import FACE_LOOK_SECONDS

    clip.spacing = 2.5

    class Unsure:
        async def ask(self, frames, times, light, bars, detect=None):
            clip.asked.append((len(frames), light, detect))
            return clip.answer

        async def score(self, frames, sizes=()):
            clip.swept.append((len(frames), tuple(sizes)))
            rows = []
            for at in range(frames if isinstance(frames, int) else len(frames)):
                if at == 5:
                    # Surer than the rest, smaller than all of them, and
                    # still under the floor a door that named no bar uses
                    # -- otherwise this never reaches the fallback at all.
                    rows.append(SimpleNamespace(score=0.22, face_px=60.0, eyes_px=6.0))
                else:
                    rows.append(SimpleNamespace(score=0.11, face_px=300.0, eyes_px=0.0))
            return {320: rows}

    asking.shared(hass).worker = Unsure()

    await trying.on_clip(hass, clip.entry, CLIP, seconds=30.0)

    [(_path, start, _seconds, _most)] = clip.windows
    assert start == round(5 * clip.spacing - FACE_LOOK_SECONDS, 3), (
        "a sweep that believed nothing threw the clip away"
    )


async def test_the_picture_is_drawn_on_the_frame_the_face_was_found_in(
    hass, monkeypatch
):
    """A box about one frame, painted on another, is a rectangle over a
    wall.

    ``Sighting`` describes the frame that showed the face **largest**,
    and says when that was. Drawing it on the last frame of the window
    put it wherever the visitor was not -- over the corridor, the
    doorframe, the door -- and on a run that fell back to the spread the
    two frames were half a minute apart.
    """
    drew: dict = {}

    class Overlay:
        @staticmethod
        def draw(frame, found, verdict, name, scale, age):
            drew["frame"] = int(frame[0][0][0])
            drew["age"] = age
            return frame

    fake = {
        ".overlay": Overlay,
        "..vision.detect": SimpleNamespace(Face=SimpleNamespace),
    }
    real_import = asking._import

    async def fake_import(hass_, name):
        return fake[name] if name in fake else await real_import(hass_, name)

    monkeypatch.setattr(asking, "_import", fake_import)

    frames = [np.full((4, 4, 3), at, np.uint8) for at in range(6)]
    times = [at * 0.5 for at in range(6)]

    got = await trying._drawn(
        hass, frames, times, seen(at=1.0), verdict_of(), "Maman"
    )

    assert got, "no picture was made at all"
    assert drew["frame"] == 2, "the box was drawn on a frame it did not come from"
    assert drew["age"] == 0.0


async def test_a_run_that_says_when_nothing_was_seen_draws_the_newest_frame(
    hass, monkeypatch
):
    """``at`` is ``None`` only where there was no frame to point at."""
    drew: dict = {}

    class Overlay:
        @staticmethod
        def draw(frame, found, verdict, name, scale, age):
            drew["frame"] = int(frame[0][0][0])
            return frame

    fake = {
        ".overlay": Overlay,
        "..vision.detect": SimpleNamespace(Face=SimpleNamespace),
    }
    real_import = asking._import

    async def fake_import(hass_, name):
        return fake[name] if name in fake else await real_import(hass_, name)

    monkeypatch.setattr(asking, "_import", fake_import)

    frames = [np.full((4, 4, 3), at, np.uint8) for at in range(6)]

    await trying._drawn(
        hass, frames, [at * 0.5 for at in range(6)], seen(at=None), verdict_of(), None
    )

    assert drew["frame"] == 5
