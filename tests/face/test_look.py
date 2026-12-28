"""``look``: only in always-on video, and nothing held once it has answered."""

from __future__ import annotations

import asyncio
import dataclasses
import contextlib
import functools
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from homeassistant.helpers.dispatcher import async_dispatcher_send

from custom_components.imou_vd1_local import face
from custom_components.imou_vd1_local.const import (
    DOMAIN,
    FACE_BARS_FILE,
    FACE_LOOK_SECONDS,
    FACE_MAX_FRAMES,
    FACE_MAX_WAITING,
    FACE_MODELS,
    POWER_MODE_AOV,
    POWER_MODE_DATA,
    PROVISIONAL_FACE_BARS,
    SIGNAL_POWER_MODE,
)
from custom_components.imou_vd1_local.face import client, frames
from custom_components.imou_vd1_local.switch import VD1AovSwitch
from custom_components.imou_vd1_local.vision import fetch, pulse
from custom_components.imou_vd1_local.vision.verdict import (
    UNDETERMINED,
    Verdict,
)

ROOT = Path(__file__).parents[2]
DEVICE = "DEVICE"
ANSWER = Verdict(UNDETERMINED, 0.0, "the engine's", {}, {}, {}, 1, 1.0)
# A run answers with a Sighting: the verdict, and what was seen. One
# face, as a real run that judged one would describe -- without it the
# answer would be "nobody", which is true of the stub and not of the
# thing it stands in for.
SEEN = client.Sighting(
    verdict=ANSWER,
    boxes=((10.0, 20.0, 80.0, 100.0),),
    landmarks=((((0.0, 0.0),) * 5),),
    vector=None,
    # The frame the name would come off passed the spoof model on its own
    # account. Without it every answer here would be "undetermined", which
    # is a different test.
    vouched=True,
)
# What `look` gives back once it has had a chance to name the face: the
# same verdict with the outcome written into its conditions.
NAMED = dataclasses.replace(
    ANSWER,
    conditions={
        "outcome": "stranger_undetermined",
        "person": None,
        "maybe_person": None,
        "certain": False,
        "resembles": 0.0,
        # The larger side of the box above: a fact about the score beside
        # it, because at this door no frame hands the recogniser the 112
        # px it aligns to and every comparison is made on an enlargement.
        "face_px": 100,
    },
)


def pictures(count: int = 3, then: str = "") -> tuple[str, ...]:
    """In ffmpeg's place: ``count`` pictures of 4 x 2, four seconds apart."""
    script = f"""
import sys, time
for n in range({count}):
    sys.stderr.write(
        "[Parsed_showinfo_2 @ 0x1] n: %d pts: %d pts_time:0 fmt:bgr24 "
        "s:4x2 i:P iskey:1\\n" % (n, n * 4_000_000)
    )
    sys.stderr.flush()
    sys.stdout.buffer.write(bytes([n]) * 24)
    sys.stdout.buffer.flush()
{then}
"""
    return (sys.executable, "-c", script)


STALLS = "time.sleep(600)"


class Source:
    """A live stream that says how many are on it."""

    def __init__(self, *, silent: bool = False):
        self.silent = silent
        self.asked: list[bool] = []
        self.open = 0

    async def subscribe(self, keepalive: bool = True):
        self.asked.append(keepalive)
        self.open += 1
        try:
            while True:
                # Silent, it is a stream already shut down: nothing comes.
                await asyncio.sleep(600 if self.silent else 0.01)
                yield b""
        finally:
            self.open -= 1


class Asked:
    """A worker that records what it is asked and answers when let."""

    def __init__(self, hass=None):
        self.questions = []
        self.measured = []
        self.answer_with = SEEN
        self.asking = asyncio.Event()
        self.answer = asyncio.Event()
        self.answer.set()
        self.closed = False

    async def ask(self, frames_, times, light, bars, detect=None):
        self.questions.append((frames_, times, light, bars))
        self.measured.append(detect)
        self.asking.set()
        await self.answer.wait()
        return self.answer_with

    async def close(self):
        self.closed = True


@pytest.fixture
def home(hass):
    # Short on purpose: a Unix socket's path has about a hundred bytes.
    made = Path(tempfile.mkdtemp(prefix="vd1-"))
    hass.config.config_dir = str(made)
    yield made
    shutil.rmtree(made, ignore_errors=True)


@pytest.fixture
def source(hass, entry, home):
    made = Source()
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = SimpleNamespace(
        stream=made, coordinator=SimpleNamespace(device_id=DEVICE)
    )
    hass.data[POWER_MODE_DATA] = {entry.entry_id: POWER_MODE_AOV}
    return made


@pytest.fixture
def fetched(monkeypatch):
    names = []

    async def fetch_model(hass, name):
        names.append(name)

    monkeypatch.setattr(fetch, "async_fetch_model", fetch_model)
    return names


@pytest.fixture
def worker(monkeypatch, fetched):
    made = Asked()
    monkeypatch.setattr(client, "Worker", lambda hass: made)
    return made


@pytest.fixture
def decoder(monkeypatch):
    """Chooses what stands where ffmpeg would."""
    real = frames.Tap

    def use(command):
        monkeypatch.setattr(
            frames, "Tap", functools.partial(real, command=command)
        )

    use(pictures())
    return use


def switch_to(hass, entry, mode):
    """What the power switch does when it learns the mode."""
    hass.data[POWER_MODE_DATA][entry.entry_id] = mode
    async_dispatcher_send(hass, f"{SIGNAL_POWER_MODE}_{DEVICE}")


async def until(true):
    async with asyncio.timeout(5):
        while not true():
            await asyncio.sleep(0.01)


def refused(verdict, *words):
    assert isinstance(verdict, Verdict)
    assert verdict.name == UNDETERMINED
    assert verdict.conditions["refused"] is True
    for word in words:
        assert word in verdict.why


async def test_outside_always_on_video_it_refuses_and_says_so(
    hass, entry, source, worker, decoder, fetched
):
    hass.data[POWER_MODE_DATA][entry.entry_id] = 3

    refused(await face.look(hass, entry), "always-on video")

    # Refused without troubling the peephole, the network or the worker.
    assert not source.asked and not worker.questions and not fetched


@pytest.mark.parametrize("shelf", [None, {}, "none"])
async def test_an_unknown_mode_is_treated_as_not_aov(
    hass, entry, source, worker, decoder, shelf
):
    if shelf == "none":
        hass.data[POWER_MODE_DATA] = {entry.entry_id: None}
    elif shelf is None:
        del hass.data[POWER_MODE_DATA]
    else:
        hass.data[POWER_MODE_DATA] = shelf

    refused(await face.look(hass, entry), "always-on video")
    assert not source.asked and not worker.questions


async def test_an_entry_that_is_not_set_up_is_refused(hass, entry, home):
    refused(await face.look(hass, entry), "not set up")


async def test_in_aov_the_worker_is_asked_with_frames_times_and_light(
    hass, entry, source, worker, decoder, fetched
):
    assert await face.look(hass, entry) == NAMED

    [(got, times, light, bars)] = worker.questions
    # Four seconds apart: the take stops once it spans what was asked for.
    assert times == [0.0, 4.0, 8.0] and FACE_LOOK_SECONDS <= times[-1]
    assert [int(one[0, 0, 0]) for one in got] == [0, 1, 2]
    assert light == "infrared" and not bars.measured
    assert tuple(fetched) == FACE_MODELS
    assert source.asked == [True] and source.open == 0


async def test_the_bars_written_at_this_door_are_the_ones_sent(
    hass, entry, source, worker, decoder, home
):
    (home / DOMAIN).mkdir()
    (home / DOMAIN / FACE_BARS_FILE).write_text(
        json.dumps(PROVISIONAL_FACE_BARS)
    )

    await face.look(hass, entry)

    assert worker.questions[0][3].measured is True


async def test_the_verdict_carries_that_its_bars_are_provisional(
    hass, entry, source, decoder, home
):
    # End to end: the real worker and models, verified where they would be.
    for name in FACE_MODELS:
        shutil.copytree(
            ROOT / "models" / name,
            home / DOMAIN / "models" / name,
            # A bundle holds nothing that is not recorded, or it is fetched.
            ignore=shutil.ignore_patterns("LICENSE"),
        )

    decoder(pictures(30))
    try:
        verdict = await face.look(hass, entry)
    finally:
        hass.data[DOMAIN].clear()
        await face.async_release(hass, entry)

    assert "refused" not in verdict.conditions, verdict.why
    assert verdict.conditions["measured"] is False
    assert source.open == 0


async def test_a_model_that_cannot_be_had_stops_the_run_before_the_wake(
    hass, entry, source, worker, decoder, monkeypatch
):
    async def fetch_model(hass, name):
        raise OSError(f"no {name}")

    monkeypatch.setattr(fetch, "async_fetch_model", fetch_model)

    refused(await face.look(hass, entry), "no yunet")
    assert not source.asked and not worker.questions


async def test_a_mode_change_during_the_take_abandons_the_run(
    hass, entry, source, worker, decoder
):
    # Review Focus 4
    decoder(pictures(1, STALLS))
    looking = asyncio.create_task(face.look(hass, entry))
    await until(lambda: source.open)

    switch_to(hass, entry, 3)
    async with asyncio.timeout(5):
        verdict = await looking

    refused(verdict, "no longer known")
    assert not worker.questions
    await until(lambda: not source.open)


async def test_a_mode_change_while_the_engine_judges_abandons_the_run(
    hass, entry, source, worker, decoder
):
    worker.answer.clear()
    looking = asyncio.create_task(face.look(hass, entry))
    await worker.asking.wait()

    switch_to(hass, entry, 3)
    # Back again before the answer: the run stays lost.
    switch_to(hass, entry, POWER_MODE_AOV)
    worker.answer.set()

    refused(await looking, "no longer known")


async def test_a_signal_that_leaves_the_mode_at_aov_changes_nothing(
    hass, entry, source, worker, decoder
):
    worker.answer.clear()
    looking = asyncio.create_task(face.look(hass, entry))
    await worker.asking.wait()

    switch_to(hass, entry, POWER_MODE_AOV)
    worker.answer.set()

    assert await looking == NAMED


@pytest.mark.parametrize(
    "command", [pictures(0), ("/nowhere/ffmpeg",)], ids=["empty", "absent"]
)
async def test_it_releases_the_hold_on_the_peephole_even_when_it_refuses(
    hass, entry, source, worker, decoder, command
):
    decoder(command)

    refused(await face.look(hass, entry))

    await until(lambda: not source.open)
    assert not worker.questions


async def test_the_callers_cancellation_passes_through_and_leaves_nothing(
    hass, entry, source, worker, decoder
):
    decoder(pictures(1, STALLS))
    looking = asyncio.create_task(face.look(hass, entry))
    await until(lambda: source.open)

    looking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await looking

    await until(lambda: not source.open)


async def test_unload_ends_a_take_on_a_stream_that_says_nothing_more(
    hass, entry, source, worker, decoder
):
    source.silent = True
    decoder(pictures(1, STALLS))
    looking = asyncio.create_task(face.look(hass, entry))
    await until(lambda: source.open)

    del hass.data[DOMAIN][entry.entry_id]
    async with asyncio.timeout(5):
        await face.async_release(hass, entry)

    assert source.open == 0
    refused(await looking, "unloaded")


async def test_one_worker_is_kept_and_closed_with_the_last_entry(
    hass, entry, source, decoder, fetched, monkeypatch
):
    made = []
    monkeypatch.setattr(
        client, "Worker", lambda hass: made.append(Asked()) or made[-1]
    )
    await face.look(hass, entry)
    await face.look(hass, entry)
    assert len(made) == 1

    hass.data[DOMAIN]["another"] = object()
    runtime = hass.data[DOMAIN].pop(entry.entry_id)
    await face.async_release(hass, entry)
    assert not made[0].closed

    hass.data[DOMAIN] = {entry.entry_id: runtime}
    hass.data[DOMAIN].clear()
    await face.async_release(hass, entry)
    assert made[0].closed

    # Closed for good, so the next setup gets a new one.
    hass.data[DOMAIN] = {entry.entry_id: runtime}
    await face.look(hass, entry)
    assert len(made) == 2


async def test_no_more_runs_are_taken_than_the_worker_would_answer(
    hass, entry, source, worker, decoder
):
    worker.answer.clear()
    running = [
        asyncio.create_task(face.look(hass, entry))
        for _ in range(FACE_MAX_WAITING + 1)
    ]
    await until(lambda: len(worker.questions) == len(running))

    refused(await face.look(hass, entry), "already in hand")

    worker.answer.set()
    assert await asyncio.gather(*running) == [NAMED] * len(running)


def test_importing_the_entry_brings_no_engine():
    script = (
        "import sys, custom_components.imou_vd1_local.face.asking\n"
        "package = 'custom_components.imou_vd1_local.'\n"
        "print([n for n in ('face.client', 'face.frames', 'vision') "
        "if package + n in sys.modules])"
    )
    said = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert said.stdout.strip() == "[]"


async def test_unload_lets_the_faces_go_before_the_stream(
    hass, entry, monkeypatch
):
    import custom_components.imou_vd1_local as component

    order = []

    def step(name):
        async def done(*args):
            order.append(name)
            return True

        return done

    monkeypatch.setattr(
        hass.config_entries, "async_unload_platforms", step("platforms")
    )
    monkeypatch.setattr(component, "async_release_recorder", step("recorder"))
    monkeypatch.setattr(component, "async_release_faces", step("faces"))
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = SimpleNamespace(
        hls=SimpleNamespace(async_shutdown=step("hls")),
        stream=SimpleNamespace(async_shutdown=step("stream")),
        cloud=SimpleNamespace(async_close=step("cloud")),
    )

    hass.data[POWER_MODE_DATA] = {entry.entry_id: POWER_MODE_AOV, "other": 3}

    assert await component.async_unload_entry(hass, entry)

    assert order.index("faces") < order.index("stream")
    # And nothing is left to believe about the peephole after a reload.
    assert hass.data[POWER_MODE_DATA] == {"other": 3}


class _PastTheGate(Exception):
    """``pulse`` accepted the clock and went on to read the pictures."""


def clock_refusal(monkeypatch, rate: float, trim: float) -> str | None:
    """Why ``pulse`` refuses the clock of one take at ``rate``, if it does.

    The take stops where ``Tap`` stops it, and ``trim`` seconds are then lost
    to the corridor's light.
    """

    def read(*_):
        raise _PastTheGate

    monkeypatch.setattr(pulse, "_patches", read)
    times = []
    while len(times) < FACE_MAX_FRAMES:
        times.append(len(times) / rate)
        if times[-1] >= FACE_LOOK_SECONDS:
            break
    kept = [at for at in times if at >= trim]
    try:
        why = pulse.pulse(
            [None] * len(kept), [None] * len(kept), kept, "daylight"
        ).why
    except _PastTheGate:
        return None
    return why


@pytest.mark.parametrize("rate", [12, 13, 14, 14.7, 15, 20, 25])
def test_the_budget_leaves_the_pulse_its_run_after_the_light_has_had_its_share(
    monkeypatch, rate
):
    assert clock_refusal(monkeypatch, rate, 2.0) is None


def test_at_the_busy_camera_s_nine_a_second_there_is_no_pulse(monkeypatch):
    assert clock_refusal(monkeypatch, 9, 0.0) is not None


def switch_of(hass, entry, mode):
    """The power switch with no platform around it, having read ``mode``."""

    async def read(_device_id):
        return mode

    made = VD1AovSwitch.__new__(VD1AovSwitch)
    made.hass = hass
    made.coordinator = SimpleNamespace(device_id=DEVICE)
    made._runtime = SimpleNamespace(
        cloud=SimpleNamespace(async_power_mode=read)
    )
    made._entry_id = entry.entry_id
    made._confirming = None
    made.async_write_ha_state = lambda: None
    return made


async def test_removing_the_switch_forgets_the_mode_and_ends_the_run(
    hass, entry, source, worker, decoder
):
    switch = switch_of(hass, entry, POWER_MODE_AOV)
    worker.answer.clear()
    looking = asyncio.create_task(face.look(hass, entry))
    await worker.asking.wait()

    await switch.async_will_remove_from_hass()
    worker.answer.set()

    refused(await looking, "no longer known")
    assert entry.entry_id not in hass.data[POWER_MODE_DATA]
    refused(await face.look(hass, entry), "not known to be")


async def test_a_read_still_in_flight_does_not_bring_the_mode_back(
    hass, entry, source
):
    switch = switch_of(hass, entry, POWER_MODE_AOV)
    await switch.async_will_remove_from_hass()

    await switch._read()

    assert entry.entry_id not in hass.data[POWER_MODE_DATA]


async def test_a_switch_added_again_publishes_the_mode_again(
    hass, entry, source
):
    # Renaming its entity_id makes Home Assistant remove the entity and add
    # the very same object back.
    switch = switch_of(hass, entry, POWER_MODE_AOV)
    switch.coordinator.async_add_listener = lambda *_: lambda: None
    switch.coordinator_context = None
    await switch.async_will_remove_from_hass()

    await switch.async_added_to_hass()

    assert hass.data[POWER_MODE_DATA] == {entry.entry_id: POWER_MODE_AOV}


async def test_a_door_that_was_calibrated_is_judged_at_what_it_measured(
    hass, entry, source, worker, decoder, fetched
):
    """The gap that made the calibration pointless until now.

    The worker built its detector from the bundle's own meta -- the
    bundle's own size, the bundle's own 0.90 -- whatever the wizard had
    measured at the door. A number measured and then ignored is worse than
    no measurement, because the page says it was measured.
    """
    from custom_components.imou_vd1_local.recorder import async_recorder_for

    recorder = await async_recorder_for(
        hass, hass.data[DOMAIN][entry.entry_id], entry.entry_id
    )
    await recorder.store.async_set(
        entry.entry_id,
        {"face_detect_threshold": 0.465, "face_detect_size": 320},
    )

    await face.look(hass, entry)

    assert worker.measured == [{"threshold": 0.465, "size": 320}]


async def test_a_door_nobody_calibrated_sends_nothing_at_all(
    hass, entry, source, worker, decoder, fetched
):
    # An installation that never runs the wizard must not be made worse by
    # its existence: it sends nulls and gets the model's own figures.
    await face.look(hass, entry)

    assert worker.measured == [{"threshold": None, "size": None}]


# -- what the debug camera is shown, which is the production path -------------


class _Shown:
    """Stands in for the debug camera, and records what it was handed."""

    def __init__(self) -> None:
        self.sightings: list = []

    def show_sighting(self, faces, verdict, name, frame_width, captured):
        self.sightings.append((faces, verdict, name, frame_width, captured))


@pytest.fixture
def debug_camera(hass):
    """Where the face debug camera puts itself while the option is on."""
    from custom_components.imou_vd1_local.const import FACE_DEBUG_DATA

    shown = _Shown()
    hass.data.setdefault(FACE_DEBUG_DATA, {})[DEVICE] = shown
    return shown


async def test_a_run_shows_the_debug_camera_what_it_really_saw(
    hass, entry, source, worker, decoder, fetched, debug_camera
):
    """The production path, drawn.

    Not a rehearsal of it: the same boxes the real detector found, the
    same verdict the real engine reached, at the threshold this door was
    measured at.
    """
    await face.look(hass, entry)

    [(faces, verdict, name, frame_width, _captured)] = debug_camera.sightings
    assert [tuple(one.box) for one in faces] == [(10, 20, 80, 100)]
    assert verdict.conditions["outcome"] == "stranger_undetermined"
    assert name is None  # nobody is enrolled in this test
    assert frame_width > 0


async def test_nothing_is_shown_when_the_debug_camera_is_not_there(
    hass, entry, source, worker, decoder, fetched
):
    # The option is off, the entity does not exist, and a run must not go
    # looking for somewhere to draw.
    assert await face.look(hass, entry) is not None


async def test_a_resemblance_is_never_published_as_who_it_was(
    hass, entry, source, worker, decoder, fetched, monkeypatch
):
    """An automation reading "person" will act on it.

    "Probably maman" is not a fact to act on, so it travels under a name
    that says what it is.
    """
    from custom_components.imou_vd1_local.face import naming

    def unsure(reads, enrolled, certain, doubt, judged=None):
        return naming.Named("maman", 0.60, certain=False), 0.60

    monkeypatch.setattr(naming, "closest_of", unsure)
    worker.answer_with = dataclasses.replace(SEEN, vector=(1.0, 0.0))

    verdict = await face.look(hass, entry)

    assert verdict.conditions["person"] is None
    assert verdict.conditions["maybe_person"] == "maman"
    assert verdict.conditions["certain"] is False
    assert verdict.conditions["outcome"] == "stranger_undetermined"


async def test_a_sure_match_is_published_as_who_it_was(
    hass, entry, source, worker, decoder, fetched, monkeypatch
):
    from custom_components.imou_vd1_local.face import naming

    def sure(reads, enrolled, certain, doubt, judged=None):
        return naming.Named("maman", 0.95, certain=True), 0.95

    monkeypatch.setattr(naming, "closest_of", sure)
    worker.answer_with = dataclasses.replace(SEEN, vector=(1.0, 0.0))

    # The engine must have called them living, too: `ANSWER` is
    # undetermined, so a sure match alone is not enough.
    worker.answer_with = dataclasses.replace(
        SEEN,
        verdict=dataclasses.replace(ANSWER, name="live"),
        vector=(1.0, 0.0),
    )

    verdict = await face.look(hass, entry)

    assert verdict.conditions["outcome"] == "known_live"
    assert verdict.conditions["person"] == "maman"
    assert verdict.conditions["maybe_person"] is None
    assert verdict.conditions["certain"] is True


async def test_a_photograph_of_somebody_known_is_never_published_as_them(
    hass, entry, source, worker, decoder, fetched, monkeypatch
):
    """The attack, at the one field an automation reads.

    A picture of the person who lives here matches as surely as they do --
    that is what a picture is. Publishing "person: maman, certain: true"
    about it would hand the door to whoever is holding it.
    """
    from custom_components.imou_vd1_local.face import naming

    monkeypatch.setattr(
        naming,
        "closest_of",
        lambda vector, enrolled, certain, doubt, judged=None: (
            naming.Named("maman", 0.99, certain=True),
            0.99,
        ),
    )
    worker.answer_with = dataclasses.replace(
        SEEN,
        verdict=dataclasses.replace(ANSWER, name="spoof"),
        vector=(1.0, 0.0),
    )

    verdict = await face.look(hass, entry)

    assert verdict.conditions["outcome"] == "known_spoof"
    assert verdict.conditions["person"] is None
    assert verdict.conditions["certain"] is False
    # Still said, because somebody reading it should know who it looked
    # like -- under a name that says it is not a fact to act on.
    assert verdict.conditions["maybe_person"] == "maman"


async def test_the_age_is_counted_from_the_take_and_not_from_the_answer(
    hass, entry, source, worker, decoder, fetched, debug_camera, monkeypatch
):
    """The engine takes the better part of a minute.

    An age counted from the moment the answer came back would call a
    minute-old box current, which is the fault the overlay was built to
    avoid in the first place.
    """
    import itertools

    from custom_components.imou_vd1_local.face import asking

    ticks = itertools.count(1)
    monkeypatch.setattr(
        asking, "time", SimpleNamespace(monotonic=lambda: float(next(ticks)))
    )

    await face.look(hass, entry)

    [(_faces, _verdict, _name, _width, captured)] = debug_camera.sightings
    # The first reading of the clock in the run: taken when the frames
    # were, before anything was asked of the engine.
    assert captured == pytest.approx(1.0)


async def _enrolled(hass, name: str = "Maman") -> str:
    """Somebody really in the store, so a name can really be found.

    Without this the drawing test passes for the wrong reason: a person
    nobody enrolled has no name to look up, and the assertion that no
    name was drawn holds whether the gate is there or not.
    """
    from custom_components.imou_vd1_local.people import async_store

    store = await async_store(hass)
    return (await store.async_add_person(name))["id"]


async def test_the_name_drawn_follows_the_same_rule_as_the_one_published(
    hass, entry, source, worker, decoder, fetched, debug_camera, monkeypatch
):
    # A name written over a face reads as a fact to everyone who glances
    # at it, and a glance is all a picture ever gets.
    from custom_components.imou_vd1_local.face import naming

    person_id = await _enrolled(hass)
    monkeypatch.setattr(
        naming,
        "closest_of",
        lambda vector, enrolled, certain, doubt, judged=None: (
            naming.Named(person_id, 0.99, certain=True),
            0.99,
        ),
    )
    worker.answer_with = dataclasses.replace(
        SEEN,
        verdict=dataclasses.replace(ANSWER, name="spoof"),
        vector=(1.0, 0.0),
    )

    await face.look(hass, entry)

    [(_faces, _verdict, name, _width, _captured)] = debug_camera.sightings
    assert name is None


async def test_a_drawing_that_fails_never_takes_the_place_of_the_verdict(
    hass, entry, source, worker, decoder, fetched, debug_camera
):
    """A picture for debugging is the least important thing here.

    Whatever goes wrong drawing one -- a camera removed between the run
    starting and ending, a model that will not open -- the answer still
    stands.
    """

    def throw(*args, **options):
        raise RuntimeError("no canvas")

    debug_camera.show_sighting = throw

    verdict = await face.look(hass, entry)

    assert "refused" not in verdict.conditions
    assert verdict.conditions["outcome"] == "stranger_undetermined"


async def test_a_name_really_is_drawn_when_they_really_were_there(
    hass, entry, source, worker, decoder, fetched, debug_camera, monkeypatch
):
    """The other half of the rule, and the half that can fail silently.

    A test that only ever asserts "no name" passes just as well when no
    name could have been found at all.
    """
    from custom_components.imou_vd1_local.face import naming

    person_id = await _enrolled(hass, "Maman")
    monkeypatch.setattr(
        naming,
        "closest_of",
        lambda vector, enrolled, certain, doubt, judged=None: (
            naming.Named(person_id, 0.99, certain=True),
            0.99,
        ),
    )
    worker.answer_with = dataclasses.replace(
        SEEN,
        verdict=dataclasses.replace(ANSWER, name="live"),
        vector=(1.0, 0.0),
    )

    await face.look(hass, entry)

    [(_faces, _verdict, name, _width, _captured)] = debug_camera.sightings
    assert name == "Maman"


# -- the names written on the debug drawing ---------------------------------


async def test_a_resemblance_is_never_drawn_as_a_name(
    hass, entry, source, worker, decoder, fetched, monkeypatch
):
    """The live view names faces now, and under the same rule as the rest.

    "Probably maman" is a sentence a box on a video cannot carry: all
    anybody reads is the name. So the drawing shows nobody, exactly as
    the verdict publishes nobody.
    """
    from custom_components.imou_vd1_local.face import asking, naming

    person_id = await _enrolled(hass, "Rebecca")

    def unsure(vector, enrolled, certain, doubt):
        return naming.Named(person_id, 0.60, certain=False), 0.60

    monkeypatch.setattr(naming, "closest", unsure)

    assert await asking.naming_each(hass, entry, None, [[1.0, 0.0]]) == [None]


async def test_a_sure_match_is_drawn_with_their_name(
    hass, entry, source, worker, decoder, fetched, monkeypatch
):
    from custom_components.imou_vd1_local.face import asking, naming

    person_id = await _enrolled(hass, "Rebecca")

    def sure(vector, enrolled, certain, doubt):
        return naming.Named(person_id, 0.95, certain=True), 0.95

    monkeypatch.setattr(naming, "closest", sure)

    assert await asking.naming_each(hass, entry, None, [[1.0, 0.0]]) == ["Rebecca"]


async def test_a_face_with_no_vector_is_nobody_rather_than_compared(
    hass, entry, source, worker, decoder, fetched, monkeypatch
):
    """An empty vector is a face SFace could not read, not a stranger.

    Noted rather than raised: the comparison is wrapped in a broad
    ``except`` so that one unreadable face cannot stop a drawing, and an
    assertion raised in there would be swallowed with the rest. A
    mutation run is what showed this test passing either way.
    """
    from custom_components.imou_vd1_local.face import asking, naming

    compared = []

    def note(vector, enrolled, certain, doubt):
        compared.append(vector)
        return None, 0.0

    monkeypatch.setattr(naming, "closest", note)

    # One face read, one not: all of them unread and the whole frame is
    # given up on before this, which is a different guard and the one a
    # mutation run caught this test standing in for.
    assert await asking.naming_each(hass, entry, None, [[1.0, 0.0], []]) == [
        None, None
    ]
    assert len(compared) == 1, "a face with no vector was compared against people"


async def test_bars_the_wrong_way_round_are_read_closed(hass, entry, source):
    """The page refuses them; a file edited by hand is not the page.

    Inverted, the lower of the two would become the bar a name is said
    on -- so the stricter one stands whatever the file carries. Raised by
    a security reading of the calibration that writes them.
    """
    from custom_components.imou_vd1_local.face import asking
    from custom_components.imou_vd1_local.recorder import async_recorder_for

    runtime = hass.data[DOMAIN][entry.entry_id]
    recorder = await async_recorder_for(hass, runtime, entry.entry_id)
    await recorder.store.async_set(
        entry.entry_id, {"face_certain": 30, "face_doubt": 80}
    )

    certain, doubt = await asking._bars_for_people(hass, runtime, entry)

    assert certain == pytest.approx(0.80)
    assert certain >= doubt
