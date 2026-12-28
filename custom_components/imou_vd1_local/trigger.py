"""The trigger the page builds for you, and the one word said on arrival.

The owner wanted both roads open: any Home Assistant automation may call the
``record`` action, and the page may spare them the editor for the common case
-- "when *this* reaches *that*, record". This file is that second road, and it
is deliberately the smaller of the two: one entity, one state, one optional
exception, all of it read from the recording store.

**Read from the store, every time.** The page writes settings straight to
``VD1Store`` and never touches the config entry, precisely so that flicking a
switch does not reload the integration and cut the live view someone is
watching (see the design, §7.6). The price of that is that nothing announces a
settings change, so this file never caches: the trigger re-reads itself on
every state change, and looks at the hold again on a short timer. Moving the
trigger from one entity to another therefore takes effect where the user
expects it to -- at once, with nothing reloaded.

**Nothing is held awake longer than it was asked for.** Everything that keeps
the peephole up is torn down by ``async_release``, which the entry's unload
awaits; a renewal timer outliving an unload would hold a battery device awake
with nobody left to turn it off.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import timedelta
from typing import Any

from homeassistant.components import persistent_notification
from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import CALLBACK_TYPE, Event, HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.storage import Store

from .const import (
    DOMAIN,
    FACE_EVENT,
    FACE_PRIVATE,
    FACE_SIGNAL,
    PREWARM_GRACE,
)
from .panel import PANEL_URL_PATH
from .store import VD1Store

_LOGGER = logging.getLogger(__name__)

# A warm-up holds the pipeline for PREWARM_GRACE (thirty seconds) and asking
# again pushes that deadline out rather than starting a second one. Renewing
# every ten seconds means two renewals in a row can go astray -- the loop
# busy, the device mid-reconnection -- before the hold would lapse.
HOLD_RENEW = timedelta(seconds=10)
# The store has nothing to say when it changes, so the hold is compared
# against the setting on a timer. Ten seconds is short enough that a switch
# on the page takes effect while the finger is still on it, and this tick
# reads a dictionary -- it never speaks to the device.
SETTINGS_RECHECK = timedelta(seconds=10)
# Asked of the warm stream so that a buffer of the last few seconds is built
# and kept. That buffer is the pre-roll: ``recorder.py`` records on this very
# stream when one is held, and ``Stream.async_record``'s lookback block runs
# only where an HLS output already exists. It is also what makes the hold a
# reader of the pipeline rather than a timer over it.
HLS_PROVIDER = "hls"
# Where the held stream is published, so the recorder can find it without
# knowing this object exists. Present only while a hold is up.
WARM_DATA = f"{DOMAIN}_warm"

# Said once in the life of an instance, not once per restart and not once per
# peephole -- so the mark lives on disk, in a file of its own. The recording
# settings could not carry it: they are keyed by config entry, and a second
# peephole would be greeted all over again.
ARRIVAL_STORE_KEY = f"{DOMAIN}_arrival"
ARRIVAL_STORE_VERSION = 1
ARRIVAL_ID = f"{DOMAIN}_arrival"
ARRIVAL_TITLE = "Imou: nothing is being recorded"
ARRIVAL_MESSAGE = (
    "This peephole can now record to this Home Assistant's own disk, so you "
    "have something to watch back even with no memory card in the device.\n\n"
    "**Nothing is recorded until you choose what should start a recording.** "
    "If you do not want recordings, there is nothing to switch off -- leave "
    "it as it is and nothing is ever written.\n\n"
    f"[Open the Imou page](/{PANEL_URL_PATH}) to decide."
)



#: What a verdict puts on the bus, by name.
#:
#: **Written out rather than taken from the dataclass**, because this is
#: a contract with whatever somebody automated against it: a field added
#: to `Verdict` tomorrow must be a decision to publish it and not a
#: consequence of declaring it. A test holds this list to the dataclass's
#: own fields, so a rename breaks here loudly instead of publishing
#: `None` for ever -- which is the shape of a bug this repository has
#: already been bitten by once, in a module loaded by name.
SAID = (
    "name", "score", "why", "signals", "words",
    "conditions", "frames", "seconds",
)

class VD1Trigger:
    """Records on the entity and state one config entry has chosen."""

    def __init__(
        self,
        hass: HomeAssistant,
        store: VD1Store,
        recorder: Any,
        entry_id: str,
    ) -> None:
        self._hass = hass
        self._store = store
        self._recorder = recorder
        self._entry_id = entry_id
        # The clips this trigger started, so the skip condition only ever cuts
        # a recording this trigger is responsible for. A set rather than the
        # latest one: the event loop keeps no strong reference to a task, and
        # one dropped mid-clip is collected with a warning in the log.
        self._clips: set[asyncio.Task[None]] = set()
        self._warm: Any = None
        self._renew: CALLBACK_TYPE | None = None
        # Whether the segment loop was last asked for. Only used to keep a
        # tick silent when continuous recording is off and has never been on.
        self._looping = False
        # The face run in hand, so two reports in one breath are one
        # arrival. Kept on the trigger rather than in hass.data: it
        # belongs to this peephole, and goes when this does.
        self._looking: asyncio.Task[None] | None = None
        # Two holds starting at once would each open a stream and only one
        # would be remembered. The forgotten one goes on reading the pipeline
        # for ever, which is a peephole nobody can put back to sleep.
        self._holding = asyncio.Lock()

    # -- the trigger -----------------------------------------------------------

    def async_listen(self) -> CALLBACK_TYPE:
        """Start listening; returns the unsubscribe.

        Every state change in the instance passes through here rather than a
        subscription narrowed to one entity, because the entity is a setting
        and the store says nothing when a setting changes. A narrowed
        subscription would have to be torn down and rebuilt, which needs the
        very notice that does not exist; re-reading the two entity names per
        event costs a dictionary lookup and can never go stale.
        """
        unsubscribe = [
            self._hass.bus.async_listen(EVENT_STATE_CHANGED, self._on_state),
            async_track_time_interval(
                self._hass, self._on_recheck, SETTINGS_RECHECK
            ),
        ]

        @callback
        def _stop() -> None:
            while unsubscribe:
                unsubscribe.pop()()

        return _stop

    @callback
    def _on_state(self, event: Event) -> None:
        if self._entry_id not in self._hass.data.get(DOMAIN, {}):
            # The entry is on its way down. Its runtime is dropped at the top
            # of ``async_unload_entry``, and several awaits -- the HLS
            # manager, the pipeline, the cloud session -- separate that from
            # the unload callbacks that take this listener off the bus. A
            # state change landing in between would start a clip on a
            # recorder already released, against a pipeline being shut down.
            return
        entity = event.data["entity_id"]
        old = event.data["old_state"]
        new = event.data["new_state"]
        settings = self._store.settings(self._entry_id)

        # Reading one of the skip condition: "if someone arrives, cut" -- the
        # entity reaching the chosen state ends a recording already running.
        if entity == settings["skip_entity"] and _reached(
            old, new, settings["skip_when"]
        ):
            self._hass.async_create_task(self._cut(settings))

        if not settings["enabled"]:
            return
        # Both the entity and the state have to have been chosen, and after an
        # install neither is -- which is the point: whoever wants no
        # recordings touches nothing. No guard of its own says so: an unset
        # entity matches no entity_id there has ever been, and ``_reached``
        # answers no to an unset state. A guard that could never fire would
        # read like the promise and defend nothing.
        if entity != settings["trigger_entity"]:
            return
        if not _reached(old, new, settings["trigger_to"]):
            return
        # Reading two of the skip condition: "do not record if someone is
        # already at the peephole" -- the recording never starts.
        if self._skipped(settings):
            _LOGGER.debug(
                "VD1: %s reached %s, but %s is %s: not recording",
                entity,
                settings["trigger_to"],
                settings["skip_entity"],
                settings["skip_when"],
            )
            return
        # No length is passed on: the recorder reads ``clip_seconds`` from
        # this same store, and a second reading here could disagree with it.
        # Off Home Assistant's task list on purpose, as the recorder's own
        # clip is: a shutdown waits for the tasks on it, and an hour-long
        # segment would hold the whole instance there.
        clip = self._hass.loop.create_task(self._record())
        self._clips.add(clip)
        clip.add_done_callback(self._clips.discard)
        # Beside the clip, never in front of it. The recording is what the
        # owner asked for and what already worked; the verdict is extra,
        # and a face engine that throws, hangs or was never installed must
        # leave the one in favour of the other untouched.
        if settings.get("face_enabled"):
            self._ask_about_whoever_arrived()

    def _ask_about_whoever_arrived(self) -> None:
        """Starts one face run, if one is not already in hand.

        Off Home Assistant's task list for the same reason the clip is: a
        shutdown waits for the tasks on it, and a run of this takes the
        better part of a minute.

        `look` refuses outside always-on video and says so, and that stays
        the only answer: **nothing here wakes the peephole**. A visitor at
        a sleeping door is not a reason to spend a wake-up.
        """
        if self._looking is not None and not self._looking.done():
            # Two reports in one breath -- a motion sensor and a door
            # contact in one Zigbee message -- are one arrival, not two.
            return
        self._looking = self._hass.loop.create_task(self._look())

    async def _look(self) -> None:
        entry = self._hass.config_entries.async_get_entry(self._entry_id)
        if entry is None:
            return
        try:
            from . import face

            verdict = await face.look(self._hass, entry)
        # Cancellation is not an Exception and goes through untouched.
        except Exception:  # noqa: BLE001
            _LOGGER.debug("VD1: the recogniser could not be asked", exc_info=True)
            return
        said = {
            "entry_id": self._entry_id,
            **{field: getattr(verdict, field) for field in SAID},
        }
        # This integration's own entities, in process: they are handed the
        # whole run, including who it was.
        async_dispatcher_send(
            self._hass, f"{FACE_SIGNAL}_{self._entry_id}", said
        )
        # And the bus, which the recorder writes down whole. The same run
        # with the identity taken out of it: what happened, never who.
        self._hass.bus.async_fire(
            FACE_EVENT,
            {
                **said,
                "conditions": {
                    key: value
                    for key, value in (said.get("conditions") or {}).items()
                    if key not in FACE_PRIVATE
                },
            },
        )

    def _skipped(self, settings: dict[str, Any]) -> bool:
        """Whether the exception the user chose is true right now.

        An exception half chosen -- an entity, no state yet -- excepts
        nothing: no state equals None, so the comparison below says no and
        needs no guard of its own above it.
        """
        entity = settings["skip_entity"]
        if not entity:
            return False
        state = self._hass.states.get(entity)
        return state is not None and state.state == settings["skip_when"]

    async def _record(self) -> None:
        # Read again, here, where the clip actually begins. Both handlers are
        # callbacks and the bus runs them one after the other without
        # yielding, so two entities written in the same breath -- a motion
        # sensor and a door contact in one Zigbee report, one automation
        # setting both -- are both seen before this task has started. Cutting
        # then is worse than doing nothing: the recorder has no clip to stop
        # yet, says so, and this one goes on to run its full length.
        if self._skipped(self._store.settings(self._entry_id)):
            _LOGGER.debug("VD1: the exception came true before the clip began")
            return
        try:
            await self._recorder.async_record()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            # The recorder already counts the miss and says why; a trigger
            # that let the exception escape would only lose the task.
            _LOGGER.debug("VD1: the triggered recording did not run: %s", exc)

    async def _cut(self, settings: dict[str, Any]) -> None:
        # "A recording this trigger asked for has not come back yet" -- which
        # is not quite "a clip this trigger started". ``async_record`` joins
        # a clip already running rather than opening a second session, so a
        # three-hundred-second clip somebody started by hand is what serves
        # the trigger's ask, and cutting is cutting that one. It is the same
        # single recording either way: the peephole has one pipeline and one
        # clip at a time. Stopping whoever is filming the person now at the
        # door is what the exception was bought for, and it would be a
        # stranger rule that said "unless you pressed record yourself".
        if not any(not clip.done() for clip in self._clips):
            return
        if settings["continuous"]:
            # Continuous recording owns the pipeline, and the only stop the
            # recorder offers ends the loop for good. Nobody asking for "do
            # not record while someone is there" asked for that.
            _LOGGER.debug("VD1: recording continuously, so the skip does not cut")
            return
        await self._recorder.async_stop()

    @callback
    def _on_recheck(self, _now) -> None:
        settings = self._store.settings(self._entry_id)
        enabled = bool(settings["enabled"])
        hold = enabled and bool(settings["hold_ready"])
        if hold != (self._warm is not None):
            # The usual tick finds nothing changed, and wakes nothing.
            self._hass.async_create_task(self.async_hold_ready(hold))
        looping = enabled and bool(settings["continuous"])
        if looping or self._looping:
            # Asked again on every tick while it is wanted, not only where
            # the setting moves. The ``stop_record`` action ends what is
            # recording now, and with it the loop; a switch left on while
            # nothing records is a switch that lies, which is the whole
            # complaint this wiring answers. The setting is the standing
            # instruction, so the action trims the file in hand and the next
            # segment opens within a tick. Asking again costs one ``if``
            # inside the recorder.
            self._hass.async_create_task(self.async_continuous(looping))

    # -- recording without waiting to be triggered -----------------------------

    async def async_continuous(self, on: bool) -> None:
        """Run the segment loop, or stop it. Idempotent, both ways.

        The recorder's own pair already is: a start finds the loop running
        and does nothing, a stop finds none and returns at once. So there is
        nothing to hold here but a note of what was last asked, and that note
        only decides whether the tick has to speak at all.

        **No hold of its own is counted, and that is deliberate.** Every
        segment is a clip, and a clip pays its own battery bill from inside
        ``recorder._write``; the recorder's counter settles at every change,
        so a ``hold_ready`` over the top of this is not charged twice either.
        What is left out is the second or two between one segment closing and
        the next opening -- under half a percent of an hour, and left out in
        the direction that reads a shade *dear*, which is the safe way to be
        wrong on a screen about battery. A pair wrapped around a loop that
        has no end would buy back that fraction at the price of the one
        failure the counter cannot defend against: a beginning whose end goes
        missing, which banks hours nobody recorded and reads *cheap*.
        """
        self._looping = on
        if on:
            await self._recorder.async_start_continuous()
        else:
            await self._recorder.async_stop_continuous()

    # -- holding the peephole ready --------------------------------------------

    async def async_hold_ready(self, on: bool) -> None:
        """Keep the pipeline warm, or let go of it. Idempotent.

        Warm means two things at once. The pipeline's own warm-up is asked
        for first, because Home Assistant's stream worker gives the source
        thirty seconds and a cold peephole eats twelve of them. Then a real
        Home Assistant ``Stream`` is opened on the same address with an HLS
        output: a stream that is being read is a viewer, and a viewer is what
        actually defers the sleep -- the renewed warm-up is only there to
        cover the moments the worker spends reconnecting.

        The HLS output is also the only place the pre-roll comes from:
        ``Stream.async_record``'s lookback block runs *only* if an HLS output
        already exists on that same ``Stream`` object, and a stream opened for
        the occasion has none. ``recorder.py`` asks ``warm_stream`` below for
        this one and records on it, so a clip triggered while the hold is on
        starts a few seconds before its trigger.
        """
        async with self._holding:
            if on == (self._warm is not None):
                return
            if on:
                await self._start_hold()
            else:
                await self._stop_hold()

    async def _start_hold(self) -> None:
        await self._prewarm()
        url = self._source_url()
        if url is None:
            return
        try:
            stream = self._open_stream(url)
        except Exception as exc:  # noqa: BLE001
            # Nothing was made, so nothing is owed: no hold counted, no
            # stream to let go of.
            self._complain(url, exc)
            return
        # Owned before anything is awaited. A `Stream` made and then dropped
        # reads the peephole for as long as the process lives and nobody can
        # stop it, and the one thing that always arrives mid-await is a
        # cancel -- which is a BaseException, so no `except Exception` below
        # would ever see it. Counting goes in the same breath, and comes
        # back in the `finally`: a beginning whose end is lost leaves the
        # recorder's count above zero for ever, and the stretch it opened
        # then runs until some later hold closes it, banking hours nobody
        # was recording. That reads *cheap*, the one direction this figure
        # may not fail in.
        self._recorder.hold_began()
        self._warm = stream
        self._hass.data.setdefault(WARM_DATA, {})[self._entry_id] = stream
        held = False
        try:
            stream.add_provider(HLS_PROVIDER)
            await stream.start()
            self._renew = async_track_time_interval(
                self._hass, self._on_renew, HOLD_RENEW
            )
            held = True
        except Exception as exc:  # noqa: BLE001
            # Without the buffer the hold is poorer, not broken: the warm-up
            # above still keeps the peephole up.
            self._complain(url, exc)
        finally:
            if not held:
                # Shielded, because this is the very path a cancel takes,
                # and a second one is free to land while the teardown is
                # mid-await. Cut in half there, it has already let go of
                # ``_warm`` and the shelf and already counted the hold
                # ended, while the stream reads on with its worker alive --
                # a leaked hold the books say is not there, and *cheap*
                # again.
                #
                # Home Assistant's task, not a bare one: ``shield`` hands
                # ``ensure_future`` the coroutine and keeps no reference,
                # and the loop holds tasks weakly, so a pending teardown
                # nobody awaits may simply be collected. This way the
                # instance holds it, an unload waits for it, an exception
                # out of it is retrieved rather than surfacing at
                # collection -- and because the task starts eagerly, the
                # synchronous head of ``_stop_hold`` is already done before
                # any further cancel can arrive.
                await asyncio.shield(
                    self._hass.async_create_task(self._stop_hold())
                )

    def _complain(self, url: str, exc: BaseException) -> None:
        """Say the hold could not be taken, with no token in the line.

        Both addresses are struck out, as ``recorder._miss`` does, not only
        the one in use: ``stream_url`` is a strict prefix of
        ``assistant_url``, so under the ``copy`` codec an exception quoting
        the bare base would otherwise reach the log whole. Longest first, or
        the prefix would eat the head of the longer one and leave its tail.
        """
        reason = str(exc) or type(exc).__name__
        runtime = self._hass.data.get(DOMAIN, {}).get(self._entry_id)
        addresses = {url}
        if runtime is not None:
            addresses.add(getattr(runtime, "stream_url", None))
            addresses.add(getattr(runtime, "assistant_url", None))
        for address in sorted((a for a in addresses if a), key=len, reverse=True):
            reason = reason.replace(address, "<stream>")
        _LOGGER.warning("VD1: could not hold a stream ready: %s", reason)

    async def _stop_hold(self) -> None:
        if self._renew is not None:
            self._renew()
            self._renew = None
        stream, self._warm = self._warm, None
        # Taken out of sight before it is let go of: a recording that found
        # it a moment later would record on a stream being torn down.
        self._hass.data.get(WARM_DATA, {}).pop(self._entry_id, None)
        if stream is None:
            return
        try:
            with contextlib.suppress(Exception):
                await self._let_go(stream)
            self._forget(stream)
        finally:
            # In a finally, as the recorder's docstring asks: an end that
            # went missing is the one failure its counter cannot defend
            # against.
            self._recorder.hold_ended()

    async def _let_go(self, stream) -> None:
        """Give up the buffer without disturbing a clip that may be writing.

        Never ``Stream.stop()``. It empties ``_outputs`` in one go and calls
        ``cleanup()`` on none of them, so a clip's recorder output dropped
        that way waits in ``await recv()`` for ever -- only a segment or
        ``cleanup()`` wakes it, the first impossible once detached, and the
        idle timer that would have removed it is guarded by ``fmt in
        self._outputs``, by then empty. The clip never returns, its
        ``finally`` never runs, ``hold_ended`` is never called, the page says
        "recording" for ever and a ``.mp4.tmp`` is left on the disk.

        ``remove_provider`` takes this one output: it calls ``cleanup()``,
        drops it, and stops the stream only once nothing is left. A clip
        still writing keeps the stream alive and finishes normally.

        Clearing ``preload_stream`` first is what lets the worker thread
        actually quit, and it is not optional. ``Stream.stop()`` skips
        ``_stop()`` while that flag is set -- measured on the real classes:
        with it set, the thread is still alive after ``stop()`` *and* after
        ``remove_provider()`` emptied the outputs. The peephole would have
        gone on being read, and held awake, for ever.
        """
        stream.dynamic_stream_settings.preload_stream = False
        hls = stream.outputs().get(HLS_PROVIDER)
        if hls is not None:
            await stream.remove_provider(hls)
        elif not stream.outputs():
            # Ours had already gone some other way and nothing else is
            # writing, so nobody has told the worker to quit. With a clip
            # still writing there is nothing to do here: its own idle timer
            # removes it, which empties the outputs and stops the stream.
            await stream.stop()

    @callback
    def _on_renew(self, _now) -> None:
        self._hass.async_create_task(self._prewarm())

    async def _prewarm(self) -> None:
        runtime = self._hass.data.get(DOMAIN, {}).get(self._entry_id)
        if runtime is None:
            return
        try:
            # timeout=0: the ask is launched and not waited on. A renewal
            # that blocked for the length of a cold start would be a renewal
            # the next one queues up behind.
            await runtime.stream.async_prewarm(timeout=0, grace=PREWARM_GRACE)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1: could not renew the hold: %s", exc)

    def _source_url(self) -> str | None:
        """Exactly what a clip will read, or None.

        The warm stream has to read the same address as the recording, or the
        segments it buffers would be prepended to a file in another codec.
        That choice belongs to the recorder, which says so on its own
        ``source_url``.
        """
        try:
            return self._recorder.source_url()
        except Exception as exc:  # noqa: BLE001
            _LOGGER.debug("VD1: no address to hold ready: %s", exc)
            return None

    def _open_stream(self, url: str):
        from homeassistant.components.camera.prefs import DynamicStreamSettings
        from homeassistant.components.stream import create_stream

        # preload_stream: without it the output's idle timer removes the HLS
        # provider after thirty seconds of nobody reading it, and the buffer
        # a pre-roll comes from goes with it.
        return create_stream(
            self._hass,
            url,
            {},
            DynamicStreamSettings(preload_stream=True),
            stream_label=DOMAIN,
        )

    def _forget(self, stream) -> None:
        from homeassistant.components.stream.const import (
            ATTR_STREAMS,
            DOMAIN as STREAM_DOMAIN,
        )

        streams = self._hass.data.get(STREAM_DOMAIN, {}).get(ATTR_STREAMS)
        if streams is not None and stream in streams:
            streams.remove(stream)

    # -- unload -----------------------------------------------------------------

    async def async_release(self) -> None:
        """Let go of everything that keeps the peephole awake.

        Through ``async_hold_ready`` rather than straight to the teardown, so
        a hold still starting is waited for and then let go of, instead of
        being started again behind the unload's back.

        The loop goes first: it is the thing that would otherwise open the
        next segment on a pipeline the line below has just let go of.
        """
        await self.async_continuous(False)
        await self.async_hold_ready(False)
        # A run in hand is let go of rather than waited out: it is the
        # better part of a minute, and an unload that sat through one
        # would look like Home Assistant hanging. `face.async_release`,
        # which runs beside this, closes what the run was using.
        if self._looking is not None:
            self._looking.cancel()
            self._looking = None


def warm_stream(hass: HomeAssistant, entry_id: str):
    """The Home Assistant ``Stream`` held ready for this entry, or None.

    This is what a recording records on to begin a few seconds before its
    trigger: the buffer belongs to the ``Stream`` object, not to the address,
    so a stream opened for the occasion can never have one. On this device
    those seconds are the ones worth having -- movement reaches Home
    Assistant through the Imou cloud, so the word always arrives late.

    A stream is offered only once its HLS output really holds a segment,
    which is the same thing as saying only once it has a pre-roll to give.
    ``Stream.async_record`` waits on ``await hls.recv()``, and ``recv`` waits
    for the *next* segment however full the buffer already is -- so a clip
    handed a stream that has produced nothing blocks there with no timeout,
    `_write`'s ``finally`` never runs, ``hold_ended`` is lost, the page says
    "recording" for ever and every later ask joins the stuck task.

    ``Stream.available`` cannot stand in for this. It starts out True and
    ``_set_state(True)`` runs at the top of every worker attempt, before
    ``stream_worker`` is even called, so a stream that has opened nothing
    reports itself available throughout the thirty seconds ``av.open`` is
    given and again at every backoff retry.

    The entry is left in place rather than dropped: the worker retries on
    its own, this is read afresh at the start of every clip, and the buffer
    comes back by itself.
    """
    stream = hass.data.get(WARM_DATA, {}).get(entry_id)
    if stream is None:
        return None
    hls = stream.outputs().get(HLS_PROVIDER)
    if hls is None or hls.last_segment is None:
        return None
    return stream


def _reached(old, new, wanted) -> bool:
    """Whether this change *arrived* at ``wanted``, rather than sat in it.

    An entity that writes its state again without changing it -- a sensor
    republishing, an attribute moving -- has not reached anything, and a clip
    per republication is how a wake-up quota is spent in a minute.

    ``new`` is None when the entity is removed, which is a change like any
    other as far as the bus is concerned. An unset ``wanted`` needs no test of
    its own: no state ever equals None, so the comparison below says no.
    """
    if new is None:
        return False
    if new.state != wanted:
        return False
    return old is None or old.state != wanted


# -- arrival -------------------------------------------------------------------


async def async_announce(hass: HomeAssistant) -> bool:
    """Say once that the page exists and that nothing is recorded yet.

    Returns whether the notice was shown. Once per instance: a second
    peephole, and every restart after the first, say nothing. A notice the
    user dismissed and that comes back next restart is not a welcome, it is
    a nag -- and this one has nothing new to say the second time.

    The mark is written *before* the notice is shown, and a write that fails
    cancels it. Said first and remembered afterwards, a store that cannot be
    written -- a read-only ``.storage``, a full disk -- would bring the same
    notice back at every restart for ever. Not saying it costs a hint about
    a page that is in the sidebar anyway, and the next restart tries again.
    """
    store: Store[dict[str, Any]] = Store(
        hass, ARRIVAL_STORE_VERSION, ARRIVAL_STORE_KEY
    )
    try:
        if (await store.async_load() or {}).get("announced"):
            return False
        await store.async_save({"announced": True})
    except Exception as exc:  # noqa: BLE001
        # A mark that cannot be kept is not worth a failed setup either.
        _LOGGER.debug("VD1: could not note the arrival: %s", exc)
        return False
    persistent_notification.async_create(
        hass, ARRIVAL_MESSAGE, ARRIVAL_TITLE, ARRIVAL_ID
    )
    return True
