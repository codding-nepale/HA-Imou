"""Constants for the Imou VD1 (local) integration."""

from __future__ import annotations

from dataclasses import dataclass, field

DOMAIN = "imou_vd1_local"

# Config entry
CONF_APP_ID = "app_id"
CONF_APP_SECRET = "app_secret"
CONF_DEVICE_ID = "device_id"
CONF_HOST = "host"
CONF_PASSWORD = "password"

# Options
CONF_COOLDOWN = "cooldown_seconds"
CONF_MAX_WAKES_PER_HOUR = "max_wakes_per_hour"
CONF_VIDEO_CODEC = "video_codec"
CONF_RESOLUTION = "resolution"
CONF_TURN_KEY_ID = "turn_key_id"
CONF_TURN_API_TOKEN = "turn_api_token"
DEFAULT_COOLDOWN = 10
DEFAULT_MAX_WAKES_PER_HOUR = 15
# "h264" = transcode (works everywhere: HomeKit, Alexa, all browsers).
# "copy" = raw H.265, zero CPU, but needs an HEVC-capable decoder.
CODEC_H264 = "h264"
CODEC_COPY = "copy"
DEFAULT_VIDEO_CODEC = CODEC_H264
# Output resolution of the H.264 transcode. By default, no reduction at all.
# Measured on two cores from a real capture: 3.2x real time at full
# resolution against 3.4x at 1080p -- the cost is the SAME, because the
# bottleneck is decoding the 2880x1620 HEVC, and doing without the resize
# pays for the bigger encode. Voice assistants, which insist on a standard
# resolution, have their own entity in 720p: so this option is only there to
# spare a player or a network that is particularly limited.
RESOLUTIONS = {
    "full": None,
    "1080p": "1920:1080",
    "720p": "1280:720",
}
DEFAULT_RESOLUTION = "full"

# Cloud
CLOUD_HOST_DEFAULT = "openapi.easy4ip.com"
CLOUD_HOSTS = {
    "Imou Life (default)": "openapi.easy4ip.com",
    "Europe (Frankfurt)": "openapi-fk.easy4ip.com",
    "Singapore": "openapi-sg.easy4ip.com",
    "North America (Oregon)": "openapi-or.easy4ip.com",
    "China": "openapi.lechange.cn",
}
# Those labels were French until the project was translated, and a config
# entry stores the label itself rather than the host behind it. Without the
# table below, an entry written before the translation would match no key,
# and the lookup would quietly fall back to the default server -- moving an
# installation onto another cloud region without a word, to be discovered
# through failures that look like something else entirely.
RENAMED_CLOUD_HOSTS = {
    "Imou Life (défaut)": "Imou Life (default)",
    "Europe (Francfort)": "Europe (Frankfurt)",
    "Singapour": "Singapore",
    "Amérique du Nord (Oregon)": "North America (Oregon)",
    "Chine": "China",
}


def cloud_region(stored: str | None) -> str:
    """The region a config entry means, whichever spelling it was saved in.

    An unknown label still falls back to the first, as the lookup did
    before; but a label this integration once wrote itself is translated
    rather than thrown away.
    """
    first = next(iter(CLOUD_HOSTS))
    if not stored:
        return first
    renamed = RENAMED_CLOUD_HOSTS.get(stored, stored)
    return renamed if renamed in CLOUD_HOSTS else first

# Cloud endpoints (called through async_request_api)
API_DEVICES = "/openapi/v2/device.detail.page"
API_WAKE = "/openapi/wakeUpDevice"
API_PROPERTY_SET = "/openapi/v2/device.property.set"
API_MESSAGE_CALLBACK_SET = "/openapi/setMessageCallback"

# Device status
STATUS_ONLINE = "online"
STATUS_SLEEP = "sleep"
STATUS_OFFLINE = "offline"

# The VD1 on the local network (measured 2026-11-28)
VIDEO_PORT = 8086
LOCAL_USER = "admin"
# A setting that must be turned off without fail: with TLS on, 8086 refuses
# the plaintext stream.
PROP_TLS = "network.service.tls"

# How the peephole spends its battery. Read and written like any other
# property, but it decides whether the device watches the door at all:
# left in a saving mode it sleeps, analyses nothing and reports nothing,
# and no amount of work on this side can make it detect anything.
API_PROPERTY_GET = "/openapi/v2/device.property.get"
API_CAPABILITY_LIST = "/openapi/v2/device.capability.list"
PROP_POWER_MODE = "power.mode.mode"
# From Imou's own table. Only the one we set is named here: the rest are
# the device's business, and this integration puts back whatever it found
# rather than choosing one of them on the owner's behalf.
POWER_MODE_AOV = 10
# The nine Imou's table documents, used only where a device names no
# constraint of its own. A VD1 names one, and it holds a single value: the
# peephole can be told to start watching and never to stop. Whatever the
# catalogue says, the device's own answer wins.
POWER_MODES_KNOWN = frozenset({0, 2, 3, 5, 6, 7, 8, 10, 14})
# What each number means, for saying out loud where the peephole landed.
# A mode changed and not named is a number in a log; this is the whole
# published table, including the four that only ever come back as the
# result of switching supply.
POWER_MODE_NAMES = {
    0: "auto",
    2: "ultra power saving",
    3: "normal",
    5: "high performance",
    6: "custom",
    7: "standard",
    8: "continuous recording",
    9: "vlog recording",
    10: "always-on video",
    11: "event recording",
    12: "smart schedule",
    13: "manual snapshot recording",
    14: "always-on power",
}

# Leaving always-on video is not a property write at all.
#
# `power.mode.mode` is a setting, and a VD1 accepts exactly one value in
# it -- always-on video -- so there is no mode to write. What the power
# domain offers instead is an *action*: `power.mode.switch`, "supply
# state switch", invoked rather than set. It tells the device which
# supply it is living on, and the device answers with the mode it landed
# in. That is why the setting looked immovable: while the peephole
# believes it is on an adapter, always-on video is the only legal mode
# it has. Tell it that it is on its battery and the choice reopens.
API_SERVICE_INVOKE = "/openapi/v2/device.service.invoke"
SERVICE_POWER_SUPPLY = "power.mode.switch"
SUPPLY_ON_BATTERY = 0
SUPPLY_ON_ADAPTER = 1
# How wide a declared range may be before it is spelled out value by
# value. The bounds arrive from the cloud, and a whole 32-bit span is a
# legal thing for it to name: writing that one out would spend the
# machine's memory at setup, on a number this side chose to believe.
# Nothing in the power domain has more than a handful of settings.
MAX_SPELLED_SPAN = 256
# How long a name coming from the cloud may be before the report keeps
# only its beginning. The capability report is written to be pasted into
# a bug thread, and a free-form field somebody else fills in should not
# be copied out whole and unread.
MAX_LABEL = 80
# How sure the recogniser must be, as a percentage, before it says a name
# outright, and how sure before it is worth asking a human. Between the two
# lies the band where a face is plausible and not certain.
#
# **These were 75 and 55, and they named nobody.** They were written down
# before anything had been weighed -- this comment used to say as much --
# and they are on the wrong scale for the model underneath. SFace reports a
# cosine, and its authors put the line between one person and another at
# 0.363; `portrait.py` has used that number all along. Measured at one real
# door on 27 December 2026, over 70 comparisons of one resident against
# their own enrolled photograph and 30 of somebody else against it: the
# resident scored 0.432 to 0.718, and nobody else ever passed 0.103. At a
# bar of 0.75 they were named on none of the 70. At 0.50, on 90 of every 100, and no stranger
# on any.
#
# So: the lower bar sits at the model's own line, because below it SFace
# makes no claim and neither may this. The upper sits above it with a
# margin, since naming a stranger is the worse of the two mistakes and
# failing to name a resident costs only a name. Both are still provisional
# -- the page says so -- and `face/wizard.py` now measures them at the door
# that will use them, which is the only way they stop being guesses.
DEFAULT_FACE_CERTAIN = 45
DEFAULT_FACE_DOUBT = 36
PROP_POWER_VLOG = "power.mode.vlog"
PROP_POWER_AUTOSAVE = "power.mode.autoSave"
PROP_POWER_THRESHOLD = "power.mode.saveThreshold"
POWER_LEVERS = (
    PROP_POWER_MODE,
    PROP_POWER_VLOG,
    PROP_POWER_AUTOSAVE,
    PROP_POWER_THRESHOLD,
)
# The last way out, for a peephole that will not be told its mode.
#
# A VD1 accepts one value in `power.mode.mode` and offers no action in
# the power domain, so it cannot be ordered into another mode. What it
# does do is change mode by itself: `autoSave` says it may fall back
# into saving, and `saveThreshold` is the battery level at which it
# does. Setting `autoSave` alone did nothing, and the reason is plain
# once the numbers are side by side -- the threshold sat below the
# battery, so the condition it waits for was never met.
#
# Put the threshold above the charge and the condition is met now. The
# device decides, as it always did; this only tells it the truth about
# when. Both settings are read and written down before they are moved,
# and put back when always-on video is turned on again.
PERSUADE_WITH = (PROP_POWER_THRESHOLD, PROP_POWER_AUTOSAVE)
AUTOSAVE_ON = 1
# These two are still read, because what a device declares is worth
# saying when it refuses. They are no longer *written* to get out of
# always-on video: `autoSave` only tells the peephole it may drop back
# into a saving mode one day, which left it watching exactly as before.
# Asking the device to save power is not the same as changing its mode,
# and only the second was ever the point.
# Where the mode last read is left for anything else that needs to know,
# and the word sent when it moves. The motion sensor is the one that cares:
# outside always-on video the peephole detects nothing at all, so a sensor
# sitting there at "Clear" would be stating something nobody measured.
POWER_MODE_DATA = f"{DOMAIN}_power_mode"
SIGNAL_POWER_MODE = f"{DOMAIN}_power_mode_changed"
# And the word sent when the *device* says its supply changed, which is a
# different thing: the mode we hold has not moved, it has stopped being
# true. The always-on-video switch is read once when it is added and after
# its own writes, so a peephole taken off the door to charge -- which
# reboots it -- left that switch stating yesterday's mode with nothing to
# correct it. This is the moment to go and ask.
SIGNAL_SUPPLY_CHANGED = f"{DOMAIN}_supply_changed"

# --- the gate --------------------------------------------------------------
# How many starts in a row have to come to nothing before the peephole is
# left alone. One is ordinary: it closes its session at sixty seconds and
# turns connections away for minutes afterwards, so a single empty run is a
# thing that happens to a healthy peephole. Two in a row is the device.
GATE_FAILURES = 2
# How long it is then left alone. Long enough to end the storm -- Home
# Assistant's stream worker backs off ten seconds and then twenty, and keeps
# coming -- and short enough that somebody standing at the door who has just
# put the peephole back gets a picture rather than a policy.
GATE_SHUT_FOR = 60.0
# Said on the camera itself, so the reason is where the picture would be.
ATTR_BLOCKED = "not_watching_because"

# How often the cloud is polled (frugal: see the quota budget in the design)
CLOUD_POLL_MINUTES = 30

# How long waking up takes, measured, and what the loading screen has to
# cover. Really 6 to 10 s. Twenty leaves room to spare without being able,
# on its own, to exhaust the player's budget.
WAKE_TIMEOUT = 20
# Opening the local stream once the port is there: two TCP connections and
# a Digest, with retries.
CONNECT_TIMEOUT = 12
# Past this, nobody is waiting any more. Home Assistant's worker gives up on
# a silence at 30 s (stream.const.SOURCE_TIMEOUT), logging an opaque
# "Immediate exit requested" and then retrying for ever. Better to hand back
# before it does, with a 503 that can be read.
# Twenty-eight rather than twenty-five: the worker gives up at 30 s, and a
# 503 returned three seconds ahead of it still leaves the message legible
# while recovering the seconds the peephole was still silent for. Giving up
# is expensive: the worker then backs off 10 s, and then 20 s.
FIRST_CHUNK_BUDGET = 28.0
# The peephole sends 10 pictures a second without a break. Ten seconds with
# not one byte out is not a lull: the source has gone quiet, and the
# pipeline should be torn down rather than freeze the picture.
STALL_TIMEOUT = 10.0
# And the same mercy for a run that never produced a picture at all.
#
# Measured on the owner's installation on 25 December: thirty-three live-view
# connections in one minute, every one of them giving up at twenty-eight
# seconds in the same phase at the same percentage, no failure logged, and
# the peephole unreachable for eleven hours until the config entry was
# reloaded by hand. The pipeline was up -- ffmpeg spawned, `_ffmpeg` set --
# and the pump was stuck opening a session, so no picture ever reached the
# fan-out. `_watch_stall` policed only runs that had already streamed, so
# nothing tore that one down, and every later viewer attached to it and
# waited out its own budget against a corpse. For eleven hours.
#
# So a run that has never produced a byte gets a budget of its own. Twenty
# seconds is above anything legitimate once ffmpeg exists -- the local
# connection is bounded at twelve (CONNECT_TIMEOUT), the keyframe gate at six
# (KEYFRAME_WAIT_MAX) -- and below the twenty-eight a viewer waits, so the
# viewer is told what happened instead of timing out on silence.
STARTUP_BUDGET = 20.0
# What the cloud half of a cold start may take while the pipeline lock is
# held. Each call inside it is bounded at thirty seconds by pyimouapi, and
# there can be three of them: left alone, one viewer's slow afternoon with
# the cloud shuts every other viewer out for a minute and a half. Fifteen
# seconds is past any healthy round trip and still inside the viewer's
# budget. Overrunning it is not fatal -- the TLS setting goes back on the
# to-do list and the stream is tried anyway.
CLOUD_STEP_TIMEOUT = 15.0
# When the peephole hangs up of its own accord, it turns connections away
# for a while before it opens again. We keep trying across that spell
# rather than tear the live view down: the viewer sees a frozen picture
# for a few seconds instead of a dead stream.
RECONNECT_BUDGET = 90.0
# Pause between two attempts to get back in.
RECONNECT_PAUSE = 2.0
# The peephole emits a keyframe every ~4 s. Past this wait, better to feed
# ffmpeg what we have than throw it all away: it recovers on its own from
# an entry in the middle of a group of pictures, noisily but surely,
# whereas a gate that never opens freezes the live view.
KEYFRAME_WAIT_MAX = 6.0
# After getting back in, ffmpeg has to find a keyframe again before it will
# emit anything: give it the time rather than kill it in the middle of its
# work, while keeping a bound for the case where it never comes back.
RECONNECT_GRACE = 25.0
# The peephole closes its session at 60 s exactly, twice the KeepLive-Time
# it announces, and then turns connections away for minutes. Rather than
# suffer the cut, the next session is opened before this one falls and the
# feed switches to it: ffmpeg is never left unfed, so the picture never
# stops either.
SESSION_RENEW = 45.0
# The peephole emits a keyframe every ~3.9 s. Switching to a fresh session
# at an arbitrary point in the stream leaves the decoder nothing it can use
# until the next one: that is the four-to-five-second freeze seen at every
# handover. So the new session is left to run up to its keyframe while the
# old one keeps feeding.
PRIME_TIMEOUT = 10.0
# If the relieving session showed no keyframe, it is dropped and another
# asked for soon: a few seconds remain before the cut, and switching
# without a keyframe hands back the very freeze this was meant to remove.
RENEW_RETRY = 4.0

# --- Cold-start budget -----------------------------------------------------
# Home Assistant's worker gives av.open() 30 s in total
# (stream.const.SOURCE_TIMEOUT), and go2rtc is stricter still. The cold start
# (cloud wake-up + local Digest connection + ffmpeg's input probe) eats most
# of that budget: the consumer gives up before the first byte, with
# "Immediate exit requested". Hence the warm-up.
PREWARM_TIMEOUT = 45.0  # longest stream_source() waits before handing the URL
PREWARM_GRACE = 30.0  # how long the stream stays hot afterwards
# A voice assistant, for its part, does not wait at all. Measured on the real
# installation: answering InitializeCameraStreams took 3.1 s, every bit of it
# spent waiting on the warm-up, and the Echo Show never went for the stream
# afterwards. So nothing blocks any more: the warm-up starts, the URL goes
# out at once, and the stream comes up while the assistant connects to it --
# the HLS player, for its part, has 30 s.
PREWARM_ASSISTANT_TIMEOUT = 0.0
# Measured on 20/12 across three starts: twelve and a half seconds between
# the click and the first picture, of which 5.6 s of radio wake-up and 4.2 s
# waiting on the keyframe the peephole emits every four seconds. Ten of those
# twelve seconds are hardware, and no setting takes them away: the only way
# to make a click instant is for the peephole to be up already when it
# arrives. Hence preparing -- it brings the whole chain up in advance and
# holds it ready for the time below, then lets go. With no viewer the
# peephole goes back to sleep by itself, and nothing is left on by mistake.
PREPARE_GRACE = 30.0
# The action carried by the camera itself, and the flag that tells the
# interface that lingering over it is worth something. See
# frontend/prepare.js.
SERVICE_PREPARE = "prepare"
ATTR_PREPARES = "prepares_the_live_view"
# And the wait, told as it goes: a picture downloads once and then sits
# still, whereas these three travel down the connection already open.
ATTR_WARMING = "warming_up"
ATTR_PERCENT = "warm_up_percent"
ATTR_PHASE = "warm_up_phase"
# How long stream_source() may keep the interface waiting. Home Assistant
# gives that call 10 s -- CAMERA_STREAM_SOURCE_TIMEOUT, applied in
# camera/entity.py around "await self.stream_source()" -- and past that the
# websocket command fails on "Timeout getting stream source". Measured on
# 11/12: the warm-up, bounded at 45 s, overran every single time; the
# interface retried, and the 30 to 40 s seen were a run of failures, not a
# slow load. Two seconds are enough to hand back instantly when the peephole
# is awake already; the rest of the wait belongs to Home Assistant's worker,
# which has 30 s of its own (stream.const.SOURCE_TIMEOUT) while the view
# holds the connection until the first byte.
#
# Eight seconds, and not two: the two budgets add up, since the warm-up
# starts with this very call and the worker's clock only starts afterwards.
# At two seconds the total tolerance fell back to 30 s -- and the 11/12
# measurement showed the peephole staying silent 19 s after accepting the
# PLAY, the video arriving 2 s after the view had given up, which set off a
# retry at 10 s and then 20 s and took the wait to 51 s. At eight, the
# tolerance reaches 36 s without ever coming near the 10 s ceiling.
PREWARM_VIEW_TIMEOUT = 8.0
# Probe of the local port. A sleeping peephole does not refuse the
# connection, it does not answer at all: so the whole delay is paid, on every
# cold start. And on a local network a connection that succeeds takes a few
# milliseconds. A probe that is too short cannot spend a wake-up by mistake:
# what allows one is the status the cloud returns, not this probe.
PORT_PROBE_TIMEOUT = 0.6
# The polling step during the wake-up. With the old 2 s probe followed by a
# 0.5 s pause, the port's opening could go unnoticed for as long as 2.5 s
# after it had happened.
PORT_POLL_INTERVAL = 0.3

# Bounds on ffmpeg's input probe. Measured on a real capture from the
# peephole (2880x1620, HEVC, 10 pictures a second): 6.6 s -> 1.9 s before
# the first byte. Tighter values start before the keyframe and spoil the
# first frames ("Could not find ref with POC 0").
PROBE_ANALYZEDURATION = "1000000"  # microseconds
PROBE_SIZE = "500000"  # bytes

# --- TURN relay (Cloudflare Realtime) ---------------------------------------
# The Echo Show no longer goes for the HLS: measured over many sessions, it
# asks for a playlist, is given a valid one -- a probe run from Amazon's own
# network in Dublin read the playlist AND a 180 kB MPEG-TS segment through
# Cloudflare -- and never downloads it. The live view goes through
# Alexa.RTCSessionController, so through WebRTC. And WebRTC media is
# DTLS-SRTP to an IP and a port: it does not cross the HTTP tunnel, and when
# the Echo is on another subnet the local candidates cannot be reached. What
# is needed is a relay both ends can get to.
TURN_CREDENTIAL_URL = (
    "https://rtc.live.cloudflare.com/v1/turn/keys/{key}"
    "/credentials/generate-ice-servers"
)
# Cloudflare hands out short-lived credentials only: the key itself lasts.
# A day of validity goes far beyond the longest viewing.
TURN_TTL = 86400
# Renew two hours before expiry: it takes two failures in a row to end up
# with no relay at all.
TURN_RENEW_BEFORE = 7200
TURN_RETRY = 300
TURN_TIMEOUT = 15


# --- Capability names -------------------------------------------------------
# Imou announces its capabilities as raw keys -- "headerDetect", rendered
# "Header Detect", which says nothing to anyone and says it wrongly besides:
# at Imou that is head detection, not motion. The keys below are the ones
# whose meaning is known; they are translated into the fifteen languages and
# Home Assistant picks by the user's own. Any other key keeps the old
# fallback, readable for want of being right: the library creates the
# entities from what the device announces, so this list cannot be exhaustive.
NAMED_CAPABILITIES = frozenset(
    {
        "header_detect",
        "motion_detect",
        "close_camera",
        "white_light",
        "breathing_light",
        "wide_dynamic",
        "storage_used",
        "status",
    }
)

# Local recording: where the settings live -- outside the entry's options, so
# that writing one does not reload the integration -- and their defaults.
STORE_KEY = "imou_vd1_local_recording"
STORE_VERSION = 1
DEFAULT_CLIP_SECONDS = 30
DEFAULT_SEGMENT_SECONDS = 600
DEFAULT_KEEP_DAYS = 14
DEFAULT_KEEP_GIGABYTES = 5
RETRY_AFTER = 30.0
# The two recording actions, carried by the camera itself, and the event
# that says a clip could not be written: anyone who wants to be told hangs
# an automation off it.
SERVICE_RECORD = "record"
SERVICE_STOP_RECORD = "stop_record"
# Read-only, for the moment a control refuses and nobody can say why.
SERVICE_CAPABILITIES = "capabilities"
EVENT_RECORDING_FAILED = "imou_vd1_local_recording_failed"


# --- Vision models ----------------------------------------------------------
# The weights are not in the repository: ``vision/fetch.py`` downloads them on
# first use and refuses any file whose size or SHA-256 differs from what is
# written here.


@dataclass(frozen=True)
class BundleFile:
    """What one file of a bundle must be to be accepted."""

    sha256: str
    size: int


@dataclass(frozen=True)
class ModelSource:
    """Where a model's bundle is served from, and the files that make it up.

    ``files`` must all be there. Those in ``optional`` may be: a model need
    not publish one, but one that is present must match like any other.
    """

    url: str
    files: dict[str, BundleFile]
    optional: dict[str, BundleFile] = field(default_factory=dict)


# What the conversion tool wrote (tools/README.md): take these from its
# output, never type one in. A file with nothing recorded is never
# downloaded: a required one stops the fetch, an optional one is passed over.
# Every file below is published, under the tag named in _MODEL_WEIGHTS.
_UNRECORDED = BundleFile(sha256="", size=0)

_RECORDED: dict[str, dict[str, BundleFile]] = {
    # The detector.
    "yunet": {
        "graph.json": BundleFile(
            sha256="669a94bcff223049af2170458cb7abf56a52e915cc5227dcec35393d0d6831f4",
            size=27434,
        ),
        "weights.npz": BundleFile(
            sha256="4abb749761a59e75950221828c24bff660b9187c3149010e24347cbfbf12190b",
            size=244346,
        ),
        "model.onnx": BundleFile(
            sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
            size=232589,
        ),
    },
    # The identity model.
    "sface": {
        "graph.json": BundleFile(
            sha256="599bda5e3e78f814789f47c0a8f0f90a9189df62274def0738cffab72af6dbe7",
            size=16636,
        ),
        "weights.npz": BundleFile(
            sha256="42fd2171f68c7bca69a9c081b15e0088beffad4cc883b485d588fcfba9f92246",
            size=38563186,
        ),
        "model.onnx": BundleFile(
            sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
            size=38696353,
        ),
    },
    # The two that make up liveness.
    "liveness_v2": {
        "graph.json": BundleFile(
            sha256="dcbdac6b1c6becff8837f076ffe9f2db307b8c23ded73f0ae0548ecd46d65167",
            size=31250,
        ),
        "weights.npz": BundleFile(
            sha256="502899f3acbd97874d9d889d5fd058da862e27ea489716e7dc0defdd6bbd097b",
            size=1755048,
        ),
        "model.onnx": BundleFile(
            sha256="8c7c558b83e5f94e9729d9b72383d96ebf4eb28ff17cadfa05f4921c43103991",
            size=1743495,
        ),
    },
    "liveness_v1se": {
        "graph.json": BundleFile(
            sha256="3375c1a5f0f71af226318fb2e0402679b247c975c171f3068da5a35afcef3ab9",
            size=36551,
        ),
        "weights.npz": BundleFile(
            sha256="ebe1b79f99eb9c8d59c62d8ca1b6d0e95ea0ea94de7364f8daf01666263a60ae",
            size=1753072,
        ),
        "model.onnx": BundleFile(
            sha256="d83cdd6f4cee0ed77aa273180c2d84e934d88fce08342c09d2ae7edb5f587cc4",
            size=1742663,
        ),
    },
}

# The bundles are in this repository, under ``models/``, served as plain
# files. HACS installs ``custom_components/imou_vd1_local/`` and nothing else,
# so weights kept outside it are never offered to anybody as a version of the
# integration -- which a GitHub release of them would have risked.
#
# The reference is a **tag**, never a branch. A URL on ``main`` serves
# whatever ``main`` holds the day it is read, so the weights under an
# installation that already trusts them could change with nothing said.
# ``models-1`` is cut once, over the commit that added these files, and is
# never moved. Moving it would not go unnoticed -- every digest above would
# stop matching and every download would be refused by name -- but that is
# the safety net, not the plan: newly converted weights get a new tag here,
# new digests above, and the two are published together.
_MODEL_WEIGHTS = (
    "https://raw.githubusercontent.com/codding-nepale/HA-Imou/models-1/models"
)


def _model_source(name: str, recorded: dict[str, BundleFile]) -> ModelSource:
    """Where ``name`` is published, and what was recorded of each of its files.

    Nothing here may raise over a file that is missing from the record: this
    module is imported at startup, and the whole integration would go with it.
    """
    return ModelSource(
        f"{_MODEL_WEIGHTS}/{name}",
        {
            filename: recorded.get(filename, _UNRECORDED)
            for filename in ("graph.json", "weights.npz")
        },
        # What onnxruntime runs. Recorded for every installation, so that one
        # found on the disk is always checked; asked for only where
        # onnxruntime can be imported, which is fetch.py's to decide.
        {"model.onnx": recorded.get("model.onnx", _UNRECORDED)},
    )


MODELS: dict[str, ModelSource] = {
    name: _model_source(name, recorded) for name, recorded in _RECORDED.items()
}

# Longest one file may take. The largest here is the identity model's 38.7 MB,
# which this allows 64 kB/s to finish; a line slower than that would take an
# hour over the four bundles and is better refused than waited on. It only
# ends a transfer that is going nowhere.
MODEL_DOWNLOAD_TIMEOUT = 600
# raw.githubusercontent.com answered every file measured with a plain 200 and
# no redirect at all (25 Dec 2026, from one line, through Fastly). The
# headroom is for the day it does redirect, not for a hop known to be there.
MODEL_MAX_REDIRECTS = 5

# -- Face liveness: every bar, and the fact that nobody has measured them ----

# Where a set measured at this door would live, under Home Assistant's own
# config directory. There is no file there until somebody records one, and
# that is the ordinary state of this feature rather than a fault.
FACE_BARS_FILE = "imou_vd1_local_face_bars.json"

# The provisional set. **Not a calibration**: every number here is read off
# a measurement this repository made with its own fixtures or its own night
# frames, and a fixture's blood is five to thirty times louder than a face
# at a doorstep gives. They are written here, apart from the module that
# weighs them, precisely so that the module decides nothing and so that the
# place declaring them provisional is the place holding them.
#
# `Thresholds.load` marks a set built from these `measured=False`, and the
# verdict carries that word through to the panel.
PROVISIONAL_FACE_BARS: dict[str, float | int] = {
    # The light. `conditions` measured the gap on the owner's own frames:
    # real infrared carries at most 0.013, the dimmest real daylight 0.022,
    # and that module names 0.025 as where the bar sits.
    "daylight": 0.025,
    # The three floors on a run, and one on the clock.
    #
    # Frames: a 2.0 s run at this camera's slowest honest clock holds
    # fourteen. Twenty is set above what the span and the step imply so that
    # a burst of frames with two stragglers after it cannot pass a median
    # step and a span while carrying no evidence.
    "fewest_frames": 20,
    "shortest_run": 2.0,
    # 0.2 s is five frames a second: under that the camera is not delivering
    # a run, it is delivering stills.
    "widest_step": 0.2,
    # Past half a second the frames are two visits with a wait between them,
    # and every measure reads straight across the hole without seeing it.
    "widest_gap": 0.5,
    # The stirring compares frames a fifth of a second apart. At seven
    # frames a second its pairs fall 0.143 s apart -- more than a quarter of
    # the only reach it has, gone. The bar must exclude that clock rather
    # than sit on it, so it is set at eight frames a second.
    "stir_step": 0.125,
    # What speaks for a living face.
    #
    # The pulse's own ledger puts its artefacts at 0.19 and the separation
    # between a living face and a fake at 0.34 to 0.44 on the hardest
    # clocks, with fixtures far louder than a doorstep. Half is clear of the
    # artefacts without being calibrated optimistically against separations
    # that will shrink at a real door.
    "pulse_live": 0.50,
    # Swept over a replay the stirring reaches 0.581 while the depth is
    # still silent and 0.618 once it has answered. **Under about 0.59 there
    # is a band where a recording reaches `live` with no screen-specific
    # measure having spoken at all.** This is the one bar whose floor is a
    # safety property rather than a preference.
    "stir_live": 0.60,
    "parallax_live": 0.40,
    # What speaks against one. A flat thing's depth answers 0.00; the bar is
    # held off the floor so that measurement noise is not an accusation.
    "parallax_flat": 0.10,
    # This camera's own night frames read as a panel at 0.65. A bar at or
    # under that would call every infrared visit a screen.
    "moire_spoof": 0.70,
    # The single-frame model's confidence and its veto. They may not cross,
    # and the gap between them is the band where it says nothing either way.
    "single_frame_live": 0.70,
    "single_frame_spoof": 0.30,
}

# -- The face worker's life: how long it is waited for, and how long it lives --

# Every figure quoted here is from
# docs/superpowers/records/2026-12-25-face-cost.md: a developer machine, one
# core, a BLAS-linked numpy. The record says the target is likely much slower,
# so each constant is the figure with a wide margin and none is a measurement.

# Under Home Assistant's config directory, inside DOMAIN. The directory is
# ours alone and closed to everybody else; the socket in it exists only while
# a worker is starting.
FACE_RUN_DIR = "run"
FACE_SOCKET = "face.sock"
#: The other one: where Home Assistant listens for the face add-on's call,
#: in the domain's own folder rather than in the run directory, because the
#: add-on finds it by a path written into its own image. Named here because
#: two places open it -- `face/doorway.py` at set-up, with nothing of the
#: engine loaded, and `face/client.py` when a worker is first wanted.
FACE_ADDON_SOCKET = "face-addon.sock"

#: How live a face has to look, by itself, to be drawn as a living one.
#:
#: **The same number as ``face/worker.py``'s ``LIVE_ENOUGH``, and said
#: twice because the worker cannot say it once.** It runs as a script
#: outside this package -- ``-P``, no parent on the import path -- so it
#: cannot import this file, and this file cannot import it without
#: pulling numpy into Home Assistant. A test holds the two together.
FACE_LIVE_ENOUGH = 0.70

#: How many frames one look may ask about.
#:
#: **An arithmetic, not a taste.** Since a look carries a vector a face,
#: its answer is no longer a handful of numbers: six faces at 128 floats
#: is about 14.8 KiB of header, and the reply header is capped at
#: ``FACE_MAX_REPLY_HEADER`` so that an add-on cannot hand Home Assistant
#: an unbounded one. Four frames of that is as much as fits, and asking
#: for five would be an exchange that failed for a reason nobody reading
#: the log could work out. A test holds the two numbers together.
#:
#: The drawing asks about one frame -- the newest there is -- so this is
#: a bound on a mistake rather than on the work.
FACE_MOST_WATCHED = 4

#: Where each thing sits in a drawn face's row.
#:
#: The first four are the box. Then the detector's own confidence, how
#: live the face looked by itself, which way it was turned in degrees --
#: all three as the worker sends them -- and last the name this side put
#: to it, which the worker is never told.
#:
#: **Written down because a column was once added in the middle of
#: them.** The turn went in at six, where the name was being read from,
#: and every box in the live view would have carried an angle where a
#: name belongs. Nothing failed: the tests on either side each built
#: their own rows. A number two files have to agree on belongs in one
#: place, and this is it.
FACE_BOX_SCORE = 4
FACE_BOX_LIVE = 5
FACE_BOX_TURN = 6
FACE_BOX_NAME = 7

#: How long a name stays on a face the engine has stopped recognising,
#: and how much two boxes must share for it to be the same face.
#:
#: **Because a name earned once belongs to the whole approach.** Measured
#: on one real arrival, 27 December 2026: of 194 faces drawn over a walk
#: up a corridor, 12 reached the bar -- the stretch where the face was 40
#: to 76 px. The same person, a second earlier and a second later, scored
#: 0.2 to 0.5 because the face was smaller or turned, and was drawn as
#: UNKNOWN. Named frame by frame, a name flickers on for a second in the
#: middle of an arrival, which reads as "it does not work".
#:
#: A track is one person -- boxes that carry over cannot be two -- and it
#: is the same reasoning the calibration labels its evidence by. Three
#: seconds, because an arrival lasts seconds and somebody else standing
#: where the last person stood is not a thing that happens inside one.
FACE_NAME_HOLD = 3.0
FACE_NAME_OVERLAP = 0.3

#: Where the evidence behind the two naming bars is kept, beside the
#: bars themselves. Written only by a measurement; setting a bar by hand
#: clears it, the same rule the detector's own calibration follows -- a
#: number somebody typed must never wear the proof of a measured one.
CONF_FACE_NAMING_CALIBRATION = "face_naming_calibration"

# From spawn to the worker's first word. The record's "import + open" is
# 0.08 s, but it leaves out the interpreter's start and had a warm page cache.
FACE_START_TIMEOUT = 30.0
# What one request is allowed: a base, plus so much for every frame sent.
# The base covers opening the models (part of that 0.08 s, cold on the first
# request) and liveness at 0.030 s a frame on a handful of frames.
FACE_ANSWER_BASE = 15.0
# Read off detection, 0.268 s a frame, taken seven times over. The record
# found no face, so what is done for each face is not in that figure.
FACE_ANSWER_PER_FRAME = 2.0
# How long a worker with nothing to do is kept. It holds up to 146 MB (peak
# RSS, every model open) and costs little to start again (0.08 s plus the
# interpreter), so only long enough for a second ring of the same visit.
FACE_IDLE_TIMEOUT = 60.0

# The most one request may carry. 150 frames is 15 s at 10 a second, longer
# than the 11.0 s the slowest pulse asks for; it also bounds the answer at
# 15 + 150 x 2.0 = 315 s. The bytes are 194 frames of 640 x 360 x 3, or 145
# of 640 x 480. They are sent from the caller's own arrays without a second
# copy of the whole, and the worker holds its copy, on top of its 146 MB,
# until it has answered.
FACE_MAX_FRAMES = 150
FACE_MAX_BYTES = 1 << 27
# Requests that may wait behind the one in hand, each holding its frames: the
# motion sensor and a manual call in the same second, and no queue beyond.
FACE_MAX_WAITING = 1

# An answer is a verdict and a few sentences. Home Assistant logs and shows
# them, so both the whole and each sentence have a ceiling.
FACE_MAX_REPLY_HEADER = 1 << 16
FACE_MAX_TEXT = 500

# -- Calibrating the detector where it is installed --------------------------
#
# The bundle carries `score_threshold = 0.9` because that is OpenCV's own
# default, written for frontal portraits in a benchmark. Measured against a
# real arrival at a real door it found the face on 19 frames of 140; 0.5
# found it on 82, with no false alarm on 144 frames where no face was
# readable. That number belongs to the door, not to the model, so it is
# measured where the software runs -- see `face/calibrate.py`.

# The input sizes a calibration weighs. The worker keeps this list too, and
# its copy is the one that decides: these are what may be *asked* for.
FACE_SCORE_SIZES = (320, 640)
# Seconds allowed per frame per size, for the timeout and nothing else.
# Measured on one core: 0.106 s at 320 and 0.422 s at 640, so this is the
# slower of the two with most of itself again on top. A calibration is
# allowed to be slow; it is not allowed to be unbounded.
FACE_SCORE_PER_FRAME = 0.75
# How long each of a calibration's two phases watches the door. Measured on
# a real arrival: the face is frontal and findable for about a second and a
# half of a walk-up, so a phase has to be long enough to hold more than that
# moment and short enough that somebody will stand still for it twice.
FACE_CALIBRATION_SECONDS = 8.0
# Frames sent to the worker in one request. **The reason it is small**: the
# worker answers one request at a time, and a calibration is a minute or
# more. A doorbell pressed in the middle of one waits for a batch, not for
# the measurement -- a peephole that cannot answer the door because it is
# being calibrated is worse than one that was never calibrated.
FACE_SCORE_BATCH = 8
FACE_CALIBRATION_DATA = f"{DOMAIN}_face_calibration"
# What the bus is told when the recogniser has looked at somebody. The
# verdict's own fields, plus the entry it belongs to: an automation can
# then act on "a living person arrived" without this integration having
# to guess what anyone would want done about it.
FACE_EVENT = f"{DOMAIN}_face"

#: Where a run is handed to this integration's own entities: in process,
#: and never through the bus. **Home Assistant's recorder listens to the
#: whole bus** -- `MATCH_ALL`, every event not explicitly excluded, with
#: its data, into the database -- so anything fired there is kept for as
#: long as the owner keeps their history.
FACE_SIGNAL = f"{DOMAIN}_face_seen"

#: Set once the one replay view is registered. Its URL carries
#: the entry, so a second door needs no second view -- and Home
#: Assistant refuses a view under a name it already knows.
WATCH_VIEW = f"{DOMAIN}_watch_view"

#: What the bus never carries. The event says **what happened**: a living
#: person, a photograph, nothing decided. It does not say **who**, because
#: a timestamped row per sighting naming a person is a record of a
#: household's comings and goings, and nobody asked for one.
#:
#: Nothing is lost by it. The entity beside it carries all of this live,
#: so an automation triggers on the state and reads who from the
#: attributes in the same breath -- which is the ordinary way to write
#: one in Home Assistant anyway.
FACE_PRIVATE = frozenset(
    {"outcome", "person", "maybe_person", "certain", "resembles", "face_px"}
)
# Where the face debug camera puts itself while it exists, by device, so
# that a run can hand it what it saw. Empty whenever the option is off:
# the entity is then not there at all, and nothing has anywhere to draw.
FACE_DEBUG_DATA = f"{DOMAIN}_face_debug"

# The three settings a calibration owns, named here so that the page and
# the store cannot drift apart over their spelling.
CONF_FACE_THRESHOLD = "face_detect_threshold"
CONF_FACE_SIZE = "face_detect_size"
CONF_FACE_CALIBRATION = "face_detect_calibration"
# How far down the bar may be set by hand. Below this the detector starts
# answering about the scene rather than about a face: measured at one door,
# 0.3 was where the larger input began raising boxes on 39 frames of 144
# where nothing readable stood.
FACE_THRESHOLD_FLOOR = 0.30

# What the same two stands come to when a tape measure is put to them: how
# many pixels apart this household's eyes are at one metre through this
# peephole's lens. Written by the wizard and by nothing else, and absent
# until somebody measures, because a figure out of a fisheye and an assumed
# skull is a figure nobody measured -- see `face/distance.py`.
CONF_FACE_DISTANCE_FIT = "face_distance_fit"
# The distances the owner may say they stood at. A peephole sees a landing,
# not a field: under 20 cm nobody is in frame at all, and past 15 m there is
# no corridor left and no eyes to measure either.
FACE_NEAREST_STAND = 0.2
FACE_FURTHEST_STAND = 15.0

# -- The tap: frames for the face engine, decoded only while asked for --------

# The width the frames are handed over at. **Chosen for bandwidth and memory,
# not for speed**: detection takes 0.263 s on a picture this wide and 0.269 s
# on the full 2880x1620, because YuNet runs at its own 640x640 input whatever it
# is given (docs/superpowers/records/2026-12-25-face-cost.md). Narrowing it
# would not make the engine any faster, only the faces smaller.
FACE_TAP_WIDTH = 640
# How long the tap waits for its first frame: a viewer's budget on a cold start
# (FIRST_CHUNK_BUDGET), the wait for the next keyframe, one every 3.9 s, and
# what ffmpeg's probe and decoder hold back.
FACE_TAP_START_TIMEOUT = 35.0
# And, past the seconds asked for, how much longer the rest may take.
FACE_TAP_SLACK = 2.0

# -- Looking: what one run of face recognition asks of the peephole -----------

# Where the feature keeps its worker, its taps and its runs in ``hass.data``.
FACE_DATA = f"{DOMAIN}_face"
# The bundles a run needs, all of them the worker's: ``face/worker.py``.
# Every bundle a run at the door needs: the detector, the two liveness
# models, and the one that says who. `sface` joined this list when the
# worker learned to answer "who" as well as "alive" -- it is the same
# model the faces page already measures an offered photograph with, so
# the two comparisons are the same comparison.
FACE_MODELS = ("yunet", "sface", "liveness_v2", "liveness_v1se")

# The frame budget, as seconds of the stream. **It keeps the pulse and gives up
# the visitor's patience**, since without the pulse no verdict is ever ``live``.
#
# The pulse refuses a run too short for its frame rate (``vision/pulse.py``),
# and the first second or two here is often lost: the corridor's light comes on
# with the visitor, and those frames are trimmed before anything is read. 7.7 s
# leaves the pulse its run from 12 to 25 frames a second after a 2 s trim.
# ``tests/face/test_look.py`` asks ``pulse`` itself, so that this cannot drift.
#
# The rate it was chosen for is one capture of the owner's peephole, 676 frames
# over 45.85 s (14.7 a second), not taken as proof of what it sends in always-on
# video. **At the 9 a second this camera sends when it is busy
# (``vision/take.py``) there is no pulse at all**, since that needs 9.67 s even
# with nothing trimmed: the feature cannot then do its main job, and no verdict
# is ``live``. Nor at 10 or 11 after a 2 s trim.
#
# So about 115 frames at 15 a second. At 0.268 s a frame for detection alone
# (docs/superpowers/records/2026-12-25-face-cost.md) the answer takes some 31 s
# on a developer machine, after the wake-up and the take; the owner's machine is
# likely much slower, and a minute or two would not be a surprise. Thinning the
# frames would not buy it back: every other one of 15 a second is 7.5, under the
# 8 where the pulse refuses.
#
# Past 19.5 a second ``FACE_MAX_FRAMES`` ends the take first. At 30 that is 5 s,
# and a trim of much over 1.7 s then loses the pulse too.
FACE_LOOK_SECONDS = 7.7

# -- The debug overlay: what the engine saw, on the camera picture ------------

# The panel's setting that adds the debug camera, off unless switched on.
CONF_FACE_DEBUG = "face_debug"
# How long after it is shown a run's boxes stay. **This does not bound how old
# they are**: the analysis comes first and takes far longer than this. The age
# written beside them, counted from the capture, is what says that.
FACE_OVERLAY_SECONDS = 15.0

# -- The add-on that runs the same models on a faster engine ------------------
#
# Home Assistant OS is Alpine, so musl, and `onnxruntime` publishes no musllinux
# wheel: inside Home Assistant the models run in this project's own numpy graph
# interpreter. An add-on is a container of its own and need not be Alpine, so on
# a Debian base `onnxruntime` installs normally.
#
# What that buys, measured on 26 December on one core with both thread caps at 1
# (docs/superpowers/records/2026-12-26-onnx-against-numpy.md): the detector is
# **19.9x** faster, and a 6.5 s look at the door falls from **27.1 s** of
# analysis to **2.5 s** at the size this door runs. What it costs, from the same
# measurement: peak memory with the four models open goes from **134 MB to
# 238 MB**, and `onnxruntime` alone is **78 MB** on disk. Those five figures are
# what the words shown before anything downloads are made of, in `strings.json`.
#
# The slug the add-on's own `config.yaml` declares. The Supervisor prefixes it
# with an id of its own for the repository the add-on came from, so what is
# installed is `<something>_imou_vd1_face`: the full name is read off the store
# rather than guessed (`supervisor.py`).
FACE_ADDON_SLUG = "imou_vd1_face"
FACE_ADDON_NAME = "Imou VD1 face engine"
# This repository, which is also the add-on's: one repository, so that
# installing the integration is the only thing the owner has to do. The
# documentation URL in `manifest.json` is the same address and is the one
# HACS shows; it is written out here because the add-on store takes a URL,
# not a manifest.
FACE_ADDON_REPOSITORY = "https://github.com/codding-nepale/HA-Imou"
# Where the resolved slug is remembered for the instance, so that the store is
# listed once rather than on every question about the add-on.
FACE_ADDON_DATA = f"{DOMAIN}_face_addon"
