"""What a local tone map would cost on the **live** stream, measured.

``vision/shadows.py`` says a local map cannot go on the live stream: no lookup
table expresses a neighbourhood operation, ffmpeg has no filter that does it,
and pulling every frame into Python at thirty a second is unaffordable on a
small box. This measures the whole round trip rather than the filter alone --
frames out of ffmpeg into Python, the lift, and back into an encoder -- so the
claim rests on figures instead of an estimate.

Run it::

    .venv/bin/python tools/live_shadows_cost.py            # everything
    .venv/bin/python tools/live_shadows_cost.py --only cpu --runs 5
    .venv/bin/python tools/live_shadows_cost.py --json out.json

The bench frames are the owner's own corridor when ``VD1_CORRIDOR_FRAMES``
points at them or they are in ``tests/vision/fixtures/corridor/``, resampled
to each size with the grain the original reads put back. They are pictures of
where he lives: they stay out of the repository and out of anything this
writes. With neither, it paints a veiled stand-in and says so.

What it found, on an Intel Core 7 240H, ffmpeg 9.0.3, numpy 2.3.2
-----------------------------------------------------------------

**Right that no lookup table expresses it. Right that the obvious build is
unaffordable. Wrong that ffmpeg cannot apply one.** The neighbourhood part of
the lift already runs on a 214x120 base and costs 2.5 ms whatever the frame's
size; what is expensive is multiplying every pixel by the map, which is 95% of
``lighten`` at the device's own size and is not a neighbourhood operation at
all. Hand ffmpeg that small map as a second input and it does the multiplying
itself.

CPU milliseconds a frame, every process of the pipeline charged, five runs:

===========================  ==============  ===============
pipeline                     1280x720        2880x1620
===========================  ==============  ===============
encoder alone                19.5 (18-20)     95.8 (89-103)
encoder + lutrgb, shipped    28.7 (26-30)    136.5 (129-150)
frames into Python           61.8 (58-64)    242.5 (226-281)
gain map back to ffmpeg      40.6 (38-42)    204.1 (199-211)
gain map back + a probe      40.5 (39-42)    203.9 (198-210)
===========================  ==============  ===============

Against the lookup table that is already there, the Python round trip costs
**+33 ms a frame at 1280x720 (+115%) and +106 ms at 2880x1620 (+78%)**; the
gain map costs **+12 ms (+41%) and +67 ms (+49%)**.

Inside the Python middle, mean and worst of every frame of every run:

=========================  =============  =============
stage                      1280x720       2880x1620
=========================  =============  =============
raw frame out of ffmpeg     0.7 / 1.1      3.2 / 4.9
the measurement             1.7 / 2.8      2.0 / 3.8
the lift itself            24.5 / 67.9    91.0 / 198.2
back into the encoder       0.6 / 1.0      2.7 / 4.6
the python process, all    32.5           112.3
the two ffmpegs round it   29.3           130.2
=========================  =============  =============

Fraction of one core to keep up, round trip and all:

===========================  =====  =====  =====  =====  =====  =====
pipeline                     720p9  720p15 720p30 nat9   nat15  nat30
===========================  =====  =====  =====  =====  =====  =====
encoder + lutrgb, shipped     0.26   0.43   0.86   1.23   2.05   4.10
frames into Python            0.56   0.93   1.85   2.18   3.64   7.27
gain map back to ffmpeg       0.37   0.61   1.22   1.84   3.06   6.12
===========================  =====  =====  =====  =====  =====  =====

A Raspberry Pi 4 class core is four to six times slower, so multiply those by
four to six for it. That is an **estimate and not a measurement**: nothing
here ran on a Pi. At 1280x720 and nine frames a second the Python round trip
is 2.2 to 3.4 of a Pi's four cores, on top of Home Assistant itself.

Added latency, a white square paced through each whole pipeline with ``-re``
and timed out the far side of the encoder, best run against best run:

* 1280x720: Python **+0.096 s**, the gain map **+0.002 s**.
* 2880x1620: Python **+1.497 s** and growing -- at 112 ms of CPU a frame the
  loop cannot keep up with 15 frames a second at all, so the lag is not a
  constant but a queue; the gain map **+0.002 s**.

Neither is ``deflicker``, which ``tests/test_levels.py`` measured at +0.33 s
for a five-frame window and +1.01 s for fifteen.

Peak memory, by ``tracemalloc``: a 14 MB frame at 2880x1620 peaks at 44 MB
through ``lighten`` and 30 MB when the caller passes ``out``; 3 MB, 16 MB and
14 MB at 1280x720. The map alone is 2 MB at either size. The loop as a whole
added 8 MB of RSS at 1280x720 and 29 MB at the device's own size over an
interpreter that had already imported numpy.

The two cheaper maps
--------------------

**A map from a decimated frame buys nothing, because the module already does
it.** ``COARSE`` puts the base at 200 pixels on its longest side whatever it
is given, so decimating by two first lands on the same grid and changes not
one count. Decimating by four or eight saves 1.1 ms of a 20 ms lift and puts
0.6% of the picture more than three counts out, worst 34 at 1280x720 and 50
at the device's own size.

**Carrying a map between frames buys nothing either**, for the same reason:
the map is 2.5 ms of the lift and the other 18 to 92 ms happen every frame
regardless. And on the one event the feature exists for -- the corridor's
timed light firing -- a map one frame out of date is wrong by **69 counts at
worst and 7.7 on average, over two thirds of the picture by more than the
three counts this project calls visible**. Measured both ways round, veiled
to lit and lit to veiled.

The map through ffmpeg, which is the one that works
---------------------------------------------------

``lut2`` with the cap on overshoot written into its expression, over a map
carried up from 214x120 by bilinear scaling, reproduces ``shadows.lighten``
to **2 counts at worst, 0.19 on average, nothing at all past the 99th
percentile** -- under the three counts this project calls visible everywhere.
Nothing more is lost to white (26.5% either way) and the shadows land on the
same count. The map is 25 kB a frame.

``lut2`` and not ``blend``: ``blend=all_expr`` evaluates its expression once
per pixel and was measured at 464 ms a frame at 1280x720. ``blend``'s
hardcoded ``divide`` is a shade cheaper than ``lut2`` and cannot express the
cap. ``maskedmerge`` between the picture and a fully lifted copy costs the
same as ``lut2``.

Python's whole share of that design is **0.74 ms a map**: one ``look`` on a
214x120 probe and the map built from it. ffmpeg producing that probe costs
5 ms a frame if it is asked for every frame and nothing measurable at twice a
second, which is the rate a minuterie needs.

What this did not measure
-------------------------

* The closed loop. The gain map was computed and fed to ffmpeg at the frame
  rate, which is what a real build would do between updates, but the probe
  was drained rather than turned back into a fresh map inside the same
  process. Whether ffmpeg's framesync stalls when its second input lags its
  first is untested and is the thing to try first.
* Anything on a Pi, or on H.265 from the camera: the clips here are H.264 and
  the decode is the same in every pipeline compared, so it cancels.
* The GIL. The middle ran as its own process. Inside Home Assistant it would
  be an executor thread, and 25 to 91 ms of numpy a frame is a great deal of
  work to put beside an event loop even when the heavy ufuncs let go of it.
* This is a laptop and it scales its clock: the same ``lighten`` call measured
  14.7 ms mean on a quiet machine and 24.3 ms in a busy session, both at
  1280x720. Every figure here is from the busy session, which is the
  conservative one.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from custom_components.imou_vd1_local.levels import levels_filter  # noqa: E402
from custom_components.imou_vd1_local.vision import exposure, shadows  # noqa: E402

FFMPEG = shutil.which("ffmpeg")

# The two sizes that matter: what hls.py scales to, and what the camera sends.
SIZES = {"1280x720": (1280, 720), "2880x1620": (2880, 1620)}

# The encoder, exactly as hls.py opens it. Changing any of this changes the
# baseline every other figure here is quoted against.
ENCODER = [
    "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
    "-crf", "23", "-g", "10",
    "-profile:v", "main", "-level", "4.0", "-pix_fmt", "yuv420p",
]

# How many frames each pipeline is run over. The native size costs five times
# as much per frame, so it gets fewer of them for the same wall clock.
FRAMES = {"1280x720": 150, "2880x1620": 60}

# The frame rate the clips are built and paced at. The camera's own falls to 9
# when it is busy and the fractions of a core are reported at 9, 15 and 30
# from the per-frame cost rather than by running three times.
FPS = 15

# A Raspberry Pi 4 class core against this one. The repository's existing
# figures are quoted this way and this is an estimate, not a measurement.
PI_SLOWER = (4.0, 6.0)

# How often a sensible build would look at the picture again when ffmpeg
# does the multiplying: the corridor's light is a minuterie, not a strobe.
PROBE_RATE = 2.0

CORRIDOR = Path(
    os.environ.get(
        "VD1_CORRIDOR_FRAMES", str(ROOT / "tests" / "vision" / "fixtures" / "corridor")
    )
)
# The frame the lift was tuned on, and the only one of the owner's five that
# still engages it after the camera's own smoothing: the two full-size JPEGs
# read 84% and 96% flat, which makes the grain unreadable and declines every
# correction there is.
BENCH_FRAME = "heavy-veil.png"

# Counts of grain to put back after resampling. The original reads 0.74 and
# resampling takes it to 0.25, which would be a different decision.
GRAIN = 0.5

# The least difference this project calls visible, repeated from exposure.py
# so a result can be read without it.
VISIBLE = 3.0


# -- the bench frames ----------------------------------------------------------


def _painted(width: int, height: int) -> np.ndarray:
    """A veiled corridor when the owner's own is not on this machine.

    Dark walls either side, a doorway at the end already lost to white, and a
    warm veil over all of it -- which is the arithmetic the lift answers to,
    not a picture of anything.
    """
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    down = y / height
    across = (x / width - 0.5) * 2.0
    # Walls receding, floor and ceiling darker than the middle.
    scene = 26.0 + 54.0 * np.exp(-((across * 1.7) ** 2)) * (1.0 - 0.6 * np.abs(down - 0.5) * 2)
    # The doorway at the end, blown.
    door = np.exp(-(((across) / 0.22) ** 2) - (((down - 0.46) / 0.17) ** 2))
    scene = scene + 420.0 * door
    frame = np.empty((height, width, 3), np.float32)
    for channel, tint in enumerate((0.86, 0.97, 1.10)):  # blue first
        frame[:, :, channel] = scene * tint
    # The veil: scattered light added, not multiplied, which is what squashes
    # the range into the top of the scale.
    frame += np.array([96.0, 104.0, 118.0], np.float32)
    return np.clip(frame, 0, 255).astype(np.uint8)


def bench_frame(width: int, height: int) -> tuple[np.ndarray, str]:
    """A veiled frame at ``width`` by ``height``, and where it came from."""
    path = CORRIDOR / BENCH_FRAME
    if path.is_file():
        from PIL import Image

        picture = Image.open(path).convert("RGB").resize((width, height), Image.LANCZOS)
        frame = np.asarray(picture)[:, :, ::-1].copy()
        where = f"the owner's {BENCH_FRAME}, resampled"
    else:
        frame = _painted(width, height)
        where = "a painted stand-in (the owner's frames are not on this machine)"
    rng = np.random.default_rng(7)
    noisy = frame.astype(np.float32) + rng.normal(0.0, GRAIN, frame.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), where


def decision(frame: np.ndarray) -> tuple[str, shadows.Lift, np.ndarray, str]:
    """The whole decision for one scene, as the live path would reach it.

    ffmpeg carries the stretch, so what Python would receive is the frame
    **after** it; the lift is weighed from the camera's own reading, which the
    still path already holds, against the reading of what arrives.
    """
    sent = exposure.look(frame)
    _estimate, stretch = exposure.follow(None, sent, 0.0)
    chain = levels_filter(stretch)
    held_frame = exposure.correct(frame, stretch)
    held = exposure.look(held_frame, light=sent.light)
    plan = shadows.weigh(sent, held)
    note = (
        f"grain {sent.grain:.2f}, flat {sent.flat:.0%}, "
        f"stretch {stretch.strength:.2f} gamma {stretch.gamma:.2f}; {plan.why}"
    )
    return chain, plan, held_frame, note


def gain_map(frame: np.ndarray, plan: shadows.Lift) -> np.ndarray | None:
    """``lighten``'s own scale map, before it is spread over the pixels.

    The same arithmetic as the first half of ``shadows.lighten``, read out
    rather than applied, so that what ffmpeg is handed and what Python would
    have done can be compared pixel for pixel.
    """
    if plan.changes_nothing:
        return None
    height, width = frame.shape[:2]
    step = max(1, round(max(height, width) / shadows.COARSE))
    small = frame[::step, ::step].astype(np.float32).mean(axis=2)
    np.maximum(small, 1e-3, out=small)
    base = shadows._base(small)
    power = shadows._power_for(base, plan.target)
    if power >= 1.0:
        return None
    scale = 255.0 * np.power(base / 255.0, power)
    np.divide(scale, base, out=scale)
    np.minimum(scale, plan.most, out=scale)
    return scale


# The gain is written into a gray plane as a share of the room between one and
# the plan's own ceiling, so the whole byte is spent on the range that is
# really used: at a ceiling of 3 a plain gain*64 would quantise to 1.6% steps
# and this to 0.8%, and at a ceiling of 1.5 to 0.2%.
def map_bytes(scale: np.ndarray, most: float) -> np.ndarray:
    span = max(most - 1.0, 1e-6)
    return np.clip(np.rint((scale - 1.0) / span * 255.0), 0, 255).astype(np.uint8)


def lift_graph(most: float, width: int, height: int, first: str,
               probe: tuple[int, int, float] | None = None) -> str:
    """``_spread`` written as an ffmpeg filter graph, cap on overshoot and all.

    ``_spread`` multiplies each channel by the gain the map asks for, never
    lets a channel that was below the top of the scale land on it, and leaves
    one already there alone. All of that is arithmetic on two values and fits
    in a two-input lookup.

    ``lut2`` and not ``blend``: ``blend``'s ``all_expr`` evaluates the
    expression once per pixel and was measured at 464 ms a frame at 1280x720,
    where ``lut2`` builds the sixty-five thousand entry table once and reads
    it. Of the ffmpeg filters that can be made to do this at all --
    ``blend=all_expr``, ``blend=all_mode=divide``, ``maskedmerge`` between the
    picture and a fully lifted copy, ``lut2`` -- this was the cheapest, and
    all of them cost more than doing it in Python.
    """
    span = max(most - 1.0, 1e-6)
    expr = f"if(gte(x,255),x,min(x*(1+y/255*{span:.6f}),254))"
    head = f"[0:v]{first},format=gbrp"
    if probe is None:
        head += "[v];"
    else:
        # The branch that lets Python see the picture at all without a full
        # frame leaving ffmpeg: a copy of every frame at the map's own size.
        rate = "" if probe[2] >= FPS else f"fps={probe[2]},"
        head += (
            f",split=2[v][seen];[seen]{rate}"
            f"scale={probe[0]}:{probe[1]}[probe];"
        )
    return (
        head
        + f"[1:v]scale={width}:{height}:flags=bilinear,format=gbrp[g];"
        f"[v][g]lut2=c0='{expr}':c1='{expr}':c2='{expr}'[o]"
    )


# -- what each stage costs, with no pipeline around it -------------------------


def stage_costs(width: int, height: int, runs: int) -> dict:
    """The measurement and the lift on their own, over ``runs`` runs."""
    frame, where = bench_frame(width, height)
    chain, plan, held, note = decision(frame)
    out = np.empty_like(held)
    scale = gain_map(held, plan)

    def over(fn):
        taken = []
        for _ in range(runs):
            started = time.process_time_ns()
            fn()
            taken.append((time.process_time_ns() - started) / 1e6)
        return {"mean": statistics.fmean(taken), "worst": max(taken),
                "best": min(taken), "spread": max(taken) - min(taken)}

    sent = exposure.look(frame)
    light = sent.light
    seen = exposure.look(held, light=light)
    probe_step = max(1, round(max(height, width) / shadows.COARSE))

    def bookkeeping():
        estimate, _stretch = exposure.follow(None, seen, 0.0)
        shadows.weigh(sent, seen)
        return estimate

    return {
        "frame": where,
        "note": note,
        "filter": chain,
        "look_with_light": over(lambda: exposure.look(held, light=light)),
        "look_without_light": over(lambda: exposure.look(held)),
        "weigh_and_follow": over(bookkeeping),
        "lighten": over(lambda: shadows.lighten(held, plan, out=out)),
        "lighten_no_out": over(lambda: shadows.lighten(held, plan)),
        "map_only": over(lambda: gain_map(held, plan)),
        # What Python would pay for one map if ffmpeg handed it the picture at
        # the map's own size instead of the frame's: read it, weigh it, build
        # the map. This is the whole of Python's work in that design, and it
        # happens once per map and not once per frame.
        "from_a_probe": over(lambda: (
            gain_map(held[::probe_step, ::probe_step],
                     shadows.weigh(sent, exposure.look(
                         held[::probe_step, ::probe_step], light=light)))
        )),
        "spread_only": over(lambda: shadows._spread(held, scale, out)),
        "map_shape": None if scale is None else list(scale.shape),
        "gain_range": None if scale is None else [float(scale.min()), float(scale.max())],
    }


# -- the clips -----------------------------------------------------------------


def make_clip(path: Path, width: int, height: int, frames: int, event: int | None) -> None:
    """A clip of the veiled corridor, with motion the encoder has to work for.

    ``event`` is the frame a white square appears on and stays, which is the
    sharp identifiable thing the latency measurement looks for. Black before
    and white after: a lift multiplies, so black stays black whatever gain it
    is given, and white is already at the top of the scale.
    """
    margin = 16
    base, _ = bench_frame(width + 2 * margin, height + 2 * margin)
    rng = np.random.default_rng(11)
    # Four grains, so repeating a crop does not hand the encoder a frame it
    # has already seen.
    grains = [
        np.clip(base.astype(np.float32) + rng.normal(0.0, GRAIN, base.shape), 0, 255)
        .astype(np.uint8)
        for _ in range(4)
    ]
    side = max(16, height // 8)
    proc = subprocess.Popen(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "pipe:0",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
         "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.PIPE,
    )
    try:
        for index in range(frames):
            angle = 2.0 * math.pi * index / 37.0
            dx = margin + int(round(margin * 0.9 * math.cos(angle)))
            dy = margin + int(round(margin * 0.9 * math.sin(angle)))
            picture = grains[index % 4][dy : dy + height, dx : dx + width].copy()
            if event is not None:
                picture[margin : margin + side, margin : margin + side] = (
                    255 if index >= event else 0
                )
            proc.stdin.write(picture.data)
    finally:
        proc.stdin.close()
        proc.wait()


# -- the three pipelines -------------------------------------------------------


def decoder_args(clip: Path, width: int, height: int, chain: str | None, paced: bool):
    scale = f"scale={width}:{height}"
    return (
        [FFMPEG, "-hide_banner", "-loglevel", "error"]
        + (["-re"] if paced else [])
        + ["-i", str(clip), "-an",
           "-vf", scale if chain is None else f"{scale},{chain}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    )


def shipped_args(clip: Path, width: int, height: int, chain: str | None, paced: bool):
    """Today's pipeline: one ffmpeg, the correction a lookup table in ``-vf``."""
    scale = f"scale={width}:{height}"
    return (
        [FFMPEG, "-hide_banner", "-loglevel", "error"]
        + (["-re"] if paced else [])
        + ["-i", str(clip), "-an",
           "-vf", scale if chain is None else f"{scale},{chain}"]
        + ENCODER + ["-f", "mpegts", "pipe:1"]
    )


def mapped_args(clip: Path, width: int, height: int, chain: str | None,
                most: float, map_width: int, map_height: int, paced: bool,
                probe: bool = False):
    """One ffmpeg again, the gain map arriving on a second input.

    The map is a gray plane a two-hundredth of the picture's size. ffmpeg
    carries it up to full size and does the multiplying, so no full frame ever
    leaves the process.
    """
    scale = f"scale={width}:{height}"
    first = scale if chain is None else f"{scale},{chain}"
    seen = (map_width, map_height, probe) if probe else None
    graph = lift_graph(most, width, height, first, seen)
    extra = (
        ["-map", "[probe]", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-y", os.devnull]
        if probe
        else []
    )
    return (
        [FFMPEG, "-hide_banner", "-loglevel", "error"]
        + (["-re"] if paced else [])
        + ["-i", str(clip),
           "-f", "rawvideo", "-pix_fmt", "gray",
           "-s", f"{map_width}x{map_height}", "-r", str(FPS), "-i", "pipe:0",
           "-an", "-filter_complex", graph, "-map", "[o]"]
        + ENCODER + ["-f", "mpegts", "pipe:1"] + extra
    )


def encoder_args(width: int, height: int):
    return (
        [FFMPEG, "-hide_banner", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "pipe:0", "-an"]
        + ENCODER + ["-f", "mpegts", "pipe:1"]
    )


def read_exact(stream, buffer) -> bool:
    view = memoryview(buffer)
    got = 0
    while got < len(buffer):
        read = stream.readinto(view[got:])
        if not read:
            return False
        got += read
    return True


# -- the Python middle, run as its own process ---------------------------------


def _rss_mb() -> float:
    """What this process holds in real memory now, in megabytes."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def middle(width: int, height: int, report: Path, plan: shadows.Lift, light: str,
           sent: exposure.Exposure, every: int) -> None:
    """Frames in on stdin, lifted frames out on stdout, one at a time.

    The four stages are timed on the process's own CPU clock, so a write that
    blocks because the encoder is behind costs this nothing and the figures
    stay a cost rather than a queue length.
    """
    source, sink = sys.stdin.buffer.raw, sys.stdout.buffer.raw
    # What the interpreter and numpy already cost, so the peak below can be
    # read as what the loop adds. Home Assistant has both loaded already.
    empty_rss = _rss_mb()
    size = width * height * 3
    buffer = bytearray(size)
    out = np.empty((height, width, 3), np.uint8)
    stages = {"raw": [], "measure": [], "lift": [], "encode": []}
    held = None
    frames = 0
    # Read from /proc rather than ``ru_maxrss``: glibc spawns this process
    # through ``vfork``, which hands it the parent's own high-water mark
    # before it has allocated anything, and the number that comes back is the
    # bench harness's and not this loop's.
    peak_rss = empty_rss
    wall = time.perf_counter()
    while True:
        mark = time.process_time_ns()
        if not read_exact(source, buffer):
            break
        frame = np.frombuffer(buffer, np.uint8).reshape(height, width, 3)
        stages["raw"].append((time.process_time_ns() - mark) / 1e6)

        mark = time.process_time_ns()
        if every <= 1 or frames % every == 0:
            seen = exposure.look(frame, light=light)
            held, _stretch = exposure.follow(held, seen, frames / FPS)
            live = shadows.weigh(sent, seen)
        else:
            live = plan
        stages["measure"].append((time.process_time_ns() - mark) / 1e6)

        mark = time.process_time_ns()
        lifted = shadows.lighten(frame, live, out=out)
        stages["lift"].append((time.process_time_ns() - mark) / 1e6)

        mark = time.process_time_ns()
        sink.write(lifted.data)
        stages["encode"].append((time.process_time_ns() - mark) / 1e6)
        frames += 1
        if frames % 5 == 0:
            peak_rss = max(peak_rss, _rss_mb())
    elapsed = time.perf_counter() - wall
    used = resource.getrusage(resource.RUSAGE_SELF)
    report.write_text(
        json.dumps({
            "frames": frames,
            "wall": elapsed,
            "cpu": used.ru_utime + used.ru_stime,
            "peak_rss_mb": peak_rss,
            "empty_rss_mb": empty_rss,
            "stages": stages,
        })
    )


# -- running a whole pipeline and charging it -----------------------------------


def charged(run, label: str) -> dict:
    """Run something that spawns ffmpegs, and charge every CPU second to it."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.perf_counter()
    frames = run()
    wall = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    return {"label": label, "frames": frames, "wall": wall, "cpu": cpu,
            "cpu_per_frame_ms": cpu / max(frames, 1) * 1e3}


def drain(proc) -> int:
    """Swallow a pipeline's output and wait for it, returning nothing useful."""
    while proc.stdout.read(1 << 20):
        pass
    proc.stdout.close()
    return proc.wait()


def run_shipped(clip, width, height, chain, frames):
    proc = subprocess.Popen(
        shipped_args(clip, width, height, chain, paced=False),
        stdout=subprocess.PIPE, bufsize=0,
    )
    drain(proc)
    return frames


def run_python(clip, width, height, chain, frames, plan, light, sent, every, report):
    decoder = subprocess.Popen(
        decoder_args(clip, width, height, chain, paced=False),
        stdout=subprocess.PIPE, bufsize=0,
    )
    encoder = subprocess.Popen(
        encoder_args(width, height), stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, bufsize=0,
    )
    python = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--middle",
         "--width", str(width), "--height", str(height), "--report", str(report),
         "--target", repr(plan.target), "--most", repr(plan.most),
         "--light", light, "--bright", ",".join(repr(v) for v in sent.bright),
         "--grain", repr(sent.grain), "--flat", repr(sent.flat),
         "--every", str(every)],
        stdin=decoder.stdout, stdout=encoder.stdin, bufsize=0,
    )
    decoder.stdout.close()
    encoder.stdin.close()
    drain(encoder)
    python.wait()
    decoder.wait()
    return frames


def run_mapped(clip, width, height, chain, frames, held, plan, probe=0.0):
    """The gain map computed once and fed to ffmpeg at the frame rate.

    Once, because on a live stream it would come from the still path that
    already measures the picture every few seconds -- not from the frames.
    What is charged here is what ffmpeg does with it, which is the part that
    happens thirty times a second.
    """
    scale = gain_map(held, plan)
    plane = map_bytes(scale, plan.most)
    map_height, map_width = plane.shape
    proc = subprocess.Popen(
        mapped_args(clip, width, height, chain, plan.most, map_width, map_height,
                    paced=False, probe=probe),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
    )

    def feed():
        try:
            for _ in range(frames + 8):
                proc.stdin.write(plane.data)
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    pump = threading.Thread(target=feed, daemon=True)
    pump.start()
    drain(proc)
    pump.join(timeout=5)
    return frames


def cpu_round_trip(name: str, runs: int, workdir: Path) -> dict:
    width, height = SIZES[name]
    frame, where = bench_frame(width, height)
    chain, plan, held, note = decision(frame)
    clip = workdir / f"{name}.mkv"
    if not clip.exists():
        make_clip(clip, width, height, FRAMES[name], event=None)
    sent = exposure.look(frame)
    light = sent.light
    report = workdir / f"{name}.json"

    results = {"frame": where, "note": note, "filter": chain, "runs": []}
    # One pass of each that nothing is charged for: the clip has just been
    # written and is not yet in the page cache, and the first ffmpeg of a run
    # is measurably dearer than the rest for that reason alone.
    for _ in range(runs + 1):
        one = {
            "encoder": charged(
                lambda: run_shipped(clip, width, height, None, FRAMES[name]),
                "encoder alone",
            ),
            "shipped": charged(
                lambda: run_shipped(clip, width, height, chain, FRAMES[name]),
                "encoder + lutrgb",
            ),
            "python": charged(
                lambda: run_python(clip, width, height, chain, FRAMES[name],
                                   plan, light, sent, 1, report),
                "frames into Python",
            ),
            "mapped": charged(
                lambda: run_mapped(clip, width, height, chain, FRAMES[name],
                                   held, plan),
                "gain map back to ffmpeg",
            ),
            "probed": charged(
                lambda: run_mapped(clip, width, height, chain, FRAMES[name],
                                   held, plan, probe=FPS),
                "gain map back, a probe every frame",
            ),
            "probed_slow": charged(
                lambda: run_mapped(clip, width, height, chain, FRAMES[name],
                                   held, plan, probe=PROBE_RATE),
                "gain map back, a probe twice a second",
            ),
        }
        one["python"]["middle"] = json.loads(report.read_text())
        results["runs"].append(one)
    results["runs"] = results["runs"][1:]
    return results


# -- latency, measured and not reasoned -----------------------------------------


def tail_args(width: int, height: int):
    """The far side of the encoder, identical for every pipeline measured.

    Whatever this costs is the same constant in each, so it cancels in the
    difference and only the pipeline in front of it is being compared.
    """
    return [FFMPEG, "-hide_banner", "-loglevel", "error",
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-probesize", "32", "-analyzeduration", "0",
            "-i", "pipe:0", "-an", "-vf", "scale=128:72",
            "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]


def watch_for_event(tail, started: float, frames: int) -> float | None:
    """When the white square comes out the far side, in seconds since start."""
    size = 128 * 72
    buffer = bytearray(size)
    seen = 0
    while seen < frames + 30:
        if not read_exact(tail.stdout, buffer):
            return None
        at = time.perf_counter() - started
        picture = np.frombuffer(buffer, np.uint8).reshape(72, 128)
        # The square is a frame-eighth at the top left corner; read its middle
        # so neither the encoder's edges nor the scaler's can speak for it.
        patch = picture[3:6, 3:6]
        if patch.mean() > 200.0:
            return at
        seen += 1
    return None


def latency(name: str, runs: int, workdir: Path) -> dict:
    width, height = SIZES[name]
    frame, _where = bench_frame(width, height)
    chain, plan, held, _note = decision(frame)
    total = FRAMES[name]
    event = total // 2
    clip = workdir / f"{name}-event.mkv"
    if not clip.exists():
        make_clip(clip, width, height, total, event=event)
    sent = exposure.look(frame)
    report = workdir / f"{name}-lat.json"
    scale = gain_map(held, plan)
    plane = map_bytes(scale, plan.most)
    map_height, map_width = plane.shape

    def shipped():
        tail = subprocess.Popen(tail_args(width, height), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, bufsize=0)
        started = time.perf_counter()
        head = subprocess.Popen(
            shipped_args(clip, width, height, chain, paced=True),
            stdout=tail.stdin, bufsize=0,
        )
        tail.stdin.close()
        at = watch_for_event(tail, started, total)
        for proc in (head, tail):
            proc.kill()
            proc.wait()
        return at

    def through_python():
        tail = subprocess.Popen(tail_args(width, height), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, bufsize=0)
        started = time.perf_counter()
        decoder = subprocess.Popen(
            decoder_args(clip, width, height, chain, paced=True),
            stdout=subprocess.PIPE, bufsize=0,
        )
        encoder = subprocess.Popen(
            encoder_args(width, height), stdin=subprocess.PIPE,
            stdout=tail.stdin, bufsize=0,
        )
        python = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--middle",
             "--width", str(width), "--height", str(height), "--report", str(report),
             "--target", repr(plan.target), "--most", repr(plan.most),
             "--light", sent.light,
             "--bright", ",".join(repr(v) for v in sent.bright),
             "--grain", repr(sent.grain), "--flat", repr(sent.flat), "--every", "1"],
            stdin=decoder.stdout, stdout=encoder.stdin, bufsize=0,
        )
        decoder.stdout.close()
        encoder.stdin.close()
        tail.stdin.close()
        at = watch_for_event(tail, started, total)
        for proc in (decoder, python, encoder, tail):
            proc.kill()
            proc.wait()
        return at

    def through_map():
        tail = subprocess.Popen(tail_args(width, height), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, bufsize=0)
        started = time.perf_counter()
        head = subprocess.Popen(
            mapped_args(clip, width, height, chain, plan.most, map_width,
                        map_height, paced=True),
            stdin=subprocess.PIPE, stdout=tail.stdin, bufsize=0,
        )
        tail.stdin.close()
        stop = threading.Event()

        def feed():
            try:
                while not stop.is_set():
                    head.stdin.write(plane.data)
            except (BrokenPipeError, OSError, ValueError):
                pass

        pump = threading.Thread(target=feed, daemon=True)
        pump.start()
        at = watch_for_event(tail, started, total)
        stop.set()
        for proc in (head, tail):
            proc.kill()
            proc.wait()
        pump.join(timeout=5)
        return at

    out = {"event_frame": event, "at_fps": FPS, "runs": []}
    for _ in range(runs):
        out["runs"].append({
            "shipped": shipped(),
            "python": through_python(),
            "mapped": through_map(),
        })
    return out


# -- memory ---------------------------------------------------------------------


def memory(name: str) -> dict:
    width, height = SIZES[name]
    frame, _where = bench_frame(width, height)
    _chain, plan, held, _note = decision(frame)
    out = np.empty_like(held)

    def peak(fn) -> float:
        tracemalloc.start()
        tracemalloc.reset_peak()
        fn()
        _current, top = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return top / 1e6

    return {
        "frame_mb": held.nbytes / 1e6,
        "lighten_peak_mb": peak(lambda: shadows.lighten(held, plan)),
        "lighten_out_peak_mb": peak(lambda: shadows.lighten(held, plan, out=out)),
        "map_only_peak_mb": peak(lambda: gain_map(held, plan)),
    }


# -- the two variants -----------------------------------------------------------


def variants(name: str, runs: int) -> dict:
    """What a cheaper map would lose, on the owner's own frames.

    Two questions. Whether the map may be worked out from a decimated frame,
    which the module already does once at ``COARSE`` and could do harder; and
    what carrying a map across frames costs when the corridor's light fires,
    which is the case the whole feature exists for.
    """
    width, height = SIZES[name]
    frame, where = bench_frame(width, height)
    _chain, plan, held, _note = decision(frame)
    reference = shadows.lighten(held, plan)

    # 1. the map from a decimated frame, applied at full size.
    reduced = []
    for divisor in (2, 4, 8):
        small = held[::divisor, ::divisor]
        scale = gain_map(small, plan)
        if scale is None:
            continue
        got = shadows._spread(held, scale, np.empty_like(held))
        gap = np.abs(got.astype(np.int16) - reference.astype(np.int16))
        taken = []
        for _ in range(runs):
            mark = time.process_time_ns()
            gain_map(small, plan)
            taken.append((time.process_time_ns() - mark) / 1e6)
        reduced.append({
            "divisor": divisor,
            "map_shape": list(scale.shape),
            "map_ms_mean": statistics.fmean(taken),
            "max_counts": int(gap.max()),
            "mean_counts": float(gap.mean()),
            "p99_counts": float(np.percentile(gap, 99)),
            "over_visible": float((gap > VISIBLE).mean()),
        })

    # 2. the map through ffmpeg, which is the same question asked of the half
    # of the work that is really expensive.
    through = None
    scale = gain_map(held, plan)
    if scale is not None and FFMPEG:
        through = ffmpeg_map_fidelity(held, scale, plan, reference)

    # 3. a map carried across the corridor light's own switch-on.
    stale = hard_transition(width, height)

    return {"frame": where, "reduced": reduced, "through_ffmpeg": through,
            "stale_map": stale}


def ffmpeg_map_fidelity(held, scale, plan, reference) -> dict:
    """What the gain map loses by being carried as a gray plane through ffmpeg."""
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="vd1-map-") as place:
        where = Path(place)
        Image.fromarray(held[:, :, ::-1]).save(where / "in.png")
        Image.fromarray(map_bytes(scale, plan.most), mode="L").save(where / "map.png")
        height, width = held.shape[:2]
        graph = lift_graph(plan.most, width, height, "null")
        done = subprocess.run(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(where / "in.png"), "-i", str(where / "map.png"),
             "-filter_complex", graph, "-map", "[o]", "-frames:v", "1",
             str(where / "out.png")],
            capture_output=True, text=True, timeout=120,
        )
        if done.returncode != 0:
            return {"error": done.stderr[-400:]}
        got = np.asarray(Image.open(where / "out.png").convert("RGB"))[:, :, ::-1]
    gap = np.abs(got.astype(np.int16) - reference.astype(np.int16))
    return {
        "map_shape": list(scale.shape),
        "map_kb": map_bytes(scale, plan.most).nbytes / 1024.0,
        "max_counts": int(gap.max()),
        "mean_counts": float(gap.mean()),
        "p99_counts": float(np.percentile(gap, 99)),
        "over_visible": float((gap > VISIBLE).mean()),
        "blown_before": float((reference.max(axis=2) >= 254).mean()),
        "blown_after": float((got.max(axis=2) >= 254).mean()),
        "shadows_before": float(np.percentile(reference.mean(axis=2), 10)),
        "shadows_after": float(np.percentile(got.mean(axis=2), 10)),
    }


def hard_transition(width: int, height: int) -> dict:
    """The corridor light firing, with a map one frame out of date.

    Before and after are the same scene under the two lights the owner's own
    frames carry; a map carried from the first on to the second is what every
    nth frame would hand the viewer for n-1 frames out of n.
    """
    dark, _ = bench_frame(width, height)
    lit = np.clip(
        dark.astype(np.float32) * 0.42 + np.array([112.0, 120.0, 134.0], np.float32),
        0, 255,
    ).astype(np.uint8)
    out = {}
    for label, (before, after) in {
        "veiled_then_lit": (dark, lit),
        "lit_then_veiled": (lit, dark),
    }.items():
        _c1, plan_before, held_before, _n1 = decision(before)
        _c2, plan_after, held_after, _n2 = decision(after)
        right = shadows.lighten(held_after, plan_after)
        old = gain_map(held_before, plan_before)
        if old is None:
            out[label] = {"skipped": "the frame before asked for no lift"}
            continue
        carried = shadows._spread(held_after, old, np.empty_like(held_after))
        gap = np.abs(carried.astype(np.int16) - right.astype(np.int16))
        out[label] = {
            "max_counts": int(gap.max()),
            "mean_counts": float(gap.mean()),
            "p99_counts": float(np.percentile(gap, 99)),
            "over_visible": float((gap > VISIBLE).mean()),
        }
    return out


# -- saying it ------------------------------------------------------------------


def core_fraction(ms_per_frame: float, fps: int) -> float:
    return ms_per_frame / 1000.0 * fps


def report(found: dict) -> None:
    say = print
    say("")
    say("=" * 78)
    say("A LOCAL TONE MAP ON THE LIVE STREAM, MEASURED")
    say("=" * 78)
    say(found["machine"])
    say("")

    for name, block in found.get("cpu", {}).items():
        say(f"-- {name} " + "-" * (74 - len(name)))
        say(f"   bench frame: {block['frame']}")
        say(f"   {block['note']}")
        runs = block["runs"]
        say("")
        say(f"   {'pipeline':26s} {'CPU ms/frame':>14s} {'spread':>10s} "
            f"{'core@9':>8s} {'core@15':>8s} {'core@30':>8s}")
        for key, label in (("encoder", "encoder alone"),
                           ("shipped", "encoder + lutrgb"),
                           ("python", "frames into Python"),
                           ("mapped", "gain map back"),
                           ("probed", "gain map back + probe/frame"),
                           ("probed_slow", "gain map back + probe/2Hz")):
            per = [run[key]["cpu_per_frame_ms"] for run in runs]
            mean = statistics.fmean(per)
            say(f"   {label:26s} {mean:14.1f} "
                f"{min(per):5.1f}-{max(per):4.1f} "
                f"{core_fraction(mean, 9):8.2f} {core_fraction(mean, 15):8.2f} "
                f"{core_fraction(mean, 30):8.2f}")
        base = statistics.fmean(run["shipped"]["cpu_per_frame_ms"] for run in runs)
        for key, label in (("python", "frames into Python"),
                           ("mapped", "gain map back"),
                           ("probed", "gain map back + probe/frame"),
                           ("probed_slow", "gain map back + probe/2Hz")):
            per = [run[key]["cpu_per_frame_ms"] for run in runs]
            say(f"   -> {label} costs +{statistics.fmean(per) - base:.1f} ms/frame "
                f"(+{(statistics.fmean(per) / base - 1) * 100:.0f}%) over the lookup table")
        say("")
        say("   inside the Python middle, CPU ms/frame:")
        say(f"   {'stage':26s} {'mean':>10s} {'worst':>10s} {'best':>10s}")
        for stage, label in (("raw", "raw out of ffmpeg"),
                             ("measure", "the measurement"),
                             ("lift", "the lift itself"),
                             ("encode", "into the encoder")):
            every = [v for run in runs for v in run["python"]["middle"]["stages"][stage]]
            say(f"   {label:26s} {statistics.fmean(every):10.2f} "
                f"{max(every):10.2f} {min(every):10.2f}")
        pythons = [run["python"]["middle"] for run in runs]
        own = statistics.fmean(p["cpu"] / p["frames"] for p in pythons) * 1e3
        whole = statistics.fmean(run["python"]["cpu_per_frame_ms"] for run in runs)
        say(f"   {'python process, all of it':26s} {own:10.2f}")
        say(f"   {'the two ffmpegs around it':26s} {whole - own:10.2f}")
        empty = statistics.fmean(p["empty_rss_mb"] for p in pythons)
        say(f"   RSS of the python middle: "
            f"{statistics.fmean(p['peak_rss_mb'] for p in pythons):.0f} MB at its peak, "
            f"{empty:.0f} MB of that an empty interpreter with numpy in it")
        say("")

    if "stages" in found:
        say("-- the lift and the measurement on their own " + "-" * 33)
        say(f"   {'':24s} {'mean ms':>9s} {'worst':>9s} {'best':>9s}")
        for name, block in found["stages"].items():
            say(f"   {name}:")
            for key, label in (("look_with_light", "look (light given)"),
                               ("look_without_light", "look (light read)"),
                               ("weigh_and_follow", "follow + weigh"),
                               ("lighten", "lighten, out="),
                               ("lighten_no_out", "lighten, fresh array"),
                               ("map_only", "  the map alone"),
                               ("spread_only", "  the per-pixel part"),
                               ("from_a_probe", "a map from a probe")):
                one = block[key]
                say(f"     {label:22s} {one['mean']:9.2f} {one['worst']:9.2f} "
                    f"{one['best']:9.2f}")
            say(f"     map {block['map_shape']}, gain "
                f"{block['gain_range'][0]:.3f} to {block['gain_range'][1]:.3f}")
        say("")

    for name, block in found.get("latency", {}).items():
        say(f"-- added latency at {name}, paced with -re " + "-" * 24)
        runs = block["runs"]
        good = [r for r in runs if all(v is not None for v in r.values())]
        if not good:
            say("   the event was never seen; nothing to report")
            continue
        for key, label in (("shipped", "encoder + lutrgb"),
                           ("python", "frames into Python"),
                           ("mapped", "gain map back")):
            at = [r[key] for r in good]
            say(f"   {label:26s} {statistics.fmean(at):6.3f} s "
                f"(best {min(at):.3f}, worst {max(at):.3f})")
        base = min(r["shipped"] for r in good)
        for key, label in (("python", "frames into Python"), ("mapped", "gain map back")):
            say(f"   -> {label} adds {min(r[key] for r in good) - base:+.3f} s "
                f"(best against best)")
        say("")

    if "memory" in found:
        say("-- peak memory " + "-" * 62)
        for name, block in found["memory"].items():
            say(f"   {name}: frame {block['frame_mb']:.0f} MB, "
                f"lighten {block['lighten_peak_mb']:.0f} MB, "
                f"with out= {block['lighten_out_peak_mb']:.0f} MB, "
                f"the map alone {block['map_only_peak_mb']:.1f} MB")
        say("")

    for name, block in found.get("variants", {}).items():
        say(f"-- cheaper maps at {name} " + "-" * 44)
        for one in block["reduced"]:
            say(f"   map from frame[::{one['divisor']}] -> {one['map_shape']}, "
                f"{one['map_ms_mean']:.2f} ms: worst {one['max_counts']} counts, "
                f"mean {one['mean_counts']:.2f}, "
                f"{one['over_visible']:.3%} of pixels over {VISIBLE:.0f}")
        through = block.get("through_ffmpeg")
        if through and "error" not in through:
            say(f"   the map through ffmpeg ({through['map_kb']:.0f} kB a frame): "
                f"worst {through['max_counts']} counts, mean "
                f"{through['mean_counts']:.2f}, p99 {through['p99_counts']:.0f}, "
                f"{through['over_visible']:.3%} over {VISIBLE:.0f}")
            say(f"     lost to white {through['blown_before']:.1%} -> "
                f"{through['blown_after']:.1%}, shadows "
                f"{through['shadows_before']:.1f} -> {through['shadows_after']:.1f}")
        elif through:
            say(f"   the map through ffmpeg: {through['error']}")
        for label, one in block["stale_map"].items():
            if "skipped" in one:
                say(f"   a map carried into {label}: {one['skipped']}")
                continue
            say(f"   a map carried into {label}: worst {one['max_counts']} counts, "
                f"mean {one['mean_counts']:.1f}, "
                f"{one['over_visible']:.1%} of pixels over {VISIBLE:.0f}")
        say("")

    say("-- a Raspberry Pi 4 class core, ESTIMATED not measured " + "-" * 23)
    say(f"   four to six times slower: multiply every figure above by "
        f"{PI_SLOWER[0]:.0f} to {PI_SLOWER[1]:.0f}.")
    say("=" * 78)


def machine() -> str:
    model = "unknown processor"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    version = "no ffmpeg"
    if FFMPEG:
        got = subprocess.run([FFMPEG, "-version"], capture_output=True, text=True)
        version = got.stdout.splitlines()[0] if got.stdout else version
    return (
        f"measured on: {model}, {os.cpu_count()} threads\n"
        f"             python {sys.version.split()[0]}, numpy {np.__version__}\n"
        f"             {version}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=3,
                        help="how many times each pipeline is run (default 3)")
    parser.add_argument("--stage-runs", type=int, default=15,
                        help="how many times each stage alone is timed (default 15)")
    parser.add_argument("--only", action="append", default=None,
                        choices=["stages", "cpu", "latency", "memory", "variants"])
    parser.add_argument("--size", action="append", default=None,
                        choices=sorted(SIZES))
    parser.add_argument("--json", type=Path, default=None)
    # The middle of the Python pipeline, which this script spawns of itself.
    parser.add_argument("--middle", action="store_true", help=argparse.SUPPRESS)
    for name in ("width", "height", "every"):
        parser.add_argument(f"--{name}", type=int, help=argparse.SUPPRESS)
    for name in ("target", "most", "grain", "flat"):
        parser.add_argument(f"--{name}", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--light", help=argparse.SUPPRESS)
    parser.add_argument("--bright", help=argparse.SUPPRESS)
    parser.add_argument("--report", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.middle:
        bright = tuple(float(v) for v in args.bright.split(","))
        sent = exposure.Exposure(
            floor=(0.0, 0.0, 0.0), ceiling=(255.0, 255.0, 255.0),
            crushed=0.0, blown=0.0, span=255.0, bright=bright,
            scatter=(1.0, 1.0, 1.0), grain=args.grain, flat=args.flat,
            light=args.light,
        )
        plan = shadows.Lift(target=args.target, most=args.most, why="measured")
        middle(args.width, args.height, args.report, plan, args.light, sent,
               args.every)
        return 0

    if FFMPEG is None:
        print("ffmpeg is not on this machine; only the stage timings can run",
              file=sys.stderr)

    wanted = args.only or ["stages", "cpu", "latency", "memory", "variants"]
    sizes = args.size or sorted(SIZES)
    found = {"machine": machine(), "frames_per_pipeline": FRAMES, "fps": FPS}

    if "stages" in wanted:
        found["stages"] = {n: stage_costs(*SIZES[n], args.stage_runs) for n in sizes}
    if "memory" in wanted:
        found["memory"] = {n: memory(n) for n in sizes}
    if "variants" in wanted:
        found["variants"] = {n: variants(n, args.stage_runs) for n in sizes}
    if FFMPEG:
        with tempfile.TemporaryDirectory(prefix="vd1-live-cost-") as place:
            work = Path(place)
            if "cpu" in wanted:
                found["cpu"] = {n: cpu_round_trip(n, args.runs, work) for n in sizes}
            if "latency" in wanted:
                found["latency"] = {n: latency(n, max(2, args.runs), work)
                                    for n in sizes}

    report(found)
    if args.json:
        args.json.write_text(json.dumps(found, indent=2, default=str))
        print(f"\nwritten to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
