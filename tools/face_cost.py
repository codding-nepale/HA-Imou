"""What one frame of face work costs on one core, and what a raw tap would cost.

The worker that runs the face engine is to be started on demand, pinned to one
core and killed when idle, and fed raw frames by the ffmpeg that already
repackages the live stream. No timeout, idle window or frame rate can be chosen
for that before two things are known: what the engine takes, in seconds and in
memory, and what asking ffmpeg for pixels does to a pipeline that today copies
the H.265 through without decoding it.

Run it::

    .venv/bin/python tools/face_cost.py --out record.md
    .venv/bin/python tools/face_cost.py --python /other/venv/bin/python
    .venv/bin/python tools/face_cost.py --only decode

``--python`` adds another interpreter to bench the engine under, and may be
given more than once. It matters: a numpy built without BLAS is single-threaded
whatever the environment says, and proves nothing about the one Home Assistant
ships, which bundles an OpenBLAS. That interpreter needs numpy and nothing else.

Every engine bench is a process of its own, because ``OPENBLAS_NUM_THREADS`` and
``OMP_NUM_THREADS`` are read when numpy is imported and cannot be changed
afterwards. There are three of them:

``free``
    neither variable set, any core.
``capped``
    both at 1, any core. This is the one that says whether the variables work:
    under pinning, one thread and many look the same from the clock.
``pinned``
    both at 1 and the process held on CPU 0, which is the worker as planned.

The threads are counted by what worked, not by what was asked: CPU seconds of
the process over wall seconds, across the timed runs. A BLAS thread spinning
while it waits counts, as it should -- it is taken from the same core budget.

What it found, on an Intel Core 7 240H, ffmpeg 9.0.3, 25 December 2026
----------------------------------------------------------------------

One core, ``pinned``, all four models open. numpy 2.5.5 is the PyPI wheel
with its own OpenBLAS; numpy 2.3.2 was built with no BLAS at all.

====================  ============  ==========
                      OpenBLAS      no BLAS
====================  ============  ==========
detector, a frame     0.27 s        0.43 s
liveness, both        0.030 s       0.066 s
embedder              0.090 s       0.37 s
peak RSS              146 MB        137 MB
====================  ============  ==========

**The thread cap works, and is worth having on a big machine too.** Left
alone, OpenBLAS ran 16 threads for 15 CPU seconds a second, took the detector
0.37 s instead of 0.27 and the process 208 MB instead of 146. Importing and
opening the four models is under 0.1 s of that process's life.

**The raw output is not affordable as designed.** Copying 30 s of the clip
costs 0.13 CPU seconds; adding the raw output costs 5.0, a ratio of 37
against a limit of 1.5. The rate barely matters (4.5 s at 1 fps, 5.6 at 10):
the cost is decoding the H.265, which happens whatever ``fps=`` keeps.

What this does not measure
--------------------------

* Home Assistant OS. It is musl on whatever the owner runs it on; this is a
  developer machine, and the record says which.
* A face. The synthetic corridor holds none a detector would find, so the
  detector runs over the whole frame and finds nothing, and liveness and the
  embedder are handed a box and five points that were made up. The networks do
  the same arithmetic either way.
* This camera's own stream. The clip is a painted still, drifted and grained,
  encoded by x265 at the 2 Mbit/s the README measured, and read from MPEG-TS
  where the integration reads DHAV.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

# Nothing heavier than the standard library up here: a bench child has to set
# itself up before numpy is imported, and the parent has to stay small, since a
# child's ru_maxrss starts from what the process that spawned it held.

ROOT = Path(__file__).resolve().parent.parent
COMPONENT = ROOT / "custom_components" / "imou_vd1_local"
MODELS = ROOT / "models"
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
MODES = ("free", "capped", "pinned")
BENCHES = {
    "yunet": ("yunet",),
    "liveness": ("liveness_v2", "liveness_v1se"),
    "sface": ("sface",),
    # The worker holds all of them at once, so its memory is this bench's.
    "all": ("yunet", "liveness_v2", "liveness_v1se", "sface"),
}
SCENE = "lit-by-the-timed-light"

# The peephole: HEVC, 2880x1620, ten pictures a second, a keyframe every 3.9 s,
# about 2 Mbit/s.
CLIP_FPS = 10
CLIP_GOP = 39
CLIP_BITRATE = "2M"
# The tap to be priced. The width is the detector's own input; the rates are
# there to show what the rate does and does not change, not to choose one.
TAP_WIDTH = 640
TAP_RATE = 5
TAP_RATES = (1, TAP_RATE, 10)
# Above this, the design that adds the raw output has to change.
RATIO_LIMIT = 1.5


# ---------------------------------------------------------------------------
# The engine, one process a bench
# ---------------------------------------------------------------------------


def _blas_libraries() -> list[str]:
    """Which BLAS this process really has mapped, if any."""
    names = ("openblas", "libblas", "cblas", "flexiblas", "libmkl", "blis")
    with open("/proc/self/maps", encoding="utf-8") as maps:
        found = {
            Path(line.split()[-1]).name
            for line in maps
            if "/" in line and any(n in line.rsplit("/", 1)[-1] for n in names)
        }
    return sorted(found)


def _vm_hwm_mb() -> float:
    with open("/proc/self/status", encoding="utf-8") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def bench(name: str, mode: str, frames: Path, runs: int) -> dict:
    """Measure one set of models in this process. Call it in a fresh one."""
    if mode == "pinned":
        os.sched_setaffinity(0, {0})

    started = time.perf_counter()
    sys.path.insert(0, str(COMPONENT))
    import numpy as np
    from vision.alive import Liveness
    from vision.detect import Detector, Face
    from vision.embed import Embedder
    from vision.engine import Engine
    from vision.wrapper import size

    import_seconds = time.perf_counter() - started
    if "homeassistant" in sys.modules:
        raise RuntimeError("Home Assistant got imported: the RSS is worthless")

    started = time.perf_counter()
    engines = {model: Engine.open(MODELS / model) for model in BENCHES[name]}
    open_seconds = time.perf_counter() - started

    def made_up_face(frame: np.ndarray) -> Face:
        """A face a fifth of the frame high, in the middle of it."""
        rows, cols = frame.shape[:2]
        height = rows // 5
        width = height * 4 // 5
        x, y = (cols - width) // 2, (rows - height) // 2
        points = np.array(
            [[0.3, 0.4], [0.7, 0.4], [0.5, 0.6], [0.35, 0.8], [0.65, 0.8]],
            dtype=np.float32,
        ) * (width, height) + (x, y)
        return Face(box=(x, y, width, height), score=1.0, landmarks=points)

    full = np.load(frames / "full.npy", allow_pickle=False)
    small = np.load(frames / "small.npy", allow_pickle=False)
    jobs = {}
    if "yunet" in engines:
        detector = Detector(engines["yunet"], size(engines["yunet"]))
        jobs["detect"] = lambda: detector.faces(full)
        jobs["detect_tap"] = lambda: detector.faces(small)
    if "liveness_v2" in engines:
        liveness = Liveness(
            {m: e for m, e in engines.items() if m.startswith("liveness")}
        )
        face = made_up_face(full)
        jobs["liveness"] = lambda: liveness.score(full, face)
    if "sface" in engines:
        embedder = Embedder(engines["sface"])
        embedded = made_up_face(full)
        jobs["embed"] = lambda: embedder.vector(full, embedded)

    result: dict = {
        "bench": name,
        "mode": mode,
        "import_seconds": import_seconds,
        "open_seconds": open_seconds,
    }
    wall_total = cpu_total = 0.0
    for job, call in jobs.items():
        started = time.perf_counter()
        call()
        result[f"{job}_first_seconds"] = time.perf_counter() - started
        walls = []
        cpu = time.process_time()
        for _ in range(runs):
            started = time.perf_counter()
            call()
            walls.append(time.perf_counter() - started)
        spent = time.process_time() - cpu
        result[f"{job}_seconds"] = statistics.median(walls)
        result[f"{job}_worst_seconds"] = max(walls)
        result[f"{job}_threads"] = spent / sum(walls)
        wall_total += sum(walls)
        cpu_total += spent

    result.update(
        blas_threads_seen=cpu_total / wall_total,
        os_threads=len(os.listdir("/proc/self/task")),
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        vm_hwm_mb=_vm_hwm_mb(),
        backend=sorted({e.backend for e in engines.values()}),
        blas=_blas_libraries(),
        numpy=np.__version__,
        python=platform.python_version(),
        affinity=len(os.sched_getaffinity(0)),
    )
    return result


def prepare(frames: Path) -> None:
    """Write the scene as the arrays the benches load, and as the clip's PNG.

    In a process of its own so that the parent never holds them.
    """
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(COMPONENT))
    import numpy as np
    from PIL import Image
    from vision.wrapper import resize

    from tests.vision import frames as scenes

    full = scenes.load(SCENE)
    height, width = full.shape[:2]
    np.save(frames / "full.npy", full)
    np.save(
        frames / "small.npy",
        np.clip(
            np.rint(resize(full, TAP_WIDTH, height * TAP_WIDTH // width)),
            0,
            255,
        ).astype(np.uint8),
    )
    Image.fromarray(np.ascontiguousarray(full[:, :, ::-1])).save(
        frames / "scene.png"
    )


def _child(python: str, arguments: list[str], env: dict) -> str:
    done = subprocess.run(
        [python, str(Path(__file__).resolve()), *arguments],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    if done.returncode:
        raise RuntimeError(f"{python} {arguments} failed:\n{done.stderr}")
    return done.stdout


def engine_benches(pythons: list[str], frames: Path, runs: int) -> list[dict]:
    results = []
    for python in pythons:
        for name in BENCHES:
            for mode in MODES:
                env = dict(os.environ)
                for variable in THREAD_VARIABLES:
                    env.pop(variable, None)
                    if mode != "free":
                        env[variable] = "1"
                print(f"  {python} {name} {mode}", file=sys.stderr, flush=True)
                out = _child(
                    python,
                    ["--bench", name, "--mode", mode,
                     "--frames", str(frames), "--runs", str(runs)],
                    env,
                )
                results.append({"interpreter": python, **json.loads(out)})
    return results


# ---------------------------------------------------------------------------
# The decode that does not happen today
# ---------------------------------------------------------------------------


def two_cores() -> set[int]:
    """One logical CPU from each of two physical cores, the lowest ones."""
    chosen: dict[str, int] = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings = Path(
            f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        ).read_text(encoding="utf-8")
        chosen.setdefault(siblings, cpu)
        if len(chosen) == 2:
            break
    return set(chosen.values())


def make_clip(ffmpeg: str, frames: Path, seconds: int) -> Path:
    """The scene as the peephole would send it.

    A still would leave the P-frames empty and the decoder nearly idle, so the
    picture drifts a few pixels and carries grain that changes every frame.
    """
    clip = frames / "clip.ts"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-loop", "1", "-framerate", str(CLIP_FPS),
            "-i", str(frames / "scene.png"),
            "-t", str(seconds),
            "-vf",
            "crop=2864:1604:8+6*sin(n/7):8+6*cos(n/11),scale=2880:1620,"
            "noise=alls=4:allf=t,format=yuv420p",
            "-c:v", "libx265", "-preset", "fast", "-b:v", CLIP_BITRATE,
            "-maxrate", CLIP_BITRATE, "-bufsize", "4M",
            "-x265-params",
            f"keyint={CLIP_GOP}:min-keyint={CLIP_GOP}:bframes=0:log-level=error",
            "-an", "-f", "mpegts", str(clip),
        ],
        check=True,
        timeout=1800,
    )
    return clip


def _run_ffmpeg(command: list[str], cpus: set[int]) -> tuple[float, float, int]:
    """CPU seconds, wall seconds, and bytes that came out of its stdout."""
    with tempfile.TemporaryFile() as errors:
        started = time.perf_counter()
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=errors,
            preexec_fn=lambda: os.sched_setaffinity(0, cpus),
        )
        count = 0
        while chunk := process.stdout.read(1 << 20):
            count += len(chunk)
        _, status, usage = os.wait4(process.pid, 0)
        wall = time.perf_counter() - started
        process.returncode = os.waitstatus_to_exitcode(status)
        process.stdout.close()
        if process.returncode:
            errors.seek(0)
            raise RuntimeError(errors.read().decode("utf-8", "replace"))
    return usage.ru_utime + usage.ru_stime, wall, count


def decode_bench(frames: Path, seconds: int, runs: int) -> dict:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("no ffmpeg on the PATH")
    clip = make_clip(ffmpeg, frames, seconds)
    cpus = two_cores()
    copy = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-fflags", "+genpts+igndts", "-i", str(clip),
        "-c:v", "copy", "-an", "-f", "mpegts", "-muxdelay", "0.1",
        "-y", os.devnull,
    ]
    taps = {
        rate: [
            *copy,
            "-vf", f"fps={rate},scale={TAP_WIDTH}:-2",
            "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        for rate in TAP_RATES
    }
    commands = {"copy": copy, **{f"tap_{r}": c for r, c in taps.items()}}
    seen: dict[str, list] = {name: [] for name in commands}
    # Turn and turn about, so that a clock that drifts drifts on all of them.
    for _ in range(runs):
        for name, command in commands.items():
            seen[name].append(_run_ffmpeg(command, cpus))

    frame_bytes = TAP_WIDTH * (TAP_WIDTH * 9 // 16) * 3
    result: dict = {
        "clip_seconds": seconds,
        "clip_mbit_per_second": clip.stat().st_size * 8 / seconds / 1e6,
        "cpus": sorted(cpus),
        "tap_width": TAP_WIDTH,
        "tap_rate": TAP_RATE,
        "ffmpeg": subprocess.run(
            [ffmpeg, "-version"], capture_output=True, text=True, check=True
        ).stdout.splitlines()[0],
    }
    for name, samples in seen.items():
        result[name] = {
            "cpu_seconds": statistics.median(s[0] for s in samples),
            "wall_seconds": statistics.median(s[1] for s in samples),
            "cpu_all": [round(s[0], 3) for s in samples],
            "wall_all": [round(s[1], 3) for s in samples],
            "raw_frames": samples[0][2] / frame_bytes,
        }
    tap = result[f"tap_{TAP_RATE}"]
    result["decode_cost_ratio"] = (
        tap["cpu_seconds"] / result["copy"]["cpu_seconds"]
    )
    result["decode_wall_ratio"] = (
        tap["wall_seconds"] / result["copy"]["wall_seconds"]
    )
    return result


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


def machine() -> dict:
    model = "unknown CPU"
    with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
        for line in cpuinfo:
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return {
        "cpu": model,
        "logical_cpus": os.cpu_count(),
        "kernel": platform.release(),
        "when": datetime.now().isoformat(timespec="minutes"),
        "load_at_start": os.getloadavg(),
    }


def record(raw: dict) -> str:
    here = raw["machine"]
    lines = [
        "# What the face worker and the frame tap cost",
        "",
        "Written by `tools/face_cost.py`. **Every number here comes from a "
        f"developer machine ({here['cpu']}, {here['logical_cpus']} logical "
        "CPUs, glibc Linux), not from Home Assistant OS.** Nothing ran on "
        "musl or on the owner's hardware.",
        "",
        f"Load average at the start {here['load_at_start']}, at the end "
        f"{raw['load_at_end']}.",
        "",
    ]
    benches = raw.get("engine", [])
    if benches:
        lines += [
            "## The engine",
            "",
            "Seconds are medians of the timed runs, after one untimed first "
            "run. `detect` is on the 2880x1620 snapshot, `detect (tap)` on the "
            f"same picture at {TAP_WIDTH} wide. `threads` is CPU over wall.",
            "",
            "| numpy (BLAS) | bench | mode | detect_seconds | detect (tap) | "
            "liveness_seconds | embed | peak_rss_mb | blas_threads_seen | "
            "OS threads | import + open |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]

        def seconds(result: dict, key: str) -> str:
            return f"{result[key]:.3f}" if key in result else "-"

        for r in benches:
            blas = ", ".join(r["blas"]).split("-")[0] or "no BLAS"
            lines.append(
                f"| {r['numpy']} ({blas}) | {r['bench']} | {r['mode']} | "
                f"{seconds(r, 'detect_seconds')} | "
                f"{seconds(r, 'detect_tap_seconds')} | "
                f"{seconds(r, 'liveness_seconds')} | "
                f"{seconds(r, 'embed_seconds')} | {r['peak_rss_mb']:.0f} | "
                f"{r['blas_threads_seen']:.2f} | {r['os_threads']} | "
                f"{r['import_seconds'] + r['open_seconds']:.2f} |"
            )
        backends = sorted({b for r in benches for b in r["backend"]})
        lines += [
            "",
            f"Backend: {', '.join(backends)}. onnxruntime is not installed, "
            "so this is the numpy path, which is the one Home Assistant OS "
            "takes."
            if backends == ["numpy"]
            else f"Backend: {', '.join(backends)}. **Not all of this is the "
            "numpy path Home Assistant OS takes.**",
            "",
        ]
        for interpreter in dict.fromkeys(r["interpreter"] for r in benches):
            mine = [r for r in benches if r["interpreter"] == interpreter]
            most = {
                mode: max(
                    r["blas_threads_seen"] for r in mine if r["mode"] == mode
                )
                for mode in MODES
            }
            title = f"numpy {mine[0]['numpy']}, Python {mine[0]['python']}"
            if not mine[0]["blas"]:
                verdict = (
                    "has no BLAS mapped. **This bench therefore does not prove "
                    "that the thread cap works on a BLAS-linked numpy.**"
                )
            elif most["free"] <= 1.2:
                verdict = (
                    "is BLAS-linked but never used more than one thread even "
                    "uncapped, so **these benches do not prove the cap works.**"
                )
            elif most["capped"] <= 1.2:
                verdict = (
                    "is BLAS-linked, used more than one thread uncapped, and "
                    "one when capped by the environment alone: the cap works "
                    "here."
                )
            else:
                verdict = (
                    "is BLAS-linked and **still used more than one thread when "
                    "capped by the environment.**"
                )
            lines.append(
                f"- {title} (`{interpreter}`): {verdict} Most threads seen: "
                + ", ".join(f"{m} {most[m]:.2f}" for m in MODES)
                + "."
            )
        lines.append("")

    decode = raw.get("decode")
    if decode:
        ratio = decode["decode_cost_ratio"]
        lines += [
            "## The decode that does not happen today",
            "",
            f"{decode['clip_seconds']} s of synthetic 2880x1620 HEVC at "
            f"{CLIP_FPS} fps and {decode['clip_mbit_per_second']:.2f} Mbit/s, "
            f"on CPUs {decode['cpus']} (two physical cores), unpaced. "
            f"{decode['ffmpeg']}.",
            "",
            "| pipeline | CPU s | wall s | CPU s per s of video | raw frames |",
            "|---|---|---|---|---|",
        ]
        for name in ["copy", *(f"tap_{r}" for r in TAP_RATES)]:
            row = decode[name]
            label = (
                "copy alone"
                if name == "copy"
                else f"copy + raw at {name[4:]} fps, {TAP_WIDTH} wide"
            )
            lines.append(
                f"| {label} | {row['cpu_seconds']:.3f} | "
                f"{row['wall_seconds']:.3f} | "
                f"{row['cpu_seconds'] / decode['clip_seconds']:.4f} | "
                f"{row['raw_frames']:.0f} |"
            )
        lines += [
            "",
            f"**decode_cost_ratio = {ratio:.1f}** (CPU, copy plus raw at "
            f"{TAP_RATE} fps over copy alone; by wall clock "
            f"{decode['decode_wall_ratio']:.1f}).",
            "",
            "Read it with its denominator in view: a copy is nearly free, and "
            "on a clip this short part of it is ffmpeg starting up, so the "
            "ratio moves with the clip's length. What holds still is the last "
            "column but one, which at real time is a share of a core: the tap "
            f"at {TAP_RATE} fps comes to "
            f"{decode[f'tap_{TAP_RATE}']['cpu_seconds'] / decode['clip_seconds']:.2f}"
            " of one of this machine's cores while it is open, against "
            f"{decode['copy']['cpu_seconds'] / decode['clip_seconds']:.3f} "
            "for the copy. That is worked out from an unpaced run, not "
            "measured on a paced one.",
            "",
            f"**This is above the limit of {RATIO_LIMIT}: Task 5's design has "
            "to change before it is built.** A second output on the copying "
            "ffmpeg makes it decode every frame, whatever rate the filter "
            "then keeps."
            if ratio > RATIO_LIMIT
            else f"This is not above the limit of {RATIO_LIMIT}: Task 5's "
            "design stands on this count.",
            "",
        ]

    lines += [
        "## What this does not measure",
        "",
        "Read this before quoting a figure from above.",
        "",
        "* **Home Assistant's machine.** This is a developer machine, probably "
        "much faster than the target: a timeout or a rate read off these "
        "seconds needs a margin.",
        "* **The fastest kind of core, probably.** `pinned` holds CPU 0, which "
        "on a hybrid CPU is likely a performance core.",
        "* **Home Assistant's numpy.** Neither the numpy nor the OpenBLAS "
        "benched here is the build it ships, and this is glibc, not musl.",
        "* **A face.** The synthetic scene holds none the detector finds, so "
        "`detect_seconds` leaves out what is done for each face found. "
        "`liveness_seconds` and `embed` ran on a made-up box and landmarks.",
        "* **A cold start.** `import + open` leaves out the start of the "
        "Python interpreter and was taken with a warm page cache. It is not "
        "what an on-demand worker's first request will wait.",
        "* **The camera's stream.** The clip is a painted still, drifted and "
        "grained, encoded by x265 and read from MPEG-TS, where the "
        "integration reads DHAV from the peephole.",
        "* **A paced run.** The decode was timed as fast as ffmpeg would go; "
        "a share of a core at real time is derived from it.",
        "",
        "## Raw",
        "",
        "```json",
        json.dumps(raw, indent=1),
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="where to write the record")
    parser.add_argument(
        "--python", action="append", default=[],
        help="another interpreter, with numpy, to bench the engine under",
    )
    parser.add_argument("--only", choices=("engine", "decode"))
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--clip-seconds", type=int, default=30)
    # The rest is how this file calls itself.
    parser.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--bench", choices=BENCHES, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--frames", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.runs < 1 or args.clip_seconds < 1:
        parser.error("--runs and --clip-seconds must be at least 1")

    if args.prepare:
        prepare(args.frames)
        return 0
    if args.bench:
        print(json.dumps(bench(args.bench, args.mode, args.frames, args.runs)))
        return 0

    raw: dict = {"machine": machine()}
    with tempfile.TemporaryDirectory(prefix="face-cost-") as scratch:
        frames = Path(scratch)
        _child(
            sys.executable,
            ["--prepare", "--frames", str(frames)],
            dict(os.environ),
        )
        if args.only != "decode":
            raw["engine"] = engine_benches(
                [sys.executable, *args.python], frames, args.runs
            )
        if args.only != "engine":
            raw["decode"] = decode_bench(frames, args.clip_seconds, args.runs)
    raw["load_at_end"] = os.getloadavg()

    text = record(raw)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
