"""One mutation at a time for the face worker: apply, run, restore, prove.

Kept out of the integration; delete after use. Each round reads the file,
checks the mutation really changed it and changed it once, runs the tests
named for it, puts the original back, and compares its digest with the one
taken before. A restore that does not match stops everything.

Why this exists: the Task 4 review could not run mutations, so it listed,
by reading, which safeguards had a test that would fail without them. That
is a claim about absence and presence that nobody has watched happen. This
table makes each one happen.

Separate from ``_mutate.py`` and ``_mutate_gate.py`` on purpose: those
tables belong to other work in this same checkout.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PY = str(BASE / ".venv/bin/python")

CLIENT = "custom_components/imou_vd1_local/face/client.py"
WORKER = "custom_components/imou_vd1_local/face/worker.py"

T_FACE = "tests/face"

# (name, file, before, after, tests, the review's claim)
MUTATIONS = [
    ("frame count cap", CLIENT,
     "if len(frames) > FACE_MAX_FRAMES:", "if False:", T_FACE, "covered"),
    ("frame byte cap", CLIENT,
     "if sum(frame.nbytes for frame in frames) > FACE_MAX_BYTES:",
     "if False:", T_FACE, "covered"),
    ("frames and times must agree", CLIENT,
     "if len(frames) != len(times):", "if False:", T_FACE, "covered"),
    ("busy refusal", CLIENT,
     "if self._pending > FACE_MAX_WAITING:", "if False:", T_FACE, "covered"),
    ("directory is 0700", CLIENT,
     "directory.chmod(0o700)", "directory.chmod(0o755)", T_FACE, "covered"),
    ("socket is 0600", CLIENT,
     "self._path.chmod(0o600)", "self._path.chmod(0o666)", T_FACE, "covered"),
    ("only the worker's own connection", CLIENT,
     "if _peer(link) in (None, pid):", "if True:", T_FACE, "none found"),
    ("stale socket removed before bind", CLIENT,
     "directory.chmod(0o700)\n        self._path.unlink(missing_ok=True)",
     "directory.chmod(0o700)", T_FACE, "none found"),
    ("core dumps refused", WORKER,
     "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))",
     "pass", WORKER and T_FACE, "new"),
    ("alarm disarmed after answering", WORKER,
     "signal.alarm(0)", "pass", T_FACE, "none found"),
    ("frames released after answering", WORKER,
     "del frames", "pass", T_FACE, "none found"),
    ("budget clamped to LONGEST_BUDGET", WORKER,
     "signal.alarm(max(1, min(budget, LONGEST_BUDGET)))",
     "signal.alarm(max(1, budget))", T_FACE, "none found"),
    ("only the settled stretch is scored", WORKER,
     "stretch = take.settled_part", "stretch = take", T_FACE, "covered"),
]


FRAMES = "custom_components/imou_vd1_local/face/frames.py"

# Task 5's own safeguards, added after its review.
MUTATIONS += [
    ("ffmpeg killed first in finally", FRAMES,
     "process.kill()", "pass", T_FACE, "claimed"),
    ("a frame without a timestamp is dropped", FRAMES,
     'None if pts == b"NOPTS" else int(pts),', "int(pts),", T_FACE,
     "claimed"),
    ("the timestamp pattern accepts NOPTS", FRAMES,
     rb'pts: *(-?\d+|NOPTS) .* s:(\d+)x(\d+) '.decode(),
     r'pts: *(-?\d+) .* s:(\d+)x(\d+) ', T_FACE, "claimed"),
    ("the feeder is released rather than cancelled", FRAMES,
     "over.set()", "pass", T_FACE, "claimed"),
    # Deliberately absent: a mutation of `said.put_nowait` proves nothing.
    # `said` is an unbounded Queue, so awaiting a put behaves identically.
    # The guarantee that the live stream never waits on a reader lives in
    # `local_stream.py:685` (`put_nowait` with drop-oldest), which this
    # task does not own. Mutating it belongs with that file.
]


SWITCH = "custom_components/imou_vd1_local/switch.py"

# Task 6's fix: the flag that silences _publish must be cleared when the
# same entity object is added again, which Home Assistant really does on a
# rename (helpers/entity.py:1671-1680).
MUTATIONS += [
    ("the gone flag is cleared on re-add", SWITCH,
     "self._gone = False\n        await super().async_added_to_hass()",
     # Not tests/test_switch.py: there is no such file, and pytest's "no
     # tests ran" exit code made this row report `caught` without ever
     # running the test that really covers it.
     "await super().async_added_to_hass()", "tests/face/test_look.py",
     "fixed"),
]


CAMERA = "custom_components/imou_vd1_local/camera.py"
OVERLAY = "custom_components/imou_vd1_local/face/overlay.py"
PANEL = "custom_components/imou_vd1_local/panel.py"
SERVICES = "custom_components/imou_vd1_local/services.yaml"

T_SETUP = "tests/test_setup.py"

# Task 7, after the owner's ruling redesigned it: the overlay is drawn on a
# debug camera of its own and on nothing else. These are the safeguards that
# ruling rests on -- that the entity exists only while it is asked for, that
# it is diagnostic so the assistants pass it by, that nothing meant for use
# is pointed at it, and that what is written on it is true.
MUTATIONS += [
    ("the debug camera is made only when asked", CAMERA,
     "if recorder.store.settings(entry.entry_id)[CONF_FACE_DEBUG]:",
     "if True:", T_SETUP, "new"),
    ("its registry entry goes when the option does", CAMERA,
     "registry.async_remove(old)", "pass", T_SETUP, "new"),
    ("diagnostic, so the assistants pass it by", CAMERA,
     "_attr_entity_category = EntityCategory.DIAGNOSTIC\n"
     '    _attr_translation_key = "face_debug"',
     '_attr_translation_key = "face_debug"', T_SETUP, "new"),
    ("the actions for use refuse it", CAMERA,
     'SERVICE_PREPARE, None, "async_prepare", required_features=for_use',
     'SERVICE_PREPARE, None, "async_prepare"', T_SETUP, "new"),
    ("the editor is told the same rule", SERVICES,
     "      # The debug camera is a camera of this integration too, and can do\n"
     "      # none of this. It has no STREAM, so this keeps the editor from\n"
     "      # offering it an action it would only refuse.\n"
     "      supported_features:\n"
     "        - camera.CameraEntityFeature.STREAM\n\n# Record a clip",
     "\n# Record a clip", T_SETUP, "new"),
    ("the loading screen is nothing the engine saw", CAMERA,
     "if waking or not image or self._sighting is None:",
     "if not image or self._sighting is None:", T_FACE, "new"),
    ("the age is counted from the capture", CAMERA,
     "            now - captured,", "            now - shown,", T_FACE,
     "new"),
    ("only a face judged alone is named", OVERLAY,
     "judged = len(faces) == 1", "judged = True", T_FACE, "new"),
    ("a reload only when the toggle changes", PANEL,
     "if result[CONF_FACE_DEBUG] != debug:", "if True:", T_SETUP, "new"),
    ("the page never takes the debug camera", PANEL,
     "            and entity.entity_category is None\n", "", T_SETUP, "new"),
]


STREAM = "custom_components/imou_vd1_local/local_stream.py"
T_STREAM = "tests/test_local_stream.py"

# Task 8: the two ways a reader was left on the viewer list, so the
# peephole never slept. Both were found by reading, so each row puts the
# defect back exactly as it was written.
MUTATIONS += [
    ("a cancelled start is caught too", STREAM,
     "except BaseException as exc:", "except Exception as exc:  # noqa",
     T_STREAM, "new"),
    ("a cancelled start arms the cool-down", STREAM,
     "                    self._let_go(queue)\n",
     "                    self._subscribers.discard(queue)\n"
     "                    self._viewers.discard(queue)\n",
     T_STREAM, "new"),
    ("the readers are woken before they are forgotten", STREAM,
     "            await self._stop()\n"
     "            self._subscribers.clear()\n"
     "            self._viewers.clear()",
     "            self._subscribers.clear()\n"
     "            self._viewers.clear()\n"
     "            await self._stop()",
     T_STREAM, "new"),
]

# Task 8, round 2: what the review found the first round had missed.
MUTATIONS += [
    ("a full queue is given room for the sentinel", STREAM,
     "    if queue.full():\n"
     "        with contextlib.suppress(asyncio.QueueEmpty):\n"
     "            queue.get_nowait()\n",
     "", T_STREAM, "review"),
    ("letting go waits for no lock", STREAM,
     "        finally:\n            self._let_go(queue)",
     "        finally:\n            async with self._lock:\n"
     "                self._let_go(queue)",
     T_STREAM, "review"),
    ("shutdown forgets the readers it woke", STREAM,
     "            self._subscribers.clear()\n            self._viewers.clear()",
     "", T_STREAM, "review"),
]


DETECT = "custom_components/imou_vd1_local/vision/detect.py"
ENGINE = "custom_components/imou_vd1_local/vision/engine.py"
T_VISION = "tests/vision"

# Task 17: the detector may run at a size the bundle never stated, and must
# not drag the whole engine off onnxruntime when it does.
MUTATIONS += [
    ("another size keeps the session", DETECT,
     "self._engine = engine if tuple(size) == stated else engine.numpy_only()",
     "self._engine = engine", T_VISION, "new"),
    ("a size the strides do not divide is still refused", DETECT,
     "if any(side % stride for side in size for stride in self._strides):",
     "if False:", T_VISION, "new"),
    ("numpy_only leaves the original alone", ENGINE,
     "        if self._session is None:\n            return self\n"
     "        return Engine(self._bundle)",
     "        self._session = None\n        self.backend = \"numpy\"\n"
     "        return self", T_VISION, "new"),
]


CALIB = "custom_components/imou_vd1_local/face/calibrate.py"
T_CALIB = "tests/face/test_calibrate.py"

# Task 18: the rule that chooses a threshold, and refuses.
MUTATIONS += [
    ("calib: the seen-often-enough floor", CALIB,
     "    if seen < LEAST_SEEN:", "    if False:", T_CALIB, "new"),
    ("calib: the face-big-enough floor", CALIB,
     "    if face < SMALLEST_FACE:", "    if False:", T_CALIB, "new"),
    ("calib: the margin under the threshold", CALIB,
     "threshold = min(max((far_max + middle) / 2, bar), ceiling)",
     "threshold = min((far_max + middle) / 2, ceiling)", T_CALIB, "new"),
    ("calib: the ceiling over the threshold", CALIB,
     "threshold = min(max((far_max + middle) / 2, bar), ceiling)",
     "threshold = max((far_max + middle) / 2, bar)", T_CALIB, "new"),
    ("calib: the cheapest size first", CALIB,
     "for size in sorted(set(near) | set(far))",
     "for size in sorted(set(near) | set(far), reverse=True)",
     T_CALIB, "new"),
    ("calib: a refusal names no threshold", CALIB,
     "        if found[\"threshold\"] is not None:", "        if True:",
     T_CALIB, "new"),
]


PROTOCOL = "custom_components/imou_vd1_local/face/protocol.py"
MOTION = "custom_components/imou_vd1_local/vision/motion.py"

# Task 19: the scores request. The one task of this run that touches the
# protocol, and the one where the code was written before its tests -- so
# every guard is put back and watched to fail, because nothing else proves
# those tests can.
MUTATIONS += [
    ("scores: an unknown request kind is refused", WORKER,
     "if kind not in (protocol.VERDICT, protocol.SCORES):", "if False:",
     T_FACE, "new"),
    ("scores: the worker's own size allowlist", WORKER,
     "        or any(type(one) is not int or one not in SCORE_SIZES for one in asked)",
     "        or False", T_FACE, "new"),
    ("scores: the floor the detector is asked at", WORKER,
     "threshold=SCORE_FLOOR", "threshold=None", T_FACE, "new"),
    ("scores: the face is the source frame's, not the input's", WORKER,
     "round(float(max(best.box[2], best.box[3])), 1),",
     "round(float(min(best.box[2], best.box[3])), 1),", T_FACE, "new"),
    ("scores: a reading is a pair of numbers", PROTOCOL,
     "                and all(_number(one) for one in row)\n",
     "", T_FACE, "new"),
    ("scores: a score stays inside nought and one", PROTOCOL,
     "                and 0.0 <= row[0] <= 1.0\n                and row[1] >= 0.0\n",
     "", T_FACE, "new"),
    ("scores: the size asked for is the size answered", CLIENT,
     "                if set(readings) != set(wanted):", "                if False:",
     T_FACE, "new"),
    ("scores: a reading for every frame", CLIENT,
     "if any(len(rows) != len(frames) for rows in readings.values()):",
     "if False:", T_FACE, "new"),
    ("scores: the client refuses a size it does not know", CLIENT,
     "if not wanted or any(side not in FACE_SCORE_SIZES for side in wanted):",
     "if False:", T_FACE, "new"),
]


# Task 19, round 2: what the security review of c3ca151 sent back.
MUTATIONS += [
    ("review: a size key is ASCII and decimal", PROTOCOL,
     "            and key.isascii()\n            and key.isdecimal()\n",
     "            and key.isdigit()\n", T_FACE, "review"),
    ("review: a size key is the number written back", PROTOCOL,
     "            and key == str(int(key))\n", "", T_FACE, "review"),
    ("review: a size key is short", PROTOCOL,
     "            and len(key) <= 5\n", "", T_FACE, "review"),
    ("review: readings come as a list", PROTOCOL,
     "        if not isinstance(rows, list):", "        if False:",
     T_FACE, "review"),
    ("review: a face has a ceiling", PROTOCOL,
     "and 0.0 <= row[1] <= MAX_FACE", "and 0.0 <= row[1]",
     T_FACE, "review"),
    ("review: nothing is opened before the kind is known", WORKER,
     "                kind = header.get(\"kind\")\n"
     "                if kind not in (protocol.VERDICT, protocol.SCORES):\n"
     "                    raise ValueError(f\"no such request as {kind!r:.40}\")\n"
     "                if models is None:\n                    models = open_models()\n",
     "                if models is None:\n                    models = open_models()\n"
     "                kind = header.get(\"kind\")\n"
     "                if kind not in (protocol.VERDICT, protocol.SCORES):\n"
     "                    raise ValueError(f\"no such request as {kind!r:.40}\")\n",
     T_FACE, "review"),
    ("review: a kind is required, not defaulted", WORKER,
     "                kind = header.get(\"kind\")\n",
     "                kind = header.get(\"kind\", protocol.VERDICT)\n",
     T_FACE, "review"),
]


WIZARD = "custom_components/imou_vd1_local/face/wizard.py"
ASKING = "custom_components/imou_vd1_local/face/asking.py"
CALIBRATE = "custom_components/imou_vd1_local/face/calibrate.py"
T_CALIBRATE = "tests/face/test_calibrate.py"
WIZARD = "custom_components/imou_vd1_local/face/wizard.py"
T_WIZARD = "tests/face/test_wizard.py"
DISTANCE = "custom_components/imou_vd1_local/face/distance.py"
TRIGGER = "custom_components/imou_vd1_local/trigger.py"
INIT = "custom_components/imou_vd1_local/__init__.py"
T_SETUP2 = "tests/test_setup.py"
T_TRIGGER = "tests/test_trigger.py"
T_DISTANCE = "tests/face/test_distance.py"
NAMING = "custom_components/imou_vd1_local/face/naming.py"
T_NAMING = "tests/face/test_naming.py"

FETCH = "custom_components/imou_vd1_local/vision/fetch.py"
T_FETCH = "tests/vision/test_fetch.py"

DOORWAY = "custom_components/imou_vd1_local/face/doorway.py"
T_DOORWAY = "tests/face/test_doorway.py tests/test_setup.py tests/face/test_client.py"
GREETING = "custom_components/imou_vd1_local/face/greeting.py"
LISTEN = "addon/imou_vd1_face/rootfs/usr/lib/imou-vd1-face/listen.py"
T_GREETING = "tests/face/test_greeting.py tests/test_listen.py tests/face/test_client.py"
T_LISTEN = "tests/test_listen.py"
SUPERVISOR = "custom_components/imou_vd1_local/supervisor.py"
STORE = "custom_components/imou_vd1_local/store.py"
FLOW = "custom_components/imou_vd1_local/config_flow.py"
T_ADDON = "tests/test_addon.py"
REPLAY = "custom_components/imou_vd1_local/face/replay.py"
T_REPLAY = "tests/face/test_replay.py"
TRYING = "custom_components/imou_vd1_local/face/trying.py"
T_TRYING = "tests/face/test_trying.py"
PANEL_PY = "custom_components/imou_vd1_local/panel.py"
FACE_INIT = "custom_components/imou_vd1_local/face/__init__.py"
T_WIZARD = "tests/face/test_wizard.py"
T_PANEL = "tests/test_panel.py"

# Task 20: the calibration a person walks through, and the honesty rule
# that a number somebody typed may not wear a measurement's evidence.
MUTATIONS += [
    ("wizard: always-on video is required", WIZARD,
     "    if _mode(hass, entry) != POWER_MODE_AOV:", "    if False:",
     T_WIZARD, "new"),
    ("wizard: the far phase needs a near one", WIZARD,
     "    if phase == FAR and (state is None or not state.near):", "    if False:",
     T_WIZARD, "new"),
    ("wizard: a phase that does not exist", WIZARD,
     "    if phase not in PHASES:", "    if False:", T_WIZARD, "new"),
    ("wizard: no picture is not a measurement", WIZARD,
     "    if not pictures:", "    if False:", T_WIZARD, "new"),
    ("wizard: the tap is let go of", WIZARD,
     "    finally:\n        await tap.close()", "    finally:\n        pass",
     T_WIZARD, "new"),
    ("wizard: the frames go a few at a time", WIZARD,
     "        batch = pictures[at : at + FACE_SCORE_BATCH]",
     "        batch = pictures", T_WIZARD, "new"),
    ("wizard: a refusal writes nothing", WIZARD,
     "    if choice.threshold is None:", "    if False:", T_WIZARD, "new"),
    ("wizard: accepting twice writes once", WIZARD,
     "    forget(hass, entry.entry_id)\n    return written",
     "    return written", T_WIZARD, "new"),
    ("wizard: one calibration a door at a time", WIZARD,
     "    if entry.entry_id in running:", "    if False:", T_WIZARD, "new"),
    ("wizard: the turn is given back when one fails", WIZARD,
     "    finally:\n        running.discard(entry.entry_id)",
     "    finally:\n        pass", T_WIZARD, "new"),
    ("audit: the bar never goes under the floor", CALIB,
     "threshold = round(min(max((far_max + middle) / 2, bar, floor), ceiling), 3)",
     "threshold = round(min(max((far_max + middle) / 2, bar), ceiling), 3)",
     T_CALIB, "audit"),
    ("audit: a bar that still raises at a distance is refused", CALIB,
     '    if found["false_alarms_at_threshold"]:', "    if False:",
     T_CALIB, "audit"),
    ("audit: the floor is checked again where it is written", WIZARD,
     "    if not FACE_THRESHOLD_FLOOR <= choice.threshold <= 1.0:",
     "    if False:", T_WIZARD, "audit"),
    ("audit: the peephole is the same one afterwards", WIZARD,
     "    if hass.data.get(DOMAIN, {}).get(entry.entry_id) is not runtime:",
     "    if False:", T_WIZARD, "audit"),
    ("audit: still in always-on video afterwards", WIZARD,
     "    if _mode(hass, entry) != POWER_MODE_AOV:\n        raise CalibrationError(\n            \"the peephole left always-on video during the measurement\"\n        )",
     "    if False:\n        raise CalibrationError(\n            \"the peephole left always-on video during the measurement\"\n        )",
     T_WIZARD, "audit"),
    ("reach: the size the door was measured at is used", WORKER,
     "        detector = engine.Detector(found, (size, size))",
     "        pass", T_FACE, "new"),
    ("reach: the threshold the door was measured at is used", WORKER,
     "        detector = _At(detector, float(threshold))", "        pass",
     T_FACE, "new"),
    ("reach: the size allowlist on the verdict path", WORKER,
     "        if type(size) is not int or size not in SCORE_SIZES:",
     "        if False:", T_FACE, "new"),
    ("reach: the threshold is bounded on the verdict path", WORKER,
     "            type(threshold) not in (int, float)\n"
     "            or not 0.0 <= threshold <= 1.0\n",
     "            False\n", T_FACE, "new"),
    ("reach: the bar is bound before Take asks", WORKER,
     "        return self._detector.faces(frame, threshold=self._threshold)",
     "        return self._detector.faces(frame)", T_FACE, "new"),
    ("reach: look sends what the door measured", ASKING,
     "            pictures, times, light, bars, await _measured_at(hass, runtime, entry)",
     "            pictures, times, light, bars", T_FACE, "new"),
    ("far: two points are needed for a fit", DISTANCE,
     "    if len(kept) < 2:", "    if False:", T_DISTANCE, "new"),
    ("far: a spacing too small to divide by", DISTANCE,
     "        if spacing >= SMALLEST_SPACING and metres > 0.0",
     "        if True", T_DISTANCE, "new"),
    ("far: the residual decides whether a fit is used", DISTANCE,
     "        return self.residual <= WORST_RESIDUAL", "        return True",
     T_DISTANCE, "new"),
    ("far: a bad point moves nothing", DISTANCE,
     "    focal = median(spacing * metres for spacing, metres in kept)",
     "    focal = sum(spacing * metres for spacing, metres in kept) / len(kept)",
     T_DISTANCE, "new"),
    ("far: nothing is said without a fit", DISTANCE,
     "    if fitted is None or not fitted.good:", "    if False:",
     T_DISTANCE, "new"),
    ("far: the edge of the fisheye is refused", DISTANCE,
     "    if eyes_px < SMALLEST_SPACING or out_of_middle > FURTHEST_OUT:",
     "    if False:", T_DISTANCE, "new"),
    ("far: a run is never read off one frame", DISTANCE,
     "    if len(seen) < OVER_FRAMES:", "    if False:", T_DISTANCE, "new"),
    ("far: the last frames, not the first", DISTANCE,
     "    return metres(median(seen[-OVER_FRAMES:]), fitted, out_of_middle)",
     "    return metres(median(seen[:OVER_FRAMES]), fitted, out_of_middle)",
     T_DISTANCE, "new"),
    ("far: the median steadies it, not the mean", DISTANCE,
     "    return metres(median(seen[-OVER_FRAMES:]), fitted, out_of_middle)",
     "    return metres(sum(seen[-OVER_FRAMES:]) / OVER_FRAMES, fitted, out_of_middle)",
     T_DISTANCE, "new"),
    ("far: blank frames do not count towards the few", DISTANCE,
     "    seen = [float(one) for one in spacings if one and one >= SMALLEST_SPACING]",
     "    seen = [float(one) for one in spacings]", T_DISTANCE, "new"),
    ("ask: the setting decides whether anyone is looked at", TRIGGER,
     '        if settings.get("face_enabled"):', "        if True:",
     T_TRIGGER, "new"),
    ("ask: one run at a time for one arrival", TRIGGER,
     "        if self._looking is not None and not self._looking.done():",
     "        if False:", T_TRIGGER, "new"),
    ("ask: a failed run never reaches the clip", TRIGGER,
     "        except Exception:  # noqa: BLE001\n"
     '            _LOGGER.debug("VD1: the recogniser could not be asked", exc_info=True)\n'
     "            return",
     "        except ValueError:\n            return", T_TRIGGER, "new"),
    ("ask: nothing is said when nothing was seen", TRIGGER,
     "            _LOGGER.debug(\"VD1: the recogniser could not be asked\", exc_info=True)\n"
     "            return\n",
     "            _LOGGER.debug(\"VD1: the recogniser could not be asked\", exc_info=True)\n"
     "            verdict = None\n", T_TRIGGER, "new"),
    ("ask: an unload lets go of a run", TRIGGER,
     "        if self._looking is not None:\n            self._looking.cancel()\n"
     "            self._looking = None",
     "        pass", T_TRIGGER, "new"),
    ("models: fetched when the entry is set up", INIT,
     "    _fetch_the_models(hass, entry)", "    pass", T_SETUP2, "new"),
    ("models: a failure never refuses the peephole", INIT,
     "            except Exception as error:  # noqa: BLE001",
     "            except ZeroDivisionError as error:", T_SETUP2, "new"),
    ("models: every one of them, not the first", INIT,
     "        for name in FACE_MODELS:", "        for name in FACE_MODELS[:1]:",
     T_SETUP2, "new"),
    ("who: a photograph of somebody known is not somebody known", NAMING,
     "    return pair[0 if known else 1]", "    return pair[0]",
     T_NAMING, "new"),
    ("who: a resemblance is not a certainty", NAMING,
     "    known = named is not None and named.certain",
     "    known = named is not None", T_NAMING, "new"),
    ("who: no face at all is nobody", NAMING,
     "    if faces < 1:\n        return NOBODY", "    if False:\n        return NOBODY",
     T_NAMING, "new"),
    ("who: an unknown liveness is undecided, not safe", NAMING,
     '        pair = _BY_LIFE["undetermined"]', '        pair = _BY_LIFE["live"]',
     T_NAMING, "new"),
    ("who: the closest wins", NAMING,
     "            if score > best_score:", "            if score < best_score:",
     T_NAMING, "new"),
    ("who: the doubt bar keeps a stranger a stranger", NAMING,
     "    if best is None or best.similarity < doubt:", "    if best is None:",
     T_NAMING, "new"),
    ("who: a vector that cannot be compared is left out", NAMING,
     "            except (ValueError, TypeError):\n                # A stored",
     "            except ZeroDivisionError:\n                # A stored",
     T_NAMING, "new"),
    ("draw: the scale is the two widths", CAMERA,
     "                picture.shape[1] / frame_width,", "                1.0,",
     T_FACE, "new"),
    # Deliberately absent: a row for "frames with no width". The division
    # would fail anyway and `overlay.draw` refuses a non-positive scale,
    # so a guard in the camera proved nothing -- it was removed rather
    # than left as a rule written in two places.
    ("draw: the debug camera says where it is", CAMERA,
     "        self.hass.data.setdefault(FACE_DEBUG_DATA, {})[\n"
     "            self._runtime.coordinator.device_id\n        ] = self",
     "        pass", T_FACE, "new"),
    ("draw: and stops saying so when it goes", CAMERA,
     "        self.hass.data.get(FACE_DEBUG_DATA, {}).pop(\n"
     "            self._runtime.coordinator.device_id, None\n        )",
     "        pass", T_FACE, "new"),
    ("draw: a run really shows the debug camera", ASKING,
     "    camera.show_sighting(", "    _unused = (" , T_FACE, "new"),
    ("draw: a name only for a match it was sure of", ASKING,
     "    if named is not None and named.certain:",
     "    if named is not None:", T_FACE, "new"),
    ("who: the outcome is written into the verdict", ASKING,
     '            "outcome": outcome,', '            "outcome": "nobody",',
     T_FACE, "new"),
    ("audit2: a second person in shot gives no name", WORKER,
     "    if stretch.crowded:\n        return None", "    if False:\n        return None",
     T_FACE, "audit"),
    ("audit2: a resemblance is not published as a person", ASKING,
     '            "person": named.person_id if sure else None,',
     '            "person": None if named is None else named.person_id,',
     T_FACE, "audit"),
    ("audit2: the age is counted from the take", ASKING,
     "        faces, verdict, name, int(pictures[-1].shape[1]), captured",
     "        faces, verdict, name, int(pictures[-1].shape[1]), time.monotonic()",
     T_FACE, "audit"),
    ("audit2: a crowd is not nobody", NAMING,
     "        return SEVERAL if crowded else NOBODY", "        return NOBODY",
     T_NAMING, "audit"),
    ("audit3: a name is only actionable if they were there", ASKING,
     "    sure = outcome == naming.KNOWN_LIVE",
     "    sure = named is not None and named.certain", T_FACE, "audit"),
    ("track: a face put in another's place", WORKER,
     "    if not _unbroken(faces):\n        return None", "    if False:\n        return None",
     T_FACE, "measured"),
    ("track: the jump bar is the bar", WORKER,
     "        if across / size > FURTHEST_JUMP or grew / size > FURTHEST_JUMP:",
     "        if False:", T_FACE, "measured"),
    ("track: the frame beside it must look like it", WORKER,
     "        ) < BESIDE_ITSELF:\n            return None", "        ) < -2.0:\n            return None",
     T_FACE, "measured"),
    ("track: a hole is not one face", WORKER,
     "        if longest and times[at] - times[at - 1] > longest:\n            return False",
     "        if False:\n            return False", T_FACE, "measured"),
    ("track: the vector comes from the largest face", WORKER,
     "    best = max(range(len(faces)), key=lambda at: max(faces[at].box[2], faces[at].box[3]))",
     "    best = 0", T_FACE, "measured"),
    ("audit3: a drawing cannot replace a verdict", ASKING,
     "    except Exception:  # noqa: BLE001\n"
     '        _LOGGER.debug("VD1: nothing could be drawn for debugging", exc_info=True)',
     "    except ZeroDivisionError:\n        pass", T_FACE, "audit"),
    ("audit3: the person store is really reachable", ASKING,
     "    store = await people_.async_store(hass)\n    person = store.person(person_id)",
     "    store = await people_.async_people_store(hass)\n"
     "    person = store.person(person_id)", T_FACE, "audit"),
    ("audit4: the drawn name uses the same gate", ASKING,
     "    if sure and named is not None:", "    if named is not None and named.certain:",
     T_FACE, "audit"),
    ("replay: the size is asked for, not inferred", REPLAY,
     "    found = _SIZE.search(complaint)\n    if found is None:",
     "    found = _SIZE.search(complaint)\n    if False:", T_REPLAY, "audit"),
    ("replay: bytes that are not whole pictures", REPLAY,
     "    if len(raw) % block or not 1 <= len(raw) // block <= most:",
     "    if False:", T_REPLAY, "audit"),
    ("replay: a decode that will not end is killed", REPLAY,
     "        process.kill()\n        await process.wait()", "        pass",
     T_REPLAY, "audit"),
    ("replay: the frames are spread over the clip", REPLAY,
     "    rate = max(most / max(seconds, 1.0), 0.01)", "    rate = 25.0",
     T_REPLAY, "audit"),
    ("clip: the name is one of ours", PANEL_PY,
     "    if not _well_formed(name):\n        connection.send_error(\n"
     '            msg["id"], websocket_api.ERR_INVALID_FORMAT, "not a clip name"\n'
     "        )\n        return\n    root = recorder.root()",
     "    root = recorder.root()", T_PANEL, "new"),
    ("clip: the file is under our own folder", PANEL_PY,
     "def _clip_exists(root: Path, name: str) -> bool:\n    path = root / name\n"
     "    return _inside(root, path) and path.is_file()",
     "def _clip_exists(root: Path, name: str) -> bool:\n    path = root / name\n"
     "    return path.is_file()", T_PANEL, "new"),
    ("name: a doubt lowers an answer and never raises one", NAMING,
     '    if named is not None and not vouched and liveness == "live":\n'
     '        liveness = "undetermined"',
     "    pass", T_FACE, "new"),
    ("reply: whether the named frame was vouched for", WORKER,
     '        "vouched": bool(vouched),', '        "vouched": True,',
     T_FACE, "new"),
    ("reply: a vouch is a yes or a no", PROTOCOL,
     "    if not isinstance(vouched, bool):", "    if False:",
     T_FACE, "new"),
    ("clip: an unvouched frame is not kept as anybody", TRYING,
     "            sighting.vector if sighting.vouched else None,",
     "            sighting.vector,", T_TRYING, "new"),
    ("clip: the score says what size it came off", TRYING,
     '        "face_px": naming.face_px(sighting),', '        "face_px": None,',
     T_TRYING, "new"),
    ("clip: a file never claims to be a door", TRYING,
     '        "caveat": CAVEAT,', '        "caveat": "",', T_TRYING, "new"),
    ("clip: the same gate as the door", TRYING,
     "    sure = outcome == naming.KNOWN_LIVE",
     "    sure = named is not None and named.certain", T_TRYING, "new"),
    ("clip: a refused run is not an answer", TRYING,
     '    if verdict.conditions.get("refused"):', "    if False:",
     T_TRYING, "new"),
    ("wizard: unloading forgets a half measurement", FACE_INIT,
     "        wizard.forget(hass, entry.entry_id)", "        pass",
     T_WIZARD, "new"),
    ("panel: the evidence is not the page's to write", PANEL_PY,
     '        if key == CONF_FACE_CALIBRATION:', "        if False:",
     T_PANEL, "new"),
    ("panel: a hand-set number loses its evidence", PANEL_PY,
     "        if CONF_FACE_THRESHOLD in changes or CONF_FACE_SIZE in changes:\n"
     "            changes[CONF_FACE_CALIBRATION] = None\n",
     "", T_PANEL, "new"),
    ("panel: the threshold has a floor and a ceiling", PANEL_PY,
     "                or not FACE_THRESHOLD_FLOOR <= value <= 1.0\n", "",
     T_PANEL, "new"),
    ("panel: a size is an int and one of ours", PANEL_PY,
     "                type(value) is not int or value not in FACE_SCORE_SIZES",
     "                value not in FACE_SCORE_SIZES", T_PANEL, "new"),
    ("name: the frame it is read from looks live by itself", WORKER,
     "        vouched = liveness.score(stretch.frames[best], faces[best])"
     " >= LIVE_ENOUGH",
     "        vouched = True",
     T_FACE, "new"),
    ("name: a model that throws withholds the name", WORKER,
     '        print(f"face worker: the named frame was not scored:'
     ' {error}",\n              file=sys.stderr)\n        return None',
     '        print(f"face worker: the named frame was not scored:'
     ' {error}",\n              file=sys.stderr)', T_FACE, "new"),
    ("protocol: a time is a number and nothing else", PROTOCOL,
     "    if when is not None and not _number(when):", "    if False:",
     T_FACE, "audit"),
    ("name: the face and not the frame is what must differ", WORKER,
     "    here = _face_of(stretch, best)", "    here = stretch.frames[best]",
     T_FACE, "audit"),
    ("name: never checked against a copy of itself", WORKER,
     "    beside = _beside(engine, stretch, best)\n"
     "    if beside is None:\n        return None",
     "    beside = min(best + 1, len(stretch.frames) - 1)", T_FACE, "new"),
    ("name: a clock saying nothing fails closed", WORKER,
     "    if not step:", "    if False:", T_FACE, "new"),
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(tests: str) -> tuple[int, str]:
    got = subprocess.run(
        [PY, "-m", "pytest", *tests.split(), "-q", "-x", "--no-header", "-p",
         "no:cacheprovider"],
        cwd=BASE, capture_output=True, text=True,
    )
    return got.returncode, (got.stdout or got.stderr).strip().splitlines()[-1]


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    rows = []
    for name, where, before, after, tests, claim in MUTATIONS:
        if only and only not in name:
            continue
        path = BASE / where
        original = path.read_text(encoding="utf-8")
        was = digest(path)
        count = original.count(before)
        if count != 1:
            rows.append((name, claim, "SKIPPED", f"{count} matches, not 1"))
            print(f"!! {name}: {count} matches", flush=True)
            continue
        path.write_text(original.replace(before, after), encoding="utf-8")
        try:
            code, last = run(tests)
        finally:
            path.write_text(original, encoding="utf-8")
            if digest(path) != was:
                raise SystemExit(f"RESTORE FAILED for {where} after {name}")
        # A row naming tests that do not exist exits non-zero as well, and
        # that is not a catch: pytest's 5 is "nothing collected" and 4 is a
        # usage error. One row read `caught` for a whole task that way.
        if code in (4, 5):
            verdict = "BROKEN ROW: no test ran"
        elif code == 0:
            verdict = "GAP: tests still pass"
        else:
            verdict = "caught"
        rows.append((name, claim, verdict, last))
        print(f"{'  ' if verdict == 'caught' else '!!'} {name}: {verdict}"
              f" -- {last}", flush=True)

    print("\n| safeguard | review said | mutation says |")
    print("|---|---|---|")
    for name, claim, verdict, _ in rows:
        print(f"| {name} | {claim} | {verdict} |")
    caught = [r for r in rows if r[2] == "caught"]
    gaps = [r for r in rows if r[2].startswith("GAP")]
    broken = [r for r in rows if r[2].startswith("BROKEN")]
    print(f"\n{len(caught)} of {len(rows)} caught; {len(gaps)} gaps;"
          f" {len(broken)} rows that never ran.")
    return 0



SIGHTINGS = "custom_components/imou_vd1_local/face/sightings.py"
PORTRAIT = "custom_components/imou_vd1_local/portrait.py"
REPLAY_PY = "custom_components/imou_vd1_local/face/replay.py"
WATCHING = "custom_components/imou_vd1_local/face/watching.py"
HTTP_VIEW = "custom_components/imou_vd1_local/http_view.py"
T_WATCH_VIEW = "tests/face/test_watch_view.py"
T_WATCHING = "tests/face/test_watching.py"
T_SIGHTINGS = "tests/face/test_sightings.py"
T_PORTRAIT = "tests/test_portrait.py"
T_PANEL_PY = "tests/test_panel.py"
T_REPLAY_PY = "tests/face/test_replay.py"

DISTANCE = "custom_components/imou_vd1_local/face/distance.py"
SENSOR = "custom_components/imou_vd1_local/sensor.py"
T_FAR = "tests/face/test_distance.py tests/face/test_how_far.py"
T_SENSOR = "tests/test_sensor.py"

MUTATIONS += [
    ("distance: the residual is the gate", DISTANCE,
     "    if fitted is None or not fitted.good:\n        return None",
     "    if fitted is None:\n        return None", T_FAR, "new"),
    ("distance: a face at the fisheye's edge is refused", DISTANCE,
     "    if eyes_px < SMALLEST_SPACING or out_of_middle > FURTHEST_OUT:",
     "    if eyes_px < SMALLEST_SPACING:", T_FAR, "new"),
    ("sighting: only an answer the engine can give is shown", SENSOR,
     "        if name not in VERDICTS:", "        if False:",
     "tests/test_face_sensor.py", "new"),
    ("sighting: a field is what it claims or it is not shown", SENSOR,
     "                if value is not None and (\n"
     "                    type(value) is kind\n"
     "                    if isinstance(kind, type)\n"
     "                    else type(value) in kind\n"
     "                ):",
     "                if value is not None:",
     "tests/test_face_sensor.py", "new"),
    ("sighting: who it was is not written to the database", SENSOR,
     "    _unrecorded_attributes = FACE_PRIVATE",
     "    _unrecorded_attributes = frozenset()",
     "tests/test_face_sensor.py", "audit"),
    ("look: the frame is looked at in columns as well as whole", WORKER,
     "        for part, left in _columns(frame, wide):",
     "        for part, left in ((frame, 0),):", T_FACE, "new"),
    ("look: a face seen twice is one face", WORKER,
     "        if any(_over(box, one) > 0.4 for one in kept):\n            continue",
     "        if False:\n            continue", T_FACE, "new"),
    ("look: the columns cover the whole width", WORKER,
     "        left = int(round(at * (wide - across) / (LOOK_IN - 1)))",
     "        left = 0", T_FACE, "new"),
    ("live: one frame is bounded even where a run is not", FRAMES,
     "                if size > FACE_MAX_BYTES:", "                if False:",
     "tests/face/test_frames.py", "audit"),
    ("live: the tap is closed deliberately", WATCHING,
     "            async with contextlib.aclosing(tap.live()) as door:",
     "            if True:\n                door = tap.live()",
     T_WATCHING, "audit"),
    ("live: it stops when the peephole sleeps", WATCHING,
     "                    if still_awake is not None and not still_awake():\n"
     "                        return", "                    pass",
     T_WATCHING, "audit"),
    ("view: a place refused is a place given back", HTTP_VIEW,
     "    finally:\n        VD1WatchView.running -= 1",
     "    finally:\n        pass", T_WATCH_VIEW, "audit"),
    ("live: never stops before its minimum", WATCHING,
     "    if running < AT_LEAST:\n        return False", "    pass",
     T_WATCHING, "new"),
    ("live: stops once nothing has moved", WATCHING,
     "    return since is None or since > QUIET", "    return False",
     T_WATCHING, "new"),
    ("live: only while the peephole is awake", PANEL,
     "    if not asking.in_always_on_video(hass, entry):\n"
     '        raise LookupError("not in always-on video")',
     "    pass", T_PANEL_PY, "new"),
    ("watch: the clock starts at the first frame", WATCHING,
     "                if began is None:\n                    began = clock.time()",
     "                pass", T_WATCHING, "audit"),
    ("watch: the engine rests as long as it looked", WATCHING,
     "        await asyncio.sleep(min(max(0.0, clock.time() - started), "
     "LONGEST_REST))", "        pass", T_WATCHING, "audit"),
    ("watch: the clip plays at its own speed", WATCHING,
     "                    ahead = began + (when - first) - clock.time()",
     "                    ahead = -1.0", T_WATCHING, "audit"),
    ("watch: the frames' own clock, not a declared rate", WATCHING,
     "            when = None\n"
     "            with contextlib.suppress(asyncio.QueueEmpty):\n"
     "                when = times.get_nowait()",
     "            when = None", T_WATCHING, "audit"),
    ("watch: a box older than the hold is not drawn", WATCHING,
     "                    if clock.time() - state.at <= HOLD\n"
     "                    else []",
     "                    if True\n                    else []",
     T_WATCHING, "audit"),
    ("watch: a replay does not fill the door's queue", CLIENT,
     "            self._watching += 1", "            self._pending += 1",
     T_FACE, "audit"),
    ("watch: a look in flight is let go of, not cancelled", WATCHING,
     "            async with asyncio.timeout(LET_GO):\n"
     "                await asyncio.shield(looker)",
     "            pass", T_WATCHING, "audit"),
    ("watch: the door is not made to wait behind a view", WATCHING,
     '        if getattr(worker, "waiting", 0):', "        if False:",
     T_WATCHING, "audit"),
    ("watch: only so many replays run at once", HTTP_VIEW,
     "        if self.at_once.locked():", "        if False:",
     T_WATCH_VIEW, "audit"),
    ("watch: a signature is not an admin", HTTP_VIEW,
     "        if user is None or not user.is_admin:",
     "        if user is None:", T_WATCH_VIEW, "audit"),
    ("watch: a giant frame is refused before it is decoded", WATCHING,
     "    if high > TALLEST:", "    if False:", T_WATCHING, "audit"),
    ("reply: a box has corners on a screen", PROTOCOL,
     "            if any(abs(one) > MAX_FACE for one in row[:4]):",
     "            if False:", T_FACE, "audit"),
    ("watch: the name is one of ours before it is a url", PANEL,
     '    if entry is None or not _well_formed(msg["name"]):',
     "    if entry is None:", T_PANEL_PY, "new"),
    ("watch: the file is under our own folder", PANEL,
     "    root = recorder.root()\n"
     "    if not await hass.async_add_executor_job(_clip_exists, root, name):\n"
     "        raise LookupError(name)",
     "    root = recorder.root()", T_PANEL_PY, "audit"),
    ("watch: watching is admin work", PANEL,
     "@websocket_api.require_admin\n@websocket_api.websocket_command(\n"
     '    {\n        vol.Required("type"): f"{DOMAIN}/face/watch",',
     "@websocket_api.websocket_command(\n"
     '    {\n        vol.Required("type"): f"{DOMAIN}/face/watch",',
     T_PANEL_PY, "new"),
    ("watch: the newest frame, never a backlog", WATCHING,
     "        state.woken.clear()", "        pass", T_WATCHING, "new"),
    ("watch: a worker that cannot look leaves a video", WATCHING,
     "        except Exception:  # noqa: BLE001\n"
     '            # A worker that cannot look leaves the last boxes standing and',
     "        except ZeroDivisionError:\n"
     '            # A worker that cannot look leaves the last boxes standing and',
     T_WATCHING, "new"),
    ("watch: ffmpeg is told to invent no frames", WATCHING,
     '        "-fps_mode", "passthrough",\n', "", T_WATCHING, "new"),
    ("clip: ffmpeg is told to invent no frames", REPLAY_PY,
     '        "-fps_mode", "passthrough",\n', "", T_REPLAY_PY, "new"),
    ("clip: a window at the clip's own rate", REPLAY_PY,
     '        "-vf", f"scale={FACE_TAP_WIDTH}:-2,showinfo",\n'
     '        "-frames:v", str(max(1, int(most))),',
     '        "-vf", f"fps=6,scale={FACE_TAP_WIDTH}:-2,showinfo",\n'
     '        "-frames:v", str(max(1, int(most))),', T_REPLAY_PY, "new"),
    ("clip: the times of a window are the clip's own", REPLAY_PY,
     "    times = [start + one for one in said_times(complaint)]",
     "    times = [start + at / 25.0 for at in range(len(raw) // 100)]",
     T_REPLAY_PY, "new"),
    ("clip: an undated picture is refused", REPLAY_PY,
     "    if len(times) < len(frames):", "    if False:", T_REPLAY_PY, "new"),
    ("clip: the window is where the face was largest", TRYING,
     "    start = max(0.0, times[biggest] - FACE_LOOK_SECONDS)",
     "    start = 0.0", T_TRYING, "new"),
    ("clip: a sweep that failed still gives an answer", TRYING,
     "    except Exception:  # noqa: BLE001\n"
     '        _LOGGER.debug("VD1: a clip could not be swept", exc_info=True)\n'
     "        return spread, times",
     "    except ZeroDivisionError:\n        return spread, times",
     T_TRYING, "new"),
    ("sighting: who it was never reaches the bus", TRIGGER,
     "                    if key not in FACE_PRIVATE",
     "                    if True", "tests/test_trigger.py", "audit"),
    ("sighting: nothing enormous is kept for ever", SENSOR,
     "                kept = _bounded(value)\n"
     "                if kept is not None:\n"
     "                    said[key] = kept",
     "                said[key] = value",
     "tests/test_face_sensor.py", "audit"),
    ("sighting: another door is another sensor", SENSOR,
     '        if data.get("entry_id") != self._entry_id:\n            return\n'
     '        name = data.get("name")',
     '        name = data.get("name")',
     "tests/test_face_sensor.py", "new"),
    ("sensor: nothing is reported with no fit behind it", SENSOR,
     "        return super().available and self._fit() is not None",
     "        return super().available", T_SENSOR, "new"),
    ("page: a household's eyes are not everybody's", PANEL,
     "    if admin or not isinstance(fit, dict):", "    if True:",
     T_PANEL_PY, "audit"),
    ("distance: nonsense is at the edge, not in the middle", DISTANCE,
     "    if not isfinite(share):\n        return 1.0",
     "    pass", T_FAR, "audit"),
    ("page: a stand is a number the schema insists on", PANEL,
     '        vol.Required("near_metres"): vol.Coerce(float),',
     '        vol.Required("near_metres"): object,', T_PANEL_PY, "new"),
    ("page: fitting a distance is admin work", PANEL,
     "@websocket_api.require_admin\n@websocket_api.websocket_command(\n"
     '    {\n        vol.Required("type"): f"{DOMAIN}/face/calibrate/distance",',
     "@websocket_api.websocket_command(\n"
     '    {\n        vol.Required("type"): f"{DOMAIN}/face/calibrate/distance",',
     T_PANEL_PY, "new"),
    ("run: thinned by the strictest bar, not the loosest", WORKER,
     "            header[\"times\"], min(engine.landmark_step, bars.stir_step)",
     "            header[\"times\"], engine.landmark_step", T_FACE, "audit"),
    ("run: only frames the detector read are described", WORKER,
     "    stretch = take.settled_part.detected",
     "    stretch = take.settled_part", T_FACE, "audit"),
    ("run: a quick stream has every second box carried", WORKER,
     "    return 2 if step * 2 <= widest else 1", "    return 1",
     T_FACE, "new"),
    ("run: a slow stream is asked about every frame", WORKER,
     "    return 2 if step * 2 <= widest else 1", "    return 2",
     T_FACE, "new"),
    ("run: a clock that says nothing asks about every frame", WORKER,
     "    if not step > 0:\n        return 1", "    pass", T_FACE, "new"),
    ("reply: the eyes of every frame, not just the named one", WORKER,
     '        "spacings": [round(_apart(one.landmarks), 1) '
     "for one in stretch.faces],",
     '        "spacings": [],', T_FACE, "new"),
    ("reply: a spacing is a number inside the picture", PROTOCOL,
     "        or not all(\n            _number(one) and 0.0 <= one <= MAX_FACE "
     "for one in spacings\n        )",
     "        or False", T_FACE, "new"),
    ("sighting: a face called a fake is never enrolled", SIGHTINGS,
     "    if held.outcome in ACCUSED:\n        return \"spoof\"",
     "    if False:\n        return \"spoof\"", T_PANEL_PY, "new"),
    ("sighting: a run that bound nobody names nobody", SIGHTINGS,
     "    if held.vector is None:\n        return \"unbound\"",
     "    if False:\n        return \"unbound\"", T_PANEL_PY, "new"),
    ("sighting: nobody has to ask for it to be let go of", SIGHTINGS,
     "        async_call_later(hass, HELD_SECONDS + 1.0, drop)", "        pass",
     T_SIGHTINGS, "audit"),
    ("sighting: whatever looks next finds it swept", SIGHTINGS,
     "    _sweep(holding, _now())\n    if not isinstance(token, str):",
     "    if not isinstance(token, str):", T_SIGHTINGS, "audit"),
    ("sighting: a token is for the door that made it", SIGHTINGS,
     "    if held.entry_id != entry_id:", "    if False:",
     T_SIGHTINGS, "new"),
    ("sighting: held only while somebody is looking", SIGHTINGS,
     "    if held.until <= _now():", "    if False:", T_SIGHTINGS, "new"),
    ("sighting: only so many are held at once", SIGHTINGS,
     "    while len(holding) >= MOST_HELD:", "    while False:",
     T_SIGHTINGS, "new"),
    ("sighting: a still too big to hold is refused", SIGHTINGS,
     "    if len(image) > BIGGEST:", "    if False:", T_SIGHTINGS, "new"),
    ("gate: the frame kept is the face that was judged", PORTRAIT,
     "        if must_match is not None:", "        if False:",
     T_PANEL_PY, "new"),
    ("page: naming a face is admin work, like a file", PANEL,
     "@websocket_api.require_admin\n@websocket_api.websocket_command(\n"
     "    {\n        vol.Required(\"type\"): f\"{DOMAIN}/people/photo/from_sighting\",",
     "@websocket_api.websocket_command(\n"
     "    {\n        vol.Required(\"type\"): f\"{DOMAIN}/people/photo/from_sighting\",",
     T_PANEL_PY, "new"),
    ("clip: the still is asked for at the named moment", REPLAY_PY,
     "        \"-ss\", f\"{when:.3f}\",", "        \"-ss\", \"0\",",
     T_REPLAY_PY, "new"),
    ("clip: a moment that is not a moment is refused", REPLAY_PY,
     "    if not 0.0 <= when <= LONGEST or when != when:", "    if False:",
     T_REPLAY_PY, "new"),
]


VERDICT = "custom_components/imou_vd1_local/vision/verdict.py"
SCREEN = "custom_components/imou_vd1_local/vision/screen.py"
T_S = "tests/vision/test_screen.py"
FOLLOW = "custom_components/imou_vd1_local/vision/follow.py"
TAKE = "custom_components/imou_vd1_local/vision/take.py"
T_F = "tests/vision/test_follow.py"
T_T = "tests/vision/test_take.py"
T_B = "tests/vision/test_follow.py tests/vision/test_take.py"

MUTATIONS += [
    ("carry: a sliver is not a face", FOLLOW,
     "        if max(box[2], box[3]) / min(box[2], box[3]) > WIDEST_SHAPE:",
     "        if False:", T_F, "audit"),
    ("read: the landmark measures get the detections", VERDICT,
     "        \"micro_motion\": micro_motion(spot.faces, spot.times),\n"
     "        \"parallax\": parallax(spot.faces, spot.times),",
     "        \"micro_motion\": micro_motion(take.faces, take.times),\n"
     "        \"parallax\": parallax(take.faces, take.times),",
     "tests/vision/test_verdict.py", "audit"),
    ("name: a run with no name is not doubted", NAMING,
     "    if named is not None and not vouched", "    if not vouched",
     T_FACE, "audit"),
    ("beat: too few rates to pick the loudest", SCREEN,
     "    if count < _FEWEST_RATES:", "    if False:", T_S, "new"),
    ("beat: the rim must be able to witness", SCREEN,
     "    if swing < _LEAST_WITNESS * floor:", "    if False:", T_S, "new"),
    ("beat: the rim is what parts a panel from a lamp", SCREEN,
     "        max(0.0, min(found, alone)),", "        max(0.0, found),",
     T_S, "new"),
    ("beat: the corridor is read a whole box out", SCREEN,
     "_AROUND = 1.0", "_AROUND = 0.25", T_S, "new"),
    ("beat: patches pinned at an end of the scale", SCREEN,
     "    if steady < _LEAST_STABLE or not (held.any() and beside.any()):",
     "    if not (held.any() and beside.any()):", T_S, "new"),
    ("beat: a face with no corridor beside it", SCREEN,
     "    if not is_face.any() or outside.sum() < is_face.sum():",
     "    if not is_face.any():", T_S, "new"),
    ("read: the stirring is gated on the clock it read", VERDICT,
     "and spot.step is not None\n        and spot.step <= bars.stir_step",
     "and take.step is not None\n        and take.step <= bars.stir_step",
     "tests/vision/test_verdict.py", "audit"),
    ("carry: the appearance bar", FOLLOW,
     "found.held < HOLDS", "found.held < -2.0", T_B, "new"),
    ("carry: the wall of the search", FOLLOW,
     "or found.at_the_wall:", "or False:", T_F, "new"),
    ("carry: the way back", FOLLOW,
     "if returned > RETURNS:", "if False:", T_B, "new"),
    ("carry: the reach in frames", FOLLOW,
     "if self._since > REACH:", "if False:", T_B, "new"),
    ("carry: the reach on the clock", FOLLOW,
     "if not self._when <= float(when) <= self._when + SINCE:",
     "if False:", T_F, "new"),
    ("carry: no track on the every-frame path", TAKE,
     "if face is not None and every > 1",
     "if face is not None and every > 0",
     "tests/vision/test_take.py tests/face/test_client.py", "new"),
    ("carry: every must be at least one", TAKE,
     "if every < 1:", "if False:", T_T, "new"),
    ("carry: landmarks get only the detections", TAKE,
     "if not isinstance(face, Carried)", "if True", T_T, "new"),
    ("fetch: the add-on's machine asks for the onnx too", FETCH,
     "    if faces_possible(hass):\n        return True",
     "    if False:\n        return True", T_FETCH, "new"),
    ("addon: no add-on means our own worker", CLIENT,
     "if await self._attach():", "if True:", T_FACE, "new"),
    ("addon: broken mid-answer is asked again", CLIENT,
     "return _Broken(f\"the add-on's worker stopped answering ({error})\")",
     "return _Refusal(f\"the add-on's worker stopped answering ({error})\")",
     T_FACE, "new"),
    ("addon: the engine is named on the verdict", CLIENT,
     'conditions={**verdict.conditions, "engine": engine}',
     "conditions=verdict.conditions", T_FACE, "new"),
    ("addon: the worker names its engine", WORKER,
     '"engine": _engine_of(models),', '"engine": None,', T_FACE, "new"),
    ("addon: only a known engine is believed", PROTOCOL,
     "if data not in ENGINES:", "if False:", T_FACE, "new"),
    ("addon: the socket is the door's own and nobody else's", CLIENT,
     "            path.chmod(0o600)", "            path.chmod(0o666)",
     T_FACE, "new"),
    ("addon: a name another door answers behind is left alone", CLIENT,
     "            if path.exists() and not _answering(path):",
     "            if path.exists():", T_FACE, "new"),
    ("addon: the first look waits for the add-on to call", CLIENT,
     "                async with asyncio.timeout(self._first_call):",
     "                async with asyncio.timeout(0):", T_FACE, "new"),
    ("addon: a wedged add-on is left alone", CLIENT,
     "        if self._waved_off():\n            return False",
     "        if False:\n            return False", T_FACE, "new"),
    ("addon: closing ends the exchange", CLIENT,
     "if self._attached and self._streams is not None:", "if False:",
     T_FACE, "new"),
    ("addon: the greeting carries the engine", WORKER,
     'confinement["engine"] = _expects(Path(models) / DETECTOR / ONNX_FILE)',
     'confinement.pop("engine", None)', T_FACE, "new"),
    ("addon: the expected engine is worked out", WORKER,
     'return "onnxruntime" if onnx.is_file() else "numpy"',
     'return "numpy"', T_FACE, "new"),
    ("addon: the attach window fits a cold start", CLIENT,
     "ADDON_TIMEOUT = 5.0", "ADDON_TIMEOUT = 2.0", T_FACE, "new"),
    ("addon: faces are not offered without a Supervisor", STORE,
     "        return faces_possible(self._hass)", "        return True",
     "tests/test_store.py tests/test_setup.py tests/test_panel.py", "new"),
    ("addon: refusing the offer installs nothing", FLOW,
     "            if not user_input.get(CONF_INSTALL_ADDON):",
     "            if False:", T_ADDON, "new"),
    ("addon: nothing is installed without being asked", FLOW,
     "                return await self.async_step_face_addon()",
     "                return await self.async_step_install_addon()",
     T_ADDON, "new"),
    ("greet: Home Assistant checks what answered the socket", GREETING,
     '    if not hmac.compare_digest(theirs, _mac(secret, b"addon", asked, answered)):',
     "    if False:", T_GREETING, "new"),
    ("greet: the add-on checks who is asking", GREETING,
     '    if not hmac.compare_digest(theirs, _mac(secret, b"core", asked, answered)):',
     "    if False:", T_GREETING, "new"),
    ("greet: an answer is not the other answer", GREETING,
     "    return hmac.new(secret, who + b\":\" + asked + answered, sha256).digest()",
     "    return hmac.new(secret, asked + answered, sha256).digest()",
     T_GREETING, "new"),
    ("greet: a short read is not an answer", GREETING,
     "    if len(said) != how_many:", "    if False:", T_GREETING, "new"),
    ("greet: a secret too short to be one is refused", GREETING,
     "    if len(held) < SHORTEST:", "    if False:", T_GREETING, "new"),
    ("greet: the secret is readable by nobody else", GREETING,
     "os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600",
     "os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644", T_GREETING, "new"),
    ("greet: the caller is proved before a worker is started", LISTEN,
     "                if not await _proved(link):", "                if False:",
     T_LISTEN, "new"),
    ("greet: no secret yet means nobody is served", LISTEN,
     "            f\"no secret to prove anybody by yet ({error}). Home Assistant \"\n"
     "            \"writes it the first time it asks for a worker.\"\n        )\n        return False",
     "            f\"no secret ({error})\"\n        )\n        return True",
     T_LISTEN, "new"),
    ("bar: too little is measured as nothing", CALIBRATE,
     "    if len(same) < ENOUGH_PAIRS or len(others) < ENOUGH_PAIRS:",
     "    if False:", T_CALIBRATE, "new"),
    ("bar: a door where the two overlap measures nothing", CALIBRATE,
     "    if household <= doubt:", "    if False:", T_CALIBRATE, "new"),
    ("bar: never below what the model itself claims", CALIBRATE,
     "    doubt = max(strangers, published)", "    doubt = strangers",
     T_CALIBRATE, "new"),
    ("bar: two faces at once are two people", CALIBRATE,
     "            for ref in enrolled[whose]:\n                    negatives.append",
     "            for ref in []:\n                    negatives.append",
     T_CALIBRATE, "new"),
    ("bar: a track that resembles nobody is left out", CALIBRATE,
     "        if whose is not None and best >= label_at:",
     "        if whose is not None:", T_CALIBRATE, "new"),
    ("bar: a jump is not one track", CALIBRATE,
     "                    if _overlap(box, was) > ONE_TRACK:",
     "                    if True:", T_CALIBRATE, "new"),
    ("bar: the page may not write the evidence", PANEL,
     "        if key in (CONF_FACE_CALIBRATION, CONF_FACE_NAMING_CALIBRATION):",
     "        if key == CONF_FACE_CALIBRATION:", T_PANEL_PY, "new"),
    ("bar: a bar set by hand clears its proof", PANEL,
     '        if {"face_certain", "face_doubt"} & changes.keys():',
     "        if False:", T_PANEL_PY, "new"),
    ("bar: bars the page would refuse are never written", WIZARD,
     "    if not 1 <= bars.doubt < bars.certain <= 100:", "    if False:",
     T_WIZARD, "new"),
    ("bar: a refused measurement is not accepted", WIZARD,
     "    if not bars.measured:", "    if False:", T_WIZARD, "new"),
    ("bar: a bar is never kept lower than it was measured", CALIBRATE,
     "    return min(100, max(1, math.ceil(cosine * 100)))",
     "    return min(100, max(1, int(round(cosine * 100))))",
     T_CALIBRATE, "new"),
    ("say: a name earned once is carried along the walk", PANEL,
     "                wants.append((share, at, which, name, when))",
     "                pass", T_PANEL_PY, "new"),
    ("say: a name is not carried for ever", PANEL,
     "        before = [one for one in remembered if now - one[2] <= FACE_NAME_HOLD]",
     "        before = list(remembered)", T_PANEL_PY, "new"),
    ("say: the hold runs from the last real match", PANEL,
     "            (list(row[:4]), found[at], earned.get(at, now))",
     "            (list(row[:4]), found[at], now)", T_PANEL_PY, "new"),
    ("say: a photograph lends its name to nobody", PANEL,
     "            if found[at] is not None and row[5] >= FACE_LIVE_ENOUGH",
     "            if found[at] is not None", T_PANEL_PY, "new"),
    ("say: one remembered name goes to one face", PANEL,
     "        if found[at] is not None or which in claimed or name in taken:",
     "        if found[at] is not None:", T_PANEL_PY, "new"),
    ("say: a name is not carried to another box", PANEL,
     "            if share > FACE_NAME_OVERLAP:",
     "            if True:", T_PANEL_PY, "new"),
    ("name: every frame a name is read from is vouched for", WORKER,
     "            if liveness.score(frames[at], faces[at]) < LIVE_ENOUGH:\n"
     "                continue",
     "            pass", "tests/face/test_client.py", "new"),
    ("name: a first read nothing vouched for is read alone", WORKER,
     "    if not vouched:\n        return out", "    if False:\n        return out",
     "tests/face/test_client.py", "new"),
    ("name: the read the swap check paid for is reused", WORKER,
     "            vector = read.get(at)", "            vector = None",
     "tests/face/test_client.py", "new"),
    ("name: every read travels, not just the first", WORKER,
     '        "vectors": reads,', '        "vectors": reads[:1],',
     "tests/face/test_client.py tests/face/test_look.py", "new"),
    ("look: a name is read across the whole run, not the settled part", WORKER,
     "    wider = _widest_track(engine, take.detected, settled)",
     "    wider = settled", "tests/face/test_client.py", "new"),
    ("look: the name is decided in the judged frames", WORKER,
     "    stretch = settled\n"
     "    wider = _widest_track(engine, take.detected, settled)",
     "    stretch = wider = _widest_track(engine, take.detected, settled)",
     "tests/face/test_client.py", "new"),
    ("look: a hole is allowed at the stricter of the two steps", WORKER,
     "    step = min(\n        one for one in (whole.step, settled.step) if one\n"
     "    ) if (whole.step or settled.step) else None",
     "    step = whole.step", "tests/face/test_client.py", "new"),
    ("look: a longer look that breaks keeps the settled part", WORKER,
     "    if whole.crowded or not _unbroken(whole.faces, whole.times, step):\n"
     "        return settled",
     "    pass", "tests/face/test_client.py", "new"),
    ("look: the reads are spread over the run", WORKER,
     "    later = [at for at in _spread(engine, stretch, most, best) if at not in read]",
     "    later = sorted(range(len(faces)),"
     " key=lambda at: -_worth_reading(engine, faces[at]))",
     "tests/face/test_client.py", "new"),
    ("turn: a name is read off the squarest face, not the widest", WORKER,
     "    return wide * math.cos(math.radians(engine.turn_of(face.landmarks)))",
     "    return wide", "tests/face/test_client.py", "new"),
    ("turn: the name is read from its own column", PANEL,
     "        name = row[FACE_BOX_NAME] if len(row) > FACE_BOX_NAME else None",
     "        name = row[6] if len(row) > 6 else None",
     T_PANEL_PY, "new"),
    ("turn: read along the face's own eye line", MOTION,
     "    swung = float((nose - middle) @ along) / (apart * apart)",
     "    swung = float((nose - middle)[0]) / apart",
     "tests/vision/test_motion.py", "new"),
    ("turn: read in units of the eyes' spacing", MOTION,
     "    return float(np.degrees(np.arctan(swung / NOSE_FORWARD)))",
     "    return float(np.degrees(np.arctan(swung * apart / NOSE_FORWARD)))",
     "tests/vision/test_motion.py", "new"),
    ("turn: five points that are not five points read nothing", MOTION,
     "    if points.shape != (5, 2) or not np.isfinite(points).all():\n"
     "        return 0.0",
     "    if False:\n        return 0.0", "tests/vision/test_motion.py", "new"),
    ("turn: eyes that fall on each other read nothing", MOTION,
     "    if apart <= 0.0:\n        return 0.0",
     "    if False:\n        return 0.0", "tests/vision/test_motion.py", "new"),
    ("turn: a turn no face could be at is refused", PROTOCOL,
     "            if not -90.0 <= row[6] <= 90.0:\n"
     '                raise ProtocolError(f"not a turn: {row[6]!r:.40}")',
     "            pass", "tests/face/test_protocol.py", "new"),
    ("turn: a box that stops short is refused", PROTOCOL,
     "            or len(row) != width", "            or len(row) > width",
     "tests/face/test_protocol.py", "new"),
    ("name: the budget counts reads paid for, not reads kept", WORKER,
     "                if taken >= max(0, most - 2):\n                    break",
     "                pass", "tests/face/test_client.py", "new"),
    ("name: only so many frames are even considered", WORKER,
     "    for at in free + later[: most * LOOKED_AT]:",
     "    for at in free + later:", "tests/face/test_client.py", "new"),
    ("name: a read is tied to the face in the box", WORKER,
     "            if engine.similarity(read[best], vector) < SAME_READ:\n"
     "                continue",
     "            pass", "tests/face/test_client.py", "new"),
    ("name: the face in the box resembles whoever is named", NAMING,
     "    if best is None or best.similarity < doubt or first < doubt:",
     "    if best is None or best.similarity < doubt:",
     "tests/face/test_naming.py", "new"),
    ("name: an unjudged read never carries a name to certainty", NAMING,
     "                    certain=score >= certain\n"
     "                    and float(median(weighed)) >= certain,",
     "                    certain=score >= certain,",
     "tests/face/test_naming.py", "new"),
    ("name: the judged reads travel first", WORKER,
     "    kept = [one for one, was in zip(out, judged, strict=True) if was]",
     "    kept = list(out)", "tests/face/test_client.py", "new"),
    ("name: a clock that is missing on either side fails closed", WORKER,
     "    if not whole.step or not settled.step:\n        return settled",
     "    pass", "tests/face/test_client.py", "new"),
    ("name: a gap that is not forward is a broken track", WORKER,
     "        if not 0.0 < gap <= longest:", "        if gap > longest:",
     "tests/face/test_client.py", "new"),
    ("name: the middle answer is taken, not the best", NAMING,
     "            score = float(median(scores))",
     "            score = float(max(scores))",
     "tests/face/test_naming.py tests/face/test_look.py", "new"),
    ("name: a slow engine is not asked for five reads", WORKER,
     '    return MOST_VECTORS if _engine_of(models) == "onnxruntime" else 2',
     "    return MOST_VECTORS", "tests/face/test_client.py", "new"),
    ("name: the frames are read largest face first", WORKER,
     "        pick = max(range(start, min(end, count)), key=lambda at: worth[at])",
     "        pick = min(range(start, min(end, count)), key=lambda at: worth[at])",
     "tests/face/test_client.py", "new"),
    ("look: the window follows a face the door would believe", TRYING,
     "    worth = [at for at in seen if rows[at].score >= bar]",
     "    worth = list(seen)", T_TRYING, "new"),
    ("look: a sweep that saw nothing centres on nothing", TRYING,
     "    else:\n        return spread, times",
     "    else:\n        biggest = 0", T_TRYING, "new"),
    ("look: a sweep that believed nothing takes the surest box", TRYING,
     "        biggest = max(seen, key=lambda at: (rows[at].score, rows[at].face_px))",
     "        biggest = max(seen, key=lambda at: rows[at].face_px)",
     T_TRYING, "new"),
    ("look: the picture is drawn on the frame the face was found in", TRYING,
     "            np.asarray(frames[_frame_at(frames, times, sighting.at)]),",
     "            np.asarray(frames[-1]),", T_TRYING, "new"),
    ("look: an instant nobody gave draws the newest frame", TRYING,
     "    if when is None or not both:\n        return -1",
     "    if when is None or not both:\n        return 0", T_TRYING, "new"),
    ("bar: inverted bars are read closed", ASKING,
     "    return max(certain, doubt), doubt", "    return certain, doubt",
     "tests/face/test_look.py", "new"),
    ("bar: the upper bar clears the worst stranger", CALIBRATE,
     "    if household <= doubt or household <= worst:",
     "    if household <= doubt:", T_CALIBRATE, "new"),
    ("bar: only faces the spoof model vouched for", WIZARD,
     "                    if row[5] >= FACE_LIVE_ENOUGH",
     "                    if True", T_WIZARD, "new"),
    ("bar: a lost batch leaves a hole, not a join", WIZARD,
     "                seen.extend([] for _ in batch)\n                continue",
     "                continue", T_WIZARD, "new"),
    ("say: the namer waits until there is a face", WORKER,
     "        if kept and namer is None:", "        if namer is None:",
     T_FACE, "new"),
    ("say: a look asks for no more than can be answered", CLIENT,
     "            if len(frames) > FACE_MOST_WATCHED:", "            if False:",
     T_FACE, "new"),
    ("say: a face nobody knows is unknown, not nameless", PANEL,
     '            lines = [(name or "UNKNOWN", shade)]\n        elif live < FACE_LIVE_ENOUGH:',
     '            lines = [(name or "", shade)]\n        elif live < FACE_LIVE_ENOUGH:',
     T_PANEL_PY, "new"),
    ("say: a face the spoof model refuses is red and says fake", PANEL,
     '            lines = [("FAKE", shade), (name or "UNKNOWN", shade)]',
     '            lines = [(name or "UNKNOWN", shade)]', T_PANEL_PY, "new"),
    ("say: a face that could not be weighed is not a living one", PANEL,
     "        if live < 0.0:", "        if False:", T_PANEL_PY, "new"),
    ("say: only a certain match is named", ASKING,
     "        if found is not None and found.certain:",
     "        if found is not None:", "tests/face/test_look.py", "new"),
    ("say: a face with no vector is nobody, not a stranger", ASKING,
     "        if not len(vector):\n            continue",
     "        if False:\n            continue", "tests/face/test_look.py", "new"),
    ("door: the socket is opened before the engine is", DOORWAY,
     "    hass.data[DATA] = (path, listening)",
     "    hass.data[DATA] = None", T_DOORWAY, "new"),
    ("door: a call already queued is not thrown away", DOORWAY,
     "    if hass.data.get(DATA) is not None:\n        return",
     "    if False:\n        return", T_DOORWAY, "new"),
    ("door: the socket is the door's own", DOORWAY,
     "            path.chmod(0o600)", "            path.chmod(0o666)",
     T_DOORWAY, "new"),
    ("door: a name something answers behind is left alone", DOORWAY,
     "        if path.exists() and not answering(path):",
     "        if path.exists():", T_DOORWAY, "new"),
    ("door: handing it over gives it up for good", DOORWAY,
     "    del hass.data[DATA]", "    pass", T_DOORWAY, "new"),
    ("door: only this path's socket is handed over", DOORWAY,
     "    if waiting is None or waiting[0] != path:",
     "    if waiting is None:", T_DOORWAY, "new"),
    ("door: the worker takes the socket already open", CLIENT,
     "        if (early := doorway.taken(self._hass, path)) is not None:",
     "        if False:", T_DOORWAY, "new"),
    ("addon: the name is not the proof, the repository is", SUPERVISOR,
     '        if (getattr(addon, "repository", "") or "") != ours:',
     "        if False:", T_ADDON, "new"),
]


if __name__ == "__main__":
    raise SystemExit(main())
