"""One mutation at a time, for the gate: apply, run, restore, prove restore.

Kept out of the integration; delete after use. Each round reads the file,
checks the mutation really changed it, runs the tests named for it, puts the
original back and compares its digest with the one taken before.

Separate from ``_mutate.py`` on purpose: that table belongs to another task
running in this same checkout, and overwriting it would take somebody else's
work with it.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PY = str(BASE / ".venv/bin/python")

CHARGE = "custom_components/imou_vd1_local/charge.py"
STREAM = "custom_components/imou_vd1_local/local_stream.py"
RECORDER = "custom_components/imou_vd1_local/recorder.py"
PUSH = "custom_components/imou_vd1_local/push.py"
VIEW = "custom_components/imou_vd1_local/http_view.py"
CAMERA = "custom_components/imou_vd1_local/camera.py"
SWITCH = "custom_components/imou_vd1_local/switch.py"

T_GATE = "tests/test_charge.py"
T_REC = "tests/test_recorder.py"
T_PUSH = "tests/test_push.py"

# (name, file, before, after, tests)
MUTATIONS = [
    # -- the rule the whole file exists to hold
    (
        "gate: not knowing is read as being on charge",
        CHARGE,
        "        if self._charging:",
        "        if self._charging is not False:",
        [T_GATE],
    ),
    (
        "gate: a battery value nobody recorded is read as charging",
        CHARGE,
        "        said = meanings.get(value)",
        "        said = meanings.get(value, True)",
        [T_GATE],
    ),
    (
        "gate: a flag is read as the number somebody recorded",
        CHARGE,
        "        if isinstance(value, bool):\n",
        "        if False:\n",
        [T_GATE],
    ),
    (
        "gate: a row that says nothing is read as saying no",
        CHARGE,
        "        if said is not None:\n            answer = False",
        "        answer = False",
        [T_GATE],
    ),
    (
        "gate: one battery saying no outweighs one saying yes",
        CHARGE,
        "        if said:\n            return True",
        "        if said:\n            answer = True",
        [T_GATE],
    ),
    (
        "gate: a supply change keeps yesterday's belief",
        CHARGE,
        "            self._charging = None\n",
        "            pass\n",
        [T_GATE],
    ),
    (
        "gate: a power message is not recognised as one",
        CHARGE,
        "        if not msg_type.startswith(POWER_PREFIX):\n            return False",
        "        if True:\n            return False",
        [T_GATE, T_PUSH],
    ),
    # -- the measured half
    (
        "gate: one empty run is enough to shut the peephole out",
        CHARGE,
        "        if self._failures < GATE_FAILURES:\n            return",
        "        if False:\n            return",
        [T_GATE],
    ),
    (
        "gate: it never opens again on its own",
        CHARGE,
        "        left = self._shut_until - self._clock()",
        "        left = GATE_SHUT_FOR",
        [T_GATE],
    ),
    (
        "gate: a picture does not forget the failures before it",
        CHARGE,
        '            _LOGGER.debug("VD1: pictures again, the peephole is asked of as usual")\n'
        "        self._failures = 0\n",
        '            _LOGGER.debug("VD1: pictures again, the peephole is asked of as usual")\n',
        [T_GATE],
    ),
    (
        "gate: the shutting is announced on every single refusal",
        CHARGE,
        "        if not already:",
        "        if True:",
        [T_GATE],
    ),
    # -- what may be written into a log
    (
        "gate: a value that could be a token is written into the log",
        CHARGE,
        '    if isinstance(value, str):\n        return "text"',
        "    if isinstance(value, str):\n        return value",
        [T_GATE],
    ),
    (
        "gate: a number of any size is written down as itself",
        CHARGE,
        "    if isinstance(value, int) and -PLAIN_NUMBERS < value < PLAIN_NUMBERS:",
        "    if isinstance(value, int):",
        [T_GATE],
    ),
    (
        "gate: a name off the wire goes into the log as it came",
        CHARGE,
        '    return "".join(letter if letter in NAME_LETTERS else "?" for letter in text)',
        "    return str(name)",
        [T_GATE],
    ),
    (
        "gate: a report is written down every single minute",
        CHARGE,
        "        if seen in self._shapes:\n            return",
        "        if False:\n            return",
        [T_GATE],
    ),
    (
        "gate: the shapes remembered grow without bound",
        CHARGE,
        "        if len(self._shapes) >= MAX_SHAPES:\n            self._shapes.clear()",
        "        if False:\n            self._shapes.clear()",
        [T_GATE],
    ),
    (
        "gate: a shape too deep is followed all the way down",
        CHARGE,
        '    if depth >= MAX_DEPTH:\n        return "..."',
        '    if False:\n        return "..."',
        [T_GATE],
    ),
    # -- the watchdog that was missing
    (
        "stream: a run that never produced a picture is left for the next viewer",
        STREAM,
        "                if waited <= STARTUP_BUDGET:\n                    continue",
        "                if True:\n                    continue",
        [T_GATE],
    ),
    (
        "stream: a slow start is torn down before its budget is up",
        STREAM,
        "                if waited <= STARTUP_BUDGET:",
        "                if waited <= 0:",
        [T_GATE],
    ),
    (
        "stream: an empty run is not counted against the peephole",
        STREAM,
        "        if (\n            self._gate is not None\n            and self._pipeline_since",
        "        if (\n            False\n            and self._pipeline_since",
        [T_GATE],
    ),
    (
        "stream: unloading the integration counts as a failure",
        STREAM,
        "            and not self._streaming\n            and not self._closed\n        ):",
        "            and not self._streaming\n        ):",
        [T_GATE],
    ),
    (
        "stream: a start that never reached ffmpeg is counted too",
        STREAM,
        "            and self._pipeline_since\n            and not self._streaming",
        "            and not self._streaming",
        [T_GATE],
    ),
    (
        "stream: a run that produced pictures is counted as a failure",
        STREAM,
        "            and self._pipeline_since\n            and not self._streaming",
        "            and self._pipeline_since",
        [T_GATE],
    ),
    (
        "stream: the pipeline clock is never started, so no run has a budget",
        STREAM,
        "        self._last_output = self._pipeline_since = time.monotonic()",
        "        self._last_output = time.monotonic()",
        [T_GATE],
    ),
    (
        "stream: a picture does not open the gate",
        STREAM,
        "                    if self._gate is not None:\n"
        "                        # A picture is the end of every argument about\n"
        "                        # whether the peephole can show the door.\n"
        "                        self._gate.pictures_arrived()",
        "                    if False:\n"
        "                        self._gate.pictures_arrived()",
        [T_GATE],
    ),
    # -- the awaits that had no bound
    (
        "stream: the cloud half of a cold start has no bound again",
        STREAM,
        "            async with asyncio.timeout(CLOUD_STEP_TIMEOUT):",
        "            async with contextlib.nullcontext():",
        [T_GATE],
    ),
    (
        "stream: a connection attempt may hang for ever again",
        STREAM,
        "            async with asyncio.timeout(CONNECT_TIMEOUT):\n"
        "                return await self._attempt_connect(host, password)",
        "            return await self._attempt_connect(host, password)",
        [T_GATE],
    ),
    # -- who asks the gate
    (
        "stream: the live view is refused even while pictures are flowing",
        STREAM,
        "            if self._gate is not None and self._ffmpeg is None:\n"
        "                # Refused now",
        "            if self._gate is not None:\n                # Refused now",
        [T_GATE],
    ),
    (
        "stream: the gate is never asked before a live view at all",
        STREAM,
        "                self._gate.check()",
        "                pass",
        [T_GATE],
    ),
    (
        "stream: the warm-up is started anyway while the gate is shut",
        STREAM,
        "            if (why := self._gate.excuse()) is not None:",
        "            if False:",
        [T_GATE],
    ),
    (
        "recorder: a clip is attempted even when the peephole is shut out",
        RECORDER,
        "        if (why := self._blocked()) is not None:",
        "        if False:",
        [T_GATE, T_REC],
    ),
    (
        "recorder: a runtime with no gate is treated as a shut one",
        RECORDER,
        "        return None if gate is None else gate.excuse()",
        '        return "no gate" if gate is None else gate.excuse()',
        [T_GATE, T_REC],
    ),
    (
        "push: the free battery report is thrown away again",
        PUSH,
        "        gate.reported(properties)",
        "        pass",
        [T_GATE, T_PUSH],
    ),
    (
        "push: a power message is handled as motion again",
        PUSH,
        "    if gate is not None and gate.heard(msg_type, payload):",
        "    if False:",
        [T_GATE, T_PUSH],
    ),
    (
        "push: a supply change does not ask the switch to look again",
        PUSH,
        "            async_dispatcher_send(hass, _signal(SIGNAL_SUPPLY_CHANGED, device_id))",
        "            pass",
        [T_GATE, T_PUSH],
    ),
    (
        "view: the reason is swallowed and a bare 503 goes back",
        VIEW,
        "            raise web.HTTPServiceUnavailable(text=refusal.why) from None",
        '            raise web.HTTPServiceUnavailable(text="VD1 unavailable") from None',
        [T_GATE],
    ),
    (
        "camera: the reason is not shown where the picture would be",
        CAMERA,
        "            return (\n                {ATTR_PREPARES: True}\n"
        "                if blocked is None\n"
        "                else {ATTR_PREPARES: True, ATTR_BLOCKED: blocked}\n            )",
        "            return {ATTR_PREPARES: True}",
        [T_GATE],
    ),
    (
        "switch: the supply changed, and nothing goes to ask",
        SWITCH,
        "        self._wait_and_look()\n\n    async def _read(self)",
        "        pass\n\n    async def _read(self)",
        [T_GATE],
    ),
    (
        "stream: a connection given up on leaves its socket open",
        STREAM,
        "            left, self._opening = self._opening, None\n"
        "            if left is not None:\n                left.close()",
        "            self._opening = None",
        [T_GATE],
    ),
    (
        "stream: a session handed to the pump is closed behind it",
        STREAM,
        "                # Handed over: from here the session belongs to the pump,\n"
        "                # which closes it with ``_close_session``.\n"
        "                self._opening = None\n",
        "",
        [T_GATE],
    ),
    (
        "stream: an attempt that failed leaves its socket open",
        STREAM,
        "                failed, self._opening = self._opening, None\n"
        "                if failed is not None:\n                    failed.close()\n",
        "",
        [T_GATE],
    ),
]


def run(which: int | None) -> int:
    rows = []
    for index, (name, filename, before, after, tests) in enumerate(MUTATIONS):
        if which is not None and which != index:
            continue
        path = BASE / filename
        original = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(original.encode()).hexdigest()
        if original.count(before) != 1:
            rows.append((index, name, "NOT APPLIED", original.count(before)))
            print(f"{index:>2} {'NOT APPLIED':>11}  {name} ({original.count(before)}x)")
            continue
        try:
            path.write_text(original.replace(before, after), encoding="utf-8")
            changed = path.read_text(encoding="utf-8")
            assert changed != original, name
            done = subprocess.run(
                [PY, "-m", "pytest", *tests, "-q", "-x", "--no-header", "-p", "no:randomly"],
                cwd=BASE,
                capture_output=True,
                text=True,
            )
        finally:
            path.write_text(original, encoding="utf-8")
            back = hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
            assert back == digest, f"{filename} was not restored"
        killed = done.returncode != 0
        culprit = ""
        if killed:
            for line in done.stdout.splitlines():
                if line.startswith(("FAILED ", "ERROR ")) and "::" in line:
                    culprit = line.split(" ", 1)[1].split(" ")[0]
                    break
            if not culprit:
                for line in done.stdout.splitlines():
                    if line.startswith("_____") and "_ test" in line:
                        culprit = line.strip("_ ")
                        break
        rows.append((index, name, "killed" if killed else "SURVIVED", culprit))
        print(f"{index:>2} {'killed' if killed else 'SURVIVED':>8}  {name}\n       {culprit}")
    survivors = [row for row in rows if row[2] != "killed"]
    print(f"\n{len(rows) - len(survivors)}/{len(rows)} killed")
    for row in survivors:
        print("  SURVIVOR:", row[1])
    return len(survivors)


if __name__ == "__main__":
    which = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sys.exit(0 if run(which) >= 0 else 1)
