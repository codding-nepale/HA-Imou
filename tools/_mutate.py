"""One mutation at a time: apply, run, restore, and prove the restore.

Kept out of the integration; delete after use. Each round reads the file,
checks the mutation really changed it, runs the tests named for it, puts the
original back and compares its digest with the one taken before.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PY = str(BASE / ".venv/bin/python")

PANEL = "custom_components/imou_vd1_local/panel.py"
PEOPLE = "custom_components/imou_vd1_local/people.py"
PORTRAIT = "custom_components/imou_vd1_local/portrait.py"
PAGE = "custom_components/imou_vd1_local/frontend/panel.js"

T_PANEL = "tests/test_panel.py"
T_PEOPLE = "tests/test_people.py"
T_PORTRAIT = "tests/test_portrait.py"

# (name, file, before, after, tests)
MUTATIONS = [
    # -- the gate's own ability to guard
    (
        "gate: no models is not said, the photograph is judged anyway",
        PORTRAIT,
        '    if models is None:\n        return _refused("no_models")',
        "    if models is None:\n        models = Models(detector=None, embedder=None)",
        [T_PORTRAIT, T_PANEL],
    ),
    (
        "gate: a model that blows up is let through instead of reported",
        PORTRAIT,
        "    except Exception:\n        _LOGGER.debug"
        '("the face models could not judge a photograph", exc_info=True)\n'
        '        return _refused("engine_failed")',
        "    except Exception:\n        _LOGGER.debug"
        '("the face models could not judge a photograph", exc_info=True)\n'
        '        return _refused("not_an_image")',
        [T_PORTRAIT, T_PANEL],
    ),
    (
        "gate: a vector that is not one is kept as an identity",
        PORTRAIT,
        "        or abs(float(np.linalg.norm(vector)) - 1.0) > 1e-4",
        "        or False",
        [T_PORTRAIT],
    ),
    (
        "gate: a refused photograph is handed back anyway",
        PORTRAIT,
        "    if not verdict.accepted:\n        return Portrait(verdict, None, None)",
        "    if False:\n        return Portrait(verdict, None, None)",
        [T_PORTRAIT],
    ),
    # -- the readings themselves
    (
        "gate: the sharpness bar never fires",
        PORTRAIT,
        "MIN_SHARPNESS = 0.12",
        "MIN_SHARPNESS = 0.0",
        [T_PORTRAIT],
    ),
    (
        "gate: a face half outside the frame is good enough",
        PORTRAIT,
        '    return Check("in_frame", share >= 1.0, share, 1.0)',
        '    return Check("in_frame", share >= 0.5, share, 1.0)',
        [T_PORTRAIT],
    ),
    (
        "gate: more than one face is accepted",
        PORTRAIT,
        "        if len(faces) != 1:",
        "        if len(faces) < 1:",
        [T_PORTRAIT, T_PANEL],
    ),
    (
        "gate: the light is judged on the whole frame, not the face",
        PORTRAIT,
        "    level = float(np.mean(grey))",
        "    level = 128.0",
        [T_PORTRAIT],
    ),
    (
        "gate: the eye and mouth suspicion never fires",
        PORTRAIT,
        "MIN_EYE_DETAIL = 0.35",
        "MIN_EYE_DETAIL = 0.0",
        [T_PORTRAIT],
    ),
    (
        "gate: somebody else's face agrees with anybody",
        PORTRAIT,
        "SAME_PERSON = 0.363",
        "SAME_PERSON = -1.0",
        [T_PORTRAIT],
    ),
    (
        "gate: a picture of any size is decoded",
        PORTRAIT,
        "MAX_PIXELS = 20_000_000",
        "MAX_PIXELS = 20_000_000_000",
        [T_PORTRAIT],
    ),
    # -- the store
    (
        "store: an id is anything hexadecimal",
        PEOPLE,
        '_ID = re.compile("[0-9a-f]{32}")',
        '_ID = re.compile("[0-9a-f/.]{1,64}")',
        [T_PEOPLE, T_PANEL],
    ),
    (
        "store: the name is not checked for what cannot be shown",
        PEOPLE,
        "    if any(unicodedata.category(letter) in _FORBIDDEN for letter in cleaned):\n"
        '        raise ValueError("name_unprintable")',
        "    if False:\n        raise ValueError(\"name_unprintable\")",
        [T_PEOPLE, T_PANEL],
    ),
    (
        "store: removing a person leaves their pictures on the disk",
        PEOPLE,
        "            await self._hass.async_add_executor_job(\n"
        "                _erase_folder, self.root() / person_id\n            )\n"
        "            return True",
        "            return True",
        [T_PEOPLE, T_PANEL],
    ),
    (
        "store: removing a photograph leaves its file on the disk",
        PEOPLE,
        "            await self._hass.async_add_executor_job(\n"
        "                _erase_photo, self.root() / person_id, photo_id\n            )\n"
        "            return True",
        "            return True",
        [T_PEOPLE, T_PANEL],
    ),
    (
        "store: only the photographs it wrote down are erased",
        PEOPLE,
        "            if path.is_symlink() or path.is_file():\n                path.unlink()",
        "            if path.is_symlink() or (path.is_file() and len(path.name) == 36):\n"
        "                path.unlink()",
        [T_PEOPLE],
    ),
    (
        "store: the faces file is written world-readable",
        PEOPLE,
        "            private=True,\n            atomic_writes=True,",
        "            private=False,\n            atomic_writes=False,",
        [T_PEOPLE],
    ),
    (
        "store: an old file is never written again, so never tightened",
        PEOPLE,
        "        if data is not None:",
        "        if False:",
        [T_PEOPLE],
    ),
    (
        "store: a face left by an interrupted write keeps its old permissions",
        PEOPLE,
        "    try:\n        path.chmod(_FILE_MODE)\n    except OSError:\n        pass",
        "    try:\n        pass\n    except OSError:\n        pass",
        [T_PEOPLE],
    ),
    (
        # Expected to survive, and reported as surviving. The chmod below it
        # puts the mode right a moment later, so the only difference is a
        # window between creating the file and tightening it -- which no test
        # in this suite can observe, since it is closed before the call that
        # opened it returns. It is in the table so that the limit is on the
        # record rather than implied by an absence.
        "store: a face is created with whatever the umask allows",
        PEOPLE,
        "os.O_WRONLY | os.O_CREAT | os.O_TRUNC, _FILE_MODE)",
        "os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666)",
        [T_PEOPLE],
    ),
    (
        "store: the photographs are written readable by anyone",
        PEOPLE,
        "_FILE_MODE = 0o600",
        "_FILE_MODE = 0o644",
        [T_PEOPLE],
    ),
    (
        "store: a person's folder is followed out of the faces directory",
        PEOPLE,
        "    if folder.is_symlink():\n        try:\n            folder.unlink()\n"
        "        except OSError:\n            pass\n        return",
        "    if False:\n        try:\n            folder.unlink()\n"
        "        except OSError:\n            pass\n        return",
        [T_PEOPLE],
    ),
    (
        "store: a record that could not be read is taken to mean nobody",
        PEOPLE,
        "        known = isinstance(people, Mapping)",
        "        known = True",
        [T_PEOPLE],
    ),
    (
        "store: an entry too broken to use is taken as permission to delete",
        PEOPLE,
        "            if path.name in self._people or path.name in unparsed:",
        "            if path.name in self._people:",
        [T_PEOPLE],
    ),
    (
        "store: a record that could not be read is not said out loud",
        PEOPLE,
        "            if not self._readable:\n"
        "                # Said out loud, and only ever how many: no id, no name.\n"
        "                _LOGGER.error(",
        "            if False:\n"
        "                # Said out loud, and only ever how many: no id, no name.\n"
        "                _LOGGER.error(",
        [T_PEOPLE],
    ),
    (
        "store: adding and removing are not held apart",
        PEOPLE,
        "        if not is_id(person_id):\n            raise ValueError(\"not_an_id\")\n"
        "        async with self._writing:\n"
        "            # Before the picture is written, so a refusal costs no file.",
        "        if not is_id(person_id):\n            raise ValueError(\"not_an_id\")\n"
        "        if True:\n"
        "            # Before the picture is written, so a refusal costs no file.",
        [T_PEOPLE],
    ),
    (
        "gate: a browser's payload may reach any decoder Pillow has",
        PORTRAIT,
        "        image = Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)",
        "        image = Image.open(io.BytesIO(data))",
        [T_PORTRAIT],
    ),
    (
        "store: an unreadable record is treated as a readable empty one",
        PEOPLE,
        "            self._readable = data is None and not standing",
        "            self._readable = True",
        [T_PEOPLE],
    ),
    (
        "store: the entries it could not parse are dropped from the record",
        PEOPLE,
        "            {\"people\": {**self._unparsed, **self._people}}",
        "            {\"people\": {**self._people}}",
        [T_PEOPLE],
    ),
    (
        "store: a save over an unreadable record is allowed",
        PEOPLE,
        "        if not self._readable:\n            raise ValueError(\"record_unreadable\")\n"
        "        await self._store.async_save(",
        "        if False:\n            raise ValueError(\"record_unreadable\")\n"
        "        await self._store.async_save(",
        [T_PEOPLE],
    ),
    (
        "store: an entry that would break the page is trusted anyway",
        PEOPLE,
        "    if not isinstance(person, dict) or person.get(\"id\") != person_id:\n"
        "        return False",
        "    if False:\n        return False",
        [T_PEOPLE],
    ),
    (
        "store: a name nothing can sort is served to the page",
        PEOPLE,
        "    if not isinstance(person.get(\"name\"), str):\n        return False",
        "    if False:\n        return False",
        [T_PEOPLE],
    ),
    (
        "store: a broken entry can never be deleted on purpose",
        PEOPLE,
        "            broken = self._unparsed.pop(person_id, None) is not None",
        "            broken = False",
        [T_PEOPLE],
    ),
    (
        "panel: the page is never told the record could not be read",
        PANEL,
        '            "record": {"readable": store.readable},',
        '            "record": {"readable": True},',
        [T_PANEL],
    ),
    (
        "panel: a change is allowed while the record is unreadable",
        PANEL,
        "    if store.readable:\n        return False",
        "    if True:\n        return False",
        [T_PANEL],
    ),
    (
        "page: a lost record leaves the add button inviting",
        PAGE,
        "      r.add.disabled = !!r.busy || lost;",
        "      r.add.disabled = !!r.busy;",
        [T_PANEL],
    ),
    (
        "page: a lost record is not said on the page",
        PAGE,
        "      r.record.hidden = !lost;",
        "      r.record.hidden = true;",
        [T_PANEL],
    ),
    (
        "store: a thumbnail is followed out of the folder",
        PEOPLE,
        "                if path.is_symlink() or not path.is_file():",
        "                if not path.is_file():",
        [T_PEOPLE],
    ),
    (
        "store: a folder nobody owns is left on the disk",
        PEOPLE,
        "            if not is_id(path.name):\n                continue",
        "            if True:\n                continue",
        [T_PEOPLE],
    ),
    (
        "store: a vector leaves with the list",
        PEOPLE,
        '        "measured": copy.deepcopy(photo.get("measured") or {}),',
        '        "measured": copy.deepcopy(photo.get("measured") or {}),\n'
        '        "embedding": photo.get("embedding"),',
        [T_PEOPLE, T_PANEL],
    ),
    # -- the commands
    (
        "panel: listing the household needs no administrator",
        PANEL,
        "@websocket_api.require_admin\n@websocket_api.websocket_command"
        '({vol.Required("type"): f"{DOMAIN}/people"})',
        '@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/people"})',
        [T_PANEL],
    ),
    (
        "panel: removing a person needs no administrator",
        PANEL,
        "@websocket_api.require_admin\n@websocket_api.websocket_command(\n"
        '    {\n        vol.Required("type"): f"{DOMAIN}/people/remove",',
        "@websocket_api.websocket_command(\n"
        '    {\n        vol.Required("type"): f"{DOMAIN}/people/remove",',
        [T_PANEL],
    ),
    (
        "panel: an id is used before it is looked at",
        PANEL,
        "    if all(is_id(value) for value in values):\n        return False",
        "    if True:\n        return False",
        [T_PANEL],
    ),
    (
        "panel: a picture of any weight is accepted",
        PANEL,
        "    if len(image) > MAX_IMAGE_BASE64:",
        "    if False:",
        [T_PANEL],
    ),
    (
        "panel: an unopenable model is reported as an absent one",
        PANEL,
        '    if reason == "no_models" and why:\n        reason = why',
        "    if False:\n        reason = why",
        [T_PANEL],
    ),
    (
        "panel: a broken bundle is reported as no bundle",
        PANEL,
        '        return None, "models_unreadable"',
        '        return None, "no_models"',
        [T_PANEL],
    ),
    (
        "panel: the photographs of one person are unbounded",
        PANEL,
        '    if len(person["photos"]) >= MAX_PHOTOS:',
        "    if False:",
        [T_PANEL],
    ),
    (
        "panel: the cached version the browser keeps is not bumped",
        PANEL,
        'PANEL_VERSION = "7"',
        'PANEL_VERSION = "6"',
        [T_PANEL],
    ),
    # -- the page
    (
        "page: the five face settings stay in the general list",
        PAGE,
        '    "steady_light",\n  ];\n  const FACE_SETTINGS = [',
        '    "steady_light",\n    "face_enabled",\n  ];\n  const FACE_SETTINGS = [',
        [T_PANEL],
    ),
    (
        "page: a check that could not be made is given advice anyway",
        PAGE,
        "      if (unmeasured && what !== `face_check_${name}`) {",
        "      if (false) {",
        [T_PANEL],
    ),
    (
        "page: anything at all is put into a thumbnail's src",
        PAGE,
        '    if (typeof address === "string" && address.startsWith(THUMBNAIL)) {',
        '    if (address) {',
        [T_PANEL],
    ),
    (
        "page: a name is put on the page as markup",
        PAGE,
        "    name.textContent = person.name;",
        "    name.innerHTML = person.name;",
        [T_PANEL],
    ),
    (
        "page: the faces tab is open to everybody",
        PAGE,
        '    labelKey: "tab_faces",\n    icon: ICON_FACES,\n'
        '    needs: ["ha-form", "ha-icon-button", "ha-icon"],\n    admin: true,',
        '    labelKey: "tab_faces",\n    icon: ICON_FACES,\n'
        '    needs: ["ha-form", "ha-icon-button", "ha-icon"],\n    admin: false,',
        [T_PANEL],
    ),
    (
        "page: a form saves every setting, not only its own",
        PAGE,
        "    for (const key of r.names) {",
        "    for (const key of Object.keys(settings)) {",
        [T_PANEL],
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
