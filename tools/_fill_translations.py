"""Merges a language's missing strings into its translation file.

Run by hand and thrown away afterwards, like the rest of ``tools/``. It
writes nothing it was not given, and never over anything: a key already in
the file is left exactly as it was, so a translation somebody wrote by hand
cannot be lost to one of these runs.

    python tools/_fill_translations.py de /tmp/de.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "custom_components/imou_vd1_local"
TRANSLATIONS = ROOT / "translations"


def put(tree: dict, dotted: str, value: str) -> bool:
    """Writes ``value`` at ``dotted``. False where something is already there."""
    *branches, leaf = dotted.split(".")
    here = tree
    for name in branches:
        here = here.setdefault(name, {})
        if not isinstance(here, dict):
            raise SystemExit(f"{dotted}: {name} is not a section")
    if leaf in here:
        return False
    here[leaf] = value
    return True


def main(argv: list[str]) -> int:
    language, source = argv
    words = json.loads(Path(source).read_text(encoding="utf-8"))
    where = TRANSLATIONS / f"{language}.json"
    tree = json.loads(where.read_text(encoding="utf-8"))
    written = sum(put(tree, key, value) for key, value in words.items())
    where.write_text(
        json.dumps(tree, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{language}: {written} written, {len(words) - written} already there")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
