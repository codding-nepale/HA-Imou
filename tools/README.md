# Converting the models

`convert_models.py` makes the bundles the integration downloads: for each
model, `graph.json` and `weights.npz`, run by the numpy engine, and the
original `model.onnx`, run by onnxruntime where it can be imported. Nothing in
`tools/` is shipped with the integration.

## Which interpreter

**Not this repository's.** Its `.venv` is Python 3.15, for which onnxruntime
publishes nothing (its newest release stops at 3.14), so the tool cannot run
there. That is also why the test suite never imports `onnx` or `onnxruntime`.

Use an interpreter those packages support, in an environment of its own. The
digests in `const.py` were made with Python 3.12 and the versions below.

```sh
uv venv -p 3.12 ~/imou-convert/venv
uv pip install --python ~/imou-convert/venv/bin/python \
    onnx==1.24.0 onnxruntime==1.32.0 numpy==2.5.5
# Only for the liveness models, which are published as PyTorch checkpoints.
uv pip install --python ~/imou-convert/venv/bin/python \
    torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
```

## Running it

From the repository's root, writing outside the repository, in a directory that
is yours alone:

```sh
~/imou-convert/venv/bin/python tools/convert_models.py --out ~/imou-convert/out
```

Name some models to convert only those:

```sh
~/imou-convert/venv/bin/python tools/convert_models.py --out ~/imou-convert/out sface
```

The names are `yunet`, `sface`, `liveness_v2` and `liveness_v1se`. Downloads
are kept in `<out>/.sources` (`--cache` to change it). Each is pinned by
SHA-256 in the script, at a fixed commit or tag, and refused if it differs.

For each model the tool prints the operators of the original and of the
bundle, runs the bundle in the integration's own engine and `model.onnx` in
onnxruntime on the same noise, and refuses the bundle if they disagree. A model
it cannot convert faithfully is named with the reason, leaves no bundle, and
makes the exit status 1; the others are still converted.

## Recording the digests in `const.py`

The run ends by printing the `_RECORDED` table of
`custom_components/imou_vd1_local/const.py`, ready to paste over the one there.
The same figures are in `<out>/manifest.json`. Never type a digest or a size by
hand. It holds only the models in `<out>`: keep the entries of any it did not print.

The same versions give the same bytes. Checked on 25 December 2026: a fresh
environment built from the versions above reproduced all twelve files byte
for byte, against digests recorded the day before. Another torch may export
the liveness models differently: that is not a fault, but the new digests
must then be recorded and the new files published together.

## Publishing

The bundles live in this repository, under `models/<name>/`, and `const.py`
fetches them over `raw.githubusercontent.com`:

```
https://raw.githubusercontent.com/codding-nepale/HA-Imou/<tag>/models/<name>/<file>
```

A GitHub release per model was the earlier plan and was dropped: HACS reads a
repository's releases as versions of the integration, so releases tagged
`model-*` risked being **offered to users as versions they can install**.
Files under `models/` cannot be: HACS installs
`custom_components/imou_vd1_local/` and nothing else.

To publish a new set:

1. Copy `<out>/<name>/{graph.json,weights.npz,model.onnx}` over
   `models/<name>/`, keeping each `LICENSE` where it is.
2. Paste the printed `_RECORDED` table into `const.py`.
3. Commit, then **cut a new tag** — `models-2`, `models-3` — and point
   `_MODEL_WEIGHTS` at it in the same commit.
4. Push the commit and the tag together.

**Never move an existing tag.** A URL on a branch, or a tag that moves, serves
whatever it holds on the day, so the weights under an installation that
already trusts them could change with nothing said. Moving one would not pass
unnoticed — every digest would stop matching and every download would be
refused by name — but that is the safety net, not the plan.

`tests/vision/test_fetch.py` hashes everything under `models/` against the
record and refuses a reference that is not pinned, so step 1 without step 2,
or either without step 3, fails the test suite rather than the household.

The weights are redistributed under their authors' licences, which ask to be
passed on with them: YuNet is MIT, SFace and Silent-Face-Anti-Spoofing are
Apache 2.0. Each `models/<name>/LICENSE` is a byte-for-byte copy of the
upstream file, from the same pinned commit as the model; `models/README.md`
records which file each came from and its SHA-256.

## Where the `meta` values come from

| Model | Key | Read from |
|---|---|---|
| all | `opset` | the model, raised to 13 once older forms are rewritten |
| `yunet`, `sface` | `size` | the ONNX input shape |
| `yunet` | `strides`, `color_order` | OpenCV 4.13.0 `face_detect.cpp` |
| `yunet` | `score_threshold`, `nms_threshold` | OpenCV 4.13.0 `face.hpp`, the defaults of `FaceDetectorYN::create` |
| `sface` | `reference_points`, `color_order` | OpenCV 4.13.0 `face_recognize.cpp` |
| liveness | `size`, `crop_scale` | the checkpoint's file name, `<scale>_<height>x<width>_<type>` |
| liveness | `real_class` | upstream `test.py` |
| liveness | `color_order` | `bgr`: upstream reads with `cv2.imread` and converts nothing |

All three wrappers feed pixels from 0 to 255, unscaled. The tool checks that
this is still what OpenCV and upstream do, and stops if it is not. SFace does
subtract 127.5 and divide by 128, but inside its own graph.

To move to a newer model or source, change its URL and SHA-256 in `SOURCES`,
run the tool, and compare its answers with the reference implementation's on
real pictures: a wrong `meta` raises nothing.

# Painting the corridor the vision tests measure

`make_scenes.py` writes the five frames in `tests/vision/fixtures/scenes/`.
They stand in for five frames of the owner's own door viewer, which found
three defects that seven hundred made-up tests had passed, and which are
pictures of the inside of the building he lives in. Those are not in this
repository and will not be.

```sh
.venv/bin/python tools/make_scenes.py            # write the five scenes
.venv/bin/python tools/make_scenes.py --check    # and say what they measure
```

`--check` prints each scene's mean, black point, blown share, contrast,
colour of its own, grain and flat share against the owner's, and writes the
same record into `made-here.json` beside them. The constants it paints with
were fitted against that table by hand; change the painting and they want
fitting again.

The tests prefer the real frames wherever they are present:

```sh
VD1_CORRIDOR_FRAMES=/path/to/the/real/frames .venv/bin/python -m pytest
```

Both ways have to pass. What each set of frames measures is kept in
`tests/vision/frames.py`, one record per set, chosen by whether the directory
carries a `made-here.json`; no number taken off one set is ever asserted
about another. The generator's own docstring says which properties of the
real frames it could not reproduce and what that costs.
