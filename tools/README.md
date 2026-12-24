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

**As things stand, `yunet` is not converted**: its graph holds two `Resize`
nodes (nearest, asymmetric, floor, by 2), which `vision/ops.py` does not have.
Until it does, the run ends with status 1 and the other three bundles are
complete.

## Recording the digests in `const.py`

The run ends by printing the `_RECORDED` table of
`custom_components/imou_vd1_local/const.py`, ready to paste over the one there.
The same figures are in `<out>/manifest.json`. Never type a digest or a size by
hand. Keep any entry the tool did not print (today, `yunet`'s `model.onnx`).

The same versions give the same bytes. Another torch may export the liveness
models differently: that is not a fault, but the new digests must then be
recorded and the new files published together.

## Publishing

`const.py` points at one GitHub release per model, tagged `model-<name>`, with
the three files of `<out>/<name>/` as its assets. **Nothing is published yet,
and where to publish is the repository owner's decision.**

The risk: HACS reads a repository's releases as versions of the integration.
Releases tagged `model-*` here may therefore be **offered to users as versions
they can install**. This has not been tried. The options:

- publish them as **pre-releases**, which HACS hides unless the user asks for
  betas (check it on a real HACS before relying on it);
- host them in a **separate repository**, and change `_MODEL_RELEASES`;
- host them **somewhere else** that serves plain HTTPS with a `Content-Length`.

The weights are redistributed under their authors' licences, which ask to be
passed on with them: YuNet is MIT, SFace and Silent-Face-Anti-Spoofing are
Apache 2.0.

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
