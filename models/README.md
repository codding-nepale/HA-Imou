# The model bundles

The four bundles the recognition engine runs. Each is a directory holding

| File | What it is |
|---|---|
| `graph.json` | the graph in the engine's own terms, run by numpy everywhere |
| `weights.npz` | its tensors |
| `model.onnx` | the same model for onnxruntime, where it can be imported |
| `LICENSE` | the model's own licence, verbatim from upstream |

`model.onnx` is the one file an installation may do without. Only onnxruntime
opens it, and onnxruntime publishes no wheel for the musl that Home Assistant
OS is built on — so a machine that cannot import it never asks for the file:

| | files | downloaded once |
|---|---|---|
| where onnxruntime can be imported | 12 | 84,842,623 B — 80.91 MiB |
| where it cannot (Home Assistant OS) | 8 | 42,427,523 B — 40.46 MiB |

It stays recorded either way, so one that arrives wrong is refused and one
already on the disk is read and checked like any other. A machine that gains
onnxruntime later notices at the next set-up and fetches the bundle again;
one that loses it keeps the file it already has rather than calling the
bundle broken.

## Why they are here and not in `custom_components/`

HACS installs `custom_components/imou_vd1_local/` and nothing else, so nothing
under `models/` is ever shipped with the integration or offered to anybody as
a version of it. Publishing them as GitHub releases would have risked exactly
that: HACS reads a repository's releases as versions to install.

They are downloaded on first use into Home Assistant's own configuration
directory, and every file is refused unless its SHA-256 and its size match
what `custom_components/imou_vd1_local/const.py` records. Nothing is half
installed: a bundle whose files do not all arrive and all match leaves no
directory behind, and the integration goes on saying the models are not
installed.

## The tag

`const.py` fetches them from

```
https://raw.githubusercontent.com/codding-nepale/HA-Imou/models-1/models/<name>/<file>
```

The reference is the tag `models-1`, not a branch. A URL on `main` would serve
whatever `main` holds the day it is read, so the weights under an installation
that already trusts them could change with nothing said. **The tag is cut once
and never moved.** New weights get a new tag and new digests, published
together. Moving `models-1` would not pass unnoticed — every digest would stop
matching and every download would be refused by name — but that is the safety
net, not the plan.

## Where each comes from

Every upstream file is pinned by commit or tag, and by SHA-256, in
`tools/convert_models.py`. Re-run that tool (see `tools/README.md`) and the
bundles here come out byte for byte the same; that is what the digests in
`const.py` are checked against.

| Bundle | Upstream model | Licence |
|---|---|---|
| `yunet` | [opencv_zoo] `models/face_detection_yunet/face_detection_yunet_2023mar.onnx` | MIT, © 2020 Shiqi Yu |
| `sface` | [opencv_zoo] `models/face_recognition_sface/face_recognition_sface_2021dec.onnx` | Apache 2.0 |
| `liveness_v2` | [SFAS] `resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth` | Apache 2.0, © 2020 Minivision |
| `liveness_v1se` | [SFAS] `resources/anti_spoof_models/4_0_0_80x80_MiniFASNetV1SE.pth` | Apache 2.0, © 2020 Minivision |

[opencv_zoo]: https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7
[SFAS]: https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/tree/b6d5f04ad78778917853b25c778acef6d5626d15

The two liveness bundles are the same project's two checkpoints and carry the
same licence file. The `LICENSE` files are copies, byte for byte, of:

| Copied to | Taken from | SHA-256 |
|---|---|---|
| `yunet/LICENSE` | opencv_zoo `models/face_detection_yunet/LICENSE` | `c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958` |
| `sface/LICENSE` | opencv_zoo `models/face_recognition_sface/LICENSE` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `liveness_v2/LICENSE`, `liveness_v1se/LICENSE` | SFAS `LICENSE` | `daf94bf1dc9cc5700fe5af2c7c0cbd1836e70d509ed78fd0bebef7432edee6fb` |

`sface/LICENSE` is the Apache 2.0 text as opencv_zoo publishes it, with the
appendix's `Copyright [yyyy] [name of copyright owner]` left unfilled upstream.
It is copied unchanged rather than filled in here; the model's authorship is
recorded in the upstream model directory linked above.

The conversion only reshapes a graph and folds its batch norms — it trains
nothing and changes no weight's meaning — so each bundle is the upstream model
redistributed under the licence beside it.
