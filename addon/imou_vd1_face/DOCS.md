# Imou VD1 face engine

An **optional** add-on for the [Imou (local)][repo] integration. It makes the
face engine about ten times faster at the whole job and twenty times faster
at finding a face. It changes nothing else, and the integration works
perfectly well without it.

Read the next section before you install it. It is the one the plan this was
built from asked for in those words: what it downloads, how large it is, and
what it costs in memory.

## What it costs, before you decide

**What it downloads.** Nothing is published as a prebuilt image, so your
Home Assistant builds it once, on your machine, the first time you install
it. Measured on 27 December 2026:

| | amd64 | aarch64 |
|---|---|---|
| Home Assistant's Debian base image | 34.8 MB | 33.9 MB |
| Debian's `python3` and `python3-venv` | 9.2 MB | about the same |
| `numpy` 2.5.5 | 15.7 MB | 15.3 MB |
| `onnxruntime` 1.32.0 | 27.8 MB | 23.2 MB |
| its three small dependencies | 0.5 MB | 0.5 MB |
| **in all** | **about 88 MB** | **about 82 MB** |

**What it takes on disk.** **433 MB**, measured for the finished amd64
image: 158 MB of Debian, 159 MB of Python packages (`onnxruntime` is 78 MB
of that and `numpy` 42 MB), and the interpreter and its standard library for
the rest. That is a real cost on a machine with a small disk, and it buys
seconds rather than features.

**What it costs in memory.** Two different numbers, and both matter:

- **Idle — 25 MB.** Between doorbells this add-on is one small Python
  process holding a socket open. Measured in the running container: 24.8 MB
  resident.
- **Working — about 170 to 290 MB, for a few seconds.** The models are
  opened when somebody asks and the process that holds them **exits when
  the caller hangs up**, so the memory goes back to the system. Four models
  open under `onnxruntime` measured **171 MB** peak in this image; the
  record of 26 December measured 238 MB on a developer machine, and **286 MB**
  for a worker also holding a take's 96 frames. The same worker on numpy,
  which is what you get without this add-on, was 134 MB and 157 MB.

So the honest summary is **plus roughly 100 to 130 MB while a visitor is
being judged, and 25 MB the rest of the time**. On a machine that is also
running Home Assistant, that memory is yours too.

**What it buys.** Measured 26 December 2026 on one core, both BLAS thread
caps at 1, medians of seven runs, against the same code on a BLAS-linked
numpy:

| | numpy | onnxruntime | |
|---|---|---|---|
| finding a face, 640-wide frame | 0.256 s | 0.0129 s | **19.9x** |
| the liveness pair | 0.031 s | 0.0076 s | 4.1x |
| the identity model | 0.091 s | 0.0280 s | 3.3x |
| **a 6.5 s take, end to end** | **25.67 s** | **2.50 s** | **10.3x** |

The spread is the shape of the decision: the detector is convolution over a
640x640 blob, which is what a tuned runtime is for, while the other models
work on 80x80 and 112x112 crops where there is too little work to speed up.
About 1.35 s of that 2.50 s is numpy no backend can touch.

**And what it does not buy.** It cannot make a heartbeat shorter. The
liveness layer reads a pulse out of the colour of skin and needs seconds of
real video; no processor shortens that. What this removes is the waiting
*after* the video, not the video.

## What it does and does not do

**It runs the integration's own code.** The worker, the wire protocol and
the engine are read from `custom_components/imou_vd1_local/` inside Home
Assistant's configuration directory — `/config` as you know it, mounted here
as `/homeassistant` and **read-only**. Nothing is copied into the image. A
copy would be a second version of the engine, and the day it drifted would
be the day your door and your debug page disagreed about what the camera
saw. It also means the add-on follows the integration: update it through
HACS and this uses the new code at the next doorbell, with nothing to
rebuild.

**The model weights are not in this image either.** The integration
downloads them into `imou_vd1_local/models/` in that same configuration
directory and refuses any file that does not match a recorded SHA-256. This
add-on reads that one verified copy.

**Nothing leaves your machine.** No frame, no face and no identity vector is
written, logged or sent anywhere by this add-on. It opens no network port
and makes no outbound connection; the one thing it listens on is a Unix
socket on your own disk.

## Where the socket is, and what guards it

`/share/imou_vd1_local/face.sock`.

The share directory is the one place the Supervisor mounts read-write into
both Home Assistant Core and add-ons, so it is where two containers can meet.
The configuration directory would have been the obvious place, but this
add-on maps that one read-only on purpose and will not write to it.

The directory is created **0700** and the socket **0600**, owned by root —
the same two numbers the integration sets when it starts the worker itself,
and they were proved there by a mutation run rather than chosen. The share
directory is mapped by every add-on that asks for it, so those two numbers
are what keep an add-on running as some other user from reaching the engine.
On top of that, a caller running as a different user is refused by the
add-on even if it somehow gets to the socket, and the add-on takes the
worker's connection only from the process it started itself.

**And those two numbers are not enough, which is why there is a
handshake.** Every add-on runs as root inside its own container, and they
share the host's user namespace — so 0700 keeps out another *user* and not
another *add-on*, and one with `share:rw` could remove this socket and bind
its own. What answered would be handed the frames of somebody's doorstep,
and its reply would become a verdict about who is standing at the door. The
kernel cannot tell the two apart: across containers it reports a process id
from another namespace and a user that is root on both sides.

So before a single picture crosses, each end proves to the other that it
holds a secret Home Assistant wrote in its own configuration directory —
32 random bytes, mode 0600, which this add-on reads and never writes. The
secret itself never crosses the socket; what crosses is an HMAC over two
nonces, one chosen by each side, so a recording of one exchange cannot be
played back as another. An impostor is hung up on before a worker is
started, so it costs a closed connection rather than four models and
250 MB, and Home Assistant says so in its log and falls back to its own
engine.

An add-on that maps the configuration directory can read that secret. That
one is not kept out, and cannot be: the same mapping gives it `secrets.yaml`
and `.storage`, so it already holds Home Assistant's credentials. What this
keeps out is every add-on that asked for `share` and not for your
configuration — which is most of them.

## What it is allowed to do

As little as it can be:

- **No host network.** It opens no port.
- **No privileged capabilities**, and no Supervisor API access — so it is
  never handed a Supervisor token.
- **The Supervisor's default AppArmor profile**, with no exception asked
  for. Everything the worker does that a profile might refuse — pinning
  itself to one core, forbidding core dumps, and asking to be killed before
  Home Assistant is when memory runs out — already fails softly and says so
  in the log. A refusal would cost confinement, not the feature.
- **Two folders:** Home Assistant's configuration directory, read-only, and
  the share directory, read-write.

Said plainly about the first of those, because it is the largest thing this
add-on is granted: *read-only* is not *narrow*. The Supervisor maps that
directory whole or not at all — there is no way to ask for one folder inside
it — so this container can read everything in it, `secrets.yaml` and
`.storage` included. It reads two things: `custom_components/imou_vd1_local/`
and the model bundles in `imou_vd1_local/models/`. The alternative was to
copy the worker and the engine into this image, and that was refused for a
reason that does not go away: a copy is a second version, and the day it
drifts is the day the door and the debug page disagree about what the camera
saw. If you would rather not grant that, do not install this add-on — the
integration works without it, more slowly, and says which engine answered.

## Which systems it works on

`aarch64` and `amd64`. Those are the two Home Assistant publishes a Debian
base image for, and the two `onnxruntime` publishes a `manylinux` wheel for.
`armv7`, `armhf` and `i386` are deprecated by Home Assistant and have no
`onnxruntime` wheel at all, so offering them would be offering an install
that cannot work.

It also needs the **Supervisor**, which means Home Assistant OS or
Supervised. On Home Assistant Container and Core there is no add-on system
at all, and there the integration's own numpy engine is the only answer —
which is exactly why it exists and why it is never going away.

## Installing, and refusing

Add this repository to **Settings → Add-ons → Add-on store → ⋮ → Repositories**:

```
https://github.com/codding-nepale/HA-Imou
```

then install **Imou VD1 face engine** and start it. It needs a version of
the integration that knows to look for this socket; with an older one it
simply sits there unused.

**Refusing it is a supported answer.** Do not install it, or stop it, or
uninstall it: the integration falls back to its own numpy worker and keeps
working. There is nothing to undo and no setting to put back. If you remove
it, the socket goes with it — the add-on deletes it on the way out.

## When something is wrong

Everything this add-on has to say is in its log, one line at a time, and the
worker's own messages go there too.

- `listening on /share/imou_vd1_local/face.sock` — it is up.
- `... worker.py is not there yet` — the integration is not installed in
  this Home Assistant, or not at the usual path. Harmless until something
  asks.
- `no worker for this caller: ...` — somebody asked and the worker could not
  be started. The reason is on the same line.
- `a worker is running for this caller (pid N)` — normal; it exits when the
  caller hangs up.
- `the worker was killed by SIGKILL` — almost always the kernel running out
  of memory. The worker deliberately marks itself first to be killed so that
  Home Assistant is not.

[repo]: https://github.com/codding-nepale/HA-Imou
