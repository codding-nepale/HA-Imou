# Imou VD1 face engine (add-on)

Optional. Runs the [Imou (local)][repo] integration's **own** face worker on
a Debian base, where `onnxruntime` installs, instead of the numpy graph
interpreter Home Assistant OS is limited to.

**Read [DOCS.md](DOCS.md) before installing it.** It says what the install
downloads (about 88 MB), what it takes on disk (433 MB built), and what it
costs in memory (25 MB idle, 170 to 290 MB for the few seconds a visitor is
being judged) — all measured rather than estimated.

## Why it exists

Home Assistant OS is Alpine, so musl, and `onnxruntime` publishes no
musllinux wheel and no source distribution. An add-on is a container of its
own and need not be Alpine. Measured on one core on 26 December 2026: the
detector is **19.9x** faster, and a 6.5 s take goes from **25.67 s** of
analysis to **2.50 s**.

## Why it is optional, and must stay so

The same measurement is why this is an add-on rather than the way the
feature works. 2.50 s did not clear the 2 s bar the plan set; about 1.35 s
of what is left is numpy that no backend touches; and the models cost
104 MB more while they are open. Home Assistant Container and Core have no
add-on system at all. So the integration has to work without this, it does,
and **not installing it is an ordinary answer rather than a dead end**.

## How it is put together

- **It copies nothing.** `custom_components/imou_vd1_local/` is mapped
  read-only from Home Assistant's configuration directory and run from
  there, so there is one copy of the engine and the protocol, not two that
  can drift.
- **It listens; Home Assistant connects.** `/share/imou_vd1_local/face.sock`,
  in a directory created **0700** with the socket **0600** — the two numbers
  the integration sets on its own socket. Between the socket and the worker
  this add-on pours bytes and reads none of them: the framing is checked at
  both ends by `face/protocol.py`, and a third implementation in the middle
  would be the drift the read-only mapping exists to prevent. Measured in
  this image, 67 MB crosses that relay in 36 ms.
- **The worker lives as long as the caller.** It is started when somebody
  connects and ends when they hang up, so its 170 to 290 MB goes back to the
  system. Measured: after a caller closed, only the 24.8 MB listener was
  left.
- **No host network, no privileged capability, no Supervisor API, no
  AppArmor exception.** Two mapped folders and a Unix socket.

## There is no `build.yaml`

Home Assistant's own documentation now calls `build.yaml` deprecated — "the
Supervisor still reads it, with a warning, but put everything in the
`Dockerfile` instead" — and since Supervisor 2026.04.0 it no longer passes
`BUILD_FROM` at all. So the base image is pinned in the `Dockerfile`, by
**digest** rather than by the `trixie` tag, because `trixie` is also
`latest` and moves: without the digest, a rebuild a month from now would be
a different operating system with nothing said. One digest serves both
architectures, since it is the multi-platform index.

[repo]: https://github.com/codding-nepale/HA-Imou
