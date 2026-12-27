# Home Assistant's own Debian base, pinned by digest.
#
# **Debian, and that is the entire point of this add-on.** Home Assistant OS
# is Alpine, so musl, and `onnxruntime` publishes no musllinux wheel and no
# source distribution; the integration therefore runs the models in a
# hand-written numpy graph interpreter. An add-on is a container of its own
# and need not be Alpine, so here glibc gets the wheel and `Engine.open`
# takes the session instead.
#
# Pinned by digest rather than by the `trixie` tag, because `trixie` is also
# `latest` and moves: a build a month from now would then be a different
# operating system with nothing said. The digest below is the multi-platform
# index, so one line serves both architectures. It was
# `ghcr.io/home-assistant/base-debian:trixie` on 27 December 2026 --
# Debian 13.8, with s6-overlay v3, bashio and tempio already in it, which is
# why `config.yaml` sets `init: false`.
#
# `BUILD_FROM` is deliberately not used: the Supervisor stopped passing it in
# 2026.04.0, so an ARG with no default would break the build outright and one
# with a default would be two places to change instead of one.
FROM ghcr.io/home-assistant/base-debian@sha256:a7e1db1748f4b3c2d5c01d680f5f85ab32bfd3a0d320d1a9647e6a74e049ed9e

# Passed by the Supervisor, and only logged: everything this image installs
# is a wheel that pip picks for the platform it is building on.
ARG BUILD_ARCH=unknown

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# Debian 13 ships CPython 3.13 and marks its site-packages externally
# managed, so the two wheels go into an environment of their own rather than
# arguing with apt about whose numpy it is.
#
# **The two versions are the ones that were measured**, not the newest:
# numpy 2.5.5 and onnxruntime 1.32.0 are exactly what the record of 26
# December timed, so the figures in DOCS.md describe this image and not a
# cousin of it. `--only-binary` is there so that a missing wheel fails in a
# second instead of compiling onnxruntime for two hours on a Raspberry Pi.
RUN set -eux; \
    echo "building for ${BUILD_ARCH}"; \
    apt-get update; \
    apt-get install -y --no-install-recommends python3 python3-venv; \
    python3 -m venv /opt/venv; \
    /opt/venv/bin/pip install --no-cache-dir --only-binary=:all: \
        "numpy==2.5.5" \
        "onnxruntime==1.32.0"; \
    apt-get clean; \
    rm -rf /var/lib/apt/lists/* /root/.cache /tmp/*

# The only Python this image owns. The engine, the protocol and the worker
# are mapped in read-only from Home Assistant's configuration directory at
# run time and are never copied here: a copy is a second version, and the day
# it drifts is the day the door and the debug page disagree.
COPY rootfs /

# `-I` isolates it: no site directory of the user's, no `PYTHONPATH`, and no
# current directory on the import path. It runs in the foreground and s6
# stops it with SIGTERM, which it handles.
CMD [ "/opt/venv/bin/python3", "-I", "/usr/lib/imou-vd1-face/listen.py" ]
