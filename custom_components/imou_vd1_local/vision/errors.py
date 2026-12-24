"""What the vision engine raises when it cannot do what was asked.

These are for what is not the caller's doing: the machine could not be given
something the engine needs. A caller's own mistake, such as a frame of the
wrong shape or a face that is not in it, is a plain ``ValueError`` from all
three wrappers, and so is a bundle whose ``meta`` one of them refuses when it
is built.

A model that is malformed, or a run that fails, does not come out of the three
alike:

- ``Detector.faces`` and ``Embedder.vector`` let it through as it was raised,
  a ``ValueError`` for everything the engine checks itself;
- ``Liveness.score`` turns it into a ``VisionError``, whatever it was.

A caller that wants to survive a broken model has to catch both.

``Engine.open`` comes before any of this and wraps nothing: a damaged or
missing file raises whatever reading it raised, which is not always a
``ValueError`` (``OSError``, ``zipfile.BadZipFile``, ``KeyError``).
"""

from __future__ import annotations


class VisionError(Exception):
    """The vision engine cannot do its job on this machine."""


class VisionDownloadError(VisionError):
    """A model could not be fetched, or what arrived was not what was recorded."""
