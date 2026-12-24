"""What the vision engine raises when it cannot do what was asked.

A model that is malformed, or fed wrongly, is a ``ValueError`` here as
everywhere else. These are for what is not the caller's doing: the machine
could not be given something the engine needs.
"""

from __future__ import annotations


class VisionError(Exception):
    """The vision engine cannot do its job on this machine."""


class VisionDownloadError(VisionError):
    """A model could not be fetched, or what arrived was not what was recorded."""
