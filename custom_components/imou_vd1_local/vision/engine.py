"""Opening a model and running it, by whichever means this install allows.

numpy is the means every install has. onnxruntime publishes nothing for the
musl that Home Assistant OS is built on, so it is only ever a bonus: used
when it can be imported and the bundle has its original ``model.onnx`` beside
it, and otherwise not missed. Neither its absence nor its failure, to open a
model or to run one, is an error.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from .bundle import Bundle, load_bundle
from .graph import run_graph

_LOGGER = logging.getLogger(__name__)

ONNX_FILE = "model.onnx"


class Engine:
    """A model ready to run. ``backend`` says which of the two runs it."""

    def __init__(self, bundle: Bundle, session: Any | None = None) -> None:
        self._bundle = bundle
        self._session = session
        self.backend = "numpy" if session is None else "onnxruntime"

    @property
    def inputs(self) -> list[str]:
        """The names to feed the model by."""
        return self._bundle.inputs

    @property
    def meta(self) -> dict[str, Any]:
        """The model's operating parameters, as its bundle wrote them."""
        return self._bundle.meta

    def numpy_only(self) -> Engine:
        """The same model, on numpy, for a caller that cannot use the session.

        Returns ``self`` when there is no session to drop, and otherwise a
        second ``Engine`` over **the same bundle** — no file is read again,
        and the weights are not held twice.

        It exists for the detector at an input size the bundle did not
        state. A session whose input shape is fixed refuses any other size,
        and the way ``run`` learns that is by the session failing once and
        being given up **for good** — which would take onnxruntime away from
        every other caller holding this engine, over a size only one of them
        asked for. Asking for numpy up front costs that one caller its fast
        path and nobody else anything.
        """
        if self._session is None:
            return self
        return Engine(self._bundle)

    @classmethod
    def open(cls, directory: Path) -> Engine:
        """Open the bundle in ``directory``.

        Synchronous, and heavy on the disk and the processor: SFace's weights
        alone are a zip of some 37 MB, and a session reads the model a second
        time. Never call it from Home Assistant's event loop; hand it to an
        executor.

        The bundle is read whichever backend is taken: it names the model's
        inputs and outputs, and a broken one should not pass on one machine
        and fail on the next.
        """
        bundle = load_bundle(directory)
        return cls(bundle, _open_session(directory / ONNX_FILE))

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run the model on ``feeds`` and return its outputs by name.

        When a session fails, numpy is given the same feeds to tell whose
        fault it was. If numpy answers, the session is at fault: it is given
        up for good, since trying it again on every frame would be worse than
        never having had it. If numpy fails too, the feeds are at fault: its
        error, the clearer of the two, reaches the caller and the session is
        kept.
        """
        if self._session is None:
            return run_graph(self._bundle, feeds)
        try:
            return self._run_session(feeds)
        # As wide as at opening, for the same reason.
        except Exception as error:
            failure = error
        # Outside the handler, so that an error from here is not reported as
        # having happened while handling the session's.
        results = run_graph(self._bundle, feeds)
        # Louder than a missing onnxruntime: this is a fault on the machine,
        # and its owner has lost the fast path to it.
        _LOGGER.warning(
            "onnxruntime failed to run the model, using numpy from now on",
            exc_info=failure,
        )
        self._session = None
        self.backend = "numpy"
        return results

    def _run_session(
        self, feeds: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        # A session refuses a feed it has no input for, where the numpy path
        # passes over it. The two have to accept the same calls.
        wanted = {
            name: feeds[name] for name in self._bundle.inputs if name in feeds
        }
        results = self._session.run(self._bundle.outputs, wanted)
        return dict(zip(self._bundle.outputs, results))


def _open_session(model: Path) -> Any | None:
    """An onnxruntime session on ``model``, or None if there is none to have."""
    if not model.is_file():
        return None
    try:
        # Imported here and nowhere else: most installs do not have it.
        import onnxruntime

        options = onnxruntime.SessionOptions()
        # The whole feature is allowed about one core; left to itself a
        # session takes every one the machine has.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        return onnxruntime.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )
    # Anything at all: a native library can fail to load or to read a model
    # in ways of its own, and there is a working path either way.
    except Exception:
        _LOGGER.debug(
            "onnxruntime cannot run %s, using numpy", model, exc_info=True
        )
        return None
