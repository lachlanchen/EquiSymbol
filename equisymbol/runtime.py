"""Named reader selection and checksum-bound restoration, independent of Torch.

Only selection is shared. Visual readers never delegate an answer to another
model. Free generation and explicit state prediction have separate contracts.
"""

from pathlib import Path

from radial.ilm.workbench import ILM
from radial.ilm.forecast import PredictiveReader, sources
from radial.ilm.weights import read_file, split
from radial.continuous_page import Reader
from radial.stream_glance_cpu import Reader as Eye

READERS = ("together", "more", "original", "effect", "detached", "exchange", "budget")


def parameter_file(name):
    if name in ("effect", "detached"):
        return sources(name)
    if name == "exchange":
        from .exchange import FILE, SHA256

        return FILE, SHA256
    raise ValueError("Choose effect, detached or exchange")


def restore(file, pin, *, prediction=None, objective="effect", **options):
    """Restore a Learner export with its own predictor when present.

    Set prediction=True to require that head and False to ignore it.
    The objective is part of the caller's training record. The file stores
    weights only. It is never used as evidence of a particular experiment.
    """
    if prediction is not None and not isinstance(prediction, bool):
        raise TypeError("Use True, False or None for prediction")
    file = Path(file).resolve(strict=True)
    weights, head = split(read_file(file, pin))
    if prediction and not head:
        raise ValueError("The supplied checkpoint has no prediction head")
    if head and prediction is not False and options.get("predictor") is not None:
        raise ValueError("Disable the checkpoint predictor before supplying another one")
    model = ILM(reader=Reader(Eye(weights)), edition=pin, **options)
    if head and prediction is not False:
        model._predictor = PredictiveReader(
            file, pin, layer=model.input, device=model.device, mode=objective
        )
    return model


def reader(name="together", **options):
    """Return one ILM with a named visual reader. No question inspection or routing.

    The three original reading editions share the separate optional inspection
    tool of ILM(). Effect and detached carry their own trained predictor.
    The other two readers require a caller-supplied predictor for inspection.
    """
    if name not in READERS:
        raise ValueError(f"Unknown reader. Choose from {', '.join(READERS)}")
    if "edition" in options or "reader" in options:
        raise TypeError("Use ILM directly to install a custom reader")
    if name == "budget":
        from .budget import budget

        return budget(**options)
    if name in ("together", "more", "original"):
        return ILM(edition=name, **options)
    if name == "exchange":
        from .exchange import exchange

        return exchange(**options)
    return restore(*parameter_file(name), objective=name, prediction=True, **options)
