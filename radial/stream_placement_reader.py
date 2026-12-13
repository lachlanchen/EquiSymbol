"""Install exactly one trained native writer for evidence before or after the drawings."""

from __future__ import annotations
from pathlib import Path
import json
from safetensors.torch import load_file
from .stream_illustrated_writer import (
    Illustrator,
    HERE,
    STUDY,
    ADAPTER,
    OPTICS,
    checked_weights,
    file_hash,
    Reader,
    Adapter,
    Edition,
)
from .stream_excerpt_reader import MODEL, CHOSEN, ASSISTANT, NATIVE

PREVIOUS = "4facc6f7e80de402cffd1eff48a12e5726eb371875e3761b8b00034d7d8cf38a"
STAGE = "evidence/stream-v1/excerpts/position"


def attach(agent, card, mode, fit, *, root=HERE):
    """Verify weights relative to the serving tree without opening the study corpus."""
    if mode not in ("early", "late"):
        raise ValueError("Unknown placement policy")
    root = Path(root).resolve()

    def read(item, pin, *, binary=False):
        path = (root / item).resolve()
        if not path.is_relative_to(root) or not pin or len(pin) != 64 or file_hash(path) != pin:
            raise ValueError("Unbound native model")
        return path if binary else json.loads(path.read_bytes())

    summary = read(STAGE + "/" + mode + "-fit.json", fit)
    previous = read(MODEL, PREVIOUS)
    if (
        previous["start"] != CHOSEN
        or summary["mode"] != mode
        or summary["lineage"] != PREVIOUS
        or summary["backbone"] != NATIVE
        or summary["predecessor"] != previous["weights"]
        or previous["parent"] != summary["parent"]
    ):
        raise ValueError("Incorrect continuation")
    chosen = read(STUDY + "/choice.json", CHOSEN)
    description = read(STUDY + "/pointer.json", chosen["arms"]["pointer"])
    prior = read(ADAPTER, description["arts"])
    if (
        chosen["choice"] != "pointer"
        or previous["predecessor"] != chosen["selected"]
        or description["n"] != summary["updated"]
        or summary["updated"] != 1357698
        or summary["parent"] != description["parent"]
        or summary["steps"] != summary["pass"]["updates"]
    ):
        raise ValueError("Wrong or incomplete writer state")
    if card != read(ASSISTANT, NATIVE) or agent.mode != "dialogue" or agent.basis != "direct":
        raise ValueError("Use the independent backbone")
    with agent.guard:
        net = agent.model.language
        device = next(net.parameters()).device
        checked_weights(net, root / card["language"]["file"], summary["parent"]["weights"])
        vision = Reader.load(root / OPTICS, expected=prior["descriptors"]["manifest"], device=device)
        path = read(summary["file"], summary["weights"], binary=True)
        bank = Edition(net.cfg, Adapter(net.cfg, prior["drawing_dim"]), copy=True)
        if bank.learned != summary["updated"]:
            raise ValueError("Different parameter count")
        bank.load_state_dict(load_file(str(path)), strict=True)
        return Illustrator(agent, bank.to(device), vision, mode)
