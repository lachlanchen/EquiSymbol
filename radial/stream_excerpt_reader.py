"""Load the native editor without any training-data or consultation prompt code."""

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

CHOSEN = "a4822c8f270e44cafa6f514e857f2e55f4c19e31e44ae0319aaca3f7395167b9"
MODEL = "evidence/stream-v1/excerpts/fit.json"
ASSISTANT = "evidence/stream-v1/assistant/model.json"
NATIVE = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"


def attach(agent, card, fit, *, root=HERE):
    """Select exactly one trained writer. Do not restore the predecessor weights."""
    root = Path(root).resolve()

    def read(item, pin, *, binary=False):
        path = (root / item).resolve()
        if not path.is_relative_to(root) or not pin or len(pin) != 64 or file_hash(path) != pin:
            raise ValueError("Unbound native model")
        return path if binary else json.loads(path.read_bytes())

    summary = read(MODEL, fit)
    if summary["start"] != CHOSEN or summary["backbone"] != NATIVE:
        raise ValueError("Incorrect writer lineage")
    chosen = read(STUDY + "/choice.json", CHOSEN)
    description = read(STUDY + "/pointer.json", chosen["arms"]["pointer"])
    prior = read(ADAPTER, description["arts"])
    if (
        chosen["choice"] != "pointer"
        or summary["predecessor"] != chosen["selected"]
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
        return Illustrator(agent, bank.to(device), vision, "excerpts")
