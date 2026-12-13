"""Restore one visual title reader. No teacher, tokenizer or question list at runtime."""

from __future__ import annotations
import json
from pathlib import Path
from .stream_illustrated_writer import HERE, file_hash
from .stream_spot import Locator

STUDY = "stream-v1/illustrated/question-transfer"


def restore(pin, *, arm="student", root=HERE, device="cpu"):
    file = Path(root) / "evidence" / STUDY / "fit.json"
    if not pin or file_hash(file) != pin or arm not in ("student", "matched"):
        raise ValueError("Unknown title reader")
    data = json.loads(file.read_bytes())
    rec = data["arms"][arm]
    best = min(rec["epochs"], key=lambda x: x["validation"]["nats"])
    i = rec["selected"]
    if (
        data["parameters"] != 82882
        or [e["epoch"] for e in rec["epochs"]] != [1, 2, 3, 4]
        or i != best["epoch"]
        or best["weight"] != rec["weight"]
        or best["validation"]["nats"] != rec["nats"]
    ):
        raise ValueError("Invalid validation snapshot")
    return Locator.load(
        Path(root) / ".local" / STUDY / "fit" / arm / f"epoch{i}.safetensors",
        rec["weight"],
        "ink",
        device,
    )
