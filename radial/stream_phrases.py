"""Load the single visual boundary network trained on varied prompts."""

from pathlib import Path
import json
from .stream_illustrated_writer import HERE, file_hash
from .stream_spot import Locator

STUDY = "stream-v1/illustrated/phrases"


def restore(pin, *, device="cpu", root=HERE):
    location = Path(root) / "evidence" / STUDY
    file = location / "ink.json"
    if not pin or file_hash(file) != pin:
        raise ValueError("Unexpected visual boundary checkpoint")
    record = json.loads(file.read_bytes())
    best = min(record["epochs"], key=lambda e: e["validation"]["nats"])
    epoch = record["selected"]
    if (
        record["mode"] != "ink"
        or record["params"] != 82882
        or best["epoch"] != epoch
        or best["weight"] != record["weight"]
        or best["validation"]["nats"] != record["nats"]
    ):
        raise ValueError("Inconsistent boundary release")
    weight = Path(root) / ".local" / STUDY / "ink" / f"epoch{epoch}.safetensors"
    return Locator.load(weight, record["weight"], "ink", device)
