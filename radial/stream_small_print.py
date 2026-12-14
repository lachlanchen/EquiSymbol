"""Load the small visual readout independently of the dense classifier."""

from __future__ import annotations
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from . import stream_printed_fill as original
from . import stream_page_fill as fill
from .stream_frequency_code import FrequencyCode
from .stream_impressions import Images, Printer, SIZE, AREA
from .stream_selection_base import ROOT, asset

DECISION = "5c022c59fa7435d7d055a533482dea610c8f67ebdc4bba3fd51417c91bf2b288"
WEIGHTS = Path("models/glyph-stream/impressions/frequent.safetensors")
BANK = WEIGHTS.with_name("prints.u8")
HERE = original.RECORDS / "short"


def approved(root, pin):
    def record(path, key):
        return json.loads(asset(root, HERE / path, key).read_bytes())

    if pin != DECISION:
        raise ValueError("Use the held frequency comparison")
    report = record("tail/result.json", pin)
    choice = report["decision"]
    gates = choice["checks"]
    if not (gates and choice["eligible"] is True and all(x is True for x in gates.values())):
        raise ValueError("Ineligible output layer")
    package = record("tail/freeze.json", report["freeze"])["bindings"]
    inputs = record("tail/sources.json", package["panel"])["bindings"]
    models = package["models"]
    old = models["original"]
    roster = record("sources.json", models["roster"])
    check = record("admission.json", models["check"])["bindings"]
    previous = record("result.json", report["previous"])
    fit = record("frequent.json", models["pins"]["frequent"])
    trained = fit["training"]
    page = json.loads(asset(root, fill.ROOT_DOC / "ink-replay.json", fill.RELEASE).read_bytes())
    cache = json.loads(asset(root, original.RECORDS / "preflight.json", old["archive"]).read_bytes())
    if not (
        inputs["earlier"] == report["previous"]
        and previous["decision"]["checks"]["outside"] is False
        and models["pins"] == inputs["states"]
        and inputs["frequencies"] == models["roster"] == check["roster"]
        and old["parent"] == page["fit"]
        and old["archive"] == check["cache"]
        and old["bank"] == cache["files"]["bank.u8"]["sha256"]
        and cache["archive"]["entries"] == SIZE
        and fit["weights"] == models["weights"]["frequent"]
        and fit["preflight"] == models["check"]
        and trained["arm"] == "frequent"
        and trained["steps"] == cache["archive"]["updates"] == 16384
        and trained["discarded"] is False
        and trained["sites"] == 43878584
        and trained["parameters"]["total"] == report["conditions"]["natural"]["parameters"]["frequent"]
    ):
        raise ValueError("Incompatible training or interpretation state")
    places = roster["assigned"]["frequent"]
    if len(places) != 2048:
        raise ValueError("Invalid number of dedicated scores")
    return fit, places, old["bank"], cache["archive"]["bank"]


def load_printer(pin=DECISION, *, root=ROOT, device="cpu", weights=None, bank=None):
    root = Path(root).resolve()
    fit, addresses, digest, order = approved(root, pin)
    path = asset(root, WEIGHTS if weights is None else weights, fit["weights"])
    model = FrequencyCode(addresses)
    params = load_file(str(path))
    if not torch.equal(params["direct"], model.direct):
        raise ValueError("Changed physical addresses")
    model.load_state_dict(params, strict=True)
    if model.sizes() != fit["training"]["parameters"]:
        raise ValueError("Changed output parameters")
    raw = asset(root, BANK if bank is None else bank, digest)
    if raw.stat().st_size != SIZE * AREA:
        raise ValueError("Changed bank size")
    tiles = torch.frombuffer(bytearray(raw.read_bytes()), dtype=torch.uint8).view(SIZE, AREA)
    images = Images(tiles.to(device))
    if images.fingerprint != order:
        raise ValueError("Changed physical alphabet")
    return Printer(model.requires_grad_(False).eval().to(device), images)


class CompactFill(original.PairedFill):
    @classmethod
    def load(cls, pin=DECISION, *, root=ROOT, device="cpu", weights=None, bank=None, page_weights=None):
        printer = load_printer(pin, root=root, device=device, weights=weights, bank=bank)
        return cls(fill.Restorer.load(root=root, device=device, file=page_weights), printer)
