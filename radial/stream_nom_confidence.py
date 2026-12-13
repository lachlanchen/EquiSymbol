"""Attach a screened name without touching any source glyph or candidate row."""

import json
from math import isfinite

from .stream_nom_learned import learned
from .stream_nom_projection import PUBLIC, checked
from .stream_nom_reader import Reader


def active_rule(review, metrics, outputs, spec, parent):
    threshold = spec["choices"]["primary"]
    if (
        not review["authorized"]
        or not metrics["eligible"]
        or not all(metrics["conditions"].get(k, False) for k in ("retained", "all", "supplementary"))
        or metrics["freeze"] != review["freeze"]
        or metrics["prior"] != review["prior"]
        or review["choice"] != outputs["choice"]
        or outputs["source"] != parent["freeze"]
        or review["crops"] != outputs["crops"]
        or review["pages"] != outputs["pages"]
        or threshold != review["threshold"]
        or not isinstance(threshold, float)
        or not isfinite(threshold)
    ):
        raise ValueError("Reading threshold did not pass evaluation")
    v = metrics["totals"]["primary"]
    f = parent["totals"]["trained"]
    if not (
        v["emitted"] == review["crops"] == f["emitted"]
        and v["pages"] == review["pages"] == f["pages"]
        and f["high_right"] > 0
        and v["high_right"] * 2 >= f["high_right"]
        and v["high_named"] >= v["high_right"] >= 0.9 * v["high_named"]
        and v["assigned"] >= v["all_right"] >= 0.9 * v["assigned"] > 0
    ):
        raise ValueError("Reading counts do not qualify")
    return threshold


def calibrated(cls, root, pin):
    folder = root / PUBLIC / "adaptation"

    def get(name, stamped):
        return json.loads(checked(folder / (name + ".json"), stamped))

    audit = get("confidence/verification", pin)
    metrics = get("confidence/result", audit["result"])
    outputs = get("confidence/freeze", audit["freeze"])
    spec = get("confidence/choice", audit["choice"])
    prior = get("recount", audit["prior"])
    parent = get("result", prior["result"])
    threshold = active_rule(audit, metrics, outputs, spec, parent)
    frozen = get("freeze", parent["freeze"])
    if (
        spec["validation"] != frozen["validation"]
        or spec["binding"] != frozen["bindings"]
        or outputs["observations"] != frozen["emissions"]
    ):
        raise ValueError("Reading was calibrated on a different bank")
    old = learned(cls, root, audit["prior"])
    net = old.reader
    model = Reader(net.matcher, net.index, net.displacement, (threshold, threshold))
    return cls(model, old.alphabet, True, pin)
