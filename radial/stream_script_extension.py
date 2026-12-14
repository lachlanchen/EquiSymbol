"""Optional stroke recognition on both sides of a visual question.

The returned rectangles always come from the original input. A vote changes
the provisional spelling used to locate an answer. It cannot overwrite ink.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from .stream_passage_pointer import OPTICAL
from .stream_script_ink import Ink, ARMS
from .stream_script_vote import adapt, merge
from .stream_selection_base import ROOT, CHECKPOINT, PREFIX, asset
from .stream_pointer_vision import spell

REL = Path("attention/editions/recognition/encoder")


@dataclass(frozen=True)
class Sensor:
    model: Ink
    receipt: dict

    @classmethod
    def load(cls, verification, *, device="cpu", root=ROOT):
        root = Path(root).resolve()

        def get(filename, digest):
            return json.loads(asset(root, PREFIX / REL / filename, digest).read_bytes())

        audit = get("verification.json", verification)
        result = get("result.json", audit["result"])
        decision = result["decision"]
        choice = decision["option"]
        if choice not in {"ink-" + arm for arm in ARMS} or not decision["readers"][choice]["eligible"]:
            raise ValueError("No reader passed the deployment criteria")
        arm = choice.removeprefix("ink-")
        release = get("freeze.json", result["freeze"])["bindings"]
        alone = get("isolated-freeze.json", release["isolated"])["bindings"]
        if (
            release["models"] != alone["models"]
            or alone["parameters"] != result["parameters"]
            or release["optical"] != OPTICAL
        ):
            raise ValueError("Different optical models")
        model = Ink(arm)
        pin = release["models"][arm]
        fit = get(arm + "-fit.json", pin)
        if (
            fit["arm"] != arm
            or fit["parameters"] != model.sizes()
            or result["parameters"][arm] != model.sizes()
            or fit["steps"] != 65536
            or fit["batch"] != 512
        ):
            raise ValueError("Incompatible stroke reader")
        file = asset(root, CHECKPOINT / REL / (arm + ".safetensors"), fit["weights"])
        model.load_state_dict(load_file(str(file)), strict=True)
        receipt = dict(
            arm=arm,
            verification=verification,
            fit=pin,
            optical=OPTICAL,
            weights=fit["weights"],
            parameters=model.sizes()["total"],
            mode="context_with_stroke_votes",
            classifiers=release["selectors"],
        )
        return cls(model.to(device).requires_grad_(False).eval(), receipt)

    def attach(self, reader, fit):
        if self.receipt["classifiers"].get(reader.arm) != fit:
            raise ValueError("Unmatched passage model")
        view = Changes(reader.eye.alphabet)
        return adapt(reader, self.model, emit=view), view


class Changes:
    """One-use log of the batch of unique images behind a single request."""

    def __init__(self, alphabet):
        self.alphabet = alphabet
        self.data = None

    def __call__(self, index, planes, before, outputs):
        if self.data is not None:
            raise ValueError("Reuse the network, not the observation log")
        if len(planes) != len(outputs):
            raise ValueError("One prediction per raster is required")
        after = merge(index, before, outputs)
        events = []
        for slot in np.flatnonzero(outputs["replace"][index - 1]):
            i = int(slot)
            k = int(index[i]) - 1
            v = outputs[k]
            old = self.alphabet[int(before[i]["value"])]
            name = self.alphabet[int(v["name"])]
            events.append(
                dict(
                    slot=i,
                    earlier=old,
                    reading=name,
                    changed=old != name,
                    earlier_score=float(before[i]["confidence"]),
                    score=float(v["confidence"]),
                    print_score=float(v["origins"][0]),
                    hand_score=float(v["origins"][1]),
                    historical_score=float(v["origins"][2]),
                    planes=sha256(planes[k]).hexdigest(),
                )
            )
        self.data = spell(self.alphabet, after), events, len(outputs)

    def report(self, question, source, original_positions=None):
        if self.data is None:
            raise ValueError("No optical observation recorded")
        result, events, unique = self.data
        if not question or not source or question + source != result:
            raise ValueError("Recorded readings do not reproduce this request")
        loc = tuple(range(len(source))) if original_positions is None else tuple(original_positions)
        if len(loc) != len(source) or any(q >= r for q, r in zip(loc, loc[1:])) or loc[0] < 0:
            raise ValueError("Inconsistent source positions")
        split = len(question)
        values = []
        for v in events:
            i = v["slot"]
            p = i if i < split else i - split
            values.append(
                v
                | dict(
                    section="question" if i < split else "source",
                    position=p,
                    original=None if i < split else loc[p],
                )
            )
        return dict(
            unique=unique,
            positions=len(result),
            votes=len(values),
            changes=sum(e["changed"] for e in values),
            readings=values,
        )
