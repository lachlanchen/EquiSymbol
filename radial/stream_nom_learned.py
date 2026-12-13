"""Deploy a trained manuscript camera behind the same reversible glyph interface."""

from __future__ import annotations
import json
import io
import torch
import numpy as np

from .stream_nom_projection import PUBLIC, PRIVATE, PRIOR, checked
from .stream_nom_reader import Index, Reader, reconstruct
from .stream_typebank import Matcher


def learned(cls, root, digest):
    public = root / PUBLIC / "adaptation"
    base = root / PRIVATE

    def record(name, link):
        return json.loads(checked(public / (name + ".json"), link))

    audit = record("recount", digest)
    result = record("result", audit["result"])
    if (
        result["freeze"] != audit["source"]
        or not audit["prefer"]
        or not result["decision"]["prefer"]
        or audit["automatic"] != result["decision"]["automatic"]
    ):
        raise ValueError("Trained reader did not qualify")
    decisions = record("freeze", audit["source"])
    dev = record("validation", decisions["validation"])
    b = decisions["bindings"]
    fit = record("fit", b["fit"])
    plan = json.loads(checked(public.parent / "choice.json", b["bank"]))
    if (
        dev["bindings"] != b
        or fit["weights"] != b["weights"]
        or fit["bindings"]["bank"] != b["bank"]
        or fit["updates"] != 8192
        or fit["rows"] != plan["rows"]
        or b["sizes"] != [PRIOR, plan["rows"]]
        or fit["bindings"]["encoder"] != plan["bindings"]["original"]["encoder"]
    ):
        raise ValueError("Trained alphabet and query do not agree")
    spec = decisions["modes"]["trained"]
    keys = checked(base / "selected.npz", plan["codes"])
    with np.load(io.BytesIO(keys), allow_pickle=False) as data:
        alphabet = data["letters"].tobytes().decode()
        vectors = reconstruct(torch.from_numpy(data["rows"]))
    if (
        len(set(alphabet)) != len(alphabet)
        or len(alphabet) != spec["size"]
        or vectors.shape != (len(alphabet), 128)
    ):
        raise ValueError("Invalid letter bank")
    bank = Index(vectors, PRIOR)
    selected = dev["chosen"]
    if (
        bank.bank.sha != b["visual"]
        or bank.bank.sha != spec["sha"]
        or spec["threshold"] != [r["cut"] for r in selected["cutoffs"]]
        or spec["displacement"] != selected["offset"]
    ):
        raise ValueError("Unexpected projection")
    model = Matcher.restore(base / "adaptation" / "reader.safetensors", fit["weights"])
    return cls(
        Reader(model, bank, spec["displacement"], spec["threshold"]),
        alphabet,
        audit["automatic"],
        digest,
    )
