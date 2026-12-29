"""Restore one checkpoint bundle from an authenticated reading comparison."""

from pathlib import Path
import numpy as np
import torch

from equisymbol import leaf
from equisymbol.quotes import verified, WEIGHTS
from . import canvas as cv, live

# Set only after an independent recount of all locked answer surfaces.
AUDIT = "6e37fefa773086e5416326082328aecba489afe3fd93d8468bf0adb30c838be0"


def load(device="cpu", arm="follow", state_dir=None, *, pin=AUDIT):
    if arm not in ("jump", "follow", "fold"):
        raise ValueError("Choose an available research writer")

    def record(name, sha):
        return verified("reading-on", name, sha)

    check = record("recount", pin)
    result = record("result", check["result"])
    freeze = record("seal", result["seal"])
    state = record(arm, freeze["fits"][arm])
    pre = record("preflight", state["preflight"])
    data = record("roster", freeze["roster"])
    db = Path(state_dir or WEIGHTS) / "reading-on"
    if not (
        check["matched"]
        and result["rows"] * 11 == freeze["outputs"]
        and sum(g["outputs"] for g in check["totals"].values()) == freeze["outputs"]
        and freeze["roster"] == state["roster"] == pre["roster"]
        and state["examples"] == 2 * data["schedule"]
        and state["decisions"] == 2 * pre["decisions"]
        and state["parameters"] == result["parameters"][arm]
    ):
        raise ValueError("Unverified course or photo record")

    def npy(receipt, part):
        name = part + ".npy"
        return np.load(cv.digest(db / name, receipt["files"][name]), allow_pickle=False)

    desk = leaf.restore(device, study=True, state_dir=state_dir)
    view = cv.Room.make(
        desk.reader.model,
        npy(data, "tiles"),
        npy(data, "columns"),
        torch.from_numpy(npy(pre, "additional")),
    )
    name = arm + ".safetensors"
    digest = state["files"][name]
    writer = view.writer(arm, db / name, digest)
    dims = state["parameters"]
    if not (
        view.reader is desk.reader.model
        and desk.stamp["coefficients"] == dims["reader"]
        and sum(p.numel() for p in writer.parameters()) == dims["writer"]
        and desk.stamp["reader"]
        == verified("united-reading", "transfer", state["reader"])["state"]
    ):
        raise ValueError("Different language reader at training")
    stamp = {
        **desk.stamp,
        "name": "Transfer + " + arm.capitalize(),
        "writer": digest,
        "coefficients": dims["full"],
        "reader_coefficients": dims["reader"],
        "writing_audit": pin,
        "writing": arm,
        "writing_decision": result["decision"],
        "research_only": True,
    }
    return live.Reader(desk, view, writer, stamp)
