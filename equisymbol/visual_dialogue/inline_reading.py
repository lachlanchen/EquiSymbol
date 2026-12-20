"""Restore an optional mixed writer and expose the provenance of each output run."""

from __future__ import annotations
import json
import torch
from safetensors.torch import load_file
from radial.stream_folio import Folio, png
from . import inline, runtime, exchange


def restore(model, arm, page_receipt, expected):
    if arm not in inline.ARMS:
        raise ValueError("Choose split or flat")
    path = runtime.MODELS.parent / "inline-glyphs" / (arm + ".safetensors")
    proof = runtime.RELEASE.parent / "inline-glyphs" / (arm + ".json")
    if not (path.is_file() and proof.is_file()):
        raise FileNotFoundError(
            "This mixed writer does not have a terminal local release"
        )
    receipt = json.loads(proof.read_bytes())
    digest = runtime.sha(path)
    if expected is not None and expected != digest:
        raise ValueError("Requested a different set of mixed weights")
    if not (
        receipt["arm"] == arm
        and receipt["parent"] == runtime.sha(page_receipt)
        and receipt["gpu"]["base"]["sha256"] == model.about["base"]
        and receipt["gpu"]["revision"] == model.about["revision"]
        and receipt["weights"] == digest
        and receipt["weight_bytes"] == path.stat().st_size
        and receipt["order"]["steps"] == 768
        and receipt["initial"] != receipt["terminal"]
        and receipt["parameters"] == 6227969
    ):
        raise ValueError("Mismatched page reader, backbone or inline writer")
    state = load_file(path)
    if any(
        t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()
    ):
        raise ValueError("Damaged mixed weights")
    net = inline.Writer(model.trunk, arm)
    net.load_state_dict(state, strict=True)
    net.eval().requires_grad_(False).to(model.trunk.device)
    net.ids.check(model.proc)
    return net, dict(
        law=arm, weights=digest, parameters=sum(p.numel() for p in net.parameters())
    )


def runs(reply, table):
    """Group words after readback. Never interpret ordinary digits as row choices."""
    ink = reply.packet.ink
    start = 0
    for part in reply.parts:
        n = part["cells"]
        cells = ink.cells[start : start + n]
        if n < 1 or len(cells) != n:
            raise ValueError("Invalid mixed run length")
        if "mark" in part:
            if n != 1 or cells[0].digest != part["mark"]:
                raise ValueError("Invalid picture readback")
            address = table.receive(cells[0])
            image = png(cells[0].original())
        else:
            address = None
            image = exchange.preview(Folio(cells))
        yield dict(**part, start=start, address=address), image
        start += n
    if start != len(ink.cells):
        raise ValueError("Lost marks at end of answer")
