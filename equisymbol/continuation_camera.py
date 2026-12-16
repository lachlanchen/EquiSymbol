"""Reuse a visual alphabet when only the final interval scores were fitted.

The training parent of a page camera is named inside its checkpoint. A
continued reader has a different file hash. A small release certificate
allows that exact camera to be used if and only if its original reader's
frozen tensors are identical in the new state. No camera file is edited.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json

from safetensors import safe_open
from safetensors.torch import load
import torch

from . import visual_cache, visual_features
from .vision import VisualInput


def retained(tensors):
    """Hash names, shapes, dtypes and native bytes, excluding only the final scoring paths."""
    h = sha256(b"EquiSymbol immutable reading layers v1\0")
    inventory = []
    for name, tensor in sorted(tensors.items()):
        if name == "length" or name.startswith(("late.", "blocks.", "ends.")):
            continue
        value = tensor.detach().cpu().contiguous()
        spec = json.dumps(
            [name, str(value.dtype), list(value.shape), value.numel() * value.element_size()],
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        h.update(len(spec).to_bytes(8, "big"))
        h.update(spec)
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        inventory.append(name)
    if not inventory:
        raise ValueError("No common visual backbone")
    return dict(tensors=len(inventory), sha256=h.hexdigest())


def certificate(path, pin):
    """Run once on the actual original file. Publish this record with the release hashes."""
    data = Path(path).read_bytes()
    if not pin or sha256(data).hexdigest() != pin:
        raise ValueError("Authenticate the camera's original visual reader")
    return dict(parent=pin, common=retained(load(data)))


def validate(reader, proof, metadata):
    if not proof.get("parent") or metadata.get("context") != proof["parent"]:
        raise ValueError("Different parent of the visual camera")
    if metadata.get("learning") not in visual_features.ARMS:
        raise ValueError("Unknown visual training method")
    if not reader.fit or any(
        m.training or any(p.requires_grad for p in m.parameters()) for m in (reader.eye, reader.layer)
    ):
        raise ValueError("Require a frozen context reader")
    if proof.get("common") != retained(reader.layer.state_dict()):
        raise ValueError("The original visual representations have changed")


@torch.inference_mode()
def components(reader, proof, camera, *, table=None):
    """The reader and camera come from authenticated files, the proof from a pinned release.

    The optical eye is fixed in the context reader loader. A table, if used,
    is authenticated against both that eye's digest and the original pictures.
    Rebuild the full key space with the current reader after the equality test.
    """
    path, pin = camera
    net = visual_features.restore(path, pin, reader.device)
    with safe_open(path, framework="np") as source:
        meta = source.metadata() or {}
    validate(reader, proof, meta)
    if table is None:
        space = visual_features.Space.build(reader)
    else:
        data, digest = table
        store = visual_cache.Table.restore(visual_cache.references(), Path(data).read_bytes(), digest)
        reader = visual_cache.PreparedReader(reader, store)
        space = store.space(reader)
    detector = visual_features.FeatureReader(net, space, pin)
    detector.training_context = proof["parent"]
    detector.context = reader.fit
    detector.learning = meta["learning"]
    layer = VisualInput(device=reader.device, weights=(Path(path), pin), reader=detector, match=False)
    return reader, layer


def attached(model, proof, camera, *, table=None):
    reader, layer = components(model.context, proof, camera, table=table)
    return type(model)(reader, model.writer, layer, model.device)
