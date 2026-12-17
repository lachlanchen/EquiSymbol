"""Pair a camera with an updated question-layout projection.

The first release locks that projection too. This second capability keeps
its own certificate format, rejects altered visual weights, and requires
a single finite projection with the original physical feature contract.
"""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import torch
from safetensors import safe_open
from safetensors.torch import load
from . import continuation_camera, visual_cache, visual_features
from .vision import VisualInput

KIND = "layout-18x128-v1"


def retained(tensors):
    a = tensors.get("early.weight")
    if a is None or a.shape != (128, 18) or a.dtype != torch.float32 or not torch.isfinite(a).all():
        raise ValueError("Require a finite layout projection in the original dimensions")
    fixed = {k: v for k, v in tensors.items() if k != "early.weight"}
    return dict(kind=KIND, fixed=continuation_camera.retained(fixed))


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
    if reader.layer.early.in_features != 18 or reader.layer.early.out_features != 128:
        raise ValueError("Wrong layout map")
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
