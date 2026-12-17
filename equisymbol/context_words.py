"""One trainable language body behind a fixed visual alphabet and line camera.

A camera compares each detected mark with keys computed by the optical eye
and the optical projection alone. Contextual blocks never contribute a key.
Require the complete old fixed interface, including both output heads, even
when the underlying visual language blocks have changed.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load
import torch

from . import continuation_camera, grouped_reading, visual_cache, visual_features
from .grouped_model import GroupedLanguage
from .vision import VisualInput
from .visual_language import _IntegratedPen

FIXED = ("encoder.optical.", "encoder.special.", "encoder.skip.", "canvas.", "names.")
KIND = "optical-and-pen-v1"


def fixed(state):
    selected = {k: v for k, v in state.items() if k.startswith(FIXED)}
    if not all(any(k.startswith(name) for k in selected) for name in FIXED):
        raise ValueError("Incomplete visual interface")
    return dict(kind=KIND, fixed=continuation_camera.retained(selected))


def certificate(path, pin):
    content = Path(path).read_bytes()
    if not pin or sha256(content).hexdigest() != pin:
        raise ValueError("Authenticate original camera reader")
    return dict(parent=pin, common=fixed(load(content)))


def check(reader, proof, meta):
    if not reader.fit or not proof.get("parent") or meta.get("context") != proof["parent"]:
        raise ValueError("Wrong camera parent")
    if meta.get("learning") not in visual_features.ARMS:
        raise ValueError("Unexpected line reader")
    if any(
        m.training or any(p.requires_grad for p in m.parameters()) for m in (reader.eye, reader.layer)
    ):
        raise ValueError("Serving requires frozen weights")
    if reader.layer.kind != "deletion" or len(reader.layer.blocks) != 1:
        raise ValueError("Expected a one-layer reader sharing the writing path")
    if reader.layer.encoder is not reader.layer.plain():
        raise ValueError("Writing lost the current context model")
    if proof.get("common") != fixed(reader.layer.state_dict()):
        raise ValueError("The visual alphabet or writer has changed")


class WordLanguage(GroupedLanguage):
    """Read an arbitrary page, cite its original ink and complete glyph streams."""

    @classmethod
    @torch.inference_mode()
    def load(
        cls,
        reader_weights,
        reader_sha256,
        writer_weights,
        writer_sha256,
        *,
        certificate,
        camera,
        table=None,
        device="cpu",
    ):
        reader = grouped_reading.restore(reader_weights, reader_sha256, "deletion", device)
        path, pin = camera
        net = visual_features.restore(path, pin, reader.device)
        with safe_open(path, framework="np") as source:
            meta = source.metadata() or {}
        check(reader, certificate, meta)
        if table is None:
            space = visual_features.Space.build(reader)
        else:
            data, digest = table
            store = visual_cache.Table.restore(
                visual_cache.references(), Path(data).read_bytes(), digest
            )
            reader = visual_cache.PreparedReader(reader, store)
            space = store.space(reader)
        detector = visual_features.FeatureReader(net, space, pin)
        detector.context = reader.fit
        detector.training_context = certificate["parent"]
        detector.learning = meta["learning"]
        layer = VisualInput(
            device=reader.device, weights=(Path(path), pin), reader=detector, match=False
        )
        pen = _IntegratedPen(writer_weights, writer_sha256, reader, device)
        return cls(reader, pen, layer, device)
