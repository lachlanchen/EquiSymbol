"""A common paired stream for the stroke camera and the full visual writer.

The sensor supplies two equally long strips and integer source boxes. No
transcription string or character key passes into the answer model.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
from equisymbol import paired_capture, local_glance, observed_failures, stream_camera
from equisymbol.paired_stream import PairedStrip
from equisymbol.letter_parts import camera, port

ROOT = Path(__file__).resolve().parents[2] / ".local/stream-v1"
NETWORK = "bedf2164188e1443a41d189e93a9dccb14f787ccd791d6e7be2957d81a708371"
CHECK = "06f6366f2898ca8676f6cdcd0fd16a8ce893d38ac35850428820e827fd9ba47c"


@dataclass(frozen=True)
class Sheet:
    stream: PairedStrip
    cuts: tuple
    size: tuple
    source: str
    regions: tuple


def verified(photo, v):
    clean = v.original.convert("RGBA")
    if clean.size != photo.size or photo.tobytes() != clean.tobytes():
        raise ValueError("Source pixels have changed")
    out = PairedStrip.from_observation(v)
    camera.witness(photo, out, v.boxes)
    return Sheet(out, v.boxes, photo.size, sha256(photo.tobytes()).hexdigest(), ())


class Camera:
    def __init__(self, sensor):
        self.sensor = sensor

    @torch.inference_mode()
    def __call__(self, source):
        rgba = camera.picture(source)
        return verified(rgba, stream_camera.observe(self.sensor, rgba))


def restore():
    from equisymbol.day import styles, glance, surrounding

    base = paired_capture.Camera.load(
        ROOT / "ink-pressure/pressure.safetensors",
        NETWORK,
        "pair",
        ROOT / "paired-type/grid.json",
        styles.CAMERA["grid"],
        "cpu",
    )
    dense = surrounding.predictor(
        ROOT / "two-sided-ink/dense.safetensors",
        base.register_ids.index(-1, local_glance.EXT),
    )
    detail = local_glance.Glass.load(
        ROOT / "handwriting/character/export/reader.json", glance.BRUSH, base
    )
    step = glance.strength((ROOT / "local-glance/strength.json").read_bytes())
    if base.network.training or any(v.requires_grad for v in base.network.parameters()):
        raise ValueError("Expected fixed visual weights")
    return observed_failures.Camera(base, dense, detail, step, "look")


def sensor():
    return port.Port(Camera(restore()), "strokes", NETWORK)
