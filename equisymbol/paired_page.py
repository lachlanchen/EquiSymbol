"""Load the verified optical weights locally. The register keeps unknown shapes in ink."""

from hashlib import sha256
import json
from pathlib import Path
from . import paired_capture, stream_camera, paper_reader

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / ".local/stream-v1/paired-type"
CARD = ROOT / "evidence/stream-v1/paired-type/delivery.json"


def camera(spec, device="cpu"):
    name = spec["arm"]
    if name not in {"table", "pair"}:
        raise ValueError("Unknown line recognizer")
    return paired_capture.Camera.load(
        WEIGHTS / (name + ".safetensors"),
        spec["network"],
        name,
        WEIGHTS / "grid.json",
        spec["grid"],
        device,
    )


def read(pin):
    raw = CARD.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Wrong camera release")
    d = json.loads(raw)
    if not (
        d["stage"] == "delivery"
        and d["interchangeable"] is True
        and d["sessions"] == 512
        and d["same"] == 1024
        and d["base"] == paper_reader.ROOT
    ):
        raise ValueError("The camera has no verified application release")
    return d["optics"]


def load(pin, *, device="cpu", graphs=False, shared=None):
    return stream_camera.Reader.load(
        shared=shared, sensor=camera(read(pin), device), device=device, graphs=graphs
    )
