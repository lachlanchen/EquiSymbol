"""A line camera with two coordinates and exposure to varied handwriting."""

from hashlib import sha256
import json
from pathlib import Path

from . import paired_capture, stream_camera, paper_reader

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / ".local/stream-v1/writing-hands"
GRID = WEIGHTS.parent / "paired-type" / "grid.json"
CARD = ROOT / "evidence/stream-v1/writing-hands/delivery.json"
CHECK = "7704f21f77135926e291595fa202ce3f3bdf0481b1469e84c4348db307f018e4"


def camera(spec, device="cpu"):
    if spec["arm"] != "hands":
        raise ValueError("Unexpected handwriting camera")
    return paired_capture.Camera.load(
        WEIGHTS / "hands.safetensors",
        spec["network"],
        "pair",
        GRID,
        spec["grid"],
        device,
    )


def read(pin):
    raw = CARD.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Wrong handwriting release")
    d = json.loads(raw)
    if not (
        d["stage"] == "delivery"
        and d["check"] == CHECK
        and d["interchangeable"] is True
        and d["sessions"] == 1024
        and d["displaced"] == 256
        and d["same"] == 2048
        and d["base"] == paper_reader.ROOT
    ):
        raise ValueError("The camera has no verified application release")
    return d["optics"]


def load(pin, *, device="cpu", graphs=False, shared=None):
    return stream_camera.Reader.load(
        shared=shared, sensor=camera(read(pin), device), device=device, graphs=graphs
    )
