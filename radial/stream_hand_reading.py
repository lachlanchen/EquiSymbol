"""Restore the optional fits for different handwriting with the original glyph bank."""

from pathlib import Path
import torch
from safetensors.torch import load_file
from .stream_optical_words import OpticalReader, BASE, record, checked

OUT = Path("evidence/stream-v1/visual-selection/attention/editions/recognition/")
LOCAL = Path(".local/stream-v1/visual-selection/attention/editions/recognition/")
PRINT = "da9bf0b51f2557ea292a766410b8b89a0c1e1efbc8811932072ee6b6a23c3d83"
PARENT = "77521074cd997331aec8ac4611d1fbddea1491a63fced331ae2b86f5778160de"


def reader(arm, pin, *, root=BASE, device="cpu"):
    if arm not in ("print", "hands"):
        raise ValueError("Choose a terminal continuation")
    info = record(Path(root) / OUT / (arm + "-fit.json"), pin)
    if info["parent"] != PARENT or info["arm"] != arm or info["steps"] != 30081:
        raise ValueError("Different parent or schedule")
    eye = OpticalReader.load(PRINT, "field", device=device, root=root)
    if eye.layer.sizes() != info["parameters"]:
        raise ValueError("Incompatible reading layer")
    file = checked(Path(root) / LOCAL / (arm + ".safetensors"), info["weights"])
    state = load_file(str(file))
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Nonfinite reader")
    eye.layer.load_state_dict(state, strict=True)
    return eye
