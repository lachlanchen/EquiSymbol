"""The optional short-answer update. The caller retains the original no-page reader."""

from hashlib import sha256
import json
from radial.stream_visual_slots import HOME

from . import page_path

FOLDER = HOME / "models/glyph-stream/follow-ink"
PIN = "3b462997341d42873e85c3c37745b0593ca2d3b268c2766853797b35878549a9"


def activate(owner):
    raw = (FOLDER / "fit.json").read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("The installed page reader manifest has changed")
    info = json.loads(raw)
    if info["format"] != "visual-page/1" or not all(
        owner.about[k] == info[k] for k in ("source", "revision", "base")
    ):
        raise ValueError("Use the original public backbone")
    model = page_path.attach(
        owner, FOLDER / info["reader"], label=info["arm"], expected=info["sha256"]
    )
    if model.about["components"]["adapter"] != info["parameters"]:
        raise ValueError("Changed page update")
    return model
