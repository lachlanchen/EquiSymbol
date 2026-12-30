"""Restore the separately validated English CPU camera with a shared question reader."""

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evidence" / "stream-v1"


def validated(pin, root=ROOT):
    def read(folder, name, key):
        raw = (root / folder / (name + ".json")).read_bytes()
        if sha256(raw).hexdigest() != key:
            raise ValueError("The printed-page evidence changed")
        doc = json.loads(raw)
        if doc["stage"] != name:
            raise ValueError("Unexpected printed-page result")
        return doc

    def desktop(name, key):
        return read("desktop-reading", name, key)

    result = desktop("result-english", pin)
    seal = desktop("seal-english", result["seal"])
    release = desktop("english", seal["source"])
    first = read("stream-camera", "delivery", release["delivery"])
    check = read("stream-camera", "check", first["check"])
    if not (
        release["counts"]["sessions"] == seal["sessions"] == 1728
        and seal["verified"]
        and result["qualifies"]
        and result["verified"]
        and result["gates"]
        and all(result["gates"].values())
        and first["qualifies"]
        and check["verified"]
        and check["qualifies"]
    ):
        raise ValueError("English screen reading has no qualifying desktop evaluation")
    return result


def load(pin, shared):
    validated(pin)
    from .stream_camera import Reader

    eye = Reader.load(shared=shared)
    if eye.base is not shared:
        raise ValueError("The screen reader requires one shared language model")
    return eye
