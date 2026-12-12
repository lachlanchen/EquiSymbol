"""Attach the retained 7.5B-target continuation snapshot to the optical release."""

import json
from pathlib import Path
from radial.stream_engine import verify, HERE
from radial.stream_shelf import file_hash

BASE = "evidence/stream-v1/preview/camera.json"
PARENT = "801ea2a03bb5b0243d4fd244fae727d638da44bace2d44f32a3c23c38462015c"
STATE = ".local/stream-v1/corpus-training/checkpoints/language-057344.safetensors"
PIN = "5ec63dce4bc0a0d3434128cf1082a084af2042493ee109236d4460f061165d38"
DEST = "evidence/stream-v1/desk/model.json"


def build():
    if not __debug__ or file_hash(BASE) != PARENT or file_hash(STATE) != PIN:
        raise ValueError("Unverified local model")
    progress = json.loads(Path(".local/stream-v1/corpus-training/progress.json").read_bytes())
    record = next(x for x in progress["evaluations"] if x["step"] == 57344)
    assert record["file"] == Path(STATE).name and record["weights"] == PIN
    a = json.loads(Path(BASE).read_bytes())
    assert a["mode"] == "continuation" and a["components"]["language"] == record["parameters"]["total"]
    old = a["language"]["file"]
    assert Path(old).stat().st_size == Path(STATE).stat().st_size
    a["language"]["file"] = STATE
    del a["bindings"][old]
    a["bindings"][STATE] = PIN
    a["weights_step"] = 57344
    a["checkpoint"] = dict(base=PARENT, loss=record["loss"], targets=57344 * 131072)
    verify(a, HERE)
    p = Path(DEST)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and json.loads(p.read_bytes()) != a:
        raise FileExistsError(p)
    p.write_text(json.dumps(a, indent=2, ensure_ascii=False) + "\n")
    print(p, file_hash(p))


if __name__ == "__main__":
    build()
