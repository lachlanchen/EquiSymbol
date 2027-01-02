"""Only activate a completed and independently checked single-writer fit."""

from hashlib import sha256
from pathlib import Path
import json

HOME = Path(__file__).resolve().parents[2]
EVIDENCE = HOME / "evidence/stream-v1/shared-courses"
CHECK = "93f801682ca86b15f3999eed8582506b820583a934ad43b07d622d0d0134df05"


def read(name, pin):
    if pin is None:
        raise ValueError("This installation has no verified shared model")
    raw = (EVIDENCE / (name + ".json")).read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("The shared model evidence changed")
    doc = json.loads(raw)
    if doc.get("stage") != name or doc.get("verified") is not True:
        raise ValueError("Incomplete verification")
    return doc


def model():
    check = read("check", CHECK)
    score = read("score", check["score"])
    fit = read("fit", score["fit"])
    if check["recommend"] != score["decision"]["recommend"] or check["rows"] != 6428:
        raise ValueError("The score summaries disagree")
    return fit["files"]["common.safetensors"], fit["terminal"], bool(check["recommend"])
