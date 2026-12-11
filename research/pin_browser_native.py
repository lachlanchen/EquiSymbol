"""Publish immutable asset addresses for the native browser, after committing the weights."""
import hashlib
import json
from pathlib import Path
import subprocess

REPO = Path(__file__).resolve().parents[1]
ASSETS = Path("models/native-glyph")


def pin():
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
    paths = ["model.safetensors","tokenizer.json","release.json"]
    hashes = {}
    for name in paths:
        path = ASSETS / name
        disk = (REPO / path).read_bytes()
        committed = subprocess.check_output(["git","show",f"{revision}:{path}"],cwd=REPO)
        if disk != committed:
            raise ValueError(f"Commit the release before pinning {path}")
        hashes[name]=hashlib.sha256(disk).hexdigest()
    release=json.loads((REPO / ASSETS / "release.json").read_bytes())
    if release["weights"] != hashes["model.safetensors"]:
        raise ValueError("Native release disagrees with weights")
    dest=REPO / "docs/chat/native/checkpoint.json"
    dest.write_text(json.dumps(dict(revision=revision,step=release["step"],files=hashes),indent=2)+"\n")


if __name__ == "__main__":
    pin()
