"""Fetch the pinned Qwen3 checkpoint and the original SQuAD 1.1 data."""
import hashlib
from pathlib import Path

import requests

REVISION="c1899de289a04d12100db370d81485cdf75e47ca"
BASE="https://huggingface.co/Qwen/Qwen3-0.6B"
CHECKPOINT=Path(".local/qwen3-06b")
DATA=Path(".local/squad")
WEIGHTS="f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"


def checksum(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url,path,expected=None):
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        stage=path.with_suffix(path.suffix+".partial")
        with requests.get(url,stream=True,timeout=(15,120)) as response:
            response.raise_for_status()
            with stage.open("wb") as dest:
                for chunk in response.iter_content(2**20): dest.write(chunk)
        if expected and checksum(stage)!=expected: raise ValueError(path)
        stage.replace(path)
    if expected and checksum(path)!=expected: raise ValueError(path)
    print(path,checksum(path),flush=True)


if __name__=="__main__":
    for split in ("train","dev"):
        name=split+"-v1.1.json"
        fetch("https://rajpurkar.github.io/SQuAD-explorer/dataset/"+name,DATA/name)
    cache=Path.home()/".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"/REVISION
    for name in ("config.json","tokenizer.json","tokenizer_config.json","generation_config.json","model.safetensors"):
        dest=CHECKPOINT/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        if (cache/name).is_file() and not dest.exists(): dest.symlink_to((cache/name).resolve())
        fetch(BASE+"/resolve/"+REVISION+"/"+name+"?download=true",dest,WEIGHTS if name=="model.safetensors" else None)
