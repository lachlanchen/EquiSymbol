"""Recover authenticated training files. Leave the publisher text outside the release."""

from pathlib import Path
from hashlib import sha256
import os
import requests
from research.stream_legend import sha

PUBLIC = Path("evidence/stream-v1/reading-transfer")
PRIVATE = Path(".local/stream-v1/reading-transfer")
ARCHIVES = PRIVATE / "originals"
RULE = "dfa9a9e56b6e66cb5c04e24db8f38157b163333ed6fc68ba6f186bb875dea7b9"
MRQA = "https://s3.us-east-2.amazonaws.com/mrqa/release/v2/train/"
HUB = "https://huggingface.co/datasets/UCLNLP/adversarial_qa/resolve/main/adversarialQA/"
FILES = {
    "NewsQA": (56451248, "f1ccbf2d259ce1094aacde21a53592894248e5778814205dac94f0b086dbe968"),
    "NaturalQuestionsShort": (
        116612493,
        "6cdac324664b94b60be3203a077bf361d0bfa68a17af9b71def1186a6958a68c",
    ),
    "HotpotQA": (107394872, "3a94712c073dc9f29d88ac149faa01ef9c7c089f97ee25d9cbac39387550825d"),
    "AdversarialQA": (4348721, "0010a888ffe67a4da4afb7a9cbb7e0e77daaf02aaf055ee1697c88519afb94d8"),
}


def path(k):
    if k not in FILES:
        raise KeyError(k)
    ext = ".parquet" if k == "AdversarialQA" else ".jsonl.gz"
    return ARCHIVES / (k + ext)


def url(k):
    return HUB + "train-00000-of-00001.parquet" if k == "AdversarialQA" else MRQA + path(k).name


def verify():
    if not __debug__ or sha(PUBLIC / "protocol.md") != RULE:
        raise ValueError("Use the registered filters")
    manifest = {}
    for k, (size, stamp) in FILES.items():
        f = path(k)
        if f.stat().st_size != size or sha(f) != stamp:
            raise ValueError(f"Changed training source {k}")
        manifest[k] = dict(bytes=size, sha256=stamp, url=url(k))
    return manifest


def obtain():
    ARCHIVES.mkdir(parents=True, exist_ok=True)
    for k, (size, stamp) in FILES.items():
        f = path(k)
        if not f.exists():
            part = f.with_suffix(".part")
            h = sha256()
            with requests.get(url(k), timeout=(20, 90), stream=True) as reply:
                reply.raise_for_status()
                with part.open("xb") as out:
                    for block in reply.iter_content(262144):
                        h.update(block)
                        out.write(block)
                        if out.tell() > size:
                            raise ValueError("Oversized response")
            if part.stat().st_size != size or h.hexdigest() != stamp:
                raise ValueError(f"Unverified download for {k}")
            os.link(part, f)
            part.unlink()
    print(verify())


if __name__ == "__main__":
    obtain()
