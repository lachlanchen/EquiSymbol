"""Verify the original three TextVQA shards and pinned evaluation program. No answer read."""

from pathlib import Path
from hashlib import sha256
from tempfile import NamedTemporaryFile
import json
import requests

from research.reading_field import fetch

ROOT = Path.home() / ".cache/equisymbol/ink-prediction"
META = Path("evidence/stream-v1/ink-prediction/edition.json")
PIN = "6637e9185ce89e0d9e1010b0dcccb60274fa75dcf333508a0010a795a8a3984c"
CODE = ROOT / "m4c_evaluators.py"


def spec():
    body = META.read_bytes()
    if sha256(body).hexdigest() != PIN:
        raise ValueError("Different edition")
    return json.loads(body)


def shards():
    for name, rec in spec()["files"].items():
        p = ROOT / name
        fetch.verify(p, rec)
        yield p


def scoring():
    data = CODE.read_bytes()
    if sha256(data).hexdigest() != spec()["assessment"]["sha256"]:
        raise ValueError("Unexpected assessment code")
    return data


def obtain():
    root = "https://huggingface.co/datasets/{source}/resolve/{revision}/".format(
        **spec()
    )
    (ROOT / "data").mkdir(parents=True, exist_ok=True, mode=0o700)
    if not CODE.exists():
        response = requests.get(spec()["assessment"]["url"], timeout=30)
        response.raise_for_status()
        if sha256(response.content).hexdigest() != spec()["assessment"]["sha256"]:
            raise ValueError("Bad evaluator")
        with CODE.open("xb") as fp:
            fp.write(response.content)
    scoring()
    for name, rec in spec()["files"].items():
        f = ROOT / name
        if not f.exists():
            n = rec["size"]
            with NamedTemporaryFile(dir=f.parent, delete=False) as stream:
                tmp = Path(stream.name)
                try:
                    for i in range(0, n, fetch.CHUNK):
                        stream.write(
                            fetch.readpart(root + name, i, min(n, i + fetch.CHUNK), n)
                        )
                        print(f.name, stream.tell(), n, flush=True)
                    stream.flush()
                    fetch.verify(tmp, rec)
                    tmp.rename(f)
                finally:
                    tmp.unlink(missing_ok=True)
        fetch.verify(f, rec)
        print(f.name, rec["sha256"], flush=True)


if __name__ == "__main__":
    obtain()
