"""Fetch exactly one release per source. URLs in the records never contain access credentials."""

from pathlib import Path
import hashlib
import os
import sys
import time

import requests

from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha, read

PUB = Path("evidence/stream-v1/ancient/manuscripts/")
ROOT = Path(".local/stream-v1/ancient/manuscripts/")
BASE = Path(".local/stream-v1/materials/manuscripts")
PROTOCOL = "16d16e9e152b41650b1fd82e335d62f21d5f1f5a58f4f5f597c0e4efdad272e8"
ARCHIVES = {
    "han-nom": (
        "Aerbote88/nom-ocr-data",
        "e1a8556de738a7d3262152429594b036fc854996",
        "pages/train-00000-of-00001.parquet",
        "88d74e66a9d54e9fd2bd77e0617d8ca1cceceb313896669993ec82d927007dc6",
        130051181,
        "8f18bcab07165c69e970ad5af0292e6c20d0853a",
    ),
    "layout": (
        "AlroWilde/vertical_annotations",
        "ebcaee0a967f64d7d3a0cfba67e66613e18abb09",
        "vertical_annotations.zip",
        "3d78dfd2bd565bb41027cc36fba674897212ba44e747ca9180a7c4876e17ea01",
        361100846,
        "00197392559dbfcf3a4302cdbeeb4451d0697b06",
    ),
}


def location(k):
    return BASE / k / Path(ARCHIVES[k][2]).name


def valid(path, length, hash_):
    if length:
        return path.stat().st_size == length and sha(path) == hash_
    raw = path.read_bytes()
    return (
        len(raw) < 2**20
        and hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == hash_
    )


def acquire(url, path, length, hash_):
    if path.exists():
        if not valid(path, length, hash_):
            raise ValueError("unexpected local asset")
        return "present"
    partial = path.with_suffix(path.suffix + ".part")
    errors = []
    for i in range(4):
        try:
            with requests.get(
                url + ("?download=true" if i % 2 else ""), timeout=(15, 90), stream=True
            ) as resp:
                if resp.status_code != 200:
                    errors.append(resp.status_code)
                    continue
                with partial.open("wb") as out:
                    for chunk in resp.iter_content(2**20):
                        out.write(chunk)
                        if out.tell() > (length or 2**20):
                            raise ValueError("source too large")
            if not valid(partial, length, hash_):
                errors.append("hash")
                continue
            os.replace(partial, path)
            return dict(fetched=True, previous=errors)
        except requests.exceptions.RequestException as e:
            errors.append(type(e).__name__)
    raise ValueError(("unavailable", path.name, errors))


def verify(pin):
    if not __debug__ or sha(PUB / "material.md") != PROTOCOL or sha(PUB / "sources.json") != pin:
        raise ValueError("incorrect source receipt")
    doc = read(PUB / "sources.json")
    assert doc["loader"] == sha(__file__) and doc["protocol"] == PROTOCOL
    for key, (name, commit, member, hash_, size, card) in ARCHIVES.items():
        path = location(key)
        assert valid(path, size, hash_) and valid(path.parent / "README.md", None, card)
        assert doc["archives"][key]["sha256"] == hash_
    return doc


def main(pin):
    cg = cpu()
    start = time.perf_counter()
    assert not (PUB / "sources.json").exists() and pin == PROTOCOL == sha(PUB / "material.md")
    result = {}
    for k, (repo, commit, member, hash_, size, card) in ARCHIVES.items():
        path = location(k)
        path.parent.mkdir(exist_ok=True, parents=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/{commit}/"
        license_ = path.parent / "README.md"
        info = acquire(url + "README.md", license_, None, card)
        t = time.perf_counter()
        status = acquire(url + member, path, size, hash_)
        result[k] = dict(
            repository=repo,
            commit=commit,
            file=member,
            sha256=hash_,
            bytes=size,
            card_blob=card,
            card_sha256=sha(license_),
            card_action=info,
            action=status,
            seconds=time.perf_counter() - t,
        )
        print(k, hash_, time.perf_counter() - t, flush=True)
    write(
        PUB / "sources.json",
        dict(protocol=pin, loader=sha(__file__), archives=result, cost=receipt(cg, start)),
    )
    verify(sha(PUB / "sources.json"))
    print("sealed", sha(PUB / "sources.json"))


if __name__ == "__main__":
    main(*sys.argv[1:])
