"""Bind the supervised visual course and one training-only text instructor."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

OUT = Path("evidence/stream-v1/question-change")
HERE = Path("research/question_change")
HOME = Path(".local/stream-v1/question-change")
COURSE = HOME.parent / "reading-transfer" / "cohort"
GEOMETRY = OUT.parent / "reading-transfer" / "geometry.json"
POPULATION = GEOMETRY.with_name("population.json")
PROTOCOL = "e1bc669aebe33c526c447671358c18bbe62a09d13fc9fbafb11fdb4a2cd853b0"
PLAN = "b8423e39ba05eef3fee4026bf582e74606b94c519d28996908f5689068bbf358"
MODEL = "deepset/xlm-roberta-large-squad2"
REVISION = "dafe59921a75cdffc06ed3ad6e45c581b22b85cc"
ASSETS = {
    "model.safetensors": "576193300af48c0c1094085190d071fc55e22acf336343ca996d63a3839bb957",
    "config.json": "0629d4b60f84aac3789b4651b142e5c84abd34db0a3ca89c9ed9caf76e45fa1c",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
}
COUNT = 335002
PAIRS = 45842
NAMES = (
    "SQuAD",
    "CMRC",
    "DRCD",
    "NewsQA",
    "NaturalQuestionsShort",
    "HotpotQA",
    "AdversarialQA",
    "DuReader",
)
ZH = {"CMRC", "DRCD", "DuReader"}
INDEX = np.dtype([(k, "<u4") for k in ("group", "start", "q", "p", "address", "count")])
SPAN = 96
WINDOW = 512


def digest(f):
    h = hashlib.sha256()
    with Path(f).open("rb") as stream:
        while b := stream.read(4 << 20):
            h.update(b)
    return h.hexdigest()


def check(f, pin):
    if digest(f) != pin:
        raise ValueError(f"Changed input {f}")
    return Path(f)


def read(f, pin):
    return json.loads(check(f, pin).read_bytes())


def source(*names):
    return {name: digest(HERE / name) for name in names}


def save(f, data):
    f = Path(f)
    if f.exists():
        raise FileExistsError(f)
    f.parent.mkdir(exist_ok=True, parents=True)
    work = f.with_suffix(".part")
    work.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(work, f)
    print(f.stem, digest(f), flush=True)


def assets():
    # Download is an explicit preparation step. Never execute repository-supplied code.
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    directory = cache / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    for f, pin in ASSETS.items():
        check(directory / f, pin)
    return directory


def raw():
    check(OUT / "protocol.md", PROTOCOL)
    geometry = read(GEOMETRY, PLAN)
    data = read(POPULATION, geometry["bindings"]["population"])
    for name in ("index", "sites", "pairs.npy", "rows.jsonl.gz"):
        check(COURSE / name, data["private"][name])
    index = np.fromfile(COURSE / "index", INDEX)
    sites = np.fromfile(COURSE / "sites", "<u4")
    pairs = np.load(COURSE / "pairs.npy", allow_pickle=False)
    assert index.shape == (COUNT,) and pairs.shape == (PAIRS, 2)
    assert np.min(pairs) >= 0 and np.max(pairs) < COUNT and len(np.unique(pairs)) == 2 * PAIRS
    assert (index["count"] > 0).all() and np.array_equal(
        index["address"] + index["count"], index["count"].cumsum()
    )
    assert int(index["count"].sum()) == len(sites)
    assert list(data["collections"]) == list(NAMES)
    return geometry, index, sites, pairs
