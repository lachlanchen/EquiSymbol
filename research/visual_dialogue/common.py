"""Addresses, file integrity and input-only guard for the visual dialogue experiment."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
import resource
import unicodedata

import orjson

from equisymbol.visual_dialogue.ink import FONT_HOME, FACES

BASE = Path("evidence/stream-v1")
HOME = Path(".local/stream-v1")
E = BASE / "visual-dialogue"
W = HOME / "visual-dialogue"
ML = Path(".local/multimodal")
R = Path("research/visual_dialogue")
M = Path("equisymbol/visual_dialogue")
RULE = "247c901ecfb45398ffae5cdc48f5016422f33bf7550d2c9b71d85cfb21b4003b"
PINS = {
    "shelf/questions.json": "8790841b42b1f7d3fcd359aa558e2f458b5e18be557c1d8f897af1e180cab56d",
    "shelf/test.json": "2329d47758e2e29d2feea2685194b49b826b4fb131ab8694d1d517ebe7f6f119",
    "shelf/fit.json": "22a5682db9ddd5c8e86d032b3d81c2679824e544545487446a95f1aec6c08cb6",
    "reading-transfer/population.json": "1ac3ae22ad649dc1b48c40fc0f579afaaf1713558b45fdb106062a65ecb3d761",
    "answer-prediction/transfer/sources.json": "1a8558fffb418785b6c769b00dcc67b6bc6136e33539dc83d6348161017486bd",
    "chat/parallel.json": "18dc1ff5e20672a482ee48c87c545705bb1906ddb4c6b879766afc2d994d0612",
}
RELATED = {
    "test.jsonl": "a83c08dd7b0c89a70933253cfa2dab24fca4bce38cbd15ece55830ad64318f31",
    "validation.jsonl": "5a3ebd45111475ef614dc06285e4674db5548f7e775a0832897e4219a27eb573",
    "long-vision-v1/data.json": "0c6295f969a9d218e926785f556f95d597f0747a04844eb0f2221f5269604db2",
}
SEED = 1200356
NEWSPAPER = {
    "en": "f23b5d6a57ba376eab8b75a5d5c53fd639e915e849e4f47c415555482be88e27",
    "zh": "311219ddaed2cdb53542ba126d898fc8df3ccc3c01782b31ae94b18f5fbca43e",
}
COPY = {
    "en": "Copy the shortest continuous passage fragment that exactly answers the question. Give only that fragment in the original language. Question — ",
    "zh": "从原文中摘录能准确回答问题的最短连续片段。只输出原文中的这个片段。问题——",
}
TRANSLATE = {
    "en": "Translate this into English. Give only the translation.",
    "zh": "请把这段内容翻译成中文。只给译文。",
}
SURFACE = (
    "equisymbol/visual_dialogue/ink.py",
    "radial/stream_folio.py",
    "radial/stream_raster.py",
    "radial/ilm/tokens.py",
)
BASE_SOURCE = ("research/visual_dialogue/common.py", *SURFACE)
VIEWS = ("photograph", "replacement", "typed")
ARMS = ("untouched", "answers", "predict")
STOP = ("stop", "close")


def digest(x):
    return sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def sha(path):
    h = sha256()
    with Path(path).open("rb") as fd:
        for blob in iter(lambda: fd.read(1 << 20), b""):
            h.update(blob)
    return h.hexdigest()


def check(path, expected):
    if not expected or sha(path) != expected:
        raise ValueError(f"File changed: {path}")
    return Path(path)


def pins(files):
    return {str(path): sha(path) for path in files}


def verify(files):
    for path, pin in files.items():
        check(path, pin)


def read(path, expected=None):
    if expected is not None:
        check(path, expected)
    return orjson.loads(Path(path).read_bytes())


def source(key):
    return read(BASE / key, PINS[key])


def consume(path, pin):
    with gzip.open(check(path, pin), "rb") as fd:
        for line in fd:
            yield orjson.loads(line)


def install(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return sha(path)


def save(path, record):
    b = (
        json.dumps(
            record, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False
        )
        + "\n"
    ).encode()
    return install(path, lambda stream: stream.write(b))


def rows(path, records):
    def write(stream):
        with gzip.GzipFile(
            filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=3
        ) as out:
            for r in records:
                out.write(
                    orjson.dumps(
                        r, option=orjson.OPT_SORT_KEYS | orjson.OPT_APPEND_NEWLINE
                    )
                )

    return install(path, write)


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def identity(s):
    return digest("".join(normalize(s).split()))


def timeline():
    stat = resource.getrusage(resource.RUSAGE_SELF)
    return (time.perf_counter(), stat.ru_stime + stat.ru_utime)


def cost(start):
    now = timeline()
    r = dict(
        wall_s=now[0] - start[0],
        cpu_s=now[1] - start[1],
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cores=sorted(os.sched_getaffinity(0)),
        invocation=os.environ.get("INVOCATION_ID"),
    )
    for key in ("memory.max", "memory.peak", "memory.swap.max", "memory.swap.peak"):
        p = (
            Path("/sys/fs/cgroup")
            / Path("/proc/self/cgroup").read_text().split("::")[-1].strip().lstrip("/")
            / key
        )
        if p.exists():
            r[key] = p.read_text().strip()
    return r


def start():
    if (
        not __debug__
        or len(os.sched_getaffinity(0)) != 1
        or not os.environ.get("INVOCATION_ID")
    ):
        raise RuntimeError("The registered release uses one counted CPU")
    tick = timeline()
    data = cost(tick)
    if data.get("memory.swap.max") != "0" or int(data["memory.max"]) > 20 << 30:
        raise RuntimeError("Bounded memory and zero swap are required")
    check(E / "protocol.md", RULE)
    return tick


def common():
    return {
        **pins(BASE_SOURCE),
        **pins(FONT_HOME / f for f, i in FACES),
        str(E / "protocol.md"): RULE,
    }


def closed(path, pin):
    if not pin:
        raise ValueError("An external receipt digest is required")
    record = read(E / path, pin)
    verify(record["bindings"])
    return record


def roster(pin):
    record = closed("panel.json", pin)
    files = record["private"]
    cases = list(consume(W / "panel.jsonl.gz", files["panel.jsonl.gz"]))
    assert [r["id"] for r in cases] == [q["id"] for q in record["cases"]]
    assert Counter(r["task"] for r in cases) == record["tasks"]
    return cases


def frames(pin):
    info = closed("panel.json", pin)
    return check(W / "panel.zip", info["private"]["panel.zip"])
