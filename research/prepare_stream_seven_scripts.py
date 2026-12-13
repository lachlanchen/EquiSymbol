"""Reserve a private sample, then retrieve only the named originals. No decoding of labels from paths by the model."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from urllib.parse import quote
import stat
import sys
import time
import os
import io
from PIL import Image
import requests
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.stream_jiezi_inventory import RELEASE, FOLDER, LEDGER, PUBLIC

PRIVATE = LEDGER.parent / "external"
PANEL = PRIVATE / "selected.jsonl.gz"
STORE = PRIVATE / "original"
OUT = PUBLIC.parent / "external"
PLAN = OUT / "plan.md"
SPLIT = OUT / "selection.json"
CONFIRM = OUT / "originals.json"
URL = f"https://huggingface.co/datasets/Ran0/JieZi/resolve/{RELEASE}/"
STYLES = {
    "甲骨文": "oracle",
    "金文": "bronze",
    "战国文字": "warring_states",
    "篆书": "seal",
    "隶书": "clerical",
    "楷书": "regular",
    "草书": "cursive",
}


def assign(rows, count=80):
    labels = defaultdict(set)
    for row in rows:
        labels[row["sha"]].update(map(tuple, row["labels"]))
    groups = defaultdict(list)
    invalid = Counter()
    for row in rows:
        if not {"script", "headword"}.issubset(row["tasks"]):
            invalid["without_both"] += 1
            continue
        if len(labels[row["sha"]]) != 1 or len(row["labels"]) != 1:
            invalid["conflicting_or_missing"] += 1
            continue
        s, c = row["labels"][0]
        name = row["name"]
        folder, cp, kind, filename = name.split("/")
        if folder != "images" or not kind.isalpha() or ".." in name or not filename:
            raise ValueError("Path type")
        if len(c) != 1 or c == "\u200c" or 0xD800 <= ord(c) <= 0xDFFF or cp != f"U+{ord(c):04X}":
            invalid["not_one_matching_scalar"] += 1
            continue
        key = sha256("\x00".join(("external-script/v1", s, c, name)).encode()).hexdigest()
        groups[STYLES[s]].append(
            dict(name=name, sha=row["sha"], length=row["length"], rank=key, script=STYLES[s], c=c)
        )
    tally = {}
    output = []
    for style in STYLES.values():
        records = sorted(groups[style], key=lambda r: (r["rank"], r["name"]))
        first = {}
        for record in records:
            first.setdefault(record["c"], record)
        selected = list(first.values())[:count]
        output.extend(selected)
        tally[style] = dict(addresses=len(records), heads=len(first), selected=len(selected))
    if len(set(r["sha"] for r in output)) != len(output):
        raise ValueError("Repeated content in sample")
    return output, tally, dict(invalid)


def reserve(source, plan):
    if SPLIT.exists() or PANEL.exists():
        raise FileExistsError(SPLIT)
    if sha(PUBLIC) != source or sha(PLAN) != plan or read(PUBLIC)["release"] != RELEASE:
        raise ValueError("Wrong experiment")
    ledger = read(PUBLIC)["inventory"]
    output, tally, drops = assign(list(load_rows(LEDGER, ledger)))
    write(
        SPLIT,
        dict(
            source=source,
            release=RELEASE,
            plan=plan,
            script=sha(__file__),
            ledger=ledger,
            excluded=drops,
            eligible=tally,
            sufficient=all(a["selected"] >= 32 for a in tally.values()),
            entries=len(output),
            sample=save_rows(PANEL, output),
        ),
    )
    print("reserved", len(output), sha(SPLIT))


def selected(expected):
    if sha(SPLIT) != expected:
        raise ValueError("Wrong reservation")
    info = read(SPLIT)
    if (
        info["release"] != RELEASE
        or info["source"] != sha(PUBLIC)
        or info["plan"] != sha(PLAN)
        or not info["sufficient"]
        or info["ledger"] != sha(LEDGER)
    ):
        raise ValueError("Wrong inputs or insufficient coverage")
    return list(load_rows(PANEL, info["sample"]))


def original(row):
    file = STORE / row["sha"]
    if not stat.S_ISREG(file.lstat().st_mode) or file.stat().st_size != row["length"]:
        raise ValueError("Image changed")
    value = file.read_bytes()
    if sha256(value).hexdigest() != row["sha"]:
        raise ValueError("Image changed")
    return value


def verify(row, data):
    if len(data) != row["length"] or sha256(data).hexdigest() != row["sha"]:
        raise ValueError("Publisher digest mismatch")
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > 16_777_216:
            raise ValueError("Oversize")
        im.load()
        return im.format, im.size


def fetch(row, session):
    target = STORE / row["sha"]
    if target.exists():
        return verify(row, original(row)), 0
    if row["length"] > 20_000_000:
        raise ValueError("Oversize")
    status = None
    for attempt in range(4):
        start = time.monotonic()
        try:
            url = URL + quote(FOLDER + row["name"], safe="/")
            with session.get(url, timeout=(8, 25), stream=True) as response:
                status = response.status_code
                if status == 200:
                    data = bytearray()
                    for b in response.iter_content(chunk_size=8192):
                        data.extend(b)
                        if len(data) > row["length"]:
                            raise ValueError("Oversized content")
                    if len(data) == row["length"]:
                        meta = verify(row, data)
                        tmp = target.with_suffix(".partial")
                        tmp.write_bytes(data)
                        os.replace(tmp, target)
                        return meta, attempt + 1
        except requests.RequestException:
            status = "network"
        finally:
            time.sleep(max(0, 1.01 - (time.monotonic() - start)))
        if status in (401, 403, 404):
            break
        time.sleep(min(16, 2 ** (attempt + 1)))
    return None, status


def retrieve(pin):
    entries = selected(pin)
    if CONFIRM.exists():
        raise FileExistsError(CONFIRM)
    start = time.monotonic()
    STORE.mkdir(parents=True, exist_ok=True, mode=0o700)
    status = Counter()
    progress = Counter()
    sizes = []
    total = 0
    with requests.Session() as session:
        for i, row in enumerate(entries):
            meta, attempts = fetch(row, session)
            if not meta:
                status[str(attempts)] += 1
                if sum(status.values()) >= 6 and i < 12:
                    raise RuntimeError("Network not providing verified originals " + str(status))
            else:
                progress[row["script"]] += 1
                sizes.append(meta[1])
                total += row["length"]
            if (i + 1) % 25 == 0:
                print(i + 1, len(sizes), dict(status), round(time.monotonic() - start, 1))
    write(
        CONFIRM,
        dict(
            selection=pin,
            script=sha(__file__),
            available=dict(progress),
            missing=dict(status),
            shapes=len(set(sizes)),
            bytes=total,
            received=len(sizes),
            seconds=time.monotonic() - start,
        ),
    )
    print("verified", len(sizes), sha(CONFIRM))


if __name__ == "__main__":
    {"reserve": reserve, "fetch": retrieve}[sys.argv[1]](*sys.argv[2:])
