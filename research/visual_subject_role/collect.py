"""Qualification only. Do not give titles, authors or original prompts to a model."""

import datetime as dt
import hashlib
import html
import os
import re
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter, sleep
from zipfile import ZipFile
import orjson
import requests

S = Path("evidence/stream-v1/visual-subject-role")
BASE = Path.home() / ".cache/equisymbol/visual-subject-role"
DUREADER = Path("../ImagizedLanguageModel/data/raw/dureader2/dureader_raw.zip")
PLAN = "a27539905194bea3688153085eb9584ba4c77343704f8230ef841e30dd94a287"
SEED = 1200437
END = 1767225599
TAGS = ("etymology", "character-origin", "glyph-origin", "character-evolution")
RUNS = ("stack", "search", "zhidao")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
CUE = re.compile(
    r"这个字|字的|汉字|字怎|字读|字是|字念|字有|字意|字在|字用|字拼|字五|字能|怎么念|怎么读|读什么|读音|多少画|几画|笔画|笔顺|繁体|简体字|字形|甲骨文|金文|篆书|小篆|草书|行书|书法|偏旁|部首|造字|象形|形声|字源|篆体|字义|字音|发音|拼音|异体|组词|拆字|写法|字根|是多音字"
)
ENC = orjson.OPT_SORT_KEYS | orjson.OPT_APPEND_NEWLINE


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 21), b""):
            h.update(b)
    return h.hexdigest()


def stack(paths):
    items = {}
    with requests.Session() as net:
        for tag in TAGS:
            for page in range(1, 21):
                f = BASE / f"stack-{tag}-{page}.json"
                if f.exists():
                    record = orjson.loads(f.read_bytes())
                else:
                    r = net.get(
                        "https://api.stackexchange.com/2.3/questions",
                        params=dict(
                            pagesize=100,
                            page=page,
                            site="chinese",
                            tagged=tag,
                            sort="creation",
                            order="asc",
                            todate=END,
                        ),
                        timeout=(10, 60),
                    )
                    r.raise_for_status()
                    packet = r.json()
                    assert packet.get("items") is not None and "has_more" in packet
                    cols = (
                        "question_id",
                        "title",
                        "link",
                        "content_license",
                        "creation_date",
                        "tags",
                    )
                    record = dict(
                        items=[
                            {
                                k: (v.get(k) if k == "content_license" else v[k])
                                for k in cols
                            }
                            for v in packet["items"]
                        ],
                        more=packet["has_more"],
                        url=r.url,
                        received_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    )
                    save(f, record)
                    if packet.get("backoff"):
                        sleep(packet["backoff"])
                paths[f.name] = digest(f)
                for row in record["items"]:
                    assert row["creation_date"] <= END and tag in row["tags"]
                    key = row["question_id"]
                    if key in items and items[key]["title"] != row["title"]:
                        raise RuntimeError("Edited during capture")
                    items[key] = row
                if not record["more"]:
                    break
    for k in sorted(items):
        yield k, html.unescape(items[k]["title"])


def baidu(bank, name):
    if name not in ("search", "zhidao"):
        raise ValueError("Original training files only")
    with bank.open(f"raw/trainset/{name}.train.json") as src:
        for b in src:
            r = orjson.loads(b)
            yield r["question_id"], r["question"]


def rank(src, ident):
    return sha(f"{SEED}/{src}/{ident}".encode())


def filter_one(src, t):
    if not t.strip() or len(t) > 100 or len(t.splitlines()) != 1:
        return "size"
    if re.search(r"(https?://|www\.|\.com\b|\.cn\b|\.net\b)", t, re.I):
        return "web"
    if not HAN.search(t):
        return "absent"
    if src != "stack" and not CUE.search(t):
        return "cue"
    return None


def sample(src, items, seen):
    counts = Counter()
    accepted = []
    for ident, t in items:
        counts["n"] += 1
        key = " ".join(t.split())
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        reason = filter_one(src, t)
        if reason:
            counts[reason] += 1
            continue
        accepted.append(dict(src=src, key=ident, rank=rank(src, ident), text=t))
    accepted.sort(key=lambda r: r["rank"])
    counts["screened"] = len(accepted)
    counts["review"] = min(600, len(accepted))
    chosen = accepted[:600]
    assert len(set(v["key"] for v in chosen)) == len(chosen)
    return chosen, dict(counts)


def save(f, r):
    with f.open("xb") as fd:
        fd.write(orjson.dumps(r, option=ENC))


def main(pin):
    os.umask(0o077)
    BASE.mkdir(mode=0o700, exist_ok=True, parents=True)
    if (
        pin != PLAN
        or digest(S / "sources.md") != pin
        or (S / "screen.json").exists()
        or BASE.stat().st_mode & 0o077
    ):
        raise RuntimeError("Require a new sealed qualification")
    t = perf_counter()
    paths = {}
    selected = []
    seen = set()
    sizes = {}
    with ZipFile(DUREADER) as z:
        for src in RUNS:
            data = stack(paths) if src == "stack" else baidu(z, src)
            rows, counts = sample(src, data, seen)
            selected.extend(rows)
            sizes[src] = counts
            print(src, counts, flush=True)
    save(BASE / "screen.json", selected)
    stamp = dict(
        plan=PLAN,
        seed=SEED,
        code=digest(Path(__file__)),
        du=digest(DUREADER),
        pages=paths,
        sizes=sizes,
        roster=digest(BASE / "screen.json"),
        elapsed=perf_counter() - t,
    )
    out = S / "screen.json"
    save(out, stamp)
    out.chmod(0o644)
    print("screen", digest(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
