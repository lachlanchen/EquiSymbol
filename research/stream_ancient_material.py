"""Immutable address and data preparation for the matched AncientDoc study."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote
import csv
import hashlib
import re
import sys
import time
import unicodedata
from PIL import Image
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

PUBLIC = Path("evidence/stream-v1/ancient/")
LOCAL = Path(".local/stream-v1/ancient/")
MATERIAL = Path(".local/stream-v1/materials/ancient-doc")
IMAGES = MATERIAL / "pages"
INVENTORY = MATERIAL / "inventory.json"
ORIGINAL = MATERIAL / "label.csv"
MANIFEST = PUBLIC / "roster.json"
INSTALLED = PUBLIC / "images.json"
VERSION = "149c447ebff66792cee28e02000682820858f17b"
INDEX = "e00b1f7a2c4bcddb1ef6b399c6efe453d8c7d0a0d8232e0f066799aa05689e63"
CSV = "4dc642a7b2ed1d6c156f2392ca8807bacef44e8ae821c2707cb79ed6cd3b74ca"
PLAN = "d7318a63bba39936b9607987ffe1ff594665dc22c6fd648547f67eb8a119cd3b"


def key(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def normalized(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def pair(field):
    rows = [x.strip() for x in field.strip().splitlines()]
    if len(rows) not in (2, 4):
        return
    sample = []
    for j, x in enumerate(rows):
        marker = ("问题", "答案")[j % 2]
        m = re.fullmatch(marker + r"\s*" + str(j // 2 + 1) + r"\s*[：:]\s*(\S.*)", x)
        if not m:
            return
        sample.append(m[1])
    if sample[0][-1:] not in ("?", "？"):
        return
    if any(re.search(r"(?:问题|答案)\s*[0-9]\s*[：:]", x) for x in sample):
        return
    return sample[:2]


def partition(a, b):
    """Transitive closure of title, pixels or exact nonempty transcript."""
    link = {}

    def root(k):
        while k != link.setdefault(k, k):
            link[k] = link[link[k]]
            k = link[k]
        return k

    order = {}
    for name, sha_, text in zip(a, b[0], b[1], strict=True):
        for kind, val in [("pixels", sha_), ("text", text)]:
            if not val:
                continue
            left, right = root(name), root(order.setdefault((kind, val), name))
            link[max(left, right)] = min(left, right)
    return [root(name) for name in a]


def inventory():
    if sha(PUBLIC / "plan.md") != PLAN or sha(INVENTORY) != INDEX or sha(ORIGINAL) != CSV:
        raise ValueError("Unexpected materials")
    obj = read(INVENTORY)
    assert obj["sha"] == VERSION
    paths = defaultdict(list)
    for z in obj["siblings"]:
        name = Path(z["rfilename"])
        if name.suffix != ".png":
            continue
        assert name.parts[0] == "imgs" and ".." not in name.parts and z["lfs"]["size"] == z["size"]
        paths[(name.parts[-3], name.parts[-2] + name.name)].append(z)
    counts = Counter()
    entries = []
    with ORIGINAL.open(encoding="utf-8-sig", newline="") as stream:
        for i, r in enumerate(csv.DictReader(stream)):
            choices = paths[r["type"], r["name"]]
            if len({e["lfs"]["sha256"] for e in choices}) != 1:
                raise ValueError("ambiguous page")
            counts["rows"] += 1
            counts["duplicate_paths"] += len(choices) - 1
            item = min(choices, key=lambda x: x["rfilename"].encode())
            title = unicodedata.normalize(
                "NFKC", re.fullmatch(r"(.+)page_\d+\.png", r["name"])[1]
            ).casefold()
            text = normalized(r["OCR"])
            qa = pair(r["KNOWLAGE"])
            entries.append(
                dict(
                    title=title,
                    path=item["rfilename"],
                    image=item["lfs"]["sha256"],
                    index=i,
                    size=item["size"],
                    text=text,
                    qa=qa,
                    ocr=r["OCR"],
                )
            )
    titles = [r["title"] for r in entries]
    groups = partition(titles, ([r["image"] for r in entries], [r["text"] for r in entries]))
    counts.update(
        unique_titles=len(set(titles)),
        groups=len(set(groups)),
        png_paths=sum(map(len, paths.values())),
        png_hashes=len(set(z["lfs"]["sha256"] for a in paths.values() for z in a)),
    )
    keep = defaultdict(list)
    already = set()
    for x, group in zip(entries, groups, strict=True):
        if x["image"] in already:
            counts["repeated_image"] += 1
            continue
        already.add(x["image"])
        if not x["text"]:
            counts["empty_ocr"] += 1
            continue
        if not x["qa"]:
            counts["pair_not_admissible"] += 1
            continue
        keep[group].append(x)
    counts["eligible_rows"] = sum(map(len, keep.values()))
    names = sorted(
        [k for k, items in keep.items() if len(items) >= 2], key=lambda n: key("ancient/folio/v1/" + n)
    )
    counts["eligible_groups"] = len(names)
    counts["spare_groups"] = max(0, len(names) - 108)
    return counts, names, keep


def choose():
    t = time.perf_counter()
    cg = cpu()
    assert not MANIFEST.exists()
    LOCAL.mkdir(exist_ok=True, parents=True)
    counts, names, items = inventory()
    cases = defaultdict(list)
    hidden = defaultdict(list)
    for i, name in enumerate(names[:108]):
        part = "dev" if i < 12 else "test" if i < 60 else "reserve"
        group = key("ancient/folio/v1/" + name)
        for side, z in enumerate(
            sorted(items[name], key=lambda x: key("ancient/page/v1/" + x["image"]))[:2]
        ):
            q, a = z["qa"]
            use = dict(
                group=group,
                image=z["image"],
                bytes=z["size"],
                index=z["index"],
                side=side,
                ordinal=len(cases[part]),
                path_sha=key(z["path"]),
                question=key(q),
                answer=key(a),
                text=key(z["ocr"]),
            )
            cases[part].append(use)
            hidden[part].append((q, a, z["ocr"], z["path"]))
    private = {}
    for k in cases:
        p = LOCAL / (k + ".json")
        write(p, hidden[k])
        private[k] = sha(p)
    sizes = {k: len(v) for k, v in cases.items()}
    assert len({c["image"] for v in cases.values() for c in v}) == sum(sizes.values())
    write(
        MANIFEST,
        dict(
            plan=PLAN,
            code=sha(__file__),
            release=VERSION,
            inventory=INDEX,
            csv=CSV,
            counts=counts,
            sizes=sizes,
            private=private,
            cases=cases,
            eligible=sizes.get("test", 0) >= 64,
            cost=receipt(cg, t),
        ),
    )
    print("enrolled", sha(MANIFEST), counts, sizes)


def roster(pin):
    if not pin or sha(MANIFEST) != pin:
        raise ValueError("wrong source release")
    m = read(MANIFEST)
    if (
        m["code"] != sha(__file__)
        or m["plan"] != sha(PUBLIC / "plan.md")
        or m["csv"] != sha(ORIGINAL)
        or m["inventory"] != sha(INVENTORY)
        or not m["eligible"]
    ):
        raise ValueError("source drift")
    return m


def fetch(blob, session, urls):
    target = IMAGES / (blob["image"] + ".png")
    if target.exists():
        if sha(target) != blob["image"]:
            raise ValueError("corrupt on-disk original")
        return
    for turn in range(3):
        try:
            url = (
                "https://huggingface.co/datasets/ByteDance/AncientDoc/resolve/"
                + VERSION
                + "/"
                + quote(urls[blob["path_sha"]])
            )
            resp = session.get(url + (["", "?download=true", "?raw=true"][turn]), timeout=70)
            if resp.status_code == 429:
                raise RuntimeError("rate limited")
            if not resp.ok:
                raise ValueError(f"HTTP {resp.status_code}")
            if (
                len(resp.content) != blob["bytes"]
                or hashlib.sha256(resp.content).hexdigest() != blob["image"]
            ):
                raise ValueError("bad bytes")
            tmp = target.with_suffix(".part")
            tmp.write_bytes(resp.content)
            tmp.replace(target)
            return
        except (OSError, ValueError) as exc:
            print("retry", blob["index"], type(exc).__name__, turn + 1, flush=True)
    raise OSError("Unable to fetch a verified copy")


def obtain(pin):
    import requests

    t = time.perf_counter()
    cg = cpu()
    assert not INSTALLED.exists()
    m = roster(pin)
    urls = {key(x["rfilename"]): x["rfilename"] for x in read(INVENTORY)["siblings"]}
    diffs = {}
    IMAGES.mkdir(exist_ok=True)
    with requests.Session() as session:
        for split in ["dev", "test"]:
            geometry = []
            for i, row in enumerate(m["cases"][split]):
                fetch(row, session, urls)
                path = IMAGES / (row["image"] + ".png")
                assert sha(path) == row["image"]
                with Image.open(path) as im:
                    if im.format != "PNG":
                        raise ValueError("Unexpected decoder")
                    geometry.append(im.size)
                    im.verify()
                if (i + 1) % 8 == 0:
                    print(split, i + 1, round(time.perf_counter() - t, 2))
            diffs[split] = dict(dimensions=geometry, bytes=sum(c["bytes"] for c in m["cases"][split]))
            if split == "dev":
                write(LOCAL / "dev-verified.json", dict(roster=pin, pages=geometry))
    write(INSTALLED, dict(roster=pin, groups=diffs, cost=receipt(cg, t)))
    print("complete", sha(INSTALLED), [v["bytes"] for v in diffs.values()])


def inputs(pin, split):
    if split not in ("dev", "test"):
        raise ValueError("Unknown or reserved source")
    for x in roster(pin)["cases"][split]:
        raw = (IMAGES / (x["image"] + ".png")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == x["image"] and len(raw) == x["bytes"]
        yield x, raw


def dev(pin):
    m = roster(pin)
    p = LOCAL / "dev.json"
    assert sha(p) == m["private"]["dev"]
    for row, (q, a, text, path) in zip(m["cases"]["dev"], read(p), strict=True):
        assert (key(q), key(a), key(text)) == (row["question"], row["answer"], row["text"])
        yield row, q, a, text


if __name__ == "__main__":
    {"choose": choose, "obtain": obtain}[sys.argv[1]](*sys.argv[2:])
