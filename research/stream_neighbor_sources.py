"""Make a target-blind training inventory for evidence by unidentified drawing."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import time
import unicodedata
import sys

from research import stream_manuscript_sources as material
from research.emit_stream_manuscripts import original
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

PUB = material.PUB / "context"
ROOT = material.ROOT / "context"
MATERIAL = "4ce6683ed4fca8bb146cf8eeb5fc66a7be826cd7136c9234d4aabc5c242b5878"
INVENTORY = "ba0f60392a4ddda0e6e509601a3eda148f4f4cb854e97a7d369342e2689805e4"
DECISION = PUB / "enrollment.json"
PREPARED = ROOT / "learning.jsonl.gz"


def verified():
    if not __debug__ or sha(PUB / "material.md") != MATERIAL:
        raise ValueError("Wrong source plan")
    material.certify(INVENTORY)
    path = Path(material.ROOT).parent / "reading/names.txt"
    if sha(path) != original()["reference"]["symbols"]:
        raise ValueError("Unverified alphabet")
    labels = path.read_bytes().decode()
    assert len(labels) == 21760
    return set(labels)


def rank(role, page, offset):
    if role not in ("question", "donor"):
        raise ValueError("Unknown role")
    return sha256(f"stream-neighbor/1/{role}/{page}/{offset}".encode("utf8")).hexdigest()


def literal(item):
    s = item["text"] or ""
    if len(s) != 1 or s.isspace() or item["uncertain"] or unicodedata.category(s) in ("Cc", "Cs"):
        return None
    return s


def package(meta, image, chars):
    assert material.fingerprint(image) == meta["rgba"]
    result = []
    for g in chars:
        x, y, w, h = g["bbox_px"]
        box = (x, y, x + w, y + h)
        assert 0 <= x < x + w <= image.width and 0 <= y < y + h <= image.height
        surface = material.fingerprint(image.crop(box))
        result.append(
            dict(box=list(box), offset=g["offset"], sha=surface, scalar=literal(g), raw=g["text"] or "")
        )
    assert all(a["offset"] < b["offset"] for a, b in zip(result, result[1:]))
    return dict(
        id=meta["row"], group=meta["group"], source=meta["source"], split=meta["split"], cells=result
    )


def choose(pages, alphabet, cap, seen=frozenset()):
    pools = defaultdict(list)
    for page in pages:
        for j, c in enumerate(page["cells"]):
            if c["scalar"] is not None:
                pools[page["group"], c["scalar"]].append(
                    (rank("donor", page["source"], c["offset"]), page["id"], j, c["sha"])
                )
    for a in pools.values():
        a.sort()
    count = Counter()
    labels = set()
    all_groups = set()
    used = set()
    per_group = Counter()
    seen_pixels = {c["sha"] for p in pages for c in p["cells"]}
    for p in pages:
        cells = p["cells"]
        count.update(pages=1, crops=len(cells))
        surface = {c["sha"] for c in cells}
        frequencies = Counter(c["raw"] for c in cells)
        compat = defaultdict(set)
        for y in cells:
            if y["scalar"]:
                compat[unicodedata.normalize("NFKC", y["scalar"])].add(y["scalar"])
        choices = []
        for j in range(1, len(cells) - 1):
            c = cells[j]
            s = c["scalar"]
            if s is None or frequencies[s] != 1:
                continue
            if len({y["sha"] for y in cells[j - 1 : j + 2]}) != 3:
                count["indistinguishable_neighbors"] += 1
                continue
            donor = next(
                (a for a in pools[p["group"], s] if a[1] != p["id"] and a[3] not in surface), None
            )
            if donor is None:
                count["no_donor"] += 1
                continue
            choices.append(
                dict(
                    pos=j,
                    rank=rank("question", p["source"], c["offset"]),
                    donor=list(donor[1:3]),
                    outside=s not in alphabet,
                    supplementary=ord(s) > 0xFFFF,
                    collision=len(compat[unicodedata.normalize("NFKC", s)]) > 1,
                    query_seen=donor[3] in seen,
                    key_seen=c["sha"] in seen,
                    other_seen=any(v["sha"] in seen for v in [cells[j - 1], cells[j + 1]]),
                )
            )
        count["eligible"] += len(choices)
        p["pairs"] = sorted(choices, key=lambda z: z["rank"])[:cap]
        count["usable_pages"] += int(bool(p["pairs"]))
        for rec in p["pairs"]:
            labels.add(cells[rec["pos"]]["scalar"])
            all_groups.add(p["group"])
            per_group[p["group"]] += 1
            used.add(rec["donor"][0])
            count["selected"] += 1
            count["disjoint"] += int(not rec["key_seen"] and not rec["query_seen"])
            count.update(k for k, v in rec.items() if v is True)
    count.update(
        types=len(labels),
        groups=len(all_groups),
        donor_pages=len(used),
        distinct_pixels=len(seen_pixels),
        shared_pixels=len(seen_pixels & seen),
        repeat=len(list(c for p in pages for c in p["cells"])) - len(seen_pixels),
    )
    return dict(count, group_sizes=sorted(per_group.values()))


def enrollment(pin):
    if not __debug__ or not pin or sha(DECISION) != pin:
        raise ValueError("Bind the training inventory")
    z = read(DECISION)
    assert z["plan"] == MATERIAL and z["inventory"] == INVENTORY and z["code"] == sha(__file__)
    assert z["rows"] == sha(PREPARED)
    return z


def load(pin):
    z = enrollment(pin)
    pages = list(load_rows(PREPARED, z["rows"]))
    assert all(p["split"] in ("train", "dev") for p in pages)
    for split, q in z["splits"].items():
        view = [p for p in pages if p["split"] == split]
        assert len(view) == q["pages"] and sum(len(p["pairs"]) for p in view) == q["selected"]
    return pages


def main(pin):
    root = cpu()
    start = time.perf_counter()
    assert pin == MATERIAL and not PREPARED.exists() and not DECISION.exists()
    alphabet = verified()
    ROOT.mkdir(exist_ok=True, parents=True)
    rows = []
    summary = {}
    pixels = set()
    for split, cap in (("train", None), ("dev", 8)):
        found = []
        for v, blob, r in material.examples(INVENTORY, split, targets=True):
            found.append(package(v, material.open_page(blob), r["chars"]))
        summary[split] = choose(found, alphabet, cap, pixels)
        print(split, summary[split], flush=True)
        pixels.update(c["sha"] for p in found for c in p["cells"])
        rows.extend(found)
    train = summary["train"]
    assert time.perf_counter() - start < 3600
    write(
        DECISION,
        dict(
            code=sha(__file__),
            plan=MATERIAL,
            inventory=INVENTORY,
            rows=save_rows(PREPARED, rows),
            splits=summary,
            eligible=train["types"] >= 128 and train["groups"] >= 4,
            cost=receipt(root, start),
        ),
    )
    assert load(sha(DECISION)) == rows
    print(sha(DECISION), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
