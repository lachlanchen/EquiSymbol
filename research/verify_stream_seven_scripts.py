"""Independent manifest, file, colour, edit-distance and reading-count audit."""

from pathlib import Path
from hashlib import sha256
from collections import Counter, defaultdict
from statistics import median
import gzip
import json
import sys
import time
from PIL import Image
from research.stream_legend import read, write, sha

FOLDER = Path("evidence/stream-v1/handwriting/external")
PRIVATE = Path(".local/stream-v1/handwriting/external")
OLD = PRIVATE.parents[1] / "heritage"
FILE = FOLDER / "verification.json"


def lines(name, digest):
    if sha(name) != digest:
        raise ValueError("Damaged inputs")
    with gzip.open(name, "rt") as f:
        yield from map(json.loads, f)


def main(pin):
    start = time.perf_counter()
    if not __debug__ or FILE.exists() or sha(FOLDER / "result.json") != pin:
        raise ValueError("Audit binding")
    r = read(FOLDER / "result.json")
    f = read(FOLDER / "freeze.json")
    c = read(FOLDER / "originals.json")
    split = read(FOLDER / "selection.json")
    assert (
        r["freeze"] == sha(FOLDER / "freeze.json")
        and f["inputs"] == sha(FOLDER / "originals.json")
        and c["selection"] == sha(FOLDER / "selection.json")
    )
    inventory = read(FOLDER.parents[1] / "heritage" / "inventory.json")
    assert sha(OLD / "fit.code") == inventory["files"]["fit.code"]
    assert sha(OLD / "alphabet.json") == inventory["files"]["alphabet.json"]
    history = memoryview((OLD / "fit.code").read_bytes())
    training = [int.from_bytes(history[i : i + 128], "little") for i in range(0, len(history), 128)]
    labels = set(read(OLD / "alphabet.json"))
    mapping = dict(
        zip(
            "J B G S L K C".split(), "oracle bronze warring_states seal clerical regular cursive".split()
        )
    )
    group = defaultdict(set)
    forms = list(lines(PRIVATE.parent / "jiezi-images.jsonl.gz", split["ledger"]))
    for item in forms:
        for style, code in item["labels"]:
            group[item["sha"]].add((style, code))
    rank = defaultdict(list)
    alias = 0
    for e in forms:
        if "script" not in e["tasks"] or "headword" not in e["tasks"]:
            continue
        if len(group[e["sha"]]) != 1:
            alias += 1
            continue
        typ, code = e["labels"][0]
        _, number, short, _ = e["name"].split("/")
        if len(code) != 1 or number != f"U+{ord(code):04X}" or code == "\u200c":
            continue
        k = sha256(f"external-script/v1\0{typ}\0{code}\0{e['name']}".encode()).digest()
        rank[mapping[short]].append((k, e["name"], code, e["sha"], e["length"]))
    picks = []
    for s in mapping.values():
        used = set()
        for k, name, code, token, n in sorted(rank[s]):
            if code not in used:
                picks.append((s, code, token, n))
                used.add(code)
                if len(used) == 80:
                    break
    assert len({v[2] for v in picks}) == 560
    sample = lines(PRIVATE / "selected.jsonl.gz", split["sample"])
    out = lines(PRIVATE / "readings.jsonl.gz", f["readings"])
    grade = lines(PRIVATE / "grades.jsonl.gz", r["records"])
    totals = defaultdict(Counter)
    times = []
    seen = Counter()
    minima = []
    for j, ((s, c, token, n), chosen, a, v) in enumerate(zip(picks, sample, out, grade, strict=True)):
        assert (s, c, token, n) == (chosen["script"], chosen["c"], chosen["sha"], chosen["length"])
        path = PRIVATE / "original" / token
        assert path.stat().st_size == n and token == sha(path) == a["sha"]
        with Image.open(path) as im:
            assert (
                list(im.size) == a["visual"]["size"]
                and sha256(im.convert("RGBA").tobytes()).hexdigest() == a["visual"]["rgba"]
            )
        num = int.from_bytes(bytes.fromhex(a["shape"]), "little")
        distance = min((x ^ num).bit_count() for x in training)
        minima.append(distance)
        assert distance == v["distance"]
        sign = a["sign"] or {}
        if sign:
            assert sign["prediction"] == a["text"] and len(sign["candidates"]) == 5
        hit = a["text"] == c
        counters = dict(
            exact=hit,
            raw_read=c == a["diagnostic"][0],
            raw_list=c in a["diagnostic"],
            alphabet=c in labels,
            accepted=bool(sign),
            correct_accepted=bool(sign) and hit,
            alternative=c in sign.get("candidates", []),
            script_correct=sign.get("category") == s,
            raw_script=a["category"] == s,
            transport=a["visual"]["retained"],
            primary_source=a["original"],
            strict=a["strict"] == c,
        )
        assert all(v[k] == b for k, b in counters.items())
        totals[s].update(counters)
        times.append(a["seconds"])
        seen[(c in labels, hit)] += 1
        if (j + 1) % 80 == 0:
            print(j + 1, len(training), round(time.perf_counter() - start, 2))
    for s, row in totals.items():
        assert all(r["by_style"][s]["all"][name] == value for name, value in row.items())
    write(
        FILE,
        dict(
            result=pin,
            code=sha(__file__),
            n=len(picks),
            checks=len(training) * len(picks),
            smallest_hamming=min(minima),
            unique_file_conflicts=sum(len(x) > 1 for x in group.values()),
            conflicting_eligible_files=alias,
            aggregate=dict(totals),
            out_of_alphabet_hits=seen[False, True],
            seen_hits=seen[True, True],
            ordinary_seconds=sum(times),
            median_ms=median(times) * 1000,
            seconds=time.perf_counter() - start,
        ),
    )
    print("verified", sha(FILE))


if __name__ == "__main__":
    main(*sys.argv[1:])
