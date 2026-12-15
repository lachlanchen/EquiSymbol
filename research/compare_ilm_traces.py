"""Inspect the recorded old and regenerated decisions, retaining both histories."""

from base64 import b64decode
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
import gzip
import json
import sys

from PIL import Image


def digest(p):
    with p.open("rb") as f:
        h = sha256()
        while chunk := f.read(2**20):
            h.update(chunk)
        return h.hexdigest()


def tiles(row):
    if not row["png"]:
        return []
    with Image.open(BytesIO(b64decode(row["png"], validate=True))) as im:
        assert (
            im.mode == "L"
            and im.height == 16
            and im.width == 16 * sum(s["verb"] == 0 for s in row["trace"])
        )
        return [im.crop((i, 0, i + 16, 16)).tobytes() for i in range(0, im.width, 16)]


def main(pin):
    t = perf_counter()
    root = Path("page-encoder/writing/library/singles/refinement")
    public = Path("evidence/stream-v1") / root
    p = public / "freeze.json"
    data = Path(".local/stream-v1") / root / "outputs.jsonl.gz"
    assert __debug__ and digest(p) == pin
    doc = json.loads(p.read_bytes())
    assert digest(data) == doc["predictions"]
    different = []
    values = Counter()
    high = {}
    with gzip.open(data) as f:
        for r in map(json.loads, f):
            if r["split"] in ("dev", "test"):
                continue
            original = r["replies"]["original"]
            new = r.get("computed", original)
            assert original["page"] == new["page"] and original["stop"] == new["stop"]
            values["pages"] += 1
            values["different_trace"] += int(new != original)
            for a, b in zip(original["trace"], new["trace"], strict=True):
                values["decisions"] += 1
                assert all(a.get(k) == b.get(k) for k in ("verb", "offset", "begin", "end", "width"))
                values["lifts"] += int(a["verb"] == 1)
                values["draws"] += int(a["verb"] == 0)
                for field in ("logp", "address", "next_bound"):
                    if a.get(field) != b.get(field):
                        values[field] += 1
                        if field in a and field in b:
                            high[field] = max(high.get(field, 0.0), abs(a[field] - b[field]))
            if original["answer"] == new["answer"]:
                assert original["png"] == new["png"]
                continue
            x, y = tiles(original), tiles(new)
            ids = [k for k, d in enumerate(original["trace"]) if d["verb"] == 0]
            changes = []
            for step, v, w in zip(ids, x, y, strict=True):
                if v == w:
                    continue
                discrim = [abs(i - j) for i, j in zip(v, w, strict=True)]
                revised = {k: r["replies"][k]["trace"][step]["verb"] == 1 for k in ("full", "rank4")}
                changes.append(
                    dict(
                        step=step,
                        cell=original["trace"][step]["offset"],
                        changed_pixels=sum(int(bool(n)) for n in discrim),
                        absolute=sum(discrim),
                        stamps=[sha256(z).hexdigest() for z in (v, w)],
                        revised=revised,
                    )
                )
            assert changes
            different.append(dict(split=r["split"], layout=r["layout"], uid=r["uid"], changes=changes))
    assert values["pages"] == doc["replays"]["requests"] == 3072
    assert values["different_trace"] == doc["replays"]["trace_changes"]
    assert len(different) == doc["replays"]["pixel_changes"]
    note = dict(
        freeze=pin,
        code=digest(Path(__file__)),
        counts=values,
        numerical_max=high,
        different=different,
        seconds=perf_counter() - t,
    )
    out = public / "replay.json"
    with out.open("x") as f:
        json.dump(note, f, sort_keys=True, indent=2)
        f.write("\n")
    print(digest(out), values, high)


if __name__ == "__main__":
    main(*sys.argv[1:])
