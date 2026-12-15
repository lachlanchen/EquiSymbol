"""Collect fixed first cases from the missing-entry study. No model calls."""

from pathlib import Path
import gzip
import json
from hashlib import sha256
from zipfile import ZipFile
import numpy as np
from radial.stream_folio import Folio

H = Path("evidence/stream-v1/ancient/recurrent/missing/")
G = Path("models/glyph-stream/reading/stencils/")
RAW = Path(".local/stream-v1/ancient")
SIGNED = "8097c1a907ec285da973a0d949ded01161efb975b464daa489797ea418800234"
FILTERS = {
    "large": ("reader.safetensors", "60447ea938ac2d7d41c8fb07b7008e1ecd8369497f6b9b6ee0cbc0c2f844e9b3"),
    "small": ("stencils/eye.bin", "b9b02db1e2d4c116a5ce640412e944de3e51fd0e227999d5bfbbb5ec84e85b63"),
}


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def load(f, pin):
    assert sha(f) == pin
    if f.suffix == ".gz":
        with gzip.open(f, "rt") as z:
            return [json.loads(line) for line in z]
    return json.loads(f.read_bytes())


def output(f, b):
    if f.exists():
        assert f.read_bytes() == b
    else:
        with f.open("xb") as out:
            out.write(b)
    return sha(f)


def dump(f, v):
    return output(f, (json.dumps(v, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def verify():
    a = load(H / "result.json", SIGNED)
    assert a["primary"] == "ratio-2" and a["order"] == ["original", "light"]
    b = load(H / "freeze.json", a["freeze"])
    c = load(H / "optics.json", b["optics"])
    cases = load(H / "outcomes.jsonl.gz", a["row_sha256"])
    scores = load(H / "optics.jsonl.gz", c["ledger"])
    assert [r["index"] for r in cases] == [r["index"] for r in scores] == list(range(2257))
    assert all([r["views"][k] for k in a["order"]] == d["queries"] for r, d in zip(scores, cases))
    assert [i for i, d in enumerate(cases) if d["group"] == "present"] == list(range(801))
    eligible = [i for i, d in enumerate(cases) if d["group"] == "calibration"]
    assert len(eligible) == 808
    out = {}
    for key, book in b["methods"].items():
        measures = {}
        for cond, v in book.items():

            def column(r, view):
                t = r["arms"][key][view]
                margin = t["lead"]
                return (
                    t["index"],
                    margin,
                    t["cosine"]
                    if v["rule"] == "cosine"
                    else margin / (margin + max(2**-20, 1 - t["cosine"])),
                )

            plane = [[column(r, name) for name in a["order"]] for r in scores]
            if v["rule"] == "forced":
                predictions = [[p[0] for p in z] for z in plane]
            else:
                rank = {"1": 1, "2": 4, "5": 18}[cond.split("-")[-1]]
                cutoff = sorted([max(p[2] for p in plane[i]) for i in eligible], reverse=True)[rank - 1]
                assert abs(v["threshold"] - cutoff) < 1e-14
                predictions = [
                    [idx if margin > 0 and score > cutoff else 801 for idx, margin, score in z]
                    for z in plane
                ]
            assert predictions == [r["arms"][key][cond] for r in cases]
            for g in ("present", "missing", "calibration"):
                ids = [r["index"] for r in cases if r["group"] == g]
                matches = [sum(v == i for v in predictions[i]) if i < 801 else 0 for i in ids]
                subst = sum(any(v != i and v != 801 for v in predictions[i]) for i in ids)
                assert [len(ids), matches.count(2), matches.count(1), subst] == [
                    a["methods"][key][cond][g][field]
                    for field in ("n", "both_hit", "one_hit", "any_wrong")
                ]
            measures[cond] = [x == [i, i] for i, x in enumerate(predictions[:801])]
        out[key] = measures["ratio-2"]
    for key in ("large", "raw"):
        diff = np.array(out["small"], float) - out[key]
        rng = np.random.Generator(np.random.PCG64(20270201))
        draws = rng.integers(801, size=(10000, 801))
        target = a["contrasts"][key]
        q2 = np.percentile(diff[draws].mean(1), [2.5, 97.5])
        assert abs(diff.mean() - target["difference"]) < 1e-14 and np.allclose(
            q2, target["interval"], atol=1e-14, rtol=0
        )
        del draws
    return a, b, c, cases


def package():
    if not __debug__:
        raise RuntimeError("Need assertions")
    a, b, c, cases = verify()
    first = sorted(
        {
            a["methods"][arm][a["primary"]][group]["first"][role]
            for arm in FILTERS
            for group in ("present", "missing")
            for role in ("success", "failure")
        }
    )
    cells = {}
    for fname in ("outside/reference.zip", "outside/probe.zip", "recurrent/light.zip"):
        with ZipFile(RAW / fname) as z:
            for name in z.namelist():
                page = Folio.join([z.read(name)])
                for g in page.cells:
                    assert g.text is None
                    cells[g.digest] = g
    gallery = Folio(tuple(cells[d["goal"]] for d in cases[:801]))
    assert c["gallery"] == gallery.fingerprint
    sample = Folio(tuple(cells[d] for i in first for d in cases[i]["queries"]))
    files = {}
    for f, page, w in (("album.png", gallery, 29), ("sample.png", sample, 2)):
        data = page.framed(w)
        assert Folio.join([data]) == page
        files[f] = output(G / f, data)
    specs = {}
    for key, (file, eye) in FILTERS.items():
        assert sha(G.parent / file) == eye
        spec = dict(
            eye=eye,
            gallery=gallery.fingerprint,
            rule="ratio",
            cutoff=b["methods"][key]["ratio-2"]["threshold"],
            study=SIGNED,
        )
        assert spec["gallery"] == b["methods"][key]["ratio-2"]["planes"]["original"]["bank"]
        if a["passed"][key]["passed"]:
            files[key + ".json"] = dump(G / (key + ".json"), spec)
        specs[key] = [p for i in first for p in cases[i]["arms"][key]["ratio-2"]]
    ledger = dict(
        code=sha(Path(__file__)),
        study=SIGNED,
        files=files,
        checked_positions=b["outputs"],
        first=first,
        order=a["order"],
        queries=sample.fingerprint,
        targets=[cases[i]["group"] for i in first],
        primary=specs,
    )
    print(dump(H / "album.json", ledger), ledger)


if __name__ == "__main__":
    package()
