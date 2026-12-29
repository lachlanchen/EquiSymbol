"""Second traversal from original records, addressed pictures and training exposures."""

from base64 import b64decode
from collections import Counter
from io import BytesIO
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

from equisymbol.visual_dialogue import reading
from research.reading_on import origin
from research.reading_scope import count
from . import study as s, collection as d, passages as h, grade as g, lessons
from .study import c


def originals(data):
    want = {(r["member"], r["line"]): r for r in data.rows}
    targets = {r["id"]: r for r in s.records(data.meta, "answers.gz")}
    assert len(want) == len(data.rows) == len(targets)
    found = Counter()
    questions = set()
    for member, i, row in origin.raw_dev():
        if (member, i) not in want:
            continue
        x = want.pop((member, i))
        y = targets.pop(x["id"])
        docs = row["documents"]
        q = row["question"].strip()
        assert x["id"] == origin.identity(member, row) and origin.paint(q) == data.ink(
            x["q"]
        )
        assert x["norm"] == origin.normalized(q)
        assert data.ink(x["original"]) == origin.paint(origin.retrieve(q, docs)[0])
        assert x["rank"] == c.digest("navigation/v1/" + x["id"])
        pairs = {}
        for docno, doc in enumerate(docs):
            for j, p in enumerate(doc["paragraphs"]):
                for offset, part in count.cuts(p):
                    try:
                        ink = origin.paint(part)
                    except ValueError:
                        continue
                    pairs.setdefault(ink, [docno, j, offset])
        assert list(pairs) == data.document(x) and list(pairs.values()) == x["offsets"]
        alts, answer = origin.references(row)
        assert alts == [b64decode(a) for a in y["alternatives"]]
        if x["panel"] == "further":
            assert b64decode(y["canonical"]) == answer and (x["norm"] not in questions)
        questions.add(x["norm"])
        found[x["panel"]] += 1
        found["windows"] += len(pairs)
    assert not want and not targets
    used = set()
    for x in data.rows:
        if x["panel"] == "further":
            assert x["q"] not in used
        used.add(x["q"])
    assert sorted(x["rank"] for x in data.panels["further"]) == [
        x["rank"] for x in data.panels["further"]
    ]
    return found


def audit_fit(data, fit):
    meta = s.read("lessons", s.read("preflight", fit["preflight"])["lessons"])
    rows = np.load(s.file(meta, "lessons.npy"), allow_pickle=False, mmap_mode="r")
    paint = np.load(s.file(meta, "paint.npy"), allow_pickle=False)
    all_marks = {bytes(a): chr(i + 1) for i, a in enumerate(paint)}
    assert len(all_marks) == len(paint)
    remap = {j: all_marks.get(k, "\0") for j, k in enumerate(data.keys)}
    # An unrendered type blocks only spans that contain it.
    keep_q = {row["q"].translate(remap) for row in data.rows}
    keep_p = {p.translate(remap) for row in data.rows for p in row["windows"]}
    keys = {p[i : i + 32] for p in keep_p for i in range(0, len(p) - 31, 32)}
    n = complete = 0
    for row in rows:
        q = lessons.back(row["q"])
        assert q not in keep_q
        y = lessons.back(row["y"])
        exact = False
        for block in row["x"]:
            if not block[0]:
                continue
            p = lessons.back(block)
            assert p not in keep_p
            assert keys.isdisjoint(p[i : i + 32] for i in range(len(p) - 31))
            exact |= y in p
            n += 1
        complete += int(exact)
    assert complete == meta["exact"] and n == sum(
        x["choices"] for x in meta["collections"].values()
    )
    return dict(
        rows=len(rows), exact=complete, observations=n, shared_question_or_window=0
    )


def pictures(lock):
    registry = {}
    total_marks = 0
    with ZipFile(s.file(lock, "ink.zip")) as z:
        for desc in s.records(lock, "packets.gz"):
            packet = z.read(desc["eqg"] + ".eqg")
            blob = z.read(desc["png"] + ".png")
            assert c.digest(blob) == desc["png"] and c.digest(packet) == desc["eqg"]
            tape = reading.opaque(packet)
            output = []
            with Image.open(BytesIO(blob)) as img:
                for box, letter in zip(desc["boxes"], tape.cells, strict=True):
                    region = img.crop(tuple(box)).convert("RGBA")
                    assert region.size == (32, 32)
                    assert (
                        letter.original().convert("RGBA").tobytes() == region.tobytes()
                    )
                    output.append(
                        np.packbits(np.asarray(region.getchannel("R")) < 128).tobytes()
                    )
            sig = c.digest(b"".join(output))
            assert sig == desc["display"] and sig not in registry
            total_marks += len(output)
            registry[sig] = tuple(output)
    assert len(registry) == lock["distinct"]
    print("physical", len(registry), total_marks, flush=True)
    return registry, total_marks


def summary(lines):
    arms = {}
    for name in g.ALL:
        cases = [x["values"][name] for x in lines]
        a = {k: sum(row[k] for row in cases) for k in cases[0]}
        for k in ("edit", "best_edit"):
            if k in a:
                a[k] /= len(lines)
        arms[name] = a
    return arms


def verify(panel, rows):
    assert len(rows) == panel["n"]
    assert summary(rows) == panel["summary"]
    assert dict(sum((Counter(x["coverage"]) for x in rows), Counter())) == {
        k: v for k, v in panel["coverage"].items() if v
    }
    if "paired" not in panel:
        return []
    matrix = []
    for key, r in panel["paired"].items():
        names, metric = key.split("/")
        first, second = names.split("-")
        diff = np.array(
            [
                item["values"][first][metric] - item["values"][second][metric]
                for item in rows
            ]
        )
        assert (r["gains"], r["losses"]) == ((diff > 0).sum(), (diff < 0).sum())
        assert abs(diff.mean() - r["mean"]) < 1e-13
        matrix.append(diff)
    matrix = np.asarray(matrix)
    n = len(rows)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    samples = []
    for _ in range(100):
        ix = rng.integers(n, size=(100, n))
        weights = np.zeros((100, n))
        np.add.at(weights, (np.arange(100)[:, None], ix), 1 / n)
        samples.append(weights @ matrix.T)
    scores = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0).T
    err = np.abs(scores - np.array([v["interval"] for v in panel["paired"].values()]))
    assert err.max() < 1e-12
    return [float(v) for row in err for v in row]


def metric(guess, control, key, values):
    answer = tuple(origin.frames(b64decode(key["canonical"])))
    assert c.digest(b"".join(answer)) == values["target"]
    choices = [tuple(origin.frames(b64decode(v))) for v in key["alternatives"]]
    ended = control["stop"] != "cap"
    scores = []
    for v in choices:
        alphabet = {t: i for i, t in enumerate(set(guess + v))}
        scores.append(
            1.0
            - Levenshtein.distance(
                [alphabet[x] for x in guess], [alphabet[x] for x in v]
            )
            / max(len(v), len(guess))
        )
    return dict(
        exact=int(ended and guess == answer),
        any=int(ended and guess in choices),
        length=len(guess),
        edit=scores[choices.index(answer)],
        best_edit=max(scores),
        ends=int(ended),
    )


def main(pin):
    t, b = s.begin(
        "recount",
        s.path("result"),
        s.R / "recount.py",
        s.R / "grade.py",
        s.R / "lessons.py",
        count.R / "count.py",
        *g.a.SOURCES,
    )
    result = s.read("result", pin)
    lock = s.read("seal", result["seal"])
    responses = s.read("write", lock["write"])
    ranking, data, picks = d.load_cases(responses["pickup"])
    assert ranking["reserve"] == lock["source"]
    fit = s.read("predict", ranking["fits"]["predict"])
    exposure = audit_fit(data, fit)
    print("fit", exposure, flush=True)
    s.sources()
    addresses = originals(data)
    print("addresses", addresses, flush=True)
    display, total = pictures(lock)
    cases = list(s.records(result, "metrics.gz"))
    assert len(cases) == result["questions"]
    for x, out, saved, k, pick in zip(
        data.rows,
        s.records(responses, "calls.gz"),
        cases,
        s.records(data.meta, "answers.gz"),
        picks,
        strict=True,
    ):
        assert x["id"] == out["id"] == pick["id"] == k["id"]
        assert all(x[f] == saved[f] for f in ("panel", "i", "collection", "clean"))
        for method, entry in out["arms"].items():
            raw = display[entry["display"]]
            assert saved["values"][method] == metric(raw, entry, k, saved)
        targets = [b64decode(v) for v in k["alternatives"]]

        def present(p, v):
            return any(p.startswith(v, j) for j in range(0, len(p) - len(v) + 1, 128))

        first = b64decode(k["canonical"])
        assert saved["coverage"]["in_window"] == int(
            any(present(p, first) for p in data.document(x))
        )
        for name, loc in out["chosen"].items():
            p = data.ink(x["windows"][loc])
            assert saved["values"]["page_" + name] == dict(
                exact=int(present(p, first)),
                any=int(any(present(p, v) for v in targets)),
            )
    errors = []
    for panel, entry in result["panels"].items():
        rows = h.matches(cases, panel)
        errors.extend(verify(entry, rows))
        if entry["restricted"]:
            errors.extend(verify(entry["restricted"], [r for r in rows if r["clean"]]))
        for tag, v0 in entry["collections"].items():
            verify(v0, [item for item in rows if item["collection"] == tag])
    assert result["decision"] == g.decide(result["panels"]["further"])
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        fit=exposure,
        verified=True,
        marks_in_distinct_displays=total,
        outputs=lock["outputs"],
        original_inputs=addresses,
        intervals=len(errors) // 2,
        largest=max(errors),
        decision=result["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
