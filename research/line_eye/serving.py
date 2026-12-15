"""Matched CPU measurements with separate optical, page and lookup work."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from statistics import median
import subprocess
import sys
from time import perf_counter

from equisymbol import vision
from radial.stream_folio import Folio
from radial.stream_ink_sheet import unpack
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows
from research.line_eye import run, train, reading

SOURCE = run.data.PUBLIC / "serving.md"
PLAN = "9427a8938136d43fa4b830960e982c2ae0ea89a4b76c55dee076f5187816dc29"
NOTE = SOURCE.with_suffix(".json")
LOCAL = run.data.LOCAL / "cpu"
METHODS = train.net.METHODS
TIMES = ("local", "secondary", "queries", "seconds")


def panel():
    groups = read(reading.NOTE)["cases"]
    heads = {}
    for r in groups:
        heads.setdefault(r["group"], r["index"])
    assert len(heads) == 13
    b = run.data.load(train.BROWSER)["cases"]
    pages = {}
    for j, (c, i, face, key, png) in enumerate(run.roster()):
        if c == "earlier":
            keep = i // 4 < 3 and i % 2 == 0
        elif c == "browser":
            assert b[i]["png"] == key
            keep = b[i]["ordinal"] < 3
        else:
            keep = i == heads[groups[i]["group"]]
        if keep:
            assert sha256(png).hexdigest() == key
            pages[j] = (run.signature(c, i, face, key), png)
    assert Counter(s["cohort"] for s, _ in pages.values()) == dict(earlier=12, browser=24, paragraph=26)
    return pages


class Retain:
    def __init__(self, eye):
        self.eye = eye
        self.q = self.z = None

    def local(self, png):
        self.q = self.eye.local(png)
        return self.q

    def refine(self, q):
        self.z = self.eye.refine(q)
        return self.z


def rectangles(raw, q):
    im = run.photo(raw)
    at = 0
    for part in q.original.doc.index:
        assert part["start"] == at and tuple(part["size"]) == im.size
        for box in part["boxes"]:
            cell = q.original.cells[at]
            patch = im.crop(box)
            assert patch.size == (cell.width, cell.height) and patch.tobytes() == cell.rgba
            at += 1
        assert at == part["stop"]
    assert at == len(q.original)
    return at


def normalize(a):
    return json.loads(json.dumps(a, allow_nan=False))


def compare(a, b):
    """Treat any argmax, branch, geometry, visual, or pointer change as discrete."""
    mismatch = []
    drift = defaultdict(float)

    def diff(kind, x, y):
        if x != y:
            mismatch.append(kind)

    def gap(key, x, y):
        if x is None or y is None:
            diff(key, x, y)
        else:
            drift[key] = max(drift[key], abs(x - y))

    for k in ("status", "size", "source", "raw", "rectangles"):
        diff(k, a.get(k), b.get(k))
    for v in run.VIEWS:
        x, y = a.get(v, {}).copy(), b.get(v, {}).copy()
        r, t = x.pop("reference", {}), y.pop("reference", {})
        for k in set(x) | set(y):
            diff(v + "." + k, x.get(k), y.get(k))
        for k in set(r) | set(t):
            fn = gap if k in ("probability", "second") else diff
            fn(v + ".pointer." + k, r.get(k), t.get(k))
    u, v = a.get("letters", []), b.get("letters", [])
    diff("length", len(u), len(v))
    for f, g in zip(u, v):
        assert len(f) == len(g) == 12
        for j, key in enumerate(
            (
                "time",
                "center",
                "advance",
                "presence",
                "space",
                "digits",
                "errors",
                "confidence",
                "local",
                "uncertain",
                "slot",
            )
        ):
            fn = gap if j in (1, 2, 3, 4, 7) else diff
            fn("site." + key, f[j], g[j])
        left, right = f[-1], g[-1]
        if left is None or right is None:
            diff("optical.branch", left is not None, right is not None)
        else:
            for j, k in enumerate(("position", "score", "other", "runner_up", "gap")):
                fn = diff if j in (0, 2) else gap
                fn("optical." + k, left[j], right[j])
    return dict(disagreements=dict(Counter(mismatch)), maximum=dict(drift))


def commands(folder, png, capture):
    folder.mkdir(parents=True)
    src = folder / "input.png"
    src.write_bytes(png)
    assert capture.q is not None and capture.z is not None
    records = {}
    for mode, options, q in (
        ("full", [], capture.z),
        ("ink", ["--pictures-only"], capture.z),
        ("direct", ["--direct"], capture.q),
    ):
        target = folder / mode
        t = perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "equisymbol.vision", str(src), "--output", str(target), *options],
            text=True,
            stdout=subprocess.PIPE,
            check=True,
            timeout=180,
        )
        sec = perf_counter() - t
        result = target / "result.json"
        assert proc.stdout.strip() == str(result)
        d = read(result)
        assert d["source"] == sha(src) and d["weights"] == capture.eye.pin
        assert d["match"] == (mode != "direct") and d["count"] == len(q.hits)
        assert d["regions"] == normalize(q.original.doc.index)
        assert [r["slot"] for r in d["decisions"]] == [h.slot for h in q.hits]
        if mode == "ink":
            assert "projection" not in d and d["files"] == records["full"]["files"]
        else:
            lens = q.projection
            assert d["projection"] == normalize(dict(text=lens.text, holes=lens.holes, cells=lens.cells))
        for k, v in (("observed", q.original), ("working", q.working)):
            path = d["streams"][k]
            assert path["visual"] == v.fingerprint
            for fmt, decoder in (("sheets", unpack), ("frames", Folio.read)):
                pieces = [decoder((target / file).read_bytes()) for file in path[fmt]]
                cells = [g.digest for p in pieces for g in p.cells]
                assert cells == [g.digest for g in v.cells]
        assert all(sha(target / k) == digest for k, digest in d["files"].items())
        records[mode] = dict(seconds=sec, manifest=sha(result), count=d["count"], files=d["files"])
    return records


def summarize(rows):
    out = {}
    for k in ("all", *run.COHORTS):
        rr = [r for r in rows if k == "all" or r["cohort"] == k]
        out[k] = dict(
            pages=len(rr),
            cells=sum(r["cells"] for r in rr),
            **{s: sum(r["time"].get(s, 0.0) for r in rr) for s in TIMES},
        )
    return out


def main(pin):
    t0 = perf_counter()
    root = cpu()
    if NOTE.exists() or LOCAL.exists():
        raise FileExistsError("Keep all prior replays")
    assert sha(SOURCE) == PLAN and sha(vision.PREDICT[0]) == vision.PREDICT[1]
    m = run.seal(pin)
    fits = m["bindings"]["training"]
    assert vision.PREDICT[1] == fits["predict"]["binary"]
    sample = panel()
    print("sampled", len(sample), flush=True)
    seeds = {k: next(j for j, (s, _) in sample.items() if s["cohort"] == k) for k in run.COHORTS}
    rows = []
    restore = {}
    drift = defaultdict(float)
    diff = []
    results = {}
    cli = {}
    timings = {k: [] for k in METHODS}
    LOCAL.mkdir()
    with run.Dictionary(run.former.DIR) as bank:
        t = perf_counter()
        reader = run.library(bank, device="cpu")
        restore["reader"] = perf_counter() - t
        t = perf_counter()
        canonical = run.press()
        assert canonical.fingerprint == train.REF
        restore["alphabet"] = perf_counter() - t
        t = perf_counter()
        index = run.alphabet(canonical, device="cpu")
        restore["matcher"] = perf_counter() - t
        eyes = {}
        for k in METHODS:
            t = perf_counter()
            eyes[k] = run.LineReader(
                train.files(k)[1], fits[k]["binary"], reference=canonical, index=index
            )
            restore[k] = perf_counter() - t
        for method in METHODS:
            n = 0
            clean = 0
            for j, b in enumerate(run.records(m, method)):
                if j not in sample:
                    continue
                s, data = sample[j]
                assert all(b[k] == v for k, v in s.items())
                cap = Retain(eyes[method])
                r = normalize(run.measure(reader, cap, s["cohort"], data))
                n += 1
                if cap.q is not None:
                    count = rectangles(data, cap.q)
                    assert count == len(r["letters"])
                    assert cap.z.original is cap.q.original
                else:
                    count = 0
                c = compare(r, b)
                for field, delta in c["maximum"].items():
                    drift[field] = max(drift[field], delta)
                if c["disagreements"]:
                    diff.append(dict(position=j, method=method, cohort=s["cohort"], **c))
                else:
                    clean += 1
                rows.append(dict(**s, position=j, method=method, view=r, check=c))
                if method == "predict" and j == seeds[s["cohort"]]:
                    cli[s["cohort"]] = commands(LOCAL / s["cohort"], data, cap)
            assert n == len(sample)
            results[method] = dict(
                pages=n,
                exact=clean,
                cells=sum(len(r["view"].get("letters", [])) for r in rows if r["method"] == method),
            )
            print("parity", method, results[method], flush=True)
        ledger = save_rows(LOCAL / "checks.jsonl.gz", iter(rows))
        for turn in range(3):
            for method in METHODS if turn % 2 == 0 else METHODS[::-1]:
                r = []
                for j, (s, data) in sample.items():
                    a = run.measure(reader, eyes[method], s["cohort"], data)
                    r.append(
                        dict(
                            position=j,
                            cohort=s["cohort"],
                            time={k: a[k] for k in TIMES if k in a},
                            cells=len(a.get("letters", [])),
                        )
                    )
                timings[method].append(summarize(r))
            print("warm", turn + 1, flush=True)
    med = {
        k: {sub: {key: median(r[sub][key] for r in obs) for key in obs[0][sub]} for sub in obs[0]}
        for k, obs in timings.items()
    }
    assert sha(run.NOTE) == pin and sha(LOCAL / "checks.jsonl.gz") == ledger
    cost = receipt(root, t0)
    assert cost["seconds"] < 2700 and cost["swap_bytes"] == 0
    write(
        NOTE,
        dict(
            plan=PLAN,
            observations=pin,
            source=sha(__file__),
            interface=sha(vision.__file__),
            fits=fits,
            check_ledger=ledger,
            pages=len(sample),
            selected=[dict(position=j, **s) for j, (s, _) in sample.items()],
            fresh=cli,
            restore=restore,
            results=results,
            maximum=dict(drift),
            differences=diff,
            timings=timings,
            median=med,
            cost=cost,
        ),
    )
    print(cost, sha(NOTE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
