"""Paired CPU reproduction including the first four new question images by language and style."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

from equisymbol import vision, registry
from radial.stream_folio import Folio
from radial.stream_ink_sheet import unpack
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows
from research.line_eye import run, train, serving
from research.line_eye.serving import normalize, Retain, compare, rectangles, TIMES
from research.line_context import screens, collect, compare as scoring, recount as rebuild

SOURCE = screens.PUBLIC / "host.md"
PLAN = "f5811aefda78cf7a72862c069d7ef2876d4d5f52357d54b65e672a5f4f00fcfd"
NOTE = SOURCE.with_suffix(".json")
CACHE = Path("models/glyph-stream/lines/press-f32.safetensors")
CACHE_SHA = "8be5dc237eea94e1f040bf3145e1d69a87fc3899a59433844cd68e88d3a00854"
LOCAL = screens.LOCAL / "cpu"
METHODS = collect.METHODS


def panel():
    pages = serving.panel()
    for i, (case, png) in enumerate(screens.impressions(collect.BROWSER)):
        if case["ordinal"] >= 3:
            continue
        assert sha256(png).hexdigest() == case["png"]
        pages[run.COUNT + i] = (run.signature(collect.MORE, i, case["face"], case["png"]), png)
    assert Counter(r["cohort"] for r, _ in pages.values()) == dict(
        earlier=12, browser=24, paragraph=26, second=24
    )
    return pages


def commands(folder, png, capture, model):
    folder.mkdir(parents=True)
    src = folder / "input.png"
    src.write_bytes(png)
    assert capture.q is not None and capture.z is not None
    records = {}
    for mode, options, q in (
        ("full", [], capture.z),
        ("ink", ["--pictures-only"], capture.z),
    ):
        target = folder / mode
        timefile = folder / (mode + ".usage")
        args = [
            "--weights",
            str(collect.weights(model)),
            "--sha256",
            capture.eye.pin,
            "--index",
            str(CACHE),
            "--index-sha256",
            CACHE_SHA,
        ]
        t = perf_counter()
        proc = subprocess.run(
            [
                "/usr/bin/time",
                "-f",
                "%M",
                "-o",
                str(timefile),
                sys.executable,
                "-m",
                "equisymbol.vision",
                str(src),
                "--output",
                str(target),
                *args,
                *options,
            ],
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
        records[mode] = dict(
            seconds=sec,
            rss_kib=int(timefile.read_text()),
            manifest=sha(result),
            count=d["count"],
            files=d["files"],
        )
    return records


def summarize(rows):
    out = {}
    for k in ("all", *run.COHORTS, collect.MORE):
        rr = [r for r in rows if k == "all" or r["cohort"] == k]
        out[k] = dict(
            pages=len(rr),
            cells=sum(r["cells"] for r in rr),
            **{s: sum(r["time"].get(s, 0.0) for r in rr) for s in TIMES},
        )
    return out


def main(pin, result, recount):
    t0 = perf_counter()
    root = cpu()
    if NOTE.exists() or LOCAL.exists():
        raise FileExistsError("Keep all prior replays")
    assert sha(SOURCE) == PLAN and sha(vision.PREDICT[0]) == vision.PREDICT[1]
    if sha(scoring.REPORT) != result or sha(rebuild.DEST) != recount:
        raise ValueError("Expected the complete grade and independent recount")
    report = read(scoring.REPORT)
    assert read(rebuild.DEST)["input"] == result and report["freeze"] == pin
    candidate = report["decisions"]["eligible"]
    chosen = candidate or "context"
    m = collect.seal(pin)
    fits = m["bindings"]["training"]
    assert vision.PREDICT[1] == fits["predict"]["binary"]
    sample = panel()
    print("sampled", len(sample), flush=True)
    seeds = {
        j: s["face"] + "-" + str(s["index"] // 2)
        for j, (s, _) in sample.items()
        if s["cohort"] == collect.MORE and s["index"] < 4
    }
    assert len(seeds) == 4
    trial = {}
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
        index = registry.Registry(CACHE, CACHE_SHA, reference=canonical)
        restore["matcher"] = perf_counter() - t
        eyes = {}
        for k in METHODS:
            t = perf_counter()
            eyes[k] = run.LineReader(
                collect.weights(k), fits[k]["binary"], reference=canonical, index=index
            )
            restore[k] = perf_counter() - t
        for method in METHODS:
            n = 0
            clean = 0
            for j, b in enumerate(collect.records(m, method)):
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
                trial[method, j] = r
                if method == chosen and j in seeds:
                    cli[seeds[j]] = commands(LOCAL / seeds[j], data, cap, method)
            assert n == len(sample)
            results[method] = dict(
                pages=n,
                exact=clean,
                cells=sum(len(r["view"].get("letters", [])) for r in rows if r["method"] == method),
            )
            print("parity", method, results[method], flush=True)
        assert len(cli) == 4
        repeat_bad = []
        ledger = save_rows(LOCAL / "checks.jsonl.gz", iter(rows))
        for turn in range(3):
            for method in METHODS if turn % 2 == 0 else METHODS[::-1]:
                r = []
                for j, (s, data) in sample.items():
                    a = run.measure(reader, eyes[method], s["cohort"], data)
                    redo = compare(normalize(a), trial[method, j])
                    if redo["disagreements"]:
                        repeat_bad.append(dict(turn=turn, method=method, position=j, **redo))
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
    assert sha(collect.NOTE) == pin and sha(LOCAL / "checks.jsonl.gz") == ledger
    cost = receipt(root, t0)
    assert cost["seconds"] < 2700 and cost["swap_bytes"] == 0
    write(
        NOTE,
        dict(
            plan=PLAN,
            observations=pin,
            candidate=candidate,
            cli_method=chosen,
            grades=result,
            recount=recount,
            utilities=sha(serving.__file__),
            registry=CACHE_SHA,
            repeat_bad=repeat_bad,
            require_full=bool(candidate and results[candidate]["exact"] != 86),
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
    print(sha(NOTE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
