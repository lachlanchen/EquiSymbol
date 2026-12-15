"""Repeat the entire Predict camera pass, retaining device differences."""

from collections import Counter, defaultdict
from time import perf_counter
import sys
import torch
from research.line_eye import compare, run, measures, serving, fixed
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows
from equisymbol import registry, vision


PLAN = "73019861bd36ab7e855d4ce68aee97ed55622dae1776d3b6da26ba43e85a1cae"
ROOT = run.data.PUBLIC / "host"
NOTE = ROOT / "freeze.json"
RESULT = ROOT / "result.json"
RECORDS = run.data.LOCAL / "host.jsonl.gz"
GRADES = ROOT / "grades.jsonl.gz"


def bindings(fast):
    if (
        not __debug__
        or sha(ROOT / "protocol.md") != PLAN
        or sha(compare.REPORT) != "35e59cf2d63be176fd0350e9b76d4283bd9f2e69b2c2ee442c3b430c5e192e65"
    ):
        raise ValueError("Unauthenticated device protocol or earlier scores")
    if (
        sha(serving.NOTE) != "e72b56f39a0097c107fba25b0df099318356528f007c488088ee6a7fea8ef27d"
        or sha(run.NOTE) != "b4855c5aa204f88ee057d295d29a869e33081d833e86e9f2ed20679aacac68ce"
        or sha(vision.__file__) != read(serving.NOTE)["interface"]
        or sha(fixed.NOTE) != fast
    ):
        raise ValueError("Authenticate all observations")
    cache = read(fixed.NOTE)
    if cache["prior"] != sha(serving.NOTE) or sha(registry.__file__) != cache["implementation"]:
        raise ValueError("Index changed")
    return dict(
        plan=PLAN,
        source=sha(__file__),
        initial=sha(run.NOTE),
        subset=sha(serving.NOTE),
        fixed=fast,
        earlier=sha(compare.REPORT),
        code={p: sha(p) for p in run.MODULES},
    )


def collect(fast):
    start = perf_counter()
    root = cpu()
    if NOTE.exists() or RECORDS.exists():
        raise FileExistsError("Preserve CPU observations")
    b = bindings(fast)
    run.seal(b["initial"])
    cache = read(fixed.NOTE)
    preset = (fixed.SAVE, cache["index"]) if cache["eligible"] else None
    v = vision.VisualInput(index=preset)
    eye = v.eye
    assert eye.pin == read(serving.NOTE)["fits"]["predict"]["binary"]
    with run.Dictionary(run.former.DIR) as db:
        reader = run.library(db)
        assert eye.index.slots == tuple(range(run.train.net.ALPHABET - 1))
        restore = perf_counter() - start
        c = Counter()
        pin = save_rows(RECORDS, run.stream(reader, eye, c, "predict"))
    assert c["all"] == run.COUNT and sha(RECORDS) == pin and b == bindings(fast)
    cost = receipt(root, start)
    assert cost["seconds"] < 2700 and cost["swap_bytes"] == 0
    write(
        NOTE,
        dict(
            bindings=b,
            torch=str(torch.__version__),
            oneDNN=torch.backends.mkldnn.enabled,
            precision=torch.get_float32_matmul_precision(),
            threads=torch.get_num_threads(),
            registry=bool(preset),
            stats=c,
            setup=restore,
            sha=pin,
            cost=cost,
        ),
    )
    print(sha(NOTE), cost, flush=True)


def rescore(pin):
    start = perf_counter()
    root = cpu()
    if RESULT.exists() or GRADES.exists() or sha(NOTE) != pin:
        raise ValueError("Authenticate the first complete release")
    m = read(NOTE)
    b = m["bindings"]
    assert b == bindings(b["fixed"]) and sha(RECORDS) == m["sha"]
    subset = read(serving.NOTE)
    former = {
        r["position"]: r
        for r in load_rows(serving.LOCAL / "checks.jsonl.gz", subset["check_ledger"])
        if r["method"] == "predict"
    }
    manifest = run.seal(b["initial"])
    earlier = read(compare.REPORT)
    audit = measures.Audit(earlier["control"])
    totals = defaultdict(Counter)
    maxima = defaultdict(float)
    joined = []

    def grades():
        for j, ((c, i, face, key, data), r, gpu, prev) in enumerate(
            zip(
                run.roster(),
                load_rows(RECORDS, m["sha"]),
                run.records(manifest, "predict"),
                load_rows(compare.GRADES, earlier["grades"]),
                strict=True,
            )
        ):
            s = run.signature(c, i, face, key)
            assert all(all(raw[k] == v for k, v in s.items()) for raw in (r, gpu, prev))
            if j in former:
                assert fixed.payload(former[j]["view"]) == fixed.payload(
                    {k: v for k, v in r.items() if k not in s}
                )
            meta, text, title, entry = audit.answer(c, i, face, key)
            new = audit.scores(text, title, entry, run.photo(data), r)
            old = prev["answers"]["predict"]
            prev["answers"]["predict"] = new
            joined.append(prev)
            stats = Counter(pages=1)
            delta = serving.compare(r, gpu)["disagreements"]
            stats["any"] += int(bool(delta))
            for k in ("status", "source", "rectangles", "raw"):
                stats[k] += int(r.get(k) != gpu.get(k))
            for name in run.VIEWS:
                x, y = r.get(name, {}), gpu.get(name, {})
                for k in ("ink", "crop", "boxes", "entry", "page", "status"):
                    stats[name + "_" + k] += int(x.get(k) != y.get(k))
                for k in ("left", "right", "title", "address"):
                    stats[name + "_" + k] += int(
                        x.get("reference", {}).get(k) != y.get("reference", {}).get(k)
                    )
                for k in ("title", "record", "exact", "full"):
                    if k in new[name]:
                        a, b0 = old[name][k], new[name][k]
                        stats[name + "_" + k + "_gain"] += int(b0 and not a)
                        stats[name + "_" + k + "_loss"] += int(a and not b0)

            def sites(d):
                n = 0
                table = {}
                for row, boxes in d.get("rectangles", []):
                    for _ in boxes:
                        h = d["letters"][n]
                        n += 1
                        table[row, h[0]] = h
                assert n == len(table) == len(d.get("letters", []))
                return table

            p, q = sites(r), sites(gpu)
            stats["cpu_only"] += len(p.keys() - q.keys())
            stats["gpu_only"] += len(q.keys() - p.keys())
            for a in p.keys() & q.keys():
                stats["shared"] += 1
                for field, pos in (("presence", 3), ("space", 4), ("code", 7)):
                    maxima[field] = max(maxima[field], abs(p[a][pos] - q[a][pos]))
                stats["changed_local"] += int(p[a][8] != q[a][8])
                stats["changed_slot"] += int(p[a][10] != q[a][10])
            for group in (c, c + "/" + meta["split"] + "/" + meta["language"] + "/" + face):
                totals[group].update(stats)
            yield dict(**s, **meta, predict=new, delta=dict(stats))
            if j % 512 == 511:
                print("paired", j + 1, flush=True)

    digest = save_rows(GRADES, grades())
    report = compare.aggregate(joined)
    assert len(former) == 62 and len(joined) == 4720
    cost = receipt(root, start)
    assert cost["seconds"] < 1800 and not cost["swap_bytes"]
    out = dict(
        plan=PLAN,
        input=pin,
        grades=digest,
        earlier=b["earlier"],
        replayed=len(former),
        comparisons=totals,
        max_drift_at_shared_site=maxima,
        cost=cost,
        conditions={k: report["decisions"][k] for k in ("screen", "transfer")},
        ordinary={},
        browser={},
        paragraph=report["paragraph"]["all"]["methods"]["predict"],
    )
    for k, z in report["earlier"].items():
        out["ordinary"][k] = dict(
            **z["summary"]["methods"]["predict"], paired=z["paired"]["predict_previous"]
        )
    for k, z in report["browser"].items():
        out["browser"][k] = z["summary"]["methods"]["predict"]
    write(RESULT, out)
    print(sha(RESULT), out["conditions"], cost, flush=True)


if __name__ == "__main__":
    {"collect": collect, "rescore": rescore}[sys.argv[1]](*sys.argv[2:])
