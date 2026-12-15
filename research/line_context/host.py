"""Recover the operational decision on a host with observed device differences.

Numerical effect comparisons still use only the paired GPU measurements. The
only reference reader in the operating conditions is Predict on previous images.
"""

from collections import defaultdict, Counter
from time import perf_counter
import sys
import torch
from equisymbol import vision
from research.line_eye import run, host as prior, fixed, serving as small
from research.line_context import compare, serving, collect, audit
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

ROOT = collect.data.PUBLIC / "host"
NOTE = ROOT / "freeze.json"
REPORT = ROOT / "result.json"
LOCAL = collect.data.LOCAL / "host.jsonl.gz"
GRADES = ROOT / "grades.jsonl.gz"
PREV = "8f816aac69270d79b37b648d21573de95c1fde9b2db2305d3d5af618f9dc8693"


def inputs(pin):
    if not __debug__ or sha(serving.NOTE) != pin or sha(prior.RESULT) != PREV:
        raise ValueError("Authenticate the sample and the initial full CPU result")
    s = read(serving.NOTE)
    assert s["require_full"] and s["candidate"] is not None and s["source"] == sha(serving.__file__)
    assert sha(compare.REPORT) == s["grades"] and sha(serving.SOURCE) == s["plan"]
    assert sha(prior.GRADES) == read(prior.RESULT)["grades"]
    assert read(compare.REPORT)["decisions"]["eligible"] == s["candidate"]
    assert s["registry"] == serving.CACHE_SHA == sha(serving.CACHE)
    assert sha(serving.LOCAL / "checks.jsonl.gz") == s["check_ledger"]
    return dict(
        sample=pin,
        script=sha(__file__),
        platform=PREV,
        plan=s["plan"],
        candidate=s["candidate"],
        collector=s["observations"],
        registry=s["registry"],
        first=s["grades"],
        replay=sha(small.__file__),
        match=sha(fixed.__file__),
        interface=sha(vision.__file__),
        score=sha(compare.__file__),
    )


def capture(pin):
    t = perf_counter()
    group = cpu()
    if NOTE.exists() or LOCAL.exists():
        raise FileExistsError("First outputs only")
    b = inputs(pin)
    arm = b["candidate"]
    meta = collect.seal(b["collector"])
    model = (collect.weights(arm), meta["bindings"]["training"][arm]["binary"])
    table = (serving.CACHE, serving.CACHE_SHA)
    v = vision.VisualInput(weights=model, index=table)
    eye = v.eye
    c = Counter()
    with run.Dictionary(run.former.DIR) as d:
        reader = run.library(d)
        setup = perf_counter() - t
        digest = save_rows(LOCAL, collect.stream(reader, eye, c, arm))
    assert c["all"] == collect.COUNT and sha(LOCAL) == digest and inputs(pin) == b
    cost = receipt(group, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    ROOT.mkdir(exist_ok=True)
    write(
        NOTE,
        dict(
            bindings=b,
            torch=str(torch.__version__),
            oneDNN=torch.backends.mkldnn.enabled,
            precision=torch.get_float32_matmul_precision(),
            threads=torch.get_num_threads(),
            stats=c,
            setup=setup,
            sha=digest,
            cost=cost,
        ),
    )
    print(sha(NOTE), cost, flush=True)


def operational(rows, arm):
    def counts(batch, metric):
        def total(k):
            return sum(int(r[k]["working"][metric]) for r in batch)

        methods = {arm: {"working": {metric: total("reader")}}}
        if batch[0]["baseline"]:
            methods["predict"] = {"working": {metric: total("baseline")}}
        return {"summary": dict(n=len(batch), methods=methods)}

    def panel(group):
        earlier = group == "earlier"
        cells = defaultdict(list)
        for r in rows:
            if r["cohort"] != group or (not earlier and r["split"] != "test"):
                continue
            key = ("" if earlier else "test_") + r["language"] + "_" + r["face"]
            cells[key].append(r)
        assert len(cells) == 4 and all(len(v) == (512 if earlier else 256) for v in cells.values())
        out = {k: counts(v, "record" if earlier else "title") for k, v in cells.items()}
        if group == "browser":
            ming = cells["test_en_ming"]
            output = [
                dict(
                    unit=x["unit"],
                    index=x["index"],
                    answers={arm: x["reader"], "predict": x["baseline"]},
                )
                for x in ming
            ]
            out["test_en_ming"]["paired"] = {
                arm + "-predict": compare.pairs(output, arm, "predict", "title")
            }
        return out

    earlier, first, second = map(panel, ("earlier", "browser", collect.MORE))
    docs = [r for r in rows if r["cohort"] == "paragraph"]
    prose = counts(docs, "compact_errors")["summary"]
    prose["visible_size"] = sum(r["reader"]["compact_count"] for r in docs)
    assert len(docs) == 624 and prose["visible_size"] == 222208
    return dict(
        earlier=earlier,
        browser=first,
        second=second,
        paragraph=prose,
        decision=compare.certify(earlier, first, second, prose, arm),
    )


def grade(pin):
    start = perf_counter()
    root = cpu()
    if REPORT.exists() or GRADES.exists() or sha(NOTE) != pin:
        raise ValueError("Keep earlier decisions")
    m = read(NOTE)
    b = m["bindings"]
    assert b == inputs(b["sample"]) and sha(LOCAL) == m["sha"]
    arm = b["candidate"]
    subset = read(serving.NOTE)
    former = {
        r["position"]: r
        for r in load_rows(serving.LOCAL / "checks.jsonl.gz", subset["check_ledger"])
        if r["method"] == arm
    }
    assert len(former) == 86
    totals = defaultdict(Counter)
    maxima = defaultdict(float)
    matched = Counter()
    first = read(compare.REPORT)
    assert first["freeze"] == b["collector"]
    manifest, base, second, _ = audit.setups(first["freeze"], first["control"])
    old_cpu = load_rows(prior.GRADES, read(prior.RESULT)["grades"])

    def grades():
        for j, ((c, i, face, key, data), r, gpu, prev) in enumerate(
            zip(
                collect.roster(arm),
                load_rows(LOCAL, m["sha"]),
                collect.records(manifest, arm),
                load_rows(compare.GRADES, first["grades"]),
                strict=True,
            )
        ):
            s = run.signature(c, i, face, key)
            assert all(all(raw[k] == v for k, v in s.items()) for raw in (r, gpu, prev))
            if j in former:
                matched["replayed"] += 1
                if fixed.payload(former[j]["view"]) == fixed.payload(
                    {k: v for k, v in r.items() if k not in s}
                ):
                    matched["identical"] += 1
                if not small.compare(former[j]["view"], r)["disagreements"]:
                    matched["discrete"] += 1
            local = second if c == collect.MORE else base
            meta, text, title, entry = local.answer(c, i, face, key)
            new = local.scores(text, title, entry, run.photo(data), r)
            old = prev["answers"][arm]
            baseline = None
            if c != collect.MORE:
                control = next(old_cpu)
                assert all(control[k] == v for k, v in {**s, **meta}.items())
                baseline = control["predict"]
            stats = Counter(pages=1)
            delta = small.compare(r, gpu)["disagreements"]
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

            yield dict(**s, **meta, reader=new, baseline=baseline, delta=dict(stats))
            if j % 512 == 511:
                print("paired", j + 1, flush=True)

    digest = save_rows(GRADES, grades())
    assert next(old_cpu, None) is None
    outcome = operational(list(load_rows(GRADES, digest)), arm)
    stable = not any(k["method"] == arm for k in subset["repeat_bad"]) and matched["discrete"] == 86
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        REPORT,
        dict(
            plan=serving.PLAN,
            source=pin,
            grades=digest,
            arm=arm,
            comparisons=totals,
            maximum=maxima,
            reproduction=matched,
            stable=stable,
            cost=cost,
            eligible=stable and outcome["decision"]["qualified"],
            **outcome,
        ),
    )
    print(sha(REPORT), arm, stable, outcome["decision"]["qualified"], cost, flush=True)


if __name__ == "__main__":
    {"capture": capture, "grade": grade}[sys.argv[1]](*sys.argv[2:])
