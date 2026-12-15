"""Compare the final four networks on every retained screen, including missing outputs."""

from collections import defaultdict
from time import perf_counter
import sys

import numpy as np
import rapidfuzz

from research.line_eye import measures as metrics, run, sources as data
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write

SEED = 8125241
DRAWS = 10000
PUBLIC = data.PUBLIC
REPORT = PUBLIC / "result.json"
GRADES = PUBLIC / "grades.jsonl.gz"
METHODS = metrics.ARMS
VIEWS = run.VIEWS
CHOICES = tuple((k, v) for k in METHODS for v in VIEWS)


def rates(rows):
    if not rows:
        raise ValueError("Empty group")
    prose = rows[0]["cohort"] == "paragraph"
    summaries = {}
    ref = METHODS[0]
    n = sum(r["answers"][ref]["raw_count"] for r in rows)
    nu = sum(r["answers"][ref]["compact_count"] for r in rows)
    assert n >= nu > 0
    out = dict(
        n=len(rows), units=len(set(r["unit"] for r in rows)), size=n, visible_size=nu, methods=summaries
    )
    for k in (
        "typed",
        "previous",
        "previous_title",
        "previous_present",
        "raw",
        "missing",
        "outside",
        "fallback",
    ):
        if k in rows[0]:
            out[k] = sum(x[k] for x in rows)
    for arm in METHODS:
        data = [r["answers"][arm] for r in rows]
        d = dict(
            regions=sum(r["regions"] for r in data),
            failures=sum(r["status"] != "ok" for r in data),
            check=sum(r["fallback"] for r in data),
            changed=sum(r["moved"] for r in data),
        )
        for v in VIEWS:
            r = {k: sum(s[v][k] for s in data) for k in data[0][v]}
            r["cer"] = r["errors"] / n
            r["compact_cer"] = r["compact_errors"] / nu
            if not prose and "previous" not in out:
                r.pop("record")
            d[v] = r
        summaries[arm] = d
    return out


def pairs(rows, a, b, key, view="working", control_view="working"):
    def value(r, k, v):
        return r["answers"][k][v][key] if k in METHODS else r[k]

    delta = [int(value(r, a, view)) - int(value(r, b, control_view)) for r in rows]
    groups = defaultdict(list)
    for r, d in zip(rows, delta, strict=True):
        groups[r["unit"]].append(d)
    d = np.array([np.mean(groups[i]) for i in sorted(groups)], np.float64)
    assert len({len(v) for v in groups.values()}) == 1
    idx = np.random.Generator(np.random.PCG64(SEED)).integers(len(d), size=(DRAWS, len(d)))
    bounds = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
    return dict(
        outcome=key,
        first=a,
        second=b,
        view=view,
        control_view=control_view,
        units=len(d),
        observations=len(delta),
        delta=float(d.mean()),
        bounds=bounds.tolist(),
        gain=delta.count(1),
        loss=delta.count(-1),
        same=delta.count(0),
        first_gain=next((r["index"] for r, v in zip(rows, delta, strict=True) if v > 0), None),
        first_loss=next((r["index"] for r, v in zip(rows, delta, strict=True) if v < 0), None),
    )


def table(rows):
    earlier = rows[0]["cohort"] == "earlier"
    metric = "record" if earlier else "title"
    contrasts = {
        "predict_symbol": pairs(rows, "predict", "symbol", metric),
        "predict_exchange": pairs(rows, "predict", "exchange", metric),
        "predict_flat": pairs(rows, "predict", "flat", metric),
        "symbol_flat": pairs(rows, "symbol", "flat", metric),
        "predict_typed": pairs(rows, "predict", "typed", metric),
    }
    for arm in METHODS:
        contrasts[arm + "_fallback"] = pairs(rows, arm, arm, metric, "working", "direct")
    for a, b in [
        ("predict", "symbol"),
        ("predict", "exchange"),
        ("predict", "flat"),
        ("symbol", "flat"),
    ]:
        contrasts[a + "_" + b + "_alone"] = pairs(rows, a, b, metric, "direct", "direct")
    if earlier:
        contrasts["predict_previous"] = pairs(rows, "predict", "previous", metric)
    return dict(summary=rates(rows), paired=contrasts)


def aggregate(rows):
    assert len(rows) == run.COUNT
    old = [r for r in rows if r["cohort"] == "earlier"]
    new = [r for r in rows if r["cohort"] == "browser"]
    docs = [r for r in rows if r["cohort"] == "paragraph"]
    assert [len(old), len(new), len(docs)] == [2048, 2048, 624]
    first = {}
    transfer = {}
    okay = {}
    extends = {}
    visual = {}
    compact = {}
    for lang in ("en", "zh"):
        for face in ("sans", "serif"):
            label = lang + "_" + face
            x = [r for r in old if r["language"] == lang and r["face"] == face]
            assert len(x) == 512
            first[label] = q = table(x)
            okay[label] = (
                q["summary"]["methods"]["predict"]["working"]["record"] >= 0.75 * len(x)
                and q["paired"]["predict_previous"]["bounds"][0] > 0
            )
        for split in ("dev", "test"):
            g = [r for r in new if r["split"] == split and r["language"] == lang]
            combined = table(g)
            transfer[split + "_" + lang] = combined
            if split == "test":
                for b in ("symbol", "exchange"):
                    visual[lang + "_" + b] = combined["paired"]["predict_" + b]["bounds"][0] > 0
                for a in ("predict", "symbol"):
                    compact[a + "_" + lang] = combined["paired"][a + "_flat"]["bounds"][0] > -0.02
            for face in ("regular", "ming"):
                x = [r for r in g if r["face"] == face]
                label = split + "_" + lang + "_" + face
                assert len(x) == 256
                transfer[label] = q = table(x)
                if split == "test":
                    extends[label] = q["summary"]["methods"]["predict"]["working"][
                        "title"
                    ] >= 0.75 * len(x)
    paragraph = {
        "all": rates(docs),
        "by_face": {face: rates([r for r in docs if r["face"] == face]) for face in ("sans", "serif")},
        "by_source": {
            k: rates([r for r in docs if r["group"] == k]) for k in sorted({r["group"] for r in docs})
        },
    }
    reading = paragraph["all"]["methods"]
    for a in ("symbol", "predict"):
        compact[a + "_reading"] = (
            reading[a]["working"]["compact_cer"] - reading["flat"]["working"]["compact_cer"] <= 0.01
        )
    assert sum(t["summary"]["previous"] for t in first.values()) == 584
    assert sum(t["summary"]["typed"] for t in first.values()) == 1868
    rules = dict(ordinary=okay, browser=extends, auxiliary=visual, small=compact)
    decisions = dict(
        screen=all(okay.values()),
        transfer=all(okay.values()) and all(extends.values()),
        auxiliary=all(visual.values()),
        **{
            k: all(yes for n, yes in compact.items() if n.startswith(k + "_"))
            for k in ("symbol", "predict")
        },
    )
    return dict(
        earlier=first, browser=transfer, paragraph=paragraph, criteria=rules, decisions=decisions
    )


def main(pin, typed):
    t = perf_counter()
    root = cpu()
    if REPORT.exists() or GRADES.exists() or not __debug__:
        raise ValueError("Need first run and assertions")
    current = sha(metrics.__file__)
    digest = save_rows(GRADES, metrics.grade(pin, typed))
    obs = list(load_rows(GRADES, digest))
    out = aggregate(obs)
    assert current == sha(metrics.__file__)
    cost = receipt(root, t)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        REPORT,
        dict(
            plan=run.train.PLAN,
            freeze=pin,
            control=typed,
            prior=metrics.EARLY,
            code=sha(__file__),
            measures=current,
            rapidfuzz=rapidfuzz.__version__,
            grades=digest,
            cost=cost,
            seed=SEED,
            draws=DRAWS,
            **out,
        ),
    )
    print(sha(REPORT), out["decisions"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
