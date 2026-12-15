"""Measure sensitivity to the arbitrary start of four-cell groups. No model inference."""

from collections import defaultdict
import numpy as np
from time import perf_counter
import sys
from research import replay_stream_lanes as audit, grade_stream_parallel as previous
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

run = audit.run
LANES = run.lanes
RESULT = run.HOME / "result.json"
ROW = run.DEST / "grades.jsonl.gz"
SEED = 8123308
DRAWS = 10000
PRIMARY = ("current/same/en", "current/same/zh", "development/original/zh")


def metrics(grid, labels):
    assert len(grid) == 4 and len(labels) > 0
    x = grid.astype(float)
    assert np.isfinite(x).all()
    x -= np.logaddexp.reduce(x, axis=1, keepdims=True)
    info, lmix = LANES.combine(grid)
    actions = info["choices"] + [info["pooled"]]
    bits = -np.logaddexp.reduce(np.vstack([x, lmix])[:, labels], axis=1) / np.log(2.0)
    exact = [int(site in labels) for site in actions]
    return dict(
        hits=exact,
        bits=bits.tolist(),
        all_four=int(all(exact[:4])),
        distinct=info["distinct"],
        changed=int(info["distinct"] > 1),
        all_same_miss=int(info["distinct"] == 1 and not exact[0]),
        js=info["js_bits"],
        safe=int(info["certified"]),
    )


def joined(info, rows, prior_result):
    doc = read(previous.RESULT)
    assert sha(previous.RESULT) == prior_result and doc["freeze"] == info["bindings"]["previous"]
    confirmation = read(run.prior.FREEZE)
    old = load_rows(previous.GRADES, doc["ledger"])
    refs = previous.labels(confirmation)
    with (run.DEST / run.FILES[0]).open("rb") as fp:
        for (key, q, p), raw, before in zip(run.prior.requests(), rows, old, strict=True):
            assert all(raw[k] == before[k] == v for k, v in key.items())
            attrs, spans = previous.entry(key, p, refs)
            indices = run.legal(len(p))
            urls = []
            for start, end in spans:
                assert 0 <= start < end <= len(p)
                if end - start <= 96:
                    site = 96 * start + end - start - 1
                    addr = int(indices.searchsorted(site))
                    assert indices[addr] == site
                    urls.append(addr)
            assert urls
            labels = sorted(set(urls))
            arms = {}
            for arm, x in raw["answers"].items():
                fp.seek(x["begin"])
                payload = fp.read(x["span_count"] * 16)
                assert run.sha256(payload).hexdigest() == x["signature"]
                grid = np.frombuffer(payload, "<f4").reshape(4, -1)
                arms[arm] = metrics(grid, labels)
                for answer, hit in zip(x["returns"], arms[arm]["hits"], strict=True):
                    assert bool(hit) == ((answer["left"], answer["right"]) in spans)
                    assert answer["sha256"] == p.take(range(answer["left"], answer["right"])).fingerprint
            assert arms["more"]["hits"][0] == before["arms"]["more"]["exact"]
            yield dict(**key, **attrs, metrics=arms)


def measures(rows):
    values = {}
    for name in run.ARMS:
        records = [v["metrics"][name] for v in rows]
        hits = np.array([v["hits"] for v in records], int)
        bits = np.array([v["bits"] for v in records], float)
        assert np.isfinite(bits).all()
        common = {
            k: sum(v[k] for v in records) for k in ("all_four", "changed", "safe", "all_same_miss")
        }
        values[name] = dict(
            **common,
            hits=hits.sum(0).tolist(),
            mean_bits=bits.mean(0).tolist(),
            mean_js=float(np.mean([r["js"] for r in records])),
            mean_distinct=float(np.mean([r["distinct"] for r in records])),
        )
    groups = {}
    for r in rows:
        groups.setdefault(r["article"], len(groups))
    idx = np.array([groups[r["article"]] for r in rows], int)
    n = len(groups)
    gen = np.random.default_rng(SEED)
    sizes = np.bincount(idx)
    samples = gen.integers(n, size=(DRAWS, n))
    denominator = sizes[samples].sum(1)
    contrasts = {}

    def compare(key, fn):
        delta = np.array([fn(v["metrics"]["lanes"], v["metrics"]["more"]) for v in rows])
        by_article = np.bincount(idx, weights=delta)
        estimates = by_article[samples].sum(1) / denominator
        contrasts[key] = dict(
            gains=int(sum(delta > 0)),
            losses=int(sum(delta < 0)),
            change=float(delta.mean()),
            interval=np.percentile(estimates, [2.5, 97.5]).tolist(),
        )

    compare("exact", lambda x, y: x["hits"][0] - y["hits"][0])
    compare("fewer_disagreements", lambda x, y: y["changed"] - x["changed"])
    compare("all_four", lambda x, y: x["all_four"] - y["all_four"])
    compare("pooled", lambda x, y: x["hits"][4] - y["hits"][4])
    compare("lanes_pool_minus_once", lambda x, y: x["hits"][4] - x["hits"][0])
    compare("more_pool_minus_once", lambda x, y: y["hits"][4] - y["hits"][0])
    compare("bits_saved", lambda x, y: y["bits"][0] - x["bits"][0])
    return dict(n=len(rows), articles=n, values=values, contrasts=contrasts)


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        tag, rend, lang = r["section"], r["view"], r["language"]
        groups["/".join((tag, rend, lang))].append(r)
        if tag == "extra":
            groups["/".join((r["panel"], rend, lang))].append(r)
        if tag == "development":
            for attr in ("screened", "article_screened"):
                if r["exposure"][attr]:
                    groups["/".join((attr, rend, lang))].append(r)
    views = {k: measures(v) for k, v in groups.items()}
    assert [views[t]["n"] for t in PRIMARY] == [374, 529, 606]
    quality = {}
    stable = {}
    for i, v in enumerate(PRIMARY):
        test = views[v]["contrasts"]
        quality[v] = test["exact"]["interval"][0] > (-0.03 if i == 0 else 0.0)
        if i < 2:
            stable[v] = test["fewer_disagreements"]["interval"][0] > 0
    return dict(
        views=views,
        quality=quality,
        stability=stable,
        quality_passed=all(quality.values()),
        stability_passed=all(stable.values()),
    )


def main(pin, validation, baseline):
    start = perf_counter()
    root = cpu()
    if not __debug__ or sha(audit.AUDIT) != validation or RESULT.exists() or ROW.exists():
        raise ValueError("Only audited fresh grades")
    info, rows = run.frozen(pin)
    a = read(audit.AUDIT)
    assert (
        a["freeze"] == pin
        and a["program"] == sha("research/replay_stream_lanes.py")
        and a["measured"]["decisions"] == info["choices"]
    )
    out = list(joined(info, rows, baseline))
    summary = aggregate(out)
    assert sha(run.FREEZE) == pin and len(out) == len(rows)
    stamp = save_rows(ROW, out)
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        RESULT,
        dict(
            freeze=pin,
            audit=validation,
            baseline=baseline,
            program=sha(__file__),
            prior=sha("research/grade_stream_parallel.py"),
            rows=stamp,
            seed=SEED,
            draws=DRAWS,
            cost=cost,
            **summary,
        ),
    )
    print(sha(RESULT), summary["quality"], summary["stability"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
