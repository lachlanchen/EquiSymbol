"""Independently integrate matched article intervals, response grades and timings."""

from base64 import b64decode
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import numpy as np
from equisymbol import ILM
from radial.stream_scroll_reader import Scroll
from radial.stream_anchor_reader import load
from research import grade_stream_horizon as original, emit_stream_horizon as sources
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

PUBLIC = Path("evidence/stream-v1/page-encoder/glance/anchors")
PRIVATE = Path(".local/stream-v1/page-encoder/glance/anchors")
WEIGHTS = Path("models/glyph-stream/anchors")
METHODS = ("ordered", "unrestricted", "relaxed", "more", "pages")
KEYS = ("freeze", "audit", "result", "cpu/result", "cuda/result")
VIEWS = ("intact", "erased")


def restore():
    out = {}
    for k in METHODS[:2]:
        f = PUBLIC / f"{k}.json"
        model = WEIGHTS / f"{k}.safetensors"
        seal = read(f)
        assert seal["weights"] == sha(model)
        reader = load(k, sha(f), weights=model, device="cpu")
        assert sum(p.numel() for p in reader.layer.parameters()) == 381936
        out[k] = ILM(reader=Scroll(reader), edition=seal["weights"])
    return out


def repeated(rows):
    wanted = {}
    for k, v in enumerate(rows):
        if v["condition"] == "intact":
            wanted.setdefault((v["collection"], v["lang"]), k)
    models = restore()
    count = 0
    for ix, (source, lang, idx, q, p) in enumerate(sources.sources()):
        if wanted[source, lang] != 2 * ix:
            continue
        row = rows[2 * ix]
        assert (source, lang, idx, q.fingerprint, p.fingerprint) == tuple(
            row[k] for k in ("collection", "lang", "index", "question", "page")
        )
        for name, model in models.items():
            tape = model.stream(p).blind()
            output = model.read(q, tape)
            saved = row["arms"][name]
            assert output.visual.fingerprint == saved["picture"]
            assert output.stop == saved["stop"] and output.copy.packet == b64decode(saved["packet"])
            assert (
                output.origin[0]["position"] == saved["left"]
                and len(output.visual) == saved["right"] - saved["left"]
            )
            assert output.copy.apply(tape).visual == output.visual and output.projection.text is None
            count += 1
        if count == 8:
            break
    assert count == 8
    return count


def summarize(items, stats):
    n = len(items)
    assert n == stats["questions"]
    for view in VIEWS:
        for a in METHODS:
            for k, v in stats["counts"][view][a].items():
                assert sum(item[view][a][k] for item in items) == v
    buckets = defaultdict(list)
    for j, row in enumerate(items):
        buckets[row["article"]].append(j)
    m = len(buckets)
    assert m == stats["articles"]
    hits = np.array(
        [[x["intact"][k]["exact"] for k in METHODS] + [x["erased"]["ordered"]["exact"]] for x in items],
        np.int32,
    )
    matrix = np.stack([hits[idx].mean(axis=0) for idx in buckets.values()])
    np.testing.assert_allclose(
        matrix.mean(0), [stats["by_article"][k] for k in (*METHODS, "erased")], atol=1e-14, rtol=0
    )
    # Draw integer multiplicities per cluster. Match the fixed sequence of indices.
    rng = np.random.Generator(np.random.PCG64(854127))
    draws = []
    for j in range(100):
        r = rng.integers(0, m, size=(100, m))
        w = np.zeros((100, m), np.float64)
        np.add.at(w, (np.arange(100)[:, None], r), 1)
        draws.append((w @ matrix) / m)
    simulated = np.vstack(draws)
    delta = simulated[:, 0, None] - simulated[:, 1:]
    error = 0.0
    for k, name in enumerate((*METHODS[1:], "erased"), 1):
        part = stats["comparisons"][name]
        x = hits[:, 0] - hits[:, k]
        assert int(sum(x > 0)) == part["gained"] and int(sum(x < 0)) == part["lost"]
        err = abs(part["difference"] - (matrix[:, 0].mean() - matrix[:, k].mean()))
        error = max(error, err, *abs(np.percentile(delta[:, k - 1], [2.5, 97.5]) - part["interval"]))
    assert error < 1e-12
    return error


def grades(replies, report):
    led = load_rows(PRIVATE / "judgments.gz", report["ledger"])
    table = defaultdict(list)
    for source, entry, pair in zip(
        original.references(), led, zip(replies[::2], replies[1::2], strict=True), strict=True
    ):
        task, lang, num, group, query, page, truth = source
        assert [entry[k] for k in ("collection", "lang", "index", "article")] == [task, lang, num, group]
        for v, r in zip(VIEWS, pair, strict=True):
            assert [r[k] for k in ("collection", "lang", "index", "condition", "question", "page")] == [
                task,
                lang,
                num,
                v,
                query,
                page,
            ]
            for name in METHODS:
                item = r["arms"][name]
                a, b = item["left"], item["right"]
                assert (
                    dict(
                        exact=any(a == i and b == j for i, j, _ in truth),
                        pixels=any(key == item["picture"] for i, j, key in truth),
                        starts=a in {i for i, j, _ in truth},
                        ends=b in {j for i, j, _ in truth},
                        width=b - a,
                        covers=any(a <= i and b >= j for i, j, _ in truth),
                    )
                    == entry[v][name]
                )
        table[task, lang].append(entry)
    assert len(table) == 4 and sum(map(len, table.values())) == 3283
    return {a + "/" + b: summarize(items, report["panels"][a][b]) for (a, b), items in table.items()}


def timers(x, hardware):
    rows = list(load_rows(PUBLIC / hardware / "times.gz", x["ledger"]))
    assert x["hardware"] == hardware and len(rows) == 1920
    samples = {}
    for name in METHODS:
        series = [r for r in rows if r["arm"] == name]
        assert len(series) == 384 and len({(r["iteration"], r["index"]) for r in series}) == 384
        for ix in {r["index"] for r in series}:
            group = [r for r in series if r["index"] == ix]
            assert len(group) == 6 and len({(g["wire"], g["answer"]) for g in group}) == 1
        costs = [sum(r["ns"] for r in series if r["iteration"] == j) for j in range(6)]
        result = x["timing"][name + "/plain"]
        assert costs == [result["warmup_ns"], *result["sweeps_ns"]]
        assert median(costs[1:]) / 64e6 == result["mean_ms_per_request"]
        samples[name] = median(costs[1:])
    return len(rows), {k: samples["pages"] / v for k, v in samples.items()}


def main(*pins):
    t = perf_counter()
    cg = cpu()
    target = PUBLIC / "verification.json"
    assert __debug__ and not target.exists()
    checked = dict(zip(KEYS, pins, strict=True))
    bound = {}
    for k, digest in checked.items():
        f = PUBLIC / (k + ".json")
        assert sha(f) == digest
        bound[k] = read(f)
    freeze = bound["freeze"]
    for k in METHODS[:2]:
        assert sha(PUBLIC / (k + ".json")) == freeze["bindings"]["pins"][k]
    assert (
        bound["result"]["freeze"] == checked["freeze"]
        and bound["result"]["verified"] == checked["audit"]
    )
    replies = list(load_rows(PRIVATE / "replies/answers.gz", freeze["files"]["answers.gz"]))
    assert len(replies) == 6566
    # The two fixed comparators come from the earlier response archive.
    other = Path("evidence/stream-v1/page-encoder/glance/innovation")
    assert sha(other / "freeze.json") == bound["result"]["prior"]
    assert sha(other / "audit.json") == bound["result"]["prior_audit"]
    incoming = read(other / "freeze.json")
    path = Path(".local/stream-v1/page-encoder/glance/innovation/replies/answers.gz")
    older = load_rows(path, incoming["files"]["answers.gz"])
    for r, p in zip(replies, older, strict=True):
        assert {k: v for k, v in r.items() if k != "arms"} == {k: v for k, v in p.items() if k != "arms"}
        for name in METHODS[3:]:
            r["arms"][name] = p["arms"][name]
    restored = repeated(replies)
    errors = grades(replies, bound["result"])
    clocks = {h: timers(bound[h + "/result"], h) for h in ("cpu", "cuda")}
    write(
        target,
        dict(
            files=checked,
            code=sha(__file__),
            source=sha(original.__file__),
            models={k: sha(WEIGHTS / f"{k}.safetensors") for k in METHODS[:2]},
            requests=len(replies),
            records=len(replies) * len(METHODS),
            restored=restored,
            intervals=len(errors) * len(METHODS),
            max_discrepancy=errors,
            timing=clocks,
            cost=receipt(cg, t),
        ),
    )
    print(sha(target), restored, errors)


if __name__ == "__main__":
    main(*sys.argv[1:])
