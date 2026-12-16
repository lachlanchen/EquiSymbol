"""Recompute actions from the original pointer forward, counts from SQL."""

from collections import Counter
from functools import partial
from math import fsum
import sqlite3
import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol.library import Library, HERE, POINTER
from radial.stream_deictic import Pointer
from research import locate_ilm_library as old
from research.glyph_law import inputs
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from research.stream_written_cases import Sources
from . import corpus as c, emit, score, fit

TARGET = c.PUBLIC / "recount.json"
COLUMNS = ("length", "bag", "context")


def reduce(x):
    f = x[0].astype(np.float64)
    return np.concatenate([f.mean(0), f.std(0), f.max(0), f.min(0)])


class Forward:
    """Observe the unmodified public forward function with hooks, bypassing decide."""

    def __init__(self):
        self.book = Library(Pointer.load(HERE / "subject.safetensors", POINTER), None)
        net = self.book.pointer.net
        self.f = {}
        self.handles = []

        def save(name, layer, ins, out):
            x = ins[0] if name == "context" else out
            self.f[name] = x.detach().cpu().numpy().copy()

        for name, layer in (("ink", net.image), ("stable", net.stable), ("context", net.head)):
            self.handles.append(layer.register_forward_hook(partial(save, name)))
        self.weights = (
            *np.split(np.fromfile(fit.CONTROL, dtype="<f8"), [2]),
            np.fromfile(fit.WEIGHTS, dtype="<f8"),
        )
        assert [len(w) for w in self.weights] == [2, 385, 577]

    def close(self):
        for h in self.handles:
            h.remove()

    @torch.inference_mode()
    def check(self, page, row):
        n = len(page)
        self.f.clear()
        assert n == row["width"] and page.fingerprint == row["surface"]
        if n > 256:
            assert row["pointer"] is None and row["scores"] is None
            return (0.0, 0.0, 0.0)
        addr = self.book.select(page).record()
        if row["task"] == "search":
            assert row["pointer"] == addr
        x = self.f["context"]
        vals = ([n], reduce(self.f["ink"] + self.f["stable"]), np.r_[reduce(x), x[0, 0], x[0, -1]])
        errors = []
        for key, w, a in zip(COLUMNS, self.weights, vals, strict=True):
            tot = fsum((w[-1], *(w[:-1] * a)))
            original = row["scores"][key]
            errors.append(abs(original - tot))
            assert (tot > 0) == (original > 0) and errors[-1] < 1e-8
        return errors


def aggregate(rows):
    db = sqlite3.connect(":memory:")
    db.execute("create table d(g text, y int, h0 int, h1 int, h2 int)")
    db.executemany(
        "insert into d values (?,?,?,?,?)",
        (
            (r["family"], r["role"], *[int((r["scores"][k] > 0) == r["role"]) for k in COLUMNS])
            for r in rows
        ),
    )
    sql = (
        "select g,"
        + ",".join(f"sum(({a})*({b}))" for a in ("y=0", "y=1") for b in ("1", "h0", "h1", "h2"))
        + " from d group by g order by g"
    )
    groups = np.asarray([r[1:] for r in db.execute(sql)], dtype=np.int64).reshape(-1, 2, 4)
    db.close()
    return groups


def repeat(groups, n=10_000):
    """Draw in family order. Use multiplicities, so repeated queries never split."""
    rng = np.random.default_rng(8126551)
    m = len(groups)
    a = groups.reshape(m, -1)
    out = []
    for _ in range(n):
        weights = np.bincount(rng.integers(m, size=m), minlength=m)
        out.append((weights @ a).reshape(2, 4))
    hits = np.stack(out)
    values = (hits[:, :, 1:] / hits[:, :, :1]).mean(axis=1)
    samples = np.column_stack([values, values[:, 2] - values[:, 0], values[:, 2] - values[:, 1]])
    return np.quantile(samples, [0.025, 0.975], axis=0).T


def internal(rows, reported):
    rows = [r for r in rows if r["task"] == "check"]
    info = read(c.CORPUS)
    for i, (a, b) in enumerate(
        zip(rows, load_rows(c.ledger("check"), info["rows"]["check"]), strict=True)
    ):
        assert (a["surface"], a["role"], a["family"], a["origin"]) == (
            b["surface"],
            b["role"],
            b["family"],
            b["task"],
        )
        assert str(i) == a["uid"]
    v = aggregate(rows)
    total = v.sum(0)
    m = reported["metrics"]
    assert total[:, 0].tolist() == m["roles"] and sum(m["roles"]) == len(rows)
    assert reported["opposite"]["pairs"] == sum(x[0, 0] * x[1, 0] for x in v)
    for j, k in enumerate(COLUMNS, 1):
        assert m[k]["hits"] == total[:, j].tolist()
        expected = reported["opposite"][k]
        assert expected["both"] == int(v[:, 0, j] @ v[:, 1, j])
        assert expected["every"] == int(((v[:, :, 0] > 0) & (v[:, :, 0] == v[:, :, j])).all(1).sum())
        by = []
        for role in (0, 1):
            losses = []
            for r in rows:
                if r["role"] == role:
                    z = (1 - 2 * role) * r["scores"][k]
                    losses.append(max(z, 0.0) + np.log1p(np.exp(-abs(z))))
            by.append(losses)
        assert abs(m[k]["nats"] - fsum(by[0] + by[1]) / len(rows)) < 1e-11
        assert abs(m[k]["balanced_nats"] - 0.5 * sum(fsum(a) / len(a) for a in by)) < 1e-11
        assert abs(m[k]["balanced"] - 0.5 * sum(total[:, j] / total[:, 0])) < 1e-12
    out = repeat(v)
    expected = np.array(
        [reported["paired"][k] for k in (*COLUMNS, "context_minus_length", "context_minus_bag")]
    )
    err = float(abs(expected - out).max())
    assert err < 1e-12
    enough = min(total[:, 0]) >= 512
    passed = bool(enough and (total[:, 3] / total[:, 0]).mean() >= 0.9 and out[3:, 0].min() > 0)
    assert passed == reported["passed"]
    return dict(families=len(v), rows=len(rows), passed=passed, largest_interval_error=err)


def history(rows):
    """Check entry identity and membership independently of the joined ledger."""
    visits = read(old.NOTE)
    assert sha(old.NOTE) == score.VISITS and sha(score.REFINEMENT / "result.json") == score.HISTORICAL
    books = read(c.EVIDENCE / "glyph-dialogue/panel.json")["panel"]
    src = Sources()
    _, _, sheets = emit.cases.books.projections(emit.cases.transfer.SHEETS)
    known = {x["example"]: x["article"] for x in sheets if x["layout"] == "intact"}
    past = read(score.REFINEMENT / "result.json")
    labels = {
        r["uid"]: r
        for r in load_rows(score.REFINEMENT / "grades.jsonl.gz", past["grades"])
        if r["split"] == "previous"
    }
    assert len(labels) == 1024
    for j, (a, v) in enumerate(
        zip(
            [r for r in rows if r["task"] == "search"],
            load_rows(old.ROWS, visits["visits"]),
            strict=True,
        )
    ):
        assert (
            str(j) == v["uid"] == a["uid"]
            and a["surface"] == v["question"]
            and v["reference"] == a["pointer"]
        )
        assert a["language"] == ("en" if j % 4 < 2 else "zh")
        same = books[j // 4]["record"] == v["visit"].get("record")
        page = old.restore(src.joint, v)
        found = page is not None and v["visit"]["status"] == "found"
        assert a["found"] == found and a["right"] == (same and found)
        if same:
            assert src.recall(known[j]).fingerprint == page.fingerprint
        tag = labels[j]["grades"]["full"]
        assert a["whole"] == bool(tag["main"]) and a["strict"] == bool(tag["strict"])


def outside(rows, trained, out):
    for r in rows:
        assert r["duplicate"] == (r["surface"] in trained)
    for group in ("external", "no_match"):
        for name, h in out[group].items():
            items = [
                r
                for r in rows
                if r["task"] == name or ("language" in r and name == "search_" + r["language"])
            ]
            if group == "no_match":
                items = [r for r in items if r["surface"] not in trained]
            live = [r for r in items if r["width"] <= 256]
            assert h["n"] == len(items) and h["in_range"] == len(live)
            for mode in (*COLUMNS, "all", "never"):
                signed = [
                    r for r in live if mode != "never" and (mode == "all" or r["scores"][mode] > 0)
                ]
                assert h[mode]["requests"] == len(signed)
                if name.startswith("search") and items:
                    for field, flag in (
                        ("found", "found"),
                        ("correct", "right"),
                        ("whole", "whole"),
                        ("strict", "strict"),
                    ):
                        assert h[mode][field] == sum(
                            1
                            for r in signed
                            if r[flag] and (field in ("found", "correct") or r["right"])
                        )
    a = out["external"]
    assert [a[t]["n"] for t in ("search_en", "search_zh", "numbers", "mgsm", "translations")] == [
        512,
        512,
        1280,
        500,
        2048,
    ]
    passed = (
        min(a["search_" + lang]["context"]["requests"] for lang in ("en", "zh")) >= 461
        and a["search"]["context"]["whole"] >= 850
        and all(
            a[t]["context"]["requests"] <= cap
            for t, cap in dict(mgsm=10, numbers=25, translations=40).items()
        )
    )
    assert passed == out["deployment"]["passed"]
    return passed


def main(pin):
    start = perf_counter()
    cg = inputs.bounds(8, False)
    if not __debug__ or TARGET.exists() or sha(score.RESULT) != pin:
        raise ValueError("Need the original score digest")
    rpt = read(score.RESULT)
    assert rpt["code"] == sha(score.__file__)
    freeze, logged = emit.frozen(rpt["freeze"])
    ledger = list(load_rows(score.ROWS, rpt["ledger"]))
    probe = Forward()
    counters = Counter()
    err = np.zeros(3)
    try:
        for (task, uid, q), y, z in zip(
            emit.panels(freeze["bindings"]["corpus"], Sources()), logged, ledger, strict=True
        ):
            assert (task, uid) == (y["task"], y["uid"]) and all(z[k] == v for k, v in y.items())
            err = np.maximum(err, probe.check(q, y))
            counters[task] += 1
    finally:
        probe.close()
    history(ledger)
    trained = {r["surface"] for r in load_rows(c.ledger("fit"), read(c.CORPUS)["rows"]["fit"])}
    inside = internal(ledger, rpt["internal"])
    passed = outside(ledger, trained, rpt)
    usage = inputs.receipt(cg, start)
    assert usage["seconds"] < 5400 and not usage["swap_bytes"]
    write(
        TARGET,
        dict(
            result=pin,
            code=sha(__file__),
            counts=counters,
            max_logit_error=err.tolist(),
            internal=inside,
            external_passed=passed,
            usage=usage,
        ),
    )
    print("terminal", sha(TARGET), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
