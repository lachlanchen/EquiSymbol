"""Second reading of the actual display packets and source letters. CPU only."""

from collections import Counter
import sys
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from .sources import E, W, R, c, CACHE, verified


def intervals(labels, diffs):
    """Work with explicit resampling multiplicities, weighting every observation."""
    index = {}
    mapping = [index.setdefault(k, len(index)) for k in labels]
    n = len(index)
    by_group = np.zeros((n, diffs.shape[1] + 1), np.int64)
    np.add.at(
        by_group, mapping, np.column_stack([np.ones(len(labels), dtype=int), diffs])
    )
    rng = np.random.Generator(np.random.PCG64(1200384))
    rows = rng.integers(n, size=(10000, n))
    counts = np.stack([np.bincount(r, minlength=n) for r in rows])
    means = counts @ by_group
    pct = means[:, 1:] / means[:, :1]
    return np.quantile(pct, [0.025, 0.975], axis=0).T


def response(row, z, cache):
    data = row["record"]
    name = row["packet"]
    if name not in cache:
        raw = z.read(name + ".eqg")
        assert c.digest(raw) == name
        obj = Carrier.receive(lexicon(), raw)
        assert not obj.corrections
        text = lexicon().alphabet.spelling.bytes(obj.ink)
        try:
            text = text.decode()
        except UnicodeDecodeError:
            text = None
        cache[name] = (text, obj.ink.fingerprint, len(obj.ink))
    text, fp, n = cache[name]
    assert (text, fp, n) == (data["text"], data["visible"], data["size"])
    assert data["stop"] in ("stop", "close", "cap")
    assert data["valid"] == (data["stop"] != "cap" and text is not None)
    return (text or "").strip(), data["valid"]


def assess(pin):
    clock = c.start()
    result = verified("result", pin)
    bundle = verified("freeze", result["freeze"])
    sources = verified("sources", bundle["src"])
    originals = verified("downloads", sources["source"])
    truth = {}
    for name in originals["files"].values():
        path = c.check(CACHE / name["path"], name["sha256"])
        for item in pq.read_table(
            path, columns=["id", "answer"], use_threads=False
        ).to_pylist():
            assert item["id"] not in truth
            truth[item["id"]] = item["answer"]
    rows = list(c.consume(W / "sources.jsonl.gz", sources["ledger"]))
    scored = list(c.consume(W / "scores.jsonl.gz", result["ledger"]))
    assert len(rows) == len(scored) == 487 and all(
        x["id"] == y["id"] for x, y in zip(rows, scored, strict=True)
    )
    x = {}
    prefix = {}
    valid = {}
    total = 0
    detail = {}
    for name, p in bundle["manifest"].items():
        arm, kind = name.split("/")
        path = "replies/" + arm + "-" + kind
        release = verified(path, p)
        parts = release["files"]
        folder = W / path
        xs = list(c.consume(folder / "answers.jsonl.gz", parts["answers.jsonl.gz"]))
        agg = Counter()
        vector = []
        early = []
        ok = []
        cache = {}
        with ZipFile(c.check(folder / "pixels.zip", parts["pixels.zip"])) as z:
            for q, r, g in zip(rows, xs, scored, strict=True):
                assert q["id"] == r["id"] == g["id"] and r["status"] == "emitted"
                letter = truth[q["id"]]
                text, done = response(r, z, cache)
                matched = text.startswith(letter) and (
                    len(text) < 2 or not (text[1].isalnum() or text[1] == "_")
                )
                isletter = len(text) == 1 and 65 <= ord(text) < 65 + q["n"]
                v = dict(
                    exact=text == letter and done,
                    initial=done and matched,
                    format=done and isletter,
                    complete=done,
                    cap=r["record"]["stop"] == "cap",
                    empty=not text,
                )
                v["emitted"] = True
                recorded = g["outcomes"][arm][kind]
                assert all(recorded[k] == a for k, a in v.items())
                agg.update(v)
                agg.update(
                    {
                        "prefix_without_stop": matched,
                        "right_at_cap": matched and v["cap"],
                    }
                )
                vector.append(int(v["exact"]))
                early.append(int(v["initial"]))
                ok.append(int(v["format"]))
                total += 1
        assert all(
            result["results"][arm]["metrics"][kind][k] == v
            for k, v in agg.items()
            if k not in ("prefix_without_stop", "right_at_cap")
        )
        detail[name] = dict(agg)
        x[name] = np.array(vector)
        prefix[name] = np.array(early)
        valid[name] = np.array(ok)

    by_question = [i["question"] for i in rows]
    comparisons = {}
    columns = []
    for arm, m in result["results"].items():
        for key, official in m["paired"].items():
            contrast, metric = key.split("/")
            a, b = contrast.split("-")
            values = x if metric == "exact" else prefix
            d = values[f"{arm}/{a}"] - values[f"{arm}/{b}"]
            assert [int((d == val).sum()) for val in [1, -1, 0]] == [
                official[k] for k in ("wins", "losses", "ties")
            ]
            columns.append(d)
            comparisons[f"{arm}/{key}"] = official
    bounds = intervals(by_question, np.array(columns).T)
    assert np.array_equal(
        bounds, np.array([[r["lower"], r["upper"]] for r in comparisons.values()])
    )
    # Format restrictions make this descriptive. No recommendation is based on this subset.
    paired = {}
    for arm in ("predict", "untouched"):
        k = arm + "/inline"
        for reference in (
            arm + "/large",
            arm + "/compact",
            arm + "/donor",
            arm + "/front",
            "untouched/inline",
        ):
            if reference == k:
                continue
            j = (valid[k] * valid[reference]) > 0
            d = x[k] - x[reference]
            paired[k + " against " + reference] = dict(
                both_letter=int(j.sum()),
                intact=int(x[k][j].sum()),
                reference=int(x[reference][j].sum()),
                wins_in_format=int((d[j] > 0).sum()),
                losses_in_format=int((d[j] < 0).sum()),
                other_wins=int((d[~j] > 0).sum()),
                other_losses=int((d[~j] < 0).sum()),
            )
    card = dict(
        bindings={str(E / "result.json"): pin, **c.pins([R / "recount.py"])},
        outputs=total,
        items=len(rows),
        groups=len(set(by_question)),
        verified_intervals=len(bounds),
        scores=detail,
        exploratory_paired_format=paired,
        cost=c.cost(clock),
    )
    print(
        c.save(E / "recount.json", card), total, len(bounds), card["cost"], flush=True
    )


if __name__ == "__main__":
    assess(*sys.argv[1:])
