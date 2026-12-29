"""Page addresses and answer references enter after all five visible replies."""

from collections import Counter
import sys
from zipfile import ZipFile

import numpy as np

from research.reading_glance import seal
from research.reading_library import book_result, write as prior, questions
from . import write, study as v, order
from .study import c, ed, b

STAGE = "result"
SCORES = "scores.gz"


def replies(release):
    _, indices, _, photos, queries, cache, old = write.inputs(
        release["order"], release["previous"]
    )
    assert release["writer"] == old["writer"] and release["eye"] == old["system"]
    material = list(v.rows(release, write.REQUESTS))
    amounts = Counter()
    sets = []
    expected = set()
    with ZipFile(v.file(release, write.CONTACT)) as bank:
        for i, row in enumerate(material):
            assert row["i"] == i and row["question"] == queries[i]
            assert set(row["sent"]) == {photos[n] for n in indices[i]}
            assert set(row["logical"]) == set(v.MODES)
            outputs = {}
            for rgb, origin in row["sent"].items():
                old_name = write.reusable(cache[i]["physical"], rgb)
                if old_name is not None:
                    assert origin == dict(reused=old_name)
                    item = cache[i]["physical"][old_name]
                    amounts["reused"] += 1
                else:
                    assert origin.keys() == {"issued", "stem"}
                    item = origin["issued"]
                    names = {k: origin["stem"] + k for k in prior.CORE}
                    assert not set(names.values()) & expected
                    assets = {k: bank.read(key) for k, key in names.items()}
                    expected.update(names.values())
                    amounts["decisions"] += seal.replay(item["record"], assets)
                    amounts["issued"] += 1
                p = item["record"]
                assert (
                    item["source"] == rgb == p["view"]
                    and p["question"] == row["question"]
                )
                assert p["budget"] == 2560 and p["writer"] == "ink"
                outputs[rgb] = p["answer"]
            actual = {}
            for mode, n in zip(v.MODES, indices[i], strict=True):
                logical = row["logical"][mode]
                assert n == logical["offset"] and logical["rgb"] == photos[n]
                actual[mode] = outputs[photos[n]]
                amounts["logical"] += 1
            sets.append(actual)
        assert set(bank.namelist()) == expected and len(expected) == len(
            bank.namelist()
        )
    assert len(sets) == 72 and all(
        amounts[k] == release[k] for k in ("issued", "reused", "logical")
    )
    return sets, dict(amounts)


def draw(groups):
    labels = np.array(groups)
    rng = np.random.Generator(np.random.PCG64(v.SEED))
    return np.column_stack(
        [
            rng.choice(idx, (10000, len(idx)))
            for k in dict.fromkeys(groups)
            if len(idx := np.flatnonzero(labels == k))
        ]
    )


def pair(first, second, draws):
    diff = first.astype(np.float64) - second
    return dict(
        delta=float(diff.mean()),
        limits=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist(),
        gains=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
    )


def summary(grades):
    by = {}
    for k in v.MODES:
        x = [r["arms"][k] for r in grades]
        ranks = np.asarray([a["rank"] for a in x])
        hit = ranks == 1
        totals = dict(
            top1=int(hit.sum()),
            top5=int((ranks <= 5).sum()),
            top10=int((ranks <= 10).sum()),
            mrr=float(np.mean(1.0 / ranks)),
            ties=sum(a["tied"] for a in x),
        )
        if "exact" in x[0]:
            credited = np.asarray([a["exact"] for a in x])
            totals.update(
                exact=int(credited.sum()),
                joint=int((credited & hit).sum()),
                other_page=int((credited & ~hit).sum()),
                closed=sum(a["closed"] for a in x),
                given_page=[int((credited & hit).sum()), int(hit.sum())],
            )
        by[k] = totals
    return by


def estimate(rows):
    target = "joint" if "exact" in rows[0]["arms"]["native"] else "top1"
    groups = [x["edition"] for x in rows]
    idx = draw(groups)
    metrics = {}
    for k in v.MODES:
        data = [x["arms"][k] for x in rows]
        one = np.array([x["rank"] == 1 for x in data])
        metrics[k] = (
            one & np.array([x["exact"] for x in data]) if target == "joint" else one
        )
    paired = {}
    for name in ("picture", "typed"):
        for key in ("native", name):
            joint = "joint_" + name
            paired[joint + "-" + key] = pair(metrics[joint], metrics[key], idx)
        paired[name + "-native"] = pair(metrics[name], metrics["native"], idx)
    return dict(
        n=len(rows),
        endpoint=target,
        scores=summary(rows),
        paired=paired,
        editions={
            k: summary([r for r in rows if r["edition"] == k])
            for k in dict.fromkeys(groups)
        },
    )


def grade(ranks, key, truth, groups, answers=None):
    assert len(truth) == len(groups)
    rows = []
    for i, (offset, book) in enumerate(zip(truth, groups, strict=True)):
        arms = {}
        n = int(ranks[key + "_count"][i])
        for j, mode in enumerate(v.MODES):
            perm = ranks[key][i, j, :n]
            pos = np.flatnonzero(perm == offset)
            assert len(pos) == 1
            best = int(perm[0])
            data = dict(
                rank=int(pos[0]) + 1,
                first=best,
                tied=bool(ranks[key + "_ties"][i, j] > 1),
            )
            if answers and i < len(answers):
                data.update(answers[i][mode])
            arms[mode] = data
        rows.append(dict(scope=key, i=i, edition=book, address=offset, arms=arms))
    return rows


def main(pin):
    tick, bound = v.begin(
        STAGE,
        v.R / "grade.py",
        v.R / "write.py",
        v.R / "order.py",
        v.path("write"),
        v.path("order"),
        b.path("books"),
        b.path("editions"),
        b.path("questions"),
        b.path("book-write"),
        b.R / "book_result.py",
        b.R / "write.py",
        "research/reading_glance/seal.py",
    )
    release = v.read(write.STAGE, pin)
    answer, verified = replies(release)
    frozen = v.read(order.STAGE, release["order"])
    arrays = v.arrays(frozen, order.FILE)
    base, starts, _, groups = v.books(frozen["books"])
    units = list(v.rows(release, write.REQUESTS))
    for i, row in enumerate(units):
        for k, addr in row["logical"].items():
            lo, hi = starts[addr["edition"]]
            assert lo <= addr["offset"] < hi and lo + addr["page"] - 1 == addr["offset"]
    web_gate = b.read("seal", frozen["web"])
    _, web_tasks = b.collection(web_gate["roster"])
    photo = grade(arrays, "web", [r["page"] for r in web_tasks], ["photo"] * 512)
    packet = b.read("questions", base["questions"])
    origins = b.read("editions", packet["editions"])
    headers = list(b.rows(origins, ed.HEADINGS))
    labels = list(b.rows(packet, questions.KEY))
    assert len(labels) == 72 and len(headers) == 384
    truth = []
    for k, row in zip(groups, labels + headers, strict=True):
        assert k == row["edition"]
        lo, hi = starts[k]
        addr = lo + row["page"] - 1
        assert lo <= addr < hi
        truth.append(addr)
    correct = []
    for i, opts in enumerate(answer):
        assert i == labels[i]["i"]
        correct.append(
            {
                k: dict(
                    exact=book_result.correct(x, labels[i]["answers"]),
                    closed=bool(x["stop"] in ("stop", "close") and x["valid"]),
                )
                for k, x in opts.items()
            }
        )
    known = grade(arrays, "within", truth, groups)
    all_books = grade(arrays, "global", truth, groups, correct)
    records = photo + known + all_books
    files = {SCORES: c.rows(v.W / SCORES, records)}
    assert list(v.rows(dict(files=files), SCORES)) == records
    report = {
        k: estimate(rows)
        for k, rows in (
            ("web", photo),
            ("local_questions", known[:72]),
            ("local_entries", known[72:]),
            ("questions", all_books[:72]),
            ("entries", all_books[72:]),
        )
    }
    for group, region in (("english", ed.ENGLISH), ("chinese", ed.CHINESE)):
        subset = [x for x in all_books[:72] if x["edition"] in region]
        report[group] = dict(n=len(subset), scores=summary(subset))
    decision = {
        method: all(
            report[r]["paired"][f"joint_{method}-{baseline}"]["limits"][0] > 0
            for r in ("web", "questions")
            for baseline in ("native", method)
        )
        for method in ("picture", "typed")
    }
    v.publish(
        STAGE,
        tick,
        bound,
        source=pin,
        files=files,
        verified=verified,
        comparison=report,
        decision=decision,
        seed=v.SEED,
        draws=10000,
    )
    print(decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
