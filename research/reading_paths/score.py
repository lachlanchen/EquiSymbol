"""Score authentic addresses and answer pixels after both cohorts are closed."""

from zipfile import ZipFile
from statistics import fmean
import sys
import numpy as np

from research.reading_glance import seal
from research.reading_library import book_result, write as prior, questions as past
from research.reading_shelf import study as v
from equisymbol.document_eye import volume_store
from . import write, study as p, rank, questions, roster
from .study import c, b, ed

FILE = "items.gz"
STAGE = "result"


def images():
    result = []
    base = b.read("books", p.BOOKS)
    for k in p.ALL:
        entries, _ = volume_store.read(
            b.file(base, k + ".eqbook"),
            book=base["volumes"][k]["source"],
            reader=base["reader"],
        )
        result.extend(entries.identities)
    assert len(result) == 5657
    return result


def replay(release):
    frozen, cues, ledger, index = write.inputs(release["parity"])
    c.check(p.path("rank"), release["rank"])
    checks = p.rows(release, write.LEDGER)
    photos = images()
    calls = positions = 0
    names = set()
    decisions = []
    with ZipFile(p.file(release, write.INK)) as bank:
        for i, (row, q, entry) in enumerate(zip(checks, ledger, index, strict=True)):
            assert row["i"] == i and q["ink"] == row["ink"]
            assert set(row["addresses"]) == set(entry) == set(write.ARMS)
            assert set(row["physical"]) == {photos[addr] for addr in entry.values()}
            for k, slot in entry.items():
                a = row["addresses"][k]
                lo, hi = frozen["starts"][a["edition"]]
                assert lo <= slot < hi and slot == a["offset"] == lo + a["page"] - 1
                assert a["identity"] == photos[slot]
            outputs = {}
            for identity, content in row["physical"].items():
                item = content["item"]
                record = item["record"]
                assert (
                    record["question"] == q["ink"]
                    and record["budget"] == 2560
                    and record["writer"] == "ink"
                )
                assert identity == record["view"] == item["source"]
                refs = {k: content["path"] + k for k in prior.CORE}
                assert not names.intersection(refs.values())
                assets = {k: bank.read(x) for k, x in refs.items()}
                positions += seal.replay(record, assets)
                names.update(refs.values())
                calls += 1
                outputs[identity] = record["answer"]
            decisions.append(
                {
                    k: dict(address=offset, answer=outputs[photos[offset]])
                    for k, offset in entry.items()
                }
            )
        assert len(names) == len(bank.namelist()) and names == set(bank.namelist())
    assert release["actual"] == calls and release["logical"] == len(cues) * len(
        write.ARMS
    )
    return (
        frozen,
        decisions,
        dict(
            calls=calls,
            logical=release["logical"],
            decisions=positions,
            pixels=len(names),
        ),
    )


def coordinates(frozen):
    base, starts, _, _ = v.books(p.BOOKS)
    origin = b.read("questions", base["questions"])
    editions = b.read("editions", origin["editions"])
    old = list(b.rows(origin, past.KEY)) + list(b.rows(editions, ed.HEADINGS))
    asks = p.read("questions", frozen["questions"])
    current = p.read("roster", asks["roster"])
    fresh = p.rows(asks, questions.KEY) + p.rows(current, roster.HEAD)
    assert [(r["edition"], r["page"]) for r in fresh[:72]] == [
        (r["edition"], r["page"]) for r in current["locations"]
    ]
    assert len(old) == 456 and len(fresh) == 360
    assert all(list(v) == frozen["starts"][k] for k, v in starts.items())
    web = b.read("seal", frozen["web"])
    _, units = b.collection(web["roster"])
    return old + fresh, [dict(edition="photo", page=x["page"] + 1) for x in units]


def record(i, key, source, starts, array, answers):
    who = source["edition"]
    lo, hi = starts[who] if key != "web" else (0, 512)
    target = lo + source["page"] - 1
    assert lo <= target < hi
    if key != "within":
        lo, hi = 0, array.shape[-1]
    result = {}
    for k, vec in zip(p.METHODS, array, strict=True):
        data = vec[: hi - lo]
        assert not (np.isnan(data) | np.isposinf(data)).any()
        order = np.argsort(-data, kind="stable")
        first = int(order[0])
        place = int(np.flatnonzero(order == target - lo)[0]) + 1
        result[k] = dict(
            first=lo + first,
            rank=place,
            tied=int((data == data[first]).sum()) > 1,
            supported=bool(np.isfinite(data[target - lo])),
            unique=bool(np.isfinite(data[first]) and data[first] > data[order[1]]),
        )
    row = dict(i=i, scope=key, book=who, target=target, methods=result)
    if answers is not None and 456 <= i < 528:
        row["reading"] = {}
        for k, cell in answers[i - 456].items():
            if key == "within" and k == "any" or key == "global" and k != "any":
                continue
            mode = k if k != "any" else "chain"
            if k == "specified":
                assert cell["address"] == target
            elif k == "other":
                assert cell["address"] != target
            else:
                assert cell["address"] == result[mode]["first"]
            reply = cell["answer"]
            hit = book_result.correct(reply, source["answers"])
            row["reading"][mode] = dict(
                answer=hit,
                joint=bool(hit and target == cell["address"]),
                valid=bool(reply["valid"]),
                stop=reply["stop"],
                address=cell["address"],
            )
    return row


def readings(rows):
    out = {}
    if not rows or "reading" not in rows[0]:
        return out
    for route in rows[0]["reading"]:
        obs = [r["reading"][route] for r in rows]
        out[route] = {k: sum(x[k] for x in obs) for k in ("answer", "joint", "valid")}
        out[route].update(
            n=len(obs),
            wrong_page_correct=out[route]["answer"] - out[route]["joint"],
            stopped=sum(x["stop"] in ("stop", "close") for x in obs),
        )
    return out


def counts(rows):
    assert rows
    summary = {}
    for k in p.METHODS:
        data = [r["methods"][k] for r in rows]
        summary[k] = dict(
            n=len(data),
            **{f"top{j}": sum(x["rank"] <= j for x in data) for j in (1, 5, 10)},
            ties=sum(x["tied"] for x in data),
            supported=sum(x["supported"] for x in data),
            unique=sum(x["unique"] for x in data),
            firsts=len({x["first"] for x in data}),
            mrr=fmean(1 / x["rank"] for x in data),
        )
    return dict(n=len(rows), methods=summary, reading=readings(rows))


def bootstrap(rows):
    rng = np.random.Generator(np.random.PCG64(p.SEED))
    data = np.asarray([r["book"] for r in rows])
    return np.column_stack(
        [
            rng.choice(i, (10000, len(i)))
            for label in dict.fromkeys(data)
            if len(i := np.flatnonzero(data == label))
        ]
    )


def contrast(rows, event, draws):
    def hit(r, k):
        if event == "rank":
            return int(r["methods"][k]["rank"] == 1)
        return int(r["reading"][k][event])

    modes = (
        list(p.METHODS)
        if event == "rank"
        else [k for k in p.METHODS if k in rows[0]["reading"]]
    )
    edges = [("chain", k) for k in modes if k != "chain"]
    for k in ("picture", "typed"):
        f = "joint_" + k
        if f in modes:
            edges.extend([(f, k), (f, "chain")])
    report = {}
    for a, b0 in edges:
        d = np.array([hit(r, a) - hit(r, b0) for r in rows], np.int8)
        report[a + "-" + b0] = dict(
            delta=float(d.mean()),
            lo_hi=np.percentile(d[draws].mean(1), [2.5, 97.5]).tolist(),
            gains=int((d == 1).sum()),
            losses=int((d == -1).sum()),
        )
    return report


def measure(rows, with_groups=True):
    out = counts(rows)
    draws = bootstrap(rows)
    out["rank"] = contrast(rows, "rank", draws)
    if len(out["reading"]) > 1:
        for event in ("answer", "joint"):
            out[event] = contrast(rows, event, draws)
    if with_groups:
        books = list(dict.fromkeys(r["book"] for r in rows))
        out["by_book"] = {
            name: counts([r for r in rows if r["book"] == name]) for name in books
        }
        out["by_language"] = {
            lang: counts(same)
            for lang, allow in [("en", ed.ENGLISH), ("zh", ed.CHINESE)]
            if (same := [r for r in rows if r["book"] in allow])
        }
    return out


def decision(report):
    headings = report["within"]["headers"]
    questions = report["within"]["questions"]

    def better(a, key):
        return all(a[key]["chain-" + b0]["lo_hi"][0] > 0 for b0 in ("full", "bigram"))

    def stronger(data, key, route):
        return all(
            data[key]["joint_" + route + "-" + m]["lo_hi"][0] > 0
            for m in (route, "chain")
        )

    def majority(subset):
        return subset["joint"] * 2 > subset["n"]

    entry = better(headings, "rank")
    qa = better(questions, "joint")
    photo = float(report["web"]["rank"]["chain-full"]["lo_hi"][0]) > -0.01
    return dict(
        entry=entry,
        reading=qa,
        general=entry and qa,
        recommend_headings=entry
        and all(
            2 * x["methods"]["chain"]["top1"] > x["n"]
            for x in headings["by_book"].values()
        ),
        recommend_reading=qa
        and all(
            majority(x["reading"]["chain"]) for x in questions["by_language"].values()
        ),
        photograph_retention=photo,
        replace_photographs=entry and qa and photo,
        fused={
            k: dict(
                rank=stronger(headings, "rank", k),
                joint=stronger(questions, "joint", k),
            )
            for k in ("picture", "typed")
        },
    )


GROUPS = {
    "old_questions": (0, 72),
    "old_headers": (72, 456),
    "questions": (456, 528),
    "headers": (528, 816),
}


def main(pin):
    t, bind = p.begin(
        STAGE,
        *write.SHARED,
        *write.COMPANION,
        p.path("write"),
        p.R / "score.py",
        p.R / "roster.py",
        b.path("seal"),
        b.R / "book_result.py",
        b.R / "questions.py",
        v.R / "study.py",
    )
    release = p.read("write", pin)
    frozen, out, audit = replay(release)
    sources, web = coordinates(frozen)
    arrays = p.arrays(frozen, rank.DATA)
    rows = []
    report = {}
    for scope in rank.SCOPE:
        refs = web if scope == "web" else sources
        assert len(refs) == len(arrays[scope])
        local = [
            record(
                i,
                scope,
                r,
                frozen["starts"],
                arrays[scope][i],
                out if scope != "web" else None,
            )
            for i, r in enumerate(refs)
        ]
        if scope == "web":
            report[scope] = measure(local, False)
        else:
            report[scope] = {k: measure(local[j:n]) for k, (j, n) in GROUPS.items()}
        rows.extend(local)
    files = {FILE: c.rows(p.W / FILE, rows)}
    assert p.rows(dict(files=files), FILE) == rows
    outcome = decision(report)
    print(outcome, flush=True)
    p.publish(
        STAGE,
        t,
        bind,
        files=files,
        write=pin,
        verification=audit,
        decision=outcome,
        summary=report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
