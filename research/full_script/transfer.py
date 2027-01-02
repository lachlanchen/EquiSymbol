"""Verify the new action stream against every stored cut, then score its card."""

from collections import defaultdict
from zipfile import ZipFile
import sys
import numpy as np

from equisymbol.paired_stream import PairedStrip
from equisymbol.full_script import alphabet
from equisymbol.column_reading import scan
from research.answer_runs import course
from research.column_reading import emit, observe, grade, project, study as columns
from . import study as s, directory
from .study import c

DETAIL = "card-scores.jsonl.gz"


def difference(rows, keys, field):
    families = defaultdict(list)
    for v in rows:
        if v["index"] in keys:
            families[v["family"]].append(v[field] - v["prior"][field])
    d = np.asarray([families[k] for k in sorted(families)])
    assert d.shape[1] == len(keys) * 2
    m = d.mean(1)
    rng = np.random.default_rng(grade.SEED)
    x = rng.choice(m, size=(10000, len(m)), replace=True).mean(1)
    return dict(
        gain=int((d > 0).sum()),
        loss=int((d < 0).sum()),
        mean=float(m.mean()),
        ci=np.quantile(x, [0.025, 0.975]).tolist(),
    )


def summarize(all_rows):
    summary = {}
    for mode in observe.modes():
        on = [v for v in all_rows if v["mode"] == mode]
        table = {}
        for lang in ("en", "tc", "all"):
            items = [v for v in on if lang == "all" or v["lang"] == lang]
            by = {}
            for i, field in enumerate(grade.FIELDS):
                chosen = [v for v in items if v["index"] == i]
                by[field] = dict(
                    count=len(chosen),
                    changed=sum(v["extended"] for v in chosen),
                    **{
                        k: [
                            sum(v["prior"][k] for v in chosen),
                            sum(v[k] for v in chosen),
                        ]
                        for k in ("exact", "located", "refused", "conveyed")
                    },
                )
            tbl = [v for v in items if v["index"] < 4]
            table[lang] = dict(
                by=by,
                rows=len(tbl),
                **{
                    k: [sum(v["prior"][k] for v in tbl), sum(v[k] for v in tbl)]
                    for k in ("exact", "located", "conveyed")
                },
            )
        summary[mode] = dict(
            arms=table,
            intervals={
                k: difference(on, [4] if k == "refused" else list(range(4)), k)
                for k in ("exact", "located", "refused")
            },
        )
    return summary


def main(pin):
    t, b = s.begin(
        "directory_score",
        *directory.CODE,
        s.R / "transfer.py",
        columns.R / "grade.py",
        c.check(s.path("directory"), pin),
    )
    transfer = s.read("directory", pin)
    rec, obs = directory.sources(transfer["earlier"])
    base = columns.read("score", columns.read("audit", transfer["earlier"])["score"])
    expected = columns.read("projection", obs["projection"])
    earlier = {
        (v["id"], v["mode"], v["index"]): v
        for v in columns.rows(base, grade.DETAIL)
        if v["reader"] == "page"
    }
    views = {v["id"]: v for v in columns.rows(obs, observe.RECORDS)}
    updated = {v["index"]: v for v in s.rows(transfer, directory.STREAM)}
    assert (
        len(earlier) == rec["total"] // 2
        and len(updated) == transfer["counts"]["processed"]
    )
    small = course.tapes()
    wide = alphabet.expand(small)
    ungraded = []
    accessed = set()
    changed = 0
    with ZipFile(columns.file(obs, observe.PHOTOS)) as src, ZipFile(
        s.file(transfer, directory.STORE)
    ) as new, ZipFile(columns.file(rec, emit.PIXELS)) as previous:
        tally = {}

        def opened(k):
            if k not in tally:
                data = emit.action(src, k)
                tally[k] = (
                    PairedStrip.loads(data),
                    sum(j >= len(small.ink.names) for j in wide.observed(data)),
                )
            return tally[k]

        for i, r in enumerate(columns.rows(rec, emit.OUTPUTS)):
            if r["reader"] != "page":
                continue
            ext = i in updated
            if r["page"]:
                page, cnt = opened(r["page"])
                assert ext == bool(cnt or opened(r["q"])[1])
            else:
                assert not ext
            if ext:
                m = updated[i]
                assert (
                    all(m[k] == r[k] for k in ("id", "mode", "page", "q"))
                    and m["query"] == r["index"]
                )
                a = m["after"]
                changed += 1
            else:
                a = r["reply"]
            positions = []
            site = views[r["id"]]["views"][r["mode"]]
            if "trace" in a:
                tr = a["trace"]
                assert (r["page"], r["q"], rec["parameters"]) == (
                    tr["input_sha256"],
                    tr["question_sha256"],
                    tr["parameters"],
                )
                assert (a["status"], a["stop"], a["packet"], a["citation"]) == (
                    tr["status"],
                    tr["writing"]["stop"],
                    tr["reply_sha256"],
                    tr["citation_sha256"],
                )
                assert a["text"] == "".join(
                    x["written"] for x in tr["writing"]["steps"]
                )
                if a["packet"]:
                    store = new if ext else previous
                    left, right = a["bounds"]
                    citation = grade.restore(store, a["citation"])
                    reply = grade.restore(store, a["packet"])
                    assert citation == page.select(left, right)
                    assert (
                        reply.original == reply.reading == citation.reading
                        and a["text"] == site["text"][left:right]
                    )
                    if ext:
                        accessed.update([a["packet"], a["citation"]])
                    if site["cuts"]:
                        positions = [
                            z
                            for z, ch in zip(
                                scan.centers(site["cuts"][left:right]),
                                a["text"],
                                strict=True,
                            )
                            if not ch.isspace()
                        ]
                else:
                    assert (
                        a["status"] == "declined"
                        and not a["text"]
                        and a["stop"] == "eos"
                    )
            else:
                assert a["status"] in ("missing", "error")
            ungraded.append((r, a, positions, site, ext))
        assert changed == len(updated) and {k + ".eqr" for k in accessed} == set(
            new.namelist()
        )
    truth = list(columns.rows(expected, project.KEYS))
    mapping = {f["id"]: (f, truth[(i + 2) % len(truth)]) for i, f in enumerate(truth)}
    results = []
    for r, a, coords, site, ext in ungraded:
        key = (r["id"], r["mode"], r["index"])
        before = earlier[key]
        h = {
            k: before[k]
            for k in ("id", "reader", "mode", "index", "field", "lang", "family")
        }
        w = grade.score_one(
            dict(**h, status=a["status"]), a, site, coords, *mapping[r["id"]]
        )
        if not ext:
            assert w == before
        results.append(dict(**w, extended=ext, prior=before))
    assert len(results) == len(earlier)
    summary = summarize(results)
    files = {DETAIL: c.rows(s.W / DETAIL, results)}
    print(
        {
            k: (v["arms"]["all"]["exact"], v["arms"]["all"]["located"])
            for k, v in summary.items()
        },
        flush=True,
    )
    s.finish(
        "directory_score",
        t,
        b,
        directory=pin,
        files=files,
        summary=summary,
        issued=changed,
        rows=len(results),
        packets=len(accessed),
        seed=grade.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
