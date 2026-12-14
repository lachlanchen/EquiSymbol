"""Count intact quotations and matched changes only after both conditions close."""

from __future__ import annotations
import sys
from time import perf_counter
import numpy as np

from radial.stream_shaping import Shaper
from research import check_stream_horizon as audit
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows

run = audit.run
RESULT = run.PUBLIC / "result.json"
GRADES = run.HERE / "grades.gz"
SCRIPT = "research/grade_stream_horizon.py"
SEED = 170402
REPS = 10000


def references():
    extra = run.mlqa
    assert sha(extra.REPORT) == run.MLQA and sha(extra.RESPONSE) == read(extra.REPORT)["references"]
    shaper = Shaper()
    for label in read(extra.RESPONSE):
        if label["panel"] != "current":
            continue
        p = shaper(label["text"])
        assert list(p.offsets) == label["offsets"] and p.fingerprint == label["p_pixels"]
        sites = []
        for word, chosen in label["answers"].items():
            assert chosen == extra.foreign.occurrences(p, word)
            for i, j in chosen:
                sites.append((i, j, p.cells.take(range(i, j)).fingerprint))
        yield (
            "mlqa",
            label["language"],
            label["index"],
            label["group"],
            label["q_pixels"],
            label["p_pixels"],
            sites,
        )
    info = run.pages.enrolled(run.XQUAD)
    for lang in run.pages.LANGS:
        for ref in audit.other.references(info["sides"][lang], lang, shaper):
            yield "xquad", lang, ref["index"], ref["doc"], ref["query"], ref["small"], ref["all_widths"]


def rows(replies):
    if len(replies) % 2:
        raise ValueError("Missing matched answer")
    for record, shown, blank in zip(references(), replies[::2], replies[1::2], strict=True):
        collection, lang, idx, doc, q, p, sites = record
        assert sites
        places = {(x, y) for x, y, _ in sites}
        pictures = {key for _, _, key in sites}
        row = dict(
            collection=collection,
            lang=lang,
            index=idx,
            article=doc,
            sizes=shown["sizes"],
            legal=min(y - x for x, y in places),
            search=shown["search"],
        )
        for item, condition in zip((shown, blank), run.CONDITIONS, strict=True):
            assert [
                item[k] for k in ("collection", "lang", "index", "question", "page", "condition")
            ] == [collection, lang, idx, q, p, condition]
            assert item["sizes"] == row["sizes"]
            arms = {}
            for name, x in item["answers"].items():
                prediction = x["left"], x["right"]
                exact = prediction in places
                correct = x["picture"] in pictures
                assert not exact or correct
                arms[name] = dict(
                    address=list(prediction),
                    exact=exact,
                    picture=correct,
                    width=prediction[1] - prediction[0],
                    begin=any(a == prediction[0] for a, _ in places),
                    end=any(b == prediction[1] for _, b in places),
                )
            row[condition] = arms
        yield row


def bootstrap(docs, fields, reps):
    unique = {}
    ids = [unique.setdefault(d, len(unique)) for d in docs]
    groups = len(unique)
    matrix = np.zeros((groups, len(fields) + 1), dtype=np.int64)
    np.add.at(matrix, ids, np.array([[1] * len(ids), *fields.values()], dtype=np.int64).T)
    gen = np.random.Generator(np.random.PCG64(SEED))
    # Preserve paired columns, including unequal article sizes. Only the
    # entire group is resampled. The observation weight is per question.
    samples = []
    for i in range(0, reps, 256):
        sampled = gen.integers(groups, size=(min(256, reps - i), groups))
        counts = matrix[sampled].sum(axis=1)
        samples.append(counts[:, 1:] / counts[:, :1])
    lo, hi = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
    return {
        k: dict(
            delta=float(np.mean(values)),
            ci=[float(a), float(b)],
            gains=values.count(1),
            losses=values.count(-1),
        )
        for (k, values), a, b in zip(fields.items(), lo, hi, strict=True)
    }


def fractions(items):
    def pct(values):
        return [float(x) for x in np.quantile(values, [0, 0.5, 0.9, 0.99, 1])]

    n = [r["sizes"][1] for r in items]
    seen = [r["search"]["rows"] for r in items]
    mass = sum(v * (v + 1) // 2 for v in n)
    return dict(
        total_starts=sum(n),
        evaluated_starts=sum(seen),
        start_fraction=sum(seen) / sum(n),
        quantiles=pct(seen),
        legal=mass,
        visited=sum(r["search"]["evaluated"] for r in items),
        padded=sum(r["search"]["processed"] for r in items),
        terminated=sum(int(a < b) for a, b in zip(seen, n)),
        visited_fraction=sum(r["search"]["evaluated"] for r in items) / mass,
        processed_fraction=sum(r["search"]["processed"] for r in items) / mass,
        same_address={
            k: sum(r["intact"][k]["address"] == r["intact"]["conditional"]["address"] for r in items)
            for k in ("four", "greedy", "more")
        },
    )


def summary(items, reps=REPS):
    docs = [r["article"] for r in items]
    tally = {}
    fields = {}
    hits = [int(r["intact"]["conditional"]["exact"]) for r in items]
    for condition in run.CONDITIONS:
        out = {}
        for key in run.KEYS:
            marks = [r[condition][key] for r in items]
            out[key] = {k: sum(m[k] for m in marks) for k in ("exact", "picture", "begin", "end")}
            out[key].update(
                above_96=sum(m["width"] > 96 for m in marks), maximum=max(m["width"] for m in marks)
            )
            if (
                condition == "intact"
                and key != "conditional"
                or condition == "erased"
                and key == "conditional"
            ):
                fields[condition + "_" + key] = [
                    x - int(m["exact"]) for x, m in zip(hits, marks, strict=True)
                ]
        tally[condition] = out
    contrasts = bootstrap(docs, fields, reps)
    qualifies = (
        contrasts["intact_more"]["ci"][0] > -0.03 and contrasts["erased_conditional"]["ci"][0] > 0
    )
    strata = {}
    for label, selector in (
        ("over_960", lambda r: sum(r["sizes"]) > 960),
        ("over_96", lambda r: r["legal"] > 96),
        ("within", lambda r: sum(r["sizes"]) <= 960 and r["legal"] <= 96),
    ):
        chosen = [r for r in items if selector(r)]
        strata[label] = dict(
            n=len(chosen), exact={a: sum(r["intact"][a]["exact"] for r in chosen) for a in run.KEYS}
        )
    return dict(
        n=len(items),
        articles=len(set(docs)),
        tally=tally,
        contrasts=contrasts,
        qualifies=qualifies,
        strata=strata,
        search=fractions(items),
    )


def main(pin, check):
    t = perf_counter()
    cg = cpu()
    if RESULT.exists() or GRADES.exists() or not pin or not check or sha(audit.AUDIT) != check:
        raise ValueError("Require prior independent readback")
    info, replies = run.sealed(pin)
    note = read(audit.AUDIT)
    assert (
        note["freeze"] == pin and note["code"] == sha(audit.CODE) and note["replies"] == info["answers"]
    )
    assert note["decoder"] == sha("research/audit_stream_scroll.py")
    records = list(rows(replies))
    assert len(records) == run.N
    long = []
    totals = {}
    for ds in ("mlqa", "xquad"):
        for lang in run.pages.LANGS:
            part = [r for r in records if r["collection"] == ds and r["lang"] == lang]
            key = ds + "_" + lang
            assert len(part) == (1190 if ds == "xquad" else 374 if lang == "en" else 529)
            result = totals[key] = summary(part)
            assert result["articles"] == (48 if ds == "xquad" else len(part))
            for r in part:
                if r["legal"] <= 96:
                    continue
                assert key == "xquad_en"
                long.append(
                    dict(
                        rank=len(long) + 1,
                        target=r["legal"],
                        predicted=r["intact"]["conditional"]["width"],
                        correct={k: r["intact"][k]["exact"] for k in run.KEYS},
                    )
                )
    assert len(long) == 13 and not any(r["correct"]["more"] for r in long)
    cost = receipt(cg, t)
    assert cost["seconds"] < 7200 and not cost["swap_bytes"]
    result = dict(
        freeze=pin,
        audit=check,
        code=sha(SCRIPT),
        seed=SEED,
        reps=REPS,
        datasets=totals,
        qualified=all(d["qualifies"] for d in totals.values()),
        long=long,
        long_success=any(r["correct"]["conditional"] for r in long),
        cost=cost,
    )
    result["private"] = save_rows(GRADES, records)
    assert list(load_rows(GRADES, result["private"])) == records
    write(RESULT, result)
    print(sha(RESULT), result["qualified"], result["long_success"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
