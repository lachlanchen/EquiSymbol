"""Check article-level evidence without using paragraphs as independent replications."""

from __future__ import annotations

from time import perf_counter
import sys
import numpy as np
from research import (
    grade_stream_horizon as previous,
    check_stream_anchors as audit,
    check_stream_question_innovation as earlier,
)
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, read, write


run = audit.run
RESULT = run.PUBLIC / "result.json"
PRIVATE = run.PRIVATE / "judgments.gz"
PRIMARY = "ordered"
SEED = 854127
DRAWS = 10000


def assess(rows, labels):
    if len(rows) % 2:
        raise ValueError("Missing matched view")
    for ref, normal, erased in zip(labels, rows[::2], rows[1::2], strict=True):
        collection, lang, idx, article, q, p, sites = ref
        assert sites
        places = {(a, b) for a, b, _ in sites}
        pictures = {key for a, b, key in sites}
        out = dict(
            collection=collection,
            lang=lang,
            index=idx,
            article=article,
            long=sum(normal["sizes"]) > 960,
            legal=min(b - a for a, b in places) <= 96,
        )
        for condition, row in zip(run.data.CONDITIONS, (normal, erased), strict=True):
            assert (
                row["collection"],
                row["lang"],
                row["index"],
                row["question"],
                row["page"],
                row["condition"],
            ) == (collection, lang, idx, q, p, condition)
            assert row["sizes"] == normal["sizes"] and tuple(row["arms"]) == run.ALL
            arms = {}
            for arm, res in row["arms"].items():
                lo, hi = res["left"], res["right"]
                ok = (lo, hi) in places
                hit = res["picture"] in pictures
                assert not ok or hit
                arms[arm] = dict(
                    exact=ok,
                    pixels=hit,
                    starts=any(a == lo for a, b in places),
                    ends=any(b == hi for a, b in places),
                    width=hi - lo,
                    covers=any(lo <= a < b <= hi for a, b in places),
                )
            out[condition] = arms
        yield out


def summarize(items, draws=DRAWS):
    names = run.ALL + ("erased",)
    positions = {k: i for i, k in enumerate(dict.fromkeys(x["article"] for x in items))}
    n = len(positions)
    mat = np.zeros((n, len(names)), dtype=np.float64)
    denom = np.zeros(n)
    wins = np.zeros((len(items), len(names)), dtype=bool)
    for i, item in enumerate(items):
        row = positions[item["article"]]
        vals = [item["intact"][name]["exact"] for name in run.ALL] + [item["erased"][PRIMARY]["exact"]]
        wins[i] = vals
        mat[row] += wins[i]
        denom[row] += 1
    mat /= denom[:, None]
    rng = np.random.default_rng(SEED)
    contrasts = {}
    # Store only the small difference matrix and an index block.
    delta = mat[:, 0:1] - mat[:, 1:]
    values = np.concatenate(
        [delta[rng.integers(n, size=(min(128, draws - j), n))].mean(1) for j in range(0, draws, 128)]
    )
    for i, name in enumerate(names[1:], start=1):
        contrasts[name] = dict(
            gained=int((wins[:, 0] & ~wins[:, i]).sum()),
            lost=int((~wins[:, 0] & wins[:, i]).sum()),
            difference=float(delta[:, i - 1].mean()),
            interval=np.quantile(values[:, i - 1], [0.025, 0.975]).tolist(),
        )
    counts = {}
    for condition in run.data.CONDITIONS:
        counts[condition] = {}
        for arm in run.ALL:
            selected = [item[condition][arm] for item in items]
            counts[condition][arm] = {k: sum(z[k] for z in selected) for k in selected[0]}
    return dict(
        questions=len(items),
        articles=n,
        long=sum(v["long"] for v in items),
        reachable=sum(v["legal"] for v in items),
        counts=counts,
        by_article=dict(zip(names, mat.mean(0).tolist())),
        comparisons=contrasts,
    )


def combine(pin, proof, new, closed):
    """Acquire the old controls only after every new answer has been verified."""
    signed, old = earlier.run.sealed(pin)
    if not proof or sha(earlier.CHECK) != proof:
        raise ValueError("Missing earlier audit")
    v = read(earlier.CHECK)
    assert v["freeze"] == pin and v["checked"] == signed["scores"] and v["answers"] == signed["answers"]
    assert v["source"] == sha(earlier.__file__) and v["geometry"] == sha(earlier.geometry.__file__)
    assert all(signed["bindings"][t] == closed["bindings"][t] for t in ("xquad", "mlqa", "base"))
    more = signed["bindings"]["pins"]["more"]
    primary = read(run.train.paths("ordered")[0])
    matched = read(run.train.prev.paths("more")[0])
    assert all(matched[t] == primary[t] for t in ("steps", "initial", "ancestor"))
    assert sha(run.train.prev.paths("more")[0]) == more
    assert len(old) == len(new)
    out = []
    for row, base in zip(new, old, strict=True):
        assert {k: v for k, v in row.items() if k != "arms"} == {
            k: v for k, v in base.items() if k != "arms"
        }
        assert tuple(row["arms"]) == run.ARMS and tuple(base["arms"]) == earlier.run.ARMS
        out.append({**row, "arms": row["arms"] | {k: base["arms"][k] for k in ("more", "pages")}})
    return out, more


def main(pin, checked, prior, prior_audit):
    if (
        not __debug__
        or RESULT.exists()
        or PRIVATE.exists()
        or not checked
        or sha(audit.CHECK) != checked
    ):
        raise ValueError("Require signed verification and unopened destination")
    started = perf_counter()
    cg = cpu()
    closed, rows = run.sealed(pin)
    proof = read(audit.CHECK)
    assert (
        proof["freeze"] == pin
        and proof["checked"] == closed["scores"]
        and proof["answers"] == closed["answers"]
    )
    assert proof["source"] == sha(audit.__file__) and proof["geometry"] == sha(audit.geometry.__file__)
    assert proof["independent"] == sha(earlier.__file__)
    joined, control = combine(prior, prior_audit, rows, closed)
    assessments = list(assess(joined, previous.references()))
    result = {}
    for corpus in ("xquad", "mlqa"):
        panel = {}
        for lang in ("en", "zh"):
            items = [r for r in assessments if r["collection"] == corpus and r["lang"] == lang]
            stats = summarize(items)
            assert len(items) == closed["languages"][corpus + "-" + lang]
            assert stats["articles"] == (48 if corpus == "xquad" else len(items))
            panel[lang] = stats
        result[corpus] = panel

    def lower(lang, contrast):
        return result["mlqa"][lang]["comparisons"][contrast]["interval"][0]

    improves = all(lower(language, "more") > 0 for language in ("en", "zh"))
    retains = all(lower(language, "pages") > -0.03 for language in ("en", "zh"))
    record = dict(
        freeze=pin,
        verified=checked,
        seed=SEED,
        draws=DRAWS,
        script=sha(__file__),
        census=sha(previous.__file__),
        ledger=save_rows(PRIVATE, assessments),
        panels=result,
        prior=prior,
        prior_audit=prior_audit,
        more=control,
        matched_views=len(joined),
        improvement=improves,
        ordering=improves and all(lower(lang, "unrestricted") > 0 for lang in ("en", "zh")),
        retention=retains,
        qualified=improves and retains,
        cost=receipt(cg, started),
    )
    write(RESULT, record)
    print(sha(RESULT), improves, retains)
    for corpus, panel in result.items():
        for lang, study in panel.items():
            print(
                corpus,
                lang,
                study["questions"],
                [v["exact"] for v in study["counts"]["intact"].values()],
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
