"""Verify complete answers before scoring then distinguish mark pairs, flags and reading."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from time import perf_counter
import sys
from zipfile import ZipFile

import numpy as np

from radial.stream_thumbnail import Thumbnail
from radial.stream_shaping import Shaper
from research import emit_stream_link as job, grade_stream_glance as grade
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

data = job.data
STORE = data.PUBLIC / "scores.jsonl.gz"
OUT = data.PUBLIC / "result.json"
SEED = 602165
DRAWS = 10_000
BOUND = (
    "research/grade_stream_link.py",
    "research/formal/StreamLink.lean",
    "evidence/stream-v1/theory/link.json",
    *grade.BOUND,
)
PAIRS = (
    ("learned", "exact"),
    ("learned", "shuffled"),
    ("learned", "cosine"),
    ("learned", "common"),
    ("learned", "whole"),
    ("common", "exact"),
    ("whole-learned", "whole"),
    ("cosine", "exact"),
    ("exact", "whole"),
)


def independent(ids, n):
    """Exhaustive diagonal comparison with both projections."""
    left = ids[:n]
    right = ids[n:]
    table = left[:, None] == right[None, :]
    out = np.zeros((len(ids), 10), "u1")
    for i, k in enumerate((1, 2, 4, 8, 16)):
        if min(table.shape) < k:
            break
        m, p = table.shape[0] - k + 1, table.shape[1] - k + 1
        match = np.ones((m, p), bool)
        for j in range(k):
            match &= table[j : j + m, j : j + p]
        for col in (0, k - 1):
            h = 2 * i + (1 if col else 0)
            out[col : col + m, h] = match.any(1)
            out[n + col : n + col + p, h] = match.any(0)
        if k == 1:
            out[:, 1] = out[:, 0]
    return table, out


def identifiers(tokens):
    table = {}
    return np.asarray([table.setdefault(x, len(table)) for x in tokens], np.int32)


def relations(q, p, original, relation):
    stamps = [c.digest for c in (*q.cells, *p.cells)]
    plain = identifiers(stamps)
    old = identifiers([c.digest for c in (*q.cells, *original.cells)])
    n = len(q)
    aliases = {"exact": plain, "common": old}
    for key in ("learned", "shuffled", "cosine"):
        links = relation["links"][key]
        names = dict(links)
        assert len(names) == len(links) == len(set(names.values()))
        query, context = set(plain[:n]), set(plain[n:])
        assert set(names) <= query - context and set(names.values()) <= context - query
        alias = plain.copy()
        for a, b in links:
            alias[plain == a] = b
        aliases[key] = alias
    flags = {k: independent(v, n) for k, v in aliases.items()}
    assert set(flags) == set(job.MODES) == set(relation["codes"])
    for k, (_, derived) in flags.items():
        assert sha256(derived.tobytes()).hexdigest() == relation["codes"][k]
    return flags


def verify(rows, info):
    count = Counter()
    seen = set()
    max_error = 0.0
    ties = 0
    cells = 0
    sensor = Thumbnail(compiled=False)
    link = job.metric.Link.load(info["bindings"]["matcher"])
    table = {}
    with ExitStack() as stack:
        z = stack.enter_context(ZipFile(job.NEW / "answers.zip"))
        files = {k: stack.enter_context((job.NEW / (k + ".logits")).open("rb")) for k in job.ARMS}
        for (case, q, p, original), row in zip(data.inputs(job.training.SOURCE), rows, strict=True):
            assert row == case | dict(
                arms=row["arms"], scores=row["scores"], sizes=[len(q), len(p)], relation=row["relation"]
            )
            ids = job.local(q, p)
            unique = {g.digest: g for g in (*q.cells, *p.cells)}
            for k, g in unique.items():
                if k not in table:
                    table[k] = sensor([g])[0]
            assert len(unique) == ids.max() + 1
            pix = (np.asarray([table[k] for k in unique], dtype="f") / 255).astype("f2").astype("f")
            _, audit = job.masks(pix, ids, len(q), job.local(q, original), link)
            assert audit == row["relation"]
            relations(q, p, original, audit)
            assert set(row["scores"]) == set(row["arms"]) == set(job.ARMS)
            for arm, out in row["arms"].items():
                assert out["arm"] == arm
                n, k, error = grade.check(z, p, out, files, row)
                count["legal"] += n
                count[arm] += 1
                cells += out["length"]
                ties += int(k > 1)
                seen.add(out["rgba"])
                max_error = max(error, max_error)
        assert len(seen) == len(z.namelist()) == info["unique"] and set(z.namelist()) == seen
        assert all(f.read(1) == b"" for f in files.values())
    assert dict(count) == info["counts"]
    return dict(
        counts=count,
        ties=ties,
        max_error=max_error,
        stored_rgba=len(seen),
        cells=cells,
        all_answers=len(rows) * len(job.ARMS),
        unique_thumbs=len(table),
    )


def cells(ideal, observed):
    return [int((ideal & observed).sum()), int((observed > ideal).sum()), int((ideal > observed).sum())]


def confusion(flags, letters):
    left, fields = flags
    text, target = letters
    return np.asarray([*cells(text, left), *cells(target, fields)]).tolist()


def multi(ids, n, ideal, found):
    # Count visible question types with two different corresponding passage
    # types absent from the exact table in this very request.
    misses = ideal & ~found
    needed = {}
    for i, j in np.argwhere(misses):
        needed.setdefault(int(ids[i]), set()).add(int(ids[n + j]))
    return dict(
        multiple=sum(len(v) > 1 for v in needed.values()), extra=sum(len(v) - 1 for v in needed.values())
    )


def assess(rows):
    prior = data.roster
    if (
        sha(data.CLUSTERS) != read(data.SCHEDULE)["clusters"]
        or sha(prior.RESPONSE) != read(prior.REPORT)["references"]
        or sha(prior.REPORT) != data.RESERVED
    ):
        raise ValueError("Held labels differ from source commitment")
    keys = read(prior.RESPONSE)
    spelling = read(data.CLUSTERS)
    painter = Shaper()
    for (case, q, p, original), row in zip(data.inputs(job.training.SOURCE), rows, strict=True):
        v = keys[case["index"]]
        s = spelling[case["id"]]
        assert v["index"] == case["index"] and v["panel"] == "reserve" and v["group"] == case["group"]
        assert v["text"] == "".join(s["source"]) and s["offsets"] == v["offsets"]
        q0 = painter("".join(s["question"]))
        page = painter(v["text"])
        assert q0.cells == q and page.cells == original
        assert data.labels(page) == s["source"] and data.labels(q0) == s["question"]
        assert q.fingerprint == v["q_pixels"] and original.fingerprint == v["p_pixels"]
        spans = set()
        allowed = set()
        for a, terms in v["answers"].items():
            assert grade.scripts.data.occurrences(page, a) == terms
            spans.update(map(tuple, terms))
        assert spans
        for a, b in spans:
            allowed.add(p.take(range(a, b)).fingerprint)
        flags = relations(q, p, original, row["relation"])
        truth = independent(identifiers(s["question"] + s["source"]), len(q))
        pins = flags["common"]
        exact = flags["exact"]
        more = multi(job.local(q, p), len(q), truth[0], exact[0])
        stress = set(s["variants"]) if row["view"] == "forms" else set()
        altered = {i for i, (x, y) in enumerate(zip(original.cells, p.cells, strict=True)) if x != y}
        hits = [bool(stress.intersection(range(i, j))) for i, j in spans]
        display = [bool(altered.intersection(range(i, j))) for i, j in spans]
        outcomes = {}
        for k, out in row["arms"].items():
            i, j = out["left"], out["right"]
            yes = (i, j) in spans
            assert p.take(range(i, j)).fingerprint == out["sha256"]
            assert (page.recover(i, original.take(range(i, j))) in v["answers"]) == yes
            assert not yes or out["sha256"] in allowed
            outcomes[k] = dict(
                exact=yes,
                collision=not yes and out["sha256"] in allowed,
                altered=yes and bool(altered.intersection(range(i, j))),
                changed_form=yes and bool(stress.intersection(range(i, j))),
                left=i,
                right=j,
                digest=out["sha256"],
            )
        yield dict(
            **case,
            answers=outcomes,
            printed_all=all(display),
            forms_any=any(hits),
            forms_all=all(hits),
            variants=len(stress),
            added={k: len(m) for k, m in row["relation"]["links"].items()},
            source={k: confusion(f, pins) for k, f in flags.items()},
            letters={k: confusion(f, truth) for k, f in flags.items()},
            identical_runs={k: bool(np.array_equal(f[1], pins[1])) for k, f in flags.items()},
            **more,
        )


def triples(t):
    hit, excess, miss = map(int, t)
    return dict(
        correct=hit,
        excess=excess,
        missing=miss,
        f1=(2 * hit) / (2 * hit + excess + miss) if hit + excess + miss else None,
    )


def summary(rows):
    n = len(rows)
    assert n and len({r["group"] for r in rows}) == n
    choices = {k: np.asarray([int(r["answers"][k]["exact"]) for r in rows], np.int8) for k in job.ARMS}
    scores = {
        k: dict(
            exact=int(v.sum()),
            collisions=sum(r["answers"][k]["collision"] for r in rows),
            changed_print=sum(r["answers"][k]["altered"] for r in rows),
            changed_form=sum(r["answers"][k]["changed_form"] for r in rows),
        )
        for k, v in choices.items()
    }
    comparisons = {}
    rng = np.random.Generator(np.random.PCG64(SEED))
    draw = rng.integers(0, n, (DRAWS, n))
    for a, b in PAIRS:
        d = choices[a] - choices[b]
        low, high = np.quantile(d[draw].mean(1), [0.025, 0.975])
        comparisons[a + "_over_" + b] = dict(
            gains=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            difference=float(d.mean()),
            interval=[float(low), float(high)],
        )
    measures = {}
    for k in job.MODES:
        agg = {}
        for tag in ("source", "letters"):
            v = np.sum([r[tag][k] for r in rows], axis=0)
            agg[tag] = dict(edges=triples(v[:3]), flags=triples(v[3:]))
        measures[k] = dict(
            **agg,
            identical_runs=sum(r["identical_runs"][k] for r in rows),
            additions=sum(r["added"].get(k, 0) for r in rows),
        )
    return dict(
        n=n,
        scores=scores,
        comparisons=comparisons,
        marks=measures,
        any_changed_form=sum(r["forms_any"] for r in rows),
        all_changed_form=sum(r["forms_all"] for r in rows),
        all_changed_print=sum(r["printed_all"] for r in rows),
        multiple_types=sum(r["multiple"] for r in rows),
        affected=sum(r["multiple"] > 0 for r in rows),
        additional_links_needed=sum(r["extra"] for r in rows),
    )


def analyze(rows):
    result = {}
    for lang in data.roster.LANG:
        for v in data.views(lang):
            block = [r for r in rows if r["language"] == lang and r["view"] == v]
            result[lang + "_" + v] = summary(block)
            if v == "forms":
                extra = [r for r in block if r["forms_all"]]
                if extra:
                    result["zh_forms_required"] = summary(extra)

    def lower(tag, name):
        return result[tag]["comparisons"]["learned_over_" + name]["interval"][0]

    retain = {language: lower(language + "_same", "exact") > -0.03 for language in data.roster.LANG}
    change = {
        language: all(lower(language + "_across", k) > 0 for k in ("exact", "shuffled"))
        for language in data.roster.LANG
    }
    form = all(lower("zh_forms", k) > 0 for k in ("exact", "shuffled"))
    main = all(retain.values()) and all(change.values())
    return dict(
        groups=result,
        draws=DRAWS,
        seed=SEED,
        decision=dict(
            retain=retain,
            different_print=change,
            change_form=form,
            primary=main,
            primary_and_forms=main and form,
        ),
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    if OUT.exists() or STORE.exists():
        raise ValueError("Preserve the earlier assessment")
    rows, seal = job.authenticated(pin)
    check = verify(rows, seal)
    print("before label access", check, flush=True)
    scored = list(assess(rows))
    assert len(scored) == len(rows) and sha(job.FREEZE) == pin
    stats = analyze(scored)
    cost = receipt(cg, t)
    assert cost["seconds"] < 5400 and cost["swap_bytes"] == 0
    write(
        OUT,
        dict(
            freeze=pin,
            verified=check,
            ledger=save_rows(STORE, scored),
            source={str(k): sha(k) for k in BOUND},
            statistics=stats,
            cost=cost,
        ),
    )
    print(sha(OUT), stats["decision"], cost, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
