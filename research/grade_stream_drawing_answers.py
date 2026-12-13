"""Audit each drawing, action and article after joint closure with family-level inference."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from functools import lru_cache
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import numpy as np

from radial.stream_folio import Folio
from radial.stream_drawing_book import fingerprint
from radial.stream_dialogue_binding import display
from research import grade_stream_dialogue as prior
from research import audit_stream_dialogue as replay
from research import stream_drawing_questions as data
from research import identify_stream_drawing as identify
from research import stream_drawing_articles as packets
from research import emit_stream_drawing_answers as run
from research.stream_history_pairs import h
from research.stream_legend import sha, write, read
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt

OUT = data.OUT / "result.json"
CACHE = data.LOCAL / "score"
METRICS = (
    "entry",
    "name",
    "tone",
    "language",
    "two",
    "pictures",
    "main",
    "construction",
    "full_statement",
    "ended",
)
VOID = dict(
    images=[], addresses=[], raw=None, pixels=None, projection=None, stop="no_page", valid=False, cells=0
)


def reconstruct(jobs, replies, joint, other, work):
    index, cells = run.dictionary(joint, jobs)
    rows = []
    out = {}
    for mode in run.ARMS:
        alphabet = joint if mode == "native" else other
        prompts = run.opt.requests(jobs, range(len(jobs)), index, mode)
        for i, (resp, p, job) in enumerate(zip(replies[mode], prompts, jobs, strict=True)):
            assert resp["id"] == i and resp["prompt"] == run.opt.compare.fingerprint(alphabet.code, p)
            pictures = [cells[index[k]] for k in job["bank"]]
            rec = prior.material(mode, resp, Folio(tuple(pictures)), joint, other)
            check = replay.reconstruct(resp, mode, alphabet, pictures)
            assert all(list(rec[k]) == v if k == "addresses" else rec[k] == v for k, v in check.items())
            out[mode, i] = rec
            rows.append(dict(arm=mode, id=i, **rec))
    return out, save_rows(work / "physical.jsonl.gz", rows)


def interpret(jobs, logical, answers, images, states, native, other):
    assert sha(data.KEY) == read(data.REPORT)["references"]
    refs = read(data.KEY)
    assert data.donors(refs) == [v["donor"] for v in images]
    facts = replay.catalog(refs)
    checks = Counter()
    seen = set()
    grades = []
    stages = []
    with data.written.reader() as shelf:

        @lru_cache(maxsize=96)
        def shown(key):
            doc = shelf.lookup(key)
            p = display(native, shelf, doc)
            wire, surface = packets.pages.round_trip(native, p.surface)
            return h(wire), surface, fingerprint(doc)

        @lru_cache(maxsize=160)
        def query(s):
            wire, cells = packets.pages.round_trip(native, native.alphabet.spelling.render(s.encode()))
            assert cells.project() == s
            return h(wire), cells

        for i, (v, row, label, fact, links) in enumerate(
            zip(images, states, refs, facts, logical, strict=True)
        ):
            donor = states[v["donor"]]
            assert label["shape"] == row["earlier"]["binary"]
            assert refs[v["donor"]]["family"] != label["family"]
            given = shelf.lookup(label["head"])
            assert given.group == label["family"] and fingerprint(given) == label["record"]
            tone, origin, _ = data.written.edition.references(given)
            assert (
                origin.field != "hint"
                and origin.quote() == label["statement"]
                and tone.text == label["pronunciation"]
            )
            gallery = data.portfolio(given)
            assert [a.digest for a in data.written.views(shelf, gallery)] == label["images"]
            assert [
                (s, p)
                for s, p in data.ask(
                    i,
                    gallery,
                    data.stage_pair({"sha": label["shape"], "stage": label["stage"]}, gallery),
                )
            ] == [(v["questions"][0], label["order"]), (v["questions"][1], label["order"][::-1])]
            assert label["head"] not in v["questions"][0] + v["questions"][1]
            status = row["original"]["status"]
            stages.append(
                dict(
                    accepted=status == "linked",
                    status=status,
                    earlier=row["earlier"]["first"] == label["record"],
                    **{a: row[a]["first"] == label["record"] for a in identify.VIEWS},
                )
            )
            for condition, source in packets.articles(i, row, donor, label).items():
                chosen = source["lookup"]
                target = dict(key=chosen, record=source["first"])
                for lang, r in enumerate(links[condition]):
                    if r is not None:
                        j = jobs[r]
                        q, text = query(v["questions"][lang])
                        doc, surface, key = shown(chosen)
                        assert doc == j["article"] and key == source["first"] and q == j["packet"]
                        if r not in seen:
                            new = packets.pages.describe(native, other, surface, text)
                            assert all(list(new[k]) == j[k] for k in new)
                            seen.add(r)
                    else:
                        assert chosen is None and condition != "given"
                    for mode in run.ARMS:
                        response = answers[mode, r] if r is not None else VOID
                        details = dict(arm=mode, reverse=bool(lang), layout="intact")
                        observed = prior.score(
                            mode, "intact", details, (label, given, origin), response, target
                        )
                        second = replay.grade(details, response, label, target, fact)
                        if observed != second:
                            raise ValueError("Independent literal score differs")
                        grades.append(
                            dict(
                                index=i,
                                language=lang,
                                mode=mode,
                                case=condition,
                                receipt=r,
                                accepted=status == "linked",
                                stop=response["stop"],
                                scores=observed,
                            )
                        )
                        checks["requests"] += 1
                        checks["copies"] += len(response["images"])
                        checks[response["stop"]] += 1
            if i % 64 == 0:
                print("review", i, len(grades), flush=True)
    assert len(seen) == len(jobs) and len(answers) == len(jobs) * 2
    return refs, grades, stages, checks


def summarise(v):
    report = dict(families=len(v), questions=len(v) * 2)
    for k in METRICS:
        x = v[:, :, METRICS.index(k)]
        report[k] = dict(
            en=int(x[:, 0].sum()), zh=int(x[:, 1].sum()), both=int(x.all(1).sum()), total=int(x.sum())
        )
    return report


def contrast(a, b, draws):
    u = np.array(a, dtype=np.int32)
    v = np.array(b, dtype=np.int32)
    offset = u - v
    return dict(
        n=len(u),
        current=int(u.sum()),
        reference=int(v.sum()),
        gains=int((offset > 0).sum()),
        losses=int((offset < 0).sum()),
        delta=float(offset.mean()),
        interval=np.quantile(offset.mean(1)[draws].mean(1), [0.025, 0.975]).tolist(),
    )


def reports(refs, grades, stages):
    n = len(refs)
    assert n == len(stages) and len(grades) == n * len(run.ARMS) * len(packets.MODES) * 2
    ids = np.arange(n)
    draws = np.random.Generator(np.random.PCG64(845003)).integers(n, size=(10000, n))
    keep = np.array([s["accepted"] for s in stages], bool)
    counts = Counter(s["status"] for s in stages)
    exposure = {}
    for key in ("prior", "partner", "typed", "stratum", "source", "field"):
        for value in sorted({r[key] for r in refs}):
            exposure[f"{key}/{value}"] = np.asarray([r[key] == value for r in refs])
    rows = {}
    for mode in run.ARMS:
        for case in packets.MODES:
            z = [g for g in grades if g["case"] == case and g["mode"] == mode]
            assert [(g["index"], g["language"]) for g in z] == [
                (j, lang) for j in ids for lang in (0, 1)
            ]
            rows[mode, case] = np.array([[g["scores"][k] for k in METRICS] for g in z], bool).reshape(
                n, 2, -1
            )
        rows[mode, "selective"] = rows[mode, "original"] & keep[:, None, None]
    results = {}
    main = METRICS.index("main")
    for mode in run.ARMS:
        groups = {k: v for (arm, k), v in rows.items() if arm == mode}
        x = groups["original"]
        refs_ = {key: summarise(x[mask]) for key, mask in exposure.items()}
        effects = {}
        for condition in ("earlier", "other", "given"):
            y = groups[condition]
            effects[condition] = {
                k: contrast(x[:, :, j], y[:, :, j], draws)
                for j, k in enumerate(METRICS)
                if k in ("main", "entry", "pictures", "full_statement")
            }
        results[mode] = dict(
            counts={k: summarise(v) for k, v in groups.items()},
            changes=effects,
            subsets=refs_,
            accepted=summarise(x[keep]),
            failed_retrieval=int((~x[:, :, 0]).sum()),
            failures_after_retrieval=int((x[:, :, 0] & ~x[:, :, main]).sum()),
        )
    ocular = {}
    for view in ("earlier", *identify.VIEWS):
        z = np.array([state[view] for state in stages])
        ocular[view] = dict(found=int(z.sum()), accepted_correct=int(z[keep].sum()))
    retrieval = rows["native", "original"][:, :, 0]
    assert np.array_equal(retrieval[:, 0], retrieval[:, 1])
    assert int(retrieval[:, 0].sum()) == ocular["original"]["found"]
    optical_correct = int(retrieval[keep, 0].sum())
    native = results["native"]
    natural = int(native["accepted"]["main"]["total"])
    accepted = int(keep.sum())
    criteria = dict(
        sample=n >= 64,
        returned=accepted >= 32,
        precision=accepted > 0 and 10 * optical_correct >= 9 * accepted,
        coverage=5 * accepted >= 2 * n,
        replies=accepted > 0 and 5 * natural >= 8 * accepted,
        image=native["changes"]["other"]["main"]["interval"][0] > 0.0,
    )
    return dict(
        families=n,
        coverage=accepted / n,
        accepted_correct=optical_correct,
        accepted=accepted,
        complete_accepted=(natural / (2 * accepted) if accepted else None),
        status=counts,
        reading=ocular,
        writing=results,
        partner_minus_native={
            key: contrast(rows["small", key][:, :, main], rows["native", key][:, :, main], draws)
            for key in (*packets.MODES, "selective")
        },
        recommend=all(criteria.values()),
        criteria=criteria,
        improves_on_earlier=native["changes"]["earlier"]["main"]["interval"][0] > 0.0,
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert not CACHE.exists() and not OUT.exists()
    meta, logical, jobs, replies = run.completed(pin)
    images, states = identify.open_readings(meta["readings"])
    native, other = run.opt.compare.lexicons()
    with TemporaryDirectory(dir=data.LOCAL) as folder:
        work = Path(folder)
        answers, physical = reconstruct(jobs, replies, native, other, work)
        refs, grades, stages, checks = interpret(jobs, logical, answers, images, states, native, other)
        out = reports(refs, grades, stages)
        votes = save_rows(work / "grades.jsonl.gz", grades)
        work.rename(CACHE)
    assert not receipt(cg, t)["swap_bytes"]
    write(
        OUT,
        dict(
            freeze=pin,
            physical=physical,
            votes=votes,
            checks=checks,
            cost=receipt(cg, t),
            **out,
            bindings=prior.signed()
            | {
                p: sha(p)
                for p in (
                    "research/grade_stream_drawing_answers.py",
                    "research/audit_stream_dialogue.py",
                )
            },
        ),
    )
    print(sha(OUT), checks, out["criteria"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
