"""Check the literal address, article, prompt, recovered ink, and both requested directions."""

from __future__ import annotations

from collections import Counter
import math
from radial.stream_codec import END
from radial.stream_partner import STOPS
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import sys
import numpy as np

from radial.stream_dialogue_binding import display, LAYOUTS
from radial.stream_edition import bind_plain, portfolio
from radial.stream_folio import Folio
from radial.stream_local_words import realize
from research import emit_stream_joint_replies as log
from research import grade_stream_dialogue as grade
from research.stream_legend import sha, read, write
from research.stream_history_pairs import h
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

data = log.data
SCRIPT = "research/grade_stream_joint_replies.py"
GRADE = log.OUT / "result.json"
OFFLINE = log.PRIVATE / "scored"
SINGLE = log.OUT / "interactive.json"
ARCHIVE = log.PRIVATE / "replayed"
FIELDS = (
    "title",
    "entry",
    "retrieved",
    "name",
    "tone",
    "valid",
    "ended",
    "pictures",
    "reversed",
    "main",
    "numbered_statement",
    "full_statement",
    "strict",
    "formation",
)
PAIR = ("retrieved", "pictures", "main", "full_statement", "strict", "formation", "all_views")
PRIMARY = "full_statement"
Z = ("en", "zh")


def signing():
    return grade.signed() | {
        k: sha(k)
        for k in (
            SCRIPT,
            "research/grade_stream_dialogue.py",
            "research/grade_stream_illustrated.py",
            "research/grade_stream_history.py",
        )
    }


def one_title(native, query, c, lib):
    prompt = bind_plain(native.alphabet.encode, query["question"], title=True).prompt
    assert prompt == tuple(c["prompt"])
    r = realize(native, Folio(()), c["actions"])
    assert (
        r.stop == c["stop"]
        and r.raw == c["raw"]
        and r.valid_utf8 == c["valid"]
        and r.visual.fingerprint == c["visual"]
    )
    assert c["key"] == (r.raw if r.stop == "eos" and r.valid_utf8 else None)
    page = lib.lookup(c["key"])
    assert (h(page.text()) if page else None) == c["record"]
    return page


def verify_inputs(native, other, qs, choices, records):
    count = Counter()
    with data.art.reader() as original:
        lib = data.Edition(original)
        at = 0
        painted = {}
        for q, c in zip(qs, choices, strict=True):
            p = one_title(native, q, c, lib)
            request = log.writer.lookup.restore(native, data.FOLDER, q["packet"])
            assert request.fingerprint == q["fingerprint"] and request.project() == q["question"]
            if p is None:
                count["miss"] += 1
                continue
            for layout in LAYOUTS:
                r = records[at]
                ix = (c["record"], layout)
                if ix not in painted:
                    shown = display(native, lib, p, layout)
                    raw, visible = data.transport.round_trip(native, shown.surface)
                    assert raw == (log.paths("index")[1] / r["article"]).read_bytes()
                    painted[ix] = visible, h(raw)
                src, address = painted[ix]
                assert r["article"] == address
                coded = data.transport.describe(native, other, src, request)
                assert all(tuple(r[k]) == tuple(coded[k]) for k in coded)
                at += 1
            count["retrieved"] += 1
            count["illustrated"] += int(bool(portfolio(p)))
            if (q["example"] + 1) % 128 == 0:
                print("compared", at, flush=True)
        assert at == len(records)
        count["layouts"] = at
    return dict(count)


def matching(i, s, p):
    assert (
        s["index"] == i and p.head == s["head"] and p.group == s["family"] and h(p.text()) == s["record"]
    )
    tone, origin, _ = data.art.panel.edition.references(p)
    assert tone.text == s["pronunciation"] and origin.quote() == s["statement"]
    assert s["order"] == data.periods(s["head"], portfolio(p))
    return s, p, origin


def labels(qs):
    assert sha(data.KEY) == read(data.REPORT)["key"]
    targets = read(data.KEY)
    assert len(targets) == len({s["family"] for s in targets}) == 128
    out = []
    images = set()
    with data.art.reader() as original:
        lib = data.Edition(original)
        for i, s in enumerate(targets):
            y = matching(i, s, lib.lookup(s["head"]))
            out.append(y)
            pictures = portfolio(y[1])
            for t in data.questions(i, s["head"], pictures, s["order"]):
                q = qs[t["example"]]
                assert t.items() <= q.items()
            cells = data.art.panel.views(lib, pictures)
            assert len(cells) >= 2 and [v.digest for v in cells] == s["images"]
            assert list(map(data.art.panel.plane, cells)) == s["planes"]
            assert not images.intersection(s["images"])
            images.update(s["images"])
    assert len(images) == read(data.REPORT)["n_drawings"]
    return out


def check_answer(arm, label, layout, q, c, answer):
    spec, p, fact = label
    if answer is None:
        assert c["record"] is None
        return {k: False for k in FIELDS}
    flags = grade.score(arm, layout, q, label, answer, c)
    letter = answer["raw"] or ""
    # A stricter supplementary check requires exact, adjacent source
    # wording and both the head and pinyin *outside* the citation.
    end = fact.quote()
    begin = f"[{fact.section}] {fact.text}"
    remainder = letter.replace(end, "").replace(begin, "")
    marked = grade.earlier.fields(spec["pronunciation"])
    strict = bool(
        flags[PRIMARY]
        and remainder != letter
        and p.head in remainder
        and set(marked).intersection(grade.earlier.fields(remainder))
    )
    flags.update(strict=strict, formation=flags[PRIMARY] and fact.field != "hint")
    assert not flags[PRIMARY] or flags["main"] and flags["numbered_statement"]
    return {key: bool(flags[key]) for key in FIELDS}


def physical(arm, indices, raw, pages, native, other):
    bank, cells = indices
    intended = log.writer.requests(pages, list(range(len(pages))), bank, arm)
    channel = native if arm == "native" else other
    visible = {}
    for j, (r, p) in enumerate(zip(raw, intended, strict=True)):
        assert j == r["id"] and len(p.prompt) == r["length"] and not p.target
        assert r["prompt"] == log.writer.compare.fingerprint(channel.code, p)
        limit = min(256, (1024 if arm == "native" else 2048) - len(p.prompt) + 1)
        if limit < 1:
            assert r["stop"] == "capacity"
        else:
            assert 0 < len(r["actions"]) <= limit and (r["stop"] == "eos" or len(r["actions"]) == limit)
        originals = Folio(tuple(cells[k] for k in p.objects))
        visible[j] = grade.material(arm, r, originals, native, other)
        if (j + 1) % 512 == 0:
            print(arm, j + 1, flush=True)
    return visible


def restore(qs, c, pages, results):
    native, other = log.writer.compare.lexicons()
    count = verify_inputs(native, other, qs, c, pages)
    index = log.palette(native, pages)
    physicals = {
        arm: physical(arm, index, answers, pages, native, other) for arm, answers in results.items()
    }
    count["pictures"] = sum(len(a["images"]) for raw in physicals.values() for a in raw.values())
    count["actions"] = sum(len(r["actions"]) for raw in results.values() for r in raw)
    # Only physical records have been used so far.
    targets = labels(qs)
    stats = []
    offsets = {(r["example"], r["layout"]): r["id"] for r in pages}
    for arm, signals in physicals.items():
        for i, (q, choice) in enumerate(zip(qs, c, strict=True)):
            label = targets[q["index"]]
            rows = {}
            for layout in LAYOUTS:
                j = offsets.get((i, layout))
                assert (j is None) == (choice["record"] is None)
                answer = signals[j] if j is not None else None
                rows[layout] = check_answer(arm, label, layout, q, choice, answer)
            stats.append(
                dict(
                    arm=arm,
                    example=i,
                    language=q["language"],
                    reverse=q["reverse"],
                    index=q["index"],
                    field=label[2].field,
                    rows=rows,
                    all_views=all(row[PRIMARY] for row in rows.values()),
                )
            )
    assert len(stats) == 1024
    return count, stats, physicals


def effect(a, b, draws):
    delta = np.array(a, dtype=int) - np.asarray(b, dtype=int)
    low, high = np.percentile(delta[draws].mean(1), [2.5, 97.5])
    return dict(
        gains=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        estimate=float(delta.mean()),
        low=float(low),
        high=float(high),
    )


def summaries(stats):
    checks = {}
    outcomes = {}
    cov = {}
    for arm in log.FITS:
        selected = [v for v in stats if v["arm"] == arm]
        assert len(selected) == 512 and all(
            (r["index"], r["language"], r["reverse"]) == (k // 4, k // 2 % 2, k % 2)
            for k, r in enumerate(selected)
        )
        checks[arm] = {}
        outcomes[arm] = {}
        for z, name in enumerate(Z):
            xs = [v for v in selected if v["language"] == z]
            singles = {
                layout: {field: sum(r["rows"][layout][field] for r in xs) for field in FIELDS}
                for layout in LAYOUTS
            }
            by_pair = {}
            for k in PAIR:
                values = [r["all_views"] if k == "all_views" else r["rows"]["intact"][k] for r in xs]
                by_pair[k] = np.array(values).reshape(128, 2).all(1)
            records = {k: int(a.sum()) for k, a in by_pair.items()}
            checks[arm][name] = by_pair
            outcomes[arm][name] = dict(
                singles=singles,
                paired=records,
                questions=256,
                families=128,
                all_views=sum(v["all_views"] for v in xs),
                designated_fields={
                    t: dict(n=len(y), main=sum(v["rows"]["intact"][PRIMARY] for v in y))
                    for t in sorted({v["field"] for v in xs})
                    if (y := [v for v in xs if v["field"] == t])
                },
            )
        outcomes[arm]["all_four"] = {
            f: int((checks[arm]["en"][f] & checks[arm]["zh"][f]).sum()) for f in PAIR
        }
    draws = np.random.Generator(np.random.PCG64(849212)).integers(128, size=(10000, 128))
    for z in Z:
        cov[z] = {k: effect(checks["small"][z][k], checks["native"][z][k], draws) for k in PAIR}
    return outcomes, cov


def main(freeze):
    start = perf_counter()
    cg = cpu()
    assert not GRADE.exists() and not OFFLINE.exists()
    signed = signing()
    count, stats, pictures = restore(*log.frozen(freeze))
    scores, effects = summaries(stats)
    superior = all(effects[z][PRIMARY]["low"] > 0 for z in Z)
    majority = all(scores["small"][z]["paired"][PRIMARY] >= 64 for z in Z)
    with TemporaryDirectory(dir=log.PRIVATE) as tmp:
        folder = Path(tmp)
        files = dict(
            checks=save_rows(folder / "checks.jsonl.gz", stats),
            pixels=save_rows(
                folder / "pixels.jsonl.gz",
                (
                    dict(arm=arm, id=k, **v)
                    for arm, values in pictures.items()
                    for k, v in values.items()
                ),
            ),
        )
        folder.rename(OFFLINE)
    assert signed == signing()
    write(
        GRADE,
        dict(
            freeze=freeze,
            pins=signed,
            files=files,
            verification=count,
            scores=scores,
            compact_minus_native=effects,
            superior=superior,
            at_least_half=majority,
            cost=receipt(cg, start),
        ),
    )
    print(sha(GRADE), superior, majority, flush=True)


def verify_path(row, early, bank, alphabet, native):
    j = 0
    drawings = {g.digest: i for i, g in enumerate(bank.cells)}
    stops = (END,) if native else tuple(sorted(STOPS))
    recovered = []
    for a, v in zip(row["actions"], row["path"], strict=True):
        next_j = j + v["marks"]
        piece = early.take(range(j, next_j)).strip_labels()
        assert piece.fingerprint == v["visual"]
        assert [b["label"] for b in v["branches"]] == [g.digest for g in piece.cells] + [v["end"]]
        assert all(
            b["label"] == b["best_path"] and not b["edited"] and b["choices"] >= 1 for b in v["branches"]
        )
        assert abs(math.fsum(b["logp"] for b in v["branches"]) - v["logp"]) < 1e-9
        kind = v["end"]
        if kind == "word":
            address = alphabet.alphabet.address(piece)
            assert alphabet.alphabet.action(address).fingerprint == piece.fingerprint
        elif kind == "picture":
            assert len(piece) == 1
            address = alphabet.start + drawings[piece.cells[0].digest]
        else:
            assert not piece and len(recovered) + 1 == len(row["actions"])
            address = stops[("stop", "close").index(kind)]
        assert address == a
        recovered.append(address)
        j = next_j
    assert len(early) == j
    decoded, _ = alphabet.code.pass_through(recovered)
    assert decoded == tuple(row["actions"])


def interactive(mark, baseline, partner):
    t = perf_counter()
    cg = cpu()
    assert sha(GRADE) == mark and not SINGLE.exists() and not ARCHIVE.exists()
    old = read(GRADE)
    assert old["pins"] == signing()
    qs, choices, pages, answers = log.frozen(old["freeze"])
    marks = {
        (r["arm"], r["example"]): r
        for r in load_rows(OFFLINE / "checks.jsonl.gz", old["files"]["checks"])
    }
    native, other = log.writer.compare.lexicons()
    expected = labels(qs)
    indices = {r["example"]: r["id"] for r in pages if r["layout"] == "intact"}
    report = {}
    detail = []
    proofs = dict(native=baseline, small=partner)
    for arm, proof in proofs.items():
        card, folder = log.authenticated("single-" + arm, proof, old["freeze"])
        singles = log.read_rows(folder, card, "serial")
        assert len(singles) == 32
        totals = {z: Counter() for z in Z}
        wall = []
        with data.art.reader() as original:
            lib = data.Edition(original)
            for i, r in enumerate(singles):
                q = qs[i]
                c = r["choice"]
                assert r["id"] == i
                p = one_title(native, q, c, lib)
                wall.append(r["seconds"])
                first = marks[arm, i]["rows"]["intact"]
                y = totals[Z[q["language"]]]
                y["questions"] += 1
                y["batch_pass"] += int(first[PRIMARY])
                y["same_lookup"] += int(choices[i]["actions"] == c["actions"])
                a = None
                if p is not None:
                    real = display(native, lib, p)
                    stored = log.writer.lookup.restore(native, folder, r["document"])
                    assert stored.fingerprint == real.surface.fingerprint
                    coding = data.transport.describe(
                        native,
                        other,
                        stored,
                        log.writer.lookup.restore(native, data.FOLDER, q["packet"]),
                    )
                    assert list(r["prompt"]) == list(coding["direct" if arm == "small" else "native"])
                    assert r["bank"] == list(coding["bank"])
                    bank = Folio(
                        tuple(dict((g.digest, g) for g in stored.cells if g.text is None).values())
                    )
                    a = grade.material(arm, r, bank, native, other)
                    assert (
                        a["packet"] == r["answer"]
                        and a["raw"] == r["raw"]
                        and r["visual"] == a["pixels"]
                    )
                    ink = log.writer.lookup.restore(native, folder, r["answer"])
                    assert ink.fingerprint == a["pixels"]
                    early = log.writer.lookup.restore(native, folder, r["early"])
                    assert len(r["actions"]) == len(r["path"])
                    verify_path(r, early, bank, native if arm == "native" else other, arm == "native")
                    y["path_actions"] += len(r["actions"])
                    y["same_trajectory"] += int(
                        i in indices and r["actions"] == answers[arm][indices[i]]["actions"]
                    )
                flags = check_answer(arm, expected[i // 4], "intact", q, c, a)
                y["pass"] += int(flags[PRIMARY])
                y["losses"] += int(first[PRIMARY] and not flags[PRIMARY])
                y["gains"] += int(not first[PRIMARY] and flags[PRIMARY])
                detail.append(dict(index=i, arm=arm, paired=first, individual=flags))
        report[arm] = dict(
            by_language={z: dict(v) for z, v in totals.items()},
            seconds=sum(wall),
            median=float(np.median(wall)),
            load=card["restore"],
        )
    kept = all(report["small"]["by_language"][z]["losses"] <= 1 for z in Z)
    decision = old["superior"] and old["at_least_half"] and kept
    ARCHIVE.mkdir()
    private = save_rows(ARCHIVE / "checks.jsonl.gz", detail)
    write(
        SINGLE,
        dict(
            grade=mark,
            files=proofs,
            answers=report,
            retained=kept,
            prefer_compact=decision,
            checks=private,
            cost=receipt(cg, t),
        ),
    )
    print(sha(SINGLE), decision, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "interactive":
        interactive(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
