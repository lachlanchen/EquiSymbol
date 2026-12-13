"""Exact physical answers, independent of any proposed character projections."""

from __future__ import annotations

from time import perf_counter
from zipfile import ZipFile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
from rapidfuzz.distance.Levenshtein import distance

from research import emit_stream_image_pointer as trial
from research import grade_stream_visual_selection as old
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

SEED = 125395
N = 10000
EARLIER = "98b79fc57419c7cc3a6f81f14d4a0a54adde1324d1eecad11dd923ab5fdaf1fc"
REVIEW = "632a0ab3f75b50dc9cf62bfa83380eee468e4d6b070c80d71a317e591816e89f"
VERIFIED = "4b36099215a03d832e4b04350d4acd849b76cd17f2f03e68134b43cdcd8ab129"
SCRIPT = "research/grade_stream_image_pointer.py"
LEDGER = trial.OUT / "questions.jsonl.gz"
OUT = trial.OUT / "result.json"
ARMS = ("joint", *trial.ARMS)
PRIMARY = ("native", "partner")


def contracts():
    stamps = {
        old.trial.FREEZE: EARLIER,
        old.OUT: REVIEW,
        old.sources.OUT / "verification.json": VERIFIED,
    }
    assert all(sha(k) == v for k, v in stamps.items())
    assert (
        read(old.OUT)["freeze"] == EARLIER
        and read(old.sources.OUT / "verification.json")["scores"] == REVIEW
    )
    return {str(k): v for k, v in stamps.items()} | {k: sha(k) for k in (SCRIPT, old.SCRIPT)}


def earlier():
    summary = read(old.trial.FREEZE)
    raw = old.trial.ROOT / "readings.jsonl.gz"
    old_rows = list(load_rows(raw, summary["files"][raw.name]))[:3078]
    g = read(old.OUT)
    grades = [r for r in load_rows(old.ARTICLES, g["files"][old.ARTICLES.name]) if r["arm"] == "joint"]
    assert len(grades) == len(old_rows) == 3078
    return [(v, w) for v, w in zip(old_rows, grades, strict=True)]


def authenticate(rows, randomized, joint):
    """All five releases before opening an answer bank."""
    names = set()
    totals = Counter()
    with ZipFile(trial.ROOT / "answers.zip") as archive:
        for i, (source, e) in enumerate(zip(rows, randomized, strict=True)):
            q, p = old.pictures.case(joint, source)
            assert len(q) + len(p) == source["cells"]
            assert [len(q), len(p)] == list(map(len, e["words"]))
            for arm, result in e["arms"].items():
                missing = e["observations"][arm.split("-")[0]]["missing"]
                assert missing == (result is None)
                if missing:
                    totals["missing"] += 1
                    continue
                assert result["arm"] == arm
                key = result["surface"] + ".eqg"
                ans = old.packet(joint, p, result, archive.read(key))
                names.add(key)
                totals["valid"] += 1
                totals["cells"] += len(ans)
                totals["anonymous"] += len(result["anonymous"])
            if (i + 1) % 768 == 0:
                print("packets", i + 1, dict(totals), flush=True)
        assert names == set(archive.namelist()) and len(names) == len(archive.namelist())
    return dict(totals, distinct=len(names))


def errors(plain, estimates, options):
    best = min(options, key=lambda s: (distance(plain, s), -len(s)))
    visual = min(options, key=lambda s: (distance(estimates, s), -len(s)))
    return dict(
        spelling=estimates in options,
        edits=distance(plain, best),
        characters=len(best),
        reading_edits=distance(estimates, visual),
        reading_characters=len(visual),
        changed=sum(a != b for a, b in zip(plain, estimates, strict=True)),
    )


def grade(result, page, seen, ref, alt, targets, others):
    if result is None:
        return dict(
            **errors("", "", ref),
            literal=False,
            exact=False,
            other=False,
            collision=False,
            normalized=False,
            unencoded=False,
            valid=False,
            stop="unavailable",
            answer_length=0,
            sha256=None,
            left=None,
        )
    a, b = result["left"], result["right"]
    raw = page[a:b]
    marks = old.mark(raw, ref, alt, targets, others, result, None)
    return dict(**marks, **errors(raw, seen[a:b], ref), left=a, sha256=result["sha256"])


def apply(rows, submission, prior, joint):
    roster = old.sources.inputs(old.pictures.data.SOURCES)
    assert sha(old.sources.KEY) == read(old.sources.REPORT)["references"]
    gold = read(old.sources.KEY)
    face = old.marks.Face("eval")
    cases = []
    for sheet, ref in zip(roster, gold, strict=True):
        doc = sheet["index"]
        assert ref["index"] == doc
        labels = ref["labels"]
        raw = sheet["context"]
        assert all(y and y in raw for group in labels for y in group)
        for j, view in enumerate(old.marks.KINDS):
            painted = old.marks.paint(joint, face, sheet["key"], view, raw)
            fp = painted.fingerprint
            targets = [
                [old.marks.paint(joint, face, sheet["key"], view, y) for y in ll] for ll in labels
            ]
            surfaces = [{v.fingerprint for v in g} for g in targets]
            for side in (0, 1):
                index = doc * 6 + j * 2 + side
                source, pred = rows[index], submission[index]
                legacy, historical = prior[index]
                assert all(legacy[k] == source[k] for k in ("index", "source", "question"))
                assert (index, doc, side, view) == tuple(
                    source[k] for k in ("index", "document", "pair", "view")
                )
                user, reading = pred["words"]
                q = sheet["questions"][side]
                assert len(reading) == len(raw) and len(user) == len(q)
                needs = [any(joint.known(g) is None for g in row.cells) for row in targets[side]]
                record = dict(
                    index=index,
                    doc=doc,
                    task=sheet["track"],
                    slot=side,
                    lang=sheet["language"],
                    view=view,
                    needs_ink=all(needs),
                    can_use_ink=any(needs),
                    same_possible=bool(surfaces[0] & surfaces[1]),
                    query=len(q),
                    query_errors=sum(a != b for a, b in zip(user, q, strict=True)),
                    length=len(raw),
                    page_errors=sum(a != b for a, b in zip(raw, reading, strict=True)),
                    names_available=any(s in reading for s in labels[side]),
                    observations={k: v["windows"] for k, v in pred["observations"].items()},
                    arms={},
                )
                for arm in ARMS:
                    candidate = (legacy if arm == "joint" else pred)["arms"][arm]
                    if candidate is not None:
                        assert candidate["source"] == fp
                        assert (
                            painted.take(range(candidate["left"], candidate["right"])).fingerprint
                            == candidate["sha256"]
                        )
                    marks = grade(
                        candidate,
                        raw,
                        reading,
                        labels[side],
                        labels[1 - side],
                        surfaces[side],
                        surfaces[1 - side],
                    )
                    if arm == "joint":
                        assert all(
                            (record | marks | {"arm": arm})[k] == v for k, v in historical.items()
                        )
                    record["arms"][arm] = marks
                cases.append(record)
    assert len(cases) == 3078
    return cases


def interval(values, draws):
    p = values[draws].mean(1)
    a, b = np.quantile(p, [0.025, 0.975])
    return dict(delta=float(values.mean()), lower=float(a), upper=float(b))


def compare(u, v, draws):
    win = u.all(1)
    old = v.all(1)
    return dict(
        paired=interval(win.astype(int) - old, draws),
        single=interval((u.astype(int) - v).mean(-1), draws),
        gains=int((win & ~old).sum()),
        losses=int((old & ~win).sum()),
        up=int((u & ~v).sum()),
        down=int((v & ~u).sum()),
    )


CONTRASTS = (
    ("image", "joint"),
    ("partner", "native"),
    ("native", "joint"),
    ("partner", "joint"),
    ("native", "image"),
    ("partner", "image"),
    ("native", "native-suppressed"),
    ("partner", "partner-suppressed"),
)


def describe(items):
    n = len(items) // 2
    assert n and len(items) == 2 * n
    assert all(
        x["doc"] == y["doc"] and x["slot"] == 0 and y["slot"] == 1
        for x, y in zip(items[::2], items[1::2], strict=True)
    )
    methods = {}
    arrays = {}
    for arm in ARMS:
        out = [record["arms"][arm] for record in items]
        ok = np.array([v["exact"] for v in out], bool).reshape(n, 2)
        arrays[arm] = ok
        same = sum(
            a["sha256"] == b["sha256"] and bool(a["sha256"])
            for a, b in zip(out[::2], out[1::2], strict=True)
        )
        switched = sum(a["other"] and b["other"] for a, b in zip(out[::2], out[1::2], strict=True))
        sums = {
            k: sum(v[k] for v in out)
            for k in (
                "exact",
                "collision",
                "normalized",
                "other",
                "literal",
                "unencoded",
                "valid",
                "edits",
                "characters",
                "reading_edits",
                "reading_characters",
                "spelling",
                "changed",
                "answer_length",
            )
        }
        methods[arm] = dict(
            **sums,
            both=int(ok.all(1).sum()),
            neither=int((~ok.any(1)).sum()),
            same_reply=same,
            swapped_pair=switched,
            exact_unencoded=sum(v["unencoded"] and v["exact"] for v in out),
            exact_with_mistaken_letters=sum(v["exact"] and bool(v["changed"]) for v in out),
            exact_with_unavailable_reading=sum(
                v["exact"] and not x["names_available"] for v, x in zip(out, items, strict=True)
            ),
            exact_needs_ink=sum(v["exact"] and x["needs_ink"] for v, x in zip(out, items, strict=True)),
            target_cer=sums["edits"] / sums["characters"],
            reading_cer=sums["reading_edits"] / sums["reading_characters"],
        )
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, n, size=(N, n))
    contrasts = {a + "/" + b: compare(arrays[a], arrays[b], draws) for a, b in CONTRASTS}
    meta = {
        k: sum(record[k] for record in items)
        for k in (
            "needs_ink",
            "can_use_ink",
            "same_possible",
            "page_errors",
            "query_errors",
            "query",
            "length",
            "names_available",
        )
    }
    splits = {a: sum(record["observations"][a] > 1 for record in items) for a in PRIMARY}
    return dict(
        articles=n,
        questions=len(items),
        source=meta,
        divided=splits,
        measures=methods,
        differences=contrasts,
    )


def summaries(cases):
    return {
        track: {
            lang: {
                view: describe(
                    [v for v in cases if v["task"] == track and v["lang"] == lang and v["view"] == view]
                )
                for view in old.marks.KINDS
            }
            for lang in ("en", "zh")
        }
        for track in ("new", "repeat")
    }


def decide(stats):
    main = [stats["new"][lang]["mixed"]["differences"] for lang in ("en", "zh")]
    tests = {
        a: all(g[a + "/" + b]["paired"]["lower"] > 0 for g in main for b in ("joint", "image"))
        for a in PRIMARY
    }
    practical = {
        a: all(
            g[a + "/joint"]["single"]["delta"] >= 0.05 and g[a + "/joint"]["paired"]["delta"] >= 0
            for g in main
        )
        for a in ("image", *PRIMARY)
    }
    return dict(
        primary=tests,
        quality=practical,
        application="Requires a separate end-to-end check with a changed glyph",
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or LEDGER.exists():
        raise ValueError("Preserve the first grades")
    manifest = contracts()
    rows, output = trial.verify(pin)
    _, joint = old.lexicon()
    check = authenticate(rows, output, joint)
    print("verified", check, flush=True)
    cases = apply(rows, output, earlier(), joint)
    results = summaries(cases)
    reference = read(old.OUT)["results"]
    for task in results:
        for lang, block in results[task].items():
            for view, g in block.items():
                o = reference[task][lang][view]["measures"]["joint"]
                for k in ("exact", "both", "exact_unencoded", "collision", "needs_ink"):
                    assert o[k] == (g["source"] if k == "needs_ink" else g["measures"]["joint"])[k]
    decision = decide(results)
    assert manifest == contracts()
    with TemporaryDirectory(dir=trial.HERE) as out:
        z = Path(out) / LEDGER.name
        grade_sha = save_rows(z, cases)
        z.rename(LEDGER)
    rec = dict(
        freeze=pin,
        bindings=manifest,
        ledger=grade_sha,
        check=check,
        results=results,
        decision=decision,
        bootstrap=dict(seed=SEED, draws=N, unit="article"),
        cost=receipt(cg, t),
    )
    write(OUT, rec)
    print(sha(OUT), decision, rec["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
