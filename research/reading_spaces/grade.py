"""Open reference strings only after the paired ink, decisions and all controls close."""

from collections import defaultdict, Counter
import sys
import numpy as np
from research.letter_parts import (
    grade as first,
    space_loss,
    print_pages as pp,
    study as old,
)
from . import study as s, replies, capture
from .study import c

DATA = "outcomes.gz"
FIELDS = pp.FIELDS
MODES = ("typed", *replies.WRITTEN)
CAMERAS = capture.BOTH
FACES = first.FACES
LETTERS = first.LETTERS


def edits(text, read):
    v = first.edits(text, read)
    spacing = space_loss.measure(text, read)
    assert spacing["edits"] == v["edits"]
    v.update(
        spaces=spacing["spaces"],
        missed=spacing["missed"],
        added=spacing["inserted"],
        collapsed=spacing["collapsed"],
    )
    return v


def opened(pin):
    check = s.read("reopen", pin)
    doc = s.read("replies", check["answers"])
    sensors = s.read("capture", check["capture"])
    pages = s.read("print", sensors["print"])
    pop = s.read("population", check["population"])
    assert (
        doc["capture"] == check["capture"]
        and pages["population"] == sensors["population"] == check["population"]
    )
    assert (
        check["checks"]["sealed"] + sum(check["missing"].values())
        == doc["total"]
        == pop["passages"] * 9
    )
    for manifest in (sensors, doc, pages):
        for filename in manifest["files"]:
            s.file(manifest, filename)
    assert check["checks"]["written"] == check["checks"]["citations"]
    return check, doc, sensors, pages, pop


def collect(parts):
    check, doc, sensors, pages, pop = parts
    traces = {
        (v["rank"], v["face"], v["mode"], v["kind"]): v
        for v in s.rows(sensors, capture.TRACES)
    }
    refs = {(v["rank"], v["face"]): v for v in s.rows(pages, pp.CENTRES)}
    assert len(traces) == 12 * pop["passages"] and len(refs) == 2 * pop["passages"]
    requests = list(s.rows(pop, pp.r.PAGES))
    original_fields = {row["rank"]: row["p"] for row in requests}
    # Recreate proposed text for the typed control from the actual packet.
    from zipfile import ZipFile

    _, wide, _ = replies.lp.alphabet_pair()
    typed = {}
    with ZipFile(s.file(sensors, capture.PACKETS)) as z:
        for rec in s.rows(sensors, capture.READINGS):
            if rec["mode"] == "typed":
                keys = wide.observed(pp.contents(z, rec["p"], "eqr"))
                typed[rec["rank"]] = "".join(
                    wide.ink.names[k] if k >= 2 else "�" for k in keys
                )
    replies_all = iter(s.rows(doc, replies.DECISIONS))
    for r, bank in zip(requests, s.rows(pop, pp.r.REFS), strict=True):
        i = r["rank"]
        assert i == bank["rank"] and r["lang"] == bank["lang"]
        basics = {k: r[k] for k in ("rank", "lang", "title")}
        supplied = bank["gold"]
        held = any(k in (r["p"] + r["q"]) for k in LETTERS)
        for _ in range(9):
            v = next(replies_all)
            mode, face = v["mode"], v["face"]
            assert i == v["rank"] and r["lang"] == v["lang"]
            loc = None
            cuts = None
            camera = None
            if mode == "typed":
                labels = typed[i]
            elif mode in CAMERAS:
                page = traces[i, face, mode, "p"]
                labels = page["labels"]
                loc = refs[i, face]["centres"]["p"]
                cuts = page["trail"]["cuts"] if page["trail"] else None
                camera = {}
                for tag in FIELDS:
                    observed = traces[i, face, mode, tag]
                    assert (
                        observed["packet"] == v[tag]
                        and observed["source"] == refs[i, face][tag]
                    )
                    camera[tag] = edits(r[tag], observed["labels"])
            else:
                assert mode == "displaced" and v["source"] != i
                other = traces[v["source"], face, "gaps", "p"]
                assert other["packet"] == v["p"]
                labels = other["labels"]
            qa, detail = first.language(
                dict(v, mode="parts") if mode in CAMERAS else v,
                supplied,
                original_fields[v["source"]],
                labels,
                loc,
                cuts,
            )
            yield dict(
                **basics,
                held=held,
                face=face,
                mode=mode,
                camera=camera,
                qa=qa,
                detail=detail,
            )
    assert next(replies_all, None) is None


def earlier(source):
    old_set = old.read("capture", source["previous"])
    pop = old.read("population", old_set["population"])
    labels = {r["rank"]: r for r in old.rows(pop, pp.r.PAGES)}
    previous = old.read("check", s.read("fit", source["fit"])["check"])
    target = old.read("result", previous["result"])
    totals = defaultdict(lambda: defaultdict(Counter))
    n = 0
    for chat in s.rows(source, capture.PREVIOUS):
        row = labels[chat["rank"]]
        assert row["lang"] == chat["lang"]
        totals[row["lang"]][chat["mode"]].update(
            edits(row[chat["kind"]], chat["labels"])
        )
        n += 1
    for lang, arms in totals.items():
        prior = target["report"][lang]["table"]["parts"]["camera"]
        assert all(v == arms["parts"][k] for k, v in prior.items() if k != "cer")
        assert set(arms) == set(CAMERAS)
    assert n == 4608
    return totals


def aggregate(rows):
    d = dict(qa=first.totals(r["qa"] for r in rows))
    if rows and rows[0]["mode"] in CAMERAS:
        items = first.totals(meas for r in rows for meas in r["camera"].values())
        d["camera"] = dict(items, cer=100 * items["edits"] / items["chars"])
    return d


def study(rows):
    titles = defaultdict(list)
    for r in rows:
        titles[r["title"]].append(r)
    for group in titles.values():
        assert len(group) == 9 and len({r["rank"] for r in group}) == 1
        assert {(r["mode"], r["face"]) for r in group} == {("typed", "")} | {
            (m, k) for m in replies.WRITTEN for k in FACES
        }
    n = len(titles)
    at = np.random.Generator(np.random.PCG64(s.SEED)).integers(n, size=(10000, n))
    table = {m: aggregate([r for r in rows if r["mode"] == m]) for m in MODES}
    faces = {
        k: {
            m: aggregate([r for r in rows if r["mode"] == m and r["face"] == k])
            for m in CAMERAS
        }
        for k in FACES
    }

    def vec(m, key, part="qa"):
        return np.array([first.per_article(q, m, key, part) for q in titles.values()])

    chars = vec("gaps", "chars", "camera")
    pairs = {}
    for left, right in (("gaps", "parts"), ("gaps", "peak"), ("peak", "parts")):
        assert np.all(vec(right, "chars", "camera") == chars)
        costs = 100 * (vec(right, "edits", "camera") - vec(left, "edits", "camera"))
        cmp = dict(edit_reduction=first.estimate(costs, at, chars))
        for k in ("exact", "located", "f1"):
            change = (vec(left, k) - vec(right, k)) / 2
            cmp[k] = first.estimate(change, at)
            if k != "f1":
                votes = Counter(gain=0, loss=0, tie=0)
                for members in titles.values():
                    for f in FACES:
                        v = {
                            q["mode"]: q["qa"][k]
                            for q in members
                            if q["face"] == f and q["mode"] in CAMERAS
                        }
                        votes[
                            "gain"
                            if v[left] > v[right]
                            else "loss"
                            if v[left] < v[right]
                            else "tie"
                        ] += 1
                assert votes["gain"] - votes["loss"] == round(change.sum() * 2)
                cmp[k].update(votes)
        pairs[left + "_vs_" + right] = cmp
    displaced = first.estimate(
        (vec("gaps", "exact") - vec("displaced", "exact")) / 2, at
    )
    return dict(titles=n, table=table, faces=faces, pairs=pairs, displaced=displaced)


def decide(report, qualified):
    passing = (
        qualified
        and report["vi"]["pairs"]["gaps_vs_parts"]["edit_reduction"]["low"] > 0
        and all(
            report[k]["pairs"]["gaps_vs_parts"]["edit_reduction"]["point"] >= -0.1
            for k in ("es", "de")
        )
    )
    shape = (
        qualified and report["vi"]["pairs"]["gaps_vs_peak"]["edit_reduction"]["low"] > 0
    )
    positive = True
    for lang, d in report.items():
        wins = d["pairs"]["gaps_vs_parts"]
        ok = all(
            wins[k]["point"] > 0 if lang == "vi" else wins[k]["point"] >= -0.03
            for k in ("exact", "located")
        )
        positive = positive and ok and d["displaced"]["low"] > 0
    return dict(spaces=passing, geometry=shape, application=passing and positive)


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "reopen.py",
        old.R / "grade.py",
        old.R / "space_loss.py",
        c.check(s.path("reopen"), pin),
    )
    intact = opened(pin)
    extra = earlier(intact[2])
    rows = list(collect(intact))
    report = {k: study([r for r in rows if r["lang"] == k]) for k in ("de", "es", "vi")}
    assert len(rows) == 9 * intact[-1]["passages"]
    decision = decide(report, intact[-1]["qualified"])
    files = {DATA: c.rows(s.W / DATA, rows)}
    print(decision, flush=True)
    s.finish(
        "result",
        t,
        b,
        reopen=pin,
        report=report,
        previous=extra,
        decision=decision,
        files=files,
        seed=s.SEED,
        rows=len(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
