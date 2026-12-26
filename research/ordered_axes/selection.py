"""Eight further subjects, fixed before examining the new estimates."""

from collections import Counter
import csv
from io import TextIOWrapper
import sys
from zipfile import ZipFile

from research.visual_dialogue import common as c
from research.page_rhythm import select as earlier, study as previous
from research.page_rhythm.select import sources, pairs, clean, reasons, old, FONT
from . import study as s


def sources_only():
    questions = []
    labels = []
    with ZipFile(c.check(s.ORIGINAL, s.SHA)) as book:
        for sub in s.SUBJECTS:
            with book.open("test/" + sub + ".csv") as fd:
                stream = csv.reader(TextIOWrapper(fd, encoding="utf-8-sig", newline=""))
                assert next(stream) == ["", "Question", *"ABCD", "Answer"]
                for i, row in enumerate(stream):
                    source, question, *opts, answer = row
                    key = c.digest(f"axes/{s.SEED}/{sub}/{i}")
                    good = answer in list("ABCD")
                    labels.append(dict(id=key, subject=sub, index=i, answer=answer))
                    questions.append(
                        dict(
                            subject=sub,
                            index=i,
                            id=key,
                            stem=question,
                            options=opts,
                            valid=good,
                        )
                    )
    return questions, labels


def main(pin):
    t = s.begin("selection")
    check = s.read("restore", pin)
    assert check["passed"]
    state = s.read("fit", check["fit"])
    prior_ridge = previous.read("fit", s.EARLY)
    c.check(previous.MODEL, prior_ridge["layout"])
    assert set(previous.SUBJECTS).isdisjoint(s.SUBJECTS)
    bound = check["bindings"] | s.bind(
        s.path("restore"),
        previous.path("fit"),
        previous.MODEL,
        s.PRIOR / "study.py",
        s.R / "selection.py",
        sources.C / "sources.py",
        sources.E / "publishers.json",
        FONT,
        s.path("fit"),
        s.MODEL,
    )
    prior = old(state["pairs"])
    prior.update(clean(row["stem"]) for row in earlier.sources_only()[0])
    prompts, keys = sources_only()
    tags = c.rows(s.KEYS, keys)
    del keys
    repeated = Counter(clean(x["stem"]) for x in prompts)
    watch = {v for stem in repeated for v in pairs.wordsplit(stem, 32)}
    overlap = watch.intersection(v for stem in prior for v in pairs.wordsplit(stem, 32))
    report = {}
    plans = []
    archive = []
    for sub in s.SUBJECTS:
        rows = sorted(
            (r for r in prompts if r["subject"] == sub), key=lambda r: r["id"]
        )
        eligible = []
        filters = Counter()
        for r in rows:
            why = reasons(r, prior, repeated, overlap)
            filters[why] += 1
            archive.append(dict(id=r["id"], subject=sub, index=r["index"], status=why))
            if why == "admissible":
                eligible.append(r)
        for j, q in enumerate(eligible[:64]):
            plans.append({**q, "ordinal": j})
        report[sub] = dict(
            eligible=len(eligible),
            selected=min(len(eligible), 64),
            all=len(rows),
            filters=filters,
        )
        print(sub, filters, flush=True)
    assert len({clean(q["stem"]) for q in plans}) == len(plans)
    roster = c.rows(s.PLANS, plans)
    log = c.rows(s.W / "eligibility.jsonl.gz", archive)
    s.publish(
        "selection",
        t,
        bound,
        fit=check["fit"],
        restore=pin,
        ridge=s.EARLY,
        source=s.SHA,
        prior_questions=len(prior),
        conditions=report,
        available=all(m["selected"] >= 40 for m in report.values()),
        n=len(plans),
        plans=roster,
        exclusions=log,
        keys=tags,
        archive_subjects=len(s.SUBJECTS),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
