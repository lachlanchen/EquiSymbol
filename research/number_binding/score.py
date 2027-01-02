"""Reopen every physical answer and compare on full two-question units."""

from functools import lru_cache
import sys
import json
import re
import unicodedata
from zipfile import ZipFile
from statistics import median
import numpy as np
from . import study as s, panel
from .study import c
from equisymbol.paired_stream import PairedStrip
from research.paper_caption.read import correct


def norm(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def contains(p, r, layer):
    old = getattr(p, layer).cells
    new = getattr(r, layer).cells
    return {
        j
        for j in range(len(p) - len(r) + 1)
        if old[j] == new[0] and old[j : j + len(new)] == new
    }


def recover(p, r):
    if r is None:
        return dict(proposal=False, original=False, both=False)
    a, b = contains(p, r, "reading"), contains(p, r, "original")
    return dict(proposal=bool(a), original=bool(b), both=bool(a & b))


def reload(z, tasks, meta, rows):
    @lru_cache(maxsize=14)
    def open_strip(key):
        raw = z.read(key + ".eqr")
        assert c.digest(raw) == key
        return PairedStrip.loads(raw)

    result = {}
    audit = []
    for idx, (job, tag, line, saved) in enumerate(
        zip(tasks, meta, z.read("outputs").splitlines(), rows, strict=True), 1
    ):
        item = json.loads(line)
        assert item == saved["output"] and item["line"] == idx
        mode = tag["mode"]
        assert job["mode"] == mode
        record = dict(
            index=idx,
            ok=False,
            mode=mode,
            answer="",
            error="error" in item,
            seconds=item.get("seconds"),
            load=item.get("loading_seconds"),
            status=item.get("status", "error"),
        )
        if "error" not in item:
            assert mode == item["mode"] and saved["trace"]["status"] == item["status"]
            planes = {k: open_strip(h) for k, h in saved["streams"].items()}
            assert "input" in planes and "question" in planes
            answer = planes.get("answer")
            assert bool(answer) == bool(item.get("stream"))
            if answer:
                assert item["sha256"] == saved["streams"]["answer"]
            record.update(recover(planes["input"], answer))
            record.update(
                ok=bool(answer) and item["complete"],
                answer=item["text"],
                has=bool(answer),
                source=saved["streams"]["input"],
                question=saved["streams"]["question"],
                packet=item.get("sha256"),
            )
        label = tag["k"], tag["form"], tag["q"], mode
        assert label not in result
        result[label] = record
        audit.append(record)
    open_strip.cache_clear()
    return result, audit


def check(row, read, mode, k):
    all4 = []
    for form in ("original", "edited"):
        for i, entry in enumerate(row["items"]):
            item = read[k, form, i, mode]
            text = norm(item["answer"])
            j = i if form == "original" else 1 - i
            run = row["items"][j]["run"]
            digits = re.findall("[0-9]+", text)
            exact = item["ok"] and text == norm(entry["gold"])
            number = item["ok"] and digits == [run]
            all4.append(
                dict(
                    text=text,
                    number=number,
                    exact=exact,
                    ok=item["ok"],
                    error=item["error"],
                    foreign=item["ok"] and digits == [row["items"][1 - j]["run"]],
                )
            )
    a, b, d, e = all4
    return dict(
        original=int(a["exact"]) + int(b["exact"]),
        both=int(a["exact"] and b["exact"]),
        repeated=int(a["text"] != "" and a["text"] == b["text"]),
        digits=sum(int(z["number"]) for z in (a, b)),
        digit_pair=int(a["number"] and b["number"]),
        changed_digits=int(d["number"]) + int(e["number"]),
        all_four=int(all(z["number"] for z in all4)),
        refused=sum(int(not z["ok"] and not z["error"]) for z in (a, b)),
        errors=sum(int(z["error"]) for z in (a, b)),
        switched=sum(int(z["foreign"]) for z in (a, b)),
    )


def summary(paired):
    n = len(paired)
    assert n and len({r["title"] for r in paired}) == n
    modes = ("quick", "answer")
    keys = list(paired[0]["answer"])
    counts = {m: {k: sum(x[m][k] for x in paired) for k in keys} for m in modes}
    draws = np.random.default_rng(s.SEL).integers(n, size=(10000, n))
    effects = {}
    for k in ("both", "digit_pair", "all_four"):
        d = np.array([int(z["answer"][k]) - int(z["quick"][k]) for z in paired])
        lo, hi = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
        effects[k] = dict(
            delta=float(d.mean()),
            lower=float(lo),
            upper=float(hi),
            gains=int((d > 0).sum()),
            losses=int((d < 0).sum()),
        )
    return dict(n=n, counts=counts, effects=effects)


def paper(index):
    old = c.read(s.EARLY, s.PAPER)["live"]["answers"]
    answers = {}
    for mode in ("quick", "answer"):
        panel = []
        for r in old:
            case, phase = r["case"], r["phase"]
            answer = index[-1, case, phase - 1, mode]
            exact = answer["ok"] and correct(answer["answer"], phase, case)
            shown = (
                answer["answer"]
                if answer["answer"] in ("24", "96", "24 GPUs", "96 GPUs")
                else None
            )
            panel.append(
                {
                    **{k: v for k, v in answer.items() if k != "answer"},
                    "case": case,
                    "phase": phase,
                    "value": shown,
                    "sha": panel_sha(answer["answer"]),
                    "same_number": bool(
                        answer["ok"]
                        and re.findall("[0-9]+", answer["answer"]) == [r["text"]]
                    ),
                    "correct": exact,
                }
            )
        answers[mode] = dict(
            cases=panel,
            hits=sum(r["correct"] for r in panel),
            same=sum(r["same_number"] for r in panel),
        )
    return answers


def panel_sha(x):
    return c.digest(x.encode())


def timing(audit):
    from collections import Counter

    d = {}
    for mode in ("quick", "answer"):
        items = [r for r in audit if r["mode"] == mode]
        ts = [r["seconds"] for r in items if r["seconds"] is not None]
        d[mode] = dict(
            n=len(items),
            completed=sum(int(r["ok"]) for r in items),
            timed=len(ts),
            seconds=sum(ts),
            median=median(ts) if ts else None,
            status=dict(Counter(r["status"] for r in items)),
            load=sum(r["load"] or 0 for r in items),
            **{
                k: sum(int(r.get(k, False)) for r in items)
                for k in ("has", "original", "proposal", "both")
            },
        )
    return d


def main(pin):
    t, b, emit = s.begin("score", "emit", pin)
    manifest = c.read(s.A / "panel.json", emit["panel"])
    c.verify(manifest["bindings"])
    for f, h in manifest["files"].items():
        c.check(s.W / f, h)
    rows = list(c.consume(s.W / s.PANEL, manifest["files"][s.PANEL]))
    rebuilt = [x for lang in ("en", "zh") for x in panel.select(lang)[0]]
    assert rebuilt == rows
    jobs, meta, _ = panel.requests(rows)
    assert panel.encoded(jobs) == (s.W / s.TASKS).read_bytes()
    assert c.digest(panel.encoded(meta)) == manifest["manifest"]
    with ZipFile(s.W / s.STREAMS) as z:
        assert z.read("jobs.jsonl") == panel.encoded(jobs)
        assert c.digest(z.read("outputs")) == emit["process"]["stdout"]
        index, audit = reload(
            z, jobs, meta, c.consume(s.W / s.RECORDS, emit["files"][s.RECORDS])
        )
    assert len(index) == len(jobs) == emit["count"]
    paired = [
        dict(
            title=row["title"],
            lang=row["lang"],
            **{m: check(row, index, m, k) for m in ("quick", "answer")},
        )
        for k, row in enumerate(rows)
    ]
    totals = {
        lang: summary([x for x in paired if x["lang"] == lang]) for lang in ("en", "zh")
    }
    switch = all(x["effects"]["both"]["lower"] > 0 for x in totals.values())
    examples = paper(index)
    for lang, d in totals.items():
        print(lang, d)
    comparisons = [x for x in index if x[0] >= 0 and x[3] == "quick"]
    same = {
        k: sum(
            bool(index[x].get(k) and index[x][k] == index[x[:3] + ("answer",)].get(k))
            for x in comparisons
        )
        for k in ("source", "question")
    }
    name = "outcomes.gz"
    out = {name: c.rows(s.W / name, paired)}
    s.close(
        "score",
        t,
        b,
        out,
        emit=pin,
        panel=emit["panel"],
        totals=totals,
        eligible=switch,
        captions=examples,
        timing=timing(audit),
        seed=s.SEL,
        common=dict(n=len(comparisons), **same),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
