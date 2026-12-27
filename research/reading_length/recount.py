"""Read the emitted files for both experiments independently of their scoring code."""

import sys
from collections import Counter, defaultdict
from zipfile import ZipFile

from research.reading_on.recount import (
    display,
    readbuf,
    key,
    origin,
    in_run,
    training,
    resample,
    scoring,
)
from . import study as z
from .study import o


def extract(study, seal_pin, roster, originals, labels):
    seal = study.read("seal", seal_pin)
    release = study.read("write", seal["write"])
    assert study is z or study is o
    assert (
        seal["roster"] == release["roster"]
        and o.read("roster", seal["roster"]) == roster
    )
    noutputs = sum(map(len, labels.values()))
    visible = {}
    with ZipFile(study.file(seal, "ink.zip")) as stream:
        for record in study.content(seal, "packets.gz"):
            visible[record["display"]] = display(stream, record)
    assert len(visible) == seal["distinct"]
    stops = {origin.bitmap(t) for t in "。！？!?；;"}
    for r in study.content(release, "decisions.gz"):
        x = r["input"]
        group = x["panel"]
        i = x["i"]
        access = [i, i]
        n = roster["panels"][group]
        mode = x["mode"]
        if mode != "normal":
            j = ("other_p", "other_q").index(mode)
            for move in range(1, n):
                donor = (i + move) % n
                if originals[group, donor][j] != originals[group, i][j]:
                    access[j] = donor
                    break
        p, q = (originals[group, src][field] for field, src in enumerate(access))
        assert [x["p"], x["q"]] == access and key(p) == x["ph"] and key(q) == x["qh"]
        for arm, entry in r["arms"].items():
            out = visible[entry["display"]]
            if arm == "lead":
                assert (
                    out
                    == p[
                        : min(
                            [k + 1 for k, g in enumerate(p) if g in stops] or [len(p)]
                        )
                    ]
                )
            if arm == "quotation":
                assert out == p[slice(*entry["span"])]
            who = arm + ("/" + mode if mode != "normal" else "")
            assert who not in labels[group, i]
            labels[group, i][who] = (out, p, q, entry)

    assert (
        sum(map(len, labels.values())) - noutputs
        == seal["outputs"]
        == release["outputs"]
    )
    return len(visible)


def main(pin, old):
    t, bound = z.begin(
        "recount",
        z.R / "recount.py",
        o.R / "recount.py",
        o.R / "origin.py",
        origin.FONT,
        z.path("result"),
        o.path("result"),
        o.path("recount"),
        z.path("seal"),
        o.path("seal"),
    )
    result = z.read("result", pin)
    previous = o.read("recount", old)
    prior = o.read("result", previous["result"])
    assert previous["matched"] and result["original"] == prior["seal"]
    roster = o.read("roster", z.read("seal", result["seal"])["roster"])
    authored, table = training(roster)
    originals = {}
    for row in o.content(roster, "sources.gz"):
        p, q = readbuf(row["p"]), readbuf(row["q"])
        assert key(p) == row["ph"] and key(q) == row["qh"]
        originals[row["panel"], row["i"]] = (p, q)
    labels = defaultdict(dict)
    files = [
        extract(i, h, roster, originals, labels)
        for i, h in ((z, result["seal"]), (o, result["original"]))
    ]
    assert len(labels) == result["rows"] == len(originals) and all(
        len(v) == 17 for v in labels.values()
    )
    for group in ("historic", "additional"):
        for m in ("normal", "other_p", "other_q"):
            arm = "length" if m == "normal" else "length/" + m
            counts = Counter()
            for (p, i), v in labels.items():
                if group != p:
                    continue
                reply, photo, ask, info = v[arm]
                source = (None, *ask, None, *photo, None)
                for j, b in enumerate(info["horizon"]):
                    if b > 0:
                        assert (
                            j > 0
                            and len(reply[j - 1 : j + b]) == b + 1
                            and in_run(reply[j - 1 : j + b], source)
                        )
                    counts[b] += 1
            d = result["advance"][group][m]
            assert sorted((int(k), v) for k, v in d["hist"].items()) == sorted(
                counts.items()
            )
            assert d["letters"] == sum(counts.values()) and d["longest"] == max(
                counts, default=0
            )
            for f, k in (("forced", 1), ("two", 2), ("four", 4), ("eight", 8)):
                assert d[f] == sum(v for i, v in counts.items() if i >= k)
    # File and decision identities have now been reproduced on both panels.
    printed = defaultdict(list)
    checks = defaultdict(Counter)
    combos = defaultdict(lambda: defaultdict(Counter))
    for label, record in zip(
        o.content(roster, "targets.gz"), z.content(result, "scores.gz"), strict=True
    ):
        panel = label["panel"]
        i = label["i"]
        p, q = originals[panel, i]
        y = readbuf(label["canonical"])
        refs = [readbuf(a) for a in label["alternatives"]]
        category = (
            "span"
            if in_run(y, p) or in_run(y, q)
            else "dispersed"
            if set(y) <= set(p + q)
            else "new"
        )
        assert (panel, i, category, key(y), label["group"]) == (
            record["panel"],
            record["i"],
            record["category"],
            record["target"],
            record["group"],
        )
        assert [key(v) for v in refs] == record["alternatives"]
        target_novel = key(y) not in authored
        checks[panel]["novel_target"] += int(target_novel)
        for arm, (out, pp, qq, rec) in labels.pop((panel, i)).items():
            grade = scoring(out, y, refs, pp, qq, table, rec)
            assert grade == record["arms"][arm], arm
            novel = grade["ink"] not in authored
            hit = grade["exact"]
            wholly = grade["from_either"]
            combos[panel][arm].update(
                novel=int(novel),
                novel_exact=int(novel and hit),
                novel_any=int(novel and grade["any"]),
                novel_exact_dispersed=int(novel and hit and category == "dispersed"),
                novel_exact_new=int(novel and hit and category == "new"),
                other_than_run=int(bool(out) and not wholly),
                novel_other_than_run=int(bool(out) and not wholly and novel),
                outside_both_exact=int(grade["new_cells"] > 0 and hit),
            )
            checks[panel]["outputs"] += 1
        printed[panel].append(record)
    assert not labels
    intervals = {
        panel: resample(items, result["panels"][panel], 512059, 24)
        for panel, items in printed.items()
    }
    assert result["panels"]["historic"]["summary"]["lead"]["exact"] == 66
    print(intervals, checks, flush=True)
    z.publish(
        "recount",
        t,
        bound,
        result=pin,
        distinct_fit_answers=len(authored),
        totals=checks,
        intervals=intervals,
        whole_response_novelty=combos,
        distinct_files=files,
        previous=old,
        matched=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
