"""Re-count positive answers, declines, address use and group intervals."""

from collections import defaultdict
from zipfile import ZipFile
import sys
import numpy as np
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon

from . import study as s
from .study import c


def ballot(reply, gold, source, archive):
    if reply["failure"] is not None:
        return False, False
    state = reply["native"]
    p = state["strips"]
    if state["action"] == "declined":
        assert "answer" not in p and state["locations"] == []
        return True, gold["absent"]
    assert state["action"] == "quote" and "answer" in p

    def tape(key):
        body = archive.read(p[key]["packet"])
        assert c.digest(body) == p[key]["packet"]
        return Carrier.receive(lexicon(), body).ink.cells

    a = tape("answer")
    (where,) = state["locations"]
    i, j = where["start"], where["stop"]
    assert a == tape("view" if "view" in p else "page")[i:j]
    if "original" in p:
        assert tape("original") == tape("page")[i:j]
    elif "view" in p:
        assert a == tape("page")[i:j]
    strings = [lexicon().known(q) for q in a]
    if None in strings:
        return False, False
    label = "".join(x for x in "".join(strings) if not x.isspace())
    words = {
        "".join(x for x in source["passage"][i:j] if not x.isspace())
        for i, j in gold["sites"]
    }
    return bool(label), bool(label) and label in words


def independent(table, results, language):
    count = s.LANG[language]
    assert len(table) == count
    for view in s.VIEWS:
        score = results["table"][view]
        r = [(x[view, True], x[view, False]) for x in table.values()]
        assert score["positive"] == sum(x[1] for x, y in r)
        assert score["negative"] == sum(y[1] for x, y in r)
        assert score["both"] == sum(x[1] and y[1] for x, y in r)
        assert score["usable"] == sum(int(x[0]) + int(y[0]) for x, y in r)
    generator = np.random.Generator(np.random.PCG64(30270177))
    weights = np.empty((10000, count), np.int16)
    for i in range(len(weights)):
        weights[i] = np.bincount(generator.choice(count, size=count), minlength=count)
    lower = None
    for view in ("typed", "moved"):
        diff = [
            int(t["pictured", True][1]) - int(t[view, True][1]) for t in table.values()
        ]
        record = results["changes"][view]
        ci = np.percentile(weights @ np.array(diff) / count, [2.5, 97.5])
        assert np.max(np.abs(ci - record["interval"])) < 1e-13
        assert (diff.count(1), diff.count(-1)) == (record["gain"], record["loss"])
        assert abs(record["point"] - sum(diff) / count) < 1e-13
        if view == "moved":
            lower = ci[0]
    use = results["table"]["pictured"]
    passed = use["usable"] * 10 >= 19 * count and lower > 0 and use["both"] * 2 >= count
    assert bool(passed) == results["eligible"]


def main(pin):
    t, b = s.start(
        "check",
        s.R / "check.py",
        s.path("result"),
        s.path("freeze"),
        s.old.path("reserve"),
        "equisymbol/visible_reply.py",
        "radial/ilm/tokens.py",
    )
    result = s.read("result", pin)
    trial = s.read("freeze", result["freeze"])
    assert result["verified"] and trial["verified"] and result["draws"] == 10000
    for f in trial["files"]:
        s.file(trial, f)
    _, data = s.sources()
    g = s.old.read("reserve", s.RESERVE)
    truth = {x["id"]: x for x in s.old.rows(g, "targets.gz") if x["panel"] == "further"}
    answers = defaultdict(lambda: defaultdict(dict))
    checked = 0
    with ZipFile(s.file(trial, s.PIXELS)) as archive:
        for j, (record, vote) in enumerate(
            zip(s.rows(trial, s.APPS), s.rows(result, s.VOTES), strict=True)
        ):
            source = data[j // 3]
            gold = truth[record["id"]]
            assert (
                record["id"] == source["id"] == vote["id"]
                and record["mode"] == s.VIEWS[j % 3] == vote["mode"]
            )
            assert (not gold["absent"]) == vote["positive"]
            usable, hit = ballot(record, gold, source, archive)
            assert (usable, hit) == (vote["usable"], vote["success"])
            answers[source["language"]][source["group"]][
                record["mode"], not gold["absent"]
            ] = usable, hit
            checked += 1
    assert checked == 1512
    for lang in s.LANG:
        independent(answers[lang], result["scores"][lang], lang)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        n=checked,
        groups=sum(map(len, answers.values())),
        intervals=4,
    )


if __name__ == "__main__":
    main(sys.argv[1])
