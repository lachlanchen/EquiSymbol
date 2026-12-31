"""Read the archived reply files, including their actual physical addresses."""

from __future__ import annotations

from collections import Counter
from statistics import median
from zipfile import ZipFile
from functools import lru_cache
import sys
import numpy as np

from equisymbol import page_packets as pp
from . import study as s, panel
from .study import c


def open_outputs(pin):
    d = s.read("freeze", pin)
    assert d["verified"] and d["readings"] == 1512
    constructing = s.read("construct", d["construct"])
    book = s.read("panel", d["panel"])
    assert constructing["panel"] == d["panel"] and book["n"] == 504
    expected = iter(panel.inputs(book))
    with ZipFile(s.file(d, s.PIXELS)) as bank:
        used = set()
        replies = list(s.rows(d, s.APPS))
        assert len(replies) == 1512
        for out in replies:
            r, k, p, q = next(expected)
            assert out["image"] == c.digest(p) and out["ask"] == (
                c.digest(q) if q is not None else None
            )
            assert (
                all(out[t] == r[t] for t in ("i", "id", "group", "language"))
                and out["mode"] == k
            )
            if out["failure"] is not None:
                assert "native" not in out
                continue
            native = out["native"]
            assert native["release"] == s.MODEL and native["reader"] == "bilingual"
            for meta in native["strips"].values():
                used.update(meta[t] for t in ("png", "packet", "framed") if t in meta)
        assert (
            next(expected, None) is None
            and len(used) == len(bank.namelist()) == d["images"]
        )
        assert all(c.digest(bank.read(h)) == h for h in used)
    return d, replies


def clean(text):
    return "".join(text.split()) if text else ""


def keys():
    g = s.old.read("reserve", s.RESERVE)
    labels = [x for x in s.old.rows(g, "targets.gz") if x["panel"] == "further"]
    previous = s.old.read("read-region", s.PREVIOUS)
    control = [
        x
        for x in s.old.rows(previous, "region.gz")
        if x["view"] == "clean" and x["kind"] == "further"
    ]
    assert len(labels) == len(control) == 504
    _, source = s.sources()
    result = []
    for x, y, z in zip(source, labels, control, strict=True):
        assert x["id"] == y["id"] == z["id"] and z["image"] == x["images"]["clean"]
        assert y["absent"] == (not y["sites"])
        gold = [clean(x["passage"][i:j]) for i, j in y["sites"]]
        assert all(gold)
        result.append((gold, z))
    return result


def inspector(bank):
    @lru_cache(maxsize=16)
    def decode(packet):
        payload = bank.read(packet)
        parsed = pp.Carrier.receive(pp.lexicon(), payload)
        assert not parsed.corrections and parsed.ink
        return parsed

    def read(meta):
        result = decode(meta["packet"])
        ink = result.ink
        assert len(ink) == meta["marks"] == len(meta["boxes"])
        assert len(result.unidentified) == meta["unidentified"]
        assert meta["text"] == (
            None if result.unidentified else "".join(result.characters)
        )
        pp.runtime.verify(
            bank.read(meta["packet"]), bank.read(meta["png"]), meta["boxes"], ink
        )
        return ink

    def inspect(native):
        a = native["strips"]
        gate = native["gate"]
        take = gate["score"] >= gate["threshold"]
        assert native["action"] == ("quote" if take else "declined")
        raw = read(a["page"])
        working = read(a["view"]) if "view" in a else raw
        question = read(a["question"])
        if "capture" in a:
            assert len(question) == len(read(a["capture"]))
        assert [
            i
            for i, (x, y) in enumerate(zip(raw.cells, working.cells, strict=True))
            if x != y
        ] == native["changed"]
        if not take:
            assert not native["locations"] and "answer" not in a and "original" not in a
            return "decline", None, None
        (loc,) = native["locations"]
        i, j = loc["start"], loc["stop"]
        assert loc["kind"] == "quote" and 0 <= i < j <= len(raw)
        visible = read(a["answer"])
        ink = read(a["original"]) if "original" in a else visible
        assert ink.cells == raw.cells[i:j] and visible.cells == working.cells[i:j]
        # The actual application input parser accepts the archived output file.
        kind, again = pp.value(bank.read(a["answer"]["packet"]), 4096)
        assert kind == "glyphs" and again == visible
        return "quote", a["answer"]["text"], [i, j]

    return inspect


def observations(d, replies):
    references = keys()
    with ZipFile(s.file(d, s.PIXELS)) as bank:
        inspect = inspector(bank)
        for i, out in enumerate(replies):
            record = {k: out[k] for k in ("i", "id", "group", "language", "mode")}
            gold, gpu = references[i // 3]
            if out["failure"] is not None:
                action, text, where = "failed", None, None
            else:
                action, text, where = inspect(out["native"])
            ok = action == "decline" or (action == "quote" and bool(clean(text)))
            exact = ok and ((clean(text) in gold) if gold else action == "decline")
            previous = None
            if out["mode"] == "typed":
                same = (
                    "failed"
                    if gpu["failure"]
                    else ("quote" if gpu["released"] else "decline")
                )
                previous = dict(
                    action=same == action,
                    visible=same == action
                    and (
                        action != "quote"
                        or (
                            text == gpu["spelling"]
                            and where == [gpu["left"], gpu["right"]]
                        )
                    ),
                )
            yield dict(
                **record,
                action=action,
                positive=bool(gold),
                usable=ok,
                success=exact,
                seconds=out.get("timing", {}).get("warm_s"),
                earlier=previous,
            )


def counts(pairs):
    pos = [r for r in pairs if r["positive"]]
    neg = [r for r in pairs if not r["positive"]]
    wins = {x["group"] for x in pos if x["success"]}
    refusals = {x["group"] for x in neg if x["success"]}
    secs = [x["seconds"] for x in pairs if x["seconds"] is not None]
    return dict(
        n=len(pairs),
        usable=sum(x["usable"] for x in pairs),
        positive=len(wins),
        negative=len(refusals),
        both=len(wins & refusals),
        actions=dict(Counter(x["action"] for x in pairs)),
        median=median(secs) if secs else None,
        seconds=sum(secs),
    )


def score(rows, n_trials=10000):
    stats = {}
    for language, n in s.LANG.items():
        groups = {}
        for x in rows:
            if x["language"] != language:
                continue
            unit = groups.setdefault(x["group"], {})
            key = (x["mode"], x["positive"])
            assert key not in unit
            unit[key] = x
        assert len(groups) == n and all(len(g) == 6 for g in groups.values())
        views = {
            k: [d[k, has] for d in groups.values() for has in (True, False)]
            for k in s.VIEWS
        }
        pictured = counts(views["pictured"])
        out = {k: counts(x) for k, x in views.items()}
        original = [row["earlier"] for row in views["typed"]]
        prev = {k: sum(x[k] for x in original) for k in ("action", "visible")}
        data = np.array(
            [[d[k, True]["success"] for k in s.VIEWS] for d in groups.values()],
            np.int32,
        )
        ids = np.random.Generator(np.random.PCG64(s.SEED)).integers(
            n, size=(n_trials, n)
        )
        diff = {}
        for mode in ["typed", "moved"]:
            v = data[:, 1] - data[:, s.VIEWS.index(mode)]
            sampler = v[ids].mean(1)
            diff[mode] = dict(
                gain=int((v > 0).sum()),
                loss=int((v < 0).sum()),
                point=float(v.mean()),
                interval=np.quantile(sampler, [0.025, 0.975]).tolist(),
            )
        requirements = dict(
            usable=pictured["usable"] >= 2 * n * 0.95,
            displacement=diff["moved"]["interval"][0] > 0,
            complete=2 * pictured["both"] >= n,
        )
        stats[language] = dict(
            groups=n,
            table=out,
            vs_gpu=prev,
            changes=diff,
            checks=requirements,
            eligible=all(requirements.values()),
        )
    return stats


def main(pin):
    t, b = s.start(
        "result",
        s.R / "grade.py",
        s.R / "panel.py",
        s.path("freeze"),
        s.old.path("reserve"),
        s.old.path("read-region"),
        "equisymbol/document_eye/runtime.py",
        "equisymbol/visible_reply.py",
    )
    d, replies = open_outputs(pin)
    items = list(observations(d, replies))
    stats = score(items)
    files = {s.VOTES: c.rows(s.W / s.VOTES, items)}
    assert list(c.consume(s.W / s.VOTES, files[s.VOTES])) == items
    s.finish(
        "result",
        t,
        b,
        freeze=pin,
        groups=252,
        arms=len(items),
        seed=s.SEED,
        scores=stats,
        draws=10000,
        verified=True,
        files=files,
    )


if __name__ == "__main__":
    main(sys.argv[1])
