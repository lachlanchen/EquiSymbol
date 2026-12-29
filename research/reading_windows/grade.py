"""Authenticated comparison on all paired pages, followed by the earlier panels."""

import sys

from research.paired_support import grade as previous
from research.quote_or_silence import seal as earlier
from research.visual_evidence.grade import Marks
from research.visual_reading.reserve import Print

from . import emit as e
from . import outcomes as o
from . import pictures, seal
from . import study as s
from .study import c

FRESH = "new-grades.gz"
STOCK = "old-grades.gz"
COMPARE = "matched.gz"


def inputs(pin):
    proof = s.read("seal", pin)
    assert proof["verified"]
    data, results = seal.chain(proof["pictures"], proof["runs"])
    return data, results


def verify_previous():
    p = previous.s
    audit = p.read("check", s.EARLIER)
    assert audit["verified"]
    grade = p.read("result", audit["result"])
    proof, data, bound, src = previous.inputs(grade["seal"])
    assert proof["same_board"]
    for k in grade["files"]:
        p.file(grade, k)
    return grade, data, bound, src


def new(photos, archives):
    reserve = s.read("reserve", photos["reserve"])
    font = {k: Print(k) for k in s.LANG}
    streams = {a: s.rows(v, e.files(a, "new")[0]) for a, v in archives.items()}
    answers = []
    for r, g in zip(
        s.rows(photos, pictures.INDEX), s.rows(reserve, "answers.gz"), strict=True
    ):
        assert r["id"] == g["id"] and g["absent"] == (not g["sites"])
        lang = r["language"]
        p = r["passage"]
        page, locations = font[lang].print(p)
        marks = Marks(locations, page.size)
        for view in s.VIEWS:
            h = (
                c.digest(p)
                if view == "typed"
                else c.digest(pictures.printing.encode(page, view))
            )
            if view != "typed":
                assert r["images"][view] == h
            methods = {}
            for arm, source in streams.items():
                if view != "clean" and arm == "general":
                    continue
                reply = next(source)
                assert (r["id"], view, lang, r["group"]) == (
                    reply["id"],
                    reply["view"],
                    reply["language"],
                    reply["family"],
                )
                assert reply["image"] == h
                methods[arm] = o.result(arm, reply, p, g["sites"], marks)
            answers.append(
                dict(
                    id=r["id"],
                    group=r["group"],
                    absent=g["absent"],
                    language=lang,
                    view=view,
                    nominal=r["windows"],
                    readings=methods,
                )
            )
    assert all(next(seq, None) is None for seq in streams.values())
    assert len(answers) == len(s.VIEWS) * photos["quantity"]
    return answers


def archive_item(r):
    present = not r["failure"]
    return dict(r, released=bool(present and r["decision"]["paired"]["accepted"]))


def previous_rows(archives):
    measured, data, bound, src = verify_previous()
    p = previous.s
    bank = {r["id"]: r for r in p.rows(measured, previous.ITEMS)}
    assert len(bank) == 13745
    stock = []
    timed = []
    wanted = set(r["id"] for r in e.old.orig.panel(src))
    large = {r["id"]: r for r in earlier.rows("general", bound["packages"])}
    clocks = {r["id"]: r for r in p.rows(measured, previous.CLOCK)}
    assert set(large) == set(clocks) == wanted and len(large) == 256
    time_src = {a: {} for a in o.NAMES[:-1]}
    native = {}
    for arm in o.NAMES[:-1]:
        raw, files, rows = (
            (data, e.old.names, p.rows)
            if arm == "frozen"
            else (archives[arm], lambda label, a=arm: e.files(a, label), s.rows)
        )
        native[arm] = rows(raw, files("full")[0])
        for r in rows(raw, files("time")[0]):
            assert r["id"] in wanted and r["id"] not in time_src[arm]
            time_src[arm][r["id"]] = r
        assert set(time_src[arm]) == wanted
    seen = set()
    for key, v, passage, ink in previous.layout(bound, src):
        r = bank[key]
        assert c.digest(passage) == r["passage"]
        assert (key, v) not in seen
        seen.add((key, v))
        results = {}
        media = None
        for arm, source in native.items():
            state = next(source)
            assert (state["id"], state["view"], state["passage"]) == (
                key,
                v,
                r["passage"],
            )
            if arm == "frozen":
                state = archive_item(state)
            if media is None:
                media = state["image"]
            assert media == state["image"]
            results[arm] = o.result(arm, state, passage, r["sites"], ink)
        d = r["answers"][v]
        assert (
            results["frozen"]["location"] == d["exact"]
            and results["frozen"]["exact"] == d["spelled"]
        )
        assert results["frozen"]["offered"] == d["accepted"]["paired"]
        pack = dict(
            id=key,
            domain=r["language"] if r["kind"] == "dev" else "transfer",
            group=r["group"],
            language=r["language"],
            absent=r["absent"],
            view=v,
        )
        stock.append(dict(**pack, readings=results))
        if v == "clean" and key in wanted:
            a = large[key]
            assert (
                a["image"] == media
                and a["passage"] == clocks[key]["page"] == r["passage"]
            )
            short = {}
            for arm in o.NAMES[:-1]:
                rec = time_src[arm][key]
                assert rec["image"] == media
                if arm == "frozen":
                    rec = archive_item(rec)
                x = o.result(arm, rec, passage, r["sites"], ink)
                assert dict(x, seconds=results[arm]["seconds"]) == results[arm]
                short[arm] = x
            short["general"] = o.result("general", a, passage, r["sites"], ink)
            clock = clocks[key]
            for k, name in (("general", "general"), ("frozen", "reader")):
                u = short[k]
                assert u["seconds"] == clock[name]
                assert (u["offered"] and u["exact"]) == clock[name + "_hit"] and u[
                    "declined"
                ] == clock[name + "_no"]
            timed.append(dict(pack, group=r["passage"], readings=short))
    assert len(stock) == 23030 and len(timed) == 256
    assert all(next(x, None) is None for x in native.values())
    return stock, timed


def binds():
    return [
        s.R / "outcomes.py",
        s.R / "grade.py",
        s.path("seal"),
        previous.s.R / "grade.py",
        previous.s.R / "seal.py",
        previous.q.HERE / "grade.py",
        previous.s.path("result"),
        *seal.pins(),
    ]


def main(pin):
    t, b = s.begin("result", *binds())
    photos, archives = inputs(pin)
    raw = new(photos, archives)
    studies = o.group_status(raw, True)
    print("new completed", len(raw), flush=True)
    prior, speed = previous_rows(archives)
    repeated = o.old_summary(prior)
    times = o.group_status(speed, False)
    decision = o.action(studies, times)
    files = {
        k: c.rows(s.W / k, v)
        for k, v in ((FRESH, raw), (STOCK, prior), (COMPARE, speed))
    }
    print(decision, flush=True)
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        files=files,
        samples=o.DRAWS,
        seed=o.SEED,
        studies=studies,
        short=repeated,
        times=times,
        decision=decision,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
