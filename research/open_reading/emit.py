"""Run the sealed renderer and the exact browser engine without reading answers."""

import base64
from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from . import driver, reserve as r, study as s
from .study import c

LOG = "predictions.jsonl.gz"
INK = "answers.zip"


def plan(model):
    panel = s.read("reservation", model["reservation"])
    rows = list(s.rows(panel, r.PANEL))
    assert (
        len(rows)
        == len(panel["cases"])
        == sum(a["used"] for a in panel["counts"].values())
    )
    pages = {p["pid"]: p for p in rows}
    assert len(pages) == len(rows)
    for frozen, p in zip(panel["cases"], rows, strict=True):
        assert all(p[k] == frozen[k] for k in ("group", "pid", "lang", "donor"))
        assert frozen["page_png"] == p["photo"]
        assert len(p["items"]) == 2
        assert [dict(id=q["id"], png=q["png"]) for q in p["items"]] == frozen[
            "questions"
        ]
        other = pages[p["donor"]]
        assert other["lang"] == p["lang"] and p["group"] != other["group"]
    return panel, rows, pages


def address(p, i, arm):
    return dict(
        lang=p["lang"],
        group=p["group"],
        pid=p["pid"],
        query=p["items"][i]["id"],
        side=i,
        arm=arm,
        seen=p["donor"] if arm == "donor" else p["pid"],
    )


def send(ask, images, case, pages):
    p = pages[case["seen"]]
    q = pages[case["pid"]]["items"][case["side"]]
    assert q["id"] == case["query"]

    def args(label, plain):
        if case["arm"] == "typed":
            return dict(kind="text", text=plain), "t" + c.digest(plain)
        raw = images.read(label + ".png")
        assert c.digest(raw) == label
        return driver.picture(raw), "i" + label

    pic, k = args(p["photo"], p["passage"])
    ask_pic, j = args(q["png"], q["text"])
    reply = ask(dict(pageId=k, page=pic, queryId=j, query=ask_pic))
    assert reply["status"] in ("chosen", "unavailable")
    return dict(**case, inputs=[k, j], **reply)


def main(pin):
    t, b = s.begin(
        "outputs",
        s.R / "emit.py",
        s.R / "reserve.py",
        *driver.SOURCES,
        c.check(s.path("export"), pin),
    )
    model = s.read("export", pin)
    panel, rows, pages = plan(model)
    counts = Counter()
    seen = set()
    files = {}
    with driver.session(model["files"], model["model"]) as (load, ask), ZipFile(
        s.file(panel, r.PAGES)
    ) as images, ZipFile(s.W / INK, "x") as out:
        tic = perf_counter()

        def run():
            for p in rows:
                for arm in s.FORMS:
                    for i in range(2):
                        rec = send(ask, images, address(p, i, arm), pages)
                        raw = rec.pop("eqr", None)
                        if raw:
                            data = base64.b64decode(raw, validate=True)
                            key = rec["packet"] = c.digest(data)
                            if key not in seen:
                                out.writestr(ZipInfo(key + ".eqr"), data)
                                seen.add(key)
                        assert bool(raw) == (rec["status"] == "chosen")
                        counts[rec["status"]] += 1
                        if counts.total() % 24 == 0:
                            print(
                                "browser",
                                p["lang"],
                                counts.total(),
                                len(rows) * 6,
                                round(perf_counter() - tic, 2),
                                flush=True,
                            )
                        yield rec

        files[LOG] = c.rows(s.W / LOG, run())
    assert counts.total() == len(rows) * 6
    files[INK] = c.sha(s.W / INK)
    s.finish(
        "outputs",
        t,
        b,
        export=pin,
        reservation=model["reservation"],
        runtime=load,
        counts=counts,
        files=files,
        expected=counts.total(),
        packets=len(seen),
        engine=model["parts"]["engine"],
        sha=model["model"]["sha"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
