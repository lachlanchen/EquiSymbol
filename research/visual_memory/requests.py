"""Check a saved strip against uninterrupted reading. No answer key is used."""

from base64 import b64decode
from collections import Counter
from itertools import islice
from statistics import median
import sys
from time import perf_counter
from . import study as s
from . import archive
from .study import c
from equisymbol import visual_memory as m
from equisymbol.glyphs import _input
from equisymbol.day import workbook as w
from research.mark_sheet import study as sheets
from research.turn_memory import emit

STAGE = "application"
LEDGER = "session.jsonl.gz"
RELEASE = w.RELEASES["english"]


def load_rows():
    for doc, idx, picture, questions in islice(emit.cases("clean"), 24):
        assert idx == doc["index"]
        yield idx, picture, questions[:6]


def controls(data):
    # Use genuine damaged states, including a well-formed PNG of the wrong mass.
    from io import BytesIO
    from PIL import Image

    def rewrite(d, **new):
        item = {**d, **new}
        item.pop("check")
        return dict(**item, check=m.digest(m.bytes_of(item)))

    def damaged(d):
        image = Image.open(BytesIO(b64decode(d["focus"])))
        image.putpixel((0, 0), image.getpixel((0, 0)) ^ 1)
        f = BytesIO()
        image.save(f, "PNG")
        return rewrite(d, focus=m.encode(f.getvalue()), raster=m.digest(f.getvalue()))

    assert data["previous"]["kind"] == "bookmark"
    d = data["previous"]["data"]

    def vary(x):
        return dict(**{**data, "previous": dict(kind="bookmark", data=x)})

    bad = dict(
        transpose={**data, "question": data["page"], "page": data["question"]},
        other={**data, "page": _input(b64decode(d["query"]))},
        mass=vary(damaged(d)),
        query=vary(rewrite(d, query=m.encode(b64decode(d["query"])[:-9]))),
        truncated=vary({k: v for k, v in d.items() if k != "raster"}),
        wrong=vary(rewrite(d, reader="different")),
    )
    for k, x in bad.items():
        try:
            w.inputs(x)
        except w.BadInput:
            continue
        raise AssertionError(k)
    return sorted(bad)


def measured(f, *args):
    start = perf_counter()
    value = f(*args)
    return value, perf_counter() - start


def receipt(step, page):
    orig, reply = step.output.packets()
    action = step.output
    answer = m.digest(reply.payload)
    origin = m.digest(orig.payload)
    book = m.capture(step, page, RELEASE)
    q = step.observation.question
    # Require lossless handoff of the actual previous query and its question suffix.
    state = m.restore(m.load_bytes(m.bytes_of(book)), page, RELEASE)
    assert state.context == q.strip_labels() and len(state.question) == step.question
    return dict(
        start=action.left,
        stop=action.right,
        slot=action.word,
        answer=answer,
        origin=origin,
        used=bool(step.previous),
        prior=float(action.probability),
        combined=step.combined,
        question=step.question,
        n=int(book["n"]),
        query=book["check"],
        focus=book["raster"],
        distribution=book["distribution"],
    ), book


def representation(r):
    a = r["memory"]
    assert r["native"] and r["release"] == RELEASE and r["reader"] == "english"
    where = r["locations"]
    assert len(where) == int(a["slot"] is None)
    if where:
        assert where[0]["kind"] == r["action"] == "quote"
    else:
        assert r["action"] == ("declined" if a["slot"] == m.UNKNOWN else "learned")
    strip = r["strips"]
    for ident, encoded in r["blobs"].items():
        assert m.digest(b64decode(encoded, validate=True)) == ident
    for x in strip.values():
        assert x["png"] in r["blobs"] and x["packet"] in r["blobs"]
    return dict(
        start=where[0]["start"] if where else None,
        stop=where[0]["stop"] if where else None,
        slot=a["slot"],
        answer=strip["answer"]["packet"],
        origin=strip.get("original", strip["answer"])["packet"],
        used=r["used_previous"],
        prior=r["mass"],
        png=strip["answer"]["png"],
        page=strip["page"]["packet"],
        suffix=strip["question"]["packet"],
        query=r["bookmark"]["check"],
        focus=r["bookmark"]["raster"],
        distribution=r["bookmark"]["distribution"],
    )


IDENTITY = ("start", "stop", "slot", "answer", "origin")
EXACT = (*IDENTITY, "used", "query", "focus", "distribution")


def trial(desk, request, compact):
    w.READERS["english"]["compact"] = compact
    d, elapsed = measured(desk.answer, request)
    v = representation(d)
    rec = dict(actual=v, seconds=elapsed, trace=d["memory"], warm=d["warm_s"])
    return d, rec


def handoff(d):
    item = m.load_bytes(m.bytes_of(d["bookmark"]))
    return dict(kind="bookmark", data=item)


def match(before, after, fields):
    return all(before[k] == after[k] for k in fields)


def page_trials(desk, index, page, queries, checked):
    call, elapsed = (None, None)
    why = "absent"
    if page is not None:
        try:
            call, elapsed = measured(desk.engine.open, page)
        except ValueError as err:
            why = type(err).__name__
    if call is None:
        for order in range(len(queries)):
            yield dict(index=index, order=order, reason=why)
        return
    src = _input(page)
    key = m.source(src)
    previous = exact = again = None
    for order, q in enumerate(queries):
        tag = dict(index=index, order=order, page_sha=m.digest(page))
        try:
            step, dt = measured(call.ask, q)
        except ValueError as err:
            call.reset()
            previous = exact = again = None
            yield dict(**tag, reason=type(err).__name__)
            continue
        target, b = receipt(step, key)
        request = dict(
            mode="lens",
            reader="english",
            page=src,
            question=_input(q),
            previous=previous,
        )
        if previous is not None and not checked:
            checked.extend(controls(request))
        compressed, recovered = None, None
        # Alternate order. Both workflows get a fresh request and separate serialized input.
        for compact in [True, False] if (order + index) % 2 else [False, True]:
            result, stat = trial(
                desk, {**request, "previous": previous if compact else exact}, compact
            )
            stat["same"] = (
                match(target, stat["actual"], EXACT) and result["bookmark"] == b
            )
            if compact:
                compressed, small = result, stat
            else:
                recovered, full = result, stat
        assert full["trace"]["route"] == ("recovered" if exact else "first")
        assert small["trace"]["route"] in (
            ("certified", "recovered") if previous else ("first",)
        )
        assert bool(previous) == bool(exact) == bool(again)
        single = None
        if again is not None:
            _, single = trial(desk, {**request, "previous": again}, False)
            assert single["trace"]["route"] == "replayed"
            single["same"] = match(target, single["actual"], IDENTITY)
        pixels = (
            compressed["strips"] == recovered["strips"]
            and compressed["blobs"] == recovered["blobs"]
        )
        prior = target["prior"]
        yield dict(
            **tag,
            target=target,
            open=elapsed if order == 0 else None,
            live=dt,
            same_pixels=pixels,
            compact=small,
            forced=full,
            replay=single,
            delta_small=abs(small["actual"]["prior"] - prior),
            delta_forced=abs(full["actual"]["prior"] - prior),
            bookmark_bytes=len(m.bytes_of(b)),
            image_bytes=len(b64decode(b["focus"])),
            query_bytes=len(b64decode(b["query"])),
            raw_bytes=b["n"] * 8,
        )
        previous, exact = handoff(compressed), handoff(recovered)
        again = _input(
            b64decode(recovered["blobs"][recovered["strips"]["question"]["packet"]])
        )


def describe(values):
    return (
        dict(
            median=median(values),
            total=sum(values),
            minimum=min(values),
            maximum=max(values),
        )
        if values
        else None
    )


def summary(rows):
    keep = [r for r in rows if "target" in r]
    follow = [r for r in keep if r["replay"] is not None]
    assert (
        keep
        and follow
        and len({r["index"] for r in rows}) == 24
        and len(set((r["index"], r["order"]) for r in rows)) == len(rows)
    )
    return dict(
        pages=len({r["index"] for r in keep}),
        requests=len(rows),
        available=len(keep),
        unavailable=dict(Counter(r["reason"] for r in rows if "reason" in r)),
        follow=len(follow),
        previous=sum(r["target"]["used"] for r in keep),
        slot=sum(r["target"]["slot"] is not None for r in keep),
        routes=dict(Counter(r["compact"]["trace"]["route"] for r in keep)),
        live_seconds=describe([r["live"] for r in keep]),
        open_seconds=describe([r["open"] for r in keep if r["open"] is not None]),
        timings={
            k: describe([r[k]["seconds"] for r in follow])
            for k in ("compact", "forced", "replay")
        },
        bytes={
            k: describe([r[k + "_bytes"] for r in keep])
            for k in ("bookmark", "image", "raw", "query")
        },
        length={
            k: describe([r["target"][k] for r in keep])
            for k in ("question", "combined", "n")
        },
        max_forced=max(r["delta_forced"] for r in keep),
        max_small=max(r["delta_small"] for r in keep),
        exact=sum(r["forced"]["same"] for r in keep),
        compact=sum(r["compact"]["same"] for r in keep),
        pixels=sum(r["same_pixels"] for r in keep),
        replay_changed=sum(not r["replay"]["same"] for r in follow),
        replay_distribution_changed=sum(
            r["replay"]["actual"]["distribution"] != r["target"]["distribution"]
            for r in follow
        ),
        focus_effect=sum(r["forced"]["trace"]["changed_choice"] for r in follow),
    )


def main(arch_pin, ms_pin):
    tick, b = s.begin(
        STAGE,
        s.R / "requests.py",
        s.R / "archive.py",
        s.path("archive"),
        sheets.path("result"),
        sheets.R / "study.py",
        s.E / "mark_sheet.py",
        s.E / "visual_memory.py",
        s.E / "glyphs.py",
        s.E / "day" / "workbook.py",
        s.E / "follow_page.py",
        s.E / "direct_reader.py",
        s.E / "direct_release.py",
        "tests/test_visual_memory.py",
        c.BASE / "direct-reader" / "english.json",
    )
    a = s.read("archive", arch_pin)
    assert (
        archive.summary(list(c.consume(s.W / archive.ROWS, a["files"][archive.ROWS])))
        == a["results"]
    )
    ms = sheets.read("result", ms_pin)
    import torch

    torch.set_num_threads(1)
    from equisymbol.direct_release import MODELS

    assert c.sha(c.BASE / "direct-reader" / "english.json") == MODELS["english"]
    w.READERS["english"] = dict(
        pin=RELEASE, previous=True, bookmark=True, compact=False
    )
    w.workbook_models.REUSE = ms["qualified"]
    desk = w.Desk()
    with torch.inference_mode():
        loaded, seconds = measured(desk.load, "english")
        assert loaded and desk.engine.mode == "motion"
        ledger = []
        checked = []
        for idx, picture, questions in load_rows():
            ledger.extend(page_trials(desk, idx, picture, questions, checked))
            print("page", idx, len(ledger), flush=True)
    files = {LEDGER: c.rows(s.W / LEDGER, ledger)}
    z = summary(ledger)
    assert (
        summary(list(c.consume(s.W / LEDGER, files[LEDGER]))) == z and len(checked) == 6
    )
    full = z["available"] == z["exact"] and z["max_forced"] == 0
    compact = full and a["eligible"] and z["available"] == z["compact"] == z["pixels"]
    s.finish(
        STAGE,
        tick,
        b,
        files=files,
        model=RELEASE,
        direct=MODELS["english"],
        reuse=ms["qualified"],
        warmup_s=seconds,
        rejected=checked,
        results=z,
        archive=arch_pin,
        sheets=ms_pin,
        verified=full,
        eligible=compact,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
