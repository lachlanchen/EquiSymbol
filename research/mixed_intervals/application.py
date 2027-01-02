"""Evaluate a fixed interval layer through the local viewer, preserving every answer."""

import os
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from equisymbol.glyph_studio import profile
from . import study as s
from .study import c

SPEC = "39789b15e098be388a09a5b41828364d864aa1d032df7bf1ab2882d1caa89e5a"
LAST = "e3066dfacba79f312176a507b95cbe276527dda882a30fa157cce987f6df2f9f"
ABSENT = {"en": "When does the east gate open?", "zh": "東門在星期幾開放？"}


def open_set(pin, install):
    from research.field_studio import trial
    from research.mixed_quotes import study as old
    from equisymbol.mixed_intervals import studio

    checked = s.read("check", pin)
    grade = s.read("grade", checked["grade"])
    emitted = s.read("emit", grade["emit"])
    fitted = s.read("fit", emitted["fit"])
    assert checked["eligible"] == grade["eligible"] == all(grade["criteria"].values())
    assert checked["scores"] == 6760 and checked["pages"] == 676
    assert studio.STATE == fitted["files"]["read.safetensors"]
    s.file(fitted, "read.safetensors")
    earlier = old.read("application", LAST)
    old_browser = c.read(trial.E / "installed.json", install)
    assert old_browser["verified"] and old_browser["service"]["closed"]
    previous = c.read(trial.E / "trial.json", old_browser["trial"])
    assert previous["enabled"] == studio.release.ACTIVE.flags() and previous["verified"]
    c.verify(old_browser["bindings"])
    c.verify(previous["bindings"])
    extras = [
        *map(Path, previous["bindings"]),
        c.check(trial.E / "installed.json", install),
        c.check(s.A / "application.md", SPEC),
        c.check(old.path("application"), LAST),
        c.check(s.path("check"), pin),
        c.check(s.path("grade"), checked["grade"]),
        c.check(s.path("emit"), grade["emit"]),
        c.check(s.path("fit"), emitted["fit"]),
        s.E / "reader.py",
        s.E / "studio.py",
        s.E / "interval.js",
        s.R / "application.py",
        Path("tools/ilm-intervals"),
        Path("tests/test_interval_studio.py"),
        *sorted(Path("equisymbol/mixed_quotes").glob("*.py")),
    ]
    t, b = s.begin("application", *extras, gpu=True)
    return checked, emitted, earlier, t, b


def once(desk, page, question):
    from research.mixed_quotes.examples import typed_check
    from equisymbol.paired_stream import PairedStrip

    x = desk.submit(page, "answer", question, layout="paragraph")
    typed_check(x)
    d = x.report
    assert d["method"] == "interval" and d["writing"]["stop"] == "interval"
    assert d["status"] == "answer" and x.citation.eqr == x.reply.eqr
    assert PairedStrip.loads(x.source.eqr).select(*d["bounds"]).eqr == x.reply.eqr
    assert x.reply.text == d["viewer_text"]
    return x


def repeat(desk, emitted):
    from research.mixed_quotes import study as old, read
    from research.marked_paragraphs import capture
    from . import emit

    trials = 0
    ok = 0
    error = 0.0
    script = 0
    data = old.read("read", s.HELD)
    answers = list(s.rows(emitted, emit.REPLIES))
    times = []
    assert len(answers) == 1352
    with ZipFile(old.file(data, read.PAGES)) as z, ZipFile(
        s.file(emitted, emit.INK)
    ) as calls:
        for i, row in enumerate(answers[:32]):
            trials += 1
            expected = row["arms"]["read"]
            assert (row["ordinal"], row["j"]) == divmod(i, 2)
            if expected["status"] != "answered":
                continue
            photo = capture.get(z, row["page"]).eqr
            q = capture.get(z, row["question"]).eqr
            packet = capture.get(calls, expected["packet"]).eqr
            result = once(desk, photo, q)
            trace = result.report
            times.append(trace["seconds"])
            assert result.source.eqr == photo and result.question.eqr == q
            span = expected["interval"]
            same = (
                trace["bounds"] == [span["start"], span["stop"]]
                and trace["writing"]["stop"] == expected["stop"]
            )
            ok += int(same and result.reply.eqr == packet)
            error = max(
                error, abs(span["probability"] - trace["interval"]["probability"])
            )
            script += int(trace["viewer_text"] != trace["reader_text"])
    assert trials == 32
    return dict(
        requests=trials,
        same=ok,
        probability_error=error,
        different_viewer_labels=script,
        seconds=times,
    )


def matches(x, k, day, box, photo):
    from research.mixed_quotes import examples

    if k == 0:
        return examples.target(x, k, day, box, photo)
    return examples.compact(x.reply.text) == examples.compact(day)


def examples(desk, assets, previous):
    from research.mixed_quotes import examples as demo
    from radial.stream_folio import png

    notes = []
    off = []
    for lang, n, photo, boxes, questions, day in demo.pages():
        base = f"{lang}-{n}"
        assets[base + ".png"] = png(photo)
        assert previous["assets"][base + ".png"] == c.digest(assets[base + ".png"])
        for k, q in enumerate(questions):
            x = once(desk, photo, q)
            y = once(desk, x.source.eqr, x.question.eqr)
            stamp = demo.identity(x)
            stem = base + "-" + str(k)
            for name in ("source", "question", "reply"):
                tag = demo.keep(getattr(x, name).eqr, assets, stem + "-" + name)
                assert (
                    tag
                    == stamp[
                        "answer"
                        if name == "reply"
                        else name
                        if name == "question"
                        else "page"
                    ]
                )
            d = dict(
                name=stem,
                question_text=q,
                wanted=day if k else list(boxes[0]),
                language=lang,
                kind="words" if k else "drawing",
                text=x.reply.text,
                exact=matches(x, k, day, boxes[0], photo),
                repeat=stamp == demo.identity(y),
                interval=x.report["interval"],
                seconds=x.report["seconds"],
                **stamp,
            )
            if n == 0:
                named = demo.ENTRANCE[lang][0].replace("{1}", "A").replace("{2}", "B")
                typed = once(desk, named, q)
                visual = once(desk, photo, demo.question_image(lang, q))
                assert not typed.report.get("picture")
                d["typed"] = dict(
                    text=typed.reply.text,
                    exact=demo.compact(typed.reply.text)
                    == demo.compact(day if k else "A"),
                    **demo.identity(typed),
                )
                d["pictured"] = dict(
                    text=visual.reply.text,
                    exact=matches(visual, k, day, boxes[0], photo),
                    **demo.identity(visual),
                )
            notes.append(d)
        z = once(desk, photo, ABSENT[lang])
        off.append(
            dict(
                name=base,
                text=z.reply.text,
                weight=z.report["interval"]["probability"],
                **demo.identity(z),
            )
        )
    assert len(notes) == 8 and len(off) == 4
    return notes, off


def screen(desk, notes, assets):
    from research.ready_studio import workspace
    from research.studio_ink.browser import file, capture
    from equisymbol.field_studio.interface import serve

    result = {}
    with serve(desk) as host, workspace.sync_playwright() as player:
        url = host.url + "/"
        br = player.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        try:
            for layout, lang in (("desktop", "en"), ("phone", "zh")):
                tests = {}
                with workspace.page(br, url, lang, result) as pg:
                    for k in (0, 1):
                        tag = lang + "-0-" + str(k)
                        item = next(d for d in notes if d["name"] == tag)
                        pg.click("#clear")
                        pg.click('[data-mode="answer"]')
                        file(
                            pg, "p", "notice.png", assets[lang + "-0.png"], "image/png"
                        )
                        pg.locator("#layout").select_option("paragraph")
                        pg.locator("#q-text").fill(item["question_text"])
                        pg.locator("#region-tip").wait_for()
                        answer = workspace.send(pg)
                        pg.locator("#region-summary").wait_for()
                        pg.locator("#location canvas").wait_for()
                        r = answer["trace"]
                        assert (
                            r["writing"]["stop"] == "interval"
                            and r["interval"] == item["interval"]
                        )
                        raw = workspace.authentic(answer)
                        assert (
                            c.digest(raw) == item["answer"]
                            and answer["source"]["sha"] == item["page"]
                        )
                        assert answer["question"]["sha"] == item["question"]
                        assert answer["answer"]["text"] == item["text"]
                        capture(pg, assets, layout + "-" + tag)
                        tests[tag] = workspace.reuse(pg, raw)
                        assert tests[tag] == item["answer"]
                result[layout] = tests
        finally:
            br.close()
    assert result["local_requests"] > 0
    return result


def main(pin, installed):
    profile.enable()
    result, issued, old, t, b = open_set(pin, installed)
    from equisymbol.mixed_intervals import studio
    from equisymbol.field_studio.__main__ import opened
    from research.field_studio.evidence import prior, NOTICES
    from research.field_studio.replay import packet
    from research.answer_runs import study as first
    import torch

    def quick():
        p, q = NOTICES[0]
        a = desk.submit(p, "answer", q, layout="quick-rows")
        assert a.report["method"] == "small"
        return dict(reply=packet(a.reply), bounds=a.report["bounds"])

    assert os.access("tools/ilm-intervals", os.X_OK)
    assets = {}
    meter = first.earlier.energy.energy()
    with opened(studio.features(), studio.Study) as desk:
        brief = quick()
        start = perf_counter()
        earlier = prior(desk)
        body = desk.ready.app.app.base.standard.net
        cold = perf_counter() - start
        rows = repeat(desk, issued)
        print("stream", rows["same"], rows["probability_error"], flush=True)
        notes, missing = examples(desk, assets, old)
        exact = sum(r["exact"] for r in notes)
        replay = sum(r["repeat"] for r in notes)
        print("notices", exact, replay, flush=True)
        web = screen(desk, notes, assets)
        assert earlier == prior(desk) and brief == quick()
        assert body is desk.ready.app.app.base.standard.net
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated(0)
    assert peak <= 18 << 30 and c.cost(t)["wall_s"] < 5400
    assert sum(map(len, assets.values())) < 512 << 20
    store = {}
    (s.A / "studio").mkdir(exist_ok=True)
    for name, raw in assets.items():
        assert Path(name).name == name and name.endswith((".eqr", ".png"))
        store[name] = c.install(s.A / "studio" / name, lambda f: f.write(raw))
        c.check(s.A / "studio" / name, c.digest(raw))
    ok = result["eligible"] and exact == 8 == replay and rows["same"] == 32
    s.finish(
        "application",
        t,
        b,
        board=meter,
        check=pin,
        inputs=LAST,
        installed=installed,
        verified_control=earlier,
        quick=brief,
        cold_controls=cold,
        assets=store,
        transfer=rows,
        notices=notes,
        exact=exact,
        replayed=replay,
        missing=missing,
        web=web,
        parameters=studio.STATE,
        eligible=ok,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
