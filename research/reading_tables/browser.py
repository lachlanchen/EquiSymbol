"""Test the browser using the first directory screenshot of each language."""

from time import perf_counter

from research.ready_studio import workspace as client
from research.field_studio import installed, browser
from . import study as s
from .study import c


def inspect(pg, expected):
    start = perf_counter()
    with pg.expect_response(lambda x: x.url.endswith("/read")) as record:
        pg.click("#run")
    pg.locator("#run:enabled").wait_for()
    seconds = perf_counter() - start
    answer = record.value.json()
    assert "error" not in answer, answer.get("error")
    trace = answer["trace"]
    assert trace["path"] == "table" and not trace["writer_loaded"]
    assert (
        trace["status"] == expected["trace"]["status"]
        and trace["table"]["index"] == expected["trace"]["table"]["index"]
    )
    for field, view in [
        ("input", "source"),
        ("question", "question"),
        ("answer", "answer"),
        ("citation", "citation"),
    ]:
        raw = answer.get(view)
        assert (c.digest(client.packet(raw)) if raw else None) == expected[
            "streams"
        ].get(field), field
    pg.locator("#table-result td").first.wait_for(state="attached")
    if answer["answer"]:
        client.authentic(answer)
        assert pg.locator("#table-result td.table-cell").count() == 1
        assert (
            pg.locator("#table-result td.table-cell").text_content()
            == answer["answer"]["text"]
        )
    else:
        assert (
            trace["status"] == "declined"
            and pg.locator("#table-result .warn").is_visible()
        )
    assert pg.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
    )
    return answer, dict(
        source=expected["streams"]["input"],
        answer=expected["streams"].get("answer"),
        index=trace["table"]["index"],
        status=trace["status"],
        seconds=seconds,
        reused=trace.get("reused_image"),
    )


def check_page(pg, page, sample, lang, trial):
    effects = {}
    prior = None
    for typ in ["picture", "reopened", "typed"]:
        pg.click("#clear")
        pg.click("#table-action")
        assert pg.locator("#layout").input_value() == "table"
        hint = pg.locator("#tip").text_content()
        assert ("Experimental" in hint or "实验功能" in hint) == trial
        if typ == "picture":
            key = page["screen"]
            client.upload(
                pg, "list.png", c.check(s.W / (key + ".png"), key).read_bytes()
            )
        elif typ == "reopened":
            client.upload(pg, "list.eqr", prior)
        else:
            pg.fill("#p-text", page["text"])
        seen = []
        for i, (photo, typed, question) in enumerate(sample):
            pg.fill("#q-text", question)
            reply, measured = inspect(pg, typed if typ == "typed" else photo)
            seen.append(measured)
            if i == 0 and typ == "picture":
                prior = client.packet(reply["source"])
                pg.locator("#table-result details").evaluate("d=>d.open=true")
                pg.locator("#table-result").scroll_into_view_if_needed()
                shot = pg.screenshot(animations="disabled", full_page=True)
                name = f"browser-{lang}.png"
                f = s.W / name
                if not f.exists():
                    c.install(f, lambda out: out.write(shot))
                effects["screenshot"] = name
            trace = reply["trace"]
            assert bool(trace["picture"]) == (typ == "picture")
            assert trace["reused_image"] == (typ == "picture" and i != 0)
        effects[typ] = seen
        print("UI", lang, typ, len(seen), flush=True)
    # Download the reader's first actual answer, then read the saved glyphs as a new document.
    for photo, _, question in sample:
        if "answer" in photo["streams"]:
            pg.click("#clear")
            pg.click("#table-action")
            client.upload(pg, "active.eqr", prior)
            pg.fill("#q-text", question)
            reply, _ = inspect(pg, photo)
            packet = client.authentic(reply)
            with pg.expect_download() as download:
                pg.locator("#result .controls button").first.click()
            saved = download.value.path().read_bytes()
            assert saved == packet
            pg.click("#clear")
            pg.click('[data-mode="read"]')
            pg.select_option("#layout", "rows")
            client.upload(pg, "returned.eqr", saved)
            back = client.send(pg)
            assert client.packet(back["source"]) == saved
            effects["reopened_answer"] = c.digest(saved)
            break
    pg.click("#clear")
    pg.click("#table-action")
    pg.click("#tabs [data-mode=answer]")
    assert pg.locator("#layout").input_value() == "rows"
    return effects


def visit(exe, samples, trial, expected):
    metrics = {}
    result = {}
    with client.actual(exe, metrics) as (br, url, _):
        for i, (page, cases) in enumerate(samples):
            lang = ("en", "zh")[i]
            with client.page(br, url, lang, metrics) as pg:
                browser.menu(pg, installed.ACTIVE)
                result[lang] = check_page(pg, page, cases, lang, trial)
                _, quick = client.simple(pg, i)
                prior = expected["quick"][lang]
                assert all(quick[k] == prior[k] for k in ("reused", "bounds", "text"))
                result[lang]["quick"] = dict(
                    bounds=quick["bounds"], seconds=quick["quick_seconds"]
                )
    assert metrics["closed"] and metrics["local_requests"] and not metrics["cuda"]
    return result, metrics
