"""Exercise released reading actions in the same tab as the visual writer."""

from base64 import b64decode
from pathlib import Path
from zipfile import ZipFile
import json
import sys
from playwright.sync_api import sync_playwright

from equisymbol.document_eye import field_station, field_release
from research.reading_conversation import browser as ui
from research.book_history.browse import blobs
from . import serve, native, study as f
from .study import c

STAGE = "browser"


def eligible(choice, rows, answers):
    seen = set()
    found = set()
    for index, (q, r) in enumerate(zip(rows, answers, strict=True)):
        slot = (q["edition"], q["task"])
        if not field_station.qualified(choice, q["task"], q["edition"]):
            continue
        if q["face"] != "normal":
            continue
        if slot in found:
            continue
        available = r["routes"]["book"]["arms"]["agreement"]["packet"] is not None
        if slot not in seen or available:
            yield index
            seen.add(slot)
            if available:
                found.add(slot)
    assert seen and found == seen


def try_wrong_action(tab):
    record = dict(
        room="new",
        mode="date",
        question=dict(kind="text", value="word"),
        scope=dict(edition="jin-root"),
    )
    response = tab.request.post(
        ui.ROOT + "read",
        headers={"Origin": ui.ROOT[:-1], "Content-Type": "application/json"},
        data=json.dumps(record),
    )
    assert response.status == 400 and response.json()["error"] == "input"


def visible(tab, card, files, r):
    info = r["citation"]
    if not info:
        assert card.locator(".warning").first.is_visible()
        return
    assert str(info["number"]) in tab.locator("#where").text_content()
    assert info["book"] in tab.locator("#where").text_content()
    assert b64decode(blobs(tab.locator("#sample"))[0]) == files["original.png"]
    photos = [files[k] for k in ("heading.png", "label.png") if k in files]
    assert [b64decode(x) for x in blobs(card.locator(".history-line img"))] == photos
    if r["output"]["tag"] is not None:
        assert r["output"]["tag"]["text"] in card.text_content()
    with tab.expect_download() as transfer:
        card.locator('.actions a[download="answer.eqg"]').first.click()
    data = transfer.value
    assert (
        data.suggested_filename == "answer.eqg"
        and Path(data.path()).read_bytes() == files["answer.eqg"]
    )
    data.delete()


def measure(window, delivery, folder, issues):
    main, meta, tasks, cases, packets = serve.load(delivery["check"])
    report = f.get("check", delivery["check"])
    ledger = f.rows(delivery, serve.LOG)
    rows = []
    follow = None
    tab = ui.open_tab(window, issues)
    with ZipFile(f.private(main, native.MEDIA)) as bank:
        for i in eligible(report["decision"], tasks, cases):
            q = tasks[i]
            tab.locator("#reset").click()
            tab.locator("#action").select_option(q["task"])
            tab.locator("#dictionary").select_option(q["edition"])
            assert not tab.locator("#suggest").is_checked()
            tab.locator("#suggest").check()
            tab.locator("#words").fill(q["question"])
            result, files = ui.click(tab, fresh=True)
            key = serve.match(result, cases[i], packets, bank)
            assert ledger[i]["admitted"] and key == ledger[i]["sha"]
            frame = folder / f"case-{i}.png"
            ui.capture(tab, frame)
            card = tab.locator("article").last
            r = result["record"]
            assert r["suggestion"] is True and r["search"] == "agreement"
            assert card.locator(".approximation").is_visible()
            visible(tab, card, files, r)
            rows.append(
                dict(query=i, sha=key, elapsed=result["seconds"], frame=c.sha(frame))
            )
            if r["citation"] and follow is None:
                card.locator(".discuss-page").click()
                assert tab.locator("#action").input_value() == "discuss"
                tab.locator("#words").fill(
                    "Please read one complete English dictionary headword on this page."
                )
                answer, marks = ui.click(tab, fresh=True)
                assert (
                    answer["record"]["page"]["rgb"] == r["citation"]["rgb"]
                    and "page.png" in marks
                )
                cite = answer["record"]["citation"]
                assert all(
                    cite[key] == r["citation"][key]
                    for key in ("number", "book", "pdf", "rgb")
                )
                assert cite["book"] in tab.locator("#where").inner_text()
                follow = dict(
                    address=i,
                    pixels=r["citation"]["rgb"],
                    answer=c.save(folder / "reply.json", answer),
                    elapsed=answer["seconds"],
                    stop=answer["record"]["answer"]["stop"],
                )
    assert follow is not None
    try_wrong_action(tab)
    return dict(
        responses=len(rows),
        records=c.save(folder / "responses.json", rows),
        handoff=c.save(folder / "handoff.json", follow),
        matched=True,
        refused=1,
        seconds=sum(r["elapsed"] for r in rows),
        handed_s=follow["elapsed"],
    )


def main(pin):
    t, bind = f.begin(
        STAGE,
        f.path("delivery"),
        f.R / "browse.py",
        f.R / "serve.py",
        ui.__file__,
        "research/book_history/browse.py",
        "tools/ilm",
        *(
            f.S / n
            for n in (
                "field_station.py",
                "field_policy.py",
                "field_accept.py",
                "field_release.py",
                "citation.py",
                "room.py",
                "room.js",
                "room.html",
                "room.css",
            )
        ),
    )
    delivery = f.get("delivery", pin)
    assert delivery["verified"] and delivery["check"] == field_release.RECOUNT
    folder = f.W / "browser"
    folder.mkdir(mode=0o700)
    issues = []
    with sync_playwright() as pw:
        window = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            data = measure(window, delivery, folder, issues)
        finally:
            window.close()
    assert not issues, issues
    f.publish(STAGE, t, bind, delivery=pin, **data)


if __name__ == "__main__":
    main(*sys.argv[1:])
