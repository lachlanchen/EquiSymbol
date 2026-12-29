"""Inspect an actual two-page question, the stored glyphs and a same-source follow-up."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from PIL import Image
from playwright.sync_api import sync_playwright

import ilm_client as cli
from equisymbol.document_eye import pages, library
from equisymbol import language
from research.long_documents.encode import picture
from research.reading_conversation import browser, integration
from research.document_eye import check_local as previous
from . import study as u
from .study import c

STAGE = "application"
QUESTIONS = (
    "How long did base training take and how many seconds did the reading fit take?",
    "Which GPU was used for both?",
)
EXPECTED = ("1.68", "459.8")


def verify(record):
    """Independently re-render every claimed cut in its actual original order."""
    note = record["citation"]
    assert note["pdf"] == previous.PRINT and record["page"]["rgb"] == note["rgb"]
    with library.pdf(previous.ARTICLE.read_bytes()) as book:
        assert note["count"] == len(book)
        numbers = note["numbers"]
        assert len(numbers) == 2 and numbers[0] == note["number"] < numbers[1] <= len(
            book
        )
        a, b = note["sheets"]
        w = max(a["box"][2], b["box"][2])
        h = max(a["box"][3], b["box"][3])
        canvas = Image.new("RGB", (w, h), "white")
        for idx, item in zip(numbers, (a, b), strict=True):
            pic = library.render(book, idx - 1)
            assert pages.identity(pic) == item["rgb"]
            canvas.paste(pic, tuple(item["box"]))
        assert pages.identity(canvas) == note["rgb"]


def facts(reply):
    r = reply.record
    verify(r)
    assert "discuss" == r["mode"]
    assert reply.summary()["pages"] == r["citation"]["numbers"]
    return dict(
        answer=reply.text,
        stop=reply.stop,
        complete=reply.complete,
        receipt=integration.certify(reply),
        pages=reply.summary()["pages"],
        display=c.digest(reply.picture) if reply.picture else None,
    )


def installed(folder):
    call = subprocess.run(
        [
            str(integration.EXECUTABLE),
            QUESTIONS[0],
            "--mode",
            "discuss",
            "--document",
            str(previous.ARTICLE.absolute()),
            "--pages",
            "4",
            "3",
            "--follow",
            QUESTIONS[1],
            "--out",
            "portable",
        ],
        capture_output=True,
        text=True,
        cwd=folder,
        timeout=420,
    )
    assert call.returncode in (0, 3), call.stderr[:180]
    result = []
    for j, line in enumerate(call.stdout.splitlines()):
        reply = integration.saved(folder / "portable" / f"{j+1:02d}")
        result.append(facts(reply))
        assert json.loads(line)["pages"] == [3, 4]
    assert len(result) == 2
    return result


def compare(client):
    manual = client.ask(QUESTIONS[0], previous.ARTICLE, mode="discuss", spread=[3, 4])
    second = client.follow(QUESTIONS[1])
    assert second.record["citation"] == manual.record["citation"]
    auto = []
    for rule in ("two", "pair"):
        q = client.ask(QUESTIONS[0], previous.ARTICLE, mode="discuss", spread=rule)
        r = q.record["citation"]["rank"]
        assert r["method"] == "picture_" + rule
        assert r["question"] == pages.identity(picture(QUESTIONS[0]))
        # The question reader and the dialogue writer lay out the same words
        # with different atlases. Verify both independent visual projections.
        assert q.record["question"]["rgb"] == pages.identity(
            language.see(QUESTIONS[0]).read().picture()
        )
        auto.append(
            dict(
                **facts(q), method=r["method"], reused=r["reused"], seconds=r["seconds"]
            )
        )
    return [facts(manual), facts(second)], auto


def visible(tab, folder):
    tab.locator("#page").set_input_files(previous.ARTICLE)
    tab.locator("#spread").select_option("manual")
    tab.locator("#number").fill("4")
    tab.locator("#second").fill("3")
    seen = []
    for j, t in enumerate(QUESTIONS):
        tab.locator("#words").fill(t)
        reply, assets = browser.click(tab, fresh=j == 0)
        r = reply["record"]
        verify(r)
        assert r["citation"]["numbers"] == [3, 4]
        label = tab.locator("#where").inner_text()
        assert "3" in label and "4" in label
        seen.append(facts(cli._checked(reply)))
        assert c.digest(assets["written.png"]) == seen[-1]["display"]
        if j == 0:
            browser.capture(tab, folder)
    return seen


def main():
    t, bind = u.begin(
        STAGE,
        u.R / "browse.py",
        c.check(previous.ARTICLE, previous.PRINT),
        "ilm_client.py",
        "equisymbol/language.py",
        "research/long_documents/encode.py",
        "tools/ilm-read",
        "tools/ilm",
        "research/reading_conversation/browser.py",
        "research/reading_conversation/integration.py",
        "research/reading_conversation/layout.py",
        *(
            u.S / k
            for k in [
                "room.py",
                "room.js",
                "room.html",
                "room.css",
                "spread.py",
                "spread_index.py",
                "open_pdf.py",
                "conversation.py",
            ]
        ),
    )
    client = cli.Reader()
    cap = client.capabilities()
    assert cap["spread"] and cap["search_pdf"]
    manual, auto = compare(client)
    issues = []
    screenshots = {}
    with TemporaryDirectory(dir=u.W) as tmp:
        unit = Path(tmp)
        public = installed(unit)
        assert manual == public
        with sync_playwright() as pw:
            app = pw.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-background-networking",
                    "--disable-dev-shm-usage",
                ],
            )
            try:
                for mobile in (False, True):
                    tab = browser.open_tab(app, issues, mobile)
                    name = "phone.png" if mobile else "two-pages.png"
                    replies = visible(tab, unit / name)
                    assert [r["display"] for r in replies] == [
                        r["display"] for r in manual
                    ]
                    assert [r["stop"] for r in replies] == [r["stop"] for r in manual]
                    screenshots[name] = c.sha(unit / name)
                    tab.close()
            finally:
                app.close()
        assert issues == [], issues
        for name, digest in screenshots.items():
            with (u.A / name).open("xb") as file:
                file.write((unit / name).read_bytes())
            c.check(u.A / name, digest)
    u.publish(
        STAGE,
        t,
        bind,
        questions=list(QUESTIONS),
        expected_values=list(EXPECTED),
        sources=previous.PRINT,
        manual=manual,
        automatic=auto,
        screenshots=screenshots,
        same_display_and_stop=["client", "command", "browser", "mobile"],
        requests=10,
    )


if __name__ == "__main__":
    main()
