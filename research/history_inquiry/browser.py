"""Replay the 48 illustrated inquiries in the complete local application."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from playwright.sync_api import sync_playwright

import ilm_client as client
from equisymbol.document_eye import pages
from research.book_history import browse as plates
from research.reading_conversation import browser as ui

from . import questions, seal, study as t
from .study import c


AUDIT = "8c88825d59f18c92568e89a4a91490288398001cff5fd05d310c5d529295781e"
PLAN = "1e93ff8f2084d86dbdf1b29c7d45eec0d64a6ca33dece7a2287fe78420311672"
MODE = "inquiry"


def materials():
    audit = t.read("check", AUDIT)
    report = t.read("result", audit["result"])
    closed = t.read("seal", report["seal"])
    w = t.read("write", closed["write"])
    rows, q, roster = seal.archive(w)
    refs = c.read(t.file(q, "review.json"), questions.KEY)
    assert len(refs) == len(rows) == len(roster) == 48
    return rows, refs, t.file(q, questions.PRINT)


def compare(a, row):
    number = row["addresses"]["pictured"]
    previous = row["actual"][str(number)]
    rec = a.record
    assert rec["mode"] == MODE
    source = previous["address"]
    note = rec["citation"]
    assert note["rank"]["method"] == "picture"
    assert note["number"] == number and note["id"] == row["edition"]
    assert note["count"] == source["count"] == note["rank"]["examined"]
    assert note["original"] == source["pdf"]
    assert note["book"] == source["book"]
    assert note["writer_rgb"] == source["rgb"]
    with Image.open(BytesIO(a.files["original.png"])) as sheet:
        assert pages.identity(sheet) == note["rgb"]
        assert pages.identity(sheet.convert("RGB")) == source["rgb"]
    assert rec["illustrations"] == previous["plate"]
    original = previous["written"]
    actual = rec["written"][MODE]
    assert original["question"] == row["queries"]["standard"]["query"]
    assert original["view"] == source["rgb"]
    for name in (
        "question",
        "view",
        "answer",
        "grids",
        "budget",
        "writer",
        "page_positions",
        "prompt_positions",
        "question_positions",
    ):
        assert actual[name] == original[name], (row["i"], name)
    for name, sha in original["files"].items():
        assert c.digest(a.files[MODE + "-" + name]) == sha
    if previous["plate"]:
        assert all(
            c.digest(a.files[k]) == v for k, v in previous["plate"]["sha256"].items()
        )
    else:
        assert not any(k in a.files for k in ("history.png", "history.eqg"))
    return dict(
        i=row["i"],
        page=number,
        edition=row["edition"],
        wall_s=a.seconds,
        sheet=note["rgb"],
        marked=bool(rec["illustrations"]),
        answer=original["files"]["written.eqg"],
        stop=a.stop,
    )


def reopen(api, a, text):
    ref = client._reference(a)
    original = a.record["citation"]
    other = api.ask(text, a, mode="extract")
    address = other.record["citation"]
    assert (
        address["rgb"]
        == original["writer_rgb"]
        == other.record["evidence"]["source"]["rgb"]
    )
    assert (
        address["number"] == original["number"] and address["raster"] == ref["raster"]
    )


def rejects(api, text):
    try:
        api.ask(text, mode=MODE)
    except client.ReadingError as e:
        assert str(e).endswith("input")
    else:
        raise AssertionError("Accepted no volume")


def damaged(api, a, text):
    ref = client._reference(a)
    ref["raster"] = "0" * 64
    try:
        api._exchange(
            "/read",
            dict(
                room="new",
                question=client._item(text),
                scope=dict(reference=ref),
                mode="extract",
            ),
        )
    except client.ReadingError as e:
        assert str(e).endswith("input")
    else:
        raise AssertionError("Accepted a changed citation")


def interface(win, issues, row, text):
    tab = ui.open_tab(win, issues, mobile=bool(row["i"]))
    tab.locator("#action").select_option(MODE)
    tab.locator("#edition").select_option(row["edition"])
    tab.locator("#words").fill(text)
    payload, files = ui.click(tab, fresh=True)
    assert not payload["continuation"]
    r = payload["record"]
    check = compare(client._checked(payload), row)
    card = tab.locator("article").last
    if r["illustrations"]:
        plates.verify_visible(
            tab, card, files, dict(r["illustrations"], citation=r["citation"])
        )
    assert card.locator("img").first.is_visible()
    for suffix in ("written.eqg", "written.png"):
        key = MODE + "-" + suffix
        with tab.expect_download() as d:
            card.locator('.actions a[download="' + key + '"]').first.click()
        assert Path(d.value.path()).read_bytes() == files[key]
        d.value.delete()
    assert tab.evaluate("document.documentElement.scrollWidth <= innerWidth")
    card.locator(".discuss-page").click()
    assert tab.locator("#action").input_value() == "discuss"
    tab.close()
    return check


def main():
    stage = "workstation"
    start, bindings = t.begin(
        stage,
        c.check(t.A / "application.md", PLAN),
        c.check(t.path("check"), AUDIT),
        t.R / "browser.py",
        t.R / "seal.py",
        "ilm_client.py",
        "research/book_history/browse.py",
        "research/reading_conversation/browser.py",
        *(
            t.S / name
            for name in (
                "room.py",
                "room.css",
                "room.js",
                "room.html",
                "pictured_history.py",
                "inquiry.py",
                "citation.py",
                "session.py",
            )
        ),
    )
    rows, refs, path = materials()
    api = client.Reader()
    cap = api.capabilities()
    assert set(cap["inquiry"]) == set(t.BOOKS)
    rejects(api, refs[0]["question"])
    calls = []
    with ZipFile(path) as bank:
        for i, (row, ref) in enumerate(zip(rows, refs, strict=True)):
            assert i == row["i"] == ref["ordinal"]
            text = ref["question"]
            png = bank.read(f"{i}/standard.png")
            a, b = [api.ask(q, mode=MODE, edition=row["edition"]) for q in (png, text)]
            calls.append(dict(photo=compare(a, row), text=compare(b, row)))
            assert a.files == b.files and not api.can_follow
            reopen(api, b, text)
            if not i:
                damaged(api, b, text)
            print(i + 1, "matched", flush=True)
    issues = []
    with sync_playwright() as pw:
        win = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            examples = [
                interface(win, issues, rows[i], refs[i]["question"]) for i in (0, 24)
            ]
        finally:
            win.close()
    assert not issues
    t.publish(
        stage,
        start,
        bindings,
        queries=len(rows),
        calls=calls,
        presentations=examples,
        missing_edition_rejected=True,
        changed_reference_rejected=True,
        references_reopened=len(rows),
        audit=AUDIT,
    )


if __name__ == "__main__":
    main()
