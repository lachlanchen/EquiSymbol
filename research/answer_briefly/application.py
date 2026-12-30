"""Confirm all admitted short-response paths with the first three original questions."""

from __future__ import annotations
import json
import sys
from zipfile import ZipFile
from playwright.sync_api import sync_playwright
from equisymbol.document_eye import conversation
from research.reading_conversation import browser as b
from research.reading_paper.browser import server
from . import questions as q, emit, study as s
from .study import c

SOURCES = (
    s.R / "application.py",
    s.R / "questions.py",
    s.R / "emit.py",
    s.S / "room.py",
    s.S / "room.js",
    s.S / "room.css",
    s.S / "room.html",
    s.S / "brief_answer.py",
    s.S / "conversation.py",
    "ilm_client.py",
    "tools/ilm",
    "research/reading_conversation/browser.py",
)


def cases(check):
    verification = c.read(s.path("check"), check)
    result = c.read(s.path("result"), verification["result"])
    seal = c.read(s.path("seal"), result["seal"])
    byarm = c.read(s.path("responses"), seal["responses"])
    deck = c.read(s.path("questions"), byarm["source"])
    assert deck["archive"] == s.ARCHIVE and seal["source"] == byarm["source"]
    assert verification["observations"] == 1728 and verification["groups"] == 96
    # Reopen the original request files by content. The new application files
    # are intentionally different and belong to the delivery record.
    selected = list(s.rows(deck, q.ROWS))[:3]
    assert [v["lang"] for v in selected] == list(s.LANGS)
    paths = s.file(deck, q.PICS)
    with ZipFile(s.file(byarm, emit.name(0))) as z:
        calls = json.loads(z.read("index.json"))["calls"]
    options = result["decision"]

    def ok(x):
        return options[x]["eligible"]

    for row, ref in zip(selected, calls, strict=True):
        assert row["ordinal"] == ref["ordinal"] and row["group"] == 0
        with ZipFile(paths) as archive:
            if ok("short"):
                arm = "symbols" if ok("symbols") else "short"
                yield row, ref, arm, row["question"], "text"
            if ok("print"):
                arm = "combined" if ok("combined") else "print"
                png = archive.read(row["photo"])
                assert c.digest(png) == row["photo"]
                yield row, ref, arm, png, "file"


def main(pid, check):
    t, bindings = s.begin("application", *SOURCES)
    folder = s.W / "application"
    folder.mkdir(mode=0o700, exist_ok=False)
    issues = []
    observations = []
    before = server(pid, False)
    with sync_playwright() as p:
        app = p.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for small in [False, True]:
                tab = b.open_tab(app, issues, small)
                for i, (row, ref, arm, value, kind) in enumerate(cases(check)):
                    old = next(x for x in ref["observations"] if x["arm"] == arm)
                    assert not old["failed"]
                    expected = old["record"]
                    if kind == "file":
                        path = folder / (row["photo"] + ".png")
                        if not path.exists():
                            path.write_bytes(value)
                        assert path.read_bytes() == value
                        value = path
                    raw, images = b.issue(tab, value, kind=kind, mode="short")
                    response = raw["record"]
                    assert response["mode"] == "short" and not raw.get("continuation")
                    conversation.replay(
                        response, {k: images[k] for k in conversation.CORE}
                    )
                    for k in (
                        "route",
                        "instruction",
                        "question",
                        "proposal",
                        "projection",
                        "prompt_sha256",
                        "positions",
                        "planes",
                        "answer",
                        "rectangles",
                        "sha256",
                    ):
                        assert response[k] == expected[k], (row["ordinal"], arm, k)
                    shot = folder / f"view-{int(small)}-{i}.png"
                    b.capture(tab, shot)
                    observations.append(
                        dict(
                            layout="phone" if small else "desktop",
                            source=row["ordinal"],
                            arm=arm,
                            route=response["route"],
                            question=response["prompt_sha256"],
                            answer=response["sha256"]["written.eqg"],
                            image=response["sha256"]["written.png"],
                            stop=response["answer"]["stop"],
                            screen=c.sha(shot),
                        )
                    )
                tab.close()
        finally:
            app.close()
    assert not issues and before == server(pid, False) and observations
    s.finish(
        "application", t, bindings, check=check, verified=True, examples=observations
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
