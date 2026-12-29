"""Use the local screenshot route on two public programmes with changed facts."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright

from equisymbol.document_eye import screen_release, pages
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon, vocabulary
from research.document_eye import examples, browser as earlier
from research.reading_conversation import browser as app, integration
import ilm_client as api
from . import study as t
from .study import c

SPEC = "a1a75168c00d5840286d9ea9070c75ae6f2a028ab1b1664e4d2b9987c5b4afda"
MODE = "screenshot"


def verify(a, case, page):
    r = a.record
    m = r["mode"]
    answer = r["written"][m]
    q = r["evidence"]["question"]["rgb"]
    assert r["system"]["screenshot"]["release"] == screen_release.MANIFEST
    assert q == answer["question"]
    assert (
        pages.identity(pages.photo(page.read_bytes())) == r["evidence"]["source"]["rgb"]
    )
    assert pages.identity(pages.photo(a.files[m + "-view.png"])) == answer["view"]
    assert a.stop == answer["answer"]["stop"]
    for ending in ("decisions.eqg", "written.eqg", "written.png", "view.png"):
        assert c.digest(a.files[m + "-" + ending]) == answer["files"][ending]
    grade = earlier.score(a.text, case["expected"], a.complete, case["numeric"])
    return dict(
        mode=m,
        source=c.sha(page),
        question=q,
        view=answer["view"],
        sha256=r["sha256"],
        stop=a.stop,
        score=grade,
        wall_s=a.seconds,
    )


def same(first, second):
    mode = first.record["mode"]
    assert second.record["mode"] == mode

    def identity(r):
        y = r.record["written"][mode]
        return (
            y["view"],
            y["question"],
            y["answer"]["feedback"],
            r.text,
            r.stop,
            r.complete,
        )

    assert identity(first) == identity(second)
    for k in ("-written.eqg", "-decisions.eqg", "-written.png", "-view.png"):
        assert first.files[mode + k] == second.files[mode + k]


def cli(case, page):
    with TemporaryDirectory() as folder:
        dest = Path(folder) / "reply"
        call = subprocess.run(
            [
                integration.EXECUTABLE,
                case["question"],
                "--document",
                page,
                "--mode",
                MODE,
                "--out",
                dest,
            ],
            timeout=200,
            capture_output=True,
        )
        assert call.returncode in (0, 3), call.stderr[:300]
        return integration.saved(dest)


def main():
    target = "workstation"
    src = examples.DESK / "sources"
    photos = {k: c.check(src / (k + ".png"), v) for k, v in app.CASES.items()}
    tick, b = t.start(
        target,
        c.check(t.A / "desk.md", SPEC),
        t.R / "browser.py",
        c.check(t.path("delivery"), screen_release.DELIVERY),
        Path(examples.__file__).relative_to(Path.cwd()),
        "tools/ilm-read",
        "ilm_client.py",
        *(
            Path(mod.__file__).relative_to(Path.cwd())
            for mod in (app, integration, earlier, app.layout)
        ),
        *photos.values(),
        *(
            t.S / f
            for f in (
                "screen_release.py",
                "specialist.py",
                "room.py",
                "room.js",
                "room.css",
                "room.html",
                "desk.py",
            )
        ),
    )
    tests = list(examples.cases())[:6]
    client = api.Reader()
    assert len(tests) == 6
    q0 = tests[0]["question"]
    pic = photos["notice"]
    parent = client.ask(q0, pic, mode="wide")
    rows = []
    repeats = {}
    errors = []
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
            for i, case in enumerate(tests):
                tab = app.open_tab(win, errors, mobile=i >= 3)
                page = photos[case["source"]]
                resp, _ = app.issue(tab, case["question"], page=page, mode=MODE)
                assert not resp["continuation"]
                a = api._checked(resp)
                assert a.record["mode"] == MODE
                z = verify(a, case, page)
                if i % 3 == 0:
                    dest = t.A / ("screen-" + case["source"])
                    dest.mkdir(exist_ok=False)
                    app.capture(tab, dest / "browser.png")
                    samples = {"browser.png": c.sha(dest / "browser.png")}
                    for key in (
                        MODE + "-view.png",
                        MODE + "-written.eqg",
                        MODE + "-written.png",
                    ):
                        samples[key] = c.install(
                            dest / key, lambda f: f.write(a.files[key])
                        )
                    z.update(samples=samples)
                tab.close()
                if i == 0:
                    glyphs = pages.unwrap(q0, 128)
                    packet = Carrier.make(lexicon(), glyphs.strip_labels()).payload
                    for name, extra in [
                        ("cli", cli(case, page)),
                        (
                            "ids",
                            client.ask(list(vocabulary().encode(q0)), page, mode=MODE),
                        ),
                        ("strip", client.ask(packet, page, mode=MODE)),
                    ]:
                        repeats[name] = verify(extra, case, page)
                        same(a, extra)
                rows.append(dict(**case, **z))
                print(case["name"], a.text, a.stop, flush=True)
        finally:
            win.close()
    assert not errors, errors
    following = client.ask(q0, pic, mode="wide")
    same(parent, following)
    wide = [verify(x, tests[0], pic) for x in [parent, following]]
    ok = [r["score"]["strict"] for r in rows]
    t.publish(
        target,
        tick,
        b,
        cases=rows,
        repeats=repeats,
        wide=wide,
        calls=len(rows) + len(repeats) + len(wide),
        successful=sum(ok),
        both=sum(x and y for x, y in zip(ok[:3], ok[3:], strict=True)),
        before_after=True,
        channels=True,
    )


if __name__ == "__main__":
    main()
