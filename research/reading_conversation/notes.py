"""Use the running reader to check a pasted note through all six front ends."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize
import subprocess
from playwright.sync_api import sync_playwright
from radial.ilm.tokens import vocabulary

from equisymbol.document_eye import pages
import ilm_client as client
from . import browser, integration, study as study
from .study import c

PLAN = "ad7f58c98268ab69748b92ae6b01f4646a20771d0c43878ea93c340ada60506c"
TARGET = "notes"
ROOT = study.A / "note-samples"
FORMATS = ("pasted", "python", "ids", "file", "glyphs", "picture")


def content(lang, exchange):
    a, b = (35, 61) if exchange else (61, 35)
    if lang == "en":
        return (
            f"On 64 dictionary pages the small reader found both dates on {a} pages. The visual writer found both on {b}.",
            "On how many pages did the visual writer find both dates? Answer with just the number.",
            str(b),
        )
    assert lang == "zh"
    return (
        f"在64页词典中，小型阅读模型有{a}页找对了两个年代。视觉书写模型有{b}页找对了两个年代。",
        "视觉书写模型在多少页上找对了两个年代？只回答数字。",
        str(b),
    )


def cli(body, question):
    with TemporaryDirectory() as name:
        src = Path(name) / "note.txt"
        src.write_text(body, encoding="utf-8-sig")
        dst = Path(name) / "answers"
        res = subprocess.run(
            [
                integration.EXECUTABLE,
                question,
                "--document",
                src,
                "--mode",
                "discuss",
                "--out",
                dst,
            ],
            capture_output=True,
            timeout=210,
        )
        assert res.returncode in (0, 3), res.stderr[:240]
        return integration.saved(dst)


def edit(tab, body, q, exchange):
    tab.locator("#paste").click()
    passage = tab.locator("#passage")
    passage.wait_for(state="visible")
    previous = passage.input_value()
    if exchange:
        assert previous and previous != body
    else:
        assert not previous
    passage.fill(body)
    tab.locator("#applyPassage").click()
    tab.locator("#words").fill(q)
    raw, _ = browser.click(tab, fresh=True)
    return client._checked(raw)


def exact(reply, expected):
    if not reply.complete or reply.stop == "cap":
        return False
    v = normalize("NFKC", reply.text or "").strip()
    return v.removesuffix("。") == expected or v.removesuffix(".") == expected


def measure(tab, lang):
    api = client.Reader()
    records = []
    for edit_flag in (False, True):
        src, q, expected = content(lang, edit_flag)
        folder = ROOT / (lang + ("-exchange" if edit_flag else "-source"))
        folder.mkdir(exist_ok=False, parents=True)
        ref = edit(tab, src, q, edit_flag)
        browser.capture(tab, folder / "browser.png")
        base = ref.record["page"]
        assert base["kind"] == "strip"
        ids = list(vocabulary().encode(src))
        given = [
            ref,
            api.ask(q, src, mode="discuss"),
            api.ask(q, ids, mode="discuss"),
            cli(src, q),
            api.ask(q, ref.files["page.eqg"], mode="discuss"),
            api.ask(q, ref.files["page.png"], mode="discuss"),
        ]
        loop = {}
        for k, a in zip(FORMATS, given, strict=True):
            data = integration.certify(a)
            assert (
                not a.record["follow"]
                and a.record["question"] == ref.record["question"]
            )
            page = a.record["page"]
            assert (
                page["rgb"]
                == base["rgb"]
                == pages.identity(pages.photo(a.files["page.png"]))
            )
            if k == "picture":
                assert page["kind"] == "positioned"
            else:
                assert a.files["page.eqg"] == ref.files["page.eqg"] and page == base
            loop[k] = dict(
                **data,
                seconds=a.seconds,
                answer=a.text,
                stop=a.stop,
                exact=exact(a, expected),
                same_pixels=a.picture == ref.picture,
                same_stream=a.glyphs == ref.glyphs,
            )
        samples = {"browser": c.sha(folder / "browser.png")}
        for k in ("written.png", "page.png", "question.png", "written.eqg", "page.eqg"):
            blob = ref.files[k]
            samples[k] = c.install(folder / k, lambda stream: stream.write(blob))
        records.append(
            dict(
                lang=lang,
                exchange=edit_flag,
                expected=expected,
                source=src,
                question=q,
                page=base,
                arms=loop,
                samples=samples,
            )
        )
        print(lang, edit_flag, [a.text for a in given], flush=True)
    assert records[0]["page"]["rgb"] != records[1]["page"]["rgb"]
    return records


def main():
    t, b = study.begin(
        TARGET,
        c.check(study.A / "notes.md", PLAN),
        study.R / "notes.py",
        study.R / "browser.py",
        study.R / "integration.py",
        study.R / "layout.py",
        c.BASE / "printed-fields" / "result.json",
        "tools/ilm-read",
        "ilm_client.py",
        *[
            study.S / name
            for name in (
                "room.py",
                "room.js",
                "room.html",
                "room.css",
                "placed.py",
                "pages.py",
                "desk.py",
            )
        ],
    )
    cases = []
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
            for lang in ("en", "zh"):
                tab = browser.open_tab(win, errors, mobile=lang == "zh")
                cases.extend(measure(tab, lang))
                tab.close()
        finally:
            win.close()
    assert not errors, errors
    both = {
        k: [
            all(x["arms"][k]["exact"] for x in cases if x["lang"] == lang)
            for lang in ("en", "zh")
        ]
        for k in FORMATS
    }
    study.issue(
        TARGET, t, b, requests=len(cases) * len(FORMATS), cases=cases, both=both
    )


if __name__ == "__main__":
    main()
