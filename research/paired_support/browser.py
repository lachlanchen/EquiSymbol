"""Read the two edited versions of each published message over the local socket."""

from pathlib import Path
import subprocess
import sys
import json
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright
import ilm_client
from equisymbol.document_eye import notice
from equisymbol.visual_dialogue.reading import opaque
from radial.stream_folio import Folio
from radial.ilm.tokens import vocabulary
from research.reading_conversation import browser as ui, notes, integration
from research.reading_navigation.browser import save
from research.reading_paper.browser import server
from research.visual_reading.reserve import Print, encode
from research.quote_or_silence.desk import QUESTIONS
from . import study as s
from .study import c

EDIT = [
    ("Room 518", "8 pm"),
    ("olive oil", "Hector"),
    ("西门", "晚上七点"),
    ("陈老师", "一楼会议室"),
]
MODES = ("quote", "screen")
FORMS = ("typed", "ids", "stream", "ruled", "clean", "jpeg")
ROOT = Path("equisymbol/document_eye")
TEXT = "d8c0bffa2ecbf9b0722d88572fbb0f587a205f05bf203b2840cf588d453d32cd"
ROWS = "applications.jsonl.gz"


def examples():
    for case, replacements in zip(
        json.loads(c.check(QUESTIONS, TEXT).read_bytes()), EDIT, strict=True
    ):
        for version in ("first", "edited"):
            p = case["page"]
            keys = [item["answer"] for item in case["items"]]
            assert len(keys) == 3 and keys[2] is None
            if version == "edited":
                for k, repl in enumerate(replacements):
                    assert p.count(keys[k]) == 1 and repl not in p
                    p = p.replace(keys[k], repl)
                    keys[k] = repl
            yield (
                case["id"],
                case["language"],
                version,
                p,
                [
                    (item["question"], key)
                    for item, key in zip(case["items"], keys, strict=True)
                ],
            )


def check(reply, mode, key):
    rec = reply.record
    assert rec["mode"] == mode and rec["model"]["reader"] == s.q.READER
    if mode == "screen":
        assert rec["model"]["release"] == notice.RELEASE
    if not reply.complete:
        assert mode == "screen" and reply.stop == "withheld"
        assert not reply.files and not rec["sha256"]
        assert reply.text is None and "location" not in rec and rec["length"] == 0
        return key is None
    assert reply.stop == "interval"
    m = {}
    for stem in ("source", "question", "answer"):
        raw = reply.files[stem + ".eqg"]
        png = reply.files[stem + ".png"]
        m[stem] = opaque(raw)
        boxes = rec["positions"] if stem == "answer" else rec["fields"][stem]
        notice.runtime.verify(raw, png, boxes, m[stem])
    left, right = rec["location"]["answer"]
    assert m["source"].cells[left:right] == m["answer"].cells
    assert Folio.read(reply.picture) == m["answer"]
    return key is not None and reply.text == key


def put(api, q, p, mode):
    return api.ask(q, p, mode=mode)


def equivalent(new, ref):
    assert new.complete == ref.complete and new.text == ref.text
    assert new.stop == ref.stop and new.glyphs == ref.glyphs
    for key in ("location", "boxes", "sha256"):
        assert new.record.get(key) == ref.record.get(key)
    if ref.complete:
        assert new.files == ref.files


def typed_cli(q, p, mode):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "answer"
        a = subprocess.run(
            [integration.EXECUTABLE, q, "--passage", p, "--mode", mode, "--out", path],
            capture_output=True,
            timeout=180,
        )
        assert a.returncode in (0, 3), a.stderr[:128]
        return integration.saved(path)


def collect(api):
    ids = vocabulary()

    def tokens(text):
        return list(ids.encode(text))

    for name, lang, version, p, items in examples():
        printer = Print(lang)
        page, _ = printer.print(p)
        clean, jpeg = [encode(page, k) for k in ("clean", "jpeg")]
        for i, (q, key) in enumerate(items):
            ref = put(api, q, p, "quote")
            data = ref.files
            examples_in = {
                "typed": (q, p),
                "ids": (tokens(q), tokens(p)),
                "stream": (data["question.eqg"], data["source.eqg"]),
                "ruled": (data["question.png"], data["source.png"]),
                "clean": (encode(printer.print(q)[0], "clean"), clean),
                "jpeg": (q, jpeg),
            }
            typed = {}
            for label, (query, article) in examples_in.items():
                plain = None
                for mode in MODES:
                    result = (
                        ref
                        if label == "typed" and mode == "quote"
                        else put(api, query, article, mode)
                    )
                    score = check(result, mode, key)
                    if label == "typed":
                        typed[mode] = result
                    if label in ("ruled", "stream"):
                        equivalent(result, typed[mode])
                    if mode == "quote":
                        plain = result
                    elif result.complete:
                        equivalent(result, plain)
                    yield dict(
                        id=name,
                        language=lang,
                        variant=version,
                        index=i,
                        form=label,
                        mode=mode,
                        answerable=key is not None,
                        correct=score,
                        text=result.text,
                        seconds=result.seconds,
                        record=result.record,
                    )
        print("verified", name, version, flush=True)


def tally(rows, form, mode):
    cases = {}
    for row in rows:
        if row["mode"] == mode and row["form"] == form:
            a = (row["id"], row["index"])
            side = cases.setdefault(a, {})
            v = row["variant"]
            assert v not in side
            side[v] = row
    assert len(cases) == 12 and all(len(x) == 2 for x in cases.values())
    pos = [r for k, g in cases.items() if k[1] != 2 for r in g.values()]
    neg = [r for k, g in cases.items() if k[1] == 2 for r in g.values()]
    return dict(
        correct=sum(r["correct"] for r in pos),
        both=sum(
            all(r["correct"] for r in v.values()) for k, v in cases.items() if k[1] != 2
        ),
        declined=sum(r["correct"] for r in neg),
        withheld=sum(not r["record"]["complete"] for r in pos),
        wrong=sum(not r["correct"] and r["record"]["complete"] for r in pos),
        wall=sum(r["seconds"] for r in pos + neg),
    )


def visual(api, work):
    samples = {}
    problems = []
    with sync_playwright() as driver:
        desktop = driver.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            tab = desktop.new_page(
                viewport=dict(width=1380, height=940),
                locale="en-US",
                accept_downloads=True,
            )
            tab.on("pageerror", lambda e: problems.append(str(e)))
            tab.on(
                "request",
                lambda r: None
                if r.url.startswith((ui.ROOT, "blob:", "data:"))
                else problems.append("external"),
            )
            for name, lang, version, p, items in examples():
                if name not in ("notice", "reading"):
                    continue
                for mode, i in [("quote", 0), ("screen", 0), ("screen", 2)]:
                    tab.goto(ui.ROOT)
                    tab.locator("#send:enabled").wait_for()
                    if (
                        lang == "zh"
                        and tab.locator("html").get_attribute("lang") != "zh"
                    ):
                        tab.locator("#locale").click()
                    tab.locator("#action").select_option(mode)
                    q, goal = items[i]
                    reply = notes.edit(tab, p, q, False)
                    exact = check(reply, mode, goal)
                    equivalent(reply, put(api, q, p, mode))
                    equivalent(reply, typed_cli(q, p, mode))
                    key = f"{name}-{version}-{mode}-{i}"
                    folder = work / key
                    folder.mkdir()
                    item = tab.locator("#thread article").last
                    if reply.complete:
                        save(tab, reply, folder)
                    else:
                        assert not item.locator("button.proof").count()
                        assert item.locator(".warning").count()
                        ui.capture(tab, folder / "browser.png")
                    samples[key] = dict(
                        correct=exact,
                        received=reply.text,
                        stop=reply.stop,
                        files={p.name: c.sha(p) for p in folder.iterdir()},
                    )
                    print(key, reply.stop, exact, flush=True)
        finally:
            desktop.close()
    assert not problems, problems
    return samples


def main(pid, pin):
    before = server(pid, True)
    t, b = s.begin(
        "application",
        s.R / "browser.py",
        s.A / "application.md",
        QUESTIONS,
        s.path("check"),
        s.path("fit"),
        "tools/ilm",
        "tools/ilm-read",
        "ilm_client.py",
        "research/quote_or_silence/desk.py",
        "research/visual_reading/reserve.py",
        "research/reading_paper/browser.py",
        "research/reading_navigation/browser.py",
        *[
            f"research/reading_conversation/{p}.py"
            for p in ("integration", "browser", "notes")
        ],
        *[
            ROOT / p
            for p in (
                "notice.py",
                "room.py",
                "room.html",
                "room.css",
                "room.js",
                "runtime.py",
            )
        ],
    )
    verify = s.read("check", pin)
    fit = json.loads(s.path("fit").read_bytes())
    assert fit["files"][s.PIN] == notice.RELEASE
    s.file(fit, s.PIN)
    assert verify["verified"]
    api = ilm_client.Reader()
    caps = api.capabilities()
    assert caps["screen"] and caps["quote"] and not caps["about"]["writer"]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        rows = list(collect(api))
        assert len(rows) == len(FORMS) * len(MODES) * 24
        counts = {
            mode: {form: tally(rows, form, mode) for form in FORMS} for mode in MODES
        }
        print(counts, flush=True)
        samples = visual(api, work)
        assert len(samples) == 12
        for key, item in samples.items():
            folder = s.A / "examples" / key
            folder.mkdir(parents=True, exist_ok=True)
            for name, digest in item["files"].items():
                c.check(work / key / name, digest)
                (folder / name).write_bytes((work / key / name).read_bytes())
                c.check(folder / name, digest)
    after = server(pid, True)
    assert after["memory.swap.peak"] == "0"
    s.end(
        "application",
        t,
        b,
        before=before,
        after=after,
        check=pin,
        verified=True,
        release=notice.RELEASE,
        forms=FORMS,
        samples=samples,
        summary=counts,
        files={ROWS: c.rows(s.W / ROWS, rows)},
        calls=len(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
