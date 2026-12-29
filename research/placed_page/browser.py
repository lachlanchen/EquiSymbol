"""Round trip public pictures in the foreground application and isolate schedule edits."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import os
from time import monotonic
from playwright.sync_api import sync_playwright
from PIL import Image
import numpy as np
from equisymbol.document_eye import conversation, placed, pages
from research.reading_conversation import browser as host
from research.document_eye.browser import score
from research.visual_dialogue import common as c

A = c.BASE / "placed-page"
W = c.HOME / "placed-page"
S = c.BASE / "document-desk" / "sources"
PLAN = "d2164a64dcaa1cae7ae566c85d5bdad98261f8e47464d84e119e58efef8c3caa"
QUESTIONS = "1d378729c2d32dd18f2079dbe1673ea15157c287e19520d68fba52b14c3559aa"
INPUTS = {
    **host.CASES,
    "article": "9ce4e62bd77b66ab3d7d390676aeb09131c34eaddf6a578a332712ba4c4f130b",
}


def revision(base, image):
    src = placed.unpack(base)
    new, ids = placed.overlay(src, image)
    out = placed.pack(new)
    after = placed.unpack(out)
    assert src.read().positions == after.read().positions
    a, b, other = (np.array(v) for v in (src.image, after.image, image))
    selected = np.zeros(a.shape[:2], bool)
    for loc in src.read().positions:
        x, y, r, s = loc.box
        selected[y:s, x:r] = True
    assert np.array_equal(np.where(selected[..., None], other, a), b)
    d = (a != other).any(-1)
    return out, dict(
        changed_regions=len(ids),
        regions=len(src.glyphs),
        original=c.digest(base),
        edited=c.digest(out),
        different=int(d.sum()),
        inside=int((d & selected).sum()),
        outside=int((d & ~selected).sum()),
        changed=int((a != b).any(-1).sum()),
        equal_image=np.array_equal(b, other),
    )


def pair(a, b):
    return all(
        a[0]["record"][k] == b[0]["record"][k]
        for k in ("question", "page", "answer", "grids", "positions", "limit")
    ) and all(a[1][k] == b[1][k] for k in conversation.CORE)


def verify(result, label):
    obj, files = result
    packet = files[label + ".eqp"]
    r = obj["record"]
    x = placed.unpack(packet)
    with Image.open(BytesIO(files[label + ".png"])) as im:
        assert (
            x.image.mode == im.mode
            and x.image.size == im.size
            and x.image.tobytes() == im.tobytes()
        )
    assert (
        r[label] == conversation.describe(x.read())
        and pages.identity(x.image) == r[label]["rgb"]
    )
    assert r["transport"][label] == dict(available=True, packet_bytes=len(packet))
    assert placed.pack(x) == packet
    return packet


def grade(r, t):
    a = r["answer"]
    return score(a["text"], t["expected"], a["valid"], t["numeric"])


def run(browser, folder, issues, checks, save):
    tab = host.open_tab(browser, issues)
    cases = c.read(S / "requests.json", QUESTIONS)["cases"]
    assert len(cases) == 9
    ledger = []
    history = {}
    calls = 0

    def ask(label, *args, **kwargs):
        nonlocal calls
        a = host.issue(tab, *args, **kwargs)
        r = a[0]["record"]
        assert not r["follow"] and not r["reused"] and r["mode"] == "discuss"
        calls += 1
        history[label] = dict(
            answer=r["answer"],
            question=r["question"],
            page=r["page"],
            grids=r["grids"],
            hashes=r["sha256"],
            seconds=a[0]["seconds"],
        )
        return a

    for i, t in enumerate(cases):
        name = t["name"]
        before = ask(name, t["question"], page=S / (t["source"] + ".png"))
        raw = verify(before, "page")
        p = folder / (name + ".eqp")
        if i == 0:
            with tab.expect_download() as ready:
                tab.locator('a[download="page.eqp"]').first.click()
            ready.value.save_as(p)
            assert p.read_bytes() == raw
            save("notice.eqp", raw)
            question = folder / "question.png"
            question.write_bytes(before[1]["question.png"])
        else:
            p.write_bytes(raw)
        after = ask(name + "-reopen", t["question"], page=p)
        assert verify(after, "page") == raw
        ledger.append(
            dict(
                key=name, same=pair(before, after), score=grade(before[0]["record"], t)
            )
        )
        if i == 0:
            host.capture(tab, folder / "restored.png")
            save("restored.png", (folder / "restored.png").read_bytes())
        print(name, ledger[-1]["same"], flush=True)
    page = folder / "notice-0.eqp"
    pictured = ask("photo-q", question, page=page, kind="file")
    nextq = folder / "question.eqp"
    nextq.write_bytes(verify(pictured, "question"))
    restored = ask("marks-q", nextq, page=page, kind="file")
    assert nextq.read_bytes() == verify(restored, "question")
    with Image.open(S / "edit.png") as donor:
        edited, stats = revision(page.read_bytes(), donor.convert("RGB"))
    edited_page = folder / "edited.eqp"
    edited_page.write_bytes(edited)
    save("updated.eqp", edited)
    changes = []
    for i in range(3):
        t = cases[i]
        new = cases[i + 3]
        assert (
            t["source"] == "notice"
            and new["source"] == "edit"
            and t["question"] == new["question"]
        )
        reading = ask(f"intervention-{i}", t["question"], page=edited_page)
        assert verify(reading, "page") == edited
        r = reading[0]["record"]
        previous = grade(r, t)["strict"]
        later = grade(r, new)["strict"]
        assert not (previous and later)
        changes.append(
            dict(
                i=i,
                old=previous,
                new=later,
                neither=not previous and not later,
                same_as_first=history[t["name"]]["answer"] == r["answer"],
                same_as_second=history[new["name"]]["answer"] == r["answer"],
            )
        )
        for k in ("written.png", "written.eqg"):
            save(f"updated-{i}." + k.split(".")[-1], reading[1][k])
    assert calls == 23
    tab.locator("#reset").click()
    tab.close()
    checks.update(
        history=history,
        original=ledger,
        question_match=pair(pictured, restored),
        edited=stats,
        changes=changes,
        calls=calls,
        original_strict=sum(e["score"]["strict"] for e in ledger),
        parity=all(e["same"] for e in ledger) and pair(pictured, restored),
    )


def main():
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 7 << 30 and os.getenv(
        "CUDA_VISIBLE_DEVICES", ""
    ) in ("", "-1")
    target = A / "browser.json"
    if target.exists():
        raise FileExistsError(target)
    W.mkdir(mode=0o700, exist_ok=True, parents=True)
    assert not W.is_symlink() and not W.stat().st_mode & 0o077
    root = Path("equisymbol/document_eye")
    bind = c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            c.check(S / "requests.json", QUESTIONS),
            *(c.check(S / (k + ".png"), v) for k, v in INPUTS.items()),
            "research/placed_page/browser.py",
            "research/reading_conversation/browser.py",
            "research/document_eye/browser.py",
            "equisymbol/language.py",
            "equisymbol/visual_dialogue/fragment_page.py",
            *(
                root / k
                for k in (
                    "placed.py",
                    "conversation.py",
                    "room.py",
                    "room.html",
                    "room.js",
                    "room.css",
                )
            ),
        ]
    )
    issues = []
    assets = {}

    def put(k, v):
        assert k not in assets
        assets[k] = v

    checks = {}
    start = monotonic()
    with TemporaryDirectory(dir=W) as folder, sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            run(browser, Path(folder), issues, checks, put)
        finally:
            browser.close()
    assert not issues
    c.verify(bind)
    files = {
        str(A / k): c.install(A / k, lambda f: f.write(v)) for k, v in assets.items()
    }
    c.verify(files)
    pin = c.save(
        target,
        dict(
            stage="browser",
            bindings=bind,
            files=files,
            seconds=monotonic() - start,
            console=issues,
            **checks,
            cost=c.cost(t),
        ),
    )
    print(
        pin,
        checks["parity"],
        checks["original_strict"],
        checks["edited"],
        checks["changes"],
        flush=True,
    )


if __name__ == "__main__":
    main()
