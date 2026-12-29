"""Read every shelf question through the workstation browser.

The server has to be the ordinary 'ilm-books --reference' process. It has
no access to this client or to an answer key. Its default ranks only by the
project's native visual index. This is a deployment check on existing cases.
"""

from __future__ import annotations

from base64 import b64decode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

from equisymbol.document_eye import books, pages
from radial.ilm.tokens import vocabulary
from research.document_eye.browser import download, quoted, packet
from research.reading_library import desk, write as prior
from . import study as v, write, order, install
from .study import b, c


HOST = "http://127.0.0.1:8269/"
VIEW = (1440, 944)
PHONE = (390, 844)
STAGE = "browser"
DATA = "browser.gz"


def expected(installed, checked):
    info = v.read("installed", installed)
    score = v.read("recount", checked)
    assert score["verified"]
    c.check(books.COLLECTION, info["personal_manifest"])
    results = v.read("result", score["result"])
    record = v.read("write", results["source"])
    fixed = v.read("order", record["order"])
    assert info["books"] == fixed["books"]
    base, starts, cues, editions = v.books(info["books"])
    original = b.read("book-write", record["previous"])
    assert original["books"] == info["books"]
    written = list(b.rows(original, desk.RESULTS))
    issued = list(v.rows(record, write.REQUESTS))
    sequence = v.arrays(fixed, order.FILE)["global"][:72, 0, :12]
    picture = list(v.rows(v.read("vectors", fixed["vectors"]), "books.gz"))
    pixels = [r["source"] for r in picture if r["kind"] == "pages"]
    assert len(written) == len(issued) == len(cues[:72]) == 72 and len(pixels) == 5657
    work = []
    for i, row in enumerate(issued):
        addresses = []
        for index in sequence[i]:
            k, lo = next((k, a) for k, (a, z) in starts.items() if a <= index < z)
            addresses.append((install.TITLES[k], int(index - lo + 1), pixels[index]))
        top = row["logical"]["native"]
        assert addresses[0] == (install.TITLES[top["edition"]], top["page"], top["rgb"])
        address = row["sent"][top["rgb"]]
        case = (
            address["issued"]
            if "issued" in address
            else written[i]["physical"][address["reused"]]
        )
        assert (
            row["question"] == case["record"]["question"]
            and case["source"] == top["rgb"]
        )
        work.append(
            dict(
                i=i,
                question=cues[i],
                case=case["record"],
                edition=editions[i],
                addresses=addresses,
            )
        )
    return base, record, work


def tabs(browser, dimensions, issues):
    w, h = dimensions
    page = browser.new_page(
        viewport=dict(width=w, height=h),
        locale="zh-CN" if dimensions == PHONE else "en-US",
        accept_downloads=True,
    )
    page.set_default_timeout(120000)
    page.on("pageerror", lambda e: issues.append("script"))
    page.on(
        "request",
        lambda req: None
        if req.url.startswith((HOST, "data:", "blob:"))
        else issues.append("external"),
    )
    with page.expect_response(HOST + "read") as req:
        assert page.goto(HOST).ok
    assert req.value.ok
    meta = req.value.json()
    wait(page)
    assert meta["pages"] == 5657
    assert [x["name"] for x in meta["volumes"]] == list(install.TITLES.values())
    assert page.locator(".book").count() == 9 and page.input_value("#mode") == "wide"
    for row in meta["volumes"]:
        with Image.open(BytesIO(b64decode(row["cover"], validate=True))) as im:
            assert im.width <= 270 and im.height <= 350
            im.verify()
    return page, meta


def wait(p):
    p.locator("#inputs:not([disabled])").wait_for(state="attached")
    assert not p.is_visible("#error") and p.evaluate(
        "document.documentElement.scrollWidth<=window.innerWidth"
    )
    p.wait_for_function(
        "Array.from(document.images).every(i=>!i.hasAttribute('src')||(i.complete&&i.naturalWidth>0))"
    )


def enter(p, kind, thing):
    p.select_option("#kind", "file" if kind in ("photo", "eqg") else kind)
    if kind in ("photo", "eqg"):
        ext = "png" if kind == "photo" else "eqg"
        mime = "image/png" if kind == "photo" else "application/octet-stream"
        p.set_input_files(
            "#file", dict(name="question." + ext, mimeType=mime, buffer=thing)
        )
    elif kind == "ids":
        ids = vocabulary().encode(thing)
        assert vocabulary().decode(ids) == thing
        p.fill("#query", " ".join(map(str, ids)))
    else:
        p.fill("#query", thing)


def click(p, selector):
    got = []

    def append(r):
        if r.url == HOST + "read":
            got.append(r)

    p.on("response", append)
    try:
        with p.expect_response(HOST + "read"):
            p.click(selector)
        wait(p)
    finally:
        p.remove_listener("response", append)
    assert all(r.ok for r in got)
    return [r.json() for r in got]


def check_picture(p, img):
    raw = b64decode(img["png"], validate=True)
    with Image.open(BytesIO(raw)) as photo:
        assert pages.identity(photo) == img["source"]
        assert list(photo.size) == [img["width"], img["height"]]
        assert p.eval_on_selector("#picture", "e=>[e.width,e.height]") == list(
            photo.size
        )
    assert p.input_value("#number") == str(img["page"])
    assert p.inner_text("#name") == img["name"]
    return raw


def unpack(p, answer, img):
    files = {k: b64decode(x, validate=True) for k, x in answer["files"].items()}
    r = answer["record"]
    assert r["sha256"] == {k: c.digest(x) for k, x in files.items()}
    assert r["book"]["name"] == img["name"] and r["book"]["page"] == img["page"]
    assert r["evidence"]["source"]["rgb"] == r["book"]["rgb"] == img["source"]
    for name, binary in files.items():
        if name.endswith(".eqg"):
            packet(binary)
        if name.endswith(".png"):
            with Image.open(BytesIO(binary)) as im:
                im.verify()
    assert p.is_visible("#downloads")
    if r["mode"] == "wide":
        w = r["written"]["wide"]
        if w["answer"]["text"]:
            assert (
                p.locator("#answer .output").first.text_content() == w["answer"]["text"]
            )
        image = p.locator("#answer section img").first.get_attribute("src")
        assert (
            b64decode(image.split(",", 1)[1], validate=True)
            == files["wide-written.png"]
        )
    return r, files


def capture(p, folder, name):
    path = folder / (name + ".png")
    p.evaluate("window.scrollTo(0,0)")
    p.screenshot(path=path, full_page=True, animations="disabled")
    with Image.open(path) as frame:
        assert frame.width == p.viewport_size["width"]
        frame.verify()
    return c.sha(path)


def read_shelf(p, row, folder, screenshots):
    enter(p, "text", row["question"])
    assert not p.is_visible("#downloads")
    assert not p.locator("#answer img").count()
    t = perf_counter()
    outcome = click(p, "#go")
    first, page = outcome[:2]
    raw = check_picture(p, page)
    assert len(first["results"]) == 12 and first["pages"] == 5657
    assert first["query"] == row["case"]["question"]
    assert [(r["book"], r["page"], r["rgb"]) for r in first["results"]] == row[
        "addresses"
    ]
    assert (page["name"], page["page"], page["source"]) == row["addresses"][0]
    assert first["matches"] and len(outcome) == 3
    r, files = unpack(p, outcome[-1], page)
    roundtrip = perf_counter() - t
    a = r["written"]["wide"]
    record = row["case"]
    assert a["question"] == first["query"] and a["view"] == record["view"]
    proof = quoted(BytesIO(raw), r["evidence"], files)
    if row["i"] in (0, 32):
        key = "shelf-wide-" + str(row["i"])
        screenshots[key] = capture(p, folder, key)
    same = {k: record["files"][k] == c.digest(files["wide-" + k]) for k in prior.CORE}
    return (
        dict(
            i=row["i"],
            question=first["query"],
            page=page["source"],
            proof=proof,
            sha256=r["sha256"],
            search=first["elapsed"],
            read=r["book"]["elapsed"],
            through_browser=roundtrip,
            same=same,
            record=record["answer"] == a["answer"],
            matches=first["matches"],
            stop=a["answer"]["stop"],
            ties=first["ties"],
        ),
        files,
        page,
    )


def confirm_modes(p, row, files, page, folder):
    for name in ("wide-written.eqg", "wide-written.png", "question.eqg", "source.eqg"):
        download(p, name, files[name], folder)
    with p.expect_download() as task:
        p.click("#details")
    record = c.read(task.value.path())
    assert record["sha256"] == {k: c.digest(z) for k, z in files.items()}
    p.click("#zoom")
    p.wait_for_selector("dialog[open]")
    p.keyboard.press("Escape")
    p.wait_for_selector("dialog[open]", state="detached")
    extra = {}
    p.select_option("#mode", "extract")
    for kind, input_ in (
        ("ids", row["question"]),
        ("eqg", files["question.eqg"]),
        ("photo", files["question.png"]),
    ):
        enter(p, kind, input_)
        assert not p.is_visible("#downloads")
        (res,) = click(p, "#read")
        r, out = unpack(p, res, page)
        assert r["evidence"]["question"]["rgb"] == row["case"]["question"]
        assert files["source.eqg"] == out["source.eqg"]
        equal = out.get("answer.eqg") == files.get("answer.eqg")
        if kind != "photo":
            assert files["question.eqg"] == out["question.eqg"] and equal
        extra[kind] = dict(same_selected=equal, hashes=r["sha256"])
    p.select_option("#kind", "text")
    p.select_option("#mode", "wide")
    n = page["page"]
    nxt, back = ("#next", "#prev") if n < page["pages"] else ("#prev", "#next")
    (another,) = click(p, nxt)
    check_picture(p, another)
    assert abs(another["page"] - n) == 1 and not p.is_visible("#downloads")
    (again,) = click(p, back)
    assert again == page
    p.click("#language")
    assert p.locator("html").get_attribute("lang") == "zh-Hans"
    p.click("#language")
    return extra


def phone(browser, issues, folder, q, screens):
    p, meta = tabs(browser, PHONE, issues)
    screens["shelf-phone"] = capture(p, folder, "shelf-phone")
    p.select_option("#book", install.TITLES[q["edition"]])
    p.select_option("#mode", "search")
    enter(p, "text", q["question"])
    search, image = click(p, "#go")
    assert search["pages"] == next(
        s["pages"] for s in meta["volumes"] if s["name"] == image["name"]
    )
    check_picture(p, image)
    p.select_option("#mode", "extract")
    (received,) = click(p, "#read")
    r, _ = unpack(p, received, image)
    screens["shelf-reading"] = capture(p, folder, "shelf-reading")
    p.click("#clear")
    assert (
        p.is_visible("#home")
        and not p.input_value("#query")
        and not p.is_visible("#workspace")
    )
    assert p.goto(HOST + "desk").ok
    p.locator("#controls:not([disabled])").wait_for(state="attached")
    p.locator('a[href="/"]').first.click()
    p.locator(".book").first.wait_for(state="visible")
    n = p.locator(".book").count()
    assert n == 9
    p.close()
    return dict(
        width=PHONE[0], pages=search["pages"], selected=r["book"]["rgb"], desk_link=True
    )


def main(installed, checked):
    t, bound = v.begin(
        STAGE,
        v.R / "browse.py",
        v.R / "install.py",
        v.R / "order.py",
        v.R / "write.py",
        v.path("installed"),
        v.path("recount"),
        v.path("result"),
        v.path("write"),
        v.path("vectors"),
        v.path("order"),
        b.path("books"),
        b.path("book-write"),
        b.S / "session.py",
        b.S / "desk.py",
        b.S / "library.py",
        b.S / "books.py",
        b.S / "books.css",
        b.S / "books.js",
        b.S / "books.html",
        "tools/ilm-books",
        "research/document_eye/browser.py",
    )
    base, record, sample = expected(installed, checked)
    scores, issues, screenshots = [], [], {}
    with TemporaryDirectory(dir=v.W) as tmp, sync_playwright() as context:
        folder = Path(tmp)
        browser = context.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--no-first-run",
            ],
        )
        try:
            p, meta = tabs(browser, VIEW, issues)
            assert meta["reader"]["writer"] == record["writer"]
            assert meta["reader"]["eye"] == record["eye"]
            assert meta["reader"]["shelf"] and meta["method"] == "full"
            screenshots["home"] = capture(p, folder, "home")
            for row in sample:
                result, assets, photo = read_shelf(p, row, folder, screenshots)
                if not scores:
                    modalities = confirm_modes(p, row, assets, photo, folder)
                scores.append(result)
                if len(scores) % 8 == 0:
                    print(len(scores), "browser reads", flush=True)
            p.close()
            mobile = phone(browser, issues, folder, sample[32], screenshots)
            version = browser.version
        finally:
            browser.close()
        assert not issues, issues
        hashes = {DATA: c.rows(v.W / DATA, scores)}
        for k, h in screenshots.items():
            name = k + ".png"
            raw = c.check(folder / name, h).read_bytes()
            hashes[name] = c.install(v.W / name, lambda f: f.write(raw))
            assert hashes[name] == h
    stable = {k: sum(1 for d in scores if d["same"][k]) for k in prior.CORE}
    same = sum(1 for d in scores if d["record"])
    assert len(scores) == 72
    v.publish(
        STAGE,
        t,
        bound,
        release=installed,
        checked=checked,
        files=hashes,
        browser=version,
        external_requests=0,
        records=len(scores),
        matching_records=same,
        first_twelve_pages=864,
        matching_assets=stable,
        checked_marks=sum(row["proof"]["inspected"] for row in scores),
        selected_marks=sum(row["proof"]["selected"] for row in scores),
        mobile=mobile,
        release_sha256=base["reader"],
        modes={k: r["same_selected"] for k, r in modalities.items()},
        timing={k: v.timing(scores, k) for k in ("search", "read", "through_browser")},
    )
    print(same, stable, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
