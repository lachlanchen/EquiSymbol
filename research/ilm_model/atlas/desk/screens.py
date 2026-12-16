"""Two local Chromium tests of the authored examples, including pixel round trips."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright

from radial.stream_folio import Folio, Glyph
from .connection import launch, publish, inspect_requests, open_page, urls

MARK = Path("evidence/stream-v1/ancient/chronicle/faces/example/water-first.png")
RAW = "ac33283ac302b93c547fe3522fd825df66c54cab4cccec13c105b8d366fa333e"
TYPED = {"en": "Show 水 in seal script, then bronze.", "zh": "请先显示水的小篆，再显示金文。"}
ROOT = "https://commons.wikimedia.org/"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def ready(a):
    a.wait_for_function("()=>!document.getElementById('ask').disabled")
    msg = a.locator("#status").text_content()
    if msg:
        raise RuntimeError("Interface rejected input", msg[:128])


def shot(a, dest):
    a.evaluate("document.fonts.ready.then(()=>true)")
    width = a.evaluate("document.documentElement.clientWidth")
    bounds = a.evaluate("""()=>[...document.querySelectorAll('main,header,footer,dialog[open]')].map(e=>{
      const r=e.getBoundingClientRect();
      return [r.left,r.right,e.clientWidth,e.scrollWidth];
    })""")
    assert all(x >= -1 and y <= width + 1 and v <= u + 1 for x, y, u, v in bounds), (width, bounds)
    assert a.evaluate("document.body.scrollWidth") <= width
    a.screenshot(path=str(dest), full_page=True, animations="disabled")
    with Image.open(dest) as im:
        assert im.width == width
        return dict(width=im.width, height=im.height, sha256=sha(dest))


def interface(a, folder, lang):
    """Exercise the normal controls. No test hooks are installed in the page."""
    ready(a)

    def click(sel):
        a.locator(sel).first.click()
        ready(a)

    def download(sel, name):
        path = folder / (name + ".png")
        with a.expect_download() as ev:
            click(sel)
        ev.value.save_as(str(path))
        return path

    def cells(name):
        with Image.open(download("#saveQ", name)) as im:
            return Folio.read(im)

    def heading(s):
        assert a.locator("#head").text_content().split()[0] == s

    def picture(id):
        return shot(a, folder / (id + ".png"))

    def edit():
        click("#edit")
        assert a.locator("#viewer").is_visible()

    def apply(text, mode):
        a.locator("#detail select").select_option(mode)
        a.locator("#detail input[type=text]").fill(text)
        click("#viewer .edit button")

    def orig():
        click("[data-tab=text]")
        click("[data-example=water]")
        heading("水")

    assert a.locator("#question").input_value() == TYPED[lang]
    heading("水")
    assert a.locator("#forms canvas").count() == 2
    n = len(TYPED[lang])
    assert a.locator("#instrip .cell").count() == n
    before = cells("original")
    i = TYPED[lang].index("水")
    assert len(before) == n
    pictures = dict(original=picture("desktop" if lang == "en" else "mobile"))
    sources = []
    for j in range(2):
        click(f"#forms figure:nth-child({j+1}) button")
        src = a.locator("#detail a")
        href = src.get_attribute("href")
        assert href.startswith(ROOT) and "noreferrer" in src.get_attribute("rel")
        sources.append(href)
        if not j:
            click("#detail .links button")
            assert a.locator("#instrip .opaque").count() == 1
            assert a.locator("#visualMatches").is_visible()
            assert a.locator("#visualMatches a").get_attribute("href") == href
            orig()
        else:
            click("#viewer [data-close]")

    click("#toCode")
    assert a.locator("#codes").input_value()
    assert cells("tokens") == before
    heading("水")
    edit()
    assert a.locator("#detail canvas").count() == 2
    pictures["inspect"] = picture("inspect")
    apply("山", "replace")
    heading("山")
    after = cells("changed")
    assert len(after) == len(before)
    assert [j for j, (x, y) in enumerate(zip(before.cells, after.cells)) if x != y] == [i]

    # Insert both a phrase and a single physical mark without a code.
    orig()
    edit()
    apply(" it", "after")
    edit()
    a.locator("#detail select").select_option("before")
    a.locator("#detail input[type=file]").set_input_files(str(MARK))
    ready(a)
    mixed = cells("mixed")
    assert sha(MARK) == RAW
    with Image.open(MARK) as im:
        mark = Glyph.from_image(im)
    assert len(mixed) == n + 4 and mixed.cells[i] == mark
    assert mixed.cells[:i] + mixed.cells[i + 1 : i + 2] + mixed.cells[i + 5 :] == before.cells
    assert a.locator("#toCode").is_disabled() and a.locator("#instrip .opaque").count() == 1
    click("[data-tab=image]")
    a.locator("#photo").set_input_files(str(folder / "mixed.png"))
    ready(a)
    assert cells("reopened") == mixed
    assert a.locator("#instrip .opaque").count() == 1
    assert a.locator("#boxes").text_content().startswith("frame")
    pictures["mixed"] = picture("mixed-view")

    click("#tryPrint")
    info = a.locator("#boxes").inner_text()
    assert "crops" in info or "处切片" in info
    count = a.locator("#instrip .cell").count()
    assert count > 3
    pictures["measured"] = picture("measured")
    click("#instrip .cell")
    assert a.locator("#detail canvas").count() == 3
    click("#viewer [data-close]")

    orig()
    assert a.locator("#mode").input_value() == "page"
    click("#write")
    free = a.locator("#stop").inner_text()
    assert a.locator("#used .cell").count() > n
    emitted = a.locator("#outstrip .cell").count()
    pictures["response"] = picture("output")
    if not emitted:
        raise AssertionError("No initial marks for the continuation check")
    click("#editOut")
    a.locator("#detail input[type=text]").fill("火")
    click("#viewer .edit button")
    new_count = a.locator("#events li").count()
    edited = download("#saveDraft", "edited")
    assert new_count > 0
    click("[data-tab=draft]")
    a.locator("#draftFile").set_input_files(str(edited))
    ready(a)
    assert a.locator("#events li").count() == new_count
    assert edited.read_bytes() == download("#saveDraft", "repeat").read_bytes()
    prefix = a.locator("#outstrip canvas").first.evaluate("e=>e.toDataURL()")
    click("#resume")
    end = a.locator("#events li").count()
    assert end > new_count
    assert a.locator("#outstrip canvas").first.evaluate("e=>e.toDataURL()") == prefix
    click("#about")
    a.locator("#sourceList").evaluate("el=>el.parentElement.open=true")
    a.wait_for_function("()=>document.querySelectorAll('#sourceList p').length===3476")
    assert a.locator("#sourceList a").count() == 3476
    return dict(
        screens=pictures,
        links=sources,
        figures=3476,
        typed=n,
        edited_position=i,
        old=before.fingerprint,
        changed=after.fingerprint,
        tokens_identical=True,
        inserted=mark.digest,
        mixed_count=len(mixed),
        mixed=mixed.fingerprint,
        reloaded=True,
        measured_count=count,
        measurement=info,
        free=free,
        emitted=emitted,
        draft=sha(edited),
        edited_prefix_steps=new_count,
        continued_steps=end,
    )


def check(package, meta, study, writer, atlas, dest):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    t = perf_counter()
    assert sha(writer) == meta["pen"]["sha"] and sha(atlas) == meta["atlas"]["sha"]
    results = {}
    with sync_playwright() as p:
        browser = launch(p)
        try:
            for lang, offline, w, h in (("en", True, 1392, 940), ("zh", False, 390, 844)):
                folder = dest / lang
                folder.mkdir(parents=True, exist_ok=True)
                with publish(study, writer, atlas) as (base, log):
                    uri = package.resolve().as_uri() if offline else base + "/study.html"
                    uri += "?lang=" + lang + "&sample=water"
                    a, errors, requests = open_page(browser, uri, width=w, height=h, offline=offline)
                    row = interface(a, folder, lang)
                    assert not errors, errors[:1]
                    files = [] if offline else urls(meta)
                    inspect_requests(requests, uri, [base + s for s in files])
                    if offline:
                        assert not log
                    else:
                        assert log[0][0] == uri[len(base) :]
                        assert sorted(log[1:]) == sorted((x, False, False) for x in files)
                    row.update(offline=offline, assets=files)
                    results[lang] = row
                    a.context.close()
            # Single changed byte, correct size, same MIME type and URL.
            with publish(study, writer, atlas, damage="/writer-lines.html") as (base, log):
                uri = base + "/study.html"
                a, errors, requests = open_page(browser, uri, offline=False)
                a.wait_for_function("()=>!document.getElementById('ask').disabled")
                msg = a.locator("#status").text_content()
                assert "Wrong file signature" in msg, msg
                assert not errors and not a.locator("#selection").is_visible()
                assert a.locator("#write").is_disabled()
                assert a.locator("#pen-data").count() == 0
                inspect_requests(requests, uri, [base + urls(meta)[0]])
                assert len(log) == 2
                a.context.close()
            return dict(
                browser=browser.version,
                elapsed=perf_counter() - t,
                views=results,
                damaged_download_rejected=True,
            )
        finally:
            browser.close()


def development():
    parent = Path(".local/stream-v1/ilm/model/atlas/desk/fixture")
    cfg = json.loads((parent / "build.json").read_bytes())
    assert cfg["provenance"]["fixture"]
    r = check(
        parent / "index.html",
        cfg["provenance"],
        parent / "online.html",
        parent / "writer-lines.html",
        parent / "forms.html",
        parent / "checks",
    )
    print(
        "checks",
        [(k, x["typed"], x["measured_count"]) for k, x in r["views"].items()],
        "damaged rejected",
        r["damaged_download_rejected"],
    )


if __name__ == "__main__":
    development()
