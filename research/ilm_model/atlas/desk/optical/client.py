"""Compare the complete offline browser to the frozen image ledger, without a text join."""

from __future__ import annotations

import base64
from pathlib import Path
from io import BytesIO
from time import perf_counter
from statistics import median
import sys

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from radial import build_study_optical as release
from research.stream_exam_kit import load_rows
from .. import collect as study, interface, screens
from ..connection import launch, open_page, inspect_requests
from . import inventory as inv, observe as blind, grade
from .inventory import LOCAL, PUBLIC, HERE, read, write, bounds, paths, sha, receipt

CLIENT = PUBLIC / "client.json"
ONLINE = LOCAL / "study-review.html"
OFFLINE = LOCAL / "offline-review.html"
SHOTS = LOCAL / "screens"
PROBE = HERE / "client.js"
EXAMPLE = ("Show 水 in seal script, then bronze.", "请先显示水的小篆，再显示金文。")


def compile_page(raw, info, output):
    v, meta = release.insert(raw.read_bytes(), info["sha"], inv.BANK)
    assert meta["rows"] == inv.N and not meta["fixture"]
    if not output.exists():
        output.write_bytes(v)
    assert sha(output) == meta["sha256"]
    return meta


def input_page(text):
    # The two questions were fixed in the earlier release. No evaluated case.
    f = ImageFont.truetype(str(blind.sources.FONTS["regular"][1]), 30, index=2)
    page = Image.new("RGB", (768, 86), "white")
    ImageDraw.Draw(page).text((23, 20), text, fill="black", font=f)
    f = BytesIO()
    page.save(f, "PNG")
    return f.getvalue()


def offline_documents():
    for case, raw in blind.sources.impressions(inv.SOURCE):
        if case["split"] == "test":
            yield case["png"], raw


def replay(row, doc, slot):
    if "absent" in row:
        assert doc == {"absent": row["absent"]}
        return
    assert doc["rgba"] == row["rgba"]
    assert doc["requested"] == row["review"]["requested"] and doc["total"] == row["review"]["total"]
    for j, (s, h) in enumerate(zip(doc["hits"], row["hits"], strict=True)):
        assert s["position"] == j and s["original"] == h["crop"] and h["box"] == s["box"]
        assert h["direct"] == s["initial"] and h["slot"] == s["slot"] and h["review"] == s["review"]
        if s["initial"] != s["slot"]:
            assert s["firstPicture"] == (
                s["original"] if s["initial"] is None else slot(s["initial"]).hex()
            )
        else:
            assert s["firstPicture"] is None
        response = h["reply"] or {}
        for field in ["checked", "certified", "approximate"]:
            assert response.get(field) == s[field]
    assert [bytes.fromhex(k["stream"]) for k in doc["hits"]] == blind.stream(row, "certified", slot)


def get(a, js, raw):
    return a.evaluate(js, base64.b64encode(raw).decode("ascii"))


def smoke(a, folder, lang):
    idx = ("en", "zh").index(lang)
    assert EXAMPLE[idx] == screens.TYPED[lang]
    raw = input_page(EXAMPLE[idx])
    a.locator("[data-tab=image]").click()
    a.locator("#layout").select_option("review")
    a.locator("#photo").set_input_files(dict(name="question.png", mimeType="image/png", buffer=raw))
    a.locator("#ask").click()
    screens.ready(a)
    a.wait_for_function("()=>!document.getElementById('checks').hidden")
    msg = a.locator("#checks").inner_text()
    assert ("复核" if lang == "zh" else "Rechecked") in msg
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "print.png").write_bytes(raw)
    pictures = dict(read=screens.shot(a, folder / "read.png"))
    changed = a.locator("#checks .second")
    n = changed.count()
    if n:
        changed.first.click()
        modal = a.locator("#viewer")
        modal.wait_for(state="visible")
        assert a.locator("#detail .comparison").count() == 1
        assert ("相似度" if lang == "zh" else "similarity") in modal.inner_text()
        assert ("精确识别" if lang == "zh" else "Exact reading") not in modal.inner_text()
        pictures["inspect"] = screens.shot(a, folder / "inspect.png")
        a.locator("#viewer [data-close]").first.click()
    return dict(png=inv.digest(raw), pictures=pictures, summary=msg, visible_changes=n)


def inspect_app(offline, folder, samples, atlas):
    js = PROBE.read_text().strip().removesuffix(";")
    view = {}
    raw_times = []
    slot = blind.physical(atlas)
    began = perf_counter()
    with sync_playwright() as p:
        browser = launch(p)
        try:
            for lang, w, h in [("en", 1392, 940), ("zh", 390, 844)]:
                uri = offline.resolve().as_uri() + "?lang=" + lang + "&sample=water"
                a, errors, requests = open_page(browser, uri, offline=True, width=w, height=h)
                screens.ready(a)
                if lang == "en":
                    count = cells = varied = 0
                    for (png, raw), row in samples:
                        assert png == row["png"] == inv.digest(raw)
                        r = get(a, js, raw)
                        replay(row, r, slot)
                        count += 1
                        cells += len(r.get("hits", []))
                        varied += r.get("total", 0)
                        if "ms" in r:
                            raw_times.append(r["ms"])
                        if count % 128 == 0:
                            print(
                                "Screens verified", count, round(perf_counter() - began, 1), flush=True
                            )
                view[lang] = smoke(a, folder / lang, lang)
                assert not errors, errors[:1]
                inspect_requests(requests, uri, [])
                a.context.close()
            # A distinct fresh worker must fail before attempting a lookup.
            a, errors, requests = open_page(browser, uri, offline=True, width=390, height=844)
            screens.ready(a)
            a.evaluate("""()=>{document.getElementById("pen-review").textContent+=" "}""")
            try:
                get(a, js, input_page(EXAMPLE[0]))
            except Exception as e:
                assert "The visual index has changed" in str(e)
            else:
                raise RuntimeError("Damaged register accepted")
            inspect_requests(requests, uri, [])
            assert not errors
            a.context.close()
            return dict(
                complete=count,
                crops=cells,
                changed=varied,
                browser=browser.version,
                request_median_ms=median(raw_times) if raw_times else None,
                seconds=perf_counter() - began,
                authored=view,
                damaged_index_rejected=True,
            )
        finally:
            browser.close()


def main(score_pin, interface_pin):
    t = perf_counter()
    cg = bounds(8, False)
    if CLIENT.exists():
        raise FileExistsError("Original browser verification already present")
    assert sha(grade.NOTE) == score_pin and sha(interface.REPORT) == interface_pin
    result = read(grade.NOTE)
    dev = read(interface.REPORT)
    frozen = grade.authorize(result["freeze"])
    assert (
        dev["passed"]
        and sha(study.FREEZE) == dev["freeze"]
        and sha(interface.score.RESULT) == dev["result"]
    )
    assert sha(grade.DETAIL) == result["private"] and grade.outcomes(
        list(load_rows(grade.DETAIL, result["private"]))
    ) == (result["eligible"], result["groups"])
    # Verify the unmodified studio first. This is a separate candidate edition.
    config = read(study.PACKAGE)
    assert config == read(study.FREEZE)["package"]
    keys = [
        PROBE,
        __file__,
        study.PACKAGE,
        interface.REPORT,
        grade.NOTE,
        grade.__file__,
        release.__file__,
        screens.__file__,
        Path(screens.__file__).with_name("connection.py"),
    ]
    pins = paths(*keys, *(inv.lib.web.HOME / f for f in release.EXTRA))
    assert sha(study.WEB) == dev["web"]["sha"] and sha(study.STANDALONE) == dev["offline"]["sha"]
    hosted = compile_page(study.WEB, dev["web"], ONLINE)
    installed = compile_page(study.STANDALONE, dev["offline"], OFFLINE)
    assert hosted["register"] == installed["register"] and hosted["added"] == installed["added"]
    docs = zip(offline_documents(), load_rows(blind.ROWS, frozen["direct"]), strict=True)
    data = inspect_app(OFFLINE, SHOTS / "optical", docs, (inv.BANK / "atlas").read_bytes())
    assert data["complete"] == frozen["images"] and data["crops"] == frozen["crops"]
    assert data["changed"] == result["groups"]["all"]["changed"]
    compatibility = screens.check(
        OFFLINE, config["provenance"], ONLINE, study.verify.BROWSER, study.assets.ATLAS, SHOTS
    )
    assert all(
        item["inserted"] == dev["checks"]["views"][lang]["inserted"]
        for lang, item in compatibility["views"].items()
    )
    assert all(sha(p) == v for p, v in pins.items())
    assert sha(OFFLINE) == installed["sha256"] and sha(ONLINE) == hosted["sha256"]
    assert grade.authorize(result["freeze"]) == frozen
    publish = dev["optional_research_release"] and result["eligible"]
    write(
        CLIENT,
        dict(
            schema="browser-originals-1",
            bindings=pins,
            result=score_pin,
            interface=interface_pin,
            offline=installed,
            online=hosted,
            checks=data,
            compatibility=compatibility,
            eligible=publish,
            cost=receipt(cg, t),
        ),
    )
    print("VERIFIED", publish, sha(CLIENT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
