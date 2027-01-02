"""Verify the closed loop, including the original source coordinates and alternatives."""

from base64 import b64decode
from collections import Counter
from contextlib import contextmanager
from io import BytesIO
import json
import sys
from time import perf_counter

import torch
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from equisymbol.pictured_reading import desk, server, release
from equisymbol.answer_runs import release as reader
from equisymbol.phrase_ink import desk as original
from research.answer_runs import browser as earlier, emit, camera
from research.column_reading import project, emit as directory
from research.full_script import responses, directory as transfer
from research.phrase_ink import learn
from . import study as s
from research.full_script import study as wide
from research.column_reading import study as fields
from .study import base, c

CHECK = "replay.jsonl.gz"
old = earlier.old
PROMPTS = (
    (
        (
            "Monday programme",
            "The morning tour starts",
            "at the main station.",
            "Please meet at the",
            "front desk.",
        ),
        (
            "Friday programme",
            "The afternoon tour starts",
            "at the north gate.",
            "Please meet at the",
            "front desk.",
        ),
        "Where does the afternoon tour start?",
    ),
    (
        (
            "Please use the front desk.",
            "On Monday, ask at the front desk.",
        ),
        (),
        "Where should I ask on Monday?",
    ),
)


def card(rows, left_only=False):
    im = Image.new(
        "RGB", (628 if left_only else 1040, 124 if left_only else 247), "white"
    )
    draw = ImageDraw.Draw(im)
    face = ImageFont.truetype("DejaVuSans.ttf", 28)
    for i, cells in enumerate(rows):
        for j, str_ in enumerate(cells):
            xy = (23 + 527 * i, 12 + 44 * j)
            assert draw.textbbox(xy, str_, font=face)[2] < im.width - 5
            draw.text(xy, str_, font=face, fill="#151b1b")
    f = BytesIO()
    im.save(f, format="PNG")
    return f.getvalue()


@contextmanager
def local(instance):
    with server.foreground(instance) as app:

        class Capture(app.RequestHandlerClass):
            def do_POST(self):
                old._wire.clear()
                return super().do_POST()

            def push(self, **data):
                if data["event"] == "result":
                    data["citation"] = server.parent.REQUEST.get()["citation"]
                    data["photograph"] = server.OPTIONS.get().get("photo")
                old._wire.append(json.dumps(data, ensure_ascii=False, allow_nan=False))
                return super().push(**data)

        app.RequestHandlerClass = Capture
        yield app.url + "/"


def geometry(pg, res, blob, *, required=True):
    t = res["trace"]
    assert t["layout"] == pg.locator("#layout").input_value()
    ctx = t["picture"]
    if not ctx:
        assert not required and not res["photograph"] and t["picture_unlocated"]
        return dict(original=0, located=0, cited=0, additional=0, parts=0)
    with Image.open(BytesIO(blob)) as photo:
        source = desk.picture(photo)
    assert (
        ctx["source"] == t["input_sha256"] and c.digest(source.tobytes()) == ctx["rgba"]
    )
    assert ctx["size"] == list(source.size)
    view = pg.locator("#places")
    pg.wait_for_function("()=>document.getElementById('places')?.dataset.marks!=null")
    assert int(view.get_attribute("data-regions")) == len(ctx["regions"])
    assert view.is_visible()
    assert pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    with Image.open(BytesIO(b64decode(res["photograph"]))) as seen:
        src = source.convert("RGB")
        src.thumbnail((1800, 1800))
        assert seen.size == src.size and seen.tobytes() == src.tobytes()
    cells = earlier.opened(res["source"]).original.cells
    assert len(ctx["cuts"]) == len(cells)
    check = 0
    for xywh, glyph in zip(ctx["cuts"], cells, strict=True):
        if xywh is None:
            continue
        piece = source.crop(xywh)
        assert (
            piece.size == (glyph.width, glyph.height) and glyph.rgba == piece.tobytes()
        )
        check += 1
    intervals = t["writing"]["intervals"]
    assert check == len(cells) - max(0, len(ctx["regions"]) - 1)
    n = 0
    for k, (i, j) in enumerate(intervals):
        if k:
            pg.locator(".match-bar button").nth(1).click()
        assert int(view.get_attribute("data-occurrence")) == k
        assert int(view.get_attribute("data-marks")) == sum(
            z is not None for z in ctx["cuts"][i:j]
        )
        n += sum(z is not None for z in ctx["cuts"][i:j])
    if len(intervals) > 1:
        pg.locator(".match-bar button").nth(1).click()
        assert int(view.get_attribute("data-occurrence")) == 0
    return dict(
        original=1,
        located=check,
        cited=n,
        additional=max(0, len(intervals) - 1),
        parts=len(ctx["regions"]),
    )


def request(pg, pic, q, layout="rows", alphabet=None):
    old.clear(pg, "answer")
    pg.locator("#reader").select_option("page")
    pg.locator("#layout").select_option(layout)
    pg.locator("#script").select_option(alphabet or release.DEFAULT)
    old.attach(pg, pic, "passage.png")
    if isinstance(q, str):
        pg.locator("#q").fill(q)
    else:
        old.attach(pg, q, "question.png", "q")
    result, seconds = earlier.answer(pg)
    assert result["trace"]["requested_alphabet"] == (alphabet or release.DEFAULT)
    return result, seconds


def demo(pg, kind, assets):
    result = {}
    for index, (left, right, query) in enumerate(PROMPTS):
        shot = card((left, right), not right)
        title = ("columns", "repeated")[index]
        current, seconds = request(pg, shot, query, "columns" if right else "rows")
        view = geometry(pg, current, shot)
        tr = current["trace"]
        if index == 0:
            assert view["parts"] >= 2
        else:
            assert view["additional"] >= 1
        tag = kind + "-" + title
        assets[title + ".png"] = shot
        for layer in ("source", "question", "answer", "citation"):
            content = current[layer]
            if content is None:
                continue
            raw = b64decode(content["packet"], validate=True)
            assert c.digest(raw) == content["sha"]
            if layer != "answer":
                assets[tag + "-" + layer + ".eqr"] = raw
            if content["original"]:
                assets[tag + "-" + layer + ".png"] = b64decode(
                    content["original"], validate=True
                )
        assets[tag + ".png"] = pg.screenshot(full_page=True)
        with pg.expect_download() as download:
            pg.locator("#location button").click()
        overlay = download.value.path().read_bytes()
        with Image.open(BytesIO(overlay)) as im:
            assert im.format == "PNG" and list(im.size) == tr["picture"]["size"]
        assets[tag + "-map.png"] = overlay
        assets[tag + ".json"] = (
            json.dumps(tr, ensure_ascii=False, indent=2) + "\n"
        ).encode()
        answer = current["answer"]
        result[title] = dict(
            seconds=seconds,
            question=query,
            text=answer["text"] if answer else "",
            status=tr["status"],
            bounds=tr["bounds"],
            **view,
        )
        if answer:
            packet = old.pull(pg, "save")
            assert packet == b64decode(answer["packet"])
            assets[tag + ".eqr"] = packet
            old.clear(pg, "read")
            old.attach(pg, packet, "answer.eqr")
            _, reused, _, _ = old.run(pg, "read")
            assert reused["packet"] == answer["packet"]
            result[title]["reopened"] = True
    pg.locator("#layout").select_option("rows")
    print(kind, result, flush=True)
    return result


def core(pg, doc, extended):
    chosen = Counter()
    units = zip(
        camera.cases(),
        base.rows(doc, emit.BOOK),
        wide.rows(extended, responses.RECORDS),
        strict=True,
    )
    for i, ((key, p, q), v, e) in enumerate(units):
        assert i == v["index"] == e["index"] and v["case"] == key
        group = earlier.stratum(key)
        if chosen[group] >= 4:
            continue
        chosen[group] += 1
        res, secs = request(pg, p, q)
        geo = geometry(pg, res, p, required=False)
        tr = res["trace"]
        w = tr["writing"]
        assert (
            tr["input_sha256"] == v["page"] and tr["question_sha256"] == v["question"]
        )
        assert not v["missing"] and not e["missing"]
        assert tr["extended"] == e["changed"]
        a = e["reply"]
        same = (a["packet"], a["quote"], a["stop"], a["interval"], a["status"]) == (
            w["generated_sha256"],
            w["source_cut_sha256"],
            w["stop"],
            tr["bounds"],
            tr["status"],
        )
        # Compare the original encoder to the frozen original bytes. The
        # browser re-encodes unknown photographs after reading both layers.
        # Repack that received evidence through the original codec as well.
        assert same and w["matches"] == a["matches"], (group, i, "writer")
        assert [m["action"] for m in a["decisions"]] == [
            m["action"] for m in w["steps"]
        ], (group, i, "actions")
        assert a["packet"] == tr["reply_sha256"], (group, i, "answer bytes")
        data = res["citation"]
        repacked = c.digest(earlier.opened(data).eqr) if data else None
        assert a["quote"] == repacked, (group, i, "citation cells")
        yield dict(
            cohort="earlier",
            group=group,
            idx=i,
            input=v["page"],
            question=v["question"],
            seconds=secs,
            layout=tr["layout"],
            updated=tr["extended"],
            packet=tr["reply_sha256"],
            same=same,
            citation_wire_changed=tr["citation_sha256"] != a["quote"],
            **geo,
        )
    assert len(chosen) == 15 and set(chosen.values()) == {4}


def listings(pg, extra):
    rec, observed = transfer.sources(extra["earlier"])
    projection = fields.read("projection", observed["projection"])
    records = list(fields.rows(projection, project.BOOK))
    families = list(dict.fromkeys(k["family"] for k in records))[:2]
    assert len(families) == 2
    chosen = [v for v in records if v["family"] in families]
    assert len(chosen) == 4
    additional = {v["index"]: v for v in wide.rows(extra, transfer.STREAM)}
    answers = {}
    for i, v in enumerate(fields.rows(rec, directory.OUTPUTS)):
        if v["reader"] != "page":
            continue
        ref = additional[i]["after"] if i in additional else v["reply"]
        answers[v["id"], v["mode"], v["index"]] = (v["page"], v["q"], ref)
    assert len(answers) == 900
    for j, v in enumerate(chosen):
        pic = c.check(
            project.ROOT / (v["original"] + ".png"), v["original"]
        ).read_bytes()
        for layout, name in (
            ("rows", "original_lines"),
            ("columns", "original_columns"),
        ):
            for i, q in enumerate(v["questions"]):
                src, ask, base_a = answers[v["id"], name, i]
                res, secs = request(pg, pic, q, layout)
                obs = geometry(pg, res, pic)
                tr = res["trace"]
                assert tr["input_sha256"] == src and tr["question_sha256"] == ask
                assert (
                    tr["status"] == base_a["status"]
                    and tr["writing"]["stop"] == base_a["stop"]
                )
                assert (
                    tr["reply_sha256"] == base_a["packet"]
                    and tr["citation_sha256"] == base_a["citation"]
                )
                assert tr["bounds"] == base_a["bounds"] and tr["extended"] == base_a[
                    "trace"
                ].get("extended", False)
                yield dict(
                    cohort="directory",
                    group=v["lang"],
                    listing=j,
                    idx=i,
                    input=src,
                    question=ask,
                    seconds=secs,
                    layout=layout,
                    updated=tr["extended"],
                    packet=tr["reply_sha256"],
                    same=True,
                    **obs,
                )


def summary(rows):
    fields = ["same", "updated", "original", "located", "cited", "additional"]
    return dict(
        total=len(rows),
        partitions=sum(bool(x["parts"]) for x in rows),
        citation_wire_changed=sum(x.get("citation_wire_changed", False) for x in rows),
        **{field: sum(x[field] for x in rows) for field in fields},
    )


def main(pin, previous):
    decision = wide.read("directory_score", pin)
    extra = wide.read("directory", decision["directory"])
    assert extra["score"] == release.SCORE
    check = wide.read("score", extra["score"])
    assert check["decision"]["default"] and release.DEFAULT == "expanded"
    images = wide.read("responses", check["responses"])
    qualification = base.read("browser", previous)
    out = base.read("outputs", qualification["outputs"])
    assert images["outputs"] == qualification["outputs"]
    fit = base.read("fit", images["fit"])
    assert reader.FIT == images["fit"] == out["fit"]
    assert (
        qualification["parameters"] == reader.READING
        and extra["parameters"] == reader.READING
    )
    t, b = s.begin(
        "browser",
        c.check(base.path("browser"), previous),
        c.check(wide.path("directory_score"), pin),
        *qualification["bindings"],
        *decision["bindings"],
        *check["bindings"],
        s.R / "browser.py",
    )
    start = perf_counter()
    meter = base.earlier.energy.energy()
    assets = {}
    notes = {}
    changes = {}
    groups = {}
    with original.session() as engine:
        unit = desk.Desk(engine)
        assert unit.alphabet == images["alphabet"]
        assert unit.reader.patch == qualification["camera"]
        unit.tasks.select("reader")
        assert learn.signature(unit.pen.net) == fit["terminal"]
        torch.cuda.synchronize()
        restore = perf_counter() - start
        print("ready", restore, flush=True)
        with local(unit) as url, sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-extensions",
                    "--disable-background-networking",
                ],
            )
            try:
                version = browser.version
                for device in ("desktop", "phone"):
                    phone = device == "phone"
                    ctx = browser.new_context(
                        viewport=dict(
                            width=390 if phone else 1430, height=844 if phone else 1000
                        ),
                        is_mobile=phone,
                        has_touch=phone,
                        locale="zh-CN" if phone else "en-US",
                        accept_downloads=True,
                    )
                    pg = ctx.new_page()
                    events = []
                    requests = []
                    pg.set_default_timeout(68000)
                    pg.on("pageerror", lambda r: events.append(str(r)))
                    pg.on("request", lambda r: requests.append(r.url))
                    pg.goto(url)
                    assert pg.locator("#script").input_value() == release.DEFAULT
                    assert pg.locator("#layout").input_value() == "rows"
                    changes[device] = demo(pg, device, assets)
                    notes[device] = earlier.examples(pg, device, {})
                    print(device, len(notes[device]), flush=True)
                    if not phone:
                        groups["earlier"] = list(core(pg, out, images))
                        print("previous", summary(groups["earlier"]), flush=True)
                        groups["directory"] = list(listings(pg, extra))
                        print("directory", summary(groups["directory"]), flush=True)
                    assert not events and all(r.startswith(url) for r in requests)
                    ctx.close()
            finally:
                browser.close()
        unit.tasks.select("reader")
        assert learn.signature(unit.pen.net) == fit["terminal"]
    assert len(groups["earlier"]) == 60 and len(groups["directory"]) == 40
    for k, v in changes["desktop"].items():
        assert all(
            changes["phone"][k][field] == x
            for field, x in v.items()
            if field != "seconds"
        )
    assert notes["desktop"].keys() == notes["phone"].keys()
    for k, v in notes["desktop"].items():
        assert all(
            v.get(col) == notes["phone"][k].get(col)
            for col in (
                "sha",
                "stop",
                "decision",
                "cut",
                "locations",
                "original",
                "rejected",
            )
        )
    items = groups["earlier"] + groups["directory"]
    assert all(row["same"] for row in items)
    files = {CHECK: c.rows(s.W / CHECK, items)}
    examples = {}
    (s.A / "examples").mkdir(exist_ok=True)
    for name, blob in assets.items():
        target = s.A / "examples" / name
        if not target.exists():
            c.install(target, lambda dst: dst.write(blob))
        assert target.read_bytes() == blob
        examples[name] = c.digest(blob)
    s.finish(
        "browser",
        t,
        b,
        meter,
        files=files,
        previous=previous,
        directory=pin,
        score=release.SCORE,
        weights=reader.READING,
        browser=version,
        restore_s=restore,
        assets=examples,
        demonstrations=changes,
        checks={key: len(value) for key, value in notes.items()},
        remote=0,
        replay={k: summary(rows) for k, rows in groups.items()},
        totals=summary(items),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
