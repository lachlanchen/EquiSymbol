"""Trace the photographed answers through the actual workstation interface."""

from base64 import b64decode
from collections import Counter
from contextlib import contextmanager
from io import BytesIO
import json
import sys
from time import perf_counter
from zipfile import ZipFile
import torch
from PIL import Image, ImageFont
from playwright.sync_api import sync_playwright

from equisymbol.letter_parts import desk, server, camera, marks
from equisymbol.phrase_ink import desk as loaded
from equisymbol.answer_runs import release as initial
from radial.ilm.tokens import vocabulary
from research.answer_runs import browser as first
from research.pictured_reading import browser as last, study as previous
from research.phrase_ink import learn
from . import replies, capture, print_pages as photos, study as s
from .study import c

PLAN = "507c2b2f155a9ce01932c48397170f059abde9d0fa648f8b0c725b45906cc596"
PRIOR = "bf9026780f88d45ee77964bcbc17a1b8dcc464a2d63fee2e7de0ace75d9149fd"
OLD = first.old
FIXTURES = {
    "de": (
        "Am Freitag fährt der Zug nach {}. Am Samstag fährt er nach Berlin.",
        ("München", "Köln"),
        "Wohin fährt der Zug am Freitag?",
    ),
    "es": (
        "La reunión del lunes será en {}. La del martes será en Lima.",
        ("Córdoba", "León"),
        "¿En qué ciudad será la reunión del lunes?",
    ),
    "vi": (
        "Chuyến tàu sáng nay đi {}. Chuyến tàu chiều đi Đà Nẵng.",
        ("Huế", "Hà Nội"),
        "Chuyến tàu sáng nay đi đâu?",
    ),
}


@contextmanager
def connected(machine):
    with server.foreground(machine) as app:

        class Capture(app.RequestHandlerClass):
            def do_POST(self):
                OLD._wire.clear()
                return super().do_POST()

            def push(self, **data):
                if data["event"] == "result":
                    data["citation"] = server.main.parent.REQUEST.get()["citation"]
                    data["photograph"] = server.main.OPTIONS.get().get("photo")
                OLD._wire.append(json.dumps(data, ensure_ascii=False, allow_nan=False))
                return super().push(**data)

        app.RequestHandlerClass = Capture
        yield app.url + "/"


def provide(pg, field, data):
    if isinstance(data, str):
        pg.locator("#" + field).fill(data)
    elif isinstance(data, list):
        OLD.attach(pg, json.dumps(data).encode(), field + ".json", field)
    elif data.startswith(b"eqread01"):
        OLD.attach(pg, data, field + ".eqr", field)
    else:
        OLD.attach(pg, data, field + ".png", field)


def locate(pg, res, photo, question):
    stats = Counter()
    trail = res["trace"]
    for name, src, kind in (
        ("source", photo, "picture"),
        ("question", question, "question_picture"),
    ):
        crop = trail[kind]
        if not (isinstance(src, bytes) and src.startswith(b"\x89PNG")):
            assert crop is None
            continue
        image = camera.picture(src)
        sheet = first.opened(res[name])
        assert (
            c.digest(image.tobytes()) == crop["rgba"]
            and list(image.size) == crop["size"]
        )
        assert res[name]["sha"] == crop["source"]
        assert camera.witness(image, sheet, crop["cuts"]) == crop["crops"]
        stats["crops"] += crop["crops"]
        stats["pictures"] += 1
        if name == "source":
            with Image.open(BytesIO(b64decode(res["photograph"]))) as screen:
                present = image.convert("RGB")
                present.thumbnail((1800, 1800))
                assert (
                    screen.size == present.size
                    and screen.tobytes() == present.tobytes()
                )
            pg.wait_for_function(
                "()=>document.getElementById('places')?.dataset.marks!=null"
            )
            view = pg.locator("#places")
            assert view.is_visible()
            spans = trail["writing"]["intervals"]
            if len(spans) > 1:
                idx = int(view.get_attribute("data-occurrence"))
                if idx:
                    pg.locator(".match-bar button").first.click()
            for n, (i, j) in enumerate(spans):
                if n:
                    pg.locator(".match-bar button").nth(1).click()
                total = sum(b is not None for b in crop["cuts"][i:j])
                assert int(view.get_attribute("data-marks")) == total
                stats["highlighted"] += total
            if len(spans) > 1:
                pg.locator(".match-bar button").nth(1).click()
    return stats


def request(pg, left, right, files=False):
    OLD.clear(pg, "answer")
    pg.locator("#reader").select_option("page")
    pg.locator("#layout").select_option("letters")
    assert not pg.locator("#script").is_visible()
    provide(pg, "p", left)
    provide(pg, "q", right)
    result, elapsed = first.answer(pg, files=files, allow_error=True)
    if not result:
        return None, None, {}
    t = result["trace"]
    assert t["layout"] == "letters" and t["parameters"] == initial.READING
    return result, elapsed, locate(pg, result, left, right)


def fingerprint(result):
    t = result["trace"]
    return dict(
        page=result["source"]["sha"],
        question=result["question"]["sha"],
        status=t["status"],
        answer=t["reply_sha256"],
        quote=t["citation_sha256"],
        actions=[k["action"] for k in t["writing"]["steps"]],
        interval=t["bounds"],
        stop=t["writing"]["stop"],
    )


def reenter(pg, answer):
    if not answer:
        return False
    OLD.clear(pg, "read")
    pg.locator("#layout").select_option("letters")
    OLD.attach(pg, b64decode(answer["packet"]), "result.eqr")
    _, opened, _, _ = OLD.run(pg, "read")
    assert opened["packet"] == answer["packet"] and opened["text"] == answer["text"]
    return True


def public(pg, device, assets):
    observations = {}
    face = ImageFont.truetype(str(marks.FONT), 28)
    for k, (source, places, question) in FIXTURES.items():
        for pos, location in enumerate(places):
            text = source.format(location)
            tag = f"{device}-{k}-{pos}"

            def pic(txt):
                return photos.print_field(txt, face, width=621)[0]

            page, query = pic(text), pic(question)
            out, seconds, meta = request(pg, page, query, True)
            if out is None:
                observations[tag] = dict(error=True)
                continue
            stats = fingerprint(out)
            assets[k + "-" + str(pos) + ".png"] = page
            assets[k + "-query.png"] = query
            for key in ("source", "question", "answer", "citation"):
                if out[key]:
                    for field, suffix in (
                        ("packet", ".eqr"),
                        ("marks", "-ink.png"),
                        ("original", ".png"),
                    ):
                        if out[key][field]:
                            assets[f"{tag}-{key}" + suffix] = b64decode(out[key][field])
            assets[tag + ".png"] = pg.screenshot(full_page=True)
            assets[tag + ".json"] = (
                json.dumps(out["trace"], ensure_ascii=False, indent=2) + "\n"
            ).encode()
            with pg.expect_download() as download:
                pg.locator("#location button").click()
            assets[tag + "-marked.png"] = download.value.path().read_bytes()
            written = out["answer"]["text"] if out["answer"] else ""
            log = dict(
                text=written,
                requested=location,
                hit=written == location and stats["stop"] == "eos",
                stats=stats,
                observed=out["source"]["text"],
                question_seen=out["question"]["text"],
                seconds=seconds,
                geometry=meta,
                reentered=reenter(pg, out["answer"]),
            )
            stored = [b64decode(out[key]["packet"]) for key in ("source", "question")]
            repeat, _, _ = request(pg, *stored)
            assert repeat and fingerprint(repeat) == stats
            digital, _, _ = request(pg, text, question)
            ids, _, _ = request(
                pg, vocabulary().encode(text), vocabulary().encode(question)
            )
            assert digital and ids and fingerprint(digital) == fingerprint(ids)
            log["typed"] = digital["answer"]["text"] if digital["answer"] else ""
            log["typed_status"] = digital["trace"]["status"]
            observations[tag] = log
            print(tag, stats["status"], log["hit"], meta["crops"], flush=True)
    return observations


def make_panel(result):
    results = s.read("result", result["result"])
    proof = s.read("reopen", results["reopen"])
    answers = s.read("replies", proof["answers"])
    data = s.read("population", proof["population"])
    stream = s.read("capture", answers["capture"])
    pages = s.read("print", stream["print"])
    counts = Counter()
    panel = {}
    for row in s.rows(data, photos.r.PAGES):
        lang = row["lang"]
        if counts[lang] >= 4:
            continue
        panel[row["rank"]] = row
        counts[lang] += 1
    assert len(panel) == 12 and set(counts.values()) == {4}
    shots = {
        (x["rank"], x["face"]): x
        for x in s.rows(pages, photos.ROSTER)
        if x["rank"] in panel
    }
    with ZipFile(s.file(pages, photos.PIXELS)) as z:
        for v in s.rows(answers, replies.DECISIONS):
            k = v["rank"]
            if k not in panel or v["mode"] not in ("parts", "typed"):
                continue
            if v["face"]:
                shot = shots[k, v["face"]]
                p, q = (photos.contents(z, shot[f], "png") for f in photos.FIELDS)
            else:
                p, q = panel[k]["p"], panel[k]["q"]
            yield p, q, v


def repeat(pg, inputs):
    for x, y, v in inputs:
        out, elapsed, meta = request(pg, x, y)
        r = dict(
            rank=v["rank"],
            lang=v["lang"],
            face=v["face"],
            seconds=elapsed,
            geometry=meta,
        )
        if out is None or not v["reply"]:
            yield dict(**r, failed=out is None, expected_failure=v["missing"])
        else:
            a = v["reply"]
            expected = dict(
                page=v["p"],
                question=v["q"],
                status=a["status"],
                answer=a["packet"],
                quote=a["quote"],
                actions=[k["action"] for k in a["decisions"]],
                interval=a["interval"],
                stop=a["stop"],
            )
            actual = fingerprint(out)
            yield dict(
                **r,
                actual=actual,
                expected=expected,
                matches={k: actual[k] == z for k, z in expected.items()},
            )


def comparison(log):
    stats = Counter()
    for row in log:
        same = row.get("matches", {})
        stats["total"] += 1
        stats["failures"] += not bool(same)
        stats["all"] += bool(same) and all(same.values())
        stats["crops"] += row["geometry"].get("crops", 0)
        stats.update({k: int(z) for k, z in same.items()})
    return dict(stats)


def private_save(log):
    key = "browser-replay.gz"
    return {key: c.rows(s.W / key, log)}


def public_save(assets):
    out = s.A / "examples"
    out.mkdir(exist_ok=True)
    files = {}
    for name, payload in assets.items():
        path = out / name
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError(f"Preserve {name}")
        else:
            path.write_bytes(payload)
        files[name] = c.digest(payload)
    return files


def main(pin):
    from equisymbol.letter_parts import release

    check = s.read("check", pin)
    assert release.CHECK == pin
    before = previous.read("browser", PRIOR)
    train = replies.original.read("fit", initial.FIT)
    t, b = s.begin(
        "browser",
        s.path("check"),
        s.path("parts"),
        s.path("replies"),
        s.path("result"),
        c.check(s.A / "workstation.md", PLAN),
        *before["bindings"],
        previous.path("browser"),
        "tools/ilm-reading-letters",
        "tests/test_letter_application.py",
        s.R / "browser.py",
        *(
            s.E / k
            for k in (
                "release.py",
                "desk.py",
                "cli.py",
                "port.py",
                "server.py",
                "options.js",
            )
        ),
        *capture.bindings(),
        gpu=True,
    )
    inputs = list(make_panel(check))
    assert len(inputs) == 36
    meter = replies.original.earlier.energy.energy()
    since = perf_counter()
    assets = {}
    demo = {}
    old_seen = 0
    private = []
    with loaded.session() as shared:
        unit = desk.Desk(shared)
        unit.tasks.select("reader")
        assert learn.signature(unit.standard.net) == train["terminal"]
        torch.cuda.synchronize()
        startup = perf_counter() - since
        print("ready", startup, flush=True)
        with connected(unit) as url, sync_playwright() as pw:
            chromium = pw.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-extensions",
                    "--disable-background-networking",
                ],
            )
            try:
                version = chromium.version
                for key in ("desktop", "phone"):
                    phone = key == "phone"
                    context = chromium.new_context(
                        viewport=dict(
                            width=390 if phone else 1430, height=844 if phone else 1000
                        ),
                        is_mobile=phone,
                        has_touch=phone,
                        locale="zh-CN" if phone else "en-US",
                        accept_downloads=True,
                    )
                    pg = context.new_page()
                    events = []
                    requests = []
                    pg.set_default_timeout(100000)
                    pg.on("pageerror", lambda x: events.append(str(x)))
                    pg.on("request", lambda r: requests.append(r.url))
                    pg.goto(url)
                    assert pg.locator("#layout").input_value() == "rows"
                    demo.update(public(pg, key, assets))
                    if not phone:
                        private = list(repeat(pg, inputs))
                        print("held", comparison(private), flush=True)
                    control = last.demo(pg, key, {})
                    for name, example in control.items():
                        assert all(
                            k == "seconds"
                            or before["demonstrations"][key][name][k] == v
                            for k, v in example.items()
                        )
                        old_seen += 1
                    assert not events and all(q.startswith(url) for q in requests)
                    context.close()
            finally:
                chromium.close()
        assert learn.signature(unit.standard.net) == train["terminal"]
    same = Counter()
    for key in FIXTURES:
        for n in range(2):
            end = f"-{key}-{n}"
            a, d = (demo[tag + end] for tag in ("desktop", "phone"))
            assert {k: v for k, v in a.items() if k != "seconds"} == {
                k: v for k, v in d.items() if k != "seconds"
            }
            same["complete"] += "stats" in a
            same["matched"] += a.get("hit", False)
            same["reopened"] += a.get("reentered", False)
    assert len(private) == 36 and old_seen == 4
    files = private_save(private)
    s.finish(
        "browser",
        t,
        b,
        board=meter,
        check=pin,
        previous=PRIOR,
        browser=version,
        startup=startup,
        files=files,
        assets=public_save(assets),
        network_requests_outside_app=0,
        device_agreement=True,
        retained_examples=old_seen,
        results=demo,
        digital=same,
        comparison={
            f or "typed": comparison([w for w in private if w["face"] == f])
            for f in ("", *photos.r.FACES)
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
