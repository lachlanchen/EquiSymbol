"""A real localhost round trip. No publisher documents enter the browser."""

from __future__ import annotations

from base64 import b64decode
from io import BytesIO
from pathlib import Path
import shutil
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
import unicodedata

import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from equisymbol.document_eye import desk, session, runtime
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon, vocabulary
from . import examples as x, study as z
from .study import c, s


def score(text, expected, valid, numeric):
    def compact(v):
        return "".join(unicodedata.normalize("NFKC", v).lower().split())

    a = compact(text or "")
    b = compact(expected)
    normal = bool(
        valid
        and a
        and "".join(filter(str.isalnum, a)) == "".join(filter(str.isalnum, b))
    )
    strict = normal and (a == b or not numeric)
    return dict(text=text, valid=valid, normalized=normal, strict=strict)


def packet(content):
    obj = Carrier.receive(lexicon(), content)
    assert not obj.corrections
    return obj.ink


def quoted(photo, evidence, blobs):
    src = packet(blobs["source.eqg"])
    rgb = Image.open(photo).convert("RGB")
    meta = evidence["source"]
    assert list(rgb.size) == meta["dimensions"]
    assert len(src) == len(meta["rectangles"]) == meta["sites"]
    for cell, rect in zip(src.cells, meta["rectangles"], strict=True):
        a = cell.original().convert("RGB")
        patch = rgb.crop(rect)
        assert a.size == patch.size and a.tobytes() == patch.tobytes()
    ids = evidence["sites"]
    if ids:
        assert evidence["boxes"] == [meta["rectangles"][i] for i in ids]
        selected = src.take(ids)
        runtime.verify(
            blobs["answer.eqg"],
            blobs["answer.png"],
            evidence["answer_rectangles"],
            selected,
        )
    else:
        assert "answer.png" not in blobs and "answer.eqg" not in blobs
    return dict(inspected=len(src), selected=len(ids), source=src.fingerprint)


def visible(reply, folder, name):
    record = reply["record"]
    assets = {k: b64decode(v, validate=True) for k, v in reply["files"].items()}
    assert {k: c.digest(blob) for k, blob in assets.items()} == record["sha256"]
    for k, data in assets.items():
        assert k == Path(k).name
        if k.endswith(".eqg"):
            packet(data)
        if k.endswith(".png"):
            with Image.open(BytesIO(data)) as im:
                im.verify()
    # The only published pictures come from the supplied public input or output.
    sub = folder / name
    sub.mkdir()
    keep = {
        "answer.png",
        "answer.eqg",
        "question.png",
        "question.eqg",
        "selection.png",
        "source.eqg",
        "reference.png",
        "drawings.eqg",
        "sheet.png",
    }
    for method in ("wide", "guided"):
        keep.update(
            method + "-" + k
            for k in (
                "written.png",
                "written.eqg",
                "view.png",
                "decisions.eqg",
                "marks.eqg",
                "marks.png",
                "matches.png",
            )
        )
    for key, raw in assets.items():
        if key in keep:
            (sub / key).write_bytes(raw)
    if "evidence" in record:
        c.save(sub / "reading.json", record)
    return assets


def submit(tab, *, permit=False):
    with tab.expect_response(lambda r: r.url.endswith("/read"), timeout=120000) as conn:
        tab.locator("#submit").click()
    response = conn.value
    payload = response.json()
    tab.locator("#controls:not([disabled])").wait_for(state="attached", timeout=60000)
    if not response.ok:
        if permit and response.status == 400:
            return payload
        raise AssertionError((response.status, payload.get("error")))
    tab.locator("#results").wait_for(state="visible")
    tab.wait_for_function(
        """()=>Array.from(document.querySelectorAll('#results img')).every(i=>i.complete&&i.naturalWidth>0)""",
        timeout=12000,
    )
    return payload


def screen(tab, file):
    tab.evaluate("()=>document.fonts.ready")
    assert tab.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert tab.evaluate(
        "document.querySelector('#output').scrollWidth <= document.querySelector('#output').clientWidth+1"
    )
    tab.screenshot(path=file, full_page=True, animations="disabled")


def download(tab, key, want, work):
    selector = 'a[download="' + key + '"]'
    tab.locator(selector).first.wait_for(state="attached")
    with tab.expect_download() as task:
        tab.locator(selector).first.evaluate("a=>a.click()")
    assert task.value.suggested_filename == key
    path = work / ("check-" + key)
    task.value.save_as(path)
    got = path.read_bytes()
    path.unlink()
    assert got == want


def checks(tab, root, writer):
    rows = []
    for i, case in enumerate(x.cases()):
        src = root.parent / "sources" / (case["source"] + ".png")
        q = case["question"]
        if i % 3 == 0:
            tab.locator("#pageFile").set_input_files(src)
            tab.locator("#preview").wait_for(state="visible")
            tab.locator("#reuse").check()
        tab.locator("#questionInput").fill(q)
        tab.locator("#mode").select_option("compare" if writer else "extract")
        reply = submit(tab)
        assert reply["observation_reused"] == bool(i % 3)
        record = reply["record"]
        assets = visible(reply, root, case["name"])
        data = record["evidence"]
        marks = quoted(src, data, assets)
        result = {
            "extract": score(
                data["readback"], case["expected"], data["complete"], case["numeric"]
            )
        }
        for name, arm in record["written"].items():
            a = arm["answer"]
            key = name + "-written."
            runtime.verify(
                assets[key + "eqg"],
                assets[key + "png"],
                arm["rectangles"],
                packet(assets[key + "eqg"]),
            )
            trace = arm["trace"]
            if trace["sites"]:
                cells = packet(assets["source.eqg"]).take(trace["sites"])
                runtime.verify(
                    assets[name + "-marks.eqg"],
                    assets[name + "-marks.png"],
                    trace["cuts"],
                    cells,
                )
                assert trace["rectangles"] == [
                    data["source"]["rectangles"][j] for j in trace["sites"]
                ]
            else:
                assert name + "-marks.eqg" not in assets
            result[name] = score(
                a["text"], case["expected"], a["valid"], case["numeric"]
            )
        assert len(result) == (3 if writer else 1)
        if not i:
            tab.evaluate("window.scrollTo(0,0)")
            screen(tab, root / "desktop.png")
            chosen = (
                "wide-written.eqg"
                if writer
                else ("answer.eqg" if marks["selected"] else "source.eqg")
            )
            download(tab, chosen, assets[chosen], root)
            tab.locator("#language").click()
            tab.set_viewport_size({"width": 390, "height": 844})
            tab.evaluate("window.scrollTo(0,0)")
            screen(tab, root / "mobile.png")
            tab.set_viewport_size({"width": 1376, "height": 1000})
            tab.locator("#language").click()
            tab.locator("#results figure button").first.click()
            assert tab.locator("#zoom").is_visible()
            tab.locator("#close").click()
        rows.append(
            dict(
                **case,
                outcomes=result,
                marks=marks,
                seconds=reply["seconds"],
                reused=reply["observation_reused"],
                clipped=data["source"]["clipped"],
            )
        )
        print(
            case["name"],
            {k: v["strict"] for k, v in result.items()},
            marks["selected"],
            flush=True,
        )
    return rows


def attachments(tab, root, writer):
    tab.locator("#reset").click()
    text = "海棠书院周六举办课程。上午九点半古籍装帧，十一点纸张修复。字形设计课14:20开始，在青竹厅上课，林乔主讲。课程咨询请拨分机715。"
    q = x.SCHEDULE[0]
    tab.locator("#pageType").select_option("text")
    tab.locator("#pageInput").fill(text)
    tab.locator("#questionInput").fill(q)
    tab.locator("#mode").select_option("extract")
    result = submit(tab)
    example = visible(result, root, "typed")
    evidence = result["record"]["evidence"]
    download(tab, "question.eqg", example["question.eqg"], root)
    checked = {}
    for kind in ["ids", "glyphs", "q_image"]:
        if kind == "ids":
            for part, original in [("page", text), ("question", q)]:
                tab.locator(f"#{part}Type").select_option("ids")
                ids = vocabulary().encode(original)
                assert vocabulary().decode(ids) == original
                tab.locator(f"#{part}Input").fill(" ".join(map(str, ids)))
        if kind == "glyphs":
            for part, key in [("page", "source.eqg"), ("question", "question.eqg")]:
                tab.locator(f"#{part}Type").select_option("file")
                tab.locator(f"#{part}File").set_input_files(root / "typed" / key)
        if kind == "q_image":
            tab.locator("#questionFile").set_input_files(root / "typed/question.png")
        raw = submit(tab, permit=kind == "q_image")
        if "error" in raw:
            checked[kind] = dict(accepted=False)
            continue
        visible(raw, root, kind)
        new = raw["record"]["evidence"]
        same = {
            key: new[key] == evidence[key]
            for key in ("sites", "ink", "readback", "stop")
        }
        if kind != "q_image":
            assert all(same.values())
        checked[kind] = dict(accepted=True, same=same)
    tab.locator("#reset").click()
    tab.locator("#idle").wait_for(state="visible")
    assert tab.locator("#questionInput").input_value() == ""
    checked["typed"] = dict(
        page=text, question=q, readback=evidence["readback"], stop=evidence["stop"]
    )
    if writer:
        tab.locator("#pageType").select_option("none")
        for mode, task in (("ask", x.TRANSLATE), ("illustrate", x.ILLUSTRATE)):
            tab.locator("#questionInput").fill(task)
            tab.locator("#mode").select_option(mode)
            out = submit(tab)
            raw = visible(out, root, mode)
            data = out["record"]
            assert data["mode"] == mode
            checked[mode] = dict(
                question=task,
                returned=data["reply"],
                drawings=len(packet(raw["drawings.eqg"]))
                if "drawings.eqg" in raw
                else None,
            )
            tab.evaluate("window.scrollTo(0,0)")
            screen(tab, root / (mode + ".png"))
    return checked


def run_browser(model, output, writer):
    problems = []
    with desk.Application(model, 0) as desk_app:
        url = "http://" + desk_app.host + "/"
        thread = Thread(target=desk_app.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True,
                    args=[
                        "--disable-gpu",
                        "--disable-dev-shm-usage",
                        "--disable-background-networking",
                    ],
                )
                try:
                    if not writer:
                        x.sources(browser, output.parent / "sources")
                    tab = browser.new_page(
                        viewport={"width": 1376, "height": 1000},
                        locale="en-US",
                        accept_downloads=True,
                    )
                    tab.on("pageerror", lambda exc: problems.append(str(exc)))
                    tab.on(
                        "request",
                        lambda r: None
                        if r.url.startswith((url, "data:", "blob:"))
                        else problems.append(r.url),
                    )
                    tab.goto(url)
                    tab.locator("#controls:not([disabled])").wait_for(state="attached")
                    cases = checks(tab, output, writer)
                    extra = attachments(tab, output, writer)
                    assert not problems, problems
                    version = browser.version
                    tab.close()
                finally:
                    browser.close()
        finally:
            desk_app.shutdown()
            thread.join()
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", desk_app.server_port)) != 0
    return dict(version=version, cases=cases, extra=extra, verified_close=True)


def scorecard(cases):
    result = {}
    for key in cases[0]["outcomes"]:
        vals = [x["outcomes"][key] for x in cases]
        assert len(vals) == 9
        result[key] = {}
        for metric in ("normalized", "strict"):
            a = [item[metric] for item in vals]
            result[key][metric] = dict(
                notices=sum(a[:6]),
                article=sum(a[6:]),
                changes=sum(x and y for x, y in zip(a[:3], a[3:6], strict=True)),
            )
    return result


def files(path):
    return {
        str(p.relative_to(path)): c.sha(p)
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }


def trial(package, cpu=None):
    # open_model, not this launcher, takes the shared GPU for the writer case.
    torch.set_num_threads(1)
    tick = c.start()
    writer = cpu is not None
    name = "gpu" if writer else "cpu"
    assert not (x.DESK / (name + ".json")).exists()
    assert not (x.DESK / name).exists()
    bundle = z.read("package", package)
    pin = bundle["files"][runtime.NAME]
    bound = x.check() | c.common() | c.pins(x.runtime_files())
    if writer:
        source = x.sources_from_release(cpu)
        bound.update(c.pins([x.DESK / "cpu.json", z.R / "browser_gpu.py"]))
    assert not torch.cuda.is_initialized()
    start = s.energy() if writer else None
    with TemporaryDirectory(dir=z.W) as tmp:
        scene = Path(tmp)
        if writer:
            (scene / "sources").symlink_to(
                (x.DESK / "sources").resolve(), target_is_directory=True
            )
        root = scene / name
        root.mkdir()
        loading = perf_counter()
        with session.open_reader(pin=pin, writer=writer) as reader:
            elapsed = perf_counter() - loading
            info = reader.about
            outcome = run_browser(reader, root, writer)
            if writer:
                outcome["peak_cuda"] = torch.cuda.max_memory_allocated()
                outcome["measure"] = s.measure(start)
        grade = scorecard(outcome["cases"])
        print("browser results", grade, flush=True)
        if not writer:
            source = files(scene / "sources")
            shutil.move(str(scene / "sources"), x.DESK / "sources")
        assert source == files(x.DESK / "sources")
        content = files(root)
        c.verify(bound)
        shutil.move(str(root), x.DESK / name)
        assert content == files(x.DESK / name)
    key = c.save(
        x.DESK / (name + ".json"),
        dict(
            stage=name,
            bindings=bound,
            package=package,
            release=pin,
            source=source,
            files=content,
            summary=grade,
            model=info,
            load_seconds=elapsed,
            prior=cpu,
            cost=c.cost(tick),
            **outcome,
        ),
    )
    print(name, key, flush=True)


if __name__ == "__main__":
    import sys

    trial(sys.argv[1])
