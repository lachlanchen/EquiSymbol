"""Publish complete examples drawn from six technical reports on this reader.

Use the first paragraph as published before any question is sent. The
server receives ordinary requests. It never receives a reference answer.
"""

import os
from pathlib import Path
import re
import json
import sys

from playwright.sync_api import sync_playwright

import ilm_client as client
from radial.ilm.tokens import vocabulary
from research.reading_conversation import browser, integration
from .live import A, R, W, RELEASE, c, run, TemporaryDirectory

PLAN = "9385f90a61667047dfd35918c40aad756e84cdd88f9d8f785a6c27eae928f030"
ITEMS = "4b18eec410491af15b63b5c84bf38af3a8328eceae7d1071465bff54f0b324a9"
D = A / "cards"
METHODS = ("typed", "ids", "glyphs", "picture")


def paragraph(row):
    path = c.check(A.parent / row["key"] / "README.md", row["sha256"])
    _, empty, p = path.read_text().splitlines()[:3]
    assert not empty
    p = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", p).replace("*", "")
    assert all(u not in p for u in "[]*_")
    for q, ref in row["queries"]:
        assert q.endswith("?") and ref in p
    return p


def equal(text, expected):
    return (
        isinstance(text, str)
        and text.strip().removesuffix(".").casefold() == expected.casefold()
    )


def screen(tab, text, is_page):
    tab.set_content("""<!DOCTYPE html><html lang=en>
    <meta charset=utf-8><style>
    body { margin:0; background:white; color:#24292e }
    article { width:696px; padding:22px 25px; font:21px/1.5 serif; }
    .ask { font:21px/1.45 sans-serif; max-width:660px; width:max-content; }
    </style><article></article></html>""")
    card = tab.locator("article")
    card.evaluate(
        "(n,[s,page])=>{n.textContent=s;if(!page)n.className='ask'}", [text, is_page]
    )
    assert card.text_content() == text
    return card.screenshot()


def write(path, data):
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    assert path.read_bytes() == data
    return str(path), c.digest(data)


def render(gpu, examples):
    # The CPU pass reuses the files of the GPU pass. Keep browser choice fixed.
    inputs = {}
    with sync_playwright() as pw:
        app = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            tab = app.new_page(
                viewport={"width": 1024, "height": 1400},
                device_scale_factor=1,
                locale="en-US",
            )
            for row in examples:
                directory = D / row["key"]
                if gpu:
                    directory.mkdir(parents=True, exist_ok=True)
                files = [
                    ("page.png", paragraph(row)),
                    *((f"q{i}.png", v[0]) for i, v in enumerate(row["queries"], 1)),
                ]
                for name, text in files:
                    dest = directory / name
                    assert gpu or dest.is_file()
                    raw = screen(tab, text, name == "page.png")
                    path, pin = write(dest, raw)
                    inputs[path] = pin
                prompt = directory / "text.txt"
                assert gpu or prompt.is_file()
                path, pin = write(prompt, (paragraph(row) + "\n").encode())
                inputs[path] = pin
            assert len(inputs) == 24
            return inputs, app.version
        finally:
            app.close()


def input_values(row, method, turns):
    title = row["key"]
    body = paragraph(row)
    queries = [q for q, _ in row["queries"]]
    if method == "typed":
        return [body, *queries]
    if method == "ids":
        return [list(vocabulary().encode(t)) for t in [body, *queries]]
    if method == "picture":
        return [(D / title / f).read_bytes() for f in ("page.png", "q1.png", "q2.png")]
    if method != "glyphs":
        raise ValueError(method)
    if not all(turns):
        return None
    one, two = turns
    return [one.files["page.eqg"], one.files["question.eqg"], two.files["question.eqg"]]


def step_data(reply):
    r = reply.record
    item = r["reading"]
    return dict(
        reader=item["reader"],
        page=item["page"],
        query=item["question"]["packet"],
        answer=item["answer"]["packet"],
        original=item["source"]["packet"],
        hypothesis=(item["view"] or r["page"])["packet"],
        stop=item["action"],
        number=r["number"],
        answer_picture=item["answer"]["png"],
        original_picture=item["source"]["png"],
        text=item["answer"]["text"],
        box=None if item["evidence"] is None else item["evidence"]["boxes"],
        history=item["previous"],
        confidence=item["probability"],
    )


def route(row, method, typed, client_api, gpu, outputs):
    values = input_values(row, method, typed)
    title = row["key"]
    bad = "Source stream unavailable" if values is None else ""
    states = []
    for index in range(2):
        ref = row["queries"][index][1]
        item = dict(key=title, method=method, position=index + 1)
        if not bad:
            page, q1, q2 = values
            try:
                answer = (
                    client_api.ask(q1, page, mode="study")
                    if index == 0
                    else client_api.follow(q2)
                )
            except (client.ReadingError, ValueError) as e:
                bad = str(e)
        if bad:
            states.append(dict(**item, error=bad, correct=False))
            bad = "No conversation"
            if method == "typed":
                typed.append(None)
            continue
        frame = step_data(answer)
        assert frame["number"] == index + 1
        if method == "typed":
            typed.append(answer)
        if method == "picture" and gpu:
            for file in (
                "source.png",
                "source.eqg",
                "answer.png",
                "answer.eqg",
                "page-marked.png",
            ):
                if file == "page-marked.png" and not frame["box"]:
                    continue
                name, pin = write(D / title / f"{index+1}-{file}", answer.files[file])
                outputs[name] = pin
        states.append(dict(**item, reading=frame, correct=equal(frame["text"], ref)))
    return states


def aggregate(records):
    primary = {k: {} for k in METHODS}
    counts = {}
    for r in records:
        key = (r["key"], r["position"])
        assert key not in primary[r["method"]]
        primary[r["method"]][key] = r
    for k, d in primary.items():
        assert len(d) == 12
        counts[k] = dict(
            exact=sum(v["correct"] for v in d.values()),
            ready=sum("reading" in v for v in d.values()),
        )
    same = {}
    for k in ("ids", "glyphs"):
        total = {}
        for f in ("page", "query", "answer", "original", "box", "text", "stop"):
            total[f] = sum(
                "reading" in row
                and "reading" in primary["typed"][key]
                and row["reading"][f] == primary["typed"][key]["reading"][f]
                for key, row in primary[k].items()
            )
        same[k] = total
    return counts, same


def nominated(records):
    choices = {}
    for row in records:
        if row["method"] != "picture":
            continue
        choices.setdefault("exact" if row["correct"] else "miss", row)
    return choices


def command(example, all_rows):
    directory = D / example["key"]

    def path(i):
        return str((directory / i).resolve())

    with TemporaryDirectory(dir=W) as location:
        folder = Path(location).resolve()
        expected = [
            r
            for r in all_rows
            if r["method"] == "picture" and r["key"] == example["key"]
        ]
        cmd = [
            str(Path("tools/ilm-read").resolve()),
            "--mode",
            "study",
            "--document",
            path("page.png"),
            "--ask-file",
            path("q1.png"),
            "--follow-file",
            path("q2.png"),
            "--out",
            "local",
        ]
        out = run(cmd, cwd=folder, capture_output=True, timeout=120)
        if any("error" in e for e in expected):
            assert out.returncode != 0
            return dict(code=out.returncode)
        assert out.returncode == 0, out.stderr[-150:]
        for i, e in enumerate(expected, 1):
            answer = integration.saved(folder / "local" / f"{i:02}")
            replay(step_data(answer), e["reading"])
        return dict(code=out.returncode, turns=2)


def replay(one, two):
    assert {k: v for k, v in one.items() if k != "confidence"} == {
        k: v for k, v in two.items() if k != "confidence"
    }


def screenshot(example, all_rows, gpu, label):
    directory = D / example["key"]
    issues = []
    with sync_playwright() as pw:
        app = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            tab = app.new_page(
                viewport=dict(width=1344, height=960)
                if label == "exact"
                else dict(width=406, height=870),
                locale="en-US",
            )
            tab.on("pageerror", lambda e: issues.append(str(e)[:100]))
            tab.on(
                "request",
                lambda r: None
                if r.url.startswith((browser.ROOT, "blob:", "data:"))
                else issues.append("external request"),
            )
            assert tab.goto(browser.ROOT).ok
            tab.locator("#send:enabled").wait_for()
            tab.locator("#page").set_input_files(str(directory / "page.png"))
            prompt = False
            for i in range(1, example["position"] + 1):
                tab.locator("#qfile").set_input_files(str(directory / f"q{i}.png"))
                expected = next(
                    r
                    for r in all_rows
                    if r["method"] == "picture"
                    and r["key"] == example["key"]
                    and r["position"] == i
                )
                if "error" in expected:
                    with tab.expect_response("**/read") as req:
                        tab.click("#send")
                    assert req.value.status == 400
                    prompt = True
                    break
                raw, _ = browser.click(tab, fresh=i == 1)
                replay(step_data(client._checked(raw)), expected["reading"])
            if not prompt:
                detail = tab.locator("#thread article").nth(example["position"] - 1)
                detail.scroll_into_view_if_needed()
                tab.evaluate(
                    "Promise.all([...document.images].map(i=>i.decode().catch(()=>false)))"
                )
            assert tab.evaluate(
                "document.documentElement.scrollWidth<=window.innerWidth+1"
            )
            data = tab.screenshot()
            assert not issues, issues
            if gpu:
                write(D / f"{label}.png", data)
            return c.digest(data)
        finally:
            app.close()


def main(device):
    from research.turn_memory import desk

    t = c.timeline()
    assert device in ("gpu", "cpu") and len(os.sched_getaffinity(0)) == 1
    gpu = device == "gpu"
    W.mkdir(parents=True, exist_ok=True)
    examples = c.read(A / "questions.json", ITEMS)
    assert len(examples) == 6
    files = [
        R / "examples.py",
        R / "live.py",
        R / "__init__.py",
        c.check(A / "public.md", PLAN),
        c.check(A / "questions.json", ITEMS),
        *desk.FILES,
        "equisymbol/desktop_capture.py",
        "equisymbol/stream_camera.py",
        "equisymbol/line_capture.py",
        "equisymbol/document_eye/standalone.py",
        *(c.check(A.parent / r["key"] / "README.md", r["sha256"]) for r in examples),
    ]
    b = c.pins(files)
    api = client.Reader()
    info = api.capabilities()["about"]
    assert info["only"] == "study" and info["device"] == ("cuda:0" if gpu else "cpu")
    if gpu:
        assert info["release"] == RELEASE
    inputs, version = render(gpu, examples)
    c.verify(inputs)
    out = {}
    results = []
    for row in examples:
        typed = []
        for method in METHODS:
            results.extend(route(row, method, typed, api, gpu, out))
    counts, parity = aggregate(results)
    print(json.dumps([counts, parity]), flush=True)
    selected = {}
    for role, item in nominated(results).items():
        frame = screenshot(item, results, gpu, role)
        selected[role] = dict(
            key=item["key"],
            position=item["position"],
            command=command(item, results),
            screenshot=frame,
        )
        if gpu:
            out[str(D / (role + ".png"))] = frame
    c.verify(b)
    c.verify(out)
    assert all(
        r["reading"]["reader"] == info["release"] for r in results if "reading" in r
    )
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 1800
    pin = c.save(
        A / f"{device}.json",
        dict(
            reader=info["release"],
            cost=cost,
            bindings=b,
            device=device,
            entries=results,
            totals=counts,
            equality=parity,
            selected=selected,
            inputs=inputs,
            files=out,
            browser=version,
        ),
    )
    check = c.read(A / f"{device}.json", pin)
    scores, recovered = aggregate(check["entries"])
    assert scores == counts and recovered == parity
    assert sum(x.stat().st_size for x in D.rglob("*") if x.is_file()) < 1 << 30
    print("examples-" + device, pin, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
