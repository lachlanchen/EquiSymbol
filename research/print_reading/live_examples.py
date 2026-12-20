"""Public audit on six declared requests, keeping all answers including errors."""

import re
from threading import Thread
from playwright.sync_api import sync_playwright
from equisymbol import stream_room
from equisymbol.visual_dialogue import ink, reading, exchange
from research.visual_dialogue import common as c

LIMIT = 128


def questions(path):
    data = re.findall(r"^([1-6])\. “([^”]+)”$", path.read_text(), re.M)
    assert [a for a, _ in data] == list("123456")
    return [t for _, t in data]


def answer(reader, request, root):
    turn, way = reader.read_stream(request, limit=LIMIT)
    info, data = turn.export(reader.model)
    info["reading"] = way
    exchange.save(root, info, data)
    return signature(turn)


def signature(turn):
    return {
        "answer": c.digest(turn.glyphs.payload),
        "decisions": c.digest(
            reading.Carrier.make(reading.lexicon(), turn.result.answer.raw).payload
        ),
        "stop": turn.result.answer.stop,
        "text": turn.result.answer.text,
        "control": list(turn.result.answer.feedback),
    }


def demonstration(readers, text, folder):
    folder.mkdir()
    current = readers["photo"]
    data = {"typed": answer(current, text, folder / "typed")}
    restored = reading.folder(folder / "typed" / "question")
    tok = current.model.proc.tokenizer.encode(text, add_special_tokens=False)
    ids = exchange.pieces({"vocabulary": "qwen", "ids": tok})
    assert ids.text == restored.spelling() == text
    for label, q in (("glyphs", restored), ("tokens", ids)):
        data[label] = signature(current.ask(q, limit=LIMIT))
    for key, damage in (("ordinary", 0), ("altered", 13)):
        raw = reading.png(ink.snapshot(text, damage=damage, serif=bool(damage)))
        for mode in ("photo", "choice"):
            data[key + "-" + mode] = answer(
                readers[mode], raw, folder / f"{key}-{mode}"
            )
        path = folder / f"{key}-photo" / "question/proposed.eqg"
        if path.is_file():
            reading_only = reading.restore({"glyphs.eqg": path.read_bytes()})
            data[key + "-marks"] = answer(
                current, reading_only, folder / f"{key}-marks"
            )
        else:
            data[key + "-marks"] = None
    return data


def submit(tab, server):
    tab.locator("#send:enabled").click()
    tab.locator(".turn").last.locator(".actions").first.wait_for(state="attached")
    tab.locator("#send:enabled").wait_for()
    assert not tab.locator("#error").inner_text()
    with server.running:
        _, chat = next(reversed(server.tabs.values()))
        turn = chat.last
        assert turn
        return signature(turn)


def save(tab, label, path):
    with tab.expect_download() as target:
        tab.get_by_role("button", name=label, exact=True).click()
    target.value.save_as(path)
    tab.locator("#send:enabled").wait_for()
    return path.read_bytes()


def browser(reader, root, texts, answers):
    results = []
    with stream_room.Room(0, reader) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with sync_playwright() as pw:
                web = pw.chromium.launch(headless=True, args=["--disable-gpu"])
                try:
                    for i, lang in enumerate(("en", "zh")):
                        folder = root / str(i + 1)
                        tab = web.new_page(
                            viewport={"width": 1270, "height": 1024},
                            accept_downloads=True,
                        )
                        tab.set_default_timeout(90000)
                        errors = []
                        tab.on("pageerror", lambda x: errors.append(str(x)))

                        def start():
                            tab.goto(
                                f"http://127.0.0.1:{server.server_port}/?lang={lang}"
                            )
                            tab.locator("#send:enabled").wait_for()
                            tab.locator("#limit").evaluate(
                                "(s,n)=>s.add(new Option(n,n,true,true))", str(LIMIT)
                            )

                        start()
                        tab.fill("#question", texts[i])
                        typed = submit(tab, server)
                        start()
                        with tab.expect_file_chooser() as fc:
                            tab.click("#addQuestion")
                        fc.value.set_files(folder / "altered-photo/question.png")
                        tab.wait_for_selector("#questionTag:visible")
                        photo = submit(tab, server)
                        pane = (
                            tab.locator("details")
                            .filter(
                                has_text=("Character cuts" if not i else "单字切分")
                            )
                            .last
                        )
                        pane.locator("summary").first.click()
                        pane.locator("input[type=checkbox]").first.check()
                        staged = folder / "altered-photo" / "question"
                        for mode, name in [
                            (
                                "crops",
                                "Save original cuts" if not i else "保存原始切片",
                            ),
                            (
                                "proposed",
                                "Save proposed glyphs" if not i else "保存估读字形",
                            ),
                        ]:
                            downloaded = folder / ("browser-" + mode + ".eqg")
                            assert (
                                save(tab, name, downloaded)
                                == (staged / (mode + ".eqg")).read_bytes()
                            )
                        tab.screenshot(path=str(folder / "browser.png"), full_page=True)
                        tab.get_by_role(
                            "button",
                            name="Use as question" if not i else "用作问题",
                            exact=True,
                        ).click()
                        tab.wait_for_selector("#questionTag:visible")
                        if tab.locator("#follow").is_checked():
                            tab.locator("#follow").uncheck()
                        marks = submit(tab, server)
                        rendered = {
                            "typed": typed,
                            "altered-photo": photo,
                            "altered-marks": marks,
                        }
                        results.append(
                            dict(
                                lang=lang,
                                outputs=rendered,
                                same={
                                    k: record == answers[i][k]
                                    for k, record in rendered.items()
                                },
                            )
                        )
                        assert not errors, errors
                        tab.close()
                finally:
                    web.close()
        finally:
            server.shutdown()
            worker.join()
    return results


def exercise(readers, root, plan):
    texts = questions(plan)
    replies = [
        demonstration(readers, line, root / str(i + 1)) for i, line in enumerate(texts)
    ]
    matches = sum(r["typed"] == r["glyphs"] == r["tokens"] for r in replies)
    screenshots = browser(readers["photo"], root, texts, replies)
    registry = c.save(
        root / "answers.json",
        dict(questions=texts, replies=replies, interface=screenshots),
    )
    return dict(
        seal=registry,
        typed_equivalent=matches,
        questions=len(texts),
        ui_same=sum(sum(r["same"].values()) for r in screenshots),
        files={
            str(f.relative_to(root)): c.sha(f) for f in root.rglob("*") if f.is_file()
        },
    )
