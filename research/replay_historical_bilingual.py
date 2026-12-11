"""Verify the public chat API and browser with the frozen source and real emitted IDs."""

import base64
import hashlib
import json

from playwright.sync_api import sync_playwright

from research.historical_bilingual import REPORT, read
from research.vision_data import atom


def replay():
    # First both-field success in roster order whose entire English field is one word.
    grades = read(REPORT / "result.json")["grades"]
    outputs = read(REPORT / "outputs.json")
    from pathlib import Path

    chosen = next(
        row
        for row, grade in zip(outputs, grades, strict=True)
        if row["arm"] == "fitted"
        and row["condition"] == "matched"
        and grade["both"]
        and read(Path("docs/glyphs/sources") / (str(ord(row["head"]) % 128) + ".json"))[
            row["head"]
        ]["definition"].isalpha()
    )
    with sync_playwright() as browser:
        chrome = browser.chromium.connect_over_cdp("http://127.0.0.1:9478")
        context = chrome.contexts[0]
        page = (
            next((t for t in context.pages if "/glyphs/" in t.url), None)
            or context.new_page()
        )
        page.goto("http://127.0.0.1:8182/glyphs/?char=" + chosen["head"])
        page.bring_to_front()
        page.locator("#chat").wait_for()
        page.locator("#mode").select_option("bilingual_entry")
        page.locator("#question").fill(chosen["prompt"])
        with page.expect_response(
            lambda reply: reply.url.endswith("/v1/chat"), timeout=240000
        ) as result:
            page.locator("#ask button").click()
        reply = result.value
        payload = reply.request.post_data_json
        assert payload["reader"] == "bilingual_entry"
        assert (
            hashlib.sha256(
                base64.b64decode(payload["messages"][0]["image"])
            ).hexdigest()
            == chosen["source"]
        )
        assert reply.ok, reply.text()
        answer = reply.json()
        assert answer["adapter_sha256"] == read(REPORT / "fit.json")["weights"]
        for key in ("text", "ids", "stop"):
            assert answer[key] == chosen[key]
        page.wait_for_function('document.querySelectorAll("#turns p").length === 2')
        assert page.locator("#turns p").last.inner_text() == answer["text"]
        page.evaluate("window.scrollTo(0,0)")
        dest = REPORT / "browser.png"
        page.screenshot(path=str(dest), full_page=True)
        atom(
            REPORT / "browser.json",
            dict(
                head=chosen["head"],
                question=chosen["prompt"],
                source=chosen["source"],
                answer=answer["text"],
                ids=answer["ids"],
                stop=answer["stop"],
                device=answer["device"],
                weights=answer["adapter_sha256"],
                screenshot=hashlib.sha256(dest.read_bytes()).hexdigest(),
            ),
        )
        print(chosen["head"], answer["text"], flush=True)


if __name__ == "__main__":
    replay()
