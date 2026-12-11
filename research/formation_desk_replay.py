from pathlib import Path
from playwright.sync_api import sync_playwright
from research.formation_views import REPORT, DATA, QUESTION
from research.historical_bilingual import read
from research.vision_data import atom
from research.chat_assets import checksum
import base64, hashlib
from urllib.parse import quote

out = read(REPORT / "results.json")
assert out["specialist_qualified"]
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("case", choices=("hit", "miss"))
case = parser.parse_args().case
natural = REPORT.parent / "natural-formation"
transfer = (
    read(natural / "results.json") if (natural / "results.json").is_file() else {}
)
if transfer.get("replace"):
    directory = natural
    release = transfer
    grades = release["details"]["natural"]["full"]
    first = next(
        r for r in release["expected"] if grades[r["head"]]["joint"] == (case == "hit")
    )
    prompt = first["prompt"]
    records = directory / "natural.json"
    key = "image"
else:
    directory = REPORT
    release = out
    grades = {
        r["head"]: r
        for r in out["grades"]
        if r["view"] == "full" and r["arm"] == "candidate"
    }
    first = next(
        r
        for r in read(DATA / "test.json")
        if grades[r["head"]]["joint"] == (case == "hit")
    )
    prompt = QUESTION
    records = directory / "candidate.json"
    key = "png"
c = first["head"]
original = next(r for r in read(records) if r["head"] == c and r["view"] == "full")
with sync_playwright() as client:
    browser = client.chromium.connect_over_cdp("http://127.0.0.1:9478")
    context = browser.contexts[0]
    page = next(
        (p for p in context.pages if p.url.startswith("http://127.0.0.1:8182/glyphs/")),
        None,
    )
    if page is None:
        page = context.new_page()
    page.bring_to_front()
    url = "http://127.0.0.1:8182/glyphs/?char=" + quote(c)
    page.goto(url)
    page.locator("#chat").wait_for()
    page.wait_for_function(
        "document.getElementById('title').textContent.includes(" + repr(c) + ")"
    )
    page.locator("#mode").select_option("formation_entry")
    assert not page.locator("#withparts").is_checked()
    page.locator("#question").fill(prompt)
    with page.expect_response(
        lambda r: r.url.endswith("/v1/chat"), timeout=180000
    ) as wait:
        page.locator("#ask button").click()
    response = wait.value
    reply = response.json()
    assert response.ok and reply["adapter_sha256"] == release["weights"]
    request = response.request.post_data_json
    assert request["messages"][0]["text"] == prompt
    assert (
        hashlib.sha256(base64.b64decode(request["messages"][0]["image"])).hexdigest()
        == original[key]
    )
    assert (
        reply["ids"] == original["ids"]
        and reply["text"] == original["text"]
        and reply["stop"] == original["stop"]
    )
    page.locator("#turns summary").click()
    img = page.locator("#turns details img")
    img.wait_for()
    assert img.get_attribute("src").split(",")[1] == reply["predicted_ink_png"]
    (directory / (case + "-ink.png")).write_bytes(
        base64.b64decode(reply["predicted_ink_png"])
    )
    page.locator("#chat").screenshot(path=str(directory / (case + "-desk.png")))
    atom(
        directory / (case + "-desk.json"),
        dict(
            head=c,
            prompt=prompt,
            text=reply["text"],
            stop=reply["stop"],
            tokens=len(reply["ids"]),
            adapter=reply["adapter_sha256"],
            device=reply["device"],
            source=original[key],
            expected=checksum(records),
            ink=checksum(directory / (case + "-ink.png")),
            screenshot=checksum(directory / (case + "-desk.png")),
            graph_annotations=False,
        ),
    )
    print(c, reply["text"], reply["device"], flush=True)
