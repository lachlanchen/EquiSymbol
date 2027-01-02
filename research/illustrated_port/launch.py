"""Check the installed desktop entry with a real launch from the user's home directory."""

from base64 import b64decode
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from select import select
import signal
import socket
import subprocess
import sys
from time import perf_counter
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

HOME = Path.home()
RESEARCH = Path("evidence/stream-v1")
E = RESEARCH / "illustrated-port"
ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / ".local/stream-v1/illustrated-port/edition"
APP = HOME / ".local/bin/ilm-glyph-studio"
MENU = HOME / ".local/share/applications/equisymbol-glyph-studio.desktop"


def digest(raw):
    return sha256(raw).hexdigest()


def write(file, raw):
    with file.open("xb") as f:
        f.write(raw)
    assert file.read_bytes() == raw
    return digest(raw)


def run(page):
    with page.expect_response(lambda r: r.url.endswith("/read")) as request:
        page.click("#run")
    page.locator("#run:enabled").wait_for()
    rec = request.value.json()
    assert "error" not in rec
    return rec


def contents(page, text, lang, width, height, errors, requests, origin, source):
    pg = page.new_page(
        viewport={"width": width, "height": height},
        locale="en" if lang == "en" else "zh-CN",
        accept_downloads=True,
    )
    pg.set_default_timeout(70000)
    pg.on("pageerror", lambda er: errors.append(str(er)[:120]))
    pg.on(
        "request",
        lambda req: requests.update(
            ["local" if req.url.startswith(origin) else "outside"]
        ),
    )
    pg.goto(origin)
    assert not pg.locator("#sample").count()
    row = next(
        q
        for q in text["authored"]["answers"]
        if q["language"] == lang and q["order"] == 0 and q["target"] == 0
    )
    assert digest(source) == row["original"]
    pg.click('[data-mode="answer"]')
    pg.locator("#p input").set_input_files(
        dict(name="page.png", mimeType="image/png", buffer=source)
    )
    pg.locator("#p .file").wait_for()
    pg.locator("#layout").select_option(row["layout"])
    pg.locator("#q-text").fill(row["question"])
    r = run(pg)
    pg.locator("#location canvas").wait_for()
    assert pg.locator(".markList canvas").count() == 2
    with pg.expect_download() as saved:
        pg.locator("#result .controls button").first.click()
    ans = saved.value.path().read_bytes()
    assert ans == b64decode(r["answer"]["packet"]) == b64decode(r["citation"]["packet"])
    assert (
        digest(ans) == row["answer"] and r["trace"]["writing"]["index"] == row["index"]
    )
    assert pg.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
    )
    pg.locator("#lang").scroll_into_view_if_needed()
    png = pg.screenshot(full_page=True, animations="disabled")
    pg.click("#clear")
    pg.click('[data-mode="read"]')
    pg.locator("#p input").set_input_files(
        dict(name="first.eqr", mimeType="application/octet-stream", buffer=ans)
    )
    pg.locator("#p .file").wait_for()
    assert b64decode(run(pg)["source"]["packet"]) == ans
    pg.close()
    return png, dict(
        answer=digest(ans),
        source=row["original"],
        index=row["index"],
        reopened=True,
        view=[width, height],
    )


def main(pin):
    os.umask(0o077)
    assert not (E / "launch.json").exists()
    assert (
        APP.resolve(strict=True) == KIT / "tools/ilm-glyph-studio"
        and str(APP.resolve()) in MENU.read_text()
    )
    check = (E / "check.json").read_bytes()
    assert digest(check) == pin
    record = json.loads(check)
    assert (
        record["verified"]
        and digest((KIT / "models/glyph-stream/illustrated/extra.json").read_bytes())
        == record["manifest"]
    )
    earlier = RESEARCH / "glyph-studio"
    raw = (earlier / "trial.json").read_bytes()
    assert digest(raw) == record["trial"]
    doc = json.loads(raw)
    requests = Counter()
    errors = []
    images = {}
    details = {}
    t = perf_counter()
    child = subprocess.Popen(
        [str(APP), "--no-open"],
        cwd=HOME,
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    address = None
    try:
        assert select([child.stdout], [], [], 300)[0], "no response"
        address = child.stdout.readline().decode().strip().rsplit(" ", 1)[-1]
        assert re.fullmatch(r"http://127\.0\.0\.1:\d+/", address)
        loaded = perf_counter() - t
        print("Opened loopback", round(loaded, 3), flush=True)
        with sync_playwright() as client:
            br = client.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-extensions",
                    "--disable-background-networking",
                ],
            )
            try:
                version = br.version
                for lang, width, height in (("en", 1360, 955), ("zh", 390, 846)):
                    photo = (earlier / "camera" / (lang + "-0.png")).read_bytes()
                    images[lang], details[lang] = contents(
                        br, doc, lang, width, height, errors, requests, address, photo
                    )
            finally:
                br.close()
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            child.wait(timeout=95)
    assert child.returncode in (0, 130, -2)
    assert not errors and requests["outside"] == 0
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", urlsplit(address).port)) != 0
    dst = E / "installed"
    dst.mkdir(exist_ok=True)
    for k, v in images.items():
        details[k]["screen"] = write(dst / (k + ".png"), v)
    release = dict(
        verified=True,
        stage="launch",
        check=pin,
        menu=digest(MENU.read_bytes()),
        script=digest(APP.read_bytes()),
        reader=record["manifest"],
        program=digest(Path(__file__).read_bytes()),
        seconds=perf_counter() - t,
        first_ready=loaded,
        exit=child.returncode,
        port_closed=True,
        chromium=version,
        cases=details,
        traffic=requests,
        outside=0,
        errors=0,
    )
    print(release)
    print(
        "launch",
        write(
            E / "launch.json",
            (json.dumps(release, sort_keys=True, indent=2) + "\n").encode(),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
