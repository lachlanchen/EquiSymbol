"""Only use the controls in the delivered HTML. No internal test entry point."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json

from playwright.sync_api import sync_playwright


@contextmanager
def open_file(path, viewport):
    tick = perf_counter()
    with sync_playwright() as context:
        browser = context.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        try:
            ctx = browser.new_context(
                offline=True, accept_downloads=True, viewport=viewport
            )
            page = ctx.new_page()
            page.set_default_timeout(90_000)
            errors, remote = [], []
            page.on("pageerror", lambda x: errors.append(str(x)))
            page.on(
                "request",
                lambda request: remote.append(request.url)
                if request.url.startswith(("http:", "https:", "ws:", "wss:"))
                else None,
            )
            page.goto(Path(path).resolve().as_uri())
            page.locator("#status[data-state=ready]").wait_for()
            assert page.locator("#ask").is_enabled()
            assert not page.evaluate("navigator.onLine")
            info = dict(
                version=browser.version,
                cold_to_ready=perf_counter() - tick,
                viewport=viewport,
                offline=True,
                remote=len(remote),
            )
            yield page, info
            assert not errors and not remote
            ctx.close()
        finally:
            browser.close()


def put(page, side, kind, val):
    if kind == "text":
        page.locator("#" + side + "text").fill(val)
        return
    ext, mime = (
        ("eqg", "application/octet-stream") if kind == "eqg" else ("png", "image/png")
    )
    page.locator("#" + side + "file").set_input_files(
        dict(name=side + "." + ext, mimeType=mime, buffer=val)
    )
    page.locator("#" + side + "stage").wait_for()
    page.locator("#ask:enabled").wait_for()


def download(page, key):
    with page.expect_download() as handle:
        page.locator("#" + key).click()
    value = handle.value
    try:
        with TemporaryDirectory() as td:
            target = Path(td) / "response"
            value.save_as(target)
            return target.read_bytes()
    finally:
        value.delete()


def operate(page, a, b, *, capture=True):
    page.locator("#clear").click()
    page.locator("#ask:enabled").wait_for()
    assert page.locator("#reply").is_hidden()
    t = perf_counter()
    put(page, "p", *a)
    put(page, "q", *b)
    started = perf_counter()
    page.locator("#ask").click()
    page.locator("#ask:enabled").wait_for()
    end = perf_counter()
    diag = dict(to_answer_s=end - t, submit_to_answer_s=end - started)
    if page.locator("#error").is_visible():
        return diag | dict(
            error=page.locator("#error").text_content(), text=None, kind="error"
        ), {}
    assert page.locator("#reply").is_visible()
    meta = json.loads(page.locator("#reply").get_attribute("data-readout"))
    text = page.locator("#answer").text_content()
    assert len(text) == meta["glyphs"] and 0 < len(text) <= 96
    quoted = meta["bank"] is None
    assert quoted == (meta["left"] is not None)
    if quoted:
        assert meta["right"] - meta["left"] == len(text)
    if meta["cuts"]:
        assert quoted and len(meta["cuts"]) == len(text)
    assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
    data = dict(text=text, kind="quote" if quoted else "bank", meta=meta, error=None)
    outputs = {}
    if capture:
        for field in ("eqg", "png"):
            outputs[field] = download(page, field)
        if meta["cuts"]:
            page.locator("summary").click()
            outputs["source"] = download(page, "source")
    return diag | data, outputs
