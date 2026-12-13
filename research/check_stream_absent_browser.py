"""Replay real example-vocabulary choices in the local desk, including a confident error."""

from __future__ import annotations

import base64
import gzip
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import orjson
from playwright.sync_api import sync_playwright

from radial.stream_example_bank import Bank, one
from radial.stream_folio import png
from radial.stream_sign_readings import native
from radial.stream_keep_drawing import measured
from research import emit_stream_open_sign as optical
from research.check_stream_absent_sign import DEST, RECORDS, table
from research.emit_stream_inline import cpu, receipt
from research.replay_stream_absent_sign import OUTPUT, TRACE
from research.replay_stream_signs import HERE, DEST as PREVIOUS
from research.stream_heritage import TARGET, roster, original
from research.stream_open_sign_data import read, write, sha

URL = "http://127.0.0.1:8180"
REPORT = DEST / "web.json"
# Inspect download bytes from the correct object URL, without writing to shared Downloads.
HOOK = """{
  const blobs = new Map();
  const create = URL.createObjectURL.bind(URL);
  URL.createObjectURL = data => {const id=create(data);blobs.set(id,data);return id;};
  const click = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function(){
    if (this.download && blobs.has(this.href)) {
      const ref=blobs.get(this.href);
      window.saved=ref.arrayBuffer().then(buffer=>[this.download,Array.from(new Uint8Array(buffer))]);
      return;
    }
    return click.call(this);
  };
}"""


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def chosen(verification):
    assert sha(OUTPUT) == verification
    production = read(OUTPUT)
    assert sha(PREVIOUS) == production["earlier"]
    parent = read(PREVIOUS)
    assert sha(HERE / "inventory.json") == parent["inventory"]
    assert sha(DEST / "result.json") == production["score"]
    assert sha(RECORDS / "test.json") == read(DEST / "result.json")["ledger"]
    assert sha(TRACE) == production["ledger"]
    cases = read(RECORDS / "test.json")
    mapping = table("test")[0]
    archives = optical.groups(np.load(optical.BASE)["novel"])
    results = {}
    with gzip.open(TRACE, "rb") as log:
        for name, tests in cases.items():
            for addr in tests:
                r = orjson.loads(next(log))
                assert (r["row"], r["group"], r["scenario"]) == (addr["row"], addr["library"], name)
                if name == "main":
                    if addr["role"] == "own":
                        flag = "correct" if r["returned"] == addr["target"] else None
                    else:
                        flag = "false_match" if r["accepted"] else "missing"
                elif name == "hard" and r["accepted"]:
                    flag = "hard_false_match"
                elif name == "missing" and not r["accepted"]:
                    flag = "unlisted"
                else:
                    continue
                if flag:
                    results.setdefault(flag, r)
        assert next(log, None) is None
    assert set(results) == {"correct", "false_match", "missing", "hard_false_match", "unlisted"}
    joint = native()
    inventory = read(HERE / "inventory.json")
    seq = list(roster("test"))
    with (TARGET / "test.bits").open("rb") as s:
        for flag, r in results.items():
            (i,) = [j for j, g in enumerate(archives) if list(g) == mapping[r["group"]]]
            f = f"examples-{i}.eqb"
            raw = (HERE / f).read_bytes()
            assert fingerprint(raw) == inventory[f]
            field = Bank.deserialize(joint, raw)
            scan = png(original(s, seq[r["row"]]))
            ref = one(scan)
            held = field.samples.cells[r["winner"]["slot"]].anonymous() if r["accepted"] else ref
            assert r["reply"] == held.digest and r["source"] == ref.digest
            yield flag, r, raw, scan, ref, held


def check_cli(dest, release, verification, bank, scan, reference):
    (dest / "bank.eqb").write_bytes(bank)
    (dest / "query.png").write_bytes(scan)
    flag = [
        "--release",
        release,
        "--verification",
        verification,
        "--bank",
        str(dest / "bank.eqb"),
        "--query",
        str(dest / "query.png"),
        "--out",
        str(dest / "response"),
    ]
    result = subprocess.run(
        [sys.executable, "-m", "radial.stream_keep_drawing", *flag],
        check=True,
        timeout=45,
        capture_output=True,
    )
    report = orjson.loads(result.stdout)
    assert report == read(dest / "response/report.json")
    assert [sha(dest / "response" / f) for f in ("source.eqg", "answer.eqg")] == reference["files"]
    assert [report["original"]["stream"], report["output"]["stream"]] == reference["files"]
    assert report["bank"] == fingerprint(bank)
    for key in ("accepted", "reply", "reason", "source", "box", "winner", "law"):
        assert report[key] == reference[key], key


def call(pg, action):
    with pg.expect_response(URL + "/api/glyph") as pending:
        action()
    res = pending.value
    assert res.status == 200, res.status
    (packet,) = res.body().splitlines()
    return orjson.loads(packet)


def upload(pg, control, filename, data):
    f = dict(
        name=filename,
        mimeType="image/png" if filename.endswith(".png") else "application/octet-stream",
        buffer=data,
    )
    return call(pg, lambda: pg.locator("#" + control).set_input_files(f))


def download(pg, button, expected):
    pg.evaluate("window.saved=null")
    pg.locator("#" + button).click()
    name, body = pg.evaluate("window.saved")
    assert name == expected
    return bytes(body)


def eqg(packet):
    return base64.b64decode(packet["eqg"], validate=True)


def case(pg, flag, bank, pixels, row, joint, ref, held, dest):
    rec = upload(pg, "inkLoad", "signs.eqb", bank)
    assert rec["event"] == "examples" and base64.b64decode(rec["bank"]) == bank
    assert download(pg, "inkExport", "signs.eqb") == bank
    unknown = pg.locator("#inkUnknown")
    assert unknown.is_visible() and unknown.is_checked()
    v = upload(pg, "inkAsk", "scan.png", pixels)
    durations = []
    src = dst = b""
    for mode in ("photo", "stream"):
        if mode == "stream":
            v = upload(pg, "inkAsk", "scan.eqg", src)
        assert v["event"] == "examples" and v["may_be_missing"]
        assert base64.b64decode(v["bank"]) == bank
        for key in ("accepted", "winner", "reply", "reason", "box", "source"):
            assert v["result"][key] == row[key], (flag, key)
        assert v["law"] == row["law"]
        assert v["source"]["cells"] == v["answer"]["cells"] == 1
        assert v["source"]["known"] == v["answer"]["known"] == 0
        assert all(v[k]["items"][0]["text"] is None for k in ("source", "answer"))
        src = download(pg, "inkQueryFile", "source.eqg")
        dst = download(pg, "inkReturnFile", "answer.eqg")
        assert row["files"] == [fingerprint(src), fingerprint(dst)]
        assert src == eqg(v["source"]) and dst == eqg(v["answer"])
        assert one(src, joint) == ref and one(dst, joint) == held
        for parent, cell in (("inkQuery", ref), ("inkOutput", held)):
            picture = pg.locator("#" + parent + " img")
            picture.wait_for(state="visible")
            rendered = picture.get_attribute("src")
            assert one(base64.b64decode(rendered.split(",")[1])) == cell
        durations.append(v["seconds"])
        if mode == "photo":
            pg.locator("#inkComparison").screenshot(path=str(dest / "view.png"), animations="disabled")
    for button, raw in (("inkOriginal", src), ("inkBack", dst)):
        view = call(pg, lambda: pg.locator("#" + button).click())
        assert view["event"] == "surface" and eqg(view["data"]) == raw
        assert view["data"]["cells"] == 1 and view["data"]["known"] == 0
    return dict(
        observed=flag,
        enrolled=len(rec["slots"]),
        accepted=row["accepted"],
        original_returned=src == dst,
        rendered_match=True,
        download_match=True,
        input_match=True,
        cli_match=True,
        seconds=durations,
        screenshot=sha(dest / "view.png"),
    )


def verify(release, verification):
    started = time.perf_counter()
    job = cpu()
    final = RECORDS / "browser"
    assert __debug__ and not REPORT.exists() and not final.exists()
    measured(release, verification)
    assert read(PREVIOUS)["release"] == release
    joint = native()
    errors = []
    details = []
    with tempfile.TemporaryDirectory(dir=RECORDS) as tmp:
        root = Path(tmp)
        cases = list(chosen(verification))
        for flag, row, bank, scan, ref, held in cases:
            sub = root / flag
            sub.mkdir()
            check_cli(sub, release, verification, bank, scan, row)
            print("cli", flag, flush=True)
        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
            pg = browser.contexts[0].new_page()
            pg.on("pageerror", lambda e: errors.append(type(e).__name__))
            pg.set_default_timeout(12000)
            try:
                pg.add_init_script(HOOK)
                with pg.expect_response(URL + "/api/model") as live:
                    pg.goto(URL + "/?examples=1")
                entry = live.value.json()["desk"]["extensions"]["ink_index"]
                assert entry["release"] == release and entry["refusal"]
                pg.locator("#inkBox[open]").wait_for(state="visible")
                for flag, row, bank, scan, ref, held in cases:
                    details.append(case(pg, flag, bank, scan, row, joint, ref, held, root / flag))
                    print("desk", flag, flush=True)
                assert not errors
                assert pg.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1")
            finally:
                pg.close()
        root.rename(final)
    paths = (
        "radial/stream_keep_drawing.py",
        "radial/stream_drawing_desk.py",
        "radial/stream_example_bank.py",
        "radial/stream_desk.py",
        "radial/desk/index.html",
        "radial/desk/desk.js",
        str(Path(__file__).relative_to(Path.cwd())),
    )
    write(
        REPORT,
        dict(
            runtime=verification,
            release=release,
            cases=details,
            entry=entry,
            errors=errors,
            files={path: sha(path) for path in paths},
            cost=receipt(job, started),
        ),
    )
    print(sha(REPORT), flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:])
