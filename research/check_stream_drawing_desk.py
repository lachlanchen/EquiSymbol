"""Real source, actual predicted article, exact returned illustrations on the local desk."""

import base64
import gzip
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import orjson
from playwright.sync_api import sync_playwright, expect

from radial.stream_folio import Folio
from radial.stream_example_bank import one
from radial.stream_exchange import dumps, loads
from radial.stream_sign_readings import native
from research import identify_stream_drawing as look
from research import grade_stream_drawing_answers as grades
from research import stream_drawing_questions as questions
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt
from research.check_stream_absent_browser import HOOK, download, upload, fingerprint, eqg, URL

PUBLIC = questions.OUT / "browser.json"
PRIVATE = questions.LOCAL / "browser"


def records(result, audit, readings):
    assert sha(grades.OUT) == result and sha(questions.OUT / "recount.json") == audit
    report = read(grades.OUT)
    assert report["recommend"]
    imgs, details = look.open_readings(readings)
    assert sha(grades.CACHE / "grades.jsonl.gz") == report["votes"]
    assert sha(grades.CACHE / "physical.jsonl.gz") == report["physical"]
    with gzip.open(grades.CACHE / "grades.jsonl.gz", "rb") as src:
        ledger = [orjson.loads(r) for r in src]
    with gzip.open(grades.CACHE / "physical.jsonl.gz", "rb") as src:
        pixels = {(d["arm"], d["id"]): d for d in map(orjson.loads, src)}
    primary = {
        (v["index"], v["language"]): v
        for v in ledger
        if v["case"] == "original" and v["mode"] == "native"
    }
    selected = {}
    for i, x in enumerate(imgs):
        ans = primary[i, 0]
        a = ans["accepted"]
        assert a == (details[i]["original"]["status"] == "linked")
        ok = ans["scores"]["entry"]
        assert ok == primary[i, 1]["scores"]["entry"]
        key = ("hit" if ok else "wrong_link") if a else "preserved"
        selected.setdefault(key, i)
    assert len(selected) == 3
    for key, index in selected.items():
        x = imgs[index]
        for lang in (0, 1):
            v = primary[index, lang]
            raw = pixels["native", v["receipt"]] if v["accepted"] else None
            yield key, lang, x, raw, details[index]["original"]


def answer(pg):
    with pg.expect_response(URL + "/api/glyph") as ev:
        pg.locator("#submit").click()
    reply = ev.value
    assert reply.status == 200
    packets = list(map(orjson.loads, reply.body().splitlines()))
    assert packets[0]["event"] == "surface" and packets[-1]["event"] == "result", [
        (p.get("event"), p.get("error"))
        for p in packets
        if p.get("event") not in ("illustration", "marks")
    ]
    expect(pg.locator("#download")).to_be_enabled()
    return packets[0]["data"], packets[-1]


def check(pg, key, lang, x, raw, source, joint, mode):
    source_glyph = questions.decoded(x)
    single = dumps(joint.encode(Folio((source_glyph,))))
    answer_mode = "reference"
    pg.goto(URL + "/?mode=" + answer_mode)
    expect(pg.locator("#route")).to_have_value(answer_mode)
    upload(pg, "file", "query." + mode, base64.b64decode(x["png"]) if mode == "png" else single)
    expect(pg.locator("#edit")).to_be_enabled()
    pg.locator("#question").fill(x["questions"][lang])
    seen, response = answer(pg)
    detail = response["trace"]
    assert detail["route"] == "visual_index" and detail["writer"] == "native"
    assert detail["consultation"] == seen["visual_index"]
    assert eqg(seen) == single
    assert one(single, joint) == source_glyph
    assert seen["known"] == 0 and seen["items"][0]["text"] is None
    assert detail["consultation"]["source"] == source_glyph.digest
    assert detail["consultation"]["article"] == source["article"]
    assert detail["consultation"]["status"] == source["status"]
    restored = eqg(response["output"])
    assert download(pg, "outFile", "answer.eqg") == restored
    body = joint.read(loads(restored, joint)).cells
    assert body.fingerprint == detail["rendered"] == response["output"]["fingerprint"]
    matched = None
    if raw is None:
        assert not detail["found"] and restored == single and response["article"] is None
        assert not detail["selections"] and detail["stop"] == source["status"]
        assert one(restored, joint) == source_glyph
    else:
        assert detail["found"] and response["article"] and detail["stop"] == "eos"
        article = joint.read(loads(eqg(response["article"]), joint)).cells
        assert article.fingerprint == detail["record"]
        emitted = [cell.digest for cell in body.cells if cell.text is None]
        assert emitted == [s["sha"] for s in detail["selections"]]
        assert all(any(cell.digest == u for cell in article.cells) for u in emitted)
        matched = dict(
            answer=fingerprint(restored) == raw["packet"],
            pictures=emitted == raw["images"],
            text=detail["raw"] == raw["raw"],
            positions=detail["addresses"] == raw["addresses"],
        )
    return restored, dict(
        case=key,
        language=("en", "zh")[lang],
        via=mode,
        stop=detail["stop"],
        original=True,
        linked=detail["found"],
        unchanged=restored == single,
        pictures=len(detail["selections"]),
        gpu_replay=matched,
        seconds=response.get("seconds"),
    )


def main(result, audit, readings):
    t = perf_counter()
    job = cpu()
    assert __debug__ and not PUBLIC.exists() and not PRIVATE.exists()
    joint = native()
    group = list(records(result, audit, readings))
    errors = []
    details = []
    with tempfile.TemporaryDirectory(dir=questions.LOCAL) as temp, sync_playwright() as pw:
        folder = Path(temp)
        browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        pg = browser.contexts[0].new_page()
        pg.on("pageerror", lambda e: errors.append(type(e).__name__))
        pg.set_default_timeout(45000)
        try:
            pg.add_init_script(HOOK)
            seen = pg.request.get(URL + "/api/model").json()["desk"]["extensions"]["ink_index"]
            assert "reference" in seen["uses"] and seen["release"] == read(look.REPORT)["release"]
            for key, lang, x, raw, source in group:
                files = []
                for mode in ("png", "eqg"):
                    wire, rec = check(pg, key, lang, x, raw, source, joint, mode)
                    print(key, lang, mode, rec["stop"], rec["gpu_replay"], flush=True)
                    details.append(rec)
                    files.append(wire)
                    (folder / f"{key}-{lang}-{mode}.eqg").write_bytes(wire)
                assert files[0] == files[1]
                pg.screenshot(path=str(folder / f"{key}-{lang}.png"), animations="disabled")
            assert not errors and len(details) == 12
            assert pg.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1")
        finally:
            pg.close()
        folder.rename(PRIVATE)
    checked = [
        "radial/stream_drawing_book.py",
        "radial/stream_drawing_dialogue.py",
        "radial/stream_drawing_desk.py",
        "radial/stream_desk.py",
        "radial/desk/index.html",
        "radial/desk/desk.js",
        "research/check_stream_absent_browser.py",
        str(Path(__file__).relative_to(Path.cwd())),
    ]
    write(
        PUBLIC,
        dict(
            score=result,
            recount=audit,
            readings=readings,
            screen=seen,
            files={p: sha(p) for p in checked},
            cases=details,
            receipts={p.name: sha(p) for p in sorted(PRIVATE.iterdir())},
            cost=receipt(job, t),
        ),
    )
    print(sha(PUBLIC), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
