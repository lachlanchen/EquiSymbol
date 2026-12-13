"""First requests and fixed gains and failures. Only hashes leave the local edition."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from playwright.sync_api import sync_playwright, expect

from research import stream_excerpt_replay as checked
from research.check_stream_visible_drawing import Page, test, intervene
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows
from radial.stream_ink_sheet import unpack


def sample(pin):
    assert sha(checked.VERIFIED) == pin
    manifest = read(checked.VERIFIED)
    assert sha(checked.RESULT) == manifest["result"]
    result = read(checked.RESULT)
    _, cases = checked.main.sources(checked.aux.PANEL)
    ledger = load_rows(checked.LOCAL / "ledger.jsonl.gz", result["grades"])
    by_id = {
        (r["arm"], r["question"]): r
        for r in ledger
        if r["selection"] == "consult" and r["cohort"] == "history"
    }
    picks = {"first": 0, "additional": 1, "chinese": 2, "other": 3}
    for i, q in enumerate(cases):
        d = by_id["continued", i]
        if d["grade"]["main"] and d["pictures"] >= 2:
            picks.setdefault("multi", i)
        if not d["grade"]["main"]:
            picks.setdefault("miss", i)
    assert len(picks) == 6
    ids = dict.fromkeys(picks.values())
    by_arm = {}
    for arm in checked.WHICH:
        need = {by_id[arm, i]["reply"] for i in ids}
        rows = load_rows(checked.LOCAL / (arm + ".jsonl.gz"), result["replay"][arm]["ledger"])
        by_arm[arm] = {r["id"]: r for r in rows if r["phase"] == "reply" and r["id"] in need}
    return picks, [
        (i, cases[i]["question"], {k: (by_id[k, i], u[by_id[k, i]["reply"]]) for k, u in by_arm.items()})
        for i in ids
    ]


def collect(pg, folder, i, q, arm, expected, joint):
    reference, reply = expected
    page = pg.live
    alt = arm == "continued"
    choice = "excerpts" if alt else ""
    pg.goto(test.URL + "/?mode=reference&writer=" + choice)
    expect(page.locator("#writer")).to_have_value(choice)
    settings = page.locator("#params")
    if settings.get_attribute("open") is None:
        settings.locator("summary").click()
    expect(page.locator("#writerChoice")).to_be_visible()
    page.locator("#question").fill(q)
    with page.expect_response(test.URL + "/api/glyph") as ev:
        page.locator("#submit").click()
    assert ev.value.status == 200
    events = list(map(test.orjson.loads, ev.value.body().splitlines()))
    assert events[0]["event"] == "surface"
    ink, result = events[0]["data"], events[-1]
    assert joint.read(test.loads(test.eqg(ink), joint)).cells.project() == q
    if result["event"] == "error":
        assert (
            result["error"]
            == "No entry for the predicted title. Supply a page or try a question about another word."
        ), result["error"]
        return None, dict(
            ordinal=i,
            author=arm,
            policy=pg.policy or "standard",
            same_as_gpu={k: False for k in ("packet", "text", "stop", "images")},
            card_grade=reference["grade"]["main"],
            pictures=0,
            wire=None,
            stop="missing_article",
            seconds=None,
        )
    assert result["event"] == "result"
    expect(page.locator("#download")).to_be_enabled()
    assert result.get("author", "") == choice
    wire = test.eqg(result["output"])
    assert test.download(pg, "outFile", "answer.eqg") == wire
    f = joint.read(test.loads(wire, joint)).cells
    assert result["output"]["fingerprint"] == f.fingerprint
    matched = dict(
        packet=test.fingerprint(wire) == reply["packet"],
        text=result["raw"] == reply["raw"],
        stop=result["status"] == reply["stop"],
        images=[v.digest for v in f.cells if v.text is None] == reply["images"],
    )
    key = f"{i}-{arm}-{pg.policy or 'standard'}"
    (folder / (key + ".eqg")).write_bytes(wire)
    if pg.policy:
        b = result["pre"]
        assert test.download(pg, "markFile", "before-text.eqg") == test.eqg(b)
        paper = b["paper"].encode()
        assert unpack(paper).fingerprint == b["fingerprint"]
        (folder / (key + ".html")).write_bytes(paper)
    return wire, dict(
        ordinal=i,
        author=arm,
        policy=pg.policy or "standard",
        same_as_gpu=matched,
        card_grade=reference["grade"]["main"],
        pictures=len(reply["images"]),
        wire=test.fingerprint(wire),
        stop=result["status"],
        seconds=result["total"],
    )


def main(pin):
    start = perf_counter()
    cg = test.cpu()
    out = checked.main.OUT / "browser.json"
    dest = checked.main.HERE / "browser"
    assert __debug__ and not out.exists() and not dest.exists()
    picks, cases = sample(pin)
    joint = test.native()
    rows, errors, intervention = [], [], None
    with TemporaryDirectory(dir=checked.main.HERE) as tmp, sync_playwright() as pw:
        folder = Path(tmp)
        browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        context = browser.new_context()
        page = context.new_page()
        try:
            page.set_default_timeout(80000)
            page.add_init_script(test.HOOK)
            page.on("pageerror", lambda e: errors.append(type(e).__name__))
            model = page.request.get(test.URL + "/api/model").json()
            flags = model["desk"]["extensions"]
            assert flags["compare_excerpts"] == read(checked.RESULT)["train"]
            for policy in ("path", ""):
                pg = Page(page, policy)
                try:
                    for i, q, truth in cases:
                        for arm in checked.WHICH:
                            wire, row = collect(pg, folder, i, q, arm, truth[arm], joint)
                            rows.append(row)
                            print(i, policy, arm, row["same_as_gpu"], flush=True)
                            if policy and arm == "continued" and i == picks["multi"]:
                                intervention = intervene(pg, wire)
                finally:
                    pg.close()
        finally:
            context.close()
        assert intervention and not errors
        folder.rename(dest)
    code = (
        "research/check_stream_excerpt_browser.py",
        "research/check_stream_visible_drawing.py",
        "research/check_stream_drawing_desk.py",
        "research/check_stream_absent_browser.py",
        "radial/stream_desk.py",
        "radial/stream_quotation_choice.py",
        "radial/stream_excerpt_reader.py",
        "radial/desk/index.html",
        "radial/desk/desk.js",
        "radial/stream_desk_precision.py",
        "radial/stream_visible_desk.py",
    )
    write(
        out,
        dict(
            recount=pin,
            picks=picks,
            records=rows,
            match=sum(all(r["same_as_gpu"].values()) for r in rows),
            change=intervention,
            deployed=model["fingerprint"],
            assets={p.name: sha(p) for p in dest.iterdir()},
            bindings={k: sha(k) for k in code},
            driver=test.receipt(cg, start),
        ),
    )
    print(sha(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
