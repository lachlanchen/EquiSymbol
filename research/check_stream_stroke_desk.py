"""Exercise an optional stroke reader and compare both saved streams in a fresh CLI."""

from __future__ import annotations
from base64 import b64decode
from hashlib import sha256
import json
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

from playwright.sync_api import sync_playwright
from radial.stream_folio import Folio
from radial.stream_exchange import dumps
from radial.stream_ink_sheet import sheet
from research import check_stream_quote_desk as old
from research import examine_stream_script_ink as study
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

OUT = study.HERE / "browser.json"
RULE = "06f87da7a5e43a3148617bb205b40cb9c62e9c6f4bd6edeb9e2cfcab652c50a7"
CASES = "aae5d041da68b1f656ec04302ccb5571656b2fa862e260fca6bc567609a8586f"
CODE = [
    "research/check_stream_stroke_desk.py",
    "radial/stream_desk.py",
    "radial/stream_script_extension.py",
    "radial/stream_script_vote.py",
    "radial/quote_page.py",
    *old.IMPLEMENTATION,
]


def inspect(r, pg, verification):
    trace = r["selection"].get("stroke_vote")
    if not trace:
        assert not pg.is_visible("#strokeResults")
        return None
    assert trace["verification"] == verification
    q = r["estimated_question"]
    d = r["estimated_source"]
    assert r["selection"]["estimates"] == dict(question=q, page=d, answer=d[r["left"] : r["right"]])
    assert len(q + d) == trace["positions"]
    assert trace["votes"] == len(trace["readings"])
    assert trace["changes"] == sum(x["changed"] for x in trace["readings"])
    assert pg.is_visible("#strokeResults") and pg.locator("#strokeRows p").count() == trace["votes"]
    assert len(set(v["slot"] for v in trace["readings"])) == trace["votes"]
    for row in trace["readings"]:
        i = row["slot"]
        assert (q + d)[i] == row["reading"]
        assert row["changed"] == (row["reading"] != row["earlier"])
        assert row["position"] == (i if i < len(q) else i - len(q))
        assert row["section"] == ("question" if i < len(q) else "source")
        if row["section"] == "source":
            assert row["original"] == r["selection"]["positions"][row["position"]]
        hand = row["historical_score"] + row["hand_score"]
        assert hand >= 0.95 - 1e-7 and abs(hand + row["print_score"] - 1) < 2e-6
        assert 0.5 <= row["score"] <= 1
    return trace


def run(pg, raw, joint, verification, folder, q, doc, serial, name):
    enabled = name != "off"
    pg.locator("#strokeVote").set_checked(enabled)
    fmt = "eqg" if name in ("binary", "off") else "html"

    def payload(cells):
        return dumps(joint.encode(cells)) if fmt == "eqg" else sheet(cells)

    wire, question = payload(doc), payload(q)
    back = old.load_and_read(pg, f"s{serial}.{fmt}", wire, joint, doc)
    fname = f"q{serial}.{fmt}"
    old.submit(pg, "#questionFile", fname, question)
    pg.get_by_text(fname, exact=True).wait_for(state="attached")
    pg.locator("#run:enabled").wait_for()
    assert pg.input_value("#task") == "select" and pg.input_value("#pointer") == "native"
    pg.check("#compareFocus")
    assert pg.is_checked("#strokeVote") == enabled
    with pg.expect_response("**/api/glyph") as reply:
        pg.click("#run")
    outcome = old.result(reply)[-1]
    assert outcome["event"] == "answer"
    response = outcome["data"]
    pg.locator("#answer:not([hidden])").wait_for()
    pg.locator("#run:enabled").wait_for()
    assert (
        response["route"] == "select" and response["stop"] == "edge" and response["reader"] == "native"
    )
    assert old.pixels(
        old.open_wire(joint, b64decode(response["pictured_question"]["marks"]["eqg"]))
    ) == old.pixels(q)
    begin, end = response["left"], response["right"]
    assert response["original_positions"] == list(range(begin, end)) and 0 <= begin < end <= len(doc)
    hit = Folio(doc.cells[begin:end])
    t = dict(
        first=begin,
        last=end,
        seconds=outcome["total"],
        question=old.h(question),
        source=old.h(wire),
        readback=back,
    )
    trace = inspect(response, pg, verification)
    assert enabled == bool(trace)
    if trace is not None:
        t.update(
            changes=trace["changes"],
            votes=trace["votes"],
            trace=sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest(),
        )
        if trace["votes"]:
            pg.click("#strokeSummary")
            assert pg.locator("#strokeRows p").first.is_visible()
            pg.click("#strokeSummary")
    binary = old.download(pg, "answer.eqg")
    pure = old.download(pg, "answer.html")
    assert binary == b64decode(response["answer"]["eqg"]) and pure == b64decode(
        response["answer"]["html"]
    )
    assert old.pixels(old.open_wire(joint, binary)) == old.pixels(old.unpack(pure)) == old.pixels(hit)
    address = json.loads(old.download(pg, "answer.json"))
    assert address == response["selection"]
    (folder / f"{name}.eqg").write_bytes(binary)
    (folder / f"{name}.html").write_bytes(pure)
    pg.screenshot(path=str(folder / f"{name}.png"), full_page=True)
    t.update(
        answer=old.h(binary),
        image=old.h(pure),
        cells=len(hit),
        reentry=old.load_and_read(pg, "answer.html", pure, joint, hit),
    )
    write(folder / f"{name}.json", response["selection"])
    if name == "binary":
        qa = folder / "q.eqg"
        src = folder / "src.eqg"
        qa.write_bytes(dumps(joint.encode(q)))
        src.write_bytes(dumps(joint.encode(doc)))
        assert sha(qa) == t["question"] and sha(src) == t["source"]
        target = folder / "command"
        then = perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "radial.quote_page",
                "--model",
                "native",
                "--fit",
                raw["fit"],
                "--stroke-vote",
                verification,
                "--stream",
                str(src),
                "--question-stream",
                str(qa),
                "--compare",
                "--output",
                str(target),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
            timeout=120,
        )
        text = read(target / "answer.json")
        assert text["views"]["native"]["estimates"] == response["selection"]["estimates"]
        assert text["views"]["native"]["original_positions"] == response["original_positions"]
        assert text["stroke_vote"] == trace
        assert sha(target / "answer.eqg") == t["answer"] and sha(target / "answer.html") == t["image"]
        t["cold_command"] = perf_counter() - then
    return t


def main(verification, folder_name):
    clock = perf_counter()
    worker = cpu()
    base = study.HERE
    current = base / "verification.json"
    old_cases = old.HERE / "native-browser.json"
    assert __debug__ and sha(base / "interface.md") == RULE and sha(old_cases) == CASES
    assert not OUT.exists() and sha(current) == verification and folder_name.isalnum()
    folder = study.LOCAL / ("browser-" + folder_name)
    folder.mkdir()
    cases = [x for x in read(old_cases)["cases"] if x["arm"] == "native"]
    assert len(cases) == 4 and sha(old.grades.OUT) == old.RESULT
    impl = {k: sha(k) for k in CODE}
    _, emitted = old.prior.closed(old.FROZEN)
    _, joint = old.prior.source.lexicon()
    details = []
    errors = []
    with ZipFile(old.prior.source.LOCAL / "pages.zip") as bank, sync_playwright() as p:
        context = p.chromium.connect_over_cdp("http://127.0.0.1:9478").new_context(
            accept_downloads=True, viewport=dict(width=1390, height=990)
        )
        try:
            raw = context.request.get(old.ADDRESS + "/api/model").json()["desk"]["extensions"]["quote"][
                "native"
            ]
            assert raw["stroke_vote"]["verification"] == verification
            page = context.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(60000)
            page.goto(old.ADDRESS + "/read?pointer=native&strokes=1&lang=zh")
            page.locator("#status.ok").wait_for(state="attached")
            assert page.locator("#strokeVote").is_checked()
            for n, case in enumerate(cases):
                src = next(
                    e for e in emitted if e["initial"] == case["index"] and e["edition"] == "matched"
                )
                q, doc = old.prior.fetch(bank, joint, src)
                tmp = folder / str(n)
                tmp.mkdir()
                trials = {}
                for name in ("binary", "html", "altered", "off"):
                    if name == "altered":
                        trial = trials["binary"]
                        left, right = trial["first"], trial["last"]
                        unnamed = [i for i in range(left, right) if joint.known(doc.cells[i]) is None]
                        if not unnamed:
                            break
                        j = unnamed[0]
                        unknown = old.sample(n + 12, doc)
                        assert joint.known(unknown) is None
                        edited = Folio(doc.cells[:j] + (unknown,) + doc.cells[j + 1 :])
                    trials[name] = run(
                        page,
                        raw,
                        joint,
                        verification,
                        tmp,
                        q,
                        edited if name == "altered" else doc,
                        4 * n + len(trials),
                        name,
                    )
                assert all(
                    trials["binary"][k] == trials["html"][k]
                    for k in ("trace", "first", "last", "image", "answer")
                )
                if "off" not in trials:
                    trials["off"] = run(page, raw, joint, verification, tmp, q, doc, 4 * n + 3, "off")
                for k in ("question", "source", "image", "answer", "first", "last"):
                    assert trials["off"][k] == case["trials"]["binary"][k]
                change = None
                if "altered" in trials:
                    t = trials["altered"]
                    change = dict(at=j, drawing=unknown.digest, returned=t["first"] <= j < t["last"])
                details.append(
                    dict(index=case["index"], lang=case["language"], trials=trials, change=change)
                )
                print("checked", n, trial["votes"], trial["changes"], change, flush=True)
            page.close()
        finally:
            context.close()
    assert not errors
    hits = {
        lang: sum(bool(y["change"] and y["change"]["returned"]) for y in details if y["lang"] == lang)
        for lang in ("en", "zh")
    }
    result = dict(
        implementation=impl,
        protocol=RULE,
        prior=CASES,
        verification=verification,
        service=raw,
        cases=details,
        passed=min(hits.values()) >= 1,
        returned=hits,
        cost=receipt(worker, clock),
    )
    write(OUT, result)
    print("terminal", sha(OUT), hits, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
