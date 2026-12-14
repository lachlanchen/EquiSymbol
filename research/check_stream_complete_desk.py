"""Check unchanged and changed visual answers in the local browser, with no reference-score join."""

from pathlib import Path
import re
import sys
from base64 import b64decode
from time import perf_counter

from playwright.sync_api import sync_playwright
from radial.stream_selection_base import lexicon
from radial.stream_folio import Folio
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_interval_asset import FIT as ONLY
from radial.stream_quote_evidence import FIT as FULL
from research import check_stream_quote_desk as desk
from research.stream_legend import write, sha, read
from research.emit_stream_inline import cpu, receipt

ROOT = Path("evidence/stream-v1/visual-selection/attention")
PRIVATE = Path(".local/stream-v1/visual-selection/attention")
OUT = ROOT / "stopped/browser.json"
EXAMPLES = ROOT / "transfer/examples/commands.json"
HERE = "research/check_stream_complete_desk.py"


def one(pg, arm, family, s, q, trial, joint, folder, source):
    def wire(f):
        return desk.dumps(joint.encode(f)) if trial == "eqg" else sheet(f)

    alias = "eqg" if trial == "eqg" else "html"
    tag = f"{arm}-{family}-{trial}"
    pg.goto(desk.ADDRESS + "/read?pointer=" + arm + "&lang=" + ("zh" if family == "river" else "en"))
    pg.locator("#status.ok").wait_for(state="attached")
    if trial == "typed":
        pg.fill("#typed", source["source"])
        pg.fill("#question", source["question"])
    else:
        name = f"{tag}-query.{alias}"
        desk.load_and_read(pg, tag + "." + alias, wire(s), joint, s)
        desk.submit(pg, "#questionFile", name, wire(q))
        pg.get_by_text(name, exact=True).wait_for(state="attached")
    pg.locator("#run:enabled").wait_for()
    assert pg.input_value("#task") == "select" and pg.input_value("#pointer") == arm
    with pg.expect_response("**/api/glyph") as out:
        pg.click("#run")
    events = desk.result(out)
    record = events[-1]
    assert record["event"] == "answer"
    r = record["data"]
    pg.locator("#answer:not([hidden])").wait_for()
    pg.locator("#run:enabled").wait_for()
    assert r["reader"] == arm and r["stop"] == "edge" and r["route"] == "select"
    assert not r["comparison"]
    if trial != "typed":
        ask = desk.open_wire(joint, b64decode(r["pictured_question"]["marks"]["eqg"]))
        assert desk.pixels(ask) == desk.pixels(q)
    a, b = r["left"], r["right"]
    assert 0 <= a < b <= len(s) and list(range(a, b)) == r["original_positions"]
    target = Folio(s.cells[a:b])
    binary = desk.download(pg, "answer.eqg")
    pure = desk.download(pg, "answer.html")
    assert b64decode(r["answer"]["eqg"]) == binary and b64decode(r["answer"]["html"]) == pure
    assert desk.pixels(desk.open_wire(joint, binary)) == desk.pixels(unpack(pure)) == desk.pixels(target)
    if arm == "glyphs":
        assert r["estimated_answer"] is None and not r["spelling"]
        assert r["selection"]["selector_reads_names"] is False
    else:
        low, high = r["selection"]["complete"]["probability_bounds"]
        assert 0 <= low <= high <= 1 + 1e-7 and abs(high - r["probability"]) < 1e-6
    pg.screenshot(path=str(folder / (tag + ".png")), full_page=True)
    back = desk.load_and_read(pg, tag + "-return.html", pure, joint, target)
    return dict(
        first=a,
        last=b,
        source=s.fingerprint,
        query=q.fingerprint,
        pixels=target.fingerprint,
        eqg=desk.h(binary),
        sheet=desk.h(pure),
        reentry=back,
        seconds=record["total"],
        probability=r["probability"],
        bounds=[low, high] if arm == "complete" else None,
    )


def main(port="9478"):
    start = perf_counter()
    unit = cpu()
    if not __debug__ or OUT.exists() or not re.fullmatch(r"\d{4,5}", port):
        raise ValueError("Need an unreviewed release")
    binding = {
        k: sha(k)
        for k in [
            HERE,
            *desk.IMPLEMENTATION,
            "radial/stream_desk.py",
            "radial/stream_interval_asset.py",
            "radial/stream_quote_evidence.py",
            str(EXAMPLES),
            str(ROOT / "transfer/processor.json"),
            str(ROOT / "stopped/processor.json"),
        ]
    }
    examples = [e for e in read(EXAMPLES)["examples"] if e["request"] in ("solar", "river")]
    _, joint = lexicon()
    folder = PRIVATE / "stopped/browser"
    folder.mkdir(exist_ok=True)
    rows = []
    errors = []
    with sync_playwright() as p:
        ctx = p.chromium.connect_over_cdp("http://127.0.0.1:" + port).new_context(
            accept_downloads=True, viewport=dict(width=1390, height=980)
        )
        try:
            config = ctx.request.get(desk.ADDRESS + "/api/model").json()["desk"]["extensions"]["quote"]
            assert config["glyphs"]["fit"] == ONLY and config["complete"]["fit"] == FULL
            pg = ctx.new_page()
            pg.set_default_timeout(50000)
            pg.on("pageerror", lambda err: errors.append(str(err)))
            for arm in ("glyphs", "complete"):
                for seq, r in enumerate(examples):
                    case = r["request"]
                    src = PRIVATE / "transfer/cli" / case
                    s, q = [unpack((src / (k + ".html")).read_bytes()) for k in ("source", "question")]
                    output = {}
                    for kind in ("typed", "eqg", "html", "altered"):
                        page = s
                        if kind == "altered":
                            y = output["html"]
                            where = (y["first"] + y["last"]) // 2
                            mark = desk.sample(seq, page)
                            assert joint.known(mark) is None
                            page = Folio(s.cells[:where] + (mark,) + s.cells[where + 1 :])
                        output[kind] = one(pg, arm, case, page, q, kind, joint, folder, r)
                    base = output["typed"]
                    for sample in ("eqg", "html"):
                        assert all(
                            output[sample][k] == base[k]
                            for k in ("first", "last", "pixels", "source", "query")
                        )
                    if arm == "glyphs":
                        assert base["pixels"] == read(src / "answer.json")["sha256"]
                    altered = output["altered"]
                    keep = altered["first"] <= where < altered["last"]
                    print(arm, case, base["first"], base["last"], where, keep, flush=True)
                    rows.append(
                        dict(
                            arm=arm,
                            example=case,
                            outputs=output,
                            at=where,
                            recovered=keep,
                            mark=mark.digest,
                        )
                    )
        finally:
            ctx.close()
    assert not errors and len(rows) == 4
    assert all(sha(k) == v for k, v in binding.items())
    write(OUT, dict(bindings=binding, cases=rows, requests=16, cost=receipt(unit, start)))
    print(sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
