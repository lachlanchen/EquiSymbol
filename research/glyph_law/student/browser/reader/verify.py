"""Measure a portable reader against the page, local detector and free writer."""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
from statistics import median
from time import perf_counter
import sys

from playwright.sync_api import sync_playwright
import torch

from equisymbol import layout, lines, revise
from radial import build_line_pen as builder
from radial.ilm import small_pen
from radial.stream_folio import Glyph, Folio
from research.glyph_law.student.browser import verification as web
from research.glyph_law.student.browser.reader import offline as ui
from research.glyph_law.student.browser.drafts import transport
from research.glyph_law.student.layout import collect, score
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha

HERE = Path(__file__).resolve().parent
PUB = web.PUB / "reader"
LOCAL = web.LOCAL / "reader"
RELEASE = LOCAL / "candidate"
BROWSER = RELEASE / "writer-lines.html"
REPORT = PUB / "result.json"
LOG = LOCAL / "comparison.jsonl.gz"
MEASURE = (HERE / "measure.js").read_text(encoding="utf8").strip().removesuffix(";")


def present(g):
    return web.mark(g.width, g.height, g.rgba)


def physical(cell):
    w, h, raw = cell
    return Glyph(w, h, web.decode(raw))


def bands(image):
    _, rows = lines.measure(image)
    return [
        dict(line=i, box=list(b.box), width=b.picture.width, pixels=collect.encode(b.picture.tobytes()))
        for i, b in enumerate(rows)
    ]


def unpack(result, pic):
    hits = result["hits"]
    cells = [physical(c) for c in result["cells"]]
    assert len(result["positions"]) == len(cells)
    assert [n for n in result["positions"] if n is not None] == list(range(len(hits)))
    raw = []
    for j, point in enumerate(hits):
        pos = point["position"]
        assert result["positions"][pos] == j
        origin = physical(point["original"])
        left, top, right, bottom = point["box"]
        assert 0 <= left < right <= pic.width and 0 <= top < bottom <= pic.height
        assert origin == Glyph.from_image(pic.crop((left, top, right, bottom)))
        if point["slot"] is None:
            assert cells[pos] == origin
        raw.append(origin)
    assert len(result["bands"]) > 0
    for i, band in enumerate(result["bands"]):
        assert band["count"] == sum(p["line"] == i for p in hits)
        assert len(web.decode(band["pixels"])) == 32 * band["width"]
    assert [h["line"] for h in hits] == [b["line"] for b in result["bands"] for _ in range(b["count"])]
    return raw, cells


def read_page(layer, image):
    original = layer.observe(image)
    meta = collect.observations(original, image)
    scene = layout.paragraph(original, view="lines")
    hits = []
    for addr, event in zip(meta, original.hits, strict=True):
        assert event.optical is None and event.slot == event.local
        hits.append(
            dict(
                line=addr["row"],
                box=addr["rect"],
                slot=addr["local"],
                errors=event.errors,
                i=event.time,
                digits=list(event.digits),
            )
        )
    return list(original.original.cells), list(scene.working.cells), hits


def compare(offline, writer, layer, item, typed, maximum=192):
    # The PNG is both models' sole source. Typed ink participates only in
    # the subsequent edit diagnostic, without repairing any recognition.
    blob = web.decode(item["raster"])
    assert sha256(blob).hexdigest() == item["sha256"]
    image = collect.photo(blob)
    addr = web.mark(image.width, image.height, image.tobytes())
    attach = offline.evaluate(MEASURE, dict(raster=item["raster"], rgba=addr, maximum=maximum))
    assert attach["decoded"] == addr[2]
    report = dict(
        decoded=True, scan_ms=attach["scanMs"], typed=len(typed), browser_valid="readError" not in attach
    )
    if report["browser_valid"]:
        ours, computed = unpack(attach, image)
        report.update(
            cropped=len(ours),
            unknown=sum(h["slot"] is None for h in attach["hits"]),
            typed_exact=typed == computed,
            edits=score.distance(typed, computed),
            write_ms=attach["writeMs"],
            generated="failure" not in attach["output"],
        )
    cpu = {}
    t0 = perf_counter()
    try:
        actual, source, metadata = read_page(layer, image)
        report["local_valid"] = True
    except ValueError as e:
        cpu["failure"] = str(e)
        report["local_valid"] = False
    report["local_scan_ms"] = (perf_counter() - t0) * 1000
    if report["local_valid"]:
        report.update(local_typed_exact=typed == source, local_edits=score.distance(typed, source))
        cpu["hits"] = metadata
        cpu["marks"] = [present(g) for g in source]
        norm = bands(image)
        cpu["bands"] = norm
        if report["browser_valid"]:
            returned = attach["hits"]
            report.update(
                normalized=norm
                == [{k: v for k, v in b.items() if k != "count"} for b in attach["bands"]],
                rectangles=[(m["line"], m["box"]) for m in metadata]
                == [(h["line"], h["box"]) for h in returned],
                original=actual == ours,
                slots=[m["slot"] for m in metadata] == [h["slot"] for h in returned],
                same_centers=[m["i"] for m in metadata] == [h["i"] for h in returned],
                same_digits=metadata
                == [
                    {k: h[k] for k in ("line", "box", "slot", "errors", "i", "digits")} for h in returned
                ],
                input_exact=source == computed,
            )
        page = collect.record.Page.query(Folio(tuple(source)))
        t0 = perf_counter()
        try:
            reply = writer.write(page, maximum=maximum, width=4096, cache=True)
        except ValueError as exc:
            cpu["write_error"] = str(exc)
        else:
            report["local_write_ms"] = (perf_counter() - t0) * 1000
            cpu["output"] = collect.record.write(page, reply)
            if report.get("generated"):
                check = web.compare(web.physical(reply), web.output(attach["output"]))
                report["reply_exact"] = check["exact"]
                report["common_steps"] = check["common"]
                report["diverged"] = check["cause"]
    return report, dict(sha256=item["sha256"], browser=attach, python=cpu)


EXACT = (
    "local_valid",
    "browser_valid",
    "normalized",
    "rectangles",
    "original",
    "slots",
    "same_centers",
    "same_digits",
    "input_exact",
    "typed_exact",
    "local_typed_exact",
    "generated",
    "reply_exact",
)


def summarize(rows):
    total = len(rows)
    counts = {key: sum(bool(r.get(key)) for r in rows) for key in EXACT}
    valid = [r for r in rows if r.get("browser_valid") and r.get("local_valid")]
    times = {}
    for k in ("scan_ms", "write_ms", "local_scan_ms", "local_write_ms"):
        vals = [r[k] for r in rows if k in r]
        if vals:
            times[k] = dict(
                n=len(vals),
                first=vals[0],
                warm_median=median(vals[1:]) if len(vals) > 1 else None,
                total=sum(vals),
            )
    return dict(
        n=total,
        pages=counts,
        complete_comparison=len(valid),
        same_input_and_reply=sum(bool(r.get("input_exact") and r.get("reply_exact")) for r in rows),
        original_crops=sum(r.get("cropped", 0) for r in rows),
        unassigned=sum(r.get("unknown", 0) for r in rows),
        typed_cells=sum(r["typed"] for r in valid),
        typed_edits=sum(r["edits"] for r in valid),
        local_edits=sum(r["local_edits"] for r in valid),
        ms=times,
    )


def prerequisites(base_hash, drafts_hash, freeze_hash, layout_hash):
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    pins = [
        (web.PUB / "result.json", base_hash),
        (transport.PUBLIC / "result.json", drafts_hash),
        (collect.FREEZE, freeze_hash),
        (score.RESULT, layout_hash),
    ]
    if any(not pin or sha(file) != pin for file, pin in pins):
        raise ValueError("Require the original browser, draft and printed releases")
    header, draft, freeze, result = [read(file) for file, _ in pins]
    assert header["training"] == draft["training"] == freeze["training"]
    assert header["freeze"] == draft["extra"] == freeze["additional"]
    assert header["decision"] == freeze["decision"]
    assert sha(web.ART) == draft["html"] == header["package"]["html_sha256"]
    assert draft["release"] == base_hash
    assert result["freeze"] == freeze_hash
    assert sha(collect.LEDGER) == freeze["ledger"] == result["output"]
    assert sha(score.GRADE) == result["grade"]
    assert freeze["source"] == collect.bindings() and freeze["protocol"] == collect.PROTOCOL
    assert freeze["requests"] == 32 and freeze["model"] == header["package"]["model"]["sha256"]
    assert freeze["detector"] == builder.DETECTOR and freeze["faces"] == collect.FACES
    assert freeze["cap"] == web.CAP == 192
    assert sha(PUB / "protocol.md") == builder.PROTOCOL
    eligible = bool(header["research_demo"] and draft["transport"] and result["visual_transport"])
    return freeze, header["package"], eligible


def package(card):
    data, report = builder.build(web.ART, card["html_sha256"])
    assert report["packet_sha256"] == card["binary"]["sha256"]
    assert report["writer"] == card["model"]
    if not RELEASE.exists():
        RELEASE.mkdir(parents=True)
        BROWSER.write_bytes(data)
        write(RELEASE / "lines.json", report)
    assert sha(BROWSER) == report["html_sha256"] and read(RELEASE / "lines.json") == report
    _, before = revise._read(web.ART, card["html_sha256"])
    _, after = revise._read(BROWSER, report["html_sha256"])
    assert before == after
    return report


def cases(freeze, offline, layer, writer):
    examples = list(load_rows(collect.LEDGER, freeze["ledger"]))
    assert len(examples) == 32
    inputs, card = collect.enrollment(freeze["training"], freeze["additional"], freeze["decision"])
    assert card["weights"] == freeze["model"]
    faces = dict(collect.typefaces())
    for row, req in zip(examples, inputs, strict=True):
        i, corpus, lang, case, original, _ = req
        assert (row["id"], row["index"], row["corpus"], row["language"]) == (case["id"], i, corpus, lang)
        expected = list(original.cells.cells)
        assert list(Folio.read(web.decode(row["controls"]["typed"]["input"])).cells) == expected
        assert set(row["prints"]) == set(faces)
        for face, item in row["prints"].items():
            payload, missing = collect.print_page(case["prompt"], *faces[face])
            assert web.decode(item["raster"]) == payload and item["missing"] == missing
            report, private = compare(offline, writer, layer, item, expected)
            print("page", i, face, report.get("input_exact"), report.get("reply_exact"), flush=True)
            yield dict(index=i, corpus=corpus, lang=lang, face=face, **report), private


def passes(totals, layouts, eligible):
    # unpack() has already verified each crop against every raw RGBA channel.
    counts = totals["pages"]
    return bool(
        eligible
        and totals["n"] == 64
        and counts["input_exact"] >= 60
        and counts["reply_exact"] >= 60
        and set(layouts) == {"en", "zh"}
        and all(
            s["scan"]["network"] == s["original"]["requests"] == 0
            and s["scan"]["draft"]
            and s["scan"]["typed_source"]
            and s["scan"]["restored"]["restored"]
            and s["original"]["edited"]
            for s in layouts.values()
        )
    )


def run(base_hash, drafts_hash, freeze_hash, layout_hash):
    started = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    limits = web.emit.src.bounds(8, False)
    if REPORT.exists() or LOG.exists():
        raise FileExistsError("Compare the selected documents once")
    pins = (base_hash, drafts_hash, freeze_hash, layout_hash)
    freeze, card, eligible = prerequisites(*pins)

    def bindings():
        return {
            str(p.relative_to(builder.web.ROOT)): sha(p)
            for p in [HERE / name for name in ("sheets.py", "offline.py", "measure.js", "verify.py")]
        }

    code = bindings()
    t0 = perf_counter()
    derivative = package(card)
    build_seconds = perf_counter() - t0
    t0 = perf_counter()
    layer = layout.LineInput(match=False)
    _ = layer.eye
    writer = small_pen.SmallPen("guided", freeze["training"]).writer
    cpu_load = perf_counter() - t0
    args = ["--disable-gpu", "--disable-background-networking"]
    rows = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=args)
        try:
            version = browser.version
            page, errors, network, boot = web.fresh(browser, BROWSER)
            assert boot["sha256"] == derivative["packet_sha256"]

            def outputs():
                for row, private in cases(freeze, page, layer, writer):
                    rows.append(row)
                    yield dict(row=row, raw=private)

            raw = save_rows(LOG, outputs())
            web.finish_tab(page, errors, network)
            layouts = ui.check_layouts(browser, BROWSER, RELEASE / "screens")
        finally:
            browser.close()
    counts = summarize(rows)
    by_font = {face: summarize([r for r in rows if r["face"] == face]) for face in collect.FACES}
    assert counts["n"] == 64 and all(r["n"] == 32 for r in by_font.values())
    assert code == bindings() and sha(BROWSER) == derivative["html_sha256"]
    assert prerequisites(*pins) == (freeze, card, eligible)
    assert all(sha(builder.web.ROOT / key) == pin for key, pin in derivative["bindings"].items())
    approved = passes(counts, layouts, eligible)
    cost = web.emit.src.receipt(limits, started)
    assert cost["seconds"] < 3600 and cost["swap_bytes"] == 0
    write(
        REPORT,
        dict(
            protocol=builder.PROTOCOL,
            base=base_hash,
            drafts=drafts_hash,
            layout_freeze=freeze_hash,
            layout_result=layout_hash,
            software=code,
            model=freeze["training"],
            package=derivative,
            build_seconds=build_seconds,
            restore_seconds=cpu_load,
            chromium=version,
            options=args,
            initial=boot,
            network=0,
            raw=raw,
            by_font=by_font,
            total=counts,
            layouts=layouts,
            prerequisites=eligible,
            accepted=approved,
            hardware=web.cpu_description(),
            cost=cost,
        ),
    )
    print("terminal", sha(REPORT), approved, counts["pages"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
