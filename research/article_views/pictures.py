"""Unassisted single questions on full report pages. No page text or label input."""

import gc
import sys
from time import perf_counter
import torch
from equisymbol import article_reader, glyphs
from equisymbol.day import workbook
from research.visual_desk.browser import pictured
from . import study as s, panel
from .reports import ROOT, checked, sha
from .runtime import chain
from .study import c

FOLDER = s.WORK / "pictures"
LEDGER = "emissions.gz"


def requests():
    d = c.read(s.path("questions"), s.QUESTIONS)
    assert d["documents"] == panel.DOCUMENTS and d["readers"] == list(panel.READERS)
    c.verify(d["code"])
    pages = {r["id"]: r["image"] for r in panel.sources()}
    assert len(pages) == 33 and len(d["questions"]) == 66
    for q in d["questions"]:
        assert q["page"] == pages[q["report"]] and q["other"] == pages[q["donor"]]
        assert q["donor"] != q["report"] and q["donor"][:2] == q["basin"]
        assert sha(pictured(q["question"])) == q["ink"]
    return d["questions"]


def input_images(q, method):
    moved = method == "Displaced"
    image = q["other" if moved else "page"]
    source = q["donor" if moved else "report"]
    paper = checked(ROOT / (source + ".png"), image)
    ask = checked(ROOT / (q["ink"] + ".png"), q["ink"])
    return (
        dict(id=q["id"], method=method, page=image, query=q["ink"], source=source),
        paper,
        ask,
    )


@torch.inference_mode()
def answered(net, release, page, question):
    session = net.open(page)
    ask, capture = workbook.observe_question(net, question)
    step = session.ask(ask)
    assert (
        not step.previous
        and step.combined == step.question
        and step.output.word is None
    )
    record = workbook.Record()
    state = workbook.strip_result("article", net, session, step, capture, record)
    material = glyphs._decode(record.blobs)
    strips = {k: glyphs.Strip._unpack(v, material) for k, v in record.strips.items()}
    assert strips["answer"].ink == step.output.visible
    data = dict(
        native=True,
        reader="article",
        input="image",
        question_input="image",
        offered_previous=False,
        release=release,
        strips=record.strips,
        views=[list(map(float, x)) for x in step.views],
        **state,
    )
    return glyphs.Reading(data, strips, None)


def restore(method, weights, shared):
    if method == "Screenshots":
        x = glyphs.Reader("printed")
        x._desk.load("printed")
        return x, workbook.READERS["printed"]["pin"], {}
    arm = "Across" if method == "Displaced" else method
    pin = sha(weights[arm])
    cfg = dict(arm=arm, state=None if arm == "Joint" else pin, weights=shared)
    return article_reader.Article.restore(**cfg), pin, cfg


def collect(method, tasks, weights, shared):
    start = perf_counter()
    net, pin, settings = restore(method, weights, shared)
    setup = perf_counter() - start
    output = []
    for i, q in enumerate(tasks, 1):
        row, page, ask = input_images(q, method)
        folder = method + "-" + q["id"]
        before = perf_counter()
        try:
            answer = (
                net.ask(page, ask)
                if method == "Screenshots"
                else answered(net, pin, page, ask)
            )
        except (OSError, ValueError) as exc:
            output.append(
                dict(
                    **row,
                    folder=None,
                    error=type(exc).__name__,
                    message=str(exc)[:130],
                    seconds=perf_counter() - before,
                )
            )
        else:
            duration = perf_counter() - before
            d = answer.record
            assert (
                d["native"]
                and d["release"] == pin
                and not d["offered_previous"]
                and d["input"] == "image"
            )
            dst = answer.save(FOLDER / folder)
            output.append(
                dict(
                    **row,
                    folder=folder,
                    packet=sha(dst / "record.json"),
                    error=None,
                    seconds=duration,
                )
            )
        if not i % 11:
            print(method, i, round(perf_counter() - start, 2), flush=True)
    return output, dict(
        restore=setup,
        calls=len(output),
        release=pin,
        reader=settings,
        seconds=sum(x["seconds"] for x in output),
        saved=sum(bool(x["folder"]) for x in output),
    )


def main(dev):
    t, b = s.begin(
        "pictures",
        s.path("mechanism"),
        s.path("documents"),
        s.ROOT / "reports.py",
        s.ROOT / "panel.py",
        s.ROOT / "runtime.py",
        s.ROOT / "pictures.py",
        "research/visual_desk/nhc.py",
        "research/visual_desk/nhc_panel.py",
        "research/visual_desk/browser.py",
        *[
            s.E / z
            for z in [
                "article_reader.py",
                "glyphs.py",
                "visible_reply.py",
                "day/workbook.py",
                "turn_reader.py",
                "window_system.py",
                "window_reader.py",
                "follow_page.py",
                "page_packets.py",
                "marked_support.py",
                "day/desk.py",
                "visible_pdf.py",
                "page_reflow.py",
            ]
        ],
    )
    torch.set_num_threads(1)
    d = s.read("mechanism", dev)
    weights, shared = chain(d["fits"], b)
    tasks = requests()
    FOLDER.mkdir(exist_ok=False)
    output = []
    summary = {}
    for method in panel.READERS:
        rows, summary[method] = collect(method, tasks, weights, shared)
        output.extend(rows)
        gc.collect()
        assert sum(p.stat().st_size for p in s.WORK.rglob("*") if p.is_file()) < 5 << 30
    assert len(output) == 330 and not torch.cuda.is_initialized()
    files = {LEDGER: c.rows(s.WORK / LEDGER, output)}
    s.finish(
        "pictures",
        t,
        b,
        files=files,
        mechanism=dev,
        methods=summary,
        sharing=False,
        n=len(output),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
