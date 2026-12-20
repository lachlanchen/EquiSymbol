"""Measure both temporal directions through a regular browser in one session."""

from base64 import b64decode
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from equisymbol import history_reader as history, visual_reader
from equisymbol.visual_dialogue import volume, automatic, exchange
from radial.stream_folio import Glyph
from research.answer_choice import browser as ui
from research.sight import examples
from research.visual_dialogue import common as c, desk, interact
from . import choose as d

TITLES = "水火木金土天地人日月牛山"
STYLES = ("explicit", "auto")
OUT = d.E / "browser.json"


def request(head, reverse):
    if reverse:
        return examples.picture(
            [
                f"Show how {head} changed over time,",
                "beginning with the most recent form.",
            ],
            "Serif",
        )
    return f"我想看看{head}字从早到晚的字形演变。"


def attempt(tab, style, i, reverse):
    head = TITLES[i]
    key = f"{style}-{i:02d}-{int(reverse)}"
    tab.visit("none", "en" if reverse else "zh")
    question = request(head, reverse)
    if reverse:
        ui.picture(tab, "question", "jpeg", question)
    else:
        tab.loc("question").fill(question)
    if style == "auto":
        data, doc = ui.submit(tab, key, "quote")
    else:
        events, elapsed, msg = tab.click("book")
        ask = msg["question"]
        assert (b64decode(ask["value"]) if reverse else ask["value"]) == question
        tab.capture(key)
        archive, doc, _ = ui.unpack(tab, key, events, "book")
        data = dict(
            key=key,
            picked=True,
            kind=ask["kind"],
            error=False,
            archive=archive,
            elapsed=elapsed,
        )
    assert data["kind"] == ("image" if reverse else "text")
    return dict(
        style=style,
        title=head,
        reverse=reverse,
        source=c.digest(question),
        time=data["elapsed"],
        route=data.get("decision", {}).get(
            "action", "error" if data["error"] else "quote"
        ),
        error=data["error"],
        key=key,
        archive=data.get("archive"),
        screen=tab.screens.get(key),
    ), doc


def ordered(book, title):
    page = book.lookup(title)
    if page is None or page.head != title:
        return []
    index = {key: i for i, key in enumerate(volume.STAGES)}
    # Read original pictures independently, including images not chosen.
    values = sorted(volume.pictures(page), key=lambda x: index[x["stage"]])
    return [
        (slot["stage"], Glyph.from_image(volume.ink.photo(book.picture(slot))))
        for slot in values
    ]


def score(row, doc, expected, path):
    if row["reverse"]:
        expected = list(reversed(expected))
    labelled = bool(doc.get("entry")) and doc["entry"]["head"] == row["title"]
    exact_title = labelled and doc["title"]["text"] == row["title"]
    legal = (
        row["route"] == "quote"
        and not row["error"]
        and doc.get("output_mode") == "originals"
    )
    indexed = "answer" in doc and legal
    stop = doc.get("answer", {}).get("stop")
    actual = []
    matched = False
    if indexed:
        # Verify all displayed glyph originals against the downloaded packet.
        output = path.read_bytes()
        assert c.digest(output) == row["archive"]
        record, files = interact.unpack(output)
        assert record == doc
        folio = ui.s.Carrier.receive(ui.s.lexicon(), files["answer.eqg"]).ink
        actual = [g.digest for g in folio.cells]
        assert (
            actual == doc["answer"]["marks"]
            and exchange.preview(folio) == files["answer.png"]
        )
        matched = len(actual) == len(expected) and all(
            (g.width, g.height, g.rgba) == (ref.width, ref.height, ref.rgba)
            for g, (_, ref) in zip(folio.cells, expected, strict=True)
        )
    covered = len({k for k, _ in expected}) >= 2
    return dict(
        **row,
        covered=covered,
        stages=[k for k, _ in expected],
        seen=exact_title,
        stop=stop,
        issued=len(actual) if indexed else None,
        exact=bool(covered and matched and exact_title and stop == "stop"),
    )


def summarize(rows):
    index = {(x["title"], x["reverse"]): x for x in rows}
    assert len(rows) == len(index) == 2 * len(TITLES)
    return dict(
        titles=len(TITLES),
        questions=len(rows),
        covered=sum(index[h, False]["covered"] for h in TITLES),
        right_alphabet=sum(x["route"] == "quote" for x in rows),
        heading=sum(x["seen"] for x in rows),
        correct=sum(x["exact"] for x in rows),
        both=sum(index[h, False]["exact"] and index[h, True]["exact"] for h in TITLES),
    )


def run(protocol, combined, previous, fit, alphabet, result, trained):
    start = c.start()
    keys = {
        **c.pins(
            [
                d.R / "browser.py",
                "equisymbol/history_reader.py",
                "equisymbol/visual_reader.py",
                "research/answer_choice/browser.py",
                "research/sight/examples.py",
                c.R / "interact.py",
                c.R / "desk.py",
            ]
        ),
        str(d.E / "desk.md"): protocol,
        str(d.E / "result.json"): result,
        str(d.E / "remove.json"): trained,
        str(visual_reader.RECEIPT): combined,
        str(ui.d.E / "result.json"): alphabet,
        str(ui.d.E / "browser.json"): previous,
        str(ui.d.E / "fit.json"): fit,
    }
    c.verify(keys)
    for f in (visual_reader.RECEIPT, ui.d.E / "browser.json", d.E / "result.json"):
        c.verify(c.read(f)["bindings"])
    pin = c.read(ui.d.E / "fit.json")["weights"]
    edition = history.Edition.read(result, trained)
    dest = d.W / "browser"
    if OUT.exists() or dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=d.W) as root:
        folder = Path(root) / "open"
        folder.mkdir()
        with history.open_history(edition, "0") as (model, library):
            auto = automatic.Reader.load(library, pin)
            before = tuple(len(layer._forward_hooks) for layer in model.trunk.modules())
            with desk.open_tab(model, folder, library, automatic=auto) as tab:
                trials = [
                    attempt(tab, style, i, rev)
                    for style in STYLES
                    for i in range(len(TITLES))
                    for rev in (False, True)
                ]
            assert before == tuple(
                len(layer._forward_hooks) for layer in model.trunk.modules()
            )
            targets = {h: ordered(library.book, h) for h in TITLES}
            rows = [
                score(r, z, targets[r["title"]], folder / (r["key"] + ".zip"))
                for r, z in trials
            ]
            peak = torch.cuda.max_memory_allocated()
            assert peak < 19 << 30
        folder.rename(dest)
    stats = {k: summarize([r for r in rows if r["style"] == k]) for k in STYLES}
    explicit = edition.research and stats["explicit"]["both"] >= 9
    recommendation = dict(
        explicit=explicit,
        auto=explicit and auto.about["recommended"] and stats["auto"]["both"] >= 9,
    )
    c.verify(keys)
    body = dict(
        bindings=keys,
        combined=combined,
        trained=trained,
        result=result,
        choice=pin,
        recommendation=recommendation,
        counts=stats,
        rows=rows,
        peak=peak,
        cost=c.cost(start),
    )
    print("reviewed", c.save(OUT, body), stats, recommendation, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
