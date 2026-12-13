"""Only visible pages and questions are compiled here. Labels remain sealed."""

from __future__ import annotations
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import sys

from radial.stream_edition import portfolio, entry, bind_plain, bind_page
from radial.stream_local_words import Line
from radial.stream_illustrated_writer import image
from radial.stream_exchange import loads
from research import stream_excerpt_panel as panel
from research import stream_excerpt_controls as controls
from research import stream_excerpt_data as training
from research import stream_dialogue_inputs as old
from research.stream_foreign_material import language
from research.stream_legend import sha, read, write
from research.stream_shelf import scan, SHELF, reader
from research.stream_history_pairs import h
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

OUT = panel.OUT / "sources.json"
FOLDER = panel.HERE / "sources"
ORIGINAL = "44def7ae7ff5486ed4427fd548ddc020a5739814d2784cb49ebe2369e71aa0c7"
PARTS = ("fit", "dev", "test")
LOCKED = (
    panel.REPORT,
    controls.REPORT,
    old.SOURCE,
    panel.edition.CODEC,
    "radial/stream_edition.py",
    "radial/stream_folio.py",
    "radial/stream_exchange.py",
    "radial/stream_illustrated_writer.py",
    "radial/stream_tape.py",
    "radial/stream_codec.py",
    "research/stream_dialogue_inputs.py",
    "research/stream_mixed_material.py",
    "research/stream_excerpt_sources.py",
    "research/stream_excerpt_panel.py",
    "research/stream_excerpt_controls.py",
    "research/stream_shelf.py",
)


def signatures():
    if (
        not __debug__
        or sha(old.SOURCE) != ORIGINAL
        or sha(controls.REPORT) != training.CONTROLS
        or sha(panel.REPORT) != controls.PANEL
    ):
        raise ValueError("Changed reservation")
    return {str(k): sha(k) for k in LOCKED}


def openbooks():
    stack = ExitStack()
    try:
        db = {k: stack.enter_context(reader(k, pictures=k == "fit")) for k in PARTS}
    except BaseException:
        stack.close()
        raise
    return stack, db


def by_source(part, wanted):
    located = {}
    for title, page in scan(SHELF / (part + ".db")):
        if part == "fit" and not page.pictures:
            continue
        key = h(page.text())
        if key in wanted:
            assert key not in located
            located[key] = title
    assert set(located) == wanted
    return located


def store(joint, folder, value):
    packet, decoded = old.round_trip(joint, value)
    tag = h(packet)
    path = folder / tag
    if path.exists():
        assert sha(path) == tag
    else:
        path.write_bytes(packet)
    return tag, decoded


def reopen(joint, folder, address):
    raw = (folder / address).read_bytes()
    if h(raw) != address:
        raise ValueError("Damaged physical packet")
    return joint.read(loads(raw, joint)).cells


def inspect(cells):
    strings = []
    assets = []
    images = {}
    parts = []
    for g in cells.cells:
        if g.text is not None:
            strings.append(g.text)
            continue
        if strings:
            parts.append("".join(strings))
            strings.clear()
        slot = images.setdefault(g.digest, len(images))
        if slot == len(assets):
            assets.append(g)
        else:
            assert assets[slot].rgba == g.rgba and assets[slot].width == g.width
        parts.append(slot)
    if strings:
        parts.append("".join(strings))
    return Line(tuple(parts)), assets


def picture(joint, db, page, folder, reverse=False):
    items = portfolio(page) if page else ()
    if reverse:
        items = items[::-1]
    elts = [image(db, k) for k in items]
    line = entry(page, items)
    raw = line.render(joint.alphabet.spelling, elts.__getitem__)
    packet, shown = store(joint, folder, raw)
    refresh, images = inspect(shown)
    keys = [g.digest for g in images]
    assert keys == list(dict.fromkeys(g.digest for g in elts))

    # The printed title and first caption are consecutive text spans.
    # Physical recovery joins adjacent spans but must leave every byte intact.
    def units(parts):
        for x in parts:
            if isinstance(x, str):
                yield from x
            else:
                yield x

    resolved = tuple(x if isinstance(x, str) else keys.index(elts[x].digest) for x in line.pieces)
    assert tuple(units(refresh.pieces)) == tuple(units(resolved))
    return dict(sha=packet, record=h(page.text()) if page else None, bank=keys), refresh


def source_material():
    main, primary = panel.sources(controls.PANEL)
    extra, second = controls.inputs(training.CONTROLS)
    _, repeat, earlier = old.projections(ORIGINAL)
    articles = [
        dict(record=x["record"], repository="fit", expected=x["pictures"], new=True)
        for x in main["roster"]
    ]
    assert len(articles) == main["n"]
    questions = [dict(question=x["question"], article=x["article"], set="history") for x in primary]
    offset = len(articles)
    for a in extra["roster"]:
        articles.append(dict(record=a["record"], repository=a["part"], expected=[], new=False))
    for x in second:
        questions.append(dict(question=x["question"], article=offset + x["article"], set=x["part"]))
    offset = len(articles)
    for a in read(panel.previous.REPORT)["panel"]:
        articles.append(dict(record=a["record"], repository="fit", expected=a["images"], new=False))
    for j, q in enumerate(repeat):
        tag = offset + q["index"]
        assert articles[tag]["record"] == earlier[3 * j]["record"]
        questions.append(dict(question=q["question"], article=tag, set="order"))
    return articles, questions, earlier


def compile(folder):
    joint = language()[1]
    lookup = joint.alphabet.encode
    roster, questions, older = source_material()
    stack, db = openbooks()
    pages = []
    prompts = []
    with stack:
        keys = {k: by_source(k, {a["record"] for a in roster if a["repository"] == k}) for k in PARTS}
        for j, a in enumerate(roster):
            shelf = db[a["repository"]]
            address = a["record"]
            page = shelf.lookup(keys[a["repository"]][address])
            assert h(page.text()) == address
            for side in range(2 if a["new"] else 1):
                data, _ = picture(joint, shelf, page, folder, bool(side))
                assert data["bank"] == (a["expected"][::-1] if side else a["expected"])
                a["moved" if side else "given"] = len(pages)
                pages.append(data)
            if (j + 1) % 64 == 0:
                print("entries", j + 1, len(pages), flush=True)
        del keys
    for doc in roster:
        doc.pop("expected")
    count = sum(row["new"] for row in roster)
    lines = {}
    imax = 0
    replay = 0
    for i, q in enumerate(questions):
        a = roster[q["article"]]
        ask = q["question"]
        packet, value = store(joint, folder, joint.alphabet.spelling.render(ask.encode()))
        assert value.project() == ask and all(g.text is not None for g in value.cells)
        title = bind_plain(lookup, value.project(), title=True).prompt
        slots = {"given": a["given"]}
        if a["new"]:
            slots["moved"] = a["moved"]
            slots["donor"] = roster[(q["article"] + 1) % count]["given"]
        for key, j in slots.items():
            if j not in lines:
                cells = reopen(joint, folder, pages[j]["sha"])
                lines[j], visual = inspect(cells)
                assert [p.digest for p in visual] == pages[j]["bank"]
            ids = bind_page(lookup, value.project(), lines[j]).prompt
            imax = max(imax, len(ids))
            if q["set"] == "order":
                r = older[replay * 3]
                assert (
                    list(ids) == r["native"] and pages[j]["bank"] == r["bank"] and packet == r["packet"]
                )
                replay += 1
            prompts.append(dict(index=i, view=key, article=j, prompt=ids))
        q.update(index=i, packet=packet, lookup=title)
        del q["question"]
    assert replay == 1024
    write(folder / "questions.json", questions)
    write(folder / "records.json", roster)
    write(folder / "pages.json", pages)
    save_rows(folder / "requests.jsonl.gz", prompts)
    return dict(
        articles=len(roster),
        questions=len(questions),
        prompts=len(prompts),
        pages=len(pages),
        max_prompt=imax,
        replayed=replay,
        pictures=sum(len(x["bank"]) for x in pages),
    )


def inputs(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Unbound pages")
    summary = read(OUT)
    assert summary["bindings"] == signatures() and all(
        sha(FOLDER / p) == s for p, s in summary["files"].items()
    )
    q, a, p = [read(FOLDER / (filename + ".json")) for filename in ("questions", "records", "pages")]
    b = list(load_rows(FOLDER / "requests.jsonl.gz", summary["files"]["requests.jsonl.gz"]))
    assert (len(q), len(a), len(p), len(b)) == tuple(
        summary[k] for k in ("questions", "articles", "pages", "prompts")
    )
    return q, a, p, b


def main(panel_sha, control_sha):
    start = perf_counter()
    cg = cpu()
    assert (
        panel_sha == controls.PANEL
        and control_sha == training.CONTROLS
        and not OUT.exists()
        and not FOLDER.exists()
    )
    bound = signatures()
    with TemporaryDirectory(dir=panel.HERE) as tmp:
        folder = Path(tmp)
        summary = compile(folder)
        assert signatures() == bound
        summary.update(
            bindings=bound,
            files={f.name: sha(f) for f in sorted(folder.iterdir())},
            cost=receipt(cg, start),
        )
        folder.rename(FOLDER)
    write(OUT, summary)
    print("sealed", sha(OUT), summary["prompts"], summary["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
