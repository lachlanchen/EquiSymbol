from collections import Counter, defaultdict
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image
import torch

from radial import form_ink as ink, form_reader as rd
from radial.stream_folio import Glyph, png
from radial.form_selector import Selector
from research import (
    chronicle_prompts as prompts,
    form_catalogues as cat,
    emit_form_selector as emit,
    grade_form_selector as grade,
)
from research.chronicle_sources import sha
from research.chronicle_requests import edits


def test_joint_readback_and_switches(monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(24)
    books = object.__new__(cat.Books)
    books.common = {}
    books.pages = []
    table = {}
    for n, c in enumerate("水木"):
        entry = dict(head=c, addresses=[None] * 6, aliases=[], slots={})
        for j in (0, 4):
            im = png(Image.new("RGBA", (21, 23), (20 + j * 20, 29 + n, 41, 98)))
            key = sha(im)
            table[key] = im
            entry["slots"][ink.NAMES[j]] = j
            entry["addresses"][j] = key
        books.pages.append(entry)
    books.places = {False: cat.board_op(books.pages)}
    books.images = cat.Images({})
    monkeypatch.setattr(books.images, "bytes", table.__getitem__)
    enrolled = [(c, [0, 4]) for c in "水木"]
    samples = list(prompts.prompts(enrolled, "page"))
    add = edits(samples, enrolled, books.pages)
    all_rows = samples + add + list(prompts.prompts([("西", [])], "absent"))
    collect = Counter()
    responses = BytesIO()
    diag = BytesIO()
    directory = BytesIO()
    with ZipFile(directory, "w") as z:
        packets = emit.Cells(z)
        models = {mode: rd.Reader(Selector()) for mode in ("independent", "joint")}
        for face, view, old, rows in cat.groups(books, all_rows, with_padding=True):
            emit.collect(
                books.page(old, face, view),
                books,
                rows,
                old,
                face,
                view,
                models,
                packets,
                responses,
                diag,
                collect,
                Counter(),
            )
        assert sum(collect.values()) == len(responses.getvalue().splitlines())
        assert len(packets.received) > 5
    with ZipFile(directory) as z:
        for key in packets.received:
            assert Glyph.from_image(Image.open(BytesIO(z.read(key + ".png")))).digest == key
    predictions = iter(map(json.loads, responses.getvalue().splitlines()))
    privileged = iter(map(json.loads, diag.getvalue().splitlines()))
    results = []
    diffs = defaultdict(float)
    saved = {}
    for face, view, old, rows in cat.groups(books, all_rows):
        board = books.page(old, face, view)
        for row in rows:
            obs = next(predictions)
            assert obs["id"] == cat.identifier(face, view, row)
            if view == "original":
                saved[face, row["id"]] = obs
            prev = saved[face, row["id"]] if view in ("rotate", "payload") else None
            record = next(privileged) if view == "original" else None
            results.append(
                grade.grade_one(row, board, books, obs, prev, record, set(packets.received), {}, diffs)
            )
    assert not next(predictions, None) and not next(privileged, None)
    assert not any(diffs.values())
    summary = grade.summary(results)
    a = summary["page/serif/original"]["language"]["en"]
    assert len(a["forms"]) == 10 and a["family"]["families"] == 2
    r = summary["page/serif/payload"]
    assert r["n"] < len(samples) and r["edits"]["joint"]["stable"] == r["n"]
    s = summary["page/sans/rotate"]
    assert s["edits"]["joint"]["bytes"] == len(samples)


def test_first_hits_are_relative_to_a_real_directory():
    glyphs = ink.cells(ink.text_folio("甲乙"))
    a = ink.Directory([(4, glyphs[1])])
    assert a.first(glyphs) == (1, 4)
    b = ink.Directory([(4, glyphs[1]), (8, glyphs[1])])
    assert b.first(glyphs) == (None, None)
