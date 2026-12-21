from io import BytesIO
from time import perf_counter
from zipfile import ZipFile
import inspect

import numpy as np
import pytest
from PIL import Image

from research.open_sheet import emit, audit, assess, recount, study as s
from equisymbol.visual_dialogue import ink, reading, layout
from radial.stream_folio import png

pytest_plugins = ["test_shared_reader"]


def test_rotation_and_distinct_page_sampling():
    assert [s.order(i)[0] for i in range(4)] == ["open", "full1280", "full2560", "open"]
    assert len(s.order(64)) == 1
    rows = [
        dict(index=i, id=str(i), encoded=h, rgb=h, size=[2, 1])
        for i, h in enumerate(["a", "c", "b", "c"])
    ]
    pages = s.grouping(rows)
    assert len(pages) == 3
    assert [g[0]["rgb"] for g in pages] == sorted("abc", key=s.rank)
    assert [x["index"] for x in next(g for g in pages if len(g) > 1)] == [1, 3]
    with pytest.raises(AssertionError):
        s.grouping(rows[:3] + [rows[-1] | dict(encoded="wrong")])
    assert "answers" not in inspect.getsource(emit.originals)


def response(text="Ink"):
    return dict(
        record=dict(
            text=text,
            feedback=[7],
            boundaries=[["stop", 0, 1]],
            stop="stop",
            valid=True,
        ),
        marks=text,
        packet=text,
        limit=64,
    )


def scenario():
    old = []
    pages = []
    rows = []
    labels = []
    previous = []
    for page, count in enumerate([1, 3, 1, 3]):
        h = str(page)
        block = []
        generated = []
        for j in range(count):
            i = len(old)
            block.append(dict(index=i, id=str(i), rgb=h))
            got = response()
            short = response("Other")
            earlier = dict(prefix=8, grid=[[2, 2]], output=got)
            old.append(
                dict(
                    id=str(i),
                    rgb=h,
                    arms=dict(full2560=earlier, full1280=earlier | dict(output=short)),
                )
            )
            labels.append(["Ink"])
            previous.append(
                dict(
                    scores=dict(
                        full2560=assess.mark.grade(got["record"], labels[-1]),
                        full1280=assess.mark.grade(short["record"], labels[-1]),
                    )
                )
            )
            generated.append(
                dict(i=i, id=str(i), prefix=8, grid=[2, 2], output=got, seconds=0.2)
            )
        pages.append(block)
        same = [x | dict(seconds=1) for x in generated]
        methods = dict(
            open=dict(open_s=0.15, replies=generated),
            full2560=dict(open_s=0, replies=same),
            full1280=dict(open_s=0, replies=same),
        )
        rows.append(
            dict(
                index=page,
                rgb=h,
                n=count,
                arms=methods,
                isolation=[generated[-1], generated[0]],
                scan_s=0.2,
                archive_s=0.3,
                close_s=0.01,
                memory=dict(bytes=123),
                source={},
            )
        )
    return rows, pages, old, labels, previous


def test_scoring():
    rows, pages, old, labels, prev = scenario()
    refs = {str(i): u for i, u in enumerate(labels)}
    ledger = list(assess.assemble(rows, pages, old, labels, prev))
    scores = assess.summarize(ledger, 0, timed=4)
    full = scores["overall"]
    assert scores["recommend"]
    assert not assess.summarize(ledger, 1, timed=4)["recommend"]
    assert full["scores"]["open"]["all_correct"] == 4
    assert full["differences"]["full1280"]["exact"]["gains"] == 8
    assert (
        scores["timed"]["quality"]["disagreements"]["repeat_fresh_full1280"]["display"]
        == 8
    )
    assert recount.records(ledger, rows, old, refs) == (40, 0)
    recount.check(ledger, full, s.PATHS)
    recount.check(
        ledger,
        scores["timed"]["quality"],
        (*s.PATHS, *assess.FRESH.values()),
        scores["timed"]["cost"],
    )
    assert (
        abs(scores["timed"]["cost"]["ratio"]["full1280"]["observed"] - 8 / 2.24) < 1e-12
    )
    assert (
        scores["timed"]["cost"]["ratio"]["full1280"]["observed"]
        > scores["timed"]["cost"]["ratio_with_scan"]["full1280"]["observed"]
    )
    assert np.isclose(
        assess.paired([(2, 2), (18, 9)], np.array([[2, 0], [0, 2]]))["observed"],
        20 / 11,
    )
    ledger[0]["questions"][0]["scores"]["open"]["exact"] = False
    with pytest.raises(AssertionError):
        recount.records(ledger, rows, old, refs)


def test_path():
    a = response()
    b = response()
    b["record"]["boundaries"][0][-1] = 2
    assert (
        a["packet"] == b["packet"]
        and assess.difference(a, b)["same_display_other_path"]
    )
    b["record"]["stop"] = "cap"
    assert assess.difference(a, b)["stop"]


def test_public_reader_and_archive(loaded, monkeypatch):
    tok = loaded.proc.tokenizer
    tok.convert_tokens_to_ids = {"<|vision_end|>": 151653}.__getitem__
    monkeypatch.setattr(emit.d, "NOW", perf_counter)
    monkeypatch.setattr(audit.reading_field, "grid", lambda a, b: (2, 2))
    pic = Image.new("RGB", (32, 49), "red")
    src = png(pic)
    frame = reading.take(
        layout.Page.take(pic, (layout.Place((0, 0, *pic.size), 0, 1),))
    )
    monkeypatch.setattr(loaded.camera, "ingest", lambda _: frame)
    rows = [
        dict(
            index=i,
            id=str(i),
            question=q,
            size=list(pic.size),
            rgb=ink.visual_hash(pic),
            encoded=s.c.digest(src),
        )
        for i, q in enumerate(["One?", "Two?"])
    ]
    store = BytesIO()
    with ZipFile(store, "w") as z:
        call = emit.write_one(loaded, src, rows, 0, z, set())
    # Convert tuples as in the real archive. The tiny model uses a distinct KV width.
    record = s.c.orjson.loads(s.c.orjson.dumps(call))
    record["memory"]["bytes"] = record["memory"]["prefix"] * 147456
    assert len(record["isolation"]) == 2 and record["isolation"][0]["i"] == 1
    with ZipFile(store) as z:
        assert audit.validate(z, set(), tok, rows, record, 0) == 0
        record["isolation"][0]["question"] = "changed"
        with pytest.raises(AssertionError):
            audit.validate(z, set(), tok, rows, record, 0)
