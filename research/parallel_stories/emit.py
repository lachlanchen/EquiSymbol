"""Unbatched application calls. Do not open answer labels."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from statistics import median
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import torch
from equisymbol import story_app as app, story_card as card
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon, Pieces
from research.continuing_ink import study as old
from research.first_mark import study as mark
from . import study as s
from .study import c

SYSTEM = Path("equisymbol")
MODES = ("first", "second", "displaced")
GALLERY = "delivery/files.zip"
ROWS = "delivery/returned.jsonl.gz"
SAMPLE = "delivery/train.jsonl.gz"
NAMES = ("author", "root", "continue")


def dependencies():
    yield from (
        SYSTEM / (k + ".py")
        for k in (
            "story_app",
            "story_card",
            "answer_trace",
            "page_packets",
            "visible_reply",
            "story_writer",
            "first_mark",
            "first_mark_visual",
            "strip_author",
            "stream_camera",
            "turn_reader",
            "continuing_ink",
            "line_capture",
            "paper_search",
            "paper_reader",
            "visual_dialogue/print_run",
            "document_eye/runtime",
        )
    )
    yield from (
        "tools/ilm-story",
        "radial/ilm/tokens.py",
        mark.path("train"),
        mark.path("check"),
        mark.path("result"),
        old.path("source"),
        old.path("materials"),
        s.path("reserve"),
        s.R / "emit.py",
    )


def authenticate(check):
    report = mark.read("check", check)
    assert check == app.QUALIFICATION and report["verified"]
    results = mark.read("result", report["result"])
    assert (
        results["decision"] == report["decision"]
        and results["decision"]["application"] == app.selection()
    )
    return results


def originals(d):
    with ZipFile(s.W / s.INK) as archive:

        def png(k):
            if k is None:
                return None
            value = archive.read(k)
            assert c.digest(value) == k
            return value

        for j, item in enumerate(c.consume(s.W / s.ENROLL, d["files"][s.ENROLL])):
            assert item == d["roster"][j] and j == item["i"]
            for kind in MODES:
                yield (
                    dict(
                        i=j,
                        kind=kind,
                        id=item["id"],
                        movie=item["movie"],
                        page=item["page"][kind],
                        question=item["question"],
                    ),
                    png(item["page"][kind]),
                    png(item["question"]),
                )


def frontend(model, put):
    """Cross the no-photo paths on the first and last admitted training cases."""
    data = old.read("materials", mark.FIT)
    original = old.read("source", data["source"])
    items = list(old.records(original, "sources/train.jsonl.gz"))
    assert len(items) == 6395
    for i in (0, len(items) - 1):
        case = items[i]
        prompt = case["passage"], case["question"]
        text = model.ask(*prompt, compare=True)
        glyphs = tuple(text.files[name + ".eqg"] for name in ("page", "question"))
        tokens = tuple(list(Carrier.receive(lexicon(), k).addresses) for k in glyphs)
        assert all(Pieces.native(ids) for ids in tokens)
        for tag, result in (
            ("text", text),
            ("glyphs", model.ask(*glyphs, compare=True)),
            ("tokens", model.ask(*tokens, compare=True)),
        ):
            assert result.summary() == text.summary() and text.files.get(
                "answer.eqg"
            ) == result.files.get("answer.eqg")
            assert all(
                text.files[name + "-proposed.eqg"]
                == result.files[name + "-proposed.eqg"]
                for name in ("page", "question")
            )
            yield dict(i=i, kind=tag, id=case["id"], artifacts=put(result))


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def main(pin, check):
    start = s.start("read", *dependencies(), gpu=True)
    data = s.read("reserve", pin)
    assert (
        data["qualified"]
        and data["films"] >= 24
        and data["questions"] == len(data["roster"])
    )
    authenticate(check)
    begin = clock()
    model = app.Story.load()
    load_s = clock() - begin
    mode = model.mode
    print(mode, load_s, flush=True)
    replies = []
    with TemporaryDirectory(dir=s.W) as work:
        base = Path(work)
        path = base / "delivery"
        path.mkdir()
        with ZipFile(
            base / GALLERY, "x", compression=ZIP_DEFLATED, compresslevel=1
        ) as archive:
            seen = set()

            def store(blob):
                name = c.digest(blob)
                if name not in seen:
                    seen.add(name)
                    archive.writestr(name, blob)
                return name

            def put(result):
                return dict(
                    record=result.record,
                    files={name: store(raw) for name, raw in result.files.items()},
                    summary=result.summary(),
                    display=c.digest(card.render(result)),
                )

            start_time = clock()
            for key, page, query in originals(data):
                before = clock()
                row = dict(**key)
                try:
                    if page is None or query is None:
                        raise ValueError("Rendering failed")
                    response = model.ask(page, query, compare=True)
                except ValueError as error:
                    row["problem"] = str(error)
                else:
                    row["artifacts"] = put(response)
                row["seconds"] = clock() - before
                replies.append(row)
                if len(replies) % 24 == 0:
                    print(len(replies), round(clock() - start_time, 1), flush=True)
            seen_s = clock() - start_time
            train = list(frontend(model, put))
        assert len(train) == 6
        assert len(replies) == 3 * data["questions"]
        c.rows(base / ROWS, replies)
        c.rows(base / SAMPLE, train)
        assert not (s.W / "delivery").exists()
        path.rename(s.W / "delivery")
    s.finish(
        "read",
        start,
        reserve=pin,
        verified_choice=check,
        mode=mode,
        files={k: c.sha(s.W / k) for k in (GALLERY, ROWS, SAMPLE)},
        requests=len(replies),
        failed=sum("problem" in r for r in replies),
        controls_per_request=2,
        load_s=load_s,
        seconds=seen_s,
        median_s=median(r["seconds"] for r in replies),
        frontends=len(train),
        training_cases=2,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
