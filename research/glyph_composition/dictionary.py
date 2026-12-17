"""Separate ordinary illustrated questions from the development edition's answers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import numpy as np
import orjson

from radial.stream_dialogue_page import article, printed
from radial.stream_edition import portfolio
from radial.stream_local_words import Line
from radial.stream_shelf import normalized
from research import stream_reply_illustrations as books
from research import stream_dialogue_panel as panel, stream_written_cases as plan
from research.enroll_ilm_singles import pack, unpack
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from . import new_pages
from .source import CODE, HOME, OUT, verify

EDITION = "64933e3638d4883d7885697338b00a1019f9a7cda13681d918e3d55d74ce79d8"
FRESH = "8b6144bcec7497bf3991acacc1505ba46395afe47bf13a6acd672a90e393fc5f"
BOOK = OUT / "dictionary.json"
MEM = HOME / "dictionary"
PROMPTS = MEM / "inputs.jsonl.gz"
KEY = MEM / "answers.jsonl.gz"


def bind():
    if (
        not __debug__
        or sha(OUT / "questions.md") != new_pages.STUDY
        or sha(panel.edition.CORPUS) != EDITION
    ):
        raise ValueError("Wrong dictionary or exclusion policy")
    return dict(
        study=new_pages.STUDY,
        training=new_pages.TRAINING,
        fresh=FRESH,
        edition=EDITION,
        code=sha(CODE / "dictionary.py"),
        interface={
            s: sha(s)
            for s in (
                "radial/stream_dialogue_page.py",
                "radial/stream_edition.py",
                "research/stream_dialogue_data.py",
                "research/enroll_ilm_singles.py",
            )
        },
    )


def checked(pin):
    if not pin or sha(BOOK) != pin:
        raise ValueError("Use the exact dictionary digest")
    d = read(BOOK)
    if bind() != d["bindings"] or sha(PROMPTS) != d["prompts"]:
        raise ValueError("Changed dictionary or implementation")
    return d


def cases(pin):
    d = checked(pin)
    for i, row in enumerate(load_rows(PROMPTS, d["prompts"])):
        assert row["ordinal"] == i
        yield row


def exposure():
    reader, rows, index = books.load()
    # For the older non-catalogue exercises there is no bibliographic
    # family ID. Include their entire visible prompts and all tails behind
    # a page separator in a second, conservative exact question screen.
    candidates = set()
    delim = "\n\n"
    for v in rows:
        x, _ = reader.reference(v)
        text = "".join(map(chr, x[2:-2]))
        candidates.add(panel.h(text))
        j = text.find(delim)
        while j != -1:
            candidates.add(panel.h(text[j + 2 :]))
            j = text.find(delim, j + 1)
    heads = set()
    groups = set()
    questions = set()
    wanted = set(map(int, index[index["task"] < 5]["row"]))
    for j, line in enumerate(panel.PRIOR.open("rb")):
        if j in wanted:
            r = orjson.loads(line)
            heads.add(normalized(r["head"]))
            groups.add(r["group"])
            questions.add(panel.h(r["question"]))
            wanted.remove(j)
    assert not wanted and questions <= candidates
    return heads, groups, questions, candidates


def lines(src, shelf, record):
    head = record["head"]
    page = shelf.lookup(head)
    assert (
        page
        and page.group == record["group"]
        and page.head == head
        and panel.h(page.text()) == record["page"]
    )
    drawings = {p["stage"]: p for p in portfolio(page)}
    selected = [drawings[v] for v in record["order"]]
    views = panel.views(shelf, selected)
    assert len(views) == len(record["images"])
    for g, ref, v in zip(views, record["images"], selected, strict=True):
        assert ref[1] == g.digest and ref[2] == panel.h(shelf.picture(v))
    spelling = src.joint.alphabet.spelling
    if not views:
        assert not drawings
        views = [printed(head, spelling)]
    readable = article(page, selected).render(spelling, views.__getitem__).strip_labels()
    question = src.paper(record["question"])
    return page, views, readable, question


def make(src, shelf, checks, raw, planes, fresh, stats):
    heads, groups, questions, candidates = checks
    for j, line in enumerate((panel.edition.DIR / "dev.jsonl").open("rb")):
        r = orjson.loads(line)
        page, views, source, q = lines(src, shelf, r)
        # Materialize input frames before reconstructing the response.
        p = dict(
            ordinal=j,
            source=source.fingerprint,
            question=q.fingerprint,
            page=pack(src.joint, source),
            ask=pack(src.joint, q),
            length=len(source) + 2 + len(q),
        )
        reply = (
            Line(tuple(r["accepted"]))
            .render(src.joint.alphabet.spelling, views.__getitem__)
            .strip_labels()
        )
        group = panel.h(page.group)
        book = sorted({page.sections[i - 1]["source"] for _, i in r["fields"]})
        for field, i in r["fields"]:
            assert field in page.sections[i - 1]["facts"]
        overlap = dict(
            head=normalized(page.head) in heads,
            group=page.group in groups,
            question=panel.h(r["question"]) in questions,
            prompt_suffix=panel.h(r["question"]) in candidates,
            raw=any(g.digest in raw for g in views),
            plane=any(panel.plane(g) in planes for g in views),
            new_family=group in fresh,
        )
        label = dict(
            ordinal=j,
            group=group,
            kind=r["kind"],
            books=book,
            match=overlap,
            length=len(reply),
            ink=reply.fingerprint,
            wire=pack(src.joint, reply),
        )
        stats["kind"][r["kind"]] += 1
        stats["sources"].update(book)
        stats["overlap"].update({k: int(v) for k, v in overlap.items()})
        stats["group"][group] += 1
        stats["longest"] = max(stats["longest"], p["length"])
        yield p, label


def main():
    t = perf_counter()
    cg = cpu()
    if MEM.exists() or BOOK.exists():
        raise FileExistsError("Keep prior samples")
    state = bind()
    fresh = {x["family"] for x in new_pages.checked(FRESH)["cases"]}
    verify(new_pages.TRAINING)
    edition = panel.edition.confirm(EDITION)
    checks = exposure()
    print("training", *[len(s) for s in checks], flush=True)
    raw = set(read(books.HOME / "keys.json"))
    v = np.load(books.HOME / "ink.npy", allow_pickle=False, mmap_mode="r")
    planes = set(map(lambda x: panel.h(x.tobytes()), v))
    assert len(raw) == len(planes) == 55829
    stats = dict(group=Counter(), kind=Counter(), sources=Counter(), overlap=Counter(), longest=0)
    src = plan.Sources()
    with TemporaryDirectory(dir=HOME) as tmp:
        path = Path(tmp) / "pool"
        path.mkdir(mode=0o700)
        labels = []

        def prompts(shelf):
            for p, k in make(src, shelf, checks, raw, planes, fresh, stats):
                labels.append(k)
                yield p

        with panel.reader() as shelf:
            inputs = save_rows(path / PROMPTS.name, prompts(shelf))
        answers = save_rows(path / KEY.name, labels)
        assert len(labels) == 2048 and stats["kind"] == edition["counts"]["dev"]["tables"]["exercises"]
        stats["families"] = len(stats.pop("group"))
        assert stats["families"] == 1033
        for i, (row, k) in enumerate(
            zip(load_rows(path / PROMPTS.name, inputs), load_rows(path / KEY.name, answers), strict=True)
        ):
            assert row["ordinal"] == k["ordinal"] == i and labels[i] == k
            q = unpack(src.joint, row["ask"], row["question"])
            p = unpack(src.joint, row["page"], row["source"])
            assert len(q) + len(p) + 2 == row["length"]
            assert len(unpack(src.joint, k["wire"], k["ink"])) == k["length"]
        assert i + 1 == 2048
        path.rename(MEM)
    cost = receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    data = dict(
        bindings=state, prompts=inputs, labels=answers, requests=len(labels), counts=stats, cost=cost
    )
    write(BOOK, data)
    print("edition", stats, cost, sha(BOOK), flush=True)


if __name__ == "__main__":
    main()
