"""Read from actual PDFs through Session.ask. Page selection precedes grading."""

from zipfile import ZipFile, ZipInfo
import sys
import torch

from equisymbol.document_eye import session
from research.document_eye.study import s
from research.document_eye import package
from . import whole, questions, editions as ed, search, write, study as b
from .study import c

PICTURES = "book-ink.zip"
RESULTS = "book-wide.gz"


def addresses(i, table, selected):
    rows = table[(i // 8) * 8 : (i // 8) * 8 + 8]
    assert len(rows) == 8 and len({x["edition"] for x in rows}) == 1
    row = rows[i % 8]
    other = rows[(i + 1) % 8]
    assert row["page"] != other["page"]
    return dict(chosen=selected, specified=row["page"], other=other["page"])


def emit(session, volume, question, page, i, z, selected):
    t = search.now()
    source = volume if selected else volume.page(page - 1)
    answer = session.ask(question, page=source, mode="wide")
    seconds = search.now() - t
    r = answer.record
    a = r["written"]["wide"]
    assert a["budget"] == 2560 and a["question"] == r["evidence"]["question"]["rgb"]
    assert a["view"] == volume.identities[page - 1] == r["evidence"]["source"]["rgb"]
    if selected:
        assert r["volume"]["selected"] == page and r["volume"]["directory"]["restored"]
    core = {}
    for k in write.CORE:
        v = answer.files["wide-" + k]
        assert c.digest(v) == a["files"][k]
        core[k] = a["files"][k]
        z.writestr(ZipInfo(f"{i}/{page}/{k}"), v)
    a["files"] = core
    return dict(page=page, source=a["view"], seconds=seconds, record=a)


def source(pin):
    model = b.read("books", pin)
    record = b.read("questions", model["questions"])
    pictures = b.read("editions", record["editions"])
    assert pictures["pages"] == 5657
    tasks = list(b.rows(record, questions.ASK))
    assert len(tasks) == 72
    cases = [
        dict(edition=k, page=n) for k in ed.ALL for n in pictures["books"][k]["sample"]
    ]
    table = {
        r["index"]: r for r in b.rows(model, whole.LISTS) if r["kind"] == "question"
    }
    assert set(table) == set(range(72))
    return model, tasks, cases, table


def generate(f, app, output, model, tasks, cases, table):
    with ZipFile(f, "w") as z:
        for j, key in enumerate(ed.ALL):
            cache = b.file(model, key + ".eqbook")
            book = app.page(ed.book(key), cache=cache)
            assert (
                book.directory["restored"]
                and book.pin == model["volumes"][key]["ranker"]
                and book.method == "full"
            )
            for i in range(j * 8, j * 8 + 8):
                case = tasks[i]
                hit = table[i]
                assert hit["edition"] == cases[i]["edition"] == case["edition"] == key
                page = hit["rank"]["full"][0]
                assert book.identities[page - 1] == hit["selected"]
                control = addresses(i, cases, page)
                seen = {}
                for target in control.values():
                    if str(target) in seen:
                        continue
                    reply = emit(
                        app, book, case["question"], target, i, z, target == page
                    )
                    assert reply["record"]["question"] == hit["question"]
                    seen[str(target)] = reply
                output.append(
                    dict(
                        index=i,
                        edition=key,
                        ink=case["ink"],
                        logical=control,
                        physical=seen,
                    )
                )
            print(
                key,
                len(output),
                "questions",
                sum(len(v["physical"]) for v in output),
                "calls",
                flush=True,
            )


def main(pin):
    tick, bound = ed.begin(
        "book-write",
        b.R / "desk.py",
        b.R / "whole.py",
        b.R / "questions.py",
        b.R / "write.py",
        b.R / "search.py",
        b.path("books"),
        b.path("questions"),
        b.path("editions"),
        b.S / "library.py",
        b.S / "volume_store.py",
        b.S / "session.py",
        b.S / "companion.py",
        b.S / "alignment.py",
        b.S / "glance.py",
        *package.contract(),
        "equisymbol/language.py",
        "equisymbol/reading_recipes.py",
        "equisymbol/visual_dialogue/surface.py",
        "equisymbol/visual_dialogue/sightline.py",
        "equisymbol/visual_dialogue/reading_field.py",
        gpu=True,
    )
    assert not torch.cuda.is_initialized()
    model, tasks, cases, table = source(pin)
    torch.set_float32_matmul_precision("highest")
    energy = s.energy()
    output = []
    with session.open_reader(writer=True, pin=model["reader"]) as app:
        about = app.about
        ink = c.install(
            b.W / PICTURES,
            lambda f: generate(f, app, output, model, tasks, cases, table),
        )
        measured = s.measure(energy)
    assert len(output) == 72
    files = {PICTURES: ink, RESULTS: c.rows(b.W / RESULTS, output)}
    calls = [p for r in output for p in r["physical"].values()]
    assert 144 <= len(calls) <= 216
    b.publish(
        "book-write",
        tick,
        bound,
        files=files,
        measured=measured,
        writer=about["writer"],
        system=about["eye"],
        books=pin,
        logical=216,
        physical=len(calls),
        timing=search.summary(calls),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
