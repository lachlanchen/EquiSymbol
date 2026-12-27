"""Generate the replies without looking up any reference answer or gold ordering."""

from dataclasses import asdict
import sys
from time import perf_counter
import json

import torch

from equisymbol import language
from equisymbol.named_forms import Quotes, copy
from equisymbol.visual_dialogue import ink
from radial.stream_folio import png
from research.train_stream_corpus import energy
from . import study as s
from .study import c

OUTPUT = s.W / "emitted"
TRACE = s.W / "replies.jsonl.gz"
FIRST = "efa8afa5468c98451a0b6e93260efe75655699425b8616e4d4ee76a77a23c72a"
HORSE = "请依次展示“馬”的甲骨文和金文原图，再用中文简短说明区别。"


def store(folder, files):
    folder.mkdir(parents=True, exist_ok=False)
    return {
        name: c.install(folder / name, lambda f: f.write(bits))
        for name, bits in files.items()
    }


def emit(table, path, seq):
    if table is None:
        return dict(status="no_page", cells=[], rows=[], files={})
    r, files = copy(table, seq)
    return dict(r, files=store(path, files))


def verify_files(path, record):
    for f, h in record["files"].items():
        c.check(path / f, h)


def answer(model, quotes, row, source_title):
    n = row["index"]
    folder = OUTPUT / str(n)
    data = {
        name: c.check(s.BANK / f"{n}-{name}.png", h).read_bytes()
        for name, h in row["files"].items()
    }
    general = folder / "general"
    if n == 0 and general.exists():
        # Preserve the sole complete reply saved before the preview check failed.
        c.check(general / "reply.json", FIRST)
        general_s = None
    else:
        a = perf_counter()
        original = model.ask(data["normal"], reference=True, limit=64)
        torch.cuda.synchronize()
        general_s = perf_counter() - a
        original.save(general)
    info = c.read(general / "reply.json")
    verify_files(general, info)
    assert info["operation"] == "illustrate"
    assert ink.visual_hash(
        ink.photo((general / "question.png").read_bytes())
    ) == ink.visual_hash(ink.photo(data["normal"]))
    d = info.get("sheet")
    table = None
    if d is not None:
        assert (
            info["status"] == "opened"
            and d["kind"] == "book"
            and d["edition"] == "commons"
        )
        table = s.table(quotes.book, d["title"])
        assert d["title"] == info["title"]["text"]
        assert json.loads(json.dumps(table.records())) == d["entries"]
        assert (general / "reference.png").read_bytes() == png(table.render()[0])
    start = perf_counter()
    p, g = quotes.reader.recognize(ink.photo(data["normal"]))
    if table is not None:
        primary, files = copy(table, p)
    binding_s = perf_counter() - start
    if table is not None:
        primary["files"] = store(folder / "named", files)
    else:
        primary = emit(None, folder / "named", p)
    # Access the supplied heading for controls only after both opened-page replies.
    supplied = s.table(quotes.book, source_title)
    second, _ = quotes.reader.recognize(ink.photo(data["serif"]))
    outputs = dict(
        named=primary,
        greedy=emit(table, folder / "greedy", g),
        supplied=emit(supplied, folder / "supplied", p),
        rotated=emit(supplied.rotated(), folder / "rotated", p),
        serif=emit(supplied, folder / "serif", second),
    )
    no_labels = p.read(*supplied.render(labels=False))
    missing = []
    # Withhold every row, one at a time. Target membership is scored later.
    for i in range(len(supplied.rows)):
        tiny = s.volume.Table(
            supplied.title, supplied.rows[:i] + supplied.rows[i + 1 :]
        )
        st, order, marks = p.read(*tiny.render())
        missing.append(dict(status=st, rows=order, cells=[x.digest for x in marks]))
    return dict(
        index=n,
        sources=row["files"],
        status=info["status"],
        title=(d or {}).get("title"),
        general=c.sha(folder / "general/reply.json"),
        general_s=general_s,
        binding_s=binding_s,
        sequences=dict(primary=asdict(p), greedy=asdict(g), serif=asdict(second)),
        outputs=outputs,
        erased=dict(status=no_labels[0], cells=[x.digest for x in no_labels[2]]),
        removed=missing,
    )


def main(pin):
    t, b = s.begin(
        "answers",
        s.R / "write.py",
        s.path("fit"),
        s.path("reservation"),
        s.path("data"),
        "equisymbol/language.py",
        "equisymbol/named_forms.py",
        "equisymbol/reading_recipes.py",
        "equisymbol/ilm_reader.py",
        s.S / "reading_edition.py",
        s.M / "reader.json",
        s.M / "reader.safetensors",
        "research/train_stream_corpus.py",
        gpu=True,
    )
    fit = s.read("fit", pin)
    d = s.read("data", fit["data"])
    plan = s.read("reservation", d["reservation"])
    if OUTPUT.exists():
        assert set(OUTPUT.iterdir()) == {OUTPUT / "0"}
        assert set((OUTPUT / "0").iterdir()) == {OUTPUT / "0/general"}
        c.check(OUTPUT / "0/general/reply.json", FIRST)
    prompts = [
        (dict(index=x["index"], files=x["files"]), plan["panel"][x["family"]]["head"])
        for x in plan["queries"]
    ]
    a = energy([0])
    start = perf_counter()
    with language.open_model() as model:
        about = model.about
        assert not about["shelf"]
        quotes = Quotes(reader=s.m.Reader.load(s.M, pin=fit["package"]))
        loaded = perf_counter()
        rows = []
        for q, head in prompts:
            rows.append(answer(model, quotes, q, head))
            if len(rows) % 8 == 0:
                print(
                    "read",
                    len(rows),
                    "of",
                    len(prompts),
                    round(perf_counter() - loaded, 1),
                    flush=True,
                )
        sealed = c.rows(TRACE, rows)
        example = quotes.ask(HORSE, model=model)
        example.save(OUTPUT / "horse")
        verify_files(OUTPUT / "horse", example.report)
        shape = example.eqg
        if shape:
            echo = model.ask(
                "Which animal do these drawings depict? Answer with just the English name.",
                page=shape,
                limit=32,
            )
            echo.save(OUTPUT / "echo")
            verify_files(OUTPUT / "echo", echo.report)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    e = energy([0])
    s.publish(
        "answers",
        t,
        b,
        fit=pin,
        version=about["revision"],
        backbone=about["backbone"],
        load_s=loaded - start,
        observations=len(rows),
        saved_general=[i for i, r in enumerate(rows) if r["general_s"] is None],
        rows=sealed,
        horse=c.sha(OUTPUT / "horse/reply.json"),
        echo=c.sha(OUTPUT / "echo/reply.json") if shape else None,
        samples=[a, e],
        joules=s.money(a, e),
        allocated=peak,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
