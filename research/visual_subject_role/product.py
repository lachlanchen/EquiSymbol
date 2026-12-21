"""Round trips on disclosed, authored questions in four input representations."""

import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from equisymbol import focus_question as cli
from equisymbol.visual_dialogue import atlas_book, reading, ink
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Glyph
from . import study as s
from .study import c

EXAMPLES = "12527c9805ab59ab935a13f15e6b14944ffd78b55cd4deda739215eddd94d88c"
POINTERS = ("group", "point")
MODES = ("text", "tokens", "glyphs", "image")


def cases():
    doc = c.check(s.A / "examples.md", EXAMPLES).read_text()
    for line in doc.splitlines():
        if not line.startswith("|") or line.startswith(("|Key", "|---")):
            continue
        _, key, q, target, order, _ = line.split("|")
        assert len(target) == 1 and order in ("Latest first", "Earliest first")
        yield key, q, target, order == "Latest first"


def drawings(book, title):
    page = book.lookup(title)
    assert page is not None and page.pictures
    index = {}
    for z in page.pictures:
        raw = book.picture(z)
        signature = Glyph.from_image(ink.photo(raw)).digest
        index.setdefault(signature, z["stage"])
    return list(index)


def inspect(book, meta, files, target, reverse):
    assert not meta["model"]["called_general"]
    title = meta["title"]["name"]
    if title is not None:
        assert meta["title"]["source"] == "fixation"
        assert meta["fixation"]["match"]["title"] == title
    if "fixation.eqg" in files:
        assert (
            reading.opaque(files["fixation.eqg"]).cells[0].digest
            == meta["fixation"]["crop"]
        )
    expected = drawings(book, target)
    if reverse:
        expected.reverse()
    shown = []
    stopped = meta["stop"] == "stop"
    if stopped:
        assert title and meta["status"] == "opened"
        page = book.lookup(title)
        assert page is not None
        out = reading.opaque(files["answer.eqg"])
        for glyph, r in zip(out.cells, meta["rows"], strict=True):
            assert glyph == Glyph.from_image(ink.photo(files[r["original"]]))
            for credit in r["credits"]:
                members = [
                    z
                    for z in page.pictures
                    if z["stage"] == credit["stage"] and z["png"] == credit["png"]
                ]
                assert len(members) == 1 and glyph == Glyph.from_image(
                    ink.photo(book.picture(members[0]))
                )
            shown.append(glyph.digest)
    else:
        assert not meta["rows"] and "answer.eqg" not in files
    return dict(
        title=title,
        expected=target,
        reverse=meta["direction"]["reverse"],
        requested=reverse,
        title_exact=title == target,
        drawings=len(shown),
        available=len(expected),
        complete=title == target and shown == expected and stopped,
        order_exact=meta["direction"]["reverse"] == reverse,
        status=meta["status"],
        question=meta["files"]["question.png"],
        answer=meta["files"].get("answer.eqg"),
        location=meta["fixation"]["box"],
    )


def requests(path, q):
    item = path / "tokens.json"
    ids = vocabulary().encode(q)
    assert vocabulary().decode(ids) == q
    item.write_text(json.dumps(dict(vocabulary="native", ids=ids)) + "\n")
    return {
        "text": q,
        "tokens": str(item),
        "glyphs": str(path / "question/glyphs.eqg"),
        "image": str(path / "question.png"),
    }


def check(reader, path, q, target, reverse):
    checks = {}
    for mode in MODES:
        arg = q if mode == "text" else requests(path, q)[mode]
        start = perf_counter()
        response = reader.ask(cli.read_illustrated.file_input("--" + mode, arg))
        meta, files = response.export()
        wall = perf_counter() - start
        status = inspect(reader.book, meta, files, target, reverse)
        if mode == "text":
            response.save(path)
            for f, raw in files.items():
                assert (path / f).read_bytes() == raw
        else:
            parent = checks["text"]
            if status["question"] == parent["question"]:
                assert status == {k: v for k, v in parent.items() if k != "seconds"}
        checks[mode] = status | dict(seconds=wall)
    return checks


def cold(pointer, q, original):
    with TemporaryDirectory(dir=s.W) as d:
        out = Path(d) / "new"
        start = perf_counter()
        child = subprocess.run(
            [
                sys.executable,
                "-m",
                "equisymbol.focus_question",
                "--pointer",
                pointer,
                "--out",
                str(out),
                "--text",
                q,
            ],
            check=True,
            stdout=subprocess.PIPE,
            timeout=120,
        )
        elapsed = perf_counter() - start
        v = json.loads(child.stdout)
        saved = json.loads((out / "reply.json").read_bytes())
        assert v["pointer"] == pointer and v["title"] == saved["title"]
        assert not v["language_model"] and saved["model"]["pointer"] == pointer
        record = json.loads((original / "reply.json").read_bytes())
        assert record["files"] == saved["files"]
        for f, h in record["files"].items():
            assert h == c.sha(out / f) == c.sha(original / f)
        for field in (
            "title",
            "direction",
            "status",
            "stop",
            "rows",
            "fixation",
            "model",
        ):
            assert record[field] == saved[field]
        return elapsed


def stats(items):
    def item(mode):
        views = list(items.values())
        v = [r[mode] for r in views]
        return dict(
            cases=len(v),
            median_s=median(r["seconds"] for r in v),
            title=sum(r["title_exact"] for r in v),
            complete=sum(r["complete"] for r in v),
            order=sum(r["order_exact"] for r in v),
            drawings=sum(r["drawings"] for r in v),
            same_input=sum(
                r["question"] == r0["text"]["question"]
                for r, r0 in zip(v, views, strict=True)
            ),
            same_answer=sum(
                (r["answer"], r["status"])
                == (r0["text"]["answer"], r0["text"]["status"])
                for r, r0 in zip(v, views, strict=True)
            ),
        )

    return {mode: item(mode) for mode in MODES}


def main(pin):
    from equisymbol.focus_release import FITS

    t = s.begin("product")
    check_record, links = s.read("recount", pin)
    assert check_record["verified"]
    b = (
        s.bind(
            s.R / "product.py",
            s.A / "examples.md",
            *[
                s.M / (f + ".py")
                for f in (
                    "illustrated_reading",
                    "atlas_book",
                    "order_paths",
                    "visual_order",
                    "chronology",
                    "visible_subject",
                    "subject_role",
                    "pictured_catalogue",
                )
            ],
            "equisymbol/focus_question.py",
            "equisymbol/focus_release.py",
            "equisymbol/illustrated_release.py",
            "equisymbol/read_illustrated.py",
            "docs/forms.html",
        )
        | links
    )
    for name, key in FITS.items():
        train, files = s.read(name, key)
        b.update(files)
        b[str(s.weight(name))] = train["weights"]
    assert b[str(atlas_book.PUBLIC.relative_to(Path.cwd()))] == atlas_book.PIN
    inputs = list(cases())
    assert len(inputs) == 10
    root = s.W / "demos"
    if root.exists():
        raise FileExistsError(root)
    released = s.A / "examples"
    if released.exists():
        raise FileExistsError(released)
    result = {}
    for pointer in POINTERS:
        results = {}
        cold_times = {}
        begin = perf_counter()
        with cli.opened(pointer) as reader:
            load_s = perf_counter() - begin
            for key, q, target, reverse in inputs:
                path = root / pointer / key
                results[key] = check(reader, path, q, target, reverse)
            for key, q, *_ in inputs[:2]:
                cold_times[key] = cold(pointer, q, root / pointer / key)
            result[pointer] = dict(
                model=reader.about,
                items=results,
                summary=stats(results),
                load_s=load_s,
                cold_s=cold_times,
            )
            print(pointer, result[pointer]["summary"], flush=True)
    import shutil

    shutil.copytree(root, released)
    for f in released.rglob("*"):
        f.chmod(0o755 if f.is_dir() else 0o644)
        if f.is_file():
            assert c.sha(f) == c.sha(root / f.relative_to(released))
    released.chmod(0o755)
    b.update(c.pins(sorted(f for f in released.rglob("*") if f.is_file())))
    s.publish(
        "product",
        t,
        b,
        report=result,
        recount=pin,
        questions=len(inputs),
        eligible=check_record["promote"],
        cli=4,
        sites=len(inputs) * len(MODES) * len(POINTERS),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
