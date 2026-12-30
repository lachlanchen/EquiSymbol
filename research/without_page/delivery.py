"""Run the two page interfaces, repeat after physical deletion and reload from a clean cwd."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import gc
import json
import os
import subprocess
import sys

from PIL import Image
import torch
from radial.ilm.tokens import lexicon, vocabulary
from equisymbol import across
from equisymbol.document_eye import library
from equisymbol.visible_reply import Carrier
from research.printed_lines import whole
from research.reading_volume import emit, print_pages, study as pw
from . import study as s
from .study import c

RENDER = "e68dfe0526a696f69cb499910baa9cd1b725dcfc0c6606f87fb71bf00bff2427"
EYE = "87ef670375f82f90d4614a44e37aa671ef4261ed1294dd86fc6fed29aa34e3db"
MODULES = (
    "across",
    "volume_card",
    "volume_command",
    "printed_paper",
    "long_paper",
    "paper_packets",
    "paper_reader",
    "paired_capture",
    "continuous_page",
    "document_eye/runtime",
    "document_eye/library",
    "article",
    "turn_reader",
)


def inputs():
    for lang, pin in s.PAIR.items():
        stored = pw.read("pair-" + lang, pin)
        assert stored["camera"] == EYE
        rendered, articles, layouts = emit.open_inputs(RENDER, lang)
        with ZipFile(pw.file(rendered, print_pages.IMAGES)) as archive:
            runs = pw.rows(stored, "pair-" + lang + ".jsonl.gz")
            for idx, run in enumerate(islice(runs, 2)):
                doc = articles[idx]
                pages = list(emit.pages(doc, layouts[idx], archive))
                assert run["key"] == doc["key"]
                prior = [q for q in run["records"] if not q["other"]]
                assert all(
                    q["id"] == a["id"]
                    for q, a in zip(prior, doc["questions"], strict=True)
                )
                yield (
                    f"{lang}-{idx+1}",
                    pages,
                    [a["text"] for a in doc["questions"]],
                    prior,
                )
    for label, (doc, path) in zip(
        ("puro", "representation", "jepa"), whole.original(), strict=True
    ):
        yield label, path.read_bytes(), [doc["prompts"][0]], None


def shorten(data, omitted):
    if isinstance(data, list):
        return data[: omitted - 1] + data[omitted:]
    # Physically discard the PDF page. Confirm every surviving raster before
    # checking the neural result on the reconstructed document.
    with library.pdf(data) as doc:
        n = len(doc)
        assert 1 <= omitted <= n
        doc.del_page(omitted - 1)
        out = BytesIO()
        doc.save(out)
    raw = out.getvalue()
    for i in range(n - 1):
        with library.pdf(data) as old:
            a = library.render(old, i + int(i >= omitted - 1))
        with library.pdf(raw) as new:
            assert len(new) == n - 1
            b = library.render(new, i)
        if a.size != b.size or a.tobytes() != b.tobytes():
            raise ValueError("A retained page differs after deletion")
    return raw


def identity(book, answer, removed=None):
    """Compare locations in the original page coordinates, including physical cuts."""
    if answer is None:
        return None
    a = answer.action
    location = dict(word=a.word, first=a.start, last=a.end)
    if a.page is not None:
        region = book.addresses[answer.field]
        page = region.page
        assert page is not None
        number = page + int(removed is not None and page >= removed)
        within = sum(1 for addr in book.addresses[: answer.field] if addr.page == page)
        location.update(
            page=number,
            panel=within,
            rectangle=region.rectangle,
            cuts=answer.output.boxes,
        )
    raw, read = answer.output.packets()
    return dict(
        where=c.digest(json.dumps(location, sort_keys=True)),
        raw=c.digest(raw.payload),
        proposal=c.digest(read.payload),
    )


def equivalence(old, new):
    a, b = old.full.action, new.full.action
    return (
        old._call.query.visual.strip_labels() == new._call.query.visual.strip_labels()
        and a == b
        and old.effects == new.effects
        and old.answer == new.answer
    )


def matches_prior(saved, output):
    if saved is None:
        return None
    if saved["stop"] != "complete":
        return False
    a = output.full
    raw, read = a.output.packets()
    d = saved["decision"]
    return bool(
        saved["page"] == a.field
        and saved["boxes"] == a.output.boxes
        and saved["source"]["sha"] == c.digest(raw.payload)
        and saved["ink"]["sha"] == c.digest(read.payload)
        and all(d[k] == getattr(a.action, k) for k in ("page", "start", "end", "word"))
    )


def reread(eng, data, run):
    p = run.test_page
    before = run.without(p)
    units = len(data) if isinstance(data, list) else len(run.book.meta["sheets"])
    if units == 1:
        return dict(single=True, match=before is None)
    reduced = shorten(data, p)
    tic = perf_counter()
    try:
        new = eng.sheets(reduced) if isinstance(reduced, list) else eng.open(reduced)
    except ValueError:
        return dict(
            single=False, seconds=perf_counter() - tic, empty=True, match=before is None
        )
    # Use the actual query marks from the first reading. There is no turn state.
    after = new.ask(run._call.query.visual).full
    elapsed = perf_counter() - tic
    a, b = identity(run.book, before), identity(new, after, p)
    drift = (
        None
        if before is None
        else abs(after.action.probability - before.action.probability)
    )
    return dict(
        single=False,
        seconds=elapsed,
        match=a == b,
        where=a is not None and a["where"] == b["where"],
        probability_drift=drift,
        expected=a,
        actual=b,
    )


def standalone(folder, data, question, previous):
    with TemporaryDirectory(dir=folder) as cwd:
        work = Path(cwd).absolute()
        if isinstance(data, list):
            args = []
            for i, image in enumerate(data):
                p = work / f"{i}.png"
                p.write_bytes(image)
                args += ["--page", p.name]
        else:
            (work / "document.pdf").write_bytes(data)
            args = ["--document", "document.pdf"]
        ids = vocabulary().encode(question)
        (work / "question.json").write_text(json.dumps(ids))
        # Keep the process tree inside the single measured cgroup.
        cmd = [
            sys.executable,
            "-P",
            "-m",
            "equisymbol.volume_command",
            *args,
            "--read",
            "question.json",
            "--out",
            "result",
            "--compare",
        ]
        tic = perf_counter()
        env = dict(
            os.environ,
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=str(Path.cwd()),
            PYTHONSAFEPATH="1",
        )
        p = subprocess.run(
            cmd, env=env, cwd=work, capture_output=True, timeout=3300, check=False
        )
        elapsed = perf_counter() - tic
        if p.returncode:
            raise RuntimeError(
                "Isolated invocation failed: "
                + p.stderr.decode("utf8", "replace")[-600:]
            )
        status = json.loads(p.stdout)
        hist = folder / previous
        stored = {x.name: c.sha(x) for x in hist.iterdir()}
        observed = {x.name: c.sha(x) for x in (work / "result").iterdir()}
        return dict(
            same=stored == observed,
            files=len(observed),
            elapsed_s=elapsed,
            parts=status["seconds"],
        )


def verify_packet(env):
    assert env.record["format"] == "volume/1"
    for key, data in env.files.items():
        if key.endswith(".png"):
            with Image.open(BytesIO(data)) as im:
                im.verify()
        elif key.endswith(".eqg"):
            assert not Carrier.receive(lexicon(), data).corrections
    for prefix, key in (("", "full"), ("after-", "after"), ("match-", "match")):
        item = env.record.get(key)
        if item is not None:
            for group in ("answer", "proposal"):
                tape = env.files[prefix + group + ".eqg"]
                assert c.digest(tape) == item[group]["eqg"]
    return {k: c.digest(v) for k, v in sorted(env.files.items())}


def one(reader, label, data, text, book, old, painter, folder, j):
    tic = perf_counter()
    result = book.ask(text)
    first = perf_counter()
    packet = result.pack(compare=True)
    end = perf_counter()
    tag = f"case-{j}"
    packet.save(folder / tag)
    hashes = verify_packet(packet)
    h = packet.record
    record = dict(
        question=c.digest(text),
        units=len(result.effects),
        omitted=result.test_page,
        lost=len(h["unreadable"]),
        empty=len(h["no_readings"]),
        regions=h["regions"],
        marks=h["marks"],
        windows=h["full"]["windows"],
        field=result.full.field,
        answer=identity(book, result.full),
        ink=c.digest(packet.files["answer.eqg"]),
        prior=matches_prior(old, result),
        original_seconds=first - tic,
        export_and_match_seconds=end - first,
        files=hashes,
    )
    ids = vocabulary().encode(text)
    assert vocabulary().decode(ids) == text
    record["native"] = equivalence(result, book.ask(ids))
    record["stream"] = equivalence(result, book.ask(packet.files["question.eqg"]))
    # Test marked question images separately, from the same font as the page
    # trial. The image decoder does not receive the question text.
    artwork = list(painter.draw(text))
    assert len(artwork) == 1
    img = artwork[0][1]
    (folder / f"{tag}-question.png").write_bytes(img)
    info = record["photo"] = dict(image=c.digest(img))
    try:
        photo = book.ask(img)
    except ValueError:
        info["read"] = False
    else:
        shown = photo.pack()
        shown.save(folder / (tag + "-photo"))
        info.update(
            read=True,
            correct_ink=result._call.query.visual == photo._call.query.visual,
            same=identity(book, result.full) == identity(book, photo.full),
            files=verify_packet(shown),
        )
    record["actual_deletion"] = reread(reader, data, result)
    if j == 0:
        record["cli"] = standalone(folder, data, text, tag)
    return record


def trial(reader, label, data, questions, prior, painter, folder):
    folder.mkdir(mode=0o700)
    tic = perf_counter()
    book = reader.open(data) if prior is None else reader.sheets(data)
    elapsed = perf_counter() - tic
    assert len(questions) >= 1
    records = []
    for j, text in enumerate(questions):
        record = one(
            reader,
            label,
            data,
            text,
            book,
            None if prior is None else prior[j]["answers"]["uniform"],
            painter,
            folder,
            j,
        )
        records.append(record)
        print(
            label,
            j,
            record["native"],
            record["stream"],
            record["actual_deletion"]["match"],
            flush=True,
        )
    return dict(
        source=[c.digest(x) for x in data]
        if isinstance(data, list)
        else [c.digest(data)],
        seconds=elapsed,
        kind="pdf" if prior is None else "screens",
        questions=records,
    )


def run(pin):
    t, b = s.begin(
        "delivery",
        s.R / "delivery.py",
        c.check(s.path("result"), pin),
        *emit.dependencies(RENDER, EYE),
        *(Path("equisymbol") / (k + ".py") for k in MODULES),
        pw.R / "print_pages.py",
        "research/printed_lines/whole.py",
        "tools/ilm-volume",
        print_pages.FACE,
        c.check(whole.s.path("questions"), whole.delivery.QUESTION),
        *(c.check(pw.path("pair-" + lang), p) for lang, p in s.PAIR.items()),
    )
    assert s.read("result", pin)["verified"]
    torch.set_num_threads(1)
    tic = perf_counter()
    engine = across.Reader.load()
    load = perf_counter() - tic
    painter = print_pages.Type()
    d, cases = {}, Counter()
    work = s.W / "delivered"
    work.mkdir(mode=0o700, exist_ok=True)
    for label, data, questions, prior in inputs():
        assert label not in d
        path = work / label
        rec = d[label] = trial(engine, label, data, questions, prior, painter, path)
        cases["opened"] += 1
        cases["pdf"] += int(rec["kind"] == "pdf")
        for q in rec["questions"]:
            cases["answers"] += 1
            for key in ("native", "stream"):
                cases[key] += int(q[key])
            cases["deletion"] += int(q["actual_deletion"]["match"])
            cases["photo_read"] += int(q["photo"]["read"])
            cases["photo_ink"] += int(q["photo"].get("correct_ink", False))
            cases["photo_answer"] += int(q["photo"].get("same", False))
            if q["prior"] is not None:
                cases["prior"] += 1
                cases["prior_same"] += int(q["prior"])
            if "cli" in q:
                cases["cli"] += 1
                cases["cli_same"] += int(q["cli"]["same"])
        print(label, dict(cases), flush=True)
        gc.collect()
    assert cases["pdf"] == 3 and cases["opened"] == cases["cli"] == 7
    all_ok = (
        cases["native"] == cases["stream"] == cases["answers"] == cases["deletion"]
        and cases["prior"] == cases["prior_same"]
        and cases["cli"] == cases["cli_same"]
    )
    assert sum(p.stat().st_size for p in s.W.rglob("*") if p.is_file()) < 4 << 30
    name = "delivery.jsonl.gz"
    digest = c.rows(s.W / name, [dict(label=k, **v) for k, v in d.items()])
    s.finish(
        "delivery",
        t,
        b,
        verified=True,
        benchmark=pin,
        lossless=all_ok,
        counts=dict(cases),
        load=load,
        files={name: digest},
        by_document={
            k: dict(
                kind=v["kind"],
                open_s=v["seconds"],
                questions=[
                    {
                        name: q[name]
                        for name in (
                            "regions",
                            "marks",
                            "windows",
                            "lost",
                            "empty",
                            "original_seconds",
                            "export_and_match_seconds",
                            "native",
                            "stream",
                            "prior",
                        )
                    }
                    | dict(
                        fresh=q["actual_deletion"]["match"],
                        photo_read=q["photo"]["read"],
                        photo_equivalent=q["photo"].get("same"),
                        photo_ink=q["photo"].get("correct_ink"),
                        cli=q.get("cli"),
                    )
                    for q in v["questions"]
                ],
            )
            for k, v in d.items()
        },
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
