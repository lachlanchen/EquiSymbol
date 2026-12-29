"""Acquire the fixed source files, then project requests and page keys separately."""

from ast import literal_eval
from collections import Counter, defaultdict
import time
from urllib.parse import quote
from pathlib import PurePath
import requests
from research.reading_shelf import fetch
from equisymbol.document_eye import pages, library
from . import study as d
from .study import c

STAGE = "reservation"
QUESTIONS = "https://raw.githubusercontent.com/VectifyAI/MMLongBench-Doc-V2/3aba3c6831a432ee882f763435f9ebe92ab75ed9/data/samples.json"
PDF = "https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/2ff6aa9237fc777b6627dc57a486e9225ac5fb86/documents/"


def get(url, path, known):
    if path.exists():
        return (
            fetch.check(path, known)
            if isinstance(known, list)
            else c.check(path, known)
        )
    for retry in range(6):
        try:
            with requests.get(
                url + ("?download=true" if retry % 2 else ""),
                stream=True,
                headers={"Accept-Encoding": "identity"},
                timeout=(14, 46),
            ) as r:
                r.raise_for_status()

                def save(out):
                    for part in r.iter_content(1024**2):
                        out.write(part)
                        if out.tell() > (
                            known[0] if isinstance(known, list) else 12 << 20
                        ):
                            raise ValueError("Oversized file")

                c.install(path, save)
            return (
                fetch.check(path, known)
                if isinstance(known, list)
                else c.check(path, known)
            )
        except requests.exceptions.RequestException as error:
            if retry == 5:
                raise OSError(type(error).__name__) from None
            time.sleep(1 + retry)


def eligible(row):
    numbers = sorted(
        set(literal_eval(row["evidence_pages"]) if row["evidence_pages"] else [])
    )
    if len(numbers) != 1:
        return ("multi" if numbers else "no_evidence"), None
    t = row["question"].strip()
    if not row["answer"].strip():
        return "empty_answer", None
    if not t:
        return "empty_question", None
    if len(t) > 96:
        return "long", None
    if "<|" in t:
        return "control", None
    try:
        raw = pages.unwrap(t, 96)
        if not any(b for ch in t for b in pages.bitmap(ch)):
            return "blank", None
        im = pages.matte(pages.print_run.proof(raw, width=1024, margin=0, leading=4)[0])
    except ValueError:
        return "unrenderable", None
    a = numbers[0]
    assert isinstance(a, int) and not isinstance(a, bool)
    return "ok", (dict(text=t, ink=pages.identity(im)), a)


def pick(records, limit=64):
    census = Counter()
    pool = defaultdict(list)
    for i, row in enumerate(records):
        code, result = eligible(row)
        census[code] += 1
        if result is not None:
            pool[row["doc_id"]].append((i, *result))
    selections = []
    for doc in sorted(pool, key=lambda k: c.digest("PDF29/" + k))[:limit]:
        seen = set()
        chosen = []
        for i, q, index in sorted(
            pool[doc], key=lambda item: c.digest("Read29/" + str(item[0]))
        ):
            if q["text"] not in seen:
                seen.add(q["text"])
                chosen.append((dict(row=i, **q), index))
            if len(chosen) == 2:
                break
        selections.append((doc, chosen))
    return selections, dict(documents=len(pool), exclusions=dict(census))


def main():
    tick, bindings = d.begin(
        STAGE,
        d.R / "reserve.py",
        "research/reading_shelf/fetch.py",
        d.S / "library.py",
        d.S / "pages.py",
        d.S / "observe.py",
        pages.FONT,
        "equisymbol/visual_dialogue/print_run.py",
    )
    d.P.mkdir(exist_ok=True, mode=0o700)
    assert not d.P.is_symlink() and not d.P.stat().st_mode & 0o077
    spec = c.read(d.A / "publisher.json", d.MANIFEST)
    get(QUESTIONS, d.V2_FILE, d.V2)
    raw = c.read(d.V2_FILE, d.V2)
    assert len(raw) == 1071 and len({r["doc_id"] for r in raw}) == 134
    for r in raw:
        assert (
            c.digest(r["doc_id"]) in spec and PurePath(r["doc_id"]).name == r["doc_id"]
        )
    selected, summary = pick(raw)
    print("screen", summary, "enrolled", len(selected), flush=True)
    asked = []
    keys = []
    sources = Counter()
    failure = []
    for j, (doc, choices) in enumerate(selected):
        name = c.digest(doc)
        path = d.P / (name + ".pdf")
        try:
            sha = get(PDF + quote(doc, safe=""), path, spec[name])
        except OSError:
            failure.append(j)
            continue
        try:
            with library.pdf(path) as pdf:
                count = len(pdf)
        except ValueError:
            count = 0
        questions = []
        for q, a in choices:
            i = q["row"]
            keys.append(dict(group=j, row=i, index=a, valid=1 <= a <= count))
            questions.append(q)
            for tag in set(literal_eval(raw[i]["evidence_sources"])):
                sources[tag] += 1
        asked.append(
            dict(
                group=j,
                name=name,
                sha=sha,
                bytes=path.stat().st_size,
                count=count,
                questions=questions,
            )
        )
        print("received", j + 1, count, sum(a["count"] for a in asked), flush=True)
    if failure:
        raise RuntimeError(f"Incomplete publisher downloads at {failure}")
    assert len({x["row"] for x in keys}) == len(keys)
    out = {
        d.INPUTS: c.rows(d.W / d.INPUTS, asked),
        d.LOCATIONS: c.rows(d.W / d.LOCATIONS, keys),
    }
    assert list(c.consume(d.W / d.INPUTS, out[d.INPUTS])) == asked
    d.publish(
        STAGE,
        tick,
        bindings,
        questions=d.V2,
        source=PDF,
        selection=summary,
        enrolled=len(asked),
        requests=len(keys),
        bytes=sum(r["bytes"] for r in asked),
        unique_sources=len({r["sha"] for r in asked}),
        pages=sum(r["count"] for r in asked),
        invalid=sum(not x["valid"] for x in keys),
        sources=dict(sources),
        failed=sum(not x["count"] for x in asked),
        files=out,
    )


if __name__ == "__main__":
    main()
