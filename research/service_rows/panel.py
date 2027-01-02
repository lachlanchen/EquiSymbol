"""Ask two independent questions per venue with the same two physical views."""

from collections import Counter
from pathlib import Path
import json
import sys

from . import capture, study as s
from .study import c

MODES = ("quick", "answer")
ASK = {
    "en": {
        "phone": "What is the phone number of {}?",
        "address": "What is the full address of {}?",
    },
    "tc": {"phone": "{}的電話號碼是甚麼？", "address": "{}的完整地址是甚麼？"},
}
CODE = [*capture.CODE, s.R / "panel.py", "tests/test_service_questions.py"]


def transcribe(page):
    text = ""
    spans = {}
    for i, row in enumerate(page["rows"]):
        for j, role in enumerate(capture.FIELDS):
            if j:
                text += " "
            elif i:
                text += "\n"
            mark = row[role]["text"]
            a = len(text)
            text += mark
            spans[i, role] = (a, len(text))
            assert text[a:] == mark
    return text, spans


def next_name(pages, k):
    page = pages[k]
    own = transcribe(page)[0]
    for offset in range(1, len(pages)):
        q = pages[(k + offset) % len(pages)]
        if q["lang"] != page["lang"]:
            continue
        first = q["rows"][0]["name"]["text"]
        if first.casefold() not in own.casefold():
            return first, q["index"]
    raise ValueError("No next panel with a new initial venue")


def requests(pages):
    out = []
    for k, page in enumerate(pages):
        assert page["index"] == k
        token = {"file": page["sha"] + ".png"}
        text, spans = transcribe(page)
        lang = page["lang"]

        def ask(i, name, role, donor=None):
            question = ASK[lang][role].format(name)
            for view, source in [("screen", token), ("typed", text)]:
                if donor is not None and view == "typed":
                    continue
                for mode in MODES:
                    out.append(
                        dict(
                            index=len(out),
                            lang=lang,
                            view=view,
                            panel=k,
                            mode=mode,
                            row=i,
                            role=role,
                            donor=donor,
                            expected=spans.get((i, role)),
                            task=dict(page=source, question=question, mode=mode),
                        )
                    )

        for i, v in enumerate(page["rows"]):
            for role in ("phone", "address"):
                ask(i, v["name"]["text"], role)
        name, other = next_name(pages, k)
        ask(None, name, "phone", other)
    return out


def manifest(lang):
    return lang + "-" + s.TASKS


def main(pin):
    t, b, parent = s.begin("panel", "capture", pin, CODE)
    pages = c.read(s.W / s.PAGES, parent["files"][s.PAGES])
    cases = requests(pages)
    assert len(cases) == sum(parent["counts"].values()) * 8 + len(pages) * 2
    files = dict(parent["files"])
    sizes = {}
    for lang, n in parent["counts"].items():
        assert n >= 32
        tasks = [d["task"] for d in cases if d["lang"] == lang]
        assert 0 < len(tasks) <= 500
        body = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in tasks).encode()
        files[manifest(lang)] = c.install(
            s.W / Path(manifest(lang)), lambda f: f.write(body)
        )
        sizes[lang] = len(tasks)
    files[s.PANEL] = c.rows(s.W / s.PANEL, cases)
    questions = Counter(
        (
            d["lang"]
            + "/"
            + d["view"]
            + "/"
            + d["mode"]
            + "/"
            + (d["role"] if d["row"] is not None else "absent")
        )
        for d in cases
    )
    summary = [
        dict(
            panel=p["index"],
            lang=p["lang"],
            n=len(p["rows"]),
            donor=next_name(pages, p["index"])[1],
            length=len(transcribe(p)[0]),
        )
        for p in pages
    ]
    assert len(cases) == sum(sizes.values())
    s.close(
        "panel",
        t,
        b,
        files,
        capture=pin,
        panels=summary,
        jobs=len(cases),
        sizes=sizes,
        counts=questions,
        formats=ASK,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
