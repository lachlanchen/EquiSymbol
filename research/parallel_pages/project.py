"""Print the complete pages and questions. Keep prompt and image bytes private."""

from collections import Counter
from functools import lru_cache
import os
from tempfile import TemporaryDirectory
import sys
from pathlib import Path

from equisymbol.visual_dialogue import ink, prompt
from research.visual_dialogue import common as c, prepare, responses
from research.question_contrast.project import processor
from research.reading_field import fetch
from . import study as s

METHOD = "4a2715aecf3a60fd9dc1f774ac4e6863e16a58f0acc0247e0bf387600d9456e2"
END = {
    "eng_Latn": "Reply with only the letter of the correct answer.",
    "zho_Hans": "请只写出正确答案的选项字母。",
    "zho_Hant": "請只寫出正確答案的選項字母。",
}
FOLDER = s.W / "inputs"
TURNS = "turns.jsonl.gz"
LIMIT = 16


def request(q, lang, *, reverse=False):
    choices = q["options"][::-1] if reverse else q["options"]
    return "\n".join(
        [
            q["ask"],
            *[
                f"{letter}. {text}"
                for letter, text in zip("ABCD", choices, strict=True)
            ],
            END[lang],
        ]
    )


def display(text, bank, budget):
    printable = prompt.drawable(text)
    if not ink.supported(printable):
        missing = {
            ord(ch)
            for t in ink.CLUSTERS.findall(printable)
            if ink.face_index(t) is None
            for ch in t
        }
        raise ValueError(f"Missing fonts for {sorted(missing)}")
    return bank.plane(ink.snapshot(printable), budget)


def batches(turns):
    calls = []
    for i, t in enumerate(turns):
        for key in s.ROUTES:
            count = len(t["variants"][key]["ids"])
            if not 0 < count <= prompt.MAX_PREFIX:
                raise ValueError("Prompt would need truncation")
            calls.append(responses.Call(i, key, LIMIT, count))
    current = []
    out = []
    for call in sorted(calls, key=lambda q: q.n):
        if len(current) == 8 or (len(current) + 1) * call.n > 4096:
            out.append(tuple(current))
            current = []
        current.append(call)
    if current:
        out.append(tuple(current))
    assert all(out) and sum(map(len, out)) == 4 * len(turns)
    return out


def construct(cases, bank):
    sheets = {
        (item["ordinal"], item["lang"]): display(item["page"], bank, prompt.PAGE)
        for item in cases
    }
    assert len(sheets) == len(cases)
    size = len(cases) // len(s.LANG)
    for i, item in enumerate(cases):
        lang = item["lang"]
        assert i == item["ordinal"] * 3 + s.LANG.index(lang)
        page = sheets[item["ordinal"], lang]
        other = sheets[(item["ordinal"] + 1) % size, lang]
        assert page["rgb"] != other["rgb"]
        for j, q in enumerate(item["items"]):
            straight = request(q, lang)
            changed = request(q, lang, reverse=True)
            first = display(straight, bank, prompt.ASK)
            second = display(changed, bank, prompt.ASK)
            assert first["rgb"] != second["rgb"]
            versions = {}
            for mode in s.ROUTES:
                pictured = mode != "typed"
                parts = prompt.roles(straight, True, pictured)
                planes = [other if mode == "exchange" else page]
                if pictured:
                    planes.append(second if mode == "reverse" else first)
                versions[mode] = bank.turn(parts, planes)
            yield dict(
                id=c.digest(item["rank"] + "/" + lang + "/" + str(q["n"])),
                row=2 * i + j,
                lang=lang,
                task="parallel",
                ordinal=item["ordinal"],
                number=q["n"],
                variants=versions,
            )


def main(pin):
    t = s.begin("data")
    c.check(s.A / "method.md", METHOD)
    selection = s.read("selection", pin)
    assert selection["approved"]
    if FOLDER.exists():
        raise FileExistsError(FOLDER)
    records = list(c.consume(s.ROSTER, selection["private"]))
    assert len(records) == 3 * selection["selected"]
    for case, meta in zip(records, selection["roster"], strict=True):
        assert (
            all(case[k] == v for k, v in meta.items())
            and c.digest(case["page"]) == meta["page_sha"]
        )
        assert "correct_answer_num" not in c.orjson.dumps(case).decode()
    scope = selection["bindings"] | s.bind(
        s.A / "method.md",
        s.path("selection"),
        s.R / "project.py",
        *prepare.CODE,
        fetch.PATH,
        "research/reading_field/fetch.py",
        "research/question_contrast/project.py",
        c.R / "responses.py",
    )
    with TemporaryDirectory(dir=s.W) as tmp:
        target = Path(tmp) / "inputs"
        target.mkdir()
        with (target / "surfaces").open("xb") as file:
            bank = prepare.Store(processor(), file)
            turns = list(construct(records, bank))
        assert len(turns) == len({r["id"] for r in turns}) == len(records) * 2
        seq = batches(turns)
        files = {
            TURNS: c.rows(target / TURNS, turns),
            "surfaces": c.sha(target / "surfaces"),
        }
        c.verify(scope)
        target.rename(FOLDER)
    total = sum(i.n for batch in seq for i in batch)
    s.publish(
        "data",
        t,
        scope,
        selection=pin,
        files=files,
        groups=len(seq),
        schedule=responses.order(seq),
        questions=len(turns),
        cases=len(turns) * 4,
        articles=selection["selected"],
        positions=total,
        max_positions=max(i.n for batch in seq for i in batch),
        lengths=Counter(len(b) for b in seq),
        images=len(bank.catalog),
        surface_bytes=(FOLDER / "surfaces").stat().st_size,
    )


class Cache(prepare.Planes):
    def __init__(self, record):
        self.turns = list(c.consume(FOLDER / TURNS, record["files"][TURNS]))
        self.path = c.check(FOLDER / "surfaces", record["files"]["surfaces"])
        self.seq = batches(self.turns)
        assert responses.order(self.seq) == record["schedule"]
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=12)(self._uncached)


if __name__ == "__main__":
    main(*sys.argv[1:])
