"""Reproduce the earlier 192 and leave them out. Keep original publisher indices."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from equisymbol.visual_dialogue import answer_extent as ex, surface, ink
from research.novel_pages import reserve as old
from research.answer_extent.project import Pages
from research.printed_language.project import schedule
from research.question_contrast.project import processor
from research.twin_print import draw, pairs
from research.visual_dialogue import prepare, responses
from research.reading_field import fetch
from . import study as s
from .study import c, prior as n


def examination(gate, meta):
    rows = old.get()
    fields, blocked, receipt = old.screen(rows)
    all_cases, answers, counts = old.choose(rows, fields, blocked, gate, cap=375)
    previous = list(c.consume(n.QUESTIONS, meta["files"]["questions"]))
    assert len(previous) == meta["panels"] == 192 and previous == all_cases[:192]
    assert len(answers) == len(all_cases)
    cases = all_cases[192:]
    ref = answers[192:]
    assert not {x["id"] for x in cases} & {x["id"] for x in previous}
    return (
        cases,
        ref,
        dict(
            earlier=len(previous),
            later=len(cases),
            screen=receipt,
            counts=counts,
            books=Counter(x["edition"] for x in cases),
        ),
    )


def ordered(rows):
    ordered = []
    for i, b in enumerate(rows):
        for j, p in enumerate(b["paragraphs"]):
            for k, q in enumerate(p["qas"]):
                order = c.digest(f"passage-28/{i}/{j}/{k}")
                ordered.append((order, i, j, k))
    for h, i, j, k in sorted(ordered):
        p = rows[i]["paragraphs"][j]
        yield h, (i, j, k), p["context"], p["qas"][k]


def prepare_pair(bank, page, request, labels):
    images = []
    for layout in draw.LAYOUTS:
        raw = draw.page(page, request, layout)
        shown = ex.sheet(raw)
        if shown.width * shown.height > ex.PAGE * 1024:
            raise ValueError("image_limit")
        images.append((layout, ink.visual_hash(raw), shown))
    out = []
    for name, before, im in images:
        plane = bank.plane(im, ex.PAGE)
        assert im.width * im.height == plane["n"] * 1024
        ask = bank.turn([None, ex.WHOLE], [plane])
        if 2 * (len(ask["ids"]) + len(labels) - 1) > 4096:
            raise ValueError("paired_limit")
        out.append(
            dict(
                layout=name, turn=ask, target=labels, source=before, shown=plane["rgb"]
            )
        )
    return out


def teach(bank, gate, exam):
    training = c.read(s.TRAIN, n.OLD["train"])["data"]
    blocked = {v for x in exam for v in pairs.wordsplit(old.normal(x["passage"]))}
    forbidden = {old.normal(x["passage"]) for x in exam}
    forbidden.update(old.normal(a["question"]) for x in exam for a in x["prompts"])
    scan = Counter()
    chosen = []
    seen = set()
    encoder = pairs.check_targets(surface.partner())
    for token, index, page, q in ordered(training):
        body = old.normal(page)
        request = q["question"]
        identity = body, old.normal(request)
        if gate.overlaps(page):
            scan["protected"] += 1
            continue
        if not all(identity):
            scan["blank"] += 1
            continue
        if identity in seen:
            scan["duplicate"] += 1
            continue
        seen.add(identity)
        assert not (body in forbidden or identity[1] in forbidden)
        assert not any(z in blocked for z in pairs.wordsplit(body))
        if len(chosen) >= 12000:
            scan["limit"] += 1
            continue
        for a in old.rights(q, page):
            try:
                labels = encoder(a["text"])
            except ValueError:
                continue
            break
        else:
            scan["target"] += 1
            continue
        try:
            examples = prepare_pair(bank, page, request, labels)
        except ValueError as e:
            if str(e) not in (
                "unreadable",
                "unsupported",
                "outside advance",
                "overflow",
                "empty or internal",
                "paired_limit",
                "image_limit",
            ):
                raise
            scan[str(e)] += 1
            continue
        chosen.append(
            dict(
                id=token,
                i=len(chosen),
                indices=index,
                alternative=a["alternative"],
                examples=examples,
            )
        )
        scan["kept"] += 1
        if len(chosen) % 500 == 0:
            print("fit", len(chosen), flush=True)
    return chosen, scan


def turnsets(bank, cases):
    for i, p in enumerate(cases):
        assert p["article"] == 192 + i
        for j, q in enumerate(p["prompts"]):
            for face in draw.LAYOUTS:
                for mode in (
                    ("normal", "no_question", "no_passage") if i < 64 else ("normal",)
                ):
                    sheet = old.printed(p["passage"], q["question"], face, mode)
                    moved = ex.sheet(sheet)
                    x, y = q["hashes"][face][mode]
                    assert x == ink.visual_hash(sheet) and y == ink.visual_hash(moved)
                    v = bank.plane(moved, ex.PAGE)
                    assert v["n"] * 1024 == moved.width * moved.height
                    turn = bank.turn([None, ex.WHOLE], [v])
                    yield dict(
                        id=p["id"],
                        task="qa",
                        index=i,
                        article=p["article"],
                        edition=p["edition"],
                        question=j,
                        layout=face,
                        mode=mode,
                        source=x,
                        shown=y,
                        variants=dict(intact=turn),
                    )


class Lessons(Pages):
    def __init__(self, meta, fit):
        path = s.LESSONS if fit else s.BOOK
        rows = list(c.consume(path, meta["files"][path.name]))
        super().__init__(
            s.SOURCE, meta["files"][s.FRAMES.name], s.FRAMES.name, None if fit else rows
        )
        if fit:
            self.turns = rows
            assert len(rows) == meta["training"]
        else:
            assert len(rows) == meta["requests"]
            assert responses.order(self.seq) == meta["order"]

    def prompts(self, requests):
        return [self.prompt(q) for q in requests]


def main(pin):
    t = s.begin("data")
    previous = n.read("reserve", pin)
    assert not s.SOURCE.exists()
    gate = old.guard()
    cases, ref, replay = examination(gate, previous)
    assert len(cases) >= 96
    print("additional passages", len(cases), flush=True)
    bound = previous["bindings"] | s.bind(
        *prepare.CODE,
        fetch.PATH,
        s.R / "project.py",
        n.path("reserve"),
        s.TRAIN,
        n.TRIAL,
        old.GATE,
        "research/printed_language/project.py",
        "research/question_contrast/project.py",
        "research/answer_extent/project.py",
        "research/reading_field/fetch.py",
    )
    with TemporaryDirectory(dir=s.W) as temp:
        root = Path(temp) / "material"
        root.mkdir()
        with (root / s.FRAMES.name).open("xb") as fp:
            bank = prepare.Store(processor(), fp)
            lessons, scan = teach(bank, gate, cases)
            assert 1024 <= len(lessons) <= 12000
            rows = list(turnsets(bank, cases))
            assert len(rows) == 4 * len(cases) + 512
            assert not {p["shown"] for p in rows} & {
                x["shown"] for row in lessons for x in row["examples"]
            }
        files = {s.FRAMES.name: c.sha(root / s.FRAMES.name)}
        for p, r in ((s.KEYS, ref), (s.LESSONS, lessons), (s.BOOK, rows)):
            files[p.name] = c.rows(root / p.name, r)
        c.verify(bound)
        root.rename(s.SOURCE)
    lengths = [
        len(y["turn"]["ids"]) + len(y["target"]) - 1
        for r in lessons
        for y in r["examples"]
    ]
    s.publish(
        "data",
        t,
        bound,
        prior=pin,
        files=files,
        scan=scan,
        training=len(lessons),
        images=2 * len(lessons),
        largest=max(lengths),
        positions=sum(lengths),
        actions=sum(len(q["target"]) for x in lessons for q in x["examples"]),
        passages=len(cases),
        replay=replay,
        requests=len(rows),
        order=responses.order(schedule(rows)),
        stored_bytes=s.FRAMES.stat().st_size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
