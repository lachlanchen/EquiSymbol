"""Encode new complete questions as glyph streams without exposing the grading key."""

from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import orjson

from radial.stream_edition import CAPTIONS, portfolio
from radial.stream_reading_room import ReadingRoom
from research import stream_illustrated_inventory as art
from research import stream_dialogue_inputs as transport
from research import stream_excerpt_controls as ctrl
from research.stream_legend import read, sha, write
from research.stream_history_pairs import h
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_foreign_material import language

OUT = art.OUT
LOCAL = art.STORE
PLAN = OUT / "protocol.md"
CENSUS = "f44c03fd1fb70936a83126ad9ea32704ff23e09e6e808af9a54f2e2003cbdac7"
PIN = "cb8e31759ef50ed9b2786d069ace21d6fee16885127a0633e8448e30f6a41cd8"
REPORT = OUT / "panel.json"
FOLDER = LOCAL / "questions"
KEY = FOLDER / "targets.json"
CASES = "questions.jsonl.gz"
FILE = "research/stream_joint_questions.py"
PROMPTS = (
    (
        "Show me how {c} changed. I want to see two pictures in this order, {a} followed by {b}. Write today's character and the pinyin with its tone. Quote the English origin note with its source number.",
        "For a lesson on {c}, can you give the character and its pronunciation in tone-marked pinyin, a {a} example and then a {b} example as pictures? Include an English excerpt on its formation with the number of the source.",
        "I am comparing two samples of {c}. Put the {a} image first and the {b} one second. Please give the modern graph and pinyin with the tone, and quote a numbered English source on the construction.",
        "Can you explain the origin of {c} by quoting the English note with its reference number? Give the character and pinyin including tone, and illustrate it with the {a} and {b} drawings, in that order.",
    ),
    (
        "我想看「{c}」的演变，先给一张{a}，接着给一张{b}。请写出这个字、带声调的拼音，并摘录英文构形资料，标明出处编号。",
        "帮我给{c}做个字源笔记。写上本字和标调拼音，依次配上{a}和{b}的图，再抄一句解释来历的英文原文并标出处序号。",
        "关于{c}的造字方法，能引用英文资料并标注编号吗？麻烦写出汉字和带声调的拼音，分别放一张{a}和一张{b}，顺序别颠倒。",
        "我学的这个字是{c}。要看两件实物字样，第一件是{a}，第二件用{b}。给出现代写法和带调拼音，再附带文献号的英文构字引文。",
    ),
)


def pins():
    assert __debug__ and sha(PLAN) == PIN and sha(art.COUNTS) == CENSUS
    card = read(art.COUNTS)
    assert card["selected"] == "fit" and card["n"] == 128 and card["bindings"] == art.fixed()
    assert sha(art.FOUND) == card["library"]
    return {
        str(f): sha(f)
        for f in (
            art.COUNTS,
            PLAN,
            FILE,
            "research/stream_illustrated_inventory.py",
            "research/stream_dialogue_inputs.py",
            "radial/stream_tape.py",
            "radial/stream_exchange.py",
            "radial/stream_edition.py",
            "radial/stream_reading_room.py",
        )
    }


class Edition(ReadingRoom):
    """A pure change of drawings. Every query addresses the entire original text index."""

    def __init__(self, original):
        expected = read(art.COUNTS)
        assert sha(art.COUNTS) == CENSUS and sha(art.FOUND) == expected["library"]
        assert original.identity == read(art.PUBLIC / "fit.json")["index"]
        assert sha(art.PRINT / "dev.bits") == read(art.INVENTORY)["files"]["dev.bits"]
        super().__init__([original], {"dev": art.PRINT / "dev.bits"}, read(art.FOUND), CENSUS)

    def revised(self, page):
        if page is None:
            return None
        new = self.extra.get(page.head)
        if not new:
            return page
        changed = replace(page, pictures=tuple(new))
        if portfolio(changed) != changed.pictures:
            raise ValueError("invalid historical drawing")
        return changed

    def lookup(self, head, field="entry"):
        return self.revised(self.sources[0].lookup(head, field))


def periods(head, items):
    return sorted(
        range(len(items)), key=lambda j: h("joint-read/849211/" + head + "/" + items[j]["stage"])
    )[:2]


def questions(i, head, items, order):
    for z in range(2):
        f = (i + z) % 4
        for rev in range(2):
            a, b = (CAPTIONS[items[j]["stage"]][z] for j in (order[::-1] if rev else order))
            q = PROMPTS[z][f].format(c=head, a=a, b=b)
            yield dict(
                question=q,
                sha=h(q),
                example=i * 4 + 2 * z + rev,
                index=i,
                language=z,
                form=f,
                reverse=rev,
            )


def source_only(pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Use the sealed question release")
    report = read(REPORT)
    assert pins() == report["pins"]
    rows = list(load_rows(FOLDER / CASES, report["questions"]))
    assert len(rows) == report["n"] == 512
    assert all(
        r["example"] == i
        and r["sha"] == h(r["question"])
        and h((FOLDER / r["packet"]).read_bytes()) == r["packet"]
        for i, r in enumerate(rows)
    )
    return rows


def main(pin, registered):
    start = perf_counter()
    cg = cpu()
    assert pin == CENSUS and registered == PIN and not FOLDER.exists() and not REPORT.exists()
    b = pins()
    assert sha(art.ADMITTED) == read(art.COUNTS)["admitted"]
    selected = read(art.ADMITTED)
    assert len(selected) == 128 and len({x["family"] for x in selected}) == 128
    _, native = language()
    _, old, _ = art.panel.protect.excluded()
    old.update(q["sha"] for q in art.panel.inputs(art.training.PANEL))
    old.update(q["sha"] for q in art.previous.sources(ctrl.PANEL)[1])
    old.update(q["sha"] for q in ctrl.inputs(art.LOCK[ctrl.REPORT])[1])
    with art.panel.PRIOR.open("rb") as fp:
        old.update(h(q["question"]) for q in map(orjson.loads, fp))
    names = set()
    metrics = []
    targets = []
    public = []
    with art.reader() as original, TemporaryDirectory(dir=LOCAL) as folder:
        root = Path(folder)
        lib = Edition(original)
        for i, s in enumerate(selected):
            p = lib.lookup(s["head"])
            images = portfolio(p)
            tone, origin, _ = art.panel.edition.references(p)
            assert p.head == s["head"] and p.group == s["family"] and h(p.text()) == s["record"]
            assert len(images) >= 2 and tone and origin
            cells = art.panel.views(lib, images)
            assert [v.digest for v in cells] == s["images"]
            assert list(map(art.panel.plane, cells)) == s["planes"]
            order = periods(p.head, images)
            t = dict(**s, index=i, pronunciation=tone.text, statement=origin.quote(), order=order)
            targets.append(t)
            for row in questions(i, p.head, images, order):
                assert (
                    row["sha"] not in old and row["sha"] not in names and row["example"] == len(metrics)
                )
                names.add(row["sha"])
                raw = native.alphabet.spelling.render(row["question"].encode("utf8"))
                packet, checked = transport.round_trip(native, raw)
                assert checked.project() == row["question"]
                (root / h(packet)).write_bytes(packet)
                item = dict(**row, packet=h(packet), fingerprint=raw.fingerprint)
                metrics.append(item)
                public.append({k: v for k, v in item.items() if k != "question"})
        assert len(names) == 512
        write(root / KEY.name, targets)
        questions_id = save_rows(root / CASES, metrics)
        assert pins() == b
        root.rename(FOLDER)
    write(
        REPORT,
        dict(
            pins=b,
            n=len(public),
            families=len(targets),
            n_drawings=sum(len(x["images"]) for x in targets),
            screened=len(old),
            questions=questions_id,
            key=sha(KEY),
            roster=public,
            cost=receipt(cg, start),
        ),
    )
    print("questions", sha(REPORT), len(names), len(old), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
