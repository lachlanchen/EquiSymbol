"""Five comparisons on each report. The writer sees prompts and original renderings only."""

from collections import Counter
from itertools import permutations
from time import perf_counter_ns as tick
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from io import BytesIO

from equisymbol import page_arithmetic as app, reading_switch as sw, visible_pdf as pdf
from equisymbol.day.desk import Desk
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.reading_switch import emit as metric
from . import study as s, data
from .study import c

SCHEDULE = tuple(permutations(s.ARM))


def schedule(i):
    # Five cyclic offsets followed by a new permutation. Balance early calls.
    order = SCHEDULE[(i // 5) % len(SCHEDULE)]
    start = i % 5
    return order[start:] + order[:start]


def assets():
    return [
        s.MODEL,
        s.CALC,
        s.PDF,
        s.ROOT / "emit.py",
        s.ROOT / "data.py",
        "equisymbol/day/desk.py",
        "equisymbol/ink_choice.py",
        "equisymbol/page_auto.py",
        "research/reading_field/fetch.py",
        *metric.assets(),
    ]


def prepare(cases, pin):
    words = lexicon()
    rows = []
    with ZipFile(s.PAGES) as z:
        for case in cases:
            start = tick()
            raw = data.original(z, case["document"])
            assert c.digest(raw) == case["pdf"]
            p = pdf.read(raw)
            image = p.png()
            assert c.digest(image) == case["render"]
            pin(image)
            optical = tick()
            view = app.layer(p)
            ink = None
            if p.marks:
                ink = Carrier.make(words, p.stream())
                pin(ink.payload)
            if view.packet is not None:
                pin(view.packet.payload)
            questions = app.question_packet(case["text"])
            assert sw.spelling(questions) == case["text"]
            pin(questions.payload)
            index = p.digits()
            rows.append(
                dict(
                    ordinal=case["ordinal"],
                    render=case["render"],
                    page=p.details(),
                    layer=view.describe(),
                    ink=sw.card(ink),
                    numbers=index,
                    positions=[
                        [m.line, *m.box, m.start, m.end, m.changed] for m in p.marks
                    ],
                    question=sw.card(questions),
                    eye_ns=optical - start,
                    transport_ns=tick() - optical,
                )
            )
            if len(rows) % 20 == 0:
                print("view", len(rows), flush=True)
    return rows


def unseal(z, blob):
    raw = z.read(blob)
    assert c.digest(raw) == blob
    return raw


def restore(z, record):
    if record is None:
        return None
    return Carrier.receive(lexicon(), unseal(z, record["sha"]))


def main(panel):
    import torch

    start, b = s.begin("answers", s.file("panel"), *assets())
    _, cases = data.dataset(panel)
    assert torch.cuda.device_count() == 1 and sw.LIMIT == 96
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    before = metric.energy()
    keys = set()
    records = []
    totals = Counter()
    with ZipFile(s.LEDGER, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:

        def pin(raw):
            k = c.digest(raw)
            if k not in keys:
                z.writestr(k, raw)
                keys.add(k)
            return k

        views = prepare(cases, pin)
        born = tick()
        desk = Desk.load("8b")
        torch.cuda.synchronize()
        ready = tick()
        print("loaded", round((ready - born) / 1e9, 3), flush=True)
        owner = desk.core.companion
        for i, (view, case) in enumerate(zip(views, cases, strict=True)):
            donor = views[case["donor"]]
            page = Image.open(BytesIO(unseal(z, view["render"]))).convert("RGB")
            question = restore(z, view["question"])
            measured = restore(z, view["layer"]["proposal"])
            displaced = restore(z, donor["layer"]["proposal"])
            choices = {}
            for arm in schedule(i):
                image = page if arm != "glyphs" else None
                proposal = (
                    displaced
                    if arm == "exchanged"
                    else measured
                    if arm in ("both", "glyphs")
                    else None
                )
                begin = tick()
                ans = app.invoke(
                    owner, question, image, proposal, number=arm == "number"
                )
                calculation = app.outcome(
                    ans.text, ans.stop, view["numbers"], number=arm == "number"
                )
                torch.cuda.synchronize()
                wall = tick() - begin
                totals[arm] += wall
                if ans.answer is not None:
                    pin(ans.answer.payload)
                choices[arm] = dict(
                    response=ans.record(),
                    calculation=calculation,
                    layer=sw.card(proposal),
                    image=view["render"] if image else None,
                    wall_ns=wall,
                )
            records.append(
                dict(ordinal=i, view=view, donor=case["donor"], arms=choices)
            )
            print(
                "page",
                i + 1,
                "of",
                len(cases),
                "peak",
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    after = metric.energy()
    assert len(records) == len(cases) and torch.cuda.max_memory_allocated() < 22.6 * (
        1 << 30
    )
    s.end(
        "answers",
        start,
        b,
        panel=panel,
        model=desk.about(),
        files=len(keys),
        rows=len(records),
        calls=sum(len(r["arms"]) for r in records),
        replies=c.rows(s.NATIVE, records),
        streams=c.sha(s.LEDGER),
        restore_ns=ready - born,
        request_ns=totals,
        transport_ns=sum(r["transport_ns"] for r in views),
        eye_ns=sum(r["eye_ns"] for r in views),
        before=before,
        after=after,
        joules=metric.money(before, after),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        board=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
