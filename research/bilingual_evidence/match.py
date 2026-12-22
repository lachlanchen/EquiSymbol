"""Locate the writer's own anonymous marks. Score verbal competitors on the same regions."""

import re
import sys
from time import perf_counter_ns as now
from zipfile import ZipFile
import cv2
import numpy as np
import torch
from equisymbol.visual_dialogue import (
    glyph_query as g,
    search_ink as search,
    reading,
    visual_competition as ranking,
)
from research.glyph_reentry import study as eye
from research.reading_field import study as gpu
from research.visual_competition import reference as ref, score as rival
from . import write, frame, source, edition, study as s
from .study import c

PATH = s.W / "match"
EYE = "6a9fb032512f0deba0e2cf71bf89cbbdec45065b624c284c4160607ba0307d6a"
CUES = ("optical", "auxiliary", "edit", "spelling")
ARMS = (*eye.ARMS, *CUES, "log_spelling", "recheck", "optical_exchanged")


def bind(pin):
    if pin != EYE:
        raise ValueError("Only the fixed visual matcher")
    doc, _ = eye.read("emit", pin)
    for k in eye.PARTS:
        c.check(eye.weight(k), doc["weights"][k])
    ref.check(ref.ROOT)
    return c.pins(
        [
            s.R / "match.py",
            eye.path("emit"),
            eye.R / "dataset.py",
            eye.R / "study.py",
            *(eye.weight(k) for k in eye.PARTS),
            c.M / "search_ink.py",
            c.M / "word_vision.py",
            c.M / "glyph_query.py",
            c.M / "visual_competition.py",
            "research/visual_competition/reference.py",
            "research/visual_competition/score.py",
            "research/visual_competition/study.py",
            "research/reading_field/study.py",
        ]
    )


def alphabet(text):
    word = ref.normal(text)
    return dict(
        spelling=bool(ref.cases(text)),
        auxiliary=bool(re.fullmatch("[0-9a-z]{1,16}", word)),
    )


def contest(base, rank):
    def draw(mode, prior):
        weights = ranking.integers(base[prior])
        return ranking.first(ranking.masses(weights, rank[mode]))

    chosen = {k: int(np.argmax(v)) for k, v in base.items()}
    for tag in (*CUES, "optical_exchanged"):
        chosen[tag] = draw(tag, "map")
    chosen["log_spelling"] = int(np.argmax(base["map"] + rank["spelling"]))
    chosen["recheck"] = draw("spelling", "combined")
    assert set(chosen) == set(ARMS)
    return chosen


def marks(net, payload):
    q = g.marks(reading.opaque(payload))
    return (None, None) if q is None else (net.embed([q])[0], c.digest(q.tobytes()))


@torch.inference_mode()
def predict(net, reader, img, row, responses, packets):
    i = row["ordinal"]
    j = row["donor"]
    original = responses[i]
    text = original["record"]["text"] or ""
    pic = frame.Prints(img)
    assert list(pic.page.size) == original["view"]
    a = now()
    site = net.inspect(pic.page)
    b = now()
    local, tile = marks(net, packets[i])
    optical = search.affinity(site.codes, local)
    signal = write.field(original)
    location = search.log_map(site.boxes, site.size, *signal)
    single = search.scores(site.confidence, optical, location)
    choice = int(single["combined"].argmax())
    issued = pic.take(site.boxes[choice])
    v = now()
    foreign, other = marks(net, packets[j])
    counterpart = search.affinity(site.codes, foreign)
    base = search.scores(site.confidence, optical, location, counterpart)
    assert all(np.array_equal(z, base[k]) for k, z in single.items())
    begin = now()
    current, aux = rival.auxiliary(net.matcher, net.device, pic.page, site.boxes, text)
    error = float(np.max(np.abs(current - site.codes)))
    if error > 5e-5:
        raise ArithmeticError("Changed physical code")
    after_aux = now()
    spell = reader.sites(pic.page, site.boxes, ref.cases(text))
    after_force = now()
    greedy = reader.greedy(ref.crop(pic.page, site.boxes))
    edit = rival.compare(text, greedy)
    after_ocr = now()
    rank = dict(
        optical=optical,
        optical_exchanged=counterpart,
        auxiliary=aux,
        edit=edit,
        spelling=spell,
    )
    if not all(
        val.shape == (len(site.boxes),) and np.isfinite(val).all()
        for val in rank.values()
    ):
        raise ArithmeticError("Invalid score")
    votes = contest(base, rank)
    arms = {k: dict(choice=r, **pic.take(site.boxes[r])) for k, r in votes.items()}
    assert arms["combined"] == dict(choice=choice, **issued)
    last = now()
    return dict(
        **frame.record(row),
        donor=j,
        view=site.size,
        print=row["print"],
        error=error,
        boxes=site.boxes.tolist(),
        confidence=site.confidence.tolist(),
        input=original["packet"],
        foreign=responses[j]["packet"],
        tile=tile,
        donor_tile=other,
        support=alphabet(text),
        codes=c.digest(site.codes.astype("<f4").tobytes()),
        map=c.digest(bytes.fromhex(original["logits"]["distribution"])),
        location=location.tolist(),
        rank={k: y.tolist() for k, y in rank.items()},
        greedy=greedy,
        arms=arms,
        ns=dict(
            inspect=b - a,
            query=v - b,
            visual=v - a,
            exchange=begin - v,
            auxiliary=after_aux - begin,
            spelling=after_force - after_aux,
            ocr=after_ocr - after_force,
            choices=last - after_ocr,
            all=last - a,
        ),
    )


def parameters(net):
    return sum(x.numel() for x in net.parameters())


def main(writer, visual):
    tick = s.begin("match", True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows, doc, previous = write.release(writer)
    received = write.answers(rows, doc)
    packets = write.packets(rows, doc)
    bound = previous | bind(visual)
    data = edition.original("test.zip")
    info = {}
    with gpu.device(info) as device, ZipFile(data) as photos:
        net = search.Search.load(device=device)
        reader = ref.Reference.load(device)
        counts = {k: parameters(getattr(net, k)) for k in eye.PARTS}
        counts["parseq"] = parameters(reader.net)
        assert counts["parseq"] == 23832671

        def act(i, z, seen):
            return predict(
                net, reader, source.photo(photos, rows[i]), rows[i], received, packets
            )

        out = frame.chunks(PATH, rows, bound, act)
    timing = frame.timing(PATH, rows, out | {"bindings": bound})
    s.publish(
        "match",
        tick,
        bound,
        writer=writer,
        visual=visual,
        parameters=counts,
        reference=dict(
            repository=ref.SOURCE,
            commit=ref.REV,
            weights=ref.SHA,
            files=ref.FILES,
            opencv=cv2.__version__,
            timm="0.9.16",
        ),
        timing=timing,
        gpu=info,
        **out,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
