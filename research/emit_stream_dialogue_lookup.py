"""Generate a single literal search key per question, with two independent networks."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import time

import torch

from radial.stream_consult import look, visual
from radial.stream_dialogue_binding import display
from radial.stream_edition import entry, portfolio, bind_page
from radial.stream_exchange import loads
from radial.stream_illustrated_writer import Illustrator
from radial.stream_unified import Model
from research import stream_dialogue_inputs as sheets
from research import train_stream_dialogue_writer as fit
from research.stream_dialogue_data import LOCAL, OUT
from research.stream_dialogue_panel import sha, h, write, read
from research.stream_exam_kit import save_rows, load_rows
from research.stream_foreign_features import resources, gpu

ARTICLE = "44def7ae7ff5486ed4427fd548ddc020a5739814d2784cb49ebe2369e71aa0c7"
METHOD = "5bcd552059043bcde155a8e7c899af48f3802a54f3e6a600c8c9619cfe63bdec"
BASE = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"
CHOICE = "a4822c8f270e44cafa6f514e857f2e55f4c19e31e44ae0319aaca3f7395167b9"
ONE = OUT.parent / "assistant/model.json"
OLD = OUT.parent / "illustrated/choice.json"
INFO = OUT / "consultations.json"
FOLDER = LOCAL / "consultations"
SOURCES = ("common", "compact")
PINS = [str(f) for f in (OUT / "measurement.md", ONE, OLD, sheets.SOURCE)]
PINS += [
    "radial/stream_" + x + ".py"
    for x in (
        "consult",
        "partner",
        "open_model",
        "unified",
        "illustrated_writer",
        "local_words",
        "edition",
        "foreign_words",
        "tape",
        "dialogue_binding",
        "shelf",
        "exchange",
        "output",
        "mixed_writer",
    )
]
PINS += ["research/emit_stream_dialogue_lookup.py", "research/stream_dialogue_inputs.py"]


def bindings():
    if not __debug__ or tuple(map(sha, PINS[:4])) != (METHOD, BASE, CHOICE, ARTICLE):
        raise ValueError("Changed comparison, language model or articles")
    return {k: sha(k) for k in PINS}


def models(pins):
    assert set(pins) == set(fit.VARIANTS)
    for arm, pin in pins.items():
        info, path = fit.files(arm)
        if not pin or sha(info) != pin:
            raise ValueError("External fit pin required")
        r = read(info)
        settings = fit.validated(r["preflight"])
        assert r["mode"] == arm and r["bindings"] == fit.bindings() and sha(path) == r["weights"]
        assert r["plan"] == settings["plan"]


def originals(pin):
    if not pin or sha(INFO) != pin:
        raise ValueError("Unsealed selections")
    d = read(INFO)
    models(d["fits"])
    if d["bindings"] != bindings() or any(sha(FOLDER / n) != k for n, k in d["files"].items()):
        raise ValueError("Changed inference")
    _, questions, records = sheets.projections(ARTICLE)
    visits = list(load_rows(FOLDER / "visits.jsonl.gz", d["files"]["visits.jsonl.gz"]))
    extra = list(load_rows(FOLDER / "pages.jsonl.gz", d["files"]["pages.jsonl.gz"]))
    roster = records + extra
    assert len(visits) == len(questions) == d["n"]
    for i, (v, q) in enumerate(zip(visits, questions, strict=True)):
        assert i == v["example"] and q["sha"] == v["question"]
        for role in SOURCES:
            hand = v[role]
            j = hand["projection"]
            if j is None:
                assert role == "common" and hand["record"] is None and hand["fallback"]
            else:
                r = roster[j]
                assert i == r["example"] and r["record"] == hand["record"] and r["question"] == q["sha"]
                assert j == 3 * i or j >= len(records)
    return d, questions, roster, visits


def restore(joint, folder, item):
    raw = (folder / item).read_bytes()
    if h(raw) != item:
        raise ValueError("Packet hash changed")
    return joint.read(loads(raw, joint)).cells


def extra_page(agent, folder, template, page, ask, plain):
    """Compile the actual returned record, even if it is empty or unillustrated."""
    native = agent.joint
    if plain:
        line = entry(page, ())
        original = line.render(native.alphabet.spelling, None)
    else:
        original = display(native, agent.model.shelf, page).surface
    packet, shown = sheets.round_trip(native, original)
    address = h(packet)
    if not (folder / address).exists():
        (folder / address).write_bytes(packet)
    if plain:
        b = bind_page(native.alphabet.encode, ask.project(), line)
        assert not b.objects and shown.project() == "".join(line.pieces)
        data = dict(bank=[], native=b.prompt)
    else:
        data = sheets.describe(native, agent.partner.channel, shown, ask)
    return dict(
        example=template["example"],
        question=template["question"],
        packet=template["packet"],
        record=h(page.text()) if page else None,
        article=address,
        layout="plain" if plain else "returned",
        **data,
    )


def end_cost(start):
    used = resources(start)
    assert used["swap"] == 0 and used["allocated"] <= fit.LIMIT and used["cgroup_peak"] <= 20 * 2**30
    return used


def answer(call):
    v = call.result
    return dict(
        prompt=call.request.ids,
        actions=v.actions,
        stop=v.stop,
        text=v.text,
        visual=v.visible.fingerprint,
        valid=v.valid_utf8,
    )


def choose(agent, old, query, role):
    torch.cuda.synchronize()
    mark = time.perf_counter()
    if role == "compact":
        r = old.consult(query)
        v = r.title.result
        hand = dict(
            prompt=r.title.prompt,
            actions=v.actions,
            stop=v.stop,
            text=v.raw,
            key=r.literal,
            visual=v.visual.fingerprint,
            valid=v.valid_utf8,
        )
    else:
        show = visual(agent.model, query, show_slots=False)
        assert show.exact and show.parts == (query.seen.view.text,)
        r = look(agent.partner, show, query, agent.model.shelf)
        hand = dict(**answer(r.call), key=r.head)
    torch.cuda.synchronize()
    hand.update(seconds=time.perf_counter() - mark, record=h(r.page.text()) if r.page else None)
    if r.page is None and role == "common":
        mark = time.perf_counter()
        p = agent.partner
        hand["fallback"] = answer(p.generate(p.make(show.parts), steps=256))
        torch.cuda.synchronize()
        hand["fallback"]["seconds"] = time.perf_counter() - mark
    return hand, r.page


@torch.inference_mode()
def collect(folder, start):
    _, questions, records = sheets.projections(ARTICLE)
    mark = time.perf_counter()
    agent, card = Model.load(ONE, device="cuda", expected=BASE, partner={"device": "cuda"})
    try:
        old = Illustrator.attach(agent, card, CHOICE)
        assert old.arm == "pointer"
        torch.cuda.synchronize()
        loads_in = time.perf_counter() - mark
        seconds = Counter()
        visits = []
        extra = []
        counts = Counter()
        for i, q in enumerate(questions):
            prior = records[3 * i]
            t = time.perf_counter()
            ask = restore(agent.joint, sheets.FOLDER, prior["packet"])
            assert ask.project() == q["question"] and prior["layout"] == "intact"
            query = agent.see(q["question"])
            assert ask.fingerprint == query.seen.folio.fingerprint
            seconds["assemble"] += time.perf_counter() - t
            by_record = {}
            log = dict(example=i, question=q["sha"])
            for role in SOURCES:
                hand, page = choose(agent, old, query, role)
                log[role] = hand
                seconds[role] += hand["seconds"]
                counts[role + "_actions"] += len(hand["actions"])
                if page is None and role == "common":
                    seconds["fallback"] += hand["fallback"]["seconds"]
                    counts["fallback"] += 1
                    hand["projection"] = None
                    continue
                mode = hand["record"]
                plain = role == "compact" and (page is None or not portfolio(page))
                if mode == prior["record"] and not plain:
                    # Identical record and question. Use its physical layout once.
                    assert h(page.text()) == mode
                    hand["projection"] = 3 * i
                    counts[role + "_reused"] += 1
                else:
                    t = time.perf_counter()
                    if (mode, plain) not in by_record:
                        by_record[mode, plain] = len(records) + len(extra)
                        extra.append(extra_page(agent, folder, prior, page, ask, plain))
                    hand["projection"] = by_record[mode, plain]
                    seconds["additional_page_assembly"] += time.perf_counter() - t
                    counts[role + "_additional"] += 1
            visits.append(log)
            if (i + 1) % 32 == 0:
                print("requests", i + 1, "seconds", round(time.perf_counter() - start, 2), flush=True)
        assert len(visits) == 4 * 256
        save_rows(folder / "visits.jsonl.gz", visits)
        save_rows(folder / "pages.jsonl.gz", extra)
        return dict(
            n=len(visits),
            additional_pages=len(extra),
            load=loads_in,
            seconds=dict(seconds),
            calls=dict(counts),
            native=old.arm,
            partner_parameters=agent.partner.model_parameters,
        )
    finally:
        agent.close()


def main(*pins):
    start = time.perf_counter()
    assert not INFO.exists() and not FOLDER.exists()
    weights = dict(zip(fit.VARIANTS, pins, strict=True))
    models(weights)
    p = bindings()
    gpu()
    with TemporaryDirectory(dir=LOCAL) as d:
        path = Path(d)
        report = collect(path, start)
        assert p == bindings()
        report.update(
            fits=weights,
            bindings=p,
            files={f.name: sha(f) for f in sorted(path.iterdir())},
            cost=end_cost(start),
        )
        path.rename(FOLDER)
    write(INFO, report)
    print("sealed", sha(INFO), report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
