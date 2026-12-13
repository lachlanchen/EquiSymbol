"""Interactive stability on the first sixteen families in the original order."""

from __future__ import annotations
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from radial.stream_dialogue_room import Room
from radial.stream_exchange import loads, dumps
from radial.stream_folio import Folio
from research import emit_stream_dialogue as driver
from research import grade_stream_dialogue as grade
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write

PUBLIC = grade.sheets.OUT / "interactive"
STORE = grade.sheets.LOCAL / "interactive"
MODES = ("direct", "small")
BIND = [
    "radial/stream_" + s + ".py"
    for s in ("dialogue_room", "assisted_words", "mixed_writer", "tape", "exchange")
]
BIND += ["research/check_stream_dialogue_single.py", "research/grade_stream_dialogue.py"]


def files(mode):
    if mode not in MODES:
        raise ValueError("Use one direct decoder")
    return PUBLIC / (mode + ".json"), STORE / mode


def open_primary(pin):
    if not pin or sha(grade.RESULT) != pin:
        raise ValueError("Close the primary comparison before stability testing")
    study = read(grade.RESULT)
    if study["bindings"] != grade.signed():
        raise ValueError("Changed scorer")
    questions, roster, visits = driver.opened(study["freeze"])
    summary = read(driver.lookup.INFO)
    return questions, roster, summary["fits"]


def verify(primary, mode, example, room, tape, expected, coded):
    where = 3 * example
    assert primary[where]["layout"] == "intact" and primary[where]["example"] == example
    ink = room.joint.read(tape)
    assert ink.cells.fingerprint == expected
    assert all(coded[i] == g.digest for i, g in enumerate(tape.bank.cells))
    return ink.cells


def exported(joint, body, result):
    raw = dumps(joint.encode(result.visual))
    tape = loads(raw, joint)
    replay = joint.read(tape)
    assert replay.cells.fingerprint == result.visual.fingerprint
    chosen = [grade.picture(body.cells[i]) for i in result.result.addresses]
    # Derive local labels again in order of first appearance, even if
    # a single chosen original appears twice in the answer.
    images = {grade.picture(g): j for j, g in enumerate(body.cells)}
    got = [
        images[grade.picture(tape.bank.cells[k])]
        for _, k in replay.objects
        if grade.picture(tape.bank.cells[k]) in images
    ]
    assert got == list(result.result.addresses)
    assert [grade.picture(body.cells[k]) for k in got] == chosen
    return raw


@torch.inference_mode()
def main(mode, pin):
    started = time.perf_counter()
    target, root = files(mode)
    if target.exists() or root.exists():
        raise FileExistsError(target)
    binds = {k: sha(k) for k in BIND}
    questions, roster, pins = open_primary(pin)
    driver.lookup.gpu()
    now = time.perf_counter()
    room = Room.load(mode, pins[mode], device="cuda", consult=False)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - now
    extra = room.agent.partner.visual_parameters
    assert extra == room.sizes["vision"] and (extra == 0) == (mode == "small")
    answers = []
    STORE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=STORE) as tmp:
        place = Path(tmp)
        try:
            for i, q in enumerate(questions[:64]):
                item = roster[3 * i]
                assert (q["index"], q["language"], q["reverse"]) == (i // 4, (i // 2) % 2, i % 2)
                source = grade.sheets.FOLDER / item["article"]
                request = grade.sheets.FOLDER / item["packet"]
                start = time.perf_counter()
                inputs = loads(source.read_bytes(), room.joint)
                query = loads(request.read_bytes(), room.joint)
                asked = room.agent.see(inputs, query)
                reply = room.answer(asked, limit=256)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                assert tuple(item["direct"]) == reply.prompt
                x = verify(roster, mode, i, room, inputs, asked.seen.folio.fingerprint, item["bank"])
                assert x.fingerprint == reply.article.fingerprint
                assert [g.digest for g in reply.source.cells] == item["bank"]
                assert [grade.picture(g) for g in reply.source.cells] == [
                    grade.picture(g) for g in inputs.bank.cells
                ]
                raw = exported(room.joint, reply.source, reply)
                dest = place / f"{i:03}.eqg"
                dest.write_bytes(raw)
                answers.append(
                    dict(
                        example=i,
                        question=q["sha"],
                        article=item["article"],
                        seconds=seconds,
                        actions=reply.result.actions,
                        stop=reply.result.stop,
                        visual=reply.visual.fingerprint,
                        returned=reply.result.addresses,
                        path=dest.name,
                        sha=sha(dest),
                        steps=len(reply.steps),
                    )
                )
                if (i + 1) % 8 == 0:
                    print(mode, i + 1, round(time.perf_counter() - started, 3), flush=True)
        finally:
            room.agent.close()
        output = save_rows(place / "replies.jsonl.gz", answers)
        assert binds == {k: sha(k) for k in BIND}
        times = [r["seconds"] for r in answers]
        payload = dict(
            primary=pin,
            mode=mode,
            bindings=binds,
            training=pins[mode],
            outputs=output,
            questions=len(answers),
            language_and_adapter=room.sizes,
            pretrained_visual=extra,
            load=load_seconds,
            median=float(np.median(times)),
            p90=float(np.quantile(times, 0.9)),
            first=times[0],
            seconds=sum(times),
            cost=driver.lookup.end_cost(started),
        )
        place.rename(root)
    write(target, payload)
    print("released", mode, sha(target), payload["cost"], flush=True)


def tally(previous, new):
    return dict(
        same=sum(a == b for a, b in zip(previous, new, strict=True)),
        batch=sum(previous),
        single=sum(new),
        gain=sum(b and not a for a, b in zip(previous, new, strict=True)),
        loss=sum(a and not b for a, b in zip(previous, new, strict=True)),
    )


def score(pin, *external):
    t = time.perf_counter()
    cg = grade.sheets.cpu()
    target = PUBLIC / "result.json"
    if target.exists():
        raise FileExistsError(target)
    checked = {}
    questions, roster, weights = open_primary(pin)
    for mode, sealed in zip(MODES, external, strict=True):
        info, d = files(mode)
        if not sealed or sha(info) != sealed:
            raise ValueError("Both single-request arms must be sealed")
        v = read(info)
        assert (
            v["mode"] == mode
            and v["training"] == weights[mode]
            and v["primary"] == pin
            and v["questions"] == 64
        )
        assert v["bindings"] == {x: sha(x) for x in BIND}
        rows = list(load_rows(d / "replies.jsonl.gz", v["outputs"]))
        assert [r["example"] for r in rows] == list(range(64))
        assert all(sha(d / r["path"]) == r["sha"] for r in rows)
        checked[mode] = rows
    key = grade.sources()
    native, other = driver.compare.lexicons()
    results = {}
    pairs = []
    for mode in MODES:
        old = {r["id"]: r for r in grade.rows(mode, "articles") if r["id"] < 192 and r["id"] % 3 == 0}
        labels = {
            r["example"]: r["grade"]
            for r in load_rows(
                grade.PRIVATE / "articles.jsonl.gz", read(grade.RESULT)["ledgers"]["grades"]
            )
            if r["arm"] == mode and r["layout"] == "intact" and r["example"] < 64
        }
        same = []
        before = []
        after = []
        for i, s in enumerate(checked[mode]):
            q = questions[i]
            article = roster[3 * i]
            assert s["question"] == q["sha"] and s["article"] == article["article"]
            tape = loads((grade.sheets.FOLDER / article["article"]).read_bytes(), native)
            reference = old[3 * i]
            b, w = [
                grade.material(mode, r, Folio(tape.bank.cells), native, other) for r in (reference, s)
            ]
            assert (
                s["sha"] == w["packet"]
                and s["visual"] == w["pixels"]
                and s["returned"] == list(w["addresses"])
            )
            assert s["steps"] == len(s["actions"])
            record = dict(
                actions=s["actions"] == reference["actions"],
                output=b["pixels"] == w["pixels"],
                stop=b["stop"] == w["stop"],
                reading=b["projection"] == w["projection"],
                count=len(b["addresses"]) == len(w["addresses"]),
                pictures=b["images"] == w["images"],
            )
            a, z = [grade.score(mode, "intact", q, key[i // 4], ans, None) for ans in (b, w)]
            assert a == labels[i]
            same.append(record)
            before.append(a)
            after.append(z)
            pairs.append(dict(mode=mode, example=i, equal=record, batch=a, single=z))
        results[mode] = dict(
            n=len(same),
            equal={k: sum(e[k] for e in same) for k in same[0]},
            outcomes={
                k: tally([r[k] for r in before], [r[k] for r in after])
                for k in ("main", "pictures", "tone", "language", "grounded", "ended", "valid")
            },
        )
    receipt = save_rows(STORE / "pairs.jsonl.gz", pairs)
    write(
        target,
        dict(
            primary=pin,
            bindings=dict(zip(MODES, external)),
            comparison=results,
            ledger=receipt,
            cpu=grade.sheets.receipt(cg, t),
        ),
    )
    print("done", sha(target), results)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
