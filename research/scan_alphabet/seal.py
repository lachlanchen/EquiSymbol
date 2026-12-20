"""Re-read photographed pixels and anonymous answer packets before opening the key."""

from __future__ import annotations

from collections import Counter
import sys
from zipfile import ZipFile
import math

from radial.stream_routing import orient
from . import capture as p

d, s, c = p.d, p.s, p.c
SEAL = d.E / "freeze.json"


def serial(obj):
    return c.orjson.dumps(obj, option=c.orjson.OPT_SORT_KEYS)


def reconstruct(image, view, arm):
    page = orient(image, view["turns"])

    def cell(record):
        if record is None:
            return None
        box = tuple(record["box"])
        left, top, right, bottom = box
        if not (0 <= left < right <= page.width and 0 <= top < bottom <= page.height):
            raise ValueError("Rectangle outside the page")
        g = s.Glyph.from_image(page.crop(box), box=box)
        if g.digest != record["digest"]:
            raise ValueError("Changed pixels in a crop")
        return g

    items = tuple(
        s.Item(
            cell(r["original"]),
            cell(r["strip"]),
            s.Folio(tuple(cell(g) for g in r["letters"])),
            r["reading"],
        )
        for r in view["items"]
    )
    reader = arm in ("compact", "spelling")
    leaf = s.Leaf(page, view["turns"], items, view["status"], reader)
    if (
        serial(view) != serial(leaf.evidence())
        or any(it.reading is not None for it in items)
        and not reader
    ):
        raise ValueError("Different camera observation")
    return leaf


def receive(z, seen, h):
    data = z.read(h + ".eqg")
    if c.digest(data) != h:
        raise ValueError("Changed packet")
    decoded = s.Carrier.receive(s.lexicon(), data)
    if decoded.corrections:
        raise ValueError("Damaged packet")
    seen.add(h)
    return decoded


def restore(z, seen, arm, table, rec, mixed):
    if arm == "compact" and rec == dict(stop="unresolved"):
        return dict(stop=False, parts=[], status="unresolved")
    result = rec["record"]
    if mixed:
        ans = p.traces.replay(z, seen, rec, table)
        if any(i is None for i in ans.packet.ink.cells):
            raise ValueError("Empty cell")
        parts = ans.parts
        answer = ans.packet
        stop = ans.stop in ("stop", "close")
        status = ans.stop
    else:
        answer = receive(z, seen, rec["packet"])
        if arm == "compact":
            ids = [j - 1 for j in (table.receive(g) for g in answer.ink.cells)]
            info = result["search"]
            if not (
                rec["stop"] == "complete"
                and result["scheme"] == "mass"
                and info["resolved"]
                and info["ids"] == result["indices"] == ids
                and len(ids) == result["count"]
                and result["image"] == answer.ink.fingerprint
                and math.isclose(result["answer_mass"], info["mass"], abs_tol=1e-14)
            ):
                raise ValueError(
                    "The submitted answer differs from the complete search"
                )
            stop = True
            status = rec["stop"]
        else:
            pen = s.library.Pen(table)
            for scores in result["logits"]:
                pen.write(scores)
            rebuilt = pen.finish()
            if rebuilt.packet.payload != answer.payload or serial(
                rebuilt.record()
            ) != serial(result):
                raise ValueError("Changed decision, feedback or visible answer")
            status = rebuilt.stop
            stop = status == "stop"
        parts = [dict(mark=g.digest, cells=1) for g in answer.ink.cells]
    marks = []
    words = []
    sequence = []
    n = 0
    for part in parts:
        if "mark" in part:
            mark = answer.ink.cells[n]
            where = table.receive(mark)
            if part["cells"] != 1 or mark.digest != part["mark"] or where < 1:
                raise ValueError("Changed original")
            marks.append(mark.digest)
            sequence.append("drawing")
        else:
            words.append(part["text"])
            sequence.append("text")
        n += part["cells"]
    if n != len(answer.ink):
        raise ValueError("Unclaimed ink")
    return dict(
        stop=stop,
        packet=rec["packet"],
        marks=marks,
        words=words,
        sequence=sequence,
        status=status,
    )


def check_page(z, seen, image, arm, r, row, tiles):
    i = r["ordinal"]
    assert row["source"] == r["png"] and row["ordinal"] == i
    qs = p.questions(tiles, i, arm)
    assert row["prompts"] == [h for h, q in qs] == r["questions"][: len(qs)]
    assert row["questions"] == [q.fingerprint for h, q in qs]
    leaf = reconstruct(image, row["camera"], arm)
    if leaf.status != "ready":
        assert row["board"] is None and row["outputs"] == [None] * len(qs)
        return [dict(stop=False, status=leaf.status) for j in qs]
    board = leaf.arrange("horizontal" if arm == "compact" else arm)
    digest = None if arm == "compact" else s.ink.visual_hash(board.render()[0])
    if digest != row["board"]:
        raise ValueError("Mismatched visible view")
    outputs = []
    for j, ((h, q), rec) in enumerate(zip(qs, row["outputs"], strict=True)):
        if arm != "compact" and s.ink.visual_hash(s.ink.snapshot(q)) != rec["question"]:
            raise ValueError("Mismatched prompt")
        outputs.append(restore(z, seen, arm, board.table, rec, j >= 6))
    return outputs


def check(pins, claims):
    source = p.source_data(pins)
    tiles = p.palette()
    runs = {}
    ledger = {}
    original = None
    for arm, pin in zip(p.ACTIONS, claims, strict=True):
        info = c.read(p.output(arm), pin)
        assert info["arm"] == arm and info["bindings"] == {**pins, **p.implementation()}
        home = p.folder(arm)
        c.verify({home / f: h for f, h in info["files"].items()})
        answers = []
        seen = set()
        times = Counter()
        flags = Counter()
        states = Counter()
        cameras = []
        with ZipFile(home / p.PACKETS) as z:
            rows = c.consume(home / p.RECORDS, info["files"][p.RECORDS])
            for r, row in zip(source["cases"], rows, strict=True):
                image = s.ink.photo(d.plates.available(r).read_bytes())
                turns = check_page(z, seen, image, arm, r, row, tiles)
                flags.update(out["status"] for out in turns)
                answers.append(
                    dict(
                        source=r["png"],
                        turns=turns,
                        camera=row["camera"],
                        time=row["time"],
                    )
                )
                times.update(row["time"])
                obs = row["camera"]
                states[obs["status"]] += 1
                cameras.append(
                    c.digest(
                        serial(
                            dict(
                                obs,
                                items=[dict(it, reading=None) for it in obs["items"]],
                            )
                        )
                    )
                )
            assert len(seen) == info["packets"] == len(z.namelist())
            assert {h + ".eqg" for h in seen} == set(z.namelist())
        if original is None:
            original = cameras
        if cameras != original:
            raise ValueError("Different optical input or geometry")
        assert info["pages"] == len(answers) == 64 and info["requests"] == sum(
            flags.values()
        )
        assert dict(times) == info["seconds"] and dict(states) == info["statuses"]
        runs[arm] = answers
        ledger[arm] = dict(
            release=pin, statuses=dict(flags), observations=c.digest(serial(answers))
        )
    return runs, ledger


def seal(*args):
    start = c.start()
    pins = p.pins(*args[:5])
    claims = args[5:]
    _, audit = check(pins, claims)
    record = dict(bindings=pins, releases=claims, audit=audit, cost=c.cost(start))
    print("seal", c.save(SEAL, record), record["cost"], flush=True)


def authorize(pin):
    record = c.read(SEAL, pin)
    runs, audit = check(record["bindings"], record["releases"])
    if record["audit"] != audit:
        raise ValueError("Changed frozen observations")
    return runs, record


if __name__ == "__main__":
    seal(*sys.argv[1:])
