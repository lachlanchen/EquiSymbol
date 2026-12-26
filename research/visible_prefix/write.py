"""From a photographed page to two physical emissions with one interposed read."""

from collections import Counter
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import torch

from . import study as s
from .study import p, c, prev


def store(archive, seen, suffix, raw):
    h = c.digest(raw)
    name = h + suffix
    if name not in seen:
        entry = ZipInfo(name)
        entry.compress_type = ZIP_DEFLATED
        archive.writestr(entry, raw)
        seen.add(name)
    return h


@torch.inference_mode()
def generate(model, z, seen, payload, question, kind, times):
    observed = []

    def observe(batch, t, stroke):
        assert batch == 0 and len(observed) == t
        observed.append(stroke)

    start = prev.tick()
    answer = p.follow(model, payload, question, before_feedback=observe)
    assert answer.words.decisions == tuple(observed)
    meta, files = answer.export()
    dt = prev.tick() - start
    times[kind] += dt
    for name, data in files.items():
        assert meta["files"][name] == store(z, seen, "." + name.split(".")[-1], data)
    return dict(seconds=dt, meta=meta)


def issue(model, z, seen, times, head, mem, lang, short, long):
    results = {}
    for name, text in [("short", short), ("long", long)]:
        ink = p.reading.take(text).glyphs
        start = prev.tick()
        part = head.select(mem, ink)
        dt = prev.tick() - start
        times["select_" + name] += dt
        results[name] = dict(
            text=c.digest(text),
            question=store(z, seen, ".eqg", p.Carrier.make(p.lexicon(), ink).payload),
            status=part.status,
            record=part.search,
            seconds=dt,
            packet=store(z, seen, ".eqg", part.packet.payload)
            if part.packet is not None
            else None,
        )
    entry = dict(language=lang, first=results, second={})
    h = results["short"]["packet"]
    if h is not None:
        # A new reading from the archived bytes. No answers or label predictions enter it.
        data = z.read(h + ".eqg")
        forward = generate(model, z, seen, data, s.Q[lang], "forward", times)
        cells = p.from_bytes(data).ink.cells
        changed = cells != cells[::-1]
        if changed:
            reverse = p.Carrier.make(p.lexicon(), p.Folio(cells[::-1])).payload
            control = generate(model, z, seen, reverse, s.Q[lang], "reverse", times)
        else:
            control = forward
        entry["second"] = dict(forward=forward, reverse=control, shared=not changed)
    return entry


def main():
    t = s.start("write")
    bindings = s.bind("write")
    roster = s.source()
    rows = []
    seen = set()
    gpu = {}
    times = Counter()
    folder = s.W / "writer"
    folder.mkdir(mode=0o700)
    with prev.opened(gpu) as model, ZipFile(folder / "packets.zip", "x") as z:
        started = prev.tick()
        head = p.ColumnHead(model.columns)
        times["load_head"] = prev.tick() - started
        for i, (row, photo) in enumerate(prev.choose.pictures(roster)):
            assert i == row["ordinal"]
            start = prev.tick()
            raw = p.png(photo.convert("RGB"))
            leaf, memory = head.bind(raw)
            times["camera"] += prev.tick() - start
            turns = [
                issue(model, z, seen, times, head, memory, *turn)
                for turn in s.selection(i)
            ]
            rows.append(
                dict(
                    ordinal=i,
                    source=row["png"],
                    submitted=c.digest(raw),
                    camera=leaf.evidence(),
                    turns=turns,
                )
            )
            print("page", i, round(prev.tick() - start, 3), flush=True)
    assert len(rows) == 64 and s.bind("write") == bindings
    outputs = c.rows(folder / "answers.jsonl.gz", rows)
    s.publish(
        t,
        "write",
        gpu=gpu,
        outputs=outputs,
        packets=c.sha(folder / "packets.zip"),
        extra_parameters=head.additional,
        seconds=times,
        unique_files=len(seen),
    )


if __name__ == "__main__":
    main()
