"""Render the full software comparison and close the three output streams."""

from collections import Counter
import time
from zipfile import ZipFile, ZIP_STORED
import sys
from equisymbol.following_ink import write as ordinary
from equisymbol.local_glyphs import message, pen
from equisymbol.paired_stream import PairedStrip
from . import study as s, course, fit, pictures
from .study import c, fi

KINDS = ("frozen", *fit.KINDS)
BATCH = 24
FILES = "returns.zip"
DATA = "returns.jsonl.gz"


def prepare(ink, reader, blob):
    if not blob:
        return None, None, ("absent", "absent")
    pair = PairedStrip.loads(blob)
    raw = ink.english(pair.reading)
    if len(raw) > 240 or not any(v not in (32, 127) for v in raw):
        return None, None, ("width_or_ink", "width_or_ink")
    base = reader.encode(raw)
    try:
        msg = message.Message.read(ink, reader, pair)
    except ValueError:
        return base, None, ("accepted", "refused")
    return base, msg, ("accepted", "accepted")


def address(reply, store):
    temporary = isinstance(reply, pen.Answer)
    lengths = reply.lengths if temporary else [1] * len(reply.actions)
    if temporary:
        assert reply.actions == reply.proposed
    assert bool(reply.packet) == bool(reply.actions) and len(lengths) == len(
        reply.actions
    )
    return dict(
        packet=store(c.digest(reply.packet), reply.packet) if reply.packet else None,
        stop=reply.stop,
        lengths=lengths,
        actions=reply.actions,
    )


def produce(group, records, entries, ink, base, tables, out, store, stats):
    for name in KINDS:
        slot = 0 if name == "frozen" else 1
        subset = [i for i, v in enumerate(entries) if v[slot] is not None]
        select = sorted(
            subset,
            key=lambda i: len(
                entries[i][0].keys if slot == 0 else entries[i][1].run.keys
            ),
        )
        result = {}
        started = time.perf_counter()
        for i in range(0, len(select), BATCH):
            ids = select[i : i + BATCH]
            batch = [entries[z][slot] for z in ids]
            replies = (
                ordinary.write(base, ink, batch)
                if not slot
                else pen.write(base, tables[name], ink, batch)
            )
            for idx, repl in zip(ids, replies, strict=True):
                result[idx] = address(repl, store)
        totals = Counter()
        for i, row in enumerate(records):
            value = result.get(i)
            reason = entries[i][2][slot]
            assert (value is not None) == (reason == "accepted")
            if value is None:
                value = dict(packet=None, stop=reason, lengths=[], actions=[])
            point = dict(
                id=row["id"],
                family=row["family"],
                group=group,
                system=name,
                source=row["links"][group],
                **value,
            )
            out.append(point)
            totals[value["stop"]] += 1
            totals["nonempty"] += int(bool(value["packet"]))
            totals["decisions"] += len(value["actions"]) + int(value["stop"] == "eos")
        stats[group][name] = dict(
            cases=len(records),
            calls=len(select),
            seconds=time.perf_counter() - started,
            counts=totals,
        )
        print(group, name, stats[group][name], flush=True)


def restore(trial, device="cuda"):
    base, parent = fit.inherit(trial["parent"], device=device)
    assert trial["weights"] == parent["files"]["writer.safetensors"]
    tables = {k: fit.restore(base, k, s.file(trial, fit.asset(k))) for k in fit.KINDS}
    assert all(
        fit.signature(x) == trial["results"][k]["terminal"] for k, x in tables.items()
    )
    return base, tables


def main(fit_pin, photos):
    trial = s.read("fit", fit_pin)
    image = s.read("pictures", photos)
    assert trial["course"] == image["course"]
    t, b = s.begin(
        "outputs",
        *fit.bindings(trial["parent"]),
        s.R / "pictures.py",
        s.R / "emit.py",
        s.path("fit"),
        s.path("pictures"),
        gpu=True,
        limit=14,
    )
    ink, en = course.pipeline()
    rows = list(s.rows(image, pictures.DATA))
    assert len(rows) == 512
    board = fi.earlier.energy.energy()
    base, tables = restore(trial)
    out = []
    done = set()
    stats = {}

    def render(fp):
        with ZipFile(fp, "w", compression=ZIP_STORED) as target, ZipFile(
            s.file(image, pictures.FILES)
        ) as archive:
            store = pictures.put(target, done)
            for group in pictures.GROUPS:
                stats[group] = {}
                records = [v for v in rows if group in v["links"]]
                entries = []
                for r in records:
                    key = r["links"][group]
                    blob = pictures.get(archive, key) if key else None
                    entries.append(prepare(ink, en, blob))
                assert group == "print" or all(x[1] is not None for x in entries)
                produce(group, records, entries, ink, base, tables, out, store, stats)

    files = {FILES: c.install(s.W / FILES, render), DATA: c.rows(s.W / DATA, out)}
    assert len(out) == (3 * 512 + 128) * 3
    s.finish(
        "outputs",
        t,
        b,
        board=board,
        fit=fit_pin,
        pictures=photos,
        files=files,
        statistics=stats,
        addresses=len(out),
        unique_packets=len(done),
        batch=BATCH,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
