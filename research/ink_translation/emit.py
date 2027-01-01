"""Close all three writing laws, every eligible case and all glyphs before grading."""

from collections import Counter
import sys
import time
from zipfile import ZipFile, ZipInfo, ZIP_STORED

from safetensors.torch import load_file
import torch

from equisymbol.ink_translation import pen, model, addresses as a
from equisymbol.ink_translation.reading import Input
from . import study as s, read, book, initialize, train, parity
from .study import c

OUTPUT = "replies.jsonl.gz"
GLYPHS = "writing.zip"
BATCH = 48


def prior_labels():
    vocab = c.read(s.teacher("vocab.json"))
    inverse = [""] * initialize.OLD
    for text, i in vocab.items():
        assert not inverse[i]
        inverse[i] = text
    assert inverse[0] == "</s>" and inverse[-1] == "<pad>" and all(inverse)
    return inverse


def words(vocab, sequence):
    return "".join(vocab[k] for k in sequence).replace("▁", " ").strip()


def unpack_control(vocab, x):
    end = x.index(0) if 0 in x else len(x)
    assert all(v == 0 for v in x[end:]) and (end < len(x) or end == a.LIMIT)
    seq = x[:end]
    return pen.Reply(
        tuple(seq), "eos" if end < len(x) else "limit", None, words(vocab, seq)
    )


def fetch(doc, arm, table):
    if arm == "original":
        w = initialize.restore(table, original=True)
    else:
        w = model.Writer(len(table["source"]), len(table["target"]))
        w.load_state_dict(
            load_file(str(s.file(doc, train.state_path(arm)))), strict=True
        )
        assert parity.checksum(w) == doc["terminal"]
    return w.eval().requires_grad_(False)


def batch(queries, table, legacy, device):
    mx = max(map(len, queries))
    assert mx <= a.MAX_RUN
    values = [list(x) + [0] * (mx - len(x)) for x in queries]
    if legacy:
        convert = table["source"]
        values = [[convert[i] for i in z] for z in values]
    return torch.tensor(values, dtype=torch.long, device=device)


def index(rows):
    # One deterministic reply for any given input sequence, irrespective of
    # how the user supplied it. The original images stay keyed by case.
    keys = set()
    mapping = []
    for z in rows:
        for k in read.VIEWS:
            image = z[k]
            if image["status"] == "ready":
                data = tuple(image["runs"])
                assert data
                keys.add(data)
            else:
                assert k == "picture" and not image["runs"]
                data = None
            mapping.append((z["panel"], z["order"], k, image["packet"], data))
    keys = sorted(keys, key=lambda x: (len(x), x))
    position = {item: i for i, item in enumerate(keys)}
    leases = [
        dict(panel=p, order=u, view=v, identity=address, writer=position.get(k))
        for p, u, v, address, k in mapping
    ]
    return keys, leases


def responses(writer, table, glyphs, labels, keys, arm, store, device="cuda"):
    control = arm == "original"
    samples = []
    total = Counter()
    for first in range(0, len(keys), BATCH):
        block = keys[first : first + BATCH]
        source = batch(block, table, control, device)
        if control:
            rows = writer.free(source, lambda v: v, a.LIMIT)
            out = [unpack_control(labels, q) for q in rows.cpu().tolist()]
        else:
            out = pen.write(writer, glyphs, source)
        for x in out:
            assert x.edited == 0
            record = x.record()
            if x.packet:
                assert not control and x.text and record["packet"] == store(x.packet)
            elif not control:
                assert not x.text and not x.actions
            total["glyphs" if not control else "subwords"] += len(x.actions)
            total["nonempty"] += int(bool(x.text.strip()))
            total[x.stop] += 1
            samples.append(record)
        if first % (BATCH * 4) == 0:
            print(arm, first, len(keys), dict(total), flush=True)
    return samples, dict(total)


def packet_sink(archive):
    seen = set()

    def store(raw):
        tag = c.digest(raw)
        if tag not in seen:
            archive.writestr(ZipInfo(tag + ".eqr"), raw)
            seen.add(tag)
        return tag

    return store, seen


def restore_inputs(pin):
    doc = s.read("inputs", pin)
    table = c.read(s.file(s.read("book", doc["book"]), book.FILE))
    rows = list(s.rows(doc, read.PACKETS))
    keys, occupied = index(rows)
    return doc, table, rows, keys, occupied


@torch.no_grad()
def main(first, second):
    t, b = s.begin(
        "outputs",
        s.E / "model.py",
        s.E / "pen.py",
        s.E / "reading.py",
        *(
            s.R / (k + ".py")
            for k in ("emit", "book", "initialize", "train", "parity", "read")
        ),
        c.check(s.path("write"), first),
        c.check(s.path("predict"), second),
        gpu=True,
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    f, z = s.read("write", first), s.read("predict", second)
    assert all(
        f[k] == z[k]
        for k in (
            "initial",
            "parity",
            "course",
            "book",
            "inputs",
            "order",
            "plan",
            "seed",
            "params",
        )
    )
    assert f["terminal"] != z["terminal"] and z["predecessor"] == first
    doc, table, records, keys, occupied = restore_inputs(f["inputs"])
    assert doc["book"] == f["book"]
    ink = Input(table)
    vocabulary = prior_labels()
    with ZipFile(s.file(doc, read.STRIPS)) as archive:
        for row in records:
            for k in read.VIEWS:
                x = row[k]
                if x["packet"] is None:
                    assert k == "picture" and x["status"] == "unread"
                    continue
                raw = archive.read(x["packet"] + ".eqr")
                assert c.digest(raw) == x["packet"]
                view = ink.inspect(raw)
                assert (
                    list(view.marks) == x["marks"]
                    and x["status"] == view.status
                    and x["runs"] == view.runs
                )
    payload = {}
    summary = {}
    count = []
    start = s.earlier.energy.energy()

    def write(fp):
        with ZipFile(fp, "w", compression=ZIP_STORED) as archive:
            save, seen = packet_sink(archive)
            for arm, full in zip(s.SYSTEMS, (f, z, None), strict=True):
                t0 = time.monotonic()
                writer = fetch(full, arm, table).cuda()
                torch.cuda.synchronize()
                t1 = time.monotonic()
                payload[arm], info = responses(
                    writer, table, ink.ink, vocabulary, keys, arm, save
                )
                torch.cuda.synchronize()
                summary[arm] = dict(
                    restore_s=t1 - t0,
                    wall_s=time.monotonic() - t1,
                    params=sum(q.numel() for q in writer.parameters()),
                    **info,
                )
                assert len(payload[arm]) == len(keys)
                del writer
            count.append(len(seen))

    files = {GLYPHS: c.install(s.W / GLYPHS, write)}

    def entries():
        for id_, group in enumerate(keys):
            yield dict(
                index=id_,
                runs=list(group),
                answers={k: payload[k][id_] for k in s.SYSTEMS},
            )

    files[OUTPUT] = c.rows(s.W / OUTPUT, entries())
    files["routes.jsonl.gz"] = c.rows(s.W / "routes.jsonl.gz", occupied)
    print(summary, flush=True)
    s.finish(
        "outputs",
        t,
        b,
        board=start,
        write=first,
        predict=second,
        parity=f["parity"],
        inputs=f["inputs"],
        book=f["book"],
        course=f["course"],
        files=files,
        unique_packets=count[0],
        segments=len(records),
        inputs_with_repeats=len(occupied),
        unique_ready=len(keys),
        failures=sum(x["writer"] is None for x in occupied),
        arms=summary,
        batch=BATCH,
        precision="float32",
        limit=a.LIMIT,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
