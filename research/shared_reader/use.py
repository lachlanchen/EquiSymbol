"""One ordinary reader on fresh, individual requests. No reference decisions here."""

from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from zipfile import ZipFile

import torch

from equisymbol import sightline, sightline_model as app
from equisymbol.visual_dialogue import ink, reading
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier

ORDER = ("original", "answer", "shuffle", "ink")


def sha(value):
    return sha256(value).hexdigest()


def decode(value):
    stream = Carrier.receive(lexicon(), value)
    if stream.corrections:
        raise ValueError("Returned packet needed correction")
    return stream.ink


def common(files, meta, source):
    assert meta["files"] == {k: sha(v) for k, v in files.items()}
    assert ink.visual_hash(ink.photo(files["page.png"])) == source
    payload = {k: v for k, v in files.items() if k.startswith("page/")}
    page = reading.restore({k[5:]: v for k, v in payload.items()})
    assert ink.visual_hash(page.picture()) == source
    return dict(
        source=source,
        answer=sha(files["answer.eqg"]),
        rendered=sha(files["answer.png"]),
        question=ink.visual_hash(ink.photo(files["question.png"])),
        regions=len(page.glyphs),
    )


def photo(reader, row, image, method):
    assert method in ("photograph", "typed")
    pictured = method == "photograph"
    log = []
    start = perf_counter()
    reply = reader.photograph(
        row["question"],
        page=image,
        phrase=True,
        sight=pictured,
        before_feedback=lambda t, stroke: log.append((t, stroke)),
    )
    elapsed = perf_counter() - start
    meta, files = reply.export()
    data = common(files, meta, row["rgb"])
    a = reply.answer
    assert log == list(enumerate(a.decisions))
    assert reply.turn.lexical != pictured
    assert meta["path"] == ("vision" if pictured else "readback")
    assert decode(files["answer.eqg"]) == a.displayed.ink
    assert decode(files["decisions.eqg"]) == a.raw
    return dict(
        **data,
        marks=sha(files["decisions.eqg"]),
        record=a.record(),
        elapsed=elapsed,
        through_export=perf_counter() - start,
    )


def choice(reader, row, image, method):
    start = perf_counter()
    reply = reader.choose(
        row["question"], page=image, options=row["options"], method=method
    )
    elapsed = perf_counter() - start
    meta, files = reply.export()
    data = common(files, meta, row["rgb"])
    idx = reply.index
    assert reply.answer == reply.options[idx]
    assert reply.answer.spelling() == row["options"][idx]
    assert files["answer.eqg"] == files[f"option-{idx}/glyphs.eqg"]
    assert decode(files["answer.eqg"]) == reply.answer.glyphs
    assert decode(files["command.eqg"]) == reply.result.command.glyphs
    plate = decode(files["plate.eqg"])
    assert plate == reply.plate
    assert ink.visual_hash(ink.snapshot(plate)) == ink.visual_hash(
        ink.photo(files["answer.png"])
    )
    sheets = (
        [
            ink.visual_hash(ink.photo(files[f"sheet-{j}.png"]))
            for j in range(len(reply.result.observations))
        ]
        if method != "typed"
        else []
    )
    return dict(
        **data,
        index=idx,
        plate=sha(files["plate.eqg"]),
        glyphs=plate.fingerprint,
        views=sheets,
        command=meta["command"],
        raw=meta["raw"],
        scores=meta["scores"],
        elapsed=elapsed,
        through_export=perf_counter() - start,
    )


def test(reader, inputs, book, again):
    values = []
    for task, fn in [("photo", photo), ("choice", choice)]:
        methods = ("photograph", "typed") if task == "photo" else ("printed", "typed")
        if task == "choice" and reader.about["arm"] == "ink":
            methods += ("conventional", "crossed", "three")
        for row in inputs[task][: 1 if again else None]:
            blob = book.read(row["file"])
            if sha(blob) != row["file"]:
                raise ValueError("Changed input")
            for tag in methods:
                item = fn(reader, row, blob, tag)
                values.append(dict(task=task, method=tag, row=row["row"], **item))
    return values


def run(directory, ledger, source):
    root = Path(directory)
    data = (root / "index.json").read_bytes()
    if sha(data) != source:
        raise ValueError("Changed source")
    inputs = json.loads(data)
    results = {}
    init = perf_counter()
    with ZipFile(root / "pictures.zip") as names, sightline.opened() as base:
        ready = perf_counter()
        for arm in (*ORDER, "reset"):
            start = perf_counter()
            with app.armed(base, "original" if arm == "reset" else arm) as reader:
                loaded = perf_counter()
                records = test(reader, inputs, names, arm == "reset")
                torch.cuda.synchronize()
                duration = perf_counter() - loaded
                results[arm] = dict(
                    about=reader.about,
                    seconds=duration,
                    attach=loaded - start,
                    answers=records,
                )
                print("finished", arm, len(records), round(duration, 3), flush=True)
            del reader
        device = torch.cuda.get_device_name(0)
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
    with Path(ledger).open("x") as f:
        json.dump(
            dict(
                source=source,
                readers=results,
                device=device,
                allocated=peak,
                reserved=reserved,
                restore_s=ready - init,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            f,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
