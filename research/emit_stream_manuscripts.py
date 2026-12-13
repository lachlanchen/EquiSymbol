"""Predict on original pages. No reader in this program opens test labels."""

from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
import sys
import time
import cv2
import torch

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_exchange import dumps, loads
from radial.stream_manuscript import Manuscript, type_reader
from research import calibrate_stream_manuscript_detector as selection
from research.stream_legend import ASSETS, read, write, sha
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research import reserve_stream_manuscripts as reservation
from research.stream_manuscript_sources import examples, open_page
from research.train_stream_manuscript_detector import model_file, PUB, ROOT
from research.stream_manuscript_sources import MANIFEST

FREEZE = PUB / "freeze.json"
ROWS = ROOT / "readings.jsonl.gz"
STORAGE = ROOT / "objects"
ARMS = ("published", "calibrated", "adapted", "geometry", "weights")
PANELS = ("test", "reserved")


def dependencies():
    return {
        str(k): sha(k)
        for k in (
            "research/emit_stream_manuscripts.py",
            "research/stream_manuscript_sources.py",
            "research/reserve_stream_manuscripts.py",
            ASSETS / "bytes.json",
            *[
                f"radial/stream_{s}.py"
                for s in (
                    "manuscript",
                    "old_print",
                    "print_columns",
                    "typebank",
                    "folio",
                    "codec",
                    "raster",
                    "actions",
                    "tape",
                    "exchange",
                    "factor_code",
                    "visual_slots",
                )
            ],
        )
    }


def original():
    path = PUB.parent / "routing/camera.json"
    if sha(path) != reservation.CAMERA:
        raise ValueError("Changed vertical font bank")
    return read(path)["plan"]


def channels():
    spelling = Spellings(Tiles.load())
    return dict(
        native=Joint(Alphabet.native(spelling, StreamCodec.load(ASSETS / "bytes.json"))),
        qwen=Joint(Alphabet.qwen(spelling)),
    )


def check(p, store=False):
    mark = sha256(p).hexdigest()
    path = location(mark)
    if store and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with open(path, "xb") as out:
            out.write(p)
    if sha(path) != mark:
        raise ValueError("Changed image packet")
    return mark


def location(mark):
    if len(mark) != 64 or any(c not in "0123456789abcdef" for c in mark):
        raise ValueError("Image packets are addressed by digest")
    return STORAGE / mark[:2] / (mark + ".eqg")


def send(channel, pictures):
    raw = channel.encode(pictures.strip_labels())
    payload = dumps(raw)
    decoded = channel.read(loads(payload, channel))
    if any(a or b for a, b in decoded.errors) or decoded.cells.fingerprint != pictures.fingerprint:
        raise ArithmeticError("Nonidentical picture transfer")
    for a, b in zip(decoded.cells.cells, pictures.cells, strict=True):
        assert a.rgba == b.rgba and (a.width, a.height) == (b.width, b.height)
    return (
        decoded.cells,
        dict(
            sha=sha256(payload).hexdigest(),
            n=len(pictures),
            local=len(decoded.objects),
            unique=len(raw.bank),
            bank_rgba=sum(len(x.rgba) for x in raw.bank.cells),
            bytes=len(payload),
            vocabulary=channel.vocab,
            words=len(decoded.addresses),
        ),
        payload,
    )


def collect(image, layer, bank, joints, *, store=True):
    start = time.perf_counter()
    view = layer(image)
    marks = view.boxes
    t0 = time.perf_counter()
    for cell in view.glyphs.cells:
        if cell.rgba != image.crop(cell.box).convert("RGBA").tobytes():
            raise ValueError("The sensor transposed source pixels")
    transfer = {}
    for name, channel in joints.items():
        restored, item, raw = send(channel, view.glyphs)
        if name == "native":
            if store:
                assert check(raw, store=True) == item["sha"]
            native = restored.strip_labels()
        transfer[name] = item
    t1 = time.perf_counter()
    # Project only after reconstructing through the balanced transport.
    guessed = bank.read(native) if len(native) else native
    assert guessed.fingerprint == view.glyphs.fingerprint
    seen = guessed.project(suggestions=True)
    assert len(seen) == len(marks)
    t2 = time.perf_counter()
    return dict(
        surface=native.fingerprint,
        transfer=transfer,
        text=seen,
        marks=[asdict(b) for b in marks],
        times=dict(locate=t0 - start, transfer=t1 - t0, read=t2 - t1),
    )


def inputs():
    yield from examples(reservation.INVENTORY, "test")
    yield from reservation.ancient()


def roster():
    m = read(MANIFEST)
    for r in m["assignment"]:
        if r["original"] == r["row"] and r["split"] == "test":
            yield {k: r[k] for k in ("row", "source", "group", "split")}
    for r in reservation.selected():
        yield dict(row=r["ordinal"], source=r["image"], group=r["group"], split="reserved")


def restore(pin, *, check_files=True):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Require the seal on all output images")
    info = read(FREEZE)
    assert info["bindings"] == dependencies()
    desc, _ = selection.verify(info["choice"])
    options = desc["decision"]["arms"]
    assert options == info["options"] and tuple(options) == ARMS
    records = list(load_rows(ROWS, info["records"]))
    assert len(records) == 160
    checked = set()
    for r, meta in zip(records, roster(), strict=True):
        assert meta == r["input"] and tuple(r["results"]) == ARMS
        for name in ARMS:
            data = r["results"][name]
            count = len(data["marks"])
            assert count == len(data["text"]) and set(data["transfer"]) == {"native", "qwen"}
            assert all(n["n"] == count for n in data["transfer"].values())
            label = data["transfer"]["native"]["sha"]
            if label not in checked:
                if check_files:
                    assert sha(location(label)) == label
                checked.add(label)
    assert len(checked) == info["distinct"]
    return info, records


@torch.inference_mode()
def run(pin):
    start = time.perf_counter()
    c = cpu()
    cv2.setNumThreads(1)
    assert __debug__ and not FREEZE.exists() and not ROWS.exists()
    files = dependencies()
    conf, trained = selection.verify(pin)
    options = conf["decision"]["arms"]
    assert tuple(options) == ARMS
    bank = type_reader(original())
    joints = channels()
    models = {}
    for opt in options.values():
        step = opt[0]
        models[tuple(opt)] = Manuscript.load(
            model_file(step), trained["states"][str(step)], selection.policy(*opt[1:])
        )
    output = []
    unique = set()
    init = time.perf_counter() - start
    for (m, blob, _), src in zip(inputs(), roster(), strict=True):
        assert all(m[k] == v for k, v in src.items())
        pic = open_page(blob)
        row = {}
        known = {}
        for name, setting in options.items():
            identity = tuple(setting)
            if identity not in known:
                known[identity] = collect(pic, models[identity], bank, joints)
            row[name] = known[identity]
            unique.add(row[name]["transfer"]["native"]["sha"])
        output.append(dict(input=src, size=pic.size, results=row))
        if not len(output) % 8:
            print("read", len(output), len(unique), round(time.perf_counter() - start, 2), flush=True)
    assert len(output) == 160 and files == dependencies()
    write(
        FREEZE,
        dict(
            bindings=files,
            choice=pin,
            options=options,
            distinct=len(unique),
            calls=len(models) * len(output),
            symbols=sha256(bank.symbols.encode()).hexdigest(),
            alphabet=len(bank.symbols),
            records=save_rows(ROWS, output),
            init=init,
            resources=receipt(c, start),
        ),
    )
    restore(sha(FREEZE))
    print(sha(FREEZE), len(unique), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
