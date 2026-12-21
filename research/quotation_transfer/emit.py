"""Return the native image intervals selected by three readers on five printings."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
import sys

from equisymbol import answer_ink as ink
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from research.visible_answer import independent as ind

from .train import (
    TREATMENTS,
    OUT,
    OLD,
    DATA,
    HERE,
    WEIGHTS,
    c,
    press,
    start,
    load_control,
)

SOURCE = c.HOME / OLD / "replies"
DEST = DATA / "outputs"
READERS = ("original", *TREATMENTS)
MODES = ("photo", "choice")
GROUPS = ("en", "zh", "science")
FILES = ("answers.jsonl.gz", "glyphs.zip")


def previous(pin):
    recipe = c.read(OUT / "fit.json", pin)
    c.verify(recipe["bindings"])
    teacher, old, _, data = load_control(recipe["plan"], recipe["inputs"])
    assert recipe["control"] == old["fit"] and set(recipe["states"]) == set(TREATMENTS)
    nets = {"original": teacher}
    for k in TREATMENTS:
        nets[k] = ink.Reader.load(WEIGHTS / k, expected=recipe["states"][k])
    raw = c.read(c.BASE / OLD / "answers.json", data[OLD + "/answers.json"])
    assert raw["training"] == data[OLD + "/training.json"] and raw["calls"] == 1344
    c.verify(raw["bindings"])
    for f, h in raw["files"].items():
        c.check(SOURCE / f, h)
    return nets, raw


def receive(z, h):
    raw = z.read(h + ".eqg")
    assert c.digest(raw) == h
    return Carrier.receive(lexicon(), raw)


def complete(entry):
    return bool(
        entry["valid"]
        and entry["stop"] in ("stop", "close")
        and entry["text"] is not None
    )


def utterances(meta):
    counter = Counter()
    with ZipFile(SOURCE / FILES[1]) as z:
        for i, row in enumerate(c.consume(SOURCE / FILES[0], meta["files"][FILES[0]])):
            assert row["view"] == ("plain", "second")[i % 2]
            assert set(row["turns"]) == set(MODES) and row["group"] in GROUPS
            for m in MODES:
                turn = row["turns"][m]
                native = receive(z, turn["packet"])
                rec = turn["record"]
                assert native.ink.fingerprint == rec["visible"]
                if complete(rec):
                    assert not native.unidentified and rec["text"] == "".join(
                        native.characters
                    )
                addr = dict(
                    q=row["id"],
                    mode=m,
                    group=row["group"],
                    photo=row["view"],
                    packet=turn["packet"],
                    stop=rec["stop"],
                    complete=complete(rec),
                )
                counter[row["group"], m] += 1
                yield addr, native, turn["selected_ink"]["visual"]
    assert set(counter.values()) == {224} and len(counter) == 6


def draw(typesetter, k, packet):
    # An object without a digital name cannot be reprinted. Retain its actual ink.
    if not packet.unidentified:
        return typesetter.print(k, packet.ink, "".join(packet.characters))
    if k == "original":
        return typesetter.print(k, packet.ink, " " * len(packet.ink))
    clean = "".join(ch if ch is not None else " " for ch in packet.characters)
    new = typesetter.print(k, packet.ink, clean)
    cells = list(new.cells)
    for j, ch in enumerate(packet.characters):
        if ch is None:
            cells[j] = packet.ink.cells[j]
            typesetter.counts[k]["blank"] -= 1
            typesetter.counts[k]["preserved_unknown"] += 1
    return Folio(tuple(cells))


def write(z, names, b):
    h = c.digest(b)
    if h not in names:
        tag = ZipInfo(h + ".eqg")
        tag.compress_type = ZIP_DEFLATED
        z.writestr(tag, b)
        names.add(h)
    return h


def read(net, view):
    if not len(view):
        return dict(start=None, stop=None, mass=None), view
    selected = net.select(view)
    return dict(
        start=selected.start, stop=selected.stop, mass=selected.mass
    ), selected.glyphs


def emit(pin):
    t = start()
    if DEST.exists() or (OUT / "freeze.json").exists():
        raise FileExistsError(DEST)
    meta = press.provenance(False)
    c.check(ind.FONT, ind.FONT_SHA256)
    bindings = c.pins(
        [
            HERE / "emit.py",
            Path("equisymbol/visible_reply.py"),
            Path("radial/stream_exchange.py"),
            OUT / "fit.json",
            c.BASE / OLD / "answers.json",
        ]
    )
    bindings.update(meta["fonts"])
    nets, raw = previous(pin)
    names = set()
    count = Counter()
    times = defaultdict(Counter)
    typesetter = press.Press(press.TEST)
    data = []
    DATA.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=DATA) as tmp:
        home = Path(tmp) / "archive"
        home.mkdir()
        with ZipFile(home / FILES[1], "x", allowZip64=True) as zipout:
            for i, (addr, native, control) in enumerate(utterances(raw)):
                fields = {}
                for k in press.TEST:
                    view = draw(typesetter, k, native)
                    assert len(view) == len(native.ink)
                    blob = native if k == "original" else Carrier.make(lexicon(), view)
                    h = write(zipout, names, blob.payload)
                    if k == "original":
                        assert h == addr["packet"]
                    predictions = {}
                    for offset in range(len(READERS)):
                        name = READERS[(i + offset) % len(READERS)]
                        tick = perf_counter()
                        location, out = read(nets[name], view)
                        seconds = perf_counter() - tick
                        pick = Carrier.make(lexicon(), out)
                        h2 = write(zipout, names, pick.payload)
                        times[k][name] += seconds
                        predictions[name] = dict(
                            **location, packet=h2, ink=out.fingerprint, seconds=seconds
                        )
                        if k == name == "original":
                            assert h2 == control["packet"] and all(
                                control[a] == x for a, x in location.items()
                            )
                        count["decisions"] += 1
                    fields[k] = dict(input=h, length=len(view), readers=predictions)
                count["utterances"] += 1
                count["cells"] += len(native.ink)
                count["empty"] += int(not len(native.ink))
                count["unidentified"] += len(native.unidentified)
                count["complete"] += addr["complete"]
                count["complete_cells"] += len(native.ink) * int(addr["complete"])
                data.append(dict(**addr, views=fields))
                if i % 100 == 99:
                    print(i + 1, round(c.cost(t)["wall_s"], 2), flush=True)
        assert count["decisions"] == 20160 and count["complete"] == 1076
        assert {sum(v.values()) for v in typesetter.counts.values()} == {count["cells"]}
        c.rows(home / FILES[0], data)
        files = {f: c.sha(home / f) for f in FILES}
        c.verify(bindings)
        home.rename(DEST)
    print(
        c.save(
            OUT / "freeze.json",
            dict(
                fit=pin,
                bindings=bindings,
                counts=count,
                files=files,
                distinct_eqg=len(names),
                appearance=meta,
                cells=typesetter.counts,
                seconds=times,
                cost=c.cost(t),
            ),
        )
    )


if __name__ == "__main__":
    emit(*sys.argv[1:])
