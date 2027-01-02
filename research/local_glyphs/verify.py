"""Reopen every answer by its paired pixels before allowing any target comparison."""

from collections import Counter
from zipfile import ZipFile
import sys
from equisymbol.ink_translation.addresses import pixels, LOST
from equisymbol.local_glyphs import symbols
from equisymbol.paired_stream import PairedStrip
from . import study as s, pictures, course, emit
from .study import c

DATA = "visible.jsonl.gz"


def visible(ink, packet):
    if not packet:
        return "", []
    typed = []
    hidden = []
    for x, y in zip(packet.original.cells, packet.reading.cells, strict=True):
        k = ink.inverse.get(pixels(y))
        if k is None:
            hidden.append([x.digest, y.digest])
            typed.append(symbols.OPAQUE)
        else:
            typed.append(ink.names[k])
    return "".join(typed), hidden


def decoded(ink, msg, line, raw):
    keys = tuple(line["actions"])
    widths = line["lengths"]
    assert len(keys) == len(widths) and bool(keys) == bool(raw)
    unique = line["system"] != "frozen"
    if not raw:
        return "", []
    if not unique:
        assert all(n == 1 for n in widths)
        assert tuple(ink.reopen(raw)) == keys
    else:
        assert msg is not None and msg.reopen(ink, raw, widths) == keys
    return visible(ink, PairedStrip.loads(raw))


def inspect(entry, origin, ink, en, archive, signs):
    text = origin["source"]
    assert (entry["id"], entry["family"]) == (origin["id"], origin["family"])
    if "photo" in entry:
        assert pictures.get(
            archive, entry["photo"], ".png"
        ) == pictures.letter.print_page(text, "en")
    groups = {}
    for name, sha in entry["links"].items():
        packet = pictures.get(archive, sha) if sha else None
        row, msg, ex = emit.prepare(ink, en, packet)
        if packet:
            parsed = PairedStrip.loads(packet)
            recovered = ink.english(parsed.reading)
        else:
            recovered = b""
        if name == "print":
            assert list(recovered) == entry["observation"]["marks"]
        else:
            want = (
                pictures.message.plain(ink, text)
                if name == "typed"
                else pictures.substitute(ink, text, signs, 0 if name == "drawn" else 1)
            )
            assert parsed == want
        groups[name] = (
            msg,
            ex,
            recovered.decode("ascii").replace(chr(LOST), symbols.OPAQUE),
        )
    assert groups["typed"][0].run == groups["drawn"][0].run == groups["turned"][0].run
    return groups


def main(pin):
    t, b = s.begin(
        "verification",
        *course.files(),
        s.R / "verify.py",
        s.R / "pictures.py",
        s.R / "emit.py",
        c.check(s.path("outputs"), pin),
        s.path("fit"),
        s.path("pictures"),
    )
    outputs = s.read("outputs", pin)
    captures = s.read("pictures", outputs["pictures"])
    training = s.read("fit", outputs["fit"])
    assert captures["course"] == training["course"]
    original, signs = pictures.setup()
    ink, en = course.pipeline()
    total = Counter()
    checked = []
    saved = {}
    for row in s.rows(outputs, emit.DATA):
        address = (row["id"], row["group"], row["system"])
        assert address not in saved
        saved[address] = row
    touched = set()
    with ZipFile(s.file(outputs, emit.FILES)) as archive, ZipFile(
        s.file(captures, pictures.FILES)
    ) as source:
        for k, (entry, origin) in enumerate(
            zip(s.rows(captures, pictures.DATA), pictures.ask(original), strict=True)
        ):
            current = inspect(entry, origin, ink, en, source, signs)
            assert set(current) == set(pictures.GROUPS[: 4 if k < 128 else 3])
            seen = {}
            for name, (msg, reasons, source_text) in current.items():
                for method in emit.KINDS:
                    line = saved.pop((origin["id"], name, method))
                    assert (
                        entry["links"][name] == line["source"]
                        and origin["family"] == line["family"]
                    )
                    expected = reasons[int(method != "frozen")]
                    n = len(line["actions"])
                    if expected == "accepted":
                        assert (line["stop"] == "eos" and n < 128) or (
                            line["stop"] == "limit" and n == 128
                        )
                    else:
                        assert not n and line["stop"] == expected
                    raw = None
                    if line["packet"]:
                        raw = pictures.get(archive, line["packet"])
                        touched.add(line["packet"] + ".eqr")
                    text, unknown = decoded(ink, msg, line, raw)
                    total["cases"] += 1
                    total["nonempty"] += int(bool(raw))
                    total["observed"] += sum(line["lengths"])
                    total["drawings"] += len(unknown)
                    checked.append(
                        dict(**line, display=text, hidden=unknown, reading=source_text)
                    )
                    seen[name, method] = (line["actions"], line["stop"])
            for method in emit.KINDS[1:]:
                total["same_actions_" + method] += int(
                    seen["typed", method]
                    == seen["drawn", method]
                    == seen["turned", method]
                )
    assert not saved and len(checked) == outputs["addresses"] == 4992
    assert len(touched) == outputs["unique_packets"]
    print(dict(total), flush=True)
    s.finish(
        "verification",
        t,
        b,
        outputs=pin,
        files={DATA: c.rows(s.W / DATA, checked)},
        counts=total,
        fit=outputs["fit"],
        pictures=outputs["pictures"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
