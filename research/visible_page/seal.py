"""Verify the pictures, raw writer outputs and expression records before scoring."""

from collections import Counter
import sys
from zipfile import ZipFile

from transformers import AutoProcessor
from research.reading_field import fetch
from equisymbol import reading_switch as sw, page_arithmetic as app, visible_pdf as pdf
from . import data, study as s, emit
from .study import c


def check_output(proc, q, text, image, info):
    if image is None and text is None:
        assert info["stop"] == "no_reading" and not info["ids"] and not info["answer"]
        return
    body = app.instructions(q, text, number=info["literal"])
    parts = [dict(type="image")] if image is not None else []
    parts.append(dict(type="text", text=body))
    prompt = proc.apply_chat_template(
        [dict(role="user", content=parts)], tokenize=False, add_generation_prompt=True
    )
    assert app.digest(prompt) == info["details"]["prompt"]
    assert image == info["details"]["image"]
    ids = info["ids"]
    if info["stop"] == "input_limit":
        assert (
            not ids
            and info["details"]["input_pieces"] + 96 > 12288
            and not info["answer"]
        )
        return
    assert ids and len(ids) <= 96 and not set(ids[:-1]) & {151645, 151643}
    eos = ids[-1] in (151645, 151643)
    assert eos or len(ids) == 96
    text = proc.tokenizer.decode(
        ids[:-1] if eos else ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if info["stop"] == "unreadable":
        assert not info["answer"] and app.digest(text) == info["details"]["text_hash"]
    else:
        assert info["stop"] == ("eos" if eos else "limit") and text == (
            info["text"] or ""
        )


def collection(pin):
    release = s.read("answers", pin)
    counts, cases = data.dataset(release["panel"])
    records = list(c.consume(s.NATIVE, release["replies"]))
    c.check(s.LEDGER, release["streams"])
    assert release["rows"] == len(cases) == len(records)
    assert release["calls"] == len(s.ARM) * len(cases)
    for i, (item, record) in enumerate(zip(cases, records, strict=True)):
        assert (
            i == item["ordinal"] == record["view"]["ordinal"] == record["ordinal"]
            and record["donor"] == item["donor"]
        )
        assert set(record["arms"]) == set(s.ARM)
    return release, counts, cases, records


def main(pin):
    t, b = s.begin(
        "freeze", s.file("panel"), s.file("answers"), s.ROOT / "seal.py", *emit.assets()
    )
    release, panel, cases, records = collection(pin)
    seen = set()
    counts = Counter()
    ns = Counter()
    proc = AutoProcessor.from_pretrained(fetch.SOURCE, local_files_only=True)
    assert release["model"]["writer"] == "8b"
    assert emit.metric.money(release["before"], release["after"]) == release["joules"]
    with ZipFile(s.PAGES) as original, ZipFile(s.LEDGER) as z:

        def packets(card):
            if card is None:
                return None
            k = card["sha"]
            packet = emit.restore(z, card)
            assert (
                packet is not None
                and not packet.corrections
                and sw.card(packet) == card
            )
            seen.add(k)
            return packet

        layers = []
        for i, case in enumerate(cases):
            row = records[i]["view"]
            raw = data.original(original, case["document"])
            assert c.digest(raw) == case["pdf"]
            v = pdf.read(raw)
            assert (
                v.png() == emit.unseal(z, case["render"])
                and row["render"] == case["render"]
            )
            seen.add(case["render"])
            assert row["page"] == v.details() and v.digits() == row["numbers"]
            assert row["positions"] == [
                [m.line, *m.box, m.start, m.end, m.changed] for m in v.marks
            ]
            ink = packets(row["ink"])
            if v.marks:
                assert ink.ink == v.stream().strip_labels()
                assert all(
                    mark.changed >= 2
                    and g.box is None
                    and g.rgba == v.image.crop(mark.box).convert("RGBA").tobytes()
                    for mark, g in zip(v.marks, ink.ink.cells, strict=True)
                )
            else:
                assert ink is None
            hint = packets(row["layer"]["proposal"])
            assert app.layer(v).describe() == row["layer"]
            assert sw.spelling(packets(row["question"])) == case["text"]
            layers.append(sw.spelling(hint))
            counts["marks"] += len(v.marks)
            counts["pages"] += 1
            counts["proposal"] += int(hint is not None)
            counts["mask"] += row["layer"]["masked"]
            counts["incomplete"] += int(bool(v.counts.get("truncated")))
            counts["unknown"] += v.counts.get("unknown", 0)
            if (i + 1) % 20 == 0:
                print("verified", i + 1, flush=True)
        for i, (case, record) in enumerate(zip(cases, records, strict=True)):
            row = record["view"]
            photo = sw.resize(
                sw.observe(emit.unseal(z, row["render"])).picture(), area=2350000
            )
            d = case["donor"]
            for arm, data_row in record["arms"].items():
                key = (
                    i
                    if arm in ("both", "glyphs")
                    else d
                    if arm == "exchanged"
                    else None
                )
                text = None if key is None else layers[key]
                assert data_row["layer"] == (
                    records[key]["view"]["layer"]["proposal"]
                    if key is not None
                    else None
                )
                assert data_row["image"] == (
                    None if arm == "glyphs" else case["render"]
                )
                answer = data_row["response"]
                assert answer["engine"] == "general" and not answer["original"]
                check_output(
                    proc,
                    case["text"],
                    text,
                    None if arm == "glyphs" else list(photo.size),
                    dict(answer, literal=arm == "number"),
                )
                assert sw.spelling(packets(answer["answer"])) == answer["text"]
                assert (
                    app.outcome(
                        answer["text"],
                        answer["stop"],
                        row["numbers"],
                        number=arm == "number",
                    )
                    == data_row["calculation"]
                )
                counts["responses"] += 1
                counts[answer["stop"]] += 1
                ns[arm] += data_row["wall_ns"]
        assert (
            set(z.namelist()) == seen
            and len(z.namelist()) == len(seen) == release["files"]
        )
    assert ns == release["request_ns"] and panel["counts"]["pages"] == counts["pages"]
    s.end(
        "freeze",
        t,
        b,
        counts=counts,
        answers=pin,
        panel=release["panel"],
        checked=len(seen),
        data=dict(
            streams=release["streams"],
            replies=release["replies"],
            samples=panel["samples"],
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
