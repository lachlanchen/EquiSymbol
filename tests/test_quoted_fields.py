from dataclasses import replace
from hashlib import sha256
from PIL import Image
import pytest
from equisymbol import quoted_fields as product, field_desk, language
from equisymbol.visual_dialogue import field_alphabet as m, reading, volume
from radial.stream_folio import Glyph, Folio
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier


def specimen(actions):
    rows = (
        volume.Slot("test", "One", Glyph.from_image(volume.strip("ink")), (), "ink"),
        volume.Slot(
            "seal", "Two", Glyph.from_image(Image.new("RGB", (7, 11), "purple")), ()
        ),
    )
    table = volume.Table("字", rows)
    bank = m.Bank.open(table)
    marks = []
    path = []
    for j in actions:
        _, line, data = bank.transfer(j)
        marks.extend(line.cells)
        path.append(
            dict(
                action=j,
                count=len(line),
                log_p=-0.2,
                packet=sha256(data).hexdigest(),
                surface=line.fingerprint,
            )
        )
    packet = Carrier.make(lexicon(), Folio(tuple(marks)))
    return table, m.Reply(packet, "end", tuple(path), False)


def test_mixed_address_roundtrip():
    table, reply = specimen([1, m.N, m.END])
    info, files = product.display(table, reply)
    assert info["rows"] == [2, 1] and info["status"] == "complete"
    assert len(reading.opaque(files["answer.eqg"])) == 4
    answer = language._reply(dict(stop="end"), files, {})
    assert answer.text == "\ufffcink" and answer.ids is None
    assert language.see(answer).read().picture().width > 7
    with pytest.raises(ValueError):
        product.display(table, replace(reply, records=reply.records[:-1]))
    with pytest.raises(ValueError):
        product.display(table, replace(reply, records=reply.records[::-1]))
    with pytest.raises(ValueError):
        product.display(table, replace(reply, packet=specimen([1, m.END])[1].packet))


def test_no_substitute_on_empty():
    table, out = specimen([m.END])
    info, files = product.display(table, out)
    assert (
        set(files) == {"empty.eqg"} and info["status"] == "empty" and info["rows"] == []
    )


def test_seals_and_controls():
    for mode in ["ink", "fixed"]:
        fit = product.release(mode)
        assert fit["mode"] == mode
    with pytest.raises(ValueError):
        product.release("best")
    with pytest.raises(RuntimeError):
        field_desk.controls(b"")
