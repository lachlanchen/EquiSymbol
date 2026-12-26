from hashlib import sha256
from zipfile import ZipFile
import io
import math

import pytest
from PIL import Image
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import field_alphabet as m, volume
from research.field_alphabet import packets


def fixture():
    page = volume.Table(
        "sign",
        (
            volume.Slot(
                "word",
                "reading",
                Glyph.from_image(volume.strip("one word")),
                (),
                "one word",
            ),
            volume.Slot(
                "ink", "picture", Glyph.from_image(Image.new("RGB", (2, 5), "red")), ()
            ),
        ),
    )
    return m.Bank.open(page)


def encode(bank, actions):
    sequence, marks = [], []
    for cell in actions:
        _, line, raw = bank.transfer(cell)
        marks.extend(line.cells)
        scores = [
            None if not ok else int(cell == i) for i, ok in enumerate(bank.available)
        ]
        sequence.append(
            dict(
                packet=sha256(raw).hexdigest(),
                action=cell,
                count=len(line),
                surface=line.fingerprint,
                scores=scores,
                log_p=-math.log(1 + (sum(bank.available) - 1) * math.exp(-1)),
            )
        )
    return m.Reply(
        Carrier.make(lexicon(), Folio(tuple(marks))),
        "end" if actions[-1] == m.END else "cap",
        tuple(sequence),
        False,
    )


@pytest.mark.parametrize(
    "path", [[m.N, 1, m.END], [m.END], [1] * 10, [m.N, m.N, m.END]]
)
def test_recover(path):
    bank = fixture()
    expected = encode(bank, path)
    with ZipFile(io.BytesIO(), "w") as z:
        issued, returned = set(), set()
        record = packets.archive(z, issued, bank, expected)
        rec = packets.replay(z, returned, bank, record)["record"]
        assert rec["valid"] == (path[-1] == m.END)
        assert issued == returned
        if path[0] == m.N:
            assert rec["parts"][0]["text"] == "one word" * path.count(m.N)
        if path[0] == m.N and path[1] == 1:
            assert rec["parts"][1]["mark"] == bank.action(1).cells[0].digest
        record["trace"][0]["scores"][path[0]] = -1
        with pytest.raises(AssertionError):
            packets.replay(z, set(), bank, record)


def test_reject_modified_choice():
    bank = fixture()
    with ZipFile(io.BytesIO(), "w") as z:
        log = packets.archive(z, set(), bank, encode(bank, [0, m.N, m.END]))
        log["trace"][0]["packet"] = log["trace"][1]["packet"]
        with pytest.raises(AssertionError):
            packets.replay(z, set(), bank, log)


def test_next_position_cannot_follow_stop():
    bank = fixture()
    with ZipFile(io.BytesIO(), "w") as z:
        log = packets.archive(z, set(), bank, encode(bank, [m.END, m.N, m.END]))
        with pytest.raises(AssertionError):
            packets.replay(z, set(), bank, log)
