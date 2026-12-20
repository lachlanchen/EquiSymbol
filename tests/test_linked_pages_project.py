from zipfile import ZipFile
from PIL import Image, ImageDraw
import pytest
import torch

from research.linked_pages import project as p
from research.linked_pages.sources import Bank
from research.linked_pages import messages as m


def fixture(root):
    r = []
    with ZipFile(root / "pics", "w") as z:
        bank = Bank(z)
        for i in range(8):
            im = Image.new("RGB", (96, 103 + i), "white")
            ImageDraw.Draw(im).line([(20, 20), (60, 65 + i)], width=i + 1, fill="black")
            r.append(bank.store({"id": str(i), "answer": str(128 * i + 1)}, im))
    return [
        dict(
            task="train",
            language=("zh", "en")[j % 2],
            style=11,
            pages=r[2 * j : 2 * j + 2],
        )
        for j in range(4)
    ]


def test_every_rectangular_pair_in_real_mixed_interpreter(tmp_path):
    torch.set_num_threads(1)
    data = fixture(tmp_path)
    with ZipFile(tmp_path / "pics") as pics, ZipFile(
        tmp_path / "words", "w"
    ) as words, (tmp_path / "db").open("x+b", buffering=0) as out:
        proc = p.prepare.processor()
        proj = p.Projector(proc, pics, words, out)
        alph = p.Alphabet.qwen(p.lexicon().alphabet.spelling)
        rows = list(p.fit_examples(data, proj, alph))
        schedule = p.schedule(rows)
        assert len(schedule) == 1 and len(schedule[0]) == 4
        for j in range(4):
            h = [r["student"]["ink"] for r in rows[j * 4 : j * 4 + 4]]
            assert len(set(h)) == 4
        views = list(
            p.held_examples([{**data[0], "index": 0, "section": "pair"}], proj)
        )
        assert [r["id"] for r in views] == ["0/00", "0/01", "0/10", "0/11"]
        assert len(proj.bank) == 8
        assert len(proj.parts) > 4
        rows[0]["y"] = rows[1]["y"]
        with pytest.raises(ValueError):
            p.schedule(rows)
    with ZipFile(tmp_path / "pics") as pics, ZipFile(tmp_path / "words") as words:
        h = views[0]["message"]["chunks"]
        q = p.question(
            [
                p.open_cells(z, k)
                for k, z in zip(h, [pics, words, pics, words], strict=True)
            ]
        )
        assert q == p.reading.restore(q.assets())
        assert q.glyphs.fingerprint == views[0]["message"]["ink"]
        a, b, c, d = p.mix.runs(q)
        assert d == "\n" + m.direction("train", "zh", 0)
        assert b == "\n" and a != c
