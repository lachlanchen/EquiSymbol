from PIL import Image
import numpy as np
from radial.stream_folio import png
from research.amount_reader import amounts, source, study as s


def test_labels():
    raw = dict(
        quad=dict(x1=20, x2=40, x3=40, x4=20, y1=66, y2=67, y3=72, y4=71),
        is_key=False,
        text="Rp 1,234.50",
    )

    def role(cat, txt):
        words = [dict(raw, text="1.5", is_key=True), dict(raw, text=txt)]
        return dict(words=words, category=cat)

    rows = [
        role(s.ROLES[0], "no"),
        role(s.ROLES[1], "5% (-0.75)"),
        role(s.ROLES[2], "S 23,000"),
        role(s.ROLES[2], "23,000"),
        role(s.ROLES[3], "100.0"),
        role(s.ROLES[3], "100.1"),
    ]
    ann = dict(meta=dict(image_size=dict(width=100, height=100)), valid_line=rows)
    record = amounts.label(ann)
    assert [r["status"] for r in record["values"]] == [
        "unreadable",
        "present",
        "present",
        "conflict",
        "absent",
    ]
    assert record["values"][2]["ids"] == [1, 2]
    assert [r["target"] for r in record["values"]] == [
        None,
        "-0.75",
        "23,000",
        None,
        "?",
    ]
    assert amounts.word(raw, 100, 100)["amount"] == "1,234.50"
    np.testing.assert_allclose(
        amounts.word(raw, 100, 100)["geometry"], [0.3, 0.69, 0.20, 0.05, 0.05]
    )


def test_rendering():
    img = Image.new("RGB", (220, 140), (123, 234, 41))
    rec, real = source.inspect("validation", 7, png(img))
    assert list(real.size) == rec["size"] == [220, 140]
    assert rec["index"] == 7
    assert set(rec) == {"split", "source", "size", "rgb", "index"}
    assert rec["rgb"] == source.ink.visual_hash(img)
    assert s.FORM in (s.A / "protocol.md").read_text()
    assert (
        s.QUESTIONS[0].replace(s.FIELDS[0], "FIELD")
        in (s.A / "protocol.md").read_text()
    )
