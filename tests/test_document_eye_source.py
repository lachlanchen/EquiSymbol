"""Source eligibility is invariant to target text, label classes and numbers of boxes."""

from io import BytesIO
import json
import tarfile
from collections import Counter

from PIL import Image
import pytest

from research.document_eye import raw, reserve as r


def picture(color=23):
    data = BytesIO()
    Image.new("RGB", (95, 40), (color, 20, 15)).save(data, "PNG")
    return data.getvalue()


def pack(items):
    buffer = BytesIO()
    with tarfile.open(mode="w:gz", fileobj=buffer) as outer:
        for name, data in items:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            outer.addfile(info, BytesIO(data))
    return buffer.getvalue()


def test_nested_picture_guard(tmp_path):
    p = tmp_path / "source"
    p.write_bytes(
        pack(
            [
                (
                    "dureader_vis_docvqa/docvqa_train.json",
                    json.dumps({"id": "train"}).encode(),
                ),
                ("docvqa_dev_images.tar.gz", pack([("folder/test.png", picture())])),
                ("docvqa_train_images.tar.gz", pack([("folder/fit.png", picture(35))])),
            ]
        )
    )
    train = list(raw.rows(p, "train"))
    assert train[0][2]["id"] == "train"
    assert list(raw.blocks(p)) == [
        ("dev", "test", picture()),
        ("train", "fit", picture(35)),
    ]
    assert list(raw.blocks(p, ("dev",))) == [("dev", "test", picture())]
    assert raw.decode(picture()).size == (95, 40)
    assert not raw.viewable([1, 32769]) and not raw.viewable([10000, 10000])
    assert raw.viewable([8000, 8000])
    with pytest.raises(OSError):
        list(raw.rows(p, "dev"))


def row(i, question, n=2):
    item = dict(
        id=str(i),
        image_id=str(i),
        url="u" + str(i),
        question=question,
        document=["X"] * n,
        answer=["unused"] * n,
    )
    d = r.metadata(i, "d", item)
    d.update(sha=r.c.digest(picture(i)), size=[95, 40])
    return d


def test_screen_keeps_cold_questions_and_excludes_paint_twins():
    old = (
        Counter(),
        {r.normalize("山？"): {"unused"}},
        {r.c.digest(r.glyphs("字")): {"writer"}},
    )
    train = [row(0, "b １")]
    dev = [
        row(i, t)
        for i, t in enumerate(["B1！", "山", "字", "五", "六", "四", "。", "七"], 1)
    ]
    dev[4]["url"] = dev[3]["url"]
    dev[5]["sha"] = dev[3]["sha"]
    dev[7]["size"] = [6144, 18300]
    counts = r.eligibility(dev, train, old)
    assert counts == {
        "named_unused": 1,
        "pixels_writer": 1,
        "empty": 1,
        "printed_train": 1,
    }
    samples = {d["image"]: picture(int(d["image"])) for d in dev}
    accepted = r.assign(dev, samples)
    again = []
    for v in sorted(dev, key=lambda p: p["rank"]):
        if v["question"] in ("五", "六", "四") and all(
            v["url"] != a["url"] and v["sha"] != a["sha"] for a in again
        ):
            again.append(v)
    assert accepted == again


def test_same_enrollment_after_label_removal():
    images = {str(i): picture(i) for i in range(10)}

    def rank(length):
        candidates = [row(i, "问题" + str(i), length) for i in range(10)]
        r.eligibility(candidates, [], (Counter(), {}, {}))
        return [v["i"] for v in r.assign(candidates, images, limit=5)]

    assert rank(0) == rank(1024) and len(set(rank(1000))) == 5
