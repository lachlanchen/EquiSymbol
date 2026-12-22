import json
from io import BytesIO
from zipfile import ZipFile
from PIL import Image
import pytest

from research.bilingual_evidence import source as src


def test_primary_jpeg_even_if_mpo_index_names_missing_second_frame():
    b = BytesIO()
    Image.new("RGB", (19, 17), "red").save(
        b,
        format="MPO",
        save_all=True,
        append_images=[Image.new("RGB", (19, 17), "blue")],
    )
    raw = b.getvalue()
    _, sep, _ = raw.partition(b"\xff\xd9\xff\xd8")
    assert sep
    first = raw.split(sep)[0] + b"\xff\xd9"
    assert Image.open(BytesIO(first)).format == "MPO"
    img, turn = src.picture(first)
    assert img.tobytes() == src.picture(raw)[0].tobytes() and turn == 1
    assert img.getpixel((0, 0))[0] > 248
    c = BytesIO()
    Image.new("RGB", (19, 17), "red").save(
        c,
        format="GIF",
        save_all=True,
        append_images=[Image.new("RGB", (19, 17), "blue")],
    )
    with pytest.raises(ValueError, match="Unsupported"):
        src.picture(c.getvalue())


def example(question="街上有什么？"):
    return [
        {
            "image": "000000.jpg",
            "id": 14,
            "annotation": [
                {
                    "question": question,
                    "answer": "cloud",
                    "evidence": [1, 5, 7, 8, 8, 4, 4, 6],
                    "question_id": 77,
                }
            ],
        }
    ]


def test_answer_and_region_cannot_reach_test_projection():
    release = example()
    before = src.projection(json.dumps(release), "test")
    assert before[0]["annotation"][0] == {"question": "街上有什么？", "question_id": 77}
    release[0]["annotation"][0].update(answer="rain", evidence=[5] * 8)
    assert src.projection(json.dumps(release), "train") == release
    assert src.projection(json.dumps(release), "test") == before
    release[0]["annotation"][0]["unknown"] = "label"
    with pytest.raises(ValueError):
        src.projection(json.dumps(release), "test")


def test_script_and_cyclic_exchange():
    rows = [
        dict(language=src.language(q), rgb=h)
        for h, q in [("a", "Q"), ("a", "Q2"), ("b", "天"), ("c", "Q4"), ("a", "问")]
    ]
    src.donors(rows)
    assert [r["donor"] for r in rows] == [3, 3, 4, 0, 2]
    assert src.language("㐀") == "en"
    assert src.language("龥") == "zh"
    with pytest.raises(ValueError):
        src.donors(rows[:2])


def test_bytes_and_orientation():
    b = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (56, 39), "blue").save(b, format="JPEG", exif=exif)
    raw = b.getvalue()
    img, t = src.picture(raw)
    assert img.size == (56, 39) and t == 6
    item = example()[0]
    q = src.projection(json.dumps([item]), "test")[0]["annotation"][0]
    h = src.ink.visual_hash(img)
    meta = src.encoded(
        q,
        img,
        dict(image=item["image"], id=item["id"], source=src.c.digest(raw), rgb=h),
        t,
        "test/000000.jpg",
        "test",
        0,
    )
    assert (
        set(meta) == src.BASE and meta["natural"] and meta["compact"] != meta["print"]
    )
    with ZipFile(BytesIO(), "w") as z:
        z.writestr(meta["member"], raw)
        assert src.photo(z, meta).size == img.size
        with pytest.raises(AssertionError):
            src.photo(z, {**meta, "rgb": "bad"})
    src.attach([meta], {"seen": {h}, "empty_questions": set()})
    assert meta["exposure"] == ["seen"]
