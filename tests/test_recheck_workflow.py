"""Exercise every stage with local print, never the reserved screenshot archive."""

from copy import deepcopy
from itertools import product

from PIL import Image, ImageFont, ImageDraw
import pytest
from research.ilm_model.atlas.desk.optical import inventory as inv, observe as collect, grade


def render(text):
    bitmap = Image.new("RGBA", (455, 65), "white")
    f = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 30, index=2)
    ImageDraw.Draw(bitmap).text((13, 10), text, font=f, fill="black")
    return bitmap


def test_camera_through_images(tmp_path):
    limit = 131
    folder = tmp_path / "index"
    inv.binding()
    report = inv.smoke(folder, limit)
    assert report["inputs"] == 131 and report["probes"]["intervals"] == 130 * 131
    assert report["desktop_coordinate_max"] < 3e-6
    cases = []
    en = ["Rain and light", "Signal flow in a letter"]
    zh = ["晴川远水", "青山，一片水。"]
    for family, language, face in product([0, 1], [0, 1], grade.FACES):
        text = (en, zh)[language][family]
        image = render(text)
        plan = dict(language=language, face=face, family=str(family), question=text, png=str(len(cases)))
        cases.append((plan, image))
    cases.append(({**cases[-1][0], "png": "blank"}, render("   ")))
    selection, _ = collect.material(tmp_path, cases)
    times, docs = collect.run(tmp_path, folder, limit)
    collect.verify_clocks(times, selection)
    letters = (folder / "atlas").read_bytes()
    checked = list(collect.check(docs, cases, letters, limit))
    slots = collect.physical(letters)
    records = []
    for (case, g), doc in zip(cases, checked, strict=True):
        goal = [
            bytes.fromhex(c.digest)
            for c in grade.BookInput(press="trained").stream(case["question"]).cells
        ]
        identity = grade.visual(goal)
        v = grade.lexicon().alphabet.spelling.render(case["question"].encode()).strip_labels()
        assert identity == v.fingerprint
        record = grade.grade(doc, dict(**case, size=len(goal), visual=identity), goal, slots)
        records.append(record)
    blank = records.pop()
    assert blank["absent"] and all(n == blank["n"] for n in blank["edits"].values())
    eligible, groups = grade.outcomes(records)
    assert groups["all"]["arms"]["certified"] == groups["all"]["arms"]["exhaustive"]
    assert groups["all"]["queries"] > 0 and groups["all"]["families"] == 2
    assert len(grade.clocks(times, docs)["paired"]) == 2
    corrupt = deepcopy(checked[0])
    corrupt["hits"][0]["crop"] = "wrong"
    with pytest.raises(AssertionError):
        collect.check_row(corrupt, cases[0][1], slots, limit)
    corrupt = deepcopy(checked[0])
    corrupt["certified"] = "wrong"
    with pytest.raises(AssertionError):
        collect.check_row(corrupt, cases[0][1], slots, limit)
    for case in records:
        case["delta"] = 1 / 5
    eligible, groups = grade.outcomes(records)
    assert eligible
    for case in records:
        if case["language"] == "zh" and case["face"] == "ming":
            case["delta"] = -0.021
    eligible, groups = grade.outcomes(records)
    assert not eligible and groups["all"]["direct_minus_certified"]["interval"][0] > 0
    with pytest.raises(AssertionError):
        grade.outcomes(records[:-1])


def test_glyph_cost():
    assert grade.edits([b"g", b"g", b"z"], [b"g", b"z"]) == 1
    assert grade.edits([b"\x00", b"\x00"], [b"\x00", b"\0\0"]) == 1
    assert grade.edits([], []) == 0


def test_reject_bad_index_and_stream_pin():
    with pytest.raises(ValueError):
        inv.immutable("")
    with pytest.raises(AssertionError):
        grade.authorize("")
