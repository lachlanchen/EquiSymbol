"""Fix the requests on all 33 original pages and commit each private answer address."""

from pathlib import Path
import os
import json
from .reports import PUBLIC, ROOT, PLAN, checked, dump, sha, INDEX
from research.visual_desk.nhc_panel import marks, clean
from research.visual_desk.browser import pictured

DOCUMENTS = "40b717a0f0fbe7aa01bd673bad595454c56d34afc0f480cd25fbcdca4f0377dd"
READERS = ("Joint", "Inside", "Across", "Screenshots", "Displaced")


def sources():
    d = json.loads(checked(PUBLIC / "documents.json", DOCUMENTS))
    assert sha(PUBLIC / "protocol.md") == d["plan"] == PLAN
    for p, h in d["sources"].items():
        assert sha(Path(p)) == h
    reports = d["documents"]
    assert [x["id"] for x in reports] == [
        f"{b}{i:02d}" for b, (_, size) in INDEX.items() for i in range(1, size + 1)
    ]
    return reports


def records(cases, inventory):
    issued, keys, images = [], [], {}
    assert set(cases) == {r["id"] for r in inventory}
    for r in inventory:
        code, b = r["id"], r["basin"]
        group = [x for x in inventory if x["basin"] == b]
        other = group[(group.index(r) + 1) % len(group)]
        assert code != other["id"] and r["image"] != other["image"]
        checked(ROOT / f"{code}.png", r["image"])
        checked(ROOT / Path(r["url"]).name, r["sha"])
        page = json.loads(checked(ROOT / f"{code}.json", r["material"]))
        local = []
        assert len(cases[code]) == 2
        for j, (question, answer) in enumerate(cases[code], 1):
            uid = code + "-" + str(j)
            assert 0 < len(answer) <= 96 and 0 < len(question) <= 256
            assert (
                clean(answer) not in clean(question)
                and clean(page["text"]).count(clean(answer)) == 1
            ), uid
            loc = marks(page["cells"], answer)
            assert all(
                0 <= x < X <= r["dimensions"][0] and 0 <= y < Y <= r["dimensions"][1]
                for x, y, X, Y in loc["boxes"]
            )
            assert all(
                loc["start"] >= l["stop"] or loc["stop"] <= l["start"] for l in local
            )
            local.append(loc)
            image = pictured(question)
            h = sha(image)
            images[h] = image
            issued.append(
                dict(
                    id=uid,
                    report=code,
                    basin=b,
                    question=question,
                    ink=h,
                    page=r["image"],
                    other=other["image"],
                    donor=other["id"],
                    address=sha(json.dumps(loc, sort_keys=True).encode()),
                )
            )
            keys.append(dict(id=uid, **loc))
    assert (
        len(images) == len(issued) == len({clean(x["question"]) for x in issued}) == 66
    )
    return issued, keys, images


def main():
    os.umask(0o077)
    assert __debug__ and not (PUBLIC / "questions.json").exists()
    qs, keys, images = records(
        json.loads((ROOT / "proposed.json").read_bytes()), sources()
    )
    for h, raw in images.items():
        p = ROOT / (h + ".png")
        if p.exists():
            assert checked(p, h) == raw
        else:
            p.write_bytes(raw)
    code = [
        Path(__file__),
        Path("research/visual_desk/browser.py"),
        Path("research/visual_desk/nhc_panel.py"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    index = dict(
        documents=DOCUMENTS,
        reference=dump(ROOT / "keys.json", keys),
        readers=list(READERS),
        questions=qs,
        code={str(p): sha(p) for p in code},
    )
    print(len(qs), dump(PUBLIC / "questions.json", index))


if __name__ == "__main__":
    main()
