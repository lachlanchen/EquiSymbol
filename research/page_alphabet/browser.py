"""Verify the Page writer on public atlas material and in a second turn.

Only the six designated public requests may leave the private run directory.
These demonstrations are separate from the predeclared evaluation.
"""

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image

from radial.stream_folio import png
from equisymbol.visual_dialogue import atlas_book, print_run, reading, volume
from research.visual_dialogue import common as c
from . import study as s

SAMPLES = ("oracle", "bronze", "sun", "sun2", "horse", "horse2")
REST = ("horse3", "horse4", "origin", "origin2", "ordinary", "later")


def digest(b):
    return sha256(b).hexdigest()


def checked_files(root, data, name, atlas, weights, verified):
    """Fail closed on every non-public or unmatched original."""
    case = data[name]
    folder = root / name
    answer = json.loads((folder / "turn.json").read_bytes())["answer"]
    t = answer["trace"]
    assert not case["shelf"] and case["arm"] == answer["arm"] == "Page"
    assert t["alphabet"]["frame"] == "page"
    assert t["alphabet"]["weights"] == weights
    assert t["alphabet"]["evaluation"] == verified
    record = dict(
        arm="page",
        question=case["question"],
        status=answer["status"],
        stop=answer.get("stop"),
        seconds=case["elapsed"],
        fallback=t["alphabet"]["fallback"],
    )
    files = {}
    if "stream" not in answer:
        assert t["sheet"] is None and answer["status"] != "opened"
        return record, files

    sheet = t["sheet"]
    assert sheet["kind"] == "book" and sheet["edition"] == "commons"
    key = sheet["title"]
    assert key == answer["title"]["text"]
    table, omit = volume.table(atlas, atlas.lookup(key))
    assert not omit and json.loads(json.dumps(table.records())) == sheet["entries"]
    page = png(table.render()[0])
    assert page == (folder / "paper.png").read_bytes() == b64decode(answer["sheet"])
    files["paper.png"] = page
    body = b64decode(answer["stream"])
    image = b64decode(answer["png"])
    assert image == (folder / "answer.png").read_bytes()
    assert body == (folder / "answer.eqg").read_bytes()
    assert digest(body) == case["response"]
    cells = reading.opaque(body)
    assert cells.fingerprint == answer["hash"]
    with Image.open(BytesIO(image), formats=["PNG"]) as im:
        assert print_run.recover(im, t["answer"]["boxes"]) == cells
    files.update({"answer.png": image, "answer.eqg": body})
    ids = []
    quotes = []
    for a in answer["aligned"]:
        i = a["number"] - 1
        assert 0 <= i < len(table.rows)
        g = table.rows[i]
        assert cells.cells[a["cell"]] == g.ink and a["digest"] == g.ink.digest
        ids.append(a["cell"])
        quotes.append(g.record())
    assert ids == sorted(set(ids))
    record.update(
        png=digest(image),
        marks=len(cells),
        entry=key,
        packet=digest(body),
        transcript=answer["text"],
        pictures=quotes,
        placement=ids,
    )
    if "drawings" in answer:
        drawings = b64decode(answer["drawings"])
        assert drawings == (folder / "drawings.eqg").read_bytes()
        selected = reading.opaque(drawings)
        assert selected.cells == tuple(cells.cells[i] for i in ids)
        files["drawings.eqg"] = drawings
        if name == "oracle":
            reply = json.loads((folder / "next.json").read_bytes())["answer"]
            assert reply["arm"] == "observe"
            second = b64decode(reply["stream"])
            after = reading.opaque(second)
            assert after.cells[: len(ids)] == selected.cells
            assert after.fingerprint == reply["hash"]
            files["again.eqg"] = second
            files["again.png"] = b64decode(reply["png"])
            files["next.png"] = (folder / "next.png").read_bytes()
            record["read_again"] = dict(
                response=digest(second),
                cells_preserved=len(ids),
                stop=reply["stop"],
                transcript=reply["text"],
            )
    if name in SAMPLES[:2]:
        files["view.png"] = (folder / "view.png").read_bytes()
    return record, files


def main(pin, run, expected):
    if not (__debug__ and Path(run).name == run and run.startswith("alpha-live")):
        raise ValueError("Use the unoptimised interpreter and local run name")
    start = s.begin("browser")
    use = s.read("use", pin)
    verified = use["recount"]
    replay = s.read("recount", verified)
    fit = s.path("fit-page")
    weights = s.read("fit-page", replay["bindings"][str(fit)])["weights"]
    inputs = c.HOME / run
    src = (inputs / "results.json").read_bytes()
    assert digest(src) == expected
    data = json.loads(src)
    assert tuple(data) == SAMPLES + REST
    assert all(data[key]["shelf"] for key in REST[:4])
    assert all(data[key]["arm"] == "original" for key in REST[-2:])
    assert (c.HOME / "probe_alphabet.py").read_bytes() == (
        s.R / "probe.py"
    ).read_bytes()
    state = {}
    images = {}
    atlas = atlas_book.Atlas()
    for name in SAMPLES:
        state[name], payload = checked_files(
            inputs, data, name, atlas, weights, verified
        )
        images.update({Path(name) / k: v for k, v in payload.items()})
        print(
            name,
            state[name].get("entry"),
            [k["field"] for k in state[name].get("pictures", [])],
        )
    out = s.A / "browser"
    out.mkdir()
    for path, raw in images.items():
        dest = out / path
        dest.parent.mkdir(exist_ok=True)
        with dest.open("xb") as writable:
            writable.write(raw)
    bound = c.pins(
        [
            s.R / "browser.py",
            s.R / "probe.py",
            s.path("use"),
            s.path("recount"),
            fit,
            s.A / "protocol.md",
            "equisymbol/writing_table.py",
            "equisymbol/learned_marks.py",
            "equisymbol/ilm_ui/alphabet.js",
            "docs/forms.html",
            *[out / k for k in images],
        ]
    )
    s.publish(
        "browser",
        start,
        bound,
        use=pin,
        recount=verified,
        weights=weights,
        run=expected,
        total=len(data),
        examples=len(state),
        samples=state,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
