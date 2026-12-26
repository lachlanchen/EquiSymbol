"""Authenticate both genres and every answer path without consulting gold."""

from io import BytesIO
from collections import Counter
from zipfile import ZipFile
import sys
from PIL import Image

from equisymbol.visual_dialogue import prompt, print_run
from research.visual_dialogue import responses
from research.twin_print.seal import readable
from research.question_contrast.project import processor
from . import study as s, write
from .study import c

DETAIL = (
    "stop",
    "valid",
    "text",
    "feedback",
    "raw",
    "shapes",
    "visible",
    "size",
    "boundaries",
    "anonymous",
)


class Stored:
    """Expose the two glyph streams by content digest to the independent path reader."""

    def __init__(self, files):
        self.values = {
            c.digest(data) + ".eqg": data
            for k, data in files.items()
            if k.endswith(".eqg")
        }

    def read(self, name):
        return self.values[name]


def read_visual(zipin, row, used, q):
    stem = write.address(row)
    files = {}
    assert row["files"].keys() == set(write.PACK)
    for k in write.PACK:
        member = stem + "/" + k
        files[k] = zipin.read(member)
        assert member not in used and c.digest(files[k]) == row["files"][k]
        used.add(member)
    r = row["report"]
    assert r["instruction"] == write.extent.WHOLE and r["writer"] == row["arm"]
    assert r["layout"] == "provided" and r["spacing"] is not None
    assert [r["sheet"], r["shown"]] == q["hashes"][row["face"]][row["view"]]
    assert r["limit"] == 128
    rec = dict(
        limit=r["limit"],
        marks=row["files"]["decisions.eqg"],
        packet=row["files"]["answer.eqg"],
        record={k: r[k] for k in DETAIL},
    )
    out = responses.replay(Stored(files), rec, set())
    assert out.text == row["answer"] and out.stop == row["stop"]
    assert len(out.decisions) == row["steps"] and len(out.displayed.ink) == row["size"]
    assert (
        readable(out.text, out) == row["clear"] and r["positions"] == row["positions"]
    )
    with Image.open(BytesIO(files["answer.png"])) as canvas:
        assert print_run.recover(canvas, r["boxes"]) == out.displayed.ink


def read_typed(tok, doc, row, end):
    text = write.command(doc, row["q"])
    ids = prompt.script(tok, [text], [])
    finish = row["ids"][-1] in end
    body = row["ids"][:-1] if finish else row["ids"]
    answer = tok.decode(
        body, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    assert not set(body).intersection(end)
    assert list(ids) == row["input_ids"] and row["positions"] == len(ids)
    assert len(row["ids"]) == row["steps"] and row["stop"] == (
        "eos" if finish else "cap"
    )
    assert answer == row["answer"] and len(answer) == row["size"]
    assert row["clear"] == (bool(answer.strip()) and "\ufffd" not in answer)


def main(pin):
    tick = s.begin("sealed")
    result = s.read("reading", pin)
    bound = result["bindings"] | s.bind(
        s.path("reading"),
        s.R / "seal.py",
        "research/visual_dialogue/responses.py",
        "research/question_contrast/project.py",
        "research/twin_print/seal.py",
    )
    a = s.read("reproduction", result["source"])
    spec = s.read("reservation", a["reservation"])
    pages = list(c.consume(s.PAGES, spec["files"][s.PAGES.name]))
    queries = list(write.queries(pages, result["chosen"]))
    assert result["documents"] == len(pages) and len(queries) == result["calls"]
    role = result["recursive"]
    assert role == c.digest(
        c.orjson.dumps(
            [result["bindings"], result["selection"], result["decoder"], queries],
            option=c.orjson.OPT_SORT_KEYS,
        )
    )
    tokenizer = processor().tokenizer
    compact = []
    expected = set()
    for i, m in zip(range(0, len(queries), s.BLOCK), result["parts"], strict=True):
        folder = write.PARTS / f"{i:05d}"
        desc, rows = write.restore_sample(folder, role, queries[i : i + s.BLOCK])
        assert m == desc and m["start"] == i
        used = set()
        with ZipFile(folder / "pictures.zip") as opened:
            for r in rows:
                doc = pages[r["i"]]
                assert r["seconds"] > 0 and 0 < r["steps"] <= 128
                assert r["steps"] == 128 or r["stop"] in (*c.STOP, "eos")
                if r["arm"] == "text":
                    read_typed(tokenizer, doc, r, result["decoder"])
                else:
                    read_visual(opened, r, used, doc["prompts"][r["q"]])
                compact.append(
                    {
                        k: v
                        for k, v in r.items()
                        if k not in ("input_ids", "ids", "report")
                    }
                )
                assert write.address(r) not in expected
                expected.add(write.address(r))
            assert used == set(opened.namelist()) and len(used) == len(
                opened.namelist()
            )
    assert len(compact) == len(queries)
    assert abs(sum(v["seconds"] for v in compact) - result["warm_s"]) < 1e-5
    h = c.rows(s.LEDGER, compact)
    s.publish(
        "sealed",
        tick,
        bound,
        chosen=result["chosen"],
        reservation=a["reservation"],
        verified=True,
        documents=len(pages),
        ledger=h,
        reading=pin,
        calls=len(compact),
        genres=Counter(r["genre"] for r in compact),
        counts=Counter(r["arm"] for r in compact),
        labels_read=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
