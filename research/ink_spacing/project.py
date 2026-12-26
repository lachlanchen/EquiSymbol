"""Serialize the original segments into the writer's own visual alphabet."""

from collections import Counter
from functools import lru_cache
import os
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink, ink_spacing, prompt, reading
from research.visual_dialogue import common as c, prepare, responses
from research.question_contrast.project import processor
from research.reading_field import fetch
from . import study as s

FOLDER = s.W / "inputs"
LEDGER = "turns.jsonl.gz"
SHEETS = "sheets.zip"
BLOB = "surfaces"


def sources():
    items = [x for x in c.roster(s.PANEL) if x["task"] == "wmt22"]
    assert (
        len(items)
        == len({x["id"] for x in items})
        == len({x["family"] for x in items})
        == 429
    )
    assert Counter(x["subset"] for x in items) == {"en-zh": 178, "zh-en": 251}
    assert all(x["question"] == c.TRANSLATE[x["subset"][-2:]] for x in items)
    return items


def donors(items):
    result = {}
    for lang in s.DIRECTIONS:
        ids = [i for i, t in enumerate(items) if t["subset"] == lang]
        result.update(zip(ids, ids[1:] + ids[:1], strict=True))
    return result


def rgb(src):
    bg = Image.new("RGB", src.size, "white")
    bg.paste(src, mask=src.getchannel("A"))
    return bg


def construct(items, bank, z):
    stored = set()

    def add(data, ext):
        h = c.digest(data)
        key = h + ext
        if key not in stored:
            z.writestr(key, data, compress_type=ZIP_DEFLATED)
            stored.add(key)
        return h

    def make(pic, question):
        record = bank.plane(pic, prompt.PAGE)
        return bank.turn([None, question], [record])

    pending = []
    for i, x in enumerate(items):
        packet = Carrier.make(lexicon(), reading.spelled(x["page"]))
        cells = reading.opaque(packet.payload)
        surface = reading.channel(cells)
        assert packet.ink == cells and len(cells) > 0
        tags = {}
        forms = {}
        for key in ("default", "grid", "close", "typeset"):
            if key == "default":
                picture = ink.snapshot(cells)
                visible = picture
                proof = None
            elif key == "typeset":
                picture = surface.picture()
                visible = picture
                proof = None
            else:
                visible, proof = ink_spacing.display(cells, close=key == "close")
                picture = rgb(visible)
                after = ink_spacing.recover(visible, proof["cells"])
                assert (
                    after == cells
                    and Carrier.make(lexicon(), after).payload == packet.payload
                )
            meta = make(picture, x["question"])
            (v,) = meta["planes"]
            tags[key] = {
                "png": add(png(visible), ".png"),
                "size": visible.size,
                "n": v["n"],
            }
            if proof:
                assert v["n"] == proof["positions"] and tuple(v["grid"]) == (
                    1,
                    visible.height // 16,
                    visible.width // 16,
                )
                tags[key]["cuts"] = add(c.orjson.dumps(proof), ".json")
            forms[key] = meta
        pending.append(
            dict(
                row=i,
                id=x["id"],
                subset=x["subset"],
                family=x["family"],
                genre=x["genre"],
                task=x["task"],
                source=add(packet.payload, ".eqg"),
                cells=len(cells),
                fingerprint=cells.fingerprint,
                typeset_changed=surface.visual() != cells,
                images=tags,
                variants=forms,
            )
        )
        if (i + 1) % 100 == 0:
            print("constructed", i + 1, flush=True)
    for i, j in donors(items).items():
        pending[i]["donor"] = j
        pending[i]["variants"]["exchange"] = pending[j]["variants"]["close"]
        pending[i]["images"]["exchange"] = pending[j]["images"]["close"]
        assert i != j and items[i]["question"] == items[j]["question"]
    return pending


def schedule(turns):
    queue = [
        responses.Call(i, key, 256, len(t["variants"][key]["ids"]))
        for i, t in enumerate(turns)
        for key in s.VIEWS
    ]
    assert len(queue) == s.TOTAL and max(q.n for q in queue) <= responses.MAX_POSITIONS
    queue.sort(key=lambda x: x.n)
    batches = []
    group = []
    for q in queue:
        if group and (
            len(group) == responses.SLOTS
            or (len(group) + 1) * q.n > responses.MAX_POSITIONS
        ):
            batches.append(tuple(group))
            group = []
        group.append(q)
    if group:
        batches.append(tuple(group))
    return batches


def summary(turns):
    out = {}
    for lang in s.DIRECTIONS:
        rows = [t for t in turns if t["subset"] == lang]
        out[lang] = dict(
            documents=len(rows),
            cells=sum(r["cells"] for r in rows),
            reprinted=sum(r["typeset_changed"] for r in rows),
            positions={k: sum(r["images"][k]["n"] for r in rows) for k in s.VIEWS},
            prompts={
                k: sum(len(r["variants"][k]["ids"]) for r in rows) for k in s.VIEWS
            },
        )
    return out


def main():
    t = s.begin("data")
    items = sources()
    bound = s.bind(
        s.R / "project.py",
        *prepare.CODE,
        fetch.PATH,
        c.R / "responses.py",
        "research/question_contrast/project.py",
        "research/reading_field/fetch.py",
    )
    if FOLDER.exists():
        raise FileExistsError(FOLDER)
    with TemporaryDirectory(dir=s.W) as tmp:
        from pathlib import Path

        out = Path(tmp) / "planes"
        out.mkdir()
        with (out / BLOB).open("xb") as f, ZipFile(out / SHEETS, "x") as z:
            bank = prepare.Store(processor(), f)
            turns = construct(items, bank, z)
        seq = schedule(turns)
        files = {
            LEDGER: c.rows(out / LEDGER, turns),
            SHEETS: c.sha(out / SHEETS),
            BLOB: c.sha(out / BLOB),
        }
        c.verify(bound)
        out.rename(FOLDER)
    s.publish(
        "data",
        t,
        bound,
        files=files,
        panel=s.PANEL,
        documents=len(items),
        cases=sum(map(len, seq)),
        groups=len(seq),
        schedule=responses.order(seq),
        summary=summary(turns),
        surfaces=len(bank.catalog),
        raw=bank.raw,
    )


class Cache(prepare.Planes):
    def __init__(self, record):
        self.turns = list(c.consume(FOLDER / LEDGER, record["files"][LEDGER]))
        self.path = c.check(FOLDER / BLOB, record["files"][BLOB])
        self.sheets = c.check(FOLDER / SHEETS, record["files"][SHEETS])
        self.seq = schedule(self.turns)
        assert (
            responses.order(self.seq) == record["schedule"]
            and summary(self.turns) == record["summary"]
        )
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=16)(self._uncached)


if __name__ == "__main__":
    main()
