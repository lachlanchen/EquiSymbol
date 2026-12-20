"""Reopen the sixteen authored question pairs from the automatic browser run.

Only impressions of the four project-authored notes enter this publication.
The screenshots are browser captures. Both response files are original
members of the recorded download. No grade or edit enters the reader.
"""

import sys
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory

from research.sight import examples
from research.visual_dialogue import common as c, interact
from equisymbol.visual_dialogue import exchange
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import choose as d

ROOT = d.E / "notes"


def extract(pin):
    start = c.start()
    proof = c.read(d.E / "browser.json", pin)
    seen = set()
    records = []
    assert not ROOT.exists()
    with TemporaryDirectory(dir=d.E) as tmp:
        dest = Path(tmp) / "notes"
        dest.mkdir()
        for entry in proof["rows"]:
            if entry["section"] != "notes":
                continue
            key = entry["key"]
            _, name, v, j = key.split("-")
            page, question, word, target = examples.sources(name, int(v), int(j))
            slot = name, v, j
            assert slot not in seen
            seen.add(slot)
            receipt = d.W / "interactive" / (key + ".zip")
            c.check(receipt, entry["archive"])
            with ZipFile(receipt) as z:
                record = c.orjson.loads(z.read("reply.json"))
                assert (
                    record["model"]["model"] == "untouched"
                    and record["model"]["adapter"] is None
                )
                assert record["question"]["image"] == interact.image(question)
                assert record["page"]["image"] == interact.image(page)
                pkt = z.read("answer.eqg")
                assert c.digest(pkt) == entry["packet"]
                actual = Carrier.receive(lexicon(), pkt)
                assert actual.ink.fingerprint == record["answer"]["visible"]
                assert not actual.corrections
                preview = z.read("answer.png")
                assert preview == exchange.preview(actual.ink)
                assert record["answer"]["stop"] == entry["stop"]
                answer = record["answer"]["text"]
                assert (record["answer"]["valid"] and answer == target) == entry[
                    "exact"
                ]
                material = {
                    "page.png": page,
                    "question.jpg": question,
                    "answer.png": preview,
                    "answer.eqg": pkt,
                }
                if j == "0" and name in ("train", "umbrella"):
                    material["browser.png"] = (receipt.with_suffix(".png")).read_bytes()
            path = dest / key
            path.mkdir()
            for f, data in material.items():
                (path / f).write_bytes(data)
            records.append(
                dict(
                    example=key,
                    question=word,
                    reference=target,
                    answer=answer,
                    screen_action=entry["decision"]["action"],
                    exact=entry["exact"],
                    stop=entry["stop"],
                    model=record["model"]["source"],
                    revision=record["model"]["revision"],
                    download=entry["archive"],
                    files={k: c.digest(v0) for k, v0 in material.items()},
                )
            )
        assert len(records) == 16
        print(
            "notes",
            c.save(
                dest / "index.json",
                dict(browser=pin, examples=records, cost=c.cost(start)),
            ),
        )
        dest.rename(ROOT)


if __name__ == "__main__":
    extract(*sys.argv[1:])
