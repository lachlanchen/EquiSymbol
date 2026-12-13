"""Check archived output from the loopback desk, independently of its network.

The archive contains five NDJSON responses from the read and replace
experiment. Keep these responses private since they bind original work.
"""

from __future__ import annotations

import argparse
from base64 import b64decode
import hashlib
import json
import math
from pathlib import Path
import struct
from PIL import Image

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_exchange import loads
from radial.stream_folio import png
from radial.stream_raster import Tiles
from radial.stream_tape import Joint

SCRIPTS = [
    "radial/desk/desk.js",
    "radial/desk/index.html",
    "radial/desk/desk.css",
    "radial/stream_desk.py",
    "radial/stream_visible_law.py",
    "radial/stream_visible_decode.py",
    "radial/stream_visible_desk.py",
    "research/verify_stream_visible_desk.py",
    "evidence/stream-v1/assistant/model.json",
    "evidence/stream-v1/desk/reading-room/index.json",
]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def key(w, h, b):
    return sha(struct.pack("<II", w, h) + b)


def check(folder, jpg):
    with Image.open(jpg) as im:
        change = key(*im.size, im.convert("RGBA").tobytes())
    joint = Joint(
        Alphabet.native(
            Spellings(Tiles.load()), StreamCodec.load(Path("models/glyph-stream/bytes.json"))
        )
    )
    out = {}
    replies = {}
    pages = {}
    for name in ("mountain2", "manual", "restore", "supplied", "substitution"):
        data = (folder / (name + ".ndjson")).read_bytes()
        base, *middle, r = map(json.loads, data.splitlines())
        assert base["event"] == "surface" and r["event"] == "result"
        assert r["choice"] == "reference" and r["status"] == "eos"
        trace = r["trace"]
        menu = r["menu"]
        answers = []
        saved = []
        for obj in [base["data"], r["pre"], r["output"]]:
            folio = joint.read(loads(b64decode(obj["eqg"]), joint)).cells
            assert folio.fingerprint == obj["fingerprint"]
            saved.append(folio)
            answers.append([key(g.width, g.height, g.rgba) for g in folio.cells])
        source, actions, shown = answers
        if name in ("mountain2", "manual", "restore"):
            assert saved[0].project() == "山怎么读？请展示甲骨文和金文的原图，并解释字源。"
        assert shown == actions
        assert len(middle) == len(trace["decisions"]) == len(trace["actions"])
        assert menu["edited"] == (name == "manual")
        index = 0
        physical = []
        pictures = []
        for u, (step, event) in enumerate(zip(trace["decisions"], middle, strict=True)):
            assert set(event) == {"event", "step", "marks", "boundary"} and event["event"] == "marks"
            assert event["step"] == u and event["boundary"] == step["end"]
            assert len(event["marks"]) == step["marks"]
            logs = []
            for v, t in enumerate(step["branches"]):
                frame = menu["frames"][index]
                assert frame["step"] == u and frame["local"] == v
                item = frame["chosen"]
                assert item == t["label"] and dict(frame["options"])[item] == t["logp"]
                if v < len(event["marks"]):
                    assert menu["images"][item] == event["marks"][v]
                    cell = saved[1].cells[len(physical)]
                    assert png(cell.visual(44)) == b64decode(event["marks"][v])
                    physical.append(item)
                    if step["end"] == "picture":
                        pictures.append(item)
                else:
                    assert v == step["marks"] and item == step["end"]
                logs.append(t["logp"])
                index += 1
            assert math.fsum(logs) == step["logp"]
        assert len(menu["frames"]) == index and actions == physical
        assert pictures == [trace["source"][i] for i in trace["addresses"]]
        if r.get("article"):
            art = joint.read(loads(b64decode(r["article"]["eqg"]), joint)).cells
            pages[name] = [g.digest for g in art.cells]
        else:
            pages[name] = source
        replies[name] = shown
        out[name] = dict(
            raw_hash=sha(data),
            input_hash=base["data"]["fingerprint"],
            output_hash=r["pre"]["fingerprint"],
            route=trace["route"],
            steps=len(middle),
            forks=index,
            painted=len(physical),
            edited=menu["edited"],
            reading=sha(r["raw"].encode()),
            stop=r["status"],
            pictures=pictures,
            seconds=r["seconds"],
            total=r["total"],
        )
    a, b, c, d, e = out.values()
    assert a["pictures"][0] != change and a["pictures"][1] == e["pictures"][1]
    assert e["pictures"] == [change, a["pictures"][1]]
    assert a["reading"] == c["reading"] == d["reading"] == e["reading"]
    assert a["output_hash"] == c["output_hash"] == d["output_hash"] != e["output_hash"]
    assert a["output_hash"] != b["output_hash"]
    assert pages["mountain2"] == pages["manual"] == pages["restore"] == pages["supplied"]

    def difference(rows):
        v = [
            j
            for j, (before, after) in enumerate(zip(rows["supplied"], rows["substitution"], strict=True))
            if before != after
        ]
        assert len(v) == 1 and rows["substitution"][v[0]] == change
        return v[0]

    return dict(
        version=1,
        files={k: sha(Path(k).read_bytes()) for k in SCRIPTS},
        example=sha(jpg.read_bytes()),
        incoming_rgba=change,
        requests=out,
        input_index=difference(pages),
        output_index=difference(replies),
        question_bytes=sha("山怎么读？请展示甲骨文和金文的原图，并解释字源。".encode()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures", type=Path)
    p.add_argument("replacement", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    data = check(a.captures, a.replacement)
    line = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if a.report.exists():
        assert a.report.read_text() == line
    else:
        a.report.write_text(line)
    print(data["input_index"], "to", data["output_index"], sha(line.encode()))
