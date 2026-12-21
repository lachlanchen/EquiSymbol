from collections import defaultdict
from types import SimpleNamespace
from io import BytesIO

import numpy as np
import pytest
import torch
from PIL import Image

from research.diagram_coupling import study as s, emit as e, series, deck
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import (
    diagram_coupling as d,
    diagram_reader as t,
    prompt,
)
from test_diagram_coupling_memory import small


class Alphabet:
    def encode(self, text, add_special_tokens=False):
        if isinstance(text, list):
            return text
        return [ord(x) - 33 if ord(x) > 32 else 220 for x in text]

    def apply_chat_template(self, turns, **kwargs):
        prefix = [13]
        for item in turns[0]["content"]:
            if item["type"] == "image":
                prefix.extend([151652, prompt.IMAGE_ID, 151653])
            else:
                prefix.extend(self.encode(item["text"]))
        return prefix + [8]


def material(value):
    buf = BytesIO()
    Image.new("RGB", (90, 100), (value, 80, 91)).save(buf, format="PNG")
    return dict(
        image=dict(bytes=buf.getvalue()),
        question=f"Read the number {value}.",
        options=["one", "two", "three", "four"],
    )


def plane(proc, image, budget):
    signal = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32)
    plane = torch.from_numpy(signal.flatten()).repeat(24).reshape(16, 1536) / 255
    return prompt.Plane(plane, (1, 4, 4))


def example(monkeypatch, tmp_path):
    torch.manual_seed(34)
    monkeypatch.setattr(s, "N", 3)
    monkeypatch.setattr(e, "DIR", tmp_path)
    monkeypatch.setattr(series, "N_CHECK", 2)
    monkeypatch.setattr(d.f, "plane", plane)
    inputs = [material(i) for i in (10, 10, 39)]
    roster = deck.link(
        [
            deck.assemble(x, i, defaultdict(set), lambda k, t: None)
            for i, x in enumerate(inputs)
        ]
    )
    rows = c.orjson.loads(c.orjson.dumps(roster))
    reader = t.Reader(small(), SimpleNamespace(tokenizer=Alphabet()))
    return reader, rows, inputs


def test_course_and_recovery(monkeypatch, tmp_path):
    reader, rows, inputs = example(monkeypatch, tmp_path)
    report = e.issue(reader, "ink", rows, inputs, "a")
    assert report["tally"] == dict(
        calls=12, pages=2, questions=36, full_singletons=24, service_decisions=8
    )
    assert report["positions"]["computed"] < report["positions"]["unpadded_full"]
    assert report["positions"]["visual"] < report["positions"]["visual_full"]
    for name in ("blocks", "ledger"):
        assert e.issue(reader, "ink", rows, inputs, "a")[name] == report[name]
    with pytest.raises(ValueError):
        e.issue(reader, "ink", rows, inputs, "wrong")
    batches = e.blocks(series.schedule(rows, "ink"), "ink", "a", report["blocks"])
    for x in batches:
        compared = {
            (z["row"], v): a
            for z in x["calls"]
            for v, a in zip(z["views"], z["measurements"])
        }
        for single in x["single"]:
            for tag, obs in zip(single["views"], single["measurements"]):
                normal = compared[single["row"], tag]
                assert normal["raw"] == obs["raw"]
                np.testing.assert_allclose(
                    normal["utilities"], obs["utilities"], atol=1e-6
                )
    e.block("ink", 0).write_bytes(b"{}")
    with pytest.raises(ValueError):
        list(e.blocks(series.schedule(rows, "ink"), "ink", "a", report["blocks"]))
