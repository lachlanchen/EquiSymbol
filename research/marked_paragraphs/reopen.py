"""Replay the selected rows against their photographs and recover the readouts independently."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile
import numpy as np

from equisymbol.marked_paragraphs import measure as m
from equisymbol.letter_parts import camera
from equisymbol.paired_stream import PairedStrip
from equisymbol.studio_ink.typeset import literal
from research.ink_in_context import compose
from . import capture, observe, fit, freeze, study as s
from .study import c


def raw_score(key, activation, measures):
    if key == "local":
        return activation.scores.astype(float)
    mapping = measures[key]
    a, b = activation.heads.astype(float)
    features = a if key == "before" else b if key == "after" else b - a
    # Reorder operations. Centre the resulting logits rather than each input column.
    uncentred = np.sum(features * (mapping.weight / mapping.scale), axis=-1)
    return uncentred - uncentred.mean()


def check_logits(arm, choice, observation, weights):
    reference = raw_score(arm, observation, weights)
    gap = float(np.max(np.abs(reference - choice["values"])))
    p = int(np.argmax(reference))
    assert p == choice["index"] and gap <= 1e-9 and choice["stop"] == "one"
    assert np.isclose(
        choice["probability"], 1.0 / np.exp(reference - reference[p]).sum(), rtol=1e-9
    )
    if len(reference) > 1:
        second = max(v for i, v in enumerate(reference) if i != p)
        assert abs((reference[p] - second) - choice["margin"]) <= 1e-9
    else:
        assert choice["margin"] is None
    return gap


def recover(image, row, answer, marks, returns):
    key = answer["reply"]
    packet = returns.read(key + ".eqr")
    assert key == c.digest(packet)
    out = PairedStrip.loads(packet)
    pos = row["positions"][answer["index"]]
    assert len(out) == 1 and out.original == out.reading and answer["position"] == pos
    assert (
        out.original.cells[0] == marks.original.cells[pos] == marks.reading.cells[pos]
    )
    crop = row["cuts"][pos]
    assert (
        answer["box"]["rect"] == crop and answer["box"] == row["boxes"][answer["index"]]
    )
    x, y, r, b = crop
    g = out.original.cells[0]
    assert g.rgba == image.crop(crop).tobytes() and (g.width, g.height) == (
        r - x,
        b - y,
    )
    assert capture.block(crop, g) == answer["box"]
    return g.width * g.height


def review(doc, panel, answers, views, raw, records, reference, heads):
    keys = set()
    seen = set()
    data = Counter()
    deviation = 0.0

    def verified(key):
        keys.add(key)
        return capture.get(views, key)

    for row, feature in observe.read(doc):
        if row["role"] == "fit":
            continue
        n, v = row["n"], row["role"]
        question = panel[n]
        assert row["png"] == question["views"][v] and row["group"] == c.digest(
            question["key"]
        )
        source = question["source"]
        image = camera.picture(compose.get(raw[source], row["png"], source == "two"))
        data["photographs"] += 1
        if v == "plain":
            continue
        target = records[n, v]
        assert row["png"] == target["source"] and set(target["arms"]) == set(m.ALL)
        if row.get("source"):
            pair = verified(row["source"])
            data["cells"] += camera.witness(image, pair, row["cuts"])
            assert len(row["asked"]) == len(feature) == 2
            for i, key in enumerate(row["asked"]):
                assert verified(key) == literal(question["asks"][i])
                data["prompts"] += 1
        for k, turns in target["arms"].items():
            for i, (result, f) in enumerate(zip(turns, feature, strict=True)):
                data["decisions"] += 1
                if f is None:
                    assert result == dict(
                        status=row["status"], stop="abstain", reply=None
                    )
                    data[k + "_abstain"] += 1
                    continue
                assert (
                    result["source"] == row["source"]
                    and result["question"] == row["asked"][i]
                    and result["status"] == "selected"
                )
                deviation = max(deviation, check_logits(k, result, f, heads))
                data["area"] += recover(image, row, result, pair, answers)
                seen.add(result["reply"])
                data[k + "_issued"] += 1
        if data["photographs"] % 150 == 0:
            print(n, dict(data), flush=True)
    assert data["decisions"] == len(m.ALL) * 2376
    for k, v in reference.items():
        assert data[k + "_issued"] == v["returned"]
        assert data[k + "_abstain"] == v.get("abstain", 0)
    for archive, inventory in ((answers, seen), (views, keys)):
        assert {h + ".eqr" for h in inventory} == set(archive.namelist())
        assert len(inventory) == len(archive.namelist())
    return dict(
        worst_score_drift=deviation,
        ledger=data,
        distinct_replies=len(seen),
        packets=len(keys),
    )


def main(pin):
    t, b = s.begin(
        "reopen",
        s.R / "reopen.py",
        s.R / "freeze.py",
        s.R / "fit.py",
        s.R / "observe.py",
        s.R / "capture.py",
        c.check(s.path("freeze"), pin),
    )
    after = s.read("freeze", pin)
    opening = s.read("capture", after["capture"])
    values = s.read("observe", after["observed"])
    model = s.read("fit", after["fit"])
    assert values["capture"] == model["capture"] == after["capture"]
    assert model["observation"] == after["observed"]
    heads = {k: fit.restore(model, k) for k in m.FITTED}
    records = {(r["n"], r["role"]): r for r in s.rows(after, freeze.OUT)}
    assert set(records) == {(i, h) for i in range(594) for h in s.VIEWS}
    start = perf_counter()
    with compose.archive(s.SOURCE, "two") as first, compose.archive(
        s.SOURCE, "four.zip"
    ) as second, ZipFile(s.file(after, freeze.VIEWS)) as answers, ZipFile(
        s.file(opening, capture.BOOK)
    ) as views:
        result = review(
            values,
            capture.inputs(),
            answers,
            views,
            dict(two=first, four=second),
            records,
            after["totals"],
            heads,
        )
    result["seconds"] = perf_counter() - start
    print(result, flush=True)
    s.finish("reopen", t, b, freeze=pin, **result)


if __name__ == "__main__":
    main(*sys.argv[1:])
