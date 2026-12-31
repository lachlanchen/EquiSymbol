"""Rebuild every marginal and read every emitted answer before matching a reference."""

from collections import Counter
from zipfile import ZipFile
import sys

import numpy as np
from equisymbol import number_places as g
from equisymbol.paragraph_reader import PASS
from equisymbol.visible_reply import Carrier
from radial.stream_folio import Folio
from radial.ilm.tokens import lexicon

from . import study as s
from .study import c


def verify_blob(z, k):
    raw = z.read(k)
    assert c.digest(raw) == k
    return raw


class Pictures:
    def __init__(self, z):
        self.z = z
        self.count = Counter()
        self.known = {}

    def check(self, record):
        k = record["packet"]
        if k in self.known:
            assert record == self.known[k]
            return
        self.known[k] = record
        self.count["responses"] += 1
        packet = Carrier.receive(lexicon(), verify_blob(self.z, k))
        picture = Folio.read(verify_blob(self.z, record["png"])).strip_labels()
        assert packet.ink == picture and len(picture) == record["marks"]
        assert picture.fingerprint == record["fingerprint"] and not packet.corrections
        words = None if packet.unidentified else "".join(packet.characters)
        assert words == record["text"]


def compute(raw, points, at, quote, branch):
    """Independent enumeration. Each pair has one address i*n+j."""
    n = len(points)
    values = [x[2] for x in points]
    v = np.frombuffer(raw, "<f8")
    assert len(v) == 21 + 2 * n + 2 * n * n and np.isfinite(v).all() and v.min() >= 0
    assert 0 <= quote <= branch[0] <= 1 and abs(sum(branch) - 1) < 2e-5
    ends = np.cumsum([0, 21, n, n, n * n, n * n])
    for i, (a, b) in enumerate(zip(ends[:-1], ends[1:])):
        assert abs(v[a:b].sum() - branch[i + 1]) < 3.0e-6
    answer = []
    for j in range(21):
        answer.append((v[j], 1, j, j * 10**6, ()))
    for op in (2, 3):
        for j, x in enumerate(values):
            mass = v[ends[op - 1] + j]
            if op == 3 and x > 100000000:
                assert mass == 0
                continue
            answer.append((mass, op, j, x if op == 2 else 100000000 - x, (j,)))
    for op in (4, 5):
        a = v[ends[op - 1] : ends[op]].reshape(n, n)
        assert np.all(np.tril(a) == 0)
        for i, x in enumerate(values):
            for j in range(i + 1, n):
                y = values[j]
                answer.append(
                    (a[i, j], op, i * n + j, x + y if op == 4 else abs(x - y), (i, j))
                )
    assert abs(branch[0] + sum(x[0] for x in answer) - 1) < 2.0e-5
    out = {}
    for run in PASS:
        allowed = [a for a in answer if run != "masked" or a[1] < 3]
        norm = branch[0] + sum(x[0] for x in allowed)
        if run == "single":
            top = max(allowed, key=lambda t: t[0])
            mass = top[0]
            aliases = 1
        else:
            score = Counter()
            for weight, _, _, result, _ in allowed:
                score[result] += float(weight)
            value = min(score, key=lambda t: (-score[t], t))
            group = [z for z in allowed if z[3] == value]
            top = max(group, key=lambda t: t[0])
            mass = score[value]
            aliases = len(group)
        if quote >= mass:
            aliases = 1
            mass = quote
            top = (quote, 0, at, None, ())
        out[run] = dict(
            kind=top[1],
            slot=top[2],
            value=top[3],
            operands=top[4],
            aliases=aliases,
            mass=mass / norm,
            witness=top[0] / norm,
        )
    return out


def verify(example, pictures, expected=None):
    if example.get("error"):
        assert example["view"] != "typed"
        return
    points = example["points"]
    check = compute(
        verify_blob(pictures.z, example["weights"]),
        points,
        example["at"],
        example["quote"],
        example["branches"],
    )
    for k, guess in check.items():
        logged = example["answers"][k]
        assert all(guess[t] == logged[t] for t in ("kind", "slot", "value", "aliases"))
        assert abs(guess["mass"] - logged["mass"]) < 1.0e-10
        assert abs(guess["witness"] - logged["witness_mass"]) < 1.0e-10
        assert (
            logged["stop"] == "complete"
            and logged["operation"] == g.NAMES[guess["kind"]]
        )
        pictures.check(logged["output"])
        items = logged["operands"]
        for f in items:
            pictures.check(f["source"])
            pictures.check(f["read"])
        if guess["kind"] == 0:
            index, length = divmod(guess["slot"], 96)
            assert (
                len(items) == 1
                and items[0]["start"] == index
                and items[0]["stop"] == index + length + 1
            )
            assert logged["output"] == items[0]["read"]
        else:
            required = [points[i] for i in guess["operands"]]
            assert [[t["start"], t["stop"], t["units"]] for t in items] == required
            assert g.reference(logged["output"]["text"]) == guess["value"]
        if expected is not None:
            for item in items:
                assert item["source"] == item["read"]
                ink = Folio(
                    tuple(
                        lexicon().alphabet.spelling.cell(ch)
                        for ch in expected[item["start"] : item["stop"]]
                    )
                ).strip_labels()
                assert ink.fingerprint == item["read"]["fingerprint"]


def main(*pins):
    assert __debug__
    clock, b = s.begin(
        "freeze",
        s.R / "seal.py",
        s.path("panel"),
        *[s.path("read-" + arm) for arm in s.ARMS],
    )
    records = {}
    roster = {}
    size = 0
    for j, (arm, pin) in enumerate(zip(s.ARMS, pins, strict=True)):
        doc = s.read("read-" + arm, pin)
        assert doc["verified"] and doc["earlier"] == list(pins[:j])
        if j == 0:
            together = doc["panel"]
            first = s.read("panel", together)
            for k in first["files"]:
                s.file(first, k)
            rows = list(s.rows(first, "dev/inputs.gz"))
            photos = list(s.rows(first, "dev/pictures.gz"))
        assert doc["panel"] == together and doc["fit"] == first["fits"][arm]
        for k in doc["files"]:
            s.file(doc, k)
        counts = Counter()
        prefix = "read-" + arm + "/"
        with ZipFile(s.file(doc, prefix + "drawings.zip")) as z:
            assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
            pictures = Pictures(z)
            for i, (x, expected) in enumerate(
                zip(s.rows(doc, prefix + "typed.gz"), rows, strict=True)
            ):
                assert (x["i"], x["key"], x["id"], x["view"]) == (
                    i,
                    expected["key"],
                    expected["id"],
                    "typed",
                )
                verify(x, pictures, expected["passage"])
                counts["typed"] += 1
                if not i % 2048:
                    print(arm, i, flush=True)
            expected_rows = ((t, v) for t in photos for v in ("pictured", "displaced"))
            for x, (y, run) in zip(
                s.rows(doc, prefix + "photos.gz"), expected_rows, strict=True
            ):
                assert all(x[k] == y[k] for k in ("i", "id", "key", "question"))
                assert (
                    x["view"] == run
                    and x["page"] == y["page" if run == "pictured" else "donor"]
                )
                verify(x, pictures)
                counts[run] += 1
                if x.get("error"):
                    counts[run + "_failed"] += 1
            assert len(pictures.known) == doc["drawings"]
            counts["packets"] = len(pictures.known)
            counts["files"] = len(z.namelist())
        records[arm] = dict(counts)
        roster[arm] = pin
        size += doc["size"]
        assert counts["typed"] == len(rows) == 9536 and counts["pictured"] == counts[
            "displaced"
        ] == len(photos)
    total = sum(p.stat().st_size for p in s.W.rglob("*") if p.is_file())
    assert total < 8 << 30
    s.finish(
        "freeze",
        clock,
        b,
        verified=True,
        panel=together,
        outputs=roster,
        counts=records,
        emitted_bytes=size,
        size=total,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
