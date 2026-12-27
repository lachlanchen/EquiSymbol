"""Recount from actual packets. Reconstruct the pictured-key law by an independent lattice."""

from itertools import permutations
import sys
import numpy as np
import torch

from . import study as s, write as w
from .study import c
from equisymbol.visual_dialogue.reading import opaque
from equisymbol.visual_dialogue import ink
from radial.stream_folio import Glyph


def lattice(p):
    # One extended blank-interleaved lattice per distinct spelling, no
    # reuse of parents or of the sparse model's sequence update.
    strings = [q for length in range(4) for q in permutations(range(1, 7), length)]
    ids = np.zeros((len(strings), 7), dtype=int)
    final = np.array([len(x) * 2 for x in strings])
    for i, q in enumerate(strings):
        ids[i, 1 : 2 * len(q) : 2] = q
    a = np.zeros_like(ids, dtype=np.float64)
    a[:, 0] = 1.0
    for t in p:
        f = a.copy()
        f[:, 1:] += a[:, :-1]
        f[:, 3::2] += a[:, 1:5:2]
        a = f * t[ids]
    which = np.arange(len(strings))
    values = a[which, final] + np.where(final > 0, a[which, final - 1], 0.0)
    return strings[int(values.argmax())], float(values.max()), 1 - float(values.sum())


def digests(path, meta):
    if "answer.eqg" not in meta["files"]:
        return []
    data = c.check(path / "answer.eqg", meta["files"]["answer.eqg"]).read_bytes()
    return [x.digest for x in opaque(data).cells]


def expected(entry, fields, book):
    pairs = []
    for field in fields:
        (item,) = [x for x in entry.pictures if x["stage"] == field]
        image = ink.photo(book.picture(item))
        q = Glyph.from_image(image)
        pairs.append(q.digest)
    return pairs


def ordered(photo, model):
    x = torch.tensor(s.m.strip(photo))[None]
    with torch.inference_mode():
        tensor = model.net(x)[0].double().numpy()
    logits = np.exp(tensor - tensor.max(axis=1, keepdims=True))
    x, p, left = lattice(logits / logits.sum(axis=1, keepdims=True))
    return [model.ids[v - 1] for v in x], p, left


def main(pin):
    t, b = s.begin(
        "audit",
        s.R / "audit.py",
        s.path("result"),
        s.A / "hits.jsonl.gz",
        s.M / "reader.safetensors",
        s.M / "reader.json",
        s.A / "proof.json",
        "research/formal/NamedDrawings.lean",
    )
    torch.set_num_threads(1)
    d = s.read("result", pin)
    a = s.read("answers", d["answers"])
    fit = s.read("fit", a["fit"])
    roster = s.read("reservation", s.read("data", fit["data"])["reservation"])
    assert c.read(s.A / "proof.json")["modules"]["research/formal/NamedDrawings.lean"][
        "source"
    ] == c.sha("research/formal/NamedDrawings.lean")
    book = s.atlas.Atlas()
    reader = s.m.Reader.load(s.M, pin=fit["package"])
    differences = []
    tally = {}
    seen = set()
    returned = 0
    for q, r, hit in zip(
        roster["queries"],
        c.consume(w.TRACE, a["rows"]),
        c.consume(s.A / "hits.jsonl.gz", d["hits"]),
        strict=True,
    ):
        i = q["index"]
        assert hit["index"] == r["index"] == i and i not in seen
        seen.add(i)
        h = roster["panel"][q["family"]]["head"]
        target = expected(book.entries[h], q["fields"], book)
        assert target == hit["expected"] and h == hit["heading"]
        path = w.OUTPUT / str(i)
        G = c.read(path / "general/reply.json", r["general"])
        actual = (G.get("sheet") or {}).get("title")
        images = digests(path / "general", G)
        answer = G.get("answer") or {}
        full = G.get("stop") in ("close", "stop") and G.get("complete")
        chosen = [images[t["cell"]] for t in answer.get("aligned", [])]
        status = {
            "general": bool(full and actual == h and chosen == target),
            "erased": bool(r["erased"]["cells"] == target),
        }
        returned += len(chosen)
        for name, z in r["outputs"].items():
            got = digests(path / name, z)
            returned += len(got)
            status[name] = (
                actual == h or name not in ("named", "greedy")
            ) and got == target
            assert got == hit["actions"][name]
        assert status == hit["hits"] and (h == actual) == hit["opened"]
        for field, key in [("primary", "normal"), ("serif", "serif")]:
            raw = c.check(s.BANK / f"{i}-{key}.png", q["files"][key])
            predicted, p, residual = ordered(ink.photo(raw.read_bytes()), reader)
            original = r["sequences"][field]
            assert (
                predicted == original["captions"]
                and (p > 0.5000000001) == original["confident"]
            )
            differences.append(
                max(abs(original["mass"] - p), abs(original["left_out"] - residual))
            )
        tally.setdefault((q["lang"], h), []).append(status)
    assert max(differences) < 1e-11 and len(seen) == a["observations"]
    passed = True
    measures = {}
    random = np.random.Generator(np.random.PCG64(s.SEED))
    sample = random.integers(0, d["families"], size=(10000, d["families"]))
    for lang, record in d["languages"].items():
        panel = [tally[lang, row["head"]] for row in roster["panel"]]
        assert all(len(pair) == 2 for pair in panel)
        both = {
            k: [int(pair[0][k] and pair[1][k]) for pair in panel]
            for k in record["scores"]
        }
        for k, scores in record["scores"].items():
            assert scores["both"] == sum(both[k])
            assert scores["hits"] == sum(row[k] for p in panel for row in p)
        delta = np.subtract(both["named"], both["general"])
        ci = np.percentile(delta[sample].sum(1) / len(panel), [2.5, 97.5])
        assert np.allclose(ci, record["contrast"]["interval"], atol=1e-14, rtol=0)
        passed = passed and ci[0] > 0
        measures[lang] = dict(
            contrast=ci.tolist(), both={k: sum(v) for k, v in both.items()}
        )
    assert d["improvement"] == bool(passed)
    s.publish(
        "audit",
        t,
        b,
        result=pin,
        observations=len(seen),
        lattices=len(differences),
        max_discrepancy=max(differences),
        images=returned,
        measures=measures,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
