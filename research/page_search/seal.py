"""Read every path, certificate, rank and emitted physical mark before references."""

from collections import Counter
from zipfile import ZipFile
import sys

from research.ink_prediction import emit
from research.visual_dialogue import common as c, prepare, responses
from research.question_contrast.project import processor
from . import study as s, write, rank

from equisymbol.visual_dialogue import page_search as p


def cross(poly, n, width):
    scores = poly["scores"]
    best = max(range(n), key=scores.__getitem__)
    assert len(scores) == n and all(isinstance(x, int) for x in scores)
    assert best == poly["winner"]
    return len(poly["path"]) == width


def ranks(search):
    dims = {q["pair"]: q for q in search["sizes"]}
    previous = 0
    libraries = {kind: [] for kind in s.FAMILIES}
    assert sorted(dims) == list(range(320))
    for row in search["sizes"]:
        assert row["offset"] == previous
        previous += 8 * row["sizes"][0]
        libraries[row["library"]].append(row)
    assert (
        previous
        == search["bytes"]["packed"]
        == c.check(rank.INDEX, search["index"]).stat().st_size
    )
    out = {}
    for r in c.consume(rank.LEDGER, search["ledger"]):
        i, j = r["pair"], r["slot"]
        src = dims[i]
        lib = libraries[src["library"]]
        assert (
            lib[r["index"]] == src
            and lib[(r["index"] + 1) % len(lib)]["pair"] == r["donor"]
        )
        assert j in (0, 1) and (i, j) not in out
        for mode in s.READERS:
            active = dims[r["donor"]] if mode == "other" else src
            assert cross(r[mode], len(lib), active["sizes"][1 + j])
            size = lib[r[mode]["winner"]]["sizes"][0]
            assert all(0 <= x < size for x in r[mode]["path"])
        z = r["certificate"]
        assert z == p.certificate(
            r["dense"]["scores"], r["packed"]["scores"], z["u"], z["v"]
        )
        out[i, j] = r
    assert len(out) == 640
    for (_, j), r in out.items():
        assert r["other"] == out[r["donor"], j]["packed"]
    return out


def replay(info):
    search = s.read("rank", info["rank"])
    results = ranks(search)
    replies = info["replies"]
    folder = write.DIRECTORY
    with prepare.Planes("panel", s.old.REPLAY) as a:
        data = write.Search(search, a, processor().tokenizer)
    batch = write.batches(data)
    emit.validate(replies, batch, 0, info["rank"])
    paths = replies["files"]
    seen = set()
    out = {}
    source = iter(c.consume(folder / emit.ITEMS, paths[emit.ITEMS]))
    with ZipFile(c.check(folder / emit.PACKETS, paths[emit.PACKETS])) as archive:
        for j, group in enumerate(batch):
            for call in group:
                rec = next(source)
                entry = data.turns[call.i]
                assert emit.address(entry, call, j) == {
                    k: v
                    for k, v in rec.items()
                    if k not in ("record", "marks", "packet")
                }
                responses.replay(archive, rec, seen)
                key = entry["pair"], entry["slot"]
                assert key not in out
                out[key] = (entry, rec)
        assert (
            next(source, None) is None and len(out) == 640 and set(out) == set(results)
        )
        assert set(archive.namelist()) == {k + ".eqg" for k in seen}
        assert len(seen) == replies["assets"] == len(archive.infolist())
    return results, out


def main(pin):
    t = s.begin("sealed")
    record = s.read("write", pin)
    bound = record["bindings"] | s.bind(s.path("write"), s.R / "seal.py")
    cases, answers = replay(record)
    s.publish(
        "sealed",
        t,
        bound,
        write=pin,
        rank=record["rank"],
        cases=len(cases),
        paths=len(cases) * len(s.READERS),
        stops=dict(Counter(x[1]["record"]["stop"] for x in answers.values())),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
