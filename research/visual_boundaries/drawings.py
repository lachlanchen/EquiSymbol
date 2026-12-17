"""Separate physical book identities before sampling text or fitting a detector."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
import orjson
import numpy as np
from PIL import Image

from radial.stream_atlas import luminance, normalize
from research import stream_dialogue_panel as panel, stream_reply_illustrations as archive
from research.inline_reading import sources as s
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.glyph_law.inputs import bounds
from research.emit_stream_inline import receipt

PUBLIC = Path("evidence/stream-v1/visual-boundaries/")
LOCAL = Path(".local/stream-v1/visual-boundaries/")
RULE = "1310e9f2c65e358ac43f5b01171290c970ec0d70a6c988a82b52f2fa25521d3a"
PLAN = "ed368ff9294957aa29aa3083d97679a3229beace642a22ab43f90d5beb79d79d"
INLINE = "690705418c0bbd7433d3d863e37ed5048c70aa147e4b1623e870c39afdf56bd7"
TRAINING = "1ac3ae22ad649dc1b48c40fc0f579afaaf1713558b45fdb106062a65ecb3d761"
OUT = PUBLIC / "drawings.json"
FIT = LOCAL / "training.npz"
LIST = LOCAL / "selected.json"


def resized(a, side):
    return np.asarray(Image.fromarray(a).resize((side, side), Image.Resampling.LANCZOS))


def plane(g, side):
    return 255 - np.asarray(g.visual(side).convert("L"))


def key(z):
    return s.h(z.tobytes())


def digest(g):
    return key(normalize(luminance(g)))


def material():
    archive.material()
    labels = read(archive.HOME / "keys.json")
    raster = np.load(archive.HOME / "ink.npy", mmap_mode="r", allow_pickle=False)
    assert raster.shape == (len(labels), 48, 48)
    return labels, raster


def originals():
    """Only the distinct changes between the original and cyclic presentation are drawings."""
    joint = s.lexicon()[1]
    for entry in s.new.requests(s.SRC):
        a, b = (
            s.unpack(joint, entry["pages"][k]["wire"], entry["pages"][k]["page"]).cells
            for k in s.new.SHEETS
        )
        changed = [(j, u) for j, (u, v) in enumerate(zip(a, b, strict=True)) if u.digest != v.digest]
        assert len(changed) >= 2
        assert all(b[j].digest == g.digest for (j, _), (_, g) in zip(changed, changed[1:] + changed[:1]))
        yield entry, changed


SECOND = "a922b711b3fc6ab2add43186fc60b3d889271da0be295f21b467190f2da48ef0"
EXT = "edaa50a6ccc5dd32356e661db03696ef90acf125968aaa1ae9430c181f44a237"


def sources():
    for entry, changes in originals():
        yield entry["split"], entry["ordinal"], changes
    panel.exclude(SECOND)
    with panel.reader() as shelf:
        for i, item in enumerate(read(panel.KEY)):
            record = shelf.lookup(item["head"])
            assert panel.h(record.text()) == item["record"] and record.group == item["family"]
            glyphs = panel.views(shelf, panel.portfolio(record))
            assert (
                list(map(digest, glyphs)) == item["planes"]
                and [g.digest for g in glyphs] == item["images"]
            )
            yield "dialogue", i, list(enumerate(glyphs))


def recover(labels, raster):
    """Link an archive plane to its authenticated source edition when available."""
    slot = {v: i for i, v in enumerate(labels)}
    assert len(slot) == len(raster)
    originals = {}
    bodies = set()
    with panel.reader() as shelf, panel.PRIOR.open("rb") as rows:
        for raw in rows:
            x = orjson.loads(raw)
            if not any(d in slot and d not in originals for _, d, _ in x["images"]):
                continue
            page = shelf.lookup(x["head"])
            assert (
                page.head == x["head"] and page.group == x["group"] and panel.h(page.text()) == x["page"]
            )
            stages = {p["stage"]: p for p in panel.portfolio(page)}
            for stage, (_, d, k) in zip(x["order"], x["images"], strict=True):
                if d not in slot or d in originals:
                    continue
                obj = stages[stage]
                (g,) = panel.views(shelf, [obj])
                assert g.digest == d and s.h(shelf.picture(obj)) == k
                assert np.array_equal(normalize(luminance(g)), raster[slot[d]])
                originals[d] = g
                bodies.add(x["group"])
    return originals, len(bodies)


def identities(g):
    z = s.stamp(g)
    return (g.digest, digest(g), key(z), s.crop_key(z))


def training(g, i, raster, labels):
    if g is not None:
        return identities(g)
    z = raster[i]
    y = resized(z, 24)
    return labels[i], key(z), key(y), s.crop_key(y)


def main(rule):
    start = perf_counter()
    root = bounds(8, False)
    if (
        rule != RULE
        or sha(PUBLIC / "protocol.md") != RULE
        or sha(PUBLIC / "extension.md") != EXT
        or OUT.exists()
    ):
        raise ValueError("verify source registration")
    LOCAL.mkdir(exist_ok=True, parents=True)
    labels, raster = material()
    tab, groups = recover(labels, raster)
    print("raw atlas", len(tab), groups, round(perf_counter() - start, 2), flush=True)
    ids = [training(tab.get(d), i, raster, labels) for i, d in enumerate(labels)]
    fitsets = list(map(set, zip(*ids)))
    assert sha(s.OUT) == INLINE
    old = read(s.OUT)
    poses = list(load_rows(s.Y, old["placements"]))
    previous = {d for p in poses for d in p["book"]["original"]}
    assert len(previous) == 256
    catalog = []
    seen = {}
    for split, no, changes in sources():
        row = (split, no)
        for j, (pos, g) in enumerate(changes):
            sig = identities(g)
            if g.digest in previous:
                seen[g.digest] = sig
            catalog.append(((2 if split == "dialogue" else int(j >= 2)), row, pos, sig, g))
    assert set(seen) == previous
    held = list(map(set, zip(*seen.values())))
    assert set(t for p in poses for t in p["tiles"]) == held[2]
    shared = [len(a & b) for a, b in zip(held, fitsets)]
    print("portfolios", len(catalog), "shared", shared, flush=True)
    chosen = []
    stats = Counter()
    inventory = s.alphabet()
    # Python stable sort keeps portfolio order within the two passes.
    for more, row, pos, sig, g in sorted(catalog, key=lambda e: e[0]):
        stats["visited"] += 1
        if sig[3] is None:
            stats["white"] += 1
        elif any(x in h for x, h in zip(sig, held)):
            stats["held"] += 1
        elif any(x in h for x, h in zip(sig, fitsets)):
            stats["fit"] += 1
        elif sig[2] in inventory[0] or sig[3] in inventory[1]:
            stats["text"] += 1
        else:
            for x, h in zip(sig, held):
                h.add(x)
            chosen.append(dict(split=row[0], ordinal=row[1], position=pos, identities=sig))
            stats[["pair", "rest", "dialogue"][more]] += 1
            if len(chosen) == 512:
                break
    write(LIST, chosen)
    # Distinct measured planes and distinct trimmed stamps never cross calibration and fit.
    used = [set() for _ in held]
    chosen_ids = []
    for i, sig in enumerate(ids):
        if sig[3] is None:
            stats["train_white"] += 1
        elif any(x in h for x, h in zip(sig, held)):
            stats["train_held"] += 1
        elif any(x in h for x, h in zip(sig, used)):
            stats["train_repeat"] += 1
        else:
            for x, h in zip(sig, used):
                h.add(x)
            chosen_ids.append(i)
    parts = [(int(s.h(("boundaries/" + labels[i]).encode())[:8], 16) % 16 == 0) for i in chosen_ids]
    actual = [labels[i] in tab for i in chosen_ids]
    rendered = np.stack(
        [plane(tab[labels[i]], 48) if labels[i] in tab else raster[i] for i in chosen_ids]
    )
    np.savez(
        FIT,
        ids=np.asarray(chosen_ids),
        calibration=np.asarray(parts),
        raw=np.asarray(actual),
        original=rendered,
    )
    trained = np.array(parts)
    measures = dict(
        sources=len(labels),
        raw=len(tab),
        raw_groups=groups,
        reused_matches=shared,
        extra=len(chosen),
        fit=int(sum(~trained)),
        calibration=int(sum(trained)),
        raw_remaining=sum(actual),
        counts=dict(stats),
    )
    assert len(chosen) >= 256 and sum(parts) > 100 and sum(actual) > 1000
    write(
        OUT,
        dict(
            protocol=RULE,
            extension=EXT,
            extra=SECOND,
            archive=archive.ORIGINAL,
            earlier=INLINE,
            candidates=s.SRC,
            measures=measures,
            inputs={k: sha(k) for k in ["research/inline_reading/sources.py", "radial/stream_atlas.py"]},
            source=sha(Path(__file__)),
            portfolio=sha(panel.PRIOR),
            fit=sha(FIT),
            test=sha(LIST),
            cost=receipt(root, start),
        ),
    )
    print(measures, sha(OUT), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
