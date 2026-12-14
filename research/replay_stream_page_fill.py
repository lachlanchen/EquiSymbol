"""Open every source, rendered PNG and returned packet before scoring answers."""

from collections import Counter
from io import BytesIO
from itertools import accumulate
import sys
from time import perf_counter
import unicodedata
from zipfile import ZipFile
import numpy as np
from PIL import Image

from radial.stream_exchange import loads
from radial.stream_folio import Folio
from radial.stream_shaping import Shaper
from radial import stream_page_fill as engine
from research import emit_stream_page_fill as trial, reserve_stream_page_fill as source
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

OUT = source.PUB / "result.json"
RAW = source.PRIVATE / "statistics.json"
SEED = 8122733
DRAWS = 10000
SCRIPT = "research/replay_stream_page_fill.py"


def validate(archive, where, name, digest):
    address = where + "/" + name
    b = archive.read(address)
    assert source.h(b) == digest
    return b


def check(pack, eye, roster, records, joint):
    start = perf_counter()
    counts = Counter()
    expected = set()
    with ZipFile(source.PACKET) as pages, ZipFile(pack) as archive:
        for row in records:
            key = row["index"]
            ref = roster[key]
            mode = row["view"]
            page = source.load_page(pages, ref, mode)
            holes = ref["holes"][mode]
            where = f"{key}/{mode}"
            checks = row["control"]
            expected.update(where + "/" + p + ".png" for p in (*trial.ARMS, "returned"))
            expected.add(where + "/returned.eqg")
            assert checks["same_after_replacement"] == row["calls"]["hidden"]["png"]
            result = validate(archive, where, "returned.png", checks["returned"])
            stream = validate(archive, where, "returned.eqg", checks["packet"])
            returned = Folio.read(result)
            assert returned == joint.read(loads(stream, joint)).cells.strip_labels()
            assert returned.fingerprint == checks["ink"] and len(returned) == len(page)
            keep = [i for i in range(len(page)) if i not in holes]
            assert len(keep) == checks["retained"] and page.take(keep) == returned.take(keep)
            counts["retained"] += len(keep)
            counts["replaced"] += len(holes)
            counts["pages"] += 1
            for kind, vals in row["calls"].items():
                blob = validate(archive, where, kind + ".png", vals["png"])
                # Reconstruct the PNG's individual intensities without product unpack().
                with Image.open(BytesIO(blob)) as image:
                    assert (
                        image.mode == "L"
                        and image.size == (len(holes) * 16, 16)
                        and image.format == "PNG"
                    )
                    a = np.array(image)
                if kind == "hidden":
                    assert np.array_equal(
                        a, np.concatenate([returned.cells[x].pixels()[:, :, 0] for x in holes], axis=1)
                    )
                direct = eye.read(blob)
                assert direct.logp == tuple(vals["logp"])
                assert direct.scalar == tuple(vals["scalar"]) and len(direct.text) == len(holes)
                counts["stamps"] += len(holes)
                counts["blank"] += sum(not v.any() for v in np.split(255 - a, len(holes), axis=1))
                if kind == "hidden":
                    counts["blank_hidden"] += sum(
                        not v.any() for v in np.split(255 - a, len(holes), axis=1)
                    )
    with ZipFile(pack) as archive:
        assert expected == set(archive.namelist()) and len(expected) == len(archive.namelist())
    return dict(counts, elapsed=perf_counter() - start)


def grade(labels, records):
    answers = []
    widths = []
    group = []
    for label, row in zip(labels, records, strict=True):
        assert len(label) == sum(source.STEPS) and all(unicodedata.category(x)[0] in "LN" for x in label)
        reference = np.array([ord(c) for c in label])
        choices = np.asarray([row["calls"][mode]["scalar"] for mode in trial.ARMS])
        assert choices.shape == (len(trial.ARMS), sum(source.STEPS))
        answers.append(choices == reference)
        widths.append(
            [
                len(label),
                sum(0x3400 <= v <= 0x9FFF for v in reference),
                sum(unicodedata.category(c)[0] == "N" for c in label),
            ]
        )
        groups = []
        for n, stop in zip(source.STEPS, accumulate(source.STEPS), strict=True):
            groups.append((choices[:, stop - n : stop] == reference[stop - n : stop]).all(1))
        group.append(np.stack(groups, axis=1))
    return np.array(answers), np.array(group), np.array(widths)


def summary(calls, complete, counts):
    n, len_cjk, nums = map(int, counts.sum(axis=0))
    assert len(calls) == len(complete) == len(counts) and n == len(calls) * sum(source.STEPS)
    steps = np.array(source.STEPS)
    return dict(
        paragraphs=len(calls),
        intervals=len(calls) * len(steps),
        characters=n,
        han_bmp=len_cjk,
        numbers=nums,
        by_length={str(i): int((steps == i).sum()) * len(calls) for i in sorted(set(steps))},
        methods={
            k: dict(
                characters=int(calls[:, j].sum()),
                whole=int(complete[:, j].sum()),
                perfect=int(complete[:, j].all(1).sum()),
                by_length={str(i): int(complete[:, j, steps == i].sum()) for i in sorted(set(steps))},
            )
            for j, k in enumerate(trial.ARMS)
        },
    )


def paired(whole, sources, seed=SEED, draws=DRAWS):
    data = whole.mean(2)
    delta = data[:, 0:1] - data[:, 1:3]
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = np.zeros((draws, 2))
    for name in source.source.GROUPS:
        indices = np.flatnonzero(sources == name)
        if len(indices):
            samples += delta[rng.choice(indices, size=(draws, len(indices)))].sum(1)
    stats = np.percentile(samples / len(data), [2.5, 97.5], axis=0)
    return {
        k: dict(
            difference=float(delta[:, j].mean()),
            lower=float(stats[0, j]),
            upper=float(stats[1, j]),
            plus=int((whole[:, 0] & ~whole[:, 1 + j]).sum()),
            minus=int((whole[:, 1 + j] & ~whole[:, 0]).sum()),
        )
        for j, k in enumerate(trial.ARMS[1:3])
    }


def analyze_stimuli(pages, answers):
    renderer = Shaper()
    assert len(pages) == len(answers)
    for row, record in zip(pages, answers, strict=True):
        assert row["index"] == record["index"]
        text = record["text"]
        letters = record["answer"]
        assert source.h(text.encode()) == row["passage"] and source.h(letters.encode()) == row["target"]
        assert letters == "".join(text[x] for x in row["holes"]["standard"])
        shaped = renderer(text)
        assert shaped.fingerprint == row["images"]["composed"]["fingerprint"]
        assert source.sample(shaped, row["rank"]) == row["holes"]
        assert all(
            shaped.locate(i, i + 1) == (j, j + 1)
            for i, j in zip(*[row["holes"][v] for v in source.VIEWS], strict=True)
        )
    return [row["answer"] for row in answers]


def main(pin):
    start = perf_counter()
    cg = cpu()
    if OUT.exists() or RAW.exists():
        raise FileExistsError("Preserve original results")
    meta, roster, replies = trial.validate(pin)
    _, joint = source.source.lexicon()
    reader = engine.Interpreter.load(meta["bindings"]["replay"])
    verification = check(trial.FOLDER / trial.RAW[0], reader, roster, replies, joint)
    # Only after byte-level closure of all conditions.
    assert sha(source.KEYS) == read(source.ROSTER)["references"] and sha(trial.FREEZE) == pin
    labels = analyze_stimuli(roster, read(source.KEYS))
    strata = np.array([r["source"] for r in roster])
    results = {}
    rows = {}
    for j, k in enumerate(source.VIEWS):
        marks, groups, categories = grade(labels, replies[j::2])
        rows[k] = dict(individual=marks.tolist(), whole=groups.tolist())
        pools = summary(marks, groups, categories)
        contrast = paired(groups, strata)
        subsets = {
            v: summary(marks[strata == v], groups[strata == v], categories[strata == v])
            for v in sorted(set(strata))
        }
        results[k] = dict(
            pooled=pools,
            collections=subsets,
            contrasts=contrast,
            pass_context=bool(len(roster) >= 128 and all(s["lower"] > 0 for s in contrast.values())),
        )
    write(RAW, rows)
    info = dict(
        freeze=pin,
        roster=meta["bindings"]["roster"],
        protocol=source.RULE,
        decisions=results,
        transfer=verification,
        bins=sha(RAW),
        seed=SEED,
        draws=DRAWS,
        script=sha(SCRIPT),
        cost=receipt(cg, start),
    )
    assert info["cost"]["seconds"] <= 5400 and not info["cost"]["swap_bytes"]
    write(OUT, info)
    print("checked", sha(OUT), {k: x["pooled"] for k, x in results.items()}, info["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
