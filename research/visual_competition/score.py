"""All decisions and actual timed executions before any new reference join."""

from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns as now
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from equisymbol.visual_dialogue import visual_competition as rule, glyph_query as glyph
from research.glyph_reentry import dataset
from research.reading_field import study as gpu
from . import study as s, reference as ref
from .study import c, prior, original


def compute(items, base):
    b = rule.integers(base["map"])
    g = rule.integers(base["combined"])
    ans = {t: int(base[t].argmax()) for t in ("map", "combined")}
    for tag in s.CUES:
        x = items[tag]
        ans[tag] = rule.first(rule.masses(b, x))
        ans["direct_" + tag] = max(range(len(b)), key=lambda j: (x[j], b[j]))
    ans["optical_exchanged"] = rule.first(rule.masses(b, items["optical_exchanged"]))
    for tag in ("auxiliary", "spelling"):
        ans["log_" + tag] = int((base["map"] + items[tag]).argmax())
    for tag, which in (
        ("recheck", "spelling"),
        ("recheck_exchanged", "spelling_exchanged"),
        ("grouped", "grouped"),
    ):
        ans[tag] = rule.first(rule.masses(g, items[which]))
    return ans


def compare(text, records):
    word = ref.normal(text)
    if not word:
        return np.zeros(len(records), np.float64)
    return np.array(
        [
            1.0 - Levenshtein.distance(a, word) / max(len(a), len(word))
            for a in (ref.normal(r["text"]) for r in records)
        ]
    )


def auxiliary(matcher, device, photo, boxes, text):
    x = glyph.gray(photo)
    tiles = np.stack([glyph.word(x, b) for b in boxes])
    codes, logits = matcher(
        torch.as_tensor(tiles, device=device).unsqueeze(1), aux=True
    )
    word = ref.normal(text)
    if word:
        ids = dataset.auxiliaries(word)
        idx = ids[ids >= 0]
        y = logits[:, : len(idx)].double().log_softmax(-1)
        values = y[
            :,
            torch.arange(len(idx), device=device),
            torch.as_tensor(idx, device=device),
        ].sum(1)
    else:
        values = torch.zeros(len(boxes), dtype=torch.double, device=device)
    return codes.cpu().numpy(), values.cpu().numpy()


def timed(fn):
    torch.cuda.synchronize()
    begin = now()
    result = fn()
    torch.cuda.synchronize()
    return result, now() - begin


def loop(reader, photo, boxes, words, prior_logits, method):
    weights = rule.integers(prior_logits)
    names = ref.cases(words)

    def score(ids):
        return reader.sites(photo, [boxes[i] for i in ids], names)

    if method == "full":
        values = reader.sites(photo, boxes, names)
        mass = rule.masses(weights, values)
        index = rule.first(mass)
        return rule.Choice(
            index,
            tuple(range(len(boxes))),
            tuple(map(float, values)),
            mass.count(mass[index]) == 1,
            len(boxes),
        )
    if method not in {"early", "grouped"}:
        raise ValueError(method)
    return rule.read(weights, score, batch=8, stop=method == "early")


@torch.inference_mode()
def evaluate(reader, matcher, device, old, photo, text, codes, cue, base, bank):
    i = old["ordinal"]
    boxes = old["boxes"]
    name = text["intact"]
    shapes = ref.cases(name)
    order = ("early", "full") if i % 2 else ("full", "early")
    lap = {}
    observations = {}
    for method in (*order, "grouped"):

        def run(tag=method):
            return loop(reader, photo, boxes, name, base["combined"], tag)

        observations[method], lap[method] = timed(run)
    full, grouped, early = (observations[k] for k in ("full", "grouped", "early"))
    readings, lap["read"] = timed(lambda: reader.greedy(ref.crop(photo, boxes)))
    (current, aux), lap["auxiliary"] = timed(
        lambda: auxiliary(matcher, device, photo, boxes, name)
    )
    foreign, lap["foreign"] = timed(
        lambda: reader.sites(photo, boxes, ref.cases(text["exchanged"]))
    )
    changed = float(np.max(np.abs(current - codes)))
    if changed > 5e-5:
        raise ArithmeticError("Mismatch in restored optical representation")
    values = dict(
        optical=cue["intact"],
        optical_exchanged=cue["exchanged"],
        auxiliary=aux,
        edit=compare(name, readings),
        spelling=np.array(full.complete()),
        spelling_exchanged=foreign,
        grouped=np.array(grouped.complete()),
    )
    assert all(y.shape == (96,) and np.isfinite(y).all() for y in values.values())
    choices = compute(values, base)
    assert choices["grouped"] == grouped.index and choices["recheck"] == full.index
    choices["early"] = early.index
    assert set(choices) == set(s.CHOICES)
    output = {}
    for j in dict.fromkeys(choices.values()):
        output[str(j)] = bank.add(photo, boxes[j])
    return dict(
        ordinal=i,
        id=old["id"],
        rgb=old["rgb"],
        size=old["size"],
        packets={k: q["packet"] for k, q in old["queries"].items()},
        cases=len(shapes),
        empty=not ref.normal(name),
        exchanged_cases=len(ref.cases(text["exchanged"])),
        drift=changed,
        auxiliary=aux.tolist(),
        readings=readings,
        foreign=foreign.tolist(),
        trials={k: asdict(r) for k, r in observations.items()},
        choices=choices,
        outputs=output,
        ns=lap,
    )


def main(plan, method, proof, original_sha):
    tick = s.begin("score")
    assert (plan, method, proof, original_sha) == (s.PLAN, s.METHOD, s.PROOF, s.EMIT)
    bundle, b = s.source()
    b |= s.bind(s.R / "score.py", prior.R / "dataset.py", prior.weight("matcher"))
    if any((s.W / f).exists() for f in (s.RECORDS, s.PIXELS)):
        raise FileExistsError("Do not replace earlier answers")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    stats = Counter()
    details = {}
    with TemporaryDirectory(dir=s.W) as d:
        with gpu.device(details) as device:
            reader, boot = timed(lambda: ref.Reference.load(device))
            matcher, restore = timed(
                lambda: s.visual.restore("matcher", prior.weight("matcher"), device)
            )
            size = sum(x.numel() for x in reader.net.parameters())
            assert size == 23832671
            with ZipFile(Path(d) / s.PIXELS, "x") as dest:
                bank = original.Bank(dest)

                def put():
                    for source in s.sequence(bundle):
                        out = evaluate(reader, matcher, device, *source, bank)
                        stats.update(
                            questions=1,
                            answers=len(out["choices"]),
                            sites=len(out["readings"]),
                        )
                        if stats["questions"] % 50 == 0:
                            print(
                                "requests",
                                stats["questions"],
                                "seconds",
                                round(c.cost(tick)["wall_s"], 2),
                                flush=True,
                            )
                        yield out

                c.rows(Path(d) / s.RECORDS, put())
                stats["packets"] = len(bank.seen)
        c.verify(b)
        assert stats["questions"] == 1584 and stats["sites"] == 152064
        files = {}
        for f in (s.RECORDS, s.PIXELS):
            path = Path(d) / f
            files[f] = c.sha(path)
            path.rename(s.W / f)
    s.release(
        "score",
        tick,
        b,
        original=original_sha,
        external=dict(
            source=ref.SOURCE,
            revision=ref.REV,
            files=ref.FILES,
            weights=ref.SHA,
            url=ref.URL,
            parameters=size,
            bytes=(ref.ROOT / ref.WEIGHT).stat().st_size,
            timm=version("timm"),
            edits=version("rapidfuzz"),
        ),
        files=files,
        counts=dict(stats),
        gpu=details,
        load_ns=dict(external=boot, auxiliary=restore),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
