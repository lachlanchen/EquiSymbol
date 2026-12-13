"""Freeze a compact reading bank on development scans. Does not open evaluation annotations."""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import asdict
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from research import stream_manuscript_sources as corpus
from research import stream_nom_type as data
from research import emit_stream_manuscripts as first
from research import stream_manuscript_order as overlap
from research.stream_nom_type import PUB, PRIVATE, PRIOR
from research.emit_stream_inline import cpu, receipt
from research.grade_stream_manuscripts import normalized, Levenshtein
from research.stream_legend import sha, read, write
from radial.stream_manuscript import Manuscript
from radial.stream_typebank import Matcher, embed
from radial.stream_nom_reader import Index, quantize, reconstruct

SOURCE = "3b6267ae79bb1cc8cebc9f5f2a9e549a18a8ccf7271aa6fd6e68891e49033be4"
RULE = "2e920baf32d5b8d1c6e46434e890beaf45ad08c18a1ac86fee7e43fbcb98700a"
CAMERA = "56191446a85adef9eaeaf866c4c37b814c23a7d033a2e13a4fb6c5bda8b48446"
PREVIOUS = "db830f176567981b84cb95386f1e1af4e18854bb6d5cab79526fe4656911c317"
INVENTORY = "ba0f60392a4ddda0e6e509601a3eda148f4f4cb854e97a7d369342e2689805e4"
DESCRIPTORS = PRIVATE / "drawings.npy"
CODES = PRIVATE / "selected.npz"
CHOICE = PUB / "choice.json"
OFFSET = (-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12)
ARMS = ("append", "blend", "broad", "blend_broad")
OPTICS = PRIVATE.parent.parent / "reading"
POLICY = PUB / "comparison.md"


def contract():
    if (
        not __debug__
        or sha(POLICY) != RULE
        or sha(data.DATA) != SOURCE
        or sha(corpus.MANIFEST) != INVENTORY
    ):
        raise ValueError("changed enrollment")
    if sha(first.FREEZE) != PREVIOUS or sha(first.selection.CALIBRATION) != CAMERA:
        raise ValueError("changed camera")
    ref = first.original()["reference"]
    paths = [OPTICS / k for k in ("reader.safetensors", "means.safetensors", "names.txt")]
    for k, p in zip(("encoder", "means", "symbols"), paths, strict=True):
        if sha(p) != ref[k]:
            raise ValueError(f"changed {k}")
    assert ref["mode"] == "central"
    files = {
        str(k): sha(k)
        for k in (
            "research/build_stream_nom_reader.py",
            "research/stream_nom_type.py",
            "research/grade_stream_manuscripts.py",
            "research/stream_manuscript_sources.py",
            "research/stream_manuscript_order.py",
            "research/stream_exam_kit.py",
            "research/stream_print_bank.py",
            "research/emit_stream_manuscripts.py",
            *[
                f"radial/stream_{x}.py"
                for x in (
                    "nom_reader",
                    "manuscript",
                    "folio",
                    "typebank",
                    "factor_code",
                    "print_columns",
                    "atlas",
                )
            ],
        )
    }
    return dict(
        camera=CAMERA,
        previous=PREVIOUS,
        inventory=INVENTORY,
        plan=data.REG,
        rule=RULE,
        source=SOURCE,
        original=ref,
        files=files,
    )


def models():
    camera, train = first.selection.verify(CAMERA)
    step, *rest = camera["decision"]["arms"]["adapted"]
    layer = Manuscript.load(
        first.model_file(step), train["states"][str(step)], first.selection.policy(*rest)
    )
    plan = first.original()["reference"]
    match = Matcher.restore(OPTICS / "reader.safetensors", plan["encoder"])
    return layer, match


def aligned(chars, marks):
    truth = overlap.xyxy([c["bbox_px"] for c in chars])
    p = overlap.measure(truth, [q["rect"] for q in marks])
    text = "".join(c["text"] or "" for c in chars)
    r = [None] * len(marks)
    for i, j in p["chain"]:
        r[j] = chars[i]["text"] or ""
    return text, r


def vectors(arm, x, idx, f, ends):
    """Use only anonymous grouped exemplars. No spelling table."""
    old = load_file(OPTICS / "means.safetensors")["vectors"]
    if arm == "prior":
        return old
    if arm not in ARMS:
        raise ValueError("invalid arm")
    wide = "broad" in arm
    end = ends[-1 if wide else 0]
    assert old.shape == (PRIOR, 128)
    keys = torch.zeros(end, 128)
    keys[:PRIOR].copy_(old)
    use = ((idx >= PRIOR) & ((f == 0) | wide)) | ((f == 0) & ("blend" in arm))
    assert np.all(idx[use] < end)
    keys.index_add_(0, torch.tensor(idx[use], dtype=torch.long), x[torch.from_numpy(use)])
    if (keys.norm(dim=1) < 1e-5).any():
        raise ValueError("missing prototype")
    return F.normalize(keys, dim=1)


def calibration(detections, correct, threshold=93):
    """Largest complete prefix at fixed precision, treating equal confidences together."""
    if len(detections) != len(correct):
        raise ValueError("mismatched calibration")
    count = hit = 0
    blocks = defaultdict(Counter)
    for value, yes in zip(detections, correct, strict=True):
        blocks[value].update([bool(yes)])
    out = dict(cut=None, n=0, right=0, total=len(detections))
    for value in sorted(blocks, reverse=True):
        hit += blocks[value][True]
        count += sum(blocks[value].values())
        if hit * 100 >= threshold * count:
            out.update(cut=value, n=count, right=hit)
    return out


def decide(docs, labels, d):
    rates = defaultdict(Counter)
    exact = 0
    kept = [([], []), ([], [])]
    at = 0
    values = d.evidence()
    for group, raw, marks in docs:
        n = len(marks)
        hypothesis = []
        for j, k in enumerate(d.rows[at : at + n]):
            hypothesis.append(labels[k])
            yes = marks[j] == labels[k]
            exact += yes
            cl = int(k >= PRIOR)
            kept[cl][0].append(values[at + j])
            kept[cl][1].append(yes)
        at += n
        target = normalized(raw)
        rates[group].update(
            dict(edits=Levenshtein.distance(target, normalized("".join(hypothesis))), length=len(target))
        )
    assert at == len(d.rows) and len(rates) == 2
    average = sum(z["edits"] / z["length"] for z in rates.values()) / len(rates)
    return dict(rate=average, matched=exact, groups=dict(rates), cutoffs=[calibration(*p) for p in kept])


def policy(records):
    best = {}
    for arm in ARMS:

        def by_offset(row):
            return (row["rate"], -row["matched"], abs(row["offset"]), row["offset"])

        best[arm] = min(records[arm], key=by_offset)

    def by_choice(name):
        w = best[name]
        return (w["rate"], -w["matched"], "broad" in name, "blend" in name)

    winner = min(ARMS, key=by_choice)
    return dict(arm=winner, choices=best)


def verify(pin):
    if not __debug__ or sha(CHOICE) != pin:
        raise ValueError("need terminal validation receipt")
    s = read(CHOICE)
    if s["bindings"] != contract() or s["policy"] != policy(s["development"]):
        raise ValueError("mismatched plan")
    for name, p in (("codes", CODES), ("embeddings", DESCRIPTORS)):
        if sha(p) != s[name]:
            raise ValueError("changed directions")
    return s


def main(rule):
    start = time.perf_counter()
    cg = cpu()
    b = contract()
    if rule != RULE or CHOICE.exists() or CODES.exists():
        raise ValueError("selection already fixed or unregistered")
    meta, cells, idx, f, book = data.read_assets(SOURCE, names=True)
    detector, matcher = models()
    t = time.perf_counter()
    draws = embed(matcher.net, cells)
    np.save(DESCRIPTORS, draws.numpy())
    del cells
    font_seconds = time.perf_counter() - t
    print("printed exemplars", len(draws), font_seconds, flush=True)
    docs = []
    images = []
    t = time.perf_counter()
    for rec, blob, row in corpus.examples(INVENTORY, "dev", targets=True):
        screen = detector(corpus.open_page(blob))
        text, reading = aligned(row["chars"], [asdict(p) for p in screen.boxes])
        docs.append((rec["group"], text, reading))
        if reading:
            images.append(matcher.views(screen.glyphs)["central"])
    queries = torch.cat(images)
    assert len(docs) == 25 and len(queries) == sum(len(d[2]) for d in docs)
    reads = time.perf_counter() - t
    print("development scans", len(queries), reads, flush=True)
    scores = {}
    for arm in ("prior", *ARMS):
        raw = vectors(arm, draws, idx, f, meta["sizes"])
        index = Index(raw if arm == "prior" else reconstruct(quantize(raw)), PRIOR)
        top = index.ranks(queries)
        scores[arm] = [
            dict(offset=a, **decide(docs, book, top.decide(a)))
            for a in ((0.0,) if arm == "prior" else OFFSET)
        ]
    selected = policy(scores)
    name = selected["arm"]
    x = vectors(name, draws, idx, f, meta["sizes"])
    compressed = quantize(x)
    n = len(x)
    delta = (x - reconstruct(compressed)).norm(dim=1)
    np.savez(CODES, rows=compressed.numpy(), letters=np.frombuffer(book[:n].encode(), np.uint8))
    print("choice", name, selected["choices"][name], flush=True)
    write(
        CHOICE,
        dict(
            bindings=b,
            codes=sha(CODES),
            embeddings=sha(DESCRIPTORS),
            rows=n,
            bytes=CODES.stat().st_size,
            encoder=sum(p.numel() for p in matcher.net.parameters()),
            code_bytes=compressed.numel(),
            faces=len(draws),
            development_pages=len(docs),
            development_crops=len(queries),
            development=scores,
            policy=selected,
            error=dict(maximum=delta.max().item(), mean=delta.mean().item()),
            seconds=dict(font=font_seconds, images=reads),
            cost=receipt(cg, start),
        ),
    )
    verify(sha(CHOICE))
    print(sha(CHOICE))


if __name__ == "__main__":
    main(*sys.argv[1:])
