"""Select new passages and two fixed masks without consulting answers or outputs."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from time import perf_counter
import sys
import unicodedata
import numpy as np
import torch
from safetensors import safe_open

from research import reserve_stream_frequency_code as source
from research import screen_stream_written_transfer as watch
from research import enroll_stream_written_transfer as writing
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

HERE = "research/reserve_stream_tail.py"
PUB = source.PUB / "tail"
DIR = source.DIR / "tail"
OUT = PUB / "sources.json"
DESIGN = "d8e81e13ee58d44910e8e26050241a13ac9958d00094ff842aef0d2b6f026df3"
EXCLUDE = "27b3d850f27efe77f7365653931e647428a3e9c3f7b13468434fa43b9b042a9f"
SPLIT = "f82aaf1eb7b8ed432c0b4eed769c904fea17608524f77fc4b58e5bec88a5d371"
PREVIOUS = "ccf04bf1cc041b5629b133e15e4d84b361b6bf9cee4a2a849573857b061d174f"
FEED = "04c536874894d9f3165035bf35e0be40f1ba25841f6bd4bb6388a585676b070c"
PINS = {
    "shared": "33fe6c56f767901ffc89f6e059e20ac6432672ddfc0ebd77be2fbf3bb18bb9f2",
    "random": "80d330739e9a3714c973dab974fa2e8c45721ecf4e6532d063064faf853cd1e4",
    "frequent": "d218f6afe147fdd6ca3557cd83bcea2ec30a548c5fc27359b0a007f178231235",
}
LIMITS = {"en": 256, "zh": 768}
SETS = ("natural", "targeted")


def signature(s):
    return sha256(s.encode()).hexdigest()


def bindings(rule):
    if not __debug__ or rule != DESIGN or sha(PUB / "design.md") != rule:
        raise ValueError("Missing design pin")
    assert sha(writing.STUDY) == EXCLUDE and sha(watch.OUTPUT) == SPLIT
    assert sha(source.PUB / "result.json") == PREVIOUS and sha(source.OUT) == FEED
    return dict(
        design=rule,
        earlier=PREVIOUS,
        frequencies=FEED,
        exclude=EXCLUDE,
        screen=SPLIT,
        states=PINS,
        code={s: sha(s) for s in (HERE, watch.CODE, "research/reserve_stream_frequency_code.py")},
    )


def places(text, rank, rare):
    def priority(i):
        return (ord(text[i]) not in rare, signature(f"{rank}/{i}"))

    choices = [i for i in range(1, len(text) - 1) if unicodedata.category(text[i])[0] in "LN"]
    if len(choices) < 16:
        raise ValueError("Too few eligible positions")
    return sorted(sorted(choices, key=priority)[:16])


def screen():
    _, pool = watch.screened(SPLIT)
    assert len(pool) == 1810
    forbidden = {g for q in read(writing.STUDY)["cases"] for g in q["components"]}
    assert len(forbidden) == 308
    seen = set()
    for _, text in source.old.open_panel(source.base.SOURCE):
        seen.update(source.runs(text)[1])
    earlier = source.panel(FEED)
    assert len(earlier) == 662
    for _, text in earlier:
        seen.update(source.runs(text)[1])
    with safe_open(source.base.core.MATERIAL / "typed.safetensors", framework="pt", device="cpu") as f:
        allowed = set(f.get_tensor("keys").tolist())
    used = set()
    totals = Counter()
    checks = Counter()
    found = []

    def rank(q):
        return signature("tails/8123316/" + q["group"])

    for q in sorted(pool, key=rank):
        g = q["group"]
        name = q["language"]
        if g in forbidden:
            status = "writer"
        elif g in used:
            status = "duplicate"
        elif totals[name] >= LIMITS[name]:
            status = "quota"
        else:
            text = q["context"][:384]
            n, words = source.runs(text)
            code = rank(q)
            if len(text) < 160 or n < 96:
                status = "length"
            elif not (holes := source.old.intervals(text, code)):
                status = "placement"
            elif not all(ord(c) in allowed for c in text):
                status = "unavailable"
            elif not seen.isdisjoint(words):
                status = "overlap"
            else:
                used.add(g)
                seen.update(words)
                totals[name] += 1
                item = dict(
                    index=len(found),
                    rank=code,
                    collection="mlqa-" + name,
                    group=g,
                    loc=q["address"],
                    cells=len(text),
                    passage=signature(text),
                    holes=holes,
                )
                found.append((item, text))
                status = "pass"
        checks[name + "/" + status] += 1
    assert used.isdisjoint(forbidden) and len(found) == len(used)
    return found, dict(checks)


@torch.inference_mode()
def rank_inputs(examples):
    eye = source.base.core.Images.load(torch.device("cpu"))
    bank, index = source.base.alphabet(eye)
    physical = {x.tobytes(): j for j, x in enumerate(bank.tiles.numpy())}
    codes = torch.tensor(sorted({ord(c) for _, text in examples for c in text}))
    positions = eye.lookup[codes].long()
    assert int(positions.min()) >= 0
    actual = (eye.views(positions[None], "print", None)[0, :, 128:] * 255).round().byte().numpy()
    addresses = np.array([physical.get(y.tobytes(), -1) for y in actual])
    ref = index[codes].numpy()
    known = ref != source.base.SKIP
    assert (addresses[known] == ref[known]).all()
    top = set(source.signed(FEED)["assigned"]["frequent"])
    return {
        int(i)
        for i, r in zip(codes.tolist(), addresses.tolist(), strict=True)
        if r >= 0 and r not in top
    }


def joined(cases):
    tags = rank_inputs(cases)
    result = []
    for row, text in cases:
        targeted = places(text, row["rank"], tags)
        count = {
            k: sum(ord(text[j]) in tags for j in h)
            for k, h in zip(SETS, (row["holes"], targeted), strict=True)
        }
        result.append(dict(**row, targeted=targeted, outside=count))
    return result


def panel(pin, *, verify=False):
    if sha(OUT) != pin:
        raise ValueError("Authenticate test")
    data = read(OUT)
    assert bindings(DESIGN) == data["bindings"]
    cases, counts = screen()
    assert counts == data["counts"]
    if verify:
        assert data["rows"] == joined(cases)
    second = []
    for (row, text), v in zip(cases, data["rows"], strict=True):
        assert row == {k: v[k] for k in row}
        points = v["targeted"]
        assert (
            len(points) == 16
            and sorted(set(points)) == points
            and 0 < points[0]
            and points[-1] < len(text) - 1
        )
        second.append(({**row, "holes": points}, text))
    return dict(natural=cases, targeted=second)


def main(pin):
    t = perf_counter()
    cg = cpu()
    b = bindings(pin)
    if OUT.exists():
        raise FileExistsError(OUT)
    examples, counts = screen()
    records = joined(examples)
    outside = {
        k: dict(
            n=sum(r["outside"][k] for r in records), groups=sum(r["outside"][k] > 0 for r in records)
        )
        for k in SETS
    }
    cost = receipt(cg, t)
    assert b == bindings(pin) and cost["seconds"] < 3600 and not cost["swap_bytes"]
    DIR.mkdir(parents=True, exist_ok=True)
    write(OUT, dict(bindings=b, counts=counts, rows=records, outside=outside, cost=cost))
    print(sha(OUT), len(records), counts, outside, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
