"""Where do the bits come from when the same answer follows two source pages?"""

from collections import Counter
from dataclasses import asdict
from time import perf_counter
import sys

import numpy as np
from safetensors.numpy import load_file
import torch

from equisymbol import drawing
from research.glyph_law import inputs as src, translations as base, emit
from research.glyph_law.future import emit as later, translations as ref
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

PUBLIC = src.PUBLIC / "source"
LOCAL = src.LOCAL / "source"
PLAN = "9eae01d010ddd615fd8fed412677bc1565def478f7dc1072f12db32d83d53715"
ARMS = ("dense", "shared", *later.VISUAL)
CORPORA = ("opus", "flores")
LANG = ("en", "zh")
TASK = "translations"
CAP = 192
BATCH = 4


def record(arm):
    return PUBLIC / (arm + ".json")


def archive(arm):
    return LOCAL / (arm + ".jsonl.gz")


def qualify(original, future, freeze):
    if not __debug__ or not original or not future or not freeze or sha(PUBLIC / "protocol.md") != PLAN:
        raise ValueError("Require the plan and three authenticated releases")
    registry, reports = later.check(TASK, freeze)
    if sha(ref.RESULT) != future or sha(base.RESULT) != original:
        raise ValueError("Need both free-score closures")
    new, old = read(ref.RESULT), read(base.RESULT)
    assert new["source"] == freeze and new["prior"] == original
    assert new["code"] == sha(ref.__file__) and old["code"] == sha(base.__file__) == new["original_code"]
    assert old["source"] == read(later.sealed(TASK))["prior"]
    assert old["file"] == sha(base.LEDGER) and new["file"] == sha(ref.LEDGER)
    assert old["n"] == new["n"] == len(registry[TASK]) == 2048 and emit.external.registry.CAP == CAP
    src.atlas.open_seal(src.BANK)
    t = load_file(src.atlas.TABLE)
    labels = t["labels"]
    inverse = t["unambiguous"]
    assert labels.ndim == 1 and len(inverse) == 37729 and int((inverse < 0).sum()) == 214
    assert np.array_equal(np.unique(labels[labels >= 0]), np.arange(len(inverse)))
    return (
        registry[TASK],
        reports,
        labels,
        inverse,
        dict(
            plan=PLAN,
            original=original,
            future=future,
            freeze=freeze,
            bank=src.BANK,
            atlas=sha(src.atlas.TABLE),
            program=sha(__file__),
            law=sha(drawing.__file__),
        ),
    )


def mark(word, labels):
    return [int(labels[ord(ch)]) if ord(ch) < len(labels) else -1 for ch in word]


def roster(prompts, refs, labels, inverse):
    """Drop a whole bilingual record if either complete program cannot be spelled."""
    if len(refs) != len(prompts) or len(refs) % 2:
        raise ValueError("Require paired directions")
    counts = {c: Counter() for c in CORPORA}
    eligible = {c: [] for c in CORPORA}
    checked = set()
    for n in range(0, len(prompts), 2):
        s = refs[n]
        c = s["corpus"]
        k = s["key"]
        assert k not in checked
        checked.add(k)
        stats = counts[c]
        stats["total"] += 1
        good = True
        pair = {}
        for j, lang in enumerate(LANG):
            r, q = refs[n + j], prompts[n + j]
            assert (r["corpus"], r["direction"], r["key"], r["id"]) == (c, lang, k, q["id"])
            v = mark(r["answer"], labels)
            absent = v.count(-1)
            if absent or not v or len(v) >= CAP:
                good = False
            else:
                assert all(inverse[h] in (-1, ord(ch)) for h, ch in zip(v, r["answer"], strict=True))
            stats.update(
                {
                    lang + "_empty": int(not v),
                    lang + "_oversize": int(len(v) >= CAP),
                    lang + "_missing": absent,
                    lang + "_with_missing": int(bool(absent)),
                    lang + "_all_marks": len(v),
                }
            )
            pair[lang] = (q, v)
        if good:
            stats["eligible"] += 1
            eligible[c].append(pair)
        else:
            stats["excluded"] += 1
    units = {}
    for c in CORPORA:
        a = eligible[c]
        stats = counts[c]
        stats["singleton"] = len(a) % 2
        stats["units"] = len(a) // 2
        if not stats["units"]:
            raise ValueError("No complete units")
        for lang in LANG:
            units[c, lang] = []
            for k in range(0, len(a) - 1, 2):
                samples = [a[k][lang], a[k + 1][lang]]
                prompt = set()
                for q, _ in samples:
                    prompt.update(mark(q["prompt"], labels))
                rows = []
                for q, v in samples:
                    rows.append(
                        dict(
                            id=q["id"],
                            program=v,
                            outside=[int(h not in prompt) for h in v],
                            aliases=[int(inverse[h] < 0) for h in v],
                        )
                    )
                units[c, lang].append(dict(corpus=c, direction=lang, unit=k // 2, targets=rows))
    return units, {k: dict(v) for k, v in counts.items()}


def prepared(inputs):
    prompts, reports, labels, inverse, binding = inputs
    refs = base.targets(prompts)
    blocks, counts = roster(prompts, refs, labels, inverse)
    assert all(v["total"] == 512 and v["units"] > 0 for v in counts.values())
    return blocks, counts


def audit(model, memory, plans, reference):
    """Change just the final drawing in every program; the earlier prefix is frozen."""
    edited = [v[:-1] + [(v[-1] + 1) % model.paint.total] for v in plans]
    variant, _ = drawing.score_memory(model, memory, edited)
    checked = 0
    distance = 0.0
    for x, y, v in zip(reference, variant, plans, strict=True):
        assert len(v) == len(x.ink) == len(y.ink)
        a = x.ink[:-1] + x.action[:-1]
        b = y.ink[:-1] + y.action[:-1]
        checked += len(a)
        distance = max(distance, max(abs(i - j) for i, j in zip(a, b, strict=True)))
    if distance > 0.0001:
        raise ArithmeticError("Later ink affects earlier scores")
    return dict(prefix_costs=checked, prefix_drift=distance)


def evaluate(w, prompts, blocks, tests):
    model = w.model
    device = model.paint.bank.device
    lookup = {q["id"]: q for q in prompts}
    assert len(lookup) == len(prompts)
    for (c, lang), units in blocks.items():
        for begin in range(0, len(units), BATCH):
            part = units[begin : begin + BATCH]
            pages, plans = [], []
            for pair in part:
                t = pair["targets"]
                inputs = [emit.external.page(lookup[r["id"]]).page for r in t]
                for target in t:
                    pages.extend(inputs)
                    plans.extend([target["program"]] * 2)
            x = drawing.native.observe(w.camera, pages, device)
            memory = model.encode(x.pixels, x.roles)
            values, e = drawing.score_memory(model, memory, plans, verify=begin == 0)
            if not begin:
                tests.append(dict(corpus=c, direction=lang, **e, **audit(model, memory, plans, values)))
            for i, unit in enumerate(part):
                # target-major order. Diagonal cells are the authenticated pairs.
                costs = [asdict(val) for val in values[4 * i : 4 * (i + 1)]]
                assert len(costs) == 4
                yield dict(**unit, costs=costs)
        print("measured", c, lang, len(units), flush=True)


def check_rows(arm, digest, blocks):
    expected = (u for group in blocks.values() for u in group)
    for result, prototype in zip(load_rows(archive(arm), digest), expected, strict=True):
        matrix = result.pop("costs")
        if result != prototype or len(matrix) != 4:
            raise ValueError("Source or target order changed")
        for j, cell in enumerate(matrix):
            width = len(prototype["targets"][j // 2]["program"])
            row = cell["action"] + cell["ink"]
            if not (
                len(cell["ink"]) == width
                and len(cell["action"]) == width + 1
                and np.isfinite(row).all()
                and min(row) >= 0
            ):
                raise ValueError("Invalid program costs")
        yield matrix


def service(arm, original, future, freeze):
    started = perf_counter()
    src.bounds(16, True)
    if arm not in ARMS or record(arm).exists() or archive(arm).exists():
        raise ValueError("Use a fresh registered arm")
    inputs = qualify(original, future, freeze)
    prompts, reports, _, _, binding = inputs
    blocks, counts = prepared(inputs)
    receipt = reports[arm]
    suite = later if arm in later.VISUAL else emit
    tests = []
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with emit.old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        first = emit.old.energy(owner.gpus)
        pen, parameters = suite.restore(arm, receipt["release"], owner.device)
        assert parameters == receipt["parameters"] and pen.writer.model.cfg.groups >= CAP
        assert torch.equal(pen.writer.model.paint.bank.cpu(), src.pictures())
        assert suite.validated(arm, receipt["release"]) == receipt["model"]
        digest = save_rows(archive(arm), evaluate(pen.writer, prompts, blocks, tests))
        assert len(tests) == 4 and all(t["checked"] > 0 for t in tests)
        n = sum(1 for _ in check_rows(arm, digest, blocks))
        assert n == sum(map(len, blocks.values()))
        last = emit.old.energy(owner.gpus)
        resources = emit.old.resources(started)
        emit.limits(resources)
        assert resources["wall_seconds"] < 3600
        write(
            record(arm),
            dict(
                binding=binding,
                arm=arm,
                release=receipt["release"],
                model=receipt["model"],
                parameters=parameters,
                panels=counts,
                n=n,
                file=digest,
                checks=tests,
                cost=resources,
                start=first,
                end=last,
                board_joules=emit.fit.joules(first, last),
            ),
        )
        print("terminal", sha(record(arm)), arm, n, flush=True)


if __name__ == "__main__":
    service(*sys.argv[1:])
