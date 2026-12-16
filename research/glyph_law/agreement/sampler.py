"""Construct the fixed bilingual teaching stream. Never used in deployment."""

from __future__ import annotations

import random

import numpy as np

from research import stream_arithmetic as old
from research import stream_numbers_panel as panel
from research.stream_turns import key

SEEDS = (8126601, 8126602, 8126603, 8126604, 8126605)
LANG = ("en", "zh")
CELLS = tuple((k, b) for k in panel.OPS for b in panel.BANDS)
PAIRS = 49152
PACK = 64
STEPS = len(CELLS) * PAIRS // PACK
LIMIT = 6
FRESH = ("What value do you get for {}? Respond with digits only.", "{} 得几？仅写答案。")
TERSE = (
    (
        "Answer {} with just the number.",
        "What is {}? Digits only.",
        "Write the result of {}.",
        "Evaluate {}. No explanation.",
        "How much is {}? Just the answer.",
        "Please solve {}.",
        "Give only the number for {}.",
        "Find the value of {}.",
        "{} =",
        "Solve {}. Give the number only.",
        "What does {} equal?",
        "Calculate {}. Just give the result.",
        "What number is {}?",
        "Give me {} in digits.",
        "Evaluate {}.",
        "Can you tell me how much {} is?",
    ),
    (
        "算算{}。",
        "{} 等于几？只写数字。",
        "请计算{}，只回答数字。",
        "给我{}的答案。",
        "只写结果，{}。",
        "{}的值是多少？",
        "求{}，不要过程。",
        "算一下{}，只需要数字。",
        "请问{}是多少？",
        "帮我算{}。",
        "{}的结果呢？",
        "求值：{}",
        "{}等于多少？仅给数字。",
        "请只用数字回答{}。",
        "算出{}的值。",
        "{}=？",
    ),
)


def propose(rng, op, band, held):
    n = 2 + panel.BANDS.index(band)
    group = "sum" if op in "+-" else "product"
    k = n if group == "sum" else 2
    a = int(rng.integers(10 ** (k - 1), 10**k))
    b = int(rng.integers(10 ** (n - 1), 10**n))
    a, b = sorted((a, b))
    address = panel.family(group, a, b)
    if (address[3] < 20) != held:
        return None
    x, s, y, z = panel.equation(group, a, b, bool(rng.integers(2)), op in "-/")
    if s != op or old.arithmetic(x, s, y) != z:
        raise ArithmeticError("Non-integral relation")
    return address, x, y, z


def reserve(earlier, *, count=64, attempts=500000):
    used = {bytes.fromhex(v["family"]) for v in earlier}
    rng = np.random.Generator(np.random.PCG64(SEEDS[0]))
    for op, band in CELLS:
        accepted = 0
        for _ in range(attempts):
            example = propose(rng, op, band, True)
            if example is None or example[0] in used:
                continue
            address, x, y, z = example
            used.add(address)
            for lang, form in zip(LANG, FRESH, strict=True):
                yield dict(
                    id=key(("edge", address.hex(), lang)).hex(),
                    family=address.hex(),
                    operation=op,
                    length=band,
                    language=lang,
                    request=form.format(f"{x} {op} {y}"),
                    answer=str(z),
                )
            accepted += 1
            if accepted == count:
                break


def prompts(x, op, y, z, rng):
    if rng.random() < 0.5:
        return 0, tuple(old.request(x, op, y, z, bool(i), rng, "terse")[0].text for i in range(2))

    def render(choices):
        sym = rng.choice((op, old.SIGNS[op]))
        sep = rng.choice(("", " "))
        return rng.choice(choices).format(f"{x}{sep}{sym}{sep}{y}")

    return 1, tuple(map(render, TERSE))


def examples(per=PAIRS):
    # Separating the typography draws prevents the templates changing the operands.
    rng = np.random.Generator(np.random.PCG64(SEEDS[1]))
    r = random.Random(SEEDS[1])
    for j, (op, band) in enumerate(CELLS):
        count = 0
        while count < per:
            fact = propose(rng, op, band, False)
            if fact is None:
                continue
            address, x, y, z = fact
            form, questions = prompts(x, op, y, z, r)
            yield j, address, x, y, z, form, questions
            count += 1


def schedule():
    a, b = [np.random.Generator(np.random.PCG64(seed)) for seed in SEEDS[2:4]]
    return a.permutation(PACK * STEPS).reshape(STEPS, PACK), b.permutation(45147)[:STEPS]
