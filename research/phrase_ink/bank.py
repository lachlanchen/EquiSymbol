"""Compile a tied table including one usable action per physical shape."""

import copy
from collections import Counter
import json
import sys

from tokenizers import Tokenizer
from equisymbol.ink_translation.addresses import Surface
from equisymbol.phrase_ink import alphabet as a
from research.following_ink import bank as original
from . import study as s
from .study import c

FILE = "alphabet.json"


def ordinary(data):
    spec = copy.deepcopy(data)
    spec.update(added_tokens=[], normalizer=None, truncation=None, padding=None)
    return Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))


def build(surface, tokenizer, english):
    bpe = ordinary(tokenizer)
    rows = sorted(tokenizer["model"]["vocab"].items(), key=lambda x: x[1])
    assert len(rows) == 151643
    paths = [[]]
    seeds = [[a.EOS]]
    previous = {a.EOS: 0}
    for j, (label, i) in enumerate(rows):
        assert i == j
        try:
            word = original.unpack(label).decode("utf-8")
            if not 1 <= len(word) <= a.MAX_WIDTH:
                continue
            path = [surface.destination[x] for x in word]
        except (UnicodeError, KeyError):
            continue
        previous[i] = len(seeds)
        seeds.append([i])
        paths.append(path)
    singles = {path[0] for path in paths if len(path) == 1}
    for g in range(2, 8288):
        if g not in singles:
            token = bpe.encode(surface.names[g], add_special_tokens=False).ids
            assert len(token) > 1
            paths.append([g])
            seeds.append(token)

    def compact(k):
        if k not in previous:
            previous[k] = len(seeds)
            seeds.append([k])
        return previous[k]

    def control(string):
        return [compact(k) for k in bpe.encode(string, add_special_tokens=False).ids]

    # No special-token recognition along the user path.
    start = compact(a.IM)
    pre = [start] + control("user\n" + a.INSTRUCTION + "\n\n")
    post = [0] + control("\n") + [start] + control("assistant\n")
    lookup = []
    for k in english["projection"]:
        (old,) = english["seed"][k]
        lookup.append(compact(old))
    table = dict(
        prefix=pre,
        suffix=post,
        reader=english["encoder"],
        spell=english["words"],
        input=lookup,
        paths=paths,
        seeds=seeds,
    )
    abc = a.Alphabet(table)
    for raw in (b"Test 42%: 50,000.", b"<|im_end|>", bytes(range(32, 128)), b"f\x7f1"):
        ids = abc.read(raw)
        expect = [a.IM] + bpe.encode(
            "user\n" + a.INSTRUCTION + "\n\n", add_special_tokens=False
        ).ids
        expect += bpe.encode(raw.decode("ascii"), add_special_tokens=False).ids
        expect += (
            [a.EOS]
            + bpe.encode("\n", add_special_tokens=False).ids
            + [a.IM]
            + bpe.encode("assistant\n", add_special_tokens=False).ids
        )
        assert [[z] for z in expect] == [seeds[k] for k in ids]
    stats = dict(
        ordinary=len(rows),
        sources=len(lookup),
        actions=len(paths),
        seeds=len(seeds),
        controls=len(pre) + len(post),
        singletons=len(singles),
        constructed=8286 - len(singles),
        widths={str(k): v for k, v in Counter(map(len, paths)).items()},
    )
    return table, stats


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin(
        "bank",
        s.R / "bank.py",
        s.E / "alphabet.py",
        s.old.R / "bank.py",
        s.old.path("bank"),
        s.initial.path("book"),
    )
    tokenizer = c.read(a.DIRECTORY / "tokenizer.json", a.TOKEN)
    c.check(a.DIRECTORY / "config.json", a.CONFIG)
    c.check(a.DIRECTORY / "model.safetensors.index.json", a.INDEX)
    english = c.read(s.old.file(s.prior("bank"), original.FILE))
    surface = Surface(s.old.inventory()["grid"])
    table, info = build(surface, tokenizer, english)
    digest = c.save(s.W / FILE, table)
    assert c.read(s.W / FILE, digest) == table
    print(info, flush=True)
    s.finish(
        "bank",
        t,
        b,
        files={FILE: digest},
        source=s.ARCHIVES["bank"],
        revision=a.REVISION,
        tokenizer=a.TOKEN,
        index=a.INDEX,
        config=a.CONFIG,
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
