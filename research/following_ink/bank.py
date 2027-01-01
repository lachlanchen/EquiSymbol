"""Compile the original merge rules down to the camera alphabet."""

from copy import deepcopy
import json
import sys

from tokenizers import Tokenizer
from equisymbol.ink_translation.addresses import Surface
from equisymbol.following_ink.runs import English, ALPHABET
from . import study as s
from .study import c

FILE = "addresses.json"
START = "English:\n"
TASK = "\nChinese:\n"


def unpack(w):
    missing = (*range(33), *range(127, 161), 173)
    return bytes(n if n < 256 else missing[n - 256] for n in map(ord, w))


def prepare(grid, original):
    surface = Surface(grid)
    # BPE is exclusively a visual-run compressor. Added special tokens must
    # not have a text match, even when the entire instruction is pictured.
    spec = deepcopy(original)
    spec.update(added_tokens=[], normalizer=None, truncation=None, padding=None)
    full = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
    bpe = spec["model"]
    before = bpe["vocab"]
    by_order = sorted(before, key=before.get)
    assert len(by_order) == 151643
    all_parts = [unpack(word) for word in by_order]
    assert all(before[k] == i for i, k in enumerate(by_order))
    seed = [[], [151645]]
    for name in surface.names[2:]:
        pieces = full.encode(name, add_special_tokens=False).ids
        assert pieces and b"".join(all_parts[i] for i in pieces) == name.encode()
        seed.append(pieces)
    assert len(seed) == ALPHABET
    shared = {xs[0]: i for i, xs in enumerate(seed) if len(xs) == 1}

    def slot(i):
        if i not in shared:
            shared[i] = len(seed)
            seed.append([i])
        return shared[i]

    def controls(name):
        return [slot(i) for i in full.encode(name, add_special_tokens=False).ids]

    prefix = controls(START)
    suffix = controls(TASK)
    words = []
    vocab = {}
    projection = []
    for i, key in enumerate(by_order):
        word = all_parts[i]
        if (word and all(32 <= v < 127 for v in word)) or word == b"\x7f":
            vocab[key] = len(words)
            projection.append(slot(i))
            words.append(word.hex())
    bpe["vocab"] = vocab
    bpe["merges"] = [[a, b] for a, b in bpe["merges"] if a + b in vocab]
    encoder = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
    result = dict(
        encoder=encoder.to_str(),
        words=words,
        projection=projection,
        seed=seed,
        prefix=prefix,
        suffix=suffix,
    )
    view = English(result)
    samples = [
        b"123 555-3513 00:33 on Sunday.",
        bytes(range(32, 128)),
        b"<|im_start|>",
        b"\x7f a a",
        b"a\x7f a",
        b"    ",
        b"USD 4.50?",
    ]
    for sample, run in zip(samples, view.many(samples), strict=True):
        assert run == view.encode(sample)
        if 127 not in sample:
            ids = full.encode(sample.decode("ascii"), add_special_tokens=False).ids
            assert list(run.keys) == prefix + [slot(i) for i in ids] + suffix
    assert len(seed) == view.size
    stats = dict(
        source=len(vocab),
        shared=len(set(projection).intersection(range(ALPHABET))),
        rows=view.size,
        controls=view.control,
        images=ALPHABET - 2,
        single=sum(len(t) == 1 for t in seed[2:ALPHABET]),
        multi=sum(len(t) > 1 for t in seed[2:ALPHABET]),
        merges=len(bpe["merges"]),
        original=len(before),
        longest=max(map(len, view.spellings)),
    )
    return result, stats


def main(rule):
    assert rule == s.PLAN
    t, b = s.begin(
        "bank",
        s.R / "bank.py",
        s.E / "runs.py",
        s.initial.path("book"),
        s.pretrain("tokenizer.json"),
        s.pretrain("config.json"),
    )
    data, report = prepare(s.inventory()["grid"], c.read(s.pretrain("tokenizer.json")))
    pin = c.save(s.W / FILE, data)
    assert c.read(s.W / FILE, pin) == data
    print(report, flush=True)
    s.finish(
        "bank",
        t,
        b,
        files={FILE: pin},
        size=report,
        revision=s.REVISION,
        source=s.OLD["book"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
