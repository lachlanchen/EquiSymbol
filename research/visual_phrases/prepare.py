"""Project the training vocabulary onto photographed glyph addresses.

The signed course provides both the initial pixel array and the teacher-side
piece counts. Segmentation below sees only integer addresses for those pixels.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip
import json
import os
import sys
from time import perf_counter
import numpy as np

from equisymbol.phrase_runs import BOUNDARY, CAPACITY, LIMIT, WIDTH, Lexicon
from research.glyph_law.inputs import bounds, receipt
from research.question_change import paths as d, align

PUBLIC = Path("evidence/stream-v1/visual-phrases")
PRIVATE = Path(".local/stream-v1/visual-phrases")
PROGRAM = Path("research/visual_phrases")
PROTOCOL = "92c65d4427778459ed63fb0df58669cc8e883808d48cdf9d578694f1bca7d13e"
ALIGNMENT = "437f869d6e13b762c42e971f921e46e1d05aab4e55a8ea705f4d27dfdc856211"
REQUESTS = "0ce05cb2bdad284912fae963fbd93461b806ba9d61e53371baab78a8a0297635"
MODEL = "microsoft/Multilingual-MiniLM-L12-H384"
REVISION = "6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf"
ASSETS = {
    "config.json": "933c5fc9b49cf83934fb2e617cea837985a1b5f10db653ecd958c5736de357de",
    "README.md": "b00de73ad9d05ed170233a4d6551d931142fae681547f24152c52738c3da1145",
    "pytorch_model.bin": "cce170910f4d4f3b45be025508f51ef1ad6a1de69f2d46dce7e4603ad31aaaeb",
}
CODE = (
    "equisymbol/phrase_runs.cpp",
    "equisymbol/phrase_runs.py",
    "research/visual_phrases/prepare.py",
    "research/question_change/align.py",
    "research/question_change/paths.py",
)
FILES = ("lexicon.json", "embedding.npy", "owners.bin", "words.bin", "lengths.npy")
REPORT = PUBLIC / "course.json"


def assets():
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    folder = cache / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    for name, pin in ASSETS.items():
        d.check(folder / name, pin)
    return folder


def binding():
    d.check(PUBLIC / "protocol.md", PROTOCOL)
    d.check(PUBLIC.parent / "context-words" / "requests.json", REQUESTS)
    return dict(
        protocol=PROTOCOL,
        alignment=ALIGNMENT,
        course=d.PLAN,
        questions=REQUESTS,
        code={p: d.digest(p) for p in CODE},
        revision=REVISION,
        model=MODEL,
        assets=ASSETS,
        spm=d.ASSETS["sentencepiece.bpe.model"],
    )


def choose(vocab, counts, labels):
    """Select one canonical training piece per physical sequence."""
    gap = labels[" "]
    assert vocab.id_to_piece(5) == "▁"
    selected = [0, 1, 2, 3, 6]
    keys = [(), (), (), (), (gap,)]
    scores = [0.0, 0.0, 0.0, 0.0, vocab.get_score(5)]
    order = sorted(
        (int(i) for i in np.nonzero(counts)[0] if i >= 4 and i != 6), key=lambda i: (-int(counts[i]), i)
    )
    counts_out = Counter()
    seen = set(keys)
    for idx in order:
        piece = vocab.id_to_piece(idx - 1).replace("▁", " ")
        if not piece or len(piece) > LIMIT or not set(piece).issubset(labels):
            counts_out["unavailable"] += 1
            continue
        key = tuple(labels[v] for v in piece)
        if key in seen:
            counts_out["duplicates"] += 1
            continue
        seen.add(key)
        if len(selected) >= CAPACITY:
            counts_out["beyond_budget"] += 1
            continue
        keys.append(key)
        selected.append(idx)
        scores.append(float(vocab.get_score(idx - 1)))
    scores[3] = min(scores) - 10
    assert len(selected) > BOUNDARY and len(selected) == len(set(selected))
    return selected, keys, scores, dict(counts_out)


def roster(cohort):
    from radial.ilm.paper import BookInput

    for name in ("pictures.npy", "keys"):
        d.check(d.COURSE / name, cohort["private"][name])
    with gzip.open(d.COURSE / "rows.jsonl.gz", "rt", encoding="utf-8") as stream:
        chars = set()
        for row in map(json.loads, stream):
            chars.update(row["question"])
            chars.update(row["passage"])
    labels = {c: i + 1 for i, c in enumerate(sorted(chars))}
    table = BookInput("trained").symbols.alphabet.spelling
    images = np.load(d.COURSE / "pictures.npy", allow_pickle=False)
    assert images.shape == (len(labels), 32, 32) and len(labels) < 65536
    hashes = []
    for c, idx in labels.items():
        rgba = table.cell(c).rgba
        x = np.frombuffer(rgba, "u1").reshape(32, 32, 4)
        assert np.all(x[..., 3] == 255) and np.all(x[..., :3] == images[idx - 1, ..., None])
        hashes.append(sha256(rgba).hexdigest())
    assert len(set(hashes)) == len(hashes)
    return labels, hashes


def build():
    _, _, data, _ = align.load(ALIGNMENT)
    seen = np.zeros(250001, np.int64)
    for start in range(0, len(data), 1 << 20):
        seen += np.bincount(data["id"][start : start + (1 << 20)], minlength=len(seen))
    original = assets()
    # The official tokenizer is byte-identical to the instructor's local model.
    b = (d.assets() / "sentencepiece.bpe.model").read_bytes()
    from hashlib import sha1

    assert (
        sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
        == "db9af13bf09fd3028ca32be90d3fb66d5e470399"
    )
    del data
    assert original.is_dir()
    config = json.loads((original / "config.json").read_bytes())
    assert (
        config["hidden_size"] == 384
        and config["num_hidden_layers"] == 12
        and config["num_attention_heads"] == 12
    )
    geo, index, _, _ = d.raw()
    cohort = d.read(d.POPULATION, geo["bindings"]["population"])
    labels, hashes = roster(cohort)
    ids, keys, scores, other = choose(align.pieces(), seen, labels)
    dic = Lexicon(keys, scores)
    keys_len = sum(map(len, keys))
    inventory = dict(
        size=len(keys),
        shapes=len(hashes),
        total_key_marks=keys_len,
        bytes=dic.bytes,
        longest=max(map(len, keys)),
        selected_occurrences=int(seen[ids].sum()),
        original_occurrences=int(seen.sum()),
        other=other,
    )
    lexfile = PRIVATE / "lexicon.json"
    lexfile.write_text(
        json.dumps(dict(keys=keys, scores=scores, hashes=hashes), separators=(",", ":"), allow_nan=False)
    )
    np.save(PRIVATE / "embedding.npy", np.asarray(ids, "<i4"), allow_pickle=False)
    return dic, index, geo, inventory


def project(dic, index, geo):
    x = np.memmap(d.COURSE / "keys", "<u2", mode="r")
    assert int(x.min()) >= 1 and len(x) == geo["cells"] == int((index["q"] + index["p"]).sum())
    assert np.array_equal(index["start"] + index["q"] + index["p"], (index["q"] + index["p"]).cumsum())
    offset = 0
    lengths = []
    covered = 0
    seen_words = 0
    count = 0
    with (PRIVATE / "owners.bin").open("xb") as a, (PRIVATE / "words.bin").open("xb") as b:
        for i in range(0, len(index), 4096):
            r = index[i : i + 4096]
            sizes = np.stack([r["q"], r["p"]], axis=-1)
            stop = int(offset + sizes.sum())
            out = dic.group(x[offset:stop], sizes)
            assert (out.owners & 1023).min() >= 1 and (out.owners & 1023).max() < int(out.lengths.max())
            assert np.count_nonzero(out.words == 1) == out.words.size - int(out.lengths.sum())
            assert np.count_nonzero((out.owners >> 12) & 1) == np.count_nonzero(
                x[offset:stop] == dic.gap
            )
            assert int(out.lengths.min()) >= 6
            count += len(r)
            covered += int(np.count_nonzero((out.owners >> 13) == 0))
            seen_words += int(np.count_nonzero(out.words == 3))
            out.owners.tofile(a)
            out.words.tofile(b)
            lengths.append(out.lengths)
            offset = stop
            if i % 65536 == 0:
                print("project", count, offset, flush=True)
    lengths = np.concatenate(lengths)
    np.save(PRIVATE / "lengths.npy", lengths, allow_pickle=False)
    assert len(lengths) == count == d.COUNT and offset == len(x) and covered + seen_words == offset
    assert (PRIVATE / "owners.bin").stat().st_size == 2 * offset
    assert (PRIVATE / "words.bin").stat().st_size == count * WIDTH * 2
    groups = {}
    for g, name in enumerate(d.NAMES):
        here = index["group"] == g
        groups[name] = dict(
            rows=int(here.sum()),
            cells=int((index["p"][here] + index["q"][here]).sum()),
            positions=int(lengths[here].sum()),
            above_512=int((lengths[here] > 512).sum()),
        )
    return dict(
        rows=count,
        cells=offset,
        covered_cells=covered,
        unseen_cells=seen_words,
        positions=int(lengths.sum()),
        above_512=int((lengths > 512).sum()),
        maximum=int(lengths.max()),
        groups=groups,
    )


def prepare(pin):
    start = perf_counter()
    root = bounds(10, False)
    assert __debug__ and pin == PROTOCOL
    record = binding()
    if REPORT.exists() or PRIVATE.exists():
        raise FileExistsError("Preserve the original course")
    PRIVATE.mkdir(parents=True)
    trie, index, geo, inventory = build()
    print("lexicon", inventory, flush=True)
    ranking = project(trie, index, geo)
    assert len(index) == d.COUNT
    r = dict(
        bindings=record,
        kernel=trie.compilation,
        lexicon=inventory,
        projection=ranking,
        private={k: d.digest(PRIVATE / k) for k in FILES},
    )
    r["cost"] = receipt(root, start)
    assert not r["cost"]["swap_bytes"] and r["cost"]["seconds"] <= 5400
    d.save(REPORT, r)


def verify(pin):
    sealed = d.read(REPORT, pin)
    assert set(sealed["private"]) == set(FILES) and sealed["bindings"] == binding()
    for k, v in sealed["private"].items():
        d.check(PRIVATE / k, v)
    return sealed


if __name__ == "__main__":
    prepare(*sys.argv[1:])
