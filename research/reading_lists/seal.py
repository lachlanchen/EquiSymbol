"""Authenticate all source and returned images before loading any lists."""

from collections import Counter
from io import BytesIO
from functools import lru_cache
from zipfile import ZipFile
import math
import sys
import numpy as np
from PIL import Image
from radial.ilm.tokens import lexicon
from equisymbol import visual_terms as alphabet
from equisymbol.optics import press
from equisymbol.visible_reply import Carrier
from research.answer_sets import seal as checks, emit as previous, pictures as p
from . import study as s, paired as emit, numerical
from .study import c, old

OUT = "checked.jsonl.gz"


def verify_answer(
    entry, former, photo, req, advance, get, raw, decode, reg, vocab, stats
):
    source = list(map(c.digest, req)) if req is not None else None
    assert entry["source"] == former["source"] == source
    a = former["answer"]
    answer = entry["answer"]
    if source is None:
        assert (
            a is answer is None and former["error"] == entry["error"] == "unsupported"
        )
        stats["missing"] += 1
        return dict(items=None, policy=None)
    assert all(
        math.isfinite(entry[k]) and entry[k] >= 0 for k in ("eyes", "choice", "elapsed")
    )
    assert entry["elapsed"] >= entry["eyes"] and entry["elapsed"] >= entry["choice"]
    n = a["n"]
    assert all(a[k] == entry[k] for k in ("n", "prompt", "cut")) and not former["error"]
    if isinstance(req[0], str):
        ink = alphabet.paint(req[0])
        keys = list(map(alphabet.key, ink.cells))
        assert len(keys) == n
        cuts = None
    else:
        assert photo is not None
        keys, cuts = checks.restore_keys(a, raw, vocab, photo)
        ink = None
    full = np.frombuffer(get(entry["rates"]), "<f8").reshape(n, 96)
    columns = raw(a["rates"])
    current = previous.table(full, a2selection(a))
    assert len(current) == len(columns) and int(current != columns) == entry["changed"]
    checks.modes(columns, keys, a["mode"])
    checks.modes(current, keys, entry["numeric"])
    assert emit.actions(entry["numeric"]) == emit.actions(a["mode"])
    assert emit.actions(entry["mode_items"]) == emit.actions(a["items"])
    compare_rates(np.frombuffer(columns, "<f8"), np.frombuffer(current, "<f8"), stats)
    stats["rates"] += n * 96
    stats["retained"] += 96 + n * len(a["mode"]["inspected"])
    if entry["error"]:
        assert answer is None and entry["error"] != "unsupported"
        # Do not remove a rejected input from denominators.
        stats["budget"] += 1
        return dict(items=None, policy=None)
    decision = answer["policy"]
    gap = numerical.verify(keys, full, decision)
    stats["max_drift"] = max(stats["max_drift"], gap)
    stats["orders"] += 1
    stats["utilities"] += len(decision["utility"])
    stats["tiny_margin"] += int(decision["margin"] < 1e-10)
    captions = []
    for a0, part in zip(answer["items"], decision["ranking"], strict=True):
        i, j = part["start"], part["end"]
        assert (i, j) == (a0["start"], a0["stop"]) and a0["n"] == n and 1 <= j - i <= 96
        assert a0["probability"] == -math.expm1(-part["mass"])
        stats["marks"] += checks.old.pixels(a0, decode, (), reg, ink, photo, cuts)
        addresses = (
            list(range(i, j)) if ink is not None else p.project(a0["boxes"], advance)
        )
        captions.append(
            dict(
                start=i,
                stop=j,
                source=addresses,
                text=a0["text"],
                display=a0["display"],
                original=a0["original"],
            )
        )
    count = decision["sizes"]["mode"]
    assert (
        sorted(answer["items"][:count], key=lambda r: (r["start"], r["stop"]))
        == entry["mode_items"]
    )
    stats["visible"] += len(captions)
    public = {
        k: decision[k]
        for k in ("types", "total", "mean", "sizes", "log_exact", "margin")
    }
    public.update(f1={m: decision["utility"][k] for m, k in decision["sizes"].items()})
    return dict(items=captions, policy=public)


def compare_rates(old_values, observed, stats):
    """Check every saved total and occurrence. The final list cannot replace this check."""
    assert old_values.shape == observed.shape and old_values.size >= 96
    assert np.isfinite(old_values).all() and np.isfinite(observed).all()
    delta = abs(old_values - observed)
    relative = delta / np.maximum(np.maximum(abs(old_values), abs(observed)), 1.0e-300)
    assert np.isfinite(delta).all() and delta.max() < 1.0e-4 and relative.max() < 1.0e-4
    stats["tables_changed"] += int(bool(np.any(delta)))
    stats["totals_changed"] += int(np.count_nonzero(delta[:96]))
    stats["occurrences_changed"] += int(np.count_nonzero(delta[96:]))
    stats["max_retained_delta"] = max(stats["max_retained_delta"], float(delta.max()))
    stats["max_retained_relative"] = max(
        stats["max_retained_relative"], float(relative.max())
    )


def a2selection(a):
    from types import SimpleNamespace

    return SimpleNamespace(inspected=a["mode"]["inspected"])


def main(digest):
    assert __debug__
    t, b = s.begin(
        "seal",
        *emit.files(),
        s.R / "seal.py",
        s.R / "numerical.py",
        old.R / "seal.py",
        checks.old.s.R / "seal.py",
        s.E / "visual_terms.py",
        s.E / "optics.py",
        s.E / "visible_reply.py",
        "tests/test_list_choice_independent.py",
        c.check(s.path("read"), digest),
    )
    run = s.read("read", digest)
    prior = old.read("read-pooled", s.READ)
    assert run["prior"] == s.READ and run["weights"] == prior["weights"]
    reg = alphabet.paint(" ").cells + press().cells
    vocab = list(map(alphabet.key, reg))
    token = lexicon()
    book = old.read("pictures", prior["pictures"])
    roster = list(old.rows(book, p.INDEX))
    seen = set()
    stats = {k: Counter() for k in p.VIEWS}

    def records():
        with ZipFile(s.file(run, emit.PACKET)) as z, ZipFile(
            old.file(book, p.PAPER)
        ) as printed, ZipFile(old.file(prior, previous.packet("pooled"))) as archive:

            def raw(key):
                blob = archive.read(key)
                assert c.digest(blob) == key
                return blob

            def get(key):
                blob = z.read(key)
                assert c.digest(blob) == key
                seen.add(key)
                return blob

            @lru_cache(maxsize=128)
            def decode(h):
                return Carrier.receive(token, get(h))

            for (item, page, q), entry, former in zip(
                p.pairs(roster),
                s.rows(run, emit.LEDGER),
                old.rows(prior, previous.listing("pooled")),
                strict=True,
            ):
                assert all(entry[k] == v == former[k] for k, v in item.items())
                mode = item["mode"]
                stats[mode]["requests"] += 1
                req = p.material(printed, page, q, mode)
                advance = photo = None
                if mode != "typed" and req:
                    advance = np.frombuffer(
                        p.snapshot(printed, page["p"], "advance"), "<f8"
                    ).reshape(-1, 4)
                    assert len(advance) == len(page["passage"])
                    with Image.open(BytesIO(req[0])) as pic:
                        photo = pic.convert("RGBA")
                row = verify_answer(
                    entry,
                    former,
                    photo,
                    req,
                    advance,
                    get,
                    raw,
                    decode,
                    reg,
                    vocab,
                    stats[mode],
                )
                if not item["ordinal"] % 500:
                    print(
                        mode,
                        item["ordinal"],
                        len(seen),
                        stats[mode]["max_drift"],
                        flush=True,
                    )
                yield dict(**item, **row, error=entry["error"])
            assert (
                run["packets"] == len(seen) == len(z.infolist())
                and set(z.namelist()) == seen
            )

    out = c.rows(s.W / OUT, records())
    for k, h in stats.items():
        assert h["requests"] == h["missing"] + h["budget"] + h["orders"] == len(roster)
        assert h["rates"] == run["logs"][k]["counts"]["rates"]
    size = sum(p.stat().st_size for p in s.W.rglob("*") if p.is_file())
    assert size < (15 << 30)
    s.finish(
        "seal",
        t,
        b,
        read=digest,
        files={OUT: out},
        study_bytes=size,
        counts={k: dict(h) for k, h in stats.items()},
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
