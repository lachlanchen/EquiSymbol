"""Independent check from the rejoined physical strips and original Parquet rows."""

import ast
from collections import defaultdict, Counter
from hashlib import sha256
from itertools import combinations
import math
import struct
import sys
import unicodedata
from zipfile import ZipFile

import numpy as np
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import surface
from radial.ilm.tokens import lexicon
from research.visual_dialogue import common as c
from . import corpus, fetch, seal, study as s, write


def photograph_table():
    """Walk the original page order, then choose the distinct questions anew."""
    fetch.authenticate()
    items = {}
    groups = defaultdict(dict)
    for i, (_, page, _, image) in enumerate(corpus.photos("test")):
        key = sha256(struct.pack(">II", *image.size) + image.tobytes()).hexdigest()
        group = (page["lang"], key)
        for j, entry in enumerate(ast.literal_eval(page["qa_pairs"].strip())):
            q = entry["question"]
            code = f"{i}/{j}"
            ref = entry["answer"]
            options = [ref] if isinstance(ref, str) else ref
            items[code] = dict(
                group=group,
                question=sha256(q.encode()).hexdigest(),
                mate=None,
                answers=[x for x in options if x.strip()],
                control=False,
                first=None,
            )
            if q.strip():
                groups[group].setdefault(q, code)
        groups.setdefault(group, {})
    for lang in s.LANG:
        photos = sorted(key for label, key in groups if label == lang)
        for rank, key in enumerate(photos):
            qq = groups[lang, key]
            order = sorted(
                qq,
                key=lambda x: sha256(("contrast/469/question/" + x).encode()).digest(),
            )
            top = [qq[x] for x in order[:2]]
            for j, code in enumerate(top):
                items[code].update(
                    control=rank < 64,
                    first=j,
                    mate=top[1 - j] if len(top) == 2 else None,
                )
    return items


def compare_text(value, options, eligible):
    def tidy(x, fold):
        string = unicodedata.normalize("NFKC", x)
        return tuple((string.casefold() if fold else string).split())

    return (
        eligible and tidy(value, True) in {tidy(v, True) for v in options},
        eligible and tidy(value, False) in {tidy(v, False) for v in options},
        eligible and value in set(options),
    )


def inspect(rows, release, originals):
    """Validate marks independently of the serialized prediction text."""
    ink = lexicon()
    alphabet = surface.partner().joint.alphabet
    checks = 0
    for key, original in originals.items():
        row = rows[key]
        mate = original["mate"]
        assert (row["language"], row["photo"]) == original["group"]
        assert original["question"] == row["question"]
        assert (
            row["control"] == original["control"] and row["first"] == original["first"]
        )
        assert row["pair"] == bool(mate)
        assert row["alternatives"] == len(original["answers"])
        different = bool(
            mate
            and original["answers"]
            and originals[mate]["answers"]
            and original["answers"][0] != originals[mate]["answers"][0]
        )
        assert row["different"] == different
    for arm, view in s.KEYS:
        name = write.key(arm, view)
        pending = {k for k, r in originals.items() if view == "picture" or r["control"]}
        for block in release["conditions"][name]["blocks"]:
            root = write.root(arm, view, block["first"])
            meta = seal.confirm(root, block["sha"])
            with ZipFile(root / write.GALLERY) as archive:
                for record in c.consume(root / write.RAW, meta["files"][write.RAW]):
                    code = record["request"]
                    pending.remove(code)
                    original = originals[code]
                    assert record["question"] == original["question"]
                    assert record["source"] == original["group"][1]
                    buf = archive.read(record["packet"] + ".eqg")
                    assert sha256(buf).hexdigest() == record["packet"]
                    carried = Carrier.receive(ink, buf)
                    assert not carried.corrections
                    order = record["record"]
                    word = alphabet.spelling.bytes(carried.ink)
                    try:
                        text = word.decode("utf8")
                    except UnicodeDecodeError:
                        text = None
                    valid = (
                        order["stop"] in ("close", "stop")
                        and bool(text and text.strip())
                        and record["display"]["status"] == "complete"
                    )
                    r = rows[code]["answers"][name]
                    assert text == order["text"]
                    assert r["steps"] == len(order["feedback"])
                    assert (
                        r["visible"] == carried.ink.fingerprint
                        and r["raw"] == order["raw"]
                    )
                    assert (
                        r["stop"] == order["stop"]
                        and r["status"] == record["display"]["status"]
                    )
                    assert (r["exact"], r["sensitive"], r["literal"]) == compare_text(
                        text, original["answers"], valid
                    )
                    partner = original["mate"]
                    other = originals[partner]["answers"] if partner else ()
                    assert r["companion"] == compare_text(text, other, valid)[0]
                    checks += 1
        for key in pending:
            record = rows[key]["answers"][name]
            assert (
                record["status"] == "input_error"
                and not record["exact"]
                and record["visible"] is None
            )
        assert len(pending) == release["conditions"][name]["failures"]
    return checks


def verify_clusters(table, records, tag):
    subset = tag.startswith("control_")
    pairs = not tag.endswith("question")
    distinct = tag.endswith("different")
    assert table["seed"] == 1200469 + int(subset)
    order = (
        ["ink_picture", "paint_picture", "ink_typed", "paint_typed", "paint_exchange"]
        if subset
        else ["ink_picture", "answer_picture", "index_picture", "paint_picture"]
    )
    assert table["arms"] == order
    counts = defaultdict(list)
    for r in records:
        if (
            (subset and not r["control"])
            or (pairs and not r["pair"])
            or (distinct and not r["different"])
        ):
            continue
        counts[r["language"], r["photo"]].append(
            [r["answers"][k]["exact"] for k in order]
        )
    cluster = {}
    for k, rr in counts.items():
        if pairs:
            assert len(rr) == 2
            cluster[k] = (1, *[int(all(a)) for a in zip(*rr)])
        else:
            cluster[k] = (len(rr), *[sum(a) for a in zip(*rr)])
    for lang, v in table["language"].items():
        check = Counter(row for (code, _), row in cluster.items() if lang == code)
        assert sorted(check.items()) == [(tuple(a), n) for a, n in v]
    multiplicity = Counter(id_ for _, id_ in cluster)
    assert table["shared"] == sum(x > 1 for x in multiplicity.values())
    if table["shared"]:
        zero = (0,) * (len(order) + 1)
        check = Counter(
            tuple(
                x
                for lang in sorted(table["language"])
                for x in cluster.get((lang, id_), zero)
            )
            for id_ in multiplicity
        )
        assert sorted(check.items()) == [(tuple(a), n) for a, n in table["joint"]]
    else:
        assert table["joint"] is None


def resample(table, saved, draws=10000):
    """Replay the published rows by a separate column-wise implementation."""
    arms = table["arms"]
    langs = sorted(table["language"])
    checked = 0
    max_error = 0.0

    def close(a, b):
        nonlocal max_error
        gap = abs(float(a) - float(b))
        if not math.isfinite(gap) or gap > 1e-12:
            raise ArithmeticError("Contrast changed")
        max_error = max(max_error, gap)

    def compare(out, rates, simulations):
        nonlocal checked
        assert out["draws"] == len(simulations)
        for j, arm in enumerate(arms):
            close(out["values"][arm], rates[j])
        for i, j in combinations(range(len(arms)), 2):
            record = out["comparisons"][arms[j] + "-" + arms[i]]
            close(record["difference"], rates[j] - rates[i])
            if len(simulations):
                x = simulations[:, j] - simulations[:, i]
                for left, right in zip(
                    np.quantile(x, [0.025, 0.975]), record["ci"], strict=True
                ):
                    close(left, right)
                checked += 1
            else:
                assert record["ci"] is None

    def sample(bag, rng):
        data = np.array([v for v, m in bag for _ in range(m)], dtype=np.int64)
        n = len(data)
        totals = np.empty((draws, data.shape[1]), np.int64)
        for at in range(0, draws, 97):
            b = totals[at : at + 97]
            ids = rng.integers(n, size=(len(b), n))
            for j in range(data.shape[1]):
                b[:, j] = data[:, j][ids].sum(axis=1)
        return data, totals

    rng = np.random.default_rng(table["seed"])
    rate = []
    sims = []
    total = np.zeros(1 + len(arms), np.int64)
    for lang in langs:
        bag = table["language"][lang]
        if not bag:
            assert lang in saved["absent"]
            continue
        matrix, sample_sums = sample(bag, rng)
        agg = matrix.sum(axis=0)
        total += agg
        stats = saved["language"][lang]
        assert stats["denominator"] == agg[0] and stats["photographs"] == len(matrix)
        assert [stats["hits"][k] for k in arms] == agg[1:].tolist()
        rate.append(agg[1:] / agg[0])
        sims.append(sample_sums[:, 1:] / sample_sums[:, 0, None])
        compare(stats, rate[-1], sims[-1])
    assert saved["denominator"] == total[0]
    assert [saved["hits"][k] for k in arms] == total[1:].tolist()
    if rate:
        for arm, value in zip(arms, total[1:] / total[0], strict=True):
            close(value, saved["pooled"][arm])
        mean = sum(rate) / len(rate)
        compare(saved["macro"], mean, sum(sims) / len(sims))
        if table["shared"]:
            _, sample_sums = sample(
                table["joint"], np.random.default_rng(table["seed"])
            )
            columns = np.split(sample_sums, len(langs), axis=1)
            columns = [v for k, v in zip(langs, columns) if k not in saved["absent"]]
            valid = np.logical_and.reduce([v[:, 0] > 0 for v in columns])
            compare(
                saved["joint"],
                mean,
                sum(v[valid, 1:] / v[valid, :1] for v in columns) / len(columns),
            )
    else:
        assert saved["macro"] is None
    return checked, max_error


def main(pin):
    t = s.begin("recount")
    rec = s.read("result", pin)
    verified, generated = seal.all_images(rec["sealed"])
    assert rec["draws"] == 10000 and verified["passed"]
    vectors = c.read(s.A / "vectors.json", rec["vectors"])
    saved = list(c.consume(s.W / "judgments.jsonl.gz", rec["ledger"]))
    rows = {r["key"]: r for r in saved}
    labels = photograph_table()
    assert len(saved) == len(rows) and rows.keys() == labels.keys()
    count = inspect(rows, generated, labels)
    checked, drift = 0, 0.0
    assert len(vectors) == 6
    for panel, table in vectors.items():
        verify_clusters(table, saved, panel)
        n, diff = resample(table, rec["estimates"][panel])
        checked += n
        drift = max(drift, diff)

    def lower(key, comparison, reverse=False):
        stats = rec["estimates"][key]
        if stats["absent"]:
            return False
        ci = stats["macro"]["comparisons"][comparison]["ci"]
        return ci[1] < 0 if reverse else ci[0] > 0

    assert rec["decision"]["answer"] == lower("question", "answer_picture-ink_picture")
    assert rec["decision"]["paint"] == all(
        [
            lower("question", "paint_picture-answer_picture"),
            lower("question", "paint_picture-index_picture"),
            lower("pair", "paint_picture-ink_picture"),
            lower("control_question", "paint_exchange-paint_picture", True),
        ]
    )
    bindings = rec["bindings"] | s.bind(
        s.path("result"), s.A / "vectors.json", s.R / "recount.py"
    )
    s.publish(
        "recount",
        t,
        bindings,
        result=pin,
        questions=len(saved),
        packets=count,
        intervals=checked,
        maximum_error=drift,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
