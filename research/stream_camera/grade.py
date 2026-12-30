"""Score question answers and pixel addresses together, after both phones and desktops."""

from collections import Counter
import math
import re
import string
import sys
import unicodedata
from zipfile import ZipFile

import numpy as np
from rapidfuzz.distance import Levenshtein
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from . import emit, origin, render, select, study as s
from .study import c

LEDGER = "values.jsonl.gz"
ARMS = ("stream", "region", "displaced", "typed", "clean")
CORE = ("f1", "exact", "physical", "answered", "both")
OTHERS = ("bank", "quoted", "quoted_exact", "placed", "unknown", "history")
KEYS = CORE + OTHERS
NAMES = select.COLLECTIONS
DEVICES = render.VIEWS
DELETE = str.maketrans("", "", string.punctuation)
SEED = s.SEED
REPEATS = 10_000


def normalize(text):
    t = text.lower().translate(DELETE)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", t).split())


def score(text, reference):
    if not text or not text.strip() or not reference.strip():
        return False, 0.0
    a, b = map(normalize, (text, reference))
    p, q = a.split(), b.split()
    same = sum((Counter(p) & Counter(q)).values())
    return a == b, 2 * same / (len(p) + len(q)) if same else 0.0


def clean(text):
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKC", text).casefold()
        if ch.isalnum() or ch == "\ufffc"
    )


def errors(doc, expected, z):
    a = clean(expected)
    if doc is None:
        return len(a), len(a)
    text = doc["text"]
    if text is None:
        glyphs = Carrier.receive(lexicon(), z.read(doc["sha"])).characters
        text = "".join(k if k is not None else "\ufffc" for k in glyphs)
    return Levenshtein.distance(a, clean(text)), len(a)


def positions(text, frame, boxes):
    if not boxes or not frame:
        return set()
    assert len(frame["boxes"]) == len(text)
    rect = np.asarray(boxes)
    x, y = np.array(frame["boxes"], np.float64)[:, :2].T
    a, b, r, h = rect.T
    within = (a <= x[:, None]) & (x[:, None] < r) & (b <= y[:, None]) & (y[:, None] < h)
    return {int(i) for i in np.flatnonzero(within.any(1)) if not text[i].isspace()}


def targets(text, refs):
    result = []
    for row in refs:
        word = select.preserve(row["text"])
        left = row["answer_start"]
        right = left + len(word)
        valid = 0 <= left < right <= len(text) and text[left:right] == word
        ids = (
            {j for j in range(left, right) if not text[j].isspace()} if valid else set()
        )
        result.append((word, ids))
    return result


def measure(out, frame, row, refs, arm, query, z):
    success = out["stop"] == "complete"
    text = out["answer"]["text"] if success else None
    physical = placed = exact = False
    f1 = 0.0
    quote = success and out["word"] is None
    indices = (
        positions(row["passage"], frame, out["boxes"])
        if quote and arm not in ("clean", "displaced")
        else set()
    )
    for gold, area in refs:
        same, match = score(text, gold)
        f1 = max(match, f1)
        exact |= same
        # Correct words copied from the wrong occurrence do not locate an answer.
        if area and len(area & indices) * 5 >= 4 * max(len(area), len(indices)):
            placed = True
            physical |= same
    return dict(
        f1=f1,
        exact=int(exact),
        physical=int(physical),
        answered=int(success),
        bank=int(success and not quote),
        quoted=int(quote),
        quoted_exact=int(exact and quote),
        placed=int(placed),
        unknown=int(success and text is None),
        history=int(success and out["previous"]),
        surface=out["answer"]["sha"] if success else None,
        seconds=out["seconds"],
        page_edit=errors(out.get("page"), row["passage"], z)
        if arm != "displaced"
        else None,
        query_edit=errors(out.get("question"), query, z),
    )


def join(pin):
    receipt = s.read("seal", pin)
    assert receipt["verified"]
    reply = s.read("read", receipt["read"])
    pics = s.read("render", receipt["render"])
    source = s.read("source", pics["source"])
    assert reply["render"] == receipt["render"]
    return receipt, reply, pics, source


def generate(pin, census):
    receipt, responses, rendered, source = join(pin)
    pool = list(s.rows(source, select.SOURCES))
    raw = {name: origin.original(name) for name in NAMES}
    measures = {(x["index"], x["view"]): x for x in s.rows(rendered, render.GEOMETRY)}
    assert len(measures) == 2 * len(pool)
    predictions = {
        (r["position"], r["view"], r["arm"]): r for r in s.rows(responses, emit.LOG)
    }
    assert len(predictions) == 9 * len(pool)
    with ZipFile(s.file(responses, emit.MEDIA)) as blobs:
        for i, row in enumerate(pool):
            collection = row["corpus"]
            p = raw[collection][row["document"]]["paragraphs"][row["paragraph"]]
            assert (
                i == row["ordinal"]
                and c.digest(select.preserve(p["context"])) == row["id"]
            )
            gold = []
            for j, q in enumerate(p["qas"][:2]):
                assert (
                    c.digest(q["id"]) == row["identifiers"][j]
                    and select.preserve(q["question"]) == row["questions"][j]
                )
                refs = targets(row["passage"], q["answers"])
                gold.append(refs)
                tab = census[collection]
                tab["alternatives"] += len(refs)
                tab["unlocated"] += sum(not ids for _, ids in refs)
                tab["without_reference"] += int(not refs)
                tab["without_location"] += int(not any(ids for _, ids in refs))
            units = {}
            for face in DEVICES:
                coordinates = measures[i, face]
                assert coordinates["id"] == row["id"]
                film = coordinates["items"][0]
                lanes = {}
                for arm in ARMS:
                    sample = predictions[i, face if arm != "clean" else "clean", arm]
                    assert sample["id"] == row["id"]
                    answers = [
                        measure(o, film, row, refs, arm, query, blobs)
                        for o, refs, query in zip(
                            sample["events"], gold, row["questions"], strict=True
                        )
                    ]
                    both = int(all(a["exact"] for a in answers))
                    lanes[arm] = dict(
                        open=sample["open_seconds"],
                        total=sample["seconds"],
                        answers=[dict(record, both=both) for record in answers],
                    )
                units[face] = lanes
            yield dict(
                id=row["id"],
                ordinal=i,
                corpus=collection,
                cluster=row["cluster"],
                modes=units,
            )


def pack(records):
    out = np.array(
        [
            [
                [
                    [[p[k] for k in KEYS] for p in row["modes"][dev][arm]["answers"]]
                    for arm in ARMS
                ]
                for dev in DEVICES
            ]
            for row in records
        ],
        dtype=np.float64,
    )
    assert (
        out.shape == (len(records), 2, len(ARMS), 2, len(KEYS))
        and np.isfinite(out).all()
    )
    assert out.min() >= 0 and out.max() <= 1
    return out


def point_ci(value, draws):
    a, b = np.quantile(draws, [0.025, 0.975], method="linear")
    return dict(value=float(value), lo=float(a), hi=float(b))


def bundles(point, samples):
    result = {}
    for v, face in enumerate((*DEVICES, "all")):
        val = point[v] if v < 2 else point.mean(0)
        batch = samples[:, v] if v < 2 else samples.mean(1)

        def info(baseline=None):
            return {
                arm: {
                    key: point_ci(
                        val[j, k] if baseline is None else val[0, k] - val[j, k],
                        batch[:, j, k]
                        if baseline is None
                        else batch[:, 0, k] - batch[:, j, k],
                    )
                    for k, key in enumerate(CORE)
                }
                for j, arm in enumerate(ARMS)
                if baseline is None or j
            }

        result[face] = dict(estimate=info(), delta=info("stream"))
    return result


def strata(records):
    seed = np.random.Generator(np.random.PCG64(SEED))
    arrays = pack(records)[..., : len(CORE)].mean(3)
    strata = {}
    counts = {}
    whole = 0
    for name in NAMES:
        index = [i for i, r in enumerate(records) if r["corpus"] == name]
        labels = [records[i]["cluster"] for i in index]
        distinct, groups = np.unique(labels, return_inverse=True)
        n = len(distinct)
        sizes = np.bincount(groups)
        rolls = seed.integers(n, size=(REPEATS, n))
        data = arrays[index]
        clusters = np.zeros((n, *data.shape[1:]))
        np.add.at(clusters, groups, data)
        draws = clusters[rolls].sum(1) / sizes[rolls].sum(1)[:, None, None, None]
        strata[name] = bundles(data.mean(0), draws)
        counts[name] = dict(groups=n, paragraphs=len(index))
        whole += draws * (len(index) / len(records))
    strata["all"] = bundles(arrays.mean(0), whole)
    return dict(results=strata, sample=counts)


def gates(table):
    outer = table["results"]
    all_ = outer["all"]["all"]
    delta = all_["delta"]
    counts = table["sample"]
    return dict(
        articles=counts["wiki"]["groups"] >= 36,
        comments=counts["reddit"]["groups"] >= 72,
        region_f1=delta["region"]["f1"]["lo"] > 0,
        physical=delta["region"]["physical"]["lo"] > 0,
        displaced=delta["displaced"]["f1"]["lo"] > 0,
        answered=all_["estimate"]["stream"]["answered"]["value"] >= 0.95,
        per_source=all(
            outer[n]["all"]["delta"]["region"]["f1"]["value"] >= 0 for n in NAMES
        ),
        typed_reference=delta["clean"]["f1"]["lo"] > -0.06,
    )


def diagnostics(rows):
    # Clean has only one measurement for the two displays.
    def part(cases, face, arm):
        attempts = [r["modes"][face][arm] for r in cases]
        logs = [a for q in attempts for a in q["answers"]]
        d = dict(
            turns=len(logs),
            sessions=len(attempts),
            f1_sum=math.fsum(p["f1"] for p in logs),
        )
        d.update({k: sum(p[k] for p in logs) for k in KEYS[1:]})
        d["both"] //= 2
        d["by_order"] = [
            dict(
                f1_sum=math.fsum(a["f1"] for a in logs[i::2]),
                exact=sum(a["exact"] for a in logs[i::2]),
            )
            for i in range(2)
        ]
        for key in ("page_edit", "query_edit"):
            measures = [r[key] for r in logs if r[key] is not None]
            if measures:
                n, total = map(int, np.sum(measures, 0))
                d[key] = dict(edits=n, characters=total, cer=n / total)
        d["time"] = {
            key: dict(
                total=math.fsum(p[key] for p in attempts),
                median=float(np.median([p[key] for p in attempts])),
            )
            for key in ("open", "total")
        }
        return d

    def diag(collection):
        return {
            dev: {arm: part(collection, dev, arm) for arm in ARMS} for dev in DEVICES
        } | dict(
            matching_answers={
                arm: sum(
                    a["surface"] == b["surface"] and a["surface"] is not None
                    for item in collection
                    for a, b in zip(
                        *(item["modes"][dev][arm]["answers"] for dev in DEVICES),
                        strict=True,
                    )
                )
                for arm in ARMS
            }
        )

    return {
        n: diag(rows if n == "all" else [r for r in rows if r["corpus"] == n])
        for n in (*NAMES, "all")
    }


def main(pin):
    t, b = s.begin(
        "result",
        c.check(s.path("seal"), pin),
        s.R / "grade.py",
        s.R / "seal.py",
        *select.paths(),
    )
    counters = {name: Counter() for name in NAMES}
    digest = c.rows(s.W / LEDGER, generate(pin, counters))
    records = list(c.consume(s.W / LEDGER, digest))
    stats = strata(records)
    gate = gates(stats)
    physical = diagnostics(records)
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        seed=SEED,
        repeats=REPEATS,
        files={LEDGER: digest},
        values=stats,
        counts=physical,
        references=counters,
        gates=gate,
        qualifies=all(gate.values()),
    )
    print("criteria", gate, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
