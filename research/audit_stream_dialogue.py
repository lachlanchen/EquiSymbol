"""Independent recount using original byte pieces, RGBA cells, and family indexes.

Run only after the joint release and numerical report. No network is restored.
"""

from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
import sys
import re
import unicodedata
import regex
import numpy as np

from radial.stream_folio import Folio, PIXELS
from radial.stream_symbols import CAP
from radial.stream_codec import V, END
from radial.stream_partner import STOPS
from radial.stream_foreign_words import FIRST
from research import emit_stream_dialogue as producer
from research import stream_dialogue_inputs as evidence
from research import stream_dialogue_panel as panel
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha

SITE = evidence.OUT
OBS = evidence.LOCAL / "grade"
NUM = SITE / "result.json"
CHECK = SITE / "recount.json"
WHICH = (("glyph-origin", "glyph origin"), ("hanziyuan", "analysis"), ("make-me-a-hanzi", "hint"))
BAD = re.compile(r"\[\s*[Gg]\s*(?:[0-9]|[\]#…])")
NUMBER = re.compile(r"\[G([1-9][0-9]{0,4})(?:-G([1-9][0-9]{0,4}))?\]")
ROMAN = regex.compile(r"[\p{Latin}\p{M}]+")
LANG = ("en", "zh")
R = 10000
SEED = 842014


def canonical(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def syllables(s):
    return frozenset(ROMAN.findall(unicodedata.normalize("NFC", s).casefold()))


def raw_rows(arm, task):
    info, folder = producer.locations(arm)
    return load_rows(folder / (task + ".jsonl.gz"), read(info)["files"][task])


def reconstruct(row, arm, joint, objects):
    actions = row["actions"]
    if row["stop"] == "capacity":
        assert not actions
        return dict(
            images=[],
            addresses=[],
            stop="capacity",
            valid=False,
            pixels=None,
            raw=None,
            projection=None,
            cells=0,
        )
    native = arm == "native"
    end = (END,) if native else STOPS
    base = V if native else FIRST
    assert actions and set(actions[:-1]).isdisjoint(end)
    stop = "eos" if actions[-1] in end else "cap"
    assert stop == row["stop"]
    encoded = actions[:-1] if stop == "eos" else actions
    paint = joint.alphabet.spelling.render
    chunks = [bytearray()]
    indices = []
    for tok in encoded:
        if 0 <= tok < len(joint.alphabet.words):
            chunks[-1].extend(joint.alphabet.words[tok])
        else:
            assert arm != "handles" and 0 <= tok - base < len(objects)
            indices.append(tok - base)
            chunks.append(bytearray())
    try:
        raw = "\ufffc".join(x.decode() for x in chunks)
    except UnicodeDecodeError:
        raw = None
    if arm == "handles" and raw is not None:
        chunks = []
        cursor = used = 0
        for marker in NUMBER.finditer(raw):
            a = int(marker[1]) - 1
            b = int(marker[2] or marker[1])
            if a >= b or b > len(objects) or len(indices) + b - a > CAP:
                continue
            area = sum(g.width * g.height for g in objects[a:b])
            if used + area > 2 * PIXELS:
                continue
            chunks.append(raw[cursor : marker.start()].encode())
            chunks.extend([b""] * (b - a - 1))
            indices.extend(range(a, b))
            cursor = marker.end()
            used += area
        chunks.append(raw[cursor:].encode())
    cells = []
    for i, x in enumerate(chunks):
        if i:
            cells.append(objects[indices[i - 1]].anonymous())
        if x:
            cells.extend(paint(bytes(x)).cells)
    tape = Folio(tuple(cells))
    fingerprint = sha256(b"folio/1" + b"".join(bytes.fromhex(g.digest) for g in cells)).hexdigest()
    assert fingerprint == tape.fingerprint
    return dict(
        images=[objects[j].digest for j in indices],
        addresses=indices,
        stop=stop,
        raw=raw,
        pixels=fingerprint,
        valid=raw is not None,
        projection=tape.project(),
        cells=len(cells),
    )


def catalog(spec):
    facts = []
    known = {}
    with panel.reader() as store:
        for row in spec:
            page = store.lookup(row["head"])
            assert row["record"] == panel.h(page.text()) and page.group == row["family"]
            entries = []
            for source, field in WHICH:
                for j, section in enumerate(page.sections, 1):
                    if (
                        section["source"] == source
                        and section["head"] == page.head
                        and field not in section["abridged"]
                        and section["facts"].get(field)
                    ):
                        entries.append((field, j, section["facts"][field]))
            assert row["statement"] == entries[0][2] + f" [{entries[0][1]}]"
            facts.append(entries)
            known[row["record"]] = row["index"]
    assert len(known) == len(facts) == 256
    return facts


def has_ref(x, idx, phrase):
    # Search for a complete numbered source sentence by direct substring matching.
    phrase = canonical(phrase)
    for needle, right in [(f"{phrase} [{idx}]", False), (f"[{idx}] {phrase}", True)]:
        start = -1
        while True:
            start = x.find(needle, start + 1)
            if start < 0:
                break
            tail = start + len(needle)
            edge = x[tail : tail + 1] if right else x[start - 1 : start] if start > 0 else ""
            if not (edge.isalnum() or edge == "_"):
                return True
    return False


def grade(row, out, ref, lookup, sources):
    text = (out["projection"] if row["arm"] == "handles" else out["raw"]) or ""
    up = unicodedata.normalize("NFC", text)
    clean = canonical(text)
    expected = list(ref["images"])
    if row["layout"] == "substitute":
        expected.append(expected.pop(0))
    first, second = [expected[j] for j in ref["order"]]
    if row["reverse"]:
        first, second = second, first
    images = out["images"]
    entry = lookup is None or lookup["record"] == ref["record"]
    title = lookup is not None and lookup["key"] == ref["head"]
    tone = out["valid"] and not syllables(up).isdisjoint(syllables(ref["pronunciation"]))
    name = out["valid"] and ref["head"] in text
    ended = out["stop"] == "eos"
    invalid = BAD.search(text) is not None
    pictures = images == [first, second] and not invalid
    literal = pictures and ended and name and tone
    main = literal and entry
    cited = [out["valid"] and has_ref(clean, i, t) for k, i, t in sources]
    return dict(
        entry=entry,
        title=title,
        retrieved=entry and (title or lookup is None),
        valid=out["valid"],
        tone=tone,
        name=name,
        ended=ended,
        invalid_mark=invalid,
        two=len(images) == 2,
        first=images[:1] == [first],
        second=images[1:2] == [second],
        reversed=images == [second, first],
        pictures=pictures,
        language=bool(ended and name and tone),
        literal=literal,
        main=main,
        cited=any(cited) and entry,
        statement=out["valid"] and entry and canonical(sources[0][2]) in clean,
        numbered_statement=entry and cited[0],
        full_statement=main and cited[0],
        grounded=main and any(cited),
        construction=main and any(ok and s[0] != "hint" for ok, s in zip(cited, sources, strict=True)),
    )


def check_articles(joints, questions, pages, visits, report):
    hashes = report["ledgers"]
    prior = {(d["arm"], d["key"]): d for d in load_rows(OBS / "rendered.jsonl.gz", hashes["replies"])}
    lookup = producer.lookup
    glyphs = {}
    bundles = {}
    for q in pages:
        h = q["article"]
        if h in bundles:
            continue
        root = evidence.FOLDER if q["layout"] in ("intact", "reverse", "substitute") else lookup.FOLDER
        page = lookup.restore(joints["native"], root, h)
        photos = []
        for g in page.cells:
            if g.text is None and g.digest not in photos:
                photos.append(g.digest)
                obj = glyphs.setdefault(g.digest, g)
                assert obj.rgba == g.rgba and (obj.width, obj.height) == (g.width, g.height)
        bundles[h] = photos
    count = Counter()
    for arm in producer.ARMS:
        for row in raw_rows(arm, "articles"):
            index = row["id"]
            document = pages[index]
            bank = bundles[document["article"]]
            assert bank == document["bank"]
            rec = reconstruct(row, arm, joints[arm], [glyphs[h] for h in bank])
            match = prior[arm, index]
            for k, v in rec.items():
                if match[k] != v:
                    raise ValueError(f"changed {k} at physical answer {arm}/{index}")
            count[arm] += 1
        assert count[arm] == report["coverage"][arm]["prompts"]
        print("replayed", arm, count[arm], flush=True)
    assert sum(count.values()) == len(prior)
    assert sha(panel.KEY) == read(panel.REPORT)["protected"]
    refs = read(panel.KEY)
    facts = catalog(refs)
    votes = defaultdict(dict)
    ties = Counter()
    for saved in load_rows(OBS / "articles.jsonl.gz", hashes["grades"]):
        i = saved["example"]
        u = questions[i]
        j, slot = divmod(i, 4)
        assert i == u["example"] and j == saved["index"] == u["index"]
        assert 2 * saved["language"] + saved["reverse"] == slot
        arm = saved["arm"]
        layout = saved["layout"]
        selected = visits[i].get(layout) if layout in ("common", "compact") else None
        if selected is not None:
            where = selected["projection"]
        else:
            where = 3 * i + ("intact", "reverse", "substitute").index(layout)
        assert saved["projection"] == where
        if where is None:
            fallback = selected["fallback"]
            words = joints["direct"].alphabet.words
            literal = b"".join(words[k] for k in fallback["actions"] if k < len(words))
            try:
                text = literal.decode()
            except UnicodeDecodeError:
                text = None
            assert fallback["text"] == text
            out = dict(
                raw=text, projection=text, images=[], valid=text is not None, stop=fallback["stop"]
            )
            ties[arm] += 1
        else:
            assert pages[where]["example"] == i
            out = prior[arm, where]
        independent = grade(saved, out, refs[j], selected, facts[j])
        if independent != saved["grade"]:
            raise ValueError(
                (arm, layout, i, sorted(k for k, v in independent.items() if saved["grade"][k] != v))
            )
        assert i not in votes[arm, layout]
        votes[arm, layout][i] = independent
    assert len(votes) == 17 and all(len(v) == 1024 for v in votes.values())
    return votes, dict(
        physical=dict(count),
        original_pictures=len(glyphs),
        pages=len(bundles),
        visits=len(visits),
        fallback=dict(ties),
        answers=sum(map(len, votes.values())),
    )


def measure_articles(data, report):
    def tests(a, b, k):
        return np.fromiter((data[a, b][i][k] for i in range(1024)), dtype=bool).reshape(-1, 2, 2)

    n = 0
    for (a, b), d in data.items():
        for field in d[0]:
            x = tests(a, b, field)
            out = report["articles"][a][b][field]
            assert (
                x.sum() == out["replies"]["right"]
                and x.all(axis=(1, 2)).sum() == out["jointly"]["right"]
            )
            for j, name in enumerate(LANG):
                assert x[:, j, :].all(1).sum() == out["both"][name]["right"]
                assert x[:, j, :].any(1).sum() == out["either"][name]["right"]
                assert list(x[:, j, :].sum(axis=0)) == [u["right"] for u in out["order"][name]]
            n += 1
    rng = np.random.default_rng(SEED)
    # Frequency representation rather than summing repeated rows.
    block = rng.integers(0, 256, (R, 256))
    weights = np.stack([np.bincount(row, minlength=256) for row in block]).astype(float) / 256
    total = 0

    def direction(v, record):
        a = np.quantile(weights @ v, [0.025, 0.975])
        assert np.max(np.abs(a - record["interval"])) < 1.0e-13
        assert abs(v.mean() - record["delta"]) < 1.0e-13
        assert (v > 0).sum() == record["positive"] and (v < 0).sum() == record["negative"]

    def check(x, y, rec):
        nonlocal total
        left = x.all(2).astype(float)
        right = y.all(2).astype(float)
        for j, language in enumerate(LANG):
            direction(left[:, j] - right[:, j], rec[language])
        direction((left - right).mean(1), rec["equal"])
        direction(left.prod(1) - right.prod(1), rec["joint"])
        total += 4

    for b, comparisons in report["contrasts"].items():
        if b == "changes":
            for arm, alternatives in comparisons.items():
                for key, rec in alternatives.items():
                    check(tests(arm, key, "main"), tests(arm, "intact", "main"), rec)
        else:
            for pair, table in comparisons.items():
                one, two = pair.split("-")
                for field, rec in table.items():
                    check(tests(one, b, field), tests(two, b, field), rec)
    return dict(metrics=n, intervals=total)


def transfer(joint, report):
    selection, indices = producer.tests()
    properties = producer.repeat
    pool = set(indices)
    wanted = {q["id"]: q for q in load_rows(properties.KEY, selection["private"]) if q["id"] in pool}
    # Keep the old baseline as the external frozen operand.
    scores = {x["id"]: x for x in load_rows(OBS / "transfer.jsonl.gz", report["ledgers"]["transfer"])}
    assert sorted(wanted) == sorted(scores) == indices
    raw, docs = producer.compare.raw_input(selection, indices)
    n = 0
    for arm in ("direct", "small", "handles"):
        for mode in ("visible", "hidden"):
            k = arm if mode == "visible" else arm + "-hidden"
            for j, row, doc in zip(indices, raw_rows(arm, mode), docs, strict=True):
                assert row["id"] == j == doc["id"]
                v = reconstruct(row, arm, joint, [raw[i] for i in doc["objects"]])
                record = scores[j]
                assert record["replies"][k] == v["pixels"] and record["stops"][k] == v["stop"]
                match = v["valid"] and v["stop"] == "eos" and v["pixels"] == wanted[j]["expected"]
                assert record["scores"][k] == match
                assert (
                    record["cluster"] == wanted[j]["cluster"] and record["lang"] == wanted[j]["language"]
                )
                n += 1
    assert n == 12024
    rng = np.random.default_rng(SEED)
    contrasts = 0
    for task in ("hand", "part", "whole"):
        group = [r for r in scores.values() if r["task"] == task]
        ids = sorted(set(r["cluster"] for r in group))
        languages = LANG if task != "hand" else ("both",)
        cnt = len(ids)
        draws = rng.integers(0, cnt, size=(R, cnt))
        freq = np.stack([np.bincount(v, minlength=cnt) for v in draws])
        lut = {v: k for k, v in enumerate(ids)}
        for method, val in report["transfer"][task].items():
            assert val["right"] == sum(t["scores"][method] for t in group)
            for key, ref in [("change", "parent"), ("presence", method + "-hidden")]:
                if key not in val:
                    continue
                m = np.zeros((cnt, len(languages), 2), dtype=float)
                for sample in group:
                    who = lut[sample["cluster"]]
                    face = 0 if task == "hand" else languages.index(sample["lang"])
                    ok = sample["scores"]
                    m[who, face] += np.array([int(ok[method]) - int(ok[ref]), 1])
                agg = (freq @ m.reshape(cnt, -1)).reshape(R, len(languages), 2)
                res = (agg[:, :, 0] / agg[:, :, 1]).mean(1)
                assert np.max(np.abs(np.quantile(res, [0.025, 0.975]) - val[key]["interval"])) < 1.0e-12
                contrasts += 1
    return dict(replies=n, intervals=contrasts)


def main(pin, freeze):
    t = perf_counter()
    cg = evidence.cpu()
    if not __debug__ or CHECK.exists() or not pin or sha(NUM) != pin:
        raise ValueError("Expected terminal report from all arms")
    report = read(NUM)
    assert report["freeze"] == freeze and report["draws"] == R and report["seed"] == SEED
    questions, pages, visits = producer.opened(freeze)
    own, other = producer.compare.lexicons()
    inputs = {a: own if a == "native" else other for a in producer.ARMS}
    ledger, counts = check_articles(inputs, questions, pages, visits, report)
    summary = measure_articles(ledger, report)
    supplements = transfer(other, report)
    assert pin == sha(NUM) and freeze == sha(producer.SEAL)
    result = dict(
        result=pin,
        outputs=freeze,
        implementation=sha(__file__),
        articles=counts,
        **summary,
        transfer=supplements,
        cost=evidence.receipt(cg, t),
    )
    write(CHECK, result)
    print(sha(CHECK), result, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
