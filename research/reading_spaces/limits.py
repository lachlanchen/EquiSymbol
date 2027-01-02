"""Calculate exact spacing limits from original image geometry after scoring.

The optional-symbol edit graph has a skip edge for each admissible insertion.
Every reported minimum is accompanied during the run by an attaining witness.
No sensor or language model is loaded.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import sys
from zipfile import ZipFile

import numpy as np
from rapidfuzz.distance import Levenshtein as lev

from . import study as s
from .study import c
from equisymbol.letter_parts import alphabet as a


PROOF = "58fcb4f9d4a269194bbef37d2a2a47d8292ca78223d78356f8d506e04a06d3a4"
KERNEL = "b248eacf9118281ec779c4d1fb7325f25127d80f0eddb4a73cccab334c8e01c4"
METHODS = ("parts", "peak", "gaps")
NAMES = ("free", "internal", "preserve", "physical")


def letters(word):
    return word.replace(" ", "")


def spaces(word):
    """Count letters before each existing space on a normalised line."""
    assert a.tidy(word) == word
    return {i - j for j, i in enumerate(k for k, z in enumerate(word) if z == " ")}


def unrestricted(target, bare):
    """Lift one optimal edit script for the letters, including leading/trailing runs."""
    base = letters(target)
    assert " " not in bare
    offset = 0
    value = []
    for how, start, end, low, high in lev.opcodes(base, bare):
        if how == "insert":
            value.append(bare[low:high])
            continue
        assert how == "delete" or high - low == end - start
        for i in range(end - start):
            while target[offset] == " ":
                value.append(" ")
                offset += 1
            assert target[offset] == base[start + i]
            offset += 1
            if how != "delete":
                value.append(bare[low + i])
    value.append(target[offset:])
    output = "".join(value)
    cost = lev.distance(base, bare)
    assert letters(output) == bare and lev.distance(target, output) == cost
    return cost, output


def minimum(target, bare, fixed, allowed):
    """Minimise distance over single internal spaces at a subset of the gaps.

    Build backwards. For a suffix of j target symbols, first allow cost-one
    output-only or diagonal edits. The final vectorised prefix minimum admits
    every number of successive target-only edits. Save rows for reconstruction.
    """
    valid = set(range(1, len(bare)))
    if not fixed <= allowed <= valid or " " in bare:
        raise ValueError("Bad internal gap specification")
    tokens = []
    for i, letter in enumerate(bare):
        if i in allowed:
            tokens.append((" ", i not in fixed))
        tokens.append((letter, False))
    n = len(target)
    cost = np.arange(n + 1, dtype=np.int32)
    reversed_text = np.fromiter(map(ord, target[::-1]), count=n, dtype=np.int32)
    rows = [cost]
    for letter, free in reversed(tokens):
        prev = rows[-1]
        line = prev + 1
        np.minimum(line[1:], prev[:-1] + (reversed_text != ord(letter)), out=line[1:])
        if free:
            np.minimum(line, prev, out=line)
        line -= cost
        np.minimum.accumulate(line, out=line)
        line += cost
        rows.append(line)
    total = int(rows[-1][n])
    output = []
    j = n
    for letter, free in tokens:
        cur = rows.pop()
        prev = rows[-1]
        while True:
            if free and cur[j] == prev[j]:
                break
            if j and cur[j] == prev[j - 1] + (letter != target[n - j]):
                output.append(letter)
                j -= 1
                break
            if cur[j] == prev[j] + 1:
                output.append(letter)
                break
            assert j and cur[j] == cur[j - 1] + 1
            j -= 1
    answer = "".join(output)
    assert fixed <= spaces(answer) <= allowed and letters(answer) == bare
    assert lev.distance(target, answer) == total
    return total, answer


def chain(target, base, add):
    fixed = spaces(base)
    bare = letters(base)
    possible = set(range(1, len(bare)))
    assert not fixed & add and add <= possible
    pairs = [unrestricted(target, bare)]
    witnesses = {}
    for held, permitted in [(set(), possible), (fixed, possible), (fixed, fixed | add)]:
        spec = frozenset(held), frozenset(permitted)
        if spec not in witnesses:
            witnesses[spec] = minimum(target, bare, held, permitted)
        pairs.append(witnesses[spec])
    out = [q[0] for q in pairs]
    assert out == sorted(out) and out[-1] <= lev.distance(target, base)
    return dict(zip(NAMES, out, strict=True)), [q[1] for q in pairs]


def get_sites(sheet, raw):
    """Reconstruct eligible sites from the archived ordinary cut list alone."""
    from equisymbol.letter_parts import camera

    page = camera.picture(raw)
    ink = camera.ink(page)
    log = sheet["trail"]
    assert c.digest(page.tobytes()) == log["image"]
    cuts = iter(log["cuts"])
    pos = 0
    spaces_ok = set()
    rendered = []
    code = a.IDS[" "]
    for j, (note, rect) in enumerate(zip(log["frames"], log["regions"], strict=True)):
        if j:
            assert next(cuts) is None
            rendered.append(" ")
        left, top, right, bottom = rect
        maximum = ink[top:bottom, left:right].max(axis=0)
        labels = [v[0] for v in note["decisions"]]
        assert labels == note["spaced"] and note["added"] == 0
        boxes = [next(cuts) for _ in labels]
        count = 0
        for k, item in enumerate(labels):
            rendered.append(a.SYMBOLS[item - 1] if item < a.OTHER else "�")
            if item == code:
                continue
            pos += 1
            if (
                k + 1 == len(labels)
                or labels[k + 1] == code
                or max(labels[k : k + 2]) >= a.OTHER
            ):
                continue
            lo, _, mid, _ = boxes[k]
            start, _, end, _ = boxes[k + 1]
            assert mid == start and left <= lo < mid < end <= right
            # The two half-open centres belong to the neighbouring letters.
            small = (lo + mid) // 2 + 1 - left
            large = (mid + end) // 2 - left
            if small < large and np.any(maximum[small:large] < 32):
                count += 1
                spaces_ok.add(pos)
        assert count == note["eligible"]
    assert next(cuts, "eof") == "eof" and "".join(rendered) == sheet["labels"]
    assert len(letters(sheet["labels"])) == pos
    return spaces_ok


def assess(media, group, target):
    assert (
        set(group) == set(METHODS) and len({v["source"] for v in group.values()}) == 1
    )
    ordinary = group["parts"]
    texts = {k: a.tidy(d["labels"] or "") for k, d in group.items()}
    counts = Counter(fields=1, chars=len(target))
    for k, w in texts.items():
        counts["all_" + k] = lev.distance(w, target)
        counts["all_floor_" + k] = lev.distance(letters(w), letters(target))
    if any(not v["packet"] for v in group.values()):
        counts.update(missing=1)
        return counts, None
    raw = media.read(ordinary["source"] + ".png")
    assert c.digest(raw) == ordinary["source"]
    eligible = get_sites(ordinary, raw)
    base = texts["parts"]
    core = letters(base)
    valid = all(
        letters(w) == core and spaces(base) <= spaces(w) <= spaces(base) | eligible
        for w in texts.values()
    )
    if not valid:
        counts.update(changed_inventory=1)
        return counts, None
    values, examples = chain(target, base, eligible)
    counts.update(
        common=1,
        compared_chars=len(target),
        permitted=len(eligible),
        old_spaces=len(spaces(base)),
        cap_excess=int(len(examples[-1]) > 4096),
    )
    for k, w in texts.items():
        values[k] = counts["all_" + k]
        assert (
            values[k] >= values["physical"]
            and counts["all_floor_" + k] == values["free"]
        )
        counts["added_" + k] = len(w) - len(base)
    assert values["free"] == counts["all_floor_parts"]
    counts.update(values)
    counts.update({"exact_" + k: int(n == 0) for k, n in values.items()})
    counts.update(
        gain=values["parts"] - values["gaps"],
        residual=values["gaps"] - values["physical"],
        geometry=values["physical"] - values["preserve"],
        existing=values["preserve"] - values["internal"],
        normalised=values["internal"] - values["free"],
    )
    return counts, examples


def main(pin):
    t, b = s.begin(
        "limits",
        s.R / "limits.py",
        "tests/test_reading_space_limits.py",
        c.check(s.A / "geometry.md", PROOF),
        c.check(s.A / "kernel.json", KERNEL),
        "research/formal/ReadingSpaces.lean",
        c.check(s.path("check"), pin),
    )
    proof = c.read(s.A / "kernel.json")
    assert (
        proof["count"] == 13
        and proof["modules"]["research/formal/ReadingSpaces.lean"]["source"]
        == b["research/formal/ReadingSpaces.lean"]
    )
    audit = s.read("check", pin)
    result = s.read("result", audit["result"])
    ready = s.read("reopen", result["reopen"])
    pop = s.read("population", ready["population"])
    source = s.read("capture", ready["capture"])
    photos = s.read("print", source["print"])
    assert photos["population"] == source["population"] == ready["population"]
    ref = {d["rank"]: d for d in s.rows(pop, "requests.gz")}
    groups = defaultdict(dict)
    for v in s.rows(source, "strips.gz"):
        key = v["rank"], v["face"], v["kind"]
        assert v["mode"] not in groups[key]
        groups[key][v["mode"]] = v
    assert len(groups) == 4 * pop["passages"]
    totals = defaultdict(Counter)
    split = defaultdict(Counter)
    stamp = sha256()
    with ZipFile(s.file(photos, "print.zip")) as media:
        for i, ((rank, face, kind), group) in enumerate(groups.items()):
            request = ref[rank]
            assert all(d["lang"] == request["lang"] for d in group.values())
            counts, payload = assess(media, group, request[kind])
            totals[request["lang"]].update(counts)
            split[request["lang"] + "_" + kind].update(counts)
            if payload:
                for v in payload:
                    stamp.update(bytes.fromhex(c.digest(v.encode())))
            if (i + 1) % 256 == 0:
                print(i + 1, len(groups), flush=True)
    for k, tc in totals.items():
        for m in METHODS:
            report = result["report"][k]["table"][m]["camera"]
            assert (
                tc["all_" + m] == report["edits"]
                and tc["all_floor_" + m] == report["collapsed"]
            )
            assert tc["fields"] == report["fields"] and tc["chars"] == report["chars"]
        assert tc["fields"] == tc["common"] + tc["missing"] + tc["changed_inventory"]
        assert tc["gaps"] == sum(
            tc[k] for k in ("free", "normalised", "existing", "geometry", "residual")
        )
        assert tc["parts"] - tc["gaps"] == tc["gain"]
    assert int(c.cost(t)["memory.max"]) <= 3 << 30 and c.cost(t)["wall_s"] < 35 * 60
    s.finish(
        "limits",
        t,
        b,
        check=pin,
        result=audit["result"],
        totals=totals,
        fields=split,
        attainment=stamp.hexdigest(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
