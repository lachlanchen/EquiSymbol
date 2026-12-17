"""Ask whether the same question survives all four changes of medium."""

from collections import defaultdict
import gzip
import hashlib
import json
import sys
from pathlib import Path


def read(path, pin):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("Source changed")
    return data


def analyze(source, expected):
    cells = defaultdict(dict)
    ledger = 0
    for data in gzip.decompress(read(source, expected["ledger"])).splitlines():
        r = json.loads(data)
        ledger += 2
        face = r["face"]
        if r["panel"] != "mixed":
            continue
        first, *partner = r["mode"].split("-")
        if first not in ("left", "right"):
            continue
        role = int(first == "right")
        assert r["sign"] == (role == r["slot"])
        for name in ("asked", "erased"):
            ans = r[name]
            cell = (
                (ans["located"] and ans["exact"]) if r["sign"] else (ans["located"] and ans["spelling"])
            )
            assert ans["hit"] == cell
            i = r["key"][:2], r["arm"], name, r["i"], face
            j = r["slot"], role, bool(partner)
            assert j not in cells[i]
            cells[i][j] = (int(cell), ans["other_mark"], ans["irrelevant"])
    assert ledger == expected["grades"] == 81960 and len(cells) == 128 * 2 * 5 * 2
    groups = defaultdict(list)
    for key, line in cells.items():
        assert len(line) == 8
        groups[key[:3]].append((key[3], line))
    out = {}
    for (lang, arm, mode), items in groups.items():
        articles = defaultdict(list)
        questions, orientations = 0, 0
        sign = text = confused = distracted = 0
        by_media = [0] * 4
        for i, g in items:
            assert len(g) == 8

            def hits(k, s):
                return all(g[k, s, t][0] for t in (False, True))

            obs = []
            for slot in (0, 1):
                picture, word = hits(slot, slot), hits(slot, 1 - slot)
                questions += int(picture and word)
                by_media[picture + 2 * word] += 1
                ok = all(hits(q, slot) for q in (0, 1))
                orientations += ok
                obs.append(ok)
                for exch in (False, True):
                    sign += g[slot, slot, exch][0]
                    yes, oth, irr = g[slot, 1 - slot, exch]
                    text += yes
                    confused += oth
                    distracted += irr
            articles[i].append(all(obs))
        assert len(articles) == 64 and all(len(series) == 2 for series in articles.values())
        whole = sum(map(all, articles.values()))
        ref = expected["mixed"][lang]["results"][arm][mode]
        assert (orientations, whole, sign, text, confused, distracted) == (
            ref["four"],
            ref["all_conditions"],
            ref["sign"]["hit"],
            ref["text"]["hit"],
            ref["text"]["other_mark"],
            ref["text"]["irrelevant"],
        )
        assert sum(by_media) == 256 and by_media[-1] == questions
        out.setdefault(lang, {}).setdefault(arm, {})[mode] = dict(
            article=whole,
            all_four=orientations,
            same_question=questions,
            neither=by_media[0],
            only_mark=by_media[1],
            only_word=by_media[2],
            confused=confused,
            distracted=distracted,
        )
    return out


def main(pin):
    home = Path("evidence/stream-v1/role-exchange")
    results = json.loads(read(home / "result.json", pin))
    data = analyze(Path(".local/stream-v1/role-exchange/grades.jsonl.gz"), results)
    path = home / "continuity.json"
    raw = (
        json.dumps(
            dict(
                results=pin,
                ledger=results["ledger"],
                program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                records=data,
            ),
            indent=2,
        )
        + "\n"
    ).encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Fixed follow-up changed")
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:])
