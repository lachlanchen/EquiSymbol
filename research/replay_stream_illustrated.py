"""Recount the image, title, pronunciation, citation and paired tests from disk.

No weights or generation. Decode raw text pieces and local addresses separately,
and compare the actual RGBAs to the pictures in the indexed training sources.
"""

import base64
from collections import Counter
from io import BytesIO
import re
import sys
import time
import unicodedata as ud
import regex
from PIL import Image
import numpy as np

from radial.stream_actions import Alphabet, Spellings
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_codec import StreamCodec, END, V
from radial.stream_exchange import loads
from radial.stream_folio import Glyph
from radial.stream_shelf import Shelf
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import EVIDENCE, ROOT, read, sha, write

P = EVIDENCE / "illustrated"
L = ROOT / "illustrated"
OUT = P / "recount.json"


def syllables(s):
    return set(regex.findall(r"[\p{Latin}\p{M}]+", ud.normalize("NFC", s).casefold()))


def representative(joint, visual):
    r = joint.read(loads(base64.b64decode(visual, validate=True), joint))
    if any(m or n for m, n in r.errors):
        raise ValueError("Ink errors")
    return r.cells


def readout(joint, original):
    trail = original["trace"]
    answer = trail["answer"]
    lookup = {
        p - V: i["image"]
        for p, i in zip(
            (a for a in answer["input_actions"] if a >= V), trail["illustrations"], strict=True
        )
    }
    actions = answer["reply"]["actions"]
    words = joint.alphabet.words
    data = bytearray()
    refs = []
    for v in actions:
        if v >= V:
            data.extend("\ufffc".encode())
            refs.append(lookup[v - V])
        elif v != END:
            data.extend(words[v])
    try:
        text = data.decode()
    except UnicodeError:
        text = None
    assert text == answer["raw"]
    pixels = representative(joint, original["visual"])
    assert [p.digest for p in pixels.cells if p.digest in lookup.values()] == refs
    assert pixels.fingerprint == answer["reply"]["carrier"]
    return trail["head"], trail["key"], text or "", actions[-1] == END, refs


def attested(page, text):
    fields = []
    kinds = {"glyph-origin": "glyph origin", "hanziyuan": "analysis", "make-me-a-hanzi": "hint"}

    def norm(s):
        return " ".join(ud.normalize("NFC", s).split())

    x = norm(text)
    for j, s in enumerate(page.sections, 1):
        k = kinds.get(s["source"])
        if s["head"] == page.head and k not in s["abridged"] and s["facts"].get(k):
            fact = re.escape(norm(s["facts"][k]))
            mark = re.escape(f"[{j}]")
            if re.search(rf"(?<!\w){fact} {mark}|{mark} {fact}(?!\w)", x):
                fields.append(k)
    return fields


def check(source, record, target, joint, shelf, arm):
    page = shelf.lookup(target["raw"]["c"])
    wanted = []
    for z in target["items"]:
        with Image.open(BytesIO(shelf.picture(z))) as im:
            wanted.append(Glyph.from_image(im).digest)
    assert wanted == target["targets"] and len(wanted) == 2
    if arm == "original":
        # The original writer never resolved a picture action in these 320 trials.
        old = source["raw"]["output"]
        assert old["projection"]["images"] == []
        vis = representative(joint, source["visual"])
        assert not any(x.digest in wanted for x in vis.cells)
        return dict(
            main=False,
            pictures=False,
            grounded=False,
            construction=False,
            title=(source["visit"] or {}).get("head") == page.head,
        )
    literal, key, text, eos, pictures = readout(joint, source)
    hit = pictures == wanted and not re.search(r"\[\s*[Gg]\s*[\d\]#…]", text)
    tone = syllables(target["mandarin"])
    main = bool(hit and eos and page.head in text and tone & syllables(text))
    cite = attested(page, text) if key == page.head else []
    top = (text.splitlines() or [""])[0]
    return dict(
        title=literal == page.head,
        pictures=hit,
        main=main,
        grounded=bool(main and cite),
        construction=bool(main and set(cite) - {"hint"}),
        lead=bool(main and page.head in top and tone & syllables(top)),
    )


def main(pin):
    cg = cpu()
    start = time.perf_counter()
    assert __debug__ and not OUT.exists() and sha(P / "result.json") == pin
    s = read(P / "result.json")
    assert sha(P / "freeze.json") == s["freeze"]
    plan = read(P / "freeze.json")
    path = EVIDENCE / "assistant" / "model.json"
    assert sha(path) == plan["settings"]["parent"]["card"]
    j = Joint(
        Alphabet.native(Spellings(Tiles.load()), StreamCodec.load("models/glyph-stream/bytes.json"))
    )
    library = read(path)["library"]
    path = P / "panel.json"
    assert sha(path) == plan["settings"]["panel"]
    refs = {}
    for k in ("standard", "change"):
        key = L / (k + "-key.json")
        assert sha(key) == read(path)["samples"][k]["key"]
        refs[k] = read(key)
    cases = list(load_rows(L / "scores.jsonl.gz", s["ledger"]))
    assert len(cases) == 320
    reports = {}
    for arm, p in plan["arms"].items():
        card = P / ("answers-" + arm + ".json")
        assert sha(card) == p
        reports[arm] = read(card)["parts"]
    all_rows = {}
    n = 0
    with Shelf(
        library["file"], sha256=library["index"], tiles=library["pictures"], tile_hash=library["tiles"]
    ) as shelf:
        for i, c in enumerate(cases):
            k, v, o = c["kind"], c["view"], c["ordinal"]
            key = refs[k][o]
            assert c["id"] == key["id"] and c["group"] == key["family"]
            data = all_rows.setdefault((k, v), [])
            current = {}
            for arm, hashes in reports.items():
                part = L / ("answers-" + arm) / f"{i:04}.jsonl.seal"
                assert sha(part) == hashes[i]
                (r,) = load_rows(part.with_suffix(".gz"), read(part)["outputs"])
                assert r["tag"] == dict(id=c["id"], kind=k, view=v, ordinal=o)
                for m in ["original"] if arm == "original" else ["original", "shifted"]:
                    a = arm + ("_moved" if m == "shifted" else "")
                    result = check(r[m] or r["original"], c, key, j, shelf, arm)
                    assert all(c["scores"][a][t] == z for t, z in result.items() if t != "lead"), (
                        i,
                        a,
                        result,
                    )
                    n += 1
                    current[a] = result
            data.append((c["camera"], current))
            if not (i + 1) % 80:
                print("recount", i + 1, n)
    groups = {}
    verified = 0
    for (k, v), data in all_rows.items():
        r = s["by_task"][k][v]
        assert len(data) == 64
        out = {}
        w = np.array(
            [
                np.bincount(x, minlength=64)
                for x in np.random.default_rng(20261230).integers(64, size=(10000, 64))
            ]
        )
        for a in data[0][1]:
            counts = Counter(t for _, row in data for t, val in row[a].items() if val)
            for m in data[0][1][a]:
                if m != "lead":
                    assert counts[m] == r["outcomes"][a]["full"][m]
            out[a] = dict(counts)
        for pair, modes in r["comparisons"].items():
            a, b = pair.split("-")
            for metric, claim in modes.items():
                d = np.array([int(z[a][metric]) - int(z[b][metric]) for _, z in data])
                assert [int((d > 0).sum()), int((d < 0).sum())] == [claim["gains"], claim["losses"]]
                assert (
                    d.mean() == claim["delta"]
                    and np.quantile(w @ d / 64, [0.025, 0.975]).tolist() == claim["interval"]
                )
                verified += 1
        same = sum(camera == z["pointer"]["main"] for camera, z in data) if v == "drawing" else None
        groups[f"{k}.{v}"] = dict(scores=out, main_equals_camera=same)
    write(
        OUT,
        dict(
            original=pin,
            n=n,
            contrasts=verified,
            summary=groups,
            resources=receipt(cg, start),
            script=sha(__file__),
        ),
    )
    print(sha(OUT), verified)


if __name__ == "__main__":
    main(sys.argv[1])
