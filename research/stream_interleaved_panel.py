"""Make an input-only panel and a private answer key for new visual words.

Run after the original recognition and free QA results, and both low-rank fits.
No test image or prompt is used to calibrate the encoder or the language model.
"""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import resource
import time
import cv2
import numpy as np
from PIL import Image

from radial.stream_codec import V
from radial.stream_folio import Glyph, Folio
from radial.stream_local_words import prepare, realize, lexicon
from research import stream_heritage as hist
from research.stream_exam_kit import audit_sources, save_rows, load_rows
from research.stream_legend import sha, write, read
from research.stream_reply_roster import xquad
from research import emit_stream_replies as earlier
from research.stream_kana_material import LOCAL, PUBLIC, test_only, RELEASE as KANA
from research.stream_mixed_cases import history, lookup, pairs, splice
from research.stream_mixed_material import language, BOOK, PROTOCOL
from research.train_stream_interleaved import SELECTION, ATLAS, receipt, ADMISSION, bindings

EVALDIR = LOCAL / "test"
PANEL = PUBLIC / "panel.json"
TABLE = EVALDIR / "inputs.jsonl.gz"
KEY = EVALDIR / "key.jsonl.gz"
BANK = EVALDIR / "images.jsonl.gz"
PLAN = PUBLIC / "measure.md"
SIGN = hist.PUBLIC / "test.json"
K49 = "ad90cebf3eca75e4359a04cbe8c72864793342428c8a956904c98233b1d4da1d"
ADMITTED = "b19961ceebfce4188f2f788214a4320329501d6e3957ccfe8c6a28583014413b"
LIMIT = 48


@dataclass(frozen=True)
class Case:
    group: str
    task: str
    language: str
    family: str
    variant: str
    message: object
    evidence: dict


def digest(x):
    return sha256(x.encode()).hexdigest()


def authorization(decision, atlas, visual, handles, sign, replies):
    required = {
        SELECTION: decision,
        ATLAS: atlas,
        receipt("visual"): visual,
        receipt("handles"): handles,
        ADMISSION: ADMITTED,
        SIGN: sign,
        earlier.SEALED: replies,
        KANA: K49,
        hist.TEMP: BOOK,
    }
    if (
        any(not v or sha(k) != v for k, v in required.items())
        or read(ADMISSION)["bindings"] != bindings()
    ):
        raise ValueError("Require both original freezes, both terminal fits and their sources")
    for arm in ("visual", "handles"):
        h = read(receipt(arm))
        if (
            h["language"] != decision
            or h["stroke"] != atlas
            or h["admission"] != ADMITTED
            or h["weights"] != sha(h["file"])
            or h["base"]["weights"] != read(SELECTION)["weights"]
        ):
            raise ValueError("Mismatch in fitted model")
    sign_test = read(SIGN)
    if sign_test["split"] != "test" or sha(hist.TARGET / "test-grades.jsonl.gz") != sign_test["grades"]:
        raise ValueError("Require original sign comparison")
    h = read(earlier.SEALED)
    if (
        h["decision"] != decision
        or h["roster"] != earlier.REGISTERED
        or set(h["records"]) != set(earlier.ARMS)
    ):
        raise ValueError("Missing original free-answer freeze")
    for arm in earlier.ARMS:
        if "xquad" in earlier.sets(arm):
            raw, audit, cert = earlier.path(arm, "xquad")
            if (
                sha(cert) != h["records"][arm]["xquad"]
                or sha(raw) != read(cert)["rows"]
                or sha(audit) != read(cert)["audit"]
            ):
                raise ValueError("Changed original XQuAD responses")
    audit_sources()
    return {str(k): v for k, v in required.items()}


class Gallery:
    def __init__(self, joint):
        self.joint = joint
        self.pos = {}
        self.entry = []

    def put(self, cell, ref):
        if cell.digest in self.pos:
            return self.pos[cell.digest]
        if self.joint.known(cell) is not None:
            raise ValueError("Canonical character submitted as a drawing")
        i = len(self.entry)
        self.pos[cell.digest] = i
        self.entry.append((cell, ref))
        return i

    def get(self, i):
        return self.entry[i][0]

    def export(self):
        for i, (g, src) in enumerate(self.entry):
            yield dict(index=i, source=src, digest=g.digest, w=g.width, h=g.height, rgba=g.rgba.hex())


def drawings(x, y, gallery):
    """Eight uniformly paired keys. Neither source nor query is selected by model score."""
    rng = np.random.default_rng(744101)
    sets = {int(k): np.flatnonzero(y == k) for k in np.unique(y)}
    available = sorted(k for k, v in sets.items() if len(v) >= 2)
    if len(available) < 40:
        raise ValueError("Insufficient labels")

    def add(k):
        return gallery.put(Glyph.from_image(Image.fromarray(x[k])), ("k49", int(k)))

    for c in available:
        others = [k for k in available if k != c]
        for trial in range(20):
            zh = trial % 2
            for _ in range(100):
                picked = rng.choice(others, 15, replace=False).tolist()
                left = [c, *picked[:7]]
                rng.shuffle(left)
                row = left.index(c)
                nxt = (row + 1) % 8
                right = picked[7:]
                rng.shuffle(right)
                options = [rng.choice(sets[k], 2, replace=False).tolist() for k in left]
                lk = [v[0] for v in options]
                rk = [int(rng.choice(sets[k])) for k in right]
                a, b = options[row][1], options[nxt][1]
                indices = [*lk, *rk, a, b]
                if len(set(indices)) != 18 or len({x[k].tobytes() for k in indices}) != 18:
                    continue
                mapped = [add(t) for t in indices]
                break
            else:
                raise ValueError("No distinct source images")
            entries = list(zip(mapped[:8], mapped[8:16], strict=True))
            shift = int(rng.integers(1, 8))
            for variant, k, j, s in (
                ("different", mapped[-2], row, 0),
                ("exchange", mapped[-1], nxt, 0),
                ("identical", mapped[row], row, 0),
                ("reorder", mapped[-2], row, shift),
            ):
                pairs_ = entries[s:] + entries[:s]
                answer = (j - s) % 8
                msg = lookup(pairs_, k, answer, zh)
                yield Case(
                    f"hand-{c}-{trial}",
                    "hand",
                    "zh" if zh else "en",
                    str(c),
                    variant,
                    msg,
                    dict(key_row=answer, recordings=indices, classes=left + right, shift=s),
                )


def charts(gallery):
    check = read(hist.TEMP)["files"]
    for name in ("test.jsonl", "test.bits"):
        if sha(hist.TARGET / name) != check[name]:
            raise ValueError("Changed historical sources")
    inventory = defaultdict(dict)
    for i, row in enumerate(hist.roster("test")):
        if 0 <= row["stage"] < 7:
            inventory[row["c"]].setdefault(row["stage"], (i, row))
    eligible = [c for c, d in inventory.items() if len(d) >= 3]
    chosen = sorted(eligible, key=lambda c: digest("interleaved-stages-v1/" + c))[:256]
    rng = np.random.default_rng(744102)
    with (hist.TARGET / "test.bits").open("rb") as f:
        for q, c in enumerate(chosen):
            items = []
            for role, (i, r) in inventory[c].items():
                k = gallery.put(Glyph.from_image(hist.original(f, r)), ("historical", i, r["sha"]))
                items.append((role, k))
            if len(set(g for role, g in items)) != len(items):
                raise ValueError("Confounded stage pair")
            rng.shuffle(items)
            a, b = [int(t) for t in rng.choice([role for role, _ in items], 2, replace=False)]
            change = {dict(items)[a]: dict(items)[b], dict(items)[b]: dict(items)[a]}
            moved = [(r, change.get(k, k)) for r, k in items]
            for variant, roles, display in (
                ("single", [a], items),
                ("single_swap", [a], moved),
                ("ordered", [a, b], items),
                ("reverse", [b, a], items),
                ("exchange", [a, b], moved),
            ):
                zh = (q + len(roles)) % 2
                msg = history(display, roles, zh)
                yield Case(
                    f"history-{q}",
                    "history",
                    "zh" if zh else "en",
                    c,
                    variant,
                    msg,
                    dict(roles=roles, chart=display, head=c),
                )


def paragraphs(x, gallery, words, census):
    rng = np.random.default_rng(744103)
    for lang in ("en", "zh"):
        kept = Counter()
        for topic, article in enumerate(xquad(lang)):
            for number, p in enumerate(article["paragraphs"]):
                doc = p["context"]
                pairs_ = pairs(
                    doc, [(r["question"], r["answers"][0]["text"]) for r in p["qas"] if r["answers"]]
                )
                if "[G" in doc or len(pairs_) < 2:
                    census["ineligible_" + lang] += 1
                    continue
                locations = rng.choice(len(x), len(pairs_), replace=False).tolist()
                imgs = [
                    gallery.put(Glyph.from_image(Image.fromarray(x[t])), ("k49", t)) for t in locations
                ]
                if len(set(imgs)) != len(imgs):
                    census["duplicate_" + lang] += 1
                    continue
                for kind in ("whole", "part"):
                    if kept[kind] >= 200:
                        continue
                    partial = kind == "part"
                    proposals = splice(doc, pairs_, imgs, partial, rng)
                    if proposals is None:
                        census["non_alphanumeric_" + lang] += 1
                        continue
                    order = rng.permutation(len(pairs_)).tolist()
                    if partial:
                        order.sort(key=lambda i: pairs_[i].width() < 2)
                    bundle = [proposals[r] for r in order[:2]]
                    ok = all(
                        len(m.bind(words, handles=b).prompt) + LIMIT <= 1024
                        for m in bundle
                        for b in (True, False)
                    )
                    if not ok:
                        census["oversize_" + lang + "_" + kind] += 1
                        continue
                    kept[kind] += 1
                    for j, msg in enumerate(bundle):
                        yield Case(
                            f"reading-{lang}-{kind}-{topic}-{number}",
                            "reading",
                            lang,
                            article["title"],
                            kind + str(j),
                            msg,
                            dict(
                                size=len(imgs),
                                question=pairs_[order[j]].row,
                                article=topic,
                                paragraph=number,
                                positions=locations,
                                answer=order[j],
                            ),
                        )
        census.update({lang + "_" + k: v for k, v in kept.items()})


def physical(joint, gallery, item, words, no):
    msg = item.message

    def make(line):
        return line.render(joint.alphabet.spelling, gallery.get)

    raw = make(msg.page), make(msg.user)
    receipt = prepare(joint, *raw)
    response = make(msg.answer)
    arms = []
    for b in (False, True):
        row = msg.bind(words, handles=b)
        enc = receipt.bind(joint, handles=b)
        if row.prompt != enc.prompt or len(row.prompt) + LIMIT > 1024:
            raise ValueError("Damaged or long request")
        if not b:
            source = row.objects
        if (
            row.objects != source
            or receipt.images.fingerprint != Folio(tuple(gallery.get(k) for k in source)).fingerprint
        ):
            raise ValueError("Visual order changed")
        restored = realize(joint, receipt.images, row.target, handles=b)
        if (
            not restored.valid_utf8
            or restored.stop != "eos"
            or restored.visual.fingerprint != response.fingerprint
        ):
            raise ValueError("Noncanonical reference")
        arms.append(row)
    target = dict(
        id=no,
        task=item.task,
        variant=item.variant,
        language=item.language,
        group=item.group,
        cluster=digest(item.family),
        label=item.evidence,
        expected=response.fingerprint,
        objects=[source[i - V] for i in arms[0].target if i >= V],
        visual=arms[0].target,
        handles=arms[1].target,
    )
    prompt = dict(
        id=no,
        objects=source,
        bank=receipt.images.fingerprint,
        surfaces=[a.fingerprint for a in raw],
        visual=arms[0].prompt,
        handles=arms[1].prompt,
    )
    return prompt, target


def pin_sources():
    return {
        str(p): sha(p)
        for p in (
            PROTOCOL,
            PLAN,
            Path("research/stream_interleaved_panel.py"),
            Path("research/stream_kana_material.py"),
            Path("research/stream_reply_roster.py"),
            Path("research/stream_mixed_cases.py"),
            Path("tests/test_stream_interleaved_panel.py"),
        )
    }


def build(decision, atlas, visual, handles, sign, replies):
    import json
    from research.stream_mixed_material import DIRECTORY

    if PANEL.exists():
        raise FileExistsError(PANEL)
    t = time.monotonic()
    cv2.setNumThreads(1)
    auth = authorization(decision, atlas, visual, handles, sign, replies)
    sources = pin_sources()
    codec, joint = language()
    words = lexicon(codec)
    store = Gallery(joint)
    x, y = test_only(K49)
    count = Counter()
    limits = Counter()
    articles = defaultdict(set)
    image_sets = []
    answer_keys = []
    used = Counter()
    history_fit = set()
    shared_heads = set()
    with (DIRECTORY / "fit.jsonl").open() as f:
        for record in f:
            if record.startswith('["chart-'):
                history_fit.add(json.loads(record)[1])
    for trial in (drawings(x, y, store), charts(store), paragraphs(x, store, words, limits)):
        for item in trial:
            no = len(image_sets)
            row, answer = physical(joint, store, item, words, no)
            if item.task == "history":
                if item.family in history_fit:
                    shared_heads.add(item.family)
                answer["label"]["in_adapter_charts"] = item.family in history_fit
            image_sets.append(row)
            answer_keys.append(answer)
            articles[item.task].add(answer["cluster"])
            name = item.task + "." + item.variant + "." + item.language
            count[name] += 1
            for arm in ("visual", "handles"):
                used[arm + " positions"] += len(row[arm])
                used[arm + " response over cap"] += int(len(answer[arm]) > LIMIT)
            if (no + 1) % 500 == 0:
                print(no + 1, len(store.entry), round(time.monotonic() - t, 2), flush=True)
    seen = {json.loads(s)[-1] for s in (DIRECTORY / "originals.jsonl").open()}
    overlaps = [g.digest for g, _ in store.entry if g.digest in seen]
    if sources != pin_sources():
        raise ValueError("Panel builder changed")
    h_inputs = save_rows(TABLE, image_sets)
    h_key = save_rows(KEY, answer_keys)
    h_bank = save_rows(BANK, store.export())
    write(
        PANEL,
        dict(
            authorized=auth,
            sources=sources,
            inputs=h_inputs,
            private=h_key,
            bank=h_bank,
            images=len(store.entry),
            n=len(image_sets),
            exclusions=dict(limits),
            counts=dict(count),
            families={k: len(v) for k, v in articles.items()},
            positions=dict(used),
            character_overlap=len(shared_heads),
            original_rgba_overlap=len(overlaps),
            seconds=time.monotonic() - t,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print(PANEL, sha(PANEL), len(image_sets), dict(limits))


def validate(panel):
    if not panel or sha(PANEL) != panel:
        raise ValueError("Wrong panel")
    h = read(PANEL)
    if h["sources"] != pin_sources() or any(sha(k) != v for k, v in h["authorized"].items()):
        raise ValueError("Changed provenance")
    return h


def images(h):
    # The input-only reader ignores source labels and opens no answer key.
    glyphs = []
    for j, record in enumerate(load_rows(BANK, h["bank"])):
        cell = Glyph(record["w"], record["h"], bytes.fromhex(record["rgba"]))
        if record["index"] != j or record["digest"] != cell.digest:
            raise ValueError("Altered drawing")
        glyphs.append(cell)
    if len(glyphs) != h["images"] or len({g.digest for g in glyphs}) != len(glyphs):
        raise ValueError("Missing or duplicate object")
    return glyphs


def requests(h, glyphs):
    rows = []
    for j, r in enumerate(load_rows(TABLE, h["inputs"])):
        if (
            set(r) != {"id", "bank", "surfaces", "visual", "handles", "objects"}
            or r["id"] != j
            or r["bank"] != Folio(tuple(glyphs[k] for k in r["objects"])).fingerprint
        ):
            raise ValueError("Changed request")
        rows.append(r)
    if len(rows) != h["n"]:
        raise ValueError("Changed roster size")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pins", nargs=6, metavar="SHA")
    build(*parser.parse_args().pins)
