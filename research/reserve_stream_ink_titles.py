"""Inputs and exposure screen for the extra title comparison. No model calls."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
import sys
import orjson
import numpy as np
from research import count_stream_ink_positions as census
from research import stream_question_transfer as prior
from research import profile_stream_transfer as profile
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from radial.stream_actions import Spellings
from radial.stream_raster import Tiles

DOC = census.PUB / "panel.json"
HOME = census.HOME
LOCAL = ("input.json", "addresses.json", "answers.json")
FORM = (
    (
        "I am putting labels under two drawings of {c}. What does the modern character look like and how do I pronounce it, with tones? Explain the origin and show {a} followed by {b}.",
        "I'd like to compare {a} with {b} for the character {c}. Can you show both in that order, include the current character with tone-marked pinyin, and explain its history?",
        "A friend asked about {c}. Could you include both {a} and {b} in the reply, in that order? Add today's form, pinyin including the tone and an account of the origin.",
        "Tell me how the shape changed from {a} to {b}. The character I'm asking about is {c}. Include both pictures in that order and put the modern character and its full pinyin next to them.",
    ),
    (
        "看到{c}的时候我有点好奇。能给我看看{a}，接着再看看{b}吗？也请写出现在这个字、带声调的拼音和它的由来。",
        "我在找{a}、{b}各一张图，想知道{c}为什么这么写。按刚才的顺序配图，附上现代的字和拼音，记得标声调。",
        "给小朋友讲{c}的故事，想让他知道这个字怎么来的。能先画出{a}再画出{b}，然后标明今天的字形和带调拼音吗？",
        "能帮我对比{a}和{b}吗？我说的是{c}。请依次给出这两种字形的图片，再写一遍现代字，注明拼音声调并解释来历。",
    ),
)
CHOICE = (
    "My notes show {c} and {d}. What is the origin of the {choice} one?",
    "我手边记着{c}、{d}这两个字。请介绍排在第{choice}位的那个字是怎么来的。",
)


class Exclude:
    def __init__(self):
        with np.load(census.bank.DIR / "palette.npz") as data:
            palette, _ = census.canonical(data["ink"])
        self.keys = {k: i for i, k in enumerate(palette)}
        self.painter = Spellings(Tiles.load())
        self.requests = set()
        self.targets = set()
        for split in ("fit", "student", "dev"):
            with np.load(HOME / (split + ".npz")) as f:
                self.requests.update(map(bytes, f["questions"]))
                if split != "dev":
                    self.targets.update(map(bytes, f["titles"]))

    def rendered(self, q):
        stamped = self.painter.render(q.encode())
        if self.painter.bytes(stamped) != q.encode():
            raise ValueError("Unknown symbol in original rendering")
        return np.array(
            [
                self.keys.get(k, 2**32 - 1)
                for k in census.reader.marks(census.reader.old.features(stamped.cells, "ink").numpy())
            ],
            dtype="<u4",
        )

    def present(self, q):
        return census.fingerprint(self.rendered(q), len(q)) in self.requests

    def familiar(self, w):
        return sha256(self.rendered(w)).digest() in self.targets


def phrasing(i, own, other):
    c = own["raw"]["c"]
    d = other["raw"]["c"]
    stages = [item["stage"] for item in own["items"]]
    for z, label in enumerate(("en", "zh")):
        a, b = (prior.STAGES[t][z] for t in stages)
        f = FORM[z][(i + z) % 4]
        s = f.format(c=c, a=a, b=b)
        if s.index(a) >= s.index(b):
            raise ValueError("Ambiguous request")
        yield "direct-" + label, label, c, s, own["family"]
        if z:
            yield "substitute", label, d, f.format(c=d, a=a, b=b), other["family"]
    z = i % 2
    for j, order in enumerate(("first", "last")):
        tag = ("first", "second")[j] if not z else ("一", "二")[j]
        r = CHOICE[z].format(c=c, d=d, choice=tag)
        target = (own, other)[j]
        yield order, ("en", "zh")[z], target["raw"]["c"], r, target["family"]


def writer_overlap(manifest, cases):
    assert sha(profile.REGISTER) == profile.LOCK
    report = {}
    for part in ("fit", "dev"):
        source = prior.HOME.parent / "exercises" / (part + ".jsonl")
        assert sha(source) == read(profile.REGISTER)["archive"][source.name]
        families = set()
        terms = set()
        ordered = set()
        with source.open("rb") as f:
            for line in f:
                item = orjson.loads(line)
                families.add(item["group"])
                ordered.add(tuple(p[1] for p in item["images"]))
                terms.add(prior.h(item["question"]))
        images = {t for pair in ordered for t in pair}
        report[part] = dict(
            examples=sha(source),
            families=sum(e["family"] in families for e in manifest),
            images=sum(x in images for e in manifest for x in e["targets"]),
            both_images=sum(all(x in images for x in e["targets"]) for e in manifest),
            ordered=sum(tuple(e["targets"]) in ordered for e in manifest),
            questions=sum(q["sha"] in terms for q in cases),
        )
    return report


def public(pin):
    if not __debug__ or sha(DOC) != pin:
        raise ValueError("Need an external reservation")
    note = read(DOC)
    if note["files"] != {k: sha(HOME / k) for k in LOCAL} or note["source"] != sha(__file__):
        raise ValueError("Changed new cases")
    manifest = read(HOME / LOCAL[1])
    queries = read(HOME / LOCAL[0])
    assert len(queries) == note["requests"] and note["plan"] == census.reader.PLAN
    assert note["counts"] == Counter(x["tag"]["route"] for x in queries)
    for q, c in zip(queries, manifest["cases"], strict=True):
        assert prior.h(q["body"]["sentence"]) == c["sha"] and all(v == c[k] for k, v in q["tag"].items())
    return queries


def main(pin):
    t = perf_counter()
    root = cpu()
    assert not DOC.exists() and all(not (HOME / k).exists() for k in LOCAL)
    census.verify(pin)
    blocked, questions, absent = census.bank.restrictions()
    used = prior.rejects()[3]
    last = read(prior.PANEL)
    for item in last["art"]:
        used.update([*item["targets"], item["source"]])
    exclusion = Exclude()
    calls = []
    gold = []
    annotations = []
    entries = []
    pictures = []
    skipped = Counter()

    def permitted(s):
        if prior.h(s) in questions or not s or len(s) > 256 or not s.isprintable():
            skipped["prior_or_format"] += 1
            return False
        if exclusion.present(s):
            skipped["identical_selector"] += 1
            return False
        return True

    def add(route, language, i, w, q, group, **extras):
        questions.add(prior.h(q))
        tag = dict(route=route, language=language, ordinal=i, group=group, view="direct")
        calls.append(dict(tag=tag, body=dict(sentence=q)))
        annotations.append(
            dict(
                **tag,
                **extras,
                index="fit",
                sha=prior.h(q),
                title=prior.h(w),
                image=None,
                seen=exclusion.familiar(w),
            )
        )
        gold.append(w)

    with prior.reader() as shelf:
        chosen, possible = prior.typed(shelf, blocked, used)
        raw = [
            dict(
                row,
                items=row["items"][:: 1 if i % 2 == 0 else -1],
                targets=row["targets"][:: 1 if i % 2 == 0 else -1],
            )
            for i, (_, row, _) in enumerate(chosen)
        ]
        print("eligible", possible, len(raw), flush=True)
        for k in range(0, len(raw) - 1, 2):
            pair = raw[k : k + 2]
            candidates = [
                (j, *z) for j, w in enumerate(pair) for z in phrasing(len(entries) + j, w, pair[j ^ 1])
            ]
            if (
                not all(permitted(q) for _, _, _, _, q, _ in candidates)
                or len({r[-2] for r in candidates}) != 10
            ):
                skipped["incomplete_pair"] += 1
                continue
            ordinal = len(entries)
            for j, w in enumerate(pair):
                assert w["family"] not in blocked
                blocked.add(w["family"])
                entries.append(w)
                pictures.append(
                    dict(
                        id=w["id"],
                        family=w["family"],
                        cohort="typed",
                        ordinal=ordinal + j,
                        stages=[p["stage"] for p in w["items"]],
                        targets=w["targets"],
                        source=None,
                    )
                )
            for j, route, z, c, q, g in candidates:
                add(route, z, ordinal + j, c, q, g, pair=ordinal // 2, cohort="typed")
        for name in ("en", "zh"):
            best = defaultdict(dict)
            for origin, address, qid, s in prior.before.real.records(name):
                match = prior.before.real.literal(name, s)
                if not match or prior.h(s) in questions:
                    continue
                w, start, rule = match
                doc = shelf.lookup(w)
                key = prior.normalized(w)
                group = doc.group if doc else prior.h("missing-title/" + key)
                if group in blocked or prior.h(key) in absent:
                    continue
                kind = "dureader" if name == "zh" else ("listed" if doc else "absent")
                rank = prior.h("readers-v1/" + name + "/" + key + "/" + origin + "/" + qid)
                address = (rank, s, w, origin, address, qid, rule, start, bool(doc))
                best[kind][group] = min(address, best[kind].get(group, address))
            for kind, pool in sorted(best.items()):
                i = 0
                for (rank, s, w, source, at, qid, rule, start, has), g in sorted(
                    (p, g) for g, p in pool.items()
                ):
                    if g in blocked or not permitted(s):
                        continue
                    assert s[start : start + len(w)] == w
                    blocked.add(g)
                    add(
                        kind,
                        name,
                        i,
                        w,
                        s,
                        g,
                        start=start,
                        rule=rule,
                        id=prior.h(qid),
                        origin=source,
                        source_address=at,
                        listed=has,
                    )
                    i += 1
                    if i == 128:
                        break
                print(name, kind, len(pool), i, flush=True)
    assert len(calls) == len(set(item["sha"] for item in annotations))
    assert not ({item["group"] for item in annotations} & census.bank.restrictions()[0])
    overlap = writer_overlap(pictures, annotations)
    for filename, value in zip(
        LOCAL, (calls, dict(cases=annotations, art=pictures), dict(words=gold, art=entries)), strict=True
    ):
        write(HOME / filename, value)
    write(
        DOC,
        dict(
            plan=census.reader.PLAN,
            counters=pin,
            old=sha(prior.PANEL),
            source=sha(__file__),
            files={k: sha(HOME / k) for k in LOCAL},
            requests=len(calls),
            counts=Counter(v["route"] for v in annotations),
            new_subjects=len(entries),
            distinct_families=len({v["group"] for v in annotations}),
            familiar=Counter(v["route"] for v in annotations if v["seen"]),
            writer=overlap,
            rejections=skipped,
            primary_eligible=len(entries) >= 64,
            cost=receipt(root, t),
        ),
    )
    assert public(sha(DOC)) == calls
    print(sha(DOC), read(DOC)["counts"], read(DOC)["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
