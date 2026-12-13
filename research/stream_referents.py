"""Reserve the new families, four-way role contrasts and original picture bytes."""

from collections import Counter
from io import BytesIO
from time import perf_counter
import sys

from PIL import Image

from radial.stream_folio import Glyph
from research.emit_stream_inline import receipt, cpu
from research import stream_history_pairs as original
from research import stream_question_transfer as previous
from research.stream_illustrated_panel import partition
from research.stream_shelf import reader, SHELF, scan
from research.stream_legend import EVIDENCE, ROOT, sha, read, write
from research.stream_teacher_frames import SELECTION
from research.stream_history_pairs import h, STAGES

PUB = EVIDENCE / "illustrated/referents"
HOME = ROOT / "illustrated/referents"
PROTOCOL = PUB / "plan.md"
RESERVE = PUB / "selection.json"
SOURCE = HOME / "questions.json"
EXCLUSIONS = HOME / "exclusions.json"
ANSWERS = HOME / "key.json"
FILES = (
    "research/stream_referents.py",
    "research/stream_question_transfer.py",
    "research/stream_history_pairs.py",
    "research/stream_illustrated_panel.py",
    "research/stream_shelf.py",
    "radial/stream_folio.py",
    "radial/stream_shelf.py",
)
OLD = "dfa52984da83f2e97e51fa1859b736ab4c1a20dd0bc7503230a0d34c94902650"
RESERVATION = "1d4ae1f523466ce79edbdda5a92b4da753737140354d7fa0e4392b7f10dee790"

ASK = (
    (
        "Trace the development of {c} for me. Show its {a} form followed by the {b} form, with the present-day spelling and pinyin with tone marks.",
        "If I were to put together a history card for {c}, what should go on it? Include the character, pinyin with tones and two original examples in this order, {a} then {b}.",
        "I can't see how {c} came to look like that. Give me its modern name and tone-marked pinyin, then pictures in order from {a} and {b}.",
        "Could you illustrate how the character {c} evolved, starting with a drawing in {a} and then one in {b}? I'd like the character itself and Mandarin pinyin with tones too.",
        "How would you read and explain {c}? Put the character and tone-marked pinyin next to the {a} and {b} examples, in that order.",
        "I'm putting {c} in my notebook. Please show the old {a} writing first and {b} next. Explain its history and give its modern form and pinyin with tone marks.",
    ),
    (
        "能说说{c}字为什么这么写吗？给我这个字和带调拼音，字形要先放{a}，接着放{b}。",
        "如果给{c}做张汉字演化卡片，能把本字、标好声调的拼音和字源放上去吗？图片按{a}、{b}这个次序。",
        "想请教一下{c}的来源和读法。先写汉字本身、带调拼音，再把{a}的图和{b}的图按顺序给我。",
        "今天写的这个{c}到底是怎么变出来的？给出本字和带声调的拼音。配图先用{a}再用{b}。",
        "我没太看懂{c}字的来历。能把今字、拼音（带声调）和演变过程讲一下吗？请依次附上{a}和{b}的原图。",
        "请介绍一下汉字{c}的字源。需要今字、标调拼音，以及两张图。把{a}排在{b}之前。",
    ),
)
PAIRS = (
    (
        ("I put ", " beside ", ". What is the origin of the ", ("first", "second"), " one?"),
        (
            "Please compare ",
            " and ",
            ". Tell me how the one on the ",
            ("left", "right"),
            " was written.",
        ),
        (
            "These are the two entries I saw, ",
            " and ",
            ". Can you explain the ",
            ("former", "latter"),
            "?",
        ),
        (
            "Looking at ",
            " next to ",
            ", which readings are given for the ",
            ("first", "last"),
            " entry?",
        ),
        (
            "I have ",
            " followed by ",
            ". Find the record for the ",
            ("earlier", "later"),
            " of these two.",
        ),
        ("Between ", " and ", ", I'm interested in the ", ("first", "second"), " one in the list."),
    ),
    (
        ("我把", "和", "并排写了，能说说", "前后", "一个的来历吗？"),
        ("我列了两个字，", "、", "。我想查", "左右", "边那个。"),
        ("先写", "再写", "，这里请解释一下", "前后", "者。"),
        ("这两个字是", "和", "。请查出当中第", "一二", "个的读音。"),
        ("按这个次序看", "跟", "，我感兴趣的是", "前后", "面那个字的演变。"),
        ("放在一起看的话，", "和", "这两个例子中，第", "一二", "个是什么意思？"),
    ),
)
REPLACE = ("Please find the record for this drawing ", "查一查这个字形的来历 ")


def checks():
    assert __debug__ and sha(PROTOCOL) == RESERVATION and SELECTION == OLD
    previous.inputs(OLD)
    return dict(plan=RESERVATION, previous=OLD, implementation={k: sha(k) for k in FILES})


def candidates(book, blocked, used):
    available = []
    for _, p in scan(SHELF / "fit.db"):
        part = partition(p, blocked)
        c = p.head
        if part is None or len(c) != 1 or len(p.pictures) < 2:
            continue
        found = original.choose(p, dict(c=c, stage=original.CATEGORIES.index("liushutong"), sha=None))
        if found:
            available.append(
                (int(part == "fit"), h("illustrated-slot-1/" + c), c, p.group, found, h(p.text()))
            )
    result = []
    total = Counter()
    for fit, rank, c, family, (reading, items), text in sorted(available):
        if family in blocked:
            continue
        targets = []
        for v in items:
            with Image.open(BytesIO(book.picture(v))) as im:
                targets.append(Glyph.from_image(im).digest)
        if used.intersection(targets) or len(set(targets)) < 2:
            total["shared_picture"] += 1
            continue
        used.update(targets)
        blocked.add(family)
        split = "fit" if fit else "dev"
        total[split] += 1
        result.append(
            dict(
                id=h("additional-illustration/" + c),
                family=family,
                rank=rank,
                prior=split,
                page=text,
                raw={"c": c},
                targets=targets,
                mandarin=reading,
                items=items,
            )
        )
        if len(result) == 256:
            break
    if len(result) % 2:
        result.pop()
        total["unpaired"] = 1
    return result, len(available), total


def questions(eligible):
    for i, g in enumerate(eligible):
        c = g["raw"]["c"]
        for language in range(2):
            for reverse in range(2):
                d = 1 - 2 * reverse
                a, b = [STAGES[v["stage"]][language] for v in g["items"][::d]]
                ask = ASK[language][(i + language) % len(ASK[language])].format(c=c, a=a, b=b)
                yield dict(task="stages", z=language, pair=i // 2, reverse=reverse, pieces=[ask]), i
    for pair in range(len(eligible) // 2):
        pair_start = 2 * pair
        for language in range(2):
            a, b, c, options, end = PAIRS[language][(pair + language) % len(PAIRS[language])]
            for drawings in (False, True):
                for flip in range(2):
                    ids = [pair_start + flip, pair_start + 1 - flip]
                    items = [eligible[j]["raw"]["c"] if not drawings else 2 * j + (j % 2) for j in ids]
                    for role in range(2):
                        pieces = [a, items[0], b, items[1], c + options[role] + end]
                        ep = dict(
                            task="ink" if drawings else "name",
                            z=language,
                            pair=pair,
                            flip=flip,
                            referent=role,
                            pieces=pieces,
                        )
                        yield ep, ids[role]
            for v in range(2):
                j = pair_start + v
                yield (
                    dict(
                        task="replaced",
                        pair=pair,
                        z=language,
                        flip=v,
                        pieces=[REPLACE[language], 2 * j + v],
                    ),
                    j,
                )


def resolve(index, entries):
    return entries[index // 2]["targets"][index % 2]


def inputs(pin):
    if not pin or not __debug__ or sha(RESERVE) != pin:
        raise ValueError("Reservation required")
    d = read(RESERVE)
    if d["bindings"] != checks() or d["sources"] != sha(SOURCE) or d["exclusions"] != sha(EXCLUSIONS):
        raise ValueError("Changed sources")
    queries = read(SOURCE)
    assert all(
        h(repr(v["pieces"])) == s["digest"] and v["id"] == i
        for i, (v, s) in enumerate(zip(queries["questions"], d["cases"], strict=True))
    )
    return queries


def main():
    start = perf_counter()
    root = cpu()
    assert not RESERVE.exists() and not HOME.exists()
    bindings = checks()
    report = read(previous.PANEL)
    blocked = set(read(previous.HOLD)["families"])
    earlier = set(read(previous.HOLD)["queries"])
    _, _, _, used = previous.rejects()
    for row in report["art"]:
        used.update(row["targets"])
        if row["source"]:
            used.add(row["source"])
    with reader() as book:
        blocked.update(p.group for c in "山人日水明馬马保鸟鳥" if (p := book.lookup(c)))
        gold, available, counts = candidates(book, blocked, used)
        payload = []
        pictures = []
        # Only image addresses and hashes, no labels or line text, in the source manifest.
        for g in gold:
            for t, v in zip(g["targets"], g["items"], strict=True):
                pictures.append(dict(offset=v["offset"], size=v["size"], sha=v["sha"], digest=t))
    cases = []
    expected = []
    words = set()
    for i, (input_, key) in enumerate(questions(gold)):
        pieces = input_["pieces"]
        visible = "".join(y if isinstance(y, str) else "\ufffc" for y in pieces)
        if not any(isinstance(y, int) for y in pieces):
            assert h(visible) not in earlier and h(visible) not in words
            words.add(h(visible))
        assert len(visible) <= 256
        payload.append(dict(id=i, pieces=pieces))
        cases.append(
            dict(
                id=i,
                task=input_["task"],
                z=input_["z"],
                pair=input_["pair"],
                digest=h(repr(pieces)),
                drawing=[resolve(x, gold) for x in pieces if isinstance(x, int)],
            )
        )
        expected.append(key)
    assert len(set(x["digest"] for x in cases)) == len(cases)
    assert len({x["family"] for x in gold}) == len(gold)
    assert len({p["digest"] for p in pictures}) == len(pictures)
    write(SOURCE, dict(questions=payload, pictures=pictures))
    write(EXCLUSIONS, dict(families=sorted({x["family"] for x in gold}), questions=sorted(words)))
    write(ANSWERS, dict(entries=gold, keys=expected))
    write(
        RESERVE,
        dict(
            bindings=bindings,
            available=available,
            previous_partition=counts,
            families=len(gold),
            pairs=len(gold) // 2,
            adequate=len(gold) >= 128,
            n=len(cases),
            pictures=len(pictures),
            counts=Counter(x["task"] for x in cases),
            cases=cases,
            sources=sha(SOURCE),
            exclusions=sha(EXCLUSIONS),
            answers=sha(ANSWERS),
            resources=receipt(root, start),
        ),
    )
    assert inputs(sha(RESERVE))["questions"] == payload
    print(len(gold), len(cases), available, counts, sha(RESERVE))


if __name__ == "__main__":
    main(*sys.argv[1:])
