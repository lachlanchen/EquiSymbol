"""Construct requests and controlled photographs, without any predicted answers."""

from dataclasses import replace
from hashlib import sha256
from equisymbol.visual_dialogue import volume as v

ORDER = tuple(v.STAGES)
VIEWS = ("clear", "move", "shorter", "empty", "blind")
TRAIN = {
    "en": [
        (
            "Show the evolution of {h}.",
            "How was {h} written over time?",
            "Give every available historical form of {h} from early to late.",
            "I'd like a visual history of {h}.",
            "Please show all the scripts for {h} in historical order.",
        ),
        (
            "Go backwards through the history of {h}, newest drawing first.",
            "Show every form of {h}, starting with the latest.",
            "Lay out the evolution of {h} in reverse order.",
            "How did {h} look in different scripts? Work from late to early.",
        ),
    ],
    "zh": [
        (
            "{h}字是怎么演变的？",
            "给我看看{h}的字形演变。",
            "从早到晚展示{h}的所有古文字形。",
            "把{h}在各时期的写法依次列出来。",
            "{h}字演变过程",
        ),
        (
            "把{h}的历代字形按从晚到早的顺序给我看。",
            "倒序展示{h}的字形演变。",
            "从最近的写法开始，依次往前追溯{h}的字形。",
            "先放晚期字形，再往前排，把{h}的所有写法列出来。",
        ),
    ],
}
REVIEW = {
    "en": [
        (
            "How did the character {h} evolve?",
            "Can I see how {h} changed over time?",
            "What did {h} look like at each stage, beginning with the oldest?",
            "Trace {h} through all the scripts you have.",
        ),
        (
            "What if we trace {h} back through the scripts, beginning with the most recent?",
            "Can I see all stages of {h} in reverse chronological order?",
            "I'd like the whole sequence for {h}, but backwards in time.",
            "Starting with the newest, how did people write {h} in each period?",
        ),
    ],
    "zh": [
        (
            "{h}字的演变",
            "能看看{h}从古到今是怎么写的吗？",
            "我想看一下{h}字完整的演化过程。",
            "请按年代先后给出书里所有的{h}字字形。",
        ),
        (
            "能从最后一个时期往回排，看看{h}字的变化吗？",
            "{h}字各阶段的写法，按时间逆序给我看看。",
            "请把{h}的全部字形由近及远排成一列。",
            "我想从晚期往早期看{h}的全部演变图。",
        ),
    ],
}


def rank(key):
    return sha256(("script-history/1200367/" + key).encode()).hexdigest()


def pick(key, n):
    return int(rank(key), 16) % n


def ask(title, key, language, reverse, review):
    which = f"{language}/{int(reverse)}/{key}"
    options = (REVIEW if review else TRAIN)[language][int(reverse)]
    return options[pick("question/" + which, len(options))].format(h=title)


def slots(table):
    return [x for x in table.rows if x.field in v.STAGES]


def positions(table, reverse=False):
    # Target construction only. Never passed to the reader.
    d = {x.field: i + 1 for i, x in enumerate(table.rows) if x.field in v.STAGES}
    if len(d) != len(slots(table)):
        raise ValueError("Repeated historical class")
    seq = [d[k] for k in ORDER if k in d]
    return seq[::-1] if reverse else seq


def keep(table, chosen):
    return replace(
        table, rows=tuple(r for i, r in enumerate(table.rows, 1) if i in chosen)
    )


def views(table, key):
    stages = positions(table)
    if len(stages) < 3 or len(table.rows) <= len(stages):
        raise ValueError("Need three drawings and an unrelated printed field")
    allset = set(range(1, len(table.rows) + 1))
    drop = stages[1 + pick("interior/" + key, len(stages) - 2)]
    return {
        "clear": table,
        "move": table.rotated(),
        "shorter": keep(table, allset - {drop}),
        "empty": keep(table, allset - set(stages)),
        "blind": table,
    }


def study(table, key, drop):
    order = tuple(sorted(table.rows, key=lambda r: rank(key + "/row/" + r.ink.digest)))
    if table.rows == order:
        order = order[1:] + order[:1]
    mixed = replace(table, rows=order)
    stages = positions(mixed)
    if not stages or len(mixed.rows) <= len(stages):
        raise ValueError("One nonhistorical field must survive")
    if not drop:
        return mixed
    n = pick("removed/" + key, len(stages)) + 1
    discarded = sorted(stages, key=lambda i: rank(f"{key}/delete/{i}"))[:n]
    return keep(mixed, set(range(1, len(mixed.rows) + 1)) - set(discarded))
