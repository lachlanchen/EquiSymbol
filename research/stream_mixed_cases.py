"""Pure transformations for bilingual visual-word requests.

No answer list reaches the decoder. Labels in pairs and splice are used to
construct the modified paragraph, including its distractor substitutions.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from radial.stream_local_words import Line, Message

STAGES = (
    (
        "oracle bone",
        "bronze",
        "Spring and Autumn",
        "Warring States",
        "small seal",
        "clerical",
        "Liushutong",
    ),
    ("甲骨文", "金文", "春秋", "战国", "小篆", "隶书", "六书通"),
)
CAPTION = ("{0}: ", "{0}：")
ASK = (
    (
        ("Which picture goes with ", "? Output just the picture."),
        ("Give the right side of the row matching ", "."),
        ("Find the partner of ", " in the chart."),
        ("What does ", " map to?"),
        ("Look up ", ". Return the picture."),
        ("", " →"),
    ),
    (
        ("哪幅图对应", "？只写图。"),
        ("", "对应的是哪幅图？"),
        ("在表里找到", "，写出右边的图。"),
        ("哪一个和", "配对？"),
        ("查一下", "对应的图。"),
        ("", " →"),
    ),
)
TITLE = (
    (
        ("Show the {} form.", "How was it written in {} script?", "Copy the {} picture."),
        (
            "Give the forms in this order: {}. Include the stage labels.",
            "Copy these forms in order, with the stage name before each picture: {}.",
        ),
    ),
    (
        ("请写出{}。", "{}长什么样？", "我想看{}的字形。"),
        ("按这个顺序给出字形，每幅图前写时期名：{}。", "请展示{}，依次标出每个名称和图。"),
    ),
)


def choose(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def wrap(page, query, reply, merged=False):
    if merged:
        return Message(Line((*page, "\n", *query)), answer=Line(tuple(reply)))
    return Message(Line(tuple(query)), Line(tuple(page)), Line(tuple(reply)))


def lookup(rows, query, row, zh, variant=0, merged=False, link=" → "):
    if not 0 <= row < len(rows):
        raise ValueError("Unknown row")
    src = []
    for a, b in rows:
        if src:
            src.append("\n")
        src.extend((a, link, b))
    start, end = ASK[zh][variant]
    return wrap(src, (start, query, end), (rows[row][1],), merged)


def history(chart, roles, zh, variant=0, merged=False, title=""):
    if not roles or len(set(roles)) != len(roles) or len(dict(chart)) != len(chart):
        raise ValueError("Ambiguous stages")
    display = []
    if title:
        display.append(title)
    table = dict(chart)
    for stage, pic in chart:
        if display:
            display.append("\n")
        display.extend((CAPTION[zh].format(STAGES[zh][stage]), pic))
    multiple = len(roles) > 1
    ordered = ("、" if zh else ", ").join(STAGES[zh][k] for k in roles)
    prompt = TITLE[zh][int(multiple)][variant].format(ordered)
    reply = []
    for k in roles:
        if multiple:
            if reply:
                reply.append("\n")
            reply.append(CAPTION[zh].format(STAGES[zh][k]))
        reply.append(table[k])
    return wrap(display, (prompt,), reply, merged)


@dataclass(frozen=True)
class Span:
    question: str
    start: int
    end: int
    row: int

    def width(self):
        return self.end - self.start


def pairs(passage, questions, max_items=5):
    """Original order, first literal occurrences, no overlapping slots.

    Reject a newly considered item if it would reveal its own answer or
    any prior one inside a question, or make a previous question leak it.
    """
    found = []
    answers = []
    for i, (q, a) in enumerate(questions):
        if not q.strip() or not a.strip() or "[G" in q or "[G" in a:
            continue
        t = passage.find(a)
        u = t + len(a)
        if t < 0 or any(t < k.end and k.start < u for k in found):
            continue
        if any(q == k.question for k in found):
            continue
        if any(v.casefold() in q.casefold() for v in answers + [a]):
            continue
        if any(a.casefold() in k.question.casefold() for k in found):
            continue
        found.append(Span(q, t, u, i))
        answers.append(a)
        if len(found) == max_items:
            break
    return tuple(found)


def splice(passage, spans, pictures, partial, rng):
    """Return question-indexed requests sharing one modified source."""
    if (
        len(spans) < 2
        or len(spans) != len(pictures)
        or len(spans) != len(set(pictures))
        or "[G" in passage
    ):
        raise ValueError("Need distinct pictures and disjoint eligible spans")
    offsets = []
    for s in spans:
        start, end = s.start, s.end
        if partial:
            options = [i for i in range(start, end) if passage[i].isalnum()]
            if not options:
                return None
            start = choose(rng, options)
            end = start + 1
        offsets.append((start, end))
    result = []
    begin = 0
    answers = {}
    for i, s in sorted(enumerate(spans), key=lambda x: x[1].start):
        if not begin <= s.start < s.end <= len(passage):
            raise ValueError("Overlapping spans")
        j, k = offsets[i]
        result.extend((passage[begin:j], pictures[i]))
        answers[i] = Line((passage[s.start : j], pictures[i], passage[k : s.end]))
        begin = k
    result.append(passage[begin:])
    page = Line(tuple(result))
    return tuple(Message(Line((s.question,)), page, answers[i]) for i, s in enumerate(spans))


def excerpt(text, n):
    """Limit copies at word boundaries where possible."""
    chunk = text.strip()
    if len(chunk) <= n:
        return chunk
    chunk = chunk[:n].rstrip()
    return re.sub(r"\s+\S{1,10}$", "", chunk).rstrip()


def echo(text, pictures, zh, rng, times=False):
    if not pictures or not text or "[G" in text:
        raise ValueError("Need unmarked prose and at least one picture")
    n = len(pictures)
    pos = sorted(rng.integers(0, len(text) + 1, size=n).tolist())
    current = 0
    line = []
    for i, at in enumerate(pos):
        line.extend((text[current:at], pictures[i]))
        current = at
    line.append(text[current:])
    if times:
        q = choose(
            rng,
            ("只抄图，按原来的顺序。", "请把图依次给我。")
            if zh
            else ("Copy just the pictures, in order.", "Show the pictures in reading order."),
        )
        reply = list(pictures)
    else:
        q = choose(
            rng,
            ("按原样抄写。", "请连文字和图一起再写一次。")
            if zh
            else ("Reproduce the line as given.", "Repeat the text with all its pictures."),
        )
        reply = line
    return wrap(line, (q,), reply)
