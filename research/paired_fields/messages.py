"""A request changes one thing at a time. No labels enter a message."""

from dataclasses import dataclass
from itertools import product

from .study import digest


@dataclass(frozen=True)
class View:
    display: int
    field: int
    reverse: int

    @property
    def ordinal(self):
        return 4 * self.display + 2 * self.field + self.reverse

    @property
    def first(self):
        return self.display ^ self.reverse

    def target(self, g):
        values = [
            g["images"][p]["fields"][self.field] for p in (self.first, 1 - self.first)
        ]
        return "\n".join(values)


VIEWS = tuple(View(*v) for v in product(range(2), repeat=3))
CROSS = (5, 4, 7, 6)


def version(g, fit):
    return int(digest("phrase", g["key"]), 16) % 3 if fit else 3


def form(lang, variant, field, reverse):
    if lang == "en":
        what = (
            ("the date", "the total"),
            ("the transaction date", "the final total"),
            ("the date of purchase", "the total amount"),
            ("the printed date", "the printed total"),
        )[variant][field]
        order = (
            ("from first to second", "from second to first"),
            ("in picture order", "in reverse picture order"),
            ("starting with the first image", "starting with the second image"),
            ("first receipt first", "second receipt first"),
        )[variant][reverse]
        return (
            (
                "Read this receipt ",
                " and this one ",
                f". Copy {what} from each {order}. One value per line, no labels.",
            ),
            (
                "Look at ",
                " and ",
                f". Write {what} on both receipts {order}. Keep the spelling and punctuation. Two lines only.",
            ),
            (
                "Receipt 1 ",
                "\nReceipt 2 ",
                f"\nGive {what} on each receipt, {order}. Copy exactly. Use a separate line for each answer.",
            ),
            (
                "Here are two receipts ",
                " and ",
                f". What is {what} on each? Copy both values exactly, {order}. Just two lines, no explanation.",
            ),
        )[variant]
    if lang != "zh":
        raise ValueError(lang)
    what = (
        ("日期", "总额"),
        ("交易日期", "合计金额"),
        ("购物日期", "总金额"),
        ("票面日期", "总计金额"),
    )[variant][field]
    order = (
        ("先第一张再第二张", "先第二张再第一张"),
        ("按图片顺序", "按图片的相反顺序"),
        ("从第一张开始", "从第二张开始"),
        ("第一张在前", "第二张在前"),
    )[variant][reverse]
    return (
        (
            "读这张小票",
            "和这张",
            f"。抄出各自的{what}，{order}。每行只写一个值，不要说明。",
        ),
        ("看图", "和图", f"。{order}写出两张收据的{what}。保留原来的标点，只写两行。"),
        (
            "小票一",
            "\n小票二",
            f"\n两张小票上的{what}是什么？{order}，照原样抄写，每行一个答案。",
        ),
        (
            "这是两张收据",
            "和",
            f"。分别给出{what}，{order}。按原样抄录，只写两行，不要解释。",
        ),
    )[variant]


def passage(lang, variant, q1, q2, reverse):
    if lang == "en":
        order = (
            ("first question first", "second question first"),
            ("in order", "in reverse order"),
            ("begin with the first page", "begin with the second page"),
            ("for page 1 then page 2", "for page 2 then page 1"),
        )[variant][reverse]
        end = (
            f"Answer with the shortest matching text on each page, {order}. One answer per line, nothing else.",
            f"Copy the two shortest answers from their pages {order}. Return only two lines.",
            f"Answer both questions in the words of the pages. Use the shortest excerpts, one per line, and {order}.",
            f"Write only the shortest answer from each passage, {order}. Give each on its own line.",
        )[variant]
        return "Page 1\n", f"\n{q1}\nPage 2\n", f"\n{q2}\n{end}"
    if lang == "zh":
        order = (
            ("先答第一题", "先答第二题"),
            ("按顺序", "按倒序"),
            ("从第一页开始", "从第二页开始"),
            ("先第一页再第二页", "先第二页再第一页"),
        )[variant][reverse]
        end = (
            f"只抄出各自原文中的最短答案，{order}，每行一个答案。",
            f"{order}写出两个最短的原文片段作为答案。只写两行。",
            f"用各页原文回答两个问题，{order}。尽量简短，分两行写，不要解释。",
            f"请分别摘出文中最短的答案，{order}。每个答案占一行，只给答案。",
        )[variant]
        return "第一页\n", f"\n{q1}\n第二页\n", f"\n{q2}\n{end}"
    if lang == "de":
        order = ("erst Seite 1, dann Seite 2", "erst Seite 2, dann Seite 1")[reverse]
        return (
            "Seite 1\n",
            f"\n{q1}\nSeite 2\n",
            f"\n{q2}\nGib nur die kürzeste Antwort aus dem jeweiligen Text wieder, {order}. Jede Antwort in einer eigenen Zeile.",
        )
    if lang == "es":
        order = (
            "primero la página 1 y luego la 2",
            "primero la página 2 y luego la 1",
        )[reverse]
        return (
            "Página 1\n",
            f"\n{q1}\nPágina 2\n",
            f"\n{q2}\nCopia solo la respuesta más breve de cada texto, {order}. Una respuesta por línea.",
        )
    raise ValueError(lang)


def request(g, qs, photos, v, fit):
    a, b = v.display, 1 - v.display
    lang = g["lang"]
    style = version(g, fit)
    if g["topic"] == "form":
        pre, mid, last = form(lang, style, v.field, v.reverse)
    elif g["topic"] == "passage":
        pre, mid, last = passage(lang, style, qs[a][v.field], qs[b][v.field], v.reverse)
    else:
        raise ValueError(g["topic"])
    return (pre, photos[a], mid, photos[b], last)
