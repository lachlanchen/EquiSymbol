"""Photo order and requested order are crossed. No answers enter a prompt."""

import unicodedata

DIRECTIONS = ((0, 0), (0, 1), (1, 0), (1, 1))
ARMS = ("predict", "regular", "fork")
TRAIN = {
    "receipts": (
        (
            "Read the final amount printed on each receipt.",
            "请找出两张收据上各自的总金额。",
        ),
        (
            "Transcribe the two receipt totals exactly.",
            "两张收据的合计金额分别是多少？请按原样抄录。",
        ),
        ("What is the total on each of these bills?", "这两张小票各自的总计是多少？"),
        (
            "Give the total price from each receipt, preserving the printed punctuation.",
            "请抄出两张小票上的合计，保留原来的标点。",
        ),
    ),
    "questions": (
        ("Answer the question on each page.", "回答这两张图上各自的问题。"),
        (
            "Read both cards and give both answers.",
            "两张卡片分别问了一个问题。请作答。",
        ),
        ("What are the answers to these two questions?", "请给出两张图上问题的答案。"),
        (
            "Look at each page separately and answer its question.",
            "请分别读两页，写下每页所问问题的答案。",
        ),
    ),
}
ORDERS = (
    (
        ("First image then second.", "先第一张再第二张。"),
        ("Second image then first.", "先第二张再第一张。"),
    ),
    (
        ("Use the original order.", "按照图片顺序。"),
        ("Use the reverse order.", "按照图片的逆序。"),
    ),
    (
        ("Start with the first.", "第一张的答案在前。"),
        ("Start with the last.", "最后一张的答案在前。"),
    ),
    (
        ("In the order 1, 2.", "顺序为一、二。"),
        ("In the order 2, 1.", "顺序为二、一。"),
    ),
)
ISOLATED = {
    "receipts": (
        "What is the printed total on this receipt? Give only that amount.",
        "这张小票的合计是多少？只写金额。",
    ),
    "questions": (
        "Answer the question on this page. Return only the answer.",
        "请回答图片中的问题，只写答案。",
    ),
}
SINGLE = (
    "Transcribe the total printed on this receipt. Give just the amount.",
    "请原样写出这张收据的总金额。只给金额。",
)
TASKS = {
    "receipts": (
        "What total is printed on each receipt?",
        "请读出两张小票上打印的总金额。",
    ),
    "questions": (
        "Read each page and answer the question printed on it.",
        "读这两张图，分别回答图中的问题。",
    ),
    "exam": (
        "Solve both questions. Give only the letter of the correct option on each page.",
    ),
}
HOW = (
    (
        "Give the first picture's answer and then the second picture's answer.",
        "先给第一张图的答案，再给第二张图的答案。",
    ),
    (
        "Give the second picture's answer and then the first picture's answer.",
        "先给第二张图的答案，再给第一张图的答案。",
    ),
)


def direction(task, lang, reverse, style=None):
    zh = int(("en", "zh").index(lang))
    category = (
        "receipts"
        if task in ("train", "validation", "test")
        else ("exam" if task == "exam" else "questions")
    )
    join = (" ", "")[zh]
    if style is None:
        return join.join(
            [
                TASKS[category][zh],
                HOW[reverse][zh],
                (
                    "Write exactly two lines, with no labels or explanation.",
                    "只写两行，不加标签或说明。",
                )[zh],
            ]
        )
    a, b = divmod(style, 4)
    return join.join(
        [
            TRAIN[category][a][zh],
            ORDERS[b][reverse][zh],
            ("One answer per line and nothing else.", "每行一个答案，不要加其他内容。")[
                zh
            ],
        ]
    )


def separate(task, lang):
    return ISOLATED["receipts" if task == "train" else "questions"][
        ("en", "zh").index(lang)
    ]


def ordered(x, exchange, reverse):
    if len(x) != 2 or exchange not in (0, 1) or reverse not in (0, 1):
        raise ValueError("Requires exactly two pages and two order bits")
    return x[::-1] if exchange ^ reverse else x[:]


def readable_total(annotation):
    def single(x):
        if isinstance(x, list):
            return x[0] if len(x) == 1 else None
        return x

    total = single(annotation.get("gt_parse", {}).get("total"))
    if not isinstance(total, dict):
        return
    name = single(total.get("total_price"))
    return name.strip() if isinstance(name, str) and name.strip() else None


def normalize(x):
    return " ".join(unicodedata.normalize("NFKC", x).casefold().split())


def lines(text):
    return [
        normalize(z)
        for z in unicodedata.normalize("NFKC", text).splitlines()
        if normalize(z)
    ]


def digits(value):
    return "".join(
        str(unicodedata.decimal(z)) for z in normalize(value) if z.isdecimal()
    )
