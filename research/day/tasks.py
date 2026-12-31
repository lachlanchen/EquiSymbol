"""Fixed bilingual tasks. Only the questions, pages and preceding model reply go into a model call."""

from __future__ import annotations

# Each test consists of two consecutive turns. A row names the prompt, mandatory
# fragments and excluded fragments. The check is literal, case-insensitive and
# insensitive to whitespace. It cannot assess tone or factual entailment.
QA = (
    (
        "reschedule",
        None,
        (
            (
                "Write a short English message to Mina asking to move our call from Tuesday to Thursday at 16:20. Include the name and both days. Use 24-hour time.",
                ("Mina", "Tuesday", "Thursday", "16:20"),
                (),
            ),
            (
                "She just confirmed. Send a one-sentence confirmation including her name, the new day and time. Leave out the old day.",
                ("Mina", "Thursday", "16:20"),
                ("Tuesday",),
            ),
        ),
    ),
    (
        "purchase",
        None,
        (
            (
                "I need 4 packs of clips at $8 each and 3 rolls of tape at $6 each. How much is that? Include the two subtotals and the total in digits.",
                ("32", "18", "50"),
                (),
            ),
            (
                "Now drop one roll of tape and add a flat $7 delivery fee. Reply with just the final number.",
                ("51",),
                ("50",),
            ),
        ),
    ),
    (
        "translate",
        None,
        (
            (
                "Translate this into Chinese. Keep codes and times exactly. The last shuttle to Gate B7 leaves Platform D at 09:18. If you miss it, call 8025.",
                ("B7", "D", "09:18", "8025", "车"),
                (),
            ),
            (
                "Translate the notice back to English as a shorter announcement. Change only the departure to 09:38. Keep the gate code and phone number.",
                ("09:38", "B7", "8025"),
                ("09:18",),
            ),
        ),
    ),
    (
        "inventory",
        None,
        (
            (
                "Return a JSON object with the two keys drill and brush. The drill is in bay C9, the brush is in bay B5. Use only the bay codes as values. No Markdown.",
                ('"drill":"C9"', '"brush":"B5"'),
                ("```",),
            ),
            (
                "We swapped their locations. Return the same JSON object with the new values, again without Markdown.",
                ('"drill":"B5"', '"brush":"C9"'),
                ("```",),
            ),
        ),
    ),
    (
        "summary",
        "minutes",
        (
            (
                "Who owns the equipment check? Give their name, the equipment code and the time of the check.",
                ("Ida", "V-12", "10:30"),
                ("Nora", "14:45"),
            ),
            (
                "Which room is reserved for the later event, and who is leading it? Give only the room code and the name.",
                ("G04", "Nora"),
                ("Ida", "V-12"),
            ),
        ),
    ),
    (
        "poster",
        "poster",
        (
            (
                "Read the poster. Give the reference code and the collection desk for Thursday, omitting Wednesday.",
                ("PC-45", "K6"),
                ("K8", "PC-41"),
            ),
            (
                "Which time applies to that pickup? Use 24-hour time without the day or any other words.",
                ("17:25",),
                ("13:40",),
            ),
        ),
    ),
    (
        "会面",
        None,
        (
            (
                "请用中文给林悦写条简短消息，确认周三在松涛厅开会，时间从09:00改为10:15。请写明人名、地点和新旧时间，保留数字。",
                ("林悦", "松涛厅", "周三", "09:00", "10:15"),
                (),
            ),
            (
                "她已确认。请只发一行中文提醒，保留她的全名、星期、地点和新时间，删掉原时间。",
                ("林悦", "三", "松涛厅", "10:15"),
                ("09:00",),
            ),
        ),
    ),
    (
        "费用",
        None,
        (
            (
                "用数字回答。借会议室每小时85元，借了3小时，又花36元买茶水。请列出会议室费用和总费用。",
                ("255", "291"),
                (),
            ),
            (
                "茶水费不变。会议室少借一小时后总费用是多少？只给数字。",
                ("206",),
                ("291",),
            ),
        ),
    ),
    (
        "通知",
        None,
        (
            (
                "请翻译为自然的英文，保留所有编号和24小时制时间。通知：请于15:35到R-62窗口取回箱号为B72的行李。",
                ("15:35", "R-62", "B72"),
                (),
            ),
            (
                "取件时间提前十分钟，窗口改到P-07。请用英文再写一次，并保留箱号与24小时制时间。不要写旧信息。",
                ("15:25", "P-07", "B72"),
                ("15:35", "R-62"),
            ),
        ),
    ),
    (
        "排序",
        None,
        (
            (
                "按价格从低到高列出商品代号和对应价格，不写解释：L9卖32元，M4卖19元，Q7卖27元。",
                ("M4", "19", "Q7", "27", "L9", "32"),
                (),
            ),
            (
                "其中哪两种最便宜？给出代号和这两件的合计金额，用数字。",
                ("M4", "Q7", "46"),
                ("L9",),
            ),
        ),
    ),
    (
        "提取",
        "work",
        (
            (
                "只列出需要复核的订单号及负责人的姓名。",
                ("K-408", "许岑"),
                ("T-125", "陈舟"),
            ),
            (
                "现在请给刚才那位负责人写一句话，注明订单号和最晚复核时间，使用24小时制。",
                ("K-408", "许岑", "14:50"),
                ("T-125", "11:40"),
            ),
        ),
    ),
    (
        "图片",
        "library",
        (
            (
                "从图片里找出星期五的讲座地点和时间。请保留原文的室号和时间格式，不要写星期六。",
                ("E26", "15:05"),
                ("C16", "18:30"),
            ),
            (
                "根据同一张图，另一场讲座的主题是什么？只用中文说主题。",
                ("竹简",),
                ("篆刻",),
            ),
        ),
    ),
)
TEXT = {
    "minutes": "Operations notes\n10:30 • Ida will check the equipment marked V-12. This will take place in the workshop.\n14:45 • Nora leads the open studio for visitors in room G04.\nBoth events need key cards.",
    "work": "周报节选\n陈舟已于11:40完成了订单T-125的入库手续，余下事项下周再谈。\n交接单列出订单K-408需要复核，由许岑负责本次复核，最晚在14:50前完成。",
}
POSTERS = {
    "poster": [
        "Parcel collection",
        "West entrance",
        "",
        "Wednesday   13:40",
        "PC-41     Desk K8",
        "",
        "Thursday      17:25",
        "PC-45     Desk K6",
    ],
    "library": [
        "周末讲座",
        "学院图书馆",
        "",
        "星期五　篆刻入门",
        "地点　E26　15:05",
        "",
        "星期六　竹简文字",
        "地点　C16　18:30",
    ],
}


def folded(t):
    return "".join(t.casefold().split())


def test_reply(name, index, raw, stage):
    import json

    _, positive, negative = stage
    x = folded(raw)
    checks = [
        all(folded(word) in x for word in positive),
        all(folded(word) not in x for word in negative),
    ]
    if name == "排序" and index == 0:
        checks.append(x.find("m4") < x.find("q7") < x.find("l9"))
    if name == "inventory":
        try:
            values = json.loads(raw)
        except ValueError:
            values = None
        checks.append(
            values
            == [dict(drill="C9", brush="B5"), dict(drill="B5", brush="C9")][index]
        )
    if index and name in ("费用", "purchase", "poster"):
        checks.append(x == positive[0])
    return checks
