"""Select authentic paired requests with no held answer fields in memory."""

import ast
from collections import Counter, defaultdict
from pathlib import Path
from fractions import Fraction
import re
import sys
import unicodedata
import operator

import pyarrow as pa
import pyarrow.json as paj
import pyarrow.parquet as pq

from equisymbol.visual_dialogue import ink, prompt
from radial.stream_actions import Alphabet
from radial.ilm.tokens import lexicon
from research.visual_dialogue import common as c, corpus, prepare
from research.visual_retention import selection as previous
from .sources import C, E, W, RULE

SEED = 1200383
SOURCE_PIN = "c9371014553d77f5e2835a9c63c7d91cfac0391b6e1418db486ad09026e263aa"
METHOD = "2e401c9f855dfb51141063c913a02bb52124f4a2acb618c38504d7e7fa094afd"
PANEL = "27ece977721b7e78f163ac923c476e43742deae3d1e9226645bd8750ca60ed45"
TRAIN = "2ce318888d859f7f13a87c11b5bf0a06a368e3361e774f102b56986686ae1d37"
REPEATED = "4deb16cabf0ee927df4453bd2a33a81750f47a5a00b5cd86c815c2b5b0c63352"
DATA = W / "data"
SHORT = "short"
LONG = "extended"
OPTIONS = (SHORT, LONG)
VIEWS = ("typed", "picture")
FILES = ("training.jsonl.gz", "questions.jsonl.gz", "skip.jsonl.gz")
HOLD = ("book", "math", "original", "noise")
NUMBERS = re.compile(r"[0-9]+(?:\.[0-9]+)?")
ANSWER = re.compile(r"-?(?:0|[1-9][0-9]{0,7})(?:\.[0-9]{1,5})?")
OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

INSTRUCTIONS = {
    "science": (
        (
            "Just give the option letter.",
            "Write the correct option, with its letter, period and full wording.",
        ),
        (
            "Return the choice label and nothing else.",
            "Copy the entire correct line, including its label and period.",
        ),
        (
            "Only give the label for the correct option.",
            "Give the correct label followed by a dot, a space and the text of that option.",
        ),
        (
            "Which option is correct? Reply with its label only.",
            "Which option is correct? Reproduce it exactly, including the label and period.",
        ),
    ),
    "number": (
        ("只写答案的数值。", "列出算式，换一行只写答案的数值。"),
        ("请只给出一个数，不要单位。", "请先写算式，末行单独写答案数字，不要单位。"),
        ("直接回答一个数值，不要过程。", "给出计算式，再另起一行只写结果数字。"),
        ("只输出最后的数字。", "请展示简短算式，另起一行写数值，末行不要其他文字。"),
    ),
}
EVALUATION = {
    "science": (
        "Choose the right option. Output only its label.",
        "Copy the right option in full, including its label, period, space and exact wording.",
    ),
    "number": (
        "请仅用数字给出结果，不带单位和解释。",
        "写出简短的计算式。请将最终数值单独写在最后一行，不要单位。",
    ),
}
LIMIT = {"science": (16, 96), "number": (48, 256)}


def clean(text, *, pattern=False):
    text = unicodedata.normalize("NFKC", text).casefold()
    if pattern:
        text = NUMBERS.sub("¤", text)
    return "".join(
        x
        for x in text
        if not x.isspace() and unicodedata.category(x)[0] not in ("P", "C")
    )


def rank(tag, key):
    return c.digest(f"{SEED}/{tag}/{key}")


def equation(raw, answer):
    """Only numeric literals and the four operations. No execution of corpus code."""
    if not isinstance(answer, str) or not ANSWER.fullmatch(answer):
        return None
    if not isinstance(raw, str) or not re.fullmatch(r"x=[0-9()+*/.\-]{3,52}", raw):
        return None
    s = raw[2:]
    if len(NUMBERS.findall(s)) < 2:
        return None

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            token = ast.get_source_segment(s, node)
            if NUMBERS.fullmatch(token) and len(token) <= 12:
                return Fraction(token)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            return OPERATIONS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("Unexpected operation")

    try:
        exact = visit(ast.parse(s, mode="eval").body)
        if exact == Fraction(answer):
            return s
    except (ZeroDivisionError, SyntaxError, ValueError):
        return None


def read_fields(name, fields):
    schema = pa.schema([(f, pa.string()) for f in fields])
    rows = paj.read_json(
        DATA / name,
        read_options=paj.ReadOptions(use_threads=False),
        parse_options=paj.ParseOptions(
            explicit_schema=schema, unexpected_field_behavior="ignore"
        ),
    )
    assert rows.column_names == list(fields)
    return rows.to_pylist()


def stem(r):
    labels = r["choices"]["label"]
    texts = r["choices"]["text"]
    return "\n".join(
        [r.get("question", r.get("question_stem"))]
        + [f"{k}. {t}" for k, t in zip(labels, texts, strict=True)]
    )


def originals():
    book = pq.read_table(
        DATA / "openbook.parquet",
        columns=["id", "question_stem", "choices"],
        use_threads=False,
    ).to_pylist()
    assert len(book) == len({r["id"] for r in book}) == 500
    for i, x in enumerate(book):
        yield ("book", i, x["id"], x["question_stem"], stem(x))
    primary = read_fields("math.jsonl", ["input"])
    assert len(primary) == 600
    for i, x in enumerate(primary):
        yield ("math", i, str(i), x["input"], x["input"])
    variants = read_fields("distractor.jsonl", ["original", "input"])
    groups = Counter(x["original"] for x in variants)
    assert len(groups) == 60 and set(groups.values()) == {6}
    keys = {x: str(i) for i, x in enumerate(groups)}
    for g, key in keys.items():
        yield ("original", int(key), key, g, g)
    for i, x in enumerate(variants):
        yield ("noise", i, keys[x["original"]], x["input"], x["input"])


def held():
    panel = []
    for part, i, family, q, body in originals():
        task = "science" if part == "book" else "number"
        prompts = [body + "\n" + x for x in EVALUATION[task]]
        panel.append(
            dict(
                id=f"{part}/{i}",
                part=part,
                ordinal=i,
                family=family,
                question=q,
                task=task,
                requests=prompts,
            )
        )
    assert len(panel) == 1520
    return panel


def hits(tests, materials):
    """Find the whole normalized question anywhere in a previously used field."""
    by_prefix = defaultdict(list)
    for row in tests:
        p = clean(row["question"])
        if not p:
            raise ValueError(row["id"])
        by_prefix[len(p[:10]), p[:10]].append((row["id"], p))
    widths = set(k[0] for k in by_prefix)
    for i, x in enumerate(materials):
        found = set()
        for field in ("question", "page", "answer"):
            if not isinstance(x.get(field), str):
                continue
            data = clean(x[field])
            for w in widths:
                for j in range(len(data) - w + 1):
                    for key, code in by_prefix.get((w, data[j : j + w]), ()):
                        if data.startswith(code, j):
                            found.add(key)
        if found:
            yield dict(row=i, identities=sorted(found))


def references():
    """Previously used question shapes and instructions. Never read new answer fields."""
    reuse = list(previous.problems())
    assert len(reuse) == 1484
    all_items = [x for _, full, aliases, _ in reuse for x in [full, *aliases]]
    train = corpus.training(TRAIN)
    test = c.roster(PANEL)
    old_examples = [e["question"] for e in train + test]
    old_examples.extend(s.splitlines()[0] for s in old_examples[:] if s.splitlines())
    return all_items, old_examples, train, test


def math_eligible(r):
    q = r["original_text"]
    eq = equation(r.get("equation"), r.get("ans"))
    if not eq or not isinstance(q, str) or not 18 <= len(q) <= 280:
        return
    s = unicodedata.normalize("NFKC", q)
    if not re.search(r"多少|几|[?]|_{2,}|\(\s*\)", s) or len(NUMBERS.findall(s)) < 2:
        return
    if re.search(
        r"选择|选项|比较|对错|下列|如下|如图|如表|右图|右表|图中|估|保留|省略|精确|取整|大约|四舍五入|近似|百分之几|几分之几|小[数數]点|至少|最多|最少|是[否不]|用两种|[ABCD][.、]|[\r\n]",
        s,
    ):
        return
    ans = r["ans"]
    return q, q, [ans, eq + "=" + ans + "\n" + ans]


def choice_eligible(r):
    q = r["question"]
    opts = r["choices"]
    keys = opts["label"]
    if (
        len(set(keys)) != len(keys)
        or len(set(opts["text"])) != len(keys)
        or not 3 <= len(keys) <= 5
        or r["answerKey"] not in keys
        or any(not re.fullmatch("[A-Z0-9]", x) for x in keys)
    ):
        return
    answer = r["answerKey"]
    full = answer + ". " + opts["text"][keys.index(answer)]
    if len(stem(r)) > 630 or any("\n" in x for x in opts["text"]):
        return
    return q, stem(r), [answer, full]


def candidates(task, spec):
    if task == "number":
        with (DATA / "train.ape.json").open("rb") as src:
            for i, b in enumerate(src):
                x = c.orjson.loads(b)
                yield f"ape/{i}/{x['id']}", math_eligible(x)
    elif task == "science":
        for key in sorted(spec["existing"]):
            f = Path(key)
            for i, r in enumerate(pq.read_table(f, use_threads=False).to_pylist()):
                yield f"{f.parent.name}/{i}/{r['id']}", choice_eligible(r)
    else:
        raise ValueError(task)


def fork(y, z):
    for i, (left, right) in enumerate(zip(y, z)):
        if left != right:
            return i
    raise ValueError("Answers need distinct, terminated paths")


def select(task, raw, prior, tests, alphabet):
    counts = Counter()
    mask = task == "number"

    def key(x):
        return clean(x, pattern=mask)

    forbidden = {key(x) for x in [*prior, *(r["question"] for r in tests)]}
    earlier = {clean(x) for x in [*prior, *(r["question"] for r in tests)]}
    held_stems = set(clean(r["question"]) for r in tests)
    usable = []
    for code, info in candidates(task, raw):
        counts["total"] += 1
        if info is None:
            counts["eligibility"] += 1
        elif clean(info[0]) in earlier:
            counts["protected"] += 1
        elif key(info[0]) in forbidden:
            counts["template"] += 1
        else:
            usable.append((rank("choose", code), code, info))
    records = []
    patterns = set()
    for _, code, (q, s, answers) in sorted(usable):
        bucket = key(q)
        if not bucket or bucket in patterns:
            counts["repeat"] += 1
            continue
        normalized = clean(q)
        if any(stem in normalized for stem in held_stems):
            counts["contains"] += 1
            continue
        suffix = int(rank("wording", code), 16) % len(INSTRUCTIONS[task])
        forms = [s + "\n" + x for x in INSTRUCTIONS[task][suffix]]
        if not all(
            ink.supported(text) and text == prompt.drawable(text) for text in forms
        ):
            counts["unprintable"] += 1
            continue
        y = [list(prepare.target(alphabet, t)) for t in answers]
        if max(map(len, y)) > 48:
            counts["length"] += 1
            continue
        branch = fork(*y)
        records.append(
            dict(
                id=code,
                task=task,
                question=q,
                requests=forms,
                answers=answers,
                y=y,
                branch=branch,
            )
        )
        patterns.add(bucket)
        if len(records) == 2048:
            break
    n = len(records) // 4 * 4
    if n < 1844:
        raise ValueError((task, n, counts))
    records = records[:n]
    counts["retained"] = n
    counts["unused"] = counts["total"] - sum(
        v for k, v in counts.items() if k != "total"
    )
    assert counts["unused"] >= 0
    return records, counts


def verify_inputs():
    raw = c.read(E / "sources.json", SOURCE_PIN)
    c.verify(raw["existing"])
    c.verify(raw["inputs"])
    c.verify({p: row["sha256"] for p, row in raw["downloaded"].items()})
    pins = {
        str(E / "sources.json"): SOURCE_PIN,
        str(E / "method.md"): METHOD,
        str(E / "protocol.md"): RULE,
        str(c.E / "training.json"): TRAIN,
        str(c.E / "panel.json"): PANEL,
        str(previous.E / "sources.json"): REPEATED,
        **c.pins(
            [
                C / "cases.py",
                C / "sources.py",
                c.R / "corpus.py",
                previous.C / "selection.py",
                *prepare.CODE,
            ]
        ),
        **c.common(),
    }
    c.verify(pins)
    c.closed("training.json", TRAIN)
    c.verify(c.read(previous.E / "sources.json", REPEATED)["bindings"])
    return pins, raw


def load(pin):
    assert pin
    r = c.read(E / "selection.json", pin)
    c.verify(r["bindings"])
    return [list(c.consume(W / n, r["files"][n])) for n in FILES]


def main(method):
    start = c.start()
    if method != METHOD:
        raise ValueError("Wrong design")
    refs, record = verify_inputs()
    panel = held()
    repeat, questions, old, old_test = references()
    counts = {}
    train = []
    kinds = []
    a = Alphabet.qwen(lexicon().alphabet.spelling)
    for task in ("science", "number"):
        data, cnt = select(task, record, repeat + questions, panel, a)
        train.extend(data)
        counts[task] = cnt
        print(task, cnt, flush=True)
    excluded = []
    exposure = {}
    for tag, items in [
        ("prior_train", old),
        ("prior_panel", old_test),
        ("earlier_tasks", [dict(question=q) for q in repeat]),
        ("new_fit", train),
    ]:
        matched = list(hits(panel, items))
        if tag == "prior_train":
            excluded = matched
        present = {s for x in matched for s in x["identities"]}
        for r in panel:
            r.setdefault("matches", {})[tag] = r["id"] in present
        exposure[tag] = Counter(x["part"] for x in panel if x["id"] in present)
        print("overlap", tag, exposure[tag], flush=True)
        if tag == "new_fit" and present:
            raise ValueError("A training question contains a held question")
    for x in train:
        pos = x["branch"]
        j, k = [y[pos] for y in x["y"]]
        assert j != k
        kinds.append((x["task"], "stop" if prompt.END in (j, k) else "continue"))
    c.verify(refs)
    records = [train, panel, excluded]
    files = {f: c.rows(W / f, r) for f, r in zip(FILES, records, strict=True)}
    details = dict(
        bindings=refs,
        files=files,
        training=counts,
        seed=SEED,
        held=Counter(x["part"] for x in panel),
        overlap=exposure,
        decisions=Counter("/".join(x) for x in kinds),
        fork=Counter(str(x["branch"]) for x in train),
        rehearsal_rows_excluded=len(excluded),
        cost=c.cost(start),
    )
    print("closed", c.save(E / "selection.json", details), details["decisions"])


if __name__ == "__main__":
    main(*sys.argv[1:])
