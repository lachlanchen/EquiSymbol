"""Authenticated images, queries and prior decisions. No new answer keys."""

from pathlib import Path
import os
from research.long_documents import study as d
from research.long_documents.study import c

PLAN = "67c4fc1379a3c57d0e6fb8beadb0f5a1237548a7dfbbac6bbcabdda708a428b1"
R = Path("research/open_pdf")
W, A = c.HOME / "open-pdf", c.BASE / "open-pdf"
S = d.S
RECORDS = "requests.gz"
DECISIONS = "messages.zip"
PAPER = Path("paper/visual-language/nature.pdf")
ARTICLE = "8b4ed72ba521c63ba300884c89a89acd3591a68d73377a6b7888eaaf26d6fc6b"
PROBE = "What is the title of this paper?"
ARMS = ("serial", "staged")


def path(name):
    return A / (name + ".json")


def begin(name, *files, gpu=False):
    t = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 11) << 30
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(exist_ok=True, parents=True, mode=0o700)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and not W.stat().st_mode & 0o077
    )
    return t, c.common() | c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            R / (name + ".py"),
            c.check(A / "protocol.md", PLAN),
            c.check(PAPER, ARTICLE),
            d.R / "study.py",
            d.R / "rank.py",
            d.R / "encode.py",
            *(
                d.path(k)
                for k in (
                    "check",
                    "result",
                    "seal",
                    "write",
                    "rank",
                    "native",
                    "vectors",
                    "reservation",
                )
            ),
            *files,
        ]
    )


def publish(stage, t, bindings, **result):
    c.verify(bindings)
    print(
        stage,
        c.save(
            path(stage), dict(stage=stage, bindings=bindings, cost=c.cost(t), **result)
        ),
        flush=True,
    )


def upstream(pin):
    """Only predicted pixels, input features and source addresses."""
    from research.long_documents import rank, seal

    check = d.read("check", pin)
    scored = d.read("result", check["result"])
    closed = d.read("seal", scored["seal"])
    release = d.read("write", closed["write"])
    assert release["rank"] == closed["rank"]
    order = d.read("rank", closed["rank"])
    vectors, owner, sources, roster, books = rank.inputs(order["vectors"])
    assert (
        owner["reservation"] == order["reservation"] and len(roster) == len(books) == 64
    )
    assert sum(r["count"] for r in roster) == 3645
    choices = {r["row"]: r for r in d.rows(order, rank.RANKINGS)}
    replies = {r["row"]: r for r in d.rows(closed, seal.ROWS)}
    assert (
        set(choices)
        == set(replies)
        == {q["row"] for e in roster for q in e["questions"]}
    )
    assert len(choices) == 112 == sources["requests"]
    return roster, books, choices, replies, release, vectors
