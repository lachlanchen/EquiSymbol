"""Continue a local 8B reader with no saved visual activations."""

from pathlib import Path
import os

from research.visual_dialogue import common as c

A = c.BASE / "local-lessons"
W = c.HOME / "local-lessons"
R = Path("research/local_lessons")
L = Path("ilm-lessons-files.txt")
PROOF = "c1226986cd11c07c799054cbbddbfd7096e8d822dc93952af06f4f86c54b67f5"
THEORY = "28b63a90b284516232dd43de5ed5f32cc0c86a2970f51ce5f0fbcd8519094ece"
PLAN = "62a8f9407036ef41213c3bc73a83fe6d8da74219525298b0a4ed1046a237037f"
PACK = "c7edfa2db911fdf04c5786b0179859dcc31ab688d7b6b1b7c7c50dce0adfe6bb"
M = Path("equisymbol/learn_pages.py")
API = Path("equisymbol/language.py")
LEAN = Path("research/formal/LocalLessons.lean")
ARMS = ("original", "plane", "local", "exchanged")
TRAIN = W / "lessons.jsonl"
PANEL = W / "pages.jsonl.gz"
KEY = W / "answers.jsonl.gz"
OUTPUT = W / "outputs"
REPLIES = W / "responses.jsonl.gz"
MARKS = W / "marks.jsonl.gz"
TRACE = W / "per-table.jsonl.gz"
STATE = W / "new-reader"
MIDDLE = W / "middle"
SAMPLE = W / "first-resumed"


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    t = c.start()
    device = os.getenv("CUDA_VISIBLE_DEVICES", "")
    assert (
        (device == "0")
        if gpu
        else (device in ("", "-1") and int(c.cost(t)["memory.max"]) <= 12 << 30)
    )
    for x, p in {
        path("proof"): PROOF,
        A / "protocol.md": PLAN,
        A / "theory.md": THEORY,
        L: PACK,
    }.items():
        c.check(x, p)
    if path(name).exists():
        raise FileExistsError(name)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
        and W.stat().st_uid == os.getuid()
    )
    proof = c.read(path("proof"), PROOF)["modules"][str(LEAN)]
    assert proof["count"] == 8
    c.check(LEAN, proof["source"])
    return t


def bind(*more):
    return c.common() | c.pins(
        [
            R / "study.py",
            R / "__init__.py",
            API,
            L,
            M,
            A / "protocol.md",
            A / "theory.md",
            LEAN,
            path("proof"),
            *more,
        ]
    )


def read(name, pin):
    if not pin:
        raise ValueError("Supply the external release hash")
    d = c.read(path(name), pin)
    assert d["stage"] == name and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def publish(name, t, bound, **values):
    c.verify(bound)
    sig = c.save(path(name), dict(stage=name, bindings=bound, cost=c.cost(t), **values))
    print(name, sig, round(c.cost(t)["wall_s"], 3), flush=True)


def fileset(item):
    return {f: c.digest(v) for f, v in item.files.items()}


def order(index):
    j = index % len(ARMS)
    return ARMS[j:] + ARMS[:j]


def electricity(first, last):
    if not first.get("boards") or not last.get("boards"):
        return None
    a, b = first["boards"][0], last["boards"][0]
    assert a["uuid"] == b["uuid"] and b["millijoules"] >= a["millijoules"]
    return (b["millijoules"] - a["millijoules"]) / 1000


def write_png(path, raw):
    if not path.exists():
        c.install(path, lambda f: f.write(raw))
    c.check(path, c.digest(raw))


def askall(records):
    visited = set()
    for n, row in enumerate(records):
        assert row["ordinal"] == n
        assert (
            row["donor"] == records[(n + 1) % len(records)]["png"]
            and row["donor"] != row["png"]
        )
        assert row["png"] not in visited
        visited.add(row["png"])
        for i, q in enumerate(row["questions"]):
            assert i < 2
            for arm in order(n * 2 + i):
                image = row["donor"] if arm == "exchanged" else row["png"]
                yield (row["ordinal"], q["id"], arm), q["question"], image


def photo(key):
    path = W / "sheets" / (key + ".png")
    c.check(path, key)
    return path
