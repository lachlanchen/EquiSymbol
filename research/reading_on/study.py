"""One frozen reading body. No original data or weights leave this workstation."""

from pathlib import Path
from research.united_reading import study as u
from research.united_reading.study import s, w as w, b as b, c

A = c.BASE / "reading-on"
W = c.HOME / "reading-on"
R = Path("research/reading_on")
S = Path("equisymbol/reading_on")
PARENT = Path("../ImagizedLanguageModel")
DATA = PARENT / "data"
SOURCE = PARENT / "scripts"
BROAD = DATA / "grounded_visual_answers_v1"
QUERY = DATA / "visual_answer_questions_v1"
OUTPUT = DATA / "visual_answer_language_v1"
OLD = DATA / "composed_chinese_answers_v1"
DU = DATA / "raw/dureader2/dureader_raw.zip"
RULE = "e70c1ffb8b020b91be79f05a2b76d001aa9caec02458c41fb5c18382a211d77a"
PINS = {
    BROAD
    / "receipt.json": "bc3012d711a53cec24fc293a080371148d0744ff9049fdfd92f3e3113f975d2b",
    OLD
    / "preparation.json": "7e1d3aaa632d3bed2ae5c27af1e4147845ab42c3062173547934ff231172a006",
    SOURCE
    / "prepare_composed_chinese_answers.py": "f79197a08dde3b437b117de65946a5ec48e2fc0d6dda85aa3a6fad66705bf847",
    SOURCE
    / "prepare_visual_sequence_corpus.py": "267280b21231eb8eb9c78f7b9c8b93c15e4d42e5fd7bdd5d612ee4fdfe776d50",
}
TRANSFER = "0bf8c4fbee5ab4147669a9a2d759fd63bdded23d96e0b538d9fb98beffc02c36"
SEED = 512058
FITS = ("jump", "follow", "fold")
MODES = ("normal", "other_q", "other_p")
PANELS = ("historic", "additional")


def path(key):
    return A / (key + ".json")


def begin(key, *parts, gpu=False):
    assert not path(key).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "on-" + key,
        A / "protocol.md",
        R / "study.py",
        R / "__init__.py",
        u.R / "study.py",
        b.R / "study.py",
        w.R / "study.py",
        *parts,
        gpu=gpu,
    )


def read(key, pin):
    assert len(pin) == 64
    item = c.read(path(key), pin)
    assert item["stage"] == key and item["bindings"][str(A / "protocol.md")] == RULE
    c.verify(item["bindings"])
    return item


def publish(key, t, bound, **extra):
    c.verify(bound)
    print(
        key,
        c.save(path(key), dict(stage=key, cost=c.cost(t), bindings=bound, **extra)),
        flush=True,
    )


def bank_state():
    transfer = u.read("transfer", TRANSFER)
    scan = s.load("scan", w.OPTICS)
    return (
        c.check(u.W / "transfer.safetensors", transfer["state"]),
        c.check(s.EYE, scan["state"]),
    )


def file(record, name):
    return c.check(W / name, record["files"][name])


def content(record, name):
    return c.consume(W / name, record["files"][name])
