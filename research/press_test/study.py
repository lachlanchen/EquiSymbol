"""One processing unit at a time. Only aggregate counts, costs and digests are public."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo
import os
import unicodedata

from PIL import Image
from research.visual_dialogue import common as c


A = c.BASE / "press-test"
W = c.HOME / "press-test"
R = Path("research/press_test")
ILM = Path("../ImagizedLanguageModel")
GUARD = ILM / "scripts/span_reservation.py"
DRCD = ILM / "data/raw/drcd"
TRAIN = DRCD / "DRCD_training.json"
DEV = DRCD / "DRCD_dev.json"
SERIF = Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
PROTOCOL = "f5bb76c5edbcbff9212b5452eb637b6dadfee1d4400f2bfb61f7e89859bb2511"
CHECKS = {
    GUARD: "f5d54721c11c3529d59e63ec39f05d0523d0de094d9a24562e68cb7d55a7ae9c",
    DEV: "e236df03861ba241bd7b29628cd48b3b8e339c60137e041a4358b5320ed61928",
    TRAIN: "5e6268091ab98f0bb858f03c77fba85e23b31e49a91638e4f22d0d8ec703f79a",
    SERIF: "93069d8e9e45d515cc421c971a79e6a5777704b348e36a9ef86578bf58adef77",
}
SEED = 312031
MODES = ("typed", "glyphs", "grid", "serif", "jpeg")
PHOTOS = MODES[2:]
NATIVE = ("transfer", "navigate")
LIMIT = 96


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def path(stage):
    return A / (stage + ".json")


def begin(name, *files, gpu=False):
    tic = c.start()
    assert not path(name).exists()
    os.umask(0o077)
    assert int(c.cost(tic)["memory.max"]) <= ((18 if gpu else 11) << 30)
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    return tic, c.common() | c.pins(
        [
            c.check(A / "protocol.md", PROTOCOL),
            R / "__init__.py",
            R / "study.py",
            *[c.check(k, v) for k, v in CHECKS.items()],
            *files,
        ]
    )


def read(name, pin):
    msg = c.read(path(name), pin)
    assert msg["stage"] == name and msg["bindings"][str(A / "protocol.md")] == PROTOCOL
    c.verify(msg["bindings"])
    return msg


def done(name, t, b, **fields):
    c.verify(b)
    key = c.save(path(name), dict(stage=name, bindings=b, cost=c.cost(t), **fields))
    read(name, key)
    print(name, key, flush=True)


def checked(doc, key):
    return c.check(W / key, doc["files"][key])


def records(doc, field):
    return list(c.consume(W / field, doc["files"][field]))


def inputs(pin):
    data = read("reservation", pin)
    assert data["admitted"]
    rows = records(data, "sources.gz")
    assert (
        len(rows) == data["paragraphs"]
        and sum(map(lambda x: len(x["questions"]), rows)) == data["questions"]
    )
    return data, rows


def add(z, stored, content):
    key = c.digest(content)
    if key not in stored:
        z.writestr(ZipInfo(key), content)
        stored.add(key)
    return key


def take(z, key):
    raw = z.read(key)
    assert c.digest(raw) == key
    return raw


def payload(z, row, form):
    if form == "typed":
        return row["passage"]
    blob = take(z, row["media"][form])
    if form == "glyphs":
        return blob
    with Image.open(BytesIO(blob)) as image:
        return image.copy()


def archive(doc, key):
    return ZipFile(checked(doc, key))
