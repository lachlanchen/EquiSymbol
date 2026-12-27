"""Prospective screenshot study. Public receipts, strictly local page and answer banks."""

from pathlib import Path
from research.ink_span import study as s
from research.visual_dialogue import common as c

A = c.BASE / "screen-glass"
W = c.HOME / "screen-glass"
R = Path("research/screen_glass")
M = Path("models/glyph-stream/screen-glass")
EYE = M / "eye.safetensors"
RULE = "10273b875ec97ff8464145af3a97c95cff611f2555afc8059b4e3dc775bab7af"
METHOD = "550c0450beda528ed7f3bf3a9cc21e8358e1bf879d53a7efc987d4a7c5769b4e"
OLD = Path(".local/native-glyph-v1/grounded-reading")
DEV = OLD / "cjrc-dev.json"
TRAIN = OLD / "cjrc-train.json"
PAN = OLD / "panel.json"
X = Path("page-encoder/glance/swaps/rotation/external")
EXT = c.BASE / X / "inputs.json"
LEDGER = c.HOME / X / "input/addresses.gz"
MING = s.FONT_ROOT / "truetype/arphic/uming.ttc"
SOURCE = {
    str(DEV): "5b93979df9085fcf1b3f72481aa19e6625c4b2da175925d4c9a90f6494c4ef8b",
    str(TRAIN): "da5d236c94c9150c03aba54da02548f6f458eaeb39b8ea29e7897351d2a7b56e",
    str(PAN): "90a4e1a258997387100c2f597311795f7c1d42154f9573335014ecdfb68df3ed",
    str(EXT): "1e072159cf1136d434ebb7275dd90064c7ac8a7d214b097e928b53e122923a32",
    str(MING): "fe952e55617275142d9cefd4d79eade4df446517b0478b2567d9bc7df49f70e2",
    str(s.BIPAR / "data.json"): s.COURSE,
}
SEED = 512042
BOOT = 20270103
FACES = (("Noto Sans CJK SC", 18, 30, 734), ("AR PL UMing CN", 26, 43, 871))
VIEWS = ("reference", "sans", "ming")


def receipt(k):
    return A / (k + ".json")


def begin(k, *extra, gpu=False):
    assert not receipt(k).exists()
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    c.check(A / "protocol.md", RULE)
    c.check(A / "method.md", METHOD)
    return s.begin(
        "screen-" + k,
        A / "protocol.md",
        A / "method.md",
        R / "__init__.py",
        R / "study.py",
        *extra,
        gpu=gpu,
    )


def read(k, h):
    assert isinstance(h, str) and len(h) == 64
    d = c.read(receipt(k), h)
    assert (
        d["stage"] == k
        and d["bindings"][str(A / "protocol.md")] == RULE
        and d["bindings"][str(A / "method.md")] == METHOD
    )
    c.verify(d["bindings"])
    return d


def publish(k, t, b, **extra):
    c.verify(b)
    print(
        k,
        c.save(receipt(k), dict(stage=k, cost=c.cost(t), bindings=b, **extra)),
        flush=True,
    )
