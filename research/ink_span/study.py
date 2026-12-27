"""Fixed upstream releases, local dependencies and serial measurement."""

from pathlib import Path
import os
from research.visual_dialogue import common as c

R = Path("research/ink_span")
A = c.BASE / "ink-span"
S = Path("equisymbol/ink_span")
W = c.HOME / "ink-span"
M = Path("models/glyph-stream/ink-span")
VERSION = "77b858271f8926e3768410e3f8694454bf4c9314"
CARD = (
    Path.home()
    / ".cache/huggingface/hub/models--ckiplab--bert-base-chinese-qa/snapshots"
    / VERSION
)
CKIP = {
    "config.json": "80d5223f73332e51ea9407bed098581d492dce29fb0dd501e93d9050ef66e36c",
    "vocab.txt": "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c",
    "README.md": "16172fb7edf591095eec3bdfc8bc8c281372c04bc8e7cb00b337196a5c626ef9",
    "pytorch_model.bin": "b97fee98374da90086cf6dc7e49ffa6c35057e5900bec2bbb7125ea81a807088",
}
RULE = "21b602a90a2be59b42e357f3bce648dd251500fe08a9bd7c9a96ed3773c3aeee"
SPEC = "09fcf068c3dbb303e57a849f2b51b8c2c642c452ac062c3b531831d446f6dc7c"
SEED = 512031
FONTS = {
    "opentype/noto/NotoSansCJK-Regular.ttc": "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a",
    "opentype/noto/NotoSerifCJK-Regular.ttc": "93069d8e9e45d515cc421c971a79e6a5777704b348e36a9ef86578bf58adef77",
    "truetype/arphic/ukai.ttc": "cfc758e69386a21bade8cb3b373fda20d7f2fac6e8904ced2ded98588b63e274",
}
FONT_ROOT = Path("/usr/share/fonts")
BIPAR = c.BASE / "whole-passage"
TRAIN = Path("../ImagizedLanguageModel/data/raw/bipar/Monolingual_ZH_train.json")
COURSE = "407d8681e22187e268082c4587c5bc2bc2023ba3d5794f6c7729f0113bc78d4d"
EXAMS = c.BASE / "unseen-exams"
C3 = "9b4ec6a76870c5c363d0cce5e4eebbf7601e8a2466dbfd5d02d75fe72f48f0ec"
BOOKS = "6a082b94e74ac25255c489c41741120ad2cc6702c8b78d0d8fc75c8deb0d9b2f"
TEST = "ec35192a3d81a3b0430eba234d7574fb48ca296fac91e5b11b2f33fa2e9a19bc"
ALPHABET = W / "mosaics.npz"
SECTIONS = tuple("資料：問題：回答：")
STYLES = ("fixed_cells", "proportional")
EYE = M / "eye.safetensors"
TEACHING = W / "course"
SOURCE = W / "panel"


def file(k):
    return A / (k + ".json")


def begin(name, *more, gpu=False):
    t = c.start()
    assert not file(name).exists()
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 12) << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("-1", ""))
    W.mkdir(mode=0o700, exist_ok=True, parents=True)
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    c.check(A / "protocol.md", RULE)
    c.check(A / "implementation.md", SPEC)
    if gpu:
        import torch

        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("high")
    return t, c.common() | c.pins(
        [
            A / "protocol.md",
            A / "implementation.md",
            R / "study.py",
            R / "__init__.py",
            S / "__init__.py",
            *more,
        ]
    )


def load(k, h):
    assert isinstance(h, str) and len(h) == 64
    a = c.read(file(k), h)
    assert (
        a["stage"] == k
        and a["bindings"][str(A / "protocol.md")] == RULE
        and a["bindings"][str(A / "implementation.md")] == SPEC
    )
    c.verify(a["bindings"])
    return a


def publish(k, t, b, **details):
    c.verify(b)
    print(
        k,
        c.save(file(k), dict(stage=k, cost=c.cost(t), bindings=b, **details)),
        flush=True,
    )


def assets():
    for k, h in CKIP.items():
        c.check(CARD / k, h)
    return CARD


def fonts():
    return {str(c.check(FONT_ROOT / k, h)): h for k, h in FONTS.items()}


def energy():
    from research.train_stream_corpus import energy

    return energy([0])


def measure(start):
    import torch
    from research.named_drawings.study import money

    torch.cuda.synchronize()
    stop = energy()
    return dict(
        device=torch.cuda.get_device_name(),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        boundary=[start, stop],
        joules=money(start, stop),
    )
