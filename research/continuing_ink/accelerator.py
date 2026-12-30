"""GPU admission projected separately from the signed CPU data release.

The original CPU unit bound study.py before either GPU was touched. Its
unexercised GPU branch used an unavailable top-level Torch alias. The
measured owner calls the CUDA allocator API before any optimizer or data.
"""

import os
from .study import A, PLAN, R, ROOT, TRAIN, W, c, energy, path, tm


def start(key, *paths, gpu=True):
    os.umask(0o077)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    assert not path(key).exists()
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
    )
    card = None
    if gpu:
        import torch

        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
        torch.cuda.set_per_process_memory_fraction(0.92, 0)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        card = energy.energy()
    else:
        assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    b = c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            c.check(c.BASE / "marked-evidence/release.json", ROOT),
            c.check(tm.path("course"), TRAIN),
            R / "study.py",
            R / "accelerator.py",
            R / "__init__.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            tm.R / "study.py",
            *paths,
        ]
    )
    return t, b, card
