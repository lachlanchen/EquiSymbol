"""Pin the same inputs while reserving CUDA initialization for the public owner."""

import os
import torch
from . import study as s
from .study import c


def begin(stage, *extra, gpu):
    """Plane sets its own 94% allocator ceiling inside the single device lease."""
    t = c.start()
    assert gpu and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert not s.file(stage).exists()
    assert s.W.is_dir() and not s.W.is_symlink() and not s.W.stat().st_mode & 0o077
    assert not torch.cuda.is_initialized()
    c.check(s.A / "protocol.md", s.RULE)
    c.check(s.A / "implementation.md", s.SPEC)
    return t, c.common() | c.pins([
        s.A / "protocol.md", s.A / "implementation.md", s.R / "study.py",
        s.R / "__init__.py", s.S / "__init__.py", s.R / "lease.py",
        "research/stream_runtime.py", "equisymbol/sightline.py", *extra,
    ])


def glass(stage, *extra, gpu):
    from research.screen_glass import study as g
    assert not g.receipt(stage).exists()
    assert g.W.is_dir() and not g.W.is_symlink() and not g.W.stat().st_mode & 0o077
    c.check(g.A / "protocol.md", g.RULE)
    c.check(g.A / "method.md", g.METHOD)
    return begin("screen-" + stage, g.A / "protocol.md", g.A / "method.md",
                 g.R / "__init__.py", g.R / "study.py", *extra, gpu=gpu)
