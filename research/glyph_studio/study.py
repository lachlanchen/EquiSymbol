"""Bind the ordinary studio and the added components to their original bytes."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.studio_ink import study as earlier

PROTOCOL = "ab6cd9c7412c19bb5e8f57d640f550960b0e888deca0c43c9d17ecc134022bfd"
P = c.BASE / "glyph-studio"
S = Path("research/glyph_studio")
APP = Path("equisymbol/glyph_studio")
D = Path("equisymbol/marked_paragraphs")


def start(step, *extra, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= 14 << 30
    assert not (P / (step + ".json")).exists()
    if gpu:
        import torch

        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.set_float32_matmul_precision("high")
        torch.cuda.set_per_process_memory_fraction(
            min(0.9, (18 << 30) / torch.cuda.get_device_properties(0).total_memory)
        )
        torch.set_num_threads(1)
    return t, c.pins(
        [
            c.check(P / "protocol.md", PROTOCOL),
            *extra,
            S / "study.py",
            S / "__init__.py",
            S / "examples.py",
            S / "public.py",
            "research/studio_ink/browser.py",
            "research/studio_ink/study.py",
            "research/studio_ink/cases.py",
            "research/ink_in_context/press.py",
            "research/follow_ink/paper.py",
            "research/visual_dialogue/common.py",
            "equisymbol/letter_parts/desk.py",
            "equisymbol/letter_parts/port.py",
            "equisymbol/unified_ink/optics.py",
            "equisymbol/visual_dialogue/ink_slots.py",
            "models/glyph-stream/ink-in-context/lines.safetensors",
            "tests/test_glyph_studio.py",
            *sorted(earlier.E.glob("*.py")),
            *sorted((earlier.E / "ui").glob("*")),
            *sorted(D.glob("*.py")),
            APP / "serve.py",
            APP / "illustrated.py",
            APP / "inline.js",
            APP / "marks.js",
            earlier.browser(earlier.FIGURES),
        ]
    )


def close(step, t, bindings, meter, assets, **fields):
    if meter is not None:
        budget = earlier.reading.earlier.energy.measure(meter)
        assert budget["allocated"] < 18 << 30
        fields["board"] = budget
    c.verify(bindings)
    assert sum(map(len, assets.values())) < 1 << 30
    stored = {}
    for k, v in assets.items():
        assert Path(k).name == k and k.endswith((".eqr", ".png"))
        stored[k] = c.install(P / step / k, lambda f: f.write(v))
        assert stored[k] == c.digest(v)
    spent = c.cost(t)
    assert spent["wall_s"] < 6000 and spent["memory.swap.peak"] == "0"
    row = dict(
        verified=True,
        stage=step,
        bindings=bindings,
        assets=stored,
        cost=spent,
        **fields,
    )
    dest = P / (step + ".json")
    pin = c.save(dest, row)
    assert c.read(dest, pin)["verified"]
    print(step, pin, flush=True)
    return pin
