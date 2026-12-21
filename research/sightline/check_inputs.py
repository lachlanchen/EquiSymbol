"""Compare the captured page with the unsegmented original, without loading the writer."""

from itertools import islice
from transformers import AutoProcessor
from equisymbol.visual_dialogue import sightline as s
from research.reading_field import fetch, material, emit as base
import torch


def run():
    torch.set_num_threads(1)
    proc = AutoProcessor.from_pretrained(fetch.SOURCE, local_files_only=True)
    eye = s.Reader(None, proc, {})
    rows = []
    for item, raw in islice(
        material.originals(
            "0bd29d02adede705f01a99ad253a33c2cdff1a163ae44b26847cc18a3a6d4bc0", "train"
        ),
        3,
    ):
        page = eye.inspect(raw)
        view = page.picture()
        image = material.picture(raw)
        assert view.tobytes() == image.tobytes()
        again = s.reading.restore(page.assets())
        assert again.picture().tobytes() == image.tobytes()
        q = eye.inspect(item["question"])
        assert q.lexical(proc.tokenizer) == item["question"]
        token = s.reading.Pieces.partner(
            proc.tokenizer.encode(item["question"], add_special_tokens=False)
        )
        assert eye.inspect(token) == q
        check = {}
        for mode, n in s.foveal.UNIFORM.items():
            req, direct = s.native(proc, q, again, True, mode, False)
            want = s.f.ask(proc, item["question"], s.f.plane(proc, image, n))
            got = base.checksum(req)
            assert direct and got == base.checksum(want)
            check[mode] = got
        v, sight = s.native(proc, q, again, False, "whole", True)
        assert not sight and len(v.planes) == 2
        before, direct = s.native(proc, q, None, False, "whole", False)
        assert direct and not before.planes
        revised = q.replace(
            0, s.reading.spelled("X" if item["question"][0] != "X" else "Y").cells[0]
        )
        after, direct = s.native(proc, revised, None, False, "whole", False)
        assert direct and before.ids != after.ids
        print(
            "Verified",
            item["encoded"][:12],
            view.size,
            len(page.glyphs),
            len(q.glyphs),
            {k: v[:12] for k, v in check.items()},
            flush=True,
        )
        rows.append(dict(page=item["encoded"], shapes=len(page.glyphs), request=check))
    assert len(rows) == 3


if __name__ == "__main__":
    run()
