"""Real printed sheets and an opaque visual selection round trip."""

from types import SimpleNamespace
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import torch
import numpy as np
import pytest
from research.branch_reading import release, seal, study as b
from equisymbol.branches import runtime, forms


def test_archive_and_lost_ink():
    assert all(Path(v).is_file() for v in release.code())
    fields = ["研究员把两本书放在左边。", "书在哪里？", "左边", "右边"]
    for face in range(2):
        page, bands = forms.print_page(fields, face)

        def make(start):
            cells = []
            for k, (y, end) in enumerate(bands):
                hi = int(np.nonzero(np.asarray(page)[y:end] != 255)[1].max()) + 1
                cells.append([(start if k == 2 else 0, y, hi, end)])
            return SimpleNamespace(widths=[1] * 4, cells=cells, bands=bands)

        for cut in (0, 16):
            out = runtime.outcome(page, make(cut), torch.tensor([0.0, 0.0]), 11)
            assert out.record["choice"] == 0 and out.record["tie"]
            stream = BytesIO()
            with ZipFile(stream, "w") as z:
                data = release.Archive(z).pack(out)
            obj = b.c.orjson.loads(b.c.orjson.dumps(data))
            with ZipFile(stream) as z:

                def fetch(h, suffix):
                    return z.read(h + suffix)

                assert seal.verify(obj, page, bands, fetch, "shared") == (cut == 0)
                obj["answer_boxes"][0][0] += 1
                with pytest.raises(AssertionError):
                    seal.verify(obj, page, bands, fetch, "shared")
