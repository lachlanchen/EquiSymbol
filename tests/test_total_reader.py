"""An explicit total-only reading cannot also return the other field choices."""

from hashlib import sha256
from copy import deepcopy

from PIL import Image
import numpy as np
import pytest

from equisymbol import receipt
from equisymbol.document_eye import till
import ilm_client


class Detector:
    condition = "set"
    pins = till.TOTAL

    def __init__(self):
        self.printer = till.api.Printer()

    def sample(self, spelling):
        im = Image.new("RGB", (248, 345), "white")
        raw = np.zeros(125 + 24 * 44, np.float32)
        raw[:125].reshape(5, 25)[:, 1:6] = np.eye(5)
        sites = raw[125:].reshape(24, 44)
        sites[:5, :5] = [0.1, 0.3, 0.7, 0.4, 1]
        sites[2, 4:] = 0
        codes = [till.api.ALPHABET.index(c) + 1 for c in spelling]
        sites[2, 4 : 4 + len(codes) * 2 : 2] = codes
        f = self.printer.form(im, raw)
        return till.pack(self, im, "image", f, {"read": 0})


@pytest.mark.parametrize("text", ["RM 100.00", "$24.30", "RM711.11", "-9.90", "+1", ""])
def test_one_role_even_with_other_live_predictions(text):
    e = Detector().sample(text)
    r = e.record
    assert [x["name"] for x in r["fields"]] == ["total"]
    assert len(r["scores"]) == 1 and len(r["paths"]) == 24
    assert set(e.files) == set(r["sha256"])
    assert all(sha256(v).hexdigest() == r["sha256"][n] for n, v in e.files.items())
    assert r["values"] == {"total": text or None}
    assert r["reader"] == "set" and r["length"] == len(text)
    assert all(k.startswith(("total", "source", "answer")) for k in e.files)
    assert ilm_client._money(r, e.files)[2] == bool(text)
    for field, value in (
        ("reader", "outside"),
        ("values", {"tax": "2"}),
        ("paths", []),
    ):
        copy = deepcopy(r)
        copy[field] = value
        with pytest.raises((ValueError, ilm_client.ReadingError)):
            ilm_client._money(copy, e.files)


def test_modes_stay_separate():
    m = receipt.workspace(till.Reader(Detector()))
    assert m.net.about["total_only"]
    assert "total_only" not in receipt.LocalCounter.about
