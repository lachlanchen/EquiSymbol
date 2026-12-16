import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from equisymbol import scan, scan_vision as v
from research.document_reading import witness as w, inference as trial, retain


def mock_page():
    ink = np.arange(120 * 256).reshape(120, 256).astype(np.uint8)
    text = v.Words(
        np.array([[22, 1, 72, 26], [87, 2, 132, 25]]),
        np.zeros(2, int),
        np.ones(2),
        np.array([[0, 7, 10, 2], [0, 20, 28, 3]]),
        np.ones(2),
    )
    return scan.Sheet.image(ink, text)


class TestArchive(unittest.TestCase):
    def test_damaged_answer(self):
        pic = mock_page()
        size = len(pic)
        reply = pic.slice(0, size)
        reply.update(
            stop="interval",
            status="ok",
            start=0,
            end=size,
            windows=1,
            views=1,
            candidates=size * (size + 1) // 2,
            probability=0.25,
            score=10.0,
        )
        with TemporaryDirectory() as d:
            path = Path(d) / "samples.zip"
            with w.Store(path, True) as z:
                rec = z.record(reply)
                self.assertEqual(rec, z.record(reply))
            with w.Store(path) as z:
                z.replay(rec, pic, 36)
                for key, value in (
                    ("text", "a"),
                    ("codes", "00"),
                    ("end", 1),
                    ("original", rec["visual"]),
                    ("score", float("nan")),
                ):
                    with self.assertRaises(ValueError):
                        z.replay({**rec, key: value}, pic, 36)
        self.assertEqual(w.restore(w.pack(reply["original"])).fingerprint, reply["original"].fingerprint)
        self.assertNotEqual(reply["original"].fingerprint, reply["visual"].fingerprint)
        self.assertEqual(trial.camera(11, pic)["length"], size)
        self.assertEqual(retain.METHODS, ("original", "spatial"))

    def test_omission(self):
        page = scan.Sheet(np.zeros((32, 40), "u1"), None, None, failure="overflow")
        r = dict(status="overflow", stop="missing", text="")
        with TemporaryDirectory() as d:
            path = Path(d) / "samples.zip"
            with w.Store(path, True) as z:
                self.assertEqual(z.record(r), r)
            with w.Store(path) as z:
                z.replay(r, page, 26)
                with self.assertRaises(ValueError):
                    z.replay(r, mock_page(), 26)
