from hashlib import sha256
import io
import json
import tarfile
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from PIL import Image
from research.document_reading import projection as p
from equisymbol import scan_pixels as x


class TestProjection(unittest.TestCase):
    def test_ink_and_rectangles(self):
        a = np.zeros((57, 119), dtype="u1")
        a[13:32, 23:63] = 255
        img = Image.fromarray(255 - a)
        with io.BytesIO() as f:
            img.save(f, format="PNG")
            self.assertTrue(np.array_equal(a, x.picture(f.getvalue())))
        self.assertEqual(x.fingerprint(a), x.fingerprint(x.picture(img.convert("RGB"))))
        self.assertNotEqual(x.fingerprint(a), x.fingerprint(a.reshape((119, 57))))
        transparent = Image.new("RGBA", (25, 17), (0, 0, 0, 0))
        self.assertFalse(x.picture(transparent).any())
        boxes = np.asarray([[23, 13, 63, 32], [0, 0, 119, 57]], int)
        scaled = boxes * x.factor(a)
        mapped, ok = x.restore(a, scaled)
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(boxes, mapped)
        tiny = x.view(a)
        self.assertEqual(tiny.shape, (1024, 1024))
        self.assertFalse(tiny[x.dimensions(a)[1] :].any())
        fields = x.bands(a, boxes)
        self.assertEqual(fields[0].max(), 255)
        self.assertTrue(np.all(fields[0, 4:28, 8 : 8 + x.resize(*boxes[0].tolist())] == 255))
        self.assertFalse(fields[:, :, :8].any())
        with self.assertRaises(ValueError):
            x.bands(a, np.asarray([[1, 30, 8, 127]]))
        with self.assertRaises(ValueError):
            x.picture("words")

    def test_grid(self):
        rng = np.random.default_rng(730119)
        c = rng.uniform(30, 980, (1024, 2))
        r = rng.uniform(3, 26, (1024, 2))
        b = np.concatenate([c - r, c + r], 1)
        grid = x.votes(b)
        y, h = np.where(grid > 0)
        box = b[grid[y, h] - 1]
        coord = (np.stack([h, y], 1) + 0.5) * x.STEP
        self.assertTrue((box[:, :2] <= coord).all() and (box[:, 2:] > coord).all())
        dup = x.votes([[0, 0, 20, 20], [8, 8, 12, 12], [8, 8, 12, 12]])
        self.assertEqual(int(dup[2, 2]), 2)
        self.assertFalse(x.votes(np.empty((0, 4))).any())

    def test_transcriptions(self):
        item = {
            "height": 21,
            "width": 35,
            "lines": [
                {
                    "words": [
                        {"text": "A", "boundingBox": [5, 1, 9, 1, 9, 6, 5, 6]},
                        {"text": "-", "boundingBox": [33, 13, 33, 14, 33, 11, 33, 11]},
                        {"text": "Z" * 33, "boundingBox": [3, 4, 31, 5, 31, 8, 2, 10]},
                    ]
                }
            ],
        }
        t = p.detect_only(item)
        self.assertEqual(t["degenerate"], 1)
        self.assertEqual(t["words"], ["A", "Z" * 33])
        self.assertEqual(t["rectangles"].tolist(), [[5, 1, 9, 6], [2, 4, 31, 10]])
        data = p.field(np.full((21, 35), 41, np.uint8), t)
        self.assertEqual(data[-1].shape, (1, 32))
        self.assertEqual(int(data[-1][0, 0]), ord("A") - 32)
        self.assertEqual(data[-2].shape, (1, 32, 128))
        with self.assertRaises(ValueError):
            p.field(np.zeros((21, 36), np.uint8), t)
        p.field(np.zeros((21, 35), np.uint8), p.detect_only(dict(item, lines=[])))

    def test_train_only(self):
        with TemporaryDirectory() as d:
            src = Path(d) / "words.tar.gz"
            with tarfile.open(src, "w:gz") as out:
                for name, content in (
                    ("other.json", b"!"),
                    ("../sample.json", b"!"),
                    ("sample.json", json.dumps({"k": 8}).encode()),
                ):
                    head = tarfile.TarInfo(name)
                    head.size = len(content)
                    out.addfile(head, io.BytesIO(content))
            self.assertEqual(list(p.g.annotated({"sample.json": 1}, src)), [(1, {"k": 8})])
            self.assertEqual(list(Path(d).iterdir()), [src])

    def test_indivisible_documents(self):
        documents = list(map(str, range(320)))
        roster = [dict(document=i, pixels=sha256(i.encode()).hexdigest()) for i in documents]
        x = p.condition(roster)
        self.assertEqual([i["fold"] for i in x].count("diagnostic"), p.HOLD)
        u = next(r for r in x if r["fold"] == "training")
        v = next(r for r in x if r["fold"] == "diagnostic")
        x.extend(
            [dict(document=u["document"], pixels=v["pixels"]), dict(document=v["document"], pixels="z")]
        )
        y = p.condition(x)
        self.assertEqual([j["fold"] for j in y[-2:]], ["overlap", "diagnostic"])


if __name__ == "__main__":
    unittest.main()
