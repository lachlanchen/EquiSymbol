"""End-to-end interface tests. Random network behavior is not an accuracy measure."""

from dataclasses import replace
import unittest

from PIL import Image
import numpy as np
import torch

from equisymbol import scan as api, scan_plane as p, visual_features as f
from radial.ilm.tokens import Pieces
from radial.stream_folio import Glyph, Folio, png
from radial.stream_unlabelled_reader import camera


def changed():
    boxes = np.array([[4, 5, 26, 30], [34, 5, 53, 30]])
    words = api.v.Words(boxes, np.zeros(2, int), np.ones(2), np.array([[0, 1, 6, 33]]), np.array([0.85]))
    ink = np.arange(50 * 60).reshape(50, 60).astype(np.uint8)
    return api.Sheet.image(ink, words)


class TestAPI(unittest.TestCase):
    def test_intervene(self):
        page = changed()
        first = page.slice(0, 3)
        self.assertEqual(first["text"], "A " + p.UNKNOWN)
        other = page.change(0, replace(p.atlas()[34], text="A"))
        self.assertEqual(other.slice(0, 3)["text"], "B " + p.UNKNOWN)
        self.assertEqual(other.slice(0, 3)["original"], first["original"])
        self.assertEqual(other.slice(0, 3)["changed"], [0])
        self.assertEqual(page.slice(0, 3)["text"], first["text"])
        with self.assertRaises(ValueError):
            page.change(-1, p.atlas()[0])
        with self.assertRaises(ValueError):
            api.Sheet.codes(first["codes"])
        replay = api.Sheet.codes(first["codes"], missing=first["visual"])
        self.assertEqual(replay.slice(0, 3)["visual"], first["visual"])
        self.assertEqual(replay.slice(0, 3)["unknown"], [2])
        self.assertEqual(replay.slice(0, 3)["original"].cells[2].original().size, (19, 25))
        self.assertEqual(len(list(page.pieces(2))), 2)

    def test_direct(self):
        text = "Direct, Hi!"
        x = api.Sheet.stream(text)
        pieces = Pieces.external([b"D", b"irect, Hi!"])
        answer = x.slice(0, len(text))
        self.assertEqual(answer["text"], text)
        self.assertEqual(api.Sheet.stream(pieces), x)
        self.assertEqual(api.Sheet.stream(answer["visual"]), x)
        self.assertEqual(api.Sheet.codes(answer["codes"]), x)
        other = x.change(0, Glyph.from_image(Image.new("RGB", (5, 6), "green")))
        self.assertEqual(other.slice(0, 2)["text"], p.UNKNOWN + "i")
        table = p.Table()
        self.assertGreater(other.field(table).keys[0], p.MISSING)
        self.assertEqual(
            other.field(table).keys[0], table.query([other.slice(0, 1)["visual"].cells[0]])[0]
        )

    def test_public(self):
        torch.manual_seed(278964)
        reader = api.m.Spatial(api.m.ContextReader(), "spatial")
        sight = api.v.Detector()
        camera_net = f.Camera()
        for part in (reader, sight, camera_net):
            part.eval().requires_grad_(False)
        for layer in sight.modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.weight.zero_()
                if layer.bias is not None:
                    layer.bias.fill_(-7.0)
        model = api.ScanReader(reader, camera(), sight, camera_net, torch.randn(94, 256))
        stats = model.inventory()
        self.assertEqual(stats["parameters"], 17067273)
        out = model.ask("A", "ABC")
        self.assertEqual(out["status"], "ok")
        visual = Folio(tuple(replace(g, text="?") for g in p.picture_query("ABC")))
        for page in ("ABC", Pieces.external([b"AB", b"C"]), visual, p.project(visual.cells)):
            other = model.ask("A", page)
            self.assertEqual(other["text"], out["text"])
            self.assertEqual(other["score"], out["score"])
        self.assertEqual(
            model.ask("A", png(Image.new("RGB", (200, 240), "white")))["status"], "no_words"
        )
        self.assertEqual(model.ask("A", changed())["stop"], "interval")
        self.assertEqual(model.ask("A", "a" * 1450)["windows"], 2)
        self.assertEqual(model.ask("A" * 862, "B")["status"], "question_too_long")

    def test_bundle(self):
        from pathlib import Path
        from hashlib import sha256
        from tempfile import TemporaryDirectory
        from safetensors.torch import save_file
        import json
        from radial.stream_unlabelled_reader import CAMERA_SHA
        from equisymbol.scan_answer import pack
        from radial.stream_ink_sheet import unpack

        torch.manual_seed(23)
        models = dict(
            spatial=api.m.Spatial(api.m.ContextReader(), "spatial"),
            locate=api.v.Detector(),
            read=f.Camera(),
        )
        for x in models.values():
            x.eval().requires_grad_(False)
        d = torch.randn(94, 256)
        net = api.ScanReader(models["spatial"], camera(), models["locate"], models["read"], d)
        status = net.inventory()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = {}
            for name in [*models, "directions"]:
                path = folder / (name + ".safetensors")
                tensors = {"ink": d} if name == "directions" else models[name].state_dict()
                save_file(tensors, path)
                files[path.name] = sha256(path.read_bytes()).hexdigest()
            m = folder / "scan.json"
            m.write_text(
                json.dumps(
                    dict(
                        format="scan-reader/1",
                        arm="spatial",
                        files=files,
                        eye=CAMERA_SHA,
                        alphabet=p.signature(p.atlas()),
                        inventory=status,
                    )
                )
            )
            pin = sha256(m.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                api.ScanReader.load(m, "0" * 64)
            live = api.ScanReader.load(m, pin)
            x = net.ask("query", "Text and marks.")
            y = live.ask("query", "Text and marks.")
            self.assertEqual(x["score"], y["score"])
            meta, files = pack(y)
            self.assertEqual(y["text"], meta["text"])
            for name in ("visual", "original"):
                self.assertEqual(unpack(files[name + ".html"]).fingerprint, y[name].fingerprint)
            self.assertEqual(len(files["walsh.bin"]), 16 * len(y["visual"]))
            pic, files = pack(y, picture_only=True)
            self.assertNotIn("text", pic)
            self.assertNotIn("walsh.bin", files)
            (folder / "directions.safetensors").write_bytes(b"")
            with self.assertRaises(ValueError):
                api.ScanReader.load(m, pin)
