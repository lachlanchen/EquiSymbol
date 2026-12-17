"""Ask one visual model about an uncut scan, a photograph or a stream of marks.

The camera decision sees only the picture. All paths use the same language
weights and preserve unknown pictured shapes. Use "serve" for the local reader.
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from safetensors.torch import load_file

from radial.stream_unlabelled_reader import CAMERA_SHA
from . import field, scan_plane as plane, scan_intervals as cover, scan_reader
from . import page_memory as mem
from .field_system import OneField, Open, View, FAILED, _state, _quotation, _unknown
from .geometry_system import System
from .one_field import Layout
from .phrase_system import verified
from .phrase_runs import LIMIT
from . import phrases
from .scan import Sheet, ScanReader
from .scan_vision import Detector
from .visual_features import Camera
from .uncertain_page import Reply


FORMAT = "equisymbol.page.v1"
ADDITIONS = {"detect", "words", "layout", "directions", "changes"}
PARTS = {"vision", "pen", "projection", "phrases", "table", "reader"}
MAX_FIELDS = 128


def combine(table, lexicon, items, bank):
    """All fields, one physical question. No padding enters a run."""
    raw = scan_reader.collate(items)
    ids = np.concatenate([v[0] for v in items])
    group = lexicon.group(table[ids], raw.sizes.numpy())
    n, w = raw.keys.shape
    device = bank.device
    assignments = np.zeros((n, w), dtype="<i2")
    i = 0
    for k, line in enumerate(items):
        size = len(line[0])
        assignments[k, :size] = group.owners[i : i + size]
        i += size
    if i != len(group.owners):
        raise ValueError("Missing document positions")
    steps = torch.tensor([v[-2] for v in items], device=device)
    counts = torch.tensor([v[-1] for v in items], device=device)
    raw = raw.to(device)
    offsets = cover.correction(raw.sizes, steps, counts, w)
    features = mem.Field(
        torch.from_numpy(group.words[:, : int(group.lengths.max())].astype("i4")).to(device),
        torch.from_numpy(assignments).to(device),
        bank[raw.keys].float(),
        raw.marks.float() / 255,
        raw.sizes,
    )
    return mem.Scan(
        features,
        raw.xy.float() / 127,
        mem.base_weight(raw.sizes, w, offsets),
        torch.zeros(n, dtype=torch.long, device=device),
        1,
    )


class Scanner:
    """Share the original detector and letter recognition, replace the selector."""

    scan = ScanReader.scan
    prepare = ScanReader.prepare

    def __init__(self, language, network, detect, words, keys):
        if network.base is not language.reader:
            raise ValueError("The same four language blocks must serve every camera")
        self.device = language.device
        self.context = SimpleNamespace(eye=language.language.writer.writer.camera, device=self.device)
        self.hashes = tuple(language.shapes)
        self.lexicon = language.attention.lexicon
        self.net, self.detector, self.camera = network, detect, words
        self.directions = keys
        if (
            keys.shape != (94, 256)
            or keys.dtype != torch.float32
            or keys.requires_grad
            or keys.device != self.device
            or not torch.isfinite(keys).all()
        ):
            raise ValueError("Missing scan direction or wrong device")
        table = plane.Table()
        self.initial = table.bank(self.context)
        self.atlas = mem.dictionary(table.photos, self.hashes)
        if self.atlas[1] != self.lexicon.gap or (self.atlas[1:96] == 0).any() or self.atlas[96]:
            raise ValueError("The printed atlas does not match the visual lexicon")

    @torch.inference_mode()
    def choose(self, query, sheet, *, erased=False):
        if sheet.failure or query.failure or not len(sheet) or not len(query):
            return _unknown(sheet.failure or "unreadable_query")
        if len(query) > 861:
            return _unknown("question_too_long")
        windows = cover.Windows(len(query), len(sheet))
        if windows.count > MAX_FIELDS:
            return _unknown("page_too_long")
        table = plane.Table()
        q = query.field(table).keys
        where = sheet.field(table)
        if len(table.photos) == plane.MISSING:
            bank, ids = self.initial, self.atlas
        else:
            bank, ids = table.bank(self.context), mem.dictionary(table.photos, self.hashes)
        inputs = combine(ids, self.lexicon, list(plane.fields(q, where, erased=erased)), bank)
        log = self.net(inputs).float().cpu().numpy()
        return dict(status="ok", stop="interval", **cover.select(windows, log))

    @torch.inference_mode()
    def ask(self, question, source, *, erased=False):
        sheet = self.prepare(source)
        result = self.choose(self.prepare(question), sheet, erased=erased)
        if result["status"] == "ok":
            return dict(**result, **sheet.slice(result["start"], result["end"]))
        return {k: v for k, v in result.items() if k != "unknown"}


class Page(Open):
    @torch.inference_mode()
    def ask(self, question):
        if isinstance(self.native, Sheet):
            return self.model.scans.ask(question, self.native)
        language = self.model.lines
        prompt = language.model.prepare(question)
        if len(prompt.working.visual) + len(self) > LIMIT:
            return self.model.beyond(prompt.working.visual, self.native.field)
        return phrases.Page(language, self.camera, self.logit, self.native).ask(prompt)


class Reader(OneField):
    """One working layer, one frozen visual language model and one pen."""

    def __init__(self, lines, scans, layout):
        if (
            not isinstance(scans.net, mem.PageReader)
            or scans.net.base is not lines.reader
            or scans.context.eye is not lines.language.writer.writer.camera
        ):
            raise ValueError("Duplicated reader or optical representation")
        self.scans, self.lines, self.layout = scans, lines, layout
        self.language = lines.language
        self.device = lines.device
        self.inventory()

    @classmethod
    @torch.inference_mode()
    def load(cls, manifest, checksum, *, device="cpu", capture=False):
        path = verified(Path(manifest), checksum)
        doc = json.loads(path.read_bytes())
        if (
            doc["format"] != FORMAT
            or doc["eye"] != CAMERA_SHA
            or doc["printed"] != plane.signature(plane.atlas())
            or set(doc["files"]) != PARTS | ADDITIONS
        ):
            raise ValueError("Incorrect page model or shared alphabet")
        files = {}
        for name, info in doc["files"].items():
            file = Path(info["path"])
            if file.is_absolute():
                raise ValueError("Use relative paths")
            file = verified((path.parent / file).resolve(strict=True), info["sha256"])
            if file.stat().st_size != info["bytes"] or any(file == x[0] for x in files.values()):
                raise ValueError("Incorrect length or duplicated component")
            files[name] = (file, info["sha256"])
        for name, item in doc["alphabet"].items():
            if verified(name, item["sha256"]).stat().st_size != item["bytes"]:
                raise ValueError("Incorrect spelling assets")
        device = torch.device(device)

        def state(name):
            return load_file(files[name][0])

        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            lines = System.assemble(**{k: files[k] for k in PARTS}, device=device, capture=capture)
            # Camera routes operate with inference-mode tensors throughout.
            layout = _state(Layout(), state("layout")).to(device)
            camera = _state(Camera(), state("words")).to(device)
            detect = _state(Detector(), state("detect")).to(device)
            corrections = mem.PageReader(lines.reader, doc["arm"]).to(device).restore(state("changes"))
            keys = state("directions")
            if set(keys) != {"ink"}:
                raise ValueError("Invalid camera projections")
        scans = Scanner(lines, corrections, detect, camera, keys["ink"].to(device))
        net = cls(lines, scans, layout)
        if net.inventory()["parameters"] != doc["parameters"]:
            raise ValueError("A parameter is missing")
        return net

    def inventory(self):
        old = self.lines.inventory()
        modules = {
            "layout": self.layout,
            "detector": self.scans.detector,
            "word_camera": self.scans.camera,
        }
        extra = {k: list(m.parameters()) for k, m in modules.items()}
        extra["changes"] = list(self.scans.net.added().values())
        params = [x for vs in extra.values() for x in vs]
        addresses = {p.data_ptr() for p in self.lines.reader.parameters()}
        if (
            any(m.training for m in (*modules.values(), self.scans.net))
            or any(p.requires_grad or p.device != self.device for p in params)
            or len({p.data_ptr() for p in params} - addresses) != len(params)
        ):
            raise ValueError("Trainable, duplicated or missing weights")
        counts = {k: sum(x.numel() for x in vs) for k, vs in extra.items()}
        n = old["parameters"] + sum(counts.values())
        buffers = (self.scans.directions, self.scans.initial, self.scans.net.omega)
        return dict(
            parameters=n,
            total=n,
            groups={**old["groups"], **counts},
            assignments=old["assignments"],
            auxiliary_bytes=old["auxiliary_bytes"]
            + sum(x.numel() * x.element_size() for x in buffers)
            + self.scans.atlas.nbytes,
            parameter_bytes=old["parameter_bytes"] + sum(x.numel() * x.element_size() for x in params),
            shape_types=old["shape_types"],
            score_entries=old["stored_scores"],
        )

    @torch.inference_mode()
    def open(self, source):
        view = self.route(source)
        if view.camera == "scan":
            full = self.scans.prepare(view.source)
        else:
            full = self.lines.open(view.source).native
        return Page(self, view.camera, view.logit, full)

    @torch.inference_mode()
    def beyond(self, question, scene, *, erased=False):
        """Carry the address of every mark across a long direct stream or print."""
        marks = scene.stream(0, len(scene), proposed=True)
        result = self.scans.choose(Sheet.stream(question), Sheet.stream(marks), erased=erased)
        if result["status"] != "ok":
            return result
        i, j = result["start"], result["end"]
        return _quotation(
            Reply(
                scene.stream(i, j), scene.stream(i, j, proposed=True), i, j, result["probability"], scene
            )
        )

    @torch.inference_mode()
    def read_view(self, question, view, *, erased=False):
        if not isinstance(view, View):
            raise ValueError("Expected calibrated camera choice")
        if view.camera != "lines":
            return super().read_view(question, view, erased=erased)
        try:
            seen = self.lines.observe(question, view.source, controls=False)
        except ValueError as err:
            if str(err) not in FAILED:
                raise
            result = _unknown(str(err))
        else:
            if seen.head is None:
                result = self.beyond(seen.question, seen.field, erased=erased)
            else:
                result = _quotation(seen.answer(self.lines.attention, erase=erased))
        return dict(camera=view.camera, logit=view.logit, **result)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    torch.set_num_threads(1)
    if not __debug__:
        raise RuntimeError("Enable model checks")
    if argv[:1] == ["serve"]:
        from .visual_workspace import Workspace
        from .lightbox import Local

        p = argparse.ArgumentParser(description="Read whole pages at a local address")
        p.add_argument("--port", type=int, default=8187)
        p.add_argument("--manifest", required=True, type=Path)
        p.add_argument("--sha256", required=True)
        p.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
        a = p.parse_args(argv[1:])
        session = Workspace(Reader.load(a.manifest, a.sha256, device=a.device), a.sha256, kind=FORMAT)
        samples = Path(__file__).resolve().parents[1] / "evidence/stream-v1/one-model/examples"
        with Local(session, a.port, examples=samples) as server:
            print(json.dumps(session.info), server.url, flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    parser = field.parser()
    parser.description = __doc__
    for entry in parser._actions:
        if entry.dest == "action":
            entry.choices = ("open", "read", "write")
        elif entry.dest == "sites":
            entry.help = argparse.SUPPRESS
    a = parser.parse_args(argv)
    field.validate(a)
    model = Reader.load(a.manifest, a.sha256, device=a.device)
    out = field.execute(a, model)
    print(
        json.dumps(
            dict(
                result=str(a.output / "result.json"),
                length=out["length"],
                camera=out["camera"],
                answers=[v.get("spelling", {}).get("text") for v in out["answers"]],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
