"""Read directly from a page image, or reuse an unlabelled visual stream."""

from PIL import Image

from radial.ilm.paper import photo
from radial.stream_folio import Folio
from .vision import VisualInput, _framed
from .visual_anchors import QuestionCamera, Scan, Reading
from .answer_prediction import Reader
from .answering import AnswerPipeline


class AnchorInput(VisualInput):
    """Never requires a second optical model for unmarked page images."""

    def __init__(self, camera, *, press="trained"):
        if not isinstance(camera, QuestionCamera):
            raise TypeError("A question camera is required")
        super().__init__(device=camera.device, match=False, reader=camera, press=press)

    def measure(self, raw):
        """Use preserved boundaries before considering a new cut."""
        if isinstance(raw, Image.Image) or (
            isinstance(raw, bytes) and not raw.startswith((b"<", b"eqglyph\x01"))
        ):
            im = photo(raw)
            return Folio.read(im) if _framed(im) else self.eye.locate(im)
        return raw

    def separate(self, raw):
        view = self.measure(raw)
        if isinstance(view, Scan):
            return self.eye.match(view).scene()
        if isinstance(view, Reading):
            return view.scene()
        return view

    def observe(self, source, question=None):
        scan = self.measure(source)
        if not isinstance(scan, Scan):
            raise TypeError("Expected unmarked image or stored scan")
        return self.eye.match(scan, question)


class AnchorReader(AnswerPipeline):
    """Expose both the page the model saw and the original evidence.

    read(question, page) accepts typed text, token pieces, cells, framed strips
    and raw single-column images. For several questions on one image, pass
    scan(page) as the second argument each time. Matching is recomputed for
    each question. Reusing a Scene instead deliberately freezes prior links.
    """

    def __init__(self, reader, camera, *, press="trained", **kwargs):
        if reader.device != camera.device:
            raise ValueError("Camera and reader must use the same device")
        super().__init__(reader, layer=AnchorInput(camera, press=press), device=reader.device, **kwargs)

    @classmethod
    def load(
        cls,
        reader_path,
        camera_path,
        *,
        reader_sha256,
        camera_sha256,
        device="cpu",
        compiled=None,
        **kwargs,
    ):
        reader = Reader.load(
            reader_path, checksum=reader_sha256, arm="predict", device=device, compiled=compiled
        )
        camera = QuestionCamera.load(
            camera_path, checksum=camera_sha256, device=device, compiled=compiled
        )
        return cls(reader, camera, **kwargs)

    def scan(self, source):
        field = self.layer.measure(source)
        if not isinstance(field, Scan):
            raise ValueError("Use an unmarked image to start a new scan")
        return field

    def attach(self, question, field):
        return self.layer.eye.match(field, self.prepare(question).working.visual)

    def read(self, question, source, *, mode="aligned"):
        if mode not in ("aligned", "erased"):
            raise ValueError("Use aligned or erased")
        q = self.prepare(question)
        scene = self.layer.measure(source)
        if isinstance(scene, Scan):
            scene = self.layer.eye.match(scene, q.working.visual if mode == "aligned" else None).scene()
        return super().read(q, scene, mode=mode)
