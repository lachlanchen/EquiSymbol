"""Preserve an unavailable local reading without invalidating later inputs."""

from .line_capture import Block
from .local_glance import Camera as Archived


class Camera(Archived):
    @classmethod
    def reuse(cls, source):
        """Reuse the entire fitted pipeline, including the selected decision rule."""
        return cls(source.camera, source.strong, source.glass, source.step, source.mode)

    def read(self, images):
        for image in images:
            try:
                field = self.prepare(image)
                yield field.pack(image, self.camera, field.read(self.step, self.mode))
            except ValueError as error:
                # No complete block is available. Do not salvage a prefix of lines.
                yield Block(None, str(error), ())
