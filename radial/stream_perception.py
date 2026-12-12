"""Production image-to-stream path with a shared, editable symbol interface."""
from pathlib import Path

from radial.glyph_sheet import SheetReader
from radial.glyph_isolation import CheckedSign
from radial.stream_input import Input,DEFAULT


class Perception(Input):
    """The installed historical model, when present, sees the same original image."""
    @classmethod
    def load(cls,root=DEFAULT,device='cpu',*,private=None):
        root=Path(root)
        reader=SheetReader.load(root,device,private=private)
        if private is not None:
            reader.sign=CheckedSign.load(private,reader.sign)
        return cls(reader).eval()
