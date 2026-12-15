"""An optional reader trained on questions about unfamiliar substituted pictures.

The workbench returns ordered source pixels before exposing optional spellings.
This checkpoint has no prediction head. No text projection or OCR is required.
"""

from radial.ilm.workbench import ILM
from radial.ilm.weights import load_reader
from radial.stream_glance_cpu import ROOT

FILE = ROOT / "models/glyph-stream/swaps/worst.safetensors"
SHA256 = "e4d5bba7cd4348817cac06a67db9d5203e3784358db8396bdb1f2c1e0cc88c29"


def exchange(*, layer=None, pen=None, predictor=None, press="trained", device="cpu"):
    """Restore the 381,666-parameter exchange reader on CPU.

    Changing device only affects a separately requested writer. The predictor
    must be supplied explicitly for masked inspection with this reader.
    """
    return ILM(
        reader=load_reader(FILE, SHA256),
        edition=SHA256,
        layer=layer,
        pen=pen,
        predictor=predictor,
        press=press,
        device=device,
    )
