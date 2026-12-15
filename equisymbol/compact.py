"""Storage-oriented variations of the optional alphabet reader."""

from .alphabet import encoder
from radial.ilm.scaled_alphabet import ScaledAlphabet


def alphabet(reference, *variants, checkpoint=None, device="cpu", precision="scaled", batch=256):
    """Use the normal camera tapes with a lower-storage index.

    'scaled' stores a signed byte per coordinate and one float32 scale per
    impression. 'float16' halves the vector bytes. Both are lossy, including
    when the winning address is unchanged. Keep the original ink. Calibrate
    confidence thresholds separately for the actual application.
    """
    return ScaledAlphabet(
        encoder(checkpoint, device=device), reference, *variants, precision=precision, batch=batch
    )
