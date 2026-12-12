"""Reconcile a tilted-band proposal with the rest of the image encoder."""
import math

import torch

from radial.glyph_axis import projection,proposal
from radial.glyph_prefix import JointCamera,JointReader


def supported(observation):
    """Avoid replacing several compact drawings with a weak line hypothesis."""
    values=[p for row in observation.rows for _,_,p in row.positions]
    return len(values)>=3 and math.fsum(values)>=.90*len(values)


class SteadyReader(JointReader):
    @torch.inference_mode()
    def from_field(self,pixels):
        if self.training:
            raise RuntimeError('Set the recognizer to eval() first')
        angle=projection(pixels)
        if angle is not None:
            seen=proposal(self,pixels,angle)
            if seen is not None and supported(seen):
                return seen
        return super().from_field(pixels)


class SteadyCamera(JointCamera):
    reader_class=SteadyReader
