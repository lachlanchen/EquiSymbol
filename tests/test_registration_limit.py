from types import SimpleNamespace as NS

from PIL import Image
import pytest

from equisymbol.reading_on.print_grid import silhouette
from radial.stream_folio import png
from research.reading_paper import optical


def test_tall_control_counts_as_real_refusal():
    tall = png(Image.new("L", (7, 8200), 255))
    result = optical.ordinary(NS(locate=silhouette), tall)
    assert result["size"] == (7, 8200)
    assert not result["boxes"]
    assert optical.counts([result])["activated"] == 0
    assert optical.counts([result])["status"] == {"size_refusal": 1}
    with pytest.raises(ValueError):
        optical.measure(NS(locate=silhouette), tall)


def test_other_errors_propagate():
    def fail(_):
        raise ValueError("Unexpected argument")

    with pytest.raises(ValueError, match="Unexpected argument"):
        optical.ordinary(NS(locate=fail), png(Image.new("L", (1, 11), 0)))
