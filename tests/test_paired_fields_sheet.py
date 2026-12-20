from io import BytesIO
from PIL import Image
import torch
import pytest

from equisymbol.visual_dialogue import sheet, prompt


def test_display_recovers_spatial_groups_and_checks_every_channel():
    rgb = torch.randint(
        256, (96, 64, 3), generator=torch.Generator().manual_seed(99), dtype=torch.uint8
    )
    patches = rgb.reshape(3, 2, 16, 2, 2, 16, 3).permute(0, 3, 1, 4, 6, 2, 5)
    raw = patches.unsqueeze(-3).repeat(1, 1, 1, 1, 1, 2, 1, 1).reshape(24, 1536)
    v = raw.float().sub_(127.5).div_(127.5)
    grid = prompt.Plane(v, (1, 6, 4))
    assert sheet.picture(grid).tobytes() == rgb.numpy().tobytes()
    v[0, 0] = v[0, 0].neg()
    with pytest.raises(ValueError, match="frames"):
        sheet.picture(grid)
    v[0, 0] = 0.0021
    with pytest.raises(ValueError, match="samples"):
        sheet.picture(grid)


def test_ordinary_sheet_keeps_its_original_pixel_size():
    b = BytesIO()
    im = Image.new("RGB", (610, 790), "yellow")
    im.save(b, format="PNG")
    result = sheet.inline(None, b.getvalue())
    assert result.original().convert("RGB").tobytes() == im.tobytes()
    with pytest.raises(ValueError):
        sheet.inline(None, b.getvalue(), 0)
    with pytest.raises(ValueError):
        sheet.inline(None, b"\x01")
