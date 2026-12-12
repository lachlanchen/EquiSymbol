import numpy as np

from radial.glyph_form import medium,extent,suppress


def test_local_scale_rotates_without_orientation_hint():
    field=np.zeros((600,490),dtype='f4')
    for y in range(15,550,18):
        field[y:y+8,15:18]=1.
    for view in (field,np.rot90(field)):
        assert medium(view)
        assert extent(view)==8
    assert not medium(field[:11]) and not medium(np.zeros((1800,1300),dtype='u1'))
    assert extent(field[:210]) is None


def test_only_long_ruling():
    image=np.zeros((80,190),np.float32)
    image[9:11,4:182]=1.
    image[4:16,27:29]=1.
    image[49:51,91:99]=1.
    clean=suppress(image,9)
    assert not np.any(clean[9:11,4:26])
    assert np.all(clean[4:16,27:29]==1.)
    assert np.all(clean[49:51,91:99]==1.)
    assert np.array_equal(clean.T,suppress(image.T,9))
