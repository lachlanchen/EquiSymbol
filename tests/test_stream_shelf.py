import hashlib
from io import BytesIO
import sqlite3
import zlib

import orjson
import pytest
from PIL import Image

from radial.stream_shelf import Shelf,normalized,file_hash
from research.stream_shelf import StreamCodec,ASSETS,assemble


def test_different_sources_keep_separate_claims_and_attribution(tmp_path):
    codec=StreamCodec.load(ASSETS/'bytes.json')
    rows=[dict(head='Ｕn-',source='morpheme',id='x',loc=102,group='family',fields={'meaning':'negation'}),
          dict(head='un-',source='english-affix',id='y',loc=502,group='family',
               fields={'meaning':'Reversal. '*120, 'type':'prefix'})]
    page,length=assemble(rows,codec,[])
    assert len(codec.encode(page.text()))==length
    assert page.sections[0]['abridged']==['meaning']
    assert 'negation' in page.text() and page.citations()[0]['id']=='y'
    db=tmp_path/'a b.db'
    with sqlite3.connect(db) as c:
        c.execute('create table pages (name text primary key, payload blob)')
        c.execute('insert into pages values (?,?)',(normalized(page.head),zlib.compress(orjson.dumps(page))))
        c.commit()
    c.close()
    with Shelf(db,sha256=file_hash(db)) as shelf:
        assert shelf.lookup('Un-')==page and shelf.lookup('un') is None
        assert shelf.lookup("x' or 1=1") is None and shelf.lookup('un-','bad') is None
        assert shelf.lookup('un-\x00') is None
        with pytest.raises(sqlite3.OperationalError):
            shelf.db.execute('delete from pages')
    with pytest.raises(ValueError):
        Shelf(db,sha256='')


def test_original_ink_roundtrip_and_rejection(tmp_path):
    tiles=tmp_path/'tiles'
    glyph=b'\x80'+bytes(127)
    tiles.write_bytes(bytes(3)+glyph)
    db=tmp_path/'db'
    db.write_bytes(b'')
    with Shelf(db,sha256=file_hash(db),tiles=tiles,tile_hash=file_hash(tiles)) as shelf:
        rec=dict(size=128,offset=3,sha=hashlib.sha256(glyph).hexdigest())
        im=Image.open(BytesIO(shelf.picture(rec))).convert('L')
        assert im.size==(32,32) and im.tobytes()==b'\x00'+b'\xff'*1023
        with pytest.raises(ValueError):
            shelf.picture(dict(rec,offset=0))
