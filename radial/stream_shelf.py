"""A read-only, exact title index. A generated address is the only request data."""
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import unicodedata
import zlib

from PIL import Image


def normalized(title):
    return unicodedata.normalize('NFKC',' '.join(title.split())).casefold()


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def printed(head,sections):
    lines=[head]
    for i,s in enumerate(sections,1):
        lines.append(f"[{i}] {s['title']}")
        lines.extend(k+' '+v for k,v in s['facts'].items())
    return '\n'.join(lines)


@dataclass(frozen=True)
class Page:
    head:str
    sections:tuple
    pictures:tuple
    group:str

    def text(self):
        return printed(self.head,self.sections)

    def citations(self):
        return [{'index':i,'title':s['title'],'source':s['source'],'head':s['head'],
                 'id':s['id'],'location':s['location'],'abridged':s['abridged']}
                for i,s in enumerate(self.sections,1)]

    @classmethod
    def from_bytes(cls,blob):
        o=json.loads(zlib.decompress(blob))
        return cls(o['head'],tuple(o['sections']),tuple(o['pictures']),o['group'])


class Shelf:
    """Open a local frozen record. No fuzzy correction, synthesis or reranking."""

    def __init__(self,path,*,sha256,tiles=None,tile_hash=None):
        path=Path(path).resolve()
        if not sha256 or file_hash(path)!=sha256:
            raise ValueError('Reference index changed')
        self.tiles=Path(tiles).resolve() if tiles is not None else None
        if self.tiles and (not tile_hash or file_hash(self.tiles)!=tile_hash):
            raise ValueError('Reference image file changed')
        self.identity=sha256
        self.db=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True,check_same_thread=False)
        self.db.execute('pragma query_only=1')
        self.db.execute('pragma trusted_schema=off')

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def lookup(self,head,field='entry'):
        if field!='entry' or not isinstance(head,str) or not 1<=len(head)<=96 or not head.isprintable():
            return None
        key=normalized(head)
        if not key:
            return None
        row=self.db.execute('select payload from pages where name=?',(key,)).fetchone()
        if row is None:
            return None
        page=Page.from_bytes(row[0])
        if normalized(page.head)!=key:
            raise ValueError('Wrong source key')
        return page

    def picture(self,item):
        """Return the lossless original 32/64px ink. White page, black strokes."""
        if not self.tiles:
            raise ValueError('No registered picture archive')
        side={128:32,512:64}.get(item['size'])
        if not side or item['offset']<0:
            raise ValueError('Invalid picture dimensions')
        with self.tiles.open('rb') as f:
            f.seek(item['offset'])
            raw=f.read(item['size'])
        if len(raw)!=item['size'] or hashlib.sha256(raw).hexdigest()!=item['sha']:
            raise ValueError('Invalid source address')
        bitmap=bytes(v^255 for v in raw)
        im=Image.frombytes('1',(side,side),bitmap)
        out=BytesIO()
        im.save(out,format='PNG')
        return out.getvalue()
