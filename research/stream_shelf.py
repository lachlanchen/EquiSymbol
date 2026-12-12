"""Compact a training-only dictionary into fixed pages with source addresses."""
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path
import os
import re
import sqlite3
import time
import zlib

import orjson

from radial.stream_shelf import Shelf,Page,normalized,printed
from radial.stream_codec import StreamCodec
from research.stream_legend import sha,read,write,ASSETS,EVIDENCE,ROOT
from research.stream_library import LIB,REPORT,jsonl

SHELF=ROOT/'shelf'
PUBLIC=EVIDENCE/'shelf'
PLAN=EVIDENCE/'lexicon-plan.md'
PRINT=ROOT/'heritage'
INVENTORY=EVIDENCE/'heritage'/'inventory.json'
EXTENT=544
STAGES=('oracle','bronze','spring_autumn','warring_states','seal','clerical','liushutong')
# A fixed source order independent of query. First records from distinct
# sources precede variants, in the original order within a source.
LABELS={
 'unihan':'Unihan','stage':'Script index','hanziyuan':'Hanziyuan',
 'shuowen':'說文解字','glyph-origin':'Wiktionary glyph origin','make-me-a-hanzi':'Make Me a Hanzi',
 'english-affix':'Wiktionary affix','morpheme':'Morpheme','root-family':'Root family',
 'english-history':'Wiktionary etymology','english-formation':'Wiktionary formation',
 'jin-root-parts':'Jin roots','jin-affix-parts':'Jin affixes','ayto':'Ayto',
 'jin-root':'Jin root dictionary','jin-affix':'Jin affix dictionary','oracle-epub':'甲骨文字典',
 'usage':'Wiktionary','usage-extra':'Lexicon','duan':'說文解字注','lineage':'Stage records',
 'phonetic-series':'Phonetic series','graph-hanziyuan':'Hanziyuan relation',
 'graph-graph':'Word graph','graph-wiktionary':'Wiktionary relation',
}
ORDER={s:i for i,s in enumerate(LABELS)}


def allowed(s):
    return 0<len(s)<=96 and s.isprintable() and bool(normalized(s))


def render_value(codec,value,limit):
    ids=codec.encode(value)
    if len(ids)<=limit:
        return value,False
    text=codec.decode(ids[:limit-3],errors='ignore').rstrip()
    # Prefer keeping all preceding complete sentences on long pages.
    stop=max([text.rfind(c) for c in ('。','！','？','. ','! ','? ')])
    if stop>len(text)*.52:
        text=text[:stop+1].rstrip()
    return text+'…',True


def cleaned(name,v):
    if name=='original meaning':
        v=re.sub(r'^\s*/?Meaning\b\s*','',v,flags=re.I)
    if not v or not v.isprintable() or v.lower().strip(" .?") in {
        'not exist','not exists','no meaning','not applicable','unknown','null','none',''}:
        return ''
    return v


def assemble(rows,codec,pictures):
    # Lowercase and compatibility variants retain their original spellings.
    head=rows[0]['head']
    family=rows[0]['group']
    assert all(item['group']==family and normalized(item['head'])==normalized(head) for item in rows)
    sections=[]
    n=len(codec.encode(head))
    counts=Counter()
    ranked=[]
    for item in rows:
        s=item['source']
        ranked.append((counts[s],ORDER[s],item))
        counts[s]+=1
    visible=set()
    ranked.sort(key=lambda entry:entry[:2])
    for variant,_,item in ranked:
        s=item['source']
        if variant>=4 or n+8>=EXTENT or len(sections)>=12:
            continue
        title=LABELS[s]
        if item['head']!=head:
            title+=' · '+item['head']
        info=dict(title=title,source=s,id=item['id'],head=item['head'],
                  location=item['loc'],facts={},abridged=[])
        used=len(codec.encode('\n['+str(len(sections)+1)+'] '+title))
        # Never trim a field to the available space at the end. Keep shorter
        # fields from the same page, even if a longer paragraph did not fit.
        for attr,v in item['fields'].items():
            value=cleaned(attr,v)
            if not value or (attr,value) in visible:
                continue
            short,abridged=render_value(codec,value,180 if attr!='paragraph' else 220)
            cost=len(codec.encode('\n'+attr+' '+short))
            if n+used+cost>EXTENT or (info['facts'] and used+cost>244):
                continue
            info['facts'][attr]=short
            if abridged:
                info['abridged'].append(attr)
            visible.add((attr,value))
            used+=cost
        if info['facts']:
            n+=used
            sections.append(info)
    if not sections:
        return None
    size=len(codec.encode(printed(head,sections)))
    if size>EXTENT+16:
        raise ValueError('Page budget exceeded')
    return Page(head,tuple(sections),tuple(pictures),family),size


def art(part):
    if part!='fit':
        return {}
    meta=read(INVENTORY)['files']
    for name in ('fit.bits','fit.jsonl'):
        assert sha(PRINT/name)==meta[name]
    byhead=defaultdict(dict)
    with (PRINT/'fit.jsonl').open('rb') as fp,(PRINT/'fit.bits').open('rb') as tiles:
        for r in map(orjson.loads,fp):
            stage=r['stage']
            if stage<0:
                continue
            idx=byhead[normalized(r['c'])]
            if stage in idx:
                continue
            tiles.seek(r['offset'])
            import hashlib
            assert hashlib.sha256(tiles.read(r['size'])).hexdigest()==r['sha']
            idx[stage]=dict(c=r['c'],stage=STAGES[stage],source=r['source'],link=r['link'],
                            offset=r['offset'],size=r['size'],sha=r['sha'])
    return {k:tuple(g[i] for i in sorted(g)) for k,g in byhead.items()}


def bindings(part):
    base=LIB/(part+'.jsonl.gz')
    inv=read(REPORT)
    assert sha(base)==inv['ledger'][base.name] and inv['head_intersection']==0
    files=[PLAN,REPORT,'radial/stream_shelf.py','radial/stream_codec.py',
              'research/stream_shelf.py',ASSETS/'bytes.json']
    if part=='fit':
        files.append(INVENTORY)
    return {str(k):sha(k) for k in files},base


def scan(db):
    with sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as con:
        for head,blob in con.execute('select name,payload from pages order by name'):
            yield head,Page.from_bytes(blob)


def reader(part='fit',pictures=True):
    info=read(PUBLIC/(part+'.json'))
    assert info['partition']==part
    opts={}
    if part=='fit' and pictures:
        opts=dict(tiles=PRINT/'fit.bits',tile_hash=info['tiles'])
    return Shelf(SHELF/(part+'.db'),sha256=info['index'],**opts)


def prepare(part):
    if part not in ('fit','dev','test'):
        raise ValueError(part)
    t=time.monotonic()
    out=PUBLIC/(part+'.json')
    if out.exists():
        raise FileExistsError(out)
    pins,file=bindings(part)
    codec=StreamCodec.load(ASSETS/'bytes.json')
    images=art(part)
    SHELF.mkdir(exist_ok=True)
    path=SHELF/(part+'.db')
    stage=path.with_suffix('.stage')
    db=path.with_suffix('.partial')
    if stage.exists() or db.exists():
        raise FileExistsError('Unfinished files')
    store=sqlite3.connect(stage)
    ledger=sqlite3.connect(db)
    for conn in (store,ledger):
        conn.execute('pragma journal_mode=off')
        conn.execute('pragma synchronous=off')
        conn.execute('pragma cache_size=-110000')
    store.execute('create table items (name text, entry blob)')
    ledger.execute('create table pages (name text primary key, payload blob) without rowid')
    diag=Counter()
    sources=Counter()
    artwork=Counter()
    for r in jsonl(file):
        diag['total']+=1
        head=r['head']
        if not head:
            diag['unheaded']+=1
        elif not allowed(head):
            diag['invalid_title']+=1
        else:
            assert r['source'] in LABELS
            store.execute('insert into items values (?,?)',(normalized(head),orjson.dumps(r)))
            diag['indexed']+=1
    store.commit()
    store.execute('create index titles on items (name)')
    print('sorted',dict(diag),round(time.monotonic()-t,2))
    sel=store.execute('select name,entry from items order by name,rowid')
    for name,group in groupby(sel,key=lambda p:p[0]):
        rows=[orjson.loads(p[1]) for p in group]
        article=assemble(rows,codec,images.get(name,()))
        if article is None:
            diag['missing_values']+=1
            continue
        page,size=article
        payload=zlib.compress(orjson.dumps(page),level=3)
        ledger.execute('insert into pages values (?,?)',(name,payload))
        diag.update(dict(pages=1,tokens=size,sections=len(page.sections),
                  pictured_heads=int(bool(page.pictures)),pictures=len(page.pictures)))
        for s in page.sections:
            sources[s['source']]+=1
            diag['facts']+=len(s['facts'])
            diag['truncated']+=len(s['abridged'])
        artwork.update(p['source'] for p in page.pictures)
        if diag['pages']%50000==0:
            print('pages',diag['pages'],diag['tokens'],round(time.monotonic()-t,2))
    assert diag['total']==read(REPORT)['documents'][part]
    ledger.commit()
    assert ledger.execute('pragma integrity_check').fetchone()==('ok',)
    ledger.close()
    store.close()
    os.replace(db,path)
    stage.unlink()
    h=sha(path)
    assert pins==bindings(part)[0]
    write(out,dict(inputs=pins,partition=part,original=sha(file),index=h,bytes=path.stat().st_size,
          tiles=sha(PRINT/'fit.bits') if part=='fit' else None,counts=diag,source_sections=sources,
          images=artwork,seconds=time.monotonic()-t))
    print('store',part,h,sha(out),diag,round(time.monotonic()-t,2))


if __name__=='__main__':
    # Held evaluation pages need a separate registration and owner.
    prepare('fit')
