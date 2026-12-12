"""A loopback-only, stateless browser interface to the local model."""
from __future__ import annotations

import argparse
import base64
import binascii
from dataclasses import asdict
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

import cv2
import orjson
from PIL import UnidentifiedImageError
import torch

from radial.stream_codec import LIMIT, END, READ
from radial.stream_dialogue import Turn
from radial.stream_symbols import packet
from radial.stream_release import BUNDLE, HERE, data
from radial.stream_engine import load,bounded_prefix


SITE=Path(__file__).parent/'studio'
FILES={'/':('text/html; charset=utf-8',SITE/'index.html'),
       '/studio.css':('text/css; charset=utf-8',SITE/'studio.css'),
       '/pixels.js':('text/javascript; charset=utf-8',SITE/'pixels.js'),
       '/studio.js':('text/javascript; charset=utf-8',SITE/'studio.js'),
       '/mark.svg':('image/svg+xml',SITE/'mark.svg'),
       **{f'/prefix/{i}':('image/png',BUNDLE/f'preview/prefix-{i}.png') for i in range(1,5)}}
MAX_BODY=20*1024*1024
MAX_GLYPHS=131072


def unpack_value(x):
    if not isinstance(x,dict):
        raise ValueError('Missing input')
    if set(x)=={'text'}:
        v=x['text']
        if not isinstance(v,str) or len(v)>MAX_GLYPHS:
            raise ValueError('Invalid text length')
        return v
    if set(x)=={'image'}:
        s=x['image']
        if not isinstance(s,str):
            raise ValueError('Invalid image bytes')
        try:
            return base64.b64decode(s,validate=True)
        except binascii.Error as exc:
            raise ValueError('Malformed image') from exc
    if set(x)=={'stream'} and isinstance(x['stream'],dict):
        obj=x['stream']
        if 'format' in obj:
            return obj
        if set(obj)-{'ids','codepoints','alphabet'}:
            raise ValueError('Use a single symbol sequence')
        for k in ('ids','codepoints'):
            if k in obj and (not isinstance(obj[k],list) or len(obj[k])>4*MAX_GLYPHS):
                raise ValueError('Invalid stream size')
        return obj
    raise ValueError('Use one text, image or stream')


def training_status():
    """Only publish aggregate readings from files written atomically by the trainer."""
    base=HERE/'.local/stream-v1/corpus-training'
    try:
        plan=data(BUNDLE/'pretrain/mixture.json')
        progress=data(base/'progress.json')
        path=base/'curve.json'
        latest=data(path)[-1]
        evaluation=[dict(step=r['step'],loss=r['loss']) for r in progress['evaluations']]
    except (OSError,KeyError,IndexError,ValueError):
        return None
    step=latest['step']
    return dict(step=step,total=plan['updates'],tokens=step*plan['batch']*plan['length'],
                target=plan['training_targets'],rate=latest['rate'],
                elapsed=latest['elapsed'],updated=int(path.stat().st_mtime),
                distinct=plan['distinct_stream_tokens'],documents=plan['documents'],
                sources=plan['sources'],evaluation=evaluation,
                devices=len(progress['sessions'][-1]['devices']),
                complete=(BUNDLE/'pretrain/result.json').exists())


def pack_page(shelf,page):
    if page is None:
        return None
    images=[]
    if shelf.tiles is not None:
        for item in page.pictures:
            b=shelf.picture(item)
            images.append(dict(stage=item['stage'],source=item['source'],
                sha=item['sha'],link=item.get('link',[]),png=base64.b64encode(b).decode('ascii')))
    return dict(head=page.head,text=page.text(),sections=page.sections,images=images,
                citations=page.citations())


def sheet_data(sheet):
    return dict(**sheet.payload(),png=base64.b64encode(sheet.png).decode('ascii'))


def history_from(raw):
    if not isinstance(raw,list) or len(raw)>32:
        raise ValueError('Invalid dialogue history')
    result=[]
    size=0
    for item in raw:
        if (not isinstance(item,dict) or set(item)!={'role','text'} or
                item['role'] not in ('user','image','history','assistant')):
            raise ValueError('Invalid previous message')
        text=unpack_value({'text':item['text']})
        size+=len(text)
        if size>MAX_GLYPHS:
            raise ValueError('Conversation too long')
        result.append(Turn(item['role'],text))
    return result


class Studio:
    def __init__(self,model,card):
        self.model=model
        self.card=card
        self.signature=hashlib.sha256(orjson.dumps(card,option=orjson.OPT_SORT_KEYS)).hexdigest()
        self.busy=threading.BoundedSemaphore(1)

    def status(self):
        c=self.card
        spec=c['language']
        return dict(bundle=self.signature,tiles=getattr(self.model,'tiles',None) is not None,
                    locator=getattr(self.model,'locator',None) is not None,
                    fingerprint=c['bindings'][spec['file']],mode=c['mode'],level=c['level'],
                    camera=c['camera'],step=c['weights_step'],parameters=c['parameters'],
                    language=sum(p.numel() for p in self.model.language.parameters()),
                    address=self.model.address is not None,script=self.model.codec.sha,
                    window=spec['config']['context'],library=c.get('library',{}).get('counts',{}),
                    training=training_status())

    def lookup(self,obj):
        if self.model.shelf is None:
            raise ValueError('No local reference collection')
        head=obj.get('head')
        if not isinstance(head,str) or not head.strip() or len(head)>96:
            raise ValueError('Use a word, character or affix')
        # This is an explicit source viewer. Generated requests use EquiSymbol.respond.
        return pack_page(self.model.shelf,self.model.shelf.lookup(head))

    def inspect(self,obj):
        now=time.monotonic()
        view=self.model.inspect(unpack_value(obj))
        return dict(stream=view.payload(),seconds=time.monotonic()-now)

    def encode(self,obj):
        return packet(self.model.inspect(unpack_value(obj)))

    def sheet(self,obj):
        """Paginate by Unicode scalars so a multibyte symbol cannot be split."""
        if getattr(self.model,'tiles',None) is None:
            raise ValueError('This checkpoint has no glyph palette')
        page=obj.get('page',0)
        view=self.model.inspect(unpack_value(obj['value']))
        k=32*16
        pages=max(1,(len(view.text)+k-1)//k)
        if type(page)!=int or not 0<=page<pages:
            raise ValueError('Invalid glyph page')
        part=view.text[page*k:page*k+k]
        sheet=self.model.visualize(part,columns=32)
        return dict(sheet=sheet_data(sheet),page=page,pages=pages,
                    total=len(view.text),start=page*k,bundle=self.signature)

    def run(self,obj,send):
        now=time.monotonic()
        model=self.model
        if obj.get('bundle',self.signature)!=self.signature:
            raise ValueError('The model changed. Reload the studio.')
        value=unpack_value(obj['input'])
        obs=model.inspect(value)
        if not obs.text.strip():
            raise ValueError('No unambiguous text was found')
        cap=obj.get('limit',64)
        temp=obj.get('temperature',0.)
        seed=obj.get('seed',0)
        if type(cap)!=int or not 1<=cap<=384 or type(temp) not in (float,int) or not 0<=temp<=1.5:
            raise ValueError('Invalid sample length or temperature')
        if type(seed)!=int or not 0<=seed<2**31:
            raise ValueError('Invalid random seed')
        read=False
        ids=[]
        def on_token(step):
            nonlocal read
            if step.token==READ:
                read=True
                send(dict(event='reading'))
            elif step.token==END:
                read=False
            elif step.token<LIMIT and not read:
                ids.append(step.token)
                send(dict(event='symbol',text=model.codec.decode(ids,errors='replace')))
        wire=obj.get('wire',True)
        if not isinstance(wire,bool):
            raise ValueError('Invalid UTF-8 guard')
        args=dict(limit=cap,temperature=temp,seed=seed,wire=wire,notify=on_token)
        mode=obj.get('mode',self.card['mode'])
        if mode=='continuation':
            given=bounded_prefix(model,obs,cap)
            result=model.continue_text(given,**args)
        elif mode=='dialogue' and self.card['mode']=='dialogue':
            history=history_from(obj.get('history',[]))
            question=obj.get('question')
            if question is not None:
                question=unpack_value({'text':question})
            result=model(obs,question=question,history=history,can_read=True,**args)
        else:
            raise ValueError('The loaded checkpoint only supports document continuation')
        ref=None
        if result.lookup:
            visit=result.lookup
            ref=dict(head=visit.head,field=visit.field,found=visit.found,
                     page=pack_page(model.shelf,visit.page),request=asdict(visit.request))
        excerpt=getattr(result,'excerpt',None)
        sheet=getattr(result,'sheet',None)
        seen=excerpt.tokens if excerpt else len(result.observation.ids)
        selection=asdict(excerpt) if excerpt else None
        if not selection and seen<len(obs.ids):
            selection=dict(start=len(obs.text)-len(result.observation.text),stop=len(obs.text),
                           text=result.observation.text,method='recent',tokens=seen)
        send(dict(event='reply',emission=asdict(result.reply),stream=result.output.payload(),
                  seen=seen,received=len(obs.ids),reference=ref,excerpt=selection,
                  sheet=sheet_data(sheet) if sheet is not None else None,wire=wire,
                  prefix=result.prefix,available=result.available,bundle=self.signature,
                  dropped=getattr(result,'dropped_turns',0),
                  seconds=time.monotonic()-now,model=self.status()['fingerprint']))


def dump(value):
    return orjson.dumps(value,option=orjson.OPT_SERIALIZE_NUMPY)


class StudioHandler(BaseHTTPRequestHandler):
    server_version='EquiSymbol'
    sys_version=''

    def log_message(self,*_):
        pass

    def allowed(self):
        host=self.headers.get('Host','')
        port=self.server.server_port
        return (host in (f'127.0.0.1:{port}',f'localhost:{port}')
                and self.headers.get('Origin') in (None,'http://'+host)
                and self.headers.get('Sec-Fetch-Site','none') in ('none','same-origin'))

    def headers_for(self,mime,status=200,size=None):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Connection','close')
        if size is not None:
            self.send_header('Content-Length',str(size))
        self.end_headers()

    def response(self,value,status=200):
        payload=dump(value)
        self.headers_for('application/json; charset=utf-8',status,len(payload))
        self.wfile.write(payload)

    def event(self,value):
        self.wfile.write(dump(value)+b'\n')
        self.wfile.flush()

    def do_GET(self):
        path=urlsplit(self.path).path
        if not self.allowed():
            return self.response({'error':'Loopback only'},403)
        if path=='/api/model':
            return self.response(self.server.app.status())
        if path not in FILES:
            return self.response({'error':'No such document'},404)
        mime,file=FILES[path]
        if not file.is_file():
            return self.response({'error':'File not installed'},404)
        payload=file.read_bytes()
        self.headers_for(mime,200,len(payload))
        self.wfile.write(payload)

    def do_POST(self):
        if not self.allowed():
            return self.response({'error':'Loopback only'},403)
        if self.headers.get_content_type()!='application/json' or self.headers.get('Transfer-Encoding'):
            return self.response({'error':'Expected JSON'},415)
        try:
            n=int(self.headers.get('Content-Length','0'))
        except ValueError:
            n=0
        if not 1<=n<=MAX_BODY:
            return self.response({'error':'Use a smaller input'},413)
        app=self.server.app
        if not app.busy.acquire(blocking=False):
            return self.response({'error':'The model is busy'},409)
        streaming=False
        try:
            self.connection.settimeout(30)
            obj=orjson.loads(self.rfile.read(n))
            if not isinstance(obj,dict):
                raise TypeError('Invalid request')
            if self.path=='/api/run':
                self.headers_for('application/x-ndjson; charset=utf-8')
                streaming=True
                app.run(obj,self.event)
            elif self.path in ('/api/read','/api/symbols','/api/reference','/api/sheet'):
                method={'/api/read':app.inspect,'/api/symbols':app.encode,
                        '/api/reference':app.lookup,'/api/sheet':app.sheet}[self.path]
                self.response(method(obj))
            else:
                self.response({'error':'Unknown operation'},404)
        except (BrokenPipeError,ConnectionResetError,TimeoutError):
            pass
        except Exception as err:
            detail='The request could not be processed'
            if isinstance(err,(ValueError,UnidentifiedImageError)):
                detail=str(err)[:160]
            if streaming:
                self.event(dict(event='error',error=detail))
            else:
                self.response({'error':detail},400)
        finally:
            app.busy.release()


class LoopbackServer(ThreadingHTTPServer):
    def __init__(self,port,app):
        self.app=app
        super().__init__(('127.0.0.1',port),StudioHandler)


def main():
    p=argparse.ArgumentParser(description='Run the local EquiSymbol studio')
    p.add_argument('--port',type=int,default=8180)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--card',type=Path,default=BUNDLE/'release/model.json')
    p.add_argument('--preview',action='store_true',help='Load the first billion-token checkpoint')
    args=p.parse_args()
    if not 1<=args.threads<=8 or not 1024<=args.port<=65535:
        p.error('Use 1 to 8 threads and a non-privileged port')
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model,card=load(BUNDLE/'preview/model.json' if args.preview else args.card)
    app=Studio(model,card)
    with LoopbackServer(args.port,app) as server:
        print('ready',server.server_address,card['mode'],app.status()['fingerprint'],flush=True)
        try:
            server.serve_forever()
        finally:
            if model.shelf is not None:
                model.shelf.close()


if __name__=='__main__':
    main()
