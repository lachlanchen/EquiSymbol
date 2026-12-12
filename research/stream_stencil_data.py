"""Frozen observations for supervised small-print calibration. No held labels."""
from collections import Counter
from io import BytesIO
import hashlib
from pathlib import Path
import random
import time
import unicodedata

import cv2
import numpy as np
from PIL import Image
import torch

from radial.glyph_detail import DetailCamera, extent, suppress
from radial.glyph_light import level
from radial.glyph_pixels import Region, ink_field, stripe, whole_line
from radial.glyph_stencil import WIDTH, REJECT, frozen_features, minimum_frames, printable
from research.stream_form_detail import SPLIT, RESULT, split
from research.stream_form_words import input_data, target_rect, word_image
from research.stream_forms import PUBLIC, STASH, SHA, ZIP
from research.stream_legend import ASSETS, EVIDENCE, read, sha, write
from research.stream_reprint import DIR as TYPE

DIR = STASH / 'stencil'
PLAN = EVIDENCE / 'readout-plan.md'
DATA = PUBLIC / 'features.json'
MAX = 48
SEED = 140591


def group(annotations):
    """Split runs at explicit field ends, wraps and large horizontal gaps."""
    for block in annotations:
        run = []
        size = 0
        for x in block['words']:
            label = ' '.join(unicodedata.normalize('NFKC', x['text']).split())
            l, t, r, b = map(int, x['box'])
            if l >= r or t >= b or not label:
                continue
            if run:
                _, (u, v, w, h) = run[-1]
                overlap = min(h,b) - max(t,v)
                together = (l > u and -.3*(b-t) <= l-w <= 1.65*max(h-v,b-t)
                            and overlap >= .5 * min(h-v,b-t) and size+len(label)+1 <= MAX)
                if not together:
                    yield run
                    run, size = [], 0
            run.append((label,(l,t,r,b)))
            size += len(label) + bool(size)
        if run:
            yield run


def clips(runs):
    for run in runs:
        for label, box in run:
            yield 'word', label, box
        if len(run) > 1:
            l,t,r,b = zip(*(x[1] for x in run))
            yield 'line',' '.join(x[0] for x in run),(min(l),min(t),max(r),max(b))


def forms(rng, counter):
    for name, digest, pic, fields in input_data('fit'):
        counter['fit_pages'] += 1
        with Image.open(BytesIO(pic)) as image:
            field = ink_field(image)
        field = level(field)
        d = extent(field)
        if d is not None:
            field = suppress(field,d)
        for n,(kind, text, box) in enumerate(clips(group(fields))):
            crop = word_image(field, box)
            if (not 1 <= len(text) <= MAX or crop is None or min(crop.shape)<2
                    or crop.shape[1] > 90*crop.shape[0]):
                counter['bad_crop'] += 1
                continue
            for version in (0,1):
                rect = target_rect(crop)
                if version == 1:
                    # A second view, similar to crops recovered from the band map.
                    if kind == 'word' and rng.random() < .58:
                        rect = whole_line(crop)
                    else:
                        l,t,r,b = box
                        h = b-t
                        ds = [round(h*rng.uniform(-.03,.19)) for _ in range(4)]
                        other = field[max(0,t-ds[1]):max(0,b+ds[3]),max(0,l-ds[0]):max(0,r+ds[2])]
                        if min(other.shape)>1:
                            rect = Region(other,0,0,other.shape[1],other.shape[0])
                if rect.ink.shape[1] > 70 * rect.ink.shape[0]:
                    counter['bad_aspect'] += 1
                    continue
                ratio = rng.uniform(.94,1.28) if version else 1.
                yield kind, (digest,n,version), text, stripe(rect,ratio)
    assert counter['fit_pages'] == 119


def printed(rng, counter, alphabet):
    """Draw lines only from the existing typesetting training set."""
    spec = read(EVIDENCE/'type-data.json')
    labels = np.load(TYPE / 'labels.npy')
    pix = np.memmap(TYPE/'pixels.bin',mode='r',dtype=np.uint8,shape=(spec['n'],*spec['shape']))
    slots = list(range(len(labels)))
    rng.shuffle(slots)
    left = Counter(print_latin=15400, print_other=6750)
    for i in slots:
        w,n = map(int, labels[i,:2])
        text = ''.join(alphabet[c] for c in labels[i,2:2+n])
        kind = 'print_other' if REJECT in printable(text) else 'print_latin'
        if left[kind] <= 0:
            if left.total() == 0:
                break
            continue
        left[kind] -= 1
        h = rng.randrange(10,24)
        width = max(6, round(w*h/32*rng.uniform(.86,1.13)))
        stripe0 = cv2.resize(pix[i,:,:w],(width,h),interpolation=cv2.INTER_AREA)
        if rng.random() < .72:
            threshold = rng.randrange(60,158)
            scale = rng.uniform(1.5,9.)
            stripe0 = np.clip((stripe0.astype('float32')-threshold)*scale+127,0,255)
        out = cv2.resize(stripe0,(max(8,round(width*32/h)),32),interpolation=cv2.INTER_LINEAR)
        yield kind, ('type',i), text, out.astype('float32')/255.
    counter['shortfall'] = left.total()


def bindings():
    assert read(SPLIT) == split() and sha(ZIP)==SHA
    assert RESULT.is_file()
    for name, digest in read(EVIDENCE/'type-data.json')['files'].items():
        assert sha(TYPE/name)==digest
    files = [Path(__file__),PLAN,SPLIT,RESULT,EVIDENCE/'type-data.json',
             ASSETS/'vision.json',ASSETS/'line.safetensors',ASSETS/'alphabet.json',
             'radial/glyph_stencil.py','radial/glyph_line.py','radial/glyph_pixels.py',
             'radial/glyph_form.py','radial/glyph_light.py',
             'research/stream_form_words.py','research/stream_form_detail.py']
    return {str(p):sha(p) for p in files}


def chunks(sources, counter):
    rows = []
    for kind, addr, text, image in sources:
        labels = printable(text)
        n = (image.shape[1]+3)//4
        if n > 272 or minimum_frames(labels) > n:
            counter['infeasible'] += 1
            continue
        rows.append((n, kind, addr, labels, image))
        if len(rows) == 1550:
            yield from batches(rows)
            rows = []
    if rows:
        yield from batches(rows)


def batches(rows):
    rows.sort(key=lambda a:a[0])
    pos = 0
    while pos < len(rows):
        n = min(48,len(rows)-pos)
        while n>1 and n*rows[pos+n-1][0]>1700:
            n -= 1
        yield rows[pos:pos+n]
        pos += n


@torch.inference_mode()
def store(camera, sources, counter, stats, source_hash, start):
    targets = []
    total = 0
    with (DIR/'trunk.fp16').open('wb') as out:
        for batch in chunks(sources,counter):
            raw = np.zeros((len(batch),1,32,4*batch[-1][0]), dtype='float32')
            for i, (_,_,_,_,image) in enumerate(batch):
                raw[i,0,:,:image.shape[1]] = image
            data = frozen_features(camera.reader.line,torch.from_numpy(raw)).half().numpy()
            assert np.isfinite(data).all()
            for h,(n,kind,addr,ids,_) in zip(data,batch,strict=True):
                out.write(h[:n].tobytes())
                targets.append([total,n,len(ids)]+ids+[0]*(MAX-len(ids)))
                total += n
                source_hash.update((repr(addr)+'\n').encode())
                stats.setdefault(kind,Counter()).update(rows=1,frames=n,length=len(ids),
                                                        outside=int(REJECT in ids))
            if len(targets)//5000 != (len(targets)-len(batch))//5000:
                print('features',len(targets),total, round(time.monotonic()-start,2),flush=True)
    assert total*WIDTH*2==(DIR/'trunk.fp16').stat().st_size
    np.save(DIR/'targets.npy',np.array(targets,dtype=np.int32))


def main():
    if DATA.exists():
        raise FileExistsError(DATA)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start = time.monotonic()
    refs = bindings()
    camera = DetailCamera.load()
    counter = Counter()
    stats = {}
    rng = random.Random(SEED)
    source_hash = hashlib.sha256()
    DIR.mkdir(parents=True,exist_ok=True)
    def sequence():
        yield from forms(rng,counter)
        yield from printed(rng,counter,camera.reader.alphabet)
    store(camera,sequence(),counter,stats,source_hash,start)
    assert counter['fit_pages'] == 119 and refs == bindings()
    names = ('trunk.fp16','targets.npy')
    write(DATA, dict(inputs=refs,archive=SHA,addresses=source_hash.hexdigest(),stats=stats,counts=counter,
               files={p:sha(DIR/p) for p in names},bytes={p:(DIR/p).stat().st_size for p in names},
               seconds=time.monotonic()-start))
    print('done',sha(DATA),stats,counter)


if __name__=='__main__':
    main()
