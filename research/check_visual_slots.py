"""Verify pixel order, visual state and spatial intervention on training glyphs."""
from __future__ import annotations
import hashlib
import time
from pathlib import Path
import resource
import json

import numpy as np
import torch
from radial.stream_folio import Folio,Glyph
from radial.stream_raster import Tiles
from radial.stream_visual_slots import VisualSlots,processor_plane,ROOT
from research.stream_heritage import TARGET,original,roster
from research.stream_tablets import training,dump,SOURCES
from radial.stream_shelf import file_hash

SOURCE_PIN='d7f622a8bdd8d1e6ad6167d200aec53292adcb1f90292f4ff64a09050fa83282'
OUT=Path('evidence/stream-v1/slots/visual.json')


def panels():
    cells=[]
    for _,im,rows in training('fit',SOURCE_PIN):
        for b in rows['boxes']:
            cells.append(Glyph.from_image(im.crop(b['box'])))
            if len(cells)==64:
                break
        if len(cells)==64:
            break
    yield 'tablets',Folio(tuple(cells))
    cells=[]
    with (TARGET/'fit.bits').open('rb') as f:
        for r in roster('fit'):
            cells.append(Glyph.from_image(original(f,r)))
            if len(cells)==64:
                break
    yield 'historical',Folio(tuple(cells))
    text=json.loads(Path('models/glyph-stream/alphabet.json').read_bytes())['alphabet'][:64]
    yield 'typed',Folio.typed(text,Tiles.load())


def fingerprint(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def test(visual,processor,row):
    t0=time.monotonic()
    assert len(row)==64
    anon=row.strip_labels()
    clean=Folio.read(row.framed(8))
    assert anon==clean
    image=row.canvas(8)
    assert clean.canvas(8).tobytes()==image.tobytes()
    queue=[i+(i%4==0) for i in range(64)]
    other=row.take(queue)
    direct=processor([image],do_resize=False,return_tensors='pt')
    unmerged=direct.pixel_values
    grid=direct.image_grid_thw
    x,g=processor_plane([image])
    error=(x-unmerged).abs().max().item()
    print('raw difference',error,flush=True)
    assert error<2e-6 and torch.equal(g,grid)
    y,gy=processor_plane([other.canvas(8)])
    assert torch.equal(gy,g)
    changed=(x!=y).any(1).reshape(64,4)
    for i,(a,b) in enumerate(zip(row.cells,other.cells)):
        z=np.asarray(a.visual())!=np.asarray(b.visual())
        patches=z.reshape(2,16,2,16,3).any((1,3,4)).flatten()
        assert np.array_equal(patches,changed[i].numpy())
    assert all(j%4==0 for j in changed.any(1).nonzero().flatten().tolist())
    start=time.monotonic()
    base,stack=visual.features(unmerged,grid)
    elapsed=time.monotonic()-start
    control,=visual([clean],columns=8)
    treated,=visual([other],columns=8)
    stats=[]
    for ref,first,after in zip((*stack,base),control.stages(),treated.stages(),strict=True):
        assert first.shape==after.shape==(64,2048)
        assert torch.isfinite(first).all() and torch.isfinite(after).all()
        peak=(first-ref).abs().max().item()
        assert peak<.001, peak
        dif=(first-after).double().norm(dim=1)
        edits=torch.arange(64)%4==0
        biggest=dif.argsort(descending=True,stable=True)[:16]
        stats.append(dict(max_error=peak,activation=fingerprint(first),changed=fingerprint(after),
            affected=int((dif>0).sum()),median_edit=dif[edits].median().item(),
            median_else=dif[~edits].median().item(),top=biggest.tolist(),
            found=int(edits[biggest].sum()),shifted=int(edits.roll(1)[biggest].sum())))
    assert len(stats)==4
    return dict(positions=64,shape=list(g[0].tolist()),original=clean.fingerprint,
        changed_inputs=int(changed.any(1).sum()),changed_patches=int(changed.sum()),
        pixel_error=error,stages=stats,first_pass_seconds=elapsed,total_seconds=time.monotonic()-t0)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    start=time.monotonic()
    net=VisualSlots.load()
    from transformers import Qwen2VLImageProcessorFast
    processor=Qwen2VLImageProcessorFast.from_pretrained(ROOT,local_files_only=True)
    receipt=dict(vision_parameters=sum(p.numel() for p in net.parameters()),
                 startup=time.monotonic()-start,bindings={str(k):file_hash(k) for k in
                  (SOURCES,Path(__file__).resolve().relative_to(Path.cwd()),'radial/stream_folio.py',
                   'radial/stream_visual_slots.py','evidence/stream-v1/visual-slot-plan.md',
                   'evidence/multimodal/assets.json',TARGET/'fit.bits',TARGET/'fit.jsonl',
                   'models/glyph-stream/alphabet.json','models/glyph-stream/tiles/manifest.json')},
                 panels={})
    for tag,row in panels():
        item=test(net,processor,row)
        print(tag,[s['found'] for s in item['stages']],flush=True)
        receipt['panels'][tag]=item
    receipt.update(peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   elapsed=time.monotonic()-start)
    dump(OUT,receipt)
    print(file_hash(OUT))


if __name__=='__main__':
    main()
