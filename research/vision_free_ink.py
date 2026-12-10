"""Can the independently generated pixels identify the token that the decoder selected?"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from research.chat_assets import checksum
from research.vision_data import atom

ROOT=Path("evidence/multimodal")


def scores(tiles,frames,ids):
    # Each dot product of 512 uint8 coordinates is an exact integer in float64.
    predicted=np.ascontiguousarray(frames.reshape(len(ids),512),dtype=np.float64)
    truth=tiles[ids].reshape(len(ids),-1).astype(np.float64)
    expected=np.square(predicted-truth).sum(axis=1)
    least=np.full(len(ids),np.inf)
    first=np.full(len(ids),-1)
    equal=np.zeros(len(ids),dtype=np.int64)
    pred_norm=np.square(predicted).sum(1)
    for offset in range(0,len(tiles),4096):
        batch=tiles[offset:offset+4096].reshape(-1,512)
        visible=np.flatnonzero(batch.any(axis=1))
        if not len(visible):
            continue
        v=batch[visible].astype(np.float64)
        distances=np.square(v).sum(1)[:,None]+pred_norm[None,:]-2*(v@predicted.T)
        if distances.min()<0 or not np.equal(distances,distances.round()).all():
            raise ArithmeticError("Squared pixel distances failed integer parity")
        minimum=distances.min(0)
        improved=minimum<least
        equal[improved]=0
        equal+=(minimum<=least)*(distances==minimum).sum(0)
        first[improved]=offset+visible[distances.argmin(0)[improved]]
        least=np.minimum(least,minimum)
    valid=np.any(truth,axis=1)
    return [dict(target=int(idx),visible=bool(v),best_id=int(best),closest_ids=int(count),
                 target_distance=int(d),min_distance=int(m),target_among_closest=bool(v and d==m))
            for idx,v,best,count,d,m in zip(ids,valid,first,equal,expected,least)]


def run():
    key=json.loads((ROOT/"data.json").read_text())["train"]["sha256"]
    directory=ROOT/"rounds"/key
    atlas=Path("models/vision-chat/alphabet.npz")
    if checksum(atlas)!=json.loads(atlas.with_suffix(".json").read_text())["atlas"]:
        raise ValueError("Physical atlas changed")
    with np.load(atlas,allow_pickle=False) as bundle:
        tiles=bundle["tiles"]
    report={}
    for version in ("before","after"):
        source=directory/("printed-"+version+".json")
        chosen=json.loads(source.read_text())["rows"][:2]
        arrays=[];ids=[];groups=[]
        for row in chosen:
            path=directory/"specimens"/row["predicted_ink"]
            if checksum(path)!=row["predicted_ink_sha"]:
                raise ValueError("Emitted ink changed")
            with Image.open(path) as im:
                raster=255-np.array(im.convert("L"))
            seq=row["output"]["ids"]
            width=min(24,len(seq))
            for i,idx in enumerate(seq):
                y,x=16*(i//width),32*(i%width)
                arrays.append(raster[y:y+16,x:x+32])
                ids.append(idx);groups.append(row["group"])
        rows=scores(tiles,np.stack(arrays),ids)
        for r,g in zip(rows,groups):
            r["source"]=g
        report[version]=dict(source_sha=checksum(source),cases=len(chosen),
            visible=sum(r["visible"] for r in rows),hits=sum(r["target_among_closest"] for r in rows),rows=rows)
    atom(ROOT/"free-ink.json",dict(atlas=checksum(atlas),metric="minimum sum squared grayscale distance among all nonempty native atlas rows; all ties credited",**report))


if __name__=="__main__":
    run()
