"""Compare the WebAssembly release with the full Python model on actual text and pictured requests."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image
import torch

from radial.native_chat import restore
from radial.native_decode import generate_cached
from radial.native_glyph import ASSETS, image_tensor, prompt_ids
from research.native_glyph_data import OCR_PROMPT, PUBLIC, read, sha, put


def compare(checkpoint, destination):
    torch.set_num_threads(1)
    model,tok,state=restore(checkpoint)
    rows=[]
    def add(name, turns, path=None, limit=48):
        picture=None
        case=dict(name=name,messages=[dict(role=r,content=c) for r,c in turns],limit=limit)
        if path:
            with Image.open(path) as f:
                picture=f.convert("L")
                case.update(gray=base64.b64encode(picture.tobytes()).decode(),w=picture.width,h=picture.height)
        start=time.monotonic()
        reply,ink=generate_cached(model,tok,turns,picture,limit)
        rows.append((case,dict(ids=reply["ids"],stop=reply["stop"],text=reply["text"],
                        ink=np.asarray(ink),trace=reply["symbols"],prompt=prompt_ids(tok,turns)[-512:],
                        picture=None if picture is None else image_tensor(picture).numpy().tobytes(),
                        seconds=time.monotonic()-start)))
    add("text-en",[("user","How does a seed grow?")])
    add("text-zh",[("user","汉字是怎么演变的？")])
    add("translation",[("user","Translate into English: 明天一起去图书馆。")])
    add("two-turn",[("user","What does water freeze into?"),("assistant","Ice."),("user","请用中文回答。")])
    for key in ("desk-first-development","desk"):
        add(key,[("user",OCR_PROMPT)],PUBLIC/key/"number.png",32)
    strings=["A\t\n C", "今 天， 好。", "It’s 90%! I'm here.","é e\u0301 ١٢٣ 👋🏽", "  a   \r\n",
             "x<|im_end|>y", "A"*60, "你好吗", "▁end,\n\n", "𠮷野家"]
    scratch=Path(".local/native-glyph-v1")
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        p=Path(work)
        put(p/"inputs.json",dict(rows=[r[0] for r in rows],strings=strings))
        subprocess.run(["node","research/replay_native_browser.mjs",str(checkpoint),str(p/"inputs.json"),str(p/"result.json")],check=True)
        js=read(p/"result.json")
    if js["encodings"]!=[tok.encode(s,add_special_tokens=False).ids for s in strings]:
        raise ValueError("Browser tokenizer differs on literal UTF-8 probes")
    compared=[]
    for (case,py),web in zip(rows,js["rows"],strict=True):
        same_fields={k:web[k]==py[k] for k in ("ids","stop","text","prompt")}
        if web["picture"] is not None:
            same_fields["picture"]=base64.b64decode(web["picture"])==py["picture"]
        source_ink=np.concatenate([np.frombuffer(base64.b64decode(t),np.uint8).reshape(8,16) for t in web["tile_rows"]],axis=1) if web["tile_rows"] else np.full((8,1),255,dtype=np.uint8)
        pixels=np.abs(source_ink.astype(int)-py["ink"].astype(int))
        errors=[abs(p["p_group"]*p["p_slot_given_group"]-j) for p,j in zip(py["trace"],web["encoding"],strict=True)]
        if not all(same_fields.values()) or pixels.max()>1 or max(errors,default=0)>.0002:
            raise ValueError((case["name"],same_fields,pixels.max(),max(errors,default=0),py["text"],web["text"]))
        compared.append(dict(case=case["name"],messages=case["messages"],text=web["text"],ids=web["ids"],stop=web["stop"],
            picture_sha256=hashlib.sha256(py["picture"]).hexdigest() if py["picture"] else None,
            fields=same_fields,ink_cells=pixels.size,ink_changed=int((pixels!=0).sum()),max_ink_error=int(pixels.max()),
            max_token_probability_error=max(errors,default=0),python_seconds=py["seconds"],wasm_seconds=web["seconds"]))
    put(destination,dict(step=state["step"],weights=state["weights"],cases=compared,
        utf8_tokenizer_probes=len(strings),kernels=sha(Path("docs/chat/native/kernels.wasm")),
        source_files={p.name:sha(p) for p in Path("docs/chat/native").glob("*.mjs")}))
    print(len(compared),"complete browser generation comparisons verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,default=ASSETS)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    compare(args.checkpoint,args.out)
