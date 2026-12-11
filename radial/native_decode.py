"""One visual prefill per request followed by single-token causal attention."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from radial.native_glyph import EOS, image_tensor, prompt_ids


@torch.inference_mode()
def generate_cached(model, tok, messages, picture=None, limit=64):
    if model.training or not 1 <= limit <= 256:
        raise ValueError("Use evaluation mode and a limit between 1 and 256")
    device = model.words.weight.device
    ids = prompt_ids(tok,messages)[-model.cfg.context:]
    visual = None
    if picture is not None:
        im = image_tensor(picture)[None].to(device)
        visual = model.patch(im.float()/255).flatten(2).transpose(1,2) + model.image_pos
    cache=[]
    def hidden(tokens, position):
        prefill = position==0
        x=torch.tensor([tokens],device=device)
        h=model.words(x)+model.pos(torch.arange(position,position+len(tokens),device=device))
        h=h+model.glyph(model.alphabet[x].float()/255)
        if prefill:
            cache.clear()
            if visual is not None:
                h=torch.cat((visual,h),1)
        for i,layer in enumerate(model.layers):
            b,t,d=h.shape
            q,k,v=layer.qkv(layer.ln(h)).reshape(b,t,3,layer.heads,d//layer.heads).permute(2,0,3,1,4).unbind(0)
            if prefill:
                cache.append((k,v))
            else:
                k=torch.cat((cache[i][0],k),2)
                v=torch.cat((cache[i][1],v),2)
                cache[i]=(k,v)
            attn=F.scaled_dot_product_attention(q,k,v,is_causal=prefill)
            h=h+layer.proj(attn.transpose(1,2).reshape(b,t,d))
            h=h+layer.ff(layer.ln2(h))
        return model.norm(h[:,-1])
    h=hidden(ids,0)
    output,tiles,trace=[],[],[]
    for i in range(limit):
        logp=model.distribution(h)[0]
        token=int(logp.argmax())
        if token==EOS:
            break
        group,slot=divmod(token,64)
        group_logp=model.root(h).float().log_softmax(-1)[0,group]
        trace.append(dict(token=token,group=group,slot=slot,p_group=float(group_logp.exp()),
                          p_slot_given_group=float((logp[token]-group_logp).exp())))
        tiles.append((255*model.ink_head(h).sigmoid()).round().to(torch.uint8).cpu().numpy().reshape(8,16))
        output.append(token)
        ids.append(token)
        if i+1<limit:
            if len(ids)>model.cfg.context:
                ids=ids[-model.cfg.context:]
                h=hidden(ids,0)
            else:
                h=hidden([token],len(ids)-1)
    strip=255-np.concatenate(tiles,axis=1) if tiles else np.full((8,1),255,np.uint8)
    return dict(text=tok.decode(output,skip_special_tokens=False),ids=output,
                stop="eos" if token==EOS else "limit",symbols=trace),Image.fromarray(strip)
