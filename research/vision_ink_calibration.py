"""Evaluate the analytic correction for weighted ink supervision at actual next-token states."""
import math

import torch
import torch.nn.functional as functional


@torch.inference_mode()
def calibration(chat, rows, load_image):
    total=0
    target_mass=0.
    sums={mode:dict(bce=0.,sse=0.,mass=0.,intersection=0,union=0) for mode in ("raw","corrected")}
    for row in rows:
        if chat.loss(row["prompt"],load_image(row),row["answer"]) is None:
            raise RuntimeError("Incomplete reference trace")
        tok=chat.processor.tokenizer
        ids=(tok.encode(row["answer"],add_special_tokens=False)+[tok.eos_token_id])[:384]
        tiles=chat.tiles[ids].float()/255
        valid=tiles.flatten(1).sum(-1)>0
        y=tiles[valid]
        raw=chat.model.lm_head.last_ink[0,valid].float()
        if raw.shape!=y.shape:
            raise RuntimeError("Unaligned next-token shape")
        total+=y.numel()
        target_mass+=float(y.sum(dtype=torch.float64))
        for mode,offset in (("raw",0.),("corrected",math.log(3))):
            logits=raw-offset
            prob=logits.sigmoid()
            result=sums[mode]
            result["bce"]+=float(functional.binary_cross_entropy_with_logits(logits,y,reduction="none").sum(dtype=torch.float64))
            result["sse"]+=float((prob-y).square().sum(dtype=torch.float64))
            result["mass"]+=float(prob.sum(dtype=torch.float64))
            result["intersection"]+=int(((logits>0)&(y>=.5)).sum())
            result["union"]+=int(((logits>0)|(y>=.5)).sum())
    report={}
    for mode, s in sums.items():
        report[mode]=dict(bits_per_pixel=s["bce"]/total/math.log(2), mean_squared_error=s["sse"]/total,
                          predicted_fractional_ink=s["mass"]/total, iou=s["intersection"]/s["union"],
                          intersection=s["intersection"],union=s["union"])
    return dict(physical_pixels=total,visible_tokens=total//512,target_fractional_ink=target_mass/total,**report)
