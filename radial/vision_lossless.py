"""Exact BF16 weight storage with a per-matrix exponent palette."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def encode(weight):
    if weight.dtype != torch.bfloat16 or weight.device.type != "cpu":
        raise ValueError("Encode a frozen BF16 matrix on CPU")
    bits = weight.detach().contiguous().view(torch.uint16).numpy().reshape(-1)
    exponent = (bits >> 7).astype(np.uint8)
    count = np.bincount(exponent, minlength=256)
    order = np.argsort(-count, kind="stable")[:15]
    table = np.zeros(16,dtype=np.uint8)
    table[:15] = order
    inverse = np.full(256,15,dtype=np.uint8)
    inverse[order] = np.arange(15,dtype=np.uint8)
    code = inverse[exponent]
    exceptions = np.flatnonzero(code==15).astype(np.int32)
    exception_bits = bits[exceptions].view(np.int16)
    # Sign and all seven fraction bits have a fixed address independent of exceptions.
    payload = ((bits & 127) | ((bits >> 8) & 128)).astype(np.uint8)
    if len(code)%2:
        code = np.pad(code,(0,1))
    pairs = code[::2] | (code[1::2]<<4)
    return tuple(torch.from_numpy(t) for t in (payload,pairs,table,exceptions,exception_bits))


def decode_cpu(payload, pairs, table, indices, outside):
    signal = payload.numpy().astype(np.uint16)
    code = np.stack((pairs.numpy()&15,pairs.numpy()>>4),axis=1).reshape(-1)[:len(signal)]
    exponent = table.numpy()[code].astype(np.uint16)
    word = ((signal&128)<<8) | (exponent<<7) | (signal&127)
    word[indices.numpy()] = outside.numpy().view(np.uint16)
    return torch.from_numpy(word).view(torch.bfloat16)


def decode(fields, shape):
    if fields[0].device.type=="cuda":
        from radial.vision_lossless_cuda import restore
        values=restore(*fields)
    else:
        values=decode_cpu(*fields)
    return values.view(shape)


class Rematerialize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias, shape, *fields):
        ctx.shape=shape
        ctx.save_for_backward(*fields)
        return F.linear(x,decode(fields,shape),bias)

    @staticmethod
    def backward(ctx, grad):
        weight=decode(ctx.saved_tensors,ctx.shape)
        return (grad.matmul(weight),None,None,*([None]*len(ctx.saved_tensors)))


class ExactLinear(nn.Module):
    fields=("payload","pairs","table","indices","outside")

    def __init__(self, source):
        super().__init__()
        if source.weight.requires_grad or source.bias is not None and source.bias.requires_grad:
            raise ValueError("The stored matrix must be frozen")
        self.out_features,self.in_features=source.weight.shape
        self.register_buffer("bias",source.bias.detach() if source.bias is not None else None)
        for name,tensor in zip(self.fields,encode(source.weight)):
            self.register_buffer(name,tensor)

    def buffers_for_weight(self):
        return tuple(getattr(self,k) for k in self.fields)

    def forward(self,x):
        return Rematerialize.apply(x,self.bias,(self.out_features,self.in_features),*self.buffers_for_weight())


def pack_text(chat, device, verify=False):
    """Replace the frozen projections in place while retaining every adapter parameter."""
    layers=chat.model.model.language_model.layers
    names=[name for name,m in layers.named_modules() if isinstance(m,nn.Linear) and not m.weight.requires_grad]
    if len(names)!=7*len(layers):
        raise ValueError("Expected the original attention and feedforward matrices in every text block")
    totals=dict(matrices=0,weights=0,exceptions=0,stored_bytes=0,verified_weights=0)
    for name in names:
        path,leaf=name.rsplit(".",1)
        parent=layers.get_submodule(path)
        original=getattr(parent,leaf)
        stored=ExactLinear(original).to(device)
        if verify:
            actual=decode(stored.buffers_for_weight(),original.weight.shape)
            if not torch.equal(actual.view(torch.int16),original.weight.to(device).view(torch.int16)):
                raise ValueError(f"BF16 reconstruction differs for {name}")
            totals["verified_weights"]+=actual.numel()
            del actual
        totals["weights"]+=original.weight.numel()
        totals["matrices"]+=1
        totals["exceptions"]+=stored.indices.numel()
        totals["stored_bytes"]+=sum(v.numel()*v.element_size() for v in stored.buffers_for_weight())
        setattr(parent,leaf,stored)
    return totals


def load_exact(device, adapter, verify=False):
    from radial.vision_chat import VisionChat
    chat=VisionChat("cpu",adapter)
    chat.device=torch.device(device)
    chat.packing=pack_text(chat,device,verify)
    chat.tiles=chat.tiles.to(device)
    chat.model.to(device)
    chat.model.lm_head.shape_codes=chat.model.get_input_embeddings().codes
    return chat
